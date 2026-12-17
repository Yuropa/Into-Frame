using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// The user's hand on the wind: its speed, its direction, and a gust on demand. It drives the
/// WindGrid (which the plants, the water, the skeletons and every rigid body's IFWindForce
/// read), so one control moves everything that answers the wind.
///
///   keyboard   [ and ]  slower / faster      , and .  turn the wind      G  a gust      H  calm / restore
///   gamepad    D-pad up / down  faster / slower      D-pad left / right  turn      right shoulder  a gust
///              left shoulder  calm / restore
///
/// Speed is in m/s (Beaufort 0-10: 0 to 28 m/s); the bundle's own wind is where it starts. A
/// gust rises in `gustRiseS`, holds, and falls away: the grid's forcing is scaled, and the
/// field carries the front downwind at the wind's own speed, so the gust reaches things in
/// turn rather than all at once.
/// UNCOMPILED: written without Unity (new Input System: Keyboard.current / Gamepad.current).
/// </summary>
public class IFWindController : MonoBehaviour
{
    [Header("State")]
    [Range(0f, 28f)] public float speedMs = 2f;
    [Range(-180f, 180f)] public float directionOffsetDeg = 0f;
    [Tooltip("The gust's peak as a multiple of the steady speed.")]
    [Range(1f, 4f)] public float gustFactor = 2.2f;
    public float gustRiseS = 0.6f, gustHoldS = 1.2f, gustFallS = 2.5f;
    [Tooltip("A gust in a near calm still blows at least this hard (m/s).")]
    public float gustFloorMs = 6f;

    [Header("Controls")]
    public float speedStepMs = 4f;          // per second while held
    public float turnDegPerS = 45f;
    public bool showHud = true;

    public float CurrentSpeedMs { get; private set; }
    public bool Gusting => _gustT >= 0f;

    WindGrid _wind;
    float _bundleSpeed = 1f, _gustT = -1f, _restore = -1f;

    void Start()
    {
        _wind = GetComponentInChildren<WindGrid>();
        if (_wind == null) _wind = WindGrid.Active;
        if (_wind != null)
        {
            _bundleSpeed = Mathf.Max(_wind.BaseSpeed / Mathf.Max(_wind.speedScale, 1e-4f), 0.05f);     // the bundle's own wind, m/s
            speedMs = _wind.BaseSpeed;
            directionOffsetDeg = _wind.directionOffsetDeg;
        }
    }

    public void Gust() { if (_gustT < 0f) _gustT = 0f; }

    /// <summary>True while calmed by ToggleCalm, until restored or set to another speed.</summary>
    public bool Calmed => _restore >= 0f;

    public void SetSpeed(float ms)
    {
        if (Mathf.Abs(ms - speedMs) < 1e-4f) return;
        speedMs = Mathf.Clamp(ms, 0f, 28f);
        _restore = -1f;
    }

    public void ToggleCalm()
    {
        if (_restore < 0f) { _restore = speedMs; speedMs = 0f; }
        else { speedMs = _restore; _restore = -1f; }
    }

    void Update()
    {
        float dt = Time.deltaTime;
        var kb = Keyboard.current; var pad = Gamepad.current;
        float faster = 0f, turn = 0f;
        if (kb != null)
        {
            if (kb.rightBracketKey.isPressed) faster += 1f;
            if (kb.leftBracketKey.isPressed) faster -= 1f;
            if (kb.periodKey.isPressed) turn += 1f;
            if (kb.commaKey.isPressed) turn -= 1f;
            if (kb.gKey.wasPressedThisFrame) Gust();
            if (kb.hKey.wasPressedThisFrame) ToggleCalm();
        }
        if (pad != null)
        {
            faster += pad.dpad.up.isPressed ? 1f : 0f; faster -= pad.dpad.down.isPressed ? 1f : 0f;
            turn += pad.dpad.right.isPressed ? 1f : 0f; turn -= pad.dpad.left.isPressed ? 1f : 0f;
            if (pad.rightShoulder.wasPressedThisFrame) Gust();
            if (pad.leftShoulder.wasPressedThisFrame) ToggleCalm();
        }
        if (faster != 0f) SetSpeed(speedMs + faster * speedStepMs * dt);
        directionOffsetDeg = Mathf.Repeat(directionOffsetDeg + turn * turnDegPerS * dt + 180f, 360f) - 180f;

        // the gust's envelope: 0 -> 1 -> 0
        float env = 0f;
        if (_gustT >= 0f)
        {
            _gustT += dt;
            if (_gustT < gustRiseS) env = Mathf.SmoothStep(0f, 1f, _gustT / Mathf.Max(gustRiseS, 1e-3f));
            else if (_gustT < gustRiseS + gustHoldS) env = 1f;
            else if (_gustT < gustRiseS + gustHoldS + gustFallS) env = 1f - Mathf.SmoothStep(0f, 1f, (_gustT - gustRiseS - gustHoldS) / Mathf.Max(gustFallS, 1e-3f));
            else _gustT = -1f;
        }
        float peak = Mathf.Max(speedMs * gustFactor, gustFloorMs);
        CurrentSpeedMs = Mathf.Lerp(speedMs, peak, env);
        if (_wind == null) _wind = WindGrid.Active;
        if (_wind == null) return;
        _wind.speedScale = CurrentSpeedMs / _bundleSpeed;      // WindGrid clamps its inspector range, not this field
        _wind.directionOffsetDeg = directionOffsetDeg;
    }

    void OnGUI()
    {
        if (!showHud) return;
        string bft = Beaufort(CurrentSpeedMs);
        GUI.Label(new Rect(12, Screen.height - 46, 620, 20),
                  $"wind {CurrentSpeedMs:F1} m/s ({bft}){(Gusting ? "  GUST" : "")}   turned {directionOffsetDeg:F0} deg");
        GUI.Label(new Rect(12, Screen.height - 26, 620, 20), "[ ] speed   , . direction   G gust   H calm     pad: D-pad, RB gust, LB calm");
    }

    public static string Beaufort(float v)
    {
        string[] names = { "calm", "light air", "light breeze", "gentle breeze", "moderate breeze", "fresh breeze", "strong breeze",
                           "near gale", "gale", "strong gale", "storm" };
        float[] top = { 0.3f, 1.6f, 3.4f, 5.5f, 8f, 10.8f, 13.9f, 17.2f, 20.8f, 24.5f, 1e9f };
        for (int i = 0; i < top.Length; i++) if (v < top[i]) return names[i];
        return names[names.Length - 1];
    }
}
