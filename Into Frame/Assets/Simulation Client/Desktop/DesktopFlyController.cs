using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// A desktop walk / fly camera for looking round a scene bundle (Input System; keyboard and
/// mouse, or a gamepad). It starts at the bundle's capture camera -- the position, heading and
/// field of view the web viewer (docs/viewer/viewer.js setupCamera / resetView) starts at --
/// and, walking, keeps the capture camera's height above the ground under it, as the viewer does.
///
///   move        WASD, within roamRadiusM of the capture point      pad: left stick
///   look        arrow keys, right-drag (when it grabs nothing) or middle-drag,
///               or C to capture the mouse (Esc frees it)           pad: right stick
///   up / down   E or Space / Q or Ctrl           pad: A / B
///   fast        Shift (hold); mouse wheel scales the speed        pad: left stick press
///   walk / fly  F                                pad: right stick press
///   reset view  R (back to the capture camera)   photo / walk field of view  V
///
/// The mouse buttons belong to IFInteractor first (left: push / poke the water, right: grab); with
/// the mouse captured they act at the screen's centre.
/// </summary>
public class DesktopFlyController : MonoBehaviour
{
    public BundleSceneLoader loader;

    [Header("Speeds")]
    public float flySpeed = 6f;
    public float walkSpeed = 1.6f;
    public float fastMultiplier = 5f;
    public float verticalSpeed = 3f;
    [Tooltip("Degrees per pixel of mouse movement.")]
    public float mouseSensitivity = 0.12f;
    [Tooltip("Degrees per second at full right-stick deflection.")]
    public float padLookDegPerS = 120f;
    [Tooltip("Degrees per second with an arrow key held.")]
    public float keyLookDegPerS = 75f;

    [Header("Limits")]
    [Tooltip("The viewer stays within this many metres of the capture point, walking or flying (0: no limit).")]
    public float roamRadiusM = 2.5f;
    [Tooltip("With a roam limit: how far the eye may go above or below where it started, m.")]
    public float roamHeightM = 1.5f;

    [Header("Walk")]
    public bool walk = true;
    [Tooltip("The lowest eye height above the ground while walking, m.")]
    public float minEyeAboveM = 0.3f;

    /// <summary>Set by the overlay while it takes the keyboard (the picker's text field).</summary>
    public bool inputBlocked;

    public bool Captured => _captured;
    public float SpeedScale => _speedScale;
    public float EyeAboveM => _eyeAbove;
    public bool HasGround => _eyeAbove >= 0f && !_needGround;

    Camera _cam;
    float _yaw, _pitch;
    bool _captured;
    float _speedScale = 1f;
    object _manifest;            // the manifest the pose was last taken from
    Vector3 _startPos;
    float _photoFov = 60f, _walkFov = 60f;
    float _eyeAbove = -1f;       // the capture camera's height above the ground (-1: not known yet)
    float _startEyeAbove = -1f;
    bool _raised;                // the capture point stands on something over the terrain (a bridge): hold its height
    bool _needGround;
    float _groundSearchLeft;

    void Awake()
    {
        _cam = GetComponent<Camera>();
        var e = transform.eulerAngles;
        _yaw = e.y;
        _pitch = e.x > 180f ? e.x - 360f : e.x;
    }

    void OnDisable() => SetCaptured(false);

    void OnApplicationFocus(bool focus)
    {
        if (!focus) SetCaptured(false);
    }

    public void SetCaptured(bool on)
    {
        _captured = on;
        Cursor.lockState = on ? CursorLockMode.Locked : CursorLockMode.None;
        Cursor.visible = !on;
    }

    /// <summary>Back to the capture camera of the loaded bundle (FORMAT "camera").</summary>
    public void ResetView()
    {
        object manifest = loader != null ? loader.Manifest : null;
        var c = BundleJson.Obj(manifest, "camera");
        Vector3 rootPos = loader != null && loader.Root != null ? loader.Root.position : Vector3.zero;
        var p = BundleJson.Floats(c, "position");
        Vector3 pos = p != null && p.Length >= 3
            ? rootPos + BundleGlb.ToUnity(new Vector3(p[0], p[1], p[2]))
            : new Vector3(0f, loader != null ? loader.standingEyeHeight : 1.6f, 0f);
        var f = BundleJson.Floats(c, "forward");
        Vector3 fwd = f != null && f.Length >= 3 ? BundleGlb.ToUnity(new Vector3(f[0], f[1], f[2])) : Vector3.forward;
        if (fwd.sqrMagnitude < 1e-8f) fwd = Vector3.forward;
        fwd.Normalize();
        _yaw = Mathf.Atan2(fwd.x, fwd.z) * Mathf.Rad2Deg;
        _pitch = -Mathf.Asin(Mathf.Clamp(fwd.y, -1f, 1f)) * Mathf.Rad2Deg;   // Unity: +x pitches down
        transform.SetPositionAndRotation(pos, Quaternion.Euler(_pitch, _yaw, 0f));
        _startPos = pos;

        // viewer.js: the photo's field of view, widened to 45 degrees for a telephoto photograph.
        _photoFov = BundleJson.F(c, "fovYDeg", 60f);
        if (_photoFov <= 1f) _photoFov = 60f;
        _walkFov = _photoFov < 30f ? 45f : _photoFov;
        if (_cam != null) _cam.fieldOfView = _walkFov;

        // The ground is measured once the terrain's collider exists (it is built after the manifest).
        _eyeAbove = _startEyeAbove = -1f;
        _raised = false;
        _needGround = true;
        _groundSearchLeft = 30f;
    }

    void Update()
    {
        float dt = Time.unscaledDeltaTime;
        if (dt <= 0f) return;

        // A new bundle (or the first): take its capture pose as soon as its manifest is read.
        object m = loader != null ? loader.Manifest : null;
        if (m != null && !ReferenceEquals(m, _manifest)) { _manifest = m; ResetView(); }
        if (m == null) _manifest = null;
        if (_needGround) MeasureEyeHeight(dt);

        var kb = Keyboard.current; var mouse = Mouse.current; var pad = Gamepad.current;
        Vector3 move = Vector3.zero;   // x right, z forward
        float up = 0f;
        bool fast = false;
        bool blocked = inputBlocked;

        if (kb != null && !blocked)
        {
            if (kb.wKey.isPressed) move.z += 1f;
            if (kb.sKey.isPressed) move.z -= 1f;
            if (kb.dKey.isPressed) move.x += 1f;
            if (kb.aKey.isPressed) move.x -= 1f;
            float look = keyLookDegPerS * dt;
            if (kb.rightArrowKey.isPressed) _yaw += look;
            if (kb.leftArrowKey.isPressed) _yaw -= look;
            if (kb.upArrowKey.isPressed) _pitch -= look;
            if (kb.downArrowKey.isPressed) _pitch += look;
            if (kb.eKey.isPressed || kb.spaceKey.isPressed) up += 1f;
            if (kb.qKey.isPressed || kb.leftCtrlKey.isPressed || kb.rightCtrlKey.isPressed) up -= 1f;
            fast = kb.leftShiftKey.isPressed || kb.rightShiftKey.isPressed;
            if (kb.fKey.wasPressedThisFrame) ToggleWalk();
            if (kb.rKey.wasPressedThisFrame) ResetView();
            if (kb.vKey.wasPressedThisFrame && _cam != null)
                _cam.fieldOfView = Mathf.Abs(_cam.fieldOfView - _photoFov) < 0.01f ? _walkFov : _photoFov;
            if (kb.cKey.wasPressedThisFrame) SetCaptured(!_captured);
            if (kb.escapeKey.wasPressedThisFrame) SetCaptured(false);
        }
        if (pad != null)
        {
            Vector2 ls = pad.leftStick.ReadValue();
            move.x += ls.x; move.z += ls.y;
            if (pad.buttonSouth.isPressed) up += 1f;
            if (pad.buttonEast.isPressed) up -= 1f;
            if (pad.leftStickButton.isPressed) fast = true;
            if (pad.rightStickButton.wasPressedThisFrame) ToggleWalk();
            Vector2 rs = pad.rightStick.ReadValue();
            _yaw += rs.x * padLookDegPerS * dt;
            _pitch -= rs.y * padLookDegPerS * dt;
        }

        // Look.
        if (mouse != null && !blocked)
        {
            var hand = loader != null && loader.Root != null ? loader.Root.GetComponent<IFInteractor>() : null;
            bool rightLook = mouse.rightButton.isPressed && (hand == null || !hand.Holding);
            if (_captured || mouse.middleButton.isPressed || rightLook)
            {
                Vector2 d = mouse.delta.ReadValue();
                _yaw += d.x * mouseSensitivity;
                _pitch -= d.y * mouseSensitivity;
            }
            float wheel = mouse.scroll.ReadValue().y;
            if (wheel > 0.01f) _speedScale *= 1.25f;
            else if (wheel < -0.01f) _speedScale /= 1.25f;
            _speedScale = Mathf.Clamp(_speedScale, 0.05f, 50f);
        }
        _pitch = Mathf.Clamp(_pitch, -89f, 89f);
        _yaw = Mathf.Repeat(_yaw, 360f);
        var rot = Quaternion.Euler(_pitch, _yaw, 0f);
        transform.rotation = rot;

        // Move.
        move = Vector3.ClampMagnitude(move, 1f);
        float speed = (walk ? walkSpeed : flySpeed) * _speedScale * (fast ? fastMultiplier : 1f);
        Vector3 pos = transform.position;
        if (walk)
        {
            var yawOnly = Quaternion.Euler(0f, _yaw, 0f);
            pos += StopAtWalls(pos, yawOnly * move * (speed * dt));
            if (_eyeAbove >= 0f && !_raised)
            {
                // Up / down raise or lower the eye; the ground under it carries it.
                _eyeAbove = Mathf.Max(minEyeAboveM, _eyeAbove + up * verticalSpeed * (fast ? fastMultiplier : 1f) * dt);
                if (roamRadiusM > 0f && _startEyeAbove >= 0f)
                    _eyeAbove = Mathf.Clamp(_eyeAbove, Mathf.Max(minEyeAboveM, _startEyeAbove - roamHeightM), _startEyeAbove + roamHeightM);
                if (TryGround(pos, out float g))
                {
                    float target = g + _eyeAbove;
                    pos.y += (target - pos.y) * (1f - Mathf.Exp(-12f * dt));
                }
            }
            else pos.y += up * verticalSpeed * (fast ? fastMultiplier : 1f) * dt;
        }
        else
        {
            pos += rot * move * (speed * dt);
            pos.y += up * verticalSpeed * _speedScale * (fast ? fastMultiplier : 1f) * dt;
        }
        // People look round from where the photograph was taken; they do not cross the scene.
        if (roamRadiusM > 0f && _manifest != null)
        {
            var off = Vector2.ClampMagnitude(new Vector2(pos.x - _startPos.x, pos.z - _startPos.z), roamRadiusM);
            pos.x = _startPos.x + off.x; pos.z = _startPos.z + off.y;
            if (!walk || _raised || _eyeAbove < 0f) pos.y = Mathf.Clamp(pos.y, _startPos.y - roamHeightM, _startPos.y + roamHeightM);
        }
        transform.position = pos;
    }

    /// <summary>A walking step cut short at a railing or wall at waist height, sliding along it.</summary>
    static Vector3 StopAtWalls(Vector3 eye, Vector3 step)
    {
        const float radius = 0.2f, skin = 0.05f;
        Vector3 waist = eye + Vector3.down * 0.9f;
        for (int i = 0; i < 2; i++)
        {
            float len = step.magnitude;
            if (len < 1e-5f) return Vector3.zero;
            if (!Physics.SphereCast(waist, radius, step / len, out var hit, len + skin, ~0, QueryTriggerInteraction.Ignore)
                || hit.rigidbody != null) return step;
            Vector3 n = hit.normal; n.y = 0f;
            if (n.sqrMagnitude < 0.25f) return step;         // the ground rising, not a wall
            n.Normalize();
            step -= n * Mathf.Min(Vector3.Dot(step, n), 0f);  // keep only what runs along it
            if (i == 1) return Vector3.zero;                  // a corner
        }
        return step;
    }

    public void ToggleWalk()
    {
        walk = !walk;
        if (walk && TryGround(transform.position, out float g))
            _eyeAbove = Mathf.Max(minEyeAboveM, transform.position.y - g);   // keep the height it has now
    }

    void MeasureEyeHeight(float dt)
    {
        _groundSearchLeft -= dt;
        if (TryGround(_startPos, out float g))
        {
            _eyeAbove = _startEyeAbove = Mathf.Max(minEyeAboveM, _startPos.y - g);
            _raised = _startEyeAbove > 3f;
            _needGround = false;
        }
        else if (_groundSearchLeft <= 0f || (loader != null && loader.Manifest == null))
        {
            _needGround = false;   // no terrain collider: walking keeps its height (as flying)
        }
    }

    /// <summary>The ground's height under a point: the bundle's terrain (the loader gives the
    /// env.glb "terrain" pieces a MeshCollider), ignoring rigid bodies and the boxes of trees.
    /// The highest terrain no more than a metre above the eye; failing that, the highest.</summary>
    public static bool TryGround(Vector3 at, out float groundY)
    {
        groundY = 0f;
        var hits = Physics.RaycastAll(new Vector3(at.x, at.y + 500f, at.z), Vector3.down, 5000f, ~0, QueryTriggerInteraction.Ignore);
        float best = float.NegativeInfinity, highest = float.NegativeInfinity;
        foreach (var h in hits)
        {
            if (!(h.collider is MeshCollider) || h.collider.attachedRigidbody != null || BundlePhysics.IsPlacedCollider(h.collider)) continue;
            float y = h.point.y;
            if (y > highest) highest = y;
            if (y <= at.y + 1f && y > best) best = y;
        }
        if (best > float.NegativeInfinity) { groundY = best; return true; }
        if (highest > float.NegativeInfinity) { groundY = highest; return true; }
        return false;
    }
}
