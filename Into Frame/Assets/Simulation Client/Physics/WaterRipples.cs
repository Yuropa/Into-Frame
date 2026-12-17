using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// The water's fine waves. The river's grid (WaterGrid) has cells of a metre or more: right for
/// boats, wakes and swell, blind to a rock. This runs two finer patches where something touches
/// the water: 4 cm cells over 20 m inside 16 cm cells over 80 m (Resources/IntoFramePhysics/
/// Ripples.compute, exact gravity-capillary waves). They add up: a press wider than nestRadius
/// goes to the wide patch alone, a narrower one is split between them with nothing counted twice.
///
/// Anything that pushes on the water calls Press with the impulse it gives; IFBuoyancy does so
/// for every loose body, by Newton's third law. The shaders read the sum (IF_Ripples in
/// PhysicsCommon.hlsl). Created by BundlePhysics; idle and free until the water is touched.
/// UNCOMPILED: written without Unity; scripts/test-ripples.py checks the compute shader.
/// </summary>
public class WaterRipples : MonoBehaviour
{
    public static WaterRipples Active { get; private set; }

    [Tooltip("Cells across each patch: a power of two.")]
    public int cells = 512;
    public float fineCellM = 0.04f, wideCellM = 0.16f;
    [Tooltip("The narrowest press the wide patch takes, m.")]
    public float nestRadius = 0.4f;
    [Tooltip("How strongly the ripples show (1: as simulated).")]
    [Range(0f, 4f)] public float gain = 1f;
    [Tooltip("Seconds after the last touch until the patches stop.")]
    public float quietSeconds = 30f;

    const int MaxPresses = 32;          // Ripples.compute MAX_PRESSES; a narrow press takes two
    struct Touch { public Vector2 at; public float radius, impulse; }

    class Patch
    {
        public float dx;
        public Vector2Int corner;       // its first cell, in whole cells from GL's origin
        public RenderTexture a, b, surface;
        public readonly Vector4[] press = new Vector4[MaxPresses];
        public int count;
    }

    WaterGrid _grid;
    ComputeShader _cs;
    int _kForce, _kFly, _kEvolve, _kSurface;
    Patch _fine, _wide;
    readonly List<Touch> _queue = new List<Touch>();
    float _quiet = float.MaxValue;

    static readonly int IdFine = Shader.PropertyToID("_IF_RippleFine"), IdWide = Shader.PropertyToID("_IF_RippleWide"),
        IdFineRect = Shader.PropertyToID("_IF_RippleFineRect"), IdWideRect = Shader.PropertyToID("_IF_RippleWideRect"),
        IdGain = Shader.PropertyToID("_IF_RippleGain");

    public bool Init(WaterGrid grid)
    {
        _grid = grid;
        _cs = SystemInfo.supportsComputeShaders ? Resources.Load<ComputeShader>("IntoFramePhysics/Ripples") : null;
        if (_cs == null)
        {
            Debug.LogWarning("[WaterRipples] Resources/IntoFramePhysics/Ripples is missing or compute shaders are unavailable: no fine waves");
            return false;
        }
        cells = Mathf.ClosestPowerOfTwo(Mathf.Clamp(cells, 64, 1024));
        _kForce = _cs.FindKernel("Force"); _kFly = _cs.FindKernel("Butterfly"); _kEvolve = _cs.FindKernel("Evolve"); _kSurface = _cs.FindKernel("Surface");
        _fine = Make("fine", fineCellM); _wide = Make("wide", wideCellM);
        Active = this;
        return true;
    }

    Patch Make(string what, float dx) => new Patch
    {
        dx = dx,
        a = WindGrid.MakeRT(cells, "ripples " + what + " A", 0, FilterMode.Point),
        b = WindGrid.MakeRT(cells, "ripples " + what + " B", 0, FilterMode.Point),
        surface = WindGrid.MakeRT(cells, "ripples " + what),
    };

    /// <summary>An impulse down on the water (newton-seconds) at a world point, over a radius (m).</summary>
    public void Press(Vector3 world, float radius, float impulse)
    {
        if (_cs == null || Mathf.Abs(impulse) < 1e-4f || _queue.Count >= 256) return;
        _queue.Add(new Touch { at = _grid.WorldToGL(world), radius = radius, impulse = impulse });
    }

    void Update()
    {
        if (_cs == null) return;
        bool asleep = _quiet > quietSeconds;
        if (_queue.Count == 0) { _quiet = asleep ? _quiet : _quiet + Time.deltaTime; if (asleep) return; }
        else _quiet = 0f;
        if (_quiet > quietSeconds) { Off(); return; }

        // as many touches as one step holds; the rest wait a frame
        _fine.count = _wide.count = 0;
        int taken = 0; Vector2 strongest = Vector2.zero; float most = 0f;
        foreach (var t in _queue)
        {
            if (_fine.count + 2 > MaxPresses || _wide.count + 1 > MaxPresses) break;
            taken++;
            float r = Mathf.Max(t.radius, 2f * _fine.dx), wide = Mathf.Max(r, nestRadius);
            _wide.press[_wide.count++] = new Vector4(t.at.x, t.at.y, wide, t.impulse);
            if (r < nestRadius)
            {
                _fine.press[_fine.count++] = new Vector4(t.at.x, t.at.y, r, t.impulse);
                _fine.press[_fine.count++] = new Vector4(t.at.x, t.at.y, nestRadius, -t.impulse);
            }
            if (Mathf.Abs(t.impulse) > most) { most = Mathf.Abs(t.impulse); strongest = t.at; }
        }
        _queue.RemoveRange(0, taken);

        float dt = Mathf.Min(Time.deltaTime, 0.05f);
        if (dt <= 0f) dt = 1e-4f;                                // paused: the touches still land
        Step(_fine, dt, asleep, taken > 0, strongest);
        Step(_wide, dt, asleep, taken > 0, strongest);
        Shader.SetGlobalTexture(IdFine, _fine.surface); Shader.SetGlobalTexture(IdWide, _wide.surface);
        Shader.SetGlobalVector(IdFineRect, Rect(_fine)); Shader.SetGlobalVector(IdWideRect, Rect(_wide));
        Shader.SetGlobalFloat(IdGain, gain);
    }

    Vector4 Rect(Patch p) => new Vector4(p.corner.x * p.dx, p.corner.y * p.dx, 1f / (cells * p.dx), 1f);

    void Step(Patch p, float dt, bool fresh, bool touched, Vector2 at)
    {
        // the patch follows what touches the water once that nears its rim, by whole cells
        Vector2Int shift = Vector2Int.zero;
        if (touched)
        {
            Vector2 c = at / p.dx - new Vector2(p.corner.x + cells / 2, p.corner.y + cells / 2);
            if (fresh || Mathf.Max(Mathf.Abs(c.x), Mathf.Abs(c.y)) > 0.3f * cells)
                shift = new Vector2Int(Mathf.RoundToInt(c.x), Mathf.RoundToInt(c.y));
        }
        p.corner += shift;
        Vector2 middle = new Vector2(p.corner.x + cells / 2, p.corner.y + cells / 2) * p.dx;
        _grid.SampleStill(middle, out float depth, out Vector2 current);

        _cs.SetInt("_N", cells); _cs.SetFloat("_Dx", p.dx); _cs.SetFloat("_Dt", dt);
        _cs.SetInts("_Shift", fresh ? 2 * cells : shift.x, fresh ? 2 * cells : shift.y);       // past the edge: starts still
        _cs.SetVector("_Origin", new Vector4(p.corner.x * p.dx, p.corner.y * p.dx, current.x, current.y));
        _cs.SetVector("_Water", new Vector4(Mathf.Max(depth, 0.1f), WaterGrid.G, 7.3e-5f, 1e-6f));
        _cs.SetVector("_Grid", new Vector4(_grid.OriginGL.x, _grid.OriginGL.y, 1f / _grid.CellSize, _grid.Size));
        _cs.SetFloat("_Level", _grid.LevelGL);
        _cs.SetInt("_Presses", p.count); _cs.SetVectorArray("_Press", p.press);
        _cs.SetTexture(_kForce, "_Static", _grid.StaticTexture);
        Run(p, _kForce);
        Transform2D(p, -1f);
        Run(p, _kEvolve);
        Transform2D(p, 1f);
        _cs.SetTexture(_kSurface, "_In", p.a); _cs.SetTexture(_kSurface, "_Out", p.surface);
        _cs.Dispatch(_kSurface, cells / 8, cells / 8, 1);
    }

    void Transform2D(Patch p, float sign)
    {
        _cs.SetFloat("_Sign", sign);
        for (int axis = 0; axis < 2; axis++)
            for (int half = 1; half < cells; half *= 2)
            {
                _cs.SetInt("_Axis", axis); _cs.SetInt("_Half", half);
                Run(p, _kFly);
            }
    }

    void Run(Patch p, int kernel)
    {
        _cs.SetTexture(kernel, "_In", p.a); _cs.SetTexture(kernel, "_Out", p.b);
        _cs.Dispatch(kernel, cells / 8, cells / 8, 1);
        (p.a, p.b) = (p.b, p.a);
    }

    static void Off()
    {
        Shader.SetGlobalVector(IdFineRect, Vector4.zero);
        Shader.SetGlobalVector(IdWideRect, Vector4.zero);
    }

    void OnDestroy()
    {
        if (Active == this) { Active = null; Off(); }
        foreach (var p in new[] { _fine, _wide })
            if (p != null)
                foreach (var rt in new[] { p.a, p.b, p.surface }) if (rt != null) { rt.Release(); Destroy(rt); }
    }
}
