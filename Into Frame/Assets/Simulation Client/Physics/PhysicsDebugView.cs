using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// Looks at a bundle's physics while it runs. In the Game view (OnGUI): the wind's speed and
/// the water's height from above, in the top-left corner, with the numbers that matter. In the
/// Scene view, or the Game view with Gizmos on: wind arrows on a lattice round the viewer
/// (length = speed), and a full mass-spring skeleton (SkeletonSim) on a few of the nearest
/// swaying plants, stepped in the same wind -- the thing the sway response field stands in for.
/// Added by BundleSceneLoader when its `physicsDebug` box is ticked, or by hand on the bundle's root.
/// </summary>
public class PhysicsDebugView : MonoBehaviour
{
    public bool showMaps = true;
    public bool showWindArrows = true;
    public bool showSkeletons = true;
    public int mapSize = 220;
    public float arrowSpacing = 6f;
    public int arrowsPerSide = 9;
    public float arrowSecondsOfTravel = 1.0f;
    public int maxSkeletons = 12;
    [Tooltip("Draws the skeletons' lean this many times larger.")]
    public float skeletonExaggeration = 1f;

    BundlePhysics _bp;
    Material _mat;
    readonly List<SkeletonSim> _sims = new List<SkeletonSim>();
    readonly List<Vector3> _simPos = new List<Vector3>();
    bool _built;

    void Start()
    {
        _bp = GetComponent<BundlePhysics>();
        var sh = Shader.Find("IntoFrame/Physics/DebugField");
        if (sh != null) _mat = new Material(sh);
    }

    void BuildSkeletons()
    {
        _built = true;
        if (_bp == null) return;
        var bySlice = new Dictionary<string, object>();
        var phys = _bp;
        foreach (var s in phys.swaySamples)
        {
            if (_sims.Count >= maxSkeletons) break;
            object spec = null;
            for (int i = 0; i < 16 && spec == null; i++)
                if (phys.SliceKey(i) == s.sliceKey) spec = phys.SkeletonOfSlice(i);
            if (spec == null) continue;
            var sim = SkeletonSim.FromJson(spec, 1f);
            if (sim == null) continue;
            _sims.Add(sim);
            _simPos.Add(s.position);
        }
    }

    void Update()
    {
        if (_bp == null) return;
        if (!_built && _bp.swaySamples.Count > 0) BuildSkeletons();
        var wind = _bp.Wind;
        if (!showSkeletons || wind == null) return;
        float dt = Mathf.Min(Time.deltaTime, 1f / 20f);
        for (int i = 0; i < _sims.Count; i++)
        {
            // the fit's wind is the reference-height wind over the plant: one velocity for the whole skeleton
            Vector3 u = wind.SampleVelocity(_simPos[i], false);
            _sims[i].Step(dt, _ => u);
        }
    }

    void OnDrawGizmos()
    {
        if (_bp == null || _bp.Wind == null) return;
        var wind = _bp.Wind;
        if (showWindArrows)
        {
            var cam = Camera.main != null ? Camera.main.transform.position : transform.position;
            Gizmos.color = new Color(0.3f, 0.85f, 1f);
            int h = arrowsPerSide / 2;
            for (int iz = -h; iz <= h; iz++)
                for (int ix = -h; ix <= h; ix++)
                {
                    var p = new Vector3(cam.x + ix * arrowSpacing, 0f, cam.z + iz * arrowSpacing);
                    p.y = wind.GroundY(p) + 2f;
                    if (wind.IsSolid(p)) continue;
                    Vector3 v = wind.SampleVelocity(p, false) * arrowSecondsOfTravel;
                    Gizmos.DrawLine(p, p + v);
                    Gizmos.DrawSphere(p + v, 0.08f);
                }
        }
        if (showSkeletons)
        {
            Gizmos.color = new Color(1f, 0.35f, 0.25f);
            for (int i = 0; i < _sims.Count; i++)
            {
                var s = _sims[i];
                for (int k = 0; k < s.sa.Length; k++)
                    Gizmos.DrawLine(Node(s, s.sa[k], _simPos[i]), Node(s, s.sb[k], _simPos[i]));
            }
        }
    }

    Vector3 Node(SkeletonSim s, int i, Vector3 origin)
    {
        Vector3 d = (s.p[i] - s.p0[i]) * skeletonExaggeration;
        return origin + s.p0[i] + d;
    }

    void OnGUI()
    {
        if (!showMaps || _bp == null) return;
        float x = 10f, y = 10f;
        var wind = _bp.Wind;
        if (wind != null)
        {
            string label = wind.Ready
                ? $"wind speed, 0..{2f * wind.BaseSpeed:F1} m/s ({wind.Size}x{wind.Size} at {wind.CellSize:F2} m, t = {wind.SimTime:F0} s)"
                : "wind: analytic (no compute shader)";
            if (wind.Ready) Draw(wind.VelocityTexture, new Rect(x, y, mapSize, mapSize), 2, 0f, 2f * Mathf.Max(wind.BaseSpeed, 0.1f), 0f);
            GUI.Label(new Rect(x, y + mapSize, 520f, 20f), label);
            x += mapSize + 10f;
        }
        var water = _bp.Water;
        if (water != null && water.Ready)
        {
            Draw(water.SurfaceTexture, new Rect(x, y, mapSize, mapSize), 0, -0.25f, 0.25f, 1f);
            GUI.Label(new Rect(x, y + mapSize + 18f, 520f, 20f), $"water height, +/-0.25 m ({water.Size}x{water.Size} at {water.CellSize:F2} m), {water.bodies.Count} floating");
        }
        GUI.Label(new Rect(10f, y + mapSize + 36f, 700f, 20f),
                  $"rigid bodies: {_bp.DynamicCount} dynamic, {_bp.ColliderCount} fixed colliders; skeletons shown: {_sims.Count} (Gizmos)");
    }

    // channel: 0 r, 1 g, 2 b; diverging: 1 = blue-white-red about the middle, 0 = dark to light
    void Draw(Texture tex, Rect r, int channel, float lo, float hi, float diverging)
    {
        if (tex == null || Event.current.type != EventType.Repaint) return;
        // +z up the screen: the GUI's v runs down, the grid's row 0 is z0
        var flipped = new Rect(r.x, r.y + r.height, r.width, -r.height);
        if (_mat == null) { GUI.DrawTexture(flipped, tex); return; }
        _mat.SetFloat("_Channel", channel);
        _mat.SetVector("_Range", new Vector4(lo, hi, diverging, 0f));
        Graphics.DrawTexture(flipped, tex, _mat);
    }
}
