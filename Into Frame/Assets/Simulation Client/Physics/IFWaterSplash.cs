using UnityEngine;

/// <summary>
/// What a body does to the water as it goes in: a burst of spray from Unity's particle system
/// sized by the body's speed and width, and a hard press on the water grid for a moment (its
/// momentum, not only its weight), which throws a ring out. IFBuoyancy already keeps the
/// body's weight on the grid while it floats or sinks; this is the entry.
/// UNCOMPILED: written without Unity.
/// </summary>
[RequireComponent(typeof(Rigidbody))]
public class IFWaterSplash : MonoBehaviour
{
    [Tooltip("Entries slower than this make no spray (m/s).")]
    public float minSpeed = 1.2f;
    public float sprayGain = 1f, pressSeconds = 0.12f;

    Rigidbody _rb;
    Collider _col;
    bool _wasWet;
    WaterGrid.Body _press;
    float _pressLeft;
    static ParticleSystem _spray;

    void Awake()
    {
        _rb = GetComponent<Rigidbody>();
        _col = GetComponentInChildren<Collider>();
    }

    void FixedUpdate()
    {
        var water = WaterGrid.Active;
        if (water == null || _col == null) return;
        Bounds b = _col.bounds;
        var foot = new Vector3(b.center.x, b.min.y, b.center.z);
        bool wet = water.TrySampleSurface(foot, out float surfaceY) && foot.y < surfaceY;
        if (wet && !_wasWet)
        {
            float v = Mathf.Max(-_rb.linearVelocity.y, 0f) + 0.3f * new Vector2(_rb.linearVelocity.x, _rb.linearVelocity.z).magnitude;
            if (v >= minSpeed) Enter(water, new Vector3(foot.x, surfaceY, foot.z), v, Mathf.Max(b.size.x, b.size.z));
        }
        _wasWet = wet;
        if (_press != null)
        {
            _pressLeft -= Time.fixedDeltaTime;
            Vector2 gl = water.WorldToGL(b.center);
            _press.x = gl.x; _press.z = gl.y;
            if (_pressLeft <= 0f) { water.RemoveBody(_press); _press = null; }
        }
    }

    void Enter(WaterGrid water, Vector3 at, float speed, float width)
    {
        // the body's momentum given up over pressSeconds, as a weight on the surface
        if (_press == null && water.bodies.Count < WaterGrid.MaxBodies)
        {
            float force = _rb.mass * speed / Mathf.Max(pressSeconds, 0.02f);
            _press = water.AddBody(new WaterGrid.Body
            {
                key = "splash", simulated = false, mass = Mathf.Min(force / WaterGrid.G, 20000f), height = 0.5f,
                length = Mathf.Max(width, water.CellSize), beam = Mathf.Max(width, water.CellSize),
            });
            Vector2 gl = water.WorldToGL(at);
            _press.x = gl.x; _press.z = gl.y; _press.posed = true;
            _pressLeft = pressSeconds;
        }
        var ps = Spray();
        var emit = new ParticleSystem.EmitParams();
        int n = Mathf.Clamp(Mathf.RoundToInt(40f * width * speed * sprayGain), 6, 400);
        for (int i = 0; i < n; i++)
        {
            // a crown: outward and up, faster for a faster entry
            float a = Random.value * Mathf.PI * 2f, r = 0.5f * width * Mathf.Sqrt(Random.value);
            Vector3 radial = new Vector3(Mathf.Cos(a), 0f, Mathf.Sin(a));
            emit.position = at + radial * r;
            emit.velocity = radial * (0.25f + 0.35f * Random.value) * speed + Vector3.up * (0.35f + 0.5f * Random.value) * speed;
            emit.startSize = Mathf.Clamp(0.04f * width + 0.02f, 0.02f, 0.25f) * (0.6f + 0.8f * Random.value);
            emit.startLifetime = 0.5f + 0.25f * speed * Random.value;
            emit.startColor = new Color(0.92f, 0.96f, 1f, 0.75f);
            ps.Emit(emit, 1);
        }
    }

    /// <summary>One shared spray system: droplets under gravity that die at the end of their arc.</summary>
    static ParticleSystem Spray()
    {
        if (_spray != null) return _spray;
        var go = new GameObject("water spray");
        _spray = go.AddComponent<ParticleSystem>();
        var main = _spray.main;
        main.loop = false; main.playOnAwake = false; main.simulationSpace = ParticleSystemSimulationSpace.World;
        main.gravityModifier = 1f; main.maxParticles = 4000;
        var em = _spray.emission; em.enabled = false;
        var sh = _spray.shape; sh.enabled = false;
        var r = go.GetComponent<ParticleSystemRenderer>();
        var shader = Shader.Find("Universal Render Pipeline/Particles/Unlit") ?? Shader.Find("Particles/Standard Unlit") ?? Shader.Find("Sprites/Default");
        if (shader != null) r.sharedMaterial = new Material(shader);
        return _spray;
    }

    void OnDisable()
    {
        if (_press != null && WaterGrid.Active != null) WaterGrid.Active.RemoveBody(_press);
        _press = null;
    }
}
