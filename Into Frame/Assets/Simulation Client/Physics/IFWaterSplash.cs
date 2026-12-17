using UnityEngine;

/// <summary>
/// The spray a body throws up as it enters the water: as much as its energy pays for, leaving
/// far slower than the body came in, up and outward, and gone when it falls back. Only the
/// droplets: the surface's own answer is the body's push on it (IFBuoyancy, WaterRipples).
/// UNCOMPILED: written without Unity.
/// </summary>
[RequireComponent(typeof(Rigidbody))]
public class IFWaterSplash : MonoBehaviour
{
    [Tooltip("Entries slower than this make no spray (m/s).")]
    public float minSpeed = 1.2f;
    public float sprayGain = 1f;

    Rigidbody _rb;
    Collider _col;
    bool _wasWet;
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
            if (v >= minSpeed) Enter(new Vector3(foot.x, surfaceY, foot.z), v, Mathf.Max(b.size.x, b.size.z));
        }
        _wasWet = wet;
    }

    void Enter(Vector3 at, float speed, float width)
    {
        var ps = Spray();
        var emit = new ParticleSystem.EmitParams();
        // each particle stands for a clump of drops; their number goes with the energy of the entry
        float energy = 0.5f * _rb.mass * speed * speed;
        if (IFSound.Active != null) IFSound.Active.Splash(at, energy);
        int n = Mathf.Clamp(Mathf.RoundToInt(0.25f * energy * sprayGain), 0, 160);
        for (int i = 0; i < n; i++)
        {
            // most of the crown is slow, a little of it quick: 8 to 33 % of the entry's speed
            float a = Random.value * Mathf.PI * 2f, q = Random.value, rise = Random.Range(50f, 80f) * Mathf.Deg2Rad;
            float v = speed * (0.08f + 0.25f * q * q), up = v * Mathf.Sin(rise);
            Vector3 radial = new Vector3(Mathf.Cos(a), 0f, Mathf.Sin(a));
            emit.position = at + radial * (0.5f * width);
            emit.velocity = radial * (v * Mathf.Cos(rise)) + Vector3.up * up;
            emit.startSize = Random.Range(0.006f, 0.02f);
            emit.startLifetime = Mathf.Max(2f * up / Mathf.Abs(Physics.gravity.y), 0.05f);     // back at the surface
            emit.startColor = new Color(0.92f, 0.96f, 1f, Random.Range(0.3f, 0.6f));
            ps.Emit(emit, 1);
        }
    }

    /// <summary>One clump of drops thrown from a world point.</summary>
    public static void Drop(Vector3 at, Vector3 velocity, float size, float lastsS, float alpha)
    {
        var e = new ParticleSystem.EmitParams { position = at, velocity = velocity, startSize = size, startLifetime = Mathf.Max(lastsS, 0.05f),
                                                startColor = new Color(0.92f, 0.96f, 1f, alpha) };
        Spray().Emit(e, 1);
    }

    /// <summary>A cloud of broken water thrown from a world point: it spreads and thins as it goes.</summary>
    public static void Burst(Vector3 at, Vector3 velocity, float size, float lastsS, float alpha)
    {
        if (_burst == null)
        {
            _burst = Make("surf spray", 3000);
            var grow = _burst.sizeOverLifetime; grow.enabled = true;
            grow.size = new ParticleSystem.MinMaxCurve(1f, AnimationCurve.Linear(0f, 0.45f, 1f, 1f));
            var fade = _burst.colorOverLifetime; fade.enabled = true;
            var g = new Gradient();
            g.SetKeys(new[] { new GradientColorKey(Color.white, 0f), new GradientColorKey(Color.white, 1f) },
                      new[] { new GradientAlphaKey(1f, 0f), new GradientAlphaKey(0.8f, 0.5f), new GradientAlphaKey(0f, 1f) });
            fade.color = new ParticleSystem.MinMaxGradient(g);
        }
        var e = new ParticleSystem.EmitParams { position = at, velocity = velocity, startSize = size, startLifetime = Mathf.Max(lastsS, 0.1f), rotation = Random.Range(0f, 360f),
                                                startColor = new Color(0.95f, 0.97f, 1f, alpha) };
        _burst.Emit(e, 1);
    }
    static ParticleSystem _burst;

    /// <summary>One shared spray system: droplets under gravity that die at the end of their arc.</summary>
    static ParticleSystem Spray()
    {
        if (_spray == null) _spray = Make("water spray", 4000);
        return _spray;
    }

    static ParticleSystem Make(string name, int most)
    {
        var go = new GameObject(name);
        var made = go.AddComponent<ParticleSystem>();
        var main = made.main;
        main.loop = false; main.playOnAwake = false; main.simulationSpace = ParticleSystemSimulationSpace.World;
        main.gravityModifier = 1f; main.maxParticles = most;
        var em = made.emission; em.enabled = false;
        var sh = made.shape; sh.enabled = false;
        var r = go.GetComponent<ParticleSystemRenderer>();
        var shader = Shader.Find("Universal Render Pipeline/Particles/Unlit") ?? Shader.Find("Particles/Standard Unlit") ?? Shader.Find("Sprites/Default");
        if (shader != null)
        {
            // soft round drops, blended over the scene (the shader's default is an opaque square)
            const int size = 32;
            var dot = new Texture2D(size, size, TextureFormat.RGBA32, true) { name = "drop", wrapMode = TextureWrapMode.Clamp };
            for (int y = 0; y < size; y++)
                for (int x = 0; x < size; x++)
                {
                    float d = new Vector2(x + 0.5f - 0.5f * size, y + 0.5f - 0.5f * size).magnitude / (0.5f * size);
                    dot.SetPixel(x, y, new Color(1f, 1f, 1f, Mathf.SmoothStep(1f, 0f, d)));
                }
            dot.Apply();
            var m = new Material(shader) { name = name, mainTexture = dot, renderQueue = (int)UnityEngine.Rendering.RenderQueue.Transparent };
            m.SetOverrideTag("RenderType", "Transparent");
            m.SetFloat("_Surface", 1f);
            m.SetFloat("_SrcBlend", (float)UnityEngine.Rendering.BlendMode.SrcAlpha);
            m.SetFloat("_DstBlend", (float)UnityEngine.Rendering.BlendMode.OneMinusSrcAlpha);
            m.SetFloat("_ZWrite", 0f);
            m.EnableKeyword("_SURFACE_TYPE_TRANSPARENT");
            r.sharedMaterial = m;
        }
        return made;
    }
}
