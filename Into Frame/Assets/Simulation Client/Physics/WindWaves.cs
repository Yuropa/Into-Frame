using UnityEngine;

/// <summary>
/// The short waves the live wind raises on the scene's own water (server/physics/waves.py: the
/// basin is the fetch, so a river gets chop and not rollers), and the foam of breaking water.
/// The long waves of an open sea come in through WaterGrid instead. The waves are two repeating
/// tiles of 48 trains each with mip levels, so distant water is averaged and does not glitter;
/// each train keeps its own direction and runs on its own clock, and only its height follows the
/// wind, so turning or raising the wind never makes the pattern jump.
/// UNCOMPILED: written without Unity.
/// </summary>
public class WindWaves : MonoBehaviour
{
    public static WindWaves Active { get; private set; }
    const int N = 256, Trains = 48;
    const float G = 9.81f, FoamLastsS = 2.5f, SplitM = 1.6f;

    [Tooltip("Multiplies the height of the wind's waves (1 is the estimate).")]
    [Range(0f, 4f)] public float gain = 1f;
    public bool Ready => _cs != null && _tile[1] != null;

    /// <summary>Significant height (m) and peak period (s) of the sea a wind raises over a fetch (waves.py sea_state).</summary>
    public static void SeaState(float wind, float fetchM, out float hs, out float tp)
    {
        float u = Mathf.Max(wind, 0.1f), x = Mathf.Min(G * fetchM / (u * u), 2.2e4f);
        hs = 0.0016f * Mathf.Sqrt(x) * u * u / G;
        tp = u / (3.5f * G * Mathf.Pow(x, -0.33f));
    }

    WaterGrid _water;
    ComputeShader _cs;
    int _kTile, _kFoam;
    float _fetch, _wind = -1f;
    readonly float[] _size = { 41f, 17f };                    // metres a tile covers
    readonly RenderTexture[] _tile = new RenderTexture[2];
    readonly Vector4[][] _wave = { new Vector4[Trains], new Vector4[Trains] };
    readonly float[][] _share = { new float[Trains], new float[Trains] };     // the band each train stands for, d(ln f)
    RenderTexture _foamA, _foamB;
    Vector2 _blow;

    static readonly int IdA = Shader.PropertyToID("_IF_WavesA"), IdB = Shader.PropertyToID("_IF_WavesB"),
        IdP = Shader.PropertyToID("_IF_WavesP"), IdFoam = Shader.PropertyToID("_IF_FoamTex");

    public void Init(WaterGrid water, float wetAreaM2)
    {
        _water = water;
        _fetch = Mathf.Clamp(Mathf.Sqrt(Mathf.Max(wetAreaM2, 1f)), 10f, 2000f);
        _cs = SystemInfo.supportsComputeShaders ? Resources.Load<ComputeShader>("IntoFramePhysics/WindWaves") : null;
        if (_cs == null) { Debug.LogWarning("[WindWaves] Resources/IntoFramePhysics/WindWaves is missing or compute shaders are unavailable: the wind's waves stay painted"); return; }
        _kTile = _cs.FindKernel("Tile"); _kFoam = _cs.FindKernel("Foam");
        var rnd = new System.Random(7);
        for (int t = 0; t < 2; t++)
        {
            _tile[t] = new RenderTexture(N, N, 0, RenderTextureFormat.ARGBHalf, RenderTextureReadWrite.Linear)
            { name = "wind waves " + t, enableRandomWrite = true, useMipMap = true, autoGenerateMips = false, wrapMode = TextureWrapMode.Repeat, filterMode = FilterMode.Trilinear, anisoLevel = 8 };
            _tile[t].Create();
            // from the longest to the shortest the tile carries, in every direction, each a whole number of times across it
            float longest = t == 0 ? 12f : SplitM, shortest = t == 0 ? SplitM : 0.22f, step = Mathf.Log(longest / shortest) / Trains;
            for (int i = 0; i < Trains; i++)
            {
                float lam = longest * Mathf.Exp(-step * (i + 0.5f)), a = (i * 0.381966f + 0.1f * (float)rnd.NextDouble()) * 2f * Mathf.PI, k0 = _size[t] / lam;
                var m = new Vector2(Mathf.Round(k0 * Mathf.Cos(a)), Mathf.Round(k0 * Mathf.Sin(a)));
                if (m == Vector2.zero) m.x = 1f;
                m *= 2f * Mathf.PI / _size[t];
                _wave[t][i] = new Vector4(m.x, m.y, 0f, (float)rnd.NextDouble() * 2f * Mathf.PI);
                _share[t][i] = 0.5f * step;                   // f goes as 1 / sqrt(length)
            }
        }
        _foamA = WindGrid.MakeRT(water.Size, "foam A"); _foamB = WindGrid.MakeRT(water.Size, "foam B");
        Active = this;
    }

    void Update()
    {
        if (!Ready || _water == null) return;
        bool on = _water.simulate && _water.Ready;
        Shader.SetGlobalVector(IdP, new Vector4(1f / _size[0], 1f / _size[1], on ? 1f : 0f, on && _water.HasShore ? 1f : 0f));
        if (!on) return;
        float dt = Mathf.Min(Time.deltaTime, 0.1f);
        var wind = WindGrid.Active;
        float u = wind != null ? wind.BaseSpeed : 2f;
        Vector2 d = wind != null ? wind.Direction() : Vector2.right;
        // the sea takes a while to get up, and the first moment finds it as the wind has made it
        float ease = _wind < 0f ? 1f : 1f - Mathf.Exp(-dt / 4f);
        _wind = Mathf.Lerp(Mathf.Max(_wind, 0f), u, ease);
        _blow = Vector2.Lerp(_blow, d, ease);
        SeaState(_wind, _fetch, out float hs, out float tp);
        hs *= gain;
        float fp = 1f / Mathf.Max(tp, 0.2f);
        for (int t = 0; t < 2; t++)
        {
            for (int i = 0; i < Trains; i++)
            {
                Vector4 w = _wave[t][i];
                float k = Mathf.Sqrt(w.x * w.x + w.y * w.y), om = Mathf.Sqrt(G * k + 7.3e-5f * k * k * k), f = om / (2f * Mathf.PI), r = fp / f;
                // Pierson-Moskowitz's shape about the peak, f S(f) / m0, spread about the wind as cos^4 of half the angle;
                // the mean of that over all directions is 3/8
                float shape = 5f * r * r * r * r * Mathf.Exp(-1.25f * r * r * r * r);
                float c = (w.x * _blow.x + w.y * _blow.y) / k, spread = 0.25f * (1f + c) * (1f + c) / 0.375f;
                w.z = Mathf.Sqrt(2f * hs * hs / 16f * shape * spread * _share[t][i]);
                w.w = Mathf.Repeat(w.w + om * dt, 2f * Mathf.PI);
                _wave[t][i] = w;
            }
            _cs.SetVectorArray("_Wave", _wave[t]);
            _cs.SetFloat("_Cell", _size[t] / N);
            _cs.SetTexture(_kTile, "_Out", _tile[t]);
            _cs.Dispatch(_kTile, N / 8, N / 8, 1);
            _tile[t].GenerateMips();
        }
        Shader.SetGlobalTexture(IdA, _tile[0]); Shader.SetGlobalTexture(IdB, _tile[1]);

        _cs.SetVector("_FoamP", new Vector4(Mathf.Max(dt, 1e-3f), _water.LevelGL, _water.Size - 1, FoamLastsS));
        _cs.SetTexture(_kFoam, "_Water", _water.SurfaceTexture); _cs.SetTexture(_kFoam, "_Bed", _water.StaticTexture);
        _cs.SetTexture(_kFoam, "_FoamIn", _foamA); _cs.SetTexture(_kFoam, "_Out", _foamB);
        int g = Mathf.CeilToInt(_water.Size / 8f);
        _cs.Dispatch(_kFoam, g, g, 1);
        (_foamA, _foamB) = (_foamB, _foamA);
        Shader.SetGlobalTexture(IdFoam, _foamA);
    }

    void OnDestroy()
    {
        if (Active == this) { Active = null; Shader.SetGlobalVector(IdP, Vector4.zero); }
        foreach (var rt in new[] { _tile[0], _tile[1], _foamA, _foamB })
            if (rt != null) { rt.Release(); Destroy(rt); }
    }
}
