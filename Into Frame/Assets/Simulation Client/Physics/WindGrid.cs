using System;
using System.Collections.Generic;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// The scene's wind as a field: a 2D velocity grid at 10 m above the ground with a log height
/// profile on top, gusts that travel downwind, wakes behind buildings and rock and slower air
/// through tree crowns -- and, per kind of plant, how it leans where it stands (one damped
/// oscillator per cell, a skeleton's first bending mode). Runs Resources/IntoFramePhysics/
/// WindSim.compute, the same steps as server/physics/wind.py (docs/viewer/FORMAT.md "physics").
///
/// Shaders read it through globals (Shaders/Bundle/PhysicsCommon.hlsl): _IF_WindTex (xy
/// velocity in the bundle's GL frame, z speed), _IF_SwayTex (array, a slice per kind: xy lean
/// in radians), _IF_WindRect (x0, z0, 1 / size, on). Physics reads it on the CPU through
/// SampleVelocity (a readback one frame old). Created by BundlePhysics; not added by hand.
/// </summary>
public class WindGrid : MonoBehaviour
{
    public static WindGrid Active { get; private set; }

    [Header("Live controls")]
    [Tooltip("Multiplies the scene's base wind speed. 1 = as the bundle says; try 3-5 to see gusts cross the scene.")]
    [Range(0f, 10f)] public float speedScale = 1f;
    [Tooltip("Multiplies the gusts' share of the speed.")]
    [Range(0f, 3f)] public float gustScale = 1f;
    [Tooltip("Degrees added to the wind's direction (around Y).")]
    public float directionOffsetDeg = 0f;
    [Tooltip("Multiplies how far plants lean in the field.")]
    [Range(0f, 5f)] public float swayGain = 1f;
    [Tooltip("Off: the grid stops and shaders fall back to the analytic sway.")]
    public bool simulate = true;

    public int Size => _n;
    public float CellSize => _dx;
    public Vector2 OriginGL => _origin;
    public float BaseSpeed => _speed * speedScale;
    public RenderTexture VelocityTexture => _velA;
    public RenderTexture SwayTexture => _swayA;
    public bool Ready => _cs != null && _velA != null;
    public float SimTime => _time;
    public int SliceCount => _sliceCount;

    int _n, _jacobi, _edgeCells, _sliceCount;
    float _sizeM, _dx, _dt, _speed, _gustiness, _gustScaleM, _turn, _zRef, _z0, _profileMax, _jsonGain = 1f;
    Vector2 _origin, _dir;
    readonly Vector4[] _phases = new Vector4[3];
    // Layers of the sway texture: 0..S-1 each kind's trunk mode, S..2S-1 its crown (plant.py).
    readonly Vector4[] _slices = new Vector4[32], _slicesB = new Vector4[32];
    readonly Vector4[] _crownA = new Vector4[16], _crownB = new Vector4[16];
    readonly float[] _sliceAmp = new float[16], _sliceWind = new float[16];
    ComputeShader _cs;
    int _kForce, _kAdvect, _kDiv, _kJacobi, _kProject, _kSway, _kClear;
    RenderTexture _velA, _velB, _pressA, _pressB, _div, _swayA, _swayB;
    Texture2D _static, _curve;      // _curve: per sway layer, its wind curve (WindSim.compute _SwayCurve)
    float[] _solid, _ground, _cpuVel;
    bool _readbackPending, _reset = true;
    float _time, _acc;
    Transform _root;

    static readonly int IdWindTex = Shader.PropertyToID("_IF_WindTex"), IdSwayTex = Shader.PropertyToID("_IF_SwayTex"),
        IdWindRect = Shader.PropertyToID("_IF_WindRect"), IdPhysSway = Shader.PropertyToID("_IF_PhysSway"),
        IdCrownA = Shader.PropertyToID("_IF_SliceCrown"), IdCrownB = Shader.PropertyToID("_IF_SliceCrownB"),
        IdLiveWind = Shader.PropertyToID("_IF_LiveWind"), IdWindTexel = Shader.PropertyToID("_IF_WindTexel"),
        IdClouds = Shader.PropertyToID("_IF_Clouds"), IdTravel = Shader.PropertyToID("_IF_WindTravel");
    float _travel;                                      // metres the wind has blown, so a change of speed makes no jump
    const float CloudHeightM = 1200f, WindAloft = 2f;   // fair-weather cloud; the wind up there against 10 m's
    Vector2 _aloft;                                     // Unity x, z; turns slowly, as a sky does
    float _cloudPhase = 0.5f;                           // 0.5: the sky as photographed

    [Tooltip("Multiplies how far the boughs (the crown level) swing. 1 is the physical estimate, which is subtle below 5 m/s.")]
    [Range(0f, 8f)] public float crownGain = 1f;
    [Tooltip("Multiplies the leaves' flutter.")]
    [Range(0f, 8f)] public float flutterGain = 1f;

    /// <summary>wind: physics.json's "wind"; slices: its sway.slices; bin: the grid file's bytes.</summary>
    public bool Init(object wind, List<object> slices, float jsonGain, byte[] bin, Transform root)
    {
        _root = root;
        _n = BundleJson.I(wind, "n", 128);
        _sizeM = BundleJson.F(wind, "size_m", 200f);
        _dx = _sizeM / _n;
        _dt = Mathf.Max(BundleJson.F(wind, "dt", 1f / 30f), 1e-3f);
        var o = BundleJson.Floats(wind, "origin") ?? new float[] { -_sizeM / 2f, -_sizeM / 2f };
        _origin = new Vector2(o[0], o[1]);
        var d = BundleJson.Floats(wind, "dir") ?? new float[] { 1f, 0f };
        _dir = new Vector2(d[0], d[1]).normalized;
        if (_dir.sqrMagnitude < 0.5f) _dir = Vector2.right;
        _speed = BundleJson.F(wind, "speed_ms", 3f);
        _gustiness = BundleJson.F(wind, "gustiness", 0.4f);
        _gustScaleM = BundleJson.F(wind, "gust_scale_m", 40f);
        _turn = BundleJson.F(wind, "turn_rad", 0.25f);
        _jacobi = Mathf.Max(2, BundleJson.I(wind, "jacobi", 40) / 2 * 2);    // even: the result ends in _pressA
        _edgeCells = Mathf.Max(1, BundleJson.I(wind, "edge_cells", 6));
        _zRef = BundleJson.F(wind, "z_ref_m", 10f);
        _z0 = BundleJson.F(wind, "z0_m", 0.05f);
        _profileMax = BundleJson.F(wind, "profile_max", 1.6f);
        _jsonGain = jsonGain;
        float tau = BundleJson.F(wind, "tau_s", 4f), edgeTau = BundleJson.F(wind, "edge_tau_s", 0.4f);
        var ph = BundleJson.Arr(wind, "phases");
        for (int k = 0; k < 3; k++)
        {
            var row = ph != null && k < ph.Count ? BundleJson.Floats(ph[k], null) : null;
            _phases[k] = row != null && row.Length >= 4 ? new Vector4(row[0], row[1], row[2], row[3]) : new Vector4(k, 2f * k, 3f * k, k == 0 ? 1f : 0f);
        }

        int cells = _n * _n;
        if (bin == null || bin.Length < cells * 3 * 4)
        {
            Debug.LogWarning($"[WindGrid] the wind grid file is missing or short ({(bin == null ? 0 : bin.Length)} bytes for {_n}x{_n}x3 floats); no obstacles");
            bin = new byte[cells * 3 * 4];
        }
        _solid = new float[cells]; _ground = new float[cells];
        var drag = new float[cells];
        Buffer.BlockCopy(bin, 0, _solid, 0, cells * 4);
        Buffer.BlockCopy(bin, cells * 4, drag, 0, cells * 4);
        Buffer.BlockCopy(bin, cells * 8, _ground, 0, cells * 4);
        var px = new float[cells * 4];
        float rEdge = 1f - Mathf.Exp(-_dt / Mathf.Max(edgeTau, 1e-3f)), rIn = 1f - Mathf.Exp(-_dt / Mathf.Max(tau, 1e-3f));
        for (int iz = 0; iz < _n; iz++)
            for (int ix = 0; ix < _n; ix++)
            {
                int i = iz * _n + ix;
                int e = Mathf.Min(Mathf.Min(ix, _n - 1 - ix), Mathf.Min(iz, _n - 1 - iz));
                float edge = Mathf.Clamp01(1f - e / (float)_edgeCells);
                px[i * 4] = Mathf.Clamp01(_solid[i]);
                px[i * 4 + 1] = Mathf.Max(drag[i], 0f);
                px[i * 4 + 2] = _ground[i];
                px[i * 4 + 3] = rEdge * edge + rIn * (1f - edge);
            }
        _static = new Texture2D(_n, _n, TextureFormat.RGBAFloat, false, true) { name = "wind static", filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp };
        _static.SetPixelData(px, 0);
        _static.Apply(false, false);

        _sliceCount = slices != null ? Mathf.Min(slices.Count, 16) : 0;
        for (int i = 0; i < _sliceCount; i++)
        {
            _sliceAmp[i] = BundleJson.F(slices[i], "ampRad", 0.03f);
            _sliceWind[i] = Mathf.Max(BundleJson.F(slices[i], "windMs", 3f), 0.1f);
            _slices[i] = new Vector4(2f * Mathf.PI * Mathf.Max(BundleJson.F(slices[i], "freqHz", 0.5f), 0.01f),
                                     Mathf.Clamp(BundleJson.F(slices[i], "dampingRatio", 0.15f), 0.02f, 1.5f),
                                     _sliceAmp[i] / (_sliceWind[i] * _sliceWind[i]), 0.9f);
            // The crown level of this kind (absent in a bundle written before it: all zero,
            // and the shader keeps the single-mode sway).
            float cHz = BundleJson.F(slices[i], "crownFreqHz", 0f), cAmp = BundleJson.F(slices[i], "crownAmpRad", 0f);
            float cWind = Mathf.Max(BundleJson.F(slices[i], "crownWindMs", 5f), 0.1f);
            float cLen = BundleJson.F(slices[i], "crownLenM", 0f);
            bool crown = cHz > 0f && cAmp > 0f && cLen > 0f;
            int j = _sliceCount + i;
            _slices[j] = crown
                ? new Vector4(2f * Mathf.PI * cHz, Mathf.Clamp(BundleJson.F(slices[i], "crownDampingRatio", 0.15f), 0.02f, 1.5f),
                              cAmp / (cWind * cWind), 0.9f)
                : new Vector4(1f, 1f, 0f, 0f);
            // plant.py upwind_cells: a crowned plant reads the wind a crown's radius and a cell upwind
            float up = crown ? Mathf.Clamp(Mathf.Max(BundleJson.F(slices[i], "crownRadiusM", 0f), 0f) / Mathf.Max(_dx, 1e-3f) + 1f, 1f, 4f) : 0f;
            _slicesB[i] = new Vector4(0f, 0f, up, 0f);
            _slicesB[j] = crown ? new Vector4(Mathf.Clamp(BundleJson.F(slices[i], "turbulence", 0.25f), 0.01f, 0.6f), cHz, up, 0f) : Vector4.zero;
            float fAmp = BundleJson.F(slices[i], "flutterAmpM", 0f);
            // flutter per (m/s)^1.5: its amplitude is given at 5 m/s (plant.py REF_WIND)
            _crownA[i] = new Vector4(Mathf.Clamp01(BundleJson.F(slices[i], "crownBase", 0.5f)),
                                     Mathf.Max(BundleJson.F(slices[i], "crownRadiusM", 0.25f), 0.02f),
                                     fAmp / Mathf.Pow(5f, 1.5f), Mathf.Max(BundleJson.F(slices[i], "flutterHz", 3f), 0.1f));
            _crownB[i] = new Vector4(crown ? cLen : 0f, crown ? 1f : 0f, fAmp > 0f ? 1f : 0f, 0f);
        }
        BuildCurves(slices);

        _cs = SystemInfo.supportsComputeShaders ? Resources.Load<ComputeShader>("IntoFramePhysics/WindSim") : null;
        if (_cs == null)
        {
            Debug.LogWarning("[WindGrid] compute shaders are unavailable or Resources/IntoFramePhysics/WindSim is missing: " +
                             "the wind falls back to the analytic gusts (physics still gets a wind, plants keep the old sway)");
            Active = this;
            return false;
        }
        _kForce = _cs.FindKernel("Force"); _kAdvect = _cs.FindKernel("Advect"); _kDiv = _cs.FindKernel("Divergence");
        _kJacobi = _cs.FindKernel("Jacobi"); _kProject = _cs.FindKernel("Project"); _kSway = _cs.FindKernel("Sway");
        _kClear = _cs.FindKernel("Clear");
        _velA = MakeRT(_n, "wind velocity A"); _velB = MakeRT(_n, "wind velocity B");
        _pressA = MakeRT(_n, "wind pressure A", 0, FilterMode.Point); _pressB = MakeRT(_n, "wind pressure B", 0, FilterMode.Point);
        _div = MakeRT(_n, "wind divergence", 0, FilterMode.Point);
        if (_sliceCount > 0) { _swayA = MakeRT(_n, "sway A", 2 * _sliceCount); _swayB = MakeRT(_n, "sway B", 2 * _sliceCount); }
        _cpuVel = null;
        _reset = true;
        _time = 0f; _acc = 0f;
        Active = this;
        return true;
    }

    public const int MaxCurve = 8;

    /// <summary>The slices' wind curves (sway.slices[].windCurve: "ms", "stiffness", "damping", rising
    /// speeds; written by server/physics/bundle.py from a wind ladder) as a small float texture, a row
    /// per sway layer (a kind's trunk and its crown share one curve), and the breakpoint count in
    /// _SliceB.w. A slice without one keeps the plain v^2 law. Sampled with Load only.</summary>
    void BuildCurves(List<object> slices)
    {
        int rows = Mathf.Max(2 * _sliceCount, 1);
        var px = new float[MaxCurve * rows * 4];
        for (int i = 0; i < _sliceCount; i++)
        {
            int n = ReadCurve(BundleJson.Obj(slices[i], "windCurve"), out var ms, out var k, out var z);
            _slicesB[i].w = n; _slicesB[_sliceCount + i].w = n;
            for (int r = 0; r < 2; r++)
            {
                int row = r == 0 ? i : _sliceCount + i;
                for (int j = 0; j < n; j++)
                {
                    int o = (row * MaxCurve + j) * 4;
                    px[o] = ms[j]; px[o + 1] = k[j]; px[o + 2] = z[j];
                }
            }
        }
        if (_curve != null) Destroy(_curve);
        _curve = new Texture2D(MaxCurve, rows, TextureFormat.RGBAFloat, false, true) { name = "sway wind curves", filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp };
        _curve.SetPixelData(px, 0);
        _curve.Apply(false, false);
    }

    /// <summary>A wind curve's breakpoints (at most MaxCurve, speeds rising, values clamped); 0 when absent
    /// or malformed. Also used by SkeletonSim and IFPlantBreak.</summary>
    public static int ReadCurve(object curve, out float[] ms, out float[] k, out float[] z)
    {
        ms = BundleJson.Floats(curve, "ms"); k = BundleJson.Floats(curve, "stiffness"); z = BundleJson.Floats(curve, "damping");
        if (ms == null || k == null || ms.Length == 0 || k.Length != ms.Length) { ms = k = z = null; return 0; }
        int n = Mathf.Min(ms.Length, MaxCurve);
        var m2 = new float[n]; var k2 = new float[n]; var z2 = new float[n];
        for (int j = 0; j < n; j++)
        {
            m2[j] = j > 0 ? Mathf.Max(ms[j], m2[j - 1] + 1e-3f) : Mathf.Max(ms[j], 0f);
            k2[j] = Mathf.Clamp(k[j], 0.05f, 20f);
            z2[j] = z != null && j < z.Length ? Mathf.Clamp(z[j], 0.05f, 20f) : 1f;
        }
        ms = m2; k = k2; z = z2;
        return n;
    }

    /// <summary>(stiffness x, damping x) at wind speed sp: WindSim.compute CurveAt on the CPU.</summary>
    public static Vector2 CurveAt(float[] ms, float[] k, float[] z, int n, float sp)
    {
        if (n < 1) return Vector2.one;
        if (sp <= ms[0] || n == 1) return new Vector2(k[0], z[0]);
        for (int j = 1; j < n; j++)
            if (sp <= ms[j])
            {
                float t = Mathf.Clamp01((sp - ms[j - 1]) / Mathf.Max(ms[j] - ms[j - 1], 1e-4f));
                return new Vector2(Mathf.Lerp(k[j - 1], k[j], t), Mathf.Lerp(z[j - 1], z[j], t));
            }
        return new Vector2(k[n - 1], z[n - 1]);
    }

    public static RenderTexture MakeRT(int n, string name, int slices = 0, FilterMode filter = FilterMode.Bilinear)
    {
        var d = new RenderTextureDescriptor(n, n, RenderTextureFormat.ARGBFloat, 0)
        {
            enableRandomWrite = true, sRGB = false, msaaSamples = 1, useMipMap = false, autoGenerateMips = false,
        };
        if (slices > 0) { d.dimension = TextureDimension.Tex2DArray; d.volumeDepth = slices; }
        var rt = new RenderTexture(d) { name = name, filterMode = filter, wrapMode = TextureWrapMode.Clamp };
        rt.Create();
        return rt;
    }

    public Vector2 Direction()
    {
        if (Mathf.Abs(directionOffsetDeg) < 1e-4f) return _dir;
        float a = directionOffsetDeg * Mathf.Deg2Rad;
        // GL frame, turning from +x toward +z
        return new Vector2(_dir.x * Mathf.Cos(a) - _dir.y * Mathf.Sin(a), _dir.x * Mathf.Sin(a) + _dir.y * Mathf.Cos(a));
    }

    void Update()
    {
        if (_root == null) return;
        bool on = simulate && Ready;
        Shader.SetGlobalVector(IdWindRect, new Vector4(_origin.x, _origin.y, 1f / _sizeM, on ? 1f : 0f));
        Vector2 blowing = Direction();
        Shader.SetGlobalVector(IdLiveWind, new Vector4(blowing.x, blowing.y, BaseSpeed, 1f));
        _travel += Time.deltaTime * BaseSpeed;
        Shader.SetGlobalFloat(IdTravel, _travel);
        // the clouds (Sky.shader): which way they go, and how far through a stretch of 0.25 of their height
        Vector2 up = new Vector2(-blowing.x, blowing.y);
        _aloft = _aloft == Vector2.zero ? up : Vector2.Lerp(_aloft, up, 1f - Mathf.Exp(-Time.deltaTime / 4f));
        _cloudPhase = Mathf.Repeat(_cloudPhase + Time.deltaTime * WindAloft * BaseSpeed / CloudHeightM / 0.25f, 1f);
        Shader.SetGlobalVector(IdClouds, new Vector4(_aloft.x, _aloft.y, _cloudPhase, 1f));
        // z: the number of slices, which is also the layer offset of a slice's crown; w: the crown's gain
        Shader.SetGlobalVector(IdPhysSway, new Vector4(swayGain * _jsonGain, Mathf.Max(BaseSpeed, 0.1f), _sliceCount, crownGain * _jsonGain));
        Shader.SetGlobalFloat(IdWindTexel, 1f / Mathf.Max(_n, 1));
        if (_sliceCount > 0)
        {
            for (int i = 0; i < 16; i++) _crownB[i].w = flutterGain;
            Shader.SetGlobalVectorArray(IdCrownA, _crownA);
            Shader.SetGlobalVectorArray(IdCrownB, _crownB);
        }
        if (!on) { _time += Time.deltaTime; return; }
        _acc = Mathf.Min(_acc + Time.deltaTime, 4f * _dt);       // at most four wind steps a frame
        while (_acc >= _dt) { StepOnce(); _acc -= _dt; }
        Shader.SetGlobalTexture(IdWindTex, _velA);
        if (_swayA != null) Shader.SetGlobalTexture(IdSwayTex, _swayA);
        if (!_readbackPending)
        {
            _readbackPending = true;
            AsyncGPUReadback.Request(_velA, 0, TextureFormat.RGBAFloat, OnReadback);
        }
    }

    void OnReadback(AsyncGPUReadbackRequest req)
    {
        _readbackPending = false;
        if (req.hasError || this == null) return;
        NativeArray<float> data = req.GetData<float>();
        if (_cpuVel == null || _cpuVel.Length != data.Length) _cpuVel = new float[data.Length];
        data.CopyTo(_cpuVel);
    }

    void StepOnce()
    {
        Vector2 dir = Direction();
        _cs.SetInt("_N", _n);
        _cs.SetFloat("_Dx", _dx);
        _cs.SetFloat("_Dt", _dt);
        _cs.SetFloat("_Time", _time);
        _cs.SetFloat("_Reset", _reset ? 1f : 0f);
        _cs.SetVector("_Origin", new Vector4(_origin.x, _origin.y, 0f, 0f));
        _cs.SetVector("_Wind", new Vector4(dir.x, dir.y, _speed * speedScale, Mathf.Clamp01(_gustiness * gustScale)));
        _cs.SetVector("_Gust", new Vector4(_gustScaleM, _turn, 0f, 0f));
        _cs.SetVectorArray("_Phases", _phases);
        int g = Mathf.CeilToInt(_n / 8f);

        _cs.SetTexture(_kForce, "_Static", _static); _cs.SetTexture(_kForce, "_VelIn", _velA); _cs.SetTexture(_kForce, "_VelOut", _velB);
        _cs.Dispatch(_kForce, g, g, 1);
        _cs.SetTexture(_kAdvect, "_Static", _static); _cs.SetTexture(_kAdvect, "_VelIn", _velB); _cs.SetTexture(_kAdvect, "_VelOut", _velA);
        _cs.Dispatch(_kAdvect, g, g, 1);
        _cs.SetTexture(_kDiv, "_Static", _static);       // the gust pattern's divergence is left in free cells only
        _cs.SetTexture(_kDiv, "_VelIn", _velA); _cs.SetTexture(_kDiv, "_Scalar", _div);
        _cs.Dispatch(_kDiv, g, g, 1);
        _cs.SetTexture(_kClear, "_PressOut", _pressA);
        _cs.Dispatch(_kClear, g, g, 1);
        _cs.SetTexture(_kJacobi, "_Static", _static); _cs.SetTexture(_kJacobi, "_ScalarIn", _div);
        for (int i = 0; i < _jacobi; i++)
        {
            bool even = (i & 1) == 0;
            _cs.SetTexture(_kJacobi, "_PressIn", even ? _pressA : _pressB);
            _cs.SetTexture(_kJacobi, "_PressOut", even ? _pressB : _pressA);
            _cs.Dispatch(_kJacobi, g, g, 1);
        }
        _cs.SetTexture(_kProject, "_Static", _static); _cs.SetTexture(_kProject, "_VelIn", _velA);
        _cs.SetTexture(_kProject, "_PressIn", _pressA); _cs.SetTexture(_kProject, "_VelOut", _velB);
        _cs.Dispatch(_kProject, g, g, 1);
        (_velA, _velB) = (_velB, _velA);

        if (_swayA != null)
        {
            const int sub = 2;
            _cs.SetFloat("_SwayDt", _dt / sub);
            _cs.SetVectorArray("_Slice", _slices);
            _cs.SetVectorArray("_SliceB", _slicesB);
            _cs.SetTexture(_kSway, "_VelIn", _velA);
            _cs.SetTexture(_kSway, "_SwayCurve", _curve);
            for (int i = 0; i < sub; i++)
            {
                _cs.SetFloat("_SwayTime", _time + i * _dt / sub);
                _cs.SetTexture(_kSway, "_SwayIn", _swayA); _cs.SetTexture(_kSway, "_SwayOut", _swayB);
                _cs.Dispatch(_kSway, g, g, 2 * _sliceCount);
                (_swayA, _swayB) = (_swayB, _swayA);
            }
        }
        _time += _dt;
        _reset = false;
    }

    // ── the wind on the CPU ────────────────────────────────────────────────────
    // wind.py WindField.target_at: the base wind x the travelling gusts (the field's own forcing).
    Vector2 TargetGL(Vector2 xz, float t)
    {
        Vector2 d = Direction();
        float speedBase = _speed * speedScale, gustiness = Mathf.Clamp01(_gustiness * gustScale);
        float s = Vector2.Dot(xz, d) - speedBase * t;
        float c = -xz.x * d.y + xz.y * d.x;
        float gg = 0f, turn = 0f;
        for (int k = 0; k < 3; k++)
        {
            float lam = _gustScaleM / Mathf.Pow(1f + 0.9f * k, 1.5f);
            Vector4 ph = _phases[k];
            gg += ph.w * Mathf.Sin(2f * Mathf.PI * s / lam + ph.x) * Mathf.Cos(2f * Mathf.PI * c / (2.3f * lam) + ph.y);
            turn += ph.w * Mathf.Sin(2f * Mathf.PI * s / (1.7f * lam) + ph.z) * Mathf.Sin(2f * Mathf.PI * c / (2.3f * lam) + ph.y);
        }
        float speed = speedBase * Mathf.Max(1f + gustiness * gg * 1.6f, 0.1f);
        float ang = _turn * gustiness * turn * 1.6f;
        float ca = Mathf.Cos(ang), sa = Mathf.Sin(ang);
        return speed * new Vector2(d.x * ca - d.y * sa, d.x * sa + d.y * ca);
    }

    public Vector2 WorldToGL(Vector3 world)
    {
        Vector3 p = world - (_root != null ? _root.position : Vector3.zero);
        return new Vector2(-p.x, p.z);
    }

    float Bilinear(float[] a, int stride, int channel, float fx, float fz)
    {
        fx = Mathf.Clamp(fx, 0f, _n - 1f); fz = Mathf.Clamp(fz, 0f, _n - 1f);
        int x0 = Mathf.Min((int)fx, _n - 2), z0 = Mathf.Min((int)fz, _n - 2);
        float tx = fx - x0, tz = fz - z0;
        float v00 = a[(z0 * _n + x0) * stride + channel], v10 = a[(z0 * _n + x0 + 1) * stride + channel];
        float v01 = a[((z0 + 1) * _n + x0) * stride + channel], v11 = a[((z0 + 1) * _n + x0 + 1) * stride + channel];
        return Mathf.Lerp(Mathf.Lerp(v00, v10, tx), Mathf.Lerp(v01, v11, tx), tz);
    }

    /// <summary>The wind at the reference height over a point, in the bundle's GL frame (x, z).</summary>
    public Vector2 SampleReferenceGL(Vector2 xz)
    {
        if (_cpuVel == null || !simulate) return TargetGL(xz, _time);
        float fx = (xz.x - _origin.x) / _dx - 0.5f, fz = (xz.y - _origin.y) / _dx - 0.5f;
        return new Vector2(Bilinear(_cpuVel, 4, 0, fx, fz), Bilinear(_cpuVel, 4, 1, fx, fz));
    }

    /// <summary>The ground's height (Unity world y) under a world point, as the grid knows it.</summary>
    public float GroundY(Vector3 world)
    {
        Vector2 xz = WorldToGL(world);
        float fx = (xz.x - _origin.x) / _dx - 0.5f, fz = (xz.y - _origin.y) / _dx - 0.5f;
        return Bilinear(_ground, 1, 0, fx, fz) + (_root != null ? _root.position.y : 0f);
    }

    /// <summary>wind.py log_profile: the share of the reference wind h metres above the ground.</summary>
    public float Profile(float h)
    {
        h = Mathf.Max(h, 0f);
        return Mathf.Min(Mathf.Log((h + _z0) / _z0) / Mathf.Log((_zRef + _z0) / _z0), _profileMax);
    }

    /// <summary>The wind at a world point (m/s, Unity world frame): the cell's velocity at the
    /// reference height times the height profile. The grid is a frame old (GPU readback);
    /// before the first readback, and with the simulation off, it is the forcing itself.</summary>
    public Vector3 SampleVelocity(Vector3 world, bool heightProfile = true)
    {
        Vector2 u = SampleReferenceGL(WorldToGL(world));
        float k = heightProfile ? Profile(world.y - GroundY(world)) : 1f;
        return new Vector3(-u.x * k, 0f, u.y * k);
    }

    public bool IsSolid(Vector3 world)
    {
        Vector2 xz = WorldToGL(world);
        int ix = Mathf.Clamp((int)((xz.x - _origin.x) / _dx), 0, _n - 1), iz = Mathf.Clamp((int)((xz.y - _origin.y) / _dx), 0, _n - 1);
        return _solid[iz * _n + ix] > 0.5f;
    }

    void OnDestroy()
    {
        if (Active == this)
        {
            Active = null;
            Shader.SetGlobalVector(IdWindRect, Vector4.zero);
            Shader.SetGlobalVector(IdLiveWind, Vector4.zero);
            Shader.SetGlobalVector(IdClouds, Vector4.zero);
        }
        foreach (var rt in new[] { _velA, _velB, _pressA, _pressB, _div, _swayA, _swayB })
            if (rt != null) { rt.Release(); Destroy(rt); }
        if (_static != null) Destroy(_static);
        if (_curve != null) Destroy(_curve);
    }
}
