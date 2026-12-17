using System;
using System.Collections.Generic;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// The scene's water as a height field: shallow water by virtual pipes on a 2D grid, with the
/// wind's stress, an open edge where waves leave (and a sea's swell comes in), a river's
/// current carrying the ripples, and floating bodies that press on the water under them and
/// are lifted by it (heave, pitch, roll; a moving one leaves a wake). Runs Resources/
/// IntoFramePhysics/WaterSim.compute, the same steps as server/physics/water.py
/// (docs/viewer/FORMAT.md "physics").
///
/// Shaders read _IF_WaterTex (r: the surface over its rest level in metres, g: depth, ba: velocity)
/// and _IF_WaterRect (x0, z0, 1 / size, on) -- Shaders/Bundle/PhysicsCommon.hlsl. The bodies
/// are stepped on the CPU from a readback of that texture (one frame old). Created by
/// BundlePhysics; not added by hand.
/// </summary>
public class WaterGrid : MonoBehaviour
{
    public const float RhoW = 1000f, G = 9.81f, RhoAir = 1.225f;
    public const int MaxBodies = 8;

    public static WaterGrid Active { get; private set; }

    public class Body
    {
        public int mover = -1;              // index into the bundle's movers; -1: a free rigid body
        public string key;
        public float length = 10f, beam = 3f, mass = 5000f, height = 2f, dampingRatio = 0.35f;
        public float headingOffsetRad;      // heading = the mover's yaw - this
        public bool underway;
        // pose, GL frame
        public float x, z, yaw;             // forward = (sin yaw, cos yaw)
        public float y, vy, pitch, roll, wp, wr;
        public bool posed, simulated = true;   // simulated false: a free rigid body, Unity integrates it
        public float head;                  // its weight as a head of water on its footprint (m)
        // over the water (IFBoat): velocity (GL x, z) and turning rate; what it does to the lean (N m)
        public bool sailed;
        public float vx, vz, r, heel;
        public float slopeAlong, slopeAcross;   // the water's slope under the hull
        public float Area => length * beam;
        public float Draft => mass / (RhoW * Mathf.Max(Area, 1e-3f));
    }

    [Header("Live controls")]
    [Tooltip("Off: the grid stops; the water keeps its analytic surface.")]
    public bool simulate = true;
    [Tooltip("Multiplies the height the water's mesh is moved by (1 = metres as simulated).")]
    [Range(0f, 5f)] public float displacement = 1f;
    [Tooltip("Multiplies the sea's incoming swell.")]
    [Range(0f, 4f)] public float swellScale = 1f;
    [Tooltip("Multiplies the wind's push on the water.")]
    [Range(0f, 10f)] public float windScale = 1f;

    public int Size => _n;
    public float CellSize => _dx;
    public Vector2 OriginGL => _origin;
    public float LevelGL => _level;
    public RenderTexture SurfaceTexture => _surface;
    public Texture StaticTexture => _static;
    public bool Ready => _cs != null && _surface != null;
    public readonly List<Body> bodies = new List<Body>();

    int _n, _substeps;
    float _sizeM, _dx, _dt, _level, _depthCap, _damp, _spongeTau, _windDrag, _windGain, _swellAmp, _swellPeriod, _swellTau;
    Vector2 _origin, _swellDir;
    bool _sea;
    // the sea's edge: the bundle's swell and the live wind's waves (server/physics/waves.py TRAINS)
    const float WarmS = 45f;
    const float OpenFetchM = 20000f, EdgeTauS = 0.05f;
    static readonly Vector4[] Trains = { new Vector4(0.45f, 1f, 0f, 0f), new Vector4(0.25f, 1.17f, 11f, 1.9f), new Vector4(0.18f, 0.87f, -14f, 4.1f), new Vector4(0.12f, 0.76f, 21f, 2.7f) };
    readonly Vector4[] _seaIn = new Vector4[5];
    readonly float[] _seaPhase = { 0f, 0f, 1.9f, 4.1f, 2.7f };
    float _edgeSpeed = 3f, _seaWind = -1f, _bedDrag, _swellWind, _seaWas, _grow = 1f;
    /// <summary>The bed goes on over the water line as the real ground (server/physics/shore.py): water runs up it.</summary>
    public bool HasShore { get; private set; }
    /// <summary>Counts the surfaces read back from the GPU.</summary>
    public int SurfaceFrame { get; private set; }
    /// <summary>The sea is still being run ahead to where its waves have reached the shore.</summary>
    public bool Settling => simulate && Ready && HasShore && _time < WarmS;
    ComputeShader _cs;
    int _kFlux, _kDepth, _kDrift, _kInit;
    RenderTexture _hA, _hB, _fluxA, _fluxB, _surface;
    Texture2D _static, _black;
    float[] _sponge, _bed, _currentX, _currentZ, _cpuSurf;
    bool _readbackPending;
    float _time, _acc;
    Transform _root;
    readonly Vector4[] _bodyA = new Vector4[MaxBodies], _bodyB = new Vector4[MaxBodies];

    static readonly int IdWaterTex = Shader.PropertyToID("_IF_WaterTex"), IdWaterRect = Shader.PropertyToID("_IF_WaterRect"),
        IdWaterGain = Shader.PropertyToID("_IF_WaterGain");

    public bool Init(object water, byte[] bin, Transform root)
    {
        _root = root;
        _n = BundleJson.I(water, "n", 256);
        _sizeM = BundleJson.F(water, "size_m", 200f);
        _dx = _sizeM / _n;
        _dt = Mathf.Max(BundleJson.F(water, "dt", 1f / 60f), 1e-3f);
        var o = BundleJson.Floats(water, "origin") ?? new float[] { -_sizeM / 2f, -_sizeM / 2f };
        _origin = new Vector2(o[0], o[1]);
        _level = BundleJson.F(water, "level_m", 0f);
        _depthCap = BundleJson.F(water, "depth_cap_m", 8f);
        _damp = BundleJson.F(water, "damp_per_s", 0.05f);
        _spongeTau = Mathf.Max(BundleJson.F(water, "sponge_tau_s", 1.5f), 1e-3f);
        _windDrag = BundleJson.F(water, "wind_drag", 0.0013f);
        _windGain = BundleJson.F(water, "wind_gain", 30f);
        _sea = BundleJson.S(water, "kind", "river") == "sea";
        if (_sea) _damp = Mathf.Min(_damp, 0.005f);       // a sea's waves cross a cove without fading
        _bedDrag = BundleJson.F(water, "bed_drag", 0f);
        HasShore = BundleJson.B(water, "shore");
        _swellWind = BundleJson.F(water, "swell_wind_ms", 0f);
        _swellAmp = BundleJson.F(water, "swell_amp_m", 0f);
        _swellPeriod = Mathf.Max(BundleJson.F(water, "swell_period_s", 10f), 0.5f);
        _swellTau = Mathf.Max(BundleJson.F(water, "swell_tau_s", 0.25f), 1e-3f);
        var sd = BundleJson.Floats(water, "swell_dir") ?? new float[] { 0f, 1f };
        _swellDir = new Vector2(sd[0], sd[1]).normalized;
        // water.py WaterParams.substeps: the wave speed at the depth cap against the cell
        float cfl = BundleJson.F(water, "cfl", 0.35f);
        _substeps = Mathf.Clamp(Mathf.CeilToInt(_dt * Mathf.Sqrt(G * _depthCap) / (cfl * _dx)), 1, 8);

        int cells = _n * _n;
        if (bin == null || bin.Length < cells * 4 * 4)
        {
            Debug.LogWarning($"[WaterGrid] the water grid file is missing or short ({(bin == null ? 0 : bin.Length)} bytes for {_n}x{_n}x4 floats); no water physics");
            return false;
        }
        _bed = new float[cells];
        var cx = new float[cells]; var cz = new float[cells]; var sp = new float[cells];
        Buffer.BlockCopy(bin, 0, _bed, 0, cells * 4);
        Buffer.BlockCopy(bin, cells * 4, cx, 0, cells * 4);
        Buffer.BlockCopy(bin, cells * 8, cz, 0, cells * 4);
        Buffer.BlockCopy(bin, cells * 12, sp, 0, cells * 4);
        _currentX = cx; _currentZ = cz;
        // one wavelength along the whole edge: by each cell's own depth the waves would cancel as they are made
        float edgeDepth = 0f, edgeCells = 0f, wet = 0f;
        for (int i = 0; i < cells; i++)
        {
            float deep = _level - _bed[i];
            if (deep > 0f) wet++;
            if (deep > 0.2f && sp[i] > 0.05f) { edgeDepth += deep; edgeCells++; }
        }
        _edgeSpeed = Mathf.Sqrt(G * Mathf.Clamp(edgeCells > 0f ? edgeDepth / edgeCells : 1f, 0.3f, _depthCap));
        _sponge = sp;
        WetAreaM2 = wet * _dx * _dx;
        var px = new float[cells * 4];
        for (int i = 0; i < cells; i++) { px[i * 4] = _bed[i]; px[i * 4 + 1] = cx[i]; px[i * 4 + 2] = cz[i]; px[i * 4 + 3] = sp[i]; }
        _static = new Texture2D(_n, _n, TextureFormat.RGBAFloat, false, true) { name = "water static", filterMode = FilterMode.Point, wrapMode = TextureWrapMode.Clamp };
        _static.SetPixelData(px, 0);
        _static.Apply(false, false);
        _black = new Texture2D(2, 2, TextureFormat.RGBAFloat, false, true) { name = "no wind" };
        _black.SetPixelData(new float[16], 0);
        _black.Apply(false, false);

        _cs = SystemInfo.supportsComputeShaders ? Resources.Load<ComputeShader>("IntoFramePhysics/WaterSim") : null;
        if (_cs == null)
        {
            Debug.LogWarning("[WaterGrid] compute shaders are unavailable or Resources/IntoFramePhysics/WaterSim is missing: the water keeps its analytic surface");
            return false;
        }
        _kFlux = _cs.FindKernel("Flux"); _kDepth = _cs.FindKernel("Depth"); _kDrift = _cs.FindKernel("Drift"); _kInit = _cs.FindKernel("Init");
        _hA = WindGrid.MakeRT(_n, "water depth A", 0, FilterMode.Point); _hB = WindGrid.MakeRT(_n, "water depth B", 0, FilterMode.Point);
        _fluxA = WindGrid.MakeRT(_n, "water flux A", 0, FilterMode.Point); _fluxB = WindGrid.MakeRT(_n, "water flux B", 0, FilterMode.Point);
        _surface = WindGrid.MakeRT(_n, "water surface");
        SetCommon(_dt / _substeps);
        int g = Mathf.CeilToInt(_n / 8f);
        _cs.SetTexture(_kInit, "_Static", _static); _cs.SetTexture(_kInit, "_HOut", _hA);
        _cs.SetTexture(_kInit, "_FluxOut", _fluxA); _cs.SetTexture(_kInit, "_Surface", _surface);
        _cs.Dispatch(_kInit, g, g, 1);
        _time = 0f; _acc = 0f;
        Active = this;
        return true;
    }

    public float WetAreaM2 { get; private set; }

    /// <summary>The surface over its rest level at a cell, from the last readback (m).</summary>
    public float EtaAt(int cell) => _cpuSurf != null ? _cpuSurf[cell * 4] : 0f;

    /// <summary>Every cell under water no deeper than this, away from the sea's open edge.</summary>
    public void Shallows(float deepestM, System.Action<int, Vector2, float> found)
    {
        for (int z = 1; z < _n - 1; z++)
            for (int x = 1; x < _n - 1; x++)
            {
                int i = z * _n + x;
                float deep = _level - _bed[i];
                if (deep > 0.05f && deep < deepestM && _sponge[i] <= 0.05f) found(i, _origin + new Vector2(x + 0.5f, z + 0.5f) * _dx, deep);
            }
    }

    /// <summary>How fast the water at a cell moves (GL x, z; m/s), from the last readback.</summary>
    public Vector2 FlowAt(int cell) => _cpuSurf != null ? new Vector2(_cpuSurf[cell * 4 + 2], _cpuSurf[cell * 4 + 3]) : Vector2.zero;

    /// <summary>Every wet cell beside ground that stands more than `out` metres out of the water: the
    /// cell, its place and the way off the face (GL x, z).</summary>
    public void RockFaces(float standsOut, System.Action<int, Vector2, Vector2> found)
    {
        for (int z = 1; z < _n - 1; z++)
            for (int x = 1; x < _n - 1; x++)
            {
                int i = z * _n + x;
                if (_bed[i] >= _level - 0.1f || _sponge[i] > 0.05f) continue;
                var away = Vector2.zero;
                if (_bed[i - 1] > _level + standsOut) away.x += 1f;
                if (_bed[i + 1] > _level + standsOut) away.x -= 1f;
                if (_bed[i - _n] > _level + standsOut) away.y += 1f;
                if (_bed[i + _n] > _level + standsOut) away.y -= 1f;
                if (away != Vector2.zero) found(i, _origin + new Vector2(x + 0.5f, z + 0.5f) * _dx, away.normalized);
            }
    }

    /// <summary>The water's sheet carried on under the shore at the rest level, as far as water could run
    /// (GL-frame uv of the panorama about the origin, like water.glb's); the simulation lifts it out of
    /// the ground. Null where the bed has no shore. Vertices are relative to the root.</summary>
    public Mesh ShoreMesh(float highestM = 2.5f, float farthestM = 30f)
    {
        if (!HasShore || _bed == null) return null;
        int far = Mathf.CeilToInt(farthestM / _dx);
        var steps = new int[_n * _n];                          // cells from the water over ground low enough, + 1
        var queue = new Queue<int>();
        for (int i = 0; i < steps.Length; i++) if (_bed[i] < _level) { steps[i] = 1; queue.Enqueue(i); }
        var cells = new List<int>();
        while (queue.Count > 0)
        {
            int i = queue.Dequeue(), x = i % _n, z = i / _n;
            bool land = _bed[i] >= _level, rim = false;
            if (land) cells.Add(i);
            for (int d = 0; d < 4; d++)
            {
                int xx = x + (d == 0 ? 1 : d == 1 ? -1 : 0), zz = z + (d == 2 ? 1 : d == 3 ? -1 : 0);
                if (xx < 0 || zz < 0 || xx >= _n || zz >= _n) continue;
                int j = zz * _n + xx;
                if (_bed[j] >= _level) rim = true;
                if (steps[j] != 0 || steps[i] > far || _bed[j] > _level + highestM) continue;
                steps[j] = steps[i] + 1;
                queue.Enqueue(j);
            }
            if (!land && rim) cells.Add(i);                    // under the sheet's own ragged edge, to close it
        }
        const int Sub = 2;
        int row = _n * Sub + 1;
        var seen = new Dictionary<int, int>();
        var v = new List<Vector3>(); var uv = new List<Vector2>(); var tri = new List<int>();
        int Corner(int gx, int gz, float uNear)
        {
            float px = _origin.x + gx * _dx / Sub, pz = _origin.y + gz * _dx / Sub;
            float u = Mathf.Repeat(Mathf.Atan2(px, -pz) / (2f * Mathf.PI), 1f);
            bool over = u < uNear - 0.5f, under = u > uNear + 0.5f;        // the panorama's seam runs through this cell
            int key = gz * row + gx;
            if (!over && !under && seen.TryGetValue(key, out int at)) return at;
            float r = Mathf.Sqrt(px * px + _level * _level + pz * pz);
            v.Add(new Vector3(-px, _level - 0.01f, pz));
            uv.Add(new Vector2(u + (over ? 1f : under ? -1f : 0f), 0.5f + Mathf.Asin(_level / Mathf.Max(r, 1e-3f)) / Mathf.PI));
            if (!over && !under) seen[key] = v.Count - 1;
            return v.Count - 1;
        }
        foreach (int i in cells)
        {
            int x = i % _n * Sub, z = i / _n * Sub;
            float mid = Mathf.Repeat(Mathf.Atan2(_origin.x + (x + 1) * _dx / Sub, -(_origin.y + (z + 1) * _dx / Sub)) / (2f * Mathf.PI), 1f);
            for (int b = 0; b < Sub; b++)
                for (int a = 0; a < Sub; a++)
                {
                    int p = Corner(x + a, z + b, mid), q = Corner(x + a + 1, z + b, mid), r = Corner(x + a + 1, z + b + 1, mid), s = Corner(x + a, z + b + 1, mid);
                    tri.Add(p); tri.Add(q); tri.Add(r); tri.Add(p); tri.Add(r); tri.Add(s);
                }
        }
        if (tri.Count == 0) return null;
        var mesh = new Mesh { name = "shore", indexFormat = IndexFormat.UInt32 };
        mesh.SetVertices(v); mesh.SetUVs(0, uv);
        mesh.SetUVs(1, new List<Vector2>(new Vector2[v.Count]));
        mesh.SetUVs(2, new List<Vector4>(new Vector4[v.Count]));
        mesh.SetTriangles(tri, 0);
        var box = mesh.bounds; box.Expand(new Vector3(0f, 8f, 0f)); mesh.bounds = box;       // the simulation moves it
        return mesh;
    }

    // What the open sea sends in: the swell the bundle carries and the waves the wind has raised out
    // there, whichever way the cove faces; every train on its own clock, so no change of wind jumps.
    void Sea(float h)
    {
        float u = WindGrid.Active != null ? WindGrid.Active.BaseSpeed : 0f;
        _seaWind = _seaWind < 0f ? u : Mathf.Lerp(_seaWind, u, 1f - Mathf.Exp(-h / 3f));
        WindWaves.SeaState(_seaWind, OpenFetchM, out float hs, out float tp);
        // the photographed swell is the photographed wind's: less in a calm, more in a blow (waves.py swell_gain)
        float swell = _swellAmp, like = Mathf.Max(_swellWind, 1f);
        if (_swellWind > 0f) swell *= _seaWind < like ? 0.35f + 0.65f * _seaWind / like : 1f + 0.05f * (_seaWind - like);
        // The waves on their way here were raised by the same wind: when it changes they all change
        // with it, and not only those still to come in at the edge.
        float all = Mathf.Sqrt(swell * swell * 0.5f + hs * hs / 16f);
        _grow = HasShore && _seaWas > 1e-3f ? Mathf.Clamp(all / _seaWas, 1f - 0.5f * h, 1f + 0.5f * h) : 1f;
        _seaWas = HasShore && _seaWas > 1e-3f ? _seaWas * _grow : all;
        for (int i = 0; i < 5; i++)
        {
            float amp = i == 0 ? swell : Mathf.Sqrt(2f * Trains[i - 1].x) * hs / 4f;
            float period = i == 0 ? _swellPeriod : Mathf.Max(tp * Trains[i - 1].y, 2.5f), a = i == 0 ? 0f : Trains[i - 1].z * Mathf.Deg2Rad;
            _seaPhase[i] = Mathf.Repeat(_seaPhase[i] + 2f * Mathf.PI * h / period, 2f * Mathf.PI);
            float k = 2f * Mathf.PI / (_edgeSpeed * period), c = Mathf.Cos(a), s = Mathf.Sin(a);
            _seaIn[i] = new Vector4(amp * swellScale, _seaPhase[i], k * (_swellDir.x * c - _swellDir.y * s), k * (_swellDir.x * s + _swellDir.y * c));
        }
    }

    public Body AddBody(Body b)
    {
        b.y = _level - b.Draft;
        b.head = b.Draft;
        bodies.Add(b);
        return b;
    }

    public void RemoveBody(Body b) => bodies.Remove(b);

    void SetCommon(float h)
    {
        _cs.SetInt("_N", _n);
        _cs.SetFloat("_Dx", _dx);
        _cs.SetFloat("_Dt", h);
        _cs.SetFloat("_Time", _time);
        _cs.SetFloat("_SeaGrow", _grow);
        _cs.SetVector("_Origin", new Vector4(_origin.x, _origin.y, 0f, 0f));
        _cs.SetVector("_Params", new Vector4(_level, _depthCap, _damp, _spongeTau));
        _cs.SetVector("_Swell", new Vector4(_swellAmp * swellScale, _swellPeriod, _swellDir.x, _swellDir.y));
        _cs.SetVector("_Swell2", new Vector4(EdgeTauS, _sea ? 1f : 0f, HasShore ? 1f : 0f, _bedDrag));
        var wind = WindGrid.Active;
        bool windOn = wind != null && wind.Ready && wind.simulate;
        _cs.SetVector("_WindParams", new Vector4(_windGain * windScale * _windDrag * RhoAir / RhoW, windOn ? 1f : 0f, 0f, 0f));
        _cs.SetVector("_WindRect", windOn ? new Vector4(wind.OriginGL.x, wind.OriginGL.y, 1f / wind.CellSize, wind.Size) : new Vector4(0f, 0f, 1f, 2f));
        _cs.SetTexture(_kFlux, "_WindTex", windOn ? (Texture)wind.VelocityTexture : _black);
    }

    void Update()
    {
        if (_root == null) return;
        bool on = simulate && Ready;
        Shader.SetGlobalVector(IdWaterRect, new Vector4(_origin.x, _origin.y, 1f / _sizeM, on ? 1f : 0f));
        Shader.SetGlobalFloat(IdWaterGain, displacement);
        if (!on) return;
        // the first waves take half a minute to cross the sea: run that ahead, behind the loading cover
        for (int i = 0; i < 24 && Settling; i++) StepFrame();
        _acc = Mathf.Min(_acc + Time.deltaTime, 3f * _dt);       // at most three frame steps
        while (_acc >= _dt) { StepFrame(); _acc -= _dt; }
        Shader.SetGlobalTexture(IdWaterTex, _surface);
        if (!_readbackPending)
        {
            _readbackPending = true;
            AsyncGPUReadback.Request(_surface, 0, TextureFormat.RGBAFloat, OnReadback);
        }
    }

    void OnReadback(AsyncGPUReadbackRequest req)
    {
        _readbackPending = false;
        if (req.hasError || this == null) return;
        NativeArray<float> data = req.GetData<float>();
        if (_cpuSurf == null || _cpuSurf.Length != data.Length) _cpuSurf = new float[data.Length];
        data.CopyTo(_cpuSurf);
        SurfaceFrame++;
    }

    void StepFrame()
    {
        float h = _dt / _substeps;
        int g = Mathf.CeilToInt(_n / 8f);
        for (int s = 0; s < _substeps; s++)
        {
            StepBodies(h);
            if (_sea) Sea(h);
            SetCommon(h);
            _cs.SetVectorArray("_Sea", _seaIn);
            int count = Mathf.Min(bodies.Count, MaxBodies);
            for (int i = 0; i < MaxBodies; i++)
            {
                if (i < count && bodies[i].posed)
                {
                    var b = bodies[i];
                    _bodyA[i] = new Vector4(b.x, b.z, Mathf.Sin(b.yaw), Mathf.Cos(b.yaw));
                    _bodyB[i] = new Vector4(0.5f * b.length, 0.5f * b.beam, b.head, 0f);
                }
                else { _bodyA[i] = Vector4.zero; _bodyB[i] = Vector4.zero; }
            }
            _cs.SetInt("_BodyCount", count);
            _cs.SetVectorArray("_BodyA", _bodyA);
            _cs.SetVectorArray("_BodyB", _bodyB);

            _cs.SetTexture(_kFlux, "_Static", _static); _cs.SetTexture(_kFlux, "_HIn", _hA);
            _cs.SetTexture(_kFlux, "_FluxIn", _fluxA); _cs.SetTexture(_kFlux, "_FluxOut", _fluxB);
            _cs.Dispatch(_kFlux, g, g, 1);
            _cs.SetTexture(_kDepth, "_Static", _static); _cs.SetTexture(_kDepth, "_HIn", _hA);
            _cs.SetTexture(_kDepth, "_FluxIn", _fluxB); _cs.SetTexture(_kDepth, "_HOut", _hB);
            _cs.Dispatch(_kDepth, g, g, 1);
            _cs.SetTexture(_kDrift, "_Static", _static); _cs.SetTexture(_kDrift, "_HIn", _hB);
            _cs.SetTexture(_kDrift, "_FluxIn", _fluxB); _cs.SetTexture(_kDrift, "_HOut", _hA); _cs.SetTexture(_kDrift, "_Surface", _surface);
            _cs.Dispatch(_kDrift, g, g, 1);
            (_fluxA, _fluxB) = (_fluxB, _fluxA);
            _time += h;
        }
    }

    // water.py _bodies_step: buoyancy on each body from the columns under it. The surface is
    // the readback's (a frame old); a body mostly over dry ground is aground and left alone.
    void StepBodies(float dt)
    {
        if (_cpuSurf == null) return;
        float cell = _dx * _dx;
        int count = Mathf.Min(bodies.Count, MaxBodies);
        for (int bi = 0; bi < count; bi++)
        {
            var b = bodies[bi];
            if (!b.posed) continue;
            float fx = Mathf.Sin(b.yaw), fz = Mathf.Cos(b.yaw);
            float r = 0.5f * Mathf.Sqrt(b.length * b.length + b.beam * b.beam) + _dx;
            int x0 = Mathf.Clamp((int)((b.x - r - _origin.x) / _dx), 0, _n - 1), x1 = Mathf.Clamp((int)((b.x + r - _origin.x) / _dx), 0, _n - 1);
            int z0 = Mathf.Clamp((int)((b.z - r - _origin.y) / _dx), 0, _n - 1), z1 = Mathf.Clamp((int)((b.z + r - _origin.y) / _dx), 0, _n - 1);
            float wsum = 0f;
            for (int iz = z0; iz <= z1; iz++)
                for (int ix = x0; ix <= x1; ix++)
                    wsum += Weight(b, ix, iz, fx, fz, out _, out _);
            if (wsum * cell < 0.5f * b.Area) { b.head = 0f; b.slopeAlong = b.slopeAcross = 0f; continue; }      // aground
            b.head = b.mass / (RhoW * wsum * cell);
            if (!b.simulated) continue;
            float Fy = 0f, Tp = 0f, Tr = b.heel;
            float sa = 0f, sc = 0f, aa = 0f, cc = 0f;
            for (int iz = z0; iz <= z1; iz++)
                for (int ix = x0; ix <= x1; ix++)
                {
                    float w = Weight(b, ix, iz, fx, fz, out float along, out float across);
                    if (w <= 0f) continue;
                    int i = (iz * _n + ix) * 4;
                    float surf = _level + _cpuSurf[i];                         // bed + h where wet
                    float keel = b.y + b.pitch * along + b.roll * across;
                    float sub = Mathf.Clamp(surf + b.head - keel, 0f, b.height) * w;
                    float F = RhoW * G * cell * sub;
                    Fy += F; Tp += F * along; Tr += F * across;
                    sa += w * _cpuSurf[i] * along; aa += w * along * along;
                    sc += w * _cpuSurf[i] * across; cc += w * across * across;
                }
            b.slopeAlong = sa / Mathf.Max(aa, 1e-3f); b.slopeAcross = sc / Mathf.Max(cc, 1e-3f);
            float kh = RhoW * G * wsum * cell;
            float ch = 2f * b.dampingRatio * Mathf.Sqrt(kh * b.mass);
            b.vy += dt * ((Fy - ch * b.vy) / b.mass - G);
            b.y += dt * b.vy;
            float Ip = b.mass * (b.length * b.length + b.height * b.height) / 12f;
            float Ir = b.mass * (b.beam * b.beam + b.height * b.height) / 12f;
            float kp = RhoW * G * b.beam * b.length * b.length * b.length / 12f;
            float kr = RhoW * G * b.length * b.beam * b.beam * b.beam / 12f;
            b.wp += dt * (Tp - 2f * b.dampingRatio * Mathf.Sqrt(kp * Ip) * b.wp) / Ip;
            b.wr += dt * (Tr - 2f * b.dampingRatio * Mathf.Sqrt(kr * Ir) * b.wr) / Ir;
            b.pitch = Mathf.Clamp(b.pitch + dt * b.wp, -0.5f, 0.5f);
            b.roll = Mathf.Clamp(b.roll + dt * b.wr, -0.5f, 0.5f);
            if (float.IsNaN(b.y) || float.IsNaN(b.pitch) || float.IsNaN(b.roll))
            { b.y = _level - b.Draft; b.vy = 0f; b.pitch = 0f; b.roll = 0f; b.wp = 0f; b.wr = 0f; }
        }
    }

    // water.py _footprint: a cell's share under the hull (0..1, wet cells only) and its offsets
    float Weight(Body b, int ix, int iz, float fx, float fz, out float along, out float across)
    {
        float dxw = _origin.x + (ix + 0.5f) * _dx - b.x, dzw = _origin.y + (iz + 0.5f) * _dx - b.z;
        along = dxw * fx + dzw * fz;
        across = dxw * fz - dzw * fx;
        if (_bed[iz * _n + ix] >= _level) return 0f;
        return Mathf.Clamp01((0.5f * b.length - Mathf.Abs(along)) / _dx + 0.5f) * Mathf.Clamp01((0.5f * b.beam - Mathf.Abs(across)) / _dx + 0.5f);
    }

    // ── what the scene reads ───────────────────────────────────────────────────
    public Vector2 WorldToGL(Vector3 world)
    {
        Vector3 p = world - (_root != null ? _root.position : Vector3.zero);
        return new Vector2(-p.x, p.z);
    }

    public Vector3 GLToWorld(Vector2 gl, float y) => new Vector3(-gl.x, y, gl.y) + (_root != null ? _root.position : Vector3.zero);

    /// <summary>The still water at a GL point: its depth (m) and the current (m/s).</summary>
    public void SampleStill(Vector2 gl, out float depth, out Vector2 current)
    {
        int ix = Mathf.Clamp((int)((gl.x - _origin.x) / _dx), 0, _n - 1), iz = Mathf.Clamp((int)((gl.y - _origin.y) / _dx), 0, _n - 1);
        int i = iz * _n + ix;
        depth = Mathf.Max(_level - _bed[i], 0f);
        current = new Vector2(_currentX[i], _currentZ[i]);
    }

    /// <summary>The water's surface (Unity world y) at a world point; false where there is no water.</summary>
    public bool TrySampleSurface(Vector3 world, out float surfaceY)
    {
        surfaceY = 0f;
        Vector2 xz = WorldToGL(world);
        float fx = (xz.x - _origin.x) / _dx - 0.5f, fz = (xz.y - _origin.y) / _dx - 0.5f;
        if (fx < 0f || fz < 0f || fx > _n - 1f || fz > _n - 1f) return false;
        int x0 = Mathf.Min((int)fx, _n - 2), z0 = Mathf.Min((int)fz, _n - 2);
        if (_bed[Mathf.RoundToInt(fz) * _n + Mathf.RoundToInt(fx)] >= _level) return false;
        float eta = 0f;
        if (_cpuSurf != null)
        {
            float tx = fx - x0, tz = fz - z0;
            float a = _cpuSurf[(z0 * _n + x0) * 4], b = _cpuSurf[(z0 * _n + x0 + 1) * 4];
            float c = _cpuSurf[((z0 + 1) * _n + x0) * 4], d = _cpuSurf[((z0 + 1) * _n + x0 + 1) * 4];
            eta = Mathf.Lerp(Mathf.Lerp(a, b, tx), Mathf.Lerp(c, d, tx), tz);
        }
        surfaceY = _level + eta + (_root != null ? _root.position.y : 0f);
        return true;
    }

    /// <summary>A mover's pose from the water: how far its keel sits from rest (m) and the deck's
    /// normal, in the bundle's GL frame. False while the body is not simulated yet.</summary>
    public bool TryGetFloatPose(Body b, out float dy, out Vector3 normalGL)
    {
        dy = 0f; normalGL = Vector3.up;
        if (b == null || !b.posed || !simulate || !Ready || _cpuSurf == null || b.head <= 0f) return false;
        dy = b.y - (_level - b.Draft);
        float fx = Mathf.Sin(b.yaw), fz = Mathf.Cos(b.yaw);
        // the plane y = pitch * along + roll * across, across = dx * fz - dz * fx
        normalGL = new Vector3(-b.pitch * fx - b.roll * fz, 1f, -b.pitch * fz + b.roll * fx).normalized;
        return true;
    }

    void OnDestroy()
    {
        if (Active == this)
        {
            Active = null;
            Shader.SetGlobalVector(IdWaterRect, Vector4.zero);
        }
        foreach (var rt in new[] { _hA, _hB, _fluxA, _fluxB, _surface })
            if (rt != null) { rt.Release(); Destroy(rt); }
        if (_static != null) Destroy(_static);
        if (_black != null) Destroy(_black);
    }
}
