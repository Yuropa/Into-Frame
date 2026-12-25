using System.Collections.Generic;
using UnityEngine;
using UnityEngine.Rendering;

/// <summary>
/// Plants that fail in a strong wind. Each plant feels the wind field where it stands, at its
/// own height, and has a strength of its own round its kind's: the chance that it fails in the
/// next moment rises steeply as the wind nears that strength, so the weak and the exposed go
/// first, a gust takes a few more, and never all at once. A plant that fails either
///
///   snaps      its top comes off as a rigid body with its own mass and area, which the wind,
///              the ground and the water then do with as they do with anything loose (IFBody);
///              the stump stays, still swaying; or
///   goes over  its stem no longer springs back: it falls downwind under its weight and the
///              wind, and lies where the ground stops it.
///
/// A kind's numbers are its physics block's "failure" (FORMAT "physics.objects"):
///   wind_ms        the gust, at the plant's own height, that half of them do not survive
///   spread         how much they differ (sigma of the logarithm)
///   snap_share     the share that snaps; the rest go over
///   snap_at        where the stem snaps, as a share of the height
///   piece_mass_kg  what the snapped top of one plant at scale 1 weighs
/// Without one, the usual figures for soft stems and for wood. BundleSceneLoader registers the
/// instanced batches it draws; this hides, moves or cuts single plants in them.
/// UNCOMPILED: written without Unity.
/// </summary>
public class IFPlantBreak : MonoBehaviour
{
    /// <summary>One mesh of a kind of plant as the loader draws it. `chunks` is the loader's own
    /// array: what is written there is drawn.</summary>
    public class Part
    {
        public Mesh mesh; public Material material; public Matrix4x4[][] chunks;
        public ShadowCastingMode cast; public bool receive;
    }

    [Tooltip("Off: plants only bend.")]
    public bool breaking = true;
    [Tooltip("Multiplies every plant's strength.")]
    [Range(0.2f, 3f)] public float strengthScale = 1f;
    [Tooltip("Seconds a plant lasts, on average, in a wind of exactly its strength.")]
    public float lastsS = 8f;
    [Tooltip("How steeply the chance of failing rises with the wind.")]
    public float steepness = 14f;
    [Tooltip("Snapped tops kept at once; the oldest go first.")]
    public int maxPieces = 160;
    [Tooltip("Farther than this from the viewer a top is not made, only the stump.")]
    public float pieceRangeM = 80f;

    public int BrokenCount { get; private set; }

    const int Cuts = 3;                 // the heights a kind snaps at, round its snap_at
    const float CheckS = 0.25f;         // how often each plant is looked at
    static readonly float[] CutScale = { 0.75f, 1f, 1.25f };
    static readonly int IdCut = Shader.PropertyToID("_Cut");

    class Kind
    {
        public string key; public Part[] parts; public Matrix4x4[] home; public Bounds bounds, worldBounds;
        public bool[] broken; public float[] strength;          // m/s at the plant's own height
        public float snapShare, snapAt, pieceKg, areaM2, cd, massKg; public bool woody;
        public readonly Material[][] stump = new Material[Cuts][], top = new Material[Cuts][];
        public readonly List<Matrix4x4>[] stumps = new List<Matrix4x4>[Cuts];
    }
    class Fall
    {
        public Kind kind; public int index; public Vector3 axis; public float angle, rate, rest, height, push;
        public bool landed; public Transform solid; public Vector3 solidPos; public Quaternion solidRot;
    }
    struct Trunk { public CapsuleCollider collider; public Vector3 position, centre; public Quaternion rotation; public float height; }

    readonly List<Kind> _kinds = new List<Kind>();
    readonly List<Fall> _falls = new List<Fall>();
    readonly List<GameObject> _pieces = new List<GameObject>();
    readonly List<Trunk> _trunks = new List<Trunk>();
    readonly List<Material> _made = new List<Material>();
    BundlePhysics _physics;
    int _kind, _index, _total;
    float _due;

    public void Begin(BundlePhysics physics) => _physics = physics;

    /// <summary>A kind of plant the loader has placed: every mesh of it, drawn at `world`.</summary>
    public void Register(string key, Bounds local, Matrix4x4[] world, List<Part> parts)
    {
        if (_physics == null || parts.Count == 0 || world.Length == 0) return;
        float tall = local.size.y * Mathf.Abs(world[0].lossyScale.y);
        if (tall < 0.12f) return;
        var block = _physics.Block(key);
        string stuff = IFPhysicsBlock.S(block, "", "material").ToLowerInvariant();
        bool woody = stuff.Contains("wood") || (stuff == "" && tall > 1.5f);
        float face = Mathf.Max(local.size.x, local.size.z) * local.size.y;
        var k = new Kind
        {
            key = key, parts = parts.ToArray(), home = (Matrix4x4[])world.Clone(), bounds = local, woody = woody,
            broken = new bool[world.Length], strength = new float[world.Length],
            snapShare = Mathf.Clamp01(IFPhysicsBlock.F(block, woody ? 0.5f : 0.35f, "failure", "snap_share")),
            snapAt = Mathf.Clamp(IFPhysicsBlock.F(block, woody ? 0.35f : 0.5f, "failure", "snap_at"), 0.1f, 0.75f),
            areaM2 = IFPhysicsBlock.F(block, 0.3f * face, "wind", "area_m2"),
            cd = IFPhysicsBlock.F(block, 0.5f, "wind", "cd"),
        };
        k.massKg = IFPhysicsBlock.F(block, (woody ? 300f : 4f) * k.areaM2 * 0.3f, "mass_kg");
        // the top's share of the plant: a crown for wood; for a soft stem, leaves and petals by
        // their area (a leaf is a few tenths of a kilogram per square metre)
        float left = 1f - k.snapAt;
        k.pieceKg = Mathf.Max(IFPhysicsBlock.F(block, woody ? k.massKg * left * left : 0.4f * k.areaM2 * left, "failure", "piece_mass_kg"), 0.001f);

        // half of them do not survive a gust of this speed at their own height
        float median = IFPhysicsBlock.F(block, woody ? 36f : 8f * Mathf.Pow(Mathf.Max(tall, 0.1f) / 0.5f, -0.25f), "failure", "wind_ms");
        median = FromWindCurve(block, median);
        float spread = Mathf.Clamp(IFPhysicsBlock.F(block, 0.18f, "failure", "spread"), 0f, 0.6f);
        var rnd = new System.Random(key.Length * 7919 + world.Length);
        k.worldBounds = new Bounds(world[0].GetPosition(), Vector3.zero);
        float reach = 0f;
        for (int i = 0; i < world.Length; i++)
        {
            double a = 1.0 - rnd.NextDouble(), b = rnd.NextDouble();
            float normal = (float)(System.Math.Sqrt(-2.0 * System.Math.Log(a)) * System.Math.Cos(2.0 * System.Math.PI * b));
            k.strength[i] = Mathf.Max(median * Mathf.Exp(spread * Mathf.Clamp(normal, -2.5f, 2.5f)), 0.5f);
            k.worldBounds.Encapsulate(world[i].GetPosition());
            reach = Mathf.Max(reach, local.size.magnitude * Mathf.Abs(world[i].lossyScale.y));
        }
        k.worldBounds.Expand(2f * reach + 1f);
        for (int c = 0; c < Cuts; c++) k.stumps[c] = new List<Matrix4x4>();
        _kinds.Add(k);
        _total += world.Length;
    }

    /// <summary>A wind ladder of clips (the block's skeleton.wind_curve, server/physics/probes/sweep.py) can
    /// say at what wind the plant went down ("fail_ms", between two rungs) or that it stood through the
    /// strongest rung ("survives_ms"). The first replaces the median where the curve is at least as sure
    /// as failure.wind_ms; the second is a floor under it.</summary>
    static float FromWindCurve(object block, float median)
    {
        var slot = IFPhysicsBlock.Slot(block, "skeleton", "wind_curve");
        var c = BundleJson.Get(slot, "v");
        if (c == null) return median;
        float conf = BundleJson.F(slot, "conf", 0f);
        float failConf = BundleJson.F(IFPhysicsBlock.Slot(block, "failure", "wind_ms"), "conf", 0f);
        float fail = BundleJson.F(c, "fail_ms", 0f), survives = BundleJson.F(c, "survives_ms", 0f);
        if (fail > 0f && conf >= failConf) median = Mathf.Clamp(fail, 3f, 90f);
        if (survives > 0f) median = Mathf.Max(median, survives);
        return median;
    }

    void Update()
    {
        if (breaking && _total > 0) Check(Mathf.Min(Time.deltaTime, 0.1f));
        for (int i = _falls.Count - 1; i >= 0; i--)
            if (Step(_falls[i], Mathf.Min(Time.deltaTime, 0.05f))) _falls.RemoveAt(i);
        Draw();
    }

    // ── who fails ─────────────────────────────────────────────────────────────
    void Check(float dt)
    {
        var wind = WindGrid.Active;
        if (wind == null || !wind.Ready || dt <= 0f) return;
        // a share of them every frame, each one once every CheckS
        _due = Mathf.Min(_due + _total * dt / CheckS, _total);
        for (; _due >= 1f; _due -= 1f)
        {
            if (_index >= _kinds[_kind].home.Length) { _index = 0; _kind = (_kind + 1) % _kinds.Count; }
            var k = _kinds[_kind]; int i = _index++;
            if (k.broken[i]) continue;
            Vector3 root = k.home[i].GetPosition();
            float tall = k.bounds.size.y * Mathf.Abs(k.home[i].lossyScale.y);
            Vector3 u = wind.SampleVelocity(root + Vector3.up * (0.7f * tall));
            float load = u.magnitude / (k.strength[i] * Mathf.Max(strengthScale, 0.01f));
            if (load < 0.5f) continue;
            float rate = Mathf.Pow(Mathf.Min(load, 2f), steepness) / Mathf.Max(lastsS, 0.1f);
            if (Random.value < 1f - Mathf.Exp(-rate * CheckS)) Fail(k, i, u, tall);
        }
    }

    void Fail(Kind k, int i, Vector3 wind, float tall)
    {
        k.broken[i] = true;
        BrokenCount++;
        var trunk = _physics.TrunkAt(k.key, k.home[i].GetPosition());
        if (trunk != null)
            _trunks.Add(new Trunk { collider = trunk, position = trunk.transform.position, rotation = trunk.transform.rotation, centre = trunk.center, height = trunk.height });
        // a stem that folds makes no sound; wood cracks either way
        bool snaps = Random.value < k.snapShare;
        if (IFSound.Active != null && (snaps || k.woody)) IFSound.Active.Break(k.home[i].GetPosition() + Vector3.up * (k.snapAt * tall), k.woody, "snap", tall);
        if (snaps) Snap(k, i, wind, trunk);
        else GoOver(k, i, wind, tall, trunk);
    }

    void Set(Kind k, int i, Matrix4x4 m)
    {
        foreach (var p in k.parts)
        {
            int n = p.chunks[0].Length;                 // every chunk but the last is full
            p.chunks[i / n][i % n] = m;
        }
    }

    // ── the top comes off ─────────────────────────────────────────────────────
    float CutY(Kind k, int c) => k.bounds.min.y + Mathf.Clamp(k.snapAt * CutScale[c], 0.08f, 0.85f) * k.bounds.size.y;

    Material[] Cut(Material[][] made, Kind k, int c, bool top)
    {
        if (made[c] != null) return made[c];
        var ms = new Material[k.parts.Length];
        for (int p = 0; p < ms.Length; p++)
        {
            ms[p] = new Material(k.parts[p].material) { name = k.parts[p].material.name + (top ? " top" : " stump") };
            ms[p].SetVector(IdCut, top ? new Vector4(CutY(k, c), 1e6f, 0f, 0f) : new Vector4(-1e6f, CutY(k, c), 0f, 0f));
            if (top) ms[p].DisableKeyword("_IF_SWAY");  // loose: it moves as a body now
            _made.Add(ms[p]);
        }
        return made[c] = ms;
    }

    void Snap(Kind k, int i, Vector3 wind, CapsuleCollider trunk)
    {
        Matrix4x4 m = k.home[i];
        Vector3 root = m.GetPosition(), scale = m.lossyScale;
        Set(k, i, Matrix4x4.TRS(root, Quaternion.identity, Vector3.one * 1e-5f));
        int c = Random.Range(0, Cuts);
        Cut(k.stump, k, c, false);
        k.stumps[c].Add(m);
        float cut = CutY(k, c), size = Mathf.Abs(scale.y);
        if (trunk != null)
        {
            trunk.height = cut - k.bounds.min.y;
            trunk.center = new Vector3(trunk.center.x, 0.5f * (cut + k.bounds.min.y), trunk.center.z);
        }
        var cam = Camera.main;
        if (cam != null && (cam.transform.position - root).sqrMagnitude > pieceRangeM * pieceRangeM) return;

        var go = new GameObject("snapped " + k.key);
        go.transform.SetParent(transform, false);
        go.transform.SetPositionAndRotation(root, m.rotation);
        go.transform.localScale = scale;
        var mats = Cut(k.top, k, c, true);
        for (int p = 0; p < k.parts.Length; p++)
        {
            var part = new GameObject(k.parts[p].mesh.name);
            part.transform.SetParent(go.transform, false);
            part.AddComponent<MeshFilter>().sharedMesh = k.parts[p].mesh;
            var r = part.AddComponent<MeshRenderer>();
            r.sharedMaterial = mats[p]; r.shadowCastingMode = k.parts[p].cast; r.receiveShadows = k.parts[p].receive;
        }
        // leaves give way where a box would not: half the crown's width is what lands
        float long_ = k.bounds.max.y - cut;
        var box = go.AddComponent<BoxCollider>();
        box.center = new Vector3(0f, cut + 0.5f * long_, 0f);
        box.size = new Vector3(0.5f * k.bounds.size.x, long_, 0.5f * k.bounds.size.z);
        if (trunk != null) Physics.IgnoreCollision(box, trunk);

        var rb = go.AddComponent<Rigidbody>();
        rb.mass = Mathf.Max(k.pieceKg * size * size * (k.woody ? size : 1f), 0.001f);
        rb.interpolation = RigidbodyInterpolation.Interpolate;
        rb.maxDepenetrationVelocity = 2f;
        rb.angularDamping = 0.3f;
        // it was leaning downwind, and goes on that way
        Vector3 over = Vector3.Cross(Vector3.up, wind.normalized);
        rb.angularVelocity = over * Random.Range(0.5f, 1.5f) + Random.insideUnitSphere * 0.5f;
        rb.linearVelocity = wind * (k.woody ? 0.02f : 0.15f);
        var air = IFBody.Attach(go, rb.mass / 700f, _physics.Water != null);
        air.areaM2 = Mathf.Max(k.areaM2 * size * size * long_ / k.bounds.size.y, 1e-4f);
        air.dragCoefficient = Mathf.Max(k.cd, 0.4f);
        if (rb.mass < 1f) Destroy(go.GetComponent<IFPlantTouch>());     // too light to bend the others
        _pieces.Add(go);
        if (_pieces.Count > maxPieces) { if (_pieces[0] != null) Destroy(_pieces[0]); _pieces.RemoveAt(0); }
    }

    // ── the stem gives and it goes over ───────────────────────────────────────
    void GoOver(Kind k, int i, Vector3 wind, float tall, CapsuleCollider trunk)
    {
        Vector3 root = k.home[i].GetPosition();
        Vector3 way = Quaternion.Euler(0f, Random.Range(-25f, 25f), 0f) * new Vector3(wind.x, 0f, wind.z).normalized;
        // how far down it can go: to the ground where its top lands, less what its crown props up
        float rest = 90f;
        if (Physics.Raycast(root + way * tall + Vector3.up * tall, Vector3.down, out var hit, 3f * tall, ~0, QueryTriggerInteraction.Ignore))
            rest = Mathf.Clamp(90f + Mathf.Atan2(root.y - hit.point.y, tall) * Mathf.Rad2Deg, 45f, 125f);
        float wide = 0.5f * Mathf.Max(k.bounds.size.x, k.bounds.size.z) / Mathf.Max(k.bounds.size.y, 0.01f);
        rest -= Mathf.Atan(0.35f * wide) * Mathf.Rad2Deg + Random.Range(0f, 8f);
        float drag = 0.5f * WaterGrid.RhoAir * k.cd * k.areaM2 * wind.sqrMagnitude;
        _falls.Add(new Fall
        {
            kind = k, index = i, axis = Vector3.Cross(Vector3.up, way), angle = 6f * Mathf.Deg2Rad, rest = rest * Mathf.Deg2Rad, height = Mathf.Max(tall, 0.1f),
            push = Mathf.Min(drag / Mathf.Max(k.woody ? k.massKg : 2f * k.pieceKg, 1e-3f), 2f * WaterGrid.G),
            solid = trunk != null ? trunk.transform : null,
            solidPos = trunk != null ? trunk.transform.position : Vector3.zero, solidRot = trunk != null ? trunk.transform.rotation : Quaternion.identity,
        });
    }

    // a rod falling about its foot, with the wind on it and torn fibres and air holding it back; true once it lies still
    bool Step(Fall f, float dt)
    {
        float pull = 1.5f * (WaterGrid.G * Mathf.Sin(f.angle) + f.push * Mathf.Max(Mathf.Cos(f.angle), 0f)) / f.height;
        f.rate += dt * (pull - 0.8f * Mathf.Sqrt(WaterGrid.G / f.height) * f.rate);
        f.angle += dt * f.rate;
        bool still = false;
        if (f.angle >= f.rest)
        {
            f.angle = f.rest;
            if (!f.landed && IFSound.Active != null) IFSound.Active.Break(f.kind.home[f.index].GetPosition(), f.kind.woody, "fall", f.height);
            f.landed = true;
            still = f.rate < 0.4f;
            f.rate *= -0.2f;
        }
        Quaternion turn = Quaternion.AngleAxis(f.angle * Mathf.Rad2Deg, f.axis);
        Matrix4x4 home = f.kind.home[f.index];
        Vector3 root = home.GetPosition();
        Set(f.kind, f.index, Matrix4x4.TRS(root, turn * home.rotation, home.lossyScale));
        if (f.solid != null) f.solid.SetPositionAndRotation(root + turn * (f.solidPos - root), turn * f.solidRot);
        return still;
    }

    // ── drawing the stumps ────────────────────────────────────────────────────
    void Draw()
    {
        foreach (var k in _kinds)
            for (int c = 0; c < Cuts; c++)
            {
                var at = k.stumps[c];
                if (at.Count == 0) continue;
                for (int p = 0; p < k.parts.Length; p++)
                {
                    var rp = new RenderParams(k.stump[c][p])
                    {
                        worldBounds = k.worldBounds, shadowCastingMode = k.parts[p].cast, receiveShadows = k.parts[p].receive, layer = gameObject.layer,
                    };
                    for (int s = 0; s < at.Count; s += 1023)
                        Graphics.RenderMeshInstanced(rp, k.parts[p].mesh, 0, at, Mathf.Min(1023, at.Count - s), s);
                }
            }
    }

    /// <summary>Every plant back as it was placed.</summary>
    public void Regrow()
    {
        _falls.Clear();
        foreach (var go in _pieces) if (go != null) Destroy(go);
        _pieces.Clear();
        foreach (var t in _trunks)
            if (t.collider != null)
            {
                t.collider.transform.SetPositionAndRotation(t.position, t.rotation);
                t.collider.center = t.centre; t.collider.height = t.height;
            }
        _trunks.Clear();
        foreach (var k in _kinds)
        {
            for (int i = 0; i < k.home.Length; i++)
                if (k.broken[i]) { k.broken[i] = false; Set(k, i, k.home[i]); }
            foreach (var s in k.stumps) s.Clear();
        }
        BrokenCount = 0;
    }

    void OnDestroy()
    {
        foreach (var m in _made) if (m != null) Destroy(m);
    }
}
