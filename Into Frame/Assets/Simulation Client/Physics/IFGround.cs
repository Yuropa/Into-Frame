using System.Collections.Generic;
using Unity.Collections;
using UnityEngine;

/// <summary>
/// The ground gives under what lands, rests, rolls or slides on it (FORMAT "physics.ground";
/// server/physics/ground.py has the model and where its numbers come from). One behaviour for
/// every body and every ground: on the terrain's collider, it takes each contact of any
/// Rigidbody, works out the dent the contact pressure makes in that ground's material, stamps
/// it into a height field round the viewer, heaps the pushed volume round it and lets the grains
/// slump to their angle of repose. Hard ground (rock, paving) comes out at no deformation from
/// its own numbers. Nothing here knows what a body or a material is called.
///
///   resting or sliding: F = p_flow(z) 2 pi R z,  p_flow(z) = bearing + perMetre z      (a trail as it moves)
///   an impact:          (1 - e^2) m v^2 / 2 = 2 pi R (bearing z^2 / 2 + perMetre z^3 / 3)
///
/// The physics: contact modification lowers each contact by the dent under it, so a body sits
/// in its own dent, and gives the contact that ground's bounce and friction. The look: the
/// height field and a packed-surface darkening go to the bundle shader as a texture
/// (_IF_GroundDent, GroundDent.hlsl) written from here, never read back (WebGPU-safe).
/// BundlePhysics adds it to the terrain; the bundle's root takes it away (Reset clears it).
/// UNCOMPILED: written without Unity.
/// </summary>
public class IFGround : MonoBehaviour
{
    public static IFGround Active { get; private set; }

    [Tooltip("Cells across the deforming patch round the viewer.")]
    public int cells = 768;
    [Tooltip("The patch's width, m (cells of width / cells: 3 cm by default, a fist-sized stone's dent).")]
    public float patchM = 24f;
    [Tooltip("Uploads of the height field a second, at most, while it changes.")]
    public float uploadHz = 20f;
    [Tooltip("Slumping passes per frame over the ground just changed.")]
    public int slumpPasses = 4;

    struct Mat
    {
        public float bearingPa, perMetrePa, maxDepth, rim, tanRepose, recoverS, bounce, staticF, dynamicF, darken;
        public bool soft;
    }

    Mat[] _mats;
    byte[] _matOf;          // per patch cell, an index into _mats
    float[] _h;             // the surface's offset, m (down negative)
    float[] _pack;          // how much darker the pressed surface looks, 0..1
    int _n;
    float _x0, _z0, _dx;    // the patch's corner in the GL frame, and its cell
    Vector3 _rootPos;       // the bundle root (only translated); cached for the physics callback
    Transform _root;
    Collider _collider;
    Texture2D _tex;
    ushort[] _px;
    bool _dirty;
    float _nextUpload;
    RectInt _toUpload;      // cells changed since the last upload
    bool _anyToUpload;
    RectInt _changed;       // cells changed since the last slump, for the slumping
    bool _anyChanged;
    RectInt _touched;       // every cell ever changed, for the ground that flows back
    bool _anyTouched;
    bool _recovers;
    float _nextRecover, _lastRecover = -1f;
    readonly List<ContactPoint> _contacts = new List<ContactPoint>();
    // bodies already seated: one that first touches the ground already pressed into it (placed half buried)
    readonly HashSet<int> _seated = new HashSet<int>();

    static readonly int IdTex = Shader.PropertyToID("_IF_GroundDent"), IdRect = Shader.PropertyToID("_IF_GroundDentRect"),
        IdTexel = Shader.PropertyToID("_IF_GroundDentTexel");

    /// <summary>Set up on the terrain's collider from physics.json "ground" and its grid file;
    /// false (and nothing done) when no soft ground lies round the viewer.</summary>
    public bool Init(object ground, byte[] bin, Transform root, Collider terrain)
    {
        int gn = BundleJson.I(ground, "n", 0);
        var gorg = BundleJson.Floats(ground, "origin");
        float gdx = BundleJson.F(ground, "dx", 0f);
        var mats = BundleJson.Arr(ground, "materials");
        if (gn <= 0 || gorg == null || gorg.Length < 2 || gdx <= 0f || mats == null || mats.Count == 0 || bin == null || bin.Length < gn * gn)
            return false;
        _mats = new Mat[mats.Count];
        bool anySoft = false;
        for (int k = 0; k < mats.Count; k++)
        {
            var m = mats[k];
            var fr = BundleJson.Floats(m, "friction");
            var mat = new Mat
            {
                bearingPa = Mathf.Max(BundleJson.F(m, "bearingKpa", 1e6f), 0f) * 1000f,
                perMetrePa = Mathf.Max(BundleJson.F(m, "bearingPerMKpa", 0f), 0f) * 1000f,
                maxDepth = Mathf.Max(BundleJson.F(m, "maxDepthM", 0f), 0f),
                rim = Mathf.Clamp01(BundleJson.F(m, "rim", 0f)),
                tanRepose = Mathf.Tan(Mathf.Clamp(BundleJson.F(m, "reposeDeg", 90f), 1f, 89.5f) * Mathf.Deg2Rad),
                recoverS = Mathf.Max(BundleJson.F(m, "recoveryS", 0f), 0f),
                bounce = Mathf.Clamp01(BundleJson.F(m, "restitution", 0.2f)),
                staticF = fr != null && fr.Length > 0 ? Mathf.Max(fr[0], 0f) : 0.6f,
                dynamicF = fr != null && fr.Length > 1 ? Mathf.Max(fr[1], 0f) : 0.5f,
                darken = Mathf.Clamp01(BundleJson.F(m, "darken", 0f)),
            };
            mat.soft = mat.maxDepth > 1e-4f;
            _recovers |= mat.soft && mat.recoverS > 0f;
            _mats[k] = mat;
        }

        // The patch: centred on the ground grid's centre (the capture point), in GL cells.
        _n = Mathf.Max(16, cells);
        _dx = patchM / _n;
        float cx = gorg[0] + gn * gdx * 0.5f, cz = gorg[1] + gn * gdx * 0.5f;
        _x0 = cx - patchM * 0.5f; _z0 = cz - patchM * 0.5f;
        _matOf = new byte[_n * _n];
        for (int j = 0; j < _n; j++)
        {
            int gz = Mathf.Clamp(Mathf.FloorToInt((_z0 + (j + 0.5f) * _dx - gorg[1]) / gdx), 0, gn - 1);
            for (int i = 0; i < _n; i++)
            {
                int gx = Mathf.Clamp(Mathf.FloorToInt((_x0 + (i + 0.5f) * _dx - gorg[0]) / gdx), 0, gn - 1);
                byte m = bin[gz * gn + gx];
                if (m >= _mats.Length) m = 0;
                _matOf[j * _n + i] = m;
                anySoft |= _mats[m].soft;
            }
        }
        if (!anySoft) return false;

        _h = new float[_n * _n];
        _pack = new float[_n * _n];
        _px = new ushort[_n * _n * 2];
        _root = root;
        _rootPos = root.position;
        _collider = terrain;
        _tex = new Texture2D(_n, _n, TextureFormat.RGHalf, false, true)
        {
            name = "ground dents", wrapMode = TextureWrapMode.Clamp, filterMode = FilterMode.Bilinear,
        };
        _tex.SetPixelData(_px, 0);
        _tex.Apply(false, false);
        Shader.SetGlobalTexture(IdTex, _tex);
        Shader.SetGlobalVector(IdRect, new Vector4(_x0, _z0, 1f / patchM, 1f));
        Shader.SetGlobalFloat(IdTexel, 1f / _n);

        terrain.hasModifiableContacts = true;
        Active = this;
        Physics.ContactModifyEvent += OnModify;
        Physics.ContactModifyEventCCD += OnModify;
        int soft = 0;
        for (int k = 0; k < _matOf.Length; k++) if (_mats[_matOf[k]].soft) soft++;
        Debug.Log($"[IFGround] {_n}x{_n} cells at {_dx * 100f:F1} cm over {patchM:F0} m, {100f * soft / _matOf.Length:F0}% of it soft, {_mats.Length} material(s)");
        return true;
    }

    void OnDestroy()
    {
        Physics.ContactModifyEvent -= OnModify;
        Physics.ContactModifyEventCCD -= OnModify;
        if (Active == this)
        {
            Active = null;
            Shader.SetGlobalVector(IdRect, Vector4.zero);
        }
        if (_tex != null) Destroy(_tex);
    }

    // ── the frame: from GL to the patch ─────────────────────────────────────────
    int CellAt(Vector3 world, out int i, out int j)
    {
        float gx = -(world.x - _rootPos.x), gz = world.z - _rootPos.z;
        i = Mathf.FloorToInt((gx - _x0) / _dx);
        j = Mathf.FloorToInt((gz - _z0) / _dx);
        return i >= 0 && j >= 0 && i < _n && j < _n ? j * _n + i : -1;
    }

    // ── contacts: the physics engine's, before it solves them ───────────────────
    // Lowers each contact by the dent under it (a body sits in its own dent) and gives it the
    // ground's bounce and friction. Reads only what the main thread wrote between steps.
    static void OnModify(PhysicsScene scene, NativeArray<ModifiableContactPair> pairs)
    {
        var g = Active;
        if (g == null || g._h == null) return;
        for (int p = 0; p < pairs.Length; p++)
        {
            var pair = pairs[p];
            for (int c = 0; c < pair.contactCount; c++)
            {
                int k = g.CellAt(pair.GetPoint(c), out _, out _);
                if (k < 0) continue;
                var m = g._mats[g._matOf[k]];
                float h = g._h[k];
                if (h != 0f) pair.SetSeparation(c, pair.GetSeparation(c) - h);
                pair.SetBounciness(c, m.bounce);
                pair.SetStaticFriction(c, m.staticF);
                pair.SetDynamicFriction(c, m.dynamicF);
            }
        }
    }

    // ── the loads: every body that touches the terrain ──────────────────────────
    void OnCollisionEnter(Collision c) => Load(c, true);
    void OnCollisionStay(Collision c) => Load(c, false);

    void Load(Collision c, bool impact)
    {
        if (_h == null || c.rigidbody == null || c.contactCount == 0) return;
        _rootPos = _root != null ? _root.position : _rootPos;
        c.GetContacts(_contacts);
        Vector3 at = Vector3.zero, normal = Vector3.zero;
        for (int k = 0; k < _contacts.Count; k++) { at += _contacts[k].point; normal += _contacts[k].normal; }
        at /= _contacts.Count;
        if (normal.sqrMagnitude < 1e-8f) return;
        normal.Normalize();
        int cell = CellAt(at, out _, out _);
        if (cell < 0) return;
        var mat = _mats[_matOf[cell]];
        if (!mat.soft) return;
        // the body as a sphere of its mean half-size: the contact patch a^2 = 2 R z
        Vector3 e = c.collider.bounds.extents;
        float R = Mathf.Max((e.x + e.y + e.z) / 3f, 0.01f);
        if (_seated.Add(c.rigidbody.GetInstanceID()))
        {
            // its first touch: if it is already in the ground deeper than its weight would press it (a stone the
            // scene set half buried), that is its dent, so the solver does not push it out
            float pen = 0f;
            for (int k = 0; k < _contacts.Count; k++) pen = Mathf.Max(pen, -_contacts[k].separation);
            if (pen > 1e-3f) Stamp(at, R, Mathf.Min(pen, mat.maxDepth));
        }
        float z;
        if (impact)
        {
            float vn = Mathf.Abs(Vector3.Dot(c.relativeVelocity, normal));
            float energy = 0.5f * c.rigidbody.mass * vn * vn * (1f - mat.bounce * mat.bounce);
            z = ImpactDepth(mat, energy, R);
        }
        else
        {
            float f = Mathf.Abs(Vector3.Dot(c.impulse, normal)) / Mathf.Max(Time.fixedDeltaTime, 1e-4f);
            z = RestDepth(mat, f, R);
        }
        if (z > 1e-4f) Stamp(at, R, z);
    }

    static float RestDepth(Mat m, float force, float R)
    {
        float a = m.perMetrePa * 2f * Mathf.PI * R, b = m.bearingPa * 2f * Mathf.PI * R;
        float z = a > 1e-6f ? (-b + Mathf.Sqrt(b * b + 4f * a * force)) / (2f * a) : force / Mathf.Max(b, 1e-6f);
        return Mathf.Min(z, m.maxDepth);
    }

    static float ImpactDepth(Mat m, float energy, float R)
    {
        float lo = 0f, hi = m.maxDepth;
        float k = 2f * Mathf.PI * R;
        if (k * (m.bearingPa * hi * hi * 0.5f + m.perMetrePa * hi * hi * hi / 3f) <= energy) return hi;
        for (int it = 0; it < 24; it++)
        {
            float z = 0.5f * (lo + hi);
            if (k * (m.bearingPa * z * z * 0.5f + m.perMetrePa * z * z * z / 3f) < energy) lo = z; else hi = z;
        }
        return 0.5f * (lo + hi);
    }

    // The body's shape pressed z into the ground at `at` (only ever deeper), the volume it pushed
    // heaped round it by each cell's rim share; packed ground darkens.
    void Stamp(Vector3 at, float R, float z)
    {
        CellAt(at, out int ci, out int cj);
        float gx = -(at.x - _rootPos.x), gz = at.z - _rootPos.z;
        float a = Mathf.Sqrt(Mathf.Max(2f * R * z - z * z, 0f));
        a = Mathf.Max(a, 0.75f * _dx);
        float ring = Mathf.Max(0.8f * a, 2f * _dx);
        int reach = Mathf.CeilToInt((a + ring) / _dx) + 1;
        float cellArea = _dx * _dx, pushed = 0f;
        int i0 = Mathf.Max(ci - reach, 0), i1 = Mathf.Min(ci + reach, _n - 1);
        int j0 = Mathf.Max(cj - reach, 0), j1 = Mathf.Min(cj + reach, _n - 1);
        if (i0 > i1 || j0 > j1) return;
        for (int j = j0; j <= j1; j++)
        {
            float dz = _z0 + (j + 0.5f) * _dx - gz;
            for (int i = i0; i <= i1; i++)
            {
                float dxm = _x0 + (i + 0.5f) * _dx - gx;
                float r = Mathf.Sqrt(dxm * dxm + dz * dz);
                if (r >= a) continue;
                int k = j * _n + i;
                var m = _mats[_matOf[k]];
                if (!m.soft) continue;
                // the sphere's own surface at this radius, never past this ground's loose layer
                float d = Mathf.Min(z - (R - Mathf.Sqrt(Mathf.Max(R * R - r * r, 0f))), m.maxDepth);
                if (d <= 0f || -d >= _h[k]) continue;
                pushed += (_h[k] + d) * cellArea * m.rim;
                _h[k] = -d;
                _pack[k] = Mathf.Max(_pack[k], m.darken * Mathf.Clamp01(d / 0.005f));
            }
        }
        if (pushed > 0f)
        {
            // the heap: a raised ring just outside the patch, as a sine across its width
            float wsum = 0f;
            for (int pass = 0; pass < 2; pass++)
            {
                for (int j = j0; j <= j1; j++)
                {
                    float dz = _z0 + (j + 0.5f) * _dx - gz;
                    for (int i = i0; i <= i1; i++)
                    {
                        float dxm = _x0 + (i + 0.5f) * _dx - gx;
                        float r = Mathf.Sqrt(dxm * dxm + dz * dz);
                        if (r < a || r > a + ring) continue;
                        int k = j * _n + i;
                        if (!_mats[_matOf[k]].soft) continue;
                        float w = Mathf.Sin(Mathf.PI * (r - a) / ring);
                        if (pass == 0) wsum += w;
                        else if (wsum > 0f) _h[k] += pushed / cellArea * w / wsum;
                    }
                }
            }
        }
        Mark(new RectInt(i0, j0, i1 - i0 + 1, j1 - j0 + 1));
    }

    void Mark(RectInt r)
    {
        _changed = _anyChanged ? Union(_changed, r) : r; _anyChanged = true;
        _touched = _anyTouched ? Union(_touched, r) : r; _anyTouched = true;
        Dirty(r);
    }

    void Dirty(RectInt r)
    {
        _toUpload = _anyToUpload ? Union(_toUpload, r) : r; _anyToUpload = true;
        _dirty = true;
    }

    static RectInt Union(RectInt a, RectInt b)
    {
        int x0 = Mathf.Min(a.xMin, b.xMin), y0 = Mathf.Min(a.yMin, b.yMin);
        int x1 = Mathf.Max(a.xMax, b.xMax), y1 = Mathf.Max(a.yMax, b.yMax);
        return new RectInt(x0, y0, x1 - x0, y1 - y0);
    }

    // ── the grains: slumping to the angle of repose, flowing back, and the upload ─
    void Update()
    {
        if (_h == null) return;
        if (_root != null) _rootPos = _root.position;
        if (_anyChanged)
        {
            var r = _changed;
            int x0 = Mathf.Max(r.xMin - 2, 0), y0 = Mathf.Max(r.yMin - 2, 0);
            int x1 = Mathf.Min(r.xMax + 2, _n), y1 = Mathf.Min(r.yMax + 2, _n);
            bool moved = false;
            for (int p = 0; p < slumpPasses; p++) moved |= Slump(x0, y0, x1, y1);
            if (moved) { _changed = new RectInt(x0, y0, x1 - x0, y1 - y0); Dirty(_changed); }
            else _anyChanged = false;
        }
        if (_recovers && _anyTouched && Time.time >= _nextRecover)
        {
            float dt = _lastRecover < 0f ? 0f : Time.time - _lastRecover;
            _lastRecover = Time.time;
            _nextRecover = Time.time + 0.25f;
            if (dt > 0f) Recover(dt);
        }
        if (_dirty && Time.time >= _nextUpload)
        {
            _nextUpload = Time.time + 1f / Mathf.Max(uploadHz, 1f);
            Upload();
        }
    }

    // One pass: wherever two neighbouring soft cells differ by more than their grains hold, half
    // the excess moves down the slope (mass kept). True when anything moved.
    bool Slump(int x0, int y0, int x1, int y1)
    {
        bool moved = false;
        for (int j = y0; j < y1; j++)
        {
            for (int i = x0; i < x1; i++)
            {
                int k = j * _n + i;
                var m = _mats[_matOf[k]];
                if (!m.soft) continue;
                if (i + 1 < x1) moved |= Settle(k, k + 1, m);
                if (j + 1 < y1) moved |= Settle(k, k + _n, m);
            }
        }
        return moved;
    }

    bool Settle(int a, int b, Mat ma)
    {
        var mb = _mats[_matOf[b]];
        if (!mb.soft) return false;
        float hold = Mathf.Min(ma.tanRepose, mb.tanRepose) * _dx;
        float d = _h[a] - _h[b];
        float excess = Mathf.Abs(d) - hold;
        if (excess <= 1e-5f) return false;
        float move = 0.25f * excess * Mathf.Sign(d);
        // never below a cell's loose layer
        float newB = _h[b] + move, newA = _h[a] - move;
        if (newA < -ma.maxDepth || newB < -mb.maxDepth) return false;
        _h[a] = newA; _h[b] = newB;
        return true;
    }

    void Recover(float dt)
    {
        var r = _touched;
        bool any = false;
        for (int j = r.yMin; j < r.yMax; j++)
        {
            for (int i = r.xMin; i < r.xMax; i++)
            {
                int k = j * _n + i;
                var m = _mats[_matOf[k]];
                if (!m.soft || m.recoverS <= 0f || (_h[k] == 0f && _pack[k] == 0f)) continue;
                float f = Mathf.Exp(-dt / m.recoverS);
                _h[k] *= f; _pack[k] *= f;
                if (Mathf.Abs(_h[k]) < 1e-5f) _h[k] = 0f;
                if (_pack[k] < 1e-4f) _pack[k] = 0f;
                any = true;
            }
        }
        if (any) Dirty(r);
    }

    void Upload()
    {
        _dirty = false;
        if (_anyToUpload)
        {
            var r = _toUpload;
            for (int j = r.yMin; j < r.yMax; j++)
            {
                for (int i = r.xMin; i < r.xMax; i++)
                {
                    int k = j * _n + i;
                    _px[2 * k] = Mathf.FloatToHalf(_h[k]);
                    _px[2 * k + 1] = Mathf.FloatToHalf(_pack[k]);
                }
            }
            _anyToUpload = false;
        }
        _tex.SetPixelData(_px, 0);
        _tex.Apply(false, false);
    }

    /// <summary>The dent under a point (m, down negative), 0 off the patch; for the debug view and tests.</summary>
    public float OffsetAt(Vector3 world)
    {
        int k = _h != null ? CellAt(world, out _, out _) : -1;
        return k >= 0 ? _h[k] : 0f;
    }
}
