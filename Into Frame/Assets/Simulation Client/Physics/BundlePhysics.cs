using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// A bundle's physics (docs/viewer/FORMAT.md "physics"; physics.json and its two grid files):
/// the wind field, the plants' sway response, the water's height field with its floating
/// boats, and Unity rigid bodies and colliders from the per-model numbers. BundleSceneLoader
/// creates one on the bundle's root when the manifest names a physics file and its `physics`
/// box is ticked; everything here is destroyed with that root.
///
/// What is what, by `bodies[key].body`:
///   static, rooted  fixed colliders (box; a capsule for a trunk), near the capture point only
///   floating        the bundle's movers: they keep their course, the water grid gives heave, pitch, roll
///   dynamic         real Rigidbodies (mass, friction, bounce from the bundle) with the wind's drag
///                   and buoyancy. No bundle marks anything dynamic yet: raise `dynamicBelowKg` on the
///                   loader to turn light statics (benches, bollards, small rocks) into rigid bodies.
/// See PHYSICS.md beside this file.
/// </summary>
public class BundlePhysics : MonoBehaviour
{
    [Header("What to build")]
    public bool staticColliders = true;
    [Tooltip("Statics lighter than this become dynamic rigid bodies (0: only those the bundle marks dynamic).")]
    public float dynamicBelowKg = 0f;
    public int maxDynamicInstances = 64;
    [Tooltip("Fixed colliders are made within this distance of the capture point.")]
    public float colliderRadiusM = 60f;
    public int maxStaticColliders = 600;
    [Tooltip("Add the wind controller (speed, direction, gust) and the interactor (push, grab, poke the water, throw).")]
    public bool userControls = true;
    [Tooltip("Models the bundle's blocks call a skeleton (hanging, sheet, rope, or a cantilever that does not sway by the wind grid) become jointed bones when they have at most this many instances.")]
    public int maxJointedInstances = 24;
    public int JointedCount { get; private set; }

    public WindGrid Wind { get; private set; }
    public WaterGrid Water { get; private set; }
    public IFPlantBreak Breaks { get; private set; }
    public int DynamicCount { get; private set; }
    public int ColliderCount { get; private set; }

    /// <summary>A swaying instance near the capture point, for the debug view's skeletons.</summary>
    public struct SwaySample { public string sliceKey; public Vector3 position; public float scale; }
    public readonly List<SwaySample> swaySamples = new List<SwaySample>();

    object _phys;
    object _ground;          // physics.json "ground": what the ground is made of and how it gives (IFGround)
    byte[] _groundBin;
    public IFGround Ground { get; private set; }
    Dictionary<string, object> _bodies, _swayModels, _skeletons, _objects;
    List<object> _slices;
    Transform _colliders, _dynamics;
    readonly Dictionary<int, WaterGrid.Body> _moverBodies = new Dictionary<int, WaterGrid.Body>();
    readonly Dictionary<string, PhysicsMaterial> _materials = new Dictionary<string, PhysicsMaterial>();
    float _stepWas, _bounceWas;

    public static BundlePhysics Build(GameObject root, object phys, byte[] windBin, byte[] waterBin, float dynamicBelowKg, bool debugView,
                                      byte[] groundBin = null)
    {
        var bp = root.AddComponent<BundlePhysics>();
        bp._ground = BundleJson.Obj(phys, "ground");
        bp._groundBin = groundBin;
        bp.dynamicBelowKg = dynamicBelowKg;
        bp._phys = phys;
        bp._bodies = BundleJson.Obj(phys, "bodies") ?? new Dictionary<string, object>();
        var sway = BundleJson.Obj(phys, "sway");
        bp._swayModels = BundleJson.Obj(sway, "models") ?? new Dictionary<string, object>();
        bp._slices = BundleJson.Arr(sway, "slices") ?? new List<object>();
        bp._skeletons = BundleJson.Obj(phys, "skeletons") ?? new Dictionary<string, object>();
        // physics blocks (physics.json version 2, "objects"): kind, mass, friction, drag and skeleton per model
        bp._objects = BundleJson.Obj(phys, "objects") ?? new Dictionary<string, object>();

        var wind = BundleJson.Obj(phys, "wind");
        if (wind != null)
        {
            var go = new GameObject("wind grid");
            go.transform.SetParent(root.transform, false);
            bp.Wind = go.AddComponent<WindGrid>();
            bp.Wind.Init(wind, bp._slices, BundleJson.F(sway, "gain", 1f), windBin, root.transform);
        }
        var water = BundleJson.Obj(phys, "water");
        if (water != null)
        {
            var go = new GameObject("water grid");
            go.transform.SetParent(root.transform, false);
            var wg = go.AddComponent<WaterGrid>();
            if (wg.Init(water, waterBin, root.transform))
            {
                bp.Water = wg;
                go.AddComponent<WaterRipples>().Init(wg);
                go.AddComponent<WindWaves>().Init(wg, wg.WetAreaM2);
                go.AddComponent<IFSurf>().Init(wg);
                var list = BundleJson.Arr(water, "bodies") ?? new List<object>();
                foreach (var b in list)
                {
                    if (wg.bodies.Count >= WaterGrid.MaxBodies) break;
                    var body = new WaterGrid.Body
                    {
                        mover = BundleJson.I(b, "mover", -1), key = BundleJson.S(b, "key"),
                        length = Mathf.Max(BundleJson.F(b, "lengthM", 10f), 0.5f), beam = Mathf.Max(BundleJson.F(b, "beamM", 3f), 0.3f),
                        mass = Mathf.Max(BundleJson.F(b, "massKg", 5000f), 1f), height = Mathf.Max(BundleJson.F(b, "heightM", 2f), 0.2f),
                        dampingRatio = BundleJson.F(b, "dampingRatio", 0.35f),
                        headingOffsetRad = BundleJson.F(b, "headingOffsetDeg", 0f) * Mathf.Deg2Rad,
                        underway = BundleJson.B(b, "underway"),
                    };
                    var fb = bp.Block(body.key);
                    if (fb != null && IFPhysicsBlock.Kind(fb) == "floating")
                    {
                        // the block's reading of the hull overrides the water section's prior
                        body.mass = Mathf.Max(IFPhysicsBlock.F(fb, body.mass, "mass_kg"), 1f);
                        body.dampingRatio = Mathf.Clamp(IFPhysicsBlock.F(fb, body.dampingRatio, "buoyancy", "damping_ratio"), 0.02f, 1f);
                    }
                    wg.AddBody(body);
                    if (body.mover >= 0) bp._moverBodies[body.mover] = body;
                }
            }
            else Destroy(go);
        }
        bp.Breaks = root.AddComponent<IFPlantBreak>();
        bp.Breaks.Begin(bp);
        IFPlantTouch.Begin(root.transform, bp._slices, k => IFPhysicsBlock.F(bp.Block(k), 0f, "mass_kg"));
        // small fast things (a thrown rock) need finer steps than Unity's 50 a second, and its
        // default drops every bounce slower than 2 m/s; both go back when the bundle does
        bp._stepWas = Time.fixedDeltaTime; bp._bounceWas = Physics.bounceThreshold;
        Time.fixedDeltaTime = Mathf.Min(Time.fixedDeltaTime, 0.01f);
        Physics.bounceThreshold = 0.5f;
        if (debugView) root.AddComponent<PhysicsDebugView>();
        // the user's controls: the wind (speed, direction, a gust) and a hand on bodies and water
        if (bp.userControls)
        {
            if (bp.Wind != null) root.AddComponent<IFWindController>();
            root.AddComponent<IFInteractor>();
        }
        Debug.Log($"[BundlePhysics] wind {(bp.Wind != null && bp.Wind.Ready ? $"{bp.Wind.Size}x{bp.Wind.Size} at {bp.Wind.CellSize:F2} m" : "analytic")}, " +
                  $"{bp._slices.Count} sway slice(s), water {(bp.Water != null ? $"{bp.Water.Size}x{bp.Water.Size} at {bp.Water.CellSize:F2} m, {bp.Water.bodies.Count} floating" : "none")}");
        return bp;
    }

    /// <summary>The loader's terrain, with its collider: it takes the ground's dents when the bundle
    /// says what the ground is made of (FORMAT "physics.ground") and some of it is soft.</summary>
    public void GroundUnder(GameObject terrain)
    {
        if (_ground == null || _groundBin == null || Ground != null) return;
        var col = terrain.GetComponent<Collider>();
        if (col == null) return;
        var g = terrain.AddComponent<IFGround>();
        if (g.Init(_ground, _groundBin, transform, col)) Ground = g;
        else Destroy(g);
    }

    // ── what the loader asks while it places things ────────────────────────────
    /// <summary>The sway response slice a static model bends by, or -1 (the analytic sway).</summary>
    public int SwaySlice(string key)
    {
        if (Wind == null || !Wind.Ready || Wind.SliceCount == 0) return -1;
        int s = BundleJson.I(_swayModels, key, -1);
        return s >= 0 && s < Wind.SliceCount ? s : -1;
    }

    /// <summary>The sway response slice of a vegetation kind named by its key (the grass field's
    /// "grass_field" is a slice but no model), or -1.</summary>
    public int SwaySliceOfKind(string key)
    {
        if (Wind == null || !Wind.Ready || key == null) return -1;
        int n = Mathf.Min(_slices.Count, Wind.SliceCount);
        for (int i = 0; i < n; i++) if (BundleJson.S(_slices[i], "key") == key) return i;
        return SwaySlice(key);
    }

    public object SkeletonOfSlice(int slice)
    {
        if (slice < 0 || slice >= _slices.Count) return null;
        string k = BundleJson.S(_slices[slice], "key");
        return k != null && _skeletons.TryGetValue(k, out var s) ? s : null;
    }

    public string SliceKey(int slice) => slice >= 0 && slice < _slices.Count ? BundleJson.S(_slices[slice], "key", "") : "";

    public void NoteSwayInstances(string key, int slice, Matrix4x4[] world, Vector3 centre)
    {
        if (slice < 0 || swaySamples.Count >= 48) return;
        int step = Mathf.Max(1, world.Length / 6);
        for (int i = 0; i < world.Length && swaySamples.Count < 48; i += step)
        {
            Vector3 p = world[i].GetPosition();
            if ((p - centre).sqrMagnitude > 40f * 40f) continue;
            swaySamples.Add(new SwaySample { sliceKey = SliceKey(slice), position = p, scale = Mathf.Max(world[i].lossyScale.y, 1e-3f) });
        }
    }

    /// <summary>The model's physics block (FORMAT "physics.objects"), or null in a version 1 bundle.</summary>
    public object Block(string key)
    {
        if (_objects == null || key == null) return null;
        return _objects.TryGetValue(key, out var o) ? o : null;
    }

    string BodyKind(string key) => BundleJson.S(BundleJson.Obj(_bodies, key), "body", "static");

    /// <summary>True when this static model's instances should be GameObjects with Rigidbodies
    /// instead of an instanced batch.</summary>
    public bool WantsObjects(string key, int count, bool sways)
    {
        var block = Block(key);
        if (block != null)
        {
            string kind = IFPhysicsBlock.Kind(block);
            if (kind == "rigid") return count <= maxDynamicInstances;
            // a skeleton the wind grid does not already bend (a flag, a hanging lamp, a rope; a lone mast)
            if (kind == "skeleton" && !sways && IFPhysicsBlock.Archetype(block) != "" && BundleJson.Obj(block, "skeleton") != null)
                return count <= maxJointedInstances && IFPhysicsBlock.Archetype(block) != "moored";
            // the agent looked at it and called it fixed (a lamp post, a bollard): it is, however light
            if (kind == "static") return false;
        }
        if (sways || count > maxDynamicInstances) return false;
        var b = BundleJson.Obj(_bodies, key);
        if (b == null) return false;
        string body = BundleJson.S(b, "body", "static");
        if (body == "dynamic") return true;
        float mass = BundleJson.F(b, "massKg", float.PositiveInfinity);
        // a sheet (a bridge's walk, a facade) has no volume and so a mass of 0: unknown, not light
        return dynamicBelowKg > 0f && body == "static" && mass > 0f && mass <= dynamicBelowKg;
    }

    PhysicsMaterial MaterialFor(string key)
    {
        if (_materials.TryGetValue(key, out var pm)) return pm;
        var b = BundleJson.Obj(_bodies, key);
        var fr = BundleJson.Floats(b, "friction");
        // the bundle's restitution is this object's own fall; what a rock knocks against is its material
        float bounce = Mathf.Clamp01(BundleJson.F(b, "restitution", 0.1f));
        if (IFBody.Material(IFPhysicsBlock.S(Block(key), "", "material"), out _, out float hard)) bounce = hard;
        pm = new PhysicsMaterial($"bundle {key}")
        {
            staticFriction = fr != null && fr.Length > 0 ? fr[0] : 0.6f,
            dynamicFriction = fr != null && fr.Length > 1 ? fr[1] : 0.45f,
            bounciness = bounce,
        };
        _materials[key] = pm;
        return pm;
    }

    /// <summary>The trunk AddStaticColliders gave the plant of this model rooted here, or null.</summary>
    public CapsuleCollider TrunkAt(string key, Vector3 root)
    {
        if (_colliders == null) return null;
        foreach (Transform t in _colliders)
            if (t.name == key && (t.position - root).sqrMagnitude < 0.01f) return t.GetComponent<CapsuleCollider>();
        return null;
    }

    /// <summary>True for a collider AddStaticColliders made (not the terrain's own).</summary>
    public static bool IsPlacedCollider(Collider c) =>
        c != null && c.transform.parent != null && c.transform.parent.name == "colliders";

    /// <summary>One instance of a model that WantsObjects: a collider, a Rigidbody with the
    /// bundle's mass, the wind's drag and buoyancy. It starts asleep, resting where it was placed.</summary>
    public void MakeDynamic(string key, GameObject go, Bounds localBounds)
    {
        if (_dynamics == null)
        {
            _dynamics = new GameObject("dynamic bodies").transform;
            _dynamics.SetParent(transform, false);
        }
        go.transform.SetParent(_dynamics, true);
        var block = Block(key);
        if (block != null && IFPhysicsBlock.Kind(block) == "skeleton")
        {
            // held somewhere and free elsewhere: bones and joints in Unity's solver, the mesh skinned to them
            var js = IFJointSkeleton.Build(go, key, block);
            if (js != null) { js.Bind(); JointedCount++; return; }
        }
        if (block != null && IFPhysicsBlock.Has(block, "mass_kg") && IFPhysicsBlock.Kind(block) != "static")
        {
            IFPhysicsObject.Setup(go, key, block, localBounds, Water != null);
            DynamicCount++;
            return;
        }
        var b = BundleJson.Obj(_bodies, key);
        var box = go.AddComponent<BoxCollider>();
        box.center = localBounds.center;
        box.size = Vector3.Max(localBounds.size, Vector3.one * 1e-3f);
        box.sharedMaterial = MaterialFor(key);
        var rb = go.AddComponent<Rigidbody>();
        rb.mass = Mathf.Clamp(BundleJson.F(b, "massKg", 20f), 0.05f, 1e5f);
        rb.collisionDetectionMode = CollisionDetectionMode.Continuous;
        rb.interpolation = RigidbodyInterpolation.Interpolate;
        rb.maxDepenetrationVelocity = 1f;      // placed a little into the ground: ease out, do not jump
        rb.Sleep();
        IFBody.Attach(go, 0f, Water != null);
        DynamicCount++;
    }

    /// <summary>Fixed colliders for a static or rooted model's instances near the capture point.</summary>
    public void AddStaticColliders(string key, Bounds localBounds, List<Mesh> meshes, Matrix4x4[] world, Vector3 centre)
    {
        if (!staticColliders || ColliderCount >= maxStaticColliders) return;
        string body = BodyKind(key);
        if (body != "static" && body != "rooted") return;
        string shape = BundleJson.S(BundleJson.Obj(_bodies, key), "collider", "box");
        if (shape == "none") return;
        Vector3 size = localBounds.size;
        // A model that is a whole street's paving, kerbs or railings is hollow: one box round it
        // would be solid where people stand, and throw out whatever starts inside it. Those (and
        // whatever the bundle calls "mesh") collide by their own triangles.
        bool byMesh = shape == "mesh" || (shape == "box" && body != "rooted" && size.x > 4f && size.z > 4f);
        foreach (var m in world)
        {
            // a flower is not a post: low plants stop nothing and bend instead (IFPlantTouch)
            if (body == "rooted" && size.y * Mathf.Abs(m.lossyScale.y) < 1.5f) continue;
            if (ColliderCount >= maxStaticColliders) break;
            Vector3 pos = m.GetPosition();
            Vector3 scl = m.lossyScale;
            float reach = 0.5f * Mathf.Max(size.x * Mathf.Abs(scl.x), size.z * Mathf.Abs(scl.z));
            if (new Vector2(pos.x - centre.x, pos.z - centre.z).magnitude - reach > colliderRadiusM) continue;
            if (!byMesh && size.y * Mathf.Abs(scl.y) < 0.3f) continue;                    // paving and the like: the terrain's collider is the ground
            if (_colliders == null)
            {
                _colliders = new GameObject("colliders").transform;
                _colliders.SetParent(transform, false);
            }
            var go = new GameObject(key);
            go.transform.SetParent(_colliders, false);
            go.transform.SetPositionAndRotation(pos, m.rotation);
            go.transform.localScale = scl;
            if (body == "rooted" || shape == "capsule")
            {
                var cap = go.AddComponent<CapsuleCollider>();
                cap.direction = 1;
                cap.height = size.y;
                cap.radius = Mathf.Max(0.04f * size.y, 0.02f * Mathf.Max(size.x, size.z));   // a trunk, not the crown
                cap.center = new Vector3(localBounds.center.x, localBounds.center.y, localBounds.center.z);
                cap.sharedMaterial = MaterialFor(key);
            }
            else if (byMesh)
            {
                foreach (var mesh in meshes)
                {
                    if (mesh == null || mesh.vertexCount < 3) continue;
                    var mc = go.AddComponent<MeshCollider>();
                    mc.sharedMesh = mesh;                    // not convex: it never moves
                    mc.sharedMaterial = MaterialFor(key);
                }
            }
            else
            {
                var box = go.AddComponent<BoxCollider>();
                box.center = localBounds.center;
                box.size = Vector3.Max(size, Vector3.one * 1e-3f);
                box.sharedMaterial = MaterialFor(key);
            }
            ColliderCount++;
        }
    }

    readonly Dictionary<int, IFBoat> _boats = new Dictionary<int, IFBoat>();

    /// <summary>Move a boat by what acts on it (IFBoat) for dt seconds; path null: it is moored at
    /// rest. GL frame, radians. Null: the water does not float this mover.</summary>
    public IFBoat Sail(int moverIndex, List<Vector2> path, List<float> cum, float speed, Vector3 restGL, float restYaw, float dt)
    {
        if (Water == null || !Water.Ready || !Water.simulate || !_moverBodies.TryGetValue(moverIndex, out var b)) return null;
        if (!_boats.TryGetValue(moverIndex, out var boat))
            _boats[moverIndex] = boat = new IFBoat(b, Water, path, cum, speed, new Vector2(restGL.x, restGL.z), restYaw - b.headingOffsetRad);
        boat.Advance(dt);
        return boat;
    }

    // ── the boats ─────────────────────────────────────────────────────────────
    /// <summary>Tell the water where a mover is this frame (GL frame; heading NaN: its yaw less
    /// the body's own offset) and take its heave and tilt back. False: keep the bundle's bob.</summary>
    public bool FloatPose(int moverIndex, float xGL, float zGL, float yawRad, float headingRad, bool visible,
                          out float dy, out Quaternion tilt)
    {
        dy = 0f; tilt = Quaternion.identity;
        if (Water == null || !_moverBodies.TryGetValue(moverIndex, out var b)) return false;
        b.x = xGL; b.z = zGL;
        b.yaw = float.IsNaN(headingRad) ? yawRad - b.headingOffsetRad : headingRad;
        b.posed = visible;
        if (!Water.TryGetFloatPose(b, out dy, out Vector3 nGL)) return false;
        tilt = Quaternion.FromToRotation(Vector3.up, new Vector3(-nGL.x, nGL.y, nGL.z));
        return true;
    }

    /// <summary>The solid side of a mover the water floats (IFFloatingBody).</summary>
    public void MakeSolid(int moverIndex, string key, Transform shown)
    {
        if (_moverBodies.TryGetValue(moverIndex, out var b)) IFFloatingBody.Setup(shown, b, this, MaterialFor(key));
    }

    /// <summary>An impulse (world point, newton-seconds) on a body the water grid integrates: it
    /// heaves, pitches and rolls by it, and the water takes it from there.</summary>
    public void PushFloating(WaterGrid.Body b, Vector3 point, Vector3 impulse)
    {
        if (Water == null || b == null || !b.posed) return;
        Vector2 at = Water.WorldToGL(point);
        float dx = at.x - b.x, dz = at.y - b.z, jx = -impulse.x, jz = impulse.z;      // GL: x mirrored
        float fx = Mathf.Sin(b.yaw), fz = Mathf.Cos(b.yaw);
        float along = dx * fx + dz * fz, across = dx * fz - dz * fx;
        float jAlong = jx * fx + jz * fz, jAcross = jx * fz - jz * fx;
        float up = point.y - (transform.position.y + b.y + 0.5f * b.height);          // about its middle
        float Ip = b.mass * (b.length * b.length + b.height * b.height) / 12f, Ir = b.mass * (b.beam * b.beam + b.height * b.height) / 12f;
        b.wp += (impulse.y * along - jAlong * up) / Ip;
        b.wr += (impulse.y * across - jAcross * up) / Ir;
        b.vy += impulse.y / b.mass;
        if (!b.sailed) return;
        b.vx += jx / b.mass; b.vz += jz / b.mass;
        b.r += (jAcross * along - jAlong * across) / (b.mass * (b.length * b.length + b.beam * b.beam) / 12f);
    }

    void Update() => IFPlantTouch.Upload();

    void OnDestroy()
    {
        foreach (var pm in _materials.Values) if (pm != null) Destroy(pm);
        if (_stepWas > 0f) { Time.fixedDeltaTime = _stepWas; Physics.bounceThreshold = _bounceWas; }
    }
}
