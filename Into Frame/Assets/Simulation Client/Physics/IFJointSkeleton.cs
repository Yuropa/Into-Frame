using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// A skeleton from a physics block, run by Unity's own solver: one Rigidbody per bone, one
/// ConfigurableJoint per joint (an angular spring and damper with a swing limit), pins to the
/// world, gravity where the block says the bones weigh something, and the wind's drag on every
/// bone from WindGrid. Archetypes (server/physics/archetypes.py):
///
///   cantilever  clamped at its base: springs hold it upright, gravity off (the spring is the
///               effective stiffness its sway frequency shows)
///   hanging     pinned at its top, gravity on, free joints: a pendulum
///   sheet       strips of bones away from the held edge, gravity on (a flag, an awning)
///   rope        a chain between pins, gravity on
///   moored      a tether: a SpringJoint from the floating body to its anchor, slack inside
///               its rest length
///
/// The mesh follows the bones: Bind() skins it at run time, each vertex to its two nearest
/// bones by distance to the bone's segment. Instanced plants in their thousands keep the wind
/// grid's sway slices instead (BundlePhysics decides); this is for the few things that hang,
/// stream or stand alone.
/// UNCOMPILED: written without Unity. See PHYSICS.md "Object blocks".
/// </summary>
public class IFJointSkeleton : MonoBehaviour
{
    public string key, archetype;
    public float freqHz, dampingRatio, maxDeflectionDeg;
    [TextArea(2, 5)] public string sources;
    [Tooltip("Multiplies the wind's force on the bones.")]
    public float windGain = 1f;
    [Tooltip("Multiplies every joint's spring (1: the block's).")]
    public float stiffnessScale = 1f;

    public readonly List<Rigidbody> bones = new List<Rigidbody>();
    readonly List<float> _cdA = new List<float>();
    readonly List<ConfigurableJoint> _joints = new List<ConfigurableJoint>();
    readonly List<float> _k = new List<float>();
    Transform _rig;
    float _appliedScale = 1f;

    public static IFJointSkeleton Build(GameObject go, string key, object block)
    {
        var sk = BundleJson.Obj(block, "skeleton");
        var boneList = BundleJson.Arr(sk, "bones");
        if (sk == null || boneList == null || boneList.Count == 0) return null;
        var js = go.AddComponent<IFJointSkeleton>();
        js.key = key;
        js.archetype = BundleJson.S(sk, "archetype", "cantilever");
        js.freqHz = IFPhysicsBlock.F(sk, 0f, "freq_hz");
        js.dampingRatio = IFPhysicsBlock.F(sk, 0.1f, "damping_ratio");
        js.maxDeflectionDeg = IFPhysicsBlock.F(sk, 45f, "max_deflection_deg");
        js.sources = $"frequency {IFPhysicsBlock.Source(sk, "freq_hz")}\ndamping {IFPhysicsBlock.Source(sk, "damping_ratio")}\n" +
                     $"furthest lean {IFPhysicsBlock.Source(sk, "max_deflection_deg")}";
        bool gravity = BundleJson.B(sk, "gravity");
        float scale = go.transform.lossyScale.y;

        if (js.archetype == "moored") { js.BuildTether(go, sk, scale); return js; }

        js._rig = new GameObject("skeleton").transform;
        js._rig.SetParent(go.transform, false);
        var byName = new Dictionary<string, Rigidbody>();
        var joints = BundleJson.Arr(sk, "joints") ?? new List<object>();
        var jointOf = new Dictionary<string, object>();
        foreach (var j in joints) jointOf[BundleJson.S(j, "bone", "")] = j;
        var cdA = BundleJson.Floats(BundleJson.Obj(sk, "drag"), "cdA_m2");
        var pinned = new HashSet<string>();
        foreach (var p in BundleJson.Arr(sk, "pins") ?? new List<object>()) pinned.Add(BundleJson.S(p, "bone", "") + ":" + BundleJson.S(p, "at", "head"));

        for (int i = 0; i < boneList.Count; i++)
        {
            var b = boneList[i];
            string name = BundleJson.S(b, "name", $"bone{i}");
            Vector3 head = IFPhysicsBlock.Point(b, "head"), tail = IFPhysicsBlock.Point(b, "tail");
            var t = new GameObject(name).transform;
            t.SetParent(js._rig, false);
            t.localPosition = head;
            Vector3 along = tail - head;
            if (along.sqrMagnitude > 1e-10f) t.localRotation = Quaternion.FromToRotation(Vector3.up, along.normalized);
            var rb = t.gameObject.AddComponent<Rigidbody>();
            rb.mass = Mathf.Max(BundleJson.F(b, "mass_kg", 0.1f) * scale * scale * scale, 1e-3f);
            rb.centerOfMass = new Vector3(0f, 0.5f * along.magnitude, 0f);
            rb.useGravity = gravity;
            rb.angularDamping = 0.05f;
            rb.interpolation = RigidbodyInterpolation.Interpolate;
            // a thin capsule along the bone so it has inertia and can be pushed
            var cap = t.gameObject.AddComponent<CapsuleCollider>();
            cap.direction = 1; cap.height = along.magnitude; cap.center = rb.centerOfMass;
            cap.radius = Mathf.Max(0.04f * along.magnitude, 0.01f);
            byName[name] = rb;
            js.bones.Add(rb);
            js._cdA.Add((cdA != null && i < cdA.Length ? cdA[i] : 0f) * scale * scale);

            string parent = BundleJson.S(b, "parent");
            bool toWorld = parent == null || !byName.ContainsKey(parent);
            if (toWorld && !pinned.Contains(name + ":head") && i > 0) continue;       // a free end
            var cj = t.gameObject.AddComponent<ConfigurableJoint>();
            cj.connectedBody = toWorld ? null : byName[parent];                       // null: the world
            cj.anchor = Vector3.zero;
            cj.autoConfigureConnectedAnchor = true;
            cj.xMotion = cj.yMotion = cj.zMotion = ConfigurableJointMotion.Locked;
            jointOf.TryGetValue(name, out var jd);
            float k = BundleJson.F(jd, "k", 0f) * scale * scale * scale, d = BundleJson.F(jd, "d", 0f) * scale * scale * scale;
            float limit = Mathf.Clamp(BundleJson.F(jd, "limit_deg", 60f), 1f, 177f);
            cj.angularXMotion = cj.angularYMotion = cj.angularZMotion = ConfigurableJointMotion.Limited;
            cj.lowAngularXLimit = new SoftJointLimit { limit = -limit };
            cj.highAngularXLimit = new SoftJointLimit { limit = limit };
            cj.angularZLimit = new SoftJointLimit { limit = limit };
            cj.angularYLimit = new SoftJointLimit { limit = js.archetype == "cantilever" ? 3f : 20f };   // twist about the bone
            cj.rotationDriveMode = RotationDriveMode.Slerp;
            cj.slerpDrive = new JointDrive { positionSpring = k, positionDamper = d, maximumForce = float.MaxValue };
            cj.targetRotation = Quaternion.identity;                                  // its rest pose
            cj.projectionMode = JointProjectionMode.PositionAndRotation;
            js._joints.Add(cj); js._k.Add(k);
            if (pinned.Contains(name + ":tail"))                                      // held at its far end too (an awning's front bar, a rope's second pin)
            {
                var pin = t.gameObject.AddComponent<ConfigurableJoint>();
                pin.connectedBody = null;
                pin.anchor = new Vector3(0f, along.magnitude, 0f);
                pin.xMotion = pin.yMotion = pin.zMotion = ConfigurableJointMotion.Locked;
                pin.angularXMotion = pin.angularYMotion = pin.angularZMotion = ConfigurableJointMotion.Free;
            }
        }
        foreach (var rb in js.bones) rb.Sleep();
        return js;
    }

    void BuildTether(GameObject go, object sk, float scale)
    {
        var rb = go.GetComponent<Rigidbody>();
        var j = (BundleJson.Arr(sk, "joints") ?? new List<object>()).Count > 0 ? BundleJson.Arr(sk, "joints")[0] : null;
        var b = (BundleJson.Arr(sk, "bones") ?? new List<object>()).Count > 0 ? BundleJson.Arr(sk, "bones")[0] : null;
        if (rb == null || j == null || b == null) return;      // a mover on a course is posed by the water grid: nothing to tether
        var sj = go.AddComponent<SpringJoint>();
        sj.connectedBody = null;
        sj.autoConfigureConnectedAnchor = false;
        sj.anchor = Vector3.zero;
        sj.connectedAnchor = go.transform.TransformPoint(IFPhysicsBlock.Point(b, "tail"));
        sj.spring = BundleJson.F(j, "k", 1000f);
        sj.damper = BundleJson.F(j, "d", 100f);
        sj.minDistance = 0f;
        sj.maxDistance = BundleJson.F(j, "rest_length_m", 5f) * scale;      // slack inside this, the spring beyond it
        sj.tolerance = 0.01f;
    }

    /// <summary>Skins the object's meshes to the bones: each vertex to its two nearest bones by
    /// distance to the bone's segment. Call after Build, with the meshes as the loader spawned them.</summary>
    public void Bind()
    {
        if (bones.Count == 0 || _rig == null) return;
        var boneT = new Transform[bones.Count];
        var segA = new Vector3[bones.Count]; var segB = new Vector3[bones.Count];
        for (int i = 0; i < bones.Count; i++)
        {
            boneT[i] = bones[i].transform;
            segA[i] = transform.InverseTransformPoint(boneT[i].position);
            segB[i] = transform.InverseTransformPoint(boneT[i].TransformPoint(new Vector3(0f, bones[i].centerOfMass.y * 2f, 0f)));
        }
        foreach (var mf in GetComponentsInChildren<MeshFilter>())
        {
            var mr = mf.GetComponent<MeshRenderer>();
            if (mr == null || mf.sharedMesh == null || mf.transform.IsChildOf(_rig)) continue;
            var mesh = Instantiate(mf.sharedMesh);
            var verts = mesh.vertices;
            var weights = new BoneWeight[verts.Length];
            Matrix4x4 toRoot = transform.worldToLocalMatrix * mf.transform.localToWorldMatrix;
            for (int v = 0; v < verts.Length; v++)
            {
                Vector3 p = toRoot.MultiplyPoint3x4(verts[v]);
                int b0 = 0, b1 = 0; float d0 = float.MaxValue, d1 = float.MaxValue;
                for (int i = 0; i < bones.Count; i++)
                {
                    float d = DistanceToSegment(p, segA[i], segB[i]);
                    if (d < d0) { d1 = d0; b1 = b0; d0 = d; b0 = i; }
                    else if (d < d1) { d1 = d; b1 = i; }
                }
                float w0 = 1f / (d0 + 1e-4f), w1 = bones.Count > 1 ? 1f / (d1 + 1e-4f) : 0f;
                weights[v] = new BoneWeight { boneIndex0 = b0, weight0 = w0 / (w0 + w1), boneIndex1 = b1, weight1 = w1 / (w0 + w1) };
            }
            var binds = new Matrix4x4[bones.Count];
            for (int i = 0; i < bones.Count; i++) binds[i] = boneT[i].worldToLocalMatrix * mf.transform.localToWorldMatrix;
            mesh.boneWeights = weights;
            mesh.bindposes = binds;
            var mats = mr.sharedMaterials;
            var shadows = mr.shadowCastingMode;
            DestroyImmediate(mr);
            DestroyImmediate(mf);
            var smr = mf.gameObject.AddComponent<SkinnedMeshRenderer>();
            smr.sharedMesh = mesh; smr.bones = boneT; smr.rootBone = _rig; smr.sharedMaterials = mats; smr.shadowCastingMode = shadows;
            smr.updateWhenOffscreen = true;
        }
    }

    static float DistanceToSegment(Vector3 p, Vector3 a, Vector3 b)
    {
        Vector3 ab = b - a;
        float t = ab.sqrMagnitude > 1e-12f ? Mathf.Clamp01(Vector3.Dot(p - a, ab) / ab.sqrMagnitude) : 0f;
        return Vector3.Distance(p, a + t * ab);
    }

    void FixedUpdate()
    {
        if (!Mathf.Approximately(stiffnessScale, _appliedScale))
        {
            for (int i = 0; i < _joints.Count; i++)
            {
                var d = _joints[i].slerpDrive; d.positionSpring = _k[i] * stiffnessScale; _joints[i].slerpDrive = d;
            }
            _appliedScale = stiffnessScale;
        }
        var wind = WindGrid.Active;
        if (wind == null) return;
        for (int i = 0; i < bones.Count; i++)
        {
            if (_cdA[i] <= 0f) continue;
            var rb = bones[i];
            Vector3 at = rb.worldCenterOfMass;
            Vector3 u = wind.SampleVelocity(at) - rb.GetPointVelocity(at);
            float speed = u.magnitude;
            if (speed < 0.05f) continue;                                   // still air: let it sleep
            rb.AddForceAtPosition(0.5f * SkeletonSim.RhoAir * _cdA[i] * speed * u * windGain, at, ForceMode.Force);
        }
    }
}
