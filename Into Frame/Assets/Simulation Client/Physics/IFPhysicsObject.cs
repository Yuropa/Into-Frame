using UnityEngine;

/// <summary>
/// A loose rigid body set up from its physics block: Unity's own Rigidbody, collider and
/// PhysicsMaterial carry the block's mass, centre of mass, friction and bounce; the wind's
/// drag (IFWindForce) takes the block's drag coefficient and frontal area, so a falling body
/// reaches the block's terminal speed and a gust that passes `slidesAtMs` shifts it; in water
/// IFBuoyancy lifts it. The body starts asleep where the scene placed it.
/// The fields are filled for the Inspector: each number with the source the bundle gave it.
/// UNCOMPILED: written without Unity.
/// </summary>
public class IFPhysicsObject : MonoBehaviour
{
    public string key, kind, material;
    public float massKg, staticFriction, dynamicFriction, restitution, dragCoefficient, windAreaM2, terminalMs, slidesAtMs, tipsAtMs;
    [TextArea(2, 6)] public string sources;

    public static IFPhysicsObject Setup(GameObject go, string key, object block, Bounds localBounds, bool hasWater)
    {
        var po = go.AddComponent<IFPhysicsObject>();
        po.key = key;
        po.kind = IFPhysicsBlock.Kind(block);
        po.material = IFPhysicsBlock.S(block, "", "material");
        po.massKg = Mathf.Clamp(IFPhysicsBlock.F(block, 20f, "mass_kg"), 0.01f, 1e6f);
        po.staticFriction = IFPhysicsBlock.F(block, 0.6f, "friction", "static");
        po.dynamicFriction = Mathf.Min(IFPhysicsBlock.F(block, 0.45f, "friction", "dynamic"), po.staticFriction);
        po.restitution = Mathf.Clamp01(IFPhysicsBlock.F(block, 0.1f, "restitution"));
        po.dragCoefficient = IFPhysicsBlock.F(block, 1f, "wind", "cd");
        po.windAreaM2 = IFPhysicsBlock.F(block, 0f, "wind", "area_m2");
        po.terminalMs = IFPhysicsBlock.F(block, 0f, "wind", "terminal_ms");
        po.slidesAtMs = IFPhysicsBlock.F(block, 0f, "wind", "slides_at_ms");
        po.tipsAtMs = IFPhysicsBlock.F(block, 0f, "wind", "tips_at_ms");
        po.sources = $"mass {IFPhysicsBlock.Source(block, "mass_kg")}\nfriction {IFPhysicsBlock.Source(block, "friction", "static")}\n" +
                     $"restitution {IFPhysicsBlock.Source(block, "restitution")}\ndrag coefficient {IFPhysicsBlock.Source(block, "wind", "cd")}\n" +
                     $"wind area {IFPhysicsBlock.Source(block, "wind", "area_m2")}";

        // collider: the block's word, sized from the mesh's bounds
        string shape = IFPhysicsBlock.S(block, "box", "collider");
        Collider col;
        Vector3 size = Vector3.Max(localBounds.size, Vector3.one * 1e-3f);
        if (shape == "sphere")
        {
            var s = go.AddComponent<SphereCollider>();
            s.center = localBounds.center; s.radius = 0.5f * Mathf.Max(size.x, Mathf.Max(size.y, size.z));
            col = s;
        }
        else if (shape == "capsule")
        {
            var c = go.AddComponent<CapsuleCollider>();
            c.center = localBounds.center;
            c.direction = size.y >= size.x && size.y >= size.z ? 1 : (size.x >= size.z ? 0 : 2);
            c.height = Mathf.Max(size.x, Mathf.Max(size.y, size.z));
            c.radius = 0.5f * (c.direction == 1 ? Mathf.Max(size.x, size.z) : (c.direction == 0 ? Mathf.Max(size.y, size.z) : Mathf.Max(size.x, size.y)));
            col = c;
        }
        else if ((shape == "convex" || shape == "mesh") && go.GetComponentInChildren<MeshFilter>() is MeshFilter mf && mf.sharedMesh != null
                 && mf.sharedMesh.triangles.Length / 3 <= 255 * 4)
        {
            // a moving body needs a convex collider; PhysX builds the hull (255 faces at most) from the mesh
            var m = mf.gameObject.AddComponent<MeshCollider>();
            m.sharedMesh = mf.sharedMesh; m.convex = true;
            col = m;
        }
        else
        {
            var b = go.AddComponent<BoxCollider>();
            b.center = localBounds.center; b.size = size;
            col = b;
        }
        col.sharedMaterial = new PhysicsMaterial($"block {key}")
        {
            staticFriction = po.staticFriction, dynamicFriction = po.dynamicFriction, bounciness = po.restitution,
            // the block's numbers are this object's against hard ground: take the lower friction and the
            // higher bounce of a contact pair no further than the object's own
            frictionCombine = PhysicsMaterialCombine.Minimum, bounceCombine = PhysicsMaterialCombine.Minimum,
        };

        var rb = go.AddComponent<Rigidbody>();
        rb.mass = po.massKg;
        if (IFPhysicsBlock.Has(block, "centre_of_mass"))
            rb.centerOfMass = IFPhysicsBlock.V3(block, localBounds.center, "centre_of_mass");
        // air resistance is IFWindForce on the relative velocity, not a damping term: the block's linear drag is 0
        rb.linearDamping = IFPhysicsBlock.F(block, 0f, "drag", "linear");
        rb.angularDamping = IFPhysicsBlock.F(block, 0.05f, "drag", "angular");
        rb.collisionDetectionMode = CollisionDetectionMode.Continuous;
        rb.interpolation = RigidbodyInterpolation.Interpolate;
        rb.maxDepenetrationVelocity = 1f;      // placed a little into the ground: ease out, do not jump
        rb.Sleep();

        var wf = go.AddComponent<IFWindForce>();
        wf.dragCoefficient = po.dragCoefficient;
        wf.areaM2 = po.windAreaM2;
        wf.verticalDrag = true;
        if (hasWater)
        {
            go.AddComponent<IFBuoyancy>();
            go.AddComponent<IFWaterSplash>();
        }
        return po;
    }
}
