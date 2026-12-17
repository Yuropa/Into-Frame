using UnityEngine;

/// <summary>
/// The solid side of something the water grid floats (a boat). The grid integrates its heave,
/// pitch and roll from the water under it, and the loader keeps it on its course; this moves a
/// kinematic body with the same mesh along with it, so that PhysX does the rest: things bounce
/// off it, lie on it, and are carried by friction. Every contact's impulse goes back into the
/// grid's body at its true size, so a rock barely stirs 60 tonnes and a load on one side heels
/// it. UNCOMPILED: written without Unity.
/// </summary>
public class IFFloatingBody : MonoBehaviour
{
    Transform _shown;            // what the loader poses, once a frame
    WaterGrid.Body _body;
    BundlePhysics _physics;
    Rigidbody _rb;

    public static void Setup(Transform shown, WaterGrid.Body body, BundlePhysics physics, PhysicsMaterial material)
    {
        var go = new GameObject($"{shown.name} (solid)");
        go.transform.SetParent(physics.transform, false);
        go.transform.SetPositionAndRotation(shown.position, shown.rotation);
        go.transform.localScale = shown.lossyScale;
        foreach (var mf in shown.GetComponentsInChildren<MeshFilter>())
        {
            if (mf.sharedMesh == null) continue;
            var mc = go.AddComponent<MeshCollider>();          // not convex: allowed on a kinematic body
            mc.sharedMesh = mf.sharedMesh;
            mc.sharedMaterial = material;
        }
        var rb = go.AddComponent<Rigidbody>();
        rb.isKinematic = true;
        rb.useGravity = false;
        rb.mass = Mathf.Max(body.mass, 1f);
        var fb = go.AddComponent<IFFloatingBody>();
        fb._shown = shown; fb._body = body; fb._physics = physics; fb._rb = rb;
    }

    void FixedUpdate()
    {
        if (_shown == null) return;
        bool there = _shown.gameObject.activeInHierarchy;
        if (_rb.detectCollisions != there) _rb.detectCollisions = there;
        Vector3 to = _shown.position;
        if (!there || (to - _rb.position).sqrMagnitude > 25f)          // back to the start of its course
        {
            _rb.position = to; _rb.rotation = _shown.rotation;
            return;
        }
        // the pose comes once a frame and the steps do not: eased, so its speed is even
        _rb.MovePosition(Vector3.Lerp(_rb.position, to, 0.3f));
        _rb.MoveRotation(Quaternion.Slerp(_rb.rotation, _shown.rotation, 0.3f));
    }

    /// <summary>An impulse on it at a world point, newton-seconds.</summary>
    public void Push(Vector3 point, Vector3 impulse) => _physics.PushFloating(_body, point, impulse);

    void OnCollisionEnter(Collision c) => Take(c);
    void OnCollisionStay(Collision c) => Take(c);

    void Take(Collision c)
    {
        if (c.contactCount == 0) return;
        var at = c.GetContact(0);
        // Unity does not say which of the pair the impulse is on: ours points along the normal, into us
        Vector3 j = c.impulse;
        if (Vector3.Dot(j, at.normal) < 0f) j = -j;
        Push(at.point, j);
    }
}
