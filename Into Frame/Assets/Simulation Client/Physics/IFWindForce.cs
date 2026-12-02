using UnityEngine;

/// <summary>
/// The wind's drag on a rigid body: 0.5 rho Cd A |u_rel| u_rel at its centre, u_rel the wind
/// field's velocity there (WindGrid, with its height profile) less the body's own. A is the
/// side of its collider's bounds the wind meets. Forces under 2% of the body's weight are not
/// applied, so a bench in a breeze stays asleep and a box in a gale slides.
/// </summary>
[RequireComponent(typeof(Rigidbody))]
public class IFWindForce : MonoBehaviour
{
    public float dragCoefficient = 1.0f;
    [Tooltip("Multiplies the force (to see an effect at the scene's gentle winds).")]
    public float gain = 1f;

    Rigidbody _rb;
    Collider _col;

    void Awake()
    {
        _rb = GetComponent<Rigidbody>();
        _col = GetComponent<Collider>();
    }

    void FixedUpdate()
    {
        var wind = WindGrid.Active;
        if (wind == null || _rb == null || _col == null) return;
        Bounds b = _col.bounds;
        Vector3 u = wind.SampleVelocity(b.center) - _rb.linearVelocity;
        u.y = 0f;
        float speed = u.magnitude;
        if (speed < 1e-3f) return;
        Vector3 dir = u / speed;
        // the bounds' silhouette across the wind
        float area = b.size.y * (Mathf.Abs(dir.x) * b.size.z + Mathf.Abs(dir.z) * b.size.x);
        Vector3 f = 0.5f * WaterGrid.RhoAir * dragCoefficient * area * speed * u * gain;
        if (f.magnitude < 0.02f * _rb.mass * Physics.gravity.magnitude) return;
        _rb.AddForce(f, ForceMode.Force);
    }
}
