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
    [Tooltip("Frontal area the wind meets, m2 (a physics block's wind.area_m2). 0: the collider's bounds seen along the wind.")]
    public float areaM2 = 0f;
    [Tooltip("Also resist vertical motion through the air, so a falling body reaches a terminal speed (set for bodies made from a physics block).")]
    public bool verticalDrag = false;
    [Tooltip("Multiplies the force (to see an effect at the scene's gentle winds).")]
    public float gain = 1f;

    Rigidbody _rb;
    Collider _col;

    void Awake()
    {
        _rb = GetComponent<Rigidbody>();
        _col = GetComponentInChildren<Collider>();
    }

    void FixedUpdate()
    {
        var wind = WindGrid.Active;
        if (wind == null || _rb == null || _col == null) return;
        Bounds b = _col.bounds;
        Vector3 u = wind.SampleVelocity(b.center) - _rb.linearVelocity;
        float fall = u.y;
        u.y = 0f;
        float speed = u.magnitude;
        Vector3 f = Vector3.zero;
        if (speed >= 1e-3f)
        {
            Vector3 dir = u / speed;
            // the block's frontal area, or the bounds' silhouette across the wind
            float area = areaM2 > 0f ? areaM2 : b.size.y * (Mathf.Abs(dir.x) * b.size.z + Mathf.Abs(dir.z) * b.size.x);
            f = 0.5f * WaterGrid.RhoAir * dragCoefficient * area * speed * u * gain;
        }
        if (verticalDrag && Mathf.Abs(fall) > 0.5f)
        {
            // the air against a fall: the footprint, scaled as the frontal area is to its bounds face
            float face = Mathf.Max(b.size.y * Mathf.Max(b.size.x, b.size.z), 1e-4f);
            float down = b.size.x * b.size.z * (areaM2 > 0f ? Mathf.Clamp01(areaM2 / face) : 1f);
            f.y += 0.5f * WaterGrid.RhoAir * dragCoefficient * down * Mathf.Abs(fall) * fall;      // not scaled by gain: a fall is not the scene's wind
            _rb.AddForce(new Vector3(0f, f.y, 0f), ForceMode.Force);
            f.y = 0f;
        }
        if (f.magnitude < 0.02f * _rb.mass * Physics.gravity.magnitude) return;
        _rb.AddForce(f, ForceMode.Force);
    }
}
