using UnityEngine;

/// <summary>
/// Buoyancy for a free rigid body from the water grid: at the four bottom corners of its
/// collider's bounds, rho g x (a quarter of its footprint) x the depth that corner is under
/// the water's surface there (WaterGrid.TrySampleSurface, waves included), capped at the
/// body's height. While it is in the water it also presses on the grid (a wake, a splash ring)
/// and takes water's drag. A stone sinks: its weight is more than its volume of water.
/// </summary>
[RequireComponent(typeof(Rigidbody))]
public class IFBuoyancy : MonoBehaviour
{
    public float waterLinearDamping = 1.2f, waterAngularDamping = 1.5f;

    Rigidbody _rb;
    Collider _col;
    float _airLinear, _airAngular;
    WaterGrid.Body _body;
    WaterGrid _grid;

    void Awake()
    {
        _rb = GetComponent<Rigidbody>();
        _col = GetComponent<Collider>();
        _airLinear = _rb.linearDamping;
        _airAngular = _rb.angularDamping;
    }

    void FixedUpdate()
    {
        var water = WaterGrid.Active;
        if (water == null || _rb == null || _col == null || _rb.IsSleeping()) return;
        Bounds b = _col.bounds;
        // a ball fills 52% of its bounds (a stone must sink), and the water cannot turn it
        bool ball = _col is SphereCollider;
        float quarter = 0.25f * b.size.x * b.size.z * (ball ? Mathf.PI / 6f : 1f);
        bool wet = false;
        for (int i = 0; i < 4; i++)
        {
            var p = new Vector3(b.center.x + ((i & 1) == 0 ? -0.5f : 0.5f) * b.size.x, b.min.y,
                                b.center.z + ((i & 2) == 0 ? -0.5f : 0.5f) * b.size.z);
            if (!water.TrySampleSurface(p, out float surfaceY) || surfaceY <= p.y) continue;
            float depth = Mathf.Min(surfaceY - p.y, b.size.y);
            _rb.AddForceAtPosition(Vector3.up * (WaterGrid.RhoW * WaterGrid.G * quarter * depth), ball ? _rb.worldCenterOfMass : p, ForceMode.Force);
            wet = true;
        }
        _rb.linearDamping = wet ? waterLinearDamping : _airLinear;
        _rb.angularDamping = wet ? waterAngularDamping : _airAngular;

        // its weight on the water under it, while it is in
        if (wet && _body == null && water.bodies.Count < WaterGrid.MaxBodies)
        {
            _grid = water;
            _body = water.AddBody(new WaterGrid.Body
            {
                key = name, simulated = false, mass = _rb.mass, height = Mathf.Max(b.size.y, 0.05f),
                length = Mathf.Max(b.size.z, water.CellSize), beam = Mathf.Max(b.size.x, water.CellSize),
            });
        }
        if (_body != null)
        {
            if (!wet) { Release(); return; }
            Vector2 gl = water.WorldToGL(b.center);
            _body.x = gl.x; _body.z = gl.y; _body.yaw = 0f; _body.posed = true;
        }
    }

    void Release()
    {
        if (_body != null && _grid != null) _grid.RemoveBody(_body);
        _body = null;
    }

    void OnDisable() => Release();
}
