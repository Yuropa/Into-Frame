using UnityEngine;

/// <summary>
/// Water on a free rigid body, from the water grid: Archimedes' force at the four bottom corners
/// of its collider's bounds, each a quarter of its volume by how deep that corner is under the
/// surface there (WaterGrid.TrySampleSurface, waves included), so what is wide rights itself and
/// rides the waves; and water's drag, 0.5 rho Cd A v^2. Whether it floats or sinks is its mass
/// against its volume. While it is in the water it also presses on the grid, which makes its wake.
/// </summary>
[RequireComponent(typeof(Rigidbody))]
public class IFBuoyancy : MonoBehaviour
{
    [Tooltip("Solid volume, m3. 0: a share of its bounds (a box all of it, anything else half).")]
    public float volumeM3 = 0f;
    public float dragCoefficient = 0.8f, waterAngularDamping = 1.5f;

    Rigidbody _rb;
    Collider _col;
    float _airAngular;
    WaterGrid.Body _body;
    WaterGrid _grid;

    void Awake()
    {
        _rb = GetComponent<Rigidbody>();
        _col = GetComponentInChildren<Collider>();
        _airAngular = _rb.angularDamping;
    }

    void FixedUpdate()
    {
        var water = WaterGrid.Active;
        if (water == null || _rb == null || _col == null || _rb.IsSleeping()) return;
        Bounds b = _col.bounds;
        float height = Mathf.Max(b.size.y, 0.01f), box = b.size.x * b.size.y * b.size.z;
        float volume = volumeM3 > 0f ? Mathf.Min(volumeM3, box) : box * (_col is BoxCollider ? 1f : 0.5f);
        // what is small beside a grid cell has no slope of water under it to turn it
        bool small = Mathf.Max(b.size.x, b.size.z) < 0.5f * water.CellSize;
        float under = 0f;
        for (int i = 0; i < 4; i++)
        {
            var p = new Vector3(b.center.x + ((i & 1) == 0 ? -0.5f : 0.5f) * b.size.x, b.min.y,
                                b.center.z + ((i & 2) == 0 ? -0.5f : 0.5f) * b.size.z);
            if (!water.TrySampleSurface(p, out float surfaceY) || surfaceY <= p.y) continue;
            float share = 0.25f * Mathf.Clamp01((surfaceY - p.y) / height);
            under += share;
            _rb.AddForceAtPosition(Vector3.up * (WaterGrid.RhoW * WaterGrid.G * volume * share), small ? _rb.worldCenterOfMass : p, ForceMode.Force);
        }
        bool wet = under > 0f;
        _rb.angularDamping = wet ? waterAngularDamping : _airAngular;
        if (wet)
        {
            Vector3 v = _rb.linearVelocity;
            float speed = v.magnitude, face = Mathf.Pow(box, 2f / 3f);
            float k = 0.5f * WaterGrid.RhoW * dragCoefficient * face * speed * under;          // N per m/s
            _rb.AddForce(-v * Mathf.Min(k, 0.5f * _rb.mass / Time.fixedDeltaTime), ForceMode.Force);
        }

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
            // what has sunk displaces its volume and no more, and deep down no longer shapes the surface
            bool deep = water.TrySampleSurface(b.center, out float top) && top - b.max.y > 1f;
            if (!wet || deep) { Release(); return; }
            _body.mass = Mathf.Min(_rb.mass, WaterGrid.RhoW * volume * under);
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
