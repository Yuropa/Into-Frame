using UnityEngine;
using UnityEngine.InputSystem;

/// <summary>
/// The user's hand on the world, with a mouse or a gamepad:
///
///   push     left click (pad: right trigger) on a loose body or a skeleton's bone gives it a
///            shove along the view ray; the shove is an impulse in newton-seconds, so a bench
///            budges and a crate flies as their masses say
///   grab     hold right click (pad: left trigger) on a loose body to carry it on a spring at
///            the distance it was picked up; release to drop or throw it
///   water    a click on the water presses the surface down for a moment (WaterGrid takes it as
///            a short-lived load), which leaves a ring that spreads, reflects off the banks
///            and rocks whatever floats; holding and moving draws a wake
///   stone    T (pad: Y / triangle) lets a stone fall a metre in front of the viewer; with Shift
///            (pad: left stick pressed) it is thrown along the view ray. It bounces off the
///            ground by its restitution, or lands in the water with a splash and sinks
///
/// The ray is the camera's through the pointer (mouse) or the screen's centre (gamepad).
/// UNCOMPILED: written without Unity (new Input System).
/// </summary>
public class IFInteractor : MonoBehaviour
{
    public Camera view;
    public float reachM = 60f;
    [Tooltip("A push, newton-seconds (a firm shove from a person is 30-80).")]
    public float pushImpulse = 60f;
    [Tooltip("A poke at the water: the weight pressed onto one cell for pokeSeconds, kg.")]
    public float pokeKg = 250f;
    public float pokeSeconds = 0.18f;
    public float grabSpring = 400f, grabDamper = 40f, grabMaxKg = 150f;
    public float stoneKg = 1.5f, stoneSpeed = 14f, stoneRadius = 0.06f;
    [Tooltip("A stone starts this far in front of the viewer, m.")]
    public float stoneAheadM = 1f;

    /// <summary>True while a body is being carried (the right button is then not the camera's).</summary>
    public bool Holding => _held != null;

    WaterGrid.Body _poke;
    float _pokeLeft;
    Rigidbody _held;
    float _heldDist;
    Vector3 _heldLocal;

    void Start()
    {
        if (view == null) view = Camera.main;
    }

    Ray PointerRay(bool pad)
    {
        Vector2 at = pad || Mouse.current == null ? new Vector2(Screen.width * 0.5f, Screen.height * 0.5f) : Mouse.current.position.ReadValue();
        return view.ScreenPointToRay(at);
    }

    void Update()
    {
        if (view == null) return;
        var mouse = Mouse.current; var pad = Gamepad.current; var kb = Keyboard.current;
        bool padPush = pad != null && pad.rightTrigger.wasPressedThisFrame;
        bool push = (mouse != null && mouse.leftButton.wasPressedThisFrame) || padPush;
        bool pokeHeld = (mouse != null && mouse.leftButton.isPressed) || (pad != null && pad.rightTrigger.isPressed);
        bool grabDown = (mouse != null && mouse.rightButton.wasPressedThisFrame) || (pad != null && pad.leftTrigger.wasPressedThisFrame);
        bool grabHeld = (mouse != null && mouse.rightButton.isPressed) || (pad != null && pad.leftTrigger.isPressed);
        bool usePad = pad != null && (pad.rightTrigger.isPressed || pad.leftTrigger.isPressed || pad.buttonNorth.wasPressedThisFrame);
        Ray ray = PointerRay(usePad);

        if (push)
        {
            if (Physics.Raycast(ray, out var hit, reachM) && hit.rigidbody != null && !hit.rigidbody.isKinematic)
            {
                hit.rigidbody.WakeUp();
                hit.rigidbody.AddForceAtPosition(ray.direction * pushImpulse, hit.point, ForceMode.Impulse);
            }
            else Poke(ray, true);
        }
        else if (pokeHeld && _poke != null) Poke(ray, false);

        if (grabDown && _held == null && Physics.Raycast(ray, out var gh, reachM) && gh.rigidbody != null && !gh.rigidbody.isKinematic
            && gh.rigidbody.mass <= grabMaxKg)
        {
            _held = gh.rigidbody; _heldDist = gh.distance; _heldLocal = _held.transform.InverseTransformPoint(gh.point);
            _held.WakeUp();
        }
        if (!grabHeld) _held = null;

        if ((kb != null && kb.tKey.wasPressedThisFrame) || (pad != null && pad.buttonNorth.wasPressedThisFrame))
        {
            bool thrown = (kb != null && (kb.leftShiftKey.isPressed || kb.rightShiftKey.isPressed)) || (pad != null && pad.leftStickButton.isPressed);
            ReleaseStone(ray, thrown);
        }

        if (_poke != null)
        {
            _pokeLeft -= Time.deltaTime;
            if (_pokeLeft <= 0f && !pokeHeld) ReleasePoke();
        }
    }

    void FixedUpdate()
    {
        if (_held == null || view == null) return;
        // carried on a spring toward the point the ray holds out, damped against its own velocity
        Ray ray = PointerRay(Gamepad.current != null && Gamepad.current.leftTrigger.isPressed);
        Vector3 target = ray.origin + ray.direction * _heldDist;
        Vector3 at = _held.transform.TransformPoint(_heldLocal);
        Vector3 f = (target - at) * grabSpring - _held.GetPointVelocity(at) * grabDamper;
        _held.AddForceAtPosition(Vector3.ClampMagnitude(f, 30f * _held.mass * Physics.gravity.magnitude), at, ForceMode.Force);
    }

    /// <summary>Press on the water where the ray meets it. The surface is found by stepping
    /// along the ray until a point is under the water's height there.</summary>
    void Poke(Ray ray, bool begin)
    {
        var water = WaterGrid.Active;
        if (water == null) return;
        Vector3 p = ray.origin; bool found = false;
        float step = Mathf.Max(water.CellSize * 0.5f, 0.25f);
        for (float t = 0f; t < reachM; t += step)
        {
            p = ray.origin + ray.direction * t;
            if (water.TrySampleSurface(p, out float y) && p.y <= y) { found = true; break; }
        }
        if (!found) { if (begin) ReleasePoke(); return; }
        if (_poke == null)
        {
            if (water.bodies.Count >= WaterGrid.MaxBodies) return;
            _poke = water.AddBody(new WaterGrid.Body
            {
                key = "poke", simulated = false, mass = pokeKg, height = 0.3f,
                length = water.CellSize * 1.2f, beam = water.CellSize * 1.2f,
            });
        }
        Vector2 gl = water.WorldToGL(p);
        _poke.x = gl.x; _poke.z = gl.y; _poke.yaw = 0f; _poke.posed = true;
        _pokeLeft = pokeSeconds;
    }

    void ReleasePoke()
    {
        if (_poke != null && WaterGrid.Active != null) WaterGrid.Active.RemoveBody(_poke);
        _poke = null;
    }

    /// <summary>A stone a metre ahead: let go at chest height (level with the view's heading,
    /// however far down it looks), or thrown along the ray.</summary>
    void ReleaseStone(Ray ray, bool thrown)
    {
        Vector3 from = view.transform.position, dir = ray.direction;
        if (!thrown)
        {
            from += Vector3.down * 0.3f;
            dir = Vector3.ProjectOnPlane(view.transform.forward, Vector3.up);
            if (dir.sqrMagnitude < 1e-4f) dir = Vector3.ProjectOnPlane(view.transform.up, Vector3.up);
            dir.Normalize();
        }
        // short of a wall or a railing nearer than that, never inside it
        float ahead = stoneAheadM;
        if (Physics.SphereCast(from, stoneRadius, dir, out var wall, stoneAheadM, ~0, QueryTriggerInteraction.Ignore))
            ahead = Mathf.Max(wall.distance - 0.02f, 0f);

        var go = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        go.name = "thrown stone";
        go.transform.position = from + dir * ahead;
        go.transform.localScale = Vector3.one * stoneRadius * 2f;
        go.GetComponent<Collider>().sharedMaterial = new PhysicsMaterial("stone") { staticFriction = 0.8f, dynamicFriction = 0.6f, bounciness = 0.25f };
        var rb = go.AddComponent<Rigidbody>();
        rb.mass = stoneKg;
        rb.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
        rb.interpolation = RigidbodyInterpolation.Interpolate;    // smooth between physics steps
        rb.maxDepenetrationVelocity = 2f;
        rb.linearVelocity = thrown ? dir * stoneSpeed : Vector3.zero;
        var wf = go.AddComponent<IFWindForce>(); wf.dragCoefficient = 0.47f; wf.verticalDrag = true;
        if (WaterGrid.Active != null) { go.AddComponent<IFBuoyancy>(); go.AddComponent<IFWaterSplash>(); }
        Destroy(go, 30f);
    }

    void OnDisable() => ReleasePoke();
}
