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
///   throw    T (pad: Y / triangle) throws a rock where the viewer aims, harder with Shift (pad:
///            left stick pressed). It bounces off the ground and off boats, bends the plants
///            it goes through, or lands in the water with a splash and sinks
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
    public float rockRadius = 0.08f, rockDensity = 2600f, throwSpeed = 9f, hardThrowSpeed = 14f;
    [Tooltip("The rock leaves the hand this far in front of the viewer, m.")]
    public float rockAheadM = 0.8f;
    [Tooltip("How much a throw rises over the aim (0: straight along it).")]
    public float throwLoft = 0.25f;

    /// <summary>True while a body is being carried (the right button is then not the camera's).</summary>
    public bool Holding => _held != null;

    WaterGrid.Body _poke;
    float _pokeLeft;
    Rigidbody _held;
    PhysicsMaterial _rockMaterial;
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
            else
            {
                var floating = hit.rigidbody != null ? hit.rigidbody.GetComponent<IFFloatingBody>() : null;
                if (floating != null) floating.Push(hit.point, ray.direction * pushImpulse);
                else
                {
                    if (hit.collider != null) IFPlantTouch.Strike(hit.point, ray.direction, 0.6f, pushImpulse);   // a hand through the plants there
                    Poke(ray, true);
                }
            }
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
            bool hard = (kb != null && (kb.leftShiftKey.isPressed || kb.rightShiftKey.isPressed)) || (pad != null && pad.leftStickButton.isPressed);
            ThrowRock(ray, hard);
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

    /// <summary>A rock leaves the hand in front of the viewer, lobbed a little above the aim.</summary>
    void ThrowRock(Ray ray, bool hard)
    {
        Vector3 from = view.transform.position, dir = ray.direction;
        // short of a wall nearer than the hand, never inside it
        float ahead = rockAheadM;
        if (Physics.SphereCast(from, rockRadius * 1.3f, dir, out var wall, rockAheadM, ~0, QueryTriggerInteraction.Ignore))
            ahead = Mathf.Max(wall.distance - 0.02f, 0f);

        // a shape, a mass and a material: what happens to it from here is the physics'
        var go = IFRock.Make(rockRadius, out float volume);
        go.transform.position = from + dir * ahead;
        go.GetComponent<Collider>().sharedMaterial = _rockMaterial != null ? _rockMaterial
            : _rockMaterial = new PhysicsMaterial("rock") { staticFriction = 0.75f, dynamicFriction = 0.6f, bounciness = 0.4f };
        var rb = go.AddComponent<Rigidbody>();
        rb.mass = Mathf.Max(volume * rockDensity, 0.05f);
        rb.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
        rb.interpolation = RigidbodyInterpolation.Interpolate;    // smooth between physics steps
        rb.maxDepenetrationVelocity = 2f;
        rb.maxAngularVelocity = 50f;
        rb.linearVelocity = (dir + Vector3.up * throwLoft).normalized * (hard ? hardThrowSpeed : throwSpeed);
        rb.angularVelocity = Random.insideUnitSphere * 8f;
        IFBody.Attach(go, volume, WaterGrid.Active != null).dragCoefficient = 0.8f;
        Destroy(go, 30f);
    }

    void OnDisable() => ReleasePoke();
}
