using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// A moving body's effect on the plants it goes through. Plants are drawn by the thousand as
/// instanced batches, with no bodies PhysX could collide with, so this half of the contact is
/// solved in the sway shader (PhysicsCommon.hlsl IF_Touch): the body leaves its momentum where
/// it passes or strikes, and each plant there answers as the damped spring the scene's physics
/// says it is -- its own mass, stiffness (from its frequency) and damping. A flower is knocked
/// flat and swings back; a tree does not notice. On every loose body (IFBody.Attach).
/// UNCOMPILED: written without Unity.
/// </summary>
public class IFPlantTouch : MonoBehaviour
{
    const int Max = 16, MaxSlices = 16;
    const float LifeS = 6f;
    struct Touch { public Vector3 gl; public float radius, start, impulse; public Vector2 dir; }
    static readonly Touch[] _touches = new Touch[Max];
    static readonly Vector4[] _a = new Vector4[Max], _b = new Vector4[Max];
    static int _next;
    static Transform _root;
    static readonly int IdA = Shader.PropertyToID("_IF_TouchA"), IdB = Shader.PropertyToID("_IF_TouchB"), IdS = Shader.PropertyToID("_IF_SlicePlant");

    Rigidbody _rb;
    Collider _col;
    Vector3 _last;
    float _radius = 0.1f;

    /// <summary>A bundle was loaded under this root: its kinds of plant (the sway slices), and
    /// what one of each weighs.</summary>
    public static void Begin(Transform root, List<object> slices, Func<string, float> massOf)
    {
        _root = root;
        for (int i = 0; i < Max; i++) _touches[i] = new Touch { start = -1000f };
        var kinds = new Vector4[MaxSlices];
        for (int i = 0; i < Mathf.Min(slices.Count, MaxSlices); i++)
            kinds[i] = new Vector4(BundleJson.F(slices[i], "freqHz", 0f), BundleJson.F(slices[i], "dampingRatio", 0.08f),
                                   massOf(BundleJson.S(slices[i], "key", "")), BundleJson.F(slices[i], "heightM", 0f));
        Shader.SetGlobalVectorArray(IdS, kinds);
        Upload();
    }

    /// <summary>A momentum (newton-seconds) along `direction`, given to the plants within
    /// `radius` of a world point.</summary>
    public static void Strike(Vector3 world, Vector3 direction, float radius, float impulse)
    {
        Vector3 p = world - (_root != null ? _root.position : Vector3.zero);
        var d = new Vector2(-direction.x, direction.z);          // the bundle's GL frame: x mirrored
        float level = d.magnitude / Mathf.Max(direction.magnitude, 1e-6f);
        d = d.sqrMagnitude > 1e-8f ? d.normalized : Vector2.right;
        _touches[_next] = new Touch { gl = new Vector3(-p.x, p.y, p.z), radius = radius, start = Time.time, dir = d,
                                      impulse = impulse * Mathf.Max(level, 0.3f) };      // a fall from above still parts them
        _next = (_next + 1) % Max;
    }

    /// <summary>Once a frame, from BundlePhysics.</summary>
    public static void Upload()
    {
        for (int i = 0; i < Max; i++)
        {
            var t = _touches[i];
            float age = Time.time - t.start;
            _a[i] = new Vector4(t.gl.x, t.gl.y, t.gl.z, t.radius);
            _b[i] = new Vector4(t.dir.x, t.dir.y, Mathf.Max(age, 0f), age > LifeS ? 0f : t.impulse);
        }
        Shader.SetGlobalVectorArray(IdA, _a);
        Shader.SetGlobalVectorArray(IdB, _b);
    }

    void Start()
    {
        _rb = GetComponent<Rigidbody>();
        _col = GetComponentInChildren<Collider>();
        _last = transform.position;
        if (_col != null) _radius = Mathf.Max(0.5f * Mathf.Max(_col.bounds.size.x, _col.bounds.size.z), 0.05f);
    }

    void FixedUpdate()
    {
        if (_rb == null || _rb.IsSleeping()) return;
        Vector3 v = _rb.linearVelocity, at = _col != null ? _col.bounds.center : transform.position;
        float speed = v.magnitude;
        if (speed < 0.5f || (at - _last).magnitude < Mathf.Max(2f * _radius, 0.3f)) return;
        _last = at;
        // only near something to stand on: the few touches are not for the open air
        if (!Physics.Raycast(at, Vector3.down, 2.5f, ~0, QueryTriggerInteraction.Ignore)) return;
        Strike(at, v, _radius, _rb.mass * speed);
    }
}
