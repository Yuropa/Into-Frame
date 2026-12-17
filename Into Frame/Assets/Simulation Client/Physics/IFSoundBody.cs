using UnityEngine;

/// <summary>
/// The knocks of a loose body, whatever it is (IFBody.Attach gives every one of them this): the
/// energy of each contact as it begins, handed to IFSound, which knows what the two are made of.
/// UNCOMPILED: written without Unity.
/// </summary>
[RequireComponent(typeof(Rigidbody))]
public class IFSoundBody : MonoBehaviour
{
    const float MinSpeed = 0.35f, Apart = 0.06f;
    Rigidbody _rb;
    float _last = -1f;

    void Awake() => _rb = GetComponent<Rigidbody>();

    void OnCollisionEnter(Collision c)
    {
        var sound = IFSound.Active;
        if (sound == null || c.contactCount == 0 || Time.time - _last < Apart) return;
        var other = c.rigidbody;
        // two loose bodies both hear of it: one speaks
        if (other != null && other.GetComponent<IFSoundBody>() != null && other.GetInstanceID() < _rb.GetInstanceID()) return;
        var at = c.GetContact(0);
        float v = Mathf.Abs(Vector3.Dot(c.relativeVelocity, at.normal));
        if (v < MinSpeed) return;
        float m = _rb.mass;
        if (other != null && !other.isKinematic) m = m * other.mass / (m + other.mass);
        _last = Time.time;
        sound.Impact(at.thisCollider, at.otherCollider, at.point, 0.5f * m * v * v, _rb.mass);
    }
}
