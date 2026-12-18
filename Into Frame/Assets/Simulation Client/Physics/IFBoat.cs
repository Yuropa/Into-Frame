using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// How a boat moves over the water: its surge, sway and turning as a hull with mass. The water
/// drags on it relative to the current, the wind pushes its side, waves slide it down their
/// slopes, and a blow (BundlePhysics.PushFloating) sets it going. One underway is steered along
/// its course by a helmsman with a rudder, an engine and side thrusters, so it swings wide, crabs
/// in a cross wind and comes back after a knock; past a corridor about the course it is brought
/// back firmly. One at rest lies on two mooring lines, slack for the first 0.25 m. Heave, pitch
/// and roll stay with WaterGrid.StepBodies, which takes the heel of a turn or the wind from here.
/// GL frame: heading h = atan2(dx, dz), side = (cos h, -sin h), the way a growing h turns.
/// Checked as a Python prototype on Paris's course, current and winds to 28 m/s.
/// UNCOMPILED: written without Unity.
/// </summary>
public class IFBoat
{
    const float Step = 1f / 60f, RhoW = 1000f, RhoA = 1.2f, G = 9.81f, PauseS = 20f;

    public bool Visible { get; private set; } = true;
    public Vector2 Position => _p;
    public float Heading => _h;
    public float RestHeading => _h0;
    public Vector2 Velocity => new Vector2(_b.vx, _b.vz);

    readonly WaterGrid.Body _b;
    readonly WaterGrid _water;
    readonly List<Vector2> _path;
    readonly List<float> _cum;
    readonly float _cruise, _h0, _draft;
    readonly Vector2 _p0;
    Vector2 _p;
    float _h, _s, _rudder, _thrust, _wait, _acc;

    public IFBoat(WaterGrid.Body body, WaterGrid water, List<Vector2> path, List<float> cum, float speed, Vector2 rest, float restHeading)
    {
        _b = body; _water = water; _path = path; _cum = cum;
        _cruise = speed > 0f ? speed : 2f;
        _p0 = rest; _h0 = restHeading;
        _draft = Mathf.Max(body.Draft, 0.08f * body.beam);      // a hull sits deeper than a box of its weight
        body.sailed = true;
        Begin();
    }

    /// <summary>Back where the scene put it: at its moorings, or at the start of its course,
    /// still, level and on an even keel.</summary>
    public void Reset()
    {
        _acc = 0f;
        _b.y = _b.vy = _b.pitch = _b.roll = _b.wp = _b.wr = _b.heel = 0f;
        Begin();
    }

    void Begin()
    {
        _s = 0f; _rudder = 0f; _thrust = 0f; _wait = 0f; _b.r = 0f;
        Visible = true;
        if (_path == null) { _p = _p0; _h = _h0; _b.vx = _b.vz = 0f; return; }
        _p = _path[0];
        Vector2 d = (_path[1] - _path[0]).normalized;
        _h = Mathf.Atan2(d.x, d.y);
        _b.vx = d.x * _cruise; _b.vz = d.y * _cruise;
    }

    public void Advance(float dt)
    {
        _acc = Mathf.Min(_acc + dt, 0.1f);
        while (_acc >= Step) { _acc -= Step; One(Step); }
        if (float.IsNaN(_p.x) || float.IsNaN(_p.y) || float.IsNaN(_h)) Begin();
    }

    void One(float dt)
    {
        if (!Visible)
        {
            _wait += dt;
            if (_wait >= PauseS) Begin();
            return;
        }
        float M = _b.mass, L = _b.length, B = _b.beam, I = M * (L * L + B * B) / 12f;
        Vector2 f = new Vector2(Mathf.Sin(_h), Mathf.Cos(_h)), side = new Vector2(f.y, -f.x);
        Vector2 v = new Vector2(_b.vx, _b.vz);

        // the water, against the current under the hull
        _water.SampleStill(_p, out _, out Vector2 current);
        Vector2 rel = v - current;
        float u = Vector2.Dot(rel, f), w = Vector2.Dot(rel, side);
        float dragAhead = 0.5f * RhoW * 0.25f * B * _draft;
        float X = -dragAhead * Mathf.Abs(u) * u - 0.02f * M * u;
        float Y = -0.5f * RhoW * L * _draft * Mathf.Abs(w) * w - 0.15f * M * w;
        // the waves under it: down their slope
        X -= M * G * Mathf.Clamp(_b.slopeAlong, -0.1f, 0.1f);
        Y -= M * G * Mathf.Clamp(_b.slopeAcross, -0.1f, 0.1f);
        // the wind on what stands above the water
        float above = Mathf.Max(_b.height - _draft, 0.3f), windSide = 0f;
        var wind = WindGrid.Active;
        if (wind != null && wind.Ready)
        {
            Vector3 a = wind.SampleVelocity(_water.GLToWorld(_p, _b.y + 0.5f * _b.height));
            Vector2 air = new Vector2(-a.x, a.z) - v;
            float au = Vector2.Dot(air, f), aw = Vector2.Dot(air, side);
            X += 0.5f * RhoA * 0.8f * B * above * Mathf.Abs(au) * au;
            windSide = 0.5f * RhoA * 0.9f * 0.6f * L * above * Mathf.Abs(aw) * aw;
            Y += windSide;
        }
        float N = windSide * 0.04f * L * (_path != null ? 0.5f : 1f);

        if (_path != null) Helm(dt, v, f, side, u, dragAhead, M, L, B, I, ref X, ref Y, ref N);
        else Lines(v, f, side, M, L, I, ref X, ref Y, ref N);
        if (!Visible) return;

        // the water that has to move with the hull counts as mass: little ahead, much sideways
        v += dt * (f * (X / (1.05f * M)) + side * (Y / (1.6f * M)));
        _b.r += dt * N / (1.3f * I);
        _p += dt * v;
        _h = Wrap(_h + dt * _b.r);
        _b.vx = v.x; _b.vz = v.y;
        // it leans: away from the wind, and out of a turn
        _b.heel = (-windSide * 0.5f * above) + M * Vector2.Dot(v, f) * _b.r * 0.35f * _b.height;
    }

    void Helm(float dt, Vector2 v, Vector2 f, Vector2 side, float u, float dragAhead, float M, float L, float B, float I,
              ref float X, ref float Y, ref float N)
    {
        float end = _cum[_cum.Count - 1];
        // how far along it is: the course's nearest point, only ever onward
        while (_s < end && (At(_s + 0.1f) - _p).sqrMagnitude < (At(_s) - _p).sqrMagnitude) _s += 0.1f;
        if (_s >= end - 0.2f) { Visible = false; _wait = 0f; _b.heel = 0f; return; }

        Vector2 aim = At(_s + 1.2f * L) - _p;
        float speed = v.magnitude, ahead = Vector2.Dot(v, f);
        float course = speed > 0.5f && ahead > 0f ? Mathf.Atan2(v.x, v.y) : _h;
        float err = Wrap(Mathf.Atan2(aim.x, aim.y) - course);
        float want = Mathf.Clamp(1.2f * err - 0.6f * (L / Mathf.Max(speed, 1f)) * _b.r, -0.6f, 0.6f);
        _rudder += Mathf.Clamp(want - _rudder, -0.12f * dt, 0.12f * dt);
        float way = Mathf.Max(u, 0.5f);                        // a rudder bites by the water past it
        N += I * (1.1f * way / L * _rudder - _b.r) / (1.2f * L / Mathf.Max(way, 1f));
        // far off its heading the bow thruster helps
        Vector2 along = At(_s + 1f) - At(_s - 1f);
        float dev = Wrap(Mathf.Atan2(along.x, along.y) - _h);
        if (Mathf.Abs(dev) > 0.35f) N += 1.3f * I * (0.15f * Mathf.Sign(dev) * (Mathf.Abs(dev) - 0.35f) - 0.5f * _b.r);

        // thrusters toward the course, and the corridor's edge
        float off = Vector2.Dot(At(_s) - _p, side), slide = Vector2.Dot(v, side), edge = 0.4f * B + 2f;
        Y += 1.6f * M * Mathf.Clamp(0.05f * off - 0.35f * slide, -0.15f, 0.15f);
        float over = Mathf.Abs(off) - edge;
        if (over > 0f) Y += 1.6f * M * (Mathf.Sign(off) * Mathf.Min(0.6f * over, 4f) - 1.2f * slide);

        float ask = 0.5f * M * (_cruise - ahead) + dragAhead * _cruise * _cruise;
        _thrust += (Mathf.Clamp(ask, -0.06f * M, 0.45f * M) - _thrust) * dt / 2f;      // an engine takes a while
        X += _thrust;
    }

    void Lines(Vector2 v, Vector2 f, Vector2 side, float M, float L, float I, ref float X, ref float Y, ref float N)
    {
        N -= 0.3f * I * _b.r;
        Vector2 f0 = new Vector2(Mathf.Sin(_h0), Mathf.Cos(_h0));
        for (int i = 0; i < 2; i++)
        {
            float q = (i == 0 ? 0.45f : -0.45f) * L;
            Vector2 line = _p0 + f0 * q - (_p + f * q);
            float d = line.magnitude;
            if (d <= 0.25f) continue;
            line /= d;
            float pull = Mathf.Max(0.8f * M * (d - 0.25f) - 0.25f * M * Vector2.Dot(v + side * (_b.r * q), line), 0f);
            X += pull * Vector2.Dot(line, f);
            Y += pull * Vector2.Dot(line, side);
            N += pull * Vector2.Dot(line, side) * q;
        }
    }

    // the course at s metres; past its ends, straight on
    Vector2 At(float s)
    {
        int i = 0;
        while (i < _cum.Count - 2 && _cum[i + 1] < s) i++;
        return Vector2.LerpUnclamped(_path[i], _path[i + 1], (s - _cum[i]) / Mathf.Max(_cum[i + 1] - _cum[i], 1e-6f));
    }

    static float Wrap(float a) => Mathf.Repeat(a + Mathf.PI, 2f * Mathf.PI) - Mathf.PI;
}
