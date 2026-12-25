using System;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// A mass-spring skeleton of a rooted object in the wind: server/physics/skeleton.py's
/// integrator, line for line (docs/viewer/FORMAT.md "physics", Skeleton). Positions are in the
/// skeleton's own model frame (metres, +Y up); the caller hands the wind in that frame.
///
/// Springs hold their rest length (XPBD, compliance 1 / k). A bend holds segment b->c at its
/// rest direction relative to a->b with a torque k x angle (with a and b fixed it is the clamp
/// at the root). Drag per node is 0.5 rho CdA |u_rel| u_rel. Gravity is off: the bend
/// stiffness is the effective one the fit saw. Semi-implicit Euler in substeps.
///
/// A "windCurve" in the spec (physics.json, server/physics/bundle.py; read from a wind ladder of
/// clips, server/physics/probes/sweep.py) makes the bends' stiffness and damping follow the wind
/// at the tip: k = k0 x stiffness(|u|), d = d0 x sqrt(stiffness) x damping(|u|) (a damping ratio
/// scaled by `damping` on a spring scaled by `stiffness`), linear between breakpoints. Read once
/// per Step on the CPU from the wind the caller hands in: no readback, nothing threaded.
/// </summary>
public class SkeletonSim
{
    public const float RhoAir = 1.225f;

    public string asset;
    public Vector3[] p0, p, v;
    public float[] m, w, cda;
    public bool[] isFixed;
    public int[] sa, sb;                // springs
    public float[] sk, sc, srest;
    public int[] ba, bb, bc;            // bends
    public float[] bk, bd;
    public int tip;
    public float tipHeight = 1f;
    public float[] bk0, bd0;            // the bends as fitted (the curve scales from these)
    float[] _cms, _ck, _cz; int _cn;    // the wind curve (WindGrid.ReadCurve)
    /// <summary>(stiffness x, damping x) the wind curve gave at the last Step; (1, 1) without one.</summary>
    public Vector2 CurveNow { get; private set; } = Vector2.one;

    Vector3[] _f, _prev;

    /// <summary>Builds from a parsed skeleton (BundleJson's dictionaries); null when it has no nodes.</summary>
    public static SkeletonSim FromJson(object spec, float scale = 1f)
    {
        var nodes = BundleJson.Arr(spec, "nodes");
        if (nodes == null || nodes.Count == 0) return null;
        var s = new SkeletonSim { asset = BundleJson.S(spec, "asset", "") };
        int n = nodes.Count;
        s.p0 = new Vector3[n]; s.p = new Vector3[n]; s.v = new Vector3[n];
        s.m = new float[n]; s.w = new float[n]; s.cda = new float[n]; s.isFixed = new bool[n];
        var cdA = BundleJson.Floats(BundleJson.Obj(spec, "drag"), "cdA");
        float rootY = float.NegativeInfinity, minY = float.PositiveInfinity;
        for (int i = 0; i < n; i++)
        {
            var q = BundleJson.Floats(nodes[i], "p") ?? new float[3];
            s.p0[i] = new Vector3(q[0], q[1], q[2]) * scale;
            s.p[i] = s.p0[i];
            s.m[i] = Mathf.Max(BundleJson.F(nodes[i], "m", 1f), 1e-6f) * scale * scale * scale;
            s.isFixed[i] = BundleJson.B(nodes[i], "fixed");
            s.w[i] = s.isFixed[i] ? 0f : 1f / s.m[i];
            s.cda[i] = (cdA != null && i < cdA.Length ? cdA[i] : 0f) * scale * scale;
            if (s.isFixed[i]) rootY = Mathf.Max(rootY, s.p0[i].y);
            minY = Mathf.Min(minY, s.p0[i].y);
            if (s.p0[i].y > s.p0[s.tip].y) s.tip = i;
        }
        if (float.IsNegativeInfinity(rootY)) rootY = minY;
        s.tipHeight = Mathf.Max(s.p0[s.tip].y - rootY, 1e-6f);

        var springs = BundleJson.Arr(spec, "springs") ?? new List<object>();
        s.sa = new int[springs.Count]; s.sb = new int[springs.Count];
        s.sk = new float[springs.Count]; s.sc = new float[springs.Count]; s.srest = new float[springs.Count];
        for (int i = 0; i < springs.Count; i++)
        {
            s.sa[i] = BundleJson.I(springs[i], "a", 0); s.sb[i] = BundleJson.I(springs[i], "b", 0);
            s.sk[i] = BundleJson.F(springs[i], "k", 1e6f) * scale;
            s.sc[i] = BundleJson.F(springs[i], "c", 0f) * scale;
            s.srest[i] = Vector3.Distance(s.p0[s.sa[i]], s.p0[s.sb[i]]);
        }

        var bends = BundleJson.Arr(spec, "bend") ?? new List<object>();
        var la = new List<int>(); var lb = new List<int>(); var lc = new List<int>();
        var lk = new List<float>(); var ld = new List<float>();
        foreach (var b in bends)
        {
            if (!BendFields(b, n, out int a, out int bn, out int c, out float damp)) continue;
            la.Add(a); lb.Add(bn); lc.Add(c);
            lk.Add(BundleJson.F(b, "k", 0f) * scale * scale * scale);
            ld.Add(damp * scale * scale * scale);
        }
        s.ba = la.ToArray(); s.bb = lb.ToArray(); s.bc = lc.ToArray(); s.bk = lk.ToArray(); s.bd = ld.ToArray();
        s.bk0 = (float[])s.bk.Clone(); s.bd0 = (float[])s.bd.Clone();
        s._cn = WindGrid.ReadCurve(BundleJson.Obj(spec, "windCurve"), out s._cms, out s._ck, out s._cz);
        s._f = new Vector3[n]; s._prev = new Vector3[n];
        return s;
    }

    // skeleton.py bend_fields: the third node is the key (beyond a, b, k) holding a whole number
    // that is a valid index other than a and b ("c" when two qualify); the damping is the other.
    static bool BendFields(object b, int n, out int a, out int bn, out int c, out float damp)
    {
        a = BundleJson.I(b, "a", -1); bn = BundleJson.I(b, "b", -1); c = -1; damp = 0f;
        var d = b as Dictionary<string, object>;
        if (d == null || a < 0 || bn < 0 || a >= n || bn >= n) return false;
        string key = null;
        foreach (var kv in d)
        {
            if (kv.Key == "a" || kv.Key == "b" || kv.Key == "k" || !(kv.Value is double x)) continue;
            bool whole = Math.Abs(x - Math.Round(x)) < 1e-9 && x >= 0 && x < n && (int)x != a && (int)x != bn;
            if (whole && (key == null || kv.Key == "c")) key = kv.Key;
        }
        if (key == null) return false;
        c = (int)(double)d[key];
        foreach (var kv in d)
            if (kv.Key != "a" && kv.Key != "b" && kv.Key != "k" && kv.Key != key && kv.Value is double y) { damp = (float)y; break; }
        return true;
    }

    public void Reset()
    {
        for (int i = 0; i < p.Length; i++) { p[i] = p0[i]; v[i] = Vector3.zero; }
    }

    /// <summary>skeleton.py substeps(): enough that the stiffest bend stays inside the explicit limit.</summary>
    float _h = 1f / 240f;

    public int Substeps(float dt)
    {
        float wmax = 0f;
        for (int i = 0; i < ba.Length; i++)
        {
            float L = Mathf.Max(Vector3.Distance(p0[bc[i]], p0[bb[i]]), 1e-6f);
            float mm = m[bc[i]];
            wmax = Mathf.Max(wmax, Mathf.Sqrt(Mathf.Max(bk[i], 0f) / (mm * L * L)), bd[i] / (mm * L * L));
        }
        return Mathf.Clamp(Mathf.CeilToInt(dt * wmax * 4f), 1, 60);   // capped lower than the reference: a frame's budget
    }

    /// <summary>Advance by dt. wind(node position) is the air's velocity there, in the model frame.</summary>
    public void Step(float dt, Func<Vector3, Vector3> wind)
    {
        if (_cn > 0 && wind != null)
        {
            Vector2 c = WindGrid.CurveAt(_cms, _ck, _cz, _cn, wind(p[tip]).magnitude);
            CurveNow = c;
            float dk = Mathf.Sqrt(c.x) * c.y;
            for (int i = 0; i < bk.Length; i++) { bk[i] = bk0[i] * c.x; bd[i] = bd0[i] * dk; }
        }
        int n = Substeps(dt);
        float h = dt / n;
        _h = h;
        for (int it = 0; it < n; it++)
        {
            for (int i = 0; i < _f.Length; i++) _f[i] = Vector3.zero;
            BendForces();
            if (wind != null)
                for (int i = 0; i < p.Length; i++)
                {
                    if (cda[i] <= 0f) continue;
                    Vector3 rel = wind(p[i]) - v[i];
                    _f[i] += 0.5f * RhoAir * cda[i] * rel.magnitude * rel;
                }
            for (int i = 0; i < p.Length; i++)
            {
                v[i] += h * w[i] * _f[i];
                _prev[i] = p[i];
                if (w[i] > 0f) p[i] += h * v[i];
            }
            for (int i = 0; i < sa.Length; i++)
            {
                int a = sa[i], b = sb[i];
                float wa = w[a], wb = w[b];
                if (wa + wb <= 0f) continue;
                Vector3 d = p[b] - p[a];
                float L = d.magnitude;
                if (L < 1e-9f) continue;
                Vector3 nrm = d / L;
                float alpha = 1f / (Mathf.Max(sk[i], 1e-9f) * h * h);
                float gamma = alpha * sc[i] * h;
                float dl = (-(L - srest[i]) - gamma * Vector3.Dot(nrm, (p[b] - _prev[b]) - (p[a] - _prev[a])))
                           / ((1f + gamma) * (wa + wb) + alpha);
                p[a] -= wa * dl * nrm;
                p[b] += wb * dl * nrm;
            }
            for (int i = 0; i < p.Length; i++)
            {
                if (isFixed[i]) { p[i] = p0[i]; v[i] = Vector3.zero; }
                else v[i] = (p[i] - _prev[i]) / h;
            }
        }
    }

    void BendForces()
    {
        for (int i = 0; i < ba.Length; i++)
        {
            int a = ba[i], b = bb[i], c = bc[i];
            Vector3 r1 = p0[b] - p0[a], r2 = p0[c] - p0[b];
            Vector3 e1 = p[b] - p[a], e2 = p[c] - p[b];
            float l1 = e1.magnitude, l2 = e2.magnitude;
            // skeleton.py _bend_forces: a bend no stiffer and no more damped than this substep
            // can hold for the lighter of its two moving nodes (a light bough on a heavy stem),
            // so a capped substep count cannot blow up.
            float lm = m[bc[i]];
            if (w[bb[i]] > 0f) lm = Mathf.Min(lm, m[bb[i]]);
            float rest2 = Mathf.Max((p0[bc[i]] - p0[bb[i]]).sqrMagnitude, 1e-12f);
            float kk = Mathf.Min(bk[i], lm * rest2 * 0.25f / (_h * _h));
            float dd = Mathf.Min(bd[i], lm * rest2 * 0.5f / _h);
            if (l1 < 1e-9f || l2 < 1e-9f || r1.sqrMagnitude < 1e-18f || r2.sqrMagnitude < 1e-18f) continue;
            Vector3 d0 = Quaternion.FromToRotation(r1.normalized, e1 / l1) * r2.normalized;
            Vector3 d = e2 / l2;
            Vector3 wv = Vector3.Cross(d, d0);
            float s = wv.magnitude;
            Vector3 f = Vector3.zero;
            if (s > 1e-9f)
            {
                float theta = Mathf.Atan2(s, Vector3.Dot(d, d0));
                f = kk * theta / l2 * Vector3.Cross(wv / s, d);
            }
            Vector3 vrel = v[c] - v[b];
            f -= dd * (vrel - Vector3.Dot(vrel, d) * d) / (l2 * l2);
            _f[c] += f;
            _f[b] -= f;
        }
    }

    /// <summary>The tip's sway as an angle per axis: (dx, dz) / its rest height above the root (rad).</summary>
    public Vector2 TipDeflection()
    {
        Vector3 d = p[tip] - p0[tip];
        return new Vector2(d.x, d.z) / tipHeight;
    }
}
