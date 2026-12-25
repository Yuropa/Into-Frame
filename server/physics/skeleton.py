"""Mass-spring skeletons for rooted objects in the wind.

The schema is the one the fitting stage writes (fixed between the two):

    {"asset": id,
     "nodes":   [{"p": [x, y, z] (model frame, metres), "m": kg, "fixed": bool}],
     "springs": [{"a": i, "b": j, "k": N/m, "c": N s/m}],
     "bend":    [{"a": i, "b": j, "c": k, "k": N m/rad, "d": N m s/rad}],   (see bend_fields)
     "drag":    {"cdA": [m2 per node]},
     "skin":    "height-weighted two nearest nodes",
     "fit":     {"wind_ms", "freq_hz", "amp_rad", "damping_ratio", "source": "video|prior", "residual"}}

A spring keeps its two nodes at their rest distance (XPBD, compliance 1 / k: a trunk's axial
stiffness is far beyond what an explicit step can take). A bend holds segment b->c at its rest
direction relative to segment a->b with a torque k x angle; with a and b both fixed it is the
clamp at the root. Gravity is off by default: a rooted plant's bend stiffness here is the
effective one (what its sway frequency shows, weight included), so it cannot buckle under a
weight the fit never separated out. Drag per node is 0.5 rho CdA |u_rel| u_rel, u_rel the wind at the node
less the node's velocity. Semi-implicit Euler in substeps.

SkeletonSim.cs is this file's integrator line for line.
"""
from __future__ import annotations

import copy

import numpy as np

RHO_AIR = 1.225


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The smallest rotation taking unit vector a to unit vector b (3x3)."""
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -0.999999:
        ax = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(ax) < 1e-6:
            ax = np.cross(a, [0.0, 0.0, 1.0])
        ax = ax / np.linalg.norm(ax)
        return 2.0 * np.outer(ax, ax) - np.eye(3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def bend_fields(b: dict, n_nodes: int) -> tuple[int, float]:
    """A bend's third node and its damping. The agreed schema writes both under "c" (a JSON
    object cannot hold the key twice), so this file writes the node as "c" and the damping as
    "d", and reads whatever arrives: of the keys beyond a, b and k, the node is the one holding
    an integer that is a valid index other than a and b ("c" when two qualify), the damping
    the other."""
    rest = {k: v for k, v in b.items() if k not in ("a", "b", "k") and isinstance(v, (int, float)) and not isinstance(v, bool)}
    ok = lambda v: isinstance(v, int) or (isinstance(v, float) and v.is_integer())
    cand = [k for k, v in rest.items() if ok(v) and 0 <= int(v) < n_nodes and int(v) not in (int(b["a"]), int(b["b"]))]
    if not cand:
        raise ValueError(f"bend {b}: no third node")
    key = "c" if "c" in cand else cand[0]
    damp = [float(v) for k, v in rest.items() if k != key]
    return int(rest[key]), (damp[0] if damp else 0.0)


class Skeleton:
    def __init__(self, spec: dict, gravity: float = 0.0, scale: float = 1.0):
        self.spec = spec
        self.asset = spec.get("asset", "")
        nodes = spec["nodes"]
        self.p0 = np.array([n["p"] for n in nodes], np.float64) * scale
        self.m = np.array([max(float(n.get("m", 1.0)), 1e-6) for n in nodes], np.float64) * scale ** 3
        self.fixed = np.array([bool(n.get("fixed", False)) for n in nodes])
        self.w = np.where(self.fixed, 0.0, 1.0 / self.m)
        self.p = self.p0.copy()
        self.v = np.zeros_like(self.p)
        self.springs = [(int(s["a"]), int(s["b"]), float(s.get("k", 1e6)) * scale, float(s.get("c", 0.0)) * scale)
                        for s in spec.get("springs", [])]
        self.rest = [float(np.linalg.norm(self.p0[b] - self.p0[a])) for a, b, _, _ in self.springs]
        # bend stiffness is k = E I / L ~ scale^3, its damping with it
        self.bend = []
        for b in spec.get("bend", []):
            c, damp = bend_fields(b, len(nodes))
            self.bend.append((int(b["a"]), int(b["b"]), c, float(b.get("k", 0.0)) * scale ** 3, damp * scale ** 3))
        cda = (spec.get("drag") or {}).get("cdA") or [0.0] * len(nodes)
        self.cda = np.array(cda, np.float64) * scale ** 2
        self.g = gravity
        self.t = 0.0
        self._lam = np.zeros(len(self.springs))
        self._h = 1.0 / 240.0
        self.clamped = 0              # bend evaluations held to the substep's limit
        # a wind curve (bundle.slice_curve; SkeletonSim.cs): the bends' k and d follow the wind at the tip
        self.curve = spec.get("windCurve")
        self.bend0 = list(self.bend)
        self.curve_now = (1.0, 1.0)

    # ── forces ────────────────────────────────────────────────────────────────
    def _bend_forces(self, F):
        p, v = self.p, self.v
        for a, b, c, k, cd in self.bend:
            r1 = self.p0[b] - self.p0[a]
            r2 = self.p0[c] - self.p0[b]
            e1 = p[b] - p[a]
            e2 = p[c] - p[b]
            l1, l2 = np.linalg.norm(e1), np.linalg.norm(e2)
            if l1 < 1e-9 or l2 < 1e-9:
                continue
            # No stiffer and no more damped than this substep can hold for the lighter of the
            # bend's two moving nodes (a light bough on a heavy stem): with the substep count
            # capped, an explicit bend beyond h w = 1/2 is what blew up a 6 t tree's boughs.
            lm = self.m[c] if self.fixed[b] else min(self.m[c], self.m[b])
            rest2 = max(float(np.dot(r2, r2)), 1e-12)
            k_lim, d_lim = lm * rest2 * 0.25 / (self._h * self._h), lm * rest2 * 0.5 / self._h
            if k > k_lim or cd > d_lim:
                self.clamped += 1
                k, cd = min(k, k_lim), min(cd, d_lim)
            R = _rotation_between(r1 / np.linalg.norm(r1), e1 / l1)
            d0 = R @ (r2 / np.linalg.norm(r2))
            d = e2 / l2
            w = np.cross(d, d0)
            s = np.linalg.norm(w)
            f = np.zeros(3)
            if s > 1e-9:
                theta = np.arctan2(s, float(np.dot(d, d0)))
                f = k * theta / l2 * np.cross(w / s, d)
            vrel = v[c] - v[b]
            f = f - cd * (vrel - np.dot(vrel, d) * d) / (l2 * l2)
            F[c] += f
            F[b] -= f

    def step(self, dt: float, wind=None, substeps: int | None = None):
        """wind: None, a 3-vector, an (n, 3) array, or a callable p (n, 3) -> (n, 3)."""
        if self.curve and wind is not None:
            from .wind import curve_at
            tip = self.tip()
            u = wind(self.p[tip:tip + 1])[0] if callable(wind) else np.broadcast_to(np.asarray(wind, np.float64), self.p.shape)[tip]
            ks, zs = (float(x) for x in curve_at(self.curve, float(np.linalg.norm(u))))
            self.curve_now = (ks, zs)
            self.bend = [(a, b, c, k * ks, d * np.sqrt(ks) * zs) for a, b, c, k, d in self.bend0]
        n = substeps or self.substeps(dt)
        h = dt / n
        self._h = h
        for _ in range(n):
            F = np.zeros_like(self.p)
            F[:, 1] -= self.m * self.g
            self._bend_forces(F)
            if wind is not None:
                u = wind(self.p) if callable(wind) else np.broadcast_to(np.asarray(wind, np.float64), self.p.shape)
                rel = u - self.v
                F += 0.5 * RHO_AIR * self.cda[:, None] * np.linalg.norm(rel, axis=1)[:, None] * rel
            self.v += h * F * self.w[:, None]
            prev = self.p.copy()
            self.p = self.p + h * self.v * (self.w[:, None] > 0)
            # springs: XPBD distance constraints (one pass per substep)
            for i, (a, b, k, c) in enumerate(self.springs):
                wa, wb = self.w[a], self.w[b]
                if wa + wb <= 0:
                    continue
                d = self.p[b] - self.p[a]
                L = np.linalg.norm(d)
                if L < 1e-12:
                    continue
                nrm = d / L
                alpha = 1.0 / (max(k, 1e-9) * h * h)
                gamma = alpha * c * h          # XPBD damping (beta = c / k ... written per Macklin 2016)
                dl = (-(L - self.rest[i]) - gamma * float(np.dot(nrm, (self.p[b] - prev[b]) - (self.p[a] - prev[a])))) \
                     / ((1.0 + gamma) * (wa + wb) + alpha)
                self.p[a] -= wa * dl * nrm
                self.p[b] += wb * dl * nrm
            self.v = (self.p - prev) / h
            self.v[self.fixed] = 0.0
            self.p[self.fixed] = self.p0[self.fixed]
            self.t += h

    def substeps(self, dt: float) -> int:
        """Enough substeps that the stiffest bend stays well inside the explicit limit."""
        wmax = 0.0
        for a, b, c, k, cd in self.bend:
            L = max(np.linalg.norm(self.p0[c] - self.p0[b]), 1e-6)
            m = self.m[c]
            wmax = max(wmax, np.sqrt(max(k, 0.0) / (m * L * L)), cd / (m * L * L))
        return int(np.clip(np.ceil(dt * wmax * 4.0), 1, 400))

    # ── readings ──────────────────────────────────────────────────────────────
    def tip(self) -> int:
        return int(np.argmax(self.p0[:, 1]))

    def root(self) -> np.ndarray:
        f = self.p0[self.fixed]
        return f[np.argmax(f[:, 1])] if len(f) else self.p0[np.argmin(self.p0[:, 1])]

    def tip_deflection(self) -> np.ndarray:
        """The tip's sway as an angle per axis: (dx, dz) / its rest height above the root (rad)."""
        i = self.tip()
        hgt = max(self.p0[i, 1] - self.root()[1], 1e-6)
        d = self.p[i] - self.p0[i]
        return np.array([d[0], d[2]]) / hgt

    def reset(self):
        self.p = self.p0.copy()
        self.v[:] = 0.0
        self.t = 0.0


def chain(asset: str, height_m: float, segments: int = 3, mass_kg: float = 10.0, k_bend: float = 100.0,
          c_bend: float = 1.0, cda_m2: float = 0.5) -> dict:
    """A vertical chain: an anchor one segment under the root (both fixed, the clamp), then
    `segments` free nodes to the tip. Mass, stiffness and drag area taper toward the tip."""
    L = height_m / segments
    nodes = [{"p": [0.0, -L, 0.0], "m": 1.0, "fixed": True}, {"p": [0.0, 0.0, 0.0], "m": 1.0, "fixed": True}]
    wts = np.array([segments - i for i in range(segments)], np.float64)
    wts = wts / wts.sum()
    for i in range(segments):
        nodes.append({"p": [0.0, round(L * (i + 1), 5), 0.0], "m": float(mass_kg * wts[i]), "fixed": False})
    springs = [{"a": i, "b": i + 1, "k": 1e7, "c": 0.0} for i in range(len(nodes) - 1)]
    taper = [((segments - i) / segments) ** 2 for i in range(segments)]
    bend = [{"a": i, "b": i + 1, "c": i + 2, "k": float(k_bend * taper[i]), "d": float(c_bend * taper[i])} for i in range(segments)]
    crown = np.array([0.0, 0.0] + [(i + 1) / segments for i in range(segments)])
    crown = crown / max(crown.sum(), 1e-9)
    return {"asset": asset, "nodes": nodes, "springs": springs, "bend": bend,
            "drag": {"cdA": [float(cda_m2 * c) for c in crown]},
            "skin": "height-weighted two nearest nodes", "fit": {}}


def measure(spec: dict, wind_ms: float = 5.0, gravity: float = 0.0, seconds: float = 20.0, dt: float = 1 / 120) -> dict:
    """Ring a skeleton and lean it into a steady wind: its first natural frequency (Hz), damping
    ratio (log decrement) and the tip's steady deflection (rad) at wind_ms."""
    s = Skeleton(spec, gravity=gravity)
    # steady lean
    for _ in range(int(seconds / dt)):
        s.step(dt, wind=[wind_ms, 0.0, 0.0])
    amp = float(np.mean([s.tip_deflection()[0]]))
    tail = []
    for _ in range(int(2.0 / dt)):
        s.step(dt, wind=[wind_ms, 0.0, 0.0])
        tail.append(s.tip_deflection()[0])
    amp = float(np.mean(tail))
    # ring down from that lean with the wind off
    xs = []
    for _ in range(int(seconds / dt)):
        s.step(dt)
        xs.append(s.tip_deflection()[0])
    xs = np.array(xs)
    xs = xs - xs[-int(1.0 / dt):].mean()
    sign = np.sign(xs)
    up = np.where((sign[:-1] <= 0) & (sign[1:] > 0))[0]
    freq, zeta = 0.0, 1.0
    if len(up) >= 3:
        # interpolate the crossings
        tc = [(i + (-xs[i]) / (xs[i + 1] - xs[i])) * dt for i in up]
        periods = np.diff(tc)
        freq = float(1.0 / np.median(periods))
        peaks = [float(np.max(xs[up[i]:up[i + 1]])) for i in range(len(up) - 1)]
        peaks = [q for q in peaks if q > 1e-7]
        if len(peaks) >= 2:
            dec = np.log(peaks[0] / peaks[-1]) / (len(peaks) - 1)
            zeta = float(dec / np.sqrt(4 * np.pi ** 2 + dec ** 2))
    return {"freq_hz": freq, "damping_ratio": zeta, "amp_rad": amp, "wind_ms": wind_ms}


def prior_skeleton(asset: str, height_m: float, freq_hz: float, amp_rad: float, wind_ms: float = 5.0,
                   damping_ratio: float = 0.12, mass_kg: float | None = None, segments: int = 3) -> dict:
    """A chain tuned so its measured frequency, steady lean at wind_ms and damping match the
    numbers given (the look the scene's sway already has, or a video fit's)."""
    mass = mass_kg if mass_kg else max(0.02, 8.0 * height_m ** 2.2)
    w = 2 * np.pi * freq_hz
    L = height_m / segments
    spec = chain(asset, height_m, segments, mass, k_bend=mass * (w * height_m) ** 2 / 3.0, c_bend=0.0, cda_m2=0.3 * height_m ** 2)
    secs = max(8.0, 8.0 / max(freq_hz, 0.05))
    for _ in range(3):
        for b in spec["bend"]:
            b["d"] = float(2.0 * damping_ratio * b["k"] / w)
        m = measure(spec, wind_ms, seconds=secs)
        if m["freq_hz"] <= 0:
            break
        r = (freq_hz / m["freq_hz"]) ** 2
        for b in spec["bend"]:
            b["k"] *= r
        if abs(m["amp_rad"]) > 1e-9:
            q = amp_rad / (m["amp_rad"] / r)        # the lean falls as the stiffness rises
            spec["drag"]["cdA"] = [float(c * q) for c in spec["drag"]["cdA"]]
    for b in spec["bend"]:
        b["d"] = float(2.0 * damping_ratio * b["k"] / w)
    m = measure(spec, wind_ms, seconds=secs)
    spec["fit"] = {"wind_ms": wind_ms, "freq_hz": round(m["freq_hz"], 4), "amp_rad": round(m["amp_rad"], 5),
                   "damping_ratio": round(m["damping_ratio"], 4), "source": "prior", "residual": None}
    return spec


def modal_reduce(spec: dict) -> dict:
    """What the sway response field needs of a skeleton: one damped oscillator
    theta'' + 2 zeta w theta' + w^2 theta = w^2 amp (|U| / wind_ms)^2, along the wind.
    Taken from the skeleton's `fit` when it carries one, measured otherwise."""
    fit = dict(spec.get("fit") or {})
    need = ("freq_hz", "amp_rad", "damping_ratio", "wind_ms")
    if not all(isinstance(fit.get(k), (int, float)) and fit.get(k) == fit.get(k) for k in need) or fit["freq_hz"] <= 0:
        m = measure(spec, float(fit.get("wind_ms") or 5.0))
        fit.update(m)
    nodes = np.array([n["p"] for n in spec["nodes"]], np.float64)
    fixed = [n.get("fixed", False) for n in spec["nodes"]]
    base = max([p[1] for p, f in zip(nodes, fixed) if f], default=float(nodes[:, 1].min()))
    return {"freqHz": float(fit["freq_hz"]), "dampingRatio": float(np.clip(fit["damping_ratio"], 0.02, 1.5)),
            "ampRad": float(fit["amp_rad"]), "windMs": float(max(fit["wind_ms"], 0.1)),
            "heightM": float(nodes[:, 1].max() - base), "source": fit.get("source", "measured")}
