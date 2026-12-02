"""A mass-spring skeleton for one asset: built from its mesh, simulated under wind, and
fitted to a measured sway (frequency, amplitude, damping).

The skeleton is the schema the physics side shares (docs: dynamics.json):

    {"asset": id,
     "nodes":   [{"p": [x, y, z] model frame metres, "m": kg, "fixed": bool}],
     "springs": [{"a": i, "b": j, "k": N/m, "c": N s/m}],
     "bend":    [{"a": i, "b": j, "c": k, "k": N m/rad, "d": N m s/rad}],
                 (restores the direction of b->c relative to a->b in 3D: the rest direction
                  of b->c carried by the smallest rotation of a->b from its rest direction)
     "drag":    {"cdA": [m2 per node]},
     "skin":    "height-weighted two nearest nodes",
     "fit":     {"wind_ms", "freq_hz", "amp_rad", "damping_ratio", "source", "residual"}}

Model frame: +Y up, the asset's base at y = 0, metres at the scale the fit was made
for (`ref_scale` x the GLB's own units). Two fixed nodes clamp the base (one at the
ground, one 5% of the height below it) so the first bend element is a cantilever's root.

Three numbers carry the fit, one per measurement:
    bend stiffness scale  <- first-mode frequency   (k ~ f^2, exact for a bending chain)
    damping               <- damping ratio          (stiffness-proportional: c = 2 zeta k / w1)
    drag area scale       <- sway amplitude under the stated wind

The integrator here is a small reference (semi-implicit Euler with substeps) so a fit can
be checked without the engine. server/physics/skeleton.py, when present, is the engine's
own; both read this schema.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

RHO_AIR = 1.225
ROOTED = ("tree", "bush", "flower", "plant", "grass_tuft", "reed")
# Stiffness classes the agent may name -> first-mode frequency as a multiple of the
# class-free rule f = 1.8 h^-0.6 Hz (a 10 m tree 0.45 Hz, a 0.5 m flower 2.7 Hz).
STIFFNESS_CLASS = {"very flexible": 0.55, "flexible": 0.8, "medium": 1.0, "stiff": 1.5, "rigid": 2.2}
FREQ_RULE = (1.8, -0.6)          # f = a h^b
FREQ_BOUNDS = (0.8, 4.0)         # x h^-0.6: a 10 m tree 0.2-1.0 Hz, a 0.5 m flower 1.2-6 Hz
ZETA_BOUNDS = (0.02, 0.30)
AMP_BOUNDS_RAD = (0.002, 0.45)   # tip angle from the base, mean and sway together
DRAG_SCALE_BOUNDS = (0.2, 5.0)   # x the silhouette prior


def frequency_prior(height_m: float, stiffness_class: str = "medium") -> float:
    return FREQ_RULE[0] * max(height_m, 0.05) ** FREQ_RULE[1] * STIFFNESS_CLASS.get(stiffness_class, 1.0)


def frequency_bounds(height_m: float) -> tuple[float, float]:
    s = max(height_m, 0.05) ** FREQ_RULE[1]
    return FREQ_BOUNDS[0] * s, FREQ_BOUNDS[1] * s


# ── building ──────────────────────────────────────────────────────────────────

def build(vertices: np.ndarray, faces: Optional[np.ndarray], mass_kg: float, cls: str = "tree",
          levels: int = 6, asset: str = "", branches: bool = False) -> dict:
    """Skeleton of a rooted object from its mesh (vertices in metres, +Y up, any origin).

    branches=True adds the lateral bough nodes described below. They are off by default:
    the engine's simulator (physics/skeleton.py) went unstable on them for a 6 t tree, and
    instanced plants bend by the first mode alone, which the stem chain carries.

    Nodes run up the mesh's own centre line (the area-weighted centroid of each height
    slab), with two lateral nodes per slab where the slab is much wider than the stem
    (a crown's main boughs along its principal horizontal axis). Mass follows surface
    area per slab, weighted towards the base as wood is (taper), and sums to mass_kg.
    """
    v = np.asarray(vertices, np.float64)
    y0, y1 = float(v[:, 1].min()), float(v[:, 1].max())
    h = max(y1 - y0, 1e-4)
    if faces is not None and len(faces):
        tri = v[np.asarray(faces)]
        area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        pts, w = tri.mean(axis=1), area + 1e-12
    else:
        pts, w = v, np.ones(len(v))
    base_sel = pts[:, 1] <= y0 + 0.08 * h
    base_xz = np.average(pts[base_sel][:, [0, 2]], axis=0, weights=w[base_sel]) if base_sel.any() else np.average(pts[:, [0, 2]], axis=0, weights=w)
    edges = np.linspace(y0, y1, levels + 1)
    nodes, slab_r, slab_area, slab_axis = [], [], [], []
    nodes.append(dict(p=[float(base_xz[0]), -0.05 * h, float(base_xz[1])], m=0.0, fixed=True))   # below ground
    nodes.append(dict(p=[float(base_xz[0]), 0.0, float(base_xz[1])], m=0.0, fixed=True))        # at the ground
    prev = np.array([base_xz[0], base_xz[1]])
    for i in range(levels):
        sel = (pts[:, 1] >= edges[i]) & (pts[:, 1] <= edges[i + 1])
        if sel.sum() >= 3:
            c = np.average(pts[sel][:, [0, 2]], axis=0, weights=w[sel])
            d = pts[sel][:, [0, 2]] - c
            cov = (d * w[sel][:, None]).T @ d / w[sel].sum()
            ev, evec = np.linalg.eigh(cov)
            r, axis = float(math.sqrt(max(ev[-1], 0.0))), evec[:, -1]
            a = float(w[sel].sum())
        else:
            c, r, axis, a = prev, 0.0, np.array([1.0, 0.0]), 0.0
        # the centre line may lean but not jump: a slab's centroid is pulled by one bough
        c = prev + np.clip(c - prev, -0.35 * h / levels, 0.35 * h / levels)
        prev = c
        nodes.append(dict(p=[float(c[0]), float(edges[i + 1] - y0), float(c[1])], m=0.0, fixed=False))
        slab_r.append(r); slab_area.append(a); slab_axis.append(axis)
    axis_ids = list(range(1, levels + 2))                    # ground node .. tip
    slab_area = np.asarray(slab_area) + 1e-9
    # wood mass: surface share x a taper weight (lower slabs carry the trunk)
    taper = np.linspace(1.6, 0.6, levels)
    share = slab_area * taper
    share = share / share.sum()
    # ...but a stem has little surface for its wood: half the mass goes up the stem by the
    # taper alone, so the lowest node is never a featherweight on the stiffest joint
    share = 0.5 * share + 0.5 * taper / taper.sum()
    stem_r = max(min(slab_r[0], 0.5 * max(slab_r)), 1e-4) if slab_r else 0.0
    springs, bend, lateral_of = [], [], {}
    for i in range(levels):
        n = axis_ids[i + 1]
        m_slab = float(mass_kg * share[i])
        wide = branches and cls in ("tree", "bush") and i >= levels // 3 and slab_r[i] > 2.5 * stem_r and slab_r[i] > 0.04 * h
        if wide:
            nodes[n]["m"] = 0.5 * m_slab
            c = np.array([nodes[n]["p"][0], nodes[n]["p"][2]])
            yy = nodes[n]["p"][1] - 0.5 * h / levels
            ids = []
            for sgn in (-1.0, 1.0):
                q = c + sgn * 1.2 * slab_r[i] * slab_axis[i]
                nodes.append(dict(p=[float(q[0]), float(yy), float(q[1])], m=0.25 * m_slab, fixed=False))
                ids.append(len(nodes) - 1)
            lateral_of[n] = ids
        else:
            nodes[n]["m"] = m_slab
    for a, b in zip([0] + axis_ids[:-1], axis_ids):
        springs.append(dict(a=a, b=b, k=1.0, c=0.0))
    chain = [0] + axis_ids
    for a, b, c in zip(chain[:-2], chain[1:-1], chain[2:]):
        bend.append(dict(a=a, b=b, c=c, k=1.0, c_=0.0, w=_taper((nodes[b]["p"][1]) / h)))
    for n, ids in lateral_of.items():
        below = chain[chain.index(n) - 1]
        for j in ids:
            springs.append(dict(a=n, b=j, k=1.0, c=0.0))
            bend.append(dict(a=below, b=n, c=j, k=1.0, c_=0.0, w=0.35 * _taper(nodes[n]["p"][1] / h)))
    # drag: the silhouette each node presents (slab width x slab height), leaf-porous
    cd = {"tree": 0.45, "bush": 0.5}.get(cls, 0.8)
    cda = [0.0] * len(nodes)
    for i in range(levels):
        n = axis_ids[i + 1]
        a_sil = max(2.0 * slab_r[i], 0.01 * h) * (h / levels)
        ids = lateral_of.get(n)
        if ids:
            cda[n] = 0.4 * cd * a_sil
            for j in ids:
                cda[j] = 0.3 * cd * a_sil
        else:
            cda[n] = cd * a_sil
    sk = dict(asset=asset, height_m=float(h), mass_kg=float(mass_kg), cls=cls, nodes=nodes, springs=springs,
              bend=[dict(a=b["a"], b=b["b"], c=b["c"], k=b["k"], c_damp=0.0, w=b["w"]) for b in bend],
              drag=dict(cdA=[float(x) for x in cda]), skin="height-weighted two nearest nodes",
              tip=axis_ids[-1], axis=axis_ids)
    set_stiffness(sk, 1.0, 0.0)
    return sk


def _taper(s: float) -> float:
    """Relative bending stiffness at height fraction s: a stem thinning to 35% of its base
    diameter has EI ~ d^4."""
    d = 1.0 - 0.65 * float(np.clip(s, 0.0, 1.0))
    return d ** 4


TAPER_DEFAULT = 0.65
TAPER_GRID = (0.0, 0.2, 0.35, 0.5, 0.65, 0.75, 0.83, 0.9, 0.95)


def set_taper(sk: dict, tau: float) -> None:
    """Bend weights for a stem whose diameter falls to (1 - tau) of its base at the tip
    (EI ~ d^4). tau 0: an even rod, all of it bending; tau near 1: a stiff foot and a whip."""
    h = max(sk["height_m"], 1e-9)
    for b in sk["bend"]:
        s = float(np.clip(sk["nodes"][b["b"]]["p"][1] / h, 0.0, 1.0))
        scale = 0.35 if b["c"] not in sk["axis"] else 1.0        # a bough's joint, as build() weights it
        b["w"] = scale * max(1.0 - tau * s, 0.02) ** 4
    sk["taper"] = float(tau)


def shape_exponent(sk: dict) -> Optional[float]:
    """p in displacement ~ height^p for the skeleton's lean in a steady wind (what a clip's
    mode_exponent measures), from the stem nodes above 15% of the height."""
    set_stiffness(sk, 1.0, 0.0)
    sim = Sim(sk)
    K, idx = sim.stiffness_matrix()
    F = (0.5 * RHO_AIR * sim.cda[idx][:, None] * np.array([1.0, 0.0, 0.0])[None, :]).ravel()
    x = np.linalg.lstsq(K, F, rcond=None)[0].reshape(-1, 3)
    pos = {int(i): x[k, 0] for k, i in enumerate(idx)}
    h = max(sk["height_m"], 1e-9)
    hs, ds = [], []
    for i in sk["axis"]:
        fr = sk["nodes"][i]["p"][1] / h
        if fr >= 0.15 and pos.get(i, 0.0) > 0:
            hs.append(fr); ds.append(pos[i])
    if len(hs) < 3:
        return None
    return float(np.polyfit(np.log(hs), np.log(ds), 1)[0])


def fit_taper(sk: dict, exponent: float) -> dict:
    """The taper whose lean has the clip's mode exponent, from TAPER_GRID. Leaves sk at it."""
    table = []
    for tau in TAPER_GRID:
        set_taper(sk, tau)
        p = shape_exponent(sk)
        if p is not None:
            table.append((tau, p))
    if not table:
        set_taper(sk, TAPER_DEFAULT)
        return dict(taper=TAPER_DEFAULT, reached=None, wanted=exponent, note="no shape could be computed")
    tau, p = min(table, key=lambda t: abs(t[1] - exponent))
    set_taper(sk, tau)
    lo, hi = min(t[1] for t in table), max(t[1] for t in table)
    return dict(taper=float(tau), reached=round(float(p), 3), wanted=round(float(exponent), 3),
                reachable=[round(float(lo), 3), round(float(hi), 3)],
                clipped=bool(exponent < lo - 0.15 or exponent > hi + 0.15))


def set_stiffness(sk: dict, k_base: float, zeta: float, f1: Optional[float] = None) -> None:
    """Bend stiffness k_base x each element's taper weight; damping stiffness-proportional
    for damping ratio zeta at f1; stretch springs stiff enough to stay out of the way."""
    w1 = 2.0 * math.pi * (f1 or 1.0)
    for b in sk["bend"]:
        b["k"] = float(k_base * b["w"])
        b["c_damp"] = float(2.0 * zeta * b["k"] / w1) if f1 else 0.0
    ws = 12.0 * w1 if f1 else 60.0
    total = sum(n["m"] for n in sk["nodes"]) or 1.0
    for s in sk["springs"]:
        # each stretch spring tuned to the lighter of its two ends, so none rings far
        # above the rest (a light tip on a heavy stem would otherwise set the time step)
        ma, mb = (sk["nodes"][s[e]]["m"] if not sk["nodes"][s[e]]["fixed"] else 1e30 for e in ("a", "b"))
        m = max(min(ma, mb), 1e-4 * total)
        s["k"] = float(m * ws * ws)
        s["c"] = float(2.0 * 0.5 * m * ws)


# ── mechanics ─────────────────────────────────────────────────────────────────

class Sim:
    """Reference mechanics. Elastic forces are the gradient of one energy,

        E = sum 1/2 k (L - L0)^2  +  sum 1/2 k_bend |v - T(u) v0|^2

    (u, v the unit directions of a->b and b->c; T(u) the smallest rotation taking a->b's
    rest direction to its present one), so nothing here can pump energy in. Damping is
    stiffness-proportional about the rest shape (-beta K v), which is what the per-element
    c / c_damp values in the schema amount to for small motion."""

    def __init__(self, sk: dict):
        import torch
        self.torch = torch
        self.sk = sk
        self.x0 = np.array([n["p"] for n in sk["nodes"]], np.float64)
        self.m = np.array([max(n["m"], 1e-9) for n in sk["nodes"]], np.float64)
        self.free = np.array([not n["fixed"] for n in sk["nodes"]])
        t = lambda a, d=torch.float64: torch.as_tensor(np.asarray(a), dtype=d)
        self.sa = t([s["a"] for s in sk["springs"]], torch.long); self.sb = t([s["b"] for s in sk["springs"]], torch.long)
        self.sk_ = t([s["k"] for s in sk["springs"]])
        self.ba = t([b["a"] for b in sk["bend"]], torch.long); self.bb = t([b["b"] for b in sk["bend"]], torch.long); self.bc = t([b["c"] for b in sk["bend"]], torch.long)
        self.bk = t([b["k"] for b in sk["bend"]])
        self.cda = np.array(sk["drag"]["cdA"], np.float64)
        X0 = t(self.x0)
        self.L0 = (X0[self.sb] - X0[self.sa]).norm(dim=1)
        u = X0[self.bb] - X0[self.ba]; v = X0[self.bc] - X0[self.bb]
        self.u0 = u / (u.norm(dim=1, keepdim=True) + 1e-12); self.v0 = v / (v.norm(dim=1, keepdim=True) + 1e-12)
        self._K = None
        bends = [b for b in sk["bend"] if b["k"] > 0]
        self.beta = float(np.median([b["c_damp"] / b["k"] for b in bends])) if bends else 0.0

    def energy(self, X):
        torch = self.torch
        d = X[self.sb] - X[self.sa]
        e = 0.5 * (self.sk_ * (d.norm(dim=1) - self.L0) ** 2).sum()
        u = X[self.bb] - X[self.ba]; v = X[self.bc] - X[self.bb]
        un = u / (u.norm(dim=1, keepdim=True) + 1e-12); vn = v / (v.norm(dim=1, keepdim=True) + 1e-12)
        w = torch.cross(self.u0, un, dim=1); c = (self.u0 * un).sum(dim=1, keepdim=True)
        tgt = self.v0 + torch.cross(w, self.v0, dim=1) + torch.cross(w, torch.cross(w, self.v0, dim=1), dim=1) / (1.0 + c + 1e-9)
        return e + 0.5 * (self.bk * ((vn - tgt) ** 2).sum(dim=1)).sum()

    def elastic(self, x: np.ndarray) -> np.ndarray:
        torch = self.torch
        X = torch.tensor(x, dtype=torch.float64, requires_grad=True)
        (g,) = torch.autograd.grad(self.energy(X), X)
        return -g.numpy()

    def stiffness_matrix(self):
        if self._K is None:
            torch = self.torch
            idx = np.flatnonzero(self.free)
            X0 = torch.tensor(self.x0, dtype=torch.float64)
            H = torch.autograd.functional.hessian(self.energy, X0).reshape(self.x0.size, self.x0.size).numpy()
            dof = (idx[:, None] * 3 + np.arange(3)[None, :]).ravel()
            K = H[np.ix_(dof, dof)]
            self._K = (0.5 * (K + K.T), idx)
        return self._K

    def modes(self, count: int = 3):
        """Lowest natural frequencies (Hz) and their shapes."""
        K, idx = self.stiffness_matrix()
        Mi = 1.0 / np.sqrt(np.repeat(self.m[idx], 3))
        ev, evec = np.linalg.eigh(Mi[:, None] * K * Mi[None, :])
        f = np.sqrt(np.clip(ev, 0.0, None)) / (2.0 * math.pi)
        return f[:count], evec[:, :count] * Mi[:, None], idx

    def sway_mode(self) -> float:
        """Frequency of the lowest mode that moves the tip sideways (a crown's twist about
        its stem can sit lower and is not what a sway measurement sees)."""
        K, idx = self.stiffness_matrix()
        f, shapes, _ = self.modes(min(8, K.shape[0]))
        tip = int(np.flatnonzero(idx == self.sk["tip"])[0])
        best = None
        for j in range(len(f)):
            sh = shapes[:, j].reshape(-1, 3)
            part = float(np.linalg.norm(sh[tip][[0, 2]]) / (np.abs(sh).max() + 1e-12))
            if part > 0.5:
                best = float(f[j]); break
        return best if best is not None else float(f[0])

    def static_tip_angle(self, wind_ms: float, direction=(1.0, 0.0, 0.0)) -> float:
        """Tip angle from the base (rad) under a steady wind, small-deflection (linear)."""
        K, idx = self.stiffness_matrix()
        w = np.asarray(direction, np.float64) * wind_ms
        F = (0.5 * RHO_AIR * self.cda[idx][:, None] * np.linalg.norm(w) * w[None, :]).ravel()
        x = np.linalg.lstsq(K, F, rcond=None)[0].reshape(-1, 3)
        tip = int(np.flatnonzero(idx == self.sk["tip"])[0])
        return float(np.linalg.norm(x[tip][[0, 2]]) / max(self.sk["height_m"], 1e-6))

    def run(self, seconds: float, wind_fn: Callable[[float, np.ndarray], np.ndarray], fps: float = 24.0,
            settle: float = 0.0) -> np.ndarray:
        """Node positions at each frame, (T, N, 3). wind_fn(t, x) -> (N, 3) m/s."""
        # Linearly implicit step (the rest stiffness K and the damping beta K taken implicitly,
        # the energy's own force and the drag explicitly): stable at a quarter of a frame
        # whatever the stretch springs ring at.
        K, idx = self.stiffness_matrix()
        dt = 1.0 / (fps * 4)
        M = np.diag(np.repeat(self.m[idx], 3))
        C = self.beta * K
        A = np.linalg.inv(M + dt * C + dt * dt * K)
        x = self.x0.copy(); v = np.zeros_like(x); out = []
        t, t_end, next_frame = -settle, seconds, 0.0
        while t < t_end - 1e-9:
            if t >= next_frame - 1e-9:
                out.append(x.copy()); next_frame += 1.0 / fps
            f = self.elastic(x)
            urel = wind_fn(max(t, 0.0), x) - v
            f += 0.5 * RHO_AIR * self.cda[:, None] * np.linalg.norm(urel, axis=1, keepdims=True) * urel
            vf = v[idx].ravel()
            rhs = dt * (f[idx].ravel() - C @ vf - dt * (K @ vf))
            v[idx] = (vf + A @ rhs).reshape(-1, 3)
            x = x + dt * v
            t += dt
        return np.stack(out[: int(round(seconds * fps))]) if out else np.zeros((0,) + x.shape)


def gusty_wind(wind_ms: float, direction=(1.0, 0.0, 0.0), gust: float = 0.35, seed: int = 0,
               profile: str = "steady", height_m: float = 1.0):
    """A wind for checking a fit: mean speed with slow gusts (a sum of low sinusoids, random
    phase), rising with height as u ~ (y/h)^0.2. profile 'release': full wind for the first
    40% of the clip... (the caller passes seconds) then calm, for a decay."""
    rng = np.random.default_rng(seed)
    fr = np.array([0.11, 0.23, 0.41, 0.73, 1.3]); ph = rng.uniform(0, 2 * math.pi, len(fr)); am = 1.0 / np.sqrt(fr); am /= np.sqrt((am ** 2).sum() / 2)
    d = np.asarray(direction, np.float64); d = d / (np.linalg.norm(d) + 1e-12)

    def fn(t, x, release_at=None):
        g = 1.0 + gust * float((am * np.sin(2 * math.pi * fr * t + ph)).sum())
        s = wind_ms * max(g, 0.0)
        if profile == "release" and fn.release_at is not None and t > fn.release_at:
            s *= math.exp(-(t - fn.release_at) / 0.15)
        prof = np.clip(np.maximum(x[:, 1], 0.0) / max(height_m, 1e-6), 0.05, 1.5) ** 0.2
        return s * prof[:, None] * d[None, :]
    fn.release_at = None
    return fn


def tip_angles(frames: np.ndarray, sk: dict) -> np.ndarray:
    """Tip angle from the base along x (rad) per frame."""
    tip = sk["tip"]
    return (frames[:, tip, 0] - sk["nodes"][tip]["p"][0]) / max(sk["height_m"], 1e-6)


# ── fitting ───────────────────────────────────────────────────────────────────

def fit(sk: dict, target: dict, seconds: float = 7.0, fps: float = 24.0) -> dict:
    """Set sk's stiffness, damping and drag so it reproduces target:
        {"wind_ms", "freq_hz", "amp_rad", "damping_ratio", "source"}  (amp: rms tip angle about
        rest, mean deflection and sway together). Returns the fit record and edits sk."""
    h = sk["height_m"]; clipped = []
    lo, hi = frequency_bounds(h)
    f_t = float(target["freq_hz"])
    if not lo <= f_t <= hi:
        clipped.append(f"freq_hz {f_t:.2f} outside {lo:.2f}-{hi:.2f} for {h:.1f} m; clipped")
        f_t = float(np.clip(f_t, lo, hi))
    z_t = float(target.get("damping_ratio") or 0.08)
    if not ZETA_BOUNDS[0] <= z_t <= ZETA_BOUNDS[1]:
        clipped.append(f"damping_ratio {z_t:.3f} outside {ZETA_BOUNDS[0]}-{ZETA_BOUNDS[1]}; clipped")
        z_t = float(np.clip(z_t, *ZETA_BOUNDS))
    a_t = float(target.get("amp_rad") or 0.0)
    if a_t and not AMP_BOUNDS_RAD[0] <= a_t <= AMP_BOUNDS_RAD[1]:
        clipped.append(f"amp_rad {a_t:.3f} outside {AMP_BOUNDS_RAD[0]}-{AMP_BOUNDS_RAD[1]}; clipped")
        a_t = float(np.clip(a_t, *AMP_BOUNDS_RAD))
    wind = float(target.get("wind_ms") or 4.0)
    # 1. frequency -> stiffness (k ~ f^2; two passes take out the stretch springs' share)
    k = max(sk["mass_kg"], 1e-6) * (2.0 * math.pi * f_t) ** 2 * h * h * 0.3   # order of magnitude; refined below
    for _ in range(4):
        set_stiffness(sk, k, z_t, f_t)
        f1 = Sim(sk).sway_mode()
        if f1 <= 0:
            break
        k *= (f_t / f1) ** 2
    set_stiffness(sk, k, z_t, f_t)
    f1 = Sim(sk).sway_mode()
    # 2. amplitude -> drag area: simulate under the stated wind, scale, repeat
    base_cda = np.array(sk["drag"]["cdA"], np.float64)
    scale, a_sim = 1.0, None
    wf = gusty_wind(wind, height_m=h, seed=1)
    if a_t:
        for _ in range(3):
            sk["drag"]["cdA"] = [float(x) for x in base_cda * scale]
            ang = tip_angles(Sim(sk).run(seconds, wf, fps, settle=2.0), sk)
            a_sim = float(np.sqrt((ang ** 2).mean()))
            if a_sim <= 1e-9:
                break
            new = float(np.clip(scale * (a_t / a_sim), *DRAG_SCALE_BOUNDS))
            if abs(new - scale) < 0.02 * scale:
                scale = new
                break
            scale = new
        if scale in DRAG_SCALE_BOUNDS:
            clipped.append(f"drag area scale hit its bound x{scale:g} (the stated wind cannot give this sway with a plausible area)")
        sk["drag"]["cdA"] = [float(x) for x in base_cda * scale]
    ang = tip_angles(Sim(sk).run(seconds, wf, fps, settle=2.0), sk)
    a_sim = float(np.sqrt((ang ** 2).mean()))
    z_out, simulator = z_t, "pipeline/dynamics/skeleton.py (reference; the engine was not available)"
    em = calibrate_engine(sk, f_t, z_t, a_t or None, wind, base_cda)
    if em is not None and em["freq_hz"] > 0:
        f1, z_out, a_sim = float(em["freq_hz"]), float(em["damping_ratio"]), abs(float(em["amp_rad"]))
        simulator = "server/physics/skeleton.py"
        if em.get("drag_scale") is not None:
            scale = em["drag_scale"]
            clipped[:] = [c for c in clipped if not c.startswith("drag area scale")]
            if scale in DRAG_SCALE_BOUNDS:
                clipped.append(f"drag area scale hit its bound x{scale:g} (the stated wind cannot give this sway with a plausible area)")
    res = [(f1 - float(target["freq_hz"])) / max(float(target["freq_hz"]), 1e-6)]
    if target.get("amp_rad"):
        res.append((a_sim - float(target["amp_rad"])) / max(float(target["amp_rad"]), 1e-6))
    if target.get("damping_ratio"):
        res.append((z_out - float(target["damping_ratio"])) / max(float(target["damping_ratio"]), 1e-6))
    rec = dict(wind_ms=wind, freq_hz=round(f1, 4), amp_rad=round(a_sim, 5), damping_ratio=round(z_out, 4),
               source=target.get("source", "prior"), residual=round(float(np.sqrt(np.mean(np.square(res)))), 4),
               target=dict(freq_hz=target.get("freq_hz"), amp_rad=target.get("amp_rad"), damping_ratio=target.get("damping_ratio")),
               drag_scale=float(scale), simulator=simulator,
               amp_is="the tip's lean from the base in a steady wind of wind_ms (rad); the clip's amp is its rms lean about rest",
               clipped=clipped)
    sk["fit"] = rec
    return rec


def engine():
    """The engine's reference simulator (server/physics/skeleton.py; SkeletonSim.cs follows it
    line for line), or None before it exists. A fit is only meaningful in the simulator that
    will play it: this file's own mechanics spread a bend's reaction differently and ring
    about 1.5x lower for the same numbers."""
    try:
        from physics import skeleton as eng
        return eng if hasattr(eng, "measure") and hasattr(eng, "Skeleton") else None
    except Exception:  # noqa: BLE001
        return None


def calibrate_engine(sk: dict, f_t: float, z_t: float, a_t: Optional[float], wind: float, base_cda: np.ndarray,
                     rounds: int = 3) -> Optional[dict]:
    """Rescale sk's bend stiffness, bend damping and drag area until the engine's simulator
    rings at f_t with damping z_t and leans a_t (rad at the tip) in a steady wind. Returns
    the engine's final reading, or None without the engine."""
    eng = engine()
    if eng is None:
        return None
    secs = float(np.clip(5.0 / max(f_t, 0.05), 4.0, 20.0))
    m = None
    for _ in range(rounds):
        m = eng.measure(public(sk), wind_ms=wind, seconds=secs)
        if not (np.isfinite(m["freq_hz"]) and np.isfinite(m["amp_rad"]) and m["freq_hz"] > 0):
            return None                                        # the engine cannot run this skeleton
        rf = f_t / m["freq_hz"]
        rz = z_t / max(m["damping_ratio"], 1e-4)
        if abs(rf - 1) < 0.02 and abs(rz - 1) < 0.08:
            break
        for b in sk["bend"]:
            b["k"] = float(b["k"] * rf * rf)
            b["c_damp"] = float(b["c_damp"] * float(np.clip(rz, 0.25, 4.0)) * rf)
    scale = None
    if a_t and m and abs(m["amp_rad"]) > 1e-9:
        cur = np.array(sk["drag"]["cdA"], np.float64)
        now = float(np.median(cur[base_cda > 0] / base_cda[base_cda > 0])) if (base_cda > 0).any() else 1.0
        scale = float(np.clip(now * a_t / abs(m["amp_rad"]), *DRAG_SCALE_BOUNDS))
        sk["drag"]["cdA"] = [float(x) for x in base_cda * scale]
    m = eng.measure(public(sk), wind_ms=wind, seconds=secs)
    if not (np.isfinite(m["freq_hz"]) and np.isfinite(m["amp_rad"])):
        return None
    m["drag_scale"] = scale
    return m


def dominant_frequency(x: np.ndarray, fps: float, band=(0.12, 6.0)) -> tuple[float, float]:
    """(frequency Hz, share of band power within +-1 bin of the peak) of a detrended track."""
    x = np.asarray(x, np.float64)
    n = len(x)
    if n < 16:
        return 0.0, 0.0
    t = np.arange(n)
    x = x - np.polyval(np.polyfit(t, x, 1), t)
    pad = 8 * n
    sp = np.abs(np.fft.rfft(x * np.hanning(n), pad)) ** 2
    fr = np.fft.rfftfreq(pad, 1.0 / fps)
    sel = (fr >= band[0]) & (fr <= band[1])
    if not sel.any() or sp[sel].sum() <= 0:
        return 0.0, 0.0
    i = int(np.flatnonzero(sel)[np.argmax(sp[sel])])
    w = 8                                                     # one unpadded bin
    lo = max(i - w, int(np.flatnonzero(sel)[0]))
    return float(fr[i]), float(min(sp[lo: i + w + 1].sum() / sp[sel].sum(), 1.0))


def public(sk: dict) -> dict:
    """The schema as shared: no builder-only fields."""
    return dict(asset=sk.get("asset", ""), ref_height_m=sk["height_m"], mass_kg=sk["mass_kg"],
                nodes=[dict(p=[round(float(c), 5) for c in n["p"]], m=float(f"{n['m']:.5g}"), fixed=bool(n["fixed"])) for n in sk["nodes"]],
                springs=[dict(a=int(s["a"]), b=int(s["b"]), k=float(f"{s['k']:.5g}"), c=float(f"{s['c']:.5g}")) for s in sk["springs"]],
                bend=[dict(a=int(b["a"]), b=int(b["b"]), c=int(b["c"]), k=float(f"{b['k']:.5g}"), d=float(f"{b['c_damp']:.5g}")) for b in sk["bend"]],
                drag=dict(cdA=[float(f"{x:.5g}") for x in sk["drag"]["cdA"]]), skin=sk["skin"], tip=int(sk["tip"]),
                axis=[int(i) for i in sk["axis"]], fit=sk.get("fit"))
