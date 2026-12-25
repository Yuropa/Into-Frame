"""A 2D wind field over the scene with a height profile on top.

One horizontal velocity per cell at the reference height (10 m above the ground); the wind an
object feels at height h above the ground is that velocity times a log profile, so a crown
feels more than a flower. Each step, in this order (WindSim.compute runs the same kernels):

    1. Force     relax toward the target: the base wind times a gust pattern that travels
                 downwind at the base speed (quickly in a band at the grid's edge, slowly inside)
    2. Advect    semi-Lagrangian, bilinear
    3. Obstacle  porous drag (vegetation), then solid cells stopped (buildings, rock, steep ground)
    4. Project   divergence, Jacobi pressure (open edges p = 0, solid neighbours Neumann),
                 subtract the gradient, stop the solid cells again

Nothing here knows about a particular scene; server/physics/bundle.py makes the obstacle maps.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np

GUST_OCTAVES = 3


@dataclass
class WindParams:
    n: int = 128                    # cells a side
    size_m: float = 200.0           # metres a side
    origin: tuple = (-100.0, -100.0)  # x0, z0 of the grid's corner (GL frame)
    dt: float = 1.0 / 30.0          # fixed step, s
    dir: tuple = (1.0, 0.0)         # unit vector the wind blows toward (x, z)
    speed_ms: float = 3.0           # at the reference height
    gustiness: float = 0.4          # 0..1: the gust pattern's share of the speed
    gust_scale_m: float = 40.0      # the longest gust's length along the wind
    turn_rad: float = 0.25          # how far a full gust turns the wind
    tau_s: float = 4.0              # relaxation toward the target inside the grid
    edge_tau_s: float = 0.4         # and in the edge band
    edge_cells: int = 6
    jacobi: int = 40
    z_ref_m: float = 10.0           # the height the grid's velocity is at
    z0_m: float = 0.05              # roughness length (short grass)
    profile_max: float = 1.6
    seed: int = 7

    @property
    def dx(self) -> float:
        return self.size_m / self.n

    def phases(self) -> np.ndarray:
        """GUST_OCTAVES x 4: along-wind phase, cross-wind phase, turn phase, weight."""
        r = np.random.default_rng(self.seed)
        ph = r.uniform(0.0, 2.0 * np.pi, (GUST_OCTAVES, 3))
        w = np.array([0.55, 0.30, 0.15])[:GUST_OCTAVES]
        return np.concatenate([ph, w[:, None]], axis=1).astype(np.float32)

    def to_json(self) -> dict:
        d = asdict(self)
        d["origin"] = [float(v) for v in self.origin]
        d["dir"] = [float(v) for v in self.dir]
        d["dx"] = self.dx
        d["phases"] = [[round(float(v), 6) for v in row] for row in self.phases()]
        return d


def log_profile(h, z_ref=10.0, z0=0.05, cap=1.6):
    """Share of the reference-height wind felt h metres above the ground."""
    h = np.maximum(np.asarray(h, dtype=np.float64), 0.0)
    return np.minimum(np.log((h + z0) / z0) / np.log((z_ref + z0) / z0), cap)


def _bilinear(a: np.ndarray, fx: np.ndarray, fz: np.ndarray) -> np.ndarray:
    """a sampled at fractional cell-centre coordinates (fx, fz), clamped to the grid."""
    n_z, n_x = a.shape
    fx = np.clip(fx, 0.0, n_x - 1.0)
    fz = np.clip(fz, 0.0, n_z - 1.0)
    x0 = np.minimum(np.floor(fx).astype(np.int64), n_x - 2)
    z0 = np.minimum(np.floor(fz).astype(np.int64), n_z - 2)
    tx = fx - x0
    tz = fz - z0
    return ((a[z0, x0] * (1 - tx) + a[z0, x0 + 1] * tx) * (1 - tz)
            + (a[z0 + 1, x0] * (1 - tx) + a[z0 + 1, x0 + 1] * tx) * tz)


class WindField:
    def __init__(self, params: WindParams | None = None, solid=None, drag=None, ground=None):
        self.p = p = params or WindParams()
        n = p.n
        z = lambda a: np.zeros((n, n), np.float32) if a is None else np.asarray(a, np.float32).reshape(n, n)
        self.solid = np.clip(z(solid), 0.0, 1.0)   # 1 = nothing passes
        self.drag = np.maximum(z(drag), 0.0)       # porous drag, 1/m: du/dt = -drag |u| u
        self.ground = z(ground)                    # ground height (GL y), for the height profile
        self.t = 0.0
        d = np.asarray(p.dir, np.float64)
        self.dir = d / max(np.linalg.norm(d), 1e-9)
        self._ph = p.phases().astype(np.float64)
        c = (np.arange(n) + 0.5) * p.dx
        self.X = (p.origin[0] + c)[None, :].repeat(n, 0)
        self.Z = (p.origin[1] + c)[:, None].repeat(n, 1)
        e = np.minimum(np.minimum(np.arange(n), n - 1 - np.arange(n))[None, :],
                       np.minimum(np.arange(n), n - 1 - np.arange(n))[:, None])
        edge = np.clip(1.0 - e / max(p.edge_cells, 1), 0.0, 1.0)
        # per-step blend toward the target (1 - exp(-dt / tau)), edge band to interior
        self.relax = ((1.0 - np.exp(-p.dt / p.edge_tau_s)) * edge
                      + (1.0 - np.exp(-p.dt / p.tau_s)) * (1.0 - edge)).astype(np.float32)
        self.u, self.v = self.target(0.0)
        self.u *= 1.0 - self.solid
        self.v *= 1.0 - self.solid
        self.pressure = np.zeros((n, n), np.float32)

    # ── 1. the target: base wind x travelling gusts ─────────────────────────────
    def gust(self, x, z, t):
        """(speed factor - 1) / gustiness and turn / turn_rad, each roughly -1..1."""
        p = self.p
        s = x * self.dir[0] + z * self.dir[1] - p.speed_ms * t      # frozen pattern, carried downwind
        c = -x * self.dir[1] + z * self.dir[0]
        g = 0.0
        turn = 0.0
        for k in range(GUST_OCTAVES):
            lam = p.gust_scale_m / (1.0 + 0.9 * k) ** 1.5
            a, b, q, w = self._ph[k]
            g = g + w * np.sin(2 * np.pi * s / lam + a) * np.cos(2 * np.pi * c / (2.3 * lam) + b)
            turn = turn + w * np.sin(2 * np.pi * s / (1.7 * lam) + q) * np.sin(2 * np.pi * c / (2.3 * lam) + b)
        return g * 1.6, turn * 1.6

    def target_at(self, x, z, t):
        p = self.p
        g, turn = self.gust(x, z, t)
        speed = p.speed_ms * np.maximum(1.0 + p.gustiness * g, 0.1)
        ang = p.turn_rad * p.gustiness * turn
        ca, sa = np.cos(ang), np.sin(ang)
        return speed * (self.dir[0] * ca - self.dir[1] * sa), speed * (self.dir[0] * sa + self.dir[1] * ca)

    def target(self, t):
        u, v = self.target_at(self.X, self.Z, t)
        return u.astype(np.float32), v.astype(np.float32)

    # ── one step ─────────────────────────────────────────────────────────────
    def step(self):
        p = self.p
        n, dx, dt = p.n, p.dx, p.dt
        free = 1.0 - self.solid
        # 1. Force
        tu, tv = self.target(self.t)
        u = self.u + (tu * free - self.u) * self.relax
        v = self.v + (tv * free - self.v) * self.relax
        # 2. Advect
        ix = np.arange(n, dtype=np.float32)[None, :].repeat(n, 0)
        iz = np.arange(n, dtype=np.float32)[:, None].repeat(n, 1)
        bx = ix - u * dt / dx
        bz = iz - v * dt / dx
        u, v = _bilinear(u, bx, bz), _bilinear(v, bx, bz)
        # 3. Obstacle
        f = 1.0 / (1.0 + dt * self.drag * np.hypot(u, v))
        u = u * f * free
        v = v * f * free
        # 4. Project
        blocked = self.solid > 0.5

        def nb(a, dz, dxi, outside):
            """a at the neighbour (iz + dz, ix + dxi): `outside` beyond the grid, the cell's own
            value where the neighbour is solid (pressure only)."""
            r = np.full_like(a, outside)
            src = a[max(dz, 0):n + min(dz, 0), max(dxi, 0):n + min(dxi, 0)]
            r[max(-dz, 0):n + min(-dz, 0), max(-dxi, 0):n + min(-dxi, 0)] = src
            return r

        def nbe(a, dz, dxi):
            """velocity neighbour, clamped at the grid's edge."""
            zi = np.clip(np.arange(n) + dz, 0, n - 1)
            xi = np.clip(np.arange(n) + dxi, 0, n - 1)
            return a[zi][:, xi]

        div = (nbe(u, 0, 1) - nbe(u, 0, -1) + nbe(v, 1, 0) - nbe(v, -1, 0)) / (2.0 * dx)
        # A gust front is air arriving from aloft: in this horizontal slice it is a source,
        # not a flow to be squeezed flat. Projecting to zero divergence removed four fifths
        # of every gust; the flow is projected to the divergence of the gust pattern instead,
        # so fronts cross the grid at full strength and obstacles still part the wind.
        div = div - (nbe(tu, 0, 1) - nbe(tu, 0, -1) + nbe(tv, 1, 0) - nbe(tv, -1, 0)) / (2.0 * dx) * free
        bl = {(0, 1): nbe(blocked, 0, 1), (0, -1): nbe(blocked, 0, -1), (1, 0): nbe(blocked, 1, 0), (-1, 0): nbe(blocked, -1, 0)}
        pr = np.zeros((n, n), np.float32)

        def pn(pr, dz, dxi):
            q = nb(pr, dz, dxi, 0.0)
            return np.where(bl[(dz, dxi)], pr, q)

        for _ in range(p.jacobi):
            pr = (pn(pr, 0, 1) + pn(pr, 0, -1) + pn(pr, 1, 0) + pn(pr, -1, 0) - div * dx * dx) * 0.25
        u = (u - (pn(pr, 0, 1) - pn(pr, 0, -1)) / (2.0 * dx)) * free
        v = (v - (pn(pr, 1, 0) - pn(pr, -1, 0)) / (2.0 * dx)) * free
        self.u, self.v, self.pressure = u.astype(np.float32), v.astype(np.float32), pr
        self.t += dt

    def run(self, seconds: float):
        for _ in range(int(round(seconds / self.p.dt))):
            self.step()

    # ── sampling ───────────────────────────────────────────────────────────────
    def cell(self, x, z):
        p = self.p
        return (np.asarray(x) - p.origin[0]) / p.dx - 0.5, (np.asarray(z) - p.origin[1]) / p.dx - 0.5

    def sample_ref(self, x, z):
        """Velocity (x, z components) at the reference height."""
        fx, fz = self.cell(x, z)
        return _bilinear(self.u, fx, fz), _bilinear(self.v, fx, fz)

    def sample(self, x, z, y=None, t=None):
        """wind(x, z, y, t): the velocity at a world point. y is the GL height; None means the
        reference height. t is accepted for callers that keep their own clock; the field is
        the one at self.t."""
        u, v = self.sample_ref(x, z)
        if y is None:
            return u, v
        fx, fz = self.cell(x, z)
        h = np.asarray(y) - _bilinear(self.ground, fx, fz)
        k = log_profile(h, self.p.z_ref_m, self.p.z0_m, self.p.profile_max)
        return u * k, v * k

    def speed(self) -> np.ndarray:
        return np.hypot(self.u, self.v)


CURVE_MAX = 8                    # breakpoints WindSim.compute reads


def curve_at(curve, sp):
    """A slice's wind curve at wind speed(s) sp: (stiffness x, damping x), linear between its
    breakpoints and held past the ends; (1, 1) without one. WindSim.compute CurveAt."""
    if not curve or not curve.get("ms"):
        return 1.0, 1.0
    ms = np.asarray(curve["ms"], float)[:CURVE_MAX]
    k = np.clip(np.asarray(curve["stiffness"], float)[:CURVE_MAX], 0.05, 20.0)
    z = np.clip(np.asarray(curve.get("damping") or [1.0] * len(ms), float)[:CURVE_MAX], 0.05, 20.0)
    return np.maximum(np.interp(sp, ms, k), 1e-3), np.maximum(np.interp(sp, ms, z), 1e-3)


class SwayResponse:
    """How each kind of plant leans where it stands: one damped oscillator per wind cell and
    per kind ("slice"), driven by the wind in that cell,

        theta'' + 2 zeta w theta' + w^2 theta = w^2 amp (|U| / windMs)^2 U / |U|

    theta a lean in radians along x and z (GL frame). It is a skeleton's first bending mode
    (skeleton.modal_reduce); a renderer bends an instance by the value in its cell, so a gust
    is seen arriving, and each kind answers at its own frequency and rings down at its own
    damping. WindSim.compute's Sway kernel is this step.
    """

    def __init__(self, wind: WindField, slices: list[dict], max_rad: float = 0.9, substeps: int = 2):
        self.wind = wind
        self.slices = slices
        n = wind.p.n
        self.theta = np.zeros((len(slices), 2, n, n), np.float32)
        self.rate = np.zeros_like(self.theta)
        self.max_rad = max_rad
        self.sub = substeps

    def step(self):
        u, v = self.wind.u, self.wind.v
        sp = np.hypot(u, v)
        h = self.wind.p.dt / self.sub
        for i, s in enumerate(self.slices):
            ks, zs = curve_at(s.get("windCurve"), sp)
            w = 2.0 * np.pi * s["freqHz"] * np.sqrt(ks)
            z = s["dampingRatio"] * zs
            gain = s["ampRad"] * sp / max(s["windMs"], 0.1) ** 2 / ks     # x U gives amp (|U| / windMs)^2 along U, over the curve's stiffness
            tx = np.clip(gain * u, -self.max_rad, self.max_rad)
            tz = np.clip(gain * v, -self.max_rad, self.max_rad)
            for _ in range(self.sub):
                for a, tgt in ((0, tx), (1, tz)):
                    acc = w * w * (tgt - self.theta[i, a]) - 2.0 * z * w * self.rate[i, a]
                    self.rate[i, a] += h * acc
                    self.theta[i, a] += h * self.rate[i, a]

    def sample(self, i: int, x, z):
        fx, fz = self.wind.cell(x, z)
        return _bilinear(self.theta[i, 0], fx, fz), _bilinear(self.theta[i, 1], fx, fz)
