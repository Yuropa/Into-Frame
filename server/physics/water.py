"""A height-field water surface: shallow water by virtual pipes, with floating bodies.

Each cell is a column of water of depth h on a bed at elevation b, joined to its four
neighbours by pipes. Each substep, in this order (WaterSim.compute runs the same kernels):

    1. Flux    every pipe's outflow accelerates by the head difference across it
               (g x cross-section x (H - H_neighbour) / dx, cross-section dx x the pair's
               mean depth, so a wave runs at sqrt(g h)), plus the wind's stress; outflows are
               kept >= 0 and scaled so a cell never gives more water than it holds
    2. Depth   h += dt (inflow - outflow) / dx^2
    3. Edge    open edges relax to the rest depth (waves leave); a sea's open edge is driven
               with the incoming swell; the perturbation drifts with the river's current

The head H = b + h + load: a floating body presses on the cells under it with its weight
(a head of mass / (rho x footprint)), so water flows out from under it, the surface there
sinks to the hull's draft, and a body that moves leaves a wake. The water pushes back with
rho g x (the submerged depth of each cell's bit of hull), which heaves, pitches and rolls it.

Closed edges, no sponge, no current: the volume is conserved to rounding (tests).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np

from .wind import _bilinear

RHO_W = 1000.0
RHO_AIR = 1.225
G = 9.81


@dataclass
class WaterParams:
    n: int = 256
    size_m: float = 200.0
    origin: tuple = (-100.0, -100.0)
    dt: float = 1.0 / 60.0           # the frame step; substeps are derived from the depth
    level_m: float = 0.0             # the rest surface (GL y)
    depth_cap_m: float = 8.0         # depth used for a pipe's cross-section (bounds the wave speed)
    damp_per_s: float = 0.05         # flux decay (viscosity, breaking)
    bed_drag: float = 0.0            # quadratic friction on the bed (sand about 0.01, felt in shallow water)
    soak_m_s: float = 0.0            # water left on the shore soaks in (WaterSim.compute: 0.01 with a shore)
    sponge_cells: int = 10           # open edges: this many cells relax to rest
    sponge_tau_s: float = 1.5
    open_edges: tuple = (True, True, True, True)   # -x, +x, -z, +z
    wind_drag: float = 0.0013        # air-water drag coefficient
    wind_gain: float = 30.0          # the grid cannot carry capillary ripples: the stress is raised so gusts show
    kind: str = "river"              # river | sea | lake
    swell_amp_m: float = 0.0         # sea: the incoming swell at the open edge
    swell_period_s: float = 10.0
    swell_dir: tuple = (0.0, 1.0)    # the way its fronts travel (x, z)
    waves: tuple = ()                # further trains at that edge (physics/waves.py): amplitude, period, degrees off swell_dir, phase
    swell_tau_s: float = 0.25        # how hard the open edge is held to the swell
    cfl: float = 0.35

    @property
    def dx(self) -> float:
        return self.size_m / self.n

    def substeps(self, dt=None) -> int:
        c = np.sqrt(G * self.depth_cap_m)
        return max(1, int(np.ceil((dt or self.dt) * c / (self.cfl * self.dx))))

    def to_json(self) -> dict:
        d = asdict(self)
        for k in ("origin", "open_edges", "swell_dir"):
            d[k] = [float(v) if not isinstance(v, bool) else bool(v) for v in getattr(self, k)]
        d["dx"] = self.dx
        d["substeps"] = self.substeps()
        return d


@dataclass
class FloatingBody:
    x: float
    z: float
    yaw: float = 0.0                # heading, radians: forward = (sin yaw, cos yaw) in (x, z)
    length_m: float = 10.0
    beam_m: float = 3.0
    mass_kg: float = 5000.0
    height_m: float = 2.0           # hull depth, keel to deck
    y: float | None = None          # keel elevation (GL y); None: at rest draft
    vy: float = 0.0
    pitch: float = 0.0              # radians, bow up
    roll: float = 0.0               # radians, starboard down
    wp: float = 0.0
    wr: float = 0.0
    damping_ratio: float = 0.35
    name: str = ""

    @property
    def area(self) -> float:
        return self.length_m * self.beam_m

    @property
    def draft(self) -> float:
        return self.mass_kg / (RHO_W * self.area)


class WaterField:
    def __init__(self, params: WaterParams | None = None, bed=None, current=None, wet=None, sponge=None):
        self.p = p = params or WaterParams()
        n = p.n
        self.bed = (np.full((n, n), p.level_m - 2.0, np.float32) if bed is None
                    else np.asarray(bed, np.float32).reshape(n, n))
        self.h = np.maximum(p.level_m - self.bed, 0.0).astype(np.float64)
        if wet is not None:
            self.h = np.where(np.asarray(wet).reshape(n, n) > 0, self.h, 0.0)
        self.h_rest = self.h.copy()
        self.f = np.zeros((4, n, n), np.float64)       # outflow to -x, +x, -z, +z (m3/s)
        self.cur = (np.zeros((2, n, n), np.float32) if current is None
                    else np.asarray(current, np.float32).reshape(2, n, n))
        self.load = np.zeros((n, n), np.float64)
        self.bodies: list[FloatingBody] = []
        self.t = 0.0
        self.grow = 1.0                        # what a substep multiplies the sea's height by (the wind's change)
        c = (np.arange(n) + 0.5) * p.dx
        self.X = (p.origin[0] + c)[None, :].repeat(n, 0)
        self.Z = (p.origin[1] + c)[:, None].repeat(n, 1)
        k = np.arange(n)
        big = 1e9
        e = np.minimum.reduce([
            np.where(p.open_edges[0], k[None, :], big) + 0 * k[:, None],
            np.where(p.open_edges[1], (n - 1 - k)[None, :], big) + 0 * k[:, None],
            np.where(p.open_edges[2], k[:, None], big) + 0 * k[None, :],
            np.where(p.open_edges[3], (n - 1 - k)[:, None], big) + 0 * k[None, :]])
        band = np.clip(1.0 - e / max(p.sponge_cells, 1), 0.0, 1.0) if p.sponge_cells > 0 else np.zeros((n, n))
        self.sponge = band * (self.h_rest > 0)
        if sponge is not None:                 # a map made for the scene (server/physics/bundle.py)
            self.sponge = np.asarray(sponge, np.float64).reshape(n, n) * (self.h_rest > 0)
        edge = self.h_rest[(self.sponge > 0.05) & (self.h_rest > 0.2)]
        self.edge_speed = float(np.sqrt(G * min(max(float(edge.mean()) if edge.size else 1.0, 0.3), p.depth_cap_m)))
        self.has_current = bool(np.abs(self.cur).max() > 1e-4)

    # ── the surface ───────────────────────────────────────────────────────────
    def eta(self) -> np.ndarray:
        """Surface elevation above the rest level; 0 where dry."""
        return np.where(self.h > 1e-4, self.bed + self.h - self.p.level_m, 0.0)

    def volume(self) -> float:
        return float(self.h.sum() * self.p.dx ** 2)

    def velocity(self):
        fl, fr, ft, fb = self.f
        dx = self.p.dx
        hh = np.maximum(self.h, 0.05)
        u = (fr - fl + np.roll(fr, 1, 1) * (np.arange(self.p.n) > 0)[None, :] - np.roll(fl, -1, 1) * (np.arange(self.p.n) < self.p.n - 1)[None, :]) / (2 * dx * hh)
        v = (fb - ft + np.roll(fb, 1, 0) * (np.arange(self.p.n) > 0)[:, None] - np.roll(ft, -1, 0) * (np.arange(self.p.n) < self.p.n - 1)[:, None]) / (2 * dx * hh)
        return u, v

    def cell(self, x, z):
        p = self.p
        return (np.asarray(x) - p.origin[0]) / p.dx - 0.5, (np.asarray(z) - p.origin[1]) / p.dx - 0.5

    def sample_eta(self, x, z):
        fx, fz = self.cell(x, z)
        return _bilinear(self.eta(), fx, fz)

    def disturb(self, x, z, radius_m, height_m):
        """Raise (or lower) the surface in a smooth bump; the volume added is returned."""
        r2 = (self.X - x) ** 2 + (self.Z - z) ** 2
        bump = height_m * np.exp(-r2 / (2 * radius_m ** 2)) * (self.h_rest > 0)
        self.h = np.maximum(self.h + bump, 0.0)
        return float(bump.sum() * self.p.dx ** 2)

    # ── floating bodies ───────────────────────────────────────────────────────
    def add_body(self, b: FloatingBody) -> FloatingBody:
        if b.y is None:
            b.y = self.p.level_m - b.draft
        self.bodies.append(b)
        return b

    def _footprint(self, b: FloatingBody):
        """Cell weights (0..1) under the hull, and each cell's offset along and across it."""
        fx, fz = np.sin(b.yaw), np.cos(b.yaw)
        dxw, dzw = self.X - b.x, self.Z - b.z
        along = dxw * fx + dzw * fz
        across = dxw * fz - dzw * fx
        dx = self.p.dx
        w = (np.clip((0.5 * b.length_m - np.abs(along)) / dx + 0.5, 0.0, 1.0)
             * np.clip((0.5 * b.beam_m - np.abs(across)) / dx + 0.5, 0.0, 1.0))
        w = w * (self.h_rest > 0)            # a hull overhanging the bank floats on its wet cells only
        return w, along, across

    def _bodies_step(self, dt):
        """Buoyancy on each body from the columns under it, then the load it lays on them."""
        p = self.p
        self.load[:] = 0.0
        if not self.bodies:
            return
        cell = p.dx ** 2
        surf = self.bed + self.h
        for b in self.bodies:
            w, along, across = self._footprint(b)
            wsum = max(float(w.sum()), 1e-6)
            if wsum * cell < 0.5 * b.area:
                continue                      # mostly over dry ground: aground, left where it is
            head = b.mass_kg / (RHO_W * wsum * cell)          # the body's weight as a head of water
            keel = b.y + b.pitch * along + b.roll * across
            sub = np.clip(surf + head * (w > 0) - keel, 0.0, b.height_m) * w    # submerged depth per cell
            F = RHO_W * G * cell * sub
            Fy = float(F.sum())
            k_h = RHO_W * G * wsum * cell
            c_h = 2.0 * b.damping_ratio * np.sqrt(k_h * b.mass_kg)
            b.vy += dt * ((Fy - c_h * b.vy) / b.mass_kg - G)
            b.y += dt * b.vy
            Ip = b.mass_kg * (b.length_m ** 2 + b.height_m ** 2) / 12.0
            Ir = b.mass_kg * (b.beam_m ** 2 + b.height_m ** 2) / 12.0
            kp = RHO_W * G * b.beam_m * b.length_m ** 3 / 12.0
            kr = RHO_W * G * b.length_m * b.beam_m ** 3 / 12.0
            # keel = y + pitch * along: more water under the bow (along > 0) lifts it, pitch rises
            Tp = float((F * along).sum())
            Tr = float((F * across).sum())
            b.wp += dt * (Tp - 2.0 * b.damping_ratio * np.sqrt(kp * Ip) * b.wp) / Ip
            b.wr += dt * (Tr - 2.0 * b.damping_ratio * np.sqrt(kr * Ir) * b.wr) / Ir
            b.pitch = float(np.clip(b.pitch + dt * b.wp, -0.5, 0.5))
            b.roll = float(np.clip(b.roll + dt * b.wr, -0.5, 0.5))
            self.load += head * w

    # ── one substep ───────────────────────────────────────────────────────────
    def _substep(self, dt, wind=None):
        p = self.p
        n, dx = p.n, p.dx
        h = self.h
        self._bodies_step(dt)
        H = self.bed + h + self.load
        hc = np.minimum(h, p.depth_cap_m)
        # What crosses a face is one flow, and each side keeps the part that leaves it: kept as two
        # flows that both stop at zero, a wave slows twice as fast as it gathers, and dies.
        fl, fr, ft, fb = self.f
        qx = fr[:, :-1] - fl[:, 1:]; qz = fb[:-1, :] - ft[1:, :]
        fr = np.pad(qx, ((0, 0), (0, 1))); fl = -np.pad(qx, ((0, 0), (1, 0)))
        fb = np.pad(qz, ((0, 1), (0, 0))); ft = -np.pad(qz, ((1, 0), (0, 0)))
        # 1. Flux. Pipe to +x joins (iz, ix) and (iz, ix + 1); the edge has no pipe.
        def pipe(Hn, hn, f):
            area = dx * 0.5 * (hc + hn)
            return f + dt * G * area * (H - Hn) / dx
        Hx1 = np.concatenate([H[:, 1:], H[:, -1:]], 1); hx1 = np.concatenate([hc[:, 1:], hc[:, -1:]], 1)
        Hx0 = np.concatenate([H[:, :1], H[:, :-1]], 1); hx0 = np.concatenate([hc[:, :1], hc[:, :-1]], 1)
        Hz1 = np.concatenate([H[1:, :], H[-1:, :]], 0); hz1 = np.concatenate([hc[1:, :], hc[-1:, :]], 0)
        Hz0 = np.concatenate([H[:1, :], H[:-1, :]], 0); hz0 = np.concatenate([hc[:1, :], hc[:-1, :]], 0)
        fr = pipe(Hx1, hx1, fr); fl = pipe(Hx0, hx0, fl); fb = pipe(Hz1, hz1, fb); ft = pipe(Hz0, hz0, ft)
        if wind is not None:
            wu, wv = wind
            s = p.wind_gain * p.wind_drag * RHO_AIR / RHO_W * np.hypot(wu, wv) * dx * dt * (h > 0.05)
            fr += s * wu; fl -= s * wu; fb += s * wv; ft -= s * wv
        damp = np.exp(-p.damp_per_s * dt)
        if p.bed_drag > 0:                     # a film of water drags on the bed, deep water hardly
            hf = np.maximum(h, 0.02)
            damp = damp / (1.0 + dt * p.bed_drag * np.hypot(fr - fl, fb - ft) / (dx * hf * hf))
        fr = np.maximum(fr, 0.0) * damp; fl = np.maximum(fl, 0.0) * damp
        fb = np.maximum(fb, 0.0) * damp; ft = np.maximum(ft, 0.0) * damp
        if self.grow != 1.0:
            fl *= self.grow; fr *= self.grow; ft *= self.grow; fb *= self.grow
        fr[:, -1] = 0.0; fl[:, 0] = 0.0; fb[-1, :] = 0.0; ft[0, :] = 0.0
        out = fl + fr + ft + fb
        k = np.minimum(1.0, h * dx * dx / np.maximum(out * dt, 1e-12))
        fl *= k; fr *= k; ft *= k; fb *= k
        # 2. Depth
        inflow = np.zeros_like(h)
        inflow[:, 1:] += fr[:, :-1]; inflow[:, :-1] += fl[:, 1:]
        inflow[1:, :] += fb[:-1, :]; inflow[:-1, :] += ft[1:, :]
        h = np.maximum(h + dt * (inflow - (fl + fr + ft + fb)) / (dx * dx), 0.0)
        if self.grow != 1.0:
            h = np.where(self.h_rest > 0, np.maximum(self.h_rest + (h - self.h_rest) * self.grow, 0.0), h)
        if p.soak_m_s > 0:
            h = np.where(self.h_rest > 0, h, np.maximum(h - p.soak_m_s * dt, 0.0))
        # 3. Edge
        if self.sponge.any():
            target = self.h_rest
            waves = [(p.swell_amp_m, p.swell_period_s, 0.0, 0.0), *p.waves] if p.kind == "sea" else []
            if waves and (p.swell_amp_m > 0.0 or p.waves):
                d = np.asarray(p.swell_dir, np.float64); d = d / max(np.linalg.norm(d), 1e-9)
                # one wavelength for the whole edge: by each cell's own depth, neighbours fall out of
                # step and the waves cancel where they are made
                c = self.edge_speed
                target = self.h_rest
                for amp, period, off, phase in waves:
                    a = np.radians(off); e = (d[0] * np.cos(a) - d[1] * np.sin(a), d[0] * np.sin(a) + d[1] * np.cos(a))
                    k = 2 * np.pi / (c * period)
                    target = target + amp * np.sin(2 * np.pi * self.t / period - k * (self.X * e[0] + self.Z * e[1]) + phase) * (self.h_rest > 0.2)
            tau = p.swell_tau_s if waves else p.sponge_tau_s
            a = (1.0 - np.exp(-dt / tau)) * self.sponge
            if waves:
                target = self.h_rest + np.clip(target - self.h_rest, -0.6 * self.h_rest, 0.8 * self.h_rest)
            h = h + (np.maximum(target, 0.0) - h) * a
        if self.has_current:
            ix = np.arange(n, dtype=np.float64)[None, :].repeat(n, 0)
            iz = np.arange(n, dtype=np.float64)[:, None].repeat(n, 1)
            bx = ix - self.cur[0] * dt / dx; bz = iz - self.cur[1] * dt / dx
            pert = _bilinear(h - self.h_rest, bx, bz)
            h = np.where(self.h_rest > 0, np.maximum(self.h_rest + pert, 0.0), h)
        self.h = h
        self.f = np.stack([fl, fr, ft, fb])
        self.t += dt

    def step(self, dt=None, wind=None):
        """Advance one frame step. wind: (u, v) arrays on this grid (m/s at 10 m), or None."""
        dt = dt or self.p.dt
        n = self.p.substeps(dt)
        for _ in range(n):
            self._substep(dt / n, wind)

    def wind_on_grid(self, windfield):
        """A WindField's reference velocity sampled at this grid's cell centres."""
        return windfield.sample_ref(self.X, self.Z)
