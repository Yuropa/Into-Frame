"""A plant in the wind as three levels, each stable at any size.

A 6 t tree as one mass-spring network is stiff (light boughs on a heavy stem) and its
visible motion is not the stem's: at 5 m/s a 15 m trunk leans a centimetre while its boughs
swing ten and its leaves never stop. So a plant moves as a superposition:

  trunk    the skeleton's first bending mode (skeleton.modal_reduce): slow, small.
  crown    the boughs: one damped oscillator per wind cell, faster, larger, driven by the
           wind there and by its turbulence. A bough of length L on a plant of height H
           answers at f_trunk sqrt(H / L): frequency goes as D / L^2 and diameter as
           L^(3/2) (Rodriguez, de Langre and Moulia 2008, "A scaling law for the effects of
           architecture and allometry on tree vibration modes").
  flutter  leaves and twigs: stateless, per vertex, as hard as the wind there blows.

Amplitudes are a class prior read off the Beaufort scale and a drag balance (a 3.5 m leafy
bough of 5 kg modal mass at 0.9 Hz moves 5 to 14 cm in 5 m/s): a bough's end swings 3% of
its length at 5 m/s, growing with the square of the wind; leaves 2.5 cm. A clip may scale
either between a half and double (levels_from_clip): it cannot set them, its speed and
strength being unknown.

Small flexible plants (flowers, grass, saplings under 1.5 m) have no crown level: their
skeleton's first mode is already the whole plant bending.

PlantResponse.step is WindSim.compute's Sway kernel; vertex_offset is PhysicsCommon.hlsl's
IF_SwayField. Keep the three in step.
"""
from __future__ import annotations

import numpy as np

from .wind import SwayResponse, WindField, _bilinear, curve_at

TAU = 2.0 * np.pi
TURBULENCE = 0.25            # turbulence intensity among trees and buildings (0.2 to 0.3 near the ground)
BOUGH_SWING = 0.03           # a bough's end, as a share of its length, at REF_WIND
LEAF_SWING_M = 0.025         # a leaf's flutter at REF_WIND
REF_WIND = 5.0
WOODY = ("tree", "bush", "shrub", "palm", "conifer", "hedge")


def crown_profile(points: np.ndarray) -> dict:
    """Where the crown starts and how wide it is, from a model's surface points (model frame,
    +Y up): the radius about the stem axis per height slab. Fractions of the height."""
    P = np.asarray(points, np.float64)
    if len(P) < 30:
        return {}
    y0, y1 = P[:, 1].min(), P[:, 1].max()
    H = max(y1 - y0, 1e-6)
    f = (P[:, 1] - y0) / H
    low = P[f < 0.12]
    axis = np.median(low[:, [0, 2]], axis=0) if len(low) >= 5 else np.median(P[:, [0, 2]], axis=0)
    r = np.hypot(P[:, 0] - axis[0], P[:, 2] - axis[1])
    slabs = 12
    rad = np.zeros(slabs)
    for i in range(slabs):
        m = (f >= i / slabs) & (f < (i + 1) / slabs + 1e-9)
        rad[i] = np.percentile(r[m], 90) if m.sum() >= 3 else 0.0
    rmax = float(rad.max())
    if rmax <= 1e-6:
        return {}
    wide = np.nonzero(rad > 0.3 * rmax)[0]
    base = float(wide[0] / slabs) if len(wide) else 0.4
    return {"crownBase": round(float(np.clip(base, 0.0, 0.8)), 3), "crownRadiusFrac": round(rmax / H, 4),
            "stemRadiusFrac": round(float(rad[0] / H), 4), "source": "mesh"}


def levels_from_clip(bands: list[dict], flutter_ratio=None, crown_base: float = 0.35) -> dict:
    """What a clip can say about the crown without its clock or its wind: how much of the
    motion is the boughs' own (the share of the per-band displacement a rigid tilt about
    the base does not explain) and how hard the leaves flutter against the sway. Both become
    multipliers of the class prior, bounded to 0.5 .. 2."""
    out = {}
    hb = [(float(b.get("height_frac", 0.0)), float(b.get("disp_px_rms") or b.get("px_rms") or 0.0)) for b in (bands or [])
          if (b.get("points") or 0) > 0]
    hb = [(h, d) for h, d in hb if h > 0]
    if len(hb) >= 3 and max(d for _, d in hb) > 0.5:
        h = np.array([x for x, _ in hb])
        d = np.array([x for _, x in hb])
        a = float((h * d).sum() / (h * h).sum())              # the rigid tilt, least squares through the base
        own = float(np.sqrt(((d - a * h) ** 2).mean()) / max(np.sqrt((d ** 2).mean()), 1e-9))
        out["crown_own_share"] = round(own, 3)
        out["crown_scale"] = round(float(np.clip(0.6 + 1.4 * own, 0.5, 2.0)), 3)
    if isinstance(flutter_ratio, (int, float)) and flutter_ratio == flutter_ratio and flutter_ratio > 0:
        out["flutter_ratio"] = round(float(flutter_ratio), 3)
        out["flutter_scale"] = round(float(np.clip(flutter_ratio, 0.5, 2.0)), 3)
    return out


def levels(height_m: float, cls: str, trunk_freq_hz: float, profile: dict | None = None, clip: dict | None = None,
           crown_ratio: float | None = None) -> dict:
    """The crown and flutter levels of a plant (see the module's docstring). Amplitudes are
    at REF_WIND and scale with the wind as the response does."""
    H = max(float(height_m), 0.02)
    cls = (cls or "").lower()
    profile = profile or {}
    clip = clip or {}
    woody = any(w in cls for w in WOODY) or (not cls and H >= 3.0)
    c0 = float(profile.get("crownBase", 0.35 if woody else 0.5))
    R = float(profile.get("crownRadiusFrac", 0.3 if woody else 0.25)) * H
    ev = {"crown_geometry": profile.get("source", "class-prior"), "crown_frequency": "physics-scaling",
          "crown_amplitude": "class-prior", "flutter": "class-prior"}
    ft = max(float(trunk_freq_hz), 0.02)
    if woody and H >= 1.5:
        L = float(np.clip(max(R, 0.3 * (1.0 - c0) * H), 0.3, 0.45 * H))
        fc = float(np.clip(ft * np.sqrt(H / L), 1.2 * ft, 4.0))
        if crown_ratio and 1.05 <= float(crown_ratio) <= 4.0:
            # read from a clip: the crown's period over the trunk's in the same clip (its speed divides out)
            fc = float(np.clip(ft * float(crown_ratio), 1.05 * ft, 4.0))
            ev["crown_frequency"] = "video-ratio (crown over trunk in one clip)"
        amp = BOUGH_SWING
        leaf = LEAF_SWING_M * min(1.0, L / 2.0)
        fh = float(np.clip(ft * np.sqrt(H / 0.25), 2.5, 6.0))
        zeta = 0.15
    else:
        L, fc, amp, zeta = 0.0, 0.0, 0.0, 0.15
        leaf = 0.02 * H
        fh = float(np.clip(3.0 * ft, 2.0, 8.0))
    if amp > 0 and clip.get("crown_scale"):
        amp *= float(clip["crown_scale"])
        ev["crown_amplitude"] = "video-shape (0.5-2x the class prior)"
    if clip.get("flutter_scale"):
        leaf *= float(clip["flutter_scale"])
        ev["flutter"] = "video-shape (0.5-2x the class prior)"
    return {"crownBase": round(c0, 3), "crownRadiusM": round(max(R, 0.02), 4), "crownLenM": round(L, 4),
            "crownFreqHz": round(fc, 4), "crownDampingRatio": zeta, "crownAmpRad": round(amp, 5), "crownWindMs": REF_WIND,
            "flutterHz": round(fh, 3), "flutterAmpM": round(leaf, 5), "turbulence": TURBULENCE,
            "levelsEvidence": ev, **({"clip": clip} if clip else {})}


def turbulence(x, z, t, dirx, dirz, speed, fc):
    """Frozen turbulence carried by the base wind (Taylor): two bands either side of the
    crown's own frequency, along and across the wind. -1 .. 1 each."""
    U = max(float(speed), 0.5)
    s = x * dirx + z * dirz
    c = -x * dirz + z * dirx
    tau = t - s / U
    n1 = 0.6 * np.sin(TAU * 0.6 * fc * tau + 1.7 * np.sin(0.11 * c)) + 0.4 * np.sin(TAU * 1.7 * fc * tau + 2.3 * np.sin(0.07 * c + 1.0))
    n2 = 0.6 * np.sin(TAU * 0.68 * fc * tau + 1.3 + 1.9 * np.sin(0.13 * c)) + 0.4 * np.sin(TAU * 1.9 * fc * tau + 4.1 + 2.1 * np.sin(0.09 * c))
    return n1, n2


class PlantResponse(SwayResponse):
    """SwayResponse with a crown oscillator beside each kind's trunk mode: `crown[i]` is the
    boughs' lean (rad, GL x and z) per wind cell of slice i. In the GPU's array texture the
    crown of slice i is layer slices + i."""

    def __init__(self, wind: WindField, slices: list[dict], max_rad: float = 0.9, substeps: int = 2):
        super().__init__(wind, slices, max_rad, substeps)
        self.crown = np.zeros_like(self.theta)
        self.crate = np.zeros_like(self.theta)

    def upwind_cells(self, s: dict) -> float:
        """How far upwind of its cell a crowned plant reads the wind: the air arriving at the
        crown, not the air its own leaves have already slowed (the wind grid's porous drag
        stands for that; reading inside it counts the shelter twice against amplitudes that
        are given for the open wind). A crown's radius and a cell; none for plants without one."""
        if (s.get("crownAmpRad") or 0.0) <= 0 or (s.get("crownLenM") or 0.0) <= 0:
            return 0.0
        return float(np.clip(float(s.get("crownRadiusM", 0.0)) / self.wind.p.dx + 1.0, 1.0, 4.0))

    def step(self):
        w = self.wind
        n = w.p.n
        h = w.p.dt / self.sub
        d = w.dir
        ix = np.arange(n, dtype=np.float32)[None, :].repeat(n, 0)
        iz = np.arange(n, dtype=np.float32)[:, None].repeat(n, 1)
        for i, s in enumerate(self.slices):
            up = self.upwind_cells(s)
            if up > 0:
                u, v = _bilinear(w.u, ix - d[0] * up, iz - d[1] * up), _bilinear(w.v, ix - d[0] * up, iz - d[1] * up)
            else:
                u, v = w.u, w.v
            sp = np.hypot(u, v)
            # the trunk mode (wind.py SwayResponse.step), stiffened or softened by the wind curve
            ks, zs = curve_at(s.get("windCurve"), sp)
            om = TAU * s["freqHz"] * np.sqrt(ks)
            z = s["dampingRatio"] * zs
            gain = s["ampRad"] * sp / max(s["windMs"], 0.1) ** 2 / ks
            tx = np.clip(gain * u, -self.max_rad, self.max_rad)
            tz = np.clip(gain * v, -self.max_rad, self.max_rad)
            for _ in range(self.sub):
                for a, tgt in ((0, tx), (1, tz)):
                    acc = om * om * (tgt - self.theta[i, a]) - 2.0 * z * om * self.rate[i, a]
                    self.rate[i, a] += h * acc
                    self.theta[i, a] += h * self.rate[i, a]
            # the crown
            fc = float(s.get("crownFreqHz") or 0.0)
            amp = float(s.get("crownAmpRad") or 0.0)
            if fc <= 0 or amp <= 0 or up <= 0:
                continue
            om = TAU * fc * np.sqrt(ks)                                # the crown takes the same curve (one row per layer in the shader)
            z = float(s.get("crownDampingRatio", 0.15)) * zs
            ti = float(s.get("turbulence", TURBULENCE))
            gain = amp / max(float(s.get("crownWindMs", REF_WIND)), 0.1) ** 2 / ks
            for k in range(self.sub):
                n1, n2 = turbulence(w.X, w.Z, w.t + k * h, d[0], d[1], w.p.speed_ms, fc)
                gx = gain * sp * (u * (1.0 + ti * n1) - v * 0.6 * ti * n2)
                gz = gain * sp * (v * (1.0 + ti * n1) + u * 0.6 * ti * n2)
                for a, tgt in ((0, gx), (1, gz)):
                    tgt = np.clip(tgt, -self.max_rad, self.max_rad)
                    acc = om * om * (tgt - self.crown[i, a]) - 2.0 * z * om * self.crate[i, a]
                    self.crate[i, a] += h * acc
                    self.crown[i, a] += h * self.crate[i, a]

    def sample_crown(self, i: int, x, z):
        fx, fz = self.wind.cell(x, z)
        return _bilinear(self.crown[i, 0], fx, fz), _bilinear(self.crown[i, 1], fx, fz)


def _hash(a, b, k1=12.9898, k2=78.233, m=43758.5453):
    return np.modf(np.sin(a * k1 + b * k2) * m)[0] % 1.0


def _smoothstep(a, b, x):
    t = np.clip((x - a) / max(b - a, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def vertex_offset(resp: PlantResponse, i: int, origin, pts, t: float, gain: float = 1.0) -> dict:
    """Where the vertices of one instance go (PhysicsCommon.hlsl IF_SwayField). origin: the
    instance's base (x, y, z); pts: (n, 3) world points of it at rest. Returns the offsets
    (n, 3) and the three levels' parts, in metres."""
    s = resp.slices[i]
    P = np.asarray(pts, np.float64)
    ox, oy, oz = (float(v) for v in origin)
    tall = max(float(s.get("heightM", 1.0)), 0.05)
    h = np.maximum(P[:, 1] - oy, 0.0)
    f = np.clip(h / tall, 0.0, 1.5)
    lx, lz = resp.sample(i, ox, oz)
    own = 0.8 + 0.4 * _hash(ox, oz)
    trunk = np.stack([lx * own * f * f * tall * gain, lz * own * f * f * tall * gain], 1)
    w = resp.wind
    ux, uz = w.sample_ref(ox, oz)
    sp = float(np.hypot(ux, uz))
    wd = np.array([ux, uz]) / sp if sp > 1e-4 else np.array(w.dir, np.float64)
    crown = np.zeros_like(trunk)
    drop = np.zeros(len(P))
    c0 = float(s.get("crownBase", 0.5))
    R = max(float(s.get("crownRadiusM", 0.25 * tall)), 0.02)
    rx, rz = P[:, 0] - ox, P[:, 2] - oz
    r = np.hypot(rx, rz)
    rr = np.clip(r / R, 0.0, 1.0)
    L = float(s.get("crownLenM") or 0.0)
    if L > 0 and float(s.get("crownAmpRad") or 0.0) > 0:
        g = _smoothstep(c0, c0 + 0.3 * (1.0 - c0), f)
        dx = w.p.dx
        qx = ox + (rx / np.maximum(r, 1e-4) * rr * 1.5 + wd[0] * (f - c0)) * dx
        qz = oz + (rz / np.maximum(r, 1e-4) * rr * 1.5 + wd[1] * (f - c0)) * dx
        cx, cz = resp.sample_crown(i, qx, qz)
        own2 = 0.75 + 0.5 * _hash(oz, ox)
        wb = g * (0.3 + 0.7 * rr)
        crown = np.stack([cx * own2 * wb * L * gain, cz * own2 * wb * L * gain], 1)
        drop = 0.35 * np.hypot(crown[:, 0], crown[:, 1]) * rr
        wl = g * (0.25 + 0.75 * rr)
    else:
        wl = f * f
    k = float(s.get("flutterAmpM") or 0.0) / REF_WIND ** 1.5
    a = k * min(sp ** 1.5, 35.0) * wl * gain
    fh = float(s.get("flutterHz") or 3.0)
    lp = _hash(rx + (P[:, 1] - oy), rz + (P[:, 1] - oy), 41.3, 289.1, 9871.0) * TAU
    fl1 = np.sin(TAU * fh * t + lp) * (0.6 + 0.4 * np.sin(TAU * fh * 0.23 * t + 1.7 * lp))
    fl2 = np.sin(TAU * fh * 1.31 * t + 2.1 * lp)
    flut = np.stack([-wd[1] * a * fl1 + wd[0] * 0.4 * a * fl2, wd[0] * a * fl1 + wd[1] * 0.4 * a * fl2], 1)
    off = trunk + crown + flut
    y = -0.5 * (trunk ** 2).sum(1) / np.maximum(h, 0.1) - drop + 0.5 * a * fl2
    return {"offset": np.stack([off[:, 0], y, off[:, 1]], 1), "trunk": trunk, "crown": crown, "flutter": flut}
