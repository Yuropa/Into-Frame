"""Skeletons for anything that bends, hangs or streams, not only plants.

One archetype per way a thing is held:

    cantilever   clamped at its base, free above: a plant, a flagpole, a mast, a lamp post
    hanging      pinned at its top, free below: a hanging lamp, a shop sign, a basket, a bell
    sheet        cloth held along one edge (a flag) or two (an awning, a banner): strips of bones
    rope         a line between two pins (a mooring line, bunting, a chain) or from one (a tassel)
    moored       a floating body on a tether: the body is `floating`; the tether is the skeleton

Each returns one spec with two views of the same thing:

    "bones" / "joints"   for an engine with joints (Unity: a bone per segment, a ConfigurableJoint
                         per joint with an angular spring `k` N m/rad, damper `d` N m s/rad and a
                         swing limit; `gravity` says whether the bones weigh anything in the engine)
    "sim"                the mass-spring form server/physics/skeleton.py steps (the reference the
                         numbers are checked and fitted against)

and the numbers the whole thing was sized to: "freq_hz" (first mode), "damping_ratio",
"max_deflection_deg" (what the joints' limits add up to), each with where it came from.
Stiffness follows from the frequency and the mass, never the other way round: frequency is
what a clip, an agent or a scaling law can speak to.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

G = 9.81
ARCHETYPES = ("cantilever", "hanging", "sheet", "rope", "moored")
# class word -> archetype (the agent may overrule)
BY_CLASS = {
    "tree": "cantilever", "bush": "cantilever", "shrub": "cantilever", "flower": "cantilever", "plant": "cantilever", "reed": "cantilever",
    "grass": "cantilever", "grass_tuft": "cantilever", "flagpole": "cantilever", "mast": "cantilever", "antenna": "cantilever",
    "streetlight": "cantilever", "lamp": "cantilever", "sign_post": "cantilever", "umbrella": "cantilever",
    "hanging_lamp": "hanging", "lantern": "hanging", "sign": "hanging", "hanging_sign": "hanging", "basket": "hanging", "bell": "hanging",
    "swing": "hanging", "chandelier": "hanging", "wind_chime": "hanging",
    "flag": "sheet", "banner": "sheet", "awning": "sheet", "sail": "sheet", "curtain": "sheet", "laundry": "sheet", "tarp": "sheet", "canopy": "sheet",
    "rope": "rope", "chain": "rope", "cable": "rope", "wire": "rope", "bunting": "rope", "mooring_line": "rope", "power_line": "rope",
    "boat": "moored", "ship": "moored", "buoy": "moored", "pontoon": "moored",
}


def _v(value, source: str, conf: float, unit: str = "", note: str = "") -> dict:
    d = {"v": value, "src": source, "conf": round(float(conf), 2)}
    if unit:
        d["unit"] = unit
    if note:
        d["note"] = note
    return d


def _bone(name, parent, head, tail, mass):
    return {"name": name, "parent": parent, "head": [round(float(x), 4) for x in head], "tail": [round(float(x), 4) for x in tail], "mass_kg": float(f"{mass:.4g}")}


def cantilever(key: str, height_m: float, mass_kg: float, freq_hz: float, damping_ratio: float = 0.08, segments: int = 3,
               max_deflection_deg: float = 25.0, frontal_area_m2: Optional[float] = None, cd: float = 0.6, src: str = "scaling",
               taper_power: float = 2.0) -> dict:
    """Clamped at the base. Joint stiffness tapers toward the tip as (1 - s)^taper_power (2 unless
    a clip showed where it bends: `taper_for_exponent`); the base value
    is set so the chain's first mode is `freq_hz`: for a uniform chain of n links the first mode
    of n equal torsion springs carrying n lumped masses is w^2 = lambda_1 k / (m_link L^2) with
    lambda_1 from the chain's own eigenproblem, solved here rather than assumed."""
    n = max(int(segments), 1)
    L = height_m / n
    wts = np.array([n - i for i in range(n)], np.float64); wts /= wts.sum()
    masses = mass_kg * wts
    taper = np.array([((n - i) / n) ** float(taper_power) for i in range(n)])
    w = 2 * math.pi * max(freq_hz, 1e-3)
    lam = _chain_lambda(masses, taper, L)
    k0 = w * w / lam
    ks = k0 * taper
    ds = 2.0 * damping_ratio * ks / w
    bones, joints = [], []
    for i in range(n):
        bones.append(_bone(f"seg{i}", f"seg{i - 1}" if i else None, [0, L * i, 0], [0, L * (i + 1), 0], masses[i]))
        joints.append({"bone": f"seg{i}", "type": "spring", "k": float(f"{ks[i]:.5g}"), "d": float(f"{ds[i]:.5g}"),
                       "limit_deg": round(max_deflection_deg / n * (1.0 + i / max(n - 1, 1)) / 1.5, 2)})
    area = frontal_area_m2 if frontal_area_m2 is not None else 0.3 * height_m ** 2
    crown = np.array([(i + 1) / n for i in range(n)]); crown /= crown.sum()
    nodes = [{"p": [0.0, -L, 0.0], "m": 1.0, "fixed": True}, {"p": [0.0, 0.0, 0.0], "m": 1.0, "fixed": True}] + \
            [{"p": [0.0, round(L * (i + 1), 5), 0.0], "m": float(masses[i]), "fixed": False} for i in range(n)]
    sim = {"asset": key, "nodes": nodes, "springs": [{"a": i, "b": i + 1, "k": 1e7, "c": 0.0} for i in range(n + 1)],
           "bend": [{"a": i, "b": i + 1, "c": i + 2, "k": float(ks[i]), "d": float(ds[i])} for i in range(n)],
           "drag": {"cdA": [0.0, 0.0] + [float(cd * area * c) for c in crown]}, "gravity": 0.0}
    spec = {"sim": sim}
    for _ in range(2):                                             # the mass-spring form is the reference: tune to it
        for bd in sim["bend"]:                                     # ring it undamped: a clean period to read
            bd["d"] = 0.0
        m = simulate(spec, seconds=float(np.clip(8.0 / max(freq_hz, 0.05), 2.0, 40.0)), kick=[0.02 * height_m * w, 0.0, 0.0])
        for i in range(n):
            sim["bend"][i]["d"] = float(ds[i])
        if not m.get("ok") or m["freq_hz"] <= 0 or m["peak_share"] < 0.3 or not 0.5 <= freq_hz / m["freq_hz"] <= 2.0:
            break                                                  # not a clean ring: keep the analytic stiffness
        r = (freq_hz / m["freq_hz"]) ** 2
        if abs(r - 1.0) < 0.02:
            break
        ks = ks * r; ds = 2.0 * damping_ratio * ks / w
        for i in range(n):
            sim["bend"][i]["k"], sim["bend"][i]["d"] = float(ks[i]), float(ds[i])
            joints[i]["k"], joints[i]["d"] = float(f"{ks[i]:.5g}"), float(f"{ds[i]:.5g}")
    return {"archetype": "cantilever", "bones": bones, "joints": joints, "pins": [{"bone": "seg0", "at": "head", "to": "world"}], "gravity": False,
            "freq_hz": _v(round(freq_hz, 4), src, 0.5, "Hz"), "damping_ratio": _v(round(damping_ratio, 4), "prior", 0.3),
            "max_deflection_deg": _v(max_deflection_deg, "prior", 0.3, "deg"),
            "drag": {"cdA_m2": [round(float(cd * area * c), 5) for c in crown]}, "sim": sim}


def mode_exponent(masses: np.ndarray, taper: np.ndarray) -> float:
    """p in displacement ~ height^p of the chain's first mode (what a clip's height bands show)."""
    n = len(masses)
    T = np.tril(np.ones((n, n)))
    M = T.T @ np.diag(masses) @ T
    D = np.eye(n) - np.eye(n, k=-1)
    K = D.T @ np.diag(taper) @ D
    vals, vecs = np.linalg.eig(np.linalg.solve(M, K))
    vals = np.real(vals); i = int(np.argmin(np.where(vals > 0, vals, np.inf)))
    q = np.real(vecs[:, i]); x = np.abs(T @ q)
    h = np.arange(1, n + 1) / n
    keep = x > 1e-9
    if keep.sum() < 2:
        return 1.0
    return float(np.polyfit(np.log(h[keep]), np.log(x[keep] / x[keep].max()), 1)[0])


def taper_for_exponent(p: float, segments: int = 3) -> float:
    """The joints' stiffness taper power whose first mode bends as displacement ~ height^p, by a
    search (the chain's own eigenproblem; 2 is the default when nothing is known)."""
    n = max(int(segments), 2)
    wts = np.array([n - i for i in range(n)], np.float64); wts /= wts.sum()
    best = (1e9, 2.0)
    for q in np.linspace(0.0, 6.0, 61):
        taper = np.array([((n - i) / n) ** q for i in range(n)])
        e = abs(mode_exponent(wts, taper) - p)
        if e < best[0]:
            best = (e, float(q))
    return best[1]


def _chain_lambda(masses: np.ndarray, taper: np.ndarray, L: float) -> float:
    """Smallest eigenvalue of K q = lambda M q for a planar chain of torsion springs (unit base
    stiffness x taper) about small angles: w^2 = lambda x k0."""
    n = len(masses)
    # positions x_j = L sum_{i<=j} theta_i (small angles): x = L T theta, T lower-triangular ones
    T = np.tril(np.ones((n, n)))
    M = (L * T).T @ np.diag(masses) @ (L * T)
    # joint i's relative angle is theta_i - theta_{i-1}
    D = np.eye(n) - np.eye(n, k=-1)
    K = D.T @ np.diag(taper) @ D
    vals = np.linalg.eigvals(np.linalg.solve(M, K))
    vals = np.real(vals[np.isreal(vals) | (np.abs(np.imag(vals)) < 1e-9)])
    return float(np.min(vals[vals > 0]))


def hanging(key: str, length_m: float, mass_kg: float, damping_ratio: float = 0.03, links: int = 1, bob_size_m: float = 0.3,
            max_deflection_deg: float = 60.0, cd: float = 1.0) -> dict:
    """Pinned at the top, hanging under its own weight: a pendulum. Its frequency is physics,
    not a guess: f = sqrt(g / L_eff) / 2 pi, L_eff the pivot-to-mass-centre distance."""
    n = max(int(links), 1)
    L = length_m / n
    f = math.sqrt(G / max(length_m * (1.0 if n == 1 else 0.75), 1e-3)) / (2 * math.pi)
    w = 2 * math.pi * f
    masses = np.full(n, mass_kg * 0.1 / max(n - 1, 1)) if n > 1 else np.array([mass_kg])
    if n > 1:
        masses[-1] = mass_kg * 0.9
    bones, joints = [], []
    for i in range(n):
        bones.append(_bone(f"link{i}", f"link{i - 1}" if i else None, [0, -L * i, 0], [0, -L * (i + 1), 0], masses[i]))
        d = 2.0 * damping_ratio * masses[i:].sum() * (L * (n - i)) ** 2 * w
        joints.append({"bone": f"link{i}", "type": "free", "k": 0.0, "d": float(f"{d:.5g}"), "limit_deg": max_deflection_deg})
    nodes = [{"p": [0.0, 0.0, 0.0], "m": 1.0, "fixed": True}] + [{"p": [0.0, -L * (i + 1), 0.0], "m": float(masses[i]), "fixed": False} for i in range(n)]
    area = bob_size_m ** 2
    sim = {"asset": key, "nodes": nodes, "springs": [{"a": i, "b": i + 1, "k": 1e7, "c": 0.0} for i in range(n)], "bend": [],
           "drag": {"cdA": [0.0] + [0.0] * (n - 1) + [float(cd * area)]}, "gravity": G,
           "air_damping_per_s": float(2.0 * damping_ratio * w)}
    return {"archetype": "hanging", "bones": bones, "joints": joints, "pins": [{"bone": "link0", "at": "head", "to": "world"}], "gravity": True,
            "freq_hz": _v(round(f, 4), "physics", 0.9, "Hz", "a pendulum: sqrt(g / L) / 2 pi"),
            "damping_ratio": _v(round(damping_ratio, 4), "prior", 0.3), "max_deflection_deg": _v(max_deflection_deg, "prior", 0.4, "deg"),
            "drag": {"cdA_m2": [0.0] * (n - 1) + [round(cd * area, 5)]}, "sim": sim}


def sheet(key: str, width_m: float, drop_m: float, mass_kg: float, held: str = "side", strips: int = 4, links: int = 4,
          damping_ratio: float = 0.15, cd: float = 1.2) -> dict:
    """Cloth as strips of bones running away from the held edge. held: "side" (a flag on its
    pole: the hoist is the edge at x = 0, strips run along x and hang by gravity), "top" (a
    curtain, laundry, a banner from a rail: strips hang down), "top+front" (an awning: held at
    the wall and at its front bar, so it billows in the middle but does not fly).
    A joint here has almost no stiffness: cloth is held up by tension and pushed by drag. The
    first mode is a hanging strip's (top) or the flutter set by the wind (side), so no frequency
    is asked of a clip for a flag: amplitude and wavelength are what a clip can show."""
    ns, nl = max(int(strips), 1), max(int(links), 2)
    along = width_m if held == "side" else drop_m
    across = drop_m if held == "side" else width_m
    L = along / nl; sw = across / ns
    m_node = mass_kg / (ns * nl)
    bones, joints, nodes, springs, pins, cda = [], [], [], [], [], []
    idx = {}
    for s in range(ns):
        off = (s + 0.5) * sw
        for l in range(nl + 1):
            p = [l * L, -off, 0.0] if held == "side" else [off - 0.5 * width_m, -l * L, 0.0]
            idx[(s, l)] = len(nodes)
            fixed = (l == 0) or (held == "top+front" and l == nl)
            nodes.append({"p": [round(x, 4) for x in p], "m": float(m_node), "fixed": bool(fixed)})
            cda.append(0.0 if fixed else float(cd * L * sw))
        for l in range(nl):
            a, b = nodes[idx[(s, l)]]["p"], nodes[idx[(s, l + 1)]]["p"]
            name = f"s{s}_l{l}"
            bones.append(_bone(name, f"s{s}_l{l - 1}" if l else None, a, b, m_node))
            joints.append({"bone": name, "type": "free", "k": float(f"{0.02 * m_node * G * L:.4g}"),
                           "d": float(f"{2 * damping_ratio * m_node * L * L * math.sqrt(G / max(L, 1e-3)):.4g}"), "limit_deg": 80.0})
            springs.append({"a": idx[(s, l)], "b": idx[(s, l + 1)], "k": 5e4, "c": 0.5})
        pins.append({"bone": f"s{s}_l0", "at": "head", "to": "world"})
        if held == "top+front":
            pins.append({"bone": f"s{s}_l{nl - 1}", "at": "tail", "to": "world"})
    for s in range(ns - 1):                                         # weft: neighbouring strips stay a strip apart
        for l in range(1, nl + 1):
            springs.append({"a": idx[(s, l)], "b": idx[(s + 1, l)], "k": 2e4, "c": 0.5})
    f = math.sqrt(G / max(0.67 * (drop_m if held != "side" else across), 1e-3)) / (2 * math.pi)
    sim = {"asset": key, "nodes": nodes, "springs": springs, "bend": [], "drag": {"cdA": cda}, "gravity": G,
           "air_damping_per_s": float(2.0 * damping_ratio * 2 * math.pi * f)}
    return {"archetype": "sheet", "held": held, "bones": bones, "joints": joints, "pins": pins, "gravity": True, "cross_links": "weft springs between strips",
            "freq_hz": _v(round(f, 4), "physics", 0.5, "Hz", "a hanging strip's swing; in wind the flutter is the wind's, not a mode"),
            "damping_ratio": _v(round(damping_ratio, 4), "prior", 0.3), "max_deflection_deg": _v(80.0, "prior", 0.4, "deg"),
            "drag": {"cdA_m2": [round(c, 5) for c in cda]}, "sim": sim}


def rope(key: str, a, b, mass_kg: float, slack: float = 1.03, links: int = 8, pinned: str = "both", damping_ratio: float = 0.1,
         diameter_m: float = 0.03, cd: float = 1.1) -> dict:
    """A line from `a` to `b` (model frame, metres), `slack` times as long as the gap, hanging in
    its catenary (a parabola to this order). pinned: "both" | "a"."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    n = max(int(links), 2)
    span = float(np.linalg.norm(b - a)); length = span * slack
    sag = math.sqrt(max(3.0 * span * (length - span) / 8.0, 0.0)) if pinned == "both" else 0.0
    pts = []
    for i in range(n + 1):
        s = i / n
        p = a + (b - a) * s
        if pinned == "both":
            p = p + np.array([0.0, -4.0 * sag * s * (1 - s), 0.0])
        else:
            p = a + np.array([0.0, -length * s, 0.0])
        pts.append(p)
    L = length / n; m = mass_kg / n
    nodes = [{"p": [round(float(x), 4) for x in p], "m": float(m), "fixed": i == 0 or (pinned == "both" and i == n)} for i, p in enumerate(pts)]
    bones = [_bone(f"link{i}", f"link{i - 1}" if i else None, pts[i], pts[i + 1], m) for i in range(n)]
    # its swing as a whole: a pendulum about the chord, of length ~ 0.8 x the sag (both ends) or the rope (one end)
    Le = max(0.8 * sag if pinned == "both" else 0.67 * length, 1e-2)
    f = math.sqrt(G / Le) / (2 * math.pi)
    w = 2 * math.pi * f
    joints = [{"bone": f"link{i}", "type": "free", "k": 0.0, "d": float(f"{2 * damping_ratio * m * L * L * w:.4g}"), "limit_deg": 120.0} for i in range(n)]
    pins = [{"bone": "link0", "at": "head", "to": "world"}] + ([{"bone": f"link{n - 1}", "at": "tail", "to": "world"}] if pinned == "both" else [])
    cda = [float(cd * diameter_m * L) for _ in nodes]
    sim = {"asset": key, "nodes": nodes, "springs": [{"a": i, "b": i + 1, "k": 1e6, "c": 1.0} for i in range(n)], "bend": [],
           "drag": {"cdA": cda}, "gravity": G, "air_damping_per_s": float(2.0 * damping_ratio * w)}
    return {"archetype": "rope", "pinned": pinned, "bones": bones, "joints": joints, "pins": pins, "gravity": True, "length_m": round(length, 4), "sag_m": round(sag, 4),
            "freq_hz": _v(round(f, 4), "physics", 0.7, "Hz", "its swing about the chord: a pendulum of 0.8 x the sag"),
            "damping_ratio": _v(round(damping_ratio, 4), "prior", 0.3), "max_deflection_deg": _v(120.0, "prior", 0.4, "deg"),
            "drag": {"cdA_m2": [round(c, 5) for c in cda]}, "sim": sim}


def moored(key: str, mass_kg: float, length_m: float, beam_m: float, anchor_offset_m=(0.0, 0.0, 6.0), slack_m: float = 0.5,
           line_stiffness_n_per_m: Optional[float] = None, damping_ratio: float = 0.35) -> dict:
    """A floating body on a tether. The body itself is `floating` (the water lifts it); this is
    the tether: an anchor point in the body's frame at rest, a slack length, and a line stiff
    enough that a steady 10 m/s wind on the hull stretches it by a few percent. The surge mode
    (the boat riding back and forth on its line) follows from the line and the mass."""
    off = np.asarray(anchor_offset_m, np.float64)
    rest = float(np.linalg.norm(off)) + slack_m
    wind_force = 0.5 * 1.225 * 1.0 * (beam_m * 0.25 * length_m) * 10.0 ** 2
    k = line_stiffness_n_per_m or max(wind_force / (0.03 * rest), 50.0)
    f = math.sqrt(k / (mass_kg * 1.1)) / (2 * math.pi)                 # 10% added mass in surge
    bones = [_bone("line", None, [0, 0, 0], off, 0.01 * mass_kg)]
    joints = [{"bone": "line", "type": "tether", "k": float(f"{k:.5g}"), "d": float(f"{2 * damping_ratio * math.sqrt(k * mass_kg):.5g}"),
               "rest_length_m": round(rest, 3), "slack_m": slack_m}]
    return {"archetype": "moored", "bones": bones, "joints": joints, "pins": [{"bone": "line", "at": "tail", "to": "world"}], "gravity": False,
            "freq_hz": _v(round(f, 4), "scaling", 0.4, "Hz", "surge on the line: sqrt(k / 1.1 m) / 2 pi"),
            "damping_ratio": _v(damping_ratio, "prior", 0.3), "max_deflection_deg": _v(None, "prior", 0.0, "deg", "a tether: limited by its length"),
            "sim": None}


def substeps_for(s, dt: float, cap: int = 200) -> int:
    """Substeps that keep every bend inside the explicit limit for the lighter of its two moving
    nodes (Skeleton.substeps looks at the outer node only, which under-counts a light tip on a
    heavy stem and lets the bend be clamped soft)."""
    wmax = 0.0
    for a, b, c, k, cd in s.bend:
        L2 = max(float(np.dot(s.p0[c] - s.p0[b], s.p0[c] - s.p0[b])), 1e-12)
        lm = s.m[c] if s.fixed[b] else min(s.m[c], s.m[b])
        wmax = max(wmax, math.sqrt(max(k, 0.0) / (lm * L2)), cd / (lm * L2))
    return int(np.clip(math.ceil(dt * wmax * 4.0), 1, cap))


def simulate(spec: dict, seconds: float = 6.0, wind=None, dt: float = 1 / 120, kick=None) -> dict:
    """Step an archetype's mass-spring form and report its motion: the free node that moves
    most, its track, its dominant frequency and how far it gets from rest (degrees about the
    nearest pin). `kick` is an initial velocity for every free node."""
    from physics.skeleton import Skeleton
    sim = spec.get("sim")
    if sim is None:
        return dict(ok=False, why="no mass-spring form (a tether)")
    s = Skeleton(sim, gravity=float(sim.get("gravity", 0.0)))
    damp = float(sim.get("air_damping_per_s", 0.0))
    if kick is not None:
        s.v[~s.fixed] = np.asarray(kick, np.float64)
    track = []
    n = int(seconds / dt)
    sub = substeps_for(s, dt)
    for i in range(n):
        s.step(dt, wind=wind(i * dt) if callable(wind) else wind, substeps=sub)
        if damp:
            s.v *= math.exp(-damp * dt)
        track.append(s.p.copy())
    track = np.asarray(track)
    disp = np.linalg.norm(track - s.p0[None], axis=2)
    j = int(np.argmax(disp.max(axis=0)))
    pins = s.p0[s.fixed]
    arm = float(np.min(np.linalg.norm(pins - s.p0[j], axis=1))) if len(pins) else 1.0
    from physics.probes.fits import dominant_frequency
    comp = int(np.argmax(np.ptp(track[:, j, :], axis=0)))
    f, share = dominant_frequency(track[:, j, comp], 1.0 / dt, band=(0.05, 20.0))
    return dict(ok=bool(np.isfinite(track).all()), node=j, freq_hz=round(f, 4), peak_share=round(share, 3),
                max_deflection_deg=round(math.degrees(math.atan2(float(disp[:, j].max()), max(arm, 1e-6))), 2),
                max_disp_m=round(float(disp[:, j].max()), 4), track=track[:, j, :])
