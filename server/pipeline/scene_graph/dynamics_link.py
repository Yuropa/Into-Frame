"""Link the Dynamics Fit stage's results into the scene graph.

Dynamics Fit runs after Scene Graph (it reads this stage's physical_properties.json), so
on the first pass there is nothing to link; when the Scene Graph stage runs again, or is
replayed, with a dynamics.json in the run, every node that stands for a fitted asset gets
its dynamics slots filled: body, the skeleton it bends by, first-mode frequency, damping
ratio, the lean a wind gives it, and where along its height it bends. Each number keeps
the evidence the fit recorded for it:

    video-shape      a dimensionless reading of a generated clip (bend shape, flutter share,
                     swings to settle)
    video-clock      a clip frequency turned into real time by a pendulum kept in frame
    physics-scaling  size, mass and material (frequency by size and stiffness class; the
                     lean from the drag balance)
    agent-prior      the agent's number for this object
    class-prior      the class table, no reading of the object

A rigid, floating or static body has no skeleton: its stiffness slot says so instead of
staying an open question. Nothing here invents a number the fit did not produce.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Optional

from pipeline.scene_graph.graph import Node, SceneGraph

SOURCE = "Dynamics Fit"
CONF = {"video-shape": 0.5, "video-clock": 0.6, "physics-scaling": 0.5, "agent-prior": 0.4, "class-prior": 0.25}
RESPONSE = {"rooted": "sways in the wind", "floating": "floats: heaves, rolls and drifts with the water",
            "dynamic": "falls and can be pushed", "static": "does not move"}


def find(run_dir: Path) -> Optional[Path]:
    run_dir = Path(run_dir)
    cands = [p for p in [run_dir / "Dynamics Fit" / "dynamics.json"] + sorted(run_dir.glob("*/dynamics.json")) if p.is_file()]
    return max(cands, key=lambda p: p.stat().st_mtime) if cands else None


def _r(v: Any, n: int = 4) -> Any:
    if isinstance(v, float):
        return float(f"{v:.{n}g}")
    if isinstance(v, (list, tuple)):
        return [_r(x, n) for x in v]
    if isinstance(v, dict):
        return {k: _r(x, n) for k, x in v.items()}
    return v


def _set(n: Node, key: str, value: Any, evidence: str, unit: str = "") -> None:
    n.set(key, _r(value), evidence, unit, CONF.get(evidence, 0.5), SOURCE)


def _rooted(n: Node, rec: dict, key: str) -> None:
    fit, sk = rec.get("fit") or {}, rec.get("skeleton") or {}
    ev = fit.get("evidence") if isinstance(fit.get("evidence"), dict) else {}
    agent_ev = (rec.get("body_type") or {}).get("evidence") or "class-prior"
    _set(n, "dynamics.body", "rooted", agent_ev)
    _set(n, "dynamics.response", RESPONSE["rooted"], agent_ev)
    if not sk or fit.get("freq_hz") is None:
        return
    bends = sk.get("bend") or []
    n.set("dynamics.skeleton", f"{SOURCE}/skeletons.json#{key}: {len(sk.get('nodes') or [])} nodes, {len(bends)} bend joints, "
          f"{len(sk.get('springs') or [])} springs; reference height {_r(sk.get('ref_height_m'), 3)} m", "fitted", "", 0.6, SOURCE)
    _set(n, "dynamics.natural_frequency_hz", fit["freq_hz"], ev.get("freq_hz", "physics-scaling"), "Hz")
    _set(n, "dynamics.damping", fit.get("damping_ratio"), ev.get("damping_ratio", agent_ev), "ratio of critical")
    if bends:
        _set(n, "dynamics.stiffness", bends[0].get("k"), ev.get("freq_hz", "physics-scaling"), "N m/rad at the base joint")
        _set(n, "dynamics.stiffness_profile", [b.get("k") for b in bends[: len(sk.get("axis") or bends)]], ev.get("bend_shape", "class-prior"), "N m/rad, base to tip")
    wind = float(fit.get("wind_ms") or 5.0)
    if fit.get("amp_rad") is not None:
        _set(n, "dynamics.lean_rad", fit["amp_rad"], ev.get("amp_rad", "physics-scaling"), f"rad at the tip in a steady {wind:g} m/s wind")
        _set(n, "dynamics.lean_rad_per_ms2", float(fit["amp_rad"]) / max(wind * wind, 1e-9), ev.get("amp_rad", "physics-scaling"), "rad per (m/s)^2 (drag goes as speed squared)")
        _set(n, "dynamics.sway_amplitude_rad_per_ms", float(fit["amp_rad"]) / max(wind, 1e-9), ev.get("amp_rad", "physics-scaling"), f"rad per m/s, linearised at {wind:g} m/s")
    video = fit.get("video") or {}
    shape = video.get("shape") or {}
    taper = (video.get("taper") or {}).get("taper")
    if shape.get("mode_exponent") is not None:
        _set(n, "dynamics.bend_shape", dict(mode_exponent=shape["mode_exponent"], taper=taper, read_from=shape.get("source"),
                                           means="displacement ~ height^p: 1 tilts about the base, 2 an even beam, more a whippy top"), "video-shape")
    else:
        _set(n, "dynamics.bend_shape", dict(taper=sk.get("taper", 0.65), means="class taper: the stem thins to 35% of its base diameter"), "class-prior")
    for k_in, k_out in (("flutter_ratio", "dynamics.flutter_ratio"), ("coherence", "dynamics.moves_as_one"), ("sway_over_lean", "dynamics.gust_response")):
        if shape.get(k_in) is not None:
            _set(n, k_out, shape[k_in], "video-shape")
    if video.get("cycles_to_half") is not None:
        _set(n, "dynamics.swings_to_half", video["cycles_to_half"], "video-shape", "swings")
    # the levels beside the stem's mode: the boughs' own swing and the leaves' flutter
    lv = fit.get("levels") or {}
    if (lv.get("crownAmpRad") or 0) > 0:
        lev = lv.get("levelsEvidence") or {}
        cev = "video-shape" if str(lev.get("crown_amplitude", "")).startswith("video") else "class-prior"
        _set(n, "dynamics.crown_frequency_hz", lv.get("crownFreqHz"), "physics-scaling", "Hz (the stem's x sqrt(height / bough length))")
        _set(n, "dynamics.crown_swing_m_at_5ms", round(float(lv["crownAmpRad"]) * float(lv.get("crownLenM") or 0.0), 4), cev, "m at a bough's end in 5 m/s")
        _set(n, "dynamics.crown_base", lv.get("crownBase"), "measured" if lev.get("crown_geometry") == "mesh" else "class-prior", "share of the height")
    if lv.get("flutterAmpM"):
        fev = "video-shape" if str((lv.get("levelsEvidence") or {}).get("flutter", "")).startswith("video") else "class-prior"
        _set(n, "dynamics.leaf_flutter_m_at_5ms", lv.get("flutterAmpM"), fev, "m")
    if sk.get("mass_kg") is not None:
        _set(n, "dynamics.mass_kg", sk["mass_kg"], ev.get("mass_kg", agent_ev), "kg at the reference height")
    _set(n, "dynamics.drag_area_m2", float(sum((sk.get("drag") or {}).get("cdA") or [])), ev.get("drag_area", "class-prior"), "m2 (Cd x area, summed over the skeleton)")
    _set(n, "dynamics.instance_scaling", fit.get("instance_scaling"), "physics-scaling")
    if video.get("clips_used"):
        _set(n, "dynamics.clips", dict(used=len(video["clips_used"]), clip_amplitude_over_physics=video.get("clip_amp_over_physics"),
                                      clip_frequency_over_physics=video.get("clip_freq_over_physics"),
                                      agent_check=video.get("agent_check")), "video-shape")


def _floating(n: Node, rec: dict) -> None:
    fit = rec.get("fit") or {}
    ev = fit.get("evidence") if isinstance(fit.get("evidence"), dict) else {}
    agent_ev = (rec.get("body_type") or {}).get("evidence") or "class-prior"
    _set(n, "dynamics.body", "floating", agent_ev)
    _set(n, "dynamics.response", RESPONSE["floating"], agent_ev)
    if fit.get("heave_hz") is not None:
        _set(n, "dynamics.natural_frequency_hz", dict(heave=fit["heave_hz"], roll=fit.get("roll_hz")), ev.get("heave_hz", "physics-scaling"), "Hz")
        _set(n, "dynamics.damping", dict(heave=fit.get("heave_damping_ratio"), roll=fit.get("roll_damping_ratio")), ev.get("damping", agent_ev), "ratio of critical")
        _set(n, "dynamics.stiffness", 1000.0 * 9.81 * float(fit.get("waterplane_area_m2") or 0.0), "physics-scaling", "N/m (hydrostatic: water density x g x waterplane area)")
        _set(n, "dynamics.draft_m", fit.get("draft_m"), "physics-scaling", "m")
        _set(n, "dynamics.anchor_note", "none: held up by the water it displaces", "physics-scaling")
    n.set("dynamics.skeleton", "none: a rigid hull (buoyancy from the water grid's displaced columns)", "default", "", 1.0, SOURCE)


def _rigid(n: Node, rec: dict, body: str) -> None:
    agent_ev = (rec.get("body_type") or {}).get("evidence") or "class-prior"
    rg = rec.get("rigid") or {}
    _set(n, "dynamics.body", body, agent_ev)
    _set(n, "dynamics.response", RESPONSE.get(body, body), agent_ev)
    for k in ("mass_kg", "friction_static", "friction_dynamic", "restitution", "collider"):
        if rg.get(k) is not None:
            _set(n, f"dynamics.{k}", rg[k], rg.get("evidence") or agent_ev, "kg" if k == "mass_kg" else "")
    n.set("dynamics.stiffness", "rigid: no skeleton (contact stiffness is the engine's)", "default", "", 1.0, SOURCE)
    n.set("dynamics.skeleton", "none: a rigid body", "default", "", 1.0, SOURCE)


def apply(g: SceneGraph, run_dir: Path, log: Optional[Callable[[str], None]] = None) -> dict:
    """Fill dynamics slots from the run's dynamics.json. Returns counts."""
    stats: dict[str, Any] = dict(file=None, linked=0, by_evidence={}, corrected=0)
    f = find(run_dir)
    # the wind: what the simulation adds to the speed and direction already on the node
    w = g.nodes.get("wind")
    if w is not None:
        if (w.attrs.get("height_profile") is None) or w.attrs["height_profile"].value is None:
            w.set("height_profile", "log law u(z) = u_ref ln(z / z0) / ln(z_ref / z0), z0 0.1 m, z_ref 10 m (server/physics/wind.py)", "default", "", 0.5, "physics")
        if (w.attrs.get("field") is None) or w.attrs["field"].value is None:
            w.set("field", "2D velocity grid, 128 x 128 over the near 200 m (1.56 m cells), 30 steps/s; gusts travel with the mean wind; "
                           "buildings and rock block it, vegetation slows it (bundle physics.wind)", "default", "", 0.5, "physics")
        if (w.attrs.get("turbulence") is None) or w.attrs["turbulence"].value is None:
            gust = w.get("gustiness")
            w.set("turbulence", f"gust speed about {float(gust or 0.3):.2f} x the mean, in fronts a few tens of metres apart", "default", "", 0.4, "physics")
    if f is None:
        return stats
    try:
        doc = json.loads(f.read_text())
    except Exception:  # noqa: BLE001
        return stats
    stats["file"] = f"{f.parent.name}/{f.name}"
    by_key: dict[str, dict] = {}
    for key, rec in (doc.get("assets") or {}).items():
        if rec.get("error"):
            continue
        for k in set([key] + list(rec.get("members") or [])):
            by_key[k] = rec

    def note(evs):
        for e in evs:
            stats["by_evidence"][e] = stats["by_evidence"].get(e, 0) + 1

    for n in list(g.nodes.values()):
        mesh = (n.geometry or {}).get("mesh") if isinstance(n.geometry, dict) else None
        rec = by_key.get(str(mesh)) if mesh else None
        if rec is None or "_part_" in n.id:
            continue
        bt = rec.get("body_type") or {}
        body = bt.get("value") or rec.get("body") or "static"
        if body == "rooted":
            _rooted(n, rec, rec["asset"])
        elif body == "floating":
            _floating(n, rec)
        else:
            _rigid(n, rec, body)
        if bt.get("corrected"):
            n.notes.append(f"[{SOURCE}] body {bt.get('prior')} -> {body}: {str(bt.get('why', ''))[:160]}")
            if "body" in n.attrs:
                n.set("body", body, bt.get("evidence") or "agent-prior", "", 0.5, SOURCE)
            stats["corrected"] += 1
        stats["linked"] += 1
        note({a.evidence for k, a in n.attrs.items() if k.startswith("dynamics.") and a.source == SOURCE})
        # its parts: the share of the skeleton's bending that falls in each part's height
        sk = rec.get("skeleton") or {}
        bends, nodes_ = sk.get("bend") or [], sk.get("nodes") or []
        h = float(sk.get("ref_height_m") or 0.0)
        fit = rec.get("fit") or {}
        ev = fit.get("evidence") if isinstance(fit.get("evidence"), dict) else {}
        for pid in [p for p in g.nodes if p.startswith(n.id + "_part_")]:
            part = g.nodes[pid]
            if body != "rooted" or not bends or h <= 0:
                continue
            share = part.get("height_share")
            span = (float(share[0]), float(share[1])) if isinstance(share, (list, tuple)) and len(share) == 2 else (0.0, 1.0)
            ks = [float(b["k"]) for b in bends if b["b"] < len(nodes_) and span[0] - 1e-6 <= nodes_[b["b"]]["p"][1] / h <= span[1] + 1e-6 and b["c"] in (sk.get("axis") or [])]
            if ks:
                _set(part, "dynamics.stiffness", math.exp(sum(math.log(max(k, 1e-12)) for k in ks) / len(ks)), ev.get("bend_shape", "class-prior"),
                     f"N m/rad, mean of the skeleton's joints over {span[0]:.0%}-{span[1]:.0%} of the height")
                _set(part, "dynamics.damping", fit.get("damping_ratio"), ev.get("damping_ratio", "agent-prior"), "ratio of critical (the whole plant's first mode)")
    return stats


def grass(g: SceneGraph) -> int:
    """The grass blade and field: no clip, no agent, the class rule alone (and said so)."""
    from pipeline.dynamics.skeleton import frequency_prior
    done = 0
    for nid in ("asset_grass_blade", "grass"):
        n = g.nodes.get(nid)
        if n is None or n.get("dynamics.body") != "rooted":
            continue
        h = None
        for k in ("blade_height_m", "height_m", "mean_height_m"):
            if n.get(k):
                h = float(n.get(k)); break
        h = h or 0.25
        f = frequency_prior(h, "very flexible")
        m = 0.0004 * h / 0.25                                    # a blade of a quarter metre, 0.4 g
        n.set("dynamics.natural_frequency_hz", _r(f), "class-prior", "Hz", 0.25, SOURCE)
        n.set("dynamics.damping", 0.15, "class-prior", "ratio of critical", 0.25, SOURCE)
        n.set("dynamics.stiffness", _r(0.33 * m * (2 * math.pi * f) ** 2 * h * h), "class-prior", "N m/rad at the foot of a blade", 0.25, SOURCE)
        n.set("dynamics.skeleton", "none: each blade bends by one first mode (a damped oscillator per wind cell, in the vertex shader)", "default", "", 1.0, SOURCE)
        done += 1
    return done
