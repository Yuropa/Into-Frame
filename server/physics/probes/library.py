"""The codified probes: one per common question about how a thing moves.

A probe is three functions over one object's physics block:

    plan(block, ctx)            -> {"shot", "prompt", "meta"}    the first frame and what to ask the video model
    read(block, plan, video, ctx) -> reading {"ok", "why", ...}   measured from the clip (pixels -> the shot's metres)
    updates(block, reading, ctx)  -> [{"path", "value", "kind", "conf", "note"}]

`kind` says what sort of reading an update rests on, which decides how far it is trusted:

    ratio    a ratio of two lengths or two times in the same clip (restitution, decay per cycle):
             unchanged by the clip's playback speed
    angle    a pose (how far it leans, where it bends): unchanged by speed, but a clip
             exaggerates motion, so an angle is taken as a limit, not as the response to a wind
    count    a whole number of events (bounces, swings to rest)
    threshold  whether something happens at all (it slides at this slope or it does not)
    clock    anything in seconds: only when ctx["time_scale"] is set (the calibration found
             a usable clock) or the clip carries its own (a free fall)

ctx: {"render": clip.render_asset(...) of the object, "ref_scale", "fps", "time_scale": None | float,
      "wind_ms": the scene's wind}.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from physics.probes import fits, measure, shots

TAIL = (" The camera is completely static on a locked tripod. Plain empty studio background, constant even lighting, "
        "no other objects, no people, nothing enters the frame. Shown in real time at normal speed, not slow motion.")
NEGATIVE = ("camera movement, panning, zooming, handheld shake, new objects, scenery, landscape, people, hands, animals, text, watermark, "
            "morphing, changing shape, growing, shrinking, flickering light, time-lapse, slow motion, slowed down, blurry, low quality")
WIND_WORDS = ((1.5, "a very light air"), (3.5, "a light breeze"), (6.5, "a moderate breeze"), (10.0, "a fresh, strong breeze"), (99.0, "a near gale"))


def wind_words(ms: float) -> str:
    return next(w for lim, w in WIND_WORDS if ms <= lim)


def name_of(block: dict) -> str:
    return str(block.get("what_it_is") or block.get("class") or "object").strip().rstrip(".").lower()


@dataclass
class Probe:
    name: str
    question: str
    kinds: tuple
    plan: Callable
    read: Callable
    updates: Callable
    needs_render: bool = True

    def applies(self, block: dict) -> bool:
        return block.get("kind") in self.kinds and "mass_kg" in block


# ── held things in wind (the measurement is pipeline/dynamics/clip.measure) ────

def _sway_plan(gust: bool):
    def plan(block, ctx):
        r = ctx["render"]
        wind = float(ctx.get("probe_wind_ms") or (9.0 if gust else 5.0))
        nm = name_of(block)
        if gust:
            prompt = (f"A single {nm}, fixed in place. One short gust of wind from the left ({wind_words(wind)}) pushes it over for about a second, "
                      f"then the air is completely still and it swings back and comes to rest. It keeps its shape.")
        else:
            prompt = (f"A single {nm}, fixed in place, in {wind_words(wind)} blowing steadily from the left. It leans and sways gently, "
                      f"keeping its shape. Nothing else appears.")
        return dict(shot=dict(image=r["image"], background=r["background"], size=r["size"], render=r), prompt=prompt, meta=dict(wind_ms=wind, gust=gust))
    return plan


def _sway_read(block, plan, video, ctx):
    from pipeline.dynamics import clip as clip_mod
    m = clip_mod.measure(Path(video), plan["shot"]["render"], fps=ctx["fps"], floating=False)
    out = dict(ok=not m.get("reject"), why=m.get("reject"), notes=m.get("notes"), identity=m.get("identity"))
    if m.get("top"):
        t = m["top"]
        out.update(lean_deg=round(math.degrees(abs(t["mean_rad"])), 2), sway_deg=round(math.degrees(t["sway_rad"]), 2),
                   peak_deg=round(math.degrees(t["peak_rad"]), 2), freq_clip_hz=t.get("freq_hz"), freq_unclear=bool(t.get("freq_unclear")),
                   shape=m.get("shape"), decay=m.get("decay"))
    return out


def _sway_updates(block, reading, ctx):
    ups = []
    sk = block.get("skeleton") or {}
    if not reading.get("ok") or "peak_deg" not in reading:
        return ups
    sh = reading.get("shape") or {}
    if sh.get("mode_exponent") is not None and sh.get("mode_r2", 0) >= 0.8:
        ups.append(dict(path=["skeleton", "bend_exponent"], value=float(np.clip(sh["mode_exponent"], 0.6, 3.2)), kind="angle", conf=0.5,
                        note="displacement ~ height^p over the clip's height bands: where along its length it bends"))
    if sh.get("sway_over_lean") is not None:
        ups.append(dict(path=["skeleton", "sway_over_lean"], value=float(np.clip(sh["sway_over_lean"], 0.0, 5.0)), kind="ratio", conf=0.4,
                        note="unsteady sway over mean lean in a steady wind"))
    return ups


def _gust_updates(block, reading, ctx):
    ups = _sway_updates(block, reading, ctx)
    if not reading.get("ok") or "peak_deg" not in reading:
        return ups
    # the most it leans when a gust hits it: a pose, so it survives the clip's speed. Clips exaggerate,
    # so this is the limit the joints are given, not the response to the named wind.
    lim = (3.0, 80.0) if (block.get("skeleton") or {}).get("archetype") == "cantilever" else (5.0, 150.0)
    peak = float(reading["peak_deg"])
    if peak >= lim[0]:
        ups.append(dict(path=["skeleton", "max_deflection_deg"], value=float(np.clip(peak, *lim)), kind="angle", conf=0.5, unit="deg",
                        note=f"the furthest its top leans from rest in the gust clip ({peak:.1f} deg)"))
    dec = reading.get("decay") or {}
    if dec.get("cycles_seen"):
        ups.append(dict(path=["skeleton", "swings_to_rest"], value=float(dec["cycles_seen"]), kind="count", conf=0.3, apply=False,
                        note="recorded only: a clip's decay has not been found reliable, the damping stays the agent's"))
    return ups


# ── a loose thing dropped on hard ground ─────────────────────────────────────

def _studio_for(block, ctx, lift_m: float, extra_span: float = 0.6, size=(640, 768)):
    r = ctx["render"]
    h = float(r["height_units"]) * float(ctx["ref_scale"])
    span = lift_m + h + extra_span
    s = shots.studio(size, span_m=span)
    shots.add_staff(s, x_share=0.08)
    shots.paste_asset(s, r, ctx["ref_scale"], x_share=0.55, lift_m=lift_m)
    return s, h


def _drop_plan(block, ctx):
    r = ctx["render"]
    h = float(r["height_units"]) * float(ctx["ref_scale"])
    lift = float(np.clip(2.0 * h, 1.0, 4.0))
    s, h = _studio_for(block, ctx, lift)
    nm = name_of(block)
    mat = str((block.get("material") or {}).get("v") or "")
    prompt = (f"A {nm}{' made of ' + mat if mat and mat != 'unknown' else ''} is let go from rest in mid air, falls straight down under gravity and hits the hard "
              f"concrete floor. It bounces as a {nm} of that material really would, then comes to rest. It keeps its shape and size.")
    return dict(shot=s, prompt=prompt, meta=dict(lift_m=lift, height_m=h))


def _drop_read(block, plan, video, ctx):
    s = plan["shot"]; mk = s["markers"]["asset"]
    frames = measure.decode(Path(video), s["size"])
    tr = measure.follow_mask(frames, s["background"], mk["mask"])
    out = dict(ok=False, why=None, seen=round(tr["seen"], 3))
    if tr["seen"] < 0.85:
        out["why"] = f"the object is lost in {1 - tr['seen']:.0%} of the frames"; return out
    bottom = measure.fill(tr["bottom"])
    ff = fits.free_fall(bottom, ctx["fps"], s["px_per_m"], s["ground_row"], 0.0)
    bn = fits.bounces(bottom, ctx["fps"], s["px_per_m"], s["ground_row"], 0.0)
    area = tr["area"][np.isfinite(tr["area"])]
    out.update(fall=ff, bounces=bn, area_ratio=[round(float(np.percentile(area, 5) / area[0]), 2), round(float(np.percentile(area, 95) / area[0]), 2)],
               tilt_change_deg=round(float(np.degrees(np.nanmax(tr["tilt"]) - np.nanmin(tr["tilt"]))), 1))
    if not ff.get("land_frame"):
        out["why"] = ff.get("why") or "it never lands"; return out
    if out["area_ratio"][0] < 0.5 or out["area_ratio"][1] > 1.8:
        out["why"] = f"the object changes size x{out['area_ratio'][0]}-{out['area_ratio'][1]}"; return out
    out["ok"] = True
    out["track"] = dict(bottom=[round(float(v), 1) for v in bottom], x=[round(float(v), 1) for v in measure.fill(tr["x"])])
    return out


def _drop_updates(block, reading, ctx):
    ups = []
    if not reading.get("ok"):
        return ups
    bn, ff = reading["bounces"], reading["fall"]
    if bn.get("restitution") is not None and (bn.get("ok") or bn.get("count", 0) == 0):
        n = bn.get("count", 0)
        ups.append(dict(path=["restitution"], value=float(np.clip(bn["restitution"], 0.0, 0.95)), kind="ratio", conf=0.6 if n >= 2 and bn.get("spread", 1) < 0.2 else 0.45,
                        note=f"sqrt of successive bounce heights over {n} bounce(s): {bn.get('restitutions')}" if n else "it lands dead: the rise after landing over the drop"))
    if ff.get("ok"):
        ups.append(dict(path=["probe_time_scale"], value=float(ff["time_scale"]), kind="clock", conf=0.4, apply=False,
                        note="clip seconds per real second, from its own fall (g known)"))
    return ups


# ── on a ramp ────────────────────────────────────────────────────────────────

def _slide_plan(block, ctx):
    mu = float(block["friction"]["static"]["v"])
    ang = float(ctx.get("ramp_deg") or np.clip(math.degrees(math.atan(mu)) + 6.0, 10.0, 45.0))     # a little past the prior's own limit: a real test of it
    s = shots.studio((768, 640), span_m=3.2)
    shots.add_staff(s, x_share=0.06)
    shots.add_ramp(s, ang, length_m=3.4, x_share=0.14)
    r = ctx["render"]
    h = float(r["height_units"]) * float(ctx["ref_scale"])
    side = float(np.clip(h, 0.2, 0.5))
    shots.add_block(s, on_ramp=True, side_m=side, along_m=0.2)
    nm = name_of(block); mat = str((block.get("material") or {}).get("v") or "")
    prompt = (f"An orange block made of {mat or 'the same material as a ' + nm} rests on a rough stone ramp. It is let go. "
              f"If the slope is steep enough for that material it slides down the ramp, speeding up steadily; if not it stays where it is.")
    return dict(shot=s, prompt=prompt, meta=dict(angle_deg=ang, side_m=side, stand_in="a block of the object's material (a model of the object would roll or topple)"))


def _slide_read(block, plan, video, ctx):
    s = plan["shot"]; mk = s["markers"]["block"]; rp = s["markers"]["ramp"]
    frames = measure.decode(Path(video), s["size"])
    tr = measure.follow_colour(frames, mk["colour"], mk["centre_px"], 0.5 * mk["side_m"] * s["px_per_m"])
    out = dict(ok=False, why=None, seen=round(tr["seen"], 3))
    if tr["seen"] < 0.85:
        out["why"] = f"the block is lost in {1 - tr['seen']:.0%} of the frames"; return out
    a = math.radians(rp["angle_deg"])
    x, y = measure.fill(tr["x"]), measure.fill(tr["y"])
    along = (x - x[0]) * math.cos(a) + (y - y[0]) * math.sin(a)
    off = np.abs(-(x - x[0]) * math.sin(a) + (y - y[0]) * math.cos(a))
    g_clip = (fits.G / ctx["time_scale"] ** 2) if ctx.get("time_scale") else None
    sl = fits.slide(along, ctx["fps"], s["px_per_m"], rp["angle_deg"], g_clip, mk["side_m"])
    out.update(sl)
    out["leaves_ramp_px"] = round(float(off.max()), 1)
    if off.max() > 0.6 * mk["side_m"] * s["px_per_m"] and sl.get("slides"):
        out.update(ok=False, why="the block leaves the ramp's line (it tumbles or flies)")
    return out


def _slide_updates(block, reading, ctx):
    ups = []
    if not reading.get("ok"):
        return ups
    t = reading["tan_theta"]
    if reading.get("slides") is False:
        ups.append(dict(path=["friction", "static"], value=t, kind="threshold", conf=0.35, bound="min",
                        note=f"it holds on a {reading['angle_deg']:.0f} deg ramp: static friction is at least tan = {t}"))
    elif reading.get("slides"):
        ups.append(dict(path=["friction", "static"], value=t, kind="threshold", conf=0.35, bound="max",
                        note=f"it slides on a {reading['angle_deg']:.0f} deg ramp: static friction is under tan = {t}"))
        if reading.get("friction_dynamic") is not None:
            ups.append(dict(path=["friction", "dynamic"], value=float(reading["friction_dynamic"]), kind="clock", conf=0.4,
                            note=f"mu = tan(theta) - a / (g cos(theta)) with the clip's g from the calibrated time scale {ctx.get('time_scale')}"))
    return ups


# ── a long fall through air ──────────────────────────────────────────────────

def _fall_plan(block, ctx):
    r = ctx["render"]
    h = float(r["height_units"]) * float(ctx["ref_scale"])
    lift = float(np.clip(10.0 * h, 2.5, 8.0))
    s, h = _studio_for(block, ctx, lift, extra_span=0.4)
    nm = name_of(block)
    prompt = (f"A {nm} is let go from rest high in still air and falls to the floor. It falls the way a real {nm} of its weight does in air: "
              f"a heavy compact thing keeps speeding up, a light or flat thing is slowed by the air and drifts down at a steady speed.")
    return dict(shot=s, prompt=prompt, meta=dict(lift_m=lift, height_m=h))


def _fall_read(block, plan, video, ctx):
    s = plan["shot"]; mk = s["markers"]["asset"]
    frames = measure.decode(Path(video), s["size"])
    tr = measure.follow_mask(frames, s["background"], mk["mask"])
    out = dict(ok=False, why=None, seen=round(tr["seen"], 3))
    if tr["seen"] < 0.8:
        out["why"] = f"the object is lost in {1 - tr['seen']:.0%} of the frames"; return out
    bottom = measure.fill(tr["bottom"])
    land = fits.landings((s["ground_row"] - bottom) / s["px_per_m"], ctx["fps"], floor=0.05 * plan["meta"]["lift_m"])
    seg = bottom[: (land[0] + 1) if land else len(bottom)]
    tm = fits.terminal(seg, ctx["fps"], s["px_per_m"], plan["meta"]["height_m"], ctx.get("time_scale"))
    ff = fits.free_fall(bottom, ctx["fps"], s["px_per_m"], s["ground_row"], 0.0)
    out.update(tm); out["fall"] = ff
    out["sideways_m"] = round(float(np.ptp(measure.fill(tr["x"])) / s["px_per_m"]), 3)
    return out


def _fall_updates(block, reading, ctx):
    ups = []
    if not reading.get("ok"):
        return ups
    mass = float(block["mass_kg"]["v"]); area = float(block["wind"]["area_m2"]["v"])
    if reading.get("levels_off") and reading.get("m_over_rho_cda_m"):
        # m / (rho cd A) is a length the clip shows without a clock; with the block's mass and area it is a drag coefficient
        cd = mass / (1.225 * area * max(reading["m_over_rho_cda_m"], 1e-6))
        ups.append(dict(path=["wind", "cd"], value=float(np.clip(cd, 0.05, 2.5)), kind="ratio", conf=0.4 if 0.05 <= cd <= 2.5 else 0.2,
                        note=f"it reaches a steady speed after {reading['settle_lengths']} of its own lengths: m / (rho cd A) = {reading['m_over_rho_cda_m']} m"))
    elif reading.get("levels_off") is False:
        ups.append(dict(path=["wind", "cd_note"], value="no terminal speed within the fall shown", kind="threshold", conf=0.3, apply=False,
                        note=f"still speeding up after {reading.get('settle_lengths_min')} lengths: the block's drag is not contradicted"))
    return ups


# ── on water ─────────────────────────────────────────────────────────────────

def _bob_plan(block, ctx):
    r = ctx["render_floating"] if ctx.get("render_floating") else ctx["render"]
    nm = name_of(block)
    prompt = (f"A single {nm} floats on calm water. One small wave passes under it; it rises, rocks and bobs a few times, each time less, "
              f"and settles. It stays in place and keeps its shape.")
    return dict(shot=dict(image=r["image"], background=r["background"], size=r["size"], render=r), prompt=prompt, meta=dict(floating=True))


def _bob_read(block, plan, video, ctx):
    from pipeline.dynamics import clip as clip_mod
    r = plan["shot"]["render"]
    m = clip_mod.measure(Path(video), r, fps=ctx["fps"], floating=True)
    out = dict(ok=not m.get("reject"), why=m.get("reject"), notes=m.get("notes"), identity=m.get("identity"))
    fl = m.get("floating") or m.get("heave") or {}
    out["raw"] = {k: v for k, v in fl.items() if not isinstance(v, (list, dict))} if isinstance(fl, dict) else {}
    series = (m.get("series") or {}).get("heave_units")
    if series is not None:
        b = fits.bob(np.asarray(series, np.float64) * float(ctx["ref_scale"]), ctx["fps"], 1.0)      # model units -> metres
        out["bob"] = b
        if not b.get("ok"):
            out.update(ok=False, why=b.get("why"))
    elif out["ok"]:
        out.update(ok=False, why="the clip measurement gives no heave series")
    return out


def _bob_updates(block, reading, ctx):
    ups = []
    b = reading.get("bob") or {}
    if not reading.get("ok") or not b.get("ok"):
        return ups
    if b.get("left_after_one_cycle") is not None:
        ups.append(dict(path=["buoyancy", "left_after_one_cycle"], value=float(b["left_after_one_cycle"]), kind="ratio", conf=0.35, apply=False,
                        note="recorded only (a clip's decay): the damping ratio stays the agent's"))
    if ctx.get("time_scale") and b.get("freq_clip_hz"):
        f = b["freq_clip_hz"] * ctx["time_scale"]
        prior = float(block["buoyancy"]["heave_hz"]["v"])
        if 0.5 <= f / prior <= 2.0:
            ups.append(dict(path=["buoyancy", "heave_hz"], value=float(f), kind="clock", conf=0.45, unit="Hz",
                            note=f"the clip's {b['freq_clip_hz']} Hz x the calibrated time scale {ctx['time_scale']}; the hydrostatic estimate was {prior}"))
    return ups


# ── a hanging thing let go ───────────────────────────────────────────────────

def _swing_plan(block, ctx):
    sk = block.get("skeleton") or {}
    L = float(sum(np.linalg.norm(np.subtract(b["tail"], b["head"])) for b in sk.get("bones", [])[:max(len(sk.get("joints", [])), 1)]) or block["size_m"][1])
    L = float(np.clip(L, 0.3, 3.0))
    s = shots.studio((640, 768), span_m=L + 1.1)
    shots.add_staff(s, x_share=0.08)
    shots.add_pendulum(s, length_m=L, start_deg=30.0, x_share=0.58, bob_m=float(np.clip(max(block["size_m"][0], block["size_m"][2]), 0.1, 0.4)))
    nm = name_of(block)
    prompt = (f"A red weight the size of a {nm} hangs on a line from a metal stand, pulled to one side. It is let go and swings freely from side "
              f"to side as a pendulum, each swing a little smaller, slowly dying away.")
    return dict(shot=s, prompt=prompt, meta=dict(length_m=L))


def _swing_read(block, plan, video, ctx):
    s = plan["shot"]; mk = s["markers"]["pendulum"]
    frames = measure.decode(Path(video), s["size"])
    L, th = mk["length_px"], mk["start_rad"]
    start = (mk["pivot_px"][0] + L * math.sin(th), mk["pivot_px"][1] + L * math.cos(th))
    tr = measure.follow_colour(frames, mk["colour"], start, 8.0)
    pd = fits.pendulum(tr["x"], tr["y"], ctx["fps"], mk["pivot_px"], L, mk["length_m"])
    out = dict(pd)
    if pd.get("ok"):
        x = measure.fill(tr["x"]) - mk["pivot_px"][0]
        b = fits.bob(x, ctx["fps"], s["px_per_m"])
        out["left_after_one_cycle"] = b.get("left_after_one_cycle"); out["damping_ratio_clip"] = b.get("damping_ratio")
    return out


def _swing_updates(block, reading, ctx):
    ups = []
    if not reading.get("ok"):
        return ups
    ups.append(dict(path=["probe_time_scale"], value=float(reading["time_scale"]), kind="clock", conf=0.4, apply=False,
                    note="clip seconds per real second: the pendulum's period is physics, so this reads the clip, not the object"))
    if reading.get("damping_ratio_clip") is not None:
        ups.append(dict(path=["skeleton", "damping_ratio_clip"], value=float(reading["damping_ratio_clip"]), kind="ratio", conf=0.3, apply=False,
                        note="recorded only (a clip's decay per swing): the damping stays the agent's"))
    amp = math.degrees(reading.get("amp_rad", 0.0))
    if amp > 5:
        ups.append(dict(path=["skeleton", "max_deflection_deg"], value=float(np.clip(1.5 * amp, 10.0, 150.0)), kind="angle", conf=0.35, unit="deg", bound="min",
                        note=f"it swings {amp:.0f} deg either side when let go from 30: the limit must allow that"))
    return ups


PROBES: dict[str, Probe] = {p.name: p for p in [
    Probe("sway_steady", "How does it lean and where does it bend in a steady breeze?", ("skeleton",), _sway_plan(False), _sway_read, _sway_updates),
    Probe("gust_response", "How far does a gust push it, and how does it come back?", ("skeleton",), _sway_plan(True), _sway_read, _gust_updates),
    Probe("drop_bounce", "Dropped on hard ground, how much does it bounce?", ("rigid",), _drop_plan, _drop_read, _drop_updates),
    Probe("slide_slope", "Does it slide on a slope a little steeper than its friction allows, and how readily?", ("rigid",), _slide_plan, _slide_read, _slide_updates),
    Probe("fall_drag", "In a long fall, does the air slow it to a steady speed?", ("rigid",), _fall_plan, _fall_read, _fall_updates),
    Probe("float_bob", "After a wave passes, how does it bob and settle?", ("floating",), _bob_plan, _bob_read, _bob_updates),
    Probe("swing", "Pulled aside and let go, how does it swing and die away?", ("skeleton",), _swing_plan, _swing_read, _swing_updates),
]}
# what to ask when the agent posed nothing for an object that moves
DEFAULT_BY_KIND = {"skeleton": ["gust_response"], "rigid": ["drop_bounce"], "floating": ["float_bob"]}
