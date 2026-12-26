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
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from physics.blocks import woody as blocks_woody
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
    # several seeds of one question read together: combine(block, results, ctx) -> updates. The
    # clips' own updates are then only proposed to the review, not applied one by one.
    combine: Optional[Callable] = None
    # an image for the review beside the clip's frames (sheet_extra(reading, video, size) -> PIL image)
    sheet_extra: Optional[Callable] = None
    needs_mass: bool = True
    seeds: int = 1                       # clips asked of one object by default (a combined probe needs several)
    # a probe that runs its own loop over many clips (the wind sweep: a ladder per seed, one review per
    # ladder): runner(block, ctx, clips, out_dir, seeds=..., cache_dir=..., use_api=..., max_usd=..., spent=..., log=...) -> a result
    runner: Optional[Callable] = None
    plants_only: bool = False
    # a review's retry may reword the prompt; a probe that measures what the model chooses to show (where a block
    # lets go, how high it bounces, how deep it floats) keeps its own neutral words and only changes the seed,
    # since a rewording tends to name the outcome ("it stays still until the slope is steep")
    retry_rewords: bool = True

    def applies(self, block: dict) -> bool:
        return block.get("kind") in self.kinds and ("mass_kg" in block or not self.needs_mass)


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
        if _clocked(ctx):
            r = add_drop_clock(r, ctx["ref_scale"])
            prompt += CLOCK_WORDS if r.get("dclock") else ""
        return dict(shot=dict(image=r["image"], background=r["background"], size=r["size"], render=r), prompt=prompt, meta=dict(wind_ms=wind, gust=gust))
    return plan


def _clock_reading(plan, video, ctx) -> Optional[dict]:
    r = plan["shot"].get("render") or {}
    if not r.get("dclock"):
        return None
    try:
        return read_drop_clock(measure.decode(Path(video), plan["shot"]["size"]), r["dclock"], ctx["fps"])
    except Exception as exc:  # noqa: BLE001 -- no clock, nothing in seconds
        return dict(ok=False, why=f"clock not read ({type(exc).__name__})")


def crown_over_trunk(bands: Optional[list]) -> Optional[dict]:
    """The crown's own sway frequency over the trunk's, both read in the same clip (so its speed
    divides out): the lowest band that moves clearly against the highest. None unless both hold a
    clear single period."""
    if not bands:
        return None
    clear = [b for b in bands if b.get("freq_hz") and b.get("peak_share", 0) >= 0.5 and b.get("sway_rad", 0) > 0.002]
    low = [b for b in clear if b["height_frac"] <= 0.45]
    high = [b for b in clear if b["height_frac"] >= 0.65]
    if not low or not high:
        return None
    lo, hi = low[0], high[-1]
    return dict(ratio=round(float(hi["freq_hz"] / lo["freq_hz"]), 3), trunk_band=lo["band"], crown_band=hi["band"])


def _sway_read(block, plan, video, ctx):
    from pipeline.dynamics import clip as clip_mod
    m = clip_mod.measure(Path(video), plan["shot"]["render"], fps=ctx["fps"], floating=False)
    out = dict(ok=not m.get("reject"), why=m.get("reject"), notes=m.get("notes"), identity=m.get("identity"))
    if m.get("top"):
        t = m["top"]
        out.update(lean_deg=round(math.degrees(abs(t["mean_rad"])), 2), sway_deg=round(math.degrees(t["sway_rad"]), 2),
                   peak_deg=round(math.degrees(t["peak_rad"]), 2), freq_clip_hz=t.get("freq_hz"), freq_unclear=bool(t.get("freq_unclear")),
                   shape=m.get("shape"), decay=m.get("decay"), crown=crown_over_trunk(m.get("bands")))
    ck = _clock_reading(plan, video, ctx)
    if ck is not None:
        out["clock"] = ck
    return out


def _clock_freq(block, reading, path, prior_hz, lo, hi, note_what):
    """An update of a frequency in real hertz from the clip's own and the ball's clock, or []."""
    ck = reading.get("clock") or {}
    f = reading.get("freq_clip_hz")
    if not ck.get("ok") or not f or reading.get("freq_unclear"):
        return []
    real = float(f) * float(ck["time_scale"])
    if not lo <= real <= hi or (prior_hz and not 0.33 <= real / prior_hz <= 3.0):
        return []
    return [dict(path=path, value=real, kind="clock_ref", conf=0.45, unit="Hz",
                 note=f"{note_what} {f:.3f} Hz in the clip x the ball's clock {ck['time_scale']:.2f} (its fall, r2 {ck.get('r2')})")]


def _sway_updates(block, reading, ctx):
    ups = []
    sk = block.get("skeleton") or {}
    if not reading.get("ok") or "peak_deg" not in reading:
        return ups
    sh = reading.get("shape") or {}
    if sh.get("mode_exponent") is not None and sh.get("mode_r2", 0) >= 0.8 and sk.get("archetype") == "cantilever":
        ups.append(dict(path=["skeleton", "bend_exponent"], value=float(np.clip(sh["mode_exponent"], 0.6, 3.2)), kind="angle", conf=0.5,
                        note="displacement ~ height^p over the clip's height bands: where along its length it bends (sets the joints' stiffness taper)"))
    cr = reading.get("crown")
    if cr and sk.get("archetype") == "cantilever" and 1.05 <= cr["ratio"] <= 4.0:
        ups.append(dict(path=["skeleton", "crown_over_trunk"], value=float(cr["ratio"]), kind="ratio", conf=0.4,
                        note=f"the crown's sway frequency over the trunk's, both in one clip (bands {cr['trunk_band']} and {cr['crown_band']})"))
    if sk.get("archetype") == "cantilever":
        from pipeline.dynamics.skeleton import frequency_bounds
        lo, hi = frequency_bounds(float(block["size_m"][1]))
        ups += _clock_freq(block, reading, ["skeleton", "freq_hz"], float((sk.get("freq_hz") or {}).get("v") or 0), lo, hi, "its sway at")
    return ups


def _decay_damping(dec: Optional[dict]) -> Optional[float]:
    """A damping ratio from a ring-down: at least three falling peaks (two ratios of successive
    peaks, which no playback speed changes) on a clean exponential."""
    if not dec or not dec.get("damping_ratio") or dec.get("peaks", 0) < 3 or dec.get("r2", 0) < 0.5:
        return None
    z = float(dec["damping_ratio"])
    return z if 0.005 <= z <= 0.9 else None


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
    z = _decay_damping(dec)
    if z is not None:
        ups.append(dict(path=["skeleton", "damping_ratio"], value=z, kind="ratio", conf=0.45,
                        note=f"its ring-down after the gust: {dec.get('peaks')} falling peaks, r2 {dec.get('r2', 0):.2f} (log decrement per cycle, no clock)"))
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


# ── on a plank that tilts ────────────────────────────────────────────────────
#
# One clip in place of a ladder of ramps: a plank pivots about its foot from almost flat to steep
# while a block of the object's material rests on it. The angle at which the block lets go is
# read from the plank's own line in the same frame, so no clock enters: tan of that angle is the
# static friction (mu_s = tan theta at the slip). A block that never lets go bounds it from below.

TILT_START_DEG = 6.0
TILT_SECONDS = 10


def _tilt_plan(block, ctx):
    s = shots.studio((1024, 576), span_m=2.6, ground_share=0.10)
    shots.add_plank(s, TILT_START_DEG, length_m=3.0, foot_x_share=0.86)
    r = ctx["render"]
    h = float(r["height_units"]) * float(ctx["ref_scale"])
    side = float(np.clip(h, 0.2, 0.32))
    shots.add_block(s, on_ramp=True, side_m=side, along_m=0.35)
    nm = name_of(block); mat = str((block.get("material") or {}).get("v") or "") or f"the same material as a {nm}"
    prompt = (f"Side view. A long plank with a rough grey concrete top and blue painted sides lies almost flat, its right end resting on the floor. "
              f"An orange block made of {mat} sits on the concrete near the plank's raised left end. Over ten seconds a thin cable slowly and "
              f"steadily lifts the left end, so the plank pivots about its right end and gets steeper and steeper, from almost flat to very steep. "
              f"The block stays where it is while the slope is gentle; once the slope is too steep for {mat} on concrete it starts to slide down "
              f"the plank, exactly as a real block of {mat} would.")
    return dict(shot=s, prompt=prompt, seconds=TILT_SECONDS,
                meta=dict(start_deg=TILT_START_DEG, side_m=side, stand_in="a block of the object's material (a model of the object would roll or topple)"))


def _plank_line(frame, colour, area0: float):
    """The plank's slope (degrees, rising to the left), its foot (the lower right end) and its unit axis
    down the slope, from the largest patch of its side colour; None when it is not there."""
    import cv2
    m = measure.colour_mask(frame, colour, 0.12).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if stats[i, cv2.CC_STAT_AREA] < 0.3 * area0:
        return None
    ys, xs = np.nonzero(lab == i)
    p = np.c_[xs, ys].astype(np.float64); c = p.mean(axis=0)
    w, v = np.linalg.eigh(np.cov((p - c).T))
    u = v[:, 1]
    if u[0] < 0:
        u = -u                                        # down the slope: to the right (and down, image y grows downward)
    proj = (p - c) @ u
    foot = c + u * proj.max()
    return dict(angle=float(math.degrees(math.atan2(u[1], u[0]))), foot=foot, u=u, area=float(len(xs)),
                long=float(np.ptp(proj)), wide=float(2.0 * math.sqrt(max(w[0], 0.0)) * 2.0))


def _tilt_read(block, plan, video, ctx):
    s = plan["shot"]; pk = s["markers"]["plank"]; mk = s["markers"]["block"]
    frames = measure.decode(Path(video), s["size"])
    T = len(frames); fps = float(ctx["fps"]); ppm = s["px_per_m"]
    side_px = mk["side_m"] * ppm
    area0 = float(measure.colour_mask(s["image"], pk["colour"], 0.12).sum())
    lines = [_plank_line(f, pk["colour"], area0) for f in frames]
    seen_p = float(np.mean([ln is not None for ln in lines]))
    tr = measure.follow_colour(frames, mk["colour"], mk["centre_px"], 0.5 * side_px)
    out = dict(ok=False, why=None, plank_seen=round(seen_p, 3), block_seen=round(tr["seen"], 3), frames=T)
    if seen_p < 0.85:
        out["why"] = f"the plank is lost in {1 - seen_p:.0%} of the frames"; return out
    ang = np.array([ln["angle"] if ln else np.nan for ln in lines])
    ang = measure.fill(ang)
    from scipy.ndimage import median_filter
    ang_s = median_filter(ang, size=5, mode="nearest")
    x, y = tr["x"], tr["y"]
    along = np.full(T, np.nan); off = np.full(T, np.nan)
    for t, ln in enumerate(lines):
        if ln is None or not np.isfinite(x[t]):
            continue
        d = ln["foot"] - np.array([x[t], y[t]])
        along[t] = float(d @ ln["u"])                                  # how far up the plank from its foot
        off[t] = float(abs(d[0] * ln["u"][1] - d[1] * ln["u"][0]))     # how far off the plank's line
    k0 = min(max(int(0.15 * fps), 2), T - 1); k1 = min(k0 + max(int(0.4 * fps), 4), T)
    a_start = float(np.nanmedian(ang_s[k0:k1])); a_max = float(np.nanmax(ang_s))
    s0 = float(np.nanmedian(along[k0:k1])) if np.isfinite(along[k0:k1]).any() else np.nan
    out.update(angle_start=round(a_start, 1), angle_max=round(a_max, 1), along_start_m=round(s0 / ppm, 3) if np.isfinite(s0) else None,
               track=dict(angle=[round(float(v), 2) for v in ang_s], along_m=[round(float(v) / ppm, 3) if np.isfinite(v) else None for v in along],
                          off_m=[round(float(v) / ppm, 3) if np.isfinite(v) else None for v in off]))
    if not np.isfinite(s0):
        out["why"] = "the block is not on the plank at the start"; return out
    if a_max - a_start < 12.0:
        out["why"] = f"the plank tilts only {a_max - a_start:.0f} deg (from {a_start:.0f})"; return out
    thr = 0.3 * side_px
    onset = None
    for t in range(k0, T):
        lost_after = not np.isfinite(along[t]) and t > k1 and np.isfinite(along[max(t - 3, 0):t]).sum() >= 2 \
            and float(np.nanmin(along[max(t - 3, 0):t])) < s0 - thr          # it ran off the plank's foot between frames
        if lost_after or (np.isfinite(along[t]) and along[t] < s0 - thr):
            ahead = along[t: min(t + int(0.4 * fps), T)]
            ahead = ahead[np.isfinite(ahead)]
            if lost_after or len(ahead) < 2 or float(ahead[-1]) < along[t] - 0.5 * thr or float(ahead.min()) < s0 - 2.0 * thr:
                back = t                                   # back to where the run down the plank began
                while back > k0 and np.isfinite(along[back - 1]) and np.isfinite(along[back]) and along[back - 1] - along[back] > 0.004 * ppm:
                    back -= 1
                onset = back
                break
    pre = slice(k0, onset if onset is not None else T)
    if onset is not None and onset - k0 < int(0.5 * fps):
        out.update(ok=False, why=f"the block slides at once ({(onset - k0) / fps:.1f} s in, at {ang_s[onset]:.0f} deg)", slides=True)
        return out
    if onset is not None:
        held = along[pre][np.isfinite(along[pre])]
        if len(held) and float(np.abs(held - s0).max()) > thr:
            out["why"] = "the block jumps along the plank before it slides (it is redrawn)"; return out
    ar_all = tr["area"][k0: min((onset if onset is not None else T) + int(0.4 * fps), T)]
    ar_all = ar_all[np.isfinite(ar_all)]
    if len(ar_all) and not (0.5 <= float(np.percentile(ar_all, 5) / ar_all[0]) and float(np.percentile(ar_all, 95) / ar_all[0]) <= 1.8):
        out["why"] = "the block changes size"; return out
    pre_seen = float(np.isfinite(x[pre]).mean()) if (onset or T) > k0 else 0.0
    if pre_seen < 0.8:
        out["why"] = f"the block is lost in {1 - pre_seen:.0%} of the frames before it moves"; return out
    ar = tr["area"][pre]; ar = ar[np.isfinite(ar)]
    if len(ar) and not (0.5 <= float(np.percentile(ar, 5) / ar[0]) and float(np.percentile(ar, 95) / ar[0]) <= 1.8):
        out["why"] = "the block changes size"; return out
    if float(np.nanmax(off[pre])) > 1.2 * side_px + pk["thick_m"] * ppm:
        out["why"] = "the block leaves the plank's line before it slides (it is lifted or redrawn)"; return out
    seg = ang_s[pre]
    if len(seg) >= 8:
        from scipy.stats import spearmanr
        rho = float(spearmanr(np.arange(len(seg)), seg).correlation)
        out["tilt_rank"] = round(rho, 3)
        if not rho >= 0.6:
            out["why"] = f"the plank does not tilt steadily before the block moves (rank {rho:.2f})"; return out
    if onset is None:
        out.update(ok=True, slides=False, angle_deg=round(a_max, 1), tan_theta=round(math.tan(math.radians(a_max)), 3))
        return out
    a_on = float(np.nanmedian(ang_s[max(onset - 2, 0): onset + 1]))
    after = off[onset: min(onset + int(0.8 * fps), T)]
    tumbles = bool(np.isfinite(after).any() and float(np.nanmax(after)) > 1.5 * side_px)
    out.update(ok=True, slides=True, onset_frame=int(onset), onset_s=round(onset / fps, 2), angle_deg=round(a_on, 1),
               tan_theta=round(math.tan(math.radians(a_on)), 3), tumbles=tumbles)
    return out


def _tilt_updates(block, reading, ctx):
    if not reading.get("ok"):
        return []
    t = float(reading["tan_theta"]); a = reading["angle_deg"]
    if not reading.get("slides"):
        return [dict(path=["friction", "static"], value=t, kind="threshold", conf=0.3, bound="min",
                     note=f"it still holds when the plank reaches {a:.0f} deg: static friction is at least tan = {t}")]
    if reading.get("tumbles") and a >= 40.0:
        return [dict(path=["friction", "static"], value=t, kind="threshold", conf=0.3, bound="min",
                     note=f"it tips over rather than slides at {a:.0f} deg: static friction is at least tan = {t}")]
    return [dict(path=["friction", "static"], value=float(np.clip(t, 0.05, 1.5)), kind="angle", conf=0.45,
                 note=f"it lets go when the plank reaches {a:.0f} deg (from {reading['angle_start']:.0f}, {reading['onset_s']} s in): mu_s = tan = {t}")]


def _tilt_sheet(reading, video, size):
    """The plank's angle and the block's place on it over the clip, for the review."""
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    tk = reading.get("track") or {}
    fig, ax = plt.subplots(figsize=(size[0] / 100, 1.8), dpi=100)
    ax.plot(tk.get("angle") or [], color="tab:blue", lw=1.2)
    ax2 = ax.twinx()
    ax2.plot([v if v is not None else np.nan for v in tk.get("along_m") or []], color="tab:orange", lw=1.2)
    if reading.get("onset_frame") is not None:
        ax.axvline(reading["onset_frame"], color="k", ls="--", lw=0.8)
    ax.set_title(f"measured: plank angle (blue, deg) {reading.get('angle_start')} -> {reading.get('angle_max')}; block up the plank (orange, m); "
                 + (f"lets go at {reading.get('angle_deg')} deg (frame {reading.get('onset_frame')})" if reading.get("slides") else "never lets go"), fontsize=7)
    ax.tick_params(labelsize=6); ax2.tick_params(labelsize=6); ax.set_xlabel("frame", fontsize=6)
    fig.tight_layout(pad=0.3); fig.canvas.draw()
    img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
    plt.close(fig)
    return img


def _tilt_combine(block, results, ctx):
    """The takes together: the median slip angle of the takes the review trusts; a take that never let go is only a floor."""
    from physics.probes.agent import allowed
    slips, floors = [], []
    for r in results:
        reply = ((r.get("review") or {}).get("reply")) or {}
        for u in r.get("updates") or []:
            if u["path"] != ["friction", "static"] or not allowed(u, reply):
                continue
            (floors if u.get("bound") == "min" else slips).append(float(u["value"]))
    if slips:
        v = float(np.median(slips))
        if floors and max(floors) > v * 1.15:
            return []                                  # one take held past where another let go: they disagree
        spread = float(np.ptp(slips)) if len(slips) > 1 else None
        conf = 0.55 if spread is not None and spread <= 0.15 else (0.35 if spread is not None else 0.45)
        return [dict(path=["friction", "static"], value=v, kind="angle", conf=conf,
                     note=f"the median of {len(slips)} take(s) letting go on a tilting plank: tan = {[round(x, 3) for x in slips]}")]
    if floors:
        return [dict(path=["friction", "static"], value=max(floors), kind="threshold", conf=0.3, bound="min",
                     note=f"no take let go: static friction is at least {max(floors):.3f}")]
    return []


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
    if _clocked(ctx) and r.get("water_row") is not None:
        r = add_drop_clock(r, ctx["ref_scale"], ground_row=int(r["water_row"]))
    if r.get("dclock"):
        prompt += " At the same moment a small red ball is let go from rest beside it and falls freely into the water."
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
        out["freq_clip_hz"] = b.get("freq_clip_hz")
        if not b.get("ok"):
            out.update(ok=False, why=b.get("why"))
    elif out["ok"]:
        out.update(ok=False, why="the clip measurement gives no heave series")
    ck = _clock_reading(plan, video, ctx)
    if ck is not None:
        out["clock"] = ck
    return out


def _bob_updates(block, reading, ctx):
    ups = []
    b = reading.get("bob") or {}
    if not reading.get("ok") or not b.get("ok"):
        return ups
    z = b.get("damping_ratio")
    if z is not None and b.get("left_after_one_cycle") is not None and 0.02 <= float(z) <= 0.9:
        ups.append(dict(path=["buoyancy", "damping_ratio"], value=float(z), kind="ratio", conf=0.45,
                        note=f"{b['left_after_one_cycle']:.2f} of the heave left after one cycle (successive extremes, no clock)"))
    prior = float(((block.get("buoyancy") or {}).get("heave_hz") or {}).get("v") or 0)
    if prior:
        ups += _clock_freq(block, reading, ["buoyancy", "heave_hz"], prior, 0.02, 5.0, "it bobs at")
    if ctx.get("time_scale") and b.get("freq_clip_hz") and not (reading.get("clock") or {}).get("ok"):
        f = b["freq_clip_hz"] * ctx["time_scale"]
        if prior and 0.5 <= f / prior <= 2.0:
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


# ── a plant in a rising gale: does it snap, go over, or only bend ────────────

# Told only that the wind is too strong, the video model bends every plant and lets it up again, so the
# prompt has to say that it fails. It names both ways, in an order that turns with the seed, and the clip
# chooses; a prompt that names only one is no evidence for how often it ends that way.
SNAPS = re.compile(r"\b(snap|break|broke|crack|sever|detach)", re.I)
TIPS = re.compile(r"\b(uproot|toppl|tips? over|roots? (tear|give|let|lift|pull)|(over|out) (at|from|by) the roots?)", re.I)


def one_sided(prompt: str) -> bool:
    return bool(SNAPS.search(prompt)) != bool(TIPS.search(prompt))


def plant_name(block: dict) -> str:
    sp = ((block.get("failure") or {}).get("species") or {}).get("v")
    return str(sp or name_of(block)).split(";")[0].split(" / ")[0].strip().rstrip(".,").lower() or name_of(block)


def _gale_plan(block, ctx):
    r = ctx["render"]
    if ctx.get("path"):                          # room on the lee side for it to lie down in
        from pipeline.dynamics import clip as clip_mod
        r = ctx.setdefault("wide_render", None) or clip_mod.render_asset(Path(ctx["path"]), size=(1024, 640))
        ctx["wide_render"] = r
    nm = plant_name(block)
    stem = "trunk" if blocks_woody(block) else "stem"
    ways = [f"the {stem} snaps and the broken top is blown away downwind", "the roots give way and the whole plant topples over to the right and lies on the ground"]
    if int(ctx.get("seed") or 0) % 2:
        ways.reverse()
    prompt = (f"A single {nm}, {block['size_m'][1]:.1f} metres tall, rooted in plain flat ground, side view. A violent hurricane wind blows from the left "
              f"and grows stronger every second, far beyond what the plant can withstand. It bends further and further to the right and shakes, and then "
              f"it fails: either {ways[0]}, or {ways[1]}. It is the same plant throughout, with the same leaves and the same size. Only the wind moves it.")
    return dict(shot=dict(image=r["image"], background=r["background"], size=r["size"], render=r), prompt=prompt, meta=dict(rising=True, plant=nm))


def _gale_read(block, plan, video, ctx):
    r = plan["shot"]["render"]
    frames = measure.decode(Path(video), plan["shot"]["size"])
    st = measure.standing(frames, r["mask"], r["base_px"])
    out = measure.failure(st)
    return {k: v for k, v in dict(out, redrawn=[round(st["h0_vs_drawn"], 2), round(st["a0_vs_drawn"], 2)]).items() if v is not None or k == "why"}


def _gale_updates(block, reading, ctx):
    if not reading.get("ok"):
        return []
    o = reading["outcome"]
    ups = [dict(path=["failure", "outcome"], value=o, kind="threshold", conf=0.4, apply=False,
                note={"snapped": "its top comes away and a stump stands", "over": "it goes down whole, from the foot", "bent": "it bends and is whole at the end"}[o]
                + ": one vote among the seeds for failure.snap_share")]
    if o == "snapped":
        ups.append(dict(path=["failure", "snap_at"], value=reading["snap_at"], kind="ratio", conf=0.5, note="the stump's height over the plant's"))
        if reading.get("lean_deg") is not None:
            ups.append(dict(path=["failure", "lean_deg"], value=reading["lean_deg"], kind="angle", conf=0.4, unit="deg", note="the furthest it leans before it snaps"))
    return ups


def _against(prompt: str, outcome: str) -> bool:
    """A clip asked for one ending that shows the other (or none) is evidence despite its prompt."""
    named_snap, named_over = bool(SNAPS.search(prompt)), bool(TIPS.search(prompt))
    return (outcome == "snapped" and named_over and not named_snap) or (outcome == "over" and named_snap and not named_over) or outcome == "bent"


def _gale_combine(block, results, ctx):
    """The seeds of one plant together. Only clips the review accepted count, each only for the
    kinds of reading the review trusts; a clip whose prompt named one ending only has no vote."""
    from physics.probes.agent import allowed
    votes, at, lean = [], [], []
    for r in results:
        reply = ((r.get("review") or {}).get("reply")) or {}
        for u in r.get("updates") or []:
            if not allowed(u, reply):
                continue
            leaf = u["path"][-1]
            if leaf == "outcome" and (not one_sided(r["prompt"]) or _against(r["prompt"], u["value"])):
                votes.append(u["value"])
            elif leaf == "snap_at":
                at.append(float(u["value"]))
            elif leaf == "lean_deg":
                lean.append(float(u["value"]))
    ups = []
    failed = [v for v in votes if v in ("snapped", "over")]
    if len(failed) >= 3:                         # fewer say nothing about a share
        n, k = len(failed), failed.count("snapped")
        held = float(block["failure"]["snap_share"]["v"])
        ups.append(dict(path=["failure", "snap_share"], value=(k + 2.0 * held) / (n + 2.0), kind="threshold", conf=min(0.3 + 0.05 * n, 0.6),
                        note=f"{k} of {n} accepted clips that failed snapped, weighed with the earlier estimate {held:g} as two more"))
    if at:
        spread = max(at) - min(at)
        ups.append(dict(path=["failure", "snap_at"], value=float(np.median(at)), kind="ratio", conf=0.6 if len(at) >= 2 and spread < 0.15 else 0.5,
                        note=f"the stump's height over the plant's, median of {len(at)} clip(s)" + (f", {min(at):.2f}-{max(at):.2f}" if len(at) > 1 else "")))
    if lean:
        ups.append(dict(path=["failure", "lean_deg"], value=float(np.median(lean)), kind="angle", conf=0.4, unit="deg",
                        note=f"the furthest it leans before it snaps, median of {len(lean)} clip(s); clips exaggerate, so a limit"))
    return ups


# ── a wind ladder: the same plant from a light breeze to a gale (sweep.py) ────

def _sweep_plan(block, ctx):
    from physics.probes import sweep
    if ctx.get("sweep_render") is None and ctx.get("path"):
        sweep.sweep_render(ctx)
    ctx.setdefault("sweep_render", ctx["render"])
    return sweep.plan_step(block, ctx, sweep.REF_MS)


def _sweep_runner(block, ctx, clips, out_dir, seeds=(0, 1), **kw):
    from physics.probes import sweep
    return sweep.run(block, ctx, clips, out_dir, seeds=seeds, **kw)


def _ramp_plan(block, ctx):
    from physics.probes import ramp, sweep
    if ctx.get("sweep_render") is None and ctx.get("path"):
        sweep.sweep_render(ctx)
    ctx.setdefault("sweep_render", ctx["render"])
    return ramp.plan_ramp(block, ctx)


def _ramp_runner(block, ctx, clips, out_dir, seeds=(0, 1), **kw):
    from physics.probes import ramp
    return ramp.run(block, ctx, clips, out_dir, seeds=seeds, **kw)


# ── a clock in frame: a ball let go beside the object ────────────────────────
#
# A clip has no clock of its own, but a ball let go from rest falls on a parabola whose real
# duration is known (t = sqrt(2 h / g)). Drawn beside the object in the same first frame, its fall
# gives that clip's time scale; a period the object shows in the same clip divided by it is a
# ratio of two durations in one clip, which the clip's playback speed cannot change. A clip whose
# ball does not fall like a ball gives no clock, and nothing in seconds is read from it.

CLOCK_COLOUR = shots.CLOCK
CLOCK_WORDS = " At the same moment a small red ball is let go from rest beside it and falls freely to the floor."


def add_drop_clock(render: dict, ref_scale: float, ground_row: Optional[int] = None) -> dict:
    """A copy of a render (pipeline/dynamics/clip.render_asset, or anything with image, mask,
    background, size, px_per_unit, base_px) with a red ball held at rest in the air on the side
    with more room. Adds "dclock" (where it is, its drop) and widens "ignore" (the columns a
    measurement of the object must leave out)."""
    import cv2
    W, H = render["size"]
    ppm = float(render["px_per_unit"]) / max(float(ref_scale), 1e-9)
    gr = int(ground_row if ground_row is not None else render.get("water_row") or render["base_px"][1])
    cols = np.nonzero(render["mask"].any(axis=0))[0]
    left, right = int(cols.min()), int(W - 1 - cols.max())
    r_px = float(np.clip(0.022 * H, 8.0, 22.0))
    if max(left, right) < 5.0 * r_px:
        return dict(render)                      # no room beside it: a ball there would land on the object, so no clock
    x = 0.5 * left if left >= right else W - 0.5 * right
    x = float(np.clip(x, r_px + 2, W - r_px - 3))
    top = 0.10 * H
    cy = top + r_px
    height_m = (gr - cy - r_px) / ppm
    img = render["image"].copy()
    cv2.circle(img, (int(round(x)), int(round(cy))), int(round(r_px)), CLOCK_COLOUR, -1, cv2.LINE_AA)
    band = np.zeros((H, W), bool)
    band[:, max(int(x - 2.2 * r_px), 0): min(int(x + 2.2 * r_px) + 1, W)] = True
    zone = cv2.dilate(render["mask"].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    band &= ~zone
    ign = band if render.get("ignore") is None else (render["ignore"] | band)
    return dict(render, image=img, ignore=ign, dclock=dict(x_px=x, centre_px=(x, cy), radius_px=r_px, height_m=float(height_m), ground_row=gr, object_zone=zone,
                                                          px_per_m=ppm, band=band, real_fall_s=float(math.sqrt(2 * max(height_m, 1e-6) / fits.G))))


def read_drop_clock(frames: np.ndarray, dclock: dict, fps: float) -> dict:
    """The ball's fall in the clip: {"ok", "why", "time_scale" (clip s per real s), "r2", "seen"}."""
    # anywhere in frame but where the object was drawn: a ball that drifts out of its column is
    # still seen, and then refused for drifting (a ball let go from rest falls straight down)
    keep = ~dclock["object_zone"] if dclock.get("object_zone") is not None else dclock["band"]
    ys = np.full(len(frames), np.nan); xs = np.full(len(frames), np.nan)
    for t, f in enumerate(frames):
        red = measure.colour_mask(f, CLOCK_COLOUR) & keep
        yy, xx = np.nonzero(red)
        if len(yy) >= max(0.25 * math.pi * dclock["radius_px"] ** 2, 12):
            ys[t] = yy.mean(); xs[t] = xx.mean()
    seen = float(np.isfinite(ys).mean())
    out = dict(ok=False, why=None, seen=round(seen, 3), drop_m=round(dclock["height_m"], 3))
    fin = np.isfinite(xs)
    if fin.sum() >= 3:
        drift = float(np.nanmax(np.abs(xs[fin] - xs[fin][0])))
        out["drift_px"] = round(drift, 1)
        if drift > max(0.15 * dclock["height_m"] * dclock["px_per_m"], 3.0 * dclock["radius_px"]):
            out["why"] = f"the ball drifts {drift:.0f} px sideways: it is not falling freely"; return out
    # the ball may roll away or sink after it lands: only its flight matters
    first = int(np.argmax(np.isfinite(ys))) if np.isfinite(ys).any() else 0
    if seen < 0.3 or not np.isfinite(ys[:max(first + 1, 3)]).any():
        out["why"] = "the ball is not in the clip"; return out
    y = measure.fill(ys)
    ff = fits.free_fall(y, fps, dclock["px_per_m"], dclock["ground_row"], dclock["radius_px"])
    out.update({k: ff.get(k) for k in ("r2", "g_clip", "release_frame", "land_frame", "time_scale_if_trusted")})
    if not ff.get("ok"):
        out["why"] = "the ball does not fall like a ball: " + str(ff.get("why")); return out
    if not 0.25 <= ff["time_scale"] <= 8.0:
        out["why"] = f"a time scale of {ff['time_scale']:.2f} is not a playback speed"; return out
    out.update(ok=True, time_scale=ff["time_scale"])
    return out


def _clocked(ctx) -> bool:
    return bool(ctx.get("clock", True))


# ── how deep it floats: its mass, by Archimedes ──────────────────────────────
#
# Set down on calm water, a floating thing settles where the water it pushes aside weighs what it
# weighs. How deep it sits is a length over a length in one frame, so the clip's speed does not
# enter; the hull's own mesh turns that depth into a volume, and the volume into a mass. A video
# model tends to leave a thing where the first frame drew it, so the probe draws it twice: riding
# high (even seeds) and sunk deep (odd seeds). Only where the two end up at the same depth is that
# depth the clip's own, not the drawing's.

FLOAT_STARTS = (0.06, 0.60)            # share of its height under water in the first frame: high, deep


def _float_render(block, ctx):
    from pipeline.dynamics import clip as clip_mod
    if ctx.get("dry_render") is None:
        ctx["dry_render"] = clip_mod.render_asset(Path(ctx["path"]), floating=False, size=(1024, 640))
    if ctx.get("hull") is None:
        from physics.probes import hull
        ctx["hull"] = hull.profile(Path(ctx["path"]))
    return ctx["dry_render"]


def _float_compose(r: dict, start: float) -> dict:
    from pipeline.dynamics.clip import WATER
    W, H = r["size"]
    mask = r["mask"]
    rows = np.nonzero(mask.any(axis=1))[0]
    top, base = int(rows.min()), int(rows.max())
    h_px = float(base - top + 1)
    water_row = int(round(base - start * h_px))
    bg = r["background"].copy(); bg[water_row:] = WATER
    img = r["image"].copy()
    img[~mask] = bg[~mask]
    sub = np.zeros_like(mask); sub[water_row:] = True
    img[sub & mask] = (0.35 * img[sub & mask] + 0.65 * np.array(WATER)).astype(np.uint8)
    return dict(image=img, background=bg, size=r["size"], mask=mask & ~sub, water_row=water_row, h_px=h_px, top_row=top, base_row=base,
                px_per_unit=r["px_per_unit"], base_px=(r["base_px"][0], float(water_row)))


def _float_plan(block, ctx):
    r = _float_render(block, ctx)
    start = FLOAT_STARTS[int(ctx.get("seed") or 0) % 2]
    s = _float_compose(r, start)
    nm = name_of(block)
    prompt = (f"A {nm} has just been lowered onto calm deep water and let go. It sinks or rises until it floats at exactly the depth "
              f"a real {nm} of its weight floats, then rides steadily there, upright. The water stays calm and flat. It keeps its shape and size.")
    return dict(shot=dict(image=s["image"], background=s["background"], size=s["size"], render=s), prompt=prompt,
                meta=dict(start_share=start, water_row=s["water_row"], h_px=s["h_px"]))


def _float_read(block, plan, video, ctx):
    s = plan["shot"]["render"]
    W, H = s["size"]
    frames = measure.decode(Path(video), s["size"])
    wr, h_px = s["water_row"], s["h_px"]
    above = s["mask"].copy()
    cols = np.nonzero(s["mask"].any(axis=0))[0]
    c0, c1 = int(cols.min()), int(cols.max())
    pad = int(0.15 * (c1 - c0 + 1))
    clear = np.ones(W, bool); clear[max(c0 - pad, 0): min(c1 + pad, W - 1) + 1] = False
    if clear.sum() < 0.06 * W:
        clear = np.zeros(W, bool); e = max(int(0.04 * W), 4); clear[:e] = True; clear[-e:] = True
    tops, widths = [], []
    for f in frames:
        bg = np.median(f[:, clear].astype(np.int16), axis=1)          # the frame's own backdrop per row (it gets repainted)
        mk = np.abs(f.astype(np.int16) - bg[:, None, :]).max(axis=2) > 34
        mk[max(wr - 3, 0):] = False                                     # only what stands above the water line
        mk[:, : max(c0 - pad, 0)] = False; mk[:, min(c1 + pad, W - 1) + 1:] = False
        rows = np.nonzero(mk.sum(axis=1) >= max(3, int(0.01 * (c1 - c0))))[0]
        if len(rows) == 0:
            tops.append(np.nan); widths.append(0.0); continue
        tops.append(float(rows.min()))
        cs = np.nonzero(mk.any(axis=0))[0]
        widths.append(float(cs.max() - cs.min() + 1))
    tops = np.asarray(tops); widths = np.asarray(widths)
    out = dict(ok=False, why=None, start_share=plan["meta"]["start_share"])
    n = len(tops); tail = slice(int(0.7 * n), n)
    lost_end = float(np.isnan(tops[tail]).mean())
    if lost_end > 0.6 and np.isfinite(tops[:5]).any():
        out.update(ok=True, outcome="sinks", why=None)
        return out
    if np.isnan(tops).mean() > 0.3:
        out["why"] = "the object is lost above the water"; return out
    w0 = float(np.nanmedian(widths[:4])) or 1.0
    wr_ = np.nanmedian(widths[tail]) / w0
    out["width_ratio"] = round(float(wr_), 3)
    if not 0.75 <= wr_ <= 1.33:
        out["why"] = f"its width changes x{wr_:.2f}: not the same object at the same size"; return out
    share = 1.0 - (wr - tops) / h_px                                   # share of its height under water, per frame
    end = float(np.nanmedian(share[tail]))
    first = float(np.nanmedian(share[:3]))
    out.update(share_first=round(first, 3), share_end=round(end, 3), share_end_spread=round(float(np.nanstd(share[tail])), 3),
               moved=round(end - plan["meta"]["start_share"], 3), outcome="floats")
    if out["share_end_spread"] > 0.06:
        out["why"] = "it does not settle at one depth"; return out
    if end < -0.05:
        out["why"] = "it rises clear of the water"; return out
    out["ok"] = True
    return out


def _float_mass(block, ctx, share: float) -> dict:
    """Mass and waterline area for a draft of `share` of the head model's height."""
    from physics.probes import hull
    prof = ctx["hull"]; ref = float(ctx["ref_scale"])
    v_u, a_u = hull.below(prof, share * prof["height_units"])
    return dict(mass_kg=1000.0 * v_u * ref ** 3, draft_m=share * prof["height_units"] * ref, waterline_area_m2=a_u * ref * ref,
                total_m3=float(prof["volume"][-1]) * ref ** 3, height_m=prof["height_units"] * ref)


def _float_updates(block, reading, ctx):
    if not reading.get("ok"):
        return []
    if reading.get("outcome") == "sinks":
        return [dict(path=["float_outcome"], value="sinks", kind="threshold", conf=0.4, apply=False, note="it goes under: one vote")]
    return [dict(path=["buoyancy", "draft_share"], value=float(reading["share_end"]), kind="ratio", conf=0.35, apply=False,
                 note=f"settled {reading['share_end']:.2f} of its height under water, from {reading['start_share']:.2f} in the first frame: one vote")]


def _float_combine(block, results, ctx):
    """High starts and deep starts together. A clip that stayed where it was drawn carries no
    evidence; where clips from both starts moved and end within 0.1 of each other, their depth
    is the clip's, and the hull turns it into a mass."""
    from physics.probes.agent import allowed
    high, deep, sinks = [], [], 0
    for r in results:
        reply = ((r.get("review") or {}).get("reply")) or {}
        rd = r.get("reading") or {}
        for u in r.get("updates") or []:
            if not allowed(u, reply):
                continue
            if u["path"][-1] == "float_outcome":
                sinks += 1
            elif u["path"][-1] == "draft_share" and abs(float(rd.get("moved") or 0)) >= 0.03:
                (high if rd.get("start_share", 0) < 0.3 else deep).append(float(u["value"]))
    ups = []
    if sinks >= 2 and not high and not deep:
        m = float((ctx.get("hull") and _float_mass(block, ctx, 1.0)["total_m3"] * 1000.0) or 0)
        if m > 0:
            ups.append(dict(path=["mass_kg"], value=m, kind="threshold", conf=0.4, bound="min", unit="kg", per_size=3, ref_size_y=float(block["size_m"][1]),
                            note=f"it sank in {sinks} clips: heavier than the water its whole hull holds ({m:.4g} kg)"))
        return ups
    if not high and not deep:
        return ups
    both = bool(high) and bool(deep)
    if both and abs(np.median(high) - np.median(deep)) > 0.10:
        return ups                                                  # the clips disagree with each other: no depth
    share = float(np.median(high + deep))
    conf = 0.55 if both else 0.3
    fm = _float_mass(block, ctx, share)
    hy = float(block["size_m"][1])
    note = (f"floats with {share:.2f} of its height under water ({len(high)} clip(s) from high, {len(deep)} from deep"
            + (", agreeing" if both else ", from one side only") + f"): the hull below that holds {fm['mass_kg'] / 1000:.4g} m3 of water")
    ups.append(dict(path=["mass_kg"], value=fm["mass_kg"], kind="ratio", conf=conf, unit="kg", per_size=3, ref_size_y=hy, note=note))
    ups.append(dict(path=["buoyancy", "draft_m"], value=fm["draft_m"], kind="ratio", conf=conf, unit="m", per_size=1, ref_size_y=hy,
                    note=f"{share:.2f} of its {fm['height_m']:.2f} m"))
    if fm["waterline_area_m2"] > 0:
        ups.append(dict(path=["buoyancy", "waterline_area_m2"], value=fm["waterline_area_m2"], kind="ratio", conf=conf, unit="m2", per_size=2, ref_size_y=hy,
                        note="the hull's outline at that depth, from its mesh"))
    return ups


# ── hit by a known ball: its mass against the ball's ─────────────────────────
#
# Momentum across the instant of impact: m_ball (v - v') = m_obj u', with every speed in the same
# clip, so the clip's playback speed divides out. The ball's mass is stated; the object's is not.

STEEL = 7850.0


def _collide_plan(block, ctx):
    r = ctx["render"]
    h = float(r["height_units"]) * float(ctx["ref_scale"])
    m0 = float(block["mass_kg"]["v"])
    mb = float(np.clip(0.5 * m0, 0.5, 400.0))
    d = (6.0 * mb / (math.pi * STEEL)) ** (1.0 / 3.0)
    span = max(1.5 * h, 6.0 * d, 1.0)
    s = shots.studio((1024, 512), span_m=span)
    shots.paste_asset(s, r, ctx["ref_scale"], x_share=0.64)
    d = max(d, 16.0 / s["px_per_m"])
    shots.add_ball(s, 0.0, diameter_m=d, x_share=0.12, colour=shots.BALL, name="ball")
    nm = name_of(block)
    prompt = (f"A heavy solid steel ball weighing {mb:.0f} kilograms rolls fast along the flat floor from the left and hits the {nm} squarely. "
              f"Both move exactly as real objects of their weights would: the ball may stop, slow down or bounce back, and the {nm} may be "
              f"knocked along the floor or barely move. The {nm} keeps its shape.")
    return dict(shot=s, prompt=prompt, meta=dict(ball_kg=mb, ball_d_m=d))


def _speed(x: np.ndarray, a: int, b: int, fps: float) -> Optional[float]:
    a, b = max(a, 0), min(b, len(x) - 1)
    if b - a < 2:
        return None
    t = np.arange(a, b + 1) / fps
    return float(np.polyfit(t, x[a:b + 1], 1)[0])


def _collide_read(block, plan, video, ctx):
    s = plan["shot"]; bm = s["markers"]["ball"]; am = s["markers"]["asset"]
    frames = measure.decode(Path(video), s["size"])
    tb = measure.follow_colour(frames, bm["colour"], bm["centre_px"], bm["radius_px"])
    to = measure.follow_mask(frames, s["background"], am["mask"])
    out = dict(ok=False, why=None, ball_seen=round(tb["seen"], 3), object_seen=round(to["seen"], 3), ball_kg=plan["meta"]["ball_kg"])
    if tb["seen"] < 0.6 or to["seen"] < 0.8:
        out["why"] = "the ball or the object is lost"; return out
    xb, xo = measure.fill(tb["x"]), measure.fill(to["x"])
    cols = np.nonzero(am["mask"].any(axis=0))[0]
    # contact: the ball has closed the gap (allowing for the object moving)
    reach = xb + bm["radius_px"] - (cols.min() + (xo - xo[0]))
    hit = np.nonzero(reach >= -2.0)[0]
    if len(hit) == 0:
        out["why"] = "the ball never reaches the object"; return out
    c = int(hit[0])
    fps = ctx["fps"]
    vb = _speed(xb, c - 8, c - 2, fps); vb2 = _speed(xb, c + 2, c + 8, fps); vo = None
    if c + 3 < len(xo):
        vo = max((_speed(xo, c + 1, c + k, fps) or 0.0) for k in (3, 4, 5, 6))
    out.update(contact_frame=c, v_ball_px=vb, v_ball_after_px=vb2, v_obj_after_px=vo)
    if vb is None or vb <= 0 or vb2 is None or vo is None:
        out["why"] = "too few frames either side of the hit"; return out
    if vb * 4.0 / fps < bm["radius_px"] * 0.2:
        out["why"] = "the ball barely moves before the hit"; return out
    dv = vb - vb2
    if dv <= 0:
        out["why"] = "the ball does not slow at the hit"; return out
    ratio_floor = 0.03
    if vo < ratio_floor * vb:
        out.update(ok=True, moved=False, mass_ratio_min=round(dv / (ratio_floor * vb), 3))
    else:
        out.update(ok=True, moved=True, mass_ratio=round(dv / vo, 3), restitution=round(float((vo - vb2) / vb), 3))
    return out


def _collide_updates(block, reading, ctx):
    if not reading.get("ok"):
        return []
    mb = float(reading["ball_kg"]); hy = float(block["size_m"][1])
    if reading.get("moved"):
        m = mb * float(reading["mass_ratio"])
        return [dict(path=["mass_kg"], value=m, kind="ratio", conf=0.4, unit="kg", per_size=3, ref_size_y=hy,
                     note=f"a {mb:.0f} kg ball lost {reading['mass_ratio']:.2f} times the object's speed after the hit: m = m_ball (v - v') / u'"),
                dict(path=["collision_restitution"], value=float(reading["restitution"]), kind="ratio", conf=0.3, apply=False,
                     note="steel ball against it: recorded only (its own bounce on the ground is drop_bounce's)")]
    m = mb * float(reading["mass_ratio_min"])
    return [dict(path=["mass_kg"], value=m, kind="threshold", conf=0.35, bound="min", unit="kg", per_size=3, ref_size_y=hy,
                 note=f"a {mb:.0f} kg ball hardly moved it: at least {m:.4g} kg (friction helps hold it, so only a bound)")]


# ── what it sounds like struck: its material, by ear ─────────────────────────
#
# LTX-2 makes sound with its picture. The prompt names the object and the blow, never the material;
# the ringing tells it. Metal rings long with clear tones, glass rings high, wood knocks short and
# low, stone clacks shortest and bright, soft ground thuds dull. Decay times are read from the
# soundtrack, which plays in real time even when the picture does not.

def _sound_plan(block, ctx):
    r = ctx["render"]
    h = float(r["height_units"]) * float(ctx["ref_scale"])
    ys, xs = np.nonzero(r["mask"])
    w = float(xs.max() - xs.min() + 1) / float(r["px_per_unit"]) * float(ctx["ref_scale"]) if len(xs) else h
    W, H = 768, 640
    # the whole object in frame, with room for the hammer: its height or its width, whichever is tighter
    span = max(1.6 * h, 1.35 * w * (H * 0.9) / W, 0.8)
    s = shots.studio((W, H), span_m=span)
    shots.paste_asset(s, r, ctx["ref_scale"], x_share=0.5)
    nm = name_of(block)
    prompt = (f"The camera does not move. A small steel hammer strikes the {nm} firmly four times, with a full second of silence between the blows. "
              f"Audio: only the sound of each blow on the {nm} and how it rings or dies away; no music, no voices.")
    return dict(shot=s, prompt=prompt, meta={})


DULL_TONAL = 0.05                  # under this tonal share a short mid knock names no material


def classify_ring(info: list[dict]) -> dict:
    """The acoustic class from per-blow measurements ({"ring_s", "centroid_hz", "tonal", "over_floor_db"})."""
    if not info:
        return dict(cls=None, why="no blow heard")
    ring = float(np.median([i["ring_s"] for i in info])); cen = float(np.median([i["centroid_hz"] for i in info]))
    ton = float(np.median([i["tonal"] for i in info])); loud = float(np.median([i["over_floor_db"] for i in info]))
    out = dict(ring_s=round(ring, 3), centroid_hz=round(cen), tonal=round(ton, 3), over_floor_db=round(loud, 1))
    if loud < 15:
        cls = "earth" if cen < 900 else None
    elif ring >= 0.25 and (ton >= 0.15 or ring >= 0.5):
        cls = "glass" if cen >= 4500 and ring < 0.8 else "metal"
    elif ring < 0.12 and cen >= 1500:
        cls = "stone"
    elif ring < 0.25 and 250 <= cen < 2500 and ton >= DULL_TONAL:
        cls = "wood"                       # a hollow knock: short, mid, with some tone to it
    elif ring < 0.25 and 250 <= cen < 2500:
        cls = None                         # a toneless knock: wood, stone on soft ground and earth all sound like this
        out["why"] = "a dull knock without a tone: wood or stone, the ear cannot tell which"
    elif ring < 0.25 and cen < 250:
        cls = "earth"
    else:
        cls = None
    out["cls"] = cls
    if cls is None:
        out.setdefault("why", "the ring fits no class clearly")
    return out


def measure_blows(m: np.ndarray) -> list[dict]:
    """Per blow in a mono soundtrack (soundscape/cut.py's onsets): how long it rings to 30 dB under
    its peak, its spectral centre, its tonal share and how far it stands over the noise."""
    from pipeline.soundscape import cut
    on = cut.onsets(m)
    rate = cut.RATE
    floor = float(np.percentile(cut.db(cut._rms(m, int(0.02 * rate))), 10))
    info = []
    for q, i0 in enumerate(on):
        end = min(i0 + int(1.5 * rate), on[q + 1] - int(0.01 * rate) if q + 1 < len(on) else len(m))
        seg = m[i0:end]
        if len(seg) < int(0.05 * rate):
            continue
        w = int(0.005 * rate)
        e = cut.db(cut._rms(seg, w)); p = int(np.argmax(e))
        below = np.nonzero(e[p:] < max(e[p] - 30.0, floor + 3.0))[0]
        ring = (int(below[0]) if len(below) else len(e) - p) * w / rate
        info.append(dict(at_s=round(i0 / rate, 2), ring_s=round(ring, 3), centroid_hz=round(cut.centroid(seg)),
                         tonal=round(cut.tonal_share(seg) if len(seg) > 4096 else 0.0, 3), over_floor_db=round(float(e[p] - floor), 1)))
    return info


def _sound_read(block, plan, video, ctx):
    from pipeline.soundscape import cut
    from pipeline.soundscape.generator import read_audio
    x = read_audio(Path(video))
    out = dict(ok=False, why=None)
    if x is None:
        out["why"] = "the clip has no sound"; return out
    m = cut.mono(cut._clean(x))
    if cut.clipped(x) > 5e-4:
        out["why"] = "the sound is clipped"; return out
    info = measure_blows(m)
    out["blows"] = info
    if len(info) < 2:
        out["why"] = f"{len(info)} blow(s) heard: too few"; return out
    c = classify_ring(info)
    out.update(c)
    out["ok"] = c.get("cls") is not None
    if not out["ok"]:
        out["why"] = c.get("why")
    return out


def _sound_updates(block, reading, ctx):
    if not reading.get("ok"):
        return []
    from pipeline.soundscape.materials import acoustic_class
    cls = reading["cls"]
    # source "audio": read from the soundtrack alone, so a picture that redrew the object does not block it (agent.allowed)
    ups = [dict(path=["acoustic"], value=cls, kind="threshold", conf=0.5, source="audio",
                note=f"struck, it rings {reading['ring_s']:.2f} s to -30 dB, centred at {reading['centroid_hz']} Hz, tonal share {reading['tonal']}")]
    cur = str((block.get("material") or {}).get("v") or "")
    if acoustic_class(cur) != cls:
        ups.append(dict(path=["material"], value=f"{cls} (heard)", kind="threshold", conf=0.45, source="audio",
                        note=f"the agent's {cur!r} sounds like {acoustic_class(cur)}; struck, it sounds like {cls}"))
    return ups


def _sound_sheet(reading, video, size):
    """A spectrogram of the soundtrack, for the review (it cannot hear)."""
    from PIL import Image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pipeline.soundscape.generator import read_audio
    x = read_audio(Path(video))
    fig, ax = plt.subplots(figsize=(size[0] / 100, 1.6), dpi=100)
    if x is not None:
        ax.specgram(x.mean(1), NFFT=1024, Fs=48000, noverlap=768, cmap="magma")
        ax.set_ylim(0, 12000)
    ax.set_title("soundtrack: spectrogram (Hz over s); blows measured: " + ", ".join(f"{b['at_s']}s ring {b['ring_s']}s" for b in (reading.get("blows") or [])[:6]), fontsize=7)
    ax.tick_params(labelsize=6)
    fig.tight_layout(pad=0.3)
    fig.canvas.draw()
    img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert("RGB")
    plt.close(fig)
    return img


PROBES: dict[str, Probe] = {p.name: p for p in [
    Probe("sway_steady", "How does it lean and where does it bend in a steady breeze?", ("skeleton",), _sway_plan(False), _sway_read, _sway_updates),
    Probe("gust_response", "How far does a gust push it, and how does it come back?", ("skeleton",), _sway_plan(True), _sway_read, _gust_updates),
    Probe("drop_bounce", "Dropped on hard ground, how much does it bounce?", ("rigid",), _drop_plan, _drop_read, _drop_updates, retry_rewords=False),
    Probe("slide_slope", "Does it slide on a slope a little steeper than its friction allows, and how readily?", ("rigid",), _slide_plan, _slide_read, _slide_updates),
    Probe("slide_tilt", "On a plank that tilts steadily steeper, at what slope does a block of its material let go?", ("rigid", "static"),
          _tilt_plan, _tilt_read, _tilt_updates, combine=_tilt_combine, sheet_extra=_tilt_sheet, seeds=2, retry_rewords=False),
    Probe("fall_drag", "In a long fall, does the air slow it to a steady speed?", ("rigid",), _fall_plan, _fall_read, _fall_updates),
    Probe("float_bob", "After a wave passes, how does it bob and settle?", ("floating",), _bob_plan, _bob_read, _bob_updates),
    Probe("float_depth", "Set down on calm water, how deep does it float?", ("floating",), _float_plan, _float_read, _float_updates,
          combine=_float_combine, seeds=2, retry_rewords=False),
    Probe("collide_reference", "Hit by a heavy ball of known mass, how much does it move?", ("rigid",), _collide_plan, _collide_read, _collide_updates),
    Probe("impact_sound", "Struck with a hammer, what does it sound like it is made of?", ("rigid", "floating", "static"), _sound_plan, _sound_read, _sound_updates,
          sheet_extra=_sound_sheet, needs_mass=False),
    Probe("gale_failure", "In a gale that keeps rising, does it snap (and where), go over at the root, or only bend?", ("skeleton",),
          _gale_plan, _gale_read, _gale_updates, combine=_gale_combine, seeds=3),
    Probe("swing", "Pulled aside and let go, how does it swing and die away?", ("skeleton",), _swing_plan, _swing_read, _swing_updates),
    Probe("wind_sweep", "How does its lean grow with the wind, from a light breeze to a gale?", ("skeleton",), _sweep_plan, None, None,
          runner=_sweep_runner, seeds=2, plants_only=True),
    # one clip in a wind rising from calm to a gale, its time read as wind speed (probes/ramp.py); asked for by name, not by default
    Probe("wind_ramp", "As the wind rises from calm to a gale, how does its lean grow?", ("skeleton",), _ramp_plan, None, None,
          runner=_ramp_runner, seeds=2, plants_only=True),
]}
# what to ask of an object by its kind, whatever the agent posed (its questions come first). Every
# reading here is free of the clip's speed or carries its own clock.
DEFAULT_BY_KIND = {"skeleton": ["wind_sweep", "gust_response", "gale_failure"], "rigid": ["drop_bounce", "slide_tilt", "collide_reference", "impact_sound"],
                   "floating": ["float_depth", "float_bob", "impact_sound"], "static": ["impact_sound"]}
