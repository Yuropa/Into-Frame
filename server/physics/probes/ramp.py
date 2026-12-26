"""A rising-wind ramp: one clip of a plant in a wind that grows steadily from calm to a gale, read over time.

The wind sweep (sweep.py) asks for a clip per wind strength, and a video model redraws the plant between them
(a bigger crown at one rung, a darker one at the next), so the rungs are not one plant. Here one clip carries the
whole ladder: the same plant, the same drawing, the wind rising through it. The prompt states the schedule (calm
for the first second, then rising steadily to a gale at the end), clip time is mapped to wind speed with it, and
the clip is cut into wind-speed bins that the sweep's own fit and validity rules read as rungs.

    wind_at(t, duration)              the prompted schedule: m/s at the plant at clip time t
    bins_for(n, fps)                  the wind-speed bins (BIN_EDGES) as frame ranges of a clip of n frames
    plan_ramp(block, ctx, style)      the first frame (the sweep's: the anchored calm frame where there is one) and the prompt;
                                      style "words" names the wind's stages by Beaufort's words, "numbers" by speeds
    read_ramp(render, video, fps)     lean, sway, debris and motion per bin; the opening re-draw skipped, only the rooted
                                      main part read; and the schedule check: does the motion (frame-to-frame change of the
                                      silhouette) and the shedding rise too, and does it start when the prompt said
    run(block, ctx, clips, ...)       the takes on one object, one agent review per take, the fit, the updates

The mapping from time to wind is the weak point: nothing in the clip says how hard it blows. Two checks that do not use
the lean stand against it. The plant's motion (how much its silhouette changes from frame to frame) and its shedding
should grow along the clip; and the motion should start to rise soon after the calm opening the prompt asked for. A
take where neither grows, or the motion starts only after the wind should have passed half a gale, is not read.

Every reading is a pose, a ratio of poses or a count, so the clip's speed does not enter; the schedule is a share of
the clip's own length.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from physics.probes import measure, sweep

SECONDS = 10                                  # the clip asked for (the paid API takes 3 to 15 s)
CALM_S = 1.0                                  # calm for the first second
TOP_MS = 20.0                                 # a gale at the very end
BIN_EDGES = (1.0, 3.0, 5.5, 8.5, 12.0, 16.0, 20.0)   # m/s: six rungs, light air to gale
ZERO_MS = 3.0                                 # the settled frames below this give the plant's own upright pose
MIN_BIN_S = 0.4                               # a bin with less settled clip than this is not read
ONSET_MAX_MS = 11.0                           # the motion must have begun rising before the wind reaches this (over half a gale: late)
ONSET_SHARE = 0.15                            # the onset: where the motion has climbed this share of the way from its calm level to its top
RISE_RHO = 0.5                                # the motion or the shedding must rise with the mapped wind at least this well
STYLES = ("words", "numbers")
# a crown redrawn partway through (fuller, sparser) on the same trunk is still the same plant: it is read across, with less
# weight, when its height holds and its trunk stays where it was, as wide, and single. A redraw that changes the height,
# moves the trunk or adds a second one is another plant and is not read.
REDRAW_HEIGHT = (0.82, 1.18)                  # the bin's height against the settled plant's
REDRAW_TRUNK_SHIFT = (0.025, 0.75)            # the trunk's centre may move this share of the drawn height, or of its own width (the larger)
REDRAW_TRUNK_WIDTH = (0.6, 1.6)               # the trunk's width against the settled one
SAME_CROWN = (0.7, 1.35)                      # a bin whose area is outside this (against the settled plant's) is a redrawn crown
REDRAWN_WEIGHT = 0.5                          # its weight in the fit
# the redraw itself: where the area steps by more than STEP_AREA within +-STEP_WIN_S, the frames are not read (the drawing is
# changing under them), and the pose is re-zeroed across it by its step (the lean just after it less the lean just before):
# the new drawing's own asymmetry is not the wind's. That step also holds whatever the wind added while it lasted, so a redraw
# that lasts while the wind rises more than REDRAW_MAX_MS leaves the pose after it unknown: those bins are not read.
STEP_AREA = 0.08
STEP_WIN_S = 0.25
REDRAW_MAX_MS = 2.5
NO_TEXT = " There is no text, caption, number, label, sign or arrow anywhere in the picture."


def wind_at(t_s, duration_s: float, calm_s: float = CALM_S, top_ms: float = TOP_MS):
    """The prompted schedule: 0 until calm_s, then rising linearly to top_ms at the end of the clip."""
    t = np.asarray(t_s, float)
    return np.clip((t - calm_s) / max(duration_s - calm_s, 1e-6), 0.0, 1.0) * top_ms


def time_at(ms: float, duration_s: float, calm_s: float = CALM_S, top_ms: float = TOP_MS) -> float:
    return calm_s + float(ms) / top_ms * (duration_s - calm_s)


def centre(lo: float, hi: float) -> float:
    return round(0.5 * (lo + hi), 2)


def bins_for(n_frames: int, fps: float, calm_s: float = CALM_S, top_ms: float = TOP_MS, edges=BIN_EDGES) -> list[dict]:
    """[{"ms" (the bin's centre: a linear ramp spends equal time at every speed in it), "lo", "hi", "frames" (indices)}],
    the clip's duration taken as n_frames / fps: the schedule is a share of the clip, whatever length came back."""
    dur = n_frames / fps
    v = wind_at(np.arange(n_frames) / fps, dur, calm_s, top_ms)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        last = hi >= edges[-1]
        idx = np.nonzero((v >= lo) & ((v <= hi) if last else (v < hi)))[0]
        out.append(dict(ms=centre(lo, hi), lo=float(lo), hi=float(hi), frames=idx))
    return out


def plan_ramp(block: dict, ctx: dict, style: str = "words", seconds: float = SECONDS, calm_s: float = CALM_S, top_ms: float = TOP_MS) -> dict:
    """One clip: the sweep's first frame (ctx["sweep_render"]), the direction stated plainly, and the schedule in words or in
    speeds. The prompt never says how far the plant should lean: that is what is read."""
    from physics.probes.library import TAIL, plant_name
    r = ctx["sweep_render"]
    nm = plant_name(block)
    tall = float(block["size_m"][1])
    if style not in STYLES:
        raise ValueError(f"ramp style {style!r} (one of {STYLES})")
    head = (f"A single {nm}, {tall:.1f} metres tall, rooted in plain flat ground, seen from the side. "
            f"The wind blows from the left side of the picture towards the right side, and only that way, the whole time. ")
    if style == "words":
        sched = (f"For the first second the air is calm. Then the wind rises steadily and without a pause, through a light breeze, "
                 f"a moderate breeze and a strong breeze to a near gale, and it is a full gale at the very end of the clip. ")
    else:
        half = time_at(top_ms / 2, seconds, calm_s, top_ms)
        sched = (f"For the first second the air is calm. Then the wind rises steadily and without a pause, about {top_ms / (seconds - calm_s):.0f} metres "
                 f"per second stronger every second: about {top_ms / 2:.0f} metres per second after {half:.1f} seconds, and a gale of about "
                 f"{top_ms:.0f} metres per second at the very end of the clip. ")
    body = (f"The {nm} moves exactly as a real {nm} of its size would as the wind grows. It is the same {nm} throughout, "
            f"with the same leaves, shape and size. Only the wind moves it.")
    return dict(shot=dict(image=r["image"], background=r["background"], size=r["size"], render=r), prompt=head + sched + body,
                tail=TAIL + NO_TEXT, meta=dict(style=style, seconds=int(seconds), calm_s=calm_s, top_ms=top_ms))


# ── one clip read over time ──────────────────────────────────────────────────

def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    k = max(int(k), 1)
    if len(x) < k:
        return x.copy()
    pad = np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def schedule_check(t_s: np.ndarray, wind: np.ndarray, change: np.ndarray, loose: np.ndarray, s0: int, end: int, fps: float,
                   bins: list[dict], calm_s: float = CALM_S) -> dict:
    """Whether the wind is seen to rise as prompted, from what the lean does not use: the silhouette's frame-to-frame change
    (the plant's motion) and its torn-off leaves (shedding), per bin and over time.
    {"ok", "why", "motion" {bin ms: median change}, "motion_rho", "debris_rho", "onset_s", "onset_ms", "calm_motion", "top_motion"}."""
    out: dict = dict(ok=False, why=None)
    mo, db, ms = [], [], []
    for b in bins:
        f = b["frames"][(b["frames"] >= s0) & (b["frames"] < end)]
        if len(f) < max(4, int(MIN_BIN_S * fps)):
            continue
        ms.append(b["ms"]); mo.append(float(np.median(change[f]))); db.append(float(np.median(loose[f])))
    out["motion"] = {f"{a:g}": round(b, 4) for a, b in zip(ms, mo)}
    out["debris"] = {f"{a:g}": round(b, 4) for a, b in zip(ms, db)}
    if len(ms) < 3:
        out["why"] = f"{len(ms)} bin(s) of settled clip: too few to see the wind rise"
        return out
    rho_m = sweep.spearman(ms, mo)
    rho_d = sweep.spearman(ms, db) if max(db) >= sweep.DEBRIS_READ else None
    out.update(motion_rho=round(rho_m, 3), debris_rho=None if rho_d is None else round(rho_d, 3))
    # onset: where the smoothed motion first climbs ONSET_SHARE of the way from its calm level to its top
    sm = _smooth(change[:end], int(0.5 * fps))
    seg = np.arange(s0, end)
    calm_f = seg[wind[seg] <= ZERO_MS]
    if len(calm_f) < max(4, int(0.3 * fps)):
        calm_f = seg[: max(int(0.5 * fps), 4)]
    late = seg[seg >= s0 + int(0.75 * (end - s0))]
    lo = float(np.median(sm[calm_f])); hi = float(np.percentile(sm[late], 90)) if len(late) else lo
    out.update(calm_motion=round(lo, 4), top_motion=round(hi, 4))
    risen = hi > 1.3 * lo + 0.003
    if risen:
        over = seg[(sm[seg] > lo + ONSET_SHARE * (hi - lo)) & (seg > calm_f.max(initial=s0))]
        if len(over):
            out["onset_s"] = round(float(t_s[over[0]]), 2); out["onset_ms"] = round(float(wind[over[0]]), 2)
    rises = (rho_m >= RISE_RHO and risen) or (rho_d is not None and rho_d >= RISE_RHO)
    if not rises:
        out["why"] = (f"the wind is not seen to rise: the plant's motion does not grow along the clip (rank correlation {rho_m:.2f}"
                      + (f", shedding {rho_d:.2f}" if rho_d is not None else ", no shedding") + ")")
    elif risen and out.get("onset_ms") is not None and out["onset_ms"] > ONSET_MAX_MS:
        out["why"] = (f"the motion only starts to rise at {out['onset_s']:.1f} s, where the prompt had the wind at {out['onset_ms']:.0f} m/s "
                      f"(calm for {calm_s:g} s, then rising): the clip does not follow the schedule")
    else:
        out["ok"] = True
    return out


def redraws(area: np.ndarray, lab: np.ndarray, wind: np.ndarray, s0: int, end: int, fps: float) -> dict:
    """The redraws partway through a clip, from its rooted area (a share of the settled plant's): stretches where the area
    steps by more than STEP_AREA within +-STEP_WIN_S. {"events": [{"a", "b" (frames, b exclusive), "t_s", "ms" (the mapped
    wind across it), "area" [before, after], "step_deg" (the pose's step across it), "ok", "why"}], "busy" (per frame: in
    a redraw), "offset" (per frame: the re-zero, the steps of the redraws before it summed), "lost_from" (the first frame
    after a redraw whose pose is unknown, or None)}."""
    n = len(area)
    k = max(int(round(STEP_WIN_S * fps)), 2)
    d = np.zeros(n)
    for t in range(max(s0 + k, k), max(end - k, 0)):
        a, b = area[t - k], area[t + k]
        if np.isfinite(a) and np.isfinite(b):
            d[t] = abs(b - a) / max(a, b, 1e-6)
    busy = d > STEP_AREA
    events, t = [], s0
    while t < end:
        if not busy[t]:
            t += 1; continue
        a = t
        while t < end and (busy[t] or busy[t: t + k].any()):                    # short gaps join one redraw
            t += 1
        b = t
        while b > a and not busy[b - 1]:
            b -= 1
        events.append([a, b])
    offset = np.zeros(n); lost = None; out_ev = []
    for a, b in events:
        busy[a:b] = True
        pre = lab[max(a - k, s0): a]; post = lab[b: min(b + k, end)]
        pre, post = pre[np.isfinite(pre)], post[np.isfinite(post)]
        ar = [area[max(a - k, s0): a], area[b: min(b + k, end)]]
        ev = dict(a=int(a), b=int(b), t_s=[round(a / fps, 2), round(b / fps, 2)], ms=[round(float(wind[a]), 2), round(float(wind[min(b, n - 1)]), 2)],
                  area=[round(float(np.nanmedian(x)), 3) if np.isfinite(x).any() else None for x in ar], step_deg=None, ok=False, why=None)
        if len(pre) < 3 or len(post) < 3:
            ev["why"] = "the pose is not read on both sides of it"
        elif float(wind[min(b, n - 1)] - wind[a]) > REDRAW_MAX_MS:
            ev["why"] = (f"it lasts {(b - a) / fps:.1f} s while the wind rises {wind[min(b, n - 1)] - wind[a]:.1f} m/s: the new drawing's own pose "
                         f"cannot be told from the wind's")
        else:
            ev.update(ok=True, step_deg=round(float(np.median(post) - np.median(pre)), 3))
            offset[b:] += ev["step_deg"]
        if not ev["ok"] and lost is None:
            lost = int(a)
        out_ev.append(ev)
    return dict(events=out_ev, busy=busy, offset=offset, lost_from=lost)


def same_tree(st: dict, f: np.ndarray) -> tuple[bool, str]:
    """Whether the frames f still show the settled plant, whatever its crown does: about the same height, the trunk where it
    was, as wide, and one. (ok, why)."""
    h = np.asarray(st["height"], float)[f]
    hm = float(np.nanmedian(h)) if np.isfinite(h).any() else float("nan")
    if not (hm == hm) or not REDRAW_HEIGHT[0] <= hm <= REDRAW_HEIGHT[1]:
        return False, f"the plant is redrawn at another height (x{hm:.2f} the settled plant's)"
    x0, w0, _ = st.get("trunk0") or (float("nan"),) * 3
    tx, tw, tr = (np.asarray(st[k], float)[f] for k in ("trunk_x", "trunk_w", "trunk_runs"))
    if not (x0 == x0) or not np.isfinite(tx).any():
        return False, "its trunk is not seen"
    xm, wm, rm = (float(np.nanmedian(v)) for v in (tx, tw, tr))
    tol = max(REDRAW_TRUNK_SHIFT[0] * float(st.get("h_px") or 0.0), REDRAW_TRUNK_SHIFT[1] * w0, 2.0)
    if abs(xm - x0) > tol:
        return False, f"its trunk moves {xm - x0:+.0f} px along the ground"
    if not REDRAW_TRUNK_WIDTH[0] <= wm / max(w0, 1e-6) <= REDRAW_TRUNK_WIDTH[1]:
        return False, f"its trunk is drawn x{wm / max(w0, 1e-6):.2f} as wide"
    if rm >= 1.5:
        return False, f"a second trunk stands on its foot ({rm:.0f} stems)"
    return True, f"the same trunk at x{hm:.2f} the height"


def read_ramp(render: dict, video: Path, fps: float, calm_s: float = CALM_S, top_ms: float = TOP_MS, edges=BIN_EDGES) -> dict:
    """{"ok", "why", "duration_s", "settle", "zero" (where the upright pose came from), "outcome", "bins": [{"ms", "lo", "hi", "ok", "why",
    "lean_deg", "sway_deg", "peak_deg", "whole", "debris", "motion", "t_s" [first, last]}], "schedule", "series" (per frame, for the sheet)}.

    The reader is the sweep's (measure.standing with the opening re-draw found and skipped, the rooted main part only, the
    pose read about the foot); the zero is the plant's own pose over the settled frames the schedule calls calm (below
    ZERO_MS), where there are enough of them, else the drawn first frame's."""
    video = Path(video)
    frames = measure.decode(video, render["size"])
    n = len(frames)
    out: dict = dict(ok=False, why=None, frames=n, duration_s=round(n / fps, 2), bins=[])
    if n < 3 * fps:
        out["why"] = f"the clip is only {n / fps:.1f} s long"
        return out
    st = measure.standing(frames, render["mask"], render["base_px"], settle_at="auto")
    fl = measure.failure(st, redraw_ok=True)
    se = st["settle"]
    s0, end = int(se["start"]), int(se["end"])
    out.update(settle=dict(start=s0, end=end, start_s=round(s0 / fps, 2), why=se["why"]), outcome=fl.get("outcome"), failure_why=fl.get("why"),
               redrawn=[round(float(st["h0_vs_drawn"]), 2), round(float(st["a0_vs_drawn"]), 2)])
    t_s = np.arange(n) / fps
    wind = wind_at(t_s, n / fps, calm_s, top_ms)
    bins = bins_for(n, fps, calm_s, top_ms, edges)
    lab = np.full(n, np.nan); lab[:end] = np.asarray(st["lean_abs"], float)
    area = np.full(n, np.nan); area[:end] = np.asarray(st["area"], float)
    loose = np.zeros(n); loose[:end] = np.asarray(st["loose"], float)
    lee = np.zeros(n); lee[:end] = np.asarray(st["loose_lee"], float)
    pieces = np.zeros(n); pieces[:end] = np.asarray(st["pieces"], float)
    intr = np.zeros(n); intr[:end] = np.asarray(st["intruder"], float)
    change = np.zeros(n); change[:len(se["change"])] = np.asarray(se["change"], float)[:n]
    rdw = redraws(area, lab, wind, s0, end, fps)
    busy = rdw["busy"]
    out["redraws"] = rdw["events"]
    calm = np.arange(s0, end)[wind[s0:end] <= ZERO_MS]
    first_rd = min((e["a"] for e in rdw["events"]), default=end)
    calm = calm[np.isfinite(lab[calm]) & (calm < first_rd)]                       # the calm pose of the plant as it was first drawn
    if len(calm) >= 6:
        zero = float(np.median(lab[calm])); out["zero"] = dict(src="the clip's own calm", deg=round(zero, 3), frames=int(len(calm)))
    else:
        zero = float(st["lean_drawn"]); out["zero"] = dict(src="the drawn first frame", deg=round(zero, 3), frames=0)
    rel = lab - zero - rdw["offset"]                                             # re-zeroed across each redraw by its own step
    carried = lab - zero                                                          # the same, not re-zeroed (recorded only)
    out["series"] = dict(t=[round(float(x), 3) for x in t_s], wind=[round(float(x), 2) for x in wind],
                         lean=[None if not np.isfinite(x) else round(float(x), 3) for x in rel], motion=[round(float(x), 4) for x in change],
                         debris=[round(float(x), 4) for x in loose], start=s0, end=end)
    if end - s0 < 3 * fps:
        out["why"] = f"only {(end - s0) / fps:.1f} s of the clip after its opening re-draw ({se['why']})"
        return out
    hb, ab = (sweep.ANCHORED_HEIGHT, sweep.ANCHORED_AREA) if render.get("anchored") else (measure.REDRAWN_HEIGHT, measure.REDRAWN_AREA)
    if not hb[0] <= st["h0_vs_drawn"] <= hb[1] or not ab[0] <= st["a0_vs_drawn"] <= ab[1]:
        out["why"] = f"the plant is redrawn at another size (height x{st['h0_vs_drawn']:.2f}, area x{st['a0_vs_drawn']:.2f} the drawn one)"
        return out
    # where it broke or went over: whole before, down after, the bin it happened in not read
    down_at = int(fl["at_frame"]) if fl.get("ok") and fl.get("outcome") in ("snapped", "over") and fl.get("at_frame") is not None else None
    whole_all = True if fl.get("ok") and fl.get("outcome") == "bent" else None
    need = max(8, int(MIN_BIN_S * fps))
    for b in bins:
        f_all = b["frames"]
        f = f_all[(f_all >= s0) & (f_all < end)]
        rec: dict = dict(ms=b["ms"], lo=b["lo"], hi=b["hi"], ok=False, why=None, frames=int(len(f)),
                         t_s=[round(float(t_s[f_all[0]]), 2), round(float(t_s[f_all[-1]]), 2)] if len(f_all) else None,
                         damping_ratio=None, crown=None)
        if len(f):
            ls = loose[f]
            rec["debris"] = dict(share=round(float(np.median(ls)), 4), peak_share=round(float(np.percentile(ls, 95)), 4),
                                 pieces=round(float(np.median(pieces[f])), 1), downwind=round(float(lee[f].sum() / max(ls.sum(), 1e-9)), 3))
            rec["motion"] = round(float(np.median(change[f])), 4)
        out["bins"].append(rec)
        if len(f) < need:
            rec["why"] = "the opening re-draw covers it" if len(f_all) and f_all[-1] < s0 else f"only {len(f) / fps:.2f} s of settled clip in it"
            continue
        if down_at is not None and f[0] >= down_at:
            rec.update(ok=True, whole=False, lean_deg=None, why=None)
            continue
        if down_at is not None and f[0] < down_at <= f[-1]:
            rec["why"] = f"it gives way in this bin ({fl['outcome']} at {down_at / fps:.1f} s)"
            continue
        if (intr[f] > 0.12).sum() >= 3 or np.median(intr[f] > 0.05) > 0:
            rec["why"] = "something enters the picture"
            continue
        if rdw["lost_from"] is not None and f[-1] >= rdw["lost_from"]:
            ev = next(e for e in rdw["events"] if e["a"] == rdw["lost_from"])
            rec["why"] = f"after a redraw at {ev['t_s'][0]:.1f}-{ev['t_s'][1]:.1f} s: {ev['why']}"
            continue
        f = f[~busy[f]]                                                           # not while the drawing changes under it
        if len(f) < need:
            rec["why"] = "the plant is being redrawn in it"
            continue
        am = float(np.nanmedian(area[f])) if np.isfinite(area[f]).any() else float("nan")
        same, how = same_tree(st, f)
        if not same:
            rec["why"] = how
            continue
        if not (am == am) or am <= 0:
            rec["why"] = "the plant's foot is lost in it"
            continue
        if not (SAME_CROWN[0] <= am <= SAME_CROWN[1] and ab[0] <= am <= ab[1]):
            rec.update(crown_redrawn=round(am, 3), weight=REDRAWN_WEIGHT, redraw_note=f"crown redrawn (area x{am:.2f}), {how}")
        db = rec["debris"]
        if db["share"] >= sweep.DEBRIS_READ and db["downwind"] < sweep.DEBRIS_LEE:
            rec["why"] = f"its torn-off leaves blow into the wind (only {db['downwind']:.0%} of them downwind)"
            continue
        h = rel[f]; good = np.isfinite(h)
        if good.sum() < max(6, 0.6 * len(h)):
            rec["why"] = "the plant's foot is lost in it"
            continue
        hv = h[good]; tt = f[good].astype(float)
        trend = np.polyval(np.polyfit(tt, hv, 1), tt) if len(hv) >= 4 else np.full(len(hv), hv.mean())
        pk = float(np.percentile(np.abs(hv), 98))
        cv = carried[f][good]
        rec.update(ok=True, lean_deg=round(float(np.median(hv)), 3), sway_deg=round(float(np.std(hv - trend)), 3),
                   peak_deg=round(pk if np.median(hv) >= 0 else -pk, 3), whole=whole_all if down_at is None else True,
                   lean_not_rezeroed_deg=round(float(np.median(cv)), 3) if np.any(rdw["offset"][f] != 0) else None)
    out["schedule"] = schedule_check(t_s, wind, change, loose, s0, end, fps, bins, calm_s)
    read = [b for b in out["bins"] if b["ok"]]
    if not out["schedule"]["ok"]:
        out["why"] = out["schedule"]["why"]
        return out
    if len(read) < 3:
        out["why"] = f"{len(read)} bin(s) read"
        return out
    out["ok"] = True
    return out


def rungs_of(reading: dict) -> list[dict]:
    """The bins as the sweep's rungs (fit / validity): a take whose clip or schedule is not read gives no readable rung."""
    rs = []
    for b in reading.get("bins") or []:
        r = {k: b.get(k) for k in ("ms", "ok", "why", "lean_deg", "sway_deg", "peak_deg", "whole", "damping_ratio", "crown", "debris", "crown_redrawn")}
        r["weight"] = float(b.get("weight") or 1.0)
        if not reading.get("ok") and r["ok"]:
            r.update(ok=False, why=reading.get("why"))
        rs.append(r)
    return rs


# ── the sheet and the review ─────────────────────────────────────────────────

def ramp_sheet(frames: np.ndarray, fps: float, reading: dict, title: str = "", width: int = 200):
    """One row of frames: the first, one at each bin's middle, the last, each stamped with its time and the mapped wind;
    under each bin's frame its readings; under the row the lean, the motion and the shedding over time."""
    import cv2
    from PIL import Image, ImageDraw
    n = len(frames)
    bins = reading.get("bins") or []
    cols = [(0, None)] + [(int(round(time_at(b["ms"], n / fps, reading.get("calm_s", CALM_S)) * fps)), b) for b in bins] + [(n - 1, None)]
    h = int(round(width * frames.shape[1] / frames.shape[2]))
    dur = n / fps
    tiles, texts = [], []
    for i, b in cols:
        i = int(np.clip(i, 0, n - 1))
        im = cv2.resize(frames[i], (width, h), interpolation=cv2.INTER_AREA)
        v = float(wind_at(i / fps, dur, reading.get("calm_s", CALM_S), reading.get("top_ms", TOP_MS)))
        lab = f"{i / fps:.1f}s ~{v:.0f} m/s"
        cv2.putText(im, lab, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(im, lab, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(im)
        if b is None:
            texts.append(["first frame" if i == 0 else "last frame"])
            continue
        t = [f"bin {b['lo']:g}-{b['hi']:g} m/s", sweep.wind_phrase(b["ms"]).split(" (")[0]]
        if b.get("t_s"):
            t.append(f"{b['t_s'][0]:.1f}-{b['t_s'][1]:.1f} s")
        if b.get("ok") and b.get("lean_deg") is not None:
            t += [f"lean {b['lean_deg']:+.2f} deg", f"sway {b['sway_deg']:.2f} deg", f"peak {b['peak_deg']:+.1f} deg"]
            if b.get("crown_redrawn"):
                t.append(f"crown redrawn x{b['crown_redrawn']:.2f} (w {b.get('weight')})")
            if b.get("lean_not_rezeroed_deg") is not None:
                t.append(f"not re-zeroed {b['lean_not_rezeroed_deg']:+.2f}")
        elif b.get("ok"):
            t.append(f"DOWN ({reading.get('outcome')})")
        else:
            w = str(b.get("why")); t += ["not read:", w[:30], w[30:60]]
        if b.get("motion") is not None:
            t.append(f"motion {b['motion']:.3f}")
        if b.get("debris"):
            t.append(f"debris {100 * b['debris']['share']:.1f}%" + (f", {100 * b['debris']['downwind']:.0f}% downwind" if b["debris"]["share"] >= sweep.DEBRIS_READ else ""))
        texts.append(t)
    row = np.concatenate(tiles, axis=1)
    W = row.shape[1]
    txt = Image.new("RGB", (W, 16 * max(len(t) for t in texts) + 10), (255, 255, 255))
    d = ImageDraw.Draw(txt)
    for k, t in enumerate(texts):
        for j, line in enumerate(t):
            d.text((k * width + 4, 4 + 16 * j), line, fill=(0, 0, 0))
    plot = _trace_plot(reading, W, 170)
    head = Image.new("RGB", (W, 20), (255, 255, 255))
    ImageDraw.Draw(head).text((6, 4), title + f"  zero: {(reading.get('zero') or {}).get('src')}; schedule check: "
                              + ("ok" if (reading.get("schedule") or {}).get("ok") else str((reading.get("schedule") or {}).get("why")))[:150], fill=(0, 0, 0))
    parts = [np.asarray(head), row, np.asarray(txt), np.asarray(plot)]
    return Image.fromarray(np.concatenate(parts, axis=0))


def _trace_plot(reading: dict, W: int, H: int):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H), (255, 255, 255))
    s = reading.get("series")
    d = ImageDraw.Draw(im)
    if not s:
        return im
    t = np.asarray(s["t"], float); dur = max(t[-1], 1e-6)
    L = np.array([np.nan if x is None else x for x in s["lean"]], float)
    mo = np.asarray(s["motion"], float); db = np.asarray(s["debris"], float)
    x0, x1, y0, y1 = 40, W - 10, 10, H - 24
    X = lambda tt: x0 + (x1 - x0) * tt / dur                       # noqa: E731
    d.rectangle((x0, y0, x1, y1), outline=(180, 180, 180))
    a, b = int(s.get("start", 0)), int(s.get("end", len(t)))
    d.rectangle((X(t[0]), y0, X(t[min(a, len(t) - 1)]), y1), fill=(235, 235, 235))     # the opening re-draw, skipped
    for e in reading.get("redraws") or []:                                              # redraws partway through, skipped
        d.rectangle((X(t[min(e["a"], len(t) - 1)]), y0, X(t[min(e["b"], len(t) - 1)]), y1), fill=(250, 225, 200) if e.get("ok") else (250, 200, 200))
    for col, y, lab in (((200, 40, 40), L, "lean"), ((40, 90, 200), mo, "motion"), ((40, 150, 40), db, "debris")):
        v = y[a:b]; tt = t[a:b]; ok = np.isfinite(v)
        if ok.sum() < 2:
            continue
        lo, hi = (min(0.0, float(np.nanmin(v))), float(np.nanmax(v))) if lab == "lean" else (0.0, float(np.nanmax(v)))
        if hi - lo < 1e-9:
            hi = lo + 1.0
        pts = [(X(p), y1 - (y1 - y0) * (q - lo) / (hi - lo)) for p, q in zip(tt[ok], v[ok])]
        d.line(pts, fill=col, width=2)
        d.text((x0 + 4 + 120 * ["lean", "motion", "debris"].index(lab), y0 + 2), f"{lab} (top {hi:.3g})", fill=col)
    for ms in (0, 5, 10, 15, 20):
        tt = time_at(ms, dur, reading.get("calm_s", CALM_S), reading.get("top_ms", TOP_MS)) if ms else reading.get("calm_s", CALM_S)
        d.line((X(tt), y1, X(tt), y1 + 4), fill=(0, 0, 0))
        d.text((X(tt) - 12, y1 + 6), f"{ms} m/s", fill=(0, 0, 0))
    on = (reading.get("schedule") or {}).get("onset_s")
    if on is not None:
        d.line((X(on), y0, X(on), y1), fill=(40, 90, 200), width=1)
    return im


TOOL = "record_wind_ramp_review"
SCHEMA = {
    "type": "object",
    "properties": {
        "same_object": {"type": "boolean", "description": "Every frame of the row (after an opening cross-fade, where there is one) shows the same plant: the same trunk in the same place at about the same height, nothing added or swapped (a crown redrawn fuller or sparser on that trunk still counts)."},
        "wind_rises": {"type": "boolean", "description": "Going along the row the plant leans and moves more: the wind grows through the clip."},
        "downwind": {"type": "boolean", "description": "It leans, and its leaves fly, to the right (the wind blows from the left)."},
        "text_in_frame": {"type": "boolean", "description": "Any text, numbers, captions, labels or arrows are drawn in the picture."},
        "bad_bins": {"type": "array", "items": {"type": "number"}, "description": "The wind speeds (m/s, the bins' centres) of frames that should not be read: redrawn, cut, props added, camera moved."},
        "trust_angle": {"type": "boolean", "description": "How far it leans at each stage can be believed relative to the other stages."},
        "decision": {"type": "string", "enum": ["accept", "reject"]},
        "note": {"type": "string"},
    },
    "required": ["same_object", "wind_rises", "downwind", "text_in_frame", "bad_bins", "trust_angle", "decision", "note"],
}
SYSTEM = ("You check generated video clips used to set how a plant in a 3D scene answers the wind. A video model was asked for one clip of "
          "the plant in a wind that rises steadily from calm to a gale. Its time is read as wind speed through the schedule the prompt asked "
          "for. Judge as a physicist would whether the clip shows a plant that leans and moves more as the wind grows, in the direction the "
          "wind blows, and whether it is the same plant throughout.")


def review(block: dict, sheet, prompt: str, reading: dict, cache_dir: Optional[Path], spend_log: Optional[Path] = None,
           model_id: str = "anthropic:claude-sonnet-5-5") -> dict:
    bins = {f"{b['ms']:g}": {k: b.get(k) for k in ("ok", "why", "lean_deg", "sway_deg", "peak_deg", "whole", "motion", "debris", "crown_redrawn")} for b in reading.get("bins") or []}
    user = (f"The row is frames from one clip: its first frame, one in the middle of each wind-speed bin, and its last, each stamped with "
            f"its time and the wind the schedule puts there. Under each bin's frame is what was measured in it (lean: the crown's steady angle "
            f"about the trunk's foot, from the plant's own pose in the calm opening, + = to the right, downwind; sway: its motion about that; "
            f"motion: how much its outline changes from frame to frame; debris: torn-off leaves as a share of the plant). The plot under it "
            f"shows them over the clip; the grey stretch is an opening re-draw that is skipped.\n\nPlant: {block['key']} "
            f"({block.get('what_it_is') or block['class']}), about {block['size_m'][1]:.1f} m tall.\nPrompt: \"{prompt}\"\n"
            f"Clip read: {json.dumps(dict(ok=reading.get('ok'), why=reading.get('why'), settle=reading.get('settle'), zero=reading.get('zero'), outcome=reading.get('outcome'), schedule={k: v for k, v in (reading.get('schedule') or {}).items() if k not in ('motion', 'debris')}, redraws=[{k: e.get(k) for k in ('t_s', 'ms', 'area', 'step_deg', 'ok', 'why')} for e in reading.get('redraws') or []]))[:2000]}\n"
            f"Per bin: {json.dumps(bins)[:2400]}\n\n"
            "The first frame may be a flat render; a repainted backdrop, a relit plant, or an opening cross-fade to a more detailed drawing of "
            "the same plant at the same size is expected and is not by itself a reason to reject. A crown redrawn fuller or sparser partway "
            "through, on the same trunk in the same place at about the same height, is still the same plant: the reader skips the frames "
            "where the drawing changes, re-zeroes the lean across it (redraws in 'Clip read'), and reads the bins after it with less weight "
            "(crown_redrawn). Count it as another plant (same_object false) only if the trunk moves, a second trunk appears, or the height "
            "changes; list a bin in bad_bins if the redrawn crown sits to one side of the trunk in a way the wind could not have done. Say whether the clip shows the response growing "
            "with the wind, and which bins should not be read. The bins you list in bad_bins are dropped before the fit: decide accept or reject "
            "on the bins that remain.")
    rec = sweep.ask(block, sheet, SYSTEM, user, TOOL, SCHEMA, cache_dir, spend_log=spend_log, model_id=model_id, prefix="ramp_review",
                    what="wind_ramp review", purpose="Record whether this rising-wind clip shows the plant answering the wind.")
    rep = rec["reply"]
    rep["answers_question"] = bool(rep.get("wind_rises")) and bool(rep.get("downwind", True))
    rep["bad_rows"] = list(rep.get("bad_bins") or [])
    return rec


# ── the whole ramp on one object ─────────────────────────────────────────────

def run(block: dict, ctx: dict, clips, out_dir: Path, seeds=(0, 1), styles=STYLES, seconds: int = SECONDS, calm_s: float = CALM_S,
        top_ms: float = TOP_MS, cache_dir: Optional[Path] = None, use_api: bool = True, spend_log: Optional[Path] = None,
        max_usd: Optional[float] = None, spent: float = 0.0, log: Callable[[str], None] = print, anchor: bool = True,
        takes=None, anchor_seed: Optional[int] = None) -> dict:
    """Every take (a seed; the styles taken in turn): its clip, its reading, one review, then the sweep's fit over the takes'
    bins and its updates. Returns a result base.apply takes: {"id", "key", "probe": "wind_ramp", "updates", "review",
    "accepted", "fit", "seeds": [...], "usd"}.
    takes: [(seed, style)] in place of seeds and styles taken in turn (takes made at different times read together);
    anchor_seed: the seed of the calm clip the anchored first frame comes from (default the first take's)."""
    from physics.probes import library
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    r0 = sweep.sweep_render(ctx)
    sweep.save_render(r0, out_dir / "render.npz")
    fps = float(ctx["fps"])
    styles = tuple(styles) or STYLES
    takes = [(int(a), str(b)) for a, b in takes] if takes else [(int(sd), styles[i % len(styles)]) for i, sd in enumerate(seeds)]
    seeds = tuple(sd for sd, _ in takes)
    a_seeds = (int(anchor_seed),) if anchor_seed is not None else seeds
    ctx, anchored = (sweep.anchor_from_calm(block, ctx, clips, out_dir, a_seeds, sweep.LADDER, fps, log) if anchor and clips is not None else (ctx, None))
    per_take, records, usd = [], [], 0.0
    for seed, style in takes:
        plan = plan_ramp(block, ctx, style, seconds, calm_s, top_ms)
        name = f"take{seed}_{style}"
        if clips is None:
            rd = dict(ok=False, why="no video generated", bins=[]); frames = np.repeat(plan["shot"]["image"][None], 2, axis=0)
        else:
            try:
                video = clips.make(plan["shot"]["image"], plan["prompt"] + plan["tail"], seed=int(seed), negative=library.NEGATIVE, seconds=seconds)
            except Exception as exc:  # noqa: BLE001 -- a cache-only miss, or a paid API refusing (quota, cap): an unread take, the rest go on
                video = None
                why = str(exc) if isinstance(exc, FileNotFoundError) else f"no clip ({type(exc).__name__}: {str(exc)[:200]})"
                rd = dict(ok=False, why=why, bins=[]); frames = np.repeat(plan["shot"]["image"][None], 2, axis=0)
                log(f"  {block['key']} ramp {name}: {why}")
            if video is not None:
                local = out_dir / f"{name}.mp4"
                shutil.copyfile(video, local)
                try:
                    rd = read_ramp(plan["shot"]["render"], local, fps, calm_s, top_ms)
                except Exception as exc:  # noqa: BLE001 -- an unreadable clip is an unread take
                    rd = dict(ok=False, why=f"the measurement failed ({type(exc).__name__}: {str(exc)[:100]})", bins=[])
                frames = measure.decode(local, plan["shot"]["size"])
        rd.update(calm_s=calm_s, top_ms=top_ms, style=style)
        rungs = rungs_of(rd)
        log(f"  {block['key']} ramp {name}: " + (", ".join(f"{r['ms']:g}:{r['lean_deg']}" if r["ok"] else f"{r['ms']:g}:-" for r in rungs) if rd.get("bins") else "")
            + ("" if rd.get("ok") else f" (not read: {rd.get('why')})"))
        sheet = ramp_sheet(frames, fps, rd, title=f"{block['key']} take {seed} ({style})") if len(frames) > 2 else sweep.ladder_sheet([(0.0, frames, rd)], fps)
        sheet.save(out_dir / f"ramp_{name}.jpg", quality=85)
        val = sweep.validity([r for r in rungs if r.get("ok")])
        if clips is None or not rd.get("bins"):
            rv = sweep.by_rule(dict(ok=False, why=rd.get("why")))
        elif use_api and (max_usd is None or spent + usd + 0.05 <= max_usd):
            try:
                rv = review(block, sheet, plan["prompt"], rd, cache_dir, spend_log=spend_log)
            except Exception as exc:  # noqa: BLE001
                rv = sweep.by_rule(val); rv["reply"]["note"] += f" (agent unavailable: {type(exc).__name__}: {str(exc)[:80]})"
        else:
            rv = sweep.by_rule(val)
        if not rv.get("cached"):
            usd += float(rv.get("usd") or 0.0)
        rep = rv["reply"]
        bad = {float(x) for x in (rep.get("bad_rows") or []) if isinstance(x, (int, float))}
        for r in rungs:
            if any(abs(r["ms"] - x) < 0.6 for x in bad) and r.get("ok"):
                r.update(ok=False, why="the review would not read this bin")
        if rv["by"] != "rule" and (rep.get("decision") != "accept" or not rep.get("same_object", True) or not (rep.get("trust") or {}).get("angle")
                                   or not rep.get("downwind", True)):
            for r in rungs:
                if r.get("ok"):
                    r.update(ok=False, why=(r.get("why") or "") + " (the review rejected this take)")
        log(f"  {block['key']} ramp {name}: own check {'ok' if val['ok'] else val['why']}; review {rep.get('decision')} by {rv['by']}"
            + (" (text drawn in the frame)" if rep.get("text_in_frame") else "") + f": {str(rep.get('note'))[:160]}")
        per_take.append(rungs)
        records.append(dict(seed=int(seed), style=style, prompt=plan["prompt"], reading={k: v for k, v in rd.items() if k != "series"},
                            rungs=rungs, validity=val, review=rv, sheet=f"ramp_{name}.jpg", clip=f"{name}.mp4"))
    prior_z = float(((block.get("skeleton") or {}).get("damping_ratio") or {}).get("v") or 0) or None
    fitted = sweep.fit(per_take, prior_damping=prior_z, ladder=sweep.LADDER)
    ups = sweep.updates(block, fitted)
    for u in ups:
        u["note"] = "rising-wind ramp: " + u["note"].replace("-rung wind ladder", "-bin ramp (time read as wind by the prompted schedule)")
    rid = f"wind_ramp:{hashlib.sha256(json.dumps([block['key'], [r['prompt'] for r in records], list(seeds), int(seconds), getattr(clips, 'video_model', None)]).encode()).hexdigest()[:10]}"
    accepted = bool(fitted.get("ok") and ups)
    res = dict(id=rid, key=block["key"], probe="wind_ramp", question="As the wind rises from calm to a gale, how does its lean grow?",
               schedule=dict(seconds=int(seconds), calm_s=calm_s, top_ms=top_ms, bins=[list(x) for x in zip(BIN_EDGES[:-1], BIN_EDGES[1:])]),
               ladder=[centre(a, b) for a, b in zip(BIN_EDGES[:-1], BIN_EDGES[1:])], seeds=records, fit=fitted, updates=ups, accepted=accepted,
               usd=round(usd, 4), video_model=getattr(clips, "video_model", None), anchor=anchored,
               review=dict(by="the ramp's fit and its reviews", reply=dict(decision="accept" if accepted else "reject", same_object=True, answers_question=True,
                                                                           trust=dict(ratio=True, angle=True, timing=False))))
    log(f"  {block['key']} ramp: " + (f"lean ~ v^{fitted['n']:.2f}, conf {fitted['conf']}, curve {fitted['curve']['stiffness_scale']}" if fitted.get("ok") else f"rejected: {fitted.get('why')}"))
    return res
