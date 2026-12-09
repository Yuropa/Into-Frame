"""From a track in a clip to physical numbers.

A generated clip has no trustworthy clock: it may play at any speed. So every fit here
separates what does not depend on the clip's speed (a ratio of two heights, a ratio of two
accelerations in the same clip, a count of swings, a shape) from what does (anything in
seconds). The second kind is only returned as real-time numbers when the clip carries its
own clock: something in frame whose physics is known (free fall, a pendulum), which gives
`time_scale` = clip seconds per real second.

    free_fall      y(t) of a dropped thing until it first lands -> g as the clip shows it,
                   hence time_scale; and the drag's share when it is not a parabola
    bounces        apex heights and flight times after each landing -> restitution (a ratio,
                   speed-free) and a second, independent time scale per bounce
    pendulum       angle(t) about a pivot -> period -> time_scale
    slide          a(t) along a ramp of known angle: with the clip's g from a clock in the
                   same clip, mu = tan(theta) - a / (g cos(theta)); without one, only whether
                   it slides at all (mu_static against tan(theta))
    terminal       a fall that stops accelerating -> terminal speed (needs a clock) and the
                   speed-free ratio of the distance to reach it over the object's size
    bob            heave(t) of a floating thing -> period and decay per cycle (speed-free)
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

G = 9.81


def _poly2(t: np.ndarray, y: np.ndarray):
    A = np.c_[np.ones_like(t), t, 0.5 * t * t]
    coef, res, *_ = np.linalg.lstsq(A, y, rcond=None)
    fit = A @ coef
    ss = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float(((y - fit) ** 2).sum()) / ss if ss > 0 else 0.0
    return coef, r2


def landings(h: np.ndarray, fps: float, floor: float, min_gap_s: float = 0.12) -> list[int]:
    """Frames where the thing is on the ground between flights: local minima of the height
    `h` (same units as `floor`) that come within `floor` of zero."""
    out = []
    gap = max(int(min_gap_s * fps), 2)
    for i in range(1, len(h) - 1):
        if h[i] <= floor and h[i] <= h[i - 1] and h[i] <= h[i + 1]:
            if out and i - out[-1] < gap:
                if h[i] < h[out[-1]]:
                    out[-1] = i
                continue
            out.append(i)
    return out


def free_fall(y_px: np.ndarray, fps: float, px_per_m: float, ground_px: float, radius_px: float = 0.0, start_delay_max_s: float = 2.5) -> dict:
    """The first fall of a dropped thing. `y_px` is its centre's image row per frame (down is
    positive), `ground_px` the ground's row. Returns {"ok", "why", "g_clip" (m per clip-s^2),
    "time_scale" (clip seconds per real second), "r2", "release_frame", "land_frame",
    "drop_m", "fall_clip_s", "drag_share"}."""
    out = dict(ok=False, why=None)
    y = np.asarray(y_px, np.float64)
    if not np.isfinite(y).all():
        out["why"] = "the object is lost for part of the clip"; return out
    h = (ground_px - radius_px - y) / px_per_m                     # height of its lowest point, metres
    h0 = float(np.median(h[:3]))
    if h0 <= 0.2:
        out["why"] = "it starts on the ground"; return out
    lands = landings(h, fps, floor=max(0.08 * h0, 0.03))
    if not lands:
        out["why"] = f"it never reaches the ground (lowest {float(h.min()):.2f} m of {h0:.2f} m)"; return out
    land = lands[0]
    moved = np.nonzero(h[:land] < h0 - max(0.02 * h0, 2.0 / px_per_m))[0]
    if len(moved) == 0:
        out["why"] = "no fall before the first landing"; return out
    rel = max(int(moved[0]) - 1, 0)
    if rel / fps > start_delay_max_s:
        out["why"] = f"it hangs in the air for {rel / fps:.1f} s before falling"; return out
    seg = slice(0, land + 1)
    n = land + 1
    if land - rel < 4:
        out["why"] = f"the fall lasts {land - rel} frames: too few to fit"; return out
    t = np.arange(n) / fps
    drop = h0 - h[seg]
    # the release instant is not a frame (and the first centimetres are under the noise): fit
    # drop = a/2 (t - t0)^2 by a search on t0 from the clip's start to just after the first seen motion
    best = None
    for t0 in np.linspace(0.0, (rel + 1.5) / fps, max(4 * (rel + 2), 12)):
        tt = np.clip(t - t0, 0.0, None)
        a = float((drop * 0.5 * tt * tt).sum() / max(((0.5 * tt * tt) ** 2).sum(), 1e-12))
        res = float(((drop - 0.5 * a * tt * tt) ** 2).sum())
        if best is None or res < best[0]:
            best = (res, a, t0)
    res, a, t0 = best
    ss = float(((drop - drop.mean()) ** 2).sum())
    r2 = 1.0 - res / ss if ss > 0 else 0.0
    # drag: how far short of the parabola the second half falls (0 for a vacuum fall)
    tt = np.clip(t - t0, 0.0, None)
    i0 = int(np.searchsorted(t, t0)); half = i0 + (n - i0) // 2
    a_early = float((drop[:half] * 0.5 * tt[:half] ** 2).sum() / max(((0.5 * tt[:half] ** 2) ** 2).sum(), 1e-12)) if half - i0 >= 3 else a
    v = np.gradient(drop, 1.0 / fps)
    out.update(g_clip=round(a, 4), r2=round(r2, 4), release_frame=int(rel), release_clip_s=round(float(t0), 3), land_frame=int(land), drop_m=round(float(drop[-1]), 3),
               fall_clip_s=round(float(tt[-1]), 3), fall_real_s=round(math.sqrt(2 * max(float(drop[-1]), 1e-6) / G), 3),
               drag_share=round(float(np.clip(1.0 - a / max(a_early, 1e-9), -1.0, 1.0)), 3),
               impact_speed_clip=round(float(np.max(v[-4:])), 3), bounce_frames=[int(x) for x in lands])
    if a <= 0:
        out["why"] = "it does not accelerate downward"; return out
    out["time_scale_if_trusted"] = round(math.sqrt(G / a), 3)
    if r2 < 0.97:
        out["why"] = f"the fall is not a parabola (r2 {r2:.2f}): it drifts or eases down"; return out
    out["ok"] = True
    out["time_scale"] = out["time_scale_if_trusted"]
    return out


def bounces(y_px: np.ndarray, fps: float, px_per_m: float, ground_px: float, radius_px: float = 0.0) -> dict:
    """Restitution from the heights of successive bounces: e = sqrt(h[k+1] / h[k]), which does
    not depend on the clip's speed. Each flight also gives a time scale of its own (a flight to
    apex height H lasts 2 sqrt(2 H / g) in real time). {"ok", "restitution", "restitutions",
    "apex_m", "flight_time_scales", "count"}."""
    out = dict(ok=False, why=None, count=0)
    y = np.asarray(y_px, np.float64)
    if not np.isfinite(y).all():
        out["why"] = "the object is lost for part of the clip"; return out
    h = (ground_px - radius_px - y) / px_per_m
    h0 = float(np.median(h[:3]))
    lands = landings(h, fps, floor=max(0.08 * h0, 0.03))
    if not lands:
        out["why"] = "it never lands"; return out
    apex = [h0]; scales = []
    for a, b in zip(lands[:-1], lands[1:]):
        top = float(h[a:b + 1].max())
        if top < max(0.04 * h0, 3.0 / px_per_m):
            break
        apex.append(top)
        scales.append(((b - a) / fps) / (2.0 * math.sqrt(2.0 * top / G)))
    out["count"] = len(apex) - 1
    out["apex_m"] = [round(a, 3) for a in apex]
    if len(apex) < 2:
        tail = float(h[lands[0]:].max()) if lands[0] < len(h) - 2 else 0.0
        out.update(restitution=round(math.sqrt(max(tail, 0.0) / h0), 3), why="one landing and no clear second: an upper bound from what it rose to after")
        out["ok"] = tail < 0.04 * h0                                   # it stayed down: a dead landing is a reading too
        out["restitutions"] = []
        return out
    es = [math.sqrt(apex[i + 1] / apex[i]) for i in range(len(apex) - 1)]
    out["restitutions"] = [round(e, 3) for e in es]
    out["flight_time_scales"] = [round(s, 3) for s in scales]
    if max(es) > 1.02:
        out["why"] = f"a bounce goes higher than the one before it (x{max(es) ** 2:.2f} the height)"; return out
    out["restitution"] = round(float(np.median(es)), 3)
    out["spread"] = round(float(max(es) - min(es)), 3)
    out["ok"] = True
    return out


def pendulum(x_px: np.ndarray, y_px: np.ndarray, fps: float, pivot_px, length_px: float, length_m: float) -> dict:
    """A pendulum's period and whether it stayed one. time_scale = clip period / real period."""
    out = dict(ok=False, why=None, real_period_s=round(2 * math.pi * math.sqrt(length_m / G), 3))
    good = np.isfinite(x_px) & np.isfinite(y_px)
    out["seen"] = round(float(good.mean()), 3)
    if good.mean() < 0.9:
        out["why"] = f"the bob is lost in {int((~good).sum())} of {len(good)} frames"; return out
    idx = np.arange(len(x_px))
    x = np.interp(idx, idx[good], x_px[good]); y = np.interp(idx, idx[good], y_px[good])
    ang = np.arctan2(x - pivot_px[0], y - pivot_px[1])
    rad = np.hypot(x - pivot_px[0], y - pivot_px[1])
    f, share = dominant_frequency(ang, fps)
    out.update(freq_hz=round(f, 4), peak_share=round(share, 3), amp_rad=round(float(ang.std() * math.sqrt(2)), 4),
               length_ratio=[round(float(np.percentile(rad, 5) / length_px), 3), round(float(np.percentile(rad, 95) / length_px), 3)])
    n = len(ang) // 2
    out["amp_second_over_first_half"] = round(float(ang[n:].std() / max(ang[:n].std(), 1e-9)), 3)
    cycles = f * len(ang) / fps
    out["cycles"] = round(cycles, 2)
    if f > 0:
        out["time_scale_if_trusted"] = round((1.0 / f) / out["real_period_s"], 3)
    if f <= 0 or ang.std() < math.radians(1.5):
        out["why"] = "the pendulum does not swing"
    elif cycles < 1.5:
        out["why"] = f"under one and a half swings in the clip ({cycles:.1f})"
    elif share < 0.4:
        out["why"] = f"no single period (the peak holds {share:.0%} of the motion)"
    elif out["length_ratio"][0] < 0.8 or out["length_ratio"][1] > 1.2:
        out["why"] = f"the string's length changes x{out['length_ratio'][0]}-{out['length_ratio'][1]}"
    elif out["amp_second_over_first_half"] > 1.35:
        out["why"] = "the swing grows through the clip (nothing drives a real one)"
    else:
        out["ok"] = True
        out["time_scale"] = out["time_scale_if_trusted"]
    return out


def dominant_frequency(x: np.ndarray, fps: float, band=(0.08, 6.0)) -> tuple[float, float]:
    """(frequency in clip Hz, the peak's share of the band's power), by a zero-padded FFT with
    a parabolic peak (a clip holds only a few cycles)."""
    x = np.asarray(x, np.float64)
    x = x - np.polyval(np.polyfit(np.arange(len(x)), x, 1), np.arange(len(x)))
    if len(x) < 8 or x.std() < 1e-12:
        return 0.0, 0.0
    n = 1 << int(math.ceil(math.log2(len(x) * 8)))
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)), n)) ** 2
    fr = np.fft.rfftfreq(n, 1.0 / fps)
    sel = (fr >= band[0]) & (fr <= band[1])
    if not sel.any() or spec[sel].sum() <= 0:
        return 0.0, 0.0
    i = int(np.argmax(np.where(sel, spec, 0)))
    f = fr[i]
    if 0 < i < len(spec) - 1:
        a, b, c = spec[i - 1], spec[i], spec[i + 1]
        den = a - 2 * b + c
        if den != 0:
            f = fr[i] + 0.5 * (a - c) / den * (fr[1] - fr[0])
    w = max(int(round(n / len(x) * 2)), 1)
    return float(f), float(spec[max(i - w, 0): i + w + 1].sum() / spec[sel].sum())


def slide(s_px: np.ndarray, fps: float, px_per_m: float, angle_deg: float, g_clip: Optional[float] = None, side_m: float = 0.3) -> dict:
    """A block on a ramp. `s_px` is its distance down the slope per frame. Whether it slides is
    read without a clock (mu_static < or > tan theta). The kinetic friction needs the clip's own
    g (from a falling thing in the same clip): mu_k = tan(theta) - a / (g_clip cos(theta))."""
    out = dict(ok=False, why=None, angle_deg=angle_deg, tan_theta=round(math.tan(math.radians(angle_deg)), 3))
    s = np.asarray(s_px, np.float64)
    if not np.isfinite(s).all():
        out["why"] = "the block is lost for part of the clip"; return out
    s = (s - s[0]) / px_per_m
    travel = float(s.max())
    out["travel_m"] = round(travel, 3)
    if travel < 0.5 * side_m:
        out.update(ok=True, slides=False, friction_static_min=out["tan_theta"])
        return out
    out["slides"] = True
    out["friction_static_max"] = out["tan_theta"]
    start = int(np.nonzero(s > 0.05 * travel)[0][0]); end = int(np.nonzero(s >= 0.95 * travel)[0][0])
    if end - start < 5:
        out["why"] = f"the slide lasts {end - start} frames: too few to fit"; return out
    t = np.arange(end - start + 1) / fps
    coef, r2 = _poly2(t, s[start:end + 1])
    a = float(coef[2])
    out.update(a_clip=round(a, 4), r2=round(r2, 4))
    if r2 < 0.95:
        out["why"] = f"not a steady acceleration along the ramp (r2 {r2:.2f})"; return out
    th = math.radians(angle_deg)
    if g_clip:
        mu = math.tan(th) - a / (g_clip * math.cos(th))
        out["a_over_g"] = round(a / g_clip, 4)
        if not -0.05 <= mu <= math.tan(th) + 0.05:
            out["why"] = f"the slide gives a friction of {mu:.2f}, outside 0..tan(theta)"; return out
        out.update(ok=True, friction_dynamic=round(float(np.clip(mu, 0.0, None)), 3), evidence="video-clock")
    else:
        out.update(ok=True, why="no clock in the clip: only that it slides is read", evidence="video-shape")
    return out


def terminal(y_px: np.ndarray, fps: float, px_per_m: float, size_m: float, time_scale: Optional[float] = None) -> dict:
    """A fall against air: does the speed level off, and at what speed. Returns the speed-free
    reading `settle_lengths` (the distance fallen before the speed is within 10% of its final
    value, in object sizes), and `terminal_ms` in real units when the clip's time scale is known.
    For quadratic drag v_t^2 = 2 m g / (rho Cd A) and the settle distance is ~1.2 v_t^2 / g, so
    settle_lengths alone gives m / (rho Cd A size) without a clock."""
    out = dict(ok=False, why=None)
    y = np.asarray(y_px, np.float64)
    good = np.isfinite(y)
    if good.mean() < 0.8:
        out["why"] = "the object is lost for much of the clip"; return out
    idx = np.arange(len(y)); y = np.interp(idx, idx[good], y[good])
    d = (y - y[0]) / px_per_m
    k = max(int(0.12 * fps) | 1, 3)
    v = np.gradient(np.convolve(d, np.ones(k) / k, mode="same"), 1.0 / fps)[k: -k]
    d = d[k:-k]
    if len(v) < 8 or d.max() < 2 * size_m:
        out["why"] = "it falls less than twice its own size in the clip"; return out
    end = int(np.argmax(d)) if d.max() > d[-1] + 0.05 else len(d) - 1
    v, d = v[:end + 1], d[:end + 1]
    tail = v[int(0.7 * len(v)):]
    vt = float(np.median(tail))
    out["v_clip"] = round(vt, 4)
    if vt <= 0:
        out["why"] = "it does not fall"; return out
    rise = float(tail.max() - tail.min()) / vt
    out["tail_speed_change"] = round(rise, 3)
    levelled = rise < 0.25
    out["levels_off"] = bool(levelled)
    if not levelled:
        out["why"] = "the speed is still rising at the end of the clip: no terminal speed shown"
        out["ok"] = True                                                # a reading: drag is small at this scale
        out["settle_lengths_min"] = round(float(d.max() / size_m), 2)
        return out
    i = int(np.nonzero(v >= 0.9 * vt)[0][0])
    out["settle_lengths"] = round(float(d[i] / size_m), 2)
    # m / (rho Cd A) from the settle distance alone: d_90 = (v_t^2 / 2g) ln(1 / (1 - 0.81))
    # quadratic drag: v(d) = v_t sqrt(1 - exp(-2 g d / v_t^2)) and v_t^2 = 2 m g / (rho Cd A), so the
    # distance to 0.9 v_t is (m / (rho Cd A)) ln(1 / 0.19): a length, read without a clock
    out["m_over_rho_cda_m"] = round(float(d[i] / math.log(1.0 / 0.19)), 3)
    if time_scale:
        out["terminal_ms"] = round(vt * time_scale, 3)
        out["evidence"] = "video-clock"
    else:
        out["evidence"] = "video-shape"
    out["ok"] = True
    return out


def bob(h_px: np.ndarray, fps: float, px_per_m: float) -> dict:
    """Heave of a floating thing: period in clip seconds, and the speed-free decay (the share
    of amplitude left after one cycle), hence a damping ratio."""
    out = dict(ok=False, why=None)
    h = np.asarray(h_px, np.float64)
    good = np.isfinite(h)
    if good.mean() < 0.9:
        out["why"] = "the object is lost"; return out
    idx = np.arange(len(h)); h = np.interp(idx, idx[good], h[good]) / px_per_m
    f, share = dominant_frequency(h, fps, band=(0.1, 4.0))
    out.update(freq_clip_hz=round(f, 4), peak_share=round(share, 3), amp_m=round(float(h.std() * math.sqrt(2)), 4))
    if f <= 0 or share < 0.35:
        out["why"] = "no single bobbing period"; return out
    x = h - float(np.mean(h[int(0.6 * len(h)):])) if f * len(h) / fps < 3 else h - np.polyval(np.polyfit(idx, h, 1), idx)
    per = fps / f
    # extremes of either sign, half a period apart: each is the one before times r_half
    ext = [0] if abs(x[0]) >= abs(x[1]) else []
    ext += [i for i in range(1, len(x) - 1) if (x[i] - x[i - 1]) * (x[i + 1] - x[i]) <= 0 and abs(x[i]) > 0.08 * np.abs(x).max()]
    keep = []
    for i in ext:
        if keep and i - keep[-1] < 0.3 * per:
            if abs(x[i]) > abs(x[keep[-1]]):
                keep[-1] = i
            continue
        keep.append(i)
    if len(keep) >= 3:
        ratios = [abs(x[q]) / abs(x[p]) for p, q in zip(keep[:-1], keep[1:]) if abs(x[p]) > 1e-12 and x[p] * x[q] < 0]
        if ratios:
            r = float(np.median(ratios)) ** 2
            out["left_after_one_cycle"] = round(r, 3)
            if 0 < r < 1:
                dlt = -math.log(r)
                out["damping_ratio"] = round(dlt / math.sqrt(4 * math.pi ** 2 + dlt ** 2), 4)
    out["cycles"] = round(f * len(h) / fps, 2)
    out["ok"] = True
    return out


def summarise_scales(values: list[float]) -> dict:
    """Spread of a set of time scales: what a calibration reports."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], np.float64)
    if len(v) == 0:
        return dict(n=0)
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return dict(n=int(len(v)), median=round(float(med), 3), mean=round(float(v.mean()), 3), min=round(float(v.min()), 3), max=round(float(v.max()), 3),
                iqr=round(float(q3 - q1), 3), cv=round(float(v.std() / max(v.mean(), 1e-9)), 3))
