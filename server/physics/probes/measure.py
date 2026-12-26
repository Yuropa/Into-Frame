"""Measurements a probe makes of a generated clip. All in pixels and frames; a fit turns
them into physics with the shot's scale. Nothing here is learned: colour following for the
drawn reference objects, background difference and Lucas-Kanade for a pasted asset."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


def decode(path: Path, size: Optional[tuple[int, int]] = None) -> np.ndarray:
    """Frames of a clip as uint8 (T, H, W, 3) RGB, resized to `size` (W, H) when given."""
    import cv2
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        if size is not None and (f.shape[1], f.shape[0]) != tuple(size):
            f = cv2.resize(f, tuple(size), interpolation=cv2.INTER_AREA)
        out.append(f)
    cap.release()
    return np.asarray(out, np.uint8)


def colour_mask(frame: np.ndarray, colour, tol: float = 0.20) -> np.ndarray:
    """Pixels of the marker's hue: saturated, and within `tol` of its hue (0-1 wheel). A video
    model relights and shades the ball, so brightness is left free."""
    import cv2
    hsv = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV).astype(np.float32)
    ref = cv2.cvtColor(np.uint8([[list(colour)]]), cv2.COLOR_RGB2HSV)[0, 0].astype(np.float32)
    dh = np.abs(hsv[..., 0] - ref[0]); dh = np.minimum(dh, 180.0 - dh) / 180.0
    return (dh < tol * 0.5) & (hsv[..., 1] > 110) & (hsv[..., 2] > 70)


def follow_colour(frames: np.ndarray, colour, start_px, radius_px: float, tol: float = 0.20) -> dict:
    """The marker's centre per frame: the connected patch of its colour nearest where it last was.
    {"x", "y" (NaN where lost), "area", "seen" share, "area_ratio" [5th, 95th percentile / first]}."""
    import cv2
    T = len(frames)
    xs = np.full(T, np.nan); ys = np.full(T, np.nan); ar = np.full(T, np.nan)
    last = np.array(start_px, np.float64)
    min_area = max(0.15 * np.pi * radius_px ** 2, 12.0)
    for t in range(T):
        m = colour_mask(frames[t], colour, tol).astype(np.uint8)
        n, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
        best, bd = -1, 1e18
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < min_area:
                continue
            d = float(np.hypot(*(cents[i] - last)))
            if d < bd:
                best, bd = i, d
        if best < 0:
            continue
        xs[t], ys[t] = cents[best]; ar[t] = stats[best, cv2.CC_STAT_AREA]
        last = cents[best]
    good = np.isfinite(xs)
    out = dict(x=xs, y=ys, area=ar, seen=float(good.mean()) if T else 0.0)
    if good.any():
        a0 = ar[good][0]
        out["area_ratio"] = [float(np.nanpercentile(ar, 5) / a0), float(np.nanpercentile(ar, 95) / a0)]
    return out


def fill(a: np.ndarray) -> np.ndarray:
    """Gaps of at most a few frames bridged by interpolation; a track with nothing seen stays NaN."""
    idx = np.arange(len(a)); good = np.isfinite(a)
    if good.sum() < 2:
        return a.copy()
    return np.interp(idx, idx[good], a[good])


def scene_cut(frames: np.ndarray, background: np.ndarray, ground_row: int) -> dict:
    """Whether the clip kept the studio: the share of frames whose ground line and backdrop stay
    near the first frame's (a clip that cuts to a new scene measures nothing)."""
    import cv2
    g0 = cv2.cvtColor(frames[0], cv2.COLOR_RGB2GRAY).astype(np.float32)
    kept = 0
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32)
        # the ground/backdrop boundary survives repainting when the camera holds
        row = np.abs(np.diff(g.mean(axis=1)))
        band = row[max(ground_row - 24, 0): ground_row + 24]
        kept += bool(band.max() > 0.25 * max(np.abs(np.diff(g0.mean(axis=1)))[max(ground_row - 24, 0): ground_row + 24].max(), 1.0))
    return dict(kept_share=kept / max(len(frames), 1))


def follow_mask(frames: np.ndarray, background: np.ndarray, mask0: np.ndarray, thresh: int = 30) -> dict:
    """A pasted asset's centre, bounding box and tilt per frame from the difference to the
    empty studio, restricted to the blob that overlaps where the asset last was."""
    import cv2
    T = len(frames)
    cx = np.full(T, np.nan); cy = np.full(T, np.nan); bottom = np.full(T, np.nan); top = np.full(T, np.nan)
    tilt = np.full(T, np.nan); area = np.full(T, np.nan)
    last = mask0.copy()
    bg = cv2.GaussianBlur(background, (0, 0), 3).astype(np.int16)
    for t in range(T):
        d = np.abs(cv2.GaussianBlur(frames[t], (0, 0), 1.5).astype(np.int16) - bg).max(axis=2) > thresh
        n, lab, stats, cents = cv2.connectedComponentsWithStats(d.astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        overlap = np.bincount(lab[cv2.dilate(last.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)], minlength=n)
        overlap[0] = 0
        keep = [i for i in range(1, n) if overlap[i] > 0 and stats[i, cv2.CC_STAT_AREA] > 0.02 * mask0.sum()]
        if not keep:
            continue
        m = np.isin(lab, keep)
        ys, xs = np.nonzero(m)
        cx[t], cy[t] = xs.mean(), ys.mean(); bottom[t], top[t] = ys.max(), ys.min(); area[t] = len(xs)
        if len(xs) > 20:
            c = np.cov(np.c_[xs - xs.mean(), ys - ys.mean()].T)
            w, v = np.linalg.eigh(c)
            ax = v[:, 1]
            tilt[t] = float(np.arctan2(ax[1], ax[0]))
        last = m
    return dict(x=cx, y=cy, bottom=bottom, top=top, tilt=tilt, area=area, seen=float(np.isfinite(cx).mean()))


def settle(small: np.ndarray, search: float = 0.4, margin: int = 2, min_thr: float = 0.06) -> dict:
    """Where a clip's opening re-draw is over: from the frame-to-frame change of the object's silhouette
    (`small`: (T, h, w) bool masks, coarse). A video model often opens on a cross-fade from the given first
    frame to a picture of its own (a new, more detailed object, another one sliding in, the backdrop
    repainted); after that the change falls to the clip's own flutter level and stays there.

    The change at frame t is |m_t xor m_t-1| over the larger of the two areas. The threshold is above the change
    typical of the clip's second half (1.6 x its median and 1.25 x its 95th percentile, at least `min_thr`); the start is two frames after
    the last frame in the first `search` share of the clip that changed more than that. A later jump far
    above the flutter (a cut) ends the readable stretch.
    {"start", "end", "thr", "base", "change" (per frame, rounded), "why"}"""
    T = len(small)
    c = np.zeros(T)
    for t in range(1, T):
        a, b = small[t - 1], small[t]
        c[t] = float((a ^ b).sum()) / max(float(a.sum()), float(b.sum()), 1.0)
    late = c[T // 2:] if T >= 4 else c
    base = float(np.median(late)) if len(late) else 0.0
    thr = max(1.6 * base, 1.25 * float(np.percentile(late, 95)) if len(late) else 0.0, min_thr)
    lim = max(int(search * T), 1)
    # a re-draw lasts several frames; one frame of flutter above the line is not one (a running median of three)
    sm = np.array([np.median(c[max(t - 1, 1): t + 2]) if t else 0.0 for t in range(T)])
    over = np.nonzero(sm[1:lim] > thr)[0] + 1
    start = int(min(over[-1] + margin, T - 1)) if len(over) else 0
    why = f"the opening {start} frames re-draw the object (change up to {c[1:lim].max():.2f}, flutter {base:.2f})" if start else "no opening re-draw"
    end = T
    cut = np.nonzero(c[max(start, lim):] > max(2.5 * thr, 0.35))[0]
    if len(cut):
        end = int(cut[0] + max(start, lim))
        why += f"; a jump at frame {end} (change {c[end]:.2f}) ends it"
    return dict(start=start, end=end, thr=round(thr, 3), base=round(base, 3), change=[round(float(x), 3) for x in c], why=why)


def _far_lean(rx: np.ndarray, ry: np.ndarray, cx: float, foot_y: float) -> float:
    """Where the upper part points, in degrees from upright about the foot (+ = to the right, downwind):
    the centroid of the pixels furthest from the foot (also when it lies flat). Needs no other frame."""
    d = np.hypot(rx - cx, foot_y - ry)
    far = d >= 0.6 * np.percentile(d, 97)
    return float(np.degrees(np.arctan2(rx[far].mean() - cx, foot_y - ry[far].mean())))


TRUNK_BAND = (0.02, 0.14)          # the rows read for the trunk: this share of the drawn height above the ground line


def _trunk(root: np.ndarray, rows: slice, gap: int = 2) -> tuple[float, float, float]:
    """(centre column, width in px, number of separate stems) of the rooted part in the band just above the ground:
    each row's runs of plant (gaps of `gap` px or less closed), the medians over the rows that hold any. nan where none do."""
    xs, ws, runs = [], [], []
    for row in root[rows]:
        c = np.flatnonzero(row)
        if not len(c):
            continue
        cuts = np.flatnonzero(np.diff(c) > gap) + 1
        seg = [q for q in np.split(c, cuts) if len(q) >= 2]
        if not seg:
            continue
        xs.append(float(np.mean(np.concatenate(seg)))); ws.append(float(sum(len(q) for q in seg))); runs.append(len(seg))
    if not xs:
        return float("nan"), float("nan"), float("nan")
    return float(np.median(xs)), float(np.median(ws)), float(np.median(runs))


def _parts(frame: np.ndarray, edge: int, ground: int, kernel: np.ndarray, zone: np.ndarray, thresh: int):
    """One frame: (silhouette, its part on the foot, n, labels, stats, the foot's label ids, the per-row backdrop (H, 3))."""
    import cv2
    f = frame.astype(np.int16)
    # three guesses at each row's backdrop, the middle one kept: a hand at one edge fools one
    bg = np.median(np.stack([np.median(f[:, :edge], axis=1), np.median(f[:, -edge:], axis=1), np.median(f, axis=1)]), axis=0)
    m = np.abs(f - bg[:, None, :]).max(axis=2) > thresh
    m[ground:] = False
    near = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, kernel)        # thin stems break up in a clip's blur
    n, lab, stats, _ = cv2.connectedComponentsWithStats(near, connectivity=8)
    ids = [i for i in np.unique(lab[zone & (near > 0)]) if i]
    root = np.isin(lab, ids) & m if ids else np.zeros_like(m)
    return m, root, n, lab, stats, ids, bg


def rooted_silhouette(frame: np.ndarray, mask0: np.ndarray, base_px, thresh: int = 34) -> tuple[np.ndarray, np.ndarray]:
    """(the part of `frame`'s silhouette on the foot that `mask0` stands on, a backdrop image for the frame: each row's
    backdrop colour above the ground line, the frame itself below it). The same rules as `standing`, for one frame."""
    H, W = frame.shape[:2]
    ys, xs = np.nonzero(mask0)
    h_px = float(ys.max() - ys.min() + 1)
    foot_y = int(min(base_px[1], ys.max() + 1)); ground = int(foot_y - max(0.015 * H, 3))
    fx = np.nonzero(mask0[max(ground - int(0.08 * h_px), 0): ground].any(axis=0))[0]
    cx = float(np.median(fx)) if len(fx) else float(base_px[0])
    reach = max(0.5 * (fx.max() - fx.min()) if len(fx) else 0.0, 0.06 * h_px) + 0.06 * h_px
    k = max(int(round(0.025 * h_px)) | 1, 3)
    zone = np.zeros((H, W), bool); zone[max(ground - int(0.10 * h_px), 0): ground, max(int(cx - reach), 0): int(cx + reach) + 1] = True
    _, root, *_, bg = _parts(frame, max(int(0.06 * W), 6), ground, np.ones((k, k), np.uint8), zone, thresh)
    back = frame.copy()
    back[:ground] = np.repeat(bg[:ground, None, :], W, axis=1).clip(0, 255).astype(np.uint8)
    return root, back


def standing(frames: np.ndarray, mask0: np.ndarray, base_px, thresh: int = 34, settle_at=6) -> dict:
    """What still stands on its root, frame by frame: the object's silhouette against the frame's
    own backdrop (per row, from the two edges and the whole row: the video model repaints the studio),
    and of it the part connected to the foot (its main component: leaves torn off and blown away are
    not the plant). All shares are of the plant as the clip first holds it (the median over the frames
    just after `settle_at`).

    settle_at: a frame number, or "auto": the opening re-draw found by `settle` is skipped, the plant
    as the clip settles on it is the reference, and frames after a later cut are dropped.

    {"height", "area" (rooted part, shares), "loose" (area not connected to the foot, share),
     "loose_lee" (of that, the part right of the foot: downwind), "pieces" (loose pieces per frame), "lean" (degrees from the first pose, of the rooted part's upper
     half about the foot, positive downwind = to the right), "lean_abs" (the same with no reference: the
     pose itself), "lean_drawn" (that pose in the drawn first frame), "intruder" (area that came in
     through the left or the top edge, share), "settled_at", "settle" (auto only),
     "h0_vs_drawn", "a0_vs_drawn" (against the drawn first frame),
     "trunk_x", "trunk_w", "trunk_runs" (per frame: the rooted part's centre column, width and number of separate stems in
     the band just above the ground, TRUNK_BAND), "trunk0" (their medians over the frames the shares are of), "h_px"}"""
    import cv2
    T, H, W = frames.shape[:3]
    ys, xs = np.nonzero(mask0)
    h_px = float(ys.max() - ys.min() + 1)
    foot_y = int(min(base_px[1], ys.max() + 1)); ground = int(foot_y - max(0.015 * H, 3))
    foot = mask0[max(ground - int(0.08 * h_px), 0): ground]
    fx = np.nonzero(foot.any(axis=0))[0]
    cx = float(np.median(fx)) if len(fx) else float(base_px[0])
    reach = max(0.5 * (fx.max() - fx.min()) if len(fx) else 0.0, 0.06 * h_px) + 0.06 * h_px
    edge = max(int(0.06 * W), 6)
    k = max(int(round(0.025 * h_px)) | 1, 3)
    kernel = np.ones((k, k), np.uint8)
    hh = np.zeros(T); aa = np.zeros(T); loose = np.zeros(T); lean = np.full(T, np.nan); enter = np.zeros(T); pieces = np.zeros(T); lee = np.zeros(T)
    drawn = mask0.copy(); drawn[ground:] = False
    small = np.zeros((T, max(H // 4, 1), max(W // 4, 1)), bool)
    min_piece = max(int(0.0002 * h_px * h_px), 4)
    zone = np.zeros((H, W), bool); zone[max(ground - int(0.10 * h_px), 0): ground, max(int(cx - reach), 0): int(cx + reach) + 1] = True
    band = slice(max(int(ground - TRUNK_BAND[1] * h_px), 0), max(int(ground - TRUNK_BAND[0] * h_px), 1))
    tx = np.full(T, np.nan); tw = np.full(T, np.nan); tr = np.full(T, np.nan)
    for t in range(T):
        m, root, n, lab, stats, ids, _ = _parts(frames[t], edge, ground, kernel, zone, thresh)
        small[t] = cv2.resize(m.astype(np.uint8), (small.shape[2], small.shape[1]), interpolation=cv2.INTER_AREA) > 0
        away = m & ~root
        aa[t] = root.sum(); loose[t] = away.sum(); lee[t] = away[:, int(round(cx)):].sum()
        tx[t], tw[t], tr[t] = _trunk(root, band)
        if root.sum() >= 12:
            ry, rx = np.nonzero(root)
            top = np.percentile(ry, 1.0)
            hh[t] = max(foot_y - top, 0.0)
            # the upper half by distance from the foot: where the plant points, also when it lies flat
            lean[t] = _far_lean(rx, ry, cx, foot_y)
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if i not in ids and a >= min_piece:
                pieces[t] += 1
            if i not in ids and a > 0 and ((x <= edge + 2 and w < 0.9 * W) or y <= 1):
                enter[t] += a
    st_auto = None
    if settle_at == "auto":
        st_auto = settle(small)
        s0, end = st_auto["start"], st_auto["end"]
        hh, aa, loose, lean, enter, pieces, lee, tx, tw, tr = (x[:end] for x in (hh, aa, loose, lean, enter, pieces, lee, tx, tw, tr))
        T = end
        s = slice(min(s0, T - 1), min(s0 + 12, T))
    else:
        s = slice(min(int(settle_at), T - 1), min(int(settle_at) + 6, T))
    h0 = float(np.median(hh[s])) or 1.0; a0 = float(np.median(aa[s])) or 1.0
    l0 = float(np.nanmedian(lean[:3])) if np.isfinite(lean[:3]).any() else 0.0
    dy, dx = np.nonzero(drawn)
    l_drawn = _far_lean(dx, dy, cx, foot_y) if len(dy) >= 12 else 0.0
    out = dict(height=hh / h0, area=aa / a0, loose=loose / a0, loose_lee=lee / a0, pieces=pieces, lean=lean - l0, lean_abs=lean, lean_drawn=l_drawn,
               intruder=enter / a0, settled_at=s.start,
               h0_vs_drawn=h0 / max(foot_y - np.percentile(dy, 1.0), 1.0) if len(dy) else 0.0, a0_vs_drawn=a0 / max(float(drawn.sum()), 1.0),
               trunk_x=tx, trunk_w=tw, trunk_runs=tr, h_px=h_px,
               trunk0=tuple(float(np.nanmedian(x[s])) if np.isfinite(x[s]).any() else float("nan") for x in (tx, tw, tr)))
    if st_auto is not None:
        out["settle"] = st_auto
    return out


# a redrawn plant still reads when it keeps its size: its height within this of the drawn one (the wind ladder
# compares rungs, so a plant redrawn at the same height on every rung is still the same question); a model
# that adds leaves to a sparse render doubles its area, so the area is looser
REDRAWN_HEIGHT = (0.75, 1.35)
REDRAWN_AREA = (0.4, 3.0)


def failure(st: dict, redraw_ok: bool = False) -> dict:
    """How the plant ended, from `standing`: {"ok", "why", "outcome": "snapped" | "over" | "bent",
    "snap_at" (the stump's share of its height), "lean_deg" (the furthest it leaned while whole),
    "at_frame"}. Not ok where the silhouette changes as no wind could change it, or says nothing clear.
    redraw_ok: the clip may open by redrawing the plant (standing(settle_at="auto") skipped it and took
    the settled plant as the reference); it must still be drawn at about the same height, and only what
    enters after it settled counts as an intruder."""
    h, a, loose, lean = (np.asarray(st[k], float) for k in ("height", "area", "loose", "lean"))
    T = len(h); s0 = int(st["settled_at"])
    out: dict = dict(ok=False, why=None, outcome=None)
    if T < 24:
        return dict(out, why="the clip is too short")
    if redraw_ok:
        if not REDRAWN_HEIGHT[0] <= st["h0_vs_drawn"] <= REDRAWN_HEIGHT[1] or not REDRAWN_AREA[0] <= st["a0_vs_drawn"] <= REDRAWN_AREA[1]:
            return dict(out, why=f"the plant is redrawn at another size (height x{st['h0_vs_drawn']:.2f}, area x{st['a0_vs_drawn']:.2f} the drawn one)")
    elif not 0.8 <= st["h0_vs_drawn"] <= 1.25 or not 0.55 <= st["a0_vs_drawn"] <= 1.8:
        return dict(out, why=f"the plant is redrawn at the start (height x{st['h0_vs_drawn']:.2f}, area x{st['a0_vs_drawn']:.2f} the drawn one)")
    if T - s0 < 24:
        return dict(out, why=f"only {T - s0} frames after the opening re-draw")
    end = slice(int(T * 0.85), T)
    h1, a1 = float(np.median(h[end])), float(np.median(a[end]))
    ln = lean[end][np.isfinite(lean[end])]
    l1 = float(np.median(ln)) if len(ln) else float("nan")
    out.update(end_height=round(h1, 3), end_area=round(a1, 3), end_lean_deg=None if _nan(l1) else round(l1, 1),
               peak_loose=round(float(loose[s0:].max()), 3))
    whole = np.nonzero((a < 0.8) | (h < 0.55))[0]
    whole = whole[whole >= s0]
    first = int(whole[0]) if len(whole) else T                      # the first frame in which something has given way
    if np.median(st["intruder"][s0: max(first, s0 + 1)] > 0.05) > 0 or (np.asarray(st["intruder"])[s0 if redraw_ok else 0: first] > 0.12).sum() >= 3:
        return dict(out, why="something enters the picture before the plant fails")
    if h[s0:].max() > 1.35 or a[s0:].max() > 1.7:
        return dict(out, why=f"the plant grows (height x{h[s0:].max():.2f}, area x{a[s0:].max():.2f})")
    if abs(float(np.median(h[int(T * 0.75): int(T * 0.85)])) - h1) > 0.2:
        return dict(out, why="it has not settled by the end of the clip")
    leaning = not _nan(l1) and abs(l1) > 50.0
    if h1 >= 0.7 and a1 >= 0.7 and not leaning:
        # whole at the end; how far it went is what it can take
        top = lean[s0:][np.isfinite(lean[s0:])]
        return dict(out, ok=True, outcome="bent", survived_lean_deg=round(float(np.percentile(np.abs(top), 98)), 1))
    gone = a1 <= 0.8                                                 # some of it is no longer on the root
    if gone and not leaning and 0.10 <= h1 <= 0.85:
        if loose[s0:].max() < 0.08:
            return dict(out, why="its top vanishes without a piece coming away")
        # the frame from which the rooted part stays small
        k = T - 1
        while k > s0 and a[k] <= 0.5 * (1.0 + a1):
            k -= 1
        before = lean[s0: k + 1][np.isfinite(lean[s0: k + 1])]
        return dict(out, ok=True, outcome="snapped", snap_at=round(h1, 3), at_frame=int(k + 1),
                    lean_deg=round(float(np.percentile(np.abs(before), 98)), 1) if len(before) >= 3 else None)
    if leaning and a1 >= 0.45 or h1 < 0.10 and loose[s0:].max() > 0.4:
        k = int(np.nonzero((h < 0.6) | (np.abs(np.nan_to_num(lean)) > 50.0))[0].min(initial=T - 1))
        return dict(out, ok=True, outcome="over", at_frame=k)
    return dict(out, why="neither whole, nor down, nor a clean stump at the end")


def _nan(v: float) -> bool:
    return v != v


def contact_sheet(frames: np.ndarray, fps: float, count: int = 8, width: int = 320, overlay=None):
    """`count` frames evenly through the clip, time-stamped, two rows; `overlay(i, bgr)` may draw on each."""
    import cv2
    from PIL import Image
    idx = np.linspace(0, len(frames) - 1, count).round().astype(int)
    tiles = []
    for i in idx:
        f = cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR)
        if overlay is not None:
            overlay(int(i), f)
        h = int(round(width * f.shape[0] / f.shape[1]))
        f = cv2.resize(f, (width, h), interpolation=cv2.INTER_AREA)
        cv2.putText(f, f"{i / fps:.2f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(f, f"{i / fps:.2f}s", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    half = (count + 1) // 2
    rows = [np.concatenate(tiles[:half], axis=1), np.concatenate(tiles[half:] + [np.zeros_like(tiles[0])] * (2 * half - count), axis=1)]
    return Image.fromarray(np.concatenate(rows, axis=0))
