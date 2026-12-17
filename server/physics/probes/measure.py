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


def standing(frames: np.ndarray, mask0: np.ndarray, base_px, thresh: int = 34, settle: int = 6) -> dict:
    """What still stands on its root, frame by frame: the object's silhouette against the frame's
    own backdrop (per row, from the two edges and the whole row: the video model repaints the studio),
    and of it the part connected to the foot. All shares are of the plant as the clip first holds
    it (the median over the frames just after `settle`).

    {"height", "area" (rooted part, shares), "loose" (area not connected to the foot, share),
     "lean" (degrees from the first pose, of the rooted part's upper half about the foot, positive
     downwind = to the right), "intruder" (area that came in through the left or the top edge, share),
     "h0_vs_drawn", "a0_vs_drawn" (against the drawn first frame)}"""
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
    hh = np.zeros(T); aa = np.zeros(T); loose = np.zeros(T); lean = np.full(T, np.nan); enter = np.zeros(T)
    drawn = mask0.copy(); drawn[ground:] = False
    for t in range(T):
        f = frames[t].astype(np.int16)
        # three guesses at each row's backdrop, the middle one kept: a hand at one edge fools one
        bg = np.median(np.stack([np.median(f[:, :edge], axis=1), np.median(f[:, -edge:], axis=1), np.median(f, axis=1)]), axis=0)
        m = np.abs(f - bg[:, None, :]).max(axis=2) > thresh
        m[ground:] = False
        near = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, kernel)        # thin stems break up in a clip's blur
        n, lab, stats, _ = cv2.connectedComponentsWithStats(near, connectivity=8)
        zone = np.zeros_like(m); zone[max(ground - int(0.10 * h_px), 0): ground, max(int(cx - reach), 0): int(cx + reach) + 1] = True
        ids = [i for i in np.unique(lab[zone & (near > 0)]) if i]
        root = np.isin(lab, ids) & m if ids else np.zeros_like(m)
        away = m & ~root
        aa[t] = root.sum(); loose[t] = away.sum()
        if root.sum() >= 12:
            ry, rx = np.nonzero(root)
            top = np.percentile(ry, 1.0)
            hh[t] = max(foot_y - top, 0.0)
            # the upper half by distance from the foot: where the plant points, also when it lies flat
            d = np.hypot(rx - cx, foot_y - ry); far = d >= 0.6 * np.percentile(d, 97)
            lean[t] = np.degrees(np.arctan2(rx[far].mean() - cx, foot_y - ry[far].mean()))
        for i in range(1, n):
            x, y, w, h, a = stats[i]
            if i not in ids and a > 0 and ((x <= edge + 2 and w < 0.9 * W) or y <= 1):
                enter[t] += a
    s = slice(min(settle, T - 1), min(settle + 6, T))
    h0 = float(np.median(hh[s])) or 1.0; a0 = float(np.median(aa[s])) or 1.0
    l0 = float(np.nanmedian(lean[:3])) if np.isfinite(lean[:3]).any() else 0.0
    dy = np.nonzero(drawn)[0]
    return dict(height=hh / h0, area=aa / a0, loose=loose / a0, lean=lean - l0, intruder=enter / a0, settled_at=s.start,
                h0_vs_drawn=h0 / max(foot_y - np.percentile(dy, 1.0), 1.0) if len(dy) else 0.0, a0_vs_drawn=a0 / max(float(drawn.sum()), 1.0))


def failure(st: dict) -> dict:
    """How the plant ended, from `standing`: {"ok", "why", "outcome": "snapped" | "over" | "bent",
    "snap_at" (the stump's share of its height), "lean_deg" (the furthest it leaned while whole),
    "at_frame"}. Not ok where the silhouette changes as no wind could change it, or says nothing clear."""
    h, a, loose, lean = (np.asarray(st[k], float) for k in ("height", "area", "loose", "lean"))
    T = len(h); s0 = int(st["settled_at"])
    out: dict = dict(ok=False, why=None, outcome=None)
    if T < 24:
        return dict(out, why="the clip is too short")
    if not 0.8 <= st["h0_vs_drawn"] <= 1.25 or not 0.55 <= st["a0_vs_drawn"] <= 1.8:
        return dict(out, why=f"the plant is redrawn at the start (height x{st['h0_vs_drawn']:.2f}, area x{st['a0_vs_drawn']:.2f} the drawn one)")
    end = slice(int(T * 0.85), T)
    h1, a1 = float(np.median(h[end])), float(np.median(a[end]))
    ln = lean[end][np.isfinite(lean[end])]
    l1 = float(np.median(ln)) if len(ln) else float("nan")
    out.update(end_height=round(h1, 3), end_area=round(a1, 3), end_lean_deg=None if _nan(l1) else round(l1, 1),
               peak_loose=round(float(loose[s0:].max()), 3))
    whole = np.nonzero((a < 0.8) | (h < 0.55))[0]
    whole = whole[whole >= s0]
    first = int(whole[0]) if len(whole) else T                      # the first frame in which something has given way
    if np.median(st["intruder"][s0: max(first, s0 + 1)] > 0.05) > 0 or (np.asarray(st["intruder"])[: first] > 0.12).sum() >= 3:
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
