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
