"""A picture's own frame, mount or bare canvas edge, found and cut off before the pipeline
reads the image.

A reproduction of a painting often keeps a strip of mount and unpainted canvas all the way
round (Van Gogh's Irises: 8 px of grey mount, then 10 to 25 px of bare canvas). The panorama
generator reads that strip as the edge of a picture hanging on a wall and paints a room round
it. A photograph has no such strip: its sky can be as even as a mount along the top, so a
border counts only when all four sides have one and their outermost lines share a colour."""
from __future__ import annotations

import numpy as np


def _strip_depth(lines: np.ndarray, even_std: float, max_lines: int, max_gap: int = 6) -> int:
    """How many lines from this edge belong to an even strip: `lines` is (n, length, 3), edge
    first. A line is even when its colour varies little along its length; up to max_gap
    uneven lines are bridged (a shadowed outer edge, a seam between mount and canvas), and
    the strip ends at the last even line before a longer uneven run."""
    std = lines.std(axis=1).mean(axis=1)
    depth, gap = 0, 0
    for i in range(min(max_lines + 1, len(std))):
        if std[i] < even_std:
            depth, gap = i + 1, 0
        else:
            gap += 1
            if gap > max_gap:
                break
    return depth


def frame_border(rgb, even_std: float = 22.0, max_fraction: float = 0.06, min_px: int = 3,
                 edge_colour_tolerance: float = 45.0) -> tuple[int, int, int, int]:
    """(left, top, right, bottom) pixels of border to cut, or zeros when the image has none.
    A border needs an even strip of at least min_px on every side, each under max_fraction of
    that dimension's length, and outermost lines within edge_colour_tolerance of one another."""
    a = np.asarray(rgb, dtype=np.float32)[..., :3]
    h, w = a.shape[:2]
    my, mx = int(h * max_fraction), int(w * max_fraction)
    top = _strip_depth(a[:my + 2], even_std, my)
    bottom = _strip_depth(a[::-1][:my + 2], even_std, my)
    left = _strip_depth(a.transpose(1, 0, 2)[:mx + 2], even_std, mx)
    right = _strip_depth(a.transpose(1, 0, 2)[::-1][:mx + 2], even_std, mx)
    sides = (left, top, right, bottom)
    if min(sides) < min_px or top >= my or bottom >= my or left >= mx or right >= mx:
        return 0, 0, 0, 0
    edges = np.stack([a[0].mean(0), a[-1].mean(0), a[:, 0].mean(0), a[:, -1].mean(0)])
    if float(np.abs(edges - edges.mean(0)).max()) > edge_colour_tolerance:
        return 0, 0, 0, 0
    return sides


def trim_frame_border(image, pad_px: int = 2):
    """The PIL image without its border (and the border found), or the image itself."""
    l, t, r, b = frame_border(image.convert("RGB"))
    if not (l or t or r or b):
        return image, (0, 0, 0, 0)
    w, h = image.size
    return image.crop((l + pad_px, t + pad_px, w - r - pad_px, h - b - pad_px)), (l, t, r, b)
