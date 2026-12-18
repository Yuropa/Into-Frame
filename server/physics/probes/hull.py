"""How much of a model lies below a given height: the volume a floating thing displaces when it
sits that deep, read from its own mesh.

A hull is often an open shell (no deck, no inside faces), so the mesh is not closed and a solid
volume cannot be taken from it directly. Instead it is cut by horizontal planes; each cut, drawn
from above on a fine grid, outlines the hull at that height, and the outline filled in is the
area water cannot enter. Volume below a height is the sum of the
slab areas times their thickness. Heights are measured up from the model's lowest point.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def profile(path: Path, slabs: int = 80, grid: int = 200) -> dict:
    """{"height_units", "y": slab tops (model units from the base), "area": filled area per slab
    (units^2), "volume": volume below each slab top (units^3)}."""
    import trimesh
    from pipeline.dynamics import clip as clip_mod
    v, f, _ = clip_mod.load_asset(Path(path))
    return profile_of(trimesh.Trimesh(v, f, process=False), slabs, grid)


def profile_of(tm, slabs: int = 80, grid: int = 200, points: int = 0, seed: int = 0) -> dict:
    """The same from a trimesh: per slab, the mesh cut by the plane at the slab's middle height
    (the outline as segments, drawn on a grid seen from above), filled in."""
    import cv2
    from scipy import ndimage
    import trimesh
    lo, hi = tm.bounds
    H = float(hi[1] - lo[1])
    if H <= 0:
        raise ValueError("a flat model")
    span = float(max(hi[0] - lo[0], hi[2] - lo[2]))
    pitch = span / grid
    dy = H / slabs
    area = np.zeros(slabs)
    for s in range(slabs):
        y = lo[1] + (s + 0.5) * dy
        try:
            seg = trimesh.intersections.mesh_plane(tm, [0, 1, 0], [0, y, 0])
        except Exception:  # noqa: BLE001 -- nothing cut here
            continue
        if len(seg) == 0:
            continue
        g = np.zeros((grid + 3, grid + 3), np.uint8)
        px = np.round((np.asarray(seg)[:, :, [0, 2]] - [lo[0], lo[2]]) / pitch).astype(np.int32) + 1
        cv2.polylines(g, [p.reshape(-1, 1, 2) for p in px], False, 1, 1)
        g = ndimage.binary_closing(g.astype(bool), iterations=1)
        g = ndimage.binary_fill_holes(g)
        area[s] = float(g.sum()) * pitch * pitch
    ys = (np.arange(slabs) + 1) * dy
    return dict(height_units=H, y=ys.tolist(), area=area.tolist(), volume=np.cumsum(area * dy).tolist())


def below(prof: dict, depth_units: float) -> tuple[float, float]:
    """(volume below `depth_units` from the base, the waterline area there), in model units."""
    y = np.asarray(prof["y"]); vol = np.asarray(prof["volume"]); area = np.asarray(prof["area"])
    d = float(np.clip(depth_units, 0.0, prof["height_units"]))
    v = float(np.interp(d, np.r_[0.0, y], np.r_[0.0, vol]))
    a = float(np.interp(d, y - 0.5 * (y[1] - y[0] if len(y) > 1 else y[0]), area))
    return v, a
