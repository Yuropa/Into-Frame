"""The bed a wave meets: deep where the water goes on, shelving to a beach, steep at a rock's
foot, and then the real ground over the water line, so that water can run up it and back.

The sheet of a photographed water is flat and ends at the water line; what lies under it was
never seen. Its depth is taken from how far the shore is and what sort of shore that is.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import distance_transform_edt, label

BEACH_SLOPE = 0.07          # sand at the water's edge: 1 in 14
BEACH_A = 0.30              # Dean's profile of a sandy shore, depth = A x^(2/3)
ROCK_FOOT_M = 2.0           # water at the foot of a rock or a wall
ROCK_SLOPE = 0.15
EDGE_CELLS = 10             # an open side's rim: ground under STEEP_M there is taken for more sea
STEEP_M = 1.0               # ground this far over the water within a cell or two of it is a face, not a beach


def beyond(wet: np.ndarray, open_edges, land_m: np.ndarray | None = None) -> np.ndarray:
    """Cells outside the sheet on its open sides (-x, +x, -z, +z), and the unseen ones joined to
    them (a round sheet's corners): more water, not land."""
    out = np.zeros_like(wet)
    xs, zs = np.where(wet.any(0))[0], np.where(wet.any(1))[0]
    if len(xs) == 0:
        return out
    if open_edges[0]: out[:, :xs[0]] = True
    if open_edges[1]: out[:, xs[-1] + 1:] = True
    if open_edges[2]: out[:zs[0], :] = True
    if open_edges[3]: out[zs[-1] + 1:, :] = True
    if land_m is not None and out.any():
        # the sheet's far rim is ragged, and what little ground shows there is no coast
        low = ~wet & ~(land_m > STEEP_M)
        near = np.zeros_like(wet)
        for side, s in enumerate((np.s_[:, :xs[0] + EDGE_CELLS], np.s_[:, max(xs[-1] + 1 - EDGE_CELLS, 0):], np.s_[:zs[0] + EDGE_CELLS, :], np.s_[max(zs[-1] + 1 - EDGE_CELLS, 0):, :])):
            if open_edges[side]: near[s] = True
        parts, _ = label(out | (low & near) | (~wet & ~np.isfinite(land_m)))
        out = np.isin(parts, np.unique(parts[out]))
    return out


def shore_bed(wet: np.ndarray, land_m: np.ndarray, dx: float, cap_m: float, open_edges) -> np.ndarray:
    """Bed height over the rest level (m), negative under water.

    wet     the sheet's cells
    land_m  the ground's height over the rest level; NaN where nothing is known
    """
    out = beyond(wet, open_edges, land_m)
    land = ~wet & ~out
    known = land & np.isfinite(land_m)
    h = np.where(known, land_m, 0.0)
    if known.any():                                           # unseen ground is as high as the nearest seen
        i = distance_transform_edt(~known, return_distances=False, return_indices=True)
        h = h[tuple(i)]
    else:
        h = np.full(wet.shape, 1.5)
    # A face or a beach: what the ground does within two cells of the water.
    to_water, nearest = distance_transform_edt(~wet, return_indices=True)
    rim = land & (to_water <= 2.3)
    steep = rim & (h > STEEP_M)
    far = np.full(wet.shape, 1e6)
    to_beach = distance_transform_edt(~(rim & ~steep)) * dx if (rim & ~steep).any() else far
    to_rock = distance_transform_edt(~steep) * dx if steep.any() else far
    x = np.maximum(to_beach - 0.5 * dx, 0.0)
    sand = np.minimum(BEACH_SLOPE * x + 0.03, BEACH_A * np.power(x, 2.0 / 3.0) + 0.03)
    rock = ROCK_FOOT_M + ROCK_SLOPE * np.maximum(to_rock - dx, 0.0)
    depth = np.minimum(np.minimum(sand, rock), cap_m)
    # ground a hair over the water is wet sand: never under the line, or the sea would stand on it
    return np.where(land, np.maximum(h, 0.02), np.where(out, 1.5, -depth))
