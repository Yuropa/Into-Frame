"""The far band of a photograph as relief geometry that wears the photograph: the measuring and the meshing.

What the pipeline builds far off inside the photographed cone -- rows of library trees, lengths of quay wall, house
fronts, lamps -- is generic fill: it stands where the photograph has a treeline, a wall and buildings, but it is not
them, and from the photograph's place the eye sees round lollipop trees on a plain grey wall where the picture has a
dense, uneven canopy over a shaded quay. Far away, where a few steps change the view by a degree or two, the
photograph itself is the better model. This module finds that band and stands the photograph up there as solid
relief: the fill's own depth (where the built scene put the bank) smoothed into one surface, each photographed crown
bulging toward the viewer by its own measured width, sky cut away by the photograph's own sky, and whatever a model
stands in for (a moored boat, a person the pipeline erased) painted out of the texture under it.

Two pixel grids meet here: the render's (a pinhole camera, photo_camera.json) and the photograph's as the panorama
embedded it (linear in angle, scene_continuity.anchor.Rays). Every surface that wears the panorama wears it through
the second, so the relief does too: its vertices stand on render pixels, its UVs come from Rays.picture.

Pure numpy/scipy; the stage (far_bank.py) does the rendering and the scene edits.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

import numpy as np

# Classes that are never fill: the models made after one photographed thing, and what only floats or lies there.
STAND_IN_WORDS = {"boat", "ship", "barge", "buoy", "rock", "stone", "boulder", "landmark", "card", "formation", "person", "people", "animal", "vehicle", "car"}
SMALL_WORDS = {"flower", "plant", "grass", "reed", "fern", "mushroom"}


@dataclass
class Camera:
    """The render's photo camera (render-scene's photo_camera.json), server frame: columns right, up, forward."""
    R: np.ndarray
    pos: np.ndarray
    fx: float
    fy: float
    cx: float
    cy: float
    w: int
    h: int

    @classmethod
    def from_json(cls, d: dict) -> "Camera":
        return cls(np.asarray(d["rotation"], float), np.asarray(d["position"], float), float(d["fx"]), float(d["fy"]),
                   float(d["cx"]), float(d["cy"]), int(d["width"]), int(d["height"]))

    def rays(self, i, j) -> np.ndarray:
        """(..., 3) world directions through pixel centres (row i, column j), forward component 1."""
        i, j = np.asarray(i, float), np.asarray(j, float)
        c = np.stack([(j + 0.5 - self.cx) / self.fx, -(i + 0.5 - self.cy) / self.fy, np.ones(np.broadcast(i, j).shape)], -1)
        return c @ self.R.T

    def world(self, i, j, z) -> np.ndarray:
        """Points at z-depth z (metres along the view) through the pixels."""
        return self.pos + self.rays(i, j) * np.asarray(z, float)[..., None]

    def project(self, P) -> tuple:
        """(row, column, z-depth) of world points."""
        c = (np.asarray(P, float) - self.pos) @ self.R
        z = c[..., 2]
        safe = np.where(np.abs(z) > 1e-6, z, 1e-6)
        return self.cy - self.fy * c[..., 1] / safe - 0.5, self.cx + self.fx * c[..., 0] / safe - 0.5, z


class Frame:
    """The scene's frame round the camera (scene_continuity: x right, z ahead, turned by the skybox's yaw)."""

    def __init__(self, cam_pos, yaw_deg: float):
        self.cam = np.asarray(cam_pos, float)
        self.c, self.s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))

    def local(self, P) -> tuple:
        P = np.asarray(P, float)
        x, z = P[..., 0] - self.cam[0], P[..., 2] - self.cam[2]
        return x * self.c - z * self.s, P[..., 1], x * self.s + z * self.c

    def world_dir(self, lx, ly, lz) -> np.ndarray:
        return np.stack([lx * self.c + lz * self.s, ly, -lx * self.s + lz * self.c], -1)


class Angles:
    """A picture linear in angle (as the panorama embeds the photograph, and the panorama itself): its x spans the
    longitudes lon0..lon1 (degrees to the right), its y the depressions dep0..dep1 (degrees down), seen from cam_y.
    The photograph is Angles(-h/2, h/2, p - v/2, p + v/2); a panorama crop is its own angles."""

    def __init__(self, lon0: float, lon1: float, dep0: float, dep1: float, cam_y: float):
        self.lon0, self.lon1, self.dep0, self.dep1, self.cam_y = float(lon0), float(lon1), float(dep0), float(dep1), float(cam_y)

    @classmethod
    def of_rays(cls, rays) -> "Angles":
        return cls(-rays.h / 2, rays.h / 2, rays.p - rays.v / 2, rays.p + rays.v / 2, rays.cam_y)

    def angles(self, x, y):
        return self.lon0 + np.asarray(x, float) * (self.lon1 - self.lon0), self.dep0 + np.asarray(y, float) * (self.dep1 - self.dep0)

    def picture(self, x, y, z):
        lon = np.degrees(np.arctan2(x, z))
        dep = np.degrees(np.arctan2(self.cam_y - np.asarray(y, float), np.hypot(x, z)))
        return (lon - self.lon0) / (self.lon1 - self.lon0), (dep - self.dep0) / (self.dep1 - self.dep0)


def picture_of(P, frame: Frame, rays) -> tuple:
    """Photograph fractions (x, y) of world points, as the panorama has them."""
    lx, y, lz = frame.local(P)
    return rays.picture(lx, y, lz)


def photo_dirs(xf, yf, frame: Frame, rays) -> np.ndarray:
    """World directions of photograph fractions (the inverse of picture_of)."""
    lon, dep = rays.angles(xf, yf)
    lon, dep = np.radians(lon), np.radians(dep)
    return frame.world_dir(np.cos(dep) * np.sin(lon), -np.sin(dep), np.cos(dep) * np.cos(lon))


def render_to_photo(cam: Camera, frame: Frame, rays, photo_wh) -> tuple:
    """(rows, columns) in the photograph of every render pixel."""
    i, j = np.mgrid[0:cam.h, 0:cam.w]
    x, y = picture_of(cam.pos + cam.rays(i, j) * 100.0, frame, rays)
    return y * photo_wh[1] - 0.5, x * photo_wh[0] - 0.5


def photo_to_render(cam: Camera, frame: Frame, rays, photo_wh) -> tuple:
    """(rows, columns) in the render of every photograph pixel."""
    W, H = photo_wh
    py, px = np.mgrid[0:H, 0:W]
    d = photo_dirs((px + 0.5) / W, (py + 0.5) / H, frame, rays)
    r, c, z = cam.project(cam.pos + d * 100.0)
    return np.where(z > 0, r, -1.0), np.where(z > 0, c, -1.0)


def sample(a: np.ndarray, rows, cols, outside=0):
    """Nearest-pixel lookup of a (H, W[, C]) array at fractional positions; `outside` off its edge."""
    r, c = np.rint(rows).astype(int), np.rint(cols).astype(int)
    ok = (r >= 0) & (r < a.shape[0]) & (c >= 0) & (c < a.shape[1])
    out = a[np.clip(r, 0, a.shape[0] - 1), np.clip(c, 0, a.shape[1] - 1)]
    if out.ndim > ok.ndim:
        ok = ok[..., None]
    return np.where(ok, out, outside)


# ── what is fill ──────────────────────────────────────────────────────────────

def is_fill(cls: str, copies: int, height_m: float, min_copies: int = 4, min_height_m: float = 1.5) -> bool:
    """A model the pipeline repeats as generic dressing (trees of a row, wall lengths, house fronts, lamps), tall
    enough to stand in a band, and not one made after a photographed thing (boats, rocks, landmarks, cards)."""
    words = set(re.split(r"[^a-z]+", str(cls).lower()))
    return copies >= min_copies and height_m >= min_height_m and not (words & STAND_IN_WORDS) and not (words & SMALL_WORDS)


# ── the band ──────────────────────────────────────────────────────────────────

def _runs_from(m: np.ndarray, reverse: bool) -> np.ndarray:
    """Per pixel, how many rows above (below if reverse) the nearest True of its column is; large where none."""
    H = m.shape[0]
    out = np.empty(m.shape, np.int32)
    run = np.full(m.shape[1], 10 ** 6, np.int32)
    rows = range(H - 1, -1, -1) if reverse else range(H)
    for r in rows:
        run = np.where(m[r], 0, run + 1)
        out[r] = run
    return out


def column_close(m: np.ndarray, gap: int) -> np.ndarray:
    """m with every vertical gap of at most `gap` pixels between two True pixels of a column filled."""
    up, down = _runs_from(m, False), _runs_from(m, True)
    return m | ((up + down) <= gap + 1) & (up < 10 ** 5) & (down < 10 ** 5)


def smooth_fill(z: np.ndarray, w: np.ndarray, sigma: float) -> tuple:
    """Normalised convolution: z averaged over the weights w, and the weight that reached each pixel."""
    from scipy.ndimage import gaussian_filter
    a = gaussian_filter(np.where(w > 0, z * w, 0.0), sigma)
    b = gaussian_filter(w.astype(np.float64), sigma)
    return a / np.maximum(b, 1e-9), b


def band(fill_vis: np.ndarray, kept_vis: np.ndarray, depth: np.ndarray, foliage_r: np.ndarray, sky_r: np.ndarray,
         near_m: float = 50.0, gap_frac: float = 0.05, rise_frac: float = 0.06, min_px: int = 40) -> dict:
    """Render-space masks of the far band. fill_vis / kept_vis: the render shows fill / another placed model there;
    depth: the render's z-depth (0 where only sky); foliage_r, sky_r: the photograph's leaves and sky, in render pixels.

    region: where the relief stands -- the far fill, the gaps of each column between its pieces, the photograph's
            leaves that rise over it (its canopy is taller than the built one), and what kept models hide of it
    front:  inside region, a kept model in front of the band (its photographed copy is painted out of the texture)
    zb:     the band's own depth, smooth, defined over region's box"""
    from scipy.ndimage import binary_closing, binary_opening, binary_propagation, label
    H = fill_vis.shape[0]
    A = fill_vis & (depth >= near_m)
    A = binary_opening(A, iterations=1)
    lab, n = label(A)
    if n:
        sizes = np.bincount(lab.ravel())
        A = A & (sizes[lab] >= min_px)
    if A.sum() < 20 * min_px:
        return {"region": np.zeros_like(A), "front": np.zeros_like(A), "zb": np.zeros(A.shape), "fill": A}
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    W = fill_vis.shape[1]
    zb, wgt = smooth_fill(depth, A.astype(float), 10.0)
    zl, _ = smooth_fill(depth, A.astype(float), 60.0)
    zb = np.where(wgt > 0.05, zb, zl)
    gap = max(int(gap_frac * H), 2)
    R = column_close(A, gap)
    rows = np.arange(H)[:, None]
    any_ = R.any(axis=0)
    top = np.where(any_, np.argmax(R, axis=0), H)
    bot = np.where(any_, H - 1 - np.argmax(R[::-1], axis=0), -1)
    win = max(int(0.08 * W), 3)
    span = (rows >= minimum_filter1d(top, win)[None]) & (rows <= maximum_filter1d(bot, win)[None])
    # Kept models in front of the band, within the span its columns have round about (a moored boat hides the
    # quay's foot): the relief goes on behind them, their photographed copies painted out of it.
    front = kept_vis & (depth > 0) & (depth < zb - 1.0) & span
    R = column_close(R | front, gap)
    behind = kept_vis & (depth >= zb + 20.0)
    near_fill = fill_vis & (depth > 0) & (depth < near_m)
    # The photograph's canopy round the built one: between its crowns, and over them as far as `rise_frac` of the
    # frame above the band's top round about.
    up = _runs_from(R, True)
    over = (rows >= minimum_filter1d(top, win)[None] - int(rise_frac * H)) & (rows <= maximum_filter1d(bot, win)[None])
    rise = foliage_r & ~sky_r & ~behind & ~near_fill & (over | (up <= int(rise_frac * H))) & ~(kept_vis & ~front)
    R = binary_propagation(R, mask=R | rise)
    R = binary_closing(R, iterations=2) & ~behind & ~near_fill & ~sky_r
    R[:, :1] = R[:, 1:2]
    R[:, -1:] = R[:, -2:-1]
    return {"region": R, "front": front & R, "zb": zb, "fill": A}


def crown_radius_m(top_rows: np.ndarray, zb_med: float, fx: float, lo: float = 1.5, hi: float = 8.0) -> float:
    """Half the median spacing of the crowns along the band's skyline (rows of its top, one a column, nan where
    none), in metres at the band's distance."""
    from scipy.signal import find_peaks
    t = np.asarray(top_rows, float)
    ok = np.isfinite(t)
    if ok.sum() < 20:
        return float(np.clip(4.0, lo, hi))
    from scipy.ndimage import gaussian_filter1d
    t = gaussian_filter1d(np.interp(np.arange(len(t)), np.flatnonzero(ok), t[ok]), 2.0)
    peaks, _ = find_peaks(-t, prominence=3.0, distance=8)
    if len(peaks) < 3:
        return float(np.clip(4.0, lo, hi))
    return float(np.clip(0.5 * np.median(np.diff(peaks)) * zb_med / fx, lo, hi))


def crowns(foliage_r: np.ndarray, lum: np.ndarray, region: np.ndarray, zb: np.ndarray, fx: float, radius_m: float) -> np.ndarray:
    """Metres each pixel of the band stands toward the viewer: every sunlit crown a dome as wide as it is (the
    shaded gaps of a canopy part one crown from the next), its trunks, walls and fronts flat."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    leaf = foliage_r & region
    if not leaf.any():
        return np.zeros(region.shape)
    mean, wgt = smooth_fill(lum, leaf.astype(float), 15.0)
    lit = leaf & (lum >= 0.85 * np.where(wgt > 1e-3, mean, lum))
    dt = distance_transform_edt(lit) * zb / fx
    rc = float(radius_m)
    d = np.minimum(dt, rc)
    dome = np.sqrt(np.maximum(d * (2 * rc - d), 0.0))
    return gaussian_filter(np.where(region, dome, 0.0), 1.5)


def behind_front(z: np.ndarray, front: np.ndarray, depth: np.ndarray, gap_m: float = 2.0) -> np.ndarray:
    """The relief's depth z kept at least `gap_m` behind the kept models in front of it (a tree that stands apart at
    the water must not sink into the bank's surface)."""
    from scipy.ndimage import grey_dilation
    if not front.any():
        return z
    floor = grey_dilation(np.where(front, depth + gap_m, 0.0), size=(9, 9))
    return np.where(floor > 0, np.maximum(z, floor), z)


def under_crowns(region: np.ndarray, leaf: np.ndarray, window_frac: float = 0.03, rise_frac: float = 0.015) -> np.ndarray:
    """True where a band pixel lies no higher than the photographed crowns about it: per column, the highest leaf of
    the band within a window `window_frac` of the width, less `rise_frac` of the height. Above that the picture shows
    what stands behind the trees (a mountain, a far city), which the backdrop already carries. Columns with no leaf
    near them (a wall, a building front) keep all of their band."""
    from scipy.ndimage import minimum_filter1d
    h, w = region.shape
    lv = region & leaf
    rows = np.arange(h, dtype=float)[:, None]
    top = np.where(lv.any(axis=0), np.argmax(lv, axis=0).astype(float), np.inf)
    win = max(int(round(window_frac * w)) | 1, 1)
    top = minimum_filter1d(np.where(np.isfinite(top), top, 1e9), win, mode="nearest")
    top = np.where(top >= 1e9, -np.inf, top - rise_frac * h)
    return rows >= top[None, :]


def edge_fade(xx: np.ndarray, width: int, frac: float, seed: int = 0, blob_px: float = 6.0) -> np.ndarray:
    """True where the relief's texels are dropped near the picture's left and right edges: within `frac` of the width
    the share dropped grows from none to all at the edge, in clumps about `blob_px` across (a straight cut reads as
    where the photograph ends)."""
    from scipy.ndimage import gaussian_filter
    x = (np.asarray(xx, float) + 0.5) / float(width)
    t = np.clip(np.maximum((frac - x) / frac, (x - (1 - frac)) / frac), 0.0, 1.0)
    n = gaussian_filter(np.random.default_rng(seed + 7).random(np.shape(xx)), blob_px)
    n = (n - n.min()) / max(float(n.max() - n.min()), 1e-9)
    return (t > 0) & (n < t)


# ── the photograph's own sky, at its resolution ──────────────────────────────

def sky_of_photo(photo: np.ndarray, coarse: np.ndarray, tol: float = 0.07) -> np.ndarray:
    """The photograph's sky (photo 0..1, (H, W, 3); coarse: the panorama's sky mask sampled at its pixels): the coarse
    mask's sure part, and near its edge every pixel within `tol` of the sky's own colour there; leaves never."""
    from scipy.ndimage import binary_dilation, binary_erosion
    from pipeline.scene_continuity.grade import foliage
    sure = binary_erosion(coarse, iterations=3)
    near = binary_dilation(coarse, iterations=6)
    if not sure.any():
        return coarse & ~foliage(photo)
    ref = np.stack([smooth_fill(photo[..., k], sure.astype(float), 12.0)[0] for k in range(3)], -1)
    close = np.linalg.norm(photo - ref, axis=-1) < tol
    sky = (sure | (near & close)) & ~foliage(photo)
    # only the open sky and what is joined to it: a pale patch on a wall far below is not sky
    from scipy.ndimage import label
    lab, n = label(sky)
    if n:
        big = np.bincount(lab.ravel()) >= max(0.002 * sky.size, 50)
        keep = np.zeros(n + 1, bool)
        keep[np.unique(lab[0])] = True
        keep |= big
        keep[0] = False
        sky = keep[lab]
    return sky


# ── the mesh ─────────────────────────────────────────────────────────────────

def grid_mesh(cam: Camera, region: np.ndarray, z: np.ndarray, step: int = 4, jump: float = 0.08) -> tuple:
    """(vertices (n, 3) world, faces (m, 3), node rows, node columns) of a vertex grid every `step` render pixels over
    the region (grown by a step), faces dropped across depth steps of more than `jump` of their depth."""
    from scipy.ndimage import binary_dilation
    rows, cols = np.nonzero(region)
    if not len(rows):
        return np.zeros((0, 3)), np.zeros((0, 3), int), np.zeros(0), np.zeros(0)
    grown = binary_dilation(region, iterations=step + 1)
    r0, r1 = max(rows.min() - step, 0), min(rows.max() + step, cam.h - 1)
    c0, c1 = max(cols.min() - step, 0), min(cols.max() + step, cam.w - 1)
    gr = np.arange(r0, r1 + 1, step)
    gc = np.arange(c0, c1 + 1, step)
    if gc[-1] != c1:
        gc = np.r_[gc, c1]
    if gr[-1] != r1:
        gr = np.r_[gr, r1]
    I, J = np.meshgrid(gr, gc, indexing="ij")
    ok = grown[I, J]
    zn = z[I, J]
    ok &= zn > 1.0
    idx = -np.ones(I.shape, int)
    idx[ok] = np.arange(int(ok.sum()))
    V = cam.world(I[ok], J[ok], zn[ok])
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    za, zb_, zc, zd = zn[:-1, :-1], zn[:-1, 1:], zn[1:, 1:], zn[1:, :-1]
    zs = np.stack([za, zb_, zc, zd])
    quad = (a >= 0) & (b >= 0) & (c >= 0) & (d >= 0) & (zs.max(0) <= zs.min(0) * (1 + jump))
    F = np.concatenate([np.stack([a[quad], d[quad], c[quad]], 1), np.stack([a[quad], c[quad], b[quad]], 1)])
    return V, F, I[ok], J[ok]


def uv_raster(uv_px: np.ndarray, faces: np.ndarray, attrs: np.ndarray, shape: tuple) -> tuple:
    """Per texel of a (H, W) texture, `attrs` (per vertex, (n, k)) interpolated over the face that covers it, and which
    texels some face covers. uv_px: per vertex (column, row) in texels."""
    from skimage.draw import polygon
    H, W = shape
    out = np.zeros((H, W, attrs.shape[1]), np.float32)
    have = np.zeros((H, W), bool)
    for f in faces:
        p = uv_px[f]
        rr, cc = polygon(p[:, 1], p[:, 0], shape=(H, W))
        if not len(rr):
            continue
        (x0, y0), (x1, y1), (x2, y2) = p
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(det) < 1e-9:
            continue
        l0 = ((y1 - y2) * (cc - x2) + (x2 - x1) * (rr - y2)) / det
        l1 = ((y2 - y0) * (cc - x2) + (x0 - x2) * (rr - y2)) / det
        l2 = 1.0 - l0 - l1
        out[rr, cc] = l0[:, None] * attrs[f[0]] + l1[:, None] * attrs[f[1]] + l2[:, None] * attrs[f[2]]
        have[rr, cc] = True
    return out, have


def instance_box(cam: Camera, M: np.ndarray, bounds: np.ndarray) -> Optional[tuple]:
    """(row0, row1, col0, col1, z of the middle) of a placed model (4x4 transform, mesh bounds) in the render; None
    when it is behind the camera."""
    lo, hi = np.asarray(bounds, float)
    corners = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ M.T
    r, c, z = cam.project(corners[:, :3])
    mid = np.append((lo + hi) / 2, 1.0) @ M.T
    _, _, zm = cam.project(mid[:3])
    if (z <= 0.5).any():
        return None
    return float(r.min()), float(r.max()), float(c.min()), float(c.max()), float(zm)
