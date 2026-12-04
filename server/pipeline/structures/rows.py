"""A row of buildings, and the skyline behind it, as geometry that carries the photograph.

A terrace of houses seen across a street is one of the commonest things a photograph
shows and the object path cannot build it: no single detection box covers the row, and
one reconstruction of seven joined houses is a blob. Structure Placeholders' single
block is no better (one slab the width of the row). This module reads the row off the
photograph's own depth instead:

  layers    the depth map's non-sky pixels split at the widest empty gap in log depth
            into what is near (the row, and the garden in front of it) and what is far
            (the city behind). Sky is the depth model's fill value, tightened against
            the photograph's colours at full resolution.
  facade    per photograph column the near surface that stands upright, and through
            those a straight facade line on the ground plan (robust fit): the row is not
            assumed to face the camera.
  houses    the row's roofline, column by column, split at its valleys into houses.
  prisms    each house is its silhouette pushed straight back: a front that follows the
            roofline (so a gable is a gable) and carries the photograph by projection,
            a roof whose colour is the photograph's along the roofline, side walls that
            carry the house's own facade mirrored round the corner, and a back that
            carries the front again. Seen from the camera it is the photograph; from a
            few metres to the side the gables part and the side walls show.
  skyline   everything that is not sky above the roofline, on one arc well behind the
            row and in front of the far-field shell, with the photograph's pixels at
            full resolution and the sky cut out of it (alpha), so the towers stand
            against the scene's own sky.

Frame: terrain-local as in structure_placeholders (camera at x = z = 0, y = cam_y,
looking along +z, x to the right, y up, pitched down `pitch_deg`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import trimesh
from PIL import Image as PILImage

ROW_WORDS = ("row", "rows", "terrace", "terraced", "townhouses", "town houses", "houses", "cottages", "facades",
             "façades", "street wall", "street front", "shopfronts", "storefronts", "warehouses", "blocks")


def is_row(landmark: dict) -> bool:
    """A plan landmark that names several joined buildings rather than one."""
    text = " ".join(str(landmark.get(k) or "") for k in ("name", "class", "phrase")).lower()
    return any(w in text.split() or (" " in w and w in text) for w in ROW_WORDS)


@dataclass
class Camera:
    hfov_deg: float
    vfov_deg: float
    pitch_deg: float
    cam_y: float
    W: int
    H: int

    def __post_init__(self):
        self.th = math.tan(math.radians(self.hfov_deg) / 2.0)
        self.tv = math.tan(math.radians(self.vfov_deg) / 2.0)
        pr = math.radians(self.pitch_deg)
        self.fwd = np.array([0.0, -math.sin(pr), math.cos(pr)])
        self.cup = np.array([0.0, math.cos(pr), math.sin(pr)])
        self.eye = np.array([0.0, self.cam_y, 0.0])

    def project(self, P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points -> photograph pixel coordinates (x right, y down)."""
        rel = P - self.eye
        zc = rel @ self.fwd
        zc = np.where(np.abs(zc) < 1e-6, 1e-6, zc)
        pu = 0.5 + (rel[..., 0] / zc) / (2.0 * self.th)
        pv = 0.5 - ((rel @ self.cup) / zc) / (2.0 * self.tv)
        return pu * self.W, pv * self.H

    def ray(self, px: np.ndarray, py: np.ndarray) -> np.ndarray:
        """Unit-z rays (x, y, 1 along the camera axis) for pixel coordinates, in the world."""
        a = (np.asarray(px, dtype=float) / self.W - 0.5) * 2.0 * self.th
        b = (0.5 - np.asarray(py, dtype=float) / self.H) * 2.0 * self.tv
        d = self.fwd[None, :] + a[:, None] * np.array([1.0, 0.0, 0.0])[None, :] + b[:, None] * self.cup[None, :]
        return d


@dataclass
class RowRead:
    cols: np.ndarray            # photograph columns of the row (every column it covers)
    top: np.ndarray             # roofline row per column
    foot: np.ndarray            # lowest row of the row's own surface per column
    line: tuple[float, float]   # facade line z = a x + b on the ground plan
    houses: list[tuple[int, int]]           # column ranges [c0, c1) of each house
    near_far_split: Optional[float]         # depth (m) between the row and the far layer
    sky: np.ndarray             # full-resolution sky mask
    far: np.ndarray             # full-resolution mask of the far layer (not sky, beyond the split)
    notes: list[str] = field(default_factory=list)


def _resize(a: np.ndarray, W: int, H: int, nearest: bool = False) -> np.ndarray:
    im = PILImage.fromarray(a.astype(np.float32), mode="F")
    return np.asarray(im.resize((W, H), PILImage.NEAREST if nearest else PILImage.BILINEAR), dtype=np.float32)


def sky_fill_mask(depth: np.ndarray, min_share: float = 0.03) -> Optional[np.ndarray]:
    """The depth model writes one value over the sky. That value: the commonest exact
    value in the map, when it covers a real share of it and reaches the top edge."""
    vals, counts = np.unique(np.round(depth, 3), return_counts=True)
    i = int(np.argmax(counts))
    if counts[i] < min_share * depth.size:
        return None
    m = np.isclose(depth, vals[i], atol=2e-3)
    if m[: max(2, depth.shape[0] // 20)].mean() < 0.3:
        return None
    return m


def refine_sky(photo_rgb: np.ndarray, sky_coarse: np.ndarray, band_px: int = 9, window: int = 41) -> np.ndarray:
    """The coarse sky mask (upsampled from the depth map) tightened to the photograph: in
    a band either side of its edge a pixel is sky when its colour is nearer the local
    mean of the sure sky than the local mean of the sure not-sky."""
    from scipy.ndimage import binary_dilation, binary_erosion, uniform_filter
    sure_sky = binary_erosion(sky_coarse, iterations=band_px)
    sure_not = binary_erosion(~sky_coarse, iterations=band_px)
    band = ~(sure_sky | sure_not)
    img = photo_rgb.astype(np.float32)

    def local_mean(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w = uniform_filter(mask.astype(np.float32), window, mode="nearest")
        m = np.stack([uniform_filter(img[..., c] * mask, window, mode="nearest") for c in range(3)], axis=-1)
        return m / np.maximum(w[..., None], 1e-6), w

    ms, ws = local_mean(sure_sky)
    mn, wn = local_mean(sure_not)
    ds = np.linalg.norm(img - ms, axis=-1)
    dn = np.linalg.norm(img - mn, axis=-1)
    out = sky_coarse.copy()
    decide = band & (ws > 1e-3) & (wn > 1e-3)
    out[decide] = ds[decide] < dn[decide]
    # Specks either way are noise, not towers or clouds.
    out = binary_dilation(binary_erosion(out, iterations=1), iterations=1)
    return out


def near_far_split(z: np.ndarray, valid: np.ndarray, min_ratio: float = 1.6) -> Optional[float]:
    """The depth between the near layer and the far one: the middle of the widest empty
    (near-empty) stretch of log depth between the 10th and 97th percentiles of the valid pixels.
    None when no stretch is at least `min_ratio` wide (one continuous scene)."""
    v = np.log(np.clip(z[valid], 1e-3, None))
    if v.size < 500:
        return None
    lo, hi = np.percentile(v, [10.0, 97.0])
    if hi - lo < math.log(min_ratio):
        return None
    hist, edges = np.histogram(v, bins=np.arange(lo, hi + 0.04, 0.04))
    # "Empty": under a twentyfifth of the fullest bin (edges between layers always leave a
    # trickle of blended depths).
    empty = hist < max(3.0, 0.04 * float(hist.max()))
    best, run, start = (0, 0), 0, 0
    for i, e in enumerate(list(empty) + [False]):
        if e:
            if run == 0:
                start = i
            run += 1
        else:
            if run > best[0]:
                best = (run, start)
            run = 0
    if best[0] * 0.04 < math.log(min_ratio):
        return None
    return float(math.exp((edges[best[1]] + edges[best[1] + best[0]]) / 2.0))


def read_row(photo: PILImage.Image, depth_m: np.ndarray, cam: Camera, min_height_frac: float = 0.03,
             band_tol: float = 0.28) -> Optional[RowRead]:
    """Find the row in the photograph. `depth_m` is the photograph's depth map (any
    resolution) in scene metres along the camera axis."""
    W, H = cam.W, cam.H
    notes: list[str] = []
    sky_lo = sky_fill_mask(depth_m)
    z = _resize(depth_m, W, H)
    rgb = np.asarray(photo.convert("RGB"))
    if sky_lo is not None:
        sky = refine_sky(rgb, _resize(sky_lo.astype(np.float32), W, H) > 0.5)
    else:
        sky = np.zeros((H, W), dtype=bool)
        notes.append("no sky fill in the depth map")
    # Where the ground ends in each column. Going up from the bottom of the frame the
    # ground recedes: its depth keeps growing. The first row where it stops growing (three
    # checks running) is the foot of whatever stands there. Everything above that row
    # that is not sky is standing.
    step = max(6, H // 20)
    grows = np.zeros((H, W), dtype=bool)
    grows[step:, :] = z[:-step, :] > 1.05 * z[step:, :]
    q = max(2, step // 6)
    stands = ~grows
    stands3 = stands.copy()
    stands3[2 * q:, :] &= stands[q:-q, :] & stands[:-2 * q, :]
    stands3[:2 * q, :] = False
    stands3 &= ~sky
    foot_row = np.where(stands3.any(axis=0), H - 1 - np.argmax(stands3[::-1, :], axis=0), -1)
    upright = (np.arange(H)[:, None] <= foot_row[None, :])
    valid = ~sky & upright
    # The far layer is noisy in depth (a skyline is rarely read as upright), so the split
    # is taken over everything that is not sky.
    split = near_far_split(depth_m, ~sky_lo if sky_lo is not None else np.ones(depth_m.shape, dtype=bool))
    if split is None:
        near = valid
        far = np.zeros((H, W), dtype=bool)
        notes.append("no separate far layer in the depth map")
    else:
        near = valid & (z < split)
        far = ~sky & (z >= split)
    if near.mean() < 0.01:
        return None
    # Facade depth per column: the median of the lower half of the near upright pixels
    # (walls, not the roofs that lean back).
    xs, zs = [], []
    col_step = max(1, W // 400)
    a_col = (np.arange(W) + 0.5) / W
    tanx = (a_col - 0.5) * 2.0 * cam.th
    for c in range(0, W, col_step):
        rows = np.flatnonzero(near[:, c])
        if rows.size < min_height_frac * H:
            continue
        low = rows[rows.size // 2:]
        zc = float(np.median(z[low, c]))
        xs.append(zc * tanx[c])
        zs.append(zc)
    if len(xs) < 20:
        return None
    xs_a, zs_a = np.asarray(xs), np.asarray(zs)
    # Robust line z = a x + b: least squares, drop the worst fifth, three times.
    keep = np.ones(xs_a.size, dtype=bool)
    a = 0.0
    b = float(np.median(zs_a))
    for _ in range(4):
        A = np.stack([xs_a[keep], np.ones(int(keep.sum()))], axis=1)
        (a, b), *_ = np.linalg.lstsq(A, zs_a[keep], rcond=None)
        res = np.abs(zs_a - (a * xs_a + b))
        keep = res <= np.percentile(res, 80.0)
    a, b = float(a), float(b)
    # A facade line cannot be read steeper than 60 degrees off fronto-parallel from a
    # monocular depth map; fall back to facing the camera at the median depth.
    if abs(a) > math.tan(math.radians(60.0)):
        notes.append(f"facade slope {a:.2f} is not believable; row set facing the camera")
        a, b = 0.0, float(np.median(zs_a))
    denom = 1.0 - a * tanx
    z_line = np.where(np.abs(denom) > 0.05, b / np.where(np.abs(denom) > 0.05, denom, 1.0), np.nan)
    in_band = near & (np.abs(z - z_line[None, :]) < band_tol * z_line[None, :])
    # Roofline and foot per column: the longest run of in-band pixels.
    top = np.full(W, -1, dtype=int)
    foot = np.full(W, -1, dtype=int)
    for c in range(W):
        col = in_band[:, c]
        if not col.any():
            continue
        rows = np.flatnonzero(col)
        # bridge gaps of a few pixels (window frames the depth map blurs)
        breaks = np.flatnonzero(np.diff(rows) > max(6, H // 60))
        starts = np.concatenate([[0], breaks + 1])
        ends = np.concatenate([breaks, [rows.size - 1]])
        k = int(np.argmax(ends - starts))
        if rows[ends[k]] - rows[starts[k]] < min_height_frac * H:
            continue
        top[c], foot[c] = rows[starts[k]], rows[ends[k]]
    has = top >= 0
    if has.mean() < 0.05:
        return None
    # The roofline is the edge between the row and what is behind it: sky or the far
    # layer. Walk it up while the pixel above is neither (a roof the band tolerance cut).
    behind = sky | far
    for c in np.flatnonzero(has):
        r = top[c]
        lim = max(0, r - H // 8)
        while r > lim and not behind[r - 1, c]:
            r -= 1
        top[c] = r
    # Median-smooth the roofline over 5 columns (depth-map stair steps).
    from scipy.ndimage import median_filter
    tops = top.astype(float)
    tops[~has] = np.nan
    filled = np.where(has, tops, np.interp(np.arange(W), np.flatnonzero(has), tops[has]))
    filled = median_filter(filled, size=5, mode="nearest")
    top = np.where(has, np.round(filled).astype(int), -1)
    # Segments of columns the row covers; gaps under 1.5% of the width are closed.
    cols = np.flatnonzero(has)
    seg_breaks = np.flatnonzero(np.diff(cols) > max(4, int(0.015 * W)))
    seg_starts = np.concatenate([[0], seg_breaks + 1])
    seg_ends = np.concatenate([seg_breaks, [cols.size - 1]])
    houses: list[tuple[int, int]] = []
    hgt = np.where(has, foot - top, 0).astype(float)
    row_h = float(np.median(hgt[has]))
    # Houses in a row are told apart by their paint and their roofline. Per column: the
    # median colour of the middle of the facade; a boundary is where that colour changes
    # most between the stretches either side, or where the roofline has a valley.
    sig = np.zeros((W, 3), dtype=np.float32)
    for c in np.flatnonzero(has):
        r0 = int(top[c] + 0.35 * (foot[c] - top[c]))
        r1 = int(top[c] + 0.75 * (foot[c] - top[c]))
        sig[c] = np.median(rgb[r0:max(r1, r0 + 1), c, :].astype(np.float32), axis=0)
    half = max(4, int(0.10 * row_h))
    csum = np.cumsum(np.concatenate([np.zeros((1, 3), dtype=np.float32), sig], axis=0), axis=0)

    def mean_between(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        lo, hi = np.clip(lo, 0, W), np.clip(hi, 0, W)
        return (csum[hi] - csum[lo]) / np.maximum(hi - lo, 1)[:, None]

    idx = np.arange(W)
    change = np.linalg.norm(mean_between(idx, idx + half) - mean_between(idx - half, idx), axis=1)
    min_sep = max(8, int(0.40 * row_h))
    for s, e in zip(seg_starts, seg_ends):
        c0, c1 = int(cols[s]), int(cols[e]) + 1
        if c1 - c0 < max(8, int(0.02 * W)):
            continue
        prof = filled[c0:c1]
        k = max(3, int(0.012 * W)) | 1
        sm = np.convolve(np.pad(prof, k // 2, mode="edge"), np.ones(k) / k, mode="valid")
        ch = change[c0:c1].copy()
        # a roofline valley (image rows grow downward) adds to the score
        w3 = 2 * min_sep
        valley = np.array([sm[i] - min(sm[max(0, i - w3): i + 1].min(), sm[i: i + w3 + 1].min()) for i in range(len(sm))])
        score = ch / max(1e-6, float(np.percentile(change[has], 90.0))) + valley / max(1.0, 0.10 * row_h)
        score[:min_sep // 2] = 0.0
        score[len(score) - min_sep // 2:] = 0.0
        cuts: list[int] = []
        order = np.argsort(-score)
        for i in order:
            if score[i] < 1.0:
                break
            if all(abs(int(i) - (q - c0)) >= min_sep for q in cuts):
                cuts.append(c0 + int(i))
        edges = [c0] + sorted(cuts) + [c1]
        for u0, u1 in zip(edges[:-1], edges[1:]):
            if u1 - u0 >= max(6, int(0.01 * W)):
                houses.append((int(u0), int(u1)))
    if not houses:
        return None
    return RowRead(cols=cols, top=top, foot=foot, line=(a, b), houses=houses, near_far_split=split, sky=sky,
                   far=far, notes=notes)


def _facade_point(cam: Camera, line: tuple[float, float], px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ground-plan points (x, z) where the columns' vertical planes meet the facade line."""
    a, b = line
    tanx = (np.asarray(px, dtype=float) / cam.W - 0.5) * 2.0 * cam.th
    z = b / (1.0 - a * tanx)
    return z * tanx, z


def _height_at(cam: Camera, x: np.ndarray, z: np.ndarray, py: np.ndarray, px: np.ndarray) -> np.ndarray:
    """World y of the point on the vertical line at ground-plan (x, z) seen at pixel row py."""
    d = cam.ray(np.asarray(px, dtype=float), np.asarray(py, dtype=float))
    # Along the ray eye + t d the ground-plan distance grows with t; solve on z (x agrees
    # by construction of the facade point).
    t = z / np.where(np.abs(d[:, 2]) < 1e-6, 1e-6, d[:, 2])
    return cam.eye[1] + t * d[:, 1]


def house_prism(photo: PILImage.Image, cam: Camera, read: RowRead, c0: int, c1: int, ground_y: Callable[[float, float], Optional[float]],
                depth_m: Optional[float] = None, n_cols: int = 48, n_rows: int = 10,
                rgb_fallback: tuple[int, int, int] = (150, 148, 140)) -> Optional[tuple[trimesh.Trimesh, dict]]:
    """One house: its silhouette between columns [c0, c1) pushed back `depth_m`."""
    W, H = cam.W, cam.H
    a, b = read.line
    cs = np.unique(np.clip(np.round(np.linspace(c0, c1 - 1, min(n_cols, max(2, c1 - c0)))).astype(int), c0, c1 - 1))
    cs = cs[read.top[cs] >= 0]
    if cs.size < 2:
        return None
    px = cs + 0.5
    fx, fz = _facade_point(cam, read.line, px)
    top_r = read.top[cs].astype(float)
    foot_r = read.foot[cs].astype(float)
    y_top = _height_at(cam, fx, fz, top_r, px)
    y_foot = _height_at(cam, fx, fz, foot_r, px)
    # The base: the ground under the facade where there is ground, never above the lowest
    # facade pixel the photograph shows (the brow of a lawn hides the real base).
    gys = [ground_y(float(x), float(zz)) for x, zz in zip(fx, fz)]
    g = np.array([np.nan if v is None else float(v) for v in gys])
    seen_base = float(np.min(y_foot))
    if np.isfinite(g).any():
        base = float(min(np.nanmedian(g), seen_base))
        base = max(base, seen_base - 6.0)       # a base far below the seen foot is a terrain hole, not a cellar
    else:
        base = seen_base - 1.0
    height = float(np.max(y_top) - base)
    width = float(np.hypot(fx[-1] - fx[0], fz[-1] - fz[0]))
    if height <= 0.5 or width <= 0.5:
        return None
    back = float(depth_m if depth_m else np.clip(2.0 * width, 8.0, 22.0))
    u = np.array([1.0, 0.0, a]) / math.hypot(1.0, a)          # along the facade, towards +x
    n = np.array([-u[2], 0.0, u[0]])                            # horizontal normal
    if n[2] < 0:                                                # away from the camera
        n = -n
    # Texture: the photograph cropped to this house, a roof band and a flat band under it.
    m = 6
    x0, x1 = max(0, c0 - m), min(W, c1 + m)
    y0 = max(0, int(np.min(top_r)) - m)
    y1 = min(H, int(np.max(foot_r)) + m)
    crop = photo.convert("RGB").crop((x0, y0, x1, y1))
    # Texture rows a multiple of four bytes wide (renderers that upload with the default
    # unpack alignment shear anything else).
    cw4 = max(4, int(round(crop.size[0] / 4.0)) * 4)
    if cw4 != crop.size[0]:
        crop = crop.resize((cw4, crop.size[1]), PILImage.LANCZOS)
    cw, ch = crop.size
    sx = cw / float(x1 - x0)
    arr = np.asarray(crop)
    band = max(8, ch // 12)
    # Roof colours: per column, the median of the pixels just under the roofline,
    # smoothed along the row so the roof is tiles, not stripes.
    roof = np.zeros((cw, 3), dtype=np.float32)
    for i in range(cw):
        c = int(np.clip(x0 + int(i / sx), c0, c1 - 1))
        t = read.top[c] if read.top[c] >= 0 else int(np.median(top_r))
        r0, r1 = int(np.clip(t + 2 - y0, 0, ch - 1)), int(np.clip(t + 9 - y0, 1, ch))
        roof[i] = np.median(arr[r0:max(r1, r0 + 1), i, :].reshape(-1, 3), axis=0)
    kk = max(3, cw // 6) | 1
    roof = np.stack([np.convolve(np.pad(roof[:, ch_], kk // 2, mode="edge"), np.ones(kk) / kk, mode="valid") for ch_ in range(3)], axis=1)
    wall_rgb = np.median(arr.reshape(-1, 3), axis=0) if arr.size else np.asarray(rgb_fallback, dtype=float)
    tex = np.zeros((ch + 2 * band, cw, 3), dtype=np.uint8)
    tex[:ch] = arr
    tex[ch:ch + band] = np.clip(roof, 0, 255).astype(np.uint8)[None, :, :]
    tex[ch + band:] = np.clip(wall_rgb, 0, 255).astype(np.uint8)[None, None, :]
    TH = float(ch + 2 * band)

    def uv_photo(pxx: np.ndarray, pyy: np.ndarray) -> np.ndarray:
        uu = (np.clip(pxx, x0 + 0.5, x1 - 0.5) - x0) / float(x1 - x0)
        vv = 1.0 - (np.clip(pyy, y0 + 0.5, y1 - 0.5) - y0) / TH
        return np.stack([uu, vv], axis=-1)

    def uv_roof(pxx: np.ndarray) -> np.ndarray:
        uu = (np.clip(pxx, x0 + 0.5, x1 - 0.5) - x0) / float(x1 - x0)
        return np.stack([uu, np.full_like(uu, 1.0 - (ch + band / 2.0) / TH)], axis=-1)

    verts: list[np.ndarray] = []
    uvs: list[np.ndarray] = []
    faces: list[tuple[int, int, int]] = []

    def add(vv: np.ndarray, tt: np.ndarray) -> int:
        i0 = sum(len(v) for v in verts)
        verts.append(np.asarray(vv, dtype=float).reshape(-1, 3))
        uvs.append(np.asarray(tt, dtype=float).reshape(-1, 2))
        return i0

    def quad_grid(i0: int, nu: int, nv: int, flip: bool = False):
        for i in range(nu - 1):
            for j in range(nv - 1):
                p00, p10 = i0 + i * nv + j, i0 + (i + 1) * nv + j
                p01, p11 = p00 + 1, p10 + 1
                if flip:
                    faces.extend([(p00, p11, p10), (p00, p01, p11)])
                else:
                    faces.extend([(p00, p10, p11), (p00, p11, p01)])

    nc = cs.size
    s = np.linspace(0.0, 1.0, n_rows + 1)
    # front (and back): columns x height
    Y = base + s[None, :] * (y_top - base)[:, None]                       # (nc, nr)
    P_front = np.stack([np.repeat(fx[:, None], n_rows + 1, 1), Y, np.repeat(fz[:, None], n_rows + 1, 1)], axis=-1)
    pu, pv = cam.project(P_front.reshape(-1, 3))
    pv = pv.reshape(nc, n_rows + 1)
    # never above the roofline, never below the row's own foot (smear its last row down)
    pv = np.clip(pv, top_r[:, None] + 0.5, foot_r[:, None] - 0.5)
    pu = np.repeat(px[:, None], n_rows + 1, 1)
    T_front = uv_photo(pu, pv)
    i_front = add(P_front, T_front)
    quad_grid(i_front, nc, n_rows + 1, flip=True)
    P_back = P_front + back * n[None, None, :]
    i_back = add(P_back, T_front)
    quad_grid(i_back, nc, n_rows + 1, flip=False)
    # roof: front top edge to back top edge
    top_front = P_front[:, -1, :]
    top_back = P_back[:, -1, :]
    R = np.stack([top_front, top_back], axis=1)                            # (nc, 2, 3)
    TR = np.repeat(uv_roof(px)[:, None, :], 2, axis=1)
    i_roof = add(R, TR)
    quad_grid(i_roof, nc, 2, flip=False)
    # side walls: the house's own facade mirrored round the corner
    mpp = width / max(1.0, float(cs[-1] - cs[0]))                           # metres per photograph pixel along the facade
    t = np.linspace(0.0, 1.0, 5)
    for k, sign in ((0, +1.0), (nc - 1, -1.0)):
        Pw = P_front[k][None, :, :] + (t[:, None, None] * back) * n[None, None, :]      # (5, nr, 3)
        puw = px[k] + sign * (t[:, None] * back / mpp) * np.ones((1, n_rows + 1))
        puw = np.clip(puw, c0 + 0.5, c1 - 0.5)
        # the mirrored columns' own roofline bounds what they show
        pvw = np.repeat(pv[k][None, :], 5, axis=0)
        i_side = add(Pw, uv_photo(puw, pvw))
        quad_grid(i_side, 5, n_rows + 1, flip=(k == 0))
    V = np.concatenate(verts, axis=0)
    T = np.concatenate(uvs, axis=0)
    F = np.asarray(faces, dtype=np.int64)
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=PILImage.fromarray(tex), metallicFactor=0.0,
                                                   roughnessFactor=1.0, doubleSided=True)
    tm = trimesh.Trimesh(V, F, visual=trimesh.visual.TextureVisuals(uv=T, material=material), process=False)
    cx, cz = float(np.mean(fx)), float(np.mean(fz))
    info = {"bearing_deg": float(np.degrees(np.arctan2(cx, cz))), "distance_m": float(math.hypot(cx, cz)), "height_m": height,
            "width_m": width, "depth_m": back, "base_y": base, "centre": [cx, cz], "along": [float(u[0]), float(u[2])],
            "photo_box": [c0 / W, float(np.min(top_r)) / H, c1 / W, float(np.max(foot_r)) / H]}
    return tm, info


def houses_from_boxes(read: RowRead, boxes: list, W: int, min_px: int = 24) -> list[tuple[int, int, Optional[list]]]:
    """The row's houses when something that can see (a review) has boxed each one:
    (c0, c1, box) left to right, neighbours meeting halfway where their boxes overlap or
    leave a gap narrower than `min_px`; a stretch of the row no box covers keeps the
    reader's own split there, with no box."""
    lo, hi = int(read.cols.min()), int(read.cols.max()) + 1
    bs = sorted(([float(v) for v in b] for b in boxes if b and len(b) == 4), key=lambda b: b[0])
    spans = [[int(np.clip(round(b[0] * W), lo, hi)), int(np.clip(round(b[2] * W), lo, hi)), b] for b in bs]
    spans = [sp for sp in spans if sp[1] - sp[0] >= min_px]
    for a, b in zip(spans, spans[1:]):
        if b[0] - a[1] < min_px:
            a[1] = b[0] = (a[1] + b[0]) // 2
    out: list[tuple[int, int, Optional[list]]] = [(a, b, box) for a, b, box in spans if b - a >= min_px]
    covered = np.zeros(hi, dtype=bool)
    for a, b, _ in out:
        covered[a:b] = True
    for c0, c1 in read.houses:
        free = np.flatnonzero(~covered[c0:c1])
        if free.size >= max(min_px, 0.6 * (c1 - c0)):
            out.append((c0 + int(free.min()), c0 + int(free.max()) + 1, None))
    return sorted(out, key=lambda t: t[0])


def house_crop(photo: PILImage.Image, read: RowRead, c0: int, c1: int, min_side: int = 768,
               mask: Optional[np.ndarray] = None) -> Optional[PILImage.Image]:
    """One house cut out of the photograph (RGBA), what a model generator is shown when
    the house is to be a real 3D model: `mask` (the photograph's size) when a segmenter
    cut the house out, else its columns from its roofline to its foot."""
    W, H = photo.size
    cols = np.arange(max(0, c0), min(W, c1))
    cols = cols[read.top[cols] >= 0]
    if cols.size < 8:
        return None
    if mask is not None and mask[:, c0:c1].sum() >= 64:
        ys = np.flatnonzero(mask[:, c0:c1].any(axis=1))
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        alpha = (mask[y0:y1, c0:c1] * 255).astype(np.uint8)
    else:
        y0, y1 = int(read.top[cols].min()), int(read.foot[cols].max()) + 1
        if y1 - y0 < 8:
            return None
        alpha = np.zeros((y1 - y0, c1 - c0), dtype=np.uint8)
        for c in cols:
            alpha[int(read.top[c]) - y0:int(read.foot[c]) + 1 - y0, c - c0] = 255
    rgba = np.dstack([np.asarray(photo.convert("RGB"))[y0:y1, c0:c1], alpha])
    img = PILImage.fromarray(rgba, "RGBA")
    f = min_side / float(max(img.size))
    if f > 1.0:
        img = img.resize((int(round(img.width * f)), int(round(img.height * f))), PILImage.LANCZOS)
    return img


def fit_model(tm: trimesh.Trimesh, toward: np.ndarray, info: dict, stretch: tuple[float, float] = (0.8, 1.25)) -> tuple[trimesh.Trimesh, dict]:
    """A generated house stood where its prism would stand (the same frame: camera at the
    origin, +Z along the view). Turned about the vertical so the side the generator saw
    faces the camera, and scaled so its roof reaches the photograph's roofline (what
    stands behind the row shows over a house that falls short of it). A house whose
    ground floor a hedge hid comes out squat: its shape is drawn towards the prism's,
    taller and narrower each within `stretch` (a model is not a rubber sheet), and what
    width is left over overlaps its neighbours. Front on the facade line, foot on the base."""
    V = np.asarray(tm.vertices, dtype=float).copy()
    cx, cz = info["centre"]
    u = np.array([info["along"][0], 0.0, info["along"][1]])
    n = np.array([-u[2], 0.0, u[0]])
    if n[0] * cx + n[2] * cz < 0:                       # away from the camera
        n = -n
    th = math.atan2(-cx, -cz) - math.atan2(float(toward[0]), float(toward[2]))
    c, s_ = math.cos(th), math.sin(th)
    V = np.stack([V[:, 0] * c + V[:, 2] * s_, V[:, 1], -V[:, 0] * s_ + V[:, 2] * c], axis=1)
    along = V @ u
    w, h = float(along.max() - along.min()), float(V[:, 1].max() - V[:, 1].min())
    r = (float(info["height_m"]) / max(h, 1e-6)) / (float(info["width_m"]) / max(w, 1e-6))    # > 1: too squat
    qv = float(np.clip(math.sqrt(r), *stretch))
    qu = float(np.clip(1.0 / math.sqrt(r), *stretch))
    k = float(info["height_m"]) / max(h * qv, 1e-6)
    V *= k
    V[:, 1] *= qv
    V += ((qu - 1.0) * (V @ u))[:, None] * u[None, :]
    along, out = V @ u, V @ n
    centre = np.array([cx, 0.0, cz])
    V += u * (float(centre @ u) - 0.5 * float(along.max() + along.min())) + n * (float(centre @ n) - float(out.min()))
    V[:, 1] += float(info["base_y"]) - float(V[:, 1].min())
    fitted = tm.copy()
    fitted.vertices = V
    return fitted, {"scale": k, "taller": qv, "narrower": qu, "model_width_m": float(along.max() - along.min()),
                    "model_depth_m": float(out.max() - out.min()), "turn_deg": math.degrees(th)}


def skyline_wall(photo: PILImage.Image, cam: Camera, read: RowRead, distance_m: float, n_u: int = 64, n_v: int = 10,
                 min_share: float = 0.01) -> Optional[tuple[trimesh.Trimesh, dict]]:
    """Everything that is not sky above the row's roofline, on an arc `distance_m` out,
    the sky cut out of it. Under the roofline the arc carries the last pixel above it
    drawn down, so no house is painted on the city behind."""
    W, H = cam.W, cam.H
    rgb = np.asarray(photo.convert("RGB")).copy()
    solid = ~read.sky
    top = read.top
    has = top >= 0
    if not has.any():
        return None
    filled_top = np.where(has, top, np.round(np.interp(np.arange(W), np.flatnonzero(has), top[has])).astype(int))
    rows = np.arange(H)[:, None]
    above = rows < (filled_top[None, :] - 1)
    wall = solid & above
    if wall.mean() < min_share:
        return None
    # Under the roofline: the column's last far pixel, drawn down.
    src_row = np.clip(filled_top - 3, 0, H - 1)
    col_rgb = rgb[src_row, np.arange(W), :]
    col_solid = solid[src_row, np.arange(W)]
    below = ~above
    rgb[below] = np.broadcast_to(col_rgb[None, :, :], rgb.shape)[below]
    alpha = np.where(above, wall, np.broadcast_to(col_solid[None, :], wall.shape))
    # Rows the arc spans: from the highest solid pixel to a little under the lowest roofline.
    ys = np.flatnonzero(wall.any(axis=1))
    r0 = max(0, int(ys.min()) - 4)
    r1 = min(H, int(filled_top.max()) + max(8, H // 40))
    rgba = np.dstack([rgb[r0:r1], (alpha[r0:r1] * 255).astype(np.uint8)])
    # Bleed colour into the cut texels so mip levels and filtering do not fringe blue.
    try:
        from scipy.ndimage import distance_transform_edt
        a = alpha[r0:r1]
        if (~a).any() and a.any():
            _, (iy, ix) = distance_transform_edt(~a, return_indices=True)
            rgba[..., :3] = rgba[iy, ix, :3]
    except Exception:  # noqa: BLE001
        pass
    tex = PILImage.fromarray(rgba, "RGBA")
    pxs = np.linspace(0.5, W - 0.5, n_u)
    pys = np.linspace(r0 + 0.5, r1 - 0.5, n_v)
    PX, PY = np.meshgrid(pxs, pys, indexing="ij")
    d = cam.ray(PX.ravel(), PY.ravel())
    horiz = np.hypot(d[:, 0], d[:, 2])
    t = distance_m / np.maximum(horiz, 1e-6)
    P = cam.eye[None, :] + t[:, None] * d
    uv = np.stack([PX.ravel() / W, 1.0 - (PY.ravel() - r0) / float(r1 - r0)], axis=-1)
    faces = []
    for i in range(n_u - 1):
        for j in range(n_v - 1):
            p00, p10 = i * n_v + j, (i + 1) * n_v + j
            faces.extend([(p00, p10, p10 + 1), (p00, p10 + 1, p00 + 1)])
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=tex, metallicFactor=0.0, roughnessFactor=1.0,
                                                   alphaMode="MASK", alphaCutoff=0.5, doubleSided=True)
    tm = trimesh.Trimesh(P, np.asarray(faces, dtype=np.int64), visual=trimesh.visual.TextureVisuals(uv=uv, material=material),
                         process=False)
    info = {"distance_m": float(distance_m), "share_of_photo": float(wall.mean()), "rows": [int(r0), int(r1)],
            "height_m": float(P[:, 1].max() - P[:, 1].min()),
            "photo_box": [0.0, r0 / H, 1.0, float(filled_top.max()) / H]}
    return tm, info


def ground_scale(read_raw: RowRead, cam: Camera, ground_y: Callable[[float, float], Optional[float]], max_m: float,
                 samples: int = 48) -> Optional[tuple[float, int]]:
    """The factor from depth-map units to scene metres that stands the row on the scene's
    own ground: per column the ray through the row's foot is walked out until it meets the
    terrain, and that distance is set against the facade line's (read with unit scale).
    Returns (the factor at the 20th percentile, columns that met ground), or None when too few do."""
    cols = read_raw.cols[:: max(1, read_raw.cols.size // samples)]
    ks = []
    ts = np.arange(8.0, max_m, 1.0)
    for c in cols:
        d = cam.ray(np.array([c + 0.5]), np.array([float(read_raw.foot[c])]))[0]
        if d[1] >= -1e-4:
            continue                      # the foot is at or above the horizon: it never meets ground
        hit = None
        prev = None
        for t in ts:
            x, y, z = cam.eye + t * d
            g = ground_y(float(x), float(z))
            if g is None:
                prev = None
                continue
            if y <= g:
                if prev is not None:
                    t0, gap0 = prev
                    gap1 = y - g
                    t = t0 + (t - t0) * gap0 / max(gap0 - gap1, 1e-6)
                hit = cam.eye + t * d
                break
            prev = (t, y - g)
        if hit is None:
            continue
        _, z_raw = _facade_point(cam, read_raw.line, np.array([c + 0.5]))
        if z_raw[0] > 1e-6:
            ks.append(float(hit[2]) / float(z_raw[0]))
    if len(ks) < max(4, len(cols) // 4):
        return None
    # The near side of the spread: where the ground between the camera and the row humps up
    # (a lawn's brow), the median stands the row behind the hump and the hump hides its foot.
    return float(np.percentile(ks, 20.0)), len(ks)
