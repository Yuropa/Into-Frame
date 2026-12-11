"""The built riverbank of a city river, as geometry (server/pipeline/urban/riverbank.py).

A photograph of a river in a city shows one reach of it: the quays in frame, a tree
line, the street wall behind. The rest of the sphere is outpainting projected onto a
flat height map, which off the photograph reads as a wide bare plaza ending in a
smeared strip (Paris r5: the ring judge's side views 2.5-3.5 out of 10, "replace the
flat tan ramp with real quay walls, railings, a promenade and buildings").

This module builds what such a river is lined with, from the measured banks and the
scene plan, everywhere the photograph does not show:

  * the banks are tracked along the reconstructed terrain: from the river under the
    camera, march up- and downstream scanning across the channel, so the course may
    bend; each bank is the edge of the water run, its top the first land above it;
  * per bank, a quay cross-section is swept along it: a coping stone on the wall the
    terrain already has, the lower quay's cobbled promenade, a retaining wall rising to
    the upper quay with a stone parapet, the upper quay's pavements and road, a row of
    street trees, and a continuous street wall of six-storey blocks with mansard roofs
    behind it; lamp posts, benches and mooring bollards along both levels;
  * where the photographed cone begins, the upper quay comes down a ramp to the lower
    one, so nothing is cut off at the photograph's edge, and nothing is built that
    projects into the photograph (it shows what is really there);
  * when the plan says the camera stands on a bridge, the deck under it, its parapets
    and piers, spanning the channel to the upper quays.

Everything is in the terrain grid's own frame (camera at the origin, +Z the panorama's
theta 0, Y world height), as the terrain mesh is stored. Pure geometry: textures are
assigned by key and made by pipeline/urban/materials.py.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import trimesh


@dataclass
class RiverbankConfig:
    cell_m: float = 0.5                 # height raster for tracking
    step_m: float = 2.0                 # tracking station spacing
    smooth_m: float = 6.0               # bank line smoothing (gaussian sigma)
    lower_quay_m: float = 14.0          # lower quay (promenade) width, wall top edge to retaining wall
    upper_rise_m: float = 5.5           # retaining wall height when no bridge deck sets the street level
    min_rise_m: float = 3.0
    max_rise_m: float = 9.0
    parapet_h_m: float = 1.0
    parapet_t_m: float = 0.55
    coping_w_m: float = 0.9
    coping_t_m: float = 0.35
    coping_overhang_m: float = 0.12
    sidewalk_m: float = 5.0             # upper quay pavement by the parapet (tree row stands in it)
    road_m: float = 14.0
    far_sidewalk_m: float = 4.5
    building_depth_m: float = 16.0
    ground_floor_m: float = 4.4
    storey_m: float = 3.2
    storeys: tuple = (5, 6)
    mansard_m: float = 3.6
    mansard_inset_m: float = 1.4
    block_m: tuple = (16.0, 30.0)
    bay_m: float = 3.4                  # facade bay width (one window), the facade texture's repeat
    tree_spacing_m: float = 9.0
    tree_height_m: tuple = (14.0, 19.0)
    lamp_spacing_m: float = 24.0
    bench_spacing_m: float = 30.0
    bollard_spacing_m: float = 18.0
    ramp_m: float = 40.0                # upper quay comes down to the lower over this length at a run's end
    min_run_m: float = 50.0
    cone_margin_deg: float = 2.5
    max_land_range_m: float = 4.0       # land height range across the dressing band beyond which a station is not dressed
    grid_margin_m: float = 3.0
    recreate_quay_m: float = 8.0         # promenade width of a quay rebuilt inside the photograph (recreate)
    recreate_min_run_m: float = 24.0
    bridge_width_m: float = 7.0              # under 10 m: a footway, railings both sides, no roadway
    bridge_parapet_h_m: float = 1.05
    bridge_land_m: float = 24.0         # deck carried past each bank onto the upper quays
    seed: int = 0


# ── tracking the banks ──────────────────────────────────────────────────────────

def height_raster(vertices: np.ndarray, half: float, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """Terrain heights on a regular grid (rows +z, columns +x) from the terrain mesh's
    vertices, linear inside their hull, NaN outside. Returns (H, axis coordinates)."""
    from scipy.interpolate import LinearNDInterpolator
    g = np.arange(-half, half + 1e-6, cell)
    X, Z = np.meshgrid(g, g)
    v = np.asarray(vertices, dtype=np.float64)
    keep = (np.abs(v[:, 0]) <= half + 2 * cell) & (np.abs(v[:, 2]) <= half + 2 * cell)
    interp = LinearNDInterpolator(v[keep][:, [0, 2]], v[keep][:, 1])
    return interp(X, Z).astype(np.float32), g


class Raster:
    def __init__(self, H: np.ndarray, axis: np.ndarray):
        self.H, self.axis = H, axis
        self.cell = float(axis[1] - axis[0])
        self.lo = float(axis[0])
        self.n = len(axis)

    def idx(self, x, z):
        c = np.rint((np.asarray(x) - self.lo) / self.cell).astype(int)
        r = np.rint((np.asarray(z) - self.lo) / self.cell).astype(int)
        return r, c

    def inside(self, x, z, margin: float = 0.0):
        lo, hi = self.lo + margin, -self.lo - margin
        return (np.asarray(x) >= lo) & (np.asarray(x) <= hi) & (np.asarray(z) >= lo) & (np.asarray(z) <= hi)

    def at(self, x, z):
        r, c = self.idx(x, z)
        ok = (r >= 0) & (r < self.n) & (c >= 0) & (c < self.n)
        out = np.full(np.shape(r), np.nan, dtype=np.float32)
        out[ok] = self.H[r[ok], c[ok]]
        return out


@dataclass
class Bank:
    side: str                      # "left" / "right" (as seen from the camera, looking along the photo)
    pts: np.ndarray                # (n, 2) top edge of the quay wall, x z, ordered along the river
    inland: np.ndarray             # (n, 2) unit normals pointing away from the water
    top_y: np.ndarray              # (n,) bank top (lower quay) height
    s: np.ndarray                  # (n,) arclength
    water_y: float = 0.0


def _gauss_smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    from scipy.ndimage import gaussian_filter1d
    if sigma <= 0 or len(a) < 3:
        return a
    return gaussian_filter1d(a, sigma, axis=0, mode="nearest")


def _resample(pts: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] < step:
        return pts, s
    t = np.arange(0.0, s[-1] + 1e-6, step)
    out = np.stack([np.interp(t, s, pts[:, k]) for k in range(pts.shape[1])], axis=1)
    return out, t


def track_banks(R: Raster, water_y: float, start: tuple[float, float], tangent: tuple[float, float],
                cfg: RiverbankConfig, log: Callable[[str], None] = print) -> list[Bank]:
    """March along the river from `start` in both directions, scanning across it."""
    wet = np.isfinite(R.H) & (R.H < water_y - 0.4)
    t0 = np.asarray(tangent, dtype=np.float64)
    t0 /= max(np.linalg.norm(t0), 1e-9)
    max_scan = 0.75 * abs(R.lo)
    offs = np.arange(-max_scan, max_scan + 1e-6, R.cell)

    def scan(p, t):
        n = np.array([t[1], -t[0]])
        xs, zs = p[0] + n[0] * offs, p[1] + n[1] * offs
        r, c = R.idx(xs, zs)
        ok = (r >= 0) & (r < R.n) & (c >= 0) & (c < R.n)
        w = np.zeros(len(offs), dtype=bool)
        w[ok] = wet[r[ok], c[ok]]
        mid = len(offs) // 2
        if not w[mid]:
            near = np.flatnonzero(w)
            if not len(near):
                return None
            k = near[np.argmin(np.abs(near - mid))]
            if abs(offs[k]) > 12.0:
                return None
            mid = k
        a = mid
        while a > 0 and w[a - 1]:
            a -= 1
        b = mid
        while b < len(w) - 1 and w[b + 1]:
            b += 1
        if a == 0 or b == len(w) - 1:
            return None          # the run reaches the scan's end: not a channel with two banks here
        return n, offs[a], offs[b]

    rows = []   # (along, centre x, z, neg edge x z, pos edge x z, n)
    for direction in (+1.0, -1.0):
        p = np.asarray(start, dtype=np.float64)
        t = t0.copy()
        centres = []
        k = 0
        while R.inside(p[0], p[1], cfg.grid_margin_m) and k < 2000:
            res = scan(p, t)
            if res is None:
                break
            n, a, b = res
            c = p + n * (a + b) / 2.0
            rows.append((direction * k * cfg.step_m, c, p + n * a, p + n * b, n.copy()))
            centres.append(c)
            if len(centres) >= 4:
                d = centres[-1] - centres[-4]
                if np.linalg.norm(d) > 1e-6:
                    d = d / np.linalg.norm(d) * direction
                    t = 0.75 * t + 0.25 * d
                    t /= np.linalg.norm(t)
            p = c + t * cfg.step_m * direction
            k += 1
    if len(rows) < 10:
        log(f"riverbank: the river could not be tracked ({len(rows)} stations)")
        return []
    rows.sort(key=lambda r: r[0])
    # One station per along-position (the start was scanned by both marches).
    uniq, seen = [], set()
    for r_ in rows:
        key = round(r_[0], 3)
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r_)
    rows = uniq
    neg = np.array([r_[2] for r_ in rows])
    pos = np.array([r_[3] for r_ in rows])
    nrm = np.array([r_[4] for r_ in rows])
    width = np.linalg.norm(pos - neg, axis=1)
    med = float(np.median(width))
    log(f"riverbank: {len(rows)} stations along {rows[-1][0] - rows[0][0]:.0f} m, median width {med:.0f} m")

    banks = []
    sig = cfg.smooth_m / cfg.step_m
    for side_sign, edge in ((-1.0, neg), (+1.0, pos)):
        # A station whose edge jumps (a basin, a moored hull's hole in the mask) is
        # replaced by its neighbours before smoothing.
        from scipy.signal import medfilt
        e = np.stack([medfilt(edge[:, 0], 9), medfilt(edge[:, 1], 9)], axis=1)
        e = _gauss_smooth(e, sig)
        inland = nrm * side_sign
        # Walk inland from the water's edge to the wall's top: the first cell above the
        # water by more than half the bank's height.
        tops, ys = [], []
        for i in range(len(e)):
            d = np.arange(0.0, 8.0, R.cell)
            xs, zs = e[i, 0] + inland[i, 0] * d, e[i, 1] + inland[i, 1] * d
            h = R.at(xs, zs)
            land = np.arange(2.0, 9.0, R.cell)
            hl = R.at(e[i, 0] + inland[i, 0] * land, e[i, 1] + inland[i, 1] * land)
            top = float(np.nanmedian(hl)) if np.isfinite(hl).any() else water_y + 2.0
            above = np.flatnonzero(np.isfinite(h) & (h > water_y + 0.6 * (top - water_y)))
            tops.append(float(d[above[0]]) if len(above) else 0.0)
            ys.append(top)
        ys = _gauss_smooth(np.asarray(ys), sig)
        # The quay is built from the water's edge: its own wall face hides the terrain's
        # sloped bank, whose top strip carried the panorama's pale smear (r6 dev).
        pts, s = _resample(e, 1.0)
        ys_r = np.interp(s, np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))], ys)
        tang = np.gradient(pts, axis=0)
        tang /= np.linalg.norm(tang, axis=1, keepdims=True).clip(1e-9)
        n2 = np.stack([tang[:, 1], -tang[:, 0]], axis=1)
        # Orient the resampled normals inland (away from the channel centre line).
        ref = np.interp(s, np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(e, axis=0), axis=1))], np.arange(len(e)))
        inl = inland[np.clip(np.rint(ref).astype(int), 0, len(inland) - 1)]
        n2 *= np.sign(np.sum(n2 * inl, axis=1, keepdims=True)).clip(-1, 1)
        n2[np.sum(n2 * inl, axis=1) == 0] = inl[np.sum(n2 * inl, axis=1) == 0]
        banks.append(Bank(side="", pts=pts, inland=n2, top_y=ys_r, s=s, water_y=water_y))
    # Left / right as the camera sees them: the bank whose points near the camera lie
    # at negative x (the photo's left).
    def x_near(b):
        k = np.argmin(np.hypot(b.pts[:, 0], b.pts[:, 1]))
        return b.pts[k, 0]
    banks.sort(key=x_near)
    banks[0].side, banks[1].side = "left", "right"
    return banks


# ── what the photograph shows ───────────────────────────────────────────────────

@dataclass
class PhotoCone:
    hfov_deg: float
    vfov_deg: float
    pitch_deg: float = 0.0          # positive looking down
    cam_y: float = 0.0
    margin_deg: float = 2.5

    def contains(self, pts: np.ndarray) -> np.ndarray:
        """pts (..., 3) local x y z -> True where the point projects into the photograph."""
        p = np.asarray(pts, dtype=np.float64)
        lon = np.degrees(np.arctan2(p[..., 0], p[..., 2]))
        lat_down = -np.degrees(np.arctan2(p[..., 1] - self.cam_y, np.hypot(p[..., 0], p[..., 2])))
        return (np.abs(lon) <= self.hfov_deg / 2.0 + self.margin_deg) & \
               (np.abs(lat_down - self.pitch_deg) <= self.vfov_deg / 2.0 + self.margin_deg)


# ── geometry helpers ────────────────────────────────────────────────────────────

class MeshBuilder:
    """Accumulates triangles with UVs for one material."""

    def __init__(self):
        self.v: list[np.ndarray] = []
        self.uv: list[np.ndarray] = []
        self.f: list[np.ndarray] = []
        self.n = 0

    def add(self, verts: np.ndarray, uvs: np.ndarray, faces: np.ndarray, facing=None):
        """facing: a direction (3,) or per-face directions (F, 3) the faces should look
        toward; faces wound the other way are flipped (pyrender lights by the winding's
        normals, so a backward face shades as if lit from behind)."""
        verts = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        if facing is not None and len(faces):
            tri = verts[faces]
            nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            fac = np.broadcast_to(np.asarray(facing, dtype=np.float64), nrm.shape)
            back = np.sum(nrm * fac, axis=1) < 0
            faces = faces.copy()
            faces[back] = faces[back][:, ::-1]
        self.v.append(verts)
        self.uv.append(np.asarray(uvs, dtype=np.float64).reshape(-1, 2))
        self.f.append(np.asarray(faces, dtype=np.int64).reshape(-1, 3) + self.n)
        self.n += len(verts)

    def add_outward(self, verts, uvs, faces, centre=None, axis_xz=None):
        """Faces looking away from `centre` (3,), or from the vertical axis through axis_xz."""
        verts = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
        faces = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
        cen = verts[faces].mean(axis=1)
        if axis_xz is not None:
            ref = np.stack([np.full(len(cen), axis_xz[0]), cen[:, 1], np.full(len(cen), axis_xz[1])], 1)
        else:
            ref = np.broadcast_to(np.asarray(centre, dtype=np.float64), cen.shape)
        self.add(verts, uvs, faces, cen - ref)

    def quad(self, a, b, c, d, uva, uvb, uvc, uvd, facing=None):
        self.add(np.array([a, b, c, d]), np.array([uva, uvb, uvc, uvd]), np.array([[0, 1, 2], [0, 2, 3]]), facing)

    def grid(self, P: np.ndarray, U: np.ndarray, facing=None):
        """P (rows, cols, 3) vertex grid, U (rows, cols, 2): quads between neighbours.
        facing: (3,), or (rows-1, cols-1, 3) per quad."""
        r, c = P.shape[:2]
        if r < 2 or c < 2:
            return
        idx = np.arange(r * c).reshape(r, c)
        a, b = idx[:-1, :-1].ravel(), idx[:-1, 1:].ravel()
        cc, d = idx[1:, 1:].ravel(), idx[1:, :-1].ravel()
        faces = np.concatenate([np.stack([a, b, cc], 1), np.stack([a, cc, d], 1)])
        if facing is not None:
            f = np.asarray(facing, dtype=np.float64)
            if f.ndim == 3:
                f = f.reshape(-1, 3)
                f = np.concatenate([f, f])
            facing = f
        self.add(P.reshape(-1, 3), U.reshape(-1, 2), faces, facing)

    def trimesh(self) -> Optional[trimesh.Trimesh]:
        if not self.v:
            return None
        V = np.concatenate(self.v)
        F = np.concatenate(self.f)
        UV = np.concatenate(self.uv)
        tm = trimesh.Trimesh(V, F, process=False)
        tm.visual = trimesh.visual.TextureVisuals(uv=UV)
        return tm


def sweep(mb: MeshBuilder, P: np.ndarray, N: np.ndarray, base_y: np.ndarray, s: np.ndarray,
          section: list[tuple[float, float]], u_scale: float, v_scale: float, y_of: Optional[np.ndarray] = None,
          facing=("up",)):
    """Sweep a polyline cross-section along a bank. section: [(d inland, y above base), ...]
    in order; each consecutive pair is a strip, facing facing[k] ("up", "down", "river",
    "inland"; the last entry repeats). y_of: optional per-station per-point heights
    (n, len(section)) replacing base_y + dy."""
    n = len(P)
    sec = np.asarray(section, dtype=np.float64)
    m = len(sec)
    X = P[:, None, 0] + N[:, None, 0] * sec[None, :, 0]
    Z = P[:, None, 1] + N[:, None, 1] * sec[None, :, 0]
    Y = (base_y[:, None] + sec[None, :, 1]) if y_of is None else y_of
    Pg = np.stack([X, Y, Z], axis=-1)                   # (n, m, 3)
    # v runs along the section's real length at each station (heights may come from y_of).
    seg = np.concatenate([np.zeros((n, 1)), np.cumsum(np.linalg.norm(np.diff(Pg, axis=1), axis=2), axis=1)], axis=1)
    U = np.stack([np.broadcast_to(s[:, None] / u_scale, (n, m)), seg / v_scale], axis=-1)
    F = np.zeros((n - 1, m - 1, 3))
    Nm = 0.5 * (N[:-1] + N[1:])
    for k in range(m - 1):
        w = facing[min(k, len(facing) - 1)]
        if w == "up":
            F[:, k] = (0.0, 1.0, 0.0)
        elif w == "down":
            F[:, k] = (0.0, -1.0, 0.0)
        elif w in ("river", "inland"):
            sg = -1.0 if w == "river" else 1.0
            F[:, k, 0], F[:, k, 2] = sg * Nm[:, 0], sg * Nm[:, 1]
    mb.grid(Pg, U, F)


def _box_faces():
    return np.array([[0, 2, 1], [0, 3, 2]])


def oriented_block(mbs: dict, fl: np.ndarray, fr: np.ndarray, depth_dir: np.ndarray, depth: float, y0: float,
                   heights: dict, cfg: RiverbankConfig, keys: dict):
    """One building block: fl, fr the front corners on the street (x z), depth_dir unit
    inland. heights: {"gf", "upper", "mansard"} metres. Appends to the MeshBuilders in mbs
    under keys["shop"], ["facade"], ["plain"], ["roof"], ["roof_flat"], ["cornice"]."""
    gf, up, ms = heights["gf"], heights["upper"], heights["mansard"]
    front_len = float(np.linalg.norm(fr - fl))
    if front_len < 2.0:
        return
    bl, br = fl + depth_dir * depth, fr + depth_dir * depth

    def P(xz, y):
        return np.array([xz[0], y, xz[1]])

    y1, y2 = y0 + gf, y0 + gf + up
    y3 = y2 + ms
    centre = P((fl + fr + bl + br) / 4.0, (y0 + y3) / 2.0)
    river = np.array([-depth_dir[0], 0.0, -depth_dir[1]])
    UP = np.array([0.0, 1.0, 0.0])

    def out_of(*pts):
        return np.mean(pts, axis=0) - centre

    bay = cfg.bay_m
    ub = float(max(1, int(round(front_len / bay))))   # whole bays: the texture's windows land on the block
    mbs[keys["shop"]].quad(P(fl, y0), P(fr, y0), P(fr, y1), P(fl, y1), (0, 0), (ub, 0), (ub, 1), (0, 1), facing=river)
    uf = ub / 3.0                                    # the facade texture spans three bays (materials.FACADE_BAYS)
    mbs[keys["facade"]].quad(P(fl, y1), P(fr, y1), P(fr, y2), P(fl, y2), (0, 0), (uf, 0), (uf, 1), (0, 1), facing=river)
    # Cornice: a slab 0.45 m out, 0.4 m tall along the top of the stone facade.
    o = -depth_dir * 0.45
    c0, c1 = y2 - 0.1, y2 + 0.3
    mb = mbs[keys["cornice"]]
    uvq = ((0, 0), (front_len / 2, 0), (front_len / 2, 0.25), (0, 0.25))
    mb.quad(P(fl + o, c0), P(fr + o, c0), P(fr + o, c1), P(fl + o, c1), *uvq, facing=river)
    mb.quad(P(fl + o, c1), P(fr + o, c1), P(fr, c1), P(fl, c1), *uvq, facing=UP)
    mb.quad(P(fl, c0), P(fr, c0), P(fr + o, c0), P(fl + o, c0), *uvq, facing=-UP)
    # Continuous balconies on the second floor and the top floor: a stone slab 0.7 m out with
    # an iron rail on its edge (cut out), real depth where the facade texture alone is flat.
    if "balcony" in keys:
        nst = int(round(up / cfg.storey_m))
        for k in sorted({1, nst - 1}):
            yb = y1 + k * cfg.storey_m
            o2 = -depth_dir * 0.7
            mbb = mbs[keys["balcony"]]
            mbb.quad(P(fl + o2, yb), P(fr + o2, yb), P(fr, yb), P(fl, yb), *uvq, facing=UP)
            mbb.quad(P(fl + o2, yb - 0.18), P(fr + o2, yb - 0.18), P(fr + o2, yb), P(fl + o2, yb), *uvq, facing=river)
            mbb.quad(P(fl, yb - 0.18), P(fr, yb - 0.18), P(fr + o2, yb - 0.18), P(fl + o2, yb - 0.18), *uvq, facing=-UP)
            for sg in (1.0, -1.0):
                mbs[keys["balcony_rail"]].quad(P(fl + o2, yb), P(fr + o2, yb), P(fr + o2, yb + 0.95), P(fl + o2, yb + 0.95),
                                               (0, 0), (front_len / 1.2, 0), (front_len / 1.2, 1), (0, 1), facing=sg * river)
    # Side and back walls (plain stone), facing out of the block.
    for a, b in ((fr, br), (br, bl), (bl, fl)):
        L = float(np.linalg.norm(b - a))
        q = (P(a, y0), P(b, y0), P(b, y2), P(a, y2))
        mbs[keys["plain"]].quad(*q, (0, 0), (L / 4, 0), (L / 4, (y2 - y0) / 4), (0, (y2 - y0) / 4), facing=out_of(*q))
    # Mansard: four slopes up to an inset flat top.
    ins = cfg.mansard_inset_m
    lat = (fr - fl) / front_len
    ifl = fl + depth_dir * ins + lat * ins
    ifr = fr + depth_dir * ins - lat * ins
    ibl = bl - depth_dir * ins + lat * ins
    ibr = br - depth_dir * ins - lat * ins
    slope = math.hypot(ins, ms)
    q = (P(fl, y2), P(fr, y2), P(ifr, y3), P(ifl, y3))
    mbs[keys["roof"]].quad(*q, (0, 0), (ub, 0), (ub - ins / bay, 1), (ins / bay, 1), facing=river + UP)
    for a, b, ia, ib in ((fr, br, ifr, ibr), (br, bl, ibr, ibl), (bl, fl, ibl, ifl)):
        L = float(np.linalg.norm(b - a))
        q = (P(a, y2), P(b, y2), P(ib, y3), P(ia, y3))
        o2 = out_of(*q)
        o2[1] = 0.0
        mbs[keys["roof_flat"]].quad(*q, (0, 0), (L / 3, 0), (L / 3, slope / 3), (0, slope / 3), facing=o2 + UP)
    Lf = float(np.linalg.norm(ifr - ifl))
    Ld = float(np.linalg.norm(ibl - ifl))
    mbs[keys["roof_flat"]].quad(P(ifl, y3), P(ifr, y3), P(ibr, y3), P(ibl, y3), (0, 0), (Lf / 3, 0), (Lf / 3, Ld / 3), (0, Ld / 3),
                                facing=UP)
    # Chimney stacks along the party walls, the street's roofline.
    for corner, sgn in ((ifl, 1.0), (ifr, -1.0)):
        for f in (0.25, 0.7):
            c = corner + depth_dir * (Ld * f) + lat * sgn * 0.5
            _box(mbs[keys["plain"]], (c[0], y3 + 0.9, c[1]), 0.35, 0.9, 0.7, uv=(0.3, 0.3))


# ── props (unit meshes, instanced) ──────────────────────────────────────────────

def _cylinder(mb: MeshBuilder, x, z, y0, y1, r0, r1, seg=10, u0=0.0, u1=0.5, v0=0.0, v1=1.0):
    th = np.linspace(0, 2 * np.pi, seg + 1)
    ring0 = np.stack([x + r0 * np.sin(th), np.full_like(th, y0), z + r0 * np.cos(th)], 1)
    ring1 = np.stack([x + r1 * np.sin(th), np.full_like(th, y1), z + r1 * np.cos(th)], 1)
    V = np.concatenate([ring0, ring1])
    U = np.concatenate([np.stack([np.linspace(u0, u1, seg + 1), np.full(seg + 1, v0)], 1),
                        np.stack([np.linspace(u0, u1, seg + 1), np.full(seg + 1, v1)], 1)])
    m = seg + 1
    F = np.array([[i, i + 1, m + i + 1] for i in range(seg)] + [[i, m + i + 1, m + i] for i in range(seg)])
    mb.add_outward(V, U, F, axis_xz=(x, z))
    c = np.array([[x, y1, z]])
    Vc = np.concatenate([c, ring1[:-1]])
    Fc = np.array([[0, i + 1, (i + 1) % seg + 1] for i in range(seg)])
    mb.add(Vc, np.full((len(Vc), 2), [(u0 + u1) / 2, (v0 + v1) / 2]), Fc, facing=(0.0, 1.0, 0.0))


def _box(mb: MeshBuilder, c, hx, hy, hz, uv=(0.25, 0.25)):
    x, y, z = c
    V = np.array([[x + sx * hx, y + sy * hy, z + sz * hz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    F = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    mb.add_outward(V, np.tile(uv, (8, 1)), F, centre=np.asarray(c, dtype=np.float64))


def lamp_mesh() -> trimesh.Trimesh:
    """A Paris quay lamp post, 4.7 m: a flared octagonal base with a moulded drum, a
    fluted shaft ringed at its foot and collar, a scrolled collar, and a hexagonal
    lantern with a crown and finial. UVs: u < 0.5 painted cast iron, u > 0.75 glass."""
    mb = MeshBuilder()
    _cylinder(mb, 0, 0, 0.0, 0.12, 0.26, 0.26, 8)
    _cylinder(mb, 0, 0, 0.12, 0.55, 0.24, 0.16, 8)
    _cylinder(mb, 0, 0, 0.55, 0.62, 0.19, 0.19, 12)
    _cylinder(mb, 0, 0, 0.62, 1.1, 0.12, 0.1, 12)
    _cylinder(mb, 0, 0, 1.1, 1.16, 0.13, 0.13, 12)
    _cylinder(mb, 0, 0, 1.16, 3.4, 0.075, 0.06, 12)
    _cylinder(mb, 0, 0, 3.4, 3.48, 0.1, 0.1, 12)
    _cylinder(mb, 0, 0, 3.48, 3.75, 0.06, 0.14, 12)
    _cylinder(mb, 0, 0, 3.75, 3.82, 0.17, 0.17, 6)
    gl = MeshBuilder()
    _cylinder(gl, 0, 0, 3.82, 4.38, 0.15, 0.23, 6, 0.76, 0.99, 0.1, 0.9)
    _cylinder(mb, 0, 0, 4.38, 4.45, 0.27, 0.27, 6)
    _cylinder(mb, 0, 0, 4.45, 4.6, 0.25, 0.07, 6)
    _cylinder(mb, 0, 0, 4.6, 4.72, 0.035, 0.01, 6)
    tm = mb.trimesh()
    tg = gl.trimesh()
    out = trimesh.util.concatenate([tm, tg])
    out.visual = trimesh.visual.TextureVisuals(uv=np.concatenate([tm.visual.uv, tg.visual.uv]))
    return out


def bench_mesh() -> trimesh.Trimesh:
    """A 1.9 m slatted bench facing +Z (seat toward +Z), iron legs. UVs: u < 0.5 iron,
    u in [0.5, 0.75] wood."""
    mb = MeshBuilder()
    for sx in (-0.85, 0.85):
        _box(mb, (sx, 0.22, 0.0), 0.03, 0.22, 0.25, uv=(0.25, 0.5))
        _box(mb, (sx, 0.62, -0.22), 0.03, 0.2, 0.03, uv=(0.25, 0.5))
    for k, z in enumerate((-0.18, -0.06, 0.06, 0.18)):
        _box(mb, (0.0, 0.45, z), 0.95, 0.02, 0.05, uv=(0.62, 0.5))
    for y in (0.62, 0.74):
        _box(mb, (0.0, y, -0.24), 0.95, 0.05, 0.02, uv=(0.62, 0.5))
    return mb.trimesh()


def bollard_mesh() -> trimesh.Trimesh:
    mb = MeshBuilder()
    _cylinder(mb, 0, 0, 0.0, 0.55, 0.16, 0.13, 10, 0.0, 0.5, 0.0, 1.0)
    _cylinder(mb, 0, 0, 0.55, 0.62, 0.2, 0.18, 10, 0.0, 0.5, 0.0, 1.0)
    return mb.trimesh()


# ── the dressing ────────────────────────────────────────────────────────────────

@dataclass
class Instance:
    key: str
    x: float
    y: float
    z: float
    heading_deg: float          # local +Z of the prop points along (sin, cos) of this, terrain frame
    scale: float = 1.0
    kind: str = "prop"          # "prop" | "tree"
    width: Optional[float] = None   # a tree's crown width (m) when it is not the mesh's own


@dataclass
class Dressing:
    meshes: dict = field(default_factory=dict)       # key -> trimesh (terrain frame)
    instances: list = field(default_factory=list)    # [Instance]
    footprints: list = field(default_factory=list)   # [(bank, i0, i1, d0, d1)] bands where scene plants are cleared
    notes: list = field(default_factory=list)
    bank_lines: list = field(default_factory=list)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def build_riverbank(R: Raster, banks: list[Bank], cone: PhotoCone, cfg: RiverbankConfig, bank_kinds: dict,
                    upper_y: Optional[float], tree_keys: list[str], rng: np.random.Generator,
                    log: Callable[[str], None] = print, recreate: bool = False) -> Dressing:
    """Quays, upper quays, tree rows, street walls and props for each quay bank.

    recreate: the stretches the photograph shows are rebuilt too (pipeline/urban/recreate.py),
    as what a quay is at its water's edge and no more: the wall's face, its coping and a
    promenade, under keys of their own (recreated_*), where the bank was tracked. What stands
    behind it there (trees, a street) is the photograph's and is not invented."""
    out = Dressing()
    mbs: dict[str, MeshBuilder] = {}

    def M(key):
        if key not in mbs:
            mbs[key] = MeshBuilder()
        return mbs[key]

    Wl, pt, ph = cfg.lower_quay_m, cfg.parapet_t_m, cfg.parapet_h_m
    Wu = pt + cfg.sidewalk_m + cfg.road_m + cfg.far_sidewalk_m
    front = Wl + Wu                       # the street wall's front line, from the bank edge
    band_end = front + cfg.building_depth_m

    for bank in banks:
        kind = bank_kinds.get(bank.side, "quay")
        if kind != "quay":
            out.notes.append(f"{bank.side} bank: '{kind}' in the plan, not dressed")
            continue
        n = len(bank.pts)
        P, N, base = bank.pts, bank.inland, bank.top_y
        rise_full = np.clip((upper_y - base) if upper_y is not None else np.full(n, cfg.upper_rise_m), cfg.min_rise_m, cfg.max_rise_m)
        up_y = base + rise_full
        # Which stations may be dressed.
        ok = R.inside(P[:, 0] + N[:, 0] * band_end, P[:, 1] + N[:, 1] * band_end, cfg.grid_margin_m) & \
             R.inside(P[:, 0], P[:, 1], cfg.grid_margin_m)
        probe = []
        for d, y in ((0.0, base), (Wl, up_y + ph), (front, up_y + cfg.ground_floor_m + max(cfg.storeys) * cfg.storey_m + cfg.mansard_m),
                     (Wl * 0.5, base), (front + cfg.building_depth_m, up_y + 10.0)):
            probe.append(np.stack([P[:, 0] + N[:, 0] * d, np.broadcast_to(y, (n,)), P[:, 1] + N[:, 1] * d], axis=1))
        seen = np.zeros(n, dtype=bool)
        for pr in probe:
            seen |= cone.contains(pr)
        in_frame = ok & seen
        ok &= ~seen
        # Land, not water, across the band, and no cliff in it.
        dd = np.arange(1.0, band_end, 2.0)
        X = P[:, None, 0] + N[:, None, 0] * dd[None]
        Z = P[:, None, 1] + N[:, None, 1] * dd[None]
        Hb = R.at(X, Z)
        wet = ~np.isfinite(Hb) | (Hb < bank.water_y + 0.3)
        rng_h = np.nanmax(np.where(wet, np.nan, Hb), axis=1) - np.nanmin(np.where(wet, np.nan, Hb), axis=1)
        ok &= (wet.mean(axis=1) < 0.05) & (np.nan_to_num(rng_h, nan=99.0) < cfg.max_land_range_m)
        # Erode by a little so a run does not end exactly on the cone's boundary.
        from scipy.ndimage import binary_erosion
        ok = binary_erosion(ok, np.ones(5, dtype=bool), border_value=0)
        runs = [(a, b) for a, b in _runs(ok) if bank.s[b] - bank.s[a] >= cfg.min_run_m]
        out.bank_lines.append({"side": bank.side, "points": P.round(2).tolist(), "dressed": [[int(a), int(b)] for a, b in runs]})
        if recreate:
            # Inside the photograph: land along a narrow band is enough (the street band behind it is not built).
            Wr = cfg.recreate_quay_m
            dr = np.arange(1.0, Wr + 1.0, 1.0)
            Hr = R.at(P[:, None, 0] + N[:, None, 0] * dr[None], P[:, None, 1] + N[:, None, 1] * dr[None])
            dry = (np.isfinite(Hr) & (Hr >= bank.water_y + 0.3)).mean(axis=1) > 0.8
            fr = seen & dry & R.inside(P[:, 0], P[:, 1], cfg.grid_margin_m) & \
                R.inside(P[:, 0] + N[:, 0] * Wr, P[:, 1] + N[:, 1] * Wr, cfg.grid_margin_m)
            fr_runs = [(a, b) for a, b in _runs(fr) if bank.s[b] - bank.s[a] >= cfg.recreate_min_run_m]
            out.bank_lines[-1]["recreated"] = [[int(a), int(b)] for a, b in fr_runs]
            for a, b in fr_runs:
                sl = slice(a, b + 1)
                Ps, Ns, Bs, Ss = P[sl], N[sl], base[sl], bank.s[sl] - bank.s[a]
                co, ct = cfg.coping_overhang_m, cfg.coping_t_m
                sweep(M("recreated_quaywall"), Ps, Ns, Bs, Ss, [(0.0, 0.0), (0.0, 0.0)], 3.2, 3.2,
                      y_of=np.stack([np.full(len(Bs), bank.water_y - 0.8), Bs - ct + 0.02], 1), facing=("river",))
                sweep(M("recreated_coping"), Ps, Ns, Bs, Ss, [(-co, -ct), (-co, 0.12), (cfg.coping_w_m, 0.12)], 1.5, 1.5,
                      facing=("river", "up"))
                sweep(M("recreated_cobbles"), Ps, Ns, Bs, Ss, [(cfg.coping_w_m, 0.1), (Wr, 0.1), (Wr, -0.4)], 1.5, 1.5,
                      facing=("up", "inland"))
                d = np.hypot(Ps[:, 0], Ps[:, 1])
                out.notes.append(f"{bank.side} bank: {Ss[-1]:.0f} m inside the photograph rebuilt as quay wall, coping and "
                                 f"promenade ({d.min():.0f}-{d.max():.0f} m away)")
        if not runs:
            out.notes.append(f"{bank.side} bank: no stretch outside the photograph long enough to dress")
            continue
        for a, b in runs:
            sl = slice(a, b + 1)
            Ps, Ns, Bs, Ss = P[sl], N[sl], base[sl], bank.s[sl] - bank.s[a]
            L = Ss[-1]
            # The upper quay rises over ramp_m at an end that meets the photograph or the
            # grid's edge inside the dressed band; at the grid's edge it just continues.
            def end_open(i_edge):
                q = P[i_edge] + N[i_edge] * front * 0.5
                return R.inside(q[0], q[1], cfg.grid_margin_m + 6.0)
            r = np.ones(len(Ss))
            ramp = min(cfg.ramp_m, L / 3.0)
            if end_open(a):
                r = np.minimum(r, np.clip(Ss / ramp, 0.0, 1.0))
            if end_open(b):
                r = np.minimum(r, np.clip((L - Ss) / ramp, 0.0, 1.0))
            r = r * r * (3 - 2 * r)                       # eased
            rise = rise_full[sl] * r
            top = Bs + rise                               # upper quay surface
            low = Bs + 0.04
            # Coping on the existing wall's top edge.
            co = cfg.coping_overhang_m
            ct = cfg.coping_t_m
            sweep(M("urban_quaywall"), Ps, Ns, Bs, Ss, [(0.0, 0.0), (0.0, 0.0)], 3.2, 3.2,
                  y_of=np.stack([np.full(len(Bs), bank.water_y - 0.8), Bs - ct + 0.02], 1), facing=("river",))
            sweep(M("urban_coping"), Ps, Ns, Bs, Ss, [(-co, -ct), (-co, 0.12), (cfg.coping_w_m, 0.12)], 1.5, 1.5,
                  facing=("river", "up"))
            # Lower quay promenade (cobbles), a slab with a skirt so no gap shows over uneven ground.
            sweep(M("urban_cobbles"), Ps, Ns, Bs, Ss, [(cfg.coping_w_m, 0.1), (Wl, 0.1)], 1.5, 1.5)
            # Retaining wall + parapet front face (faces the river), parapet top and back.
            yw = np.stack([low - 0.3, top + ph], axis=1)
            sweep(M("urban_ashlar"), Ps, Ns, Bs, Ss, [(Wl, 0.0), (Wl, 0.0)], 3.2, 3.2, y_of=yw, facing=("river",))
            yp = np.stack([top + ph, top + ph, top + 0.02], axis=1)
            sweep(M("urban_coping"), Ps, Ns, Bs, Ss, [(Wl - 0.06, 0.0), (Wl + pt, 0.0), (Wl + pt, 0.0)], 1.5, 1.5, y_of=yp,
                  facing=("up", "inland"))
            # Upper quay: pavement, road, far pavement; a skirt at the back where no building stands.
            d0 = Wl + pt
            d1 = d0 + cfg.sidewalk_m
            d2 = d1 + cfg.road_m
            d3 = d2 + cfg.far_sidewalk_m
            Y2 = lambda: np.stack([top, top], axis=1)  # noqa: E731
            sweep(M("urban_flagstones"), Ps, Ns, Bs, Ss, [(d0, 0.0), (d1, 0.0)], 4.0, 4.0, y_of=Y2() + 0.15)
            sweep(M("urban_flagstones"), Ps, Ns, Bs, Ss, [(d1, 0.0), (d1, 0.0)], 4.0, 4.0, y_of=np.stack([top, top + 0.15], 1),
                  facing=("inland",))  # kerb
            sweep(M("urban_road"), Ps, Ns, Bs, Ss, [(d1, 0.0), (d2, 0.0)], 6.0, cfg.road_m, y_of=Y2())
            sweep(M("urban_flagstones"), Ps, Ns, Bs, Ss, [(d2, 0.0), (d2, 0.0)], 4.0, 4.0, y_of=np.stack([top + 0.15, top], 1),
                  facing=("river",))
            sweep(M("urban_flagstones"), Ps, Ns, Bs, Ss, [(d2, 0.0), (d3, 0.0)], 4.0, 4.0, y_of=Y2() + 0.15)
            out.footprints.append((bank.side, P[a], P[b], Wl - 0.5, band_end + 2.0, a, b))
            # Where the ramp is down there is no street wall; the platform's back is a wall.
            full = r > 0.995
            sweep(M("urban_ashlar"), Ps, Ns, Bs, Ss, [(d3, 0.0), (d3, 0.0)], 3.2, 3.2,
                  y_of=np.stack([top + 0.15, low - 0.5], 1), facing=("inland",))
            # Street trees in the pavement.
            tree_d = d0 + 0.62 * cfg.sidewalk_m
            k0 = rng.uniform(0, cfg.tree_spacing_m)
            for sv in np.arange(k0, L, cfg.tree_spacing_m):
                i = int(np.searchsorted(Ss, sv))
                if i >= len(Ss) or not tree_keys:
                    continue
                q = Ps[i] + Ns[i] * (tree_d + rng.uniform(-0.3, 0.3))
                hgt = rng.uniform(*cfg.tree_height_m) * (0.75 + 0.25 * r[i])
                out.instances.append(Instance(tree_keys[int(rng.integers(len(tree_keys)))], float(q[0]), float(top[i] + 0.15),
                                              float(q[1]), float(rng.uniform(0, 360)), hgt, "tree"))
            # Lamps by the parapet, benches and bollards on the lower quay.
            for sv in np.arange(cfg.lamp_spacing_m * 0.5, L, cfg.lamp_spacing_m):
                i = min(int(np.searchsorted(Ss, sv)), len(Ss) - 1)
                q = Ps[i] + Ns[i] * (d0 + 0.6)
                out.instances.append(Instance("urban_lamp", float(q[0]), float(top[i] + 0.15), float(q[1]), 0.0))
                q = Ps[i] + Ns[i] * (Wl - 0.5)
                out.instances.append(Instance("urban_lamp", float(q[0]), float(low[i] + 0.06), float(q[1]), 0.0, 0.85))
            for sv in np.arange(cfg.bench_spacing_m * 0.3, L, cfg.bench_spacing_m):
                i = min(int(np.searchsorted(Ss, sv)), len(Ss) - 1)
                q = Ps[i] + Ns[i] * (Wl - 1.3)
                h = math.degrees(math.atan2(-Ns[i, 0], -Ns[i, 1]))    # seat faces the river
                out.instances.append(Instance("urban_bench", float(q[0]), float(low[i] + 0.06), float(q[1]), h))
            for sv in np.arange(cfg.bollard_spacing_m * 0.5, L, cfg.bollard_spacing_m):
                i = min(int(np.searchsorted(Ss, sv)), len(Ss) - 1)
                q = Ps[i] + Ns[i] * 1.25
                out.instances.append(Instance("urban_bollard", float(q[0]), float(low[i] + 0.06), float(q[1]), 0.0))
            # Street wall: blocks along the stretch where the upper quay is at full height.
            fi = np.flatnonzero(full)
            if len(fi) < 2 or Ss[fi[-1]] - Ss[fi[0]] < 2.0 * cfg.block_m[0]:
                continue                             # one block alone reads as a tower, not a street
            i0, i1 = fi[0], fi[-1]
            sv = Ss[i0] + 1.0
            variant = int(rng.integers(3))
            while sv < Ss[i1] - 1.0:
                blen = float(rng.uniform(*cfg.block_m))
                se = min(sv + blen, Ss[i1])
                if Ss[i1] - se < cfg.block_m[0]:
                    se = Ss[i1]                      # no narrow block left over at the end
                ia, ib = int(np.searchsorted(Ss, sv)), min(int(np.searchsorted(Ss, se)), len(Ss) - 1)
                if ib - ia < 6:
                    break
                fl = Ps[ia] + Ns[ia] * d3
                fr = Ps[ib] + Ns[ib] * d3
                dd_ = Ns[ia] + Ns[ib]
                dd_ /= max(np.linalg.norm(dd_), 1e-9)
                # front left/right as seen from the river: the river-facing quad must wind
                # counter-clockwise from the river; with inland pointing away from the viewer,
                # "left" is where cross(lateral, inland) points up.
                lat = fr - fl
                if lat[0] * dd_[1] - lat[1] * dd_[0] > 0:
                    fl, fr = fr, fl
                stor = int(rng.choice(cfg.storeys))
                ytop = float(np.max(top[ia:ib + 1])) + 0.15
                variant = (variant + 1 + int(rng.integers(2))) % 3
                keys = {"shop": f"urban_shopfront_{int(rng.integers(3))}", "facade": f"urban_facade_{variant}_{stor}",
                        "plain": "urban_plain", "roof": "urban_mansard", "roof_flat": "urban_zinc", "cornice": "urban_coping",
                        "balcony": "urban_coping", "balcony_rail": "urban_balcony_rail"}
                for k in keys.values():
                    M(k)
                oriented_block(mbs, fl, fr, dd_, cfg.building_depth_m, ytop,
                               {"gf": cfg.ground_floor_m, "upper": stor * cfg.storey_m, "mansard": cfg.mansard_m}, cfg, keys)
                sv = se + float(rng.uniform(0.0, 0.4))
            out.notes.append(f"{bank.side} bank: dressed {L:.0f} m (stations {a}-{b}), upper quay {float(np.median(rise_full[sl])):.1f} m above the lower")

    for k, mb in mbs.items():
        tm = mb.trimesh()
        if tm is not None:
            out.meshes[k] = tm
    return out


def build_camera_bridge(R: Raster, banks: list[Bank], deck_y: float, cfg: RiverbankConfig, cone: PhotoCone,
                        upper_y: float) -> tuple[dict, list]:
    """The bridge the camera stands on, across the channel through the camera. The camera
    stands on its upstream pavement, just behind the parapet (the photograph looks over
    it); section across the deck, front to back: parapet, pavement, kerb, a marked
    roadway, kerb, pavement, parapet. Piers in the water, abutments onto the upper quays,
    lamps along both pavements. Returns ({key: trimesh}, [Instance])."""
    near = []
    for b in banks:
        k = int(np.argmin(np.hypot(b.pts[:, 0], b.pts[:, 1])))
        near.append((b.pts[k], b.inland[k], b))
    if len(near) != 2:
        return {}, []
    (pa, na, ba), (pb, nb, bb) = near
    across = (pb - pa) / max(float(np.linalg.norm(pb - pa)), 1e-9)
    along = np.array([-across[1], across[0]])
    if along[1] < 0:                      # along: the photograph's direction (+z)
        along = -along
    land = cfg.lower_quay_m + cfg.parapet_t_m + cfg.sidewalk_m + cfg.road_m * 0.5
    def proj(p):
        return across * float(np.dot(p, across))
    A, B = proj(pa + na * land), proj(pb + nb * land)
    span = float(np.linalg.norm(B - A))
    u_hat = (B - A) / max(span, 1e-9)
    def P(xz, y):
        return np.array([xz[0], y, xz[1]])
    pt, pw, kerb = 0.5, 4.0, 0.15
    e_front = 0.45 + pt                    # the deck's upstream edge; the camera stands 0.45 m behind the parapet
    e_back = e_front - cfg.bridge_width_m
    sw_y, rd_y = deck_y, deck_y - kerb
    thick = 1.6
    UP, DOWN = (0.0, 1.0, 0.0), (0.0, -1.0, 0.0)
    walk, road, stone = MeshBuilder(), MeshBuilder(), MeshBuilder()

    def strip(mb, e0, e1, y, tile_u, v0, v1, facing):
        a0, a1 = A + along * e0, B + along * e0
        b0, b1 = A + along * e1, B + along * e1
        mb.quad(P(a0, y), P(a1, y), P(b1, y), P(b0, y), (0, v0), (span / tile_u, v0), (span / tile_u, v1), (0, v1), facing=facing)

    def wall(mb, e, y0, y1, sgn, tile=3.0):
        a0, a1 = A + along * e, B + along * e
        mb.quad(P(a0, y0), P(a1, y0), P(a1, y1), P(a0, y1), (0, 0), (span / tile, 0), (span / tile, (y1 - y0) / tile),
                (0, (y1 - y0) / tile), facing=(sgn * along[0], 0.0, sgn * along[1]))

    f_in = e_front - pt                    # inner face of the front parapet
    b_in = e_back + pt
    if cfg.bridge_width_m < 10.0:
        # A footway: one pavement between the railings.
        strip(walk, b_in, f_in, sw_y, 4.0, b_in / 4.0, f_in / 4.0, UP)
    else:
        strip(walk, f_in - pw, f_in, sw_y, 4.0, (f_in - pw) / 4.0, f_in / 4.0, UP)
        strip(walk, b_in, b_in + pw, sw_y, 4.0, b_in / 4.0, (b_in + pw) / 4.0, UP)
        strip(road, b_in + pw, f_in - pw, rd_y, 6.0, 0.0, 1.0, UP)
        wall(walk, f_in - pw, rd_y, sw_y, -1.0)            # kerbs, facing the roadway
        wall(walk, b_in + pw, rd_y, sw_y, +1.0)
    strip(stone, e_back, e_front, deck_y - thick, 3.0, 0.0, cfg.bridge_width_m / 3.0, DOWN)
    wall(stone, e_front, deck_y - thick, sw_y, +1.0)   # fascias
    wall(stone, e_back, deck_y - thick, sw_y, -1.0)
    # Parapets: a stone curb with a cast-iron railing on it (cut out: the river shows through).
    ph = cfg.bridge_parapet_h_m
    curb = 0.32
    rail = MeshBuilder()
    for e0 in (f_in, e_back):
        c = (A + B) / 2 + along * (e0 + pt / 2)
        _oriented_box_into(stone, P(c, sw_y + curb / 2), u_hat, span / 2, curb / 2, pt / 2, 1.5)
        # Two layers 4 cm apart: the members have depth from an angle, not one painted sheet.
        for sgn, off in ((1.0, 0.02), (-1.0, -0.02)):
            a0, a1 = A + along * (e0 + pt / 2 + off), B + along * (e0 + pt / 2 + off)
            rail.quad(P(a0, sw_y + curb), P(a1, sw_y + curb), P(a1, sw_y + ph), P(a0, sw_y + ph),
                      (0, 0), (span / 1.2, 0), (span / 1.2, 1), (0, 1), facing=(sgn * along[0], 0.0, sgn * along[1]))
    water_y = ba.water_y
    for f in (1 / 3, 2 / 3):
        c = proj(pa + (pb - pa) * f) + along * (e_back + e_front) / 2
        top = deck_y - thick
        _oriented_box_into(stone, P(c, (water_y - 3.0 + top) / 2), u_hat, 2.2, (top - water_y + 3.0) / 2,
                           cfg.bridge_width_m / 2 + 0.6, 3.0)
    for E in (A, B):
        c = E + along * (e_back + e_front) / 2
        h0 = min(upper_y, deck_y - thick) - 8.0
        _oriented_box_into(stone, P(c, (h0 + deck_y - thick) / 2), u_hat, 1.5, (deck_y - thick - h0) / 2,
                           cfg.bridge_width_m / 2, 3.0)
    inst = []
    for t in np.arange(-span / 2 + 6.0, span / 2 - 6.0, 18.0):
        for e in ((b_in + 0.4,) if cfg.bridge_width_m < 10.0 else (f_in - 0.5, b_in + 0.5)):
            q = (A + B) / 2 + u_hat * t + along * e
            if np.hypot(q[0], q[1]) < 7.0:
                continue                     # not at the viewer's elbow
            inst.append(Instance("urban_lamp", float(q[0]), float(sw_y), float(q[1]), 0.0))
    out = {}
    for k, m in (("urban_bridge_walk", walk), ("urban_bridge_road", road), ("urban_bridge_stone", stone),
                 ("urban_bridge_railing", rail)):
        tm = m.trimesh()
        if tm is not None:
            out[k] = tm
    return out, inst


def build_camera_building(R: Raster, cam_y: float, eye_m: float, cfg: RiverbankConfig,
                          width_m: float = 44.0) -> tuple[dict, list, dict]:
    """The building the camera looks out of, when the plan puts it at a window or on a
    balcony high over a street. Local frame: camera at x = z = 0, the photograph along +z.
    A block of the street's own kind (ground floor, stone storeys, mansard) whose facade
    stands 2.4 m behind the camera, with a continuous stone terrace under the viewer's feet
    (floor at cam_y - eye_m, 3.3 m deep) and an iron rail on its edge. Everything is behind
    or under the viewer: the rail's top is 35 degrees or more below the horizon, under any
    photograph's lower edge. Returns ({key: trimesh}, notes, info)."""
    deck_y = float(cam_y) - float(eye_m)
    xs = np.linspace(-30.0, 30.0, 25)
    zs = np.linspace(6.0, 60.0, 28)
    gx, gz = np.meshgrid(xs, zs)
    hs = np.asarray(R.at(gx.ravel(), gz.ravel()), dtype=np.float64)
    hs = hs[np.isfinite(hs)]
    if hs.size < 20:
        return {}, ["the camera's building: no ground in front of the camera to stand it on"], {}
    street_y = float(np.median(hs))
    rise = deck_y - street_y
    if rise < 3.0:
        return {}, [f"the camera's building: the viewer's floor is only {rise:.1f} m above the street"], {}
    storeys = max(2, int(math.ceil(max(rise - cfg.ground_floor_m, 0.0) / cfg.storey_m)) + 1)
    front_z, depth_z = -2.4, 3.3     # a terrace: the wall is not at the viewer's shoulder when they turn round
    fl, fr = np.array([-width_m / 2.0, front_z]), np.array([width_m / 2.0, front_z])
    dd = np.array([0.0, -1.0])
    keys = {"shop": "urban_shopfront_0", "facade": f"urban_facade_0_{min(max(storeys, 5), 6)}", "plain": "urban_plain",
            "roof": "urban_mansard", "roof_flat": "urban_zinc", "cornice": "urban_coping"}
    mbs = {k: MeshBuilder() for k in set(keys.values()) | {"urban_coping", "urban_balcony_rail"}}
    oriented_block(mbs, fl, fr, dd, cfg.building_depth_m, street_y,
                   {"gf": cfg.ground_floor_m, "upper": storeys * cfg.storey_m, "mansard": cfg.mansard_m}, cfg, keys)

    def P(x, y, z):
        return np.array([x, y, z])
    w = width_m / 2.0
    z0, z1 = front_z, front_z + depth_z
    UP, DOWN, OUT = np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])
    uvq = ((0, 0), (width_m / 2, 0), (width_m / 2, 0.5), (0, 0.5))
    slab = mbs["urban_coping"]
    slab.quad(P(-w, deck_y, z1), P(w, deck_y, z1), P(w, deck_y, z0), P(-w, deck_y, z0), *uvq, facing=UP)
    slab.quad(P(-w, deck_y - 0.22, z1), P(w, deck_y - 0.22, z1), P(w, deck_y, z1), P(-w, deck_y, z1), *uvq, facing=OUT)
    slab.quad(P(-w, deck_y - 0.22, z0), P(w, deck_y - 0.22, z0), P(w, deck_y - 0.22, z1), P(-w, deck_y - 0.22, z1), *uvq, facing=DOWN)
    for sg in (1.0, -1.0):
        mbs["urban_balcony_rail"].quad(P(-w, deck_y, z1), P(w, deck_y, z1), P(w, deck_y + 1.0, z1), P(-w, deck_y + 1.0, z1),
                                       (0, 0), (width_m / 1.2, 0), (width_m / 1.2, 1), (0, 1), facing=sg * OUT)
    meshes = {}
    for k, mb in mbs.items():
        tm = mb.trimesh()
        if tm is not None:
            meshes["camera_" + k] = tm
    info = {"street_y": round(street_y, 2), "deck_y": round(deck_y, 2), "storeys": storeys, "width_m": width_m}
    return meshes, [f"the camera's building: balcony floor at y {deck_y:.1f}, {rise:.1f} m above the street "
                    f"(y {street_y:.1f}); ground floor + {storeys} storeys + mansard, {width_m:.0f} m of facade"], info


def _oriented_box_into(mb: MeshBuilder, c3: np.ndarray, u2: np.ndarray, hu: float, hy: float, hw: float, tex_m: float):
    """An axis-u box with per-face UVs in metres / tex_m, faces looking out of it."""
    u = np.array([u2[0], 0.0, u2[1]])
    w = np.array([-u2[1], 0.0, u2[0]])
    y = np.array([0.0, 1.0, 0.0])
    def face(cn, a, b, ha, hb):
        p = [cn - a * ha - b * hb, cn + a * ha - b * hb, cn + a * ha + b * hb, cn - a * ha + b * hb]
        uv = [(0, 0), (2 * ha / tex_m, 0), (2 * ha / tex_m, 2 * hb / tex_m), (0, 2 * hb / tex_m)]
        mb.quad(*p, *uv, facing=cn - c3)
    face(c3 + y * hy, u, w, hu, hw)
    face(c3 - y * hy, u, w, hu, hw)
    face(c3 + w * hw, u, y, hu, hy)
    face(c3 - w * hw, u, y, hu, hy)
    face(c3 + u * hu, w, y, hw, hy)
    face(c3 - u * hu, w, y, hw, hy)
