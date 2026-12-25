"""The `physics` section of a web scene bundle (docs/viewer/FORMAT.md "physics").

Built from the bundle's own files (env.glb, water.glb, models, instances.json, manifest.json),
so it describes exactly what a viewer draws, plus two things from the run when it is given:
the Scene Graph stage's physical_properties.json (rigid-body numbers per model) and the fitted
skeletons (skeletons.json). Without fitted skeletons each swaying kind gets a prior skeleton
tuned to the sway the scene already has.

    cd server && python -m physics.bundle <bundle dir> [--run ../output/<run id>]

writes physics.json, physics_wind.bin and physics_water.bin into the bundle and names them in
manifest.json. scripts/export-web-scene.py calls build() for every export.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from .wind import WindParams
from .water import WaterParams
from .shore import shore_bed
from .skeleton import prior_skeleton, modal_reduce
from . import plant

MAX_SLICES = 16
# A kind with no fit takes the scene's analytic sway as its lean in at least this much wind
# (a gentle breeze, as the fitted kinds' clips ask for): a scene's own wind speed can be a
# pattern speed under 1 m/s, in which nothing leans that far.
PRIOR_REF_WIND = 2.5
_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


# ── a small GLB reader (accessors only) ─────────────────────────────────────────────
class Glb:
    def __init__(self, path: Path):
        b = Path(path).read_bytes()
        n = struct.unpack("<I", b[12:16])[0]
        self.g = json.loads(b[20:20 + n])
        off = 20 + n
        m = struct.unpack("<I", b[off:off + 4])[0] if off + 8 <= len(b) else 0
        self.bin = b[off + 8:off + 8 + m]

    def accessor(self, i: int) -> np.ndarray:
        a = self.g["accessors"][i]
        bv = self.g["bufferViews"][a["bufferView"]]
        dt = np.dtype(_CT[a["componentType"]]).newbyteorder("<")
        nc = _NC[a["type"]]
        start = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride") or dt.itemsize * nc
        raw = np.frombuffer(self.bin, np.uint8, count=(a["count"] - 1) * stride + dt.itemsize * nc, offset=start)
        if stride == dt.itemsize * nc:
            out = raw.view(dt).reshape(a["count"], nc)
        else:
            idx = (np.arange(a["count"])[:, None] * stride + np.arange(dt.itemsize * nc)[None, :]).ravel()
            out = raw[idx].view(dt).reshape(a["count"], nc)
        out = out.astype(np.float64)
        if a.get("normalized"):
            out = out / float(np.iinfo(_CT[a["componentType"]]).max)
        return out

    def node_points(self, node: dict, attrs=("POSITION",)) -> dict:
        """The node's mesh vertices in the file's frame, with the named attributes."""
        res = {k: [] for k in attrs}
        if "mesh" not in node:
            return {k: np.zeros((0, 3)) for k in attrs}
        M = np.array(node["matrix"], np.float64).reshape(4, 4).T if "matrix" in node else None
        for prim in self.g["meshes"][node["mesh"]]["primitives"]:
            at = prim["attributes"]
            if not all(k in at for k in attrs):
                continue
            for k in attrs:
                v = self.accessor(at[k])
                if k == "POSITION" and M is not None:
                    v = v @ M[:3, :3].T + M[:3, 3]
                elif k == "POSITION" and "translation" in node:
                    v = v + np.array(node["translation"])
                res[k].append(v)
        return {k: (np.concatenate(v) if v else np.zeros((0, 3))) for k, v in res.items()}

    def surface_points(self, spacing: float, node: dict | None = None, matrix: np.ndarray | None = None,
                       cap: int = 400000) -> np.ndarray:
        """Points on the triangles of a node (or of every mesh), no further apart than
        `spacing` after `matrix` (4x4, applied to the points), for rasterising onto a grid."""
        out = []
        meshes = [self.g["meshes"][node["mesh"]]] if node is not None and "mesh" in node else self.g.get("meshes", [])
        N = np.array(node["matrix"], np.float64).reshape(4, 4).T if node is not None and "matrix" in node else np.eye(4)
        M = (matrix if matrix is not None else np.eye(4)) @ N
        for m in meshes:
            for prim in m["primitives"]:
                P = self.accessor(prim["attributes"]["POSITION"]) @ M[:3, :3].T + M[:3, 3]
                I = (self.accessor(prim["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in prim
                     else np.arange(len(P) - len(P) % 3).reshape(-1, 3))
                A, B, C = P[I[:, 0]], P[I[:, 1]], P[I[:, 2]]
                longest = np.maximum.reduce([np.linalg.norm(B - A, axis=1), np.linalg.norm(C - B, axis=1), np.linalg.norm(A - C, axis=1)])
                out.append(P)
                for k in sorted(set(np.minimum(np.ceil(longest / spacing), 64).astype(int))):
                    if k <= 1:
                        continue
                    sel = np.minimum(np.ceil(longest / spacing), 64).astype(int) == k
                    u, v = np.meshgrid(np.arange(k + 1) / k, np.arange(k + 1) / k)
                    keep = (u + v) <= 1.0 + 1e-9
                    u, v = u[keep], v[keep]
                    pts = (A[sel][:, None, :] * (1 - u - v)[None, :, None] + B[sel][:, None, :] * u[None, :, None]
                           + C[sel][:, None, :] * v[None, :, None]).reshape(-1, 3)
                    out.append(pts)
        P = np.concatenate(out) if out else np.zeros((0, 3))
        if len(P) > cap:
            P = P[np.random.default_rng(0).choice(len(P), cap, replace=False)]
        return P

    def bounds(self):
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for m in self.g.get("meshes", []):
            for prim in m["primitives"]:
                a = self.g["accessors"][prim["attributes"]["POSITION"]]
                if "min" in a:
                    lo = np.minimum(lo, a["min"]); hi = np.maximum(hi, a["max"])
        return lo, hi


# ── grid helpers ─────────────────────────────────────────────────────────────────
def _scatter(n, origin, dx, x, z, val=None, how="mean"):
    ix = np.floor((x - origin[0]) / dx).astype(np.int64)
    iz = np.floor((z - origin[1]) / dx).astype(np.int64)
    ok = (ix >= 0) & (ix < n) & (iz >= 0) & (iz < n)
    flat = iz[ok] * n + ix[ok]
    cnt = np.bincount(flat, minlength=n * n).astype(np.float64)
    if val is None:
        return cnt.reshape(n, n)
    v = np.asarray(val, np.float64)[ok]
    if how == "max":
        out = np.full(n * n, -np.inf)
        np.maximum.at(out, flat, v)
        return out.reshape(n, n), cnt.reshape(n, n)
    s = np.bincount(flat, weights=v, minlength=n * n)
    return (s / np.maximum(cnt, 1)).reshape(n, n), cnt.reshape(n, n)


def _fill(a: np.ndarray, known: np.ndarray, rounds: int = 400) -> np.ndarray:
    """Unknown cells take the mean of their known neighbours, ring by ring."""
    a = np.where(known, a, 0.0).astype(np.float64)
    k = known.astype(np.float64)
    for _ in range(rounds):
        if k.min() > 0:
            break
        s = np.zeros_like(a); c = np.zeros_like(a)
        for dz, dxi in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            s += np.roll(a * k, (dz, dxi), (0, 1)); c += np.roll(k, (dz, dxi), (0, 1))
        new = (k == 0) & (c > 0)
        a[new] = s[new] / c[new]
        k[new] = 1.0
    return a


def _blur(a: np.ndarray, cells: float) -> np.ndarray:
    r = max(int(round(cells)), 1)
    out = a.astype(np.float64)
    for ax in (0, 1):
        c = np.cumsum(np.concatenate([np.repeat(out.take([0], ax), r + 1, ax), out, np.repeat(out.take([-1], ax), r, ax)], ax), ax)
        out = (c.take(range(2 * r + 1, c.shape[ax]), ax) - c.take(range(0, c.shape[ax] - 2 * r - 1), ax)) / (2 * r + 1)
    return out


def _mat(m16) -> np.ndarray:
    return np.array(m16, np.float64).reshape(4, 4).T          # column-major


def _strip(key: str) -> str:
    return re.sub(r"(_v\d+|_hue\d+|_card)$", "", key)


def _lookup(table: dict, key: str):
    if not table:
        return None
    for k in (key, _strip(key), _strip(_strip(key))):
        if k in table:
            return table[k]
    safe = {re.sub(r"[^A-Za-z0-9_.-]", "_", k): v for k, v in table.items()}
    for k in (key, _strip(key)):
        if k in safe:
            return safe[k]
    return None


def _floors(top: np.ndarray, feet, org, dx: float, step_m: float = 0.5, reach_m: float = 1.0) -> np.ndarray:
    """Cells of a standing surface: from each foot, outward over cells whose tops are level."""
    n = top.shape[0]
    out = np.zeros((n, n), bool)
    todo = []
    for x, y, z in feet:
        ix, iz = int(np.floor((x - org[0]) / dx)), int(np.floor((z - org[1]) / dx))
        for j in range(max(iz - 1, 0), min(iz + 2, n)):
            for i in range(max(ix - 1, 0), min(ix + 2, n)):
                if not out[j, i] and abs(top[j, i] - y) < reach_m:
                    out[j, i] = True
                    todo.append((j, i))
    while todo:
        j, i = todo.pop()
        for a, b in ((j - 1, i), (j + 1, i), (j, i - 1), (j, i + 1)):
            if 0 <= a < n and 0 <= b < n and not out[a, b] and abs(top[a, b] - top[j, i]) < step_m:
                out[a, b] = True
                todo.append((a, b))
    return out


# ── the build ────────────────────────────────────────────────────────────────────
def build(bundle: Path, run: Path | None = None, wind_n: int = 128, wind_size_m: float = 200.0,
          water_n: int = 256, water_max_m: float = 400.0, log=print, blocks: Path | None = None) -> dict:
    bundle = Path(bundle)
    manifest = json.loads((bundle / "manifest.json").read_text())
    inst = json.loads((bundle / manifest.get("instances", "instances.json")).read_text())
    statics = inst.get("static") or {}
    movers = inst.get("movers") or []
    motion = manifest.get("motion") or {}
    mw = motion.get("wind") or {}
    cam = (manifest.get("camera") or {}).get("position") or [0.0, 0.0, 0.0]
    props = {}
    if run is not None:
        for cand in (Path(run) / "Scene Graph" / "physical_properties.json", Path(run) / "physical_properties.json"):
            if cand.exists():
                props = json.loads(cand.read_text())
                break
    fitted = _load_skeletons(run)
    dyn = _load_dynamics(run)

    model_bounds, model_glb = {}, {}
    for key, rel in (manifest.get("models") or {}).items():
        p = bundle / rel
        if p.exists():
            try:
                model_glb[key] = Glb(p)
                model_bounds[key] = model_glb[key].bounds()
            except Exception as exc:  # noqa: BLE001
                log(f"physics: {rel}: {type(exc).__name__}: {exc}")

    env = Glb(bundle / manifest["env"]) if manifest.get("env") and (bundle / manifest["env"]).exists() else None
    water = Glb(bundle / manifest["water"]) if manifest.get("water") and (bundle / manifest["water"]).exists() else None
    wpts = None
    if water is not None:
        node = next((nd for nd in water.g["nodes"] if "mesh" in nd), None)
        at = water.g["meshes"][node["mesh"]]["primitives"][0]["attributes"] if node else {}
        names = ["POSITION"] + [k for k in ("_SHORE", "_CURRENT") if k in at]
        wpts = water.node_points(node, tuple(names))
        if len(wpts["POSITION"]) == 0:
            wpts = None

    # ── wind grid ──
    wp = WindParams(n=wind_n, size_m=wind_size_m, origin=(cam[0] - wind_size_m / 2, cam[2] - wind_size_m / 2),
                    dir=tuple(mw.get("dir") or (1.0, 0.0)), speed_ms=max(float(mw.get("speedMs") or 2.0), 0.5),
                    gustiness=float(np.clip(mw.get("gustiness", 0.4), 0.0, 1.0)))
    n, dx, org = wp.n, wp.dx, wp.origin
    ground = np.zeros((n, n)); known = np.zeros((n, n), bool)
    tall_pts = []
    if env is not None:
        for nd in env.g["nodes"]:
            role = (nd.get("extras") or {}).get("role")
            if role == "terrain":
                P = env.node_points(nd)["POSITION"]
                g, c = _scatter(n, org, dx, P[:, 0], P[:, 2], P[:, 1])
                ground = np.where(c > 0, g, ground); known |= c > 0
            elif role in ("formation", "wall"):
                tall_pts.append(env.surface_points(0.5 * dx, nd))
    level = None
    if wpts is not None:
        level = float(np.median(wpts["POSITION"][:, 1]))
        wsurf = water.surface_points(0.5 * dx, next(nd for nd in water.g["nodes"] if "mesh" in nd))
        over = _scatter(n, org, dx, wsurf[:, 0], wsurf[:, 2]) > 0
        ground = np.where(over & (~known | (ground < level)), level, ground)
        known |= over
    ground = _fill(ground, known) if known.any() else ground
    solid = np.zeros((n, n)); drag = np.zeros((n, n))
    relief = ground - _blur(ground, 15.0 / dx)
    solid = np.maximum(solid, np.clip((relief - 3.0) / 8.0, 0.0, 0.8))

    def ground_at(x, z):
        ix = np.clip(np.floor((np.asarray(x) - org[0]) / dx).astype(int), 0, n - 1)
        iz = np.clip(np.floor((np.asarray(z) - org[1]) / dx).astype(int), 0, n - 1)
        return ground[iz, ix]

    for P in tall_pts:
        if len(P) == 0:
            continue
        hi = P[:, 1] - ground_at(P[:, 0], P[:, 2]) > 2.5
        if hi.any():
            solid = np.maximum(solid, (_scatter(n, org, dx, P[hi, 0], P[hi, 2]) > 0) * 1.0)
    top_of = np.full((n, n), -np.inf)      # the highest solid thing in each cell
    feet = []                              # where things stand: (x, y, z) of every small one's base

    def see(Q):
        ix = np.floor((Q[:, 0] - org[0]) / dx).astype(int); iz = np.floor((Q[:, 2] - org[1]) / dx).astype(int)
        k = (ix >= 0) & (ix < n) & (iz >= 0) & (iz < n)
        np.maximum.at(top_of, (iz[k], ix[k]), Q[k, 1])
    for P in tall_pts:
        if len(P):
            see(P)
    n_solid = n_porous = 0
    for key, e in statics.items():
        if key not in model_bounds or e.get("billboard") or key.endswith("_card"):
            continue
        lo, hi = model_bounds[key]
        ext = hi - lo
        for m16 in e.get("matrices") or []:
            M = _mat(m16)
            sc = np.linalg.norm(M[:3, :3], axis=0)
            centre = M[:3, :3] @ ((lo + hi) / 2) + M[:3, 3]
            if not (org[0] <= centre[0] <= org[0] + wp.size_m and org[1] <= centre[2] <= org[1] + wp.size_m):
                continue
            height = ext[1] * sc[1]
            top = M[:3, 3][1] + hi[1] * sc[1] - float(ground_at(centre[0], centre[2]))
            if e.get("sway") or max(ext[0] * sc[0], ext[2] * sc[2]) < 2.0:
                feet.append((centre[0], M[:3, 3][1] + lo[1] * sc[1], centre[2]))
            if e.get("sway"):
                if height < 2.0:
                    continue                                  # flowers and grass are the ground's roughness
                r = 0.4 * max(ext[0] * sc[0], ext[2] * sc[2])
                k = 0.12 * min(height / wp.z_ref_m, 1.0)
                c = np.arange(n) + 0.5
                d2 = (org[0] + c * dx - centre[0])[None, :] ** 2 + (org[1] + c * dx - centre[2])[:, None] ** 2
                drag += k * np.exp(-d2 / (2 * max(r, dx) ** 2))
                n_porous += 1
            elif top >= 2.5 and height >= 2.5 and max(ext[0] * sc[0], ext[2] * sc[2]) >= 2.0:
                # the model's own surface, where it stands more than 2.5 m over the ground under it
                Q = model_glb[key].surface_points(0.5 * dx, None, M)
                if len(Q):
                    see(Q)
                Q = Q[Q[:, 1] - ground_at(Q[:, 0], Q[:, 2]) > 2.5]
                if len(Q):
                    solid = np.maximum(solid, (_scatter(n, org, dx, Q[:, 0], Q[:, 2]) > 0) * 1.0)
                    n_solid += 1
    # A raised floor (a quay, a terrace) is ground and not an obstacle: the level tops joined to
    # where trees, lamps and benches stand.
    floor = _floors(top_of, feet, org, dx)
    ground = np.where(floor, np.maximum(ground, top_of), ground)
    solid = np.where(floor, 0.0, solid)
    drag = np.minimum(drag, 0.5)
    if level is not None:
        solid = np.where(over, 0.0, solid)
    (bundle / "physics_wind.bin").write_bytes(np.stack([solid, drag, ground]).astype("<f4").tobytes())
    wind_json = wp.to_json()
    wind_json.update({"file": "physics_wind.bin", "layout": ["solid", "drag", "ground"],
                      "solidCells": int((solid > 0.5).sum()), "porousCells": int((drag > 0.01).sum())})
    log(f"physics: wind {n}x{n} at {dx:.2f} m, {int((solid > 0.5).sum())} solid cell(s) ({n_solid} object(s)), "
        f"{int((drag > 0.01).sum())} porous cell(s) ({n_porous} plant(s)), base {wp.speed_ms:.2f} m/s")

    # ── water grid ──
    water_json = None
    if wpts is not None:
        P = wpts["POSITION"]
        lo, hi = P[:, [0, 2]].min(0), P[:, [0, 2]].max(0)
        size = float(min(max(hi - lo), water_max_m))
        ctr = (lo + hi) / 2
        for a in (0, 1):                                      # keep the water nearest the camera inside
            c = cam[0] if a == 0 else cam[2]
            lo_ok, hi_ok = lo[a] + size / 2, hi[a] - size / 2
            ctr[a] = np.clip(c, lo_ok, hi_ok) if hi[a] - lo[a] > size else ctr[a]
        kind = (motion.get("water") or {}).get("kind") or ((next((nd for nd in water.g["nodes"] if "mesh" in nd), {}).get("extras") or {}).get("kind")) or "river"
        m = water_n
        worg = (float(ctr[0] - size / 2), float(ctr[1] - size / 2))
        wdx = size / m
        node_w = next(nd for nd in water.g["nodes"] if "mesh" in nd)
        S = water.surface_points(0.5 * wdx, node_w)          # the sheet's triangles, not only its vertices
        wet = _scatter(m, worg, wdx, S[:, 0], S[:, 2]) > 0
        nb = sum(np.roll(wet, s, (0, 1)).astype(int) for s in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)))
        wet = wet | (nb >= 5)
        if "_SHORE" in wpts:
            shore, c = _scatter(m, worg, wdx, P[:, 0], P[:, 2], wpts["_SHORE"][:, 0])
            shore = _fill(shore, c > 0)
        else:
            shore = np.full((m, m), 10.0)
        cap = 8.0 if kind == "sea" else 5.0
        depth = np.clip(0.4 + 0.15 * shore, 0.4, cap)
        bed = np.where(wet, level - depth, level + 1.5)
        cur = np.zeros((2, m, m))
        swell_dir = (0.0, 1.0)
        if "_CURRENT" in wpts:
            for a in (0, 1):
                v, c = _scatter(m, worg, wdx, P[:, 0], P[:, 2], wpts["_CURRENT"][:, a])
                cur[a] = _fill(v, c > 0) * wet
            mean = np.array([cur[0][wet].mean(), cur[1][wet].mean()]) if wet.any() else np.zeros(2)
            if kind == "sea":
                if np.linalg.norm(mean) > 1e-4:
                    swell_dir = tuple(float(v) for v in mean / np.linalg.norm(mean))
                cur[:] = 0.0                                  # at sea _CURRENT is the swell's heading, not a flow
        # Open edges: where the sheet ends against its own bounding box (or the grid) on a broad
        # front, the water goes on beyond it. Cells within sponge_cells of such an edge let
        # waves leave (and, at sea, are where the swell comes in).
        sponge_cells = 10
        sponge = np.zeros((m, m))
        edges = []
        for side in range(4):                                 # -x, +x, -z, +z
            A = wet if side < 2 else wet.T                    # scan along columns
            A = A if side % 2 == 0 else A[:, ::-1]
            cols = np.where(A.any(0))[0]
            is_open = False
            if len(cols):
                c0 = int(cols[0])
                is_open = bool(A[:, c0:c0 + 3].mean(0).max() > 0.05)
                if is_open:
                    band = np.clip(1.0 - (np.arange(m) - c0) / sponge_cells, 0.0, 1.0) * (np.arange(m) >= c0)
                    B = np.broadcast_to(band[None, :], (m, m))
                    B = B if side % 2 == 0 else B[:, ::-1]
                    B = B if side < 2 else B.T
                    sponge = np.maximum(sponge, B)
            edges.append(is_open)
        if kind == "sea":
            # The side the swell runs toward is the coast, however the sheet happens to touch its box there.
            for side, out_n in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
                if edges[side] and out_n[0] * swell_dir[0] + out_n[1] * swell_dir[1] > 0.5:
                    edges[side] = False
            k = np.arange(m)
            xs, zs = np.where(wet.any(0))[0], np.where(wet.any(1))[0]
            near = [np.broadcast_to(v, (m, m)) for v in ((k - xs[0])[None, :], (xs[-1] - k)[None, :], (k - zs[0])[:, None], (zs[-1] - k)[:, None])]
            sponge = np.max([np.clip(1.0 - near[s] / sponge_cells, 0.0, 1.0) * edges[s] for s in range(4)], 0)
            # The real ground over the water line, and a bed that shelves to it.
            land = np.full((m, m), np.nan)
            for nd in (env.g["nodes"] if env is not None else []):
                if (nd.get("extras") or {}).get("role") in ("terrain", "formation", "wall"):
                    Q = env.surface_points(0.5 * wdx, nd)
                    if len(Q):
                        g, c = _scatter(m, worg, wdx, Q[:, 0], Q[:, 2], Q[:, 1])
                        land = np.fmax(land, np.where(c > 0, g - level, np.nan))
            # What stands in the water as a model of its own (a sea stack, a pier) stops it as a cliff does.
            block = np.zeros((m, m), bool)
            for key, e in statics.items():
                if key not in model_bounds or e.get("billboard") or e.get("sway") or key.endswith("_card"):
                    continue
                blo, bhi = model_bounds[key]
                for m16 in e.get("matrices") or []:
                    M = _mat(m16)
                    sc = np.linalg.norm(M[:3, :3], axis=0)
                    if max((bhi - blo)[0] * sc[0], (bhi - blo)[2] * sc[2]) < 1.5 * wdx:
                        continue
                    Q = model_glb[key].surface_points(0.5 * wdx, None, M)
                    if len(Q) == 0 or Q[:, 1].min() > level + 0.3 or Q[:, 1].max() < level + 0.3:
                        continue
                    ix = np.floor((Q[:, 0] - worg[0]) / wdx).astype(int); iz = np.floor((Q[:, 2] - worg[1]) / wdx).astype(int)
                    k = (ix >= 0) & (ix < m) & (iz >= 0) & (iz < m)
                    top = np.full((m, m), -np.inf); foot = np.full((m, m), np.inf)
                    np.maximum.at(top, (iz[k], ix[k]), Q[k, 1]); np.minimum.at(foot, (iz[k], ix[k]), Q[k, 1])
                    here = (top > level + 0.3) & (foot < level + 0.3)          # it meets the water here: not an overhang
                    block |= here & wet
                    land = np.where(here, np.fmax(land, np.maximum(top - level, 2.0)), land)      # a face, however low its edge
            wet &= ~block
            bed = level + shore_bed(wet, land, wdx, cap, edges)
        sponge = sponge * wet
        mwat = motion.get("water") or {}
        prm = WaterParams(n=m, size_m=size, origin=worg, level_m=level, depth_cap_m=cap, kind=kind,
                          open_edges=tuple(edges), sponge_cells=sponge_cells, swell_amp_m=0.5 if kind == "sea" else 0.0,
                          bed_drag=0.01 if kind == "sea" else 0.0, soak_m_s=0.01 if kind == "sea" else 0.0, damp_per_s=0.005 if kind == "sea" else 0.05,
                          swell_period_s=float(mwat.get("swellPeriodS") or 10.0), swell_dir=swell_dir)
        (bundle / "physics_water.bin").write_bytes(np.concatenate([bed[None], cur, sponge[None]]).astype("<f4").tobytes())
        bodies = []
        for i, mv in enumerate(movers):
            mo = mv.get("motion") or {}
            if not str(mo.get("type", "")).startswith("floating"):
                continue
            key = mv.get("key")
            sc = (mv.get("base") or {}).get("scale") or [1, 1, 1]
            blo, bhi = model_bounds.get(key, (np.zeros(3), np.ones(3)))
            ext = (bhi - blo) * np.array(sc)
            L = float(mo.get("lengthM") or max(ext[0], ext[2]))
            B = float(mo.get("beamM") or min(ext[0], ext[2]))
            pp = (_lookup(props, key) or {}).get("physical") or {}
            dr = _lookup(dyn, key) or {}
            mass = float((dr.get("rigid") or {}).get("mass_kg") or pp.get("mass_kg") or 0.0)
            if not (0.05 * 1000 * L * B <= mass <= 1.5 * 1000 * L * B):
                mass = 300.0 * L * B                          # a draft of 0.3 m when the estimate is out of range
            # heading = the mover's yaw less this: a boat underway carries its own yawOffsetDeg (and a
            # viewer takes its heading from the course); a moored one's long axis says which way it points
            off = float(mo.get("yawOffsetDeg") or 0.0) if mo.get("type") == "floating_underway" else (90.0 if ext[0] > ext[2] else 0.0)
            bodies.append({"mover": i, "key": key, "lengthM": round(L, 3), "beamM": round(B, 3), "massKg": round(mass, 1),
                           "headingOffsetDeg": off,
                           "heightM": round(float(max(ext[1], 1.0)), 3),
                           # the fitted heave damping where Dynamics Fit read this hull (never under 0.1: the
                           # grid's own radiation damping is weak at this cell size)
                           "dampingRatio": round(float(np.clip((dr.get("fit") or {}).get("heave_damping_ratio") or 0.35, 0.1, 0.8)), 3),
                           "rollHz": (dr.get("fit") or {}).get("roll_hz"), "rollDampingRatio": (dr.get("fit") or {}).get("roll_damping_ratio"),
                           "evidence": ((dr.get("fit") or {}).get("evidence") or "default"),
                           "underway": mo.get("type") == "floating_underway"})
        water_json = prm.to_json()
        water_json.update({"file": "physics_water.bin", "layout": ["bed", "currentX", "currentZ", "sponge"], "bodies": bodies,
                           "wetCells": int(wet.sum()), "shore": kind == "sea",
                           "swell_wind_ms": wp.speed_ms if kind == "sea" else None})
        log(f"physics: water {m}x{m} at {wdx:.2f} m ({kind}), {int(wet.sum())} wet cell(s), depth to {cap:.0f} m, "
            f"{prm.substeps()} substep(s) of {prm.dt / prm.substeps() * 1000:.1f} ms, {len(bodies)} floating bod(ies)")

    # ── sway: one response slice per kind (or per fitted model) ──
    try:
        early_blocks = (json.loads(Path(blocks).read_text()).get("objects") or {}) if blocks else _load_blocks(run)
    except Exception:  # noqa: BLE001
        early_blocks = {}
    veg = motion.get("vegetation") or {}
    skeletons, slices, kinds, models = {}, [], {}, {}

    profiles = {}

    def plant_levels(name, r):
        # The crown and flutter levels beside the trunk mode (plant.py): the crown's shape
        # from the model's own mesh, its class from Dynamics Fit or the scene graph, and
        # what a clip of it showed of its boughs and leaves.
        key = name if name in model_glb else next((k for k, e in statics.items() if e.get("sway") == name and k in model_glb), None)
        if key is not None and key not in profiles:
            try:
                lo, hi = model_bounds[key]
                profiles[key] = plant.crown_profile(model_glb[key].surface_points(max(float(hi[1] - lo[1]) / 40.0, 1e-3), cap=60000))
            except Exception as exc:  # noqa: BLE001
                log(f"physics: crown profile of {key}: {type(exc).__name__}: {exc}")
                profiles[key] = {}
        dr = _lookup(dyn, name) or (_lookup(dyn, key) if key else None) or {}
        cls = dr.get("cls") or (_lookup(props, name) or {}).get("class") or next((c for c in ("tree", "bush", "flower", "grass", "plant") if c in name.lower()), "")
        clip = {}
        kept = [c.get("measure") or {} for c in (dr.get("clips") or []) if not (c.get("measure") or {}).get("reject")]
        kept = [m for m in kept if m.get("bands")]
        if kept:
            steady = kept[0]
            clip = plant.levels_from_clip(steady.get("bands"), (((dr.get("fit") or {}).get("video") or {}).get("shape") or {}).get("flutter_ratio")
                                          or (steady.get("shape") or {}).get("flutter_ratio"),
                                          (profiles.get(key) or {}).get("crownBase", 0.35))
        # what a probe read of this model's block (physics/probes): its trunk's frequency against a
        # clock in the clip, its ring-down, its crown against its trunk; each replaces the slice's own
        blk = _lookup(early_blocks, name) or (_lookup(early_blocks, key) if key else None) or {}
        sk = blk.get("skeleton") or {}
        probed = {}
        f_new = sk.get("freq_hz") if str((sk.get("freq_hz") or {}).get("src", "")).startswith("probe") else None
        if f_new and float(f_new["v"]) > 0 and r.get("freqHz"):
            r["ampRad"] = float(r["ampRad"]) * (float(r["freqHz"]) / float(f_new["v"])) ** 2      # the same drag on a stiffer stem
            r["freqHz"] = float(f_new["v"]); probed["freqHz"] = f_new["src"]
        z_new = sk.get("damping_ratio") if str((sk.get("damping_ratio") or {}).get("src", "")).startswith("probe") else None
        if z_new:
            r["dampingRatio"] = float(np.clip(float(z_new["v"]), 0.02, 1.5)); probed["dampingRatio"] = z_new["src"]
        wc = slice_curve(sk.get("wind_curve"), float(r.get("windMs") or 0.0), float(r.get("dampingRatio") or 0.0))
        if wc:
            r["windCurve"] = wc; probed["windCurve"] = sk["wind_curve"]["src"]
        cr = sk.get("crown_over_trunk") if str((sk.get("crown_over_trunk") or {}).get("src", "")).startswith("probe") else None
        r.update(plant.levels(r["heightM"], cls, r["freqHz"], profiles.get(key), clip, crown_ratio=float(cr["v"]) if cr else None))
        if cr:
            probed["crownFreqHz"] = cr["src"]
        if probed:
            r["probed"] = probed
        r["class"] = cls

    def add_slice(name, spec):
        if len(slices) >= MAX_SLICES:
            # the nearest in frequency stands in
            r = modal_reduce(spec)
            return int(np.argmin([abs(s["freqHz"] - r["freqHz"]) for s in slices]))
        r = modal_reduce(spec)
        r["key"] = name
        plant_levels(name, r)
        slices.append(r)
        skeletons[name] = dict(spec, windCurve=r["windCurve"]) if r.get("windCurve") else spec   # SkeletonSim follows the same curve
        return len(slices) - 1

    for kind, v in veg.items():
        spec = _lookup(fitted, kind)
        if spec is None:
            spec = prior_skeleton(kind, max(float(v.get("heightM", 1.0)), 0.05), max(float(v.get("frequencyHz", 0.5)), 0.05),
                                  0.6 * float(v.get("amplitudeRad", 0.05)), wind_ms=max(wp.speed_ms, PRIOR_REF_WIND))
        kinds[kind] = add_slice(kind, spec)
    for key, e in statics.items():
        if not e.get("sway"):
            continue
        own = fitted.get(key)
        models[key] = add_slice(key, own) if own is not None else kinds.get(e["sway"], 0)
    n_fit = sum(1 for s in skeletons.values() if "video" in str((s.get("fit") or {}).get("source") or ""))
    n_dyn = sum(1 for s in skeletons.values() if isinstance((s.get("fit") or {}).get("evidence"), dict))
    n_crown = sum(1 for s in slices if s.get("crownAmpRad", 0) > 0)
    n_clip = sum(1 for s in slices if s.get("clip"))
    log(f"physics: {n_crown} of {len(slices)} slice(s) carry a crown level ({n_clip} scaled by a clip)")
    log(f"physics: {len(slices)} sway slice(s) for {len(models)} swaying model(s); {n_dyn} from Dynamics Fit "
        f"({n_fit} with a clip's shape or decay), the rest kind priors")

    # ── rigid bodies ──
    rigid = {}
    mover_keys = {mv.get("key"): (mv.get("motion") or {}).get("type", "") for mv in movers}
    for key in list(statics) + [k for k in mover_keys if k not in statics]:
        e = _lookup(props, key) or {}
        ph = e.get("physical") or {}
        body = ph.get("body") or "static"
        if str(mover_keys.get(key, "")).startswith("floating"):
            body = "floating"
        elif (statics.get(key) or {}).get("sway"):
            body = "rooted"
        lo, hi = model_bounds.get(key, (np.zeros(3), np.zeros(3)))
        rigid[key] = {"body": body, "class": e.get("class"), "material": ph.get("material"),
                      "massKg": ph.get("mass_kg"), "friction": [ph.get("friction_static", 0.6), ph.get("friction_dynamic", 0.45)],
                      "restitution": ph.get("restitution", 0.1), "collider": str(ph.get("collider") or "box").split(" ")[0],
                      "boundsMin": [round(float(v), 4) for v in lo], "boundsMax": [round(float(v), 4) for v in hi],
                      "evidence": "default" if ph else "none"}
        # Dynamics Fit's reading of this model, where it has one: the agent's body type
        # (a boat floats, a loose rock is dynamic) and its mass, friction and bounce
        dr = _lookup(dyn, key)
        if dr:
            bt, rg = dr.get("body_type") or {}, dr.get("rigid") or {}
            if bt.get("value") and not str(mover_keys.get(key, "")).startswith("floating"):
                rigid[key]["body"] = bt["value"]
            if rg.get("mass_kg"):
                rigid[key]["massKg"] = rg["mass_kg"]
            if rg.get("friction_static") is not None:
                rigid[key]["friction"] = [rg["friction_static"], rg.get("friction_dynamic", rigid[key]["friction"][1])]
            if rg.get("restitution") is not None:
                rigid[key]["restitution"] = rg["restitution"]
            if rg.get("collider"):
                rigid[key]["collider"] = str(rg["collider"]).split(" ")[0]
            rigid[key]["evidence"] = rg.get("evidence") or bt.get("evidence") or "agent-prior"
            if bt.get("corrected"):
                rigid[key]["bodyWas"] = bt.get("prior")
    # ── objects: the physics block of every model (physics/blocks.py), values with their sources ──
    objects = {}
    try:
        from physics import blocks as _blocks
        saved = (json.loads(Path(blocks).read_text()).get("objects") or {}) if blocks else _load_blocks(run)
        for key in rigid:
            b = _lookup(saved, key)
            if b is None:
                e = _lookup(props, key)
                b = _blocks.from_prior(key, e) if e else None
            if b is None:
                continue
            b = _blocks.to_gl(_blocks.compact(dict(b, key=key)))
            if rigid[key]["body"] == "floating" and b["kind"] != "floating" and "mass_kg" in b:
                b["kind"] = "floating"; _blocks.fill_derived(b); b.pop("skeleton", None) if (b.get("skeleton") or {}).get("archetype") != "moored" else None
            objects[key] = b
        n_kind = {}
        for b in objects.values():
            n_kind[b["kind"]] = n_kind.get(b["kind"], 0) + 1
        log(f"physics: {len(objects)} object block(s) {n_kind}; {sum(1 for b in objects.values() if b.get('probes'))} carry a probe's reading"
            + ("" if saved else " (priors only: no physics_objects.json in the run)"))
    except Exception as exc:  # noqa: BLE001 -- the older sections still stand
        log(f"physics: object blocks not written ({type(exc).__name__}: {exc})")
    out = {"version": 2, "frame": "GL", "wind": wind_json, "water": water_json,
           "sway": {"slices": slices, "kinds": kinds, "models": models, "gain": 1.0, "levels": ["trunk", "crown", "flutter"]},
           "skeletons": skeletons, "bodies": rigid, "objects": objects}
    # ── ground: what the ground round the viewer is made of and how it gives (physics/ground.py) ──
    try:
        from physics import ground as _ground
        saved_ground = (json.loads(Path(blocks).read_text()).get("ground") if blocks else _load_ground(run))
        gsec = _ground.bundle_section(bundle, run, (float(cam[0]), float(cam[2])), saved_ground, log=log)
        if gsec is not None:
            out["ground"] = gsec
    except Exception as exc:  # noqa: BLE001 -- a bundle without it plays on rigid ground
        log(f"physics: ground not written ({type(exc).__name__}: {exc})")
    (bundle / "physics.json").write_text(json.dumps(out, separators=(",", ":")))
    entry = {"file": "physics.json", "version": 2}
    manifest["physics"] = entry
    total = sum(f.stat().st_size for f in bundle.rglob("*") if f.is_file() and f.name != "manifest.json")
    manifest["bytes"] = int(total)
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return out


def _load_dynamics(run) -> dict:
    """Dynamics Fit's records by model key (every member of a fitted asset), or {}."""
    if run is None:
        return {}
    cands = [c for c in [Path(run) / "Dynamics Fit" / "dynamics.json"] + sorted(Path(run).glob("*/dynamics.json")) if c.exists()]
    if not cands:
        return {}
    try:
        doc = json.loads(max(cands, key=lambda c: c.stat().st_mtime).read_text())
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for key, rec in (doc.get("assets") or {}).items():
        if rec.get("error"):
            continue
        for k in set([key] + list(rec.get("members") or [])):
            out[k] = rec
    return out


def _load_blocks(run) -> dict:
    """The run's physics blocks by model key (physics/blocks.py `physics_objects.json`, wherever
    the run keeps it: "Physics Blocks/", "Physics Probes/" or its root), newest first; or {}."""
    if run is None:
        return {}
    run = Path(run)
    cands = [c for c in [run / "physics_objects.json"] + sorted(run.glob("*/physics_objects.json")) if c.is_file()]
    if not cands:
        return {}
    try:
        return json.loads(max(cands, key=lambda c: c.stat().st_mtime).read_text()).get("objects") or {}
    except Exception:  # noqa: BLE001
        return {}


def _load_ground(run) -> dict | None:
    """The ground section of the run's newest physics_objects.json (physics/ground.py), or None."""
    if run is None:
        return None
    run = Path(run)
    cands = [c for c in [run / "physics_objects.json"] + sorted(run.glob("*/physics_objects.json")) if c.is_file()]
    if not cands:
        return None
    try:
        return json.loads(max(cands, key=lambda c: c.stat().st_mtime).read_text()).get("ground")
    except Exception:  # noqa: BLE001
        return None


def slice_curve(rec: Optional[dict], wind_ms: float, damping_ratio: float) -> Optional[dict]:
    """A block's skeleton.wind_curve (a wind ladder's reading, physics/probes/sweep.py) in the form the
    sway slices and SkeletonSim take: {"ms", "stiffness", "damping"}, both as factors that are 1 at the
    slice's own windMs (where its ampRad and freqHz were set), so the level stays the slice's and the
    curve gives only how it changes with the wind. None unless a clip set it."""
    if not rec or not str(rec.get("src", "")).startswith("probe") or not isinstance(rec.get("v"), dict):
        return None
    c = rec["v"]
    ms = [float(x) for x in c.get("ms") or []]
    k = [float(x) for x in c.get("stiffness_scale") or []]
    if len(ms) < 2 or len(k) != len(ms) or any(b <= a for a, b in zip(ms, ms[1:])):
        return None
    at = wind_ms if wind_ms > 0 else float(c.get("ref_ms") or 5.0)
    k0 = float(np.interp(at, ms, k))
    z = c.get("damping_ratio")
    if z and len(z) == len(ms):
        z0 = float(np.interp(at, ms, z))
        zs = [float(x) / max(z0, 1e-6) for x in z]
    else:
        zs = [1.0] * len(ms)
    return {"ms": [round(x, 3) for x in ms], "stiffness": [round(x / max(k0, 1e-6), 4) for x in k], "damping": [round(x, 4) for x in zs],
            "atMs": round(at, 3), "exponent": c.get("exponent")}


def _load_skeletons(run) -> dict:
    """Fitted skeletons by asset, from wherever the fitting stage left them in the run."""
    if run is None:
        return {}
    run = Path(run)
    cands = [run / "skeletons.json", run / "physics" / "skeletons.json"] + sorted(run.glob("*/skeletons.json")) + sorted(run.glob("*/skeletons/*.json"))
    out = {}
    for c in cands:
        if not c.exists():
            continue
        try:
            d = json.loads(c.read_text())
        except Exception:  # noqa: BLE001
            continue
        items = d.get("skeletons", d) if isinstance(d, dict) else d
        if isinstance(items, dict) and "nodes" in items:
            items = [items]
        for s in (items.values() if isinstance(items, dict) else items):
            if isinstance(s, dict) and "nodes" in s and s.get("asset"):
                out[str(s["asset"])] = s
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("bundle")
    ap.add_argument("--run", default=None, help="the run directory (physical properties, fitted skeletons)")
    ap.add_argument("--wind-n", type=int, default=128)
    ap.add_argument("--wind-size", type=float, default=200.0)
    ap.add_argument("--water-n", type=int, default=256)
    ap.add_argument("--blocks", default=None, help="a physics_objects.json to take the object blocks from (default: the run's own, else priors)")
    a = ap.parse_args()
    build(Path(a.bundle), Path(a.run) if a.run else None, a.wind_n, a.wind_size, a.water_n, blocks=Path(a.blocks) if a.blocks else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
