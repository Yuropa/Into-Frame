"""Every built object as a node, and the physical relations between them.

`export.py` describes what the pipeline detected and planned; `view.py` adds an Asset
node per model file. This module closes the gap between the two: everything the scene
actually places (structures, urban pieces, formations, cards, boats, rocks, vehicles)
becomes a node with its position, its size and a link to its physical properties, the
water becomes a body with an extent and a depth, the wind becomes a node, and relations
are read off the built geometry with the numbers behind them:

    rests_on     the bottom of its bounds meets the top of the terrain or of another piece
    floats_in    a floating body inside the water's footprint (draught recorded)
    in           a fixed body standing in the water (depth at its foot recorded)
    rooted_in    plants, to the surface type under most of their instances
    attached_to  two fixed pieces in contact over a large share of the smaller one
    part_of      pieces one builder made under one name (bridge_railing, bridge_walk)
    adjacent     pieces or objects closer than a threshold that are not attached
    contains     a piece whose footprint and height span enclose another object

Nothing here is keyed on a scene. Supports are measured on the meshes the scene places
(a 1 m grid of each fixed piece's top), not on the height map, so an object standing on
a quay is found on the quay. What the pipeline never recorded stays null with evidence
`unknown`: stiffness, damping and natural frequency are for the physics rounds to fill.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np

from pipeline.scene_graph import physical
from pipeline.scene_graph.graph import Node, SceneGraph

PLANT_CLASSES = {"tree", "bush", "shrub", "flower", "plant", "grass_tuft", "grass", "reed", "fern", "iris", "vine"}
FLOATING_CLASSES = {"boat", "ship", "buoy", "raft", "canoe", "kayak", "barge", "ferry"}
GROUP_MIN = 8                 # this many placements of one non-plant model become one group node
MAX_OBJECT_NODES = 160        # per-instance nodes; beyond it the smallest are left to their group
GRID_CELL_M = 1.0             # support grids
VOXEL_M = 0.5                 # contact between fixed pieces
ATTACH_SHARE = 0.30           # share of the smaller piece's voxels touching the larger
ADJACENT_SHARE = 0.02
ADJACENT_GAP_M = 0.5
CONTAIN_SHARE = 0.90
SOURCE = "built geometry"


def _r(v: Any, nd: int = 3) -> Any:
    if isinstance(v, (float, np.floating)):
        return None if not math.isfinite(float(v)) else round(float(v), nd)
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_r(x, nd) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    return v


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")[:40] or "x"


def _mesh_points(path: Optional[Path], per_m2: float = 8.0, n_max: int = 60000, vertices_only: bool = False) -> Optional[np.ndarray]:
    """Points on a GLB's surface, in the scene's frame (the file is X-negated when marked)."""
    if path is None or not Path(path).is_file() or Path(path).stat().st_size > physical.MAX_BYTES:
        return None
    try:
        import trimesh
        tree = physical.glb_json(path)
        flip = ((tree.get("asset") or {}).get("extras") or {}).get(physical.HANDEDNESS_MARKER) == "gltf"
        scene = trimesh.load(path, force="scene", process=False)
        parts = [g for g in scene.dump(concatenate=False) if isinstance(g, trimesh.Trimesh) and len(g.faces)]
        if not parts:
            return None
        whole = trimesh.util.concatenate([trimesh.Trimesh(vertices=p.vertices, faces=p.faces, process=False) for p in parts])
        pts = np.asarray(whole.vertices, dtype=np.float64)
        if not vertices_only:
            n = int(np.clip(float(whole.area) * per_m2, 2000, n_max))
            try:
                sampled, _ = trimesh.sample.sample_surface(whole, n, seed=7)
            except TypeError:
                sampled, _ = trimesh.sample.sample_surface(whole, n)
            pts = np.vstack([np.asarray(sampled, dtype=np.float64), pts[:: max(1, len(pts) // 20000)]])
        pts = pts.copy()
        if flip:
            pts[:, 0] *= -1.0
        return pts
    except Exception:
        return None


def _place(pts: np.ndarray, o: dict) -> np.ndarray:
    """Local points to the scene: scale, yaw (the page's convention), translate."""
    pos, rot, sc = o.get("position") or {}, o.get("rotation") or {}, o.get("scale") or {}
    s = np.array([float(sc.get("x") or 1.0), float(sc.get("y") or 1.0), float(sc.get("z") or 1.0)])
    p = pts * s
    yaw = math.radians(float(rot.get("y") or 0.0))
    c, sn = math.cos(yaw), math.sin(yaw)
    x = p[:, 0] * c + p[:, 2] * sn
    z = -p[:, 0] * sn + p[:, 2] * c
    return np.stack([x + float(pos.get("x") or 0.0), p[:, 1] + float(pos.get("y") or 0.0), z + float(pos.get("z") or 0.0)], axis=1)


def _box_corners(bounds: list) -> np.ndarray:
    lo, hi = np.asarray(bounds[0], dtype=np.float64), np.asarray(bounds[1], dtype=np.float64)
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


class _Grid:
    """A square grid over the scene, row = z, column = x (as the region map)."""

    def __init__(self, size_m: float, cell: float = GRID_CELL_M):
        self.size = float(size_m)
        self.cell = float(cell)
        self.n = max(8, int(round(self.size / self.cell)))

    def index(self, x, z):
        c = np.floor((np.asarray(x) + self.size / 2.0) / self.cell).astype(np.int64)
        r = np.floor((np.asarray(z) + self.size / 2.0) / self.cell).astype(np.int64)
        ok = (r >= 0) & (r < self.n) & (c >= 0) & (c < self.n)
        return r, c, ok

    def tops(self, pts: np.ndarray):
        """(top, bottom) height per cell from points; NaN where the mesh has none."""
        top = np.full((self.n, self.n), -np.inf)
        bot = np.full((self.n, self.n), np.inf)
        r, c, ok = self.index(pts[:, 0], pts[:, 2])
        r, c, y = r[ok], c[ok], pts[ok, 1]
        np.maximum.at(top, (r, c), y)
        np.minimum.at(bot, (r, c), y)
        top[~np.isfinite(top)] = np.nan
        bot[~np.isfinite(bot)] = np.nan
        return top, bot


class _Piece:
    """A fixed mesh in the scene: its support grid and its voxels."""

    def __init__(self, node_id: str, key: str, pts: np.ndarray, grid: _Grid, voxels: bool = True):
        self.node, self.key = node_id, key
        self.lo, self.hi = pts.min(axis=0), pts.max(axis=0)
        self.top, self.bot = grid.tops(pts)
        self.cells = int(np.isfinite(self.top).sum())
        self.vox = self.vox_wide = None
        if voxels:
            q = np.floor(pts / VOXEL_M).astype(np.int64) + 4096
            packed = np.unique((q[:, 0] << 42) | (q[:, 1] << 21) | q[:, 2])
            self.vox = packed
            offs = [(dx << 42) + (dy << 21) + dz for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
            self.vox_wide = np.unique(np.concatenate([packed + o for o in offs]))


def _gap(a_lo, a_hi, b_lo, b_hi) -> float:
    """Distance between two axis-aligned boxes (0 when they overlap)."""
    d = np.maximum(0.0, np.maximum(np.asarray(a_lo) - np.asarray(b_hi), np.asarray(b_lo) - np.asarray(a_hi)))
    return float(np.linalg.norm(d))


def _set_physical(n: Node, phys: dict, key: str, asset_id: str, g: SceneGraph) -> None:
    """The physical estimate on the node itself, and where the full record lives."""
    n.set("physical_key", key, "measured", "", 1.0, "Scene Generation")
    for k, unit in (("material", ""), ("body", ""), ("collider", ""), ("mass_kg", "kg"), ("mass_range_kg", "kg"),
                    ("density_kg_m3", "kg/m3"), ("volume_m3", "m3"), ("friction_static", ""), ("friction_dynamic", ""),
                    ("restitution", "")):
        if phys.get(k) is not None:
            n.set(k, phys[k], "measured" if (k == "collider" and phys.get("collider_in_scene")) else "default", unit,
                  1.0 if (k == "collider" and phys.get("collider_in_scene")) else 0.5, "physical priors")
    if asset_id and asset_id in g.nodes and asset_id != n.id and not any(
            r.subject == n.id and r.predicate == "made_of" and r.object == asset_id for r in g.relations):
        g.relate(n.id, "made_of", asset_id, "measured", "Scene Generation")


def _dynamics(n: Node, body: str, anchor: Any, motion: Optional[dict] = None, sway: Optional[dict] = None) -> None:
    """What moves it and where it is held. Stiffness, damping and natural frequency are
    not known to the pipeline: null, evidence `unknown`, for the physics rounds."""
    response = {"rooted": "sways in the wind", "floating": "floats: heaves, rolls and drifts with the water",
                "dynamic": "falls and can be pushed", "kinematic": "moves along its own path"}.get(body)
    if response is None:
        return
    n.set("dynamics.body", body, "default", "", 0.5, "physical priors")
    n.set("dynamics.response", response, "default", "", 0.5, "physical priors")
    if anchor is not None:
        n.set("dynamics.anchor", anchor, "measured", "m" if isinstance(anchor, list) else "", 1.0, SOURCE)
    if isinstance(motion, dict) and motion:
        keep = {k: v for k, v in motion.items() if k != "path"}
        if isinstance(motion.get("path"), list):
            keep["path_points"] = len(motion["path"])
        n.set("dynamics.motion", _r(keep), "plan-inferred", "", 0.6, "Scene Motion")
    if isinstance(sway, dict) and sway:
        prior = sway.get("prior") if isinstance(sway.get("prior"), dict) else {}
        from_video = "video" in str(prior.get("from", ""))
        ev, conf = ("generated", float(prior.get("confidence") or 0.5)) if from_video else ("plan-inferred", 0.5)
        if prior.get("from"):
            n.set("dynamics.sway_from", str(prior["from"]), ev, "", conf, "Scene Motion")
        for k_in, k_out, unit in (("stiffness", "dynamics.stiffness_class", ""), ("amplitudeDeg", "dynamics.sway_amplitude_deg", "deg"),
                                  ("frequencyHz", "dynamics.sway_frequency_hz", "Hz"), ("heightM", "dynamics.sway_height_m", "m")):
            if sway.get(k_in) is not None:
                n.set(k_out, _r(sway[k_in]), ev, unit, conf, "Scene Motion")
    for k, unit in (("dynamics.stiffness", "N/m"), ("dynamics.damping", ""), ("dynamics.natural_frequency_hz", "Hz")):
        n.set(k, None, "unknown", unit, 0.0, "")


STOP_WORDS = {"the", "a", "of", "and", "left", "right", "foreground", "background", "small", "large", "tall", "old",
              "stone", "place", "de", "la", "le", "on", "in", "at", "row", "edge", "above", "below"}


def _tokens(*texts: Any) -> set[str]:
    out: set[str] = set()
    for t in texts:
        for w in re.findall(r"[a-z]+", str(t or "").lower()):
            if len(w) > 2 and w not in STOP_WORDS:
                out.add(w[:-1] if w.endswith("s") and len(w) > 4 else w)
    # a street lamp and a streetlight, a skyscraper and a tower
    if out & {"lamp", "streetlight", "lamppost"}:
        out |= {"lamp", "streetlight"}
    if out & {"stack", "boulder", "crag", "rock"}:
        out |= {"rock"}
    return out


def _merge_landmarks(g: SceneGraph, bearing_tol_deg: float = 7.0) -> int:
    """A plan landmark with no mesh of its own and a built object in the same direction
    under the same word are one thing: the object keeps its id and takes the plan's
    reading as plan_* attributes, so the two can be compared instead of counted twice."""
    merged = 0
    taken: set[str] = set()
    for lm in [n for n in g.nodes.values() if n.id.startswith("landmark_") and not (n.geometry or {}).get("mesh")]:
        bearing = lm.get("bearing_deg")
        if not isinstance(bearing, (int, float)):
            continue
        words = _tokens(lm.name, lm.kind, lm.get("category"))
        best = None
        for n in g.nodes.values():
            if n.type != "Thing" or n.id in taken or n.get("grouped") or n.get("composite"):
                continue
            p = n.get("placed_position") or n.get("position")
            if not (isinstance(p, list) and len(p) == 3 and all(isinstance(v, (int, float)) for v in p)):
                continue
            if not (words & _tokens(n.name, n.kind)):
                continue
            plan_d = lm.get("distance_m")
            if isinstance(plan_d, (int, float)) and 0 < plan_d < 1000 and not (plan_d / 4.0 <= math.hypot(p[0], p[2]) <= plan_d * 4.0):
                continue      # a boulder at the viewer's feet is not the crag 120 m off
            # ... nor is a thing a fraction of its size from the camera: the statue on the
            # rotunda's frieze shared the word "rotunda", took the plan's rotunda for itself,
            # and the graph then held the photograph's subject as built when nothing stood there.
            plan_h, size = lm.get("height_m"), n.get("size_m")
            built_d = math.hypot(p[0], p[2])
            if (isinstance(plan_h, (int, float)) and plan_h > 0 and isinstance(plan_d, (int, float)) and plan_d > 0
                    and isinstance(size, list) and len(size) == 3 and isinstance(size[1], (int, float)) and size[1] > 0 and built_d > 0
                    and (size[1] / built_d) < 0.25 * (float(plan_h) / float(plan_d))):
                continue
            d = abs((math.degrees(math.atan2(p[0], p[2])) - float(bearing) + 180.0) % 360.0 - 180.0)
            if d <= bearing_tol_deg and (best is None or d < best[0]):
                best = (d, n, p)
        if best is None:
            continue
        _, n, p = best
        taken.add(n.id)
        n.set("plan_landmark", lm.name, "plan-visible", "", 1.0, "Scene Plan")
        for k, a in lm.attrs.items():
            key = k if k.startswith("override_") else f"plan_{k}"
            if key not in n.attrs:
                n.attrs[key] = a
        built_d = math.hypot(p[0], p[2])
        plan_d, plan_h = lm.get("distance_m"), lm.get("height_m")
        size = n.get("size_m")
        bits = []
        if isinstance(plan_d, (int, float)) and plan_d > 0 and abs(built_d - plan_d) / plan_d > 0.3:
            bits.append(f"the plan puts it {plan_d:g} m away, it is built {built_d:.0f} m away")
        if isinstance(plan_h, (int, float)) and plan_h > 0 and isinstance(size, list) and size[1] and abs(size[1] - plan_h) / plan_h > 0.3:
            bits.append(f"the plan makes it {plan_h:g} m tall, it is built {size[1]:.1f} m tall")
        if bits:
            n.notes.append("[built geometry] " + "; ".join(bits))
        n.notes.extend(lm.notes)
        if lm.type == "Mass" and n.type == "Thing" and not n.get("dynamics.body"):
            pass
        for r in g.relations:
            if r.subject == lm.id:
                r.subject = n.id
            if r.object == lm.id:
                r.object = n.id
        seen, keep = set(), []
        for r in g.relations:
            k = (r.subject, r.predicate, r.object)
            if r.subject != r.object and k not in seen:
                seen.add(k)
                keep.append(r)
        g.relations[:] = keep
        del g.nodes[lm.id]
        merged += 1
    return merged


def add_built(g: SceneGraph, run: Any, ex: Any, scene: dict, objects: list[dict], models: list[dict],
              meta_by_i: dict[int, dict]) -> dict:
    """Add the built objects, the water bodies, the wind and the geometric relations to `g`.
    `models` is view.py's list (key, cls, kind, base, geom, phys, node). Returns counts."""
    stats = {"object_nodes": 0, "group_nodes": 0, "piece_nodes": 0, "relations": {}}
    model_by_key = {m["key"]: m for m in models}
    params = run.obj("height_map_params", warn=False) or {}
    size_m = float(params.get("grid_size_meters") or 0) or (
        ex.cell_m * ex.region_map.shape[0] if ex.cell_m and ex.region_map is not None else 400.0)
    grid = _Grid(size_m)
    motion = scene.get("motion") if isinstance(scene.get("motion"), dict) else {}

    def rel(s: str, p: str, o: str, evidence: str = "measured", **data) -> None:
        if s == o or s not in g.nodes or o not in g.nodes:
            return
        if any(r.subject == s and r.predicate == p and r.object == o for r in g.relations):
            return
        r = g.relate(s, p, o, evidence, SOURCE)
        r.data = {k: _r(v) for k, v in data.items() if v is not None}
        stats["relations"][p] = stats["relations"].get(p, 0) + 1

    # ── the wind ──────────────────────────────────────────────────────────────
    if "wind" not in g.nodes:
        w = g.add(Node("wind", "Medium", "wind", "wind"))
        mw = motion.get("wind") if isinstance(motion.get("wind"), dict) else None
        if mw and mw.get("speedMs") is not None:
            w.set("direction_deg", _r(mw.get("directionDeg")), "plan-inferred", "deg", 0.5, "Scene Motion")
            w.set("speed_ms", _r(mw.get("speedMs")), "plan-inferred", "m/s", 0.5, "Scene Motion")
            if mw.get("gustiness") is not None:
                w.set("gustiness", _r(mw.get("gustiness")), "plan-inferred", "", 0.5, "Scene Motion")
        else:
            w.set("direction_deg", 90.0, "default", "deg", 0.2, "")
            w.set("speed_ms", 2.0, "default", "m/s", 0.2, "")
            w.set("gustiness", 0.2, "default", "", 0.2, "")
        w.set("direction_means", "yaw the air moves toward, degrees from +z toward +x", "default", "", 1.0, "Scene Motion")
        for k, unit in (("field", ""), ("height_profile", ""), ("turbulence", "")):
            w.set(k, None, "unknown", unit, 0.0, "")
        sky = motion.get("sky") if isinstance(motion.get("sky"), dict) else None
        if sky:
            w.set("cloud_drift_deg_s", _r(sky.get("angularSpeedDegS")), "plan-inferred", "deg/s", 0.5, "Scene Motion")
        w.affordances = ["animated"]
        if "atmosphere" in g.nodes:
            rel("wind", "in", "atmosphere", "default")

    # ── instances and their boxes ─────────────────────────────────────────────
    insts: list[dict] = []
    for o in objects:
        key = str(o.get("mesh") or (f"image:{o.get('texture')}" if o.get("texture") else "unnamed"))
        m = model_by_key.get(key)
        if m is None or not o.get("position"):
            continue
        b = (m.get("geom") or {}).get("bounds")
        lo = hi = None
        if b:
            c = _place(_box_corners(b), o)
            lo, hi = c.min(axis=0), c.max(axis=0)
        pos = o["position"]
        insts.append({"o": o, "key": key, "m": m, "lo": lo, "hi": hi,
                      "p": np.array([float(pos.get("x") or 0), float(pos.get("y") or 0), float(pos.get("z") or 0)]),
                      "node": ""})

    # ── fixed pieces: terrain, water, formations, structures, urban meshes ───
    pieces: dict[str, _Piece] = {}
    terrain: Optional[_Piece] = None
    water_pts: list[np.ndarray] = []
    cache: dict[str, Optional[np.ndarray]] = {}

    def points(key: str, vertices_only: bool = False) -> Optional[np.ndarray]:
        if key not in cache:
            cache[key] = _mesh_points(run.latest_file(f"{key}.glb"), vertices_only=vertices_only)
        return cache[key]

    by_key: dict[str, list[dict]] = {}
    for it in insts:
        by_key.setdefault(it["key"], []).append(it)

    composites: dict[str, list[str]] = {}
    for key, group in by_key.items():
        m = group[0]["m"]
        cls, kind = m["cls"], m["kind"]
        if kind == "terrain":
            pts = points(key, vertices_only=True)
            if pts is not None:
                terrain = _Piece("ground", key, _place(pts, group[0]["o"]), grid, voxels=False)
                for it in group:
                    it["node"] = "ground"
            continue
        if kind == "water":
            pts = points(key, vertices_only=True)
            if pts is not None:
                water_pts.append(_place(pts, group[0]["o"]))
            for it in group:
                it["node"] = "water" if "water" in g.nodes else ""
            continue
        if kind == "backdrop":
            for it in group:
                it["node"] = {"far_field_backdrop": "far_field", "treeline_backdrop": "treeline"}.get(key, "")
            continue
        fixed_single = len(group) == 1 and (kind in ("formation", "structure") or (
            kind in ("urban", "other") and not key.startswith("image:") and
            ((m.get("phys") or {}).get("body") == "static" or cls == "other") and cls not in ("streetlight", "bollard", "bench")))
        if not fixed_single:
            continue
        it = group[0]
        pts = points(key)
        if pts is None:
            continue
        world = _place(pts, it["o"])
        owner = m.get("owner") or ""
        if owner and owner in g.nodes and g.nodes[owner].type in ("Mass", "Thing", "Linear", "Surface") and owner not in (
                "ground", "water") and not owner.startswith("pop_"):
            n = g.nodes[owner]
        else:
            nid = f"{'formation' if kind == 'formation' else 'built'}_{_slug(key.replace('terrain_formation_', '').replace('structure_', ''))}"
            if nid in g.nodes:
                nid = f"{nid}_{len(g.nodes)}"
            n = g.add(Node(nid, "Mass" if kind in ("formation", "structure") else "Thing",
                           cls if cls not in ("other", "structure", "formation") else kind,
                           key.replace("_", " ")))
            if kind == "formation" and "ground" in g.nodes:
                rel(nid, "part_of", "ground", "measured", note="a formation mesh raised out of the terrain")
        piece = _Piece(n.id, key, world, grid)
        pieces[n.id] = piece
        it["node"] = n.id
        it["lo"], it["hi"] = piece.lo, piece.hi
        n.geometry = {**(n.geometry or {}), "mesh": key}
        centre = (piece.lo + piece.hi) / 2.0
        n.set("position", _r([centre[0], piece.lo[1], centre[2]]), "measured", "m", 1.0, SOURCE)
        n.set("bounds_min", _r(piece.lo), "measured", "m", 1.0, SOURCE)
        n.set("bounds_max", _r(piece.hi), "measured", "m", 1.0, SOURCE)
        n.set("size_m", _r(piece.hi - piece.lo), "measured", "m", 1.0, SOURCE)
        n.set("footprint_m2", _r(piece.cells * grid.cell ** 2, 1), "measured", "m2", 1.0, SOURCE)
        n.set("distance_m", _r(float(np.hypot(centre[0], centre[2])), 1), "measured", "m", 1.0, SOURCE)
        _set_physical(n, m.get("phys") or {}, key, m.get("node") or "", g)
        if "collides" not in n.affordances and (m.get("phys") or {}).get("collider", "none") != "none":
            n.affordances = list(n.affordances) + ["collides"]
        if cls == "pavement" and "walkable" not in n.affordances:
            n.affordances = list(n.affordances) + ["walkable"]
        stats["piece_nodes"] += 1
        # one builder, one name: urban_bridge_railing and urban_bridge_walk are parts of a bridge
        mm = re.match(r"((?:[a-z]+_)*?urban)_([a-z]+)_([a-z0-9_]+)$", key)
        if mm and not mm.group(3).replace("_", "").isdigit():
            composites.setdefault(f"{mm.group(1)}_{mm.group(2)}", []).append(n.id)
        elif mm:
            composites.setdefault(f"{mm.group(1)}_{mm.group(2)}", []).append(n.id)

    for name, parts in composites.items():
        if len(parts) < 2:
            continue
        nid = f"built_{_slug(name)}"
        if nid in g.nodes:
            continue
        kind = name.rsplit("_", 1)[-1]
        c = g.add(Node(nid, "Thing", kind, name.replace("_", " ")))
        lo = np.min([pieces[p].lo for p in parts], axis=0)
        hi = np.max([pieces[p].hi for p in parts], axis=0)
        c.set("composite", True, "measured", "", 1.0, SOURCE)
        c.set("parts", len(parts), "measured", "", 1.0, SOURCE)
        c.set("bounds_min", _r(lo), "measured", "m", 1.0, SOURCE)
        c.set("bounds_max", _r(hi), "measured", "m", 1.0, SOURCE)
        c.set("size_m", _r(hi - lo), "measured", "m", 1.0, SOURCE)
        c.set("position", _r([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2]), "measured", "m", 1.0, SOURCE)
        masses = [g.nodes[p].get("mass_kg") for p in parts]
        if all(isinstance(v, (int, float)) for v in masses):
            c.set("mass_kg", float(f"{sum(masses):.4g}"), "default", "kg", 0.5, "physical priors")
        c.set("body", "static", "default", "", 0.5, "physical priors")
        c.affordances = ["collides"]
        for p in parts:
            rel(p, "part_of", nid, "measured", note="built under one name by one stage")

    # ── water: extent, depth, bodies ──────────────────────────────────────────
    water_top = None
    if water_pts and "water" in g.nodes:
        wp = np.vstack(water_pts)
        water_top, _ = grid.tops(wp)
        if terrain is not None:
            # water is where its surface lies above the bed (the mesh may run under the banks)
            wet = np.isfinite(water_top) & (~np.isfinite(terrain.top) | (water_top > terrain.top - 0.02))
            for p in pieces.values():
                wet &= ~(np.isfinite(p.top) & (p.top > np.where(np.isfinite(water_top), water_top, np.inf) + 0.05))
        else:
            wet = np.isfinite(water_top)
        water_top = np.where(wet, water_top, np.nan)
        wn = g.nodes["water"]
        if wet.any():
            rr, cc = np.nonzero(wet)
            x0, x1 = cc.min() * grid.cell - size_m / 2, (cc.max() + 1) * grid.cell - size_m / 2
            z0, z1 = rr.min() * grid.cell - size_m / 2, (rr.max() + 1) * grid.cell - size_m / 2
            wn.set("extent_x_m", _r([x0, x1], 1), "measured", "m", 1.0, SOURCE)
            wn.set("extent_z_m", _r([z0, z1], 1), "measured", "m", 1.0, SOURCE)
            wn.set("surface_area_m2", _r(float(wet.sum()) * grid.cell ** 2, 1), "measured", "m2", 1.0, SOURCE)
            wn.set("surface_y", _r(float(np.nanmedian(water_top))), "measured", "m", 1.0, SOURCE)
            depth = None
            if terrain is not None:
                d = (water_top - terrain.top)[wet & np.isfinite(terrain.top)]
                d = d[d > 0]
                if d.size:
                    depth = d
                    wn.set("depth_median_m", _r(float(np.median(d)), 2), "measured", "m", 0.6, SOURCE)
                    wn.set("depth_max_m", _r(float(d.max()), 2), "measured", "m", 0.6, SOURCE)
                    wn.set("depth_means", "water surface minus the built bed; the bed under water was never observed", "default", "", 1.0, SOURCE)
            if depth is None:
                wn.set("depth_median_m", None, "unknown", "m", 0.0, "")
            try:
                from scipy import ndimage
                lab, count = ndimage.label(wet)
                sizes = ndimage.sum(wet, lab, range(1, count + 1)) if count else []
                big = [i + 1 for i, s in enumerate(sizes) if s * grid.cell ** 2 >= max(50.0, 0.02 * wet.sum() * grid.cell ** 2)]
                wn.set("bodies", len(big), "measured", "", 1.0, SOURCE)
                if len(big) > 1:
                    for k, li in enumerate(sorted(big, key=lambda i: -sizes[i - 1])[:6]):
                        rr, cc = np.nonzero(lab == li)
                        b = g.add(Node(f"water_body_{k}", "Surface", wn.kind or "water", f"water body {k}"))
                        b.set("surface_area_m2", _r(float(len(rr)) * grid.cell ** 2, 1), "measured", "m2", 1.0, SOURCE)
                        b.set("centre", _r([(cc.mean() + 0.5) * grid.cell - size_m / 2, (rr.mean() + 0.5) * grid.cell - size_m / 2], 1), "measured", "m", 1.0, SOURCE)
                        b.set("extent_x_m", _r([cc.min() * grid.cell - size_m / 2, (cc.max() + 1) * grid.cell - size_m / 2], 1), "measured", "m", 1.0, SOURCE)
                        b.set("extent_z_m", _r([rr.min() * grid.cell - size_m / 2, (rr.max() + 1) * grid.cell - size_m / 2], 1), "measured", "m", 1.0, SOURCE)
                        b.affordances = ["floats", "animated"]
                        rel(b.id, "part_of", "water", "measured")
            except Exception:
                pass
        mwat = motion.get("water") if isinstance(motion.get("water"), dict) else None
        if mwat:
            for k_in, k_out, unit in (("kind", "flow_kind", ""), ("speedMs", "flow_speed_ms", "m/s"), ("maxSpeedMs", "flow_max_speed_ms", "m/s"),
                                      ("waveSpeedMs", "wave_speed_ms", "m/s"), ("swellPeriodS", "swell_period_s", "s")):
                if mwat.get(k_in) is not None:
                    wn.set(k_out, _r(mwat[k_in]), "plan-inferred", unit, 0.5, "Scene Motion")
            if mwat.get("flowMap"):
                wn.geometry = {**(wn.geometry or {}), "flow_map": mwat["flowMap"], "flow_cell_m": mwat.get("cellM")}
        wn.set("dynamics.body", "fluid surface", "default", "", 0.5, "physical priors")
        for k, unit in (("dynamics.viscosity", ""), ("dynamics.wave_damping", ""), ("dynamics.wind_coupling", "")):
            wn.set(k, None, "unknown", unit, 0.0, "")
        if "wind" in g.nodes:
            pass

    def support_of(x: float, z: float, yb: float, height: float, skip: str = ""):
        """(node, gap, kind) of what lies under a foot at (x, z, yb). gap > 0: above it."""
        r, c, ok = grid.index(np.array([x]), np.array([z]))
        if not ok[0]:
            return None, None, "outside the grid"
        r, c = int(r[0]), int(c[0])
        tol = max(0.3, 0.1 * height)
        best = None
        cands = list(pieces.values()) + ([terrain] if terrain is not None else [])
        for p in cands:
            if p.node == skip:
                continue
            r0, r1, c0, c1 = max(0, r - 1), min(grid.n, r + 2), max(0, c - 1), min(grid.n, c + 2)
            win = p.top[r0:r1, c0:c1]
            if not np.isfinite(win).any():
                continue
            top = float(p.top[r, c]) if np.isfinite(p.top[r, c]) else float(np.nanmedian(win))
            gap = yb - top
            # sunk into it by up to 60% of its height still stands on it
            if -0.6 * max(height, 0.5) - tol <= gap <= tol:
                score = abs(gap) + (0.05 if p is terrain else 0.0)
                if best is None or score < best[3]:
                    best = (p.node, gap, "rests", score)
            elif gap > tol and (best is None or (best[2] == "above" and gap < best[1])):
                if best is None or best[2] == "above":
                    best = (p.node, gap, "above", gap)
        wy = float(water_top[r, c]) if water_top is not None and np.isfinite(water_top[r, c]) else None
        return best, wy, ""

    # ── objects: one node each, groups for the many ───────────────────────────
    veg = motion.get("vegetation") if isinstance(motion.get("vegetation"), dict) else {}
    region_labels = None
    try:
        from pipeline.scene_graph.export import REGION_TYPES
        if ex.region_map is not None and ex.cell_m:
            region_labels = (np.rint(ex.region_map).astype(np.int32), float(ex.cell_m), REGION_TYPES)
    except Exception:
        region_labels = None

    def surface_at(x: np.ndarray, z: np.ndarray) -> list[str]:
        if region_labels is None:
            return ["ground"] * len(x)
        ids, cell, names = region_labels
        n = ids.shape[0]
        c = np.clip(np.floor((x + n * cell / 2) / cell).astype(np.int64), 0, n - 1)
        r = np.clip(np.floor((z + n * cell / 2) / cell).astype(np.int64), 0, n - 1)
        return [names.get(int(v), "ground") for v in ids[r, c]]

    species = run.obj("species_meshes", warn=False)
    species = species if isinstance(species, dict) else {}
    serial: dict[str, int] = {}
    object_insts: list[dict] = []     # per-instance, for adjacency
    budget = MAX_OBJECT_NODES
    for key, group in sorted(by_key.items(), key=lambda kv: len(kv[1])):
        m = group[0]["m"]
        cls, kind = m["cls"], m["kind"]
        if group[0]["node"] or kind in ("terrain", "water", "backdrop"):
            continue
        geom = m.get("geom") or {}
        asset_id = m.get("node") or ""
        is_plant = cls in PLANT_CLASSES
        is_card = kind in ("card", "landmark") or key.startswith("image:")
        xs = np.array([it["p"][0] for it in group]); zs = np.array([it["p"][2] for it in group])
        bottoms = np.array([it["lo"][1] if it["lo"] is not None else it["p"][1] for it in group])
        heights = np.array([(it["hi"][1] - it["lo"][1]) if it["lo"] is not None else 0.0 for it in group])
        surf = surface_at(xs, zs)

        if is_plant:
            # the population's asset: where its instances stand and how they were placed
            n = g.nodes.get(asset_id)
            if n is None:
                continue
            placed = {"detected": 0, "painted": 0}
            for it in group:
                i = it["o"].get("sourceIndex")
                meta = meta_by_i.get(i) if isinstance(i, int) else None
                placed["detected" if (meta is not None and not meta.get("synthetic")) else "painted"] += 1
            prev = n.get("placement_sources") or {}
            n.set("placement_sources", {k: placed[k] + int(prev.get(k, 0)) for k in placed}, "measured", "", 1.0, "Scene Generation")
            hs = list(n.get("instance_height_m_all", [])) if False else None
            lohi = n.get("instance_height_m")
            vals = [float(h) for h in heights if h > 0]
            if vals:
                if isinstance(lohi, list) and len(lohi) == 3:
                    vals += [lohi[0], lohi[2]]
                n.set("instance_height_m", _r([min(vals), float(np.median(vals)), max(vals)]), "measured", "m", 1.0, SOURCE)
            counts: dict[str, int] = dict(n.get("stands_on") or {})
            for s in surf:
                counts[s] = counts.get(s, 0) + 1
            n.set("stands_on", counts, "measured", "", 1.0, "Region Map")
            if terrain is not None:
                r, c, ok = grid.index(xs, zs)
                tops = np.full(len(xs), np.nan)
                tops[ok] = terrain.top[r[ok], c[ok]]
                gaps = (bottoms - tops)[np.isfinite(tops)]
                if gaps.size:
                    n.set("ground_gap_m", _r([float(np.percentile(gaps, 10)), float(np.median(gaps)), float(np.percentile(gaps, 90))], 2),
                          "measured", "m", 1.0, SOURCE)
                    n.set("unsupported_instances", int((gaps > np.maximum(0.3, 0.1 * heights[np.isfinite(tops)])).sum()), "measured", "", 1.0, SOURCE)
            body = (m.get("phys") or {}).get("body") or "rooted"
            n.set("physical_key", m["base"], "measured", "", 1.0, "Scene Generation")
            if "parts" not in n.attrs:
                rec = species.get(m["base"]) if isinstance(species.get(m["base"]), dict) else {}
                pal = rec.get("palette") if isinstance(rec.get("palette"), dict) else {}
                meas = rec.get("measured") if isinstance(rec.get("measured"), dict) else {}
                if pal:
                    parts = {}
                    for part in ("stem", "foliage", "bloom"):
                        if pal.get(part):
                            parts[part] = {"colour_rgb": pal[part][0]}
                    if "bloom" in parts and isinstance(meas.get("head_fraction"), (int, float)):
                        parts["bloom"]["height_fraction"] = meas["head_fraction"]
                    n.set("parts", parts, "fitted", "", 0.7, "Species Assets")
                    n.set("parts_in_mesh", None, "unknown", "", 0.0, "")
                    n.notes.append("[built geometry] parts are known by colour and proportion only: the mesh is one piece, "
                                   "with no stem, leaf or bloom segments a skeleton could attach to")
            if "dynamics.body" not in n.attrs:
                _dynamics(n, "rooted" if body in ("rooted", "none") else body, "the foot of each instance (its placement position)",
                          sway=veg.get(m["base"]) or veg.get(key))
            continue

        # non-plants: a node per placement, or one group node for the many
        scales = [abs(float((it["o"].get("scale") or {}).get("y") or 1.0)) for it in group]
        grouped = len(group) >= GROUP_MIN or budget < len(group)
        if grouped:
            nid = f"group_{_slug(key)}"
            if nid in g.nodes:
                nid = f"{nid}_{len(g.nodes)}"
            n = g.add(Node(nid, "Thing", cls if cls != "other" else kind, key.replace("_", " ")))
            n.set("instances", len(group), "measured", "", 1.0, "Scene Generation")
            n.set("grouped", True, "measured", "", 1.0, SOURCE)
            n.set("positions", _r([[it["p"][0], it["p"][1], it["p"][2]] for it in group[:64]], 2), "measured", "m", 1.0, "Scene Generation")
            if heights.max() > 0:
                n.set("instance_height_m", _r([float(heights.min()), float(np.median(heights)), float(heights.max())]), "measured", "m", 1.0, SOURCE)
            n.geometry = {"mesh": key}
            _set_physical(n, m.get("phys") or {}, key, asset_id, g)
            targets = [(n, group)]
            stats["group_nodes"] += 1
        else:
            targets = []
            for k, it in enumerate(group):
                i = it["o"].get("sourceIndex")
                same_source = sum(1 for other in insts if other["o"].get("sourceIndex") == i) if isinstance(i, int) else 0
                if isinstance(i, int) and f"thing_{i}" in g.nodes and same_source == 1:
                    n = g.nodes[f"thing_{i}"]
                else:
                    stem = f"obj_{_slug(cls if cls != 'other' else key)}"
                    serial[stem] = serial.get(stem, -1) + 1
                    nid = f"{stem}_{serial[stem]}"
                    while nid in g.nodes:
                        serial[stem] += 1
                        nid = f"{stem}_{serial[stem]}"
                    meta = meta_by_i.get(i) if isinstance(i, int) else None
                    n = g.add(Node(nid, "Thing", cls if cls != "other" else kind,
                                   str((meta or {}).get("name") or (it["o"].get("name") if key.startswith("graph_card_") else None)
                                       or cls if cls != "other" else key)))
                    if key.startswith("graph_card_"):
                        n.set("status", "built", "measured", "", 1.0, "Graph Build")
                        n.set("built_from", "the scene graph's to-do: a cut-out of the photograph on a card", "measured", "", 1.0, "Graph Build")
                    if isinstance(i, int):
                        n.set("detection", i, "measured", "", 1.0, "Object Labeling")
                        n.geometry = {"metadata": f"metadata_{i}"}
                n.geometry = {**(n.geometry or {}), "mesh": key}
                if "position" not in n.attrs:
                    n.set("position", _r(it["p"]), "measured", "m", 1.0, "Scene Generation")
                    n.set("distance_m", _r(float(np.hypot(it["p"][0], it["p"][2])), 1), "measured", "m", 1.0, "Scene Generation")
                n.set("placed_position", _r(it["p"]), "measured", "m", 1.0, "Scene Generation")
                n.set("yaw_deg", _r(float((it["o"].get("rotation") or {}).get("y") or 0.0), 1), "measured", "deg", 1.0, "Scene Generation")
                if it["lo"] is not None:
                    n.set("bounds_min", _r(it["lo"]), "measured", "m", 1.0, SOURCE)
                    n.set("bounds_max", _r(it["hi"]), "measured", "m", 1.0, SOURCE)
                    n.set("size_m", _r(it["hi"] - it["lo"]), "measured", "m", 1.0, SOURCE)
                n.set("representation", "card" if is_card else "mesh", "measured", "", 1.0, "Scene Generation")
                sc = it["o"].get("scale") or {}
                s_u = abs(float(sc.get("x") or 1.0) * float(sc.get("y") or 1.0) * float(sc.get("z") or 1.0)) ** (1.0 / 3.0)
                phys = physical.estimate(cls, kind, geom, s_u) if geom and not is_card else dict(m.get("phys") or {})
                if (m.get("phys") or {}).get("collider_in_scene"):
                    phys["collider"], phys["collider_in_scene"] = m["phys"]["collider"], True
                    if phys.get("body") in ("dynamic",):
                        phys["body"] = m["phys"].get("body", phys["body"])
                _set_physical(n, phys, key, asset_id, g)
                targets.append((n, [it]))
                it["node"] = n.id
                stats["object_nodes"] += 1
                budget -= 1

        for n, members in targets:
            phys_body = n.get("body") or (m.get("phys") or {}).get("body") or ""
            motion_o = next((it["o"].get("motion") for it in members if isinstance(it["o"].get("motion"), dict)), None)
            floating = phys_body == "floating" or cls in FLOATING_CLASSES or str((motion_o or {}).get("type", "")).startswith("floating")
            tally: dict[tuple, list] = {}
            for it in members:
                it["node"] = n.id
                if it["lo"] is None:
                    continue
                cx, cz = (it["lo"][0] + it["hi"][0]) / 2, (it["lo"][2] + it["hi"][2]) / 2
                yb, hgt = float(it["lo"][1]), float(it["hi"][1] - it["lo"][1])
                best, wy, why = support_of(cx, cz, yb, hgt, skip=n.id)
                if wy is not None and (floating or best is None or best[2] != "rests" or best[0] == "ground"):
                    if floating:
                        tally.setdefault(("floats_in", "water"), []).append(wy - yb)
                    elif best is not None and best[2] == "rests":
                        tally.setdefault(("in", "water"), []).append(wy - yb)
                        tally.setdefault(("rests_on", best[0]), []).append(best[1])
                    else:
                        tally.setdefault(("in", "water"), []).append(wy - yb)
                elif best is not None and best[2] == "rests":
                    tally.setdefault(("rests_on", best[0]), []).append(best[1])
                elif best is not None:
                    tally.setdefault(("unsupported", best[0]), []).append(best[1])
                elif why:
                    n.set("support", why, "measured", "", 1.0, SOURCE)
                else:
                    tally.setdefault(("unsupported", ""), []).append(float("nan"))
                object_insts.append(it)
            for (p, o), vals in tally.items():
                a = np.asarray(vals, dtype=np.float64)
                if p == "unsupported":
                    n.set("unsupported_instances", len(vals), "measured", "", 1.0, SOURCE)
                    if o and np.isfinite(a).any():
                        n.set("support_gap_m", _r(float(np.nanmedian(a)), 2), "measured", "m", 1.0, SOURCE)
                        n.set("nearest_below", o, "measured", "", 1.0, SOURCE)
                    n.notes.append(f"[built geometry] {len(vals)} of {len(members)} placement(s) rest on nothing: "
                                   + (f"the nearest surface below ({o}) is {float(np.nanmedian(a)):.2f} m under the foot" if o and np.isfinite(a).any() else "no surface below"))
                elif p == "floats_in":
                    rel(n.id, "floats_in", o, "measured", instances=len(vals), of=len(members), draught_m=float(np.median(a)))
                elif p == "in":
                    rel(n.id, "in", o, "measured", instances=len(vals), of=len(members), depth_at_foot_m=float(np.median(a)))
                else:
                    target = o
                    if o == "ground":
                        labels = surface_at(np.array([it["p"][0] for it in members]), np.array([it["p"][2] for it in members]))
                        top = max(set(labels), key=labels.count)
                        if f"surface_{top}" in g.nodes:
                            n.set("stands_on_surface", top, "measured", "", 1.0, "Region Map")
                    rel(n.id, "rests_on", target, "measured", instances=len(vals), of=len(members),
                        gap_m=float(np.median(a)), gap_range_m=[float(a.min()), float(a.max())])
            anchor = None
            if len(members) == 1 and members[0]["lo"] is not None:
                it = members[0]
                anchor = _r([(it["lo"][0] + it["hi"][0]) / 2, it["lo"][1], (it["lo"][2] + it["hi"][2]) / 2])
            elif len(members) > 1:
                anchor = "the foot of each placement"
            body = "floating" if floating else phys_body
            _dynamics(n, body, anchor, motion=motion_o, sway=next((it["o"].get("sway") for it in members if isinstance(it["o"].get("sway"), dict)), None))
            affs = set(n.affordances)
            if floating:
                affs.add("floats")
            if body in ("floating", "kinematic") or motion_o:
                affs.add("animated")
            if (n.get("collider") or "none") != "none":
                affs.add("collides")
            n.affordances = sorted(affs)

    # population nodes: what they are rooted in, summed over their assets
    for n in list(g.nodes.values()):
        if n.type != "Asset" or "stands_on" not in n.attrs:
            continue
        counts = n.get("stands_on") or {}
        total = sum(counts.values()) or 1
        for label, cnt in sorted(counts.items(), key=lambda kv: -kv[1])[:3]:
            target = f"surface_{label}" if f"surface_{label}" in g.nodes else ("water" if label == "water" and "water" in g.nodes else "ground")
            if cnt / total >= 0.1:
                rel(n.id, "rooted_in", target, "measured", instances=cnt, of=total, share=cnt / total)

    # ── fixed pieces: support, contact, containment ───────────────────────────
    plist = list(pieces.values())
    for p in plist:
        n = g.nodes[p.node]
        # what the piece stands on: the terrain or water under its footprint
        if terrain is not None:
            both = np.isfinite(p.bot) & np.isfinite(terrain.top)
            if both.any():
                gaps = (p.bot - terrain.top)[both]
                share = float((np.abs(gaps) <= 0.5).mean()) if gaps.size else 0.0
                sunk = float((gaps < -0.5).mean())
                n.set("ground_gap_m", _r([float(np.percentile(gaps, 10)), float(np.median(gaps)), float(np.percentile(gaps, 90))], 2), "measured", "m", 1.0, SOURCE)
                if share + sunk >= 0.3 and g.nodes[p.node].type != "Mass" or (share + sunk >= 0.3 and not any(
                        r.subject == p.node and r.predicate == "part_of" and r.object == "ground" for r in g.relations)):
                    rel(p.node, "rests_on", "ground", "measured", footprint_share=share + sunk, embedded_share=sunk, gap_m=float(np.median(gaps)))
        if water_top is not None:
            wet = np.isfinite(p.bot) & np.isfinite(water_top)
            if wet.sum() >= 4:
                below = (water_top - p.bot)[wet]
                if (below > 0).mean() > 0.5:
                    rel(p.node, "in", "water", "measured", footprint_cells=int(wet.sum()), depth_at_foot_m=float(np.median(below)))
                else:
                    rel(p.node, "adjacent", "water", "measured", footprint_cells=int(wet.sum()), clearance_m=float(np.median(-below)))
    for i, a in enumerate(plist):
        for b in plist[i + 1:]:
            if _gap(a.lo, a.hi, b.lo, b.hi) > ADJACENT_GAP_M + VOXEL_M:
                continue
            small, large = (a, b) if len(a.vox) <= len(b.vox) else (b, a)
            touching = int(np.isin(small.vox, large.vox_wide, assume_unique=True).sum())
            share = touching / max(1, len(small.vox))
            same_parent = any(r.subject == small.node and r.predicate == "part_of" and any(
                q.subject == large.node and q.predicate == "part_of" and q.object == r.object for q in g.relations) for r in g.relations)
            if share >= ATTACH_SHARE:
                rel(small.node, "attached_to", large.node, "measured", contact_share=share, contact_m2=touching * VOXEL_M ** 2, same_builder=same_parent or None)
            elif share >= ADJACENT_SHARE:
                rel(small.node, "adjacent", large.node, "measured", contact_share=share, gap_m=0.0)
    # objects against pieces: enclosed by one (a lamp inside a railed terrace, a cart in an arcade)
    node_boxes: dict[str, list[dict]] = {}
    for it in object_insts:
        if it["lo"] is not None:
            node_boxes.setdefault(it["node"], []).append(it)
    for nid, its in node_boxes.items():
        for p in plist:
            if any(r.subject == nid and r.object == p.node for r in g.relations):
                continue
            inside = 0
            for it in its:
                if it["lo"][1] < p.lo[1] - 0.5 or it["hi"][1] > p.hi[1] + 0.5:
                    continue
                r0, c0, ok0 = grid.index(np.array([it["lo"][0]]), np.array([it["lo"][2]]))
                r1, c1, ok1 = grid.index(np.array([it["hi"][0]]), np.array([it["hi"][2]]))
                if not (ok0[0] and ok1[0]):
                    continue
                win = p.top[int(r0[0]):int(r1[0]) + 1, int(c0[0]):int(c1[0]) + 1]
                if win.size and np.isfinite(win).mean() >= CONTAIN_SHARE and (p.hi[1] - p.lo[1]) > 1.5 * (it["hi"][1] - it["lo"][1]):
                    inside += 1
            if inside and inside >= 0.5 * len(its):
                rel(p.node, "contains", nid, "measured", instances=inside, of=len(its), footprint_share_min=CONTAIN_SHARE)
    # objects against objects: neighbours closer than the threshold
    flat = [it for it in object_insts if it["lo"] is not None][:600]
    pair: dict[tuple[str, str], list[float]] = {}
    for i, a in enumerate(flat):
        for b in flat[i + 1:]:
            if a["node"] == b["node"]:
                continue
            wa = min(a["hi"][0] - a["lo"][0], a["hi"][2] - a["lo"][2])
            wb = min(b["hi"][0] - b["lo"][0], b["hi"][2] - b["lo"][2])
            limit = max(ADJACENT_GAP_M, 0.25 * min(wa, wb))
            d = _gap(a["lo"], a["hi"], b["lo"], b["hi"])
            if d <= limit:
                k = tuple(sorted((a["node"], b["node"])))
                pair.setdefault(k, []).append(d)
    for (s, o), ds in pair.items():
        rel(s, "adjacent", o, "measured", pairs=len(ds), gap_m=float(min(ds)), overlapping=bool(min(ds) == 0.0) or None)

    # detections that never became an object, and plan landmarks that did
    placed_sources = {it["o"].get("sourceIndex") for it in insts if isinstance(it["o"].get("sourceIndex"), int)}
    for n in g.nodes.values():
        mm = re.match(r"thing_(\d+)$", n.id)
        if mm and "placed" not in n.attrs:
            is_placed = int(mm.group(1)) in placed_sources
            n.set("placed", is_placed, "measured", "", 1.0, "Scene Generation")
            if not is_placed:
                n.notes.append("[built geometry] detected and positioned, but no object in the scene was built from it")
    stats["landmarks_merged"] = _merge_landmarks(g)

    # ground and backdrops carry their physical record too
    for nid, key in (("ground", "terrain_mesh"), ("far_field", "far_field_backdrop"), ("treeline", "treeline_backdrop"), ("water", "water_mesh")):
        m = model_by_key.get(key)
        if m is not None and nid in g.nodes:
            _set_physical(g.nodes[nid], m.get("phys") or {}, key, m.get("node") or "", g)
    g.meta["built"] = {**{k: v for k, v in stats.items() if k != "relations"}, "relations": dict(stats["relations"]),
                       "grid_cell_m": GRID_CELL_M, "voxel_m": VOXEL_M}
    return stats
