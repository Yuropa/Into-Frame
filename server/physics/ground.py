"""The ground's own physics: what each ground material is, and how it gives under a load.

Physics Blocks writes a "ground" section beside the objects (blocks.build_run): which material
each coarse region type of the run's Region Map is made of, and for every material the numbers
a deformation model needs. The bundle then carries a top-down grid of material indices round the
viewer (physics/bundle.py, FORMAT "physics.ground") and Unity deforms the ground under every
contact by those numbers alone (Physics/IFGround.cs). Nothing here or there names a scene, an
object or a material: a material is a row of numbers, and a hard one comes out at no deformation.

The model (the same for every material and every body):
    the ground yields where the contact pressure passes its flow pressure, which rises with depth,
        p_flow(z) = bearing_kpa + bearing_per_m_kpa * z          (a linear Bekker-type law)
    a body resting on it sinks until its weight is carried over the contact patch,
        F = p_flow(z) * 2 pi R z                                  (a sphere of radius R; patch a^2 = 2 R z)
    and an impact sinks it until the plastic work takes the energy the bounce does not return,
        (1 - e^2) * m v^2 / 2 = 2 pi R (bearing z^2 / 2 + per_m z^3 / 3)
    capped at max_depth_m; a share `rim` of the volume pushed aside heaps round the dent, and the
    ground slumps to its angle of repose. `recovery_s` lets a soft, wet ground flow back (0: never).
    `darken` is how much darker the pressed surface looks (packed grains, water drawn up).

Every number is {"v", "src", "conf", "unit", "note"} as in physics/blocks.py. Now: a material
prior per material, and the material chosen from the segmentation's label names; a video probe
(a clip of something dropped on this ground, the dent's size against the object's) can replace
them later through the same records.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from physics.blocks import V

# The material priors. Values for loose surface layers (Bekker-type pressure-sinkage, soil
# mechanics handbooks' bearing and repose for the class); `conf` is the prior's.
#   bearing_kpa         the pressure it takes before yielding at the surface
#   bearing_per_m_kpa   how fast that rises with depth
#   max_depth_m         the deepest a dent goes (the loose layer's thickness)
#   rim                 the share of the pushed volume that heaps round the dent (the rest compacts)
#   repose_deg          the steepest slope its grains hold
#   recovery_s          the 1/e time it flows back in (0: a dent stays)
#   restitution, friction_static, friction_dynamic   a body's contact with it
#   darken              how much darker a pressed surface looks (0..1)
MATERIALS: dict[str, dict[str, float]] = {
    "sand":     dict(bearing_kpa=5.0, bearing_per_m_kpa=1500.0, max_depth_m=0.25, rim=0.6, repose_deg=33.0, recovery_s=0.0,
                     restitution=0.05, friction_static=0.6, friction_dynamic=0.5, darken=0.12),
    "wet sand": dict(bearing_kpa=30.0, bearing_per_m_kpa=5000.0, max_depth_m=0.08, rim=0.3, repose_deg=70.0, recovery_s=0.0,
                     restitution=0.1, friction_static=0.7, friction_dynamic=0.6, darken=0.10),
    "mud":      dict(bearing_kpa=3.0, bearing_per_m_kpa=200.0, max_depth_m=0.4, rim=0.5, repose_deg=15.0, recovery_s=120.0,
                     restitution=0.0, friction_static=0.4, friction_dynamic=0.3, darken=0.10),
    "snow":     dict(bearing_kpa=2.0, bearing_per_m_kpa=400.0, max_depth_m=0.5, rim=0.2, repose_deg=50.0, recovery_s=0.0,
                     restitution=0.05, friction_static=0.3, friction_dynamic=0.2, darken=0.06),
    "soil":     dict(bearing_kpa=80.0, bearing_per_m_kpa=20000.0, max_depth_m=0.05, rim=0.4, repose_deg=40.0, recovery_s=0.0,
                     restitution=0.15, friction_static=0.6, friction_dynamic=0.5, darken=0.12),
    "gravel":   dict(bearing_kpa=60.0, bearing_per_m_kpa=8000.0, max_depth_m=0.06, rim=0.5, repose_deg=38.0, recovery_s=0.0,
                     restitution=0.2, friction_static=0.7, friction_dynamic=0.6, darken=0.05),
    "turf":     dict(bearing_kpa=120.0, bearing_per_m_kpa=40000.0, max_depth_m=0.03, rim=0.1, repose_deg=45.0, recovery_s=0.0,
                     restitution=0.2, friction_static=0.55, friction_dynamic=0.45, darken=0.05),
    "rock":     dict(bearing_kpa=1.0e6, bearing_per_m_kpa=0.0, max_depth_m=0.0, rim=0.0, repose_deg=90.0, recovery_s=0.0,
                     restitution=0.3, friction_static=0.7, friction_dynamic=0.6, darken=0.0),
    "paving":   dict(bearing_kpa=1.0e6, bearing_per_m_kpa=0.0, max_depth_m=0.0, rim=0.0, repose_deg=90.0, recovery_s=0.0,
                     restitution=0.35, friction_static=0.7, friction_dynamic=0.6, darken=0.0),
}
UNITS = dict(bearing_kpa="kPa", bearing_per_m_kpa="kPa/m", max_depth_m="m", repose_deg="deg", recovery_s="s")
NOTES = dict(bearing_kpa="surface flow pressure, the class's handbook range", bearing_per_m_kpa="Bekker-type rise of the flow pressure with depth",
             max_depth_m="the loose layer a dent can reach", rim="share of the pushed volume heaped round a dent",
             repose_deg="the class's angle of repose", recovery_s="1/e time to flow back (0: stays)",
             restitution="a body's bounce off it", friction_static="", friction_dynamic="", darken="how much darker pressed ground looks")
# Ground that turns wetter within the water's reach, and how far that reach is by water kind.
WET = {"sand": "wet sand", "soil": "mud"}
WET_BAND_M = {"sea": 8.0, "lake": 2.0, "river": 1.5}

# The segmentation's label names (ADE-style words) -> a material. Order matters: first hit wins.
WORDS: list[tuple[tuple[str, ...], str]] = [
    (("snow", "ice", "glacier"), "snow"),
    (("mud", "swamp", "marsh", "bog"), "mud"),
    (("sand", "beach", "dune", "desert"), "sand"),
    (("gravel", "shingle", "pebble", "scree"), "gravel"),
    (("grass", "lawn", "meadow", "field", "plant", "flower", "vegetation"), "turf"),
    (("dirt", "earth", "soil", "ground", "land", "path", "trail", "forest"), "soil"),
    (("rock", "stone", "mountain", "cliff", "hill", "boulder"), "rock"),
    (("road", "sidewalk", "pavement", "floor", "bridge", "stair", "step", "wall", "building", "house", "pier", "dock", "runway"), "paving"),
]
# A region type's material when no label name says (panorama_region_result.RegionType's labels).
TYPE_DEFAULT = {"terrain": "rock", "ground": "soil", "vegetation": "turf", "road": "paving", "trail": "soil", "snow": "snow",
                "built": "paving", "forest": "soil", "other": "soil"}
TYPE_INDEX = {"sky": 0, "water": 1, "terrain": 2, "ground": 3, "vegetation": 4, "built": 5, "other": 6, "road": 7, "trail": 8,
              "forest": 9, "snow": 10}


def material_of(text: str) -> Optional[str]:
    """The material the text names first (a description runs from the foreground out)."""
    t = str(text or "").lower()
    best = None
    for words, mat in WORDS:
        for w in words:
            i = t.find(w)
            if i >= 0 and (best is None or i < best[0]):
                best = (i, mat)
    return best[1] if best else None


def _regions(run: Path) -> list[dict]:
    for rel in ("Panorama Regions (Terrain)/panorama_regions_terrain.json", "Panorama Regions/panorama_regions.json", "Panorama Regions/regions.json"):
        p = run / rel
        if p.is_file():
            try:
                d = json.loads(p.read_text())
                return list(d.get("regions") or []) if isinstance(d, dict) else list(d)
            except Exception:  # noqa: BLE001
                continue
    return []


def _plan(run: Path) -> dict:
    p = run / "Scene Plan" / "scene_plan.json"
    try:
        return (json.loads(p.read_text()).get("plan") or {}) if p.is_file() else {}
    except Exception:  # noqa: BLE001
        return {}


def blocks_for(run_dir: Path, log: Callable[[str], None] = print) -> dict:
    """The run's ground section: {"materials": {name: {value: V}}, "by_region_type": {type: V(name)},
    "wet": {"band_m": V, "becomes": {...}}}. Only reads the run."""
    run = Path(run_dir)
    votes: dict[str, dict[str, float]] = {}
    for r in _regions(run):
        t = str(r.get("region_type") or "")
        mat = material_of(r.get("label_name") or "")
        if t in ("sky", "water") or mat is None:
            continue
        w = float(r.get("area_fraction") or 0.0) * float(r.get("mean_confidence") or 0.5)
        votes.setdefault(t, {})[mat] = votes.setdefault(t, {}).get(mat, 0.0) + w
    plan = _plan(run)
    ground_text = str((plan.get("terrain") or {}).get("ground") or "")
    plan_mat = material_of(ground_text)
    if plan_mat is not None:
        # the plan's reading of what the walkable ground is, one vote on the ground type
        v = votes.setdefault("ground", {})
        v[plan_mat] = v.get(plan_mat, 0.0) + 0.05
    by_type: dict[str, dict] = {}
    for t, default in TYPE_DEFAULT.items():
        vt = votes.get(t) or {}
        if vt:
            mat = max(vt, key=vt.get)
            share = vt[mat] / max(sum(vt.values()), 1e-9)
            src = "segmentation"
            note = "the segmentation's label names for this region type, by area x confidence" + (f"; the plan reads '{ground_text}'" if t == "ground" and ground_text else "")
            by_type[t] = V(mat, src, conf=round(0.3 + 0.5 * share, 2), note=note)
        else:
            by_type[t] = V(default, "prior", note="the region type's usual ground; no label name for it")
    used = {b["v"] for b in by_type.values()}
    used |= {WET[m] for m in list(used) if m in WET}
    materials = {}
    for m in sorted(used):
        materials[m] = {k: V(v, "prior", unit=UNITS.get(k, ""), note=NOTES.get(k, "")) for k, v in MATERIALS[m].items()}
    kind = str((plan.get("water") or {}).get("kind") or "")
    tp = run / "Region Map" / "terrain_plan.json"
    if tp.is_file():
        try:
            kind = str(json.loads(tp.read_text()).get("kind") or kind)
        except Exception:  # noqa: BLE001
            pass
    band = WET_BAND_M.get(kind, 1.5)
    out = {"materials": materials, "by_region_type": by_type,
           "wet": {"band_m": V(band, "prior", unit="m", note=f"how far from the water's edge {kind or 'the water'} wets the ground"),
                   "becomes": dict(WET)}}
    log(f"physics ground: {', '.join(f'{t} {b["v"]}' for t, b in by_type.items() if t in votes or t in ('ground', 'terrain'))}; "
        f"wet band {band:g} m")
    return out


def _region_map(run: Path):
    for rel in ("Region Map Refinement/region_map.npy", "Region Map/region_map.npy"):
        p = run / rel
        if p.is_file():
            try:
                return np.load(p, mmap_mode="r")
            except Exception:  # noqa: BLE001
                continue
    return None


def _grid_size(run: Path) -> float:
    for rel in ("Height Map/height_map_params.json",):
        p = run / rel
        if p.is_file():
            try:
                return float(json.loads(p.read_text()).get("grid_size_meters") or 400.0)
            except Exception:  # noqa: BLE001
                pass
    return 400.0


def material_grid(run_dir: Path, ground: dict, centre_gl: tuple[float, float], n: int = 512, size_m: float = 64.0):
    """A top-down grid of material indices round `centre_gl` in the bundle's GL frame (row = z, col = x),
    from the run's Region Map, with granular ground within the water's reach turned wet. Returns
    (indices uint8 [n, n], names, origin (x0, z0), dx) or None without a Region Map.

    The Region Map is the server's grid (centred on the capture point, col = server x, row = z);
    the bundle's GL frame mirrors x (server x = -GL x)."""
    run = Path(run_dir)
    rm = _region_map(run)
    if rm is None:
        return None
    gs = _grid_size(run)
    H, W = rm.shape
    dx = size_m / n
    x0, z0 = centre_gl[0] - size_m / 2.0, centre_gl[1] - size_m / 2.0
    gx = x0 + (np.arange(n) + 0.5) * dx
    gz = z0 + (np.arange(n) + 0.5) * dx
    sx = -gx
    col = np.clip(((sx + gs / 2.0) / gs * W).astype(int), 0, W - 1)
    row = np.clip(((gz + gs / 2.0) / gs * H).astype(int), 0, H - 1)
    types = np.rint(np.asarray(rm)[row[:, None], col[None, :]]).astype(int)
    names = sorted((ground.get("materials") or {}).keys())
    if not names:
        return None
    index = {m: i for i, m in enumerate(names)}
    by_type = {TYPE_INDEX[t]: b["v"] for t, b in (ground.get("by_region_type") or {}).items() if t in TYPE_INDEX}
    hard = min(names, key=lambda m: MATERIALS.get(m, {}).get("max_depth_m", 0.0))
    out = np.full((n, n), index[hard], np.uint8)
    for t, m in by_type.items():
        if m in index:
            out[types == t] = index[m]
    water = types == TYPE_INDEX["water"]
    band = float(((ground.get("wet") or {}).get("band_m") or {}).get("v") or 0.0)
    if water.any() and band > 0:
        # the cells within the water's reach, measured on the full Region Map round this window
        from scipy.ndimage import distance_transform_edt
        rows = slice(max(int(row.min()) - 1, 0), min(int(row.max()) + 2, H))
        cols = slice(max(int(col.min()) - 1, 0), min(int(col.max()) + 2, W))
        sub = np.rint(np.asarray(rm[rows, cols])).astype(int) == TYPE_INDEX["water"]
        dist = distance_transform_edt(~sub) * (gs / W)
        near = dist[np.clip(row - rows.start, 0, sub.shape[0] - 1)[:, None], np.clip(col - cols.start, 0, sub.shape[1] - 1)[None, :]] <= band
        for dry, wet in ((ground.get("wet") or {}).get("becomes") or {}).items():
            if dry in index and wet in index:
                out[near & (out == index[dry])] = index[wet]
    out[water] = index[hard]          # under the water: the water grid's business
    return out, names, (float(x0), float(z0)), float(dx)


def flat(block: dict) -> dict:
    """A material's numbers as the bundle carries them (plain values; the records stay in `values`)."""
    g = {k: (v.get("v") if isinstance(v, dict) else v) for k, v in block.items()}
    return {"bearingKpa": g["bearing_kpa"], "bearingPerMKpa": g["bearing_per_m_kpa"], "maxDepthM": g["max_depth_m"],
            "rim": g["rim"], "reposeDeg": g["repose_deg"], "recoveryS": g["recovery_s"], "restitution": g["restitution"],
            "friction": [g["friction_static"], g["friction_dynamic"]], "darken": g["darken"]}


def bundle_section(bundle: Path, run: Optional[Path], centre_gl: tuple[float, float], saved: Optional[dict] = None,
                   n: int = 512, size_m: float = 64.0, log: Callable[[str], None] = print) -> Optional[dict]:
    """physics.json "ground" and physics_ground.bin in `bundle`; None (and no file) without a Region Map."""
    if run is None:
        return None
    ground = saved or blocks_for(run, log=lambda s: None)
    g = material_grid(run, ground, centre_gl, n, size_m)
    path = Path(bundle) / "physics_ground.bin"
    if g is None:
        if path.exists():
            path.unlink()
        return None
    idx, names, origin, dx = g
    path.write_bytes(np.ascontiguousarray(idx).tobytes())
    counts = np.bincount(idx.ravel(), minlength=len(names))
    log("physics: ground " + ", ".join(f"{m} {100.0 * c / idx.size:.0f}%" for m, c in zip(names, counts) if c) + f" over {size_m:g} m")
    return {"n": int(n), "size_m": float(size_m), "origin": [round(origin[0], 4), round(origin[1], 4)], "dx": round(dx, 6),
            "file": path.name, "layout": ["material"], "materials": [dict(name=m, **flat(ground["materials"][m])) for m in names],
            "byRegionType": {t: b["v"] for t, b in (ground.get("by_region_type") or {}).items()},
            "values": ground["materials"]}
