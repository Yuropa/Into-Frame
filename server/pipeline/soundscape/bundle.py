"""The `sounds` section of a web scene bundle (docs/viewer/FORMAT.md "sounds"): the run's
soundscape with its objects' places, sounds.json and sounds/*.ogg, named in manifest.json.

    cd server && python -m pipeline.soundscape.bundle <bundle dir> --soundscape <dir with soundscape.json>

scripts/export-web-scene.py calls build() for every export; a run without a soundscape gets none.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

VERSION = 1
MAX_POINTS = 48
_OUT = ("id", "role", "level_db", "driven_by", "evidence", "name", "mode", "every_s", "audible_m", "striker", "struck", "reference_j", "upto_j", "stuff", "event", "prompt", "why")


def _thin(P: np.ndarray, cam: np.ndarray, reach: float) -> np.ndarray:
    """The points within reach of the capture point, thinned to MAX_POINTS, nearest first, spread out."""
    d = np.linalg.norm(P - cam, axis=1)
    P = P[d < reach]; d = d[d < reach]
    P = P[np.argsort(d)]
    gap = 1.0
    while len(P) > MAX_POINTS:
        keep = []
        for p in P:
            if all(np.linalg.norm(p - q) >= gap for q in keep):
                keep.append(p)
            if len(keep) > 4 * MAX_POINTS:
                break
        P = np.array(keep); gap *= 1.35
    return P


def _water_points(bundle: Path, manifest: dict) -> np.ndarray:
    from physics.bundle import Glb
    f = bundle / str(manifest.get("water") or "")
    if not manifest.get("water") or not f.is_file():
        return np.zeros((0, 3))
    g = Glb(f)
    node = next((n for n in g.g["nodes"] if "mesh" in n), None)
    P = g.surface_points(4.0, node)
    cell = np.round(P[:, [0, 2]] / 4.0).astype(int)
    return P[np.unique(cell, axis=0, return_index=True)[1]]


SHORE_M, MAX_SHORE = 1.5, 10


def _shore_points(bundle: Path, manifest: dict, cam: np.ndarray, reach: float) -> np.ndarray:
    """Places along the water's edge (water.glb `_SHORE`, metres to dry ground, under SHORE_M)
    within reach, nearest first, spread at least reach / 12 apart: up to MAX_SHORE sources."""
    from physics.bundle import Glb
    f = bundle / str(manifest.get("water") or "")
    if not manifest.get("water") or not f.is_file():
        return np.zeros((0, 3))
    g = Glb(f)
    node = next((n for n in g.g["nodes"] if "mesh" in n), None)
    if node is None:
        return np.zeros((0, 3))
    got = g.node_points(node, ("POSITION", "_SHORE"))
    P, S = got["POSITION"], got["_SHORE"].reshape(-1)
    if len(P) == 0 or len(S) != len(P):
        return np.zeros((0, 3))
    P = P[S < SHORE_M]
    d = np.linalg.norm(P - cam, axis=1)
    P, d = P[d < reach], d[d < reach]
    gap, keep = max(8.0, reach / 12.0), []
    for p in P[np.argsort(d)]:
        if all(np.linalg.norm(p - q) >= gap for q in keep):
            keep.append(p)
            if len(keep) >= MAX_SHORE:
                break
    return np.array(keep).reshape(-1, 3)


def _sea(bundle: Path, manifest: dict) -> bool:
    w = (manifest.get("motion") or {}).get("water") or {}
    if w.get("kind"):
        return w["kind"] == "sea"
    try:
        from physics.bundle import Glb
        node = next((n for n in Glb(bundle / manifest["water"]).g["nodes"] if "mesh" in n), {})
        return (node.get("extras") or {}).get("kind") == "sea"
    except Exception:  # noqa: BLE001
        return False


def build(bundle: Path, src: Path, log=print) -> dict | None:
    bundle, src = Path(bundle), Path(src)
    if not (src / "soundscape.json").is_file():
        return None
    doc = json.loads((src / "soundscape.json").read_text())
    manifest = json.loads((bundle / "manifest.json").read_text())
    inst = json.loads((bundle / manifest.get("instances", "instances.json")).read_text())
    statics, movers = inst.get("static") or {}, inst.get("movers") or []
    cam = np.array((manifest.get("camera") or {}).get("position") or [0.0, 0.0, 0.0], float)
    out_dir = bundle / "sounds"
    if out_dir.is_dir():
        shutil.rmtree(out_dir)
    out_dir.mkdir()
    water, sounds = None, []
    for s in doc["sounds"]:
        if not s["files"]:
            continue
        e = {k: s[k] for k in _OUT if s.get(k) is not None}
        if s["role"] == "emitter":
            from physics.bundle import Glb
            keys, reach = set(s.get("keys") or []), float(s["audible_m"])
            if s["driven_by"] == "wind":
                # given for the photographed day; the user can raise a gale, which carries further
                reach = min(3 * reach, 400.0); e["audible_m"] = reach
            if s["source"] == "shore" or (s["source"] == "water" and _sea(bundle, manifest)):
                P = _shore_points(bundle, manifest, cam, reach); e["place"] = "each"
            elif s["source"] == "water":
                water = _water_points(bundle, manifest) if water is None else water
                P = _thin(water, cam, reach); e["place"] = "nearest"
            else:
                e["movers"] = [i for i, m in enumerate(movers) if m.get("key") in keys and (s["driven_by"] != "speed" or (m.get("motion") or {}).get("path"))]
                pts = []
                for k in sorted(keys & set(statics) if s["driven_by"] != "speed" else ()):     # an engine is heard only under way
                    up = 0.0
                    if (manifest.get("models") or {}).get(k) and (bundle / manifest["models"][k]).is_file():
                        lo, hi = Glb(bundle / manifest["models"][k]).bounds(); up = float(lo[1] + 0.65 * (hi[1] - lo[1]))
                    for m in statics[k]["matrices"]:
                        M = np.array(m, float).reshape(4, 4).T
                        pts.append((M @ np.array([0, up, 0, 1.0]))[:3])
                P = _thin(np.array(pts).reshape(-1, 3), cam, reach)
                e["place"] = "nearest" if s["source"] == "trees" or len(P) > 4 else "each"
            e["points"] = [[round(float(v), 2) for v in p] for p in P]
            if not e["points"] and not e.get("movers"):
                log(f"sounds: {s['id']}: nothing of {s['source']} within {reach:.0f} m of the viewer; left out")
                continue
            if not e.get("movers"):
                e.pop("movers", None)
        e["files"] = []
        for f in s["files"]:
            shutil.copyfile(src / "sounds" / f["file"], out_dir / f["file"])
            e["files"].append(dict(file=f"sounds/{f['file']}", source=f["source"], seed=f["seed"]))
        sounds.append(e)
    present = set(statics) | {m.get("key") for m in movers}
    block = dict(version=VERSION, frame="GL", full_scale_db=80.0, loop_rms_dbfs=-23.0, ground=doc["ground"],
                 materials={k: v for k, v in sorted(doc["materials"].items()) if k in present}, sounds=sounds, planned_by=doc["planned_by"])
    (bundle / "sounds.json").write_text(json.dumps(block, separators=(",", ":"), ensure_ascii=False))
    manifest["sounds"] = {"file": "sounds.json", "version": VERSION}
    manifest["bytes"] = int(sum(f.stat().st_size for f in bundle.rglob("*") if f.is_file() and f.name != "manifest.json"))
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=1))
    size = sum(f.stat().st_size for f in out_dir.iterdir())
    log(f"sounds: {len(sounds)} sound(s), {sum(len(s['files']) for s in sounds)} file(s), {size / 2 ** 20:.1f} MB")
    return block


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("bundle", type=Path); ap.add_argument("--soundscape", type=Path, required=True)
    a = ap.parse_args()
    return 0 if build(a.bundle, a.soundscape) else 1


if __name__ == "__main__":
    sys.exit(main())
