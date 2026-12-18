"""Far versions of modelled parts, for the copies the visitor sees small.

far_versions()   for every modelled key whose copies together draw many triangles: <key>_far.glb (blender/thin.py:
                 solid parts decimated, cut-out cards thinned and grown), and the copies small on screen from the
                 viewer's place given LODs (the full model near, the far one past `screen` of the view's height)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable

import numpy as np

from . import glb, sandbox


def thin(src: Path, dst: Path, ratio: float, work: Path) -> bool:
    """dst: a far version of src keeping about `ratio` of its triangles."""
    work.mkdir(parents=True, exist_ok=True)
    r = glb.Reader(src)
    (work / "in.glb").write_bytes(Path(src).read_bytes())
    (work / "cut.json").write_text(json.dumps([m.get("name", "") for m in r.g.get("materials") or [] if m.get("alphaMode", "OPAQUE") != "OPAQUE"]))
    rc, _ = sandbox.run(work, "thin.py", ["/work/in.glb", "/work/out.glb", str(ratio), "/work/cut.json"], 300)
    if rc or not (work / "out.glb").is_file():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    (work / "out.glb").replace(dst)
    return True


def far_versions(objects: list, native: Callable, out: Path, eye, vfov_deg: float, add_mesh: Callable, gains: dict, min_triangles: int = 60000,
                 screen: float = 0.05, ratio: float = 0.35, log=print) -> dict:
    """objects: the scene's; native(key) -> the path of its modelled GLB or None; add_mesh(key, Mesh). The far files go
    to out/native, their work to out/work/far/. gains: {key: colour gain}, carried over to the far keys.
    Returns {key: {"triangles", "far_triangles", "far_copies"}}."""
    eye = np.asarray(eye, float)
    t = 2.0 * math.tan(math.radians(vfov_deg) / 2.0)
    by = {}
    for o in objects:
        if o.mesh and not o.lods and not str(o.mesh).endswith(("_far", "_card")):
            by.setdefault(o.mesh, []).append(o)
    done = {}
    for key, objs in sorted(by.items()):
        src = native(key)
        if src is None:
            continue
        r = glb.Reader(src)
        if r.triangles * len(objs) < min_triangles:
            continue
        lo, hi = r.bounds()
        h = float(hi[1] - lo[1])
        far = [o for o in objs if abs(float(o.scale["y"])) * h / (max(float(np.linalg.norm([o.position["x"] - eye[0], o.position["y"] - eye[1], o.position["z"] - eye[2]])), 0.1) * t) < screen]
        if not far:
            continue
        dst = out / "native" / f"{key}_far.glb"
        made = out / "work" / "far" / key / "made.json"
        stamp = {"ratio": ratio, "source": str(src), "bytes": Path(src).stat().st_size, "version": 2}
        fresh = dst.is_file() and made.is_file() and json.loads(made.read_text()) == stamp
        if not fresh:
            if not thin(src, dst, ratio, out / "work" / "far" / key):
                log(f"lod: no far version of {key}")
                continue
            made.write_text(json.dumps(stamp))
        add_mesh(f"{key}_far", glb.single(dst, 1024))
        if key in gains:
            gains[f"{key}_far"] = gains[key]
        for o in far:
            o.lods = [{"mesh": key, "screenHeight": screen}, {"mesh": f"{key}_far", "screenHeight": 0.0}]
        done[key] = {"triangles": r.triangles, "far_triangles": glb.Reader(dst).triangles, "far_copies": len(far), "copies": len(objs)}
        log(f"lod: {key}: {len(far)} of {len(objs)} copies as {done[key]['far_triangles']} triangles instead of {r.triangles}")
    return done


def for_scene(context, scene, out: Path, folders: list, screen: float = 0.05, ratio: float = 0.35, min_triangles: int = 60000, log=print) -> dict:
    """far_versions() for a stage: the modelled GLBs in `folders` (each with native/<key>.glb), the viewer at the
    photograph's place with its field of view; the far keys are this stage's meshes."""
    i = context.input_intrinsics("intrinsics")
    vfov = math.degrees(2 * math.atan(i.height / (2 * i.fy))) if i is not None else 60.0
    eye = np.asarray(scene.extrinsics.translation, float).ravel() if scene.extrinsics is not None else np.zeros(3)
    fit = scene.lighting.fit if scene.lighting is not None and scene.lighting.fit is not None else {}
    gains = dict(fit.get("object_gains") or {})

    def native(key):
        return next((p for f in folders if (p := Path(f) / "native" / f"{key}.glb").is_file()), None)
    done = far_versions(scene.objects, native, Path(out), eye, max(vfov, 30.0), context.add_mesh, gains, min_triangles, screen, ratio, log)
    if fit:
        fit["object_gains"] = gains
    return done
