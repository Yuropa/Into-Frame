"""A 3D model for each kind of thing found on the ground: written in Blender by Object Modelling's agent.

The agent is given the survey's brief, the measured sizes, and a sheet of the things as the texture shows them
(several, close). Its program gives several individuals (SEED). Each becomes a scene key, placed with its
footprint centred on the origin and its foot on y = 0 (GL axes), at the kind's median size; copies are scaled
from there. Without a key or money, nothing is modelled and the kind stays in
the texture (the stage then leaves the tile alone for that kind).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

FRAME = ("Z up, metres. The origin is the centre of its footprint and z = 0 is the ground it lies or grows on: nothing below "
         "z = -0.15 x its height (a stone may sink a little into the ground), no ground plane, no base, no soil disc.")


def _glb(path: Path):
    import struct
    b = Path(path).read_bytes()
    n = struct.unpack_from("<I", b, 12)[0]
    g = json.loads(b[20:20 + n])
    o = 20 + n
    bn = struct.unpack_from("<I", b, o)[0]
    return g, bytearray(b[o + 8:o + 8 + bn])


def _array(g, data, a):
    acc = g["accessors"][a]
    v = g["bufferViews"][acc["bufferView"]]
    dt = {5125: np.uint32, 5123: np.uint16, 5121: np.uint8, 5126: np.float32}[acc["componentType"]]
    width = {"SCALAR": 1, "VEC3": 3}[acc["type"]]
    start = v.get("byteOffset", 0) + acc.get("byteOffset", 0)
    return np.frombuffer(data, dt, acc["count"] * width, start).reshape(-1, width), start


def outward(path: Path) -> float:
    """The share of a closed-ish shell's faces whose normals (by winding) point away from its centre."""
    g, data = _glb(path)
    P, F = [], []
    for m in g["meshes"]:
        for p in m["primitives"]:
            if p.get("mode", 4) != 4 or "indices" not in p:
                continue
            v = _array(g, data, p["attributes"]["POSITION"])[0].astype(float)
            F.append(_array(g, data, p["indices"])[0].reshape(-1, 3).astype(int) + sum(len(x) for x in P))
            P.append(v)
    if not P:
        return 1.0
    P, F = np.concatenate(P), np.concatenate(F)
    c = P.mean(0)
    c[1] = P[:, 1].min() if np.ptp(P[:, 1]) > 0 else c[1]
    t = P[F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    return float((np.einsum("ij,ij->i", n, t.mean(1) - c) > 0).mean())


def flip(path: Path) -> None:
    """The winding of every triangle and its normals reversed in place (the file otherwise as written)."""
    import struct
    b = Path(path).read_bytes()
    g, data = _glb(path)
    done = set()
    for m in g["meshes"]:
        for p in m["primitives"]:
            if "indices" in p and p["indices"] not in done:
                a, start = _array(g, data, p["indices"])
                t = a.reshape(-1, 3)[:, [0, 2, 1]].copy()
                data[start:start + t.nbytes] = t.tobytes()
                done.add(p["indices"])
            na = p["attributes"].get("NORMAL")
            if na is not None and ("n", na) not in done:
                a, start = _array(g, data, na)
                data[start:start + a.nbytes] = (-a).astype(np.float32).tobytes()
                done.add(("n", na))
    n = struct.unpack_from("<I", b, 12)[0]
    Path(path).write_bytes(b[:20 + n] + b[20 + n:28 + n] + bytes(data) + b[28 + n + len(data):])


def examples(tile: Image.Image, found: list[dict], kind: int, n: int = 6, side: int = 300) -> Optional[Image.Image]:
    """A sheet of the kind's largest outlined examples, cut from the tile with a margin and enlarged."""
    fs = sorted([f for f in found if f["kind"] == kind], key=lambda f: -f["mask"].sum())
    pick = [fs[int(i)] for i in np.linspace(0, max(len(fs) // 2 - 1, 0), min(n, len(fs)))] if fs else []
    if not pick:
        return None
    rgb = np.asarray(tile.convert("RGB"))
    H, W = rgb.shape[:2]
    big = np.pad(rgb, ((H // 4, H // 4), (W // 4, W // 4), (0, 0)), mode="wrap")
    cells = []
    for f in pick:
        h, w = f["mask"].shape
        r = int(max(h, w) * 0.9) + 6
        cy, cx = f["y"] + h // 2 + H // 4, f["x"] + w // 2 + W // 4
        cells.append(Image.fromarray(big[cy - r:cy + r, cx - r:cx + r]).resize((side, side), Image.LANCZOS))
    cols = 3
    rows = (len(cells) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * side, rows * side), (0, 0, 0))
    for i, c in enumerate(cells):
        sheet.paste(c, ((i % cols) * side, (i // cols) * side))
    return sheet


def spec_for(kind: dict, stat: dict, sheet: Path, work: Path, variants: int, triangles: int, ground_rgb) -> dict:
    w = float(stat["width_m"][50])
    h = round(w * float(kind["height_ratio"]), 3)
    size = [round(w, 3), round(0.85 * w, 3), h]
    plant = kind["kind"] == "plant"
    d = 2.2 * max(w, h) / np.tan(np.radians(17.5))
    facts = (f"{kind['brief']}\nThe pictures are of such things as a ground texture shows them from straight above; there are about "
             f"{stat['count']} of them in {stat.get('area_m2', 0):.0f} m2 round the viewer, {stat['width_m'][10]:.2f} to {stat['width_m'][90]:.2f} m across. "
             f"Hundreds of copies stand in the scene, seen from a standing person's eyes at 1 to 20 m, so keep it light and true in silhouette, colour and surface. "
             f"The ground round it is sRGB {list(ground_rgb)}.")
    if plant:
        facts += (" Blades or leaves are cut-out cards (kit.image with alpha, cutout=True, foliage=True) in several layers, from one root point at the origin, "
                  "spreading and arching outward; never a ball or a cone.")
    spec = {"id": f"ground_{kind['name']}", "class": kind["prompt"], "photo": str(sheet), "in_photo": True, "size_m": size,
            "tolerance": 0.25, "frame": FRAME, "triangles": int(triangles), "require": [], "facts": facts,
            "camera": {"from": [0.35 * d, -0.6 * d, 0.75 * d], "to": [0, 0, h / 2], "fov_deg": 35},
            "ground": 0.0, "ground_color": [round(float(c) / 255, 3) for c in ground_rgb], "sun": [0.35, -0.3, 0.88],
            "seeds": int(variants),
            "seeds_note": "another individual of the kind: other outline, proportions, tint and surface, as two found side by side would differ"}
    return spec


def build(kind: dict, stat: dict, tile: Image.Image, found: list[dict], index: int, out: Path, budget, model: str, usd: float,
          builds: int, variants: int, triangles: int, log=print) -> list[dict]:
    """[{"key", "glb" (placed, GL, native), "size" (x, y, z GL), "seed"}] for the kind; [] when none was made."""
    from pipeline.object_modelling import glb, gate
    from pipeline.object_modelling.modeller import Modeller, variants as run_variants
    work = out / "work" / kind["name"]
    work.mkdir(parents=True, exist_ok=True)
    sheet = examples(tile, found, index)
    if sheet is None:
        return []
    sheet.save(work / "examples.png")
    ground = np.median(np.asarray(tile.convert("RGB")).reshape(-1, 3), 0).astype(int)
    spec = spec_for(kind, stat, work / "examples.png", work, variants, triangles, ground)
    stamp = json.dumps({k: spec[k] for k in ("class", "size_m", "facts", "triangles", "seeds")}, sort_keys=True) + model
    mark = work / "spec.json"
    if not (mark.is_file() and mark.read_text() == stamp and (work / "object.json").is_file() and (work / "model.glb").is_file()):
        got = Modeller(model, budget, usd, builds, min_builds=min(3, builds), effort="medium", log=log).run(spec, work)
        if not got.get("best_build"):
            log(f"ground objects: {kind['name']} not modelled ({got.get('stopped')})")
            return []
        run_variants(work, variants)
        mark.write_text(stamp)
    made = []
    for s in range(variants):
        src = work / (f"model_s{s}.glb" if s else "model.glb")
        if not src.is_file() or gate.check(src, spec["size_m"], spec["triangles"], 0.35):
            continue
        key = f"ground_{kind['name']}" + (f"_v{s}" if s else "")
        lo, hi = glb.Reader(src).bounds()
        T = np.eye(4)
        T[:3, 3] = -np.array([(lo[0] + hi[0]) / 2, 0.0, (lo[2] + hi[2]) / 2])    # footprint centred, z = 0 stays the ground
        info = glb.place(src, T, out / "native" / f"{key}.glb", 1024, 1.0, key, kind["kind"] == "plant")
        if kind["kind"] != "plant" and outward(out / "native" / f"{key}.glb") < 0.5:
            flip(out / "native" / f"{key}.glb")      # a program that built its shell inside out: the viewer culls back faces
        made.append({"key": key, "glb": out / "native" / f"{key}.glb", "seed": s,
                     "size": [float(hi[i] - lo[i]) for i in range(3)]})
    log(f"ground objects: {kind['name']}: {len(made)} model(s)")
    return made
