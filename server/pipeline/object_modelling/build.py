"""The whole of Object Modelling on one scene: choose, brief, model, check, compare, fit to each key.

Files in `out`:
    record.json             every candidate: why chosen or left, spec, cost, verdicts, kept or not
    native/<key>.glb        a kept model as a scene bundle carries it (several materials, normal maps)
    collision/<key>.glb     its convex collision shapes, in the same frame
    work/<id>/              the agent's code, builds and renders; before.png and after.png, as judged, and the verdict
    spend.jsonl             the ledger (budget.py)
What is in work/ is used again by a second run with the same spec, without paying for it. `prior`: the folder of an
earlier run (its own `out`); a part it modelled and kept is taken from there as it is, without paying for it again.
A model kept before stands unless a remake beats it in a blind comparison of the two (work/<id>/earlier/).
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

from . import describe as briefs
from . import gate, glb
from .budget import Budget
from .modeller import Modeller, default_views, variants
from .selection import Candidate, S, choose, find

RECORD = "record.json"
WATER, GROUND = [0.05, 0.16, 0.17], [0.3, 0.3, 0.3]


def panel(tm, c: Candidate, dst: Path) -> None:
    """One panel of a run as it is drawn now: its stretch of the textured sheet, both sides."""
    import trimesh
    L, _, h = c.size_m
    uv = np.asarray(tm.visual.uv)
    length = sum(r["length"] for r in c.runs) / int(c.note.split()[0])        # of one run; its texture spans all of it
    n = float(np.ptp(uv[:, 0])) * L / length
    V, F, U = [], [], []
    for k, z in enumerate((0.005, -0.005)):
        V += [[-L / 2, 0, z], [L / 2, 0, z], [L / 2, h, z], [-L / 2, h, z]]
        F += [[4 * k + a for a in t] for t in (([0, 1, 2], [0, 2, 3]) if k == 0 else ([2, 1, 0], [3, 2, 0]))]
        U += [[0, 0], [n, 0], [n, 1], [0, 1]]
    t = trimesh.Trimesh(V, F, process=False, visual=trimesh.visual.TextureVisuals(uv=U, material=tm.visual.material))
    dst.parent.mkdir(parents=True, exist_ok=True)
    trimesh.Scene({"old": t}).export(str(dst))


def view_from(eye, size, floor: float = 0.0) -> dict:
    """The camera at the viewer's place, looking at the object and no wider than it needs."""
    eye, to = np.asarray(eye, float), np.array([0, 0, floor + size[2] / 2])
    r = max(0.5 * float(np.hypot(size[0], size[1])), 0.5 * size[2] / 0.75)     # the tiles are 4:3, the angle is across
    d = float(np.linalg.norm(eye - to))
    if d < 0.8 * r:
        eye = to + (eye - to) / max(d, 1e-6) * 0.8 * r
        d = 0.8 * r
    fov = float(np.clip(math.degrees(2 * math.atan(1.15 * r / d)), 1.5, 65))
    return {"from": [round(float(v), 3) for v in eye], "to": [round(float(v), 3) for v in to], "fov_deg": round(fov, 2)}


def crop(photo: Image.Image, box, margin: float = 0.15) -> Optional[Image.Image]:
    try:
        x0, y0, x1, y1 = (min(max(float(v), 0.0), 1.0) for v in box)
    except (TypeError, ValueError):
        return None
    w, h = x1 - x0, y1 - y0
    if w <= 0 or h <= 0 or max(w * photo.width, h * photo.height) < 40:
        return None
    return photo.crop((int(max(x0 - margin * w, 0) * photo.width), int(max(y0 - margin * h, 0) * photo.height),
                       int(min(x1 + margin * w, 1) * photo.width), int(min(y1 + margin * h, 1) * photo.height)))


def spec_for(c: Candidate, b: dict, photo: Image.Image, work: Path, sun, variants_max: int, hint: Optional[dict] = None, style: str = "") -> dict:
    """The modeller's spec (modeller.py) for a candidate and its brief. hint: what the caller knows of it
    ({"text", "photo_box", "fixed_size", "frame"}); style: the brief every model of the scene shares."""
    hint = hint or {}
    c_img = crop(photo, hint.get("photo_box") or b.get("photo_box"))
    (c_img or photo).save(work / "photo.png")
    size = list(c.size_m) if hint.get("fixed_size") else briefs.corrected(c.size_m, b.get("size_m"), c.floats)
    n = min(len(c.keys), variants_max)
    frame = c.axes
    if hint.get("frame"):
        frame = hint["frame"]
    elif c.kind == "object" and not c.plant and not c.floats:
        frame += " Keep it facing the way the present model faces."
    spec = {"id": c.id, "class": b.get("what") or c.cls, "photo": str(work / "photo.png"), "in_photo": c_img is not None, "size_m": size,
            "tolerance": 0.15 if c.plant else 0.1, "frame": frame, "triangles": c.triangles, "require": [],
            "facts": f"{b.get('facts') or ''}\nIt stands {c.copies} time(s) in the scene; the nearest is {c.nearest_m:.0f} m from the viewer, where it is about {c.px:.0f} pixels "
                     f"across in a 1080-line view. Parts to name: {', '.join(b.get('parts') or []) or 'as you see fit'}. The scene has no people.",
            "camera": view_from(c.eye, size), "ground": 0.0 if c.eye[2] > 0.2 else None, "ground_color": WATER if c.floats else GROUND, "sun": sun}
    if hint.get("text"):
        spec["facts"] = f"{hint['text']}\n{spec['facts']}"
    if style:
        spec["facts"] += f"\nEvery model of this scene shares one style, whoever makes it: {style}"
    if c.plant:
        spec["facts"] += (" Leaves are cut-out cards carrying whole leafy twigs (kit.image with alpha, cutout=True, foliage=True) in many layers, dark inside and lighter at the sunny top, "
                          "normals facing out from the crown, on real limbs. Dense: from the viewer's place only a few small gaps show sky, and the outline is uneven, of several masses at "
                          "different heights; never a ball or a lollipop. A grown tree's trunk is about 1/22 of its height thick and its crown takes the upper 70 to 75 % of it. Model the plant alone: "
                          "nothing round its foot. The wind bends it by height, so the stem stands on the origin.")
        z = size[2]
        spec["views"] = [{"name": "from near by at eye height", "from": [0.35 * z, -1.05 * z, 1.6], "to": [0, 0, 0.48 * z], "fov_deg": 55},
                         {"name": "other side", "from": [-1.4 * z, 1.8 * z, 0.4 * z], "to": [0, 0, 0.5 * z], "fov_deg": 32}]
    if n > 1:
        spec["seeds"] = n
        spec["seeds_note"] = "other limbs, crown and tint of leaf" if c.plant else "other paint colours (sober ones, as such things have), fittings and clutter, as two of them side by side would differ; the form stays"
    return spec


def wanted(c: Candidate, key, spec: dict) -> list:
    """A key's size: the one it is placed at, or, where the brief corrected the size, that real size, held to the
    same limits of its own (not the same ratio: a sister already larger would outgrow the real thing)."""
    return [k if n == s else t for k, n, s, t in zip(key.size_m, spec["size_m"], c.size_m, briefs.corrected(key.size_m, spec["size_m"], c.floats))]


def fit(c: Candidate, key, spec: dict, facts: dict) -> np.ndarray:
    """4x4 from the modelled GLB's axes to the key's own frame: its present place, real size and facing."""
    lo, hi = np.array(facts["min"], float), np.array(facts["max"], float)
    got = hi - lo
    want = wanted(c, key, spec)
    f = np.array([w / g if w and g > 1e-6 else 1.0 for w, g in zip(want, got)])
    if c.plant:
        w = float(np.clip((f[0] + f[1]) / 2, 0.8 * f[2], 1.15 * f[2]))
        f[:2] = w
    mid = np.zeros(3) if c.plant else np.array([(lo[0] + hi[0]) / 2, 0 if c.kind == "run" else (lo[1] + hi[1]) / 2, 0])
    if not c.floats and not c.plant and abs(lo[2]) < 0.1 * got[2]:
        mid[2] = lo[2]
    if c.floats and abs(lo[2] * f[2] + key.draft) > 0.4 * key.draft + 0.1:       # not built round the waterline it was given
        mid[2] = lo[2] + key.draft / f[2]
    T = np.eye(4)
    T[:3, 3] = -np.array([mid[0], mid[2], -mid[1]])
    return key.frame @ np.diag([f[0], f[2], f[1], 1.0]) @ T


def near_end(c: Candidate, key, spec: dict, eye_gl) -> Optional[list]:
    """How far (gl world) the only copy of a hull has to move when its length was corrected, for the end the
    viewer sees to stay where it is; None when it need not."""
    if not c.floats or len(key.poses) != 1 or not c.size_m[0]:
        return None
    M = key.poses[0] @ key.frame
    e = np.linalg.inv(M) @ [*eye_gl, 1]
    d = 0.5 * (wanted(c, key, spec)[0] - key.size_m[0])
    if abs(d) < 0.25 or abs(e[0]) < abs(e[2]):
        return None
    return (M[:3, :3] @ [-np.sign(e[0]) * d, 0, 0]).tolist()


def leaf_scale(old_path, new_path, gain) -> float:
    """What brings the new leaves to the old ones' mean brightness as the scene was exposed for them."""
    a, b = glb.mean_colour(glb.Reader(old_path)), glb.mean_colour(glb.Reader(new_path))
    if a is None or b is None:
        return 1.0
    return float(np.clip((a * gain) @ glb.LUMA / max(b @ glb.LUMA, 1e-6), 0.3, 1.5))


def stamp_of(hint: Optional[dict], style: str, spec: dict, model: str, builds: int, effort: str) -> str:
    """What a finished model answers to: while it stays the same, the model is used again and nothing is paid. A part
    whose size the caller fixed answers to the caller's words alone: how many copies stand where is not its business."""
    told = [hint, style] if (hint or {}).get("fixed_size") else [{f: v for f, v in spec.items() if f not in ("photo", "current")}, model, builds, effort]
    return hashlib.sha1(json.dumps(told, sort_keys=True).encode()).hexdigest()


ADOPT = ("model.glb", "object.json", "model.py", "collision.glb", "verdict.json", "after.png", "before.png")
EARLIER = ADOPT + tuple(f"model_s{i}.glb" for i in range(1, 12))


def kept_ids(folder) -> set:
    """The parts an earlier run (its `out`) modelled and kept."""
    f = Path(folder) / RECORD if folder else None
    if f is None or not f.is_file():
        return set()
    return {o["id"] for o in json.loads(f.read_text()).get("objects") or [] if o.get("kept")}


def adopt(src: Path, work: Path, stamp: str) -> None:
    """An earlier run's finished part taken as this run's own, answering to this run's words."""
    work.mkdir(parents=True, exist_ok=True)
    for f in ADOPT + tuple(p.name for p in src.glob("model_s*.glb")):
        if (src / f).is_file():
            shutil.copy(src / f, work / f)
    if (src / "work" / "photo.png").is_file():                      # what variants() needs to build further seeds
        (work / "work").mkdir(exist_ok=True)
        shutil.copy(src / "work" / "photo.png", work / "work" / "photo.png")
    (work / "spec.sha1").write_text(stamp)
    if (work / "verdict.json").is_file():
        (work / "verdict.json").write_text(json.dumps(dict(json.loads((work / "verdict.json").read_text()), spec=stamp, adopted_from=src.name), indent=1))


def top_up(work: Path, seeds: int) -> None:
    """The variants a part's program gives, as many as are asked for now (no paid call: its program run again)."""
    if seeds > 1 and (work / "model.py").is_file() and not all((work / f"model_s{s}.glb").is_file() for s in range(1, seeds)):
        try:
            variants(work, seeds)
        except Exception:  # noqa: BLE001 -- fewer variants; fitted() falls back to the first
            pass


def model_scene(scene: dict, mesh_for: Callable, photo: Image.Image, cam, eye, out: Path, budget: Budget, place: str = "", max_objects: int = 12,
                per_object_usd: float = 2.0, far_usd: float = 0.7, builds: int = 8, effort: str = "high", jobs: int = 4, variants_max: int = 4,
                only=None, rework=None, plan_only: bool = False, hints: Optional[dict] = None, style: str = "", prior=None, log=print, progress=lambda f: None,
                species: Optional[dict] = None, **rules) -> dict:
    """Runs everything and returns the record; what was kept is in out/native. The scene is not changed.
    hints ({id: see spec_for}) and style: what a caller knows beyond the geometry (pipeline/scene_continuity).
    species: Species Assets' records by model key: each species is its own object, and the brief is told which it is."""
    out = Path(out)
    prior = Path(prior) if prior else None
    prior_kept = kept_ids(prior) - set(rework or [])
    cands, left = find(scene, mesh_for, eye, cam, log, species=species, **({"far_screen": rules["far_screen"]} if rules.get("far_screen") else {}))
    hints = dict(hints or {})
    for c in cands:                                                 # what Species Assets learnt of it, for the brief and the modeller
        r = (species or {}).get(c.keys[0].key) or (species or {}).get(c.id) or {}
        if c.species and not (hints.get(c.id) or {}).get("text"):
            m = r.get("measured") or {}
            pal = "; ".join(f"{part} {', '.join('#%02x%02x%02x' % tuple(int(v) for v in col) for col in cols)}" for part, cols in (r.get("palette") or {}).items() if cols)
            hints[c.id] = {**(hints.get(c.id) or {}), "text": " ".join(x for x in (
                f"It is {c.species}" + (f", a {r['form']}" if r.get("form") else "") + ".",
                f"In the photograph: {m['look']}." if m.get("look") else "",
                f"Colours read from the photograph: {pal}." if pal else "") if x)}
    if only:
        left += [dict(key=k.key, why="not asked for") for c in cands if c.id not in only for k in c.keys]
        cands = [c for c in cands if c.id in only]
    ready = (prior_kept | {c.id for c in cands if (out / "work" / c.id / "spec.sha1").is_file() and (out / "work" / c.id / "model.glb").is_file()}) - set(rework or [])
    take, rest = choose(cands, 0.9 * (budget.cap - (0 if plan_only else budget.spent())), max_objects, ready=ready, **rules)
    for c in take:
        c.model = ((hints or {}).get(c.id) or {}).get("model") or c.model
    rec = {"version": 1, "objects": [], "not_chosen": rest, "left_alone": left, "usd": 0.0}
    for c in take:
        log(f"object modelling: {c.id} ({c.cls}, {c.copies} cop{'y' if c.copies == 1 else 'ies'}, {'x'.join(f'{v:.3g}' for v in c.size_m)} m, "
            f"nearest {c.nearest_m:.0f} m, {c.px:.0f} px, weight {c.weight}) by {c.model}, {c.triangles} triangles")
        rec["objects"].append(dict(id=c.id, cls=c.cls, kind=c.kind, keys=[k.key for k in c.keys], size_m=c.size_m, copies=c.copies, nearest_m=c.nearest_m,
                                   px=c.px, weight=c.weight, model=c.model, triangles=c.triangles, kept=False, why="planned only"))
    out.mkdir(parents=True, exist_ok=True)
    if plan_only or not take:
        (out / RECORD).write_text(json.dumps(rec, indent=1))
        return rec
    before = budget.spent()
    sun_server = np.array(((scene.get("lighting") or {}).get("sun") or {}).get("direction") or [0.4, 0.8, -0.4], float)
    lfit = (scene.get("lighting") or {}).get("fit") or {}
    common = float(lfit.get("object_gain") or 1.0)
    pictures = {}

    def prepare(c: Candidate):
        work = out / "work" / c.id
        work.mkdir(parents=True, exist_ok=True)
        k = c.keys[0]
        if c.kind == "run":
            panel(mesh_for(k.key).mesh, c, work / "old.glb")
        else:
            glb.old_model(mesh_for(k.key), np.linalg.inv(k.frame), work / "old.glb")
        im = gate.render(work / "old.glb", work / "now", {"size_m": c.size_m, "views": default_views(c.size_m)[:1], "ground": 0.0}, 16)[0]
        im.save(work / "now.png")
        pictures[c.id] = im
    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(prepare, take))
    told_file = out / "briefs.json"
    for i in rework or []:                                          # briefed and modelled afresh, whatever is there
        (out / "work" / i / "spec.sha1").unlink(missing_ok=True)
        if told_file.is_file():
            told_file.write_text(json.dumps({k: v for k, v in json.loads(told_file.read_text()).items() if k != i}, indent=1, ensure_ascii=False))
    for c in take:
        c.photo_box = ((hints or {}).get(c.id) or {}).get("photo_box") or c.photo_box
    crops = {c.id: im for c in take if c.photo_box and (im := crop(photo, c.photo_box, 0.25))}
    told = briefs.describe(take, photo, pictures, crops, place, budget, told_file, log=log, hints=hints)
    done = [0]

    def one(c: Candidate, row: dict):
        work = out / "work" / c.id
        try:
            b = told.get(c.id) or {}
            if b.get("wrong_thing"):
                row["why"] = f"not modelled: {b['wrong_thing']}"
                return
            k = c.keys[0]
            pose = k.poses[0] @ k.frame if c.kind == "object" else k.poses[0]
            d = np.linalg.inv(pose[:3, :3] / np.linalg.norm(pose[:3, :3], axis=0)) @ (sun_server * [-1, 1, 1])
            spec = spec_for(c, b, photo, work, [round(float(d[0]), 3), round(float(-d[2]), 3), round(float(max(d[1], 0.15)), 3)], variants_max, (hints or {}).get(c.id), style)
            spec["current"] = str(work / "now.png")
            row["spec"] = {f: spec[f] for f in ("class", "facts", "size_m", "in_photo", "triangles", "camera")} | {"seeds": spec.get("seeds", 1)}
            stamp = stamp_of((hints or {}).get(c.id), style, spec, c.model, builds, effort)
            mark = work / "spec.sha1"
            done_here = mark.is_file() and mark.read_text() == stamp and (work / "object.json").is_file() and (work / "model.glb").is_file()
            if not done_here and c.id in prior_kept and (prior / "work" / c.id / "model.glb").is_file() and (prior / "work" / c.id / "object.json").is_file():
                adopt(prior / "work" / c.id, work, stamp)
                row["adopted_from"] = str(prior.name)
                log(f"object modelling: {c.id} taken as an earlier run made it")
                done_here = True
            if done_here:
                got = json.loads((work / "object.json").read_text())
                top_up(work, int(spec.get("seeds", 1)))
            else:
                near = c.model.startswith("claude-opus")
                keep_earlier(work)
                got = Modeller(c.model, budget, per_object_usd if near else far_usd, builds, min_builds=min(5, builds), effort=effort, log=log).run(spec, work)
                if got.get("best_build"):
                    if spec.get("seeds", 1) > 1:
                        variants(work, spec["seeds"])
                    mark.write_text(stamp)
            row.update(builds=got.get("builds"), stopped=got.get("stopped"), remaining_faults=got.get("remaining_faults"), made_triangles=got.get("triangles"),
                       made_size_m=got.get("size_m"), mass_kg=got.get("mass_kg"), materials=got.get("materials"))
            def earlier_leaf():
                g = np.array((lfit.get("object_gains") or {}).get(k.key) or [common] * 3, float)
                return round(leaf_scale(work / "old.glb", work / "model.glb", g / common), 3) if c.plant else 1.0
            if not got.get("best_build"):
                row["why"] = f"no model came out ({got.get('stopped')})"
                if restore_earlier(work, row, stamp):
                    row["files"] = fitted(c, spec, work, out, earlier_leaf(), np.asarray(eye, float) * [-1, 1, 1])
                return
            bad = gate.check(work / "model.glb", spec["size_m"], c.triangles, 0.2 if c.plant else 0.12)
            if bad:
                row["why"] = "failed its checks: " + "; ".join(bad)
                if restore_earlier(work, row, stamp):
                    row["files"] = fitted(c, spec, work, out, earlier_leaf(), np.asarray(eye, float) * [-1, 1, 1])
                return
            old_gain = np.array((lfit.get("object_gains") or {}).get(k.key) or [common] * 3, float)
            row["leaf_scale"] = round(leaf_scale(work / "old.glb", work / "model.glb", old_gain / common), 3) if c.plant else 1.0
            known = work / "verdict.json"
            row["verdict"] = json.loads(known.read_text()) if known.is_file() else {}
            if row["verdict"].get("spec") != stamp:
                glb.place(work / "model.glb", np.eye(4), work / "placed.glb", 2048, row["leaf_scale"], c.id, c.plant, False)     # its colours as the scene gets them
                new, old = (gate.strip(gate.render(work / f, work / d, spec)) for f, d in (("placed.glb", "after"), ("old.glb", "before")))
                new.save(work / "after.png"); old.save(work / "before.png")
                row["verdict"] = dict(gate.compare(spec, {"new": new, "old": old}, budget), spec=stamp)
                known.write_text(json.dumps(row["verdict"], indent=1))
            row["kept"], row["why"] = gate.better(row["verdict"])
            like = row["verdict"].get("likeness") or {}
            if not row["kept"] and ((hints or {}).get(c.id) or {}).get("stand_in") and like:
                # the present model is a stand-in of another kind: being the right thing counts as much as looking real
                new, old = (0.5 * (row["verdict"]["realism"][w] + like[w]) for w in ("new", "old"))
                row["kept"], row["why"] = new >= old + 0.5, f"{row['why']}; with likeness {new:.2f} against {old:.2f}"
            if (work / "earlier" / "model.glb").is_file() and row.get("verdict", {}).get("spec") == stamp and not row.get("earlier_judged"):
                if not row["kept"]:
                    restore_earlier(work, row, stamp)
                    row["leaf_scale"] = earlier_leaf()
                else:                                                   # a remake must beat the model it would replace, not the stand-in
                    old_img = Image.open(work / "earlier" / "after.png") if (work / "earlier" / "after.png").is_file() else None
                    if old_img is not None:
                        v = gate.compare(spec, {"new": Image.open(work / "after.png"), "old": old_img}, budget, seed=1)
                        row["earlier_judged"] = True
                        win, why = gate.better(v)
                        row["why"] += f"; against the earlier model: {why}"
                        if not win:
                            restore_earlier(work, row, stamp)
                            row["leaf_scale"] = earlier_leaf()
                        else:
                            shutil.rmtree(work / "earlier", ignore_errors=True)
            if row["kept"]:
                row["files"] = fitted(c, spec, work, out, row["leaf_scale"], np.asarray(eye, float) * [-1, 1, 1])
        except Exception as e:  # noqa: BLE001 -- the old model stands
            row["kept"], row["why"] = False, f"{type(e).__name__}: {e}"[:400]
        finally:
            row["usd"] = round(sum(budget.spent(w) for w in (f"{c.id}:{c.model}", f"judge:{c.id}")), 4)
            done[0] += 1
            progress(done[0] / len(take))
            log(f"object modelling: {c.id} {'KEPT' if row['kept'] else 'left as it was'}: {row['why']} (${row['usd']:.2f})")
    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(one, take, rec["objects"]))
    rec["usd"], rec["ledger_usd"] = round(budget.spent() - before, 4), round(budget.spent(), 4)
    rec["runs"] = {c.id: [dict(position=(S @ r["pose"])[:3, 3].tolist(), yaw_deg=-math.degrees(math.atan2(r["pose"][0, 2], r["pose"][0, 0])), scale_x=r["scale_x"]) for r in c.runs]
                   for c, row in zip(take, rec["objects"]) if row["kept"] and c.kind == "run"}
    (out / RECORD).write_text(json.dumps(rec, indent=1, default=str))
    return rec


def keep_earlier(work: Path) -> None:
    """Before a part is modelled again: the model kept before put aside, to stand if the new one loses."""
    v = work / "verdict.json"
    if not ((work / "model.glb").is_file() and v.is_file() and gate.better(json.loads(v.read_text()))[0]):
        return
    (work / "earlier").mkdir(exist_ok=True)
    for f in EARLIER:
        if (work / f).is_file():
            shutil.copy(work / f, work / "earlier" / f)
    if (work / "spec.sha1").is_file():
        shutil.copy(work / "spec.sha1", work / "earlier" / "spec.sha1")


def restore_earlier(work: Path, row: dict, stamp: str) -> bool:
    """The model kept before back in its place, kept, when a remake did not beat it."""
    e = work / "earlier"
    if not (e / "model.glb").is_file():
        return False
    for f in EARLIER:
        (work / f).unlink(missing_ok=True)
        if (e / f).is_file():
            shutil.copy(e / f, work / f)
    (work / "spec.sha1").write_text(stamp)
    v = json.loads((work / "verdict.json").read_text()) if (work / "verdict.json").is_file() else {}
    (work / "verdict.json").write_text(json.dumps(dict(v, spec=stamp, earlier_stands=True), indent=1))
    row["verdict"] = dict(v, spec=stamp)
    row["kept"], row["why"] = True, f"the earlier model stands ({row.get('why')})"
    shutil.rmtree(e, ignore_errors=True)
    return True


def fitted(c: Candidate, spec: dict, work: Path, out: Path, leaf: float, eye_gl) -> dict:
    """Every key's own file from the one program's variants: {key: {"seed", "move", "triangles", "min", "max", "bytes"}}."""
    tex = 2048 if c.px >= 600 else 1024 if c.px >= 150 and not c.plant else 512         # a leaf card is a small part of its tree
    files = {}
    for i, k in enumerate(sorted(c.keys, key=lambda k: (k is not c.keys[0], -k.weight))):
        seed = i % int(spec.get("seeds", 1))
        src = work / (f"model_s{seed}.glb" if seed else "model.glb")
        if not src.is_file() or gate.check(src, spec["size_m"], c.triangles, 0.25):
            seed, src = 0, work / "model.glb"
        lo, hi = glb.Reader(src).bounds()
        M = fit(c, k, spec, {"min": [lo[0], -hi[2], lo[1]], "max": [hi[0], -lo[2], hi[1]]})
        files[k.key] = dict(glb.place(src, M, out / "native" / f"{k.key}.glb", tex, leaf, k.key, c.plant), seed=seed, move=near_end(c, k, spec, eye_gl))
        if (work / "collision.glb").is_file():
            glb.place(work / "collision.glb", M, out / "collision" / f"{k.key}.glb", 64, 1.0, k.key, shade=False)
    return files
