"""Scene Continuity stage: the photographed part of a scene built like the part outside it.

A scene from one photograph is built geometry all round, but inside the photographed cone its near parts were the
photograph projected on the terrain, on cut-outs and on a shell: walking the eye across the cone's edge, a stone
quay ended and a smear began. Here what the photograph shows within `reach_m` is built as the rest is, anchored
to the picture (anchor.py: an agent reads its lines; layout.py: the banks on them), the parts that repeat are
modules, and modules, moored boats and the trees that stand apart are modelled by the Object Modelling agent
under one shared style. The photograph itself stays for what is far: the skyline, the landmark, the sky.

Runs after Object Modelling (its models are used and kept) and before Scene Graph. Decided from the scene's data:
building the banks needs a river with two dressed banks (the urban_riverbank record). Any other scene (a coast, a
meadow) keeps its geometry, and only the colours are held: every built model the photograph shows takes the
photograph's colours, one gain per model (grade.py), so that a rock or a flower is the same colour inside the
picture and out of it.

Reads:  SCENE, TERRAIN_MESH, WATER_MESH, the photograph and its cone, TERRAIN_PLAN, SCENE_PLAN, urban_riverbank
Writes: SCENE, continuity_* strips, module_* meshes, the terrain, its physics mesh and the water fitted to the
        new banks; files: anchor.json, record.json, and Object Modelling's own (build.py) for what was modelled
Costs real money unless everything is cached: at most `max_usd`. A failure is a warning; the scene stays.
"""
from __future__ import annotations

import copy
import json
import math
import re
from logging import Logger
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.pipeline_context import ContextKey, PipelineContext
from pipeline.pipeline_stage import PipelineStage, PipelineStageConfiguration
from pipeline.scene_continuity import layout as lay

RECORD = "scene_continuity"
NEAR = "claude-opus-5-5"                                             # models what is seen everywhere, however far
BANK_SHEETS = re.compile(r"urban_(ashlar|coping|quaywall|cobbles|flagstones|road|asphalt|plain|zinc|mansard|balcony_rail|facade_.*|shopfront_.*)$")
PROPS = ("urban_lamp", "urban_bench", "urban_bollard")
# strip -> (the dressing's mesh whose stone it wears, roughness)
STONE = {"cobbles": ("urban_cobbles", 0.9), "flagstones": ("urban_flagstones", 0.85), "road": ("urban_road", 0.95), "back": ("urban_ashlar", 0.9)}


class SceneContinuityConfiguration(PipelineStageConfiguration):
    def __init__(self, name: str, device, torch_dtype: Any, log: Logger, keys=None, seed: int = 0, reach_m: float = 250.0, max_usd: float = 10.0,
                 model_parts: bool = True, only: Any = None, rework: Any = None, max_new_boats: int = 3, per_object_usd: float = 2.0,
                 max_builds: int = 7, jobs: int = 3, scene_triangles: int = 250000, shadow_radius_m: float = 150.0, ledger: str = "",
                 grade: bool = True, parts_from: str = "", variants: int = 6, far_screen: float = 0.1, far_ratio: float = 0.25,
                 colour_grade: bool = True):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        self.reach_m, self.max_usd, self.ledger = float(reach_m), float(max_usd), str(ledger or "")
        self.model_parts = bool(model_parts)                # False: plain placeholders stand where modules go (no money beyond the reading)
        self.only = [only] if isinstance(only, str) else only
        self.rework = [rework] if isinstance(rework, str) else rework
        self.max_new_boats, self.shadow_radius_m, self.grade = int(max_new_boats), float(shadow_radius_m), bool(grade)
        self.options = dict(per_object_usd=float(per_object_usd), builds=int(max_builds), jobs=int(jobs), scene_triangles=int(scene_triangles), variants_max=int(variants))
        self.far_screen, self.far_ratio = float(far_screen), float(far_ratio)     # lod.py: copies smaller than this share of the view draw a far version
        self.parts_from = str(parts_from or "")            # an earlier run (its folder, or its Scene Continuity folder): the parts it made are used again
        self.colour_grade = bool(colour_grade)             # the scene's colour grade (grade.fit_grade) after everything is built


def prior_models(where: str):
    """The models folder of an earlier run of this stage, given the run, the stage's folder or the folder itself."""
    if not where:
        return None
    p = Path(where).expanduser()
    for q in (p / "Scene Continuity" / "models", p / "models", p):
        if (q / "record.json").is_file():
            return q
    return None


def boat_key(what: str) -> str:
    """A new moored boat's model key, from what it is: the same boat read again keeps its key."""
    import hashlib
    return "module_boat_" + hashlib.sha1(" ".join(str(what).lower().split()).encode()).hexdigest()[:8]


def box_mesh(lo, hi, material, tile: float = 3.0, front: tuple | None = None):
    """A box from lo to hi (local metres), its faces in repeats of `tile` metres; front: (u, v) repeats across its +z face."""
    import trimesh
    from pipeline.urban.riverbank import MeshBuilder
    from scene.mesh import Mesh
    mb = MeshBuilder()
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    X, Y, Z = (x1 - x0) / tile, (y1 - y0) / tile, (z1 - z0) / tile
    fu, fv = front or (X, Y)
    for q, u, v, n in (([(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)], fu, fv, (0, 0, 1)), ([(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)], X, Y, (0, 0, -1)),
                       ([(x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)], Z, Y, (-1, 0, 0)), ([(x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)], Z, Y, (1, 0, 0)),
                       ([(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)], X, Z, (0, 1, 0)), ([(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)], X, Z, (0, -1, 0))):
        mb.quad(*q, (0, 0), (u, 0), (u, v), (0, v), facing=n)
    tm = mb.trimesh()
    tm.visual = trimesh.visual.TextureVisuals(uv=tm.visual.uv, material=material)
    return Mesh(tm)


def uv_per_metre(tm) -> float:
    """How many texture repeats a metre of the mesh holds (the median over its faces)."""
    V, F, U = np.asarray(tm.vertices), np.asarray(tm.faces), np.asarray(tm.visual.uv)
    a = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    e, f = U[F[:, 1]] - U[F[:, 0]], U[F[:, 2]] - U[F[:, 0]]
    b = np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0])
    ok = a > 1e-6
    return float(math.sqrt(np.median(b[ok] / a[ok]))) if ok.any() else 1.0


def hull(tm):
    """(x, z) -> True inside the ground plan of a mesh, grown by r."""
    from matplotlib.path import Path as MplPath
    from scipy.spatial import ConvexHull
    q = np.asarray(tm.vertices)[:, [0, 2]]
    c = q[ConvexHull(q).vertices]
    mid = c.mean(0)

    def inside(x, z, r=0.0):
        d = c - mid
        return bool(MplPath(mid + d * (1 + r / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6))).contains_point((x, z)))
    return inside


class SceneContinuityStage(PipelineStage):
    @classmethod
    def config_class(cls):
        return SceneContinuityConfiguration

    def run(self, context: PipelineContext) -> PipelineContext:
        task = self.create_progress(1)
        rec = {"version": 1, "built": False}
        try:
            self._run(context, rec, lambda f: self.update_progress(task, 0.99 * f))
        except Exception as e:  # noqa: BLE001
            import traceback
            self.log_warning(f"Scene Continuity: the scene stays as it was ({type(e).__name__}: {e})\n{traceback.format_exc()}")
            rec["why"] = f"{type(e).__name__}: {e}"
        if self.config.colour_grade:
            try:
                self._colour_grade(context, rec)
            except Exception as e:  # noqa: BLE001
                self.log_warning(f"Scene Continuity: no colour grade ({type(e).__name__}: {e})")
        self.finish_progress(task)
        if self.output is not None:
            (self.output / "record.json").write_text(json.dumps(rec, indent=1, default=str))
        context.add_object(RECORD, rec)
        return context

    def has_expected_output(self, context: PipelineContext) -> bool:
        return context.object(RECORD) is not None

    # ── the scene's data ─────────────────────────────────────────────────────
    def _ready(self, context):
        """What the stage works from, or the reason why this scene is left as it is."""
        scene, photo = context.input_scene(ContextKey.SCENE), context.input_image(ContextKey.INPUT)
        dressed = context.input_object("urban_riverbank") or {}
        lines = {b.get("side"): b for b in dressed.get("bank_lines") or []}
        if self.output is None or scene is None or photo is None:
            return None, "no scene, no photograph, or files are not saved in this run"
        if not dressed.get("dressed") or not {"left", "right"} <= set(lines):
            return None, "no river with two built banks: nothing here that the photograph and the built surround share"
        if context.mesh(ContextKey.TERRAIN_MESH) is None or context.mesh(ContextKey.WATER_MESH) is None:
            return None, "no terrain or water mesh"
        return dict(scene=scene, photo=photo.image.convert("RGB"), dressed=dressed), ""

    def _banks(self, context, scene, anchor, cfg_sizes):
        from pipeline.scene_continuity.anchor import Rays
        from pipeline.urban import riverbank as rb
        from util.captured_cone import captured_cone_from_context
        cc = captured_cone_from_context(context, 4096, 2048)
        if cc is None:
            return None
        cam_y = float(scene.extrinsics.translation[1]) if scene.extrinsics is not None else 0.0
        rays = Rays(cc.hfov_deg, cc.vfov_deg, cc.pitch_deg, cam_y)
        tplan = context.input_object(ContextKey.TERRAIN_PLAN) or {}
        water_y = float(tplan["water_y"])
        half = float((context.input_object(ContextKey.HEIGHT_MAP_PARAMS) or {}).get("grid_size_meters", 400.0)) / 2.0
        g = rb.RiverbankConfig()
        R = rb.Raster(*rb.height_raster(context.mesh(ContextKey.TERRAIN_MESH).mesh.vertices, half, g.cell_m))
        ch = tplan.get("channel") or {}
        banks = rb.track_banks(R, water_y, (float(ch.get("offset", 0.0)), 0.0), (float(ch.get("slope", 0.0)), 1.0), g, log=self.log_info)
        walk = context.mesh("urban_bridge_walk")
        deck = float(np.median(np.asarray(walk.mesh.vertices)[:, 1])) if walk is not None else None
        out = {}
        by = {b.side: b for b in banks}
        if set(by) != {"left", "right"}:
            return None
        led = dict(zip(("left", "right"), lay.bend_behind(*((by[k].pts, by[k].top_y) for k in ("left", "right")))))
        for b in banks:
            lines = next((a for a in anchor["banks"] if a["side"] == b.side), None)
            if lines is None:
                return None
            street = deck - 0.4 if deck is not None else float(np.median(b.top_y)) + g.upper_rise_m
            out[b.side] = lay.whole_bank(b.side, *led[b.side], lines, rays, water_y, street, cfg_sizes)
        if len(out) != 2 or any(v is None for v in out.values()):
            return None
        return out["left"], out["right"], rays, water_y, walk

    # ── the work ─────────────────────────────────────────────────────────────
    def _run(self, context, rec, progress):
        cfg: SceneContinuityConfiguration = self.config
        got, why = self._ready(context)
        if got is None:
            rec["why"] = why
            if why.startswith("no river") and cfg.grade and self._colours_only(context, rec):
                return
            self.log_info(f"Scene Continuity: left as it is ({why})")
            return
        from pipeline.object_modelling.budget import Budget
        from pipeline.scene_continuity import anchor as anc
        scene, photo = got["scene"], got["photo"]
        plan = context.input_object(ContextKey.SCENE_PLAN) or {}
        place = str((((plan.get("plan") or plan).get("place")) or {}).get("name") or "")
        budget = Budget(Path(cfg.ledger) if cfg.ledger else self.output / "spend.jsonl", cfg.max_usd)
        reading = anc.read(photo, place, budget, self.output / "anchor.json", log=self.log_info)
        sz = lay.Sizes(reach=cfg.reach_m, house_variants=max(1, int(cfg.options["variants_max"])))
        banks = self._banks(context, scene, reading, sz)
        if banks is None:
            rec["why"] = "the photographed banks could not be joined to the built ones"
            self.log_info(f"Scene Continuity: left as it is ({rec['why']})")
            return
        left, right, rays, water_y, walk = banks
        before = len(scene.objects)
        hints = self._build(context, scene, left, right, rays, water_y, walk, reading, sz, budget, rec, photo)
        context.add_scene(ContextKey.SCENE, scene)
        self.log_info(f"Scene Continuity: {before} -> {len(scene.objects)} objects; {rec['banks']}")
        progress(0.2)
        rec["built"] = True
        if cfg.model_parts and hints:
            from pipeline.object_modelling.build import model_scene
            from pipeline.object_modelling.object_modelling import ObjectModellingStage, apply
            cam, eye = ObjectModellingStage._camera(context, scene)
            style = json.dumps(reading.get("style") or {}, ensure_ascii=False)
            ids = [i for i in hints if cfg.only is None or i in cfg.only]
            m = model_scene(scene.encode(), context.mesh, photo, cam, eye, self.output / "models", budget, place, max_objects=24, only=ids, rework=cfg.rework,
                            hints=hints, style=style, prior=prior_models(cfg.parts_from), log=self.log_info, progress=lambda f: progress(0.2 + 0.75 * f), **cfg.options)
            apply(context, scene, m, self.output / "models")
            rec["models"] = [{k: o.get(k) for k in ("id", "keys", "copies", "model", "triangles", "made_triangles", "usd", "kept", "why")} for o in m["objects"]]
        if scene.lighting is not None and scene.lighting.fit is not None:
            scene.lighting.fit["shadow_radius_m"] = cfg.shadow_radius_m
            if cfg.grade:
                try:
                    self._grade(context, scene, photo, rec)
                except Exception as e:  # noqa: BLE001
                    self.log_warning(f"Scene Continuity: the colours stay as they are ({type(e).__name__}: {e})")
        if cfg.far_screen > 0:
            try:
                from pipeline.object_modelling import lod
                rec["far"] = lod.for_scene(context, scene, self.output / "models", [self.output / "models", self.output.parent / "Object Modelling"],
                                           cfg.far_screen, cfg.far_ratio, log=self.log_info)
            except Exception as e:  # noqa: BLE001
                self.log_warning(f"Scene Continuity: no far versions ({type(e).__name__}: {e})")
        context.add_scene(ContextKey.SCENE, scene)
        rec["usd"] = round(budget.spent(), 4)

    def _build(self, context, scene, left, right, rays, water_y, walk, reading, sz, budget, rec, photo) -> dict:
        """Puts everything in the scene; returns what the modeller is told of each part: {id: hint}."""
        import trimesh
        from pipeline.scene_continuity import anchor as anc
        from pipeline.urban.urban_riverbank import _tree_keys
        from scene.mesh import Mesh
        from scene.object import Object3D, vec3
        cfg: SceneContinuityConfiguration = self.config
        rng = np.random.default_rng(cfg.seed + 41)
        yaw = float(scene.skybox_rotation or 0.0)
        cam = scene.extrinsics.translation if scene.extrinsics is not None else (0.0, 0.0, 0.0)
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))

        def world(x, z):
            return float(cam[0]) + x * c + z * s, float(cam[2]) - x * s + z * c

        def local(o):
            x, z = o.position["x"] - float(cam[0]), o.position["z"] - float(cam[2])
            return x * c - z * s, x * s + z * c
        on_bridge = hull(walk.mesh) if walk is not None else (lambda x, z, r=0.0: False)
        stone = {}
        for part, (key, rough) in STONE.items():
            m = context.mesh(key) or context.mesh("urban_ashlar")
            stone[part] = (m.mesh.visual.material, uv_per_metre(m.mesh))

        # What gives way: the old sheets and what stood on them, the photograph's cut-outs, boats the new banks run over.
        under_way = [o for o in scene.objects if (o.motion or {}).get("type") == "floating_underway"]
        gone, keep, bobs = {}, [], []
        tree_h = {}
        for o in scene.objects:
            key, (x, z) = o.mesh or "", local(o)
            why = None
            in_river = bool(lay.river_mask(left, right, np.array([x]), np.array([z]))[0])
            near = math.hypot(x, z) <= cfg.reach_m
            on_band = any(bool(lay.band(b, sz, np.array([x]), np.array([z]), 1.0, 60.0)[0][0]) for b in (left, right))
            if BANK_SHEETS.match(key):
                why = "old sheet"
            elif key in PROPS and not on_bridge(x, z, 0.3):
                why = "bank prop"
            elif re.match(r"category_mesh_(tree|bush|shrub|plant)", key) and (in_river or on_band):
                why = "bank plant"
            elif key.startswith("graph_card_") and near:
                why = "photo card"
            elif (o.motion or {}).get("type") == "floating_moored":
                bobs.append(o.motion["bob"])
                why = "moored boat, placed again as photographed" if near else None
            elif key.startswith("terrain_formation") or str(o.name).startswith("formation"):
                why = "terrain formation" if self._formation_in_the_way(context, key, left, right, sz) else None
            if why is None:
                keep.append(o)
            else:
                gone[why] = gone.get(why, 0) + 1
        scene.objects = keep
        rec["replaced"] = gone
        for o in under_way:                                          # a course ends where the river does
            path = [p for p in (o.motion.get("path") or [])]
            pts = np.array([[(p[0] - float(cam[0])) * c - (p[1] - float(cam[2])) * s, (p[0] - float(cam[0])) * s + (p[1] - float(cam[2])) * c] for p in path]).reshape(-1, 2)
            ok = lay.river_mask(left, right, pts[:, 0], pts[:, 1]) if len(pts) else np.zeros(0, bool)
            n = len(ok) if ok.all() else int(np.argmin(ok))
            first = int(np.argmax(ok)) if ok.any() else 0            # it may come out of the photographed distance
            if first and ok[first:].all():
                path = path[first:]
            elif n >= 2:
                path = path[:n]
            o.motion = dict(o.motion, path=path)

        def add(key, x, y, z, heading=0.0, scale=(1.0, 1.0, 1.0), roll=0.0, **more):
            wx, wz = world(x, z)
            o = Object3D.mesh(key, wx, y, wz)
            o.name, o.rotation, o.scale = key, vec3(0.0, yaw + heading, roll), vec3(*scale)
            for k, v in more.items():
                setattr(o, k, v)
            scene.add_object(o)
            return o
        # the banks
        sheets, counts, moorings = {}, {"modules": 0, "trees": 0, "props": 0}, []
        keys = _tree_keys(context, scene) or sorted({o.mesh for o in keep if re.match(r"category_mesh_tree", o.mesh or "")})
        keys = [k for k in keys if "photo" not in k]
        plain = context.mesh_of("urban_lamp", "Urban Riverbank")
        ext = {k: np.asarray(context.mesh(k).mesh.extents, float) for k in keys}
        for b in (left, right):
            d = lay.dress(b, sz, water_y, rng, clear=lambda x, z, r: on_bridge(x, z, r), leafy=self._leafy(photo, rays, b))
            for k, mb in d.surfaces.items():
                sheets.setdefault(k, []).append(mb.trimesh())
            for key, x, y, z, h, roll, sc in d.modules:
                add(key, x, y, z, h, sc, roll=roll, physics_mesh=f"{key}_physics", agent={"who": RECORD, "class": "wall" if key != lay.HOUSE and not key.startswith(lay.HOUSE) else "building"})
            for x, y, z, h, w in d.trees:
                k = keys[int(rng.integers(len(keys)))]
                e = ext[k]
                sy = h / e[1]
                sw = float(np.clip(w / (0.5 * (e[0] + e[2])), 0.75 * sy, 1.45 * sy))
                add(k, x, y, z, float(rng.uniform(0, 360)), (sw, sy, sw))
            for x, y, z, h, w in d.shrubs:                          # a crown alone: the stem is under the paving
                k = keys[int(rng.integers(len(keys)))]
                e = ext[k]
                sy = h / (0.7 * e[1])
                sw = w / (0.5 * (e[0] + e[2]))
                add(k, x, y - 0.3 * e[1] * sy, z, float(rng.uniform(0, 360)), (sw, sy, sw))
            moorings += [(b, m) for m in d.moorings]
            for kind, x, y, z, h, sc in d.props:
                # A modelled lamp has some 10,000 triangles: past 45 m the dressing's own plain one does.
                far = kind == "lamp" and plain is not None and math.hypot(x, z) > 45.0
                add("continuity_lamp_far" if far else f"urban_{kind}", x, y, z, h, (sc, sc, sc), physics_mesh="urban_bench_physics" if kind == "bench" else "")
            counts["modules"] += len(d.modules)
            counts["trees"] += len(d.trees)
            counts["props"] += len(d.props)
        if plain is not None:
            context.add_mesh("continuity_lamp_far", plain)
        terrain = next(o for o in scene.objects if o.mesh == ContextKey.TERRAIN_MESH)
        for k, parts in sheets.items():
            mat, rate = stone[k]
            uv = np.concatenate([p.visual.uv for p in parts])
            tile = {"cobbles": 1.5, "flagstones": 4.0, "road": 6.0, "back": 3.0}[k]
            tm = trimesh.util.concatenate([trimesh.Trimesh(p.vertices, p.faces, process=False) for p in parts])
            tm.visual = trimesh.visual.TextureVisuals(uv=uv * tile * rate, material=mat)
            key = f"continuity_{k}"
            context.add_mesh(key, Mesh(tm))
            o = Object3D.mesh(key, *(float(terrain.position[a]) for a in "xyz"))
            o.name, o.rotation = key, dict(terrain.rotation)
            scene.add_object(o)
        self._modules(context, left, sz, water_y)
        self._ground(context, scene, left, right, sz, water_y, rays, rec)
        hints = self._hints(sz, left, water_y)
        # boats and trees as photographed
        boats = [m for b in reading["boats"] if (m := lay.moored(b, rays, water_y, cfg.reach_m)) is not None and not m.update(box=b["box"])]
        have = self._boat_library(context)
        models = anc.assign(boats, have, cfg.max_new_boats, budget, self.output / "boats.json", photo=photo, log=self.log_info)
        models = self._neighbours(context, models)
        rec["boat_models"] = models
        for i, (b, model) in enumerate(zip(boats, models)):
            hints.update(self._boat(context, add, b, model, boats, left, right, water_y, bobs, rng, i))
        # More boats lie moored along the built banks, of the models there are (not new ones), neighbours unlike.
        pool = [m for m in dict.fromkeys(models) if not m.startswith("new_")] or list(have)
        extra = []
        for j, (bank, (x, z, head, at)) in enumerate(moorings):
            if not pool:
                break
            key = pool[j % len(pool)]
            e = np.asarray(context.mesh(key).mesh.extents, float)
            L = float(np.clip(max(e[0], e[2]), 12.0, 38.0))
            h = math.radians(head)
            extra.append(dict(x=x, z=z, length=L, height=float(e[1]), dir=[math.sin(h), math.cos(h)], what="", near_m=float(math.hypot(x, z)), box=None))
            self._boat(context, add, extra[-1], self._neighbours(context, [key, key])[1] if j % 2 else key, extra, left, right, water_y, bobs, rng, len(boats) + j)
        rec["moored_along"] = len(extra)
        for i, t in enumerate(reading["trees"]):
            hints.update(self._tree(context, scene, add, t, i, left, right, rays))
        rec["banks"] = dict(counts, boats=len(boats), trees_apart=len(reading["trees"]), length_m={b.side: round(float(b.s[-1])) for b in (left, right)},
                            photographed_m={b.side: int(b.photo.sum()) for b in (left, right)})
        return hints

    def _boat_library(self, context) -> dict:
        """The boat models there are to choose from: the scene's own (Object Modelling) and those an earlier run of this
        stage made (`parts_from`), each {"what", "image"}. An earlier run's boats are carried into this one."""
        out = {}
        om = self.output.parent / "Object Modelling"
        told = json.loads((om / "briefs.json").read_text()) if (om / "briefs.json").is_file() else {}
        for k, v in told.items():
            if re.match(r"category_mesh_(boat|ship|barge)", k) and context.mesh(k) is not None:
                out[k] = {"what": v["what"], "image": str(om / "work" / k / "after.png"),
                          "variants": 1 + sum(context.mesh(f"{k}{s}{j}") is not None for s in ("_hue", "_v") for j in range(6))}
        prior = prior_models(self.config.parts_from)
        if prior is None:
            return out
        import shutil
        from pipeline.object_modelling import glb
        from scene.mesh import Mesh
        rows = json.loads((prior / "record.json").read_text()).get("objects") or []
        mine = self.output / "models"
        for r in rows:
            if not (r.get("kept") and str(r["id"]).startswith("module_boat_")):
                continue
            what = re.search(r"A moored boat of the photograph: (.*?)\. The picture's depth", str((r.get("spec") or {}).get("facts") or ""))
            for key in r.get("keys") or [r["id"]]:
                src = prior / "native" / f"{key}.glb"
                if not src.is_file() or (key != r["id"] and key in out):
                    continue
                for sub in ("native", "collision"):
                    if (prior / sub / f"{key}.glb").is_file():
                        (mine / sub).mkdir(parents=True, exist_ok=True)
                        shutil.copy(prior / sub / f"{key}.glb", mine / sub / f"{key}.glb")
                m = glb.single(mine / "native" / f"{key}.glb")
                context.add_mesh(key, m)
                col = mine / "collision" / f"{key}.glb"
                context.add_mesh(f"{key}_physics", glb.single(col, 64) if col.is_file() else Mesh(m.mesh.convex_hull))
                if key == r["id"]:
                    out[key] = {"what": what.group(1) if what else "a moored boat", "image": str(prior / "work" / r["id"] / "after.png")}
        return out

    @staticmethod
    def _neighbours(context, models: list) -> list:
        """Two neighbours that share a model take two of its variants: the scene's colour variants of it (<key>_hue<n>,
        <key>_v<n>), or for a new one the further seeds of its program (new_<i>_v<n>)."""
        out, n = [], {}
        for i, m in enumerate(models):
            if i and models[i - 1] == m:
                n[m] = n.get(m, 0) + 1
                if m.startswith("new_"):
                    m = f"{m}_v{n[m]}"
                else:
                    alt = [k for k in (f"{m}_hue{j}" for j in range(4)) if context.mesh(k) is not None] + [k for k in (f"{m}_v{j}" for j in range(1, 4)) if context.mesh(k) is not None]
                    m = alt[(n[m] - 1) % len(alt)] if alt else m
            out.append(m)
        return out

    @staticmethod
    def _leafy(photo, rays, b):
        """For each metre of bank, how much of its retaining wall the photograph has behind leaves."""
        from pipeline.scene_continuity.grade import foliage
        leaves = foliage(np.asarray(photo, np.float32) / 255.0)
        Q, t = b.P + b.N * (b.width - 1.0)[:, None], np.linspace(0.25, 1.0, 10)[None]
        x, y = rays.picture(Q[:, :1], b.low[:, None] + t * (b.up - b.low)[:, None], Q[:, 1:])
        ok = (x > 0) & (x < 1) & (y > 0) & (y < 1) & b.photo[:, None]
        H, W = leaves.shape
        at = leaves[np.clip((y * H).astype(int), 0, H - 1), np.clip((np.broadcast_to(x, y.shape) * W).astype(int), 0, W - 1)]
        return np.where(ok.all(axis=1), at.mean(axis=1), 0.0)

    @staticmethod
    def model_groups(scene) -> dict:
        """Every built model a photograph could show, by its base key: name -> (keys, leafy, (least, most) change).
        Trees and bushes are measured on photographed leaves, the rest on what is not leaves. Flowers and other small
        plants are left out: their copies are scattered where the photograph's own are not, so the pixels under them
        are mostly leaves and ground, and their colours are their species' (Species Assets, Object Modelling). Cut-outs
        and shells that wear the photograph themselves, terrain and water are left out too."""
        from pipeline.object_modelling.selection import ENV, base_key, class_of
        groups: dict = {}
        for o in scene.objects:
            k = o.mesh or ""
            if not k or o.name in ENV or str(o.name).startswith("formation") or k.startswith("structure_") or "_card" in k or getattr(o, "unlit", False):
                continue
            cls = class_of(k, o.name)
            if any(w in cls for w in ("flower", "plant", "reed", "grass")):
                continue
            leafy = any(w in cls for w in ("tree", "bush", "shrub", "palm", "fern", "conifer"))
            # Stone and hulls as far as leaves: a sunlit model of a rock the photograph has in its own shadow
            # (Shark Fin's stack, backlit at dusk) stood out pale pink at the 0.6 floor.
            g = groups.setdefault(base_key(k), (set(), leafy, (0.35, 2.5) if leafy else (0.35, 2.0)))
            g[0].add(k)
        return groups

    def _colours_only(self, context, rec) -> bool:
        """No banks to build: the built models take the photograph's colours (grade.py). False: nothing to do."""
        scene, photo = context.input_scene(ContextKey.SCENE), context.input_image(ContextKey.INPUT)
        light = getattr(scene, "lighting", None)
        if self.output is None or scene is None or photo is None or light is None or getattr(light, "fit", None) is None:
            return False
        groups = self.model_groups(scene)
        if not groups:
            return False
        self._grade(context, scene, photo.image.convert("RGB"), rec, groups, vary=False)
        context.add_scene(ContextKey.SCENE, scene)
        rec["mode"] = "colours"
        self.log_info(f"Scene Continuity: no banks to build; the colours of {len(rec.get('grade') or {})} of {len(groups)} model(s) held to the photograph's")
        return True

    def _grade(self, context, scene, photo, rec, groups=None, vary=True):
        """Trees and stone take the photograph's colours (grade.py); groups: as model_groups gives, else the banks'."""
        from pipeline.scene_continuity import grade
        run = getattr(context, "loaded_from", None) or self.output.parent
        context.add_scene(ContextKey.SCENE, scene)
        context.save(path=run)                                       # render-scene reads the run from disk
        fit = scene.lighting.fit
        keys = {o.mesh for o in scene.objects if o.mesh}
        trees = {k for k in keys if k.startswith("category_mesh_tree")}
        apart = {k for k in keys if k.startswith("module_tree_")}
        leaf, stone = (0.35, 2.5), (0.8, 1.25)
        if groups is None:
            groups = {"trees": (trees, True, leaf), "stone": ({lay.QUAY, lay.WALL}, False, stone), **{k: ({k}, True, leaf) for k in apart}}
        p = grade.photo_view(Path(run), json.loads(json.dumps(scene.encode(), default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))), self.output / "build" / "grade")
        img = np.asarray(photo.resize(p["ids"].shape[::-1]), np.float32) / 255.0
        skipped: dict = {}
        got = grade.gains(img, p, groups, fit.get("object_gains") or {}, float(fit.get("object_gain") or 1.0), skipped=skipped)
        rec["grade"] = got
        for name, raw in skipped.items():
            self.log_info(f"  colour of {name} left as it is: the photograph under it asks x{raw}, past both limits (another thing's colour)")
        varied = vary
        for name, g in got.items():
            members = groups[name][0]
            # One tree model is a little darker, another more olive or bluer; none brighter than the photograph's leaves.
            vary = np.random.default_rng(self.config.seed + 5)
            tint = {k: np.clip(np.array(g["gain"]) * (vary.uniform(0.68, 1.0) * np.array([vary.uniform(0.85, 1.06), 1.0, vary.uniform(0.9, 1.45)]) if name == "trees" and varied else 1.0), 0.05, 4.0)
                    for k in sorted(members)}
            fit["object_gains"] = dict(fit.get("object_gains") or {}, **{k: [round(float(v), 3) for v in t] for k, t in tint.items()})
            self.log_info(f"  colour of {name}: x{g['gain']} on {g['n_px']} px (photograph {g['photo']}, built {g['built']} -> {g['after']})")

    def _colour_grade(self, context, rec) -> None:
        """The scene's colour as a whole held to the photograph's: one matrix on every lit surface (grade.fit_grade,
        docs/viewer/lighting.glsl if_grade), fitted on the photo view as it now stands, every model built and graded.
        Any grade an earlier run left is taken off first, so a replay fits the same thing."""
        from PIL import Image
        from pipeline.scene_continuity import grade
        scene, photo = context.input_scene(ContextKey.SCENE), context.input_image(ContextKey.INPUT)
        light = getattr(scene, "lighting", None) if scene is not None else None
        if self.output is None or photo is None or light is None or getattr(light, "fit", None) is None:
            return
        light.fit.pop("grade", None)
        run = getattr(context, "loaded_from", None) or self.output.parent
        context.add_scene(ContextKey.SCENE, scene)
        context.save(path=run)
        out = self.output / "build" / "colour_grade"
        p = grade.photo_view(Path(run), json.loads(json.dumps(scene.encode(), default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v))), out, timeout=2400)
        h, w = p["ids"].shape
        passes = {t: np.load(out / f"photo_pass_{t}.npy").astype(np.float32) for t in ("sun", "amb", "unlit")}
        size = lambda a: a if a.shape[:2] == (h, w) else np.asarray(Image.fromarray(np.clip(a * 255, 0, 255).astype(np.uint8)).resize((w, h)), np.float32) / 255.0  # noqa: E731
        lit = (np.abs(size(passes["sun"]) - size(passes["unlit"])) + np.abs(size(passes["amb"]) - size(passes["unlit"]))).sum(-1) > 2e-3
        img = np.asarray(photo.image.convert("RGB").resize((w, h)), np.float32) / 255.0
        g = grade.fit_grade(img, p["built"], lit, p["ids"])
        rec["colour_grade"] = g
        if g.get("used"):
            light.fit["grade"] = {"matrix": g["matrix"], "distance_before": g["dist_before"], "distance_after": g["dist_after"]}
        context.add_scene(ContextKey.SCENE, scene)
        self.log_info(f"Scene Continuity: colour grade {'applied' if g.get('used') else 'not applied'} ({g.get('why')}; "
                      f"{g.get('n_px')} lit px, models {g.get('model_share')}, luminance x{g.get('lum')}, colour x{g.get('chroma')}"
                      + (f", held back {g['held_back']}" if g.get("held_back") else "") + ")")

    @staticmethod
    def _formation_in_the_way(context, key, left, right, sz) -> bool:
        m = context.mesh(key)
        if m is None:
            return False
        V = np.asarray(m.mesh.vertices)[::5]
        hit = lay.river_mask(left, right, V[:, 0], V[:, 2])
        for b in (left, right):
            hit = hit | lay.band(b, sz, V[:, 0], V[:, 2])[0]
        return bool(hit.mean() > 0.05)

    def _modules(self, context, b, sz, water_y):
        """Plain stand-ins for the modules, the size the models will have, in the dressing's own stone."""
        stone = context.mesh("urban_quaywall") or context.mesh("urban_ashlar")
        face = next((m for k in ("urban_facade_0_6", "urban_facade_1_6", "urban_facade_2_6", "urban_facade_0_5", "urban_facade_1_5", "urban_facade_2_5", "urban_ashlar")
                     if (m := context.mesh(k)) is not None))
        h_q = float(np.median(b.low)) + 0.12 - (water_y - 0.6)
        parts = {lay.QUAY: ((-sz.quay_len / 2, 0, -(sz.quay_t - 0.1)), (sz.quay_len / 2, h_q, 0.1), stone, None),
                 lay.WALL: ((-sz.wall_len / 2, 0, -(sz.wall_t - 0.2)), (sz.wall_len / 2, lay.wall_height(b, sz), 0.2), stone, None)}
        for v in [""] + [f"_v{i}" for i in range(1, sz.house_variants)]:
            parts[lay.HOUSE + v] = ((-sz.house_len / 2, 0, -sz.house_depth), (sz.house_len / 2, sz.house_h, 0.7), face, (1.0, 1.0))
        for key, (lo, hi, m, front) in parts.items():
            box = box_mesh(lo, hi, m.mesh.visual.material, 1.0 / max(uv_per_metre(m.mesh), 1e-3), front)
            context.add_mesh(key, box)
            context.add_mesh(f"{key}_physics", box)

    def _ground(self, context, scene, left, right, sz, water_y, rays, rec):
        """The terrain lowered under the new banks, water where it was missing, the photographed shells outside the picture taken away."""
        import trimesh
        from pipeline.terrain.water_photo import water_photo_uv
        from scene.mesh import Mesh
        for key in (ContextKey.TERRAIN_MESH, ContextKey.TERRAIN_PHYSICS_MESH):
            m = context.mesh(key)
            if m is not None:
                m = copy.deepcopy(m)
                m.mesh.vertices = lay.trim(np.asarray(m.mesh.vertices), left, right, sz, water_y)
                context.add_mesh(key, m)
        w = copy.deepcopy(context.mesh(ContextKey.WATER_MESH))
        V, F = lay.add_water(np.asarray(w.mesh.vertices), left, right, float(np.median(np.asarray(w.mesh.vertices)[:, 1])))
        if len(F) and w.extra_uv is not None:
            V, F, uv = water_photo_uv(V, F)
            n = len(w.mesh.vertices)
            tm = trimesh.Trimesh(np.concatenate([w.mesh.vertices, V]), np.concatenate([w.mesh.faces, np.asarray(F) + n]), process=False,
                                 vertex_normals=np.tile([[0.0, 1.0, 0.0]], (n + len(V), 1)), visual=trimesh.visual.TextureVisuals(material=w.mesh.visual.material))
            w.mesh, w.extra_uv = tm, np.concatenate([w.extra_uv, uv])
            context.add_mesh(ContextKey.WATER_MESH, w)
        rec["water_added_m2"] = int(2 * len(F))
        rec["shell_faces_dropped"] = {}
        for o in list(scene.objects):
            if o.name not in ("treeline", "backdrop"):
                continue
            m = context.mesh(o.mesh)
            # The curtain of photographed trees stood in for the trees that are now built: it stays where the river runs
            # out between the two banks. The far shell stays within the picture, sinking behind the built skyline toward
            # the picture's sides instead of ending there.
            if o.name == "treeline":
                drop = ~lay.between_ends(m.mesh, left, right, 0.45 * self.config.reach_m)
            else:
                drop = lay.outside_faces(m.mesh, rays.h / 2 + 1.0)
            rec["shell_faces_dropped"][o.name] = f"{int(drop.sum())} of {len(drop)}"
            if drop.all():
                scene.objects.remove(o)
            elif drop.any():
                m = copy.deepcopy(m)
                m.mesh.update_faces(~drop)
                m.mesh.remove_unreferenced_vertices()
                if o.name == "backdrop":
                    m.mesh.vertices = lay.sink(np.asarray(m.mesh.vertices), rays.h / 2, float(max(left.up.max(), right.up.max())))
                context.add_mesh(o.mesh, m)

    def _boat(self, context, add, b, model, boats, left, right, water_y, bobs, rng, i) -> dict:
        """One moored boat at its photographed place; a hint when it is the one its model is made after."""
        bob = copy.deepcopy(bobs[i % len(bobs)]) if bobs else {"heaveM": 0.04, "rollDeg": 0.8, "pitchDeg": 0.4, "periodS": 3.0, "phase": 0.0}
        bob["phase"] = float(rng.uniform(0, 6.28))
        motion = {"type": "floating_moored", "bob": bob, "why": "moored at the bank, as photographed"}
        dx, dz = b["dir"]
        mid = np.array([b["x"], b["z"]])
        bank = min((left, right), key=lambda k: float(np.min(np.linalg.norm(k.P - mid, axis=1))))
        n = bank.N[int(np.argmin(np.linalg.norm(bank.P - mid, axis=1)))]
        new = model.startswith("new_")
        src = boats[int(model[4:].split("_v")[0])] if new else None
        key = boat_key(src["what"]) + ("_v" + model.split("_v")[1] if "_v" in model[4:] else "") if new else model
        if new and context.mesh(key) is None:
            L, B, H = src["length"], src["length"] / 5.5, src["height"]
            m = (context.mesh("urban_quaywall") or context.mesh("urban_ashlar")).mesh.visual.material
            draft = 0.12 * H
            box = box_mesh((-L / 2, -draft, -B / 2), (L / 2, H, B / 2), m)
            context.add_mesh(key, box)
            context.add_mesh(f"{key}_physics", box)
        e = np.asarray(context.mesh(key).mesh.extents, float)
        along = 0 if e[0] >= e[2] else 2
        k = b["length"] / e[along]
        half = 0.5 * e[2 - along] * k
        p = mid + n * half                                           # the photographed waterline is the hull's side nearer the river
        edge = float(np.min(np.linalg.norm(bank.P - p, axis=1))) * float(np.sign((p - bank.P[int(np.argmin(np.linalg.norm(bank.P - p, axis=1)))]) @ n) or -1)
        p = p - n * max(edge + half + 0.15, 0.0)                     # never into the wall
        head = math.degrees(math.atan2(dx, dz)) - (90.0 if along == 0 else 0.0)
        head += 180.0 if rng.random() < 0.5 and not new else 0.0
        lo = float(context.mesh(key).mesh.bounds[0][1])
        add(key, p[0], water_y - (0.0 if new else lo * k + 0.1 * e[1] * k), p[1], head, (k, k, k), physics_mesh=f"{key}_physics", motion=motion, agent={"who": RECORD, "class": "boat"})
        if not new or src is not b or key != boat_key(b["what"]):
            return {}
        return {key: {"fixed_size": True, "photo_box": b["box"],
                      "text": f"A moored boat of the photograph: {b['what']}. The picture's depth is foreshortened, so it is built at about {b['length'] / 32:.2f} of a real one's size (a river barge "
                              f"is some 32 m long): make doors, windows and rails that much smaller than usual too, so that it looks like the full-size vessel seen from afar."}}

    def _tree(self, context, scene, add, t, i, left, right, rays) -> dict:
        """A tree that stands apart, on the low quay where the picture has it."""
        x0, y0, x1, y1 = t["box"]
        lon = math.radians(float(rays.angles(0.5 * (x0 + x1), 0.5)[0]))
        ray = np.array([math.sin(lon), math.cos(lon)])
        bank = left if lon < 0 else right
        j = int(np.argmin(np.where(bank.photo, np.abs(np.arctan2(bank.P[:, 0], bank.P[:, 1]) - lon), 9.0)))
        q = bank.P[j] + bank.N[j] * min(4.0, 0.5 * bank.width[j])
        r = float(np.hypot(*q))
        q = ray * r
        top = float(rays.height([[0.0, y0], [1.0, y0]], q[0], q[1]))
        h = float(np.clip(top - bank.low[j], 2.5, 25.0))
        w = 2 * r * math.tan(math.radians(0.5 * (x1 - x0) * rays.h))
        word = re.sub(r"[^a-z]+", "_", t["kind"].lower()).strip("_") or "tree"
        key = f"module_tree_{word}"
        new = context.mesh(key) is None
        if new:
            from scene.mesh import Mesh
            src = next(o.mesh for o in scene.objects if re.match(r"category_mesh_tree", o.mesh or ""))
            m = copy.deepcopy(context.mesh(src))
            e = np.asarray(m.mesh.extents, float)
            m.mesh.apply_scale([w / e[0], h / e[1], w / e[2]])
            if m.skin_bone_heights:
                m.skin_bone_heights = [v * h / e[1] for v in m.skin_bone_heights]
            context.add_mesh(key, m)
            context.add_mesh(f"{key}_physics", Mesh(m.mesh.convex_hull))
            veg = (scene.motion or {}).get("vegetation")
            if veg:
                like = next(iter(veg.values()))
                like = next((v for v in veg.values() if word.split("_")[-1] in str(v.get("stiffness"))), like)
                veg[key] = dict(like, heightM=round(h, 2))
        e = np.asarray(context.mesh(key).mesh.extents, float)
        add(key, q[0], float(bank.low[j]) + 0.1, q[1], 0.0 if new else 137.0 * i, (w / (0.5 * (e[0] + e[2])), h / e[1], w / (0.5 * (e[0] + e[2]))), agent={"who": RECORD, "class": "tree"})
        return {key: {"fixed_size": True, "stand_in": True, "photo_box": t["box"], "text": f"A {t['kind']} that stands by itself at the water in the photograph. It is built smaller than life because the picture's depth is "
                      f"foreshortened; its crown, hanging twigs and leaves are that much finer too. Nobody comes nearer than some 60 m: what counts is its outline (uneven, with separate masses of foliage, gaps of sky and a glimpse of trunk and limbs, no smooth dome), its light and dark parts and its colour in the photograph, bright where the sun falls."}} if new else {}

    @staticmethod
    def _hints(sz, b, water_y) -> dict:
        h_q = float(np.median(b.low)) + 0.12 - (water_y - 0.6)
        end = ("z up, origin at the bottom in the middle of the footprint. The face people see is on the -y side (toward the river). Copies stand end to end along x without a gap, so it must be cut "
               "off square exactly at x = {0:.2f} and x = {1:.2f}, full thickness and height there, with courses that meet those of the next copy: no post, pier, gap or bevel at the ends.")
        return {lay.QUAY: {"fixed_size": True, "model": NEAR, "frame": end.format(-sz.quay_len / 2, sz.quay_len / 2),
                           "text": f"One {sz.quay_len:g} m length of the river quay's wall, repeated along both banks. The water stands 0.6 m above its bottom: dark, wet and green there, a tide line above it. "
                                   f"Large squared blocks in level courses, some chipped, stained and patched. Joints are tight, 1 to 2 cm, filled with mortar a little darker than the stone: from a few metres the wall reads as one pale surface with fine lines, never as dark outlines round bricks. None of it a pattern the eye picks out at every repeat; on top a coping of long "
                                   f"dressed slabs that juts 0.1 m over the face and is {sz.quay_t:g} m deep (the paving begins behind it). One iron mooring ring. The whole is {h_q:.1f} m high."},
                lay.WALL: {"fixed_size": True, "model": NEAR, "frame": end.format(-sz.wall_len / 2, sz.wall_len / 2),
                           "text": f"One {sz.wall_len:g} m length of the tall retaining wall between the low quay and the street above, repeated along both banks, {lay.wall_height(b, sz):.1f} m high in all, its top {sz.parapet:g} m the street's parapet. "
                                   "A slightly battered face of squared stone in level courses, no plinth (the paving may cover its lowest half metre), a projecting string course at street level, the parapet above it with a rounded "
                                   "coping; streaks of rain below the string course, darker at the foot, a little moss and a few slightly paler repaired stones, one small drain outlet. Joints are tight, 1 to 2 cm, filled with mortar a little darker than the stone: from a few metres the wall reads as one pale surface with fine lines, never as dark outlines round bricks. Nothing as regular as a checkerboard: block lengths vary."},
                lay.HOUSE: {"fixed_size": True, "frame": end.format(-sz.house_len / 2, sz.house_len / 2) + f" The street front stands at about y = {-(sz.house_depth + 0.7) / 2 + 0.7:.2f}; balconies and cornices may jut 0.7 m before it.",
                            "text": f"One street front, {sz.house_len:g} m wide (three window bays), of the terrace of town houses that lines the street behind the quay: the ordinary house of this place and period. "
                                    "It is a whole narrow building: ground floor with shop fronts and a door under a string course, the storeys above with tall windows set 0.25 m deep in real reveals, frames, shutters or "
                                    "surrounds as usual here, balconies with thin iron railings (cut-out cards) on the storeys that have them, a cornice, and the roof with dormers and chimneys. Sides and back are plain blank "
                                    "walls that the neighbours hide; flat roof behind the front slope. Windows: dark glass with a faint sky reflection and pale curtains in some, no bright blue. The storeys and the cornice must "
                                    "run through to both ends, because the next house stands there."}}
