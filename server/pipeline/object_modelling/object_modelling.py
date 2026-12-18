"""Object Modelling stage: the objects that matter most in view, modelled again by an agent.

After Scene Motion (the scene is final: every placement, the boats' courses) and before Scene Graph, so
that the graph, the physics blocks, the sounds and the bundle describe the new models. From the scene alone
(selection.py) it ranks what is one object by how much of the view its copies fill; an agent says what each
is (describe.py); for each, an agent writes a Blender program, looks at its renders beside the photograph
and reworks it (modeller.py, in sandbox.py); the result must have the real size and open (gate.py), and win a
blind comparison with the present model, else the present one stays.

A kept model takes the old one's key, place, size, ground line and facing, its sway rig when it is a plant
and its collision mesh when it had one. A railing drawn as one long sheet becomes panels end to end, all
with its key.

Reads:  SCENE, every placed mesh, the photograph and its camera, SCENE_PLAN (the place's name)
Writes: SCENE, <key> and <key>'s physics mesh for what was kept (one texture each, for the stages after it
        and render-scene); files: build.py. The bundle carries native/<key>.glb (export-web-scene.py).
Costs real money: at most `max_usd`, held by budget.py. A failure is a warning, never a failed run.
"""
from __future__ import annotations

import copy
import json
import uuid
from logging import Logger
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.pipeline_context import ContextKey, PipelineContext
from pipeline.pipeline_stage import PipelineStage, PipelineStageConfiguration


class ObjectModellingConfiguration(PipelineStageConfiguration):
    def __init__(self, name: str, device, torch_dtype: Any, log: Logger, keys=None, seed: int = 0, max_usd: float = 10.0, max_objects: int = 12,
                 per_object_usd: float = 2.0, far_object_usd: float = 0.7, near_model: str = "claude-opus-5-5", far_model: str = "claude-sonnet-5-5",
                 close_px: float = 350.0, min_px: float = 12.0, max_builds: int = 8, effort: str = "high", jobs: int = 4, max_variants: int = 4,
                 scene_triangles: int = 400000, only: Any = None, rework: Any = None, plan_only: bool = False, ledger: str = "", far_screen: float = 0.1,
                 far_ratio: float = 0.35):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        self.max_usd, self.ledger = float(max_usd), str(ledger or "")         # everything the ledger holds counts
        self.plan_only = bool(plan_only)                                      # choose and say so; spend nothing
        self.far_screen = float(far_screen)
        self.options = dict(max_objects=int(max_objects), per_object_usd=float(per_object_usd), far_usd=float(far_object_usd), builds=int(max_builds),
                            effort=str(effort), jobs=int(jobs), variants_max=int(max_variants), only=[only] if isinstance(only, str) else only, rework=[rework] if isinstance(rework, str) else rework, plan_only=self.plan_only,
                            close_px=float(close_px), min_px=float(min_px), scene_triangles=int(scene_triangles), near_model=str(near_model), far_model=str(far_model),
                            far_screen=float(far_screen), far_ratio=float(far_ratio))


def apply(context, scene, rec, out: Path) -> None:
    """The kept models of a record (build.model_scene, files in `out`) put in the scene and the context."""
    from pipeline.object_modelling import glb
    files = {k: f for o in rec["objects"] if o["kept"] for k, f in (o.get("files") or {}).items()}
    if not files:
        return
    fit = (scene.lighting.fit if scene.lighting is not None else None)
    n = {k: sum(1 for o in scene.objects if o.mesh == k) for k in files}
    shapes = {}
    for key in files:
        old = context.mesh(key)
        new = glb.single(out / "native" / f"{key}.glb")
        if old is not None and old.skin_bone_heights:           # the plant's sway rig, at the same shares of its height
            lo, hi = float(new.mesh.bounds[0][1]), float(new.mesh.bounds[1][1])
            new.skin_bone_heights = [lo + (hi - lo) * i / 3 for i in range(len(old.skin_bone_heights))]
            new.skin_bone_names = list(old.skin_bone_names)
        context.add_mesh(key, new)
        if fit is not None:                                     # a gain fitted to the old model's colours is not the new one's
            fit["object_gains"] = dict(fit.get("object_gains") or {}, **{key: [float(fit.get("object_gain") or 1.0)] * 3})
    objects = []
    for o in scene.objects:
        if o.mesh not in files:
            objects.append(o)
            continue
        f = out / "collision" / f"{o.mesh}.glb"
        if o.physics_mesh and o.physics_mesh not in shapes and f.is_file():
            shapes[o.physics_mesh] = glb.single(f, 64)
        if o.lods and n[o.mesh] * files[o.mesh]["triangles"] <= 600000:
            o.lods = []                                         # the far picture is of the old model
        if files[o.mesh].get("move"):                           # a hull made longer or shorter: its near end stays, its course goes with it
            x, _, z = files[o.mesh]["move"]
            o.position = dict(o.position, x=o.position["x"] - x, z=o.position["z"] + z)
            if (o.motion or {}).get("path"):
                o.motion = dict(o.motion, path=[[round(p[0] - x, 2), round(p[1] + z, 2)] for p in o.motion["path"]])
        run = next((rec["runs"][r["id"]] for r in rec["objects"] if r["id"] in (rec.get("runs") or {}) and o.mesh in r["keys"]), None)
        if run is None:
            objects.append(o)
            continue
        for p in run:
            q = copy.deepcopy(o)
            q.id = uuid.uuid4()
            q.position = dict(zip("xyz", map(float, p["position"])))
            q.rotation = {"x": 0.0, "y": float(p["yaw_deg"]), "z": 0.0}
            q.scale = {"x": float(p["scale_x"]), "y": 1.0, "z": 1.0}
            objects.append(q)
    for k, m in shapes.items():
        context.add_mesh(k, m)
    scene.objects = objects
    context.add_scene(ContextKey.SCENE, scene)


class ObjectModellingStage(PipelineStage):
    @classmethod
    def config_class(cls):
        return ObjectModellingConfiguration

    def run(self, context: PipelineContext) -> PipelineContext:
        cfg: ObjectModellingConfiguration = self.config
        task = self.create_progress(1)
        try:
            if self.output is None:
                self.log_info("Object Modelling: files are not saved in this run; nothing done")
                return context
            scene = context.input_scene(ContextKey.SCENE)
            image = context.input_image(ContextKey.INPUT)
            if scene is None or not scene.objects or image is None:
                self.log_info("Object Modelling: no scene or no photograph, nothing done")
                return context
            from pipeline.object_modelling.budget import Budget
            from pipeline.object_modelling.build import model_scene
            photo = image.image.convert("RGB")
            cam, eye = self._camera(context, scene)
            plan = context.input_object(ContextKey.SCENE_PLAN) or {}
            place = str((((plan.get("plan") or plan).get("place")) or {}).get("name") or "")
            budget = Budget(Path(cfg.ledger) if cfg.ledger else self.output / "spend.jsonl", cfg.max_usd)
            super().clean_up()
            species = context.input_object(ContextKey.SPECIES_MESHES) or None
            rec = model_scene(scene.encode(), context.input_mesh, photo, cam, eye, self.output, budget, place, log=self.log_info,
                              progress=lambda f: self.update_progress(task, 0.99 * f), species=species, **cfg.options)
            if not cfg.plan_only:
                apply(context, scene, rec, self.output)
                if cfg.far_screen > 0:                                # copies seen small draw a far version (lod.py)
                    from pipeline.object_modelling import lod
                    lod.for_scene(context, scene, self.output, [self.output], cfg.far_screen, cfg.options["far_ratio"], log=self.log_info)
                    context.add_scene(ContextKey.SCENE, scene)
                kept = [o["id"] for o in rec["objects"] if o["kept"]]
                self.log_info(f"Object Modelling: {len(kept)} of {len(rec['objects'])} object(s) replaced ({', '.join(kept) or 'none'}), ${rec['usd']:.2f}")
        except Exception as e:  # noqa: BLE001
            self.log_warning(f"Object Modelling: the scene stays as it was ({type(e).__name__}: {e})")
        finally:
            self.finish_progress(task)
        return context

    @staticmethod
    def _camera(context, scene):
        i = context.input_intrinsics(ContextKey.INTRINSICS)
        ext = scene.encode()["extrinsics"]
        R, t = np.array(ext["rotation"], float).reshape(3, 3), np.array(ext["translation"], float).ravel()
        p = np.radians(float(scene.capture_pitch_deg or 0.0))
        R = R @ np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
        return (None if i is None else (R, t, i.fx, i.fy, i.px, i.py, i.width, i.height)), t

    def has_expected_output(self, context: PipelineContext) -> bool:
        return self.output is not None and (self.output / "record.json").is_file()

    def contribute_report(self, context: PipelineContext):
        from pipeline.report.report_section import ReportSection
        f = self.output / "record.json" if self.output is not None else None
        if f is None or not f.is_file():
            return None
        rec = json.loads(f.read_text())
        return ReportSection(stage_name=self.name, title="Object Modelling", body="Objects modelled again by an agent in Blender; each had to beat the model it replaces in a blind comparison.",
                             stats={o["id"]: ("kept: " if o["kept"] else "not kept: ") + str(o["why"]) for o in rec["objects"]})
