"""Scene Review stage: an agent looks at the finished scene as a visitor would, names gross faults and fixes what it can.

Any scene: after the stages that place and model things (Object Modelling, Scene Continuity) and before Scene Graph,
so that the graph, the physics and the bundle describe the fixed scene. The scene is rendered from the photograph's
place and round it (scripts/render-scene.py --ids); the placed things each view shows carry numbered labels. A judge
sees the photograph and the views and lists the gross faults: a thing floating or sunk, one the wrong way round,
far too big or small, broken; each with one of the remedies review.FIXES or none. The remedies are applied, the
changed views rendered again and shown to the judge beside the earlier ones in a blind order: the round stands
only if the views are no worse. At most `rounds` rounds and `max_usd`; it stops when the judge finds nothing to fix.
Faults no remedy here can fix are kept in review.json as what to do next.

Reads:  SCENE, the meshes, the photograph, TERRAIN_MESH and WATER_MESH (where things are set down)
Writes: SCENE (objects moved, turned, resized or taken away); files: review.json, round_<n>/ (views, labels, verdicts)
Costs real money: about $0.1-0.3 a round. A failure is a warning; the scene stays as it was.
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from logging import Logger
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.pipeline_context import ContextKey, PipelineContext
from pipeline.pipeline_stage import PipelineStage, PipelineStageConfiguration
from pipeline.scene_review import review as rv

ROOT = Path(__file__).resolve().parents[3]
RECORD = "scene_review"
FAULT_SCHEMA = {"type": "object", "required": ["faults", "score"], "properties": {
    "score": {"type": "number", "description": "0-10 for the whole scene as a real place continuous with the photograph"},
    "faults": {"type": "array", "items": {"type": "object", "required": ["view", "label", "fault", "fix", "note"], "properties": {
        "view": {"type": "string"}, "label": {"type": "integer", "description": "the yellow number on the thing; 0 when it has none"},
        "fault": {"type": "string", "enum": rv.FAULTS}, "fix": {"type": "string", "enum": list(rv.FIXES)},
        "all_copies": {"type": "boolean", "description": "every copy of this model has the fault, not only this one"},
        "note": {"type": "string", "description": "what is wrong, and when nothing here can fix it, what would"}}}}}}
CHECK_SCHEMA = {"type": "object", "required": ["views"], "properties": {"views": {"type": "array", "items": {
    "type": "object", "required": ["view", "better", "why"], "properties": {
        "view": {"type": "string"}, "better": {"type": "string", "enum": ["A", "B", "same"]}, "why": {"type": "string"}}}}}}


class SceneReviewConfiguration(PipelineStageConfiguration):
    def __init__(self, name: str, device, torch_dtype: Any, log: Logger, keys=None, seed: int = 0, max_usd: float = 1.0, rounds: int = 2,
                 views: Any = None, width: int = 1100, model: str = "claude-opus-5-5", max_fixes: int = 12, ledger: str = ""):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        self.max_usd, self.rounds, self.width, self.model, self.max_fixes = float(max_usd), int(rounds), int(width), str(model), int(max_fixes)
        self.views = [str(v) for v in (views or ["photo", "orbit:40", "orbit:-40", "orbit:90", "orbit:-90", "orbit:180"])]
        self.ledger = str(ledger or "")


class SceneReviewStage(PipelineStage):
    @classmethod
    def config_class(cls):
        return SceneReviewConfiguration

    def has_expected_output(self, context: PipelineContext) -> bool:
        return context.object(RECORD) is not None

    def run(self, context: PipelineContext) -> PipelineContext:
        task = self.create_progress(1)
        rec = {"version": 1, "rounds": [], "todo": []}
        try:
            self._run(context, rec)
        except Exception as e:  # noqa: BLE001
            import traceback
            self.log_warning(f"Scene Review: the scene stays as it was ({type(e).__name__}: {e})\n{traceback.format_exc()}")
            rec["why"] = f"{type(e).__name__}: {e}"
        finally:
            self.finish_progress(task)
        if self.output is not None:
            (self.output / "review.json").write_text(json.dumps(rec, indent=1, default=str))
        context.add_object(RECORD, rec)
        return context

    # ── seeing ───────────────────────────────────────────────────────────────
    def _render(self, context, scene, out: Path) -> dict:
        """{view: (image, marks)}: the scene drawn from the photograph's place, each view with its labels."""
        from PIL import Image
        run = getattr(context, "loaded_from", None) or self.output.parent
        out.mkdir(parents=True, exist_ok=True)
        sc = out / "scene.json"
        sc.write_text(json.dumps(scene.encode(), default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))
        cmd = [sys.executable, str(ROOT / "scripts" / "render-scene.py"), str(run), "--out", str(out), "--views", ",".join(self.config.views),
               "--width", str(self.config.width), "--ids", "--no-grass", "--scene", str(sc)]
        res = subprocess.run(cmd, cwd=str(ROOT / "server"), capture_output=True, text=True, timeout=1800, env=dict({"PYOPENGL_PLATFORM": "egl"}, **os.environ))
        if res.returncode != 0:
            raise RuntimeError("render failed: " + (res.stderr or res.stdout)[-600:])
        bounds = self._bounds(context)
        got = {}
        for i, v in enumerate(self.config.views):
            name = f"orbit_{i:04d}" if v.startswith("orbit:") else v
            if not (out / f"{name}.png").is_file() or not (out / f"{name}_camera.json").is_file():
                continue
            img = Image.open(out / f"{name}.png").convert("RGB")
            marks = rv.labels(scene.objects, bounds, json.loads((out / f"{name}_camera.json").read_text()), np.load(out / f"{name}_object_ids.npy"),
                              json.loads((out / f"{name}_object_ids.json").read_text()))
            rv.draw(img, marks).save(out / f"{name}_labels.jpg", quality=88)
            got[v] = (img, marks)
        return got

    @staticmethod
    def _bounds(context):
        memo = {}

        def b(key):
            if key not in memo:
                m = context.mesh(key) if key else None
                memo[key] = None if m is None else tuple(np.asarray(m.mesh.bounds, float))
            return memo[key]
        return b

    @staticmethod
    def _name(v: str) -> str:
        return "the photograph's own view" if v == "photo" else f"the visitor turned {float(v.split(':')[1]):+.0f} degrees from it, same place"

    # ── judging ──────────────────────────────────────────────────────────────
    def _ask(self, budget, con, schema, what):
        import anthropic
        from pipeline.scene_plan.client import resolve_anthropic_key
        client = anthropic.Anthropic(api_key=resolve_anthropic_key(), timeout=600, max_retries=1)
        rid = budget.reserve(what, 0.4)
        m = None
        try:
            m = client.messages.create(model=self.config.model, max_tokens=6000, messages=[{"role": "user", "content": con + [{"type": "text", "text": "Call the tool."}]}],
                                       tools=[{"name": "record", "description": "Record the answer.", "input_schema": schema}])
        finally:
            budget.settle(rid, what, self.config.model, m.usage if m is not None else None)
        return next((b.input for b in m.content if b.type == "tool_use"), None) or {}

    def _faults(self, budget, photo, seen: dict, scene) -> dict:
        from pipeline.object_modelling.modeller import _jpeg
        con = [{"type": "text", "text": "The photograph a 3D scene was built from. The visitor stands where it was taken and can look all round:"}, _jpeg(photo, 1100)]
        for v, (img, marks) in seen.items():
            con += [{"type": "text", "text": f"View {v}: {self._name(v)}. Yellow numbers mark placed things: "
                     + ", ".join(f"{lab} {scene.objects[n].mesh}" for lab, n, _, _ in marks)}, _jpeg(rv.draw(img, marks), 1100)]
        con.append({"type": "text", "text": (
            "Review the built scene as a demanding game-art director would, view by view. First the gross faults a visitor sees at once: a thing floating in the air or "
            "sunk into the ground or the water, one facing the wrong way (a boat's stern to the quay, a bench facing a wall), one far too big or too small for what it is, "
            "a broken model, something that should not be there. For each, give the view, the label of the thing (0 when it has none), the fault and the remedy: "
            + "; ".join(f"{k}: {v}" for k, v in rv.FIXES.items())
            + ". Then, with fix none, the other things that most give the scene away as built (repeats the eye picks out, rows too regular, a seam or edge, water "
            "that ends against a wall, colours or light unlike the photograph's, something the photograph has that is missing), each with a note on what would fix it: "
            "at least the three worst. Turn round only what is plainly the wrong way; when unsure, leave it.")})
        return self._ask(budget, con, FAULT_SCHEMA, "review:faults")

    def _check(self, budget, photo, before: dict, after: dict) -> dict:
        """{view: "before" | "after" | "same"} from a blind comparison."""
        from pipeline.object_modelling.modeller import _jpeg
        con = [{"type": "text", "text": "The photograph a 3D scene was built from:"}, _jpeg(photo, 900)]
        order = {}
        for v in after:
            o = ["before", "after"]
            random.Random(f"{v}{self.config.seed}").shuffle(o)
            order[v] = dict(zip("AB", o))
            con.append({"type": "text", "text": f"View {v}, two versions of the scene:"})
            for lab, which in order[v].items():
                con += [{"type": "text", "text": f"{lab}:"}, _jpeg((before if which == "before" else after)[v][0], 1000)]
        con.append({"type": "text", "text": "For each view, which version looks more like a real place continuous with the photograph? 'same' when you cannot tell."})
        got = self._ask(budget, con, CHECK_SCHEMA, "review:check")
        out = {}
        for r in got.get("views") or []:
            v = str(r.get("view", "")).replace("View ", "").strip()
            if v in order:
                out[v] = order[v].get(r.get("better"), "same")
        return out

    # ── the work ─────────────────────────────────────────────────────────────
    def _run(self, context, rec):
        cfg: SceneReviewConfiguration = self.config
        scene, image = context.input_scene(ContextKey.SCENE), context.input_image(ContextKey.INPUT)
        if self.output is None or scene is None or not scene.objects or image is None:
            rec["why"] = "no scene, no photograph, or files are not saved in this run"
            self.log_info(f"Scene Review: nothing done ({rec['why']})")
            return
        from pipeline.object_modelling.budget import Budget, BudgetError
        budget = Budget(Path(cfg.ledger) if cfg.ledger else self.output / "spend.jsonl", cfg.max_usd)
        photo = image.image.convert("RGB")
        ground, water_y = self._ground(context, scene)
        run = getattr(context, "loaded_from", None) or self.output.parent
        context.add_scene(ContextKey.SCENE, scene)
        context.save(path=run)                                       # render-scene reads the run from disk
        seen = self._render(context, scene, self.output / "round_0")
        bounds = self._bounds(context)
        for r in range(1, cfg.rounds + 1):
            try:
                got = self._faults(budget, photo, seen, scene)
            except BudgetError as e:
                rec["stopped"] = str(e)
                break
            row = {"round": r, "score": got.get("score"), "faults": got.get("faults") or [], "done": []}
            rec["rounds"].append(row)
            marks = {v: {lab: n for lab, n, _, _ in m} for v, (_, m) in seen.items()}
            kept = {}
            changed = set()
            for f in row["faults"][:cfg.max_fixes]:
                n = marks.get(f.get("view"), {}).get(int(f.get("label") or 0))
                if f.get("fix") in (None, "none") or n is None:
                    rec["todo"].append({k: f.get(k) for k in ("view", "fault", "note")} | {"object": scene.objects[n].mesh if n is not None else None})
                    continue
                key = scene.objects[n].mesh
                who = [o for o in scene.objects if o.mesh == key] if f.get("all_copies") else [scene.objects[n]]
                for o in who:
                    if id(o) not in kept:
                        kept[id(o)] = (o, rv.snapshot(o))
                if f["fix"] == "remove":
                    gone = {id(o) for o in who}
                    scene.objects = [o for o in scene.objects if id(o) not in gone]
                    did = f"removed {len(who)}"
                else:
                    did = "; ".join(sorted({d for o in who if (d := rv.fix(o, f["fix"], bounds, ground, water_y))})) or None
                row["done"].append({"view": f.get("view"), "object": key, "copies": len(who), "fix": f["fix"], "did": did, "note": f.get("note")})
                changed.add(f.get("view"))
            self.log_info(f"Scene Review round {r}: score {row['score']}, {len(row['faults'])} fault(s), {len(row['done'])} fixed here")
            if not row["done"]:
                break
            removed = [o for o, _ in kept.values() if o not in scene.objects]
            context.add_scene(ContextKey.SCENE, scene)
            after = self._render(context, scene, self.output / f"round_{r}")
            try:
                verdict = self._check(budget, photo, {v: seen[v] for v in after if v in seen}, after)
            except BudgetError as e:
                verdict, rec["stopped"] = {}, str(e)
            row["check"] = verdict
            worse = sum(w == "before" for w in verdict.values())
            better = sum(w == "after" for w in verdict.values())
            if not verdict or worse > better:                          # the round goes back
                for o, s in kept.values():
                    rv.restore(o, s)
                scene.objects += [o for o in removed if o not in scene.objects]
                row["kept"] = False
                self.log_info(f"Scene Review round {r}: undone ({better} view(s) better, {worse} worse)")
                break
            row["kept"] = True
            seen = after
            if "stopped" in rec:
                break
        context.add_scene(ContextKey.SCENE, scene)
        rec["usd"] = round(budget.spent(), 4)

    @staticmethod
    def _ground(context, scene):
        """(x, z) -> height of the terrain under a place, and the water's level, in the world frame."""
        ground = water_y = None
        for key, kind in ((ContextKey.TERRAIN_MESH, "ground"), (ContextKey.WATER_MESH, "water")):
            m = context.mesh(key)
            o = next((o for o in scene.objects if o.mesh == key), None)
            if m is None:
                continue
            M = rv.trs(rv.xyz(o.position), rv.xyz(o.rotation), rv.xyz(o.scale)) if o is not None else np.eye(4)
            V = np.c_[np.asarray(m.mesh.vertices, float), np.ones(len(m.mesh.vertices))] @ M.T
            if kind == "ground":
                ground = rv.surface(V[:, :3], np.asarray(m.mesh.faces))
            else:
                water_y = float(np.median(V[:, 1]))
        return ground, water_y
