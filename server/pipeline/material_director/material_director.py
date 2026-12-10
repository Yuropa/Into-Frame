"""Material Director stage: decides, before anything invented is textured, what each
invented surface is made of (director.py), and works the decision out against the
photograph (share.py): which patch, at what scale, usable directly, grown, or only as a
reference.

Input   ContextKey.INPUT, OBJECT_COUNT, metadata_<i>, SCENE_PLAN, DEPTH (optional)
Output  "material_plan": {"schema_version", "omit": {<optional element id>: why}, "surfaces": {<surface id>: {
            "rung": "share" | "related" | "colour" | "generate", "agent_rung", "shaded",
            "decision": "share" | "transfer", "how": "direct" | "grown" | "reference" | "photo",
            "source", "source_name", "patch_box", "reference_box", "tone_box", "m_per_px", "material", "why", "note"}},
          "summary", "model", "usage"}
        and, beside it in the stage's folder, decisions.json, the boxed photograph and the patches.

Consumers read the plan with `plan_for(context)` and a surface's entry with `entry(plan, id)`;
with no plan (no key, the stage off) they do what they did before. Today's consumer is Urban
Riverbank (pipeline/urban/materials.py: its stone, paving, roofing and facades). A stage that
invents surfaces lists them through SURFACE_PROVIDERS.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

from pipeline.material_director import share
from pipeline.material_director.director import SCHEMA_VERSION, MaterialDirector
from pipeline.pipeline_context import ContextKey, PipelineContext
from pipeline.pipeline_stage import PipelineStage, PipelineStageConfiguration

_ROOT = Path(__file__).resolve().parents[3]
PLAN_KEY = "material_plan"
# Photographed things that are no material source.
# A reference gives its look only (transfer.StyleReference: none of its shapes are drawn), so a
# thin strip serves; under this it is a handful of pixels and no surface at all.
MIN_REFERENCE_PX = 12            # short side of a reference crop
MAX_REFERENCE_ASPECT = 60.0
NOT_SOURCES = frozenset({"sky", "cloud", "lake", "ocean", "sea", "river", "water", "person", "animal", "bird",
                         "indeterminate", "sun", "moon"})


def _urban_surfaces(context: PipelineContext) -> list[dict]:
    """The urban dressing's surfaces, when the scene plan calls for the dressing."""
    try:
        from pipeline.urban import materials as mat
        from pipeline.urban.urban_riverbank import plan_triggers
        plan_obj = context.input_object(ContextKey.SCENE_PLAN) or {}
        plan = plan_obj.get("plan", plan_obj) if isinstance(plan_obj, dict) else {}
        on = str((plan.get("camera") or {}).get("on_structure") or "").lower()
        if not plan or not (plan_triggers(plan)[0] or any(w in on for w in ("building", "roof", "balcony", "bridge"))):
            return []
        return [dict(s, maker="Urban Riverbank") for s in mat.SURFACES]
    except Exception:  # noqa: BLE001
        return []


def _tree_surfaces(context: PipelineContext) -> list[dict]:
    """The invented street trees' leaves and bark (Urban Riverbank plants the plan's broadleaf
    species along its quays), when that dressing is built."""
    if not _urban_surfaces(context):
        return []
    try:
        species = context.input_object(ContextKey.SPECIES_MESHES) or {}
        names = sorted({str(v.get("species") or "") for k, v in species.items()
                        if k.startswith("category_mesh_tree_") and "variant_of" not in v
                        and not any(w in str(v.get("form") or "").lower() for w in ("weep", "conifer", "palm", "column"))} - {""})
    except Exception:  # noqa: BLE001
        names = []
    if not names:
        return []
    kind = ", ".join(names[:3])
    return [{"id": "tree_foliage", "what": f"the leaves of the invented street trees ({kind}): modelled crowns, their colour and "
                                           f"depth of shade to be the photographed trees'", "tile_m": 1.0, "maker": "Urban Riverbank"},
            {"id": "tree_bark", "what": f"the trunks and branches of those trees ({kind})", "tile_m": 1.0, "maker": "Urban Riverbank"}]


def _urban_elements(context: PipelineContext) -> list[dict]:
    """What the urban dressing adds that a place may not have."""
    if not _urban_surfaces(context):
        return []
    try:
        from pipeline.urban import materials as mat
        return [dict(e) for e in mat.OPTIONAL_ELEMENTS]
    except Exception:  # noqa: BLE001
        return []


# Each returns [{"id", "what", "tile_m"}] for the surfaces its stage will invent in this scene.
SURFACE_PROVIDERS: list[Callable[[PipelineContext], list[dict]]] = [_urban_surfaces, _tree_surfaces]
# Each returns [{"id", "what"}] for the optional elements its stage would add: the agent may say to leave one out.
ELEMENT_PROVIDERS: list[Callable[[PipelineContext], list[dict]]] = [_urban_elements]


def omitted(plan: Optional[dict], element: str) -> bool:
    """True when the plan says not to invent this optional element."""
    return bool(plan) and element in (plan.get("omit") or {})


def plan_for(context: PipelineContext) -> Optional[dict]:
    """The material plan a consumer stage reads, or None."""
    try:
        rec = context.input_object(PLAN_KEY)
    except Exception:  # noqa: BLE001
        rec = None
    return rec if isinstance(rec, dict) and rec.get("surfaces") else None


def entry(plan: Optional[dict], surface: str) -> Optional[dict]:
    return (plan or {}).get("surfaces", {}).get(surface) if plan else None


def photo_sources(context: PipelineContext, max_sources: int = 40, min_px: int = 12) -> list[dict]:
    """Things extracted from the photograph that can carry a material: [{idx, class, name, box (px)}]."""
    count = int(context.input_object(ContextKey.OBJECT_COUNT) or 0)
    rows = []
    for i in range(count):
        m = context.object(f"metadata_{i}")
        if not isinstance(m, dict) or m.get("in_captured_fov") is False:
            continue
        box = m.get("photo_box")
        cls = str(m.get("class") or "").lower()
        if not box or len(box) != 4 or cls in NOT_SOURCES or not cls:
            continue
        if min(float(box[2]), float(box[3])) < min_px:
            continue
        rows.append({"idx": i, "class": cls, "name": str(m.get("name") or cls), "box": [float(v) for v in box]})
    rows.sort(key=lambda r: -r["box"][2] * r["box"][3])
    return sorted(rows[:max_sources], key=lambda r: r["idx"])


def metres_per_pixel(context: PipelineContext, photo: Image.Image, box) -> Optional[float]:
    """How much of the world one photograph pixel covers at the box (median range there), or None."""
    try:
        from util.captured_cone import captured_cone_from_context
        depth = context.input_depth(ContextKey.DEPTH)
        d = np.asarray(depth.depth, dtype=np.float64)
        if d.ndim != 2:
            return None
        W, H = photo.size
        sx, sy = d.shape[1] / W, d.shape[0] / H
        x0, y0 = int(box[0] * W * sx), int(box[1] * H * sy)
        x1, y1 = int((box[0] + box[2]) * W * sx) + 1, int((box[1] + box[3]) * H * sy) + 1
        r = float(np.median(d[y0:y1, x0:x1]))
        cone = captured_cone_from_context(context, 4096, 2048)
        if cone is None or not np.isfinite(r) or r <= 0:
            return None
        return r * 2.0 * float(np.tan(np.radians(float(cone.hfov_deg)) / 2.0)) / W
    except Exception:  # noqa: BLE001
        return None


def resolve(decisions: list[dict], surfaces: list[dict], sources: list[dict], photo: Image.Image,
            m_per_px: Callable[[list], Optional[float]] = lambda box: None) -> dict:
    """The agent's decisions worked out against the photograph: {surface id: entry}. Each
    entry carries the rung the agent chose (`agent_rung`) and the one that holds (`rung`):
    a patch that cannot hold a texture drops a share or related to colour, and a colour box
    of a handful of pixels drops to generate; `note` says so."""
    by_id = {s["id"]: s for s in surfaces}
    names = {int(s["idx"]): s.get("name") for s in sources}
    W, H = photo.size
    boxes = {int(s["idx"]): [round(s["box"][0] / W, 4), round(s["box"][1] / H, 4), round(s["box"][2] / W, 4), round(s["box"][3] / H, 4)]
             for s in sources}
    out = {}
    for d in decisions:
        s = by_id.get(d.get("surface"))
        if s is None:
            continue
        rung = d.get("rung") or ("share" if d["decision"] == "share" else ("colour" if d.get("reference_box") else "generate"))
        e = {"decision": d["decision"], "how": None, "rung": rung, "agent_rung": rung, "source": d.get("source"),
             "source_name": names.get(d.get("source")) if d.get("source") is not None else None,
             "source_box": boxes.get(d.get("source")) if d.get("source") is not None else None,
             "patch_box": d.get("patch_box"), "reference_box": d.get("reference_box"), "shaded": bool(d.get("shaded")),
             "m_per_px": None, "material": d.get("material") or s["what"], "why": d.get("why") or "",
             "agent_decision": d["decision"]}
        if d.get("note"):
            e["note"] = d["note"]
        if d["decision"] == "share":
            patch = share.crop_box(photo, d.get("patch_box"))
            mpp = m_per_px(d["patch_box"]) if d.get("patch_box") else None
            how, why = share.classify(patch, mpp, float(s.get("tile_m") or 3.0))
            e["m_per_px"] = round(float(mpp), 5) if mpp else None
            if how == "none":
                # Too little of the material to be a texture; its colour is still the material's own.
                e.update({"decision": "transfer", "how": "reference", "rung": "colour", "reference_box": d.get("patch_box"),
                          "patch_box": None, "tone_box": d.get("patch_box"),
                          "note": f"{rung}, but {why}: its colour instead"})
            else:
                e.update({"how": how, "note": why})
        if e["decision"] == "transfer" and e.get("reference_box"):
            # A few pixels show no surface and no dependable colour.
            ref = share.crop_box(photo, e["reference_box"])
            if ref is None or min(ref.size) < MIN_REFERENCE_PX or max(ref.size) > MAX_REFERENCE_ASPECT * min(ref.size):
                size = f"{ref.width}x{ref.height} px" if ref is not None else "empty"
                e["note"] = ((e.get("note") + "; ") if e.get("note") else "") + \
                    f"the reference is {size}, too small to show a surface: no reference"
                e["reference_box"] = None
                e["how"] = None
                e["rung"] = "generate"
        if e["decision"] == "transfer" and e["how"] is None:
            e["how"] = "reference" if e.get("reference_box") else "photo"
            e["rung"] = "colour" if e.get("reference_box") else "generate"
        out[d["surface"]] = e
    # A surface the agent left out keeps what its stage did before; it is listed so that shows.
    for sid in by_id:
        out.setdefault(sid, {"decision": "transfer", "how": "photo", "rung": "generate", "agent_rung": None, "source": None,
                             "source_name": None, "patch_box": None, "reference_box": None, "shaded": False, "m_per_px": None,
                             "material": by_id[sid]["what"], "why": "", "agent_decision": None,
                             "note": "no decision from the agent"})
    return out


class MaterialDirectorConfiguration(PipelineStageConfiguration):
    def __init__(self, model: str = "anthropic:claude-sonnet-5-5", cache_dir: str | None = None, refresh: bool = False,
                 no_api: bool = False, max_usd_per_run: float = 0.5, timeout_s: float = 600.0, retries: int = 1,
                 max_tokens: int = 4000, base_url: str | None = None, key_service: str = "anthropic",
                 key_user: str = "3dcodeverse", max_sources: int = 40, **kwargs):
        super().__init__(**kwargs)
        self.model = str(model)
        self.cache_dir = Path(cache_dir) if cache_dir else _ROOT / "cache" / "material_director"
        self.refresh = bool(refresh)
        self.no_api = bool(no_api)
        self.max_usd_per_run = float(max_usd_per_run)
        self.timeout_s = float(timeout_s)
        self.retries = int(retries)
        self.max_tokens = int(max_tokens)
        self.base_url = base_url
        self.key_service, self.key_user = key_service, key_user
        self.max_sources = int(max_sources)


class MaterialDirectorStage(PipelineStage):
    @classmethod
    def config_class(cls):
        return MaterialDirectorConfiguration

    def has_expected_output(self, context: PipelineContext) -> bool:
        rec = context.object(PLAN_KEY)
        return isinstance(rec, dict) and rec.get("schema_version") == SCHEMA_VERSION

    def model_names(self) -> list[str]:
        # the style-reference model its `transfer` is carried out with (pipeline/material_director/transfer.py)
        from pipeline.material_director.transfer import STYLE_MODEL_NAMES
        return list(STYLE_MODEL_NAMES)

    def run(self, context: PipelineContext) -> PipelineContext:
        try:
            return self._run(context)
        except Exception as exc:  # noqa: BLE001 -- no plan is a working state: every consumer does what it did before
            import traceback
            self.log_warning(f"Material Director failed, no material plan: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
            context.add_object(PLAN_KEY, {"schema_version": SCHEMA_VERSION, "surfaces": {}, "summary": "",
                                          "note": f"error: {type(exc).__name__}: {exc}"})
            return context

    def _run(self, context: PipelineContext) -> PipelineContext:
        cfg: MaterialDirectorConfiguration = self.config
        empty = {"schema_version": SCHEMA_VERSION, "surfaces": {}, "summary": ""}
        surfaces = [s for provider in SURFACE_PROVIDERS for s in provider(context)]
        photo = context.input_image(ContextKey.INPUT)
        if not surfaces or photo is None:
            self.log_info("Material Director: nothing in this scene is invented with a texture of its own; no decisions needed")
            context.add_object(PLAN_KEY, {**empty, "note": "no invented surfaces"})
            return context
        pil = (photo.image if hasattr(photo, "image") else photo).convert("RGB")
        from pipeline.scene_plan.scene_plan import photo_sha256
        sources = photo_sources(context, cfg.max_sources)
        plan_words = ""
        try:
            plan_obj = context.input_object(ContextKey.SCENE_PLAN) or {}
            place = (plan_obj.get("plan", plan_obj) or {}).get("place") or {}
            plan_words = str(place.get("name") or place.get("kind") or "")[:160] if isinstance(place, dict) else ""
        except Exception:  # noqa: BLE001
            pass
        director = MaterialDirector(cfg.model, cfg.cache_dir, cfg.max_usd_per_run, cfg.no_api, cfg.refresh, cfg.timeout_s,
                                    cfg.retries, cfg.max_tokens, cfg.base_url, cfg.key_service, cfg.key_user,
                                    log=self.log_info, warn=self.log_warning, name=self.name)
        elements = [e for provider in ELEMENT_PROVIDERS for e in provider(context)]
        record = director.decide(pil, photo_sha256(pil), surfaces, sources, plan_words, out_dir=self.output, elements=elements)
        if record is None:
            context.add_object(PLAN_KEY, {**empty, "note": "no agent decision (call refused or failed)"})
            return context
        resolved = resolve(record.get("decisions") or [], surfaces, sources, pil,
                           lambda box: metres_per_pixel(context, pil, box))
        plan = {"schema_version": SCHEMA_VERSION, "surfaces": resolved, "omit": record.get("omit") or {},
                "summary": record.get("summary", ""),
                "model": record.get("model"), "usage": record.get("usage"), "source": record.get("source")}
        for sid, e in resolved.items():
            src = f" from {e['source_name']!r}" if e.get("source_name") else ""
            self.log_info(f"  {sid}: {e['rung']}" + (f" (asked: {e['agent_rung']})" if e.get("agent_rung") not in (None, e["rung"]) else "")
                          + f"{src}{' (in shade)' if e.get('shaded') else ''} -- {e.get('note') or e.get('why')}")
        for el, why in (plan["omit"] or {}).items():
            self.log_info(f"  not invented here: {el} -- {why}")
        if self.output is not None:
            (self.output / "decisions.json").write_text(json.dumps(plan, indent=1))
            for sid, e in resolved.items():
                crop = share.crop_box(pil, e.get("patch_box") or e.get("reference_box"))
                if crop is not None:
                    crop.save(self.output / f"patch_{sid}.png")
        from collections import Counter
        rungs = Counter(e["rung"] for e in resolved.values())
        self.log_info("Material Director: " + ", ".join(f"{rungs[r]} {r}" for r in ("share", "related", "colour", "generate") if rungs[r])
                      + (f"; {len(plan['omit'])} optional element(s) not invented" if plan["omit"] else ""))
        context.add_object(PLAN_KEY, plan)
        return context
