"""Graph Build: the scene graph's to-do list changes the built scene.

The Scene Graph stage's review (review.py) leaves <run>/Scene Graph/scene_graph_todo.json:
what the photograph shows and the run never built (`build`, each with a box in the
photograph, a class, a size and what it rests on) and what it built wrong (`fix`,
`corrections`). Until this stage nothing read that file. Here it becomes actions on
the scene, through the same editor the agent uses (agent/editor.py), so the loop is

    Scene Graph -> to-do -> Graph Build -> scene -> Scene Graph (the node is built, the list shrinks)

What it does, per kind of entry (nothing is keyed on a scene):

  build     the thing is cut out of the photograph inside its box (box-prompted SAM2;
            a building row or a wall takes its whole box) and stood as one upright card
            facing the camera where the ray through the box's foot meets the ground or
            the water, at the height the box's top gives there (the photograph's, not
            the reviewer's). A card is a stand-in, not a model: the node says
            representation `card`. People are not built (the project erases people),
            ground-level things (a trail, paving) and things with no box foot are left
            for an upstream rebuild, and each skip records why.
  size      an object in the photograph whose built height is more than `size_factor`
  position  (or distance more than `distance_factor`) away from the reviewer's slides
            along its own viewing ray, its scale changing in proportion, so its picture
            from the photograph's viewpoint does not change; and only when the ground
            is there to stand on at the new distance. Outside the photograph an object
            is scaled or moved outright.

The photograph is ground truth from its own viewpoint (photo_invariants.py): no action
changes an in-view object's bearing, elevation or apparent size, nothing goes past the
far limit every renderer draws, and the photograph's own pixels stood up in the scene
(landmark and photo cards, billboards, backdrops, the far field) are never moved or
scaled. Each action on a standing object is checked by projection afterwards and put
back when it fails; the ledger's `skipped` then carries `rejected: true` and the numbers.
  spurious  a population the review marked as not in the picture is removed; a
            flagged treeline backdrop is removed.
  support   a placement the graph flagged as resting on nothing is set down on its
            surface; a water class that is not over water moves to the nearest water.

Every action taken is kept in <run>/graph_build.json (a ledger: the to-do file is
rewritten by each Scene Graph pass and lists only what is still missing, so the stage
replays the ledger and adds what is new). The stage is dirty when the ledger merged
with the current to-do differs from what it last applied.

Input   ContextKey.SCENE, INPUT, INTRINSICS, TERRAIN_MESH, WATER_MESH; the previous
        pass's Scene Graph/scene_graph_todo.json and scene_graph.json
Output  ContextKey.SCENE (edited), graph_card_<class>_<name> meshes, graph_build_applied
"""
from __future__ import annotations

import hashlib
import json
import os
import math
import re
import time
from logging import Logger
from pathlib import Path
from typing import Any, Optional

import numpy as np

from pipeline.pipeline_context import ContextKey, PipelineContext
from pipeline.pipeline_stage import PipelineStage, PipelineStageConfiguration
from scene.scene import Scene
from pipeline.scene_graph import photo_invariants as pinv

MARKER = "graph_build_applied"
LEDGER_FILE = "graph_build.json"
TODO_REL = Path("Scene Graph") / "scene_graph_todo.json"
GRAPH_REL = Path("Scene Graph") / "scene_graph.json"
CARD_PREFIX = "graph_card_"
PEOPLE = {"person", "people", "pedestrian", "hiker", "crowd", "man", "woman", "child"}
# Things that are the ground's own surface or have no foot to stand on: not a card's job.
SURFACE_CLASSES = {"trail", "path", "road", "pavement", "paving", "ground", "water", "river", "roof", "sky", "field", "lawn"}
# Things whose whole box is the thing (a facade fills its box; SAM would cut a window out).
LANDFORM_CLASSES = {"rock", "cliff", "hill", "mountain", "ridge", "slope", "crag", "dune", "bank"}
BOX_CLASSES = {"building", "wall", "facade", "house", "bridge", "structure", "block", "quay"}


# What the object path can model, by the words a review uses for it.
MODEL_CLASS = {"carriage": "cart", "cab": "cart", "wagon": "cart", "coach": "cart", "omnibus": "bus", "tram": "bus",
               "barge": "boat", "houseboat": "boat", "dinghy": "boat", "rowboat": "boat", "ferry": "ship",
               "lamp": "streetlight", "lamppost": "streetlight", "lamp_post": "streetlight", "streetlamp": "streetlight",
               "boulder": "rock", "outcrop": "rock", "stone": "rock", "sculpture": "statue", "suitcase": "luggage",
               "stall": "kiosk", "booth": "kiosk", "van": "truck", "lorry": "truck", "bike": "bicycle"}
MODEL_CLASSES = {"cart", "bus", "boat", "ship", "streetlight", "rock", "statue", "luggage", "kiosk", "truck", "car",
                 "bicycle", "motorcycle", "bench", "fountain", "animal", "bird", "dock", "sign", "table", "chair",
                 "umbrella", "trash_bin", "fire_hydrant", "barrier", "building"}
MODEL_CLASS.update({"house": "building", "cottage": "building", "hut": "building", "cabin": "building", "church": "building",
                    "shed": "building", "barn": "building", "pavilion": "building", "rotunda": "building",
                    # a built landmark the review asks for as a model is modelled as a building
                    "landmark": "building", "monument": "building", "colonnade": "building", "tower": "building",
                    "temple": "building", "palace": "building", "cathedral": "building", "chapel": "building",
                    "castle": "building", "mosque": "building", "arch": "building", "gate": "building",
                    "lighthouse": "building", "windmill": "building", "gazebo": "building", "dome": "building"})
# Surfaces a review names, and the region type each one is.
SURFACE_TYPE = {"trail": "TRAIL", "path": "TRAIL", "footpath": "TRAIL", "track": "TRAIL", "road": "ROAD", "street": "ROAD",
                "water": "WATER", "river": "WATER", "stream": "WATER", "channel": "WATER", "pond": "WATER",
                "lake": "WATER", "creek": "WATER", "brook": "WATER"}


def model_class(entry: dict) -> Optional[str]:
    """The object category the object path would model this to-do entry as, or None."""
    words = [_slug(entry.get("class"))] + _slug(entry.get("name")).split("_")
    for w in words:
        w = MODEL_CLASS.get(w, w)
        if w in MODEL_CLASSES:
            return w
    return None


def model_candidate(entry: dict, landform_min_m: float = 10.0) -> tuple[Optional[str], str]:
    """(category, "") when the object path should model this to-do entry in 3D, else
    (None, why not). One thing with a box that stands on something built: people stay
    erased, what a person carries has nothing to hang on, a surface is the region map's,
    a landform the terrain's, and a row or a group (a building row, ten carriages) is not
    one mesh -- Graph Build stands those as cards."""
    cls = _slug(entry.get("class"))
    names = _slug(entry.get("name")).split("_")
    if cls in PEOPLE or any(w in PEOPLE for w in names):
        return None, "people are not built"
    if str(entry.get("body")) == "kinematic":
        return None, "carried or moved by something that is not built"
    if cls in SURFACE_CLASSES or cls in SURFACE_TYPE:
        return None, "a surface"
    if cls in LANDFORM_CLASSES and float(entry.get("height_m") or 0.0) > landform_min_m:
        return None, "a landform"
    if int(entry.get("count") or 1) > 1:
        return None, "a group: not one mesh"
    if cls in BOX_CLASSES and not entry.get("model"):
        # One building the review asked for as a model goes on; the rest stay stand-ins.
        return None, "a building or wall the review did not ask for as a model: a card or a placeholder block"
    if str(entry.get("rests_on") or "").startswith("unbuilt_"):
        return None, "it rests on something that is not built"
    box = entry.get("photo_box")
    if not box or len(box) != 4:
        return None, "no box"
    cat = model_class(entry)
    if cat is None:
        return None, f"no builder for a {cls or 'thing'}"
    return cat, ""


def surface_entries(run_dir: Optional[Path]) -> list[dict]:
    """The ledger's surfaces: {"key", "name", "type" (a RegionType name), "photo_box" [x0, y0, x1, y1]}.
    A to-do `build` entry of a surface class (a trail the region map never typed), and a
    `fix` that says a region is mistyped and gives the type it should be and a box."""
    out = []
    for it in merged_ledger(run_dir).get("items", []):
        e = it.get("entry") or {}
        box = e.get("photo_box")
        if it.get("kind") == "build":
            t = SURFACE_TYPE.get(_slug(e.get("class")))
            if t is None:
                t = next((SURFACE_TYPE[w] for w in _slug(e.get("name")).split("_") if w in SURFACE_TYPE), None) \
                    if _slug(e.get("class")) in SURFACE_CLASSES else None
        elif str(e.get("issue")) == "mistyped":
            sug = e.get("suggested") if isinstance(e.get("suggested"), dict) else {}
            t = SURFACE_TYPE.get(_slug(sug.get("type") or sug.get("kind") or e.get("after")))
            box = box or sug.get("photo_box")
        else:
            continue
        if t and box and len(box) == 4:
            out.append({"key": str(it.get("key")), "name": str(e.get("name") or e.get("node") or ""), "type": t,
                        "photo_box": [float(v) for v in box]})
    return out


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text or "").lower()).strip("_")[:48] or "thing"


def build_key(entry: dict) -> str:
    """A to-do build entry's identity across passes: its class and name (the node id's
    serial changes between reviews)."""
    return f"build:{_slug(entry.get('class'))}:{_slug(entry.get('name'))}"


def fix_key(entry: dict) -> str:
    return f"fix:{entry.get('node')}:{entry.get('issue')}"


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / union if union > 0 else 0.0


def _inside_structure(box, structure_boxes: list, share: float = 0.6) -> bool:
    """A to-do box (normalised x0, y0, x1, y1) that lies mostly inside the union of the
    boxes Structure Placeholders built: a house in a built row, a tower on the built skyline."""
    try:
        x0, y0, x1, y1 = (float(v) for v in box)
    except (TypeError, ValueError):
        return False
    area = max(1e-9, (x1 - x0) * (y1 - y0))
    covered = 0.0
    for b in structure_boxes:
        ix = max(0.0, min(x1, b[2]) - max(x0, b[0]))
        iy = max(0.0, min(y1, b[3]) - max(y0, b[1]))
        covered = max(covered, ix * iy / area)
    # a row and its skyline together: boxes that straddle the roofline
    if len(structure_boxes) > 1:
        ux0, uy0 = min(b[0] for b in structure_boxes), min(b[1] for b in structure_boxes)
        ux1, uy1 = max(b[2] for b in structure_boxes), max(b[3] for b in structure_boxes)
        ix = max(0.0, min(x1, ux1) - max(x0, ux0))
        iy = max(0.0, min(y1, uy1) - max(y0, uy0))
        covered = max(covered, ix * iy / area)
    return covered >= share


def model_requests(run_dir: Optional[Path]) -> list[dict]:
    """What the scene graph's review asked to have as a real 3D model in place of a stand-in:
    `needs_model` on a built node ({"node", "name", ...}), and buildings it listed as
    missing with `model` set ({"name", "photo_box", ...}). The stage that built the
    stand-in reads this (Structure Placeholders for a row of buildings); single things go
    to the object path through model_candidate."""
    out = []
    for it in merged_ledger(run_dir).get("items", []):
        e = it.get("entry") if isinstance(it, dict) else None
        if not isinstance(e, dict):
            continue
        if it.get("kind") == "fix" and str(e.get("issue")) == "needs_model":
            out.append({"key": it.get("key"), "node": str(e.get("node") or ""), "name": str(e.get("name") or ""), "detail": e.get("detail"),
                        "parts": e.get("parts") or []})
        elif it.get("kind") == "build" and e.get("model") and e.get("photo_box"):
            out.append({"key": it.get("key"), "node": str(e.get("node") or ""), "name": str(e.get("name") or ""),
                        "class": _slug(e.get("class")), "photo_box": e.get("photo_box"), "detail": e.get("note")})
    return out


def load_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None


def merged_ledger(run_dir: Optional[Path]) -> dict:
    """The ledger with the current to-do's new entries added (nothing is written)."""
    led = (load_json(run_dir / LEDGER_FILE) if run_dir is not None else None) or {"version": 1, "items": []}
    items = {str(i.get("key")): i for i in led.get("items", []) if isinstance(i, dict)}
    todo = (load_json(run_dir / TODO_REL) if run_dir is not None else None) or {}
    # The improvement loop (scripts/scene-loop.py) adds what a picture review asks for and
    # names the actions an earlier iteration tried and rolled back: two JSON files outside
    # the run, {"build": [...], "fix": [...]} and a list of ledger keys.
    extra = load_json(Path(os.environ["FRAME_GRAPH_TODO_EXTRA"])) if os.environ.get("FRAME_GRAPH_TODO_EXTRA") else None
    if isinstance(extra, dict):
        todo = {**todo, "build": list(todo.get("build") or []) + list(extra.get("build") or []),
                "fix": list(todo.get("fix") or []) + list(extra.get("fix") or [])}
    rejected = load_json(Path(os.environ["FRAME_GRAPH_REJECT"])) if os.environ.get("FRAME_GRAPH_REJECT") else None
    rejected = {str(k) for k in rejected} if isinstance(rejected, list) else set()
    for k in rejected:
        items.pop(k, None)
    built_boxes = [i["entry"].get("photo_box") for i in items.values() if i.get("kind") == "build" and i["entry"].get("photo_box")]
    for e in todo.get("build") or []:
        if not isinstance(e, dict):
            continue
        k = build_key(e)
        box = e.get("photo_box")
        if k in items or k in rejected:
            continue
        # The review words the same thing differently from one call to the next: a new
        # entry over a box the ledger already holds is that thing again.
        if box and any(_iou(box, b) > 0.5 for b in built_boxes):
            continue
        items[k] = {"key": k, "kind": "build", "entry": e, "added": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if box:
            built_boxes.append(box)
    seen = set()
    for e in list(todo.get("fix") or []) + list(todo.get("corrections") or []):
        if not isinstance(e, dict) or not e.get("node"):
            continue
        k = fix_key(e)
        if k in seen:
            continue
        seen.add(k)
        if k not in items and k not in rejected:
            items[k] = {"key": k, "kind": "fix", "entry": e, "added": time.strftime("%Y-%m-%dT%H:%M:%S")}
    return {"version": 1, "items": list(items.values())}


def ledger_sha(led: dict) -> str:
    body = [[i.get("key"), i.get("kind"), i.get("entry")] for i in led.get("items", [])]
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


class GraphBuildConfiguration(PipelineStageConfiguration):
    def __init__(self, name: str, device, torch_dtype: Any, log: Logger, keys=None, seed: int = 0,
                 build_cards: bool = True, size_factor: float = 1.5, distance_factor: float = 1.3,
                 far_m: float = 300.0, far_clip_share: float = 0.9, size_clamp: float = 2.0,
                 min_box_px: int = 12, mask_fill: tuple = (0.08, 0.97), water_search_m: float = 40.0,
                 max_cards: int = 24, landform_min_m: float = 10.0, ray_factor: float = 2.0, photo_detect_sr_factor: float = 1.0, min_salience: str = "minor"):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        self.build_cards = bool(build_cards)
        # A built size (or distance) is overridden only when it is further than this
        # factor from the reviewer's: the reviewer reads sizes to within a half, not a tenth.
        self.size_factor = float(size_factor)
        self.distance_factor = float(distance_factor)
        self.far_m = float(far_m)                    # past this an object's distance has no ground contact behind it
        self.far_clip_share = float(far_clip_share)  # a pushed-back object stays inside this share of the far clip
        self.size_clamp = float(size_clamp)          # a card's height stays within the reviewer's height x or / this
        self.min_box_px = int(min_box_px)
        self.mask_fill = (float(mask_fill[0]), float(mask_fill[1]))
        self.water_search_m = float(water_search_m)
        self.max_cards = int(max_cards)
        self.landform_min_m = float(landform_min_m)  # a rock or cliff taller than this is terrain, not a card
        # The foot ray's distance is kept only within this factor of the review's own (which
        # crossed the ground ray with the thing's size); else the review's distance stands.
        self.ray_factor = float(ray_factor)
        self.photo_detect_sr_factor = float(photo_detect_sr_factor)
        self.min_salience = str(min_salience)


class GraphBuildStage(PipelineStage):
    @classmethod
    def config_class(cls):
        return GraphBuildConfiguration

    def _run_dir(self, context: PipelineContext) -> Optional[Path]:
        d = getattr(context, "loaded_from", None) or (self.output.parent if self.output is not None else None)
        return Path(d) if d is not None else None

    def has_expected_output(self, context: PipelineContext) -> bool:
        marker = context.object(MARKER)
        if not isinstance(marker, dict):
            return False
        return marker.get("ledger_sha", "") == ledger_sha(merged_ledger(self._run_dir(context)))

    # ── cut-outs ─────────────────────────────────────────────────────────────
    def _cards(self, context: PipelineContext, builds: list[dict], skipped: list[dict]) -> dict[str, tuple[str, list]]:
        """ledger key -> (mesh key, [x, y, w, h] of the cut-out's own extent as photo fractions)."""
        from PIL import Image as PILImage
        from pipeline.grass_cover.cards import crossed_card_mesh
        cfg: GraphBuildConfiguration = self.config
        photo = context.input_image(ContextKey.INPUT)
        if photo is None or not builds:
            return {}
        rgb = photo.image.convert("RGB")
        W, H = rgb.size
        wanted = []
        for it in builds:
            e = it["entry"]
            x0, y0, x1, y1 = [float(v) for v in e["photo_box"]]
            x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1)
            if min((x1 - x0) * W, (y1 - y0) * H) < cfg.min_box_px:
                skipped.append({"key": it["key"], "why": f"its box is under {cfg.min_box_px} px of the photograph"})
                continue
            wanted.append((it, (x0, y0, x1, y1)))
        sam = [(it, b) for it, b in wanted if _slug(it["entry"].get("class")) not in BOX_CLASSES]
        masks: dict[str, np.ndarray] = {}
        if sam:
            try:
                from pipeline.segmentation.image_segmentation import ImageSeg
                from pipeline.segmentation.photo_detection import detection_photo
                from util.device_utils import DeviceStrategy, preferred_device
                device, _ = preferred_device(DeviceStrategy.MEMORY)
                photo_img, factor = detection_photo(context, device, cfg.photo_detect_sr_factor, self.temp, self.log_info)
                pw, ph = photo_img.image.size
                boxes = [[int(b[0] * pw), int(b[1] * ph), max(1, int((b[2] - b[0]) * pw)), max(1, int((b[3] - b[1]) * ph))]
                         for _it, b in sam]
                seg = ImageSeg(device)
                try:
                    out = seg.segment_boxes(photo_img, boxes, self.temp)
                finally:
                    seg.close()
                for (it, _b), bx, m in zip(sam, boxes, out):
                    m = np.asarray(m, dtype=bool)
                    inside = m[bx[1]:bx[1] + bx[3], bx[0]:bx[0] + bx[2]]
                    frac = float(inside.mean()) if inside.size else 0.0
                    if not (cfg.mask_fill[0] <= frac <= cfg.mask_fill[1]):
                        skipped.append({"key": it["key"], "why": f"the cut-out fills {frac:.0%} of its box: not the thing named"})
                        continue
                    # A mask that runs along three of its box's sides is what lies behind the
                    # thing (the street under a line of carriages), not the thing.
                    if inside.shape[0] > 4 and inside.shape[1] > 4:
                        sides = [inside[0].mean(), inside[-1].mean(), inside[:, 0].mean(), inside[:, -1].mean()]
                        if sum(1 for v in sides if v > 0.5) >= 3:
                            skipped.append({"key": it["key"], "why": "the cut-out runs along three sides of its box: the background, not the thing"})
                            continue
                    # the main piece and anything a twentieth its size; specks go
                    try:
                        from scipy import ndimage
                        lab, nlab = ndimage.label(inside)
                        if nlab > 1:
                            sizes = ndimage.sum(inside, lab, range(1, nlab + 1))
                            inside = np.isin(lab, [k + 1 for k, v in enumerate(sizes) if v >= 0.05 * sizes.max()])
                    except Exception:  # noqa: BLE001
                        pass
                    only = np.zeros_like(m)
                    only[bx[1]:bx[1] + bx[3], bx[0]:bx[0] + bx[2]] = inside
                    masks[it["key"]] = np.asarray(PILImage.fromarray(only.astype(np.uint8) * 255).resize((W, H), PILImage.BILINEAR)) > 127
            except Exception as exc:  # noqa: BLE001
                self.log_warning(f"Graph Build: no segmentation ({type(exc).__name__}: {exc}); only whole-box cards are built")
                for it, _b in sam:
                    skipped.append({"key": it["key"], "why": f"no segmentation: {type(exc).__name__}"})
        out_cards: dict[str, tuple[str, list]] = {}
        for it, (x0, y0, x1, y1) in wanted:
            e = it["entry"]
            if _slug(e.get("class")) in BOX_CLASSES:
                mask = np.zeros((H, W), dtype=bool)
                mask[int(y0 * H):int(math.ceil(y1 * H)), int(x0 * W):int(math.ceil(x1 * W))] = True
            elif it["key"] in masks:
                mask = masks[it["key"]]
            else:
                continue
            ys, xs = np.nonzero(mask)
            if ys.size < 16:
                skipped.append({"key": it["key"], "why": "an empty cut-out"})
                continue
            bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
            rgba = np.dstack([np.asarray(rgb)[by0:by1, bx0:bx1], (mask[by0:by1, bx0:bx1] * 255).astype(np.uint8)])
            img = PILImage.fromarray(rgba, "RGBA")
            key = f"{CARD_PREFIX}{_slug(e.get('class'))}_{_slug(e.get('name'))}"
            card = crossed_card_mesh(img, plane_count=1, aspect=img.width / max(img.height, 1))
            context.add_mesh(key, card)
            self._new_bounds[key] = (np.asarray(card.mesh.bounds[0], dtype=float), np.asarray(card.mesh.bounds[1], dtype=float))
            if self.output is not None:
                img.save(self.output / f"{key}.png")
            out_cards[it["key"]] = (key, [bx0 / W, by0 / H, (bx1 - bx0) / W, (by1 - by0) / H])
        return out_cards

    def _recreate_boats(self, context: PipelineContext, ed, do, items: list, model_of: dict, placed_objs: list,
                        placed_boxes: list, skipped: list, urb: dict) -> list:
        """Places the boats of the review items `items` (see the call); returns the items nothing
        could be placed for (they fall back to cut-outs)."""
        from agent.editor import EditError, WATER_CLASSES, _v
        from pipeline.urban import recreate as rc
        cfg: GraphBuildConfiguration = self.config
        photo = context.input_image(ContextKey.INPUT)
        intr = context.input_intrinsics(ContextKey.INTRINSICS)
        if photo is None or intr is None:
            return items
        rgb = np.asarray(photo.image.convert("RGB"))
        PH, PW = rgb.shape[:2]
        rng = np.random.default_rng(int(cfg.seed) + 53)
        # The photographed boats: every detection of a water class in the photograph.
        dets = []
        for i in range(int(context.input_object(ContextKey.OBJECT_COUNT) or 0)):
            m = context.input_object(f"metadata_{i}") or {}
            pb = m.get("photo_box")
            if isinstance(m, dict) and str(m.get("class")) in WATER_CLASSES and pb and len(pb) == 4 and m.get("in_captured_fov") is not False:
                dets.append([pb[0] / PW, pb[1] / PH, (pb[0] + pb[2]) / PW, (pb[1] + pb[3]) / PH])
        boat_placed = [(o, b) for o, b in zip(placed_objs, placed_boxes)
                       if str(o.get("mesh") or "").replace("category_mesh_", "").split("_")[0] in WATER_CLASSES]
        # The light the photograph put on things there, divided out of the colours taken from it.
        lit = dl = cone = None
        try:
            pano = context.input_panorama(ContextKey.PANORAMA_TERRAIN)
            dpano = context.input_panorama(ContextKey.PANORAMA_TERRAIN_DELIT)
            if pano is not None and dpano is not None and (pano.width, pano.height) == (dpano.width, dpano.height):
                from util.captured_cone import captured_cone_from_context
                lit, dl = np.asarray(pano.rgb(), dtype=np.uint8), np.asarray(dpano.rgb(), dtype=np.uint8)
                cone = captured_cone_from_context(context, pano.width, pano.height)
        except Exception:  # noqa: BLE001
            lit = dl = cone = None

        def colours(box):
            """{hull, cabin, roof} of the boat in photo box (x0, y0, x1, y1), delit, and the ratio used."""
            x0, y0, x1, y1 = int(box[0] * PW), int(box[1] * PH), int(math.ceil(box[2] * PW)), int(math.ceil(box[3] * PH))
            crop = rgb[max(0, y0):max(y0 + 1, y1), max(0, x0):max(x0 + 1, x1)]
            hh = max(2, y1 - y0)
            below = rgb[min(PH - 1, y1):min(PH, y1 + hh // 2 + 2), max(0, x0):max(x0 + 1, x1)].reshape(-1, 3)
            water = np.median(below, axis=0) if len(below) else None
            c = rc.photo_colours(crop, water)
            ratio = None
            if lit is not None and cone is not None:
                (u0, u1), (v0, v1) = cone.u_range, cone.v_range
                pb = (u0 + box[0] * (u1 - u0), v0 + box[1] * (v1 - v0), u0 + box[2] * (u1 - u0), v0 + box[3] * (v1 - v0))
                ratio = rc.light_ratio(lit, dl, pb)
            if ratio is not None:
                c = {k: rc.delit(v, ratio) for k, v in c.items()}
            return c, ratio

        def bank_dir(x: float, z: float) -> Optional[np.ndarray]:
            """The river's direction (world x, z) along the nearest bank line Urban Riverbank traced."""
            yaw = math.radians(float(ed.scene.get("skyboxRotation") or 0.0))
            c_, s_ = math.cos(yaw), math.sin(yaw)
            best = None
            for bl in (urb.get("bank_lines") or []):
                P = np.asarray(bl.get("points") or [], dtype=float)
                if len(P) < 3:
                    continue
                W = np.stack([ed.t[0] + P[:, 0] * c_ + P[:, 1] * s_, ed.t[2] - P[:, 0] * s_ + P[:, 1] * c_], axis=1)
                k = int(np.argmin(np.hypot(W[:, 0] - x, W[:, 1] - z)))
                d = float(np.hypot(W[k, 0] - x, W[k, 1] - z))
                a, b = W[max(0, k - 2)], W[min(len(W) - 1, k + 2)]
                v = b - a
                if np.linalg.norm(v) > 1e-6 and (best is None or d < best[0]):
                    best = (d, v / np.linalg.norm(v))
            return best[1] if best is not None else None

        def size_of(box, p):
            """(width across the view, height) in metres of photo box (x0, y0, x1, y1) standing at p."""
            dist = float(np.linalg.norm(np.asarray(p, dtype=float) - ed.t))
            w = (box[2] - box[0]) * intr.width / intr.fx * dist
            h = ed.box_height([box[0], box[1], box[2] - box[0], box[3] - box[1]], p)
            if h is None:
                h = (box[3] - box[1]) * intr.height / intr.fy * dist
            return float(w), float(h)

        def heading(p, e, slot) -> tuple[float, float]:
            """(yaw of the keel, its angle to the line of sight in degrees): along the bank for a moored
            boat, else broadside to the camera as the cut-out was."""
            d = np.asarray(p, dtype=float) - ed.t
            ray = np.array([d[0], d[2]]) / max(float(np.hypot(d[0], d[2])), 1e-6)
            v = bank_dir(float(p[0]), float(p[2]))
            moored = v is not None and ("moored" in " ".join(str(e.get(k) or "") for k in ("name", "note")).lower()
                                        or rc.is_barge(e) or slot.get("near_bank"))
            if not moored:
                v = np.array([ray[1], -ray[0]])
            ang = math.degrees(math.acos(float(np.clip(abs(ray @ v), 0.0, 1.0))))
            yaw = math.degrees(math.atan2(-v[1], v[0]))
            return yaw, ang

        boat_models = sorted({str(o.get("mesh")) for o, _b in boat_placed if re.match(r"category_mesh_[a-z_]+?_\d+$", str(o.get("mesh") or ""))})
        boat_models = boat_models or [m for m in model_of.values()]

        def pick_model(ratio_lh: float) -> Optional[str]:
            best = None
            for m in boat_models:
                b = ed.mesh_bounds(m)
                if b is None:
                    continue
                ext = b[1] - b[0]
                r = float(max(ext[0], ext[2]) / max(ext[1], 1e-6))
                sc = abs(math.log(max(ratio_lh, 0.5) / r))
                if best is None or sc < best[0]:
                    best = (sc, m)
            return best[1] if best else None

        def barge(e, slot_box, p, key, copy: bool, length: Optional[float] = None) -> Optional[dict]:
            yaw, ang = heading(p, e, {"near_bank": True})
            w, h = size_of(slot_box, p)
            h = float(np.clip(h, 1.8, 6.0))
            L = float(np.clip(length, 6.0, 45.0)) if length else rc.length_from_box(w, ang, 5.0, float(e.get("length_m") or 25.0))
            if copy:
                L *= float(rng.uniform(0.8, 1.2))
                yaw += float(rng.uniform(-4.0, 4.0))
            B = float(np.clip(0.15 * L, 3.5, 7.0))
            col, ratio = colours(slot_box)
            house = any(w_ in " ".join(str(e.get(k) or "") for k in ("name", "note")).lower() for w_ in ("house", "roof terrace"))
            mesh = rc.barge_mesh(L, B, h, col, houseboat=house, rng=rng)
            context.add_mesh(key, mesh)
            bb = mesh.mesh.bounds
            ed._mesh_bounds[key] = (np.asarray(bb[0], dtype=float), np.asarray(bb[1], dtype=float))
            return {"mesh": key, "yaw": yaw, "length": L, "beam": B, "height": h, "colours": col, "light_ratio": ratio,
                    "house": house, "view_deg": round(ang, 1)}

        leftover = []
        report = []
        made = 0
        taken = [b for _o, b in boat_placed]       # boxes a boat stands in: placed before, or here
        swapped: set = set()
        for it in items:
            e = it["entry"]
            cls = _slug(e.get("class"))
            x0, y0, x1, y1 = [float(v) for v in e["photo_box"]]
            # Two review items for one row of boats (Paris: "moored barges right bank" and "moored barges
            # along right quay") must not stand it twice: a box a boat stands in is taken.
            slots = rc.boat_slots([x0, y0, x1, y1], int(e.get("count") or 1), dets, taken, aspect=PW / PH)
            placed_n = 0
            for k, sl in enumerate(slots):
                bx = sl["box"]
                sub = [bx[0], bx[1], bx[2] - bx[0], bx[3] - bx[1]]
                key = f"{it['key']}:{k}" if len(slots) > 1 else it["key"]
                try:
                    p, how = ed.resolve_at({"photo_box": sub}, "water")
                except EditError:
                    continue
                w_m, h_m = size_of(bx, p)
                copy = sl["source"] == "copy"
                if rc.is_barge(e, w_m, h_m):
                    made += 1
                    b = barge(e, bx, p, f"recreated_barge_{made}", copy)
                    r = do({"action": "place", "mesh": b["mesh"], "class": "barge", "name": str(e.get("name") or cls), "on": "water",
                            "at": {"world": [float(p[0]), float(p[1]), float(p[2])]}, "height_m": round(b["height"], 3),
                            "yaw_deg": round(b["yaw"], 2)}, key,
                           f"recreation: a {'copy beside the ' if copy else ''}photographed barge, built {b['length']:.0f} x "
                           f"{b['beam']:.1f} x {b['height']:.1f} m from its box ({b['view_deg']:.0f} deg to the line of sight), "
                           f"hull {b['colours']['hull']} from the photograph, light divided out x{b['light_ratio']}; {how}")
                    report.append({"key": key, "kind": "barge", "source": sl["source"], **{k_: b[k_] for k_ in ("mesh", "length", "height", "colours")}})
                else:
                    yaw, ang = heading(p, e, {})
                    L = rc.length_from_box(w_m, ang, 0.2 * max(w_m, 5.0), float(e.get("length_m") or 3.0 * h_m), lo=4.0, hi=40.0)
                    model = pick_model(L / max(h_m, 0.5))
                    if model is None:
                        continue
                    if copy:
                        L *= float(rng.uniform(0.85, 1.15))
                        yaw += float(rng.uniform(-6.0, 6.0))
                        hues = [f"{model}_hue{j}" for j in range(4) if ed.mesh_bounds(f"{model}_hue{j}") is not None]
                        model = hues[k % len(hues)] if hues else model
                    r = do({"action": "place", "mesh": model, "class": cls, "name": str(e.get("name") or cls), "on": "water",
                            "at": {"world": [float(p[0]), float(p[1]), float(p[2])]}, "length_m": round(L, 2), "yaw_deg": round(yaw, 2)},
                           key, f"recreation: {'a copy beside ' if copy else ''}the photographed {cls}, its own model {model} "
                                f"{L:.0f} m long by its box; {how}")
                    report.append({"key": key, "kind": "boat", "source": sl["source"], "mesh": model, "length": round(L, 1)})
                if r is not None:
                    placed_n += 1
                    taken.append(list(bx))
            # Boats already standing inside a barge item's box are barges too.
            if rc.is_barge(e):
                for o, ob in boat_placed:
                    if o.get("id") in swapped or not rc._centre_in(ob, [x0, y0, x1, y1]):
                        continue
                    ext = ed.object_extent(o)
                    if ext is None:
                        continue
                    foot = np.array([ext[2][0], float(_v(o.get("position"))[1]), ext[2][2]])
                    made += 1
                    # As long as it stands (its picture in the photograph is the placed boat's), as tall
                    # as its box, in the colours of its box.
                    b = barge(e, ob, foot, f"recreated_barge_{made}", False, length=float(ext[0]))
                    tag = f"{it['key']}:swap:{o.get('id')}"
                    if do({"action": "swap_mesh", "target": o["id"], "mesh": b["mesh"], "keep": "length"}, tag,
                          f"recreation: a photographed barge stood as the scene's cruiser model; built {b['length']:.0f} x "
                          f"{b['height']:.1f} m, hull {b['colours']['hull']} from its box, light divided out x{b['light_ratio']}") is None:
                        continue
                    swapped.add(o.get("id"))
                    do({"action": "rotate", "target": o["id"], "yaw_deg": round(b["yaw"], 2)}, tag + ":heading",
                       "recreation: moored along the bank")
                    report.append({"key": tag, "kind": "barge", "source": "placed", **{k_: b[k_] for k_ in ("mesh", "length", "height", "colours")}})
            if not placed_n:
                leftover.append(it)
        self._boats = report
        from collections import Counter
        self.log_info(f"  recreated boats: {len(report)} ({dict(Counter((r['kind'], r['source']) for r in report))}); "
                      f"{len(dets)} photographed boats in the photograph")
        return leftover

    # ── the run ──────────────────────────────────────────────────────────────
    def run(self, context: PipelineContext) -> PipelineContext:
        from agent.editor import EditError, Editor, WATER_CLASSES, _v
        cfg: GraphBuildConfiguration = self.config
        task = self.create_progress(1)
        run_dir = self._run_dir(context)
        self._boats = []
        scene = context.input_scene(ContextKey.SCENE)
        led = merged_ledger(run_dir)
        sha = ledger_sha(led)
        if scene is None or not led["items"]:
            self.log_info("Graph Build: " + ("no scene" if scene is None else "no to-do from a scene graph yet") + "; scene unchanged")
            context.add_object(MARKER, {"ledger_sha": sha, "applied": [], "skipped": []})
            self.finish_progress(task)
            return context
        graph = (load_json(run_dir / GRAPH_REL) if run_dir is not None else None) or {}
        nodes = {n.get("id"): n for n in graph.get("nodes", []) if isinstance(n, dict)}

        def attr(n: Optional[dict], k: str):
            a = ((n or {}).get("attrs") or {}).get(k)
            return a.get("value") if isinstance(a, dict) else a

        ed = Editor(scene.encode(), context=context, run_dir=run_dir, log=self.log_info)
        applied: list[dict] = []
        skipped: list[dict] = []
        far_clip = float(ed.scene.get("farClipPlane") or 0.0)

        limit = pinv.far_limit(far_clip)
        intr = context.input_intrinsics(ContextKey.INTRINSICS)
        photo_img = context.input_image(ContextKey.INPUT)

        def box_of(o: dict) -> Optional[list]:
            """The object's box in the photograph, from its mesh bounds where it stands."""
            b = ed.mesh_bounds(str(o.get("mesh") or ""))
            if b is None or intr is None:
                return None
            pts = pinv.corners(b[0], b[1], _v(o.get("scale"), (1, 1, 1)), float(_v(o.get("rotation"))[1]), _v(o.get("position")))
            return pinv.screen_box(ed.R, ed.t, intr.fx, intr.fy, intr.px, intr.py, intr.width, intr.height, pts)

        def detection_box(o: dict) -> Optional[list]:
            if photo_img is None or not isinstance(o.get("sourceIndex"), int):
                return None
            pb = (context.input_object(f"metadata_{o['sourceIndex']}") or {}).get("photo_box")
            if not pb or len(pb) != 4:
                return None
            w, h = photo_img.image.size
            return [pb[0] / w, pb[1] / h, (pb[0] + pb[2]) / w, (pb[1] + pb[3]) / h]

        def distance_of(o: dict) -> float:
            ext = ed.object_extent(o)
            return ed.bearing_distance(ext[2] if ext is not None else _v(o.get("position")))[1]

        def reject(key: str, why: str, nums: Optional[dict] = None) -> None:
            skipped.append({"key": key, "why": why, "rejected": True, **({"numbers": nums} if nums else {})})

        def untouchable(o: dict, key: str) -> bool:
            if pinv.is_frozen(o):
                reject(key, f"'{o.get('name') or o.get('mesh')}' is the photograph's own pixels stood in the scene (a card, a backdrop) "
                            "or an environment mesh: never moved or scaled")
                return True
            if ed.mesh_bounds(str(o.get("mesh") or "")) is None:
                reject(key, f"'{o.get('name') or o.get('mesh')}' has no bounds to check its picture by: not touched")
                return True
            return False

        def do(action: dict, key: str, why: str) -> Optional[dict]:
            kind = str(action.get("action"))
            o = None
            if kind in ("move", "scale", "rotate") and action.get("target"):
                try:
                    o = ed.find(action["target"])
                except EditError:
                    o = None
                if o is not None and untouchable(o, key):
                    return None
            state = (dict(o["position"]) if isinstance(o.get("position"), dict) else o.get("position"),
                     dict(o["scale"]) if isinstance(o.get("scale"), dict) else o.get("scale")) if o is not None else None
            before = box_of(o) if o is not None else None
            n_applied = len(ed.applied)
            try:
                rec = ed.apply({**action, "why": why}, who="graph_build")
            except EditError as exc:
                skipped.append({"key": key, "why": f"the editor refused: {exc}"})
                return None
            if kind == "place" and rec.get("position") is not None:
                d_place = ed.bearing_distance(_v(rec["position"]))[1]
                if d_place > limit + 1e-6:
                    placed = next((x for x in ed.objects if x.get("id") == rec.get("id")), None)
                    if placed is not None:
                        ed.objects.remove(placed)
                    del ed.applied[n_applied:]
                    reject(key, f"it would stand {d_place:.0f} m away, past the {limit:.0f} m every renderer draws",
                           {"distance_m": round(d_place, 1), "far_limit_m": round(limit, 1)})
                    return None
            if o is not None:
                ok, reason, nums = pinv.verdict(before, box_of(o), detection_box(o), distance_of(o), limit)
                if not ok:
                    o["position"], o["scale"] = state
                    del ed.applied[n_applied:]
                    reject(key, f"put back: {reason} (wanted: {why})", nums)
                    return None
            applied.append({"key": key, "action": action.get("action"), "note": rec.get("note"), "why": why})
            return rec

        def slide(o: dict, k: float, key: str, why: str, on: Optional[str]) -> bool:
            """The object k times as far along its viewing ray and k times as large (its
            picture unchanged). With `on`, only when that surface is under its foot there."""
            if untouchable(o, key):
                return False
            b = ed.mesh_bounds(str(o.get("mesh") or ""))
            state = (o.get("position"), o.get("scale"))
            before = box_of(o)
            pos, sc = pinv.slide(ed.t, _v(o.get("position")), _v(o.get("scale"), (1, 1, 1)), k)
            o["position"], o["scale"] = {"x": float(pos[0]), "y": float(pos[1]), "z": float(pos[2])}, {"x": float(sc[0]), "y": float(sc[1]), "z": float(sc[2])}
            ext = ed.object_extent(o)
            dist = distance_of(o)
            nums = {"k": round(float(k), 4)}
            ok, reason, vn = pinv.verdict(before, box_of(o), None, dist, limit)
            nums.update(vn)
            if ok and on is not None and ext is not None:
                foot_y = float(pos[1]) + float(b[0][1]) * float(sc[1])
                sy = ed.surface_y(np.array([ext[2][0], 0.0, ext[2][2]]), on)
                tol = max(0.3, 0.1 * float(ext[1]))
                nums.update({"foot_y": round(foot_y, 2), "surface_y": (round(float(sy), 2) if sy is not None else None), "tolerance_m": round(tol, 2)})
                if sy is None:
                    ok, reason = False, f"there is no {on} under it {dist:.0f} m out along its ray"
                elif abs(foot_y - float(sy)) > tol:
                    ok, reason = False, (f"{dist:.0f} m out along its ray its foot is {foot_y - float(sy):+.1f} m off the {on}: the photograph "
                                         "stands it where it is, at the size it has")
            if not ok:
                o["position"], o["scale"] = state
                reject(key, f"put back: {reason} (wanted: {why})", nums)
                return False
            note = (f"{o.get('name')} slid x{k:.3f} along its viewing ray to {dist:.1f} m"
                    + (f", {ext[1]:.1f} m tall" if ext is not None else "") + "; its picture in the photograph is unchanged")
            self.log_info(f"  slide: {note}")
            applied.append({"key": key, "action": "slide", "note": note, "why": why, "numbers": nums})
            return True

        def override(o: dict, key: str, want_h: Optional[float], want_d: Optional[float], size_f: float, dist_f: float, what: str) -> None:
            """A reviewer's height and/or distance for a standing object."""
            if untouchable(o, key):
                return
            ext = ed.object_extent(o)
            was = float(ext[1])
            bearing, dist = ed.bearing_distance(ext[2])
            ks = []
            if want_h:
                k = float(want_h) / max(was, 1e-6)
                if max(k, 1.0 / k) >= size_f:
                    ks.append((k, f"{what} {was:.1f} m tall against the reviewer's {float(want_h):g} m"))
                else:
                    skipped.append({"key": key, "why": f"{what} {was:.1f} m is within x{size_f:g} of the reviewer's {float(want_h):g} m"})
            if want_d:
                k = float(want_d) / max(dist, 1e-6)
                if max(k, 1.0 / k) >= dist_f:
                    ks.append((k, f"{what} {dist:.0f} m away against the reviewer's {float(want_d):g} m"))
                else:
                    skipped.append({"key": key + ":distance", "why": f"{what} {dist:.0f} m is within x{dist_f:g} of {float(want_d):g} m"})
            if not ks:
                return
            if not pinv.in_frame(box_of(o)):
                # Outside the photograph nothing fixes its picture: sized and moved outright.
                if want_h and any("tall" in w for _, w in ks):
                    do({"action": "scale", "target": o["id"], "height_m": float(want_h), "force": True}, key, ks[0][1] + " (outside the photograph)")
                if want_d and any("away" in w for _, w in ks):
                    do({"action": "move", "target": o["id"], "force": True, "at": {"bearing_deg": bearing, "distance_m": min(float(want_d), limit)}},
                       key + ":distance", ks[-1][1] + " (outside the photograph)")
                return
            on = None if dist >= cfg.far_m else ("water" if str(o.get("mesh") or "").replace("category_mesh_", "").split("_")[0] in WATER_CLASSES else "ground")
            for n_try, (k, w) in enumerate(ks):
                if dist * k > limit:
                    k = limit / dist
                    w += f" (held inside the far limit, {limit:.0f} m)"
                    if abs(k - 1.0) < 0.02:
                        skipped.append({"key": key, "why": "already at the far limit: it cannot stand further off"})
                        continue
                if slide(o, k, key if n_try == 0 else key + ":alt", w, on):
                    return

        def target_of(node_id: str) -> Optional[dict]:
            """The scene object a graph node stands for."""
            n = nodes.get(node_id)
            if str(node_id).startswith("thing_"):
                try:
                    return ed.find(node_id)
                except EditError:
                    pass
            mesh = ((n or {}).get("geometry") or {}).get("mesh")
            p = attr(n, "placed_position") or attr(n, "position")
            if not mesh or not p:
                return None
            same = [o for o in ed.objects if o.get("mesh") == mesh]
            if not same:
                return None
            return min(same, key=lambda o: float(np.linalg.norm(_v(o.get("position")) - np.asarray(p, dtype=float))))

        # 1. things to build
        placed_boxes = []
        placed_objs: list[dict] = []
        photo = context.input_image(ContextKey.INPUT)
        if photo is not None:
            PW, PH = photo.image.size
            for o in ed.objects:
                if isinstance(o.get("sourceIndex"), int):
                    pb = (context.input_object(f"metadata_{o['sourceIndex']}") or {}).get("photo_box")
                    if pb and len(pb) == 4:
                        placed_boxes.append([pb[0] / PW, pb[1] / PH, (pb[0] + pb[2]) / PW, (pb[1] + pb[3]) / PH])
                        placed_objs.append(o)
        # What Structure Placeholders built from the photograph itself (rows of buildings, the
        # skyline behind them): each record carries the part of the photograph it stands for.
        structure_boxes = [r["photo_box"] for r in (context.input_object(ContextKey.STRUCTURE_PLACEHOLDERS) or [])
                           if isinstance(r, dict) and r.get("status") == "placed" and r.get("photo_box")]
        builds = []
        modelled: list[tuple[dict, dict]] = []
        # Recreation (pipeline/urban/recreate.py): the Urban Riverbank's record of the decision.
        try:
            urb = context.input_object("urban_riverbank") or {}
        except Exception:  # noqa: BLE001
            urb = {}
        from pipeline.urban.recreate import wants as _wants
        recreate_stand_ins = _wants(urb.get("recreate"), "stand_ins")
        recreated_banks = bool((urb.get("recreated") or {}).get("banks"))
        model_of: dict = {}
        if recreate_stand_ins:
            counts: dict = {}
            for o in ed.objects:
                m = re.match(r"(category_mesh_([a-z_]+?)_\d+)", str(o.get("mesh") or ""))
                if m and m.group(2) in WATER_CLASSES:
                    counts.setdefault(m.group(2), {}).setdefault(m.group(1), 0)
                    counts[m.group(2)][m.group(1)] += 1
            model_of = {c: max(v, key=v.get) for c, v in counts.items()}
        as_models: list = []
        for it in led["items"]:
            if it.get("kind") != "build":
                continue
            e = it["entry"]
            cls = _slug(e.get("class"))
            if cls in PEOPLE or any(w in PEOPLE for w in _slug(e.get("name")).split("_")):
                skipped.append({"key": it["key"], "why": "people are not built (the scene erases people)"})
            elif cls in LANDFORM_CLASSES and float(e.get("height_m") or 0.0) > cfg.landform_min_m:
                skipped.append({"key": it["key"], "why": f"a {cls} {float(e.get('height_m')):g} m tall is a landform: the terrain's job, not a card's"})
            elif str(e.get("body")) == "kinematic":
                skipped.append({"key": it["key"], "why": "carried or moved by something that is not built (a person's pack, a pole)"})
            elif cls in SURFACE_CLASSES:
                skipped.append({"key": it["key"], "why": f"a {cls} is part of a surface: it needs the region map, not a card"})
            elif not e.get("photo_box") or e.get("position") is None:
                skipped.append({"key": it["key"], "why": "no box foot on a surface to stand it on"})
            elif str(e.get("rests_on") or "").startswith("unbuilt_"):
                skipped.append({"key": it["key"], "why": f"it rests on {e.get('rests_on')}, which is not built"})
            elif _inside_structure(e["photo_box"], structure_boxes):
                skipped.append({"key": it["key"], "why": "Structure Placeholders built it as geometry (a row of buildings or the skyline behind it)"})
            elif any(_iou(e["photo_box"], b) > 0.5 for b in placed_boxes):
                skipped.append({"key": it["key"], "why": "a placed detection now covers its box (built by the object path)"})
                modelled.append((it, placed_objs[int(np.argmax([_iou(e["photo_box"], b) for b in placed_boxes]))]))
            elif cfg.min_salience == "major" and str(e.get("salience")) == "minor":
                skipped.append({"key": it["key"], "why": "minor; the stage is set to build major things only"})
            elif recreate_stand_ins and cls in ("wall", "quay") and recreated_banks:
                skipped.append({"key": it["key"], "why": "the banks are rebuilt as geometry (recreation): no cut-out of a wall stands in front of them"})
            elif recreate_stand_ins and cls in WATER_CLASSES and model_of.get(cls):
                as_models.append(it)
            else:
                builds.append(it)
        # Recreation: the boats the review lists as unbuilt stand as the photograph's own boats, one
        # per photographed boat in its box (recreate.boat_slots), each sized by its own box; copies
        # only where the review counts more than were photographed; barges built as barges.
        if as_models:
            builds += self._recreate_boats(context, ed, do, as_models, model_of, placed_objs, placed_boxes, skipped, urb)
        builds = builds[:cfg.max_cards]
        self._new_bounds: dict = {}
        cards = self._cards(context, builds, skipped) if cfg.build_cards else {}
        ed._mesh_bounds.update(self._new_bounds)     # the editor reads bounds from the stage's inputs; these are new
        for it in builds:
            if it["key"] not in cards:
                continue
            e = it["entry"]
            mesh, cut = cards[it["key"]]
            cls = _slug(e.get("class"))
            on = "water" if (cls in WATER_CLASSES or str(e.get("body")) == "floating") else "ground"
            try:
                p, how = ed.resolve_at({"photo_box": cut}, on)
            except EditError as exc:
                skipped.append({"key": it["key"], "why": f"its foot finds no surface: {exc}"})
                continue
            b_ray, d_ray = ed.bearing_distance(p)
            d_rev = float(np.hypot(e["position"][0] - ed.t[0], e["position"][2] - ed.t[2]))
            if d_rev > 0 and max(d_ray / d_rev, d_rev / max(d_ray, 1e-6)) > cfg.ray_factor:
                # The ray met something else first (a terrace under the camera, a wave of
                # terrain): the review's distance along the same bearing.
                try:
                    p, how2 = ed.resolve_at({"bearing_deg": b_ray, "distance_m": d_rev}, on)
                except EditError as exc:
                    skipped.append({"key": it["key"], "why": f"no surface at the review's distance: {exc}"})
                    continue
                if "no surface under it" in how2:
                    skipped.append({"key": it["key"], "why": f"the foot ray lands {d_ray:.0f} m away, the review says {d_rev:.0f} m, and there is no {on} there"})
                    continue
                how = f"the foot ray lands {d_ray:.0f} m away against the review's {d_rev:.0f} m; stood at the review's: {how2}"
            measured = ed.box_height(cut, p)
            want = float(e["height_m"]) if e.get("height_m") else None
            height = measured if measured is not None else want
            if height is None:
                skipped.append({"key": it["key"], "why": "no height from the box or the reviewer"})
                continue
            note = ""
            if want is not None and measured is not None and max(measured / want, want / measured) > cfg.size_clamp:
                # The box is what the photograph shows: its height there stands, the reviewer's is noted.
                note = f" (the box gives {measured:.1f} m there against the reviewer's {want:g} m; the photograph's is kept)"
            d = np.asarray(p, dtype=float) - ed.t
            yaw = math.degrees(math.atan2(d[0], d[2]))
            do({"action": "place", "mesh": mesh, "class": cls, "name": str(e.get("name") or cls), "on": on,
                "at": {"world": [float(p[0]), float(p[1]), float(p[2])]}, "height_m": round(float(height), 3), "yaw_deg": round(yaw, 2)},
               it["key"], f"the scene graph lists it as seen and not built; {how}{note}")

        # 1b. things the object path modelled since: held to the reviewer's size and distance.
        # The model's size comes from its depth, which for a small thing is the depth of
        # what stands behind it; the review read the thing itself.
        for it, o in modelled:
            e = it["entry"]
            if ed.object_extent(o) is None:
                continue
            want_d = float(np.hypot(e["position"][0] - ed.t[0], e["position"][2] - ed.t[2])) if e.get("position") is not None else None
            override(o, it["key"] + ":size", float(e["height_m"]) if e.get("height_m") else None, want_d or None,
                     cfg.size_clamp, cfg.ray_factor, "modelled")

        # 2. sizes, positions, spurious things
        for it in led["items"]:
            if it.get("kind") != "fix":
                continue
            e = it["entry"]
            node_id, issue = str(e.get("node")), str(e.get("issue"))
            sug = e.get("suggested") if isinstance(e.get("suggested"), dict) else {}
            n = nodes.get(node_id)
            if issue == "spurious":
                if node_id.startswith("pop_"):
                    if ed.population(node_id):
                        do({"action": "edit_population", "population": node_id, "keep_fraction": 0.0}, it["key"],
                           f"the review finds none in the picture: {str(e.get('detail'))[:120]}")
                    else:
                        skipped.append({"key": it["key"], "why": "nothing of it is placed"})
                elif node_id == "treeline":
                    if any(o.get("name") == "treeline" for o in ed.objects):
                        do({"action": "remove", "target": "treeline", "force": True}, it["key"],
                           f"the review finds no treeline in the picture: {str(e.get('detail'))[:120]}")
                    else:
                        skipped.append({"key": it["key"], "why": "no treeline object is in the scene"})
                else:
                    skipped.append({"key": it["key"], "why": "a region or surface: retyping it needs the region map (upstream)"})
                continue
            if issue == "mistyped" and node_id.startswith("surface_"):
                skipped.append({"key": it["key"], "why": "a region's type is set by the region map (upstream)"})
                continue
            if issue == "needs_model":
                skipped.append({"key": it["key"], "why": "a real model is built where the stand-in was (Structure Placeholders for a row, the object path for one thing)"})
                continue
            if issue not in ("wrong_size", "wrong_position"):
                continue
            if node_id.startswith("pop_") or node_id.startswith("asset_"):
                want = sug.get("height_m")
                pop = node_id if node_id.startswith("pop_") else node_id.replace("asset_", "", 1)
                # The height that is compared is the placed instances' own (the graph's mean
                # can be the detections': Iceland's rocks read 4.7 m there and stand 0.4 m).
                hs = [x[1] for x in (ed.object_extent(o) for o in ed.population(pop)) if x is not None]
                was = float(np.median(hs)) if hs else None
                if not was or not want:
                    skipped.append({"key": it["key"], "why": "no built mean height or no suggested height to compare"})
                    continue
                f = float(want) / float(was)
                if max(f, 1.0 / f) < cfg.size_factor:
                    skipped.append({"key": it["key"], "why": f"built {float(was):.2f} m is within x{cfg.size_factor:g} of the reviewer's {float(want):g} m"})
                    continue
                f = float(np.clip(f, 0.1, 10.0))
                seen_n = sum(1 for x in ed.population(pop) if pinv.in_frame(box_of(x)))
                if seen_n:
                    reject(it["key"], f"{seen_n} of them stand in the photograph at the size it shows them: a mean height of "
                                      f"{float(was):.2f} m against the reviewer's {float(want):g} m does not resize them")
                elif ed.population(pop):
                    do({"action": "edit_population", "population": pop, "height_factor": round(f, 4), "width_factor": round(f, 4)},
                       it["key"], f"mean height {float(was):.2f} m against the reviewer's {float(want):g} m")
                else:
                    skipped.append({"key": it["key"], "why": "nothing of it is placed"})
                continue
            o = target_of(node_id)
            if o is None:
                skipped.append({"key": it["key"], "why": "no placed object stands for this node"})
                continue
            if not sug.get("height_m") and not sug.get("distance_m"):
                skipped.append({"key": it["key"], "why": "the review gives no number to move or scale it to"})
                continue
            override(o, it["key"], float(sug["height_m"]) if sug.get("height_m") else None,
                     float(sug["distance_m"]) if sug.get("distance_m") else None, cfg.size_factor, cfg.distance_factor, "built")

        # 3. supports the graph flagged
        for node_id, n in nodes.items():
            notes = " ".join(str(x) for x in (n.get("notes") or []))
            if "rest on nothing" not in notes:
                continue
            key = f"support:{node_id}"
            o = target_of(node_id)
            if o is None:
                continue
            cls = str(n.get("kind") or "")
            ext = ed.object_extent(o)
            if ext is None:
                continue
            c = ext[2]
            on = "water" if cls in WATER_CLASSES else "ground"
            if untouchable(o, key):
                continue
            if pinv.in_frame(box_of(o)) and intr is not None:
                # In the photograph: its foot goes to where its own viewing ray meets the surface.
                bb = ed.mesh_bounds(str(o.get("mesh") or ""))
                foot = np.array([c[0], float(_v(o.get("position"))[1]) + float(bb[0][1]) * float(_v(o.get("scale"), (1, 1, 1))[1]), c[2]])
                uv, z = pinv.project(ed.R, ed.t, intr.fx, intr.fy, intr.px, intr.py, intr.width, intr.height, foot[None, :])
                hit = ed.ray_hit(float(uv[0, 0]), float(uv[0, 1]), on) if z[0] > 0.05 else None
                if hit is None or (on == "water" and hit[1] != "water"):
                    skipped.append({"key": key, "why": f"the ray through its foot meets no {on}: it stays where the photograph has it"})
                    continue
                k = float(np.linalg.norm(hit[0] - ed.t) / max(np.linalg.norm(foot - ed.t), 1e-6))
                if abs(k - 1.0) < 0.01:
                    continue
                if not 0.2 <= k <= 5.0:
                    reject(key, f"its foot's ray meets the {on} x{k:.1f} as far: not a support fix", {"k": round(k, 3)})
                    continue
                slide(o, k, key, f"the graph flags it as resting on nothing; slid along its viewing ray onto the {on}", None)
                continue
            if cls in WATER_CLASSES:
                half = 0.5 * ext[0]

                def afloat(x: float, z: float) -> bool:
                    # the whole length is over water, not only the centre
                    return all(ed.surface_y(np.array([x + dx, 0.0, z + dz]), "water") is not None
                               for dx, dz in ((0, 0), (half, 0), (-half, 0), (0, half), (0, -half)))
                spot = None
                if afloat(float(c[0]), float(c[2])):
                    spot = (float(c[0]), float(c[2]))
                else:
                    for r in np.arange(2.0, cfg.water_search_m + 1e-6, 2.0):
                        ring = [(float(c[0] + r * math.sin(a)), float(c[2] + r * math.cos(a))) for a in np.linspace(0, 2 * math.pi, 24, endpoint=False)]
                        ok = [q for q in ring if afloat(*q)]
                        if ok:
                            spot = ok[0]
                            break
                if spot is None:
                    skipped.append({"key": key, "why": f"no open water within {cfg.water_search_m:g} m to float it on"})
                    continue
                y = ed.surface_y(np.array([spot[0], 0.0, spot[1]]), "water")
                do({"action": "move", "target": o["id"], "on": "water", "at": {"world": [spot[0], float(y), spot[1]]}}, key,
                   "the graph flags it as resting on nothing; set afloat on the nearest open water")
            else:
                do({"action": "move", "target": o["id"], "on": "ground", "at": {"world": [float(c[0]), 0.0, float(c[2])]}}, key,
                   "the graph flags it as resting on nothing; set down on the ground under it")

        for s in skipped:
            self.log_info(f"  not done {s['key']}: {s['why']}")
        self.log_info(f"Graph Build: {len(applied)} action(s) from {len(led['items'])} ledger item(s); {len(skipped)} left undone")
        context.add_scene(ContextKey.SCENE, Scene.decode(ed.scene))
        context.add_object(MARKER, {"ledger_sha": sha, "applied": applied, "skipped": skipped,
                                    **({"recreated_boats": self._boats} if getattr(self, "_boats", None) else {})})
        if run_dir is not None:
            try:
                (run_dir / LEDGER_FILE).write_text(json.dumps({**led, "applied": applied, "skipped": skipped,
                                                               "time": time.strftime("%Y-%m-%dT%H:%M:%S")}, indent=1, default=str), encoding="utf-8")
            except Exception as exc:  # noqa: BLE001
                self.log_warning(f"Graph Build: ledger not written ({type(exc).__name__}: {exc})")
        self.finish_progress(task)
        return context
