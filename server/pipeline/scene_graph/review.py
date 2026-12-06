"""What the built geometry cannot tell the scene graph, and a tidy of what it can.

Two halves, both on the CPU.

`tidy` works from the graph alone: the many meshes one builder made (quay wall, paving,
facades, roofs) become the parts of one structure node and stop being each other's
neighbours; each plant asset gets its parts (trunk, crown, bloom) with their share of the
height and the mass; the grass field gets an asset; each water body its flow and an open
bed; each population a compact table of its instances.

`agent_review` shows a vision model the photograph beside a listing of the graph and asks
three things: what is in the picture that has no node (hikers, carriages, a row of houses,
a trail, a fountain), which nodes are wrong (size, type, a duplicate, something that is
not in the picture), and which relations between things it can see that geometry cannot
(moored to, pulled by, holds). The reply is cached by photograph and graph listing, so a
graph that has not changed is never read twice. `apply_review` adds the missing objects as
nodes with status `unbuilt` and evidence `agent-visible`, placed by sending the foot of
their box in the photograph down the camera's ray to the built ground; applies the
corrections that are facts about the graph (a kind, a duplicate, a spurious flag); and
writes everything that needs geometry (an object to build, a size to fix) to a to-do
list for a later round. Nothing is invented on the way: a corrected size is recorded
beside the built one, not written over it.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np

from pipeline.scene_graph import physical
from pipeline.scene_graph.graph import Node, SceneGraph

ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = ROOT / "cache" / "scene_graph_review"
TODO_FILE = "scene_graph_todo.json"
REVIEW_VERSION = 6
DEFAULT_MODEL = "anthropic:claude-sonnet-5-5"
SOURCE = "agent review"
INSTANCE_ROWS_MAX = 6000

AGENT_RELATIONS = ["rests_on", "floats_in", "rooted_in", "attached_to", "part_of", "moored_to", "holds",
                   "pulled_by", "grows_along", "leans_on", "contains", "adjacent"]
MOVES = ["none", "wind_sway", "floats", "flows", "rigid", "walks", "rolls"]
BODIES = ["static", "rooted", "floating", "dynamic", "kinematic"]
NOT_OBJECTS = {"sky", "cloud", "clouds", "shadow", "shadows", "reflection", "reflections", "wave", "waves", "wake", "light", "haze", "fog"}
ISSUES = ["wrong_size", "wrong_position", "mistyped", "spurious", "duplicate", "wrong_material", "needs_model"]

SYSTEM = (
    "You review a scene graph built from one photograph (or painting). The graph will drive a physics engine: "
    "rigid bodies, a wind field that bends plants, a height-field water simulation. You are given the picture and "
    "a listing of the graph's nodes and relations. Report only what you can see in the picture. Be concrete and "
    "conservative: a node that stands for a group (Population, Surface, Backdrop) already covers the like things "
    "in it; do not list those again. The built scene runs all the way round the camera: nodes behind, beside or "
    "under the camera (negative z, or outside the picture's field of view) are the pipeline's guess at what the "
    "picture does not show, and are not errors. Sizes are real-world metres for ONE item. Boxes are fractions of the picture, "
    "[left, top, right, bottom], origin at the top left; for a group give the box round the whole group.")

USER = (
    "The scene graph:\n{listing}\n\n"
    "First match what you see to the listing: a pop_* node stands for every plant of its kind, a thing_* or "
    "landmark_* node for the object it names, even when its size or place is off (that is a correction, not a "
    "missing object).\n"
    "1. missing: every distinct object or group of objects visible in the picture that no node stands for (people, "
    "vehicles, animals, buildings or rows of buildings, walls, paths and trails, fountains and other water, rocks, "
    "furniture, signs, things people carry). Up to 16, most important first. Ground cover (grass, moss, sand, snow, "
    "paving) and open water that a Surface node already covers is not missing. For `class` use one of these when it "
    "truly fits, else your own plain word (person, trail, backpack, pole, horse, sign): {classes}.\n"
    "Not objects: the sky, clouds, shadows, reflections, waves and wakes.\n"
    "2. corrections: nodes inside the picture's view that are wrong: a size or position that cannot be right for what the picture shows, a "
    "wrong type (water typed as a trail), a node for something that is not in the picture at all, a second node "
    "for the same thing, a wrong material. Up to 14. Give the node id exactly as listed.\n"
    "A node listed with `built_as` is a stand-in: the picture's own pixels on a flat card or a plain block, right only "
    "from where the picture was taken. When such a node is a subject of the picture that a viewer walking through the "
    "scene would see from the side (a house in a row, a vehicle, a statue, a boat), give the issue `needs_model`: it "
    "is then rebuilt as a real 3D model. For a row, name the row's node once, not each block, and give `parts`: one "
    "tight box per building of the row, left to right, each round the whole of ONE building (roof to foot) and no "
    "more. Not for distant background (a skyline, far hills), which a stand-in serves.\n"
    "A node whose `built_as` says nothing was built is only a name: no geometry stands there. When you can see it in "
    "the picture, give it `needs_model` with ONE box in `parts` round the whole of it (roof to foot, side to side); it "
    "is then built as a 3D model from that part of the picture.\n"
    "3. relations: physical relations you can see between two things that the graph does not state (a boat moored "
    "to a quay, a carriage pulled by a horse, a person holding a pole, a vine growing along a wall, a thing resting "
    "on another). Up to 14. Use node ids as listed, or `new:<n>` for the n-th item of your missing list (from 0).")

SCHEMA = {"type": "object", "required": ["missing", "corrections", "relations"], "properties": {
    "missing": {"type": "array", "items": {"type": "object", "required": ["name", "class", "box", "height_m", "moves", "body"], "properties": {
        "name": {"type": "string"}, "class": {"type": "string", "description": "one or two words, lower case"},
        "count": {"type": "integer", "description": "how many of them the box holds"},
        "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
        "height_m": {"type": "number"}, "width_m": {"type": "number"}, "length_m": {"type": "number"},
        "rests_on": {"type": "string", "description": "a node id from the listing, or a few words"},
        "material": {"type": "string"},
        "moves": {"type": "string", "enum": MOVES}, "body": {"type": "string", "enum": BODIES},
        "salience": {"type": "string", "enum": ["hero", "major", "minor"]},
        "model": {"type": "boolean", "description": "true when it must be a real 3D model, not a flat cut-out: a subject a viewer would walk round"},
        "note": {"type": "string"}}}},
    "corrections": {"type": "array", "items": {"type": "object", "required": ["node", "issue", "detail"], "properties": {
        "node": {"type": "string"}, "issue": {"type": "string", "enum": ISSUES}, "detail": {"type": "string"},
        "new_kind": {"type": "string"}, "duplicate_of": {"type": "string"},
        "parts": {"type": "array", "description": "needs_model on a row: one box per building, left to right",
                  "items": {"type": "object", "required": ["box"], "properties": {
                      "name": {"type": "string"}, "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}}}},
        "height_m": {"type": "number"}, "distance_m": {"type": "number"}, "material": {"type": "string"}}}},
    "relations": {"type": "array", "items": {"type": "object", "required": ["s", "p", "o"], "properties": {
        "s": {"type": "string"}, "p": {"type": "string", "enum": AGENT_RELATIONS}, "o": {"type": "string"},
        "note": {"type": "string"}}}}}}

PLANT_CLASSES = ("tree", "bush", "shrub", "flower", "plant", "reed", "grass_tuft")
# class -> parts: (name, share of height from the foot [from, to], share of mass, what it does in wind)
PLANT_PARTS = {
    "tree": (("trunk", (0.0, 0.4), 0.55, "bends least; carries the crown"),
             ("crown", (0.3, 1.0), 0.45, "branches and leaves: most of the drag, flutters")),
    "conifer": (("trunk", (0.0, 1.0), 0.6, "runs the whole height; bends as one pole"),
                ("crown", (0.12, 1.0), 0.4, "tiers of branches round the trunk: the drag")),
    "bush": (("stems", (0.0, 0.5), 0.5, "many short stems from the root"),
             ("foliage", (0.2, 1.0), 0.5, "the drag; shakes more than it bends")),
    "flower": (("stem", (0.0, 0.75), 0.35, "a slender stalk: bends from the foot"),
               ("foliage", (0.0, 0.5), 0.35, "leaves near the foot"),
               ("bloom", (0.6, 1.0), 0.3, "the head: a mass at the tip that sets the sway")),
}
PLANT_PARTS["shrub"] = PLANT_PARTS["bush"]
PLANT_PARTS["plant"] = PLANT_PARTS["flower"]
PLANT_PARTS["reed"] = (("stem", (0.0, 1.0), 0.8, "one stalk"), ("head", (0.8, 1.0), 0.2, "a plume at the tip"))
CONIFER_WORDS = ("fir", "spruce", "pine", "conifer", "cypress", "cedar", "larch", "spire", "abies", "picea", "pinus")


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")[:40] or "thing"


def _r(v: Any, nd: int = 3) -> Any:
    if isinstance(v, (float, np.floating)):
        return round(float(v), nd) if math.isfinite(float(v)) else None
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_r(x, nd) for x in v]
    return v


# ── tidy: from the graph alone ────────────────────────────────────────────────────────────

def _collapse_structures(g: SceneGraph) -> dict:
    """Meshes one builder made, per material, are the parts of one structure: related to it
    by part_of, and no longer each other's neighbours (48 of Paris's 55 `adjacent`)."""
    pieces = [n for n in g.nodes.values() if n.id.startswith("built_") and n.type == "Thing"]
    if len(pieces) < 2:
        return {}
    ids = {n.id for n in pieces}
    child_of = {r.subject: r.object for r in g.relations if r.predicate == "part_of" and r.subject in ids and r.object in ids}
    groups: dict[str, list[Node]] = {}
    for n in pieces:
        if n.id in child_of:
            continue
        m = re.match(r"built_([a-z]+)_", n.id)
        groups.setdefault(m.group(1) if m else "built", []).append(n)
    out = {"structures": 0, "adjacent_dropped": 0}
    for prefix, tops in groups.items():
        if len(tops) < 2:
            continue
        sid = f"structure_{prefix}"
        members = {n.id for n in tops} | {c for c, p in child_of.items() if p in {n.id for n in tops}}
        los, his = [], []
        for n in tops:
            p, s = n.get("position"), n.get("size_m")
            if isinstance(p, list) and isinstance(s, list) and len(p) == 3 and len(s) == 3:
                los.append([p[0] - s[0] / 2, p[1], p[2] - s[2] / 2])
                his.append([p[0] + s[0] / 2, p[1] + s[1], p[2] + s[2] / 2])
        world = g.nodes.get("world")
        place = str(world.get("place_kind") or "") if world is not None else ""
        st = g.add(Node(sid, "Thing", "built works", f"{prefix} works" + (f" ({place})" if place else "")))
        st.affordances = ["collides"]
        st.set("status", "built", "measured", "", 1.0, "Scene Generation")
        st.set("pieces", sorted(n.id for n in tops), "measured", "", 1.0, "Scene Generation")
        st.set("body", "static", "default", "", 0.8, "physical priors")
        st.set("means", "the walls, paving, facades and roofs one stage built as one continuous structure; "
                        "each piece is a mesh per material, not a separate object", "default", "", 1.0, SOURCE)
        if los:
            lo, hi = np.min(np.array(los), axis=0), np.max(np.array(his), axis=0)
            st.set("size_m", _r(hi - lo, 2), "measured", "m", 1.0, "Scene Generation")
            st.set("position", _r([(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2], 2), "measured", "m", 1.0, "Scene Generation")
        mass = sum(float(n.get("mass_kg") or 0) for n in tops)
        if mass:
            st.set("mass_kg", float(f"{mass:.4g}"), "default", "kg", 0.4, "physical priors")
        for n in tops:
            g.relate(n.id, "part_of", sid, "measured", "Scene Generation")
        keep, moved = [], set()
        for r in g.relations:
            inside = r.subject in members and r.object in members
            if r.predicate == "adjacent" and inside:
                out["adjacent_dropped"] += 1
                continue
            # a neighbour of one piece is a neighbour of the structure, once
            if r.predicate == "adjacent" and (r.subject in members) != (r.object in members):
                other = r.object if r.subject in members else r.subject
                out["adjacent_dropped"] += 1
                if other not in moved:
                    moved.add(other)
                    r.subject, r.object = sid, other
                    keep.append(r)
                continue
            keep.append(r)
        g.relations[:] = keep
        st.set("internal_contacts", out["adjacent_dropped"], "measured", "", 1.0, "Scene Generation")
        out["structures"] += 1
    return out


def _plant_parts(g: SceneGraph) -> int:
    added = 0
    for a in list(g.by_type("Asset")):
        cls = str(a.get("class") or "")
        key = str((a.geometry or {}).get("mesh") or a.get("physical_key") or a.id)
        if not cls:
            cls = physical.model_class(key)[0]
        if cls not in PLANT_PARTS or a.kind == "part":
            continue
        text = " ".join(str(x) for x in (a.name, a.kind, a.get("phrase"))).lower()
        table = PLANT_PARTS["conifer"] if cls == "tree" and any(w in text for w in CONIFER_WORDS) else PLANT_PARTS[cls]
        size = a.get("size_m")
        height = float(a.get("height_m") or (size[1] if isinstance(size, list) and len(size) == 3 else 0) or 0)
        mass = a.get("mass_kg")
        colours = a.get("parts") if isinstance(a.get("parts"), dict) else {}
        names = []
        for name, (h0, h1), share, role in table:
            pid = f"{a.id}_part_{name}"
            if pid in g.nodes:
                continue
            p = g.add(Node(pid, "Asset", "part", f"{name} of {a.name}"))
            p.set("part", name, "default", "", 0.6, "class priors")
            p.set("height_share", [h0, h1], "default", "", 0.5, "class priors")
            if height:
                p.set("height_span_m", _r([h0 * height, h1 * height], 3), "default", "m", 0.5, "class priors")
            p.set("mass_share", share, "default", "", 0.4, "class priors")
            if isinstance(mass, (int, float)):
                p.set("mass_kg", float(f"{mass * share:.3g}"), "default", "kg", 0.4, "class priors")
            p.set("role_in_wind", role, "default", "", 0.6, "class priors")
            c = colours.get(name) or colours.get({"crown": "foliage", "stems": "stem", "trunk": "stem", "head": "bloom"}.get(name, ""))
            if isinstance(c, dict) and c.get("colour_rgb"):
                p.set("colour_rgb", c["colour_rgb"], "measured", "", 0.8, "Species Assets")
            p.set("in_mesh", "not separated: the model is one mesh; this part is a span of its height", "measured", "", 1.0, "Species Assets")
            for k, unit in (("stiffness", "N/m"), ("damping", "")):
                p.set(f"dynamics.{k}", None, "unknown", unit, 0.0, "")
            g.relate(pid, "part_of", a.id, "default", "class priors")
            names.append(name)
            added += 1
        if names:
            a.set("part_nodes", names, "default", "", 0.6, "class priors")
    return added


def _grass_asset(g: SceneGraph) -> bool:
    n = g.nodes.get("grass")
    if n is None or not n.get("present") or "asset_grass_blade" in g.nodes:
        return False
    a = g.add(Node("asset_grass_blade", "Asset", "blade", "grass blade (instanced tuft)"))
    tufts = n.get("tuftsPerSquareMeter") or n.get("tufts_per_m2")
    blades = n.get("bladesPerTuft")
    width = n.get("bladeWidthMeters")
    height = next((n.get(k) for k in ("bladeHeightMeters", "heightMeters", "blade_height_m", "height_m") if isinstance(n.get(k), (int, float))), None)
    prior = physical.PRIORS.get("grass_tuft") or {}
    if height is None:
        height, hev = 0.25, "default"
    else:
        hev = "measured"
    a.set("height_m", _r(height), hev, "m", 1.0 if hev == "measured" else 0.3, "Grass Cover")
    if width:
        a.set("blade_width_m", _r(width, 4), "measured", "m", 1.0, "Grass Cover")
    if tufts:
        a.set("tufts_per_m2", tufts, "measured", "per m2", 1.0, "Grass Cover")
    if blades:
        a.set("blades_per_tuft", blades, "measured", "", 1.0, "Grass Cover")
    area = n.get("grass_area_m2")
    dens = n.get("mean_density")
    if tufts and area:
        count = float(tufts) * float(area) * float(dens if isinstance(dens, (int, float)) else 1.0)
        a.set("instances", int(round(count)), "fitted", "", 0.6, "Grass Cover")
        a.set("instances_from", "tufts per m2 x grass area x mean density; drawn from the density field, never placed one by one", "measured", "", 1.0, "Grass Cover")
    a.set("material", prior.get("material", "plant tissue"), "default", "", 0.5, "physical priors")
    a.set("density_kg_m3", prior.get("density", 700), "default", "kg/m3", 0.5, "physical priors")
    a.set("body", "rooted", "default", "", 0.6, "physical priors")
    a.set("collider", "none", "default", "", 0.6, "physical priors")
    mass = float(height) * float(width or 0.004) * 0.0003 * float(prior.get("density", 700)) * float(blades or 1)
    a.set("mass_kg", float(f"{mass:.3g}"), "default", "kg", 0.3, "physical priors")
    a.set("dynamics.body", "rooted", "default", "", 0.5, "physical priors")
    a.set("dynamics.response", "sways in the wind", "default", "", 0.5, "physical priors")
    a.set("dynamics.anchor", "the foot of each tuft", "default", "", 1.0, "Grass Cover")
    for k, unit in (("dynamics.stiffness", "N/m"), ("dynamics.damping", ""), ("dynamics.natural_frequency_hz", "Hz")):
        a.set(k, None, "unknown", unit, 0.0, "")
    a.affordances = ["animated"]
    g.relate("grass", "made_of", a.id, "measured", "Grass Cover")
    for s in ("surface_vegetation", "ground"):
        if s in g.nodes:
            g.relate(a.id, "rooted_in", s, "measured", "Grass Cover")
            break
    return True


def _water_bodies(g: SceneGraph) -> int:
    w = g.nodes.get("water")
    n_done = 0
    for b in g.nodes.values():
        if not b.id.startswith("water_body_"):
            continue
        if w is not None:
            for k in ("flow_kind", "flow_dir_deg", "flow_speed_ms", "flow_max_speed_ms", "depth_median_m", "depth_max_m"):
                a = w.attrs.get(k)
                if a is not None and k not in b.attrs:
                    b.set(k, a.value, a.evidence, a.unit, min(a.confidence, 0.5), f"the water as a whole ({a.source})")
        if "bed" not in b.attrs:
            b.set("bed", None, "unknown", "", 0.0, "")
            b.notes.append("[review] the bed under the water was never observed: depth is the surface minus a built bed")
        if "body" not in b.attrs:
            b.set("body", "fluid (height field)", "default", "", 0.6, "physical priors")
            b.set("material", "water", "default", "", 1.0, "physical priors")
            b.set("density_kg_m3", 1000, "default", "kg/m3", 1.0, "physical priors")
        n_done += 1
    return n_done


def _instance_tables(g: SceneGraph, models: list[dict], rows: list[list]) -> int:
    """Per population (and per group of like things): its instances as one compact table."""
    by_owner: dict[str, list[list]] = {}
    for r in rows:
        try:
            m = models[r[5]]
        except Exception:
            continue
        owner = m.get("owner") or ""
        node = g.nodes.get(owner)
        if node is None or node.type != "Population":
            continue
        by_owner.setdefault(owner, []).append([r[0], r[2], r[1], r[4], str(m.get("node") or m.get("key") or "")])
    for owner, rws in by_owner.items():
        n = g.nodes[owner]
        total = len(rws)
        if total > INSTANCE_ROWS_MAX:
            step = total / INSTANCE_ROWS_MAX
            rws = [rws[int(i * step)] for i in range(INSTANCE_ROWS_MAX)]
        assets = sorted({r[4] for r in rws})
        idx = {a: i for i, a in enumerate(assets)}
        n.set("instance_table", {"cols": ["x_m", "y_m", "z_m", "scale", "asset"], "assets": assets, "total": total,
                                 "rows": [[_r(r[0], 2), _r(r[1], 2), _r(r[2], 2), _r(r[3], 3), idx[r[4]]] for r in rws]},
              "measured", "", 1.0, "Scene Generation")
        n.set("instances", total, "measured", "", 1.0, "Scene Generation")
    return len(by_owner)


def tidy(g: SceneGraph, models: list[dict], rows: list[list]) -> dict:
    stats: dict[str, Any] = {}
    for name, fn in (("structures", lambda: _collapse_structures(g)), ("plant_parts", lambda: _plant_parts(g)),
                     ("grass_asset", lambda: _grass_asset(g)), ("water_bodies", lambda: _water_bodies(g)),
                     ("instance_tables", lambda: _instance_tables(g, models, rows))):
        try:
            stats[name] = fn()
        except Exception as e:  # one tidy failing leaves the others and the graph standing
            stats[name] = f"failed ({type(e).__name__}: {e})"
    g.meta["tidy"] = stats
    return stats


# ── the agent's reading ───────────────────────────────────────────────────────────────

LIST_KEEP = ("position", "distance_m", "height_m", "width_m", "size_m", "count", "instances", "area_m2", "mean_height_m",
             "median_distance_m", "bearing_deg", "material", "body", "mass_kg", "place_name", "place_kind", "flow_kind",
             "status", "terrain_kind", "placed", "plan_species")


def built_as(n) -> Optional[str]:
    """What kind of stand-in a node's geometry is, or None for a real model or no geometry."""
    key = str(n.get("physical_key") or n.name or "")
    if key.startswith("graph_card_") or key.startswith("landmark_card") or key.startswith("photo_card"):
        return "flat cut-out of the picture"
    if key.startswith("structure_"):
        return "the far picture on a curved wall" if key.endswith("_skyline") else "plain block carrying the picture"
    if n.type == "Mass" and str(n.get("material") or "").endswith("(placeholder volume)"):
        return "plain block"
    if not_built(n):
        return NOT_BUILT
    return None


NOT_BUILT = "nothing: named from the picture, never built"


def not_built(n) -> bool:
    """A landmark the plan read from the picture that no geometry stands for."""
    return (str(n.id).startswith("landmark_") and n.type == "Mass" and not (n.geometry or {}).get("mesh")
            and not n.get("physical_key") and not n.get("placed"))


def listing(g: SceneGraph) -> str:
    lines = ["Positions are metres, camera at the origin, +Z along the view, +X right, +Y up.", "NODES"]
    for n in g.nodes.values():
        if n.kind == "part":
            continue
        kept = {}
        for k in LIST_KEEP:
            v = n.get(k)
            if v is None:
                continue
            kept[k] = _r(v, 1) if not isinstance(v, str) else v[:70]
            if isinstance(kept[k], list) and len(kept[k]) > 6:
                kept[k] = kept[k][:6]
        if built_as(n):
            kept["built_as"] = built_as(n)
        lines.append(f"- {n.id} | {n.type} | {n.kind} | {str(n.name)[:60]}" + (f" | {json.dumps(kept, separators=(',', ':'))}" if kept else ""))
    lines.append("RELATIONS")
    for r in g.relations:
        if r.subject in g.nodes and g.nodes[r.subject].kind == "part":
            continue
        lines.append(f"- {r.subject} {r.predicate} {r.object}")
    return "\n".join(lines)


def _photo(run_dir: Path):
    from PIL import Image
    p = Path(run_dir) / "input.png"
    return Image.open(p).convert("RGB") if p.is_file() else None


def agent_review(run_dir: Path, g: SceneGraph, mode: str = "cached", model_id: str = DEFAULT_MODEL,
                 log=None, max_usd: float = 1.0) -> Optional[dict]:
    """The model's review of this graph, from the cache or (mode `call`) from one paid call.
    `cached` falls back to the newest review of the same photograph when the graph has
    changed since; ids it names that no longer exist are skipped when it is applied."""
    if mode not in ("cached", "call"):
        return None
    text = listing(g)
    sha = g.photo_sha256 or hashlib.sha256((Path(run_dir) / "input.png").read_bytes()).hexdigest()
    key = f"{sha[:16]}_{hashlib.sha256((str(REVIEW_VERSION) + model_id + text).encode()).hexdigest()[:16]}"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    hit = CACHE_DIR / f"{key}.json"
    if hit.is_file():
        d = json.loads(hit.read_text())
        d["cache"] = "hit"
        return d
    if mode == "cached":
        older = sorted(CACHE_DIR.glob(f"{sha[:16]}_*.json"), key=lambda p: p.stat().st_mtime)
        if older:
            d = json.loads(older[-1].read_text())
            d["cache"] = "older review of the same photograph"
            return d
        return None
    photo = _photo(run_dir)
    if photo is None:
        return None
    from pipeline.scene_plan.client import PlanModel, SpendLedger
    ledger = SpendLedger(CACHE_DIR, max_usd)
    ledger.check(0.15, "Scene Graph review")
    model = PlanModel(model_id)
    classes = ", ".join(sorted(k for k in physical.PRIORS if "_" not in k))
    user = USER.replace("{listing}", text).replace("{classes}", classes)
    reply = model.read_photo(photo, SYSTEM, user, "record_review", SCHEMA, max_tokens=8000,
                             purpose="Record the review of the scene graph against the picture.")
    data = reply.data
    out = {"version": REVIEW_VERSION, "model": reply.model, "key": key, "usd": round(reply.usd, 4),
           "missing": [m for m in data.get("missing") or [] if isinstance(m, dict)],
           "corrections": [c for c in data.get("corrections") or [] if isinstance(c, dict)],
           "relations": [r for r in data.get("relations") or [] if isinstance(r, dict)]}
    hit.write_text(json.dumps(out, indent=1))
    ledger.record("Scene Graph", reply, key, "graph review")
    if log:
        log(f"Scene Graph review: one {reply.model} call (${reply.usd:.3f}), {len(out['missing'])} missing, "
            f"{len(out['corrections'])} correction(s), {len(out['relations'])} relation(s)")
    out["cache"] = "miss"
    return out


# ── placing a box from the photograph ────────────────────────────────────────────────────

class _Camera:
    """The photograph's rays in the scene frame, checked against the run's own detections:
    the pitch is the one that sends their boxes where the pipeline put them."""

    def __init__(self, g: SceneGraph, detections: list[tuple[list, list]], photo_wh: tuple[int, int]):
        cam = g.nodes.get("camera")
        size = cam.get("image_size") if cam is not None else None
        fx = cam.get("fx") if cam is not None else None
        fy = cam.get("fy") if cam is not None else None
        fov = cam.get("fov_deg") if cam is not None else None
        W, H = photo_wh
        if size and fx and fy:
            self.tx, self.ty = (size[0] / 2.0) / float(fx), (size[1] / 2.0) / float(fy)
        else:
            self.tx = math.tan(math.radians(float(fov or 60.0)) / 2.0)
            self.ty = self.tx * H / max(W, 1)
        offs = []
        for box, pos in detections:   # box as fractions [x, y, w, h]; pos the object's placed position
            v = box[1] + box[3] / 2.0
            d = math.hypot(pos[0], pos[2])
            if d < 0.5:
                continue
            offs.append(math.atan2(pos[1], d) - math.atan((1 - 2 * v) * self.ty))
        if len(offs) >= 3:
            self.pitch, self.pitch_from = float(np.median(offs)), f"{len(offs)} detections"
        else:
            p = cam.get("pitch_deg") if cam is not None else None
            self.pitch, self.pitch_from = math.radians(float(p or 0.0)), "the plan's camera pitch"

    def project(self, pos) -> Optional[tuple[float, float]]:
        """Where a scene point falls in the picture, as fractions; None behind the camera."""
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        x, Y, Z = float(pos[0]), float(pos[1]), float(pos[2])
        y, z = Y * c - Z * s, Y * s + Z * c
        if z <= 0.05:
            return None
        return (x / z / self.tx + 1) / 2, (1 - y / z / self.ty) / 2

    def sees(self, pos, margin: float = 0.08) -> bool:
        uv = self.project(pos)
        return uv is not None and -margin <= uv[0] <= 1 + margin and -margin <= uv[1] <= 1 + margin

    def ray(self, u: float, v: float) -> np.ndarray:
        x, y = (2 * u - 1) * self.tx, (1 - 2 * v) * self.ty
        c, s = math.cos(self.pitch), math.sin(self.pitch)
        d = np.array([x, y * c + s, -y * s + c])
        return d / np.linalg.norm(d)


def _ground_hit(ray: np.ndarray, height: Optional[np.ndarray], size_m: float, floor: Optional[float]) -> Optional[np.ndarray]:
    """Where a ray from the camera first meets the built ground (or the water's surface)."""
    if height is None or size_m <= 0:
        return None
    n = height.shape[0]
    cell = size_m / n
    t = 0.3
    prev = None
    while t < 0.7 * size_m:
        p = ray * t
        r, c = int((p[2] + size_m / 2) / cell), int((p[0] + size_m / 2) / cell)
        if not (0 <= r < n and 0 <= c < n):
            return None
        y = float(height[r, c])
        if math.isfinite(y):
            if floor is not None:
                y = max(y, floor)
            if p[1] <= y:
                if prev is not None:
                    return (prev + p) / 2.0
                return p
        prev = p
        t *= 1.03
    return None


def _resolve(ref: str, g: SceneGraph, new_ids: list[str]) -> Optional[str]:
    ref = str(ref or "").strip()
    m = re.match(r"new:\s*(\d+)$", ref)
    if m:
        i = int(m.group(1))
        return new_ids[i] if 0 <= i < len(new_ids) and new_ids[i] else None
    return ref if ref in g.nodes else None


def apply_review(g: SceneGraph, review: dict, run: Any, detections: list[tuple[list, list]],
                 photo_wh: tuple[int, int]) -> dict:
    """Write the review into the graph. Returns the to-do list (objects to build, geometry
    to fix) and counts."""
    cam = _Camera(g, detections, photo_wh)
    height = None
    try:
        height = run.array("height_map")
    except Exception:
        pass
    params = run.obj("height_map_params", warn=False) or {}
    size_m = float(params.get("grid_size_meters") or 0)
    water = g.nodes.get("water")
    water_y = None
    if water is not None and isinstance(water.get("level_below_camera_m"), (int, float)):
        water_y = -float(water.get("level_below_camera_m"))
    todo_build, todo_fix, applied = [], [], []

    def where(n: Node):
        p = n.get("position")
        if isinstance(p, list) and len(p) == 3:
            return p
        b, d = n.get("bearing_deg"), n.get("distance_m") or n.get("placed_distance_m")
        if isinstance(b, (int, float)) and isinstance(d, (int, float)):
            return [d * math.sin(math.radians(b)), 0.0, d * math.cos(math.radians(b))]
        return None

    def in_view(n: Node) -> Optional[bool]:
        """True/False when the node has a place (or placed instances); None when it has none."""
        p = where(n)
        if p is not None:
            if cam.sees(p):
                return True
            return False
        t = n.get("instance_table")
        if isinstance(t, dict) and t.get("rows"):
            return any(cam.sees(r[:3]) for r in t["rows"][:2000])
        return None

    existing = [(n, where(n)) for n in g.nodes.values() if n.type in ("Thing", "Mass", "Linear") and where(n) is not None]
    counts = {"unbuilt": 0, "already_nodes": 0, "outside_view": 0, "retyped": 0, "spurious": 0, "merged": 0, "geometry_flagged": 0, "relations": 0, "skipped": 0}

    # 1. what is in the picture and not in the graph
    new_ids: list[str] = []
    deferred: list[tuple[str, str, str]] = []
    covered: list[dict] = []
    overlaps: dict[str, list[str]] = {}
    for i, m in enumerate(review.get("missing") or []):
        box = m.get("box")
        name = str(m.get("name") or m.get("class") or "object")
        cls = _slug(m.get("class") or "object")
        if not (isinstance(box, list) and len(box) == 4 and all(isinstance(v, (int, float)) for v in box)):
            new_ids.append("")
            counts["skipped"] += 1
            continue
        x0, y0, x1, y1 = (min(max(float(v), 0.0), 1.0) for v in box)
        if x1 <= x0 or y1 <= y0:
            new_ids.append("")
            counts["skipped"] += 1
            continue
        if cls in NOT_OBJECTS or set(re.findall(r"[a-z]+", name.lower())) & NOT_OBJECTS and cls not in physical.PRIORS:
            new_ids.append("")
            counts["skipped"] += 1
            continue
        # already a node: a thing of the same kind that falls inside this box in the picture
        stem = cls.rstrip("s")
        same = []
        for n0, p0 in existing:
            uv = cam.project(p0)
            text0 = (str(n0.kind) + " " + str(n0.name)).lower()
            if uv and x0 - 0.04 <= uv[0] <= x1 + 0.04 and y0 - 0.15 <= uv[1] <= y1 + 0.15 and (stem in text0 or any(
                    w in text0 for w in re.findall(r"[a-z]{4,}", name.lower()) if w not in ("left", "right", "distant", "foreground", "with", "bank"))):
                same.append(n0.id)
        pop = g.nodes.get(f"pop_{cls}") or g.nodes.get(f"pop_{stem}")
        if int(m.get("count") or 1) <= 1 and same:
            new_ids.append(same[0])
            covered.append({"name": name, "node": same[0]})
            counts["already_nodes"] += 1
            continue
        if pop is not None and str(m.get("body") or "") == "rooted":
            new_ids.append(pop.id)
            pop.notes.append(f"[review] the picture shows {name} ({m.get('count') or 'some'}) in box {_r([x0, y0, x1, y1], 2)}"
                             + (f", about {m.get('height_m')} m tall" if m.get("height_m") else ""))
            covered.append({"name": name, "node": pop.id})
            counts["already_nodes"] += 1
            continue
        nid = f"unbuilt_{i}_{_slug(name)}"
        new_ids.append(nid)
        if same:
            overlaps[nid] = same
        moves, body = str(m.get("moves") or "none"), str(m.get("body") or "static")
        is_water = moves == "flows" or cls in ("fountain", "pond", "stream", "river", "water", "waterfall", "pool", "channel")
        words = set(re.findall(r"[a-z]+", (name + " " + cls).lower()))
        is_line = bool(words & {"trail", "path", "road", "track", "footpath", "pathway", "lane", "street", "avenue", "boulevard"}) and not (
            words & {"car", "cart", "carriage", "sign", "lamp", "person", "people", "wall", "house", "building", "tree", "rock", "outcrop",
                     "boulder", "cliff", "bench", "hiker", "hikers", "island", "refuge"})
        n = g.add(Node(nid, "Surface" if is_water else ("Linear" if is_line else "Thing"), cls.replace("_", " "), name))
        n.set("status", "unbuilt", "agent-visible", "", 0.7, SOURCE)
        n.set("photo_box", _r([x0, y0, x1, y1], 3), "agent-visible", "fraction", 0.6, SOURCE)
        count = int(m.get("count") or 1)
        if count > 1:
            n.set("count", count, "agent-visible", "", 0.5, SOURCE)
        h = float(m.get("height_m") or 0) or None
        w = float(m.get("width_m") or 0) or None
        ln = float(m.get("length_m") or 0) or None
        if h:
            n.set("height_m", _r(h), "agent-visible", "m", 0.5, SOURCE)
        if w:
            n.set("width_m", _r(w), "agent-visible", "m", 0.5, SOURCE)
        if ln:
            n.set("length_m", _r(ln), "agent-visible", "m", 0.5, SOURCE)
        # where: the foot of the box down the camera's ray to the ground, or by its size
        foot = cam.ray((x0 + x1) / 2, y1)
        top = cam.ray((x0 + x1) / 2, y0)
        hit = _ground_hit(foot, height, size_m, water_y)
        d_size = None
        if h and count == 1:
            e0, e1 = math.asin(max(-1, min(1, foot[1]))), math.asin(max(-1, min(1, top[1])))
            if abs(math.tan(e1) - math.tan(e0)) > 1e-3:
                d_size = h / abs(math.tan(e1) - math.tan(e0))
        support = _resolve(m.get("rests_on"), g, [])
        if support is None and re.match(r"new:\s*\d+$", str(m.get("rests_on") or "")):
            deferred.append((nid, str(m["rests_on"]), body))
        on_ground = support is None or g.nodes[support].type in ("Surface", "World") or support == "ground"
        pos = None
        if hit is not None and (on_ground or d_size is None):
            pos, how = hit, "the foot of its box sent down the camera's ray to the built ground"
        elif d_size is not None:
            flat = np.array([foot[0], 0.0, foot[2]])
            flat /= max(np.linalg.norm(flat), 1e-6)
            pos = flat * d_size + np.array([0.0, foot[1] / max(math.hypot(foot[0], foot[2]), 1e-6) * d_size, 0.0])
            how = "its stated height against the height of its box"
        if pos is not None:
            n.set("position", _r(pos, 2), "agent-visible", "m", 0.4, SOURCE)
            n.set("distance_m", _r(float(np.linalg.norm(pos)), 1), "agent-visible", "m", 0.4, SOURCE)
            n.set("position_from", how + f" (camera pitch from {cam.pitch_from})", "agent-visible", "", 1.0, SOURCE)
            if hit is not None and d_size is not None:
                dg = float(np.linalg.norm(hit))
                n.set("distance_check_m", {"by_ground_ray": _r(dg, 1), "by_size": _r(d_size, 1)}, "agent-visible", "m", 0.4, SOURCE)
        if m.get("material"):
            n.set("material", str(m["material"])[:60], "agent-visible", "", 0.5, SOURCE)
        phys = {}
        if not is_water and not is_line and h:
            ww = w or h * 0.5
            phys = physical.estimate(cls if cls in physical.PRIORS else {"person": "person", "people": "person"}.get(cls, cls),
                                     "model", {"extents": [ww, h, ln or ww]}, 1.0, name)
            for k, unit in (("mass_kg", "kg"), ("density_kg_m3", "kg/m3"), ("friction_static", ""), ("friction_dynamic", ""),
                            ("restitution", ""), ("collider", "")):
                if phys.get(k) is not None:
                    n.set(k, phys[k], "default", unit, 0.3, "physical priors (from the agent's size)")
            if not m.get("material") and phys.get("material"):
                n.set("material", phys["material"], "default", "", 0.3, "physical priors")
        n.set("body", body if not is_water else "fluid (height field)", "agent-visible", "", 0.6, SOURCE)
        n.set("moves", moves, "agent-visible", "", 0.6, SOURCE)
        dyn = {"rooted": "sways in the wind", "floating": "floats: heaves, rolls and drifts with the water",
               "dynamic": "falls and can be pushed", "kinematic": "moves along its own path"}.get(body)
        if dyn and not is_water:
            n.set("dynamics.body", body, "agent-visible", "", 0.6, SOURCE)
            n.set("dynamics.response", dyn, "default", "", 0.5, "physical priors")
            if pos is not None:
                n.set("dynamics.anchor", _r(pos, 2), "agent-visible", "m", 0.4, SOURCE)
            for k, unit in (("dynamics.stiffness", "N/m"), ("dynamics.damping", ""), ("dynamics.natural_frequency_hz", "Hz")):
                n.set(k, None, "unknown", unit, 0.0, "")
        aff = ["collides"] if not is_water else ["animated"]
        if is_line:
            aff = ["walkable"]
        if moves in ("wind_sway", "walks", "rolls", "floats"):
            aff.append("animated")
        if body == "floating":
            aff.append("floats")
        n.affordances = aff
        if m.get("note"):
            n.notes.append(f"[review] {str(m['note'])[:200]}")
        n.notes.append("[review] seen in the picture, not built: no geometry stands for it in the scene yet")
        if nid in overlaps:
            n.set("includes_nodes", overlaps[nid], "agent-visible", "", 0.4, SOURCE)
        if support:
            pred = "floats_in" if body == "floating" and g.nodes[support].type == "Surface" else ("rooted_in" if body == "rooted" else "rests_on")
            g.relate(nid, pred, support, "agent-visible", SOURCE)
            counts["relations"] += 1
        elif m.get("rests_on") and not re.match(r"new:\s*\d+$", str(m["rests_on"])):
            n.set("rests_on", str(m["rests_on"])[:80], "agent-visible", "", 0.5, SOURCE)
        todo_build.append({"node": nid, "name": name, "class": cls, "count": count, "photo_box": _r([x0, y0, x1, y1], 3),
                           "height_m": h, "width_m": w, "length_m": ln, "position": _r(pos, 2) if pos is not None else None,
                           "rests_on": support or m.get("rests_on"), "material": m.get("material"), "body": body, "moves": moves,
                           "salience": m.get("salience"), "model": bool(m.get("model")), "note": m.get("note")})
        counts["unbuilt"] += 1

    for nid, ref, body in deferred:   # resting on another unbuilt thing
        o = _resolve(ref, g, new_ids)
        if o and o != nid:
            g.relate(nid, "rests_on", o, "agent-visible", SOURCE)
            counts["relations"] += 1
            for b in todo_build:
                if b["node"] == nid:
                    b["rests_on"] = o

    # 2. nodes that are wrong
    for c in review.get("corrections") or []:
        nid, issue, detail = str(c.get("node") or ""), str(c.get("issue") or ""), str(c.get("detail") or "")[:240]
        n = g.nodes.get(nid)
        if n is None or issue not in ISSUES:
            counts["skipped"] += 1
            continue
        seen = in_view(n)
        if issue in ("spurious", "wrong_position", "wrong_size") and (seen is False or (issue == "spurious" and n.type == "Asset")):
            # outside the picture the scene is the pipeline's own continuation: nothing to check it against
            counts["outside_view"] += 1
            continue
        rec = {"node": nid, "issue": issue, "detail": detail}
        if issue == "mistyped" and c.get("new_kind"):
            rec.update(before=n.kind, after=str(c["new_kind"])[:40], applied=True)
            n.set("kind_was", n.kind, "measured", "", 1.0, "the pipeline")
            n.kind = str(c["new_kind"])[:40]
            n.set("kind_from", detail, "agent-review", "", 0.6, SOURCE)
            counts["retyped"] += 1
            # a surface's kind is a fact of the region map too: that part needs a rebuild
            if n.type in ("Surface", "Linear"):
                todo_fix.append({**rec, "needs": "the region the stage typed must be retyped where it is built"})
        elif issue == "spurious":
            hard = seen is True
            n.set("status", "spurious: not in the picture" if hard else "not seen in the picture (it may lie outside its view)",
                  "agent-review", "", 0.6 if hard else 0.4, SOURCE)
            n.notes.append(f"[review] not in the picture: {detail}")
            rec.update(before="present", after="flagged spurious" if hard else "flagged not seen", applied=True)
            counts["spurious"] += 1
            if hard:
                todo_fix.append({**rec, "needs": "remove what was built for it inside the picture's view"})
        elif issue == "duplicate":
            keep = g.nodes.get(str(c.get("duplicate_of") or ""))
            if keep is None or keep.id == nid:
                counts["skipped"] += 1
                continue
            # not duplicates: a thing and its own part, two things that were both built, or
            # one of them standing outside the picture
            related = any({r.subject, r.object} == {nid, keep.id} and r.predicate in ("part_of", "made_of", "attached_to") for r in g.relations)
            both_built = bool(n.get("physical_key")) and bool(keep.get("physical_key"))
            if related or both_built or seen is False or in_view(keep) is False or n.type != keep.type and "Asset" in (n.type, keep.type):
                counts["skipped"] += 1
                continue
            # the one with geometry stays; the other's facts and relations move onto it
            if (n.geometry or n.get("physical_key")) and not (keep.geometry or keep.get("physical_key")):
                n, keep = keep, n
            for k, a in n.attrs.items():
                if k not in keep.attrs:
                    keep.attrs[k] = a
            keep.notes.extend(x for x in n.notes if x not in keep.notes)
            keep.notes.append(f"[review] also listed as {n.id} ({n.name}); merged here: {detail}")
            keep.set("merged_from", sorted(set((keep.get("merged_from") or []) + [n.id])), "agent-review", "", 0.6, SOURCE)
            rels = []
            for r in g.relations:
                if r.subject == n.id:
                    r.subject = keep.id
                if r.object == n.id:
                    r.object = keep.id
                if r.subject != r.object and not any(q.subject == r.subject and q.predicate == r.predicate and q.object == r.object for q in rels):
                    rels.append(r)
            g.relations[:] = rels
            g.nodes.pop(n.id, None)
            rec.update(before=f"{n.id} and {keep.id}", after=keep.id, applied=True)
            counts["merged"] += 1
        elif issue == "needs_model":
            # A stand-in (a card, a block carrying the photograph) for something the viewer
            # walks round: whichever stage built the stand-in builds the model instead.
            n.set("review.needs_model", detail, "agent-review", "", 0.6, SOURCE)
            n.notes.append(f"[review] should be a real 3D model: {detail}")
            rec.update(name=str(n.name), kind=str(n.kind), built_as=built_as(n))
            parts = []
            for q in c.get("parts") or []:
                b = q.get("box") if isinstance(q, dict) else None
                if b and len(b) == 4 and 0.0 <= float(b[0]) < float(b[2]) <= 1.0 and 0.0 <= float(b[1]) < float(b[3]) <= 1.0:
                    parts.append({"name": str(q.get("name") or f"part {len(parts) + 1}")[:60], "photo_box": _r([float(v) for v in b], 3)})
            if parts:
                rec["parts"] = sorted(parts, key=lambda q: q["photo_box"][0])
            if not_built(n) and len(parts) == 1:
                # Nothing stands there at all: it is a thing to build, as a model, from its box
                # (the object path through graph_build.model_candidate), not a stand-in to replace.
                bearing, dist, h = n.get("bearing_deg"), n.get("distance_m"), n.get("height_m")
                pos = None
                if isinstance(bearing, (int, float)) and isinstance(dist, (int, float)):
                    pos = [float(dist) * math.sin(math.radians(float(bearing))), 0.0, float(dist) * math.cos(math.radians(float(bearing)))]
                todo_build.append({"node": n.id, "name": str(n.name), "class": str(n.get("category") or n.kind or "building"), "count": 1,
                                   "photo_box": parts[0]["photo_box"], "height_m": h if isinstance(h, (int, float)) else None,
                                   "width_m": None, "length_m": None, "position": _r(pos, 2) if pos is not None else None,
                                   "rests_on": None, "material": n.get("material"), "body": "static", "moves": "none",
                                   "salience": "hero", "model": True, "note": detail})
                rec["applied"] = True
                rec["after"] = "listed to be built as a 3D model"
            else:
                todo_fix.append({**rec, "needs": "a real 3D model in place of the stand-in"})
            counts["needs_model"] = counts.get("needs_model", 0) + 1
        else:  # wrong_size, wrong_position, wrong_material: recorded beside what was built
            sug = {k: c[k] for k in ("height_m", "distance_m", "material") if c.get(k) is not None}
            built = {k: n.get(k) for k in ("height_m", "mean_height_m", "size_m", "distance_m", "median_distance_m", "position", "material") if n.get(k) is not None}
            n.set(f"review.{issue}", {"says": detail, "suggested": sug, "built": _r(built, 2)}, "agent-review", "", 0.6, SOURCE)
            if issue == "wrong_material" and c.get("material"):
                old = n.attrs.get("material")
                if old is None or old.evidence in ("default", "unknown"):
                    n.set("material", str(c["material"])[:60], "agent-review", "", 0.6, SOURCE)
                    rec["applied"] = True
            rec.update(before=_r(built, 2), suggested=sug)
            if not rec.get("applied"):
                todo_fix.append({**rec, "needs": "geometry: the object's size or place is set where it is built"})
                counts["geometry_flagged"] += 1
        applied.append(rec)

    # 3. relations it can see
    for r in review.get("relations") or []:
        s, o, p = _resolve(r.get("s"), g, new_ids), _resolve(r.get("o"), g, new_ids), str(r.get("p") or "")
        if not s or not o or s == o or p not in AGENT_RELATIONS:
            counts["skipped"] += 1
            continue
        if any(q.subject == s and q.predicate == p and q.object == o for q in g.relations):
            continue
        rel = g.relate(s, p, o, "agent-visible", SOURCE)
        if r.get("note"):
            rel.data = {"note": str(r["note"])[:160]}
        counts["relations"] += 1

    g.meta["review"] = {"model": review.get("model"), "cache": review.get("cache"), "key": review.get("key"), **counts}
    return {"version": REVIEW_VERSION, "counts": counts, "build": todo_build, "fix": todo_fix, "corrections": applied,
            "already_nodes": covered,
            "camera_pitch_deg": _r(math.degrees(cam.pitch), 2), "camera_pitch_from": cam.pitch_from}
