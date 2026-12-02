#!/usr/bin/env python
"""Scene graph coverage judge: how completely a run's scene graph describes its photograph.

    scripts/scene-graph-judge.py output/<run> [--label base] [--repeats 2] [--slug paris] [--out FILE]

Gives a vision model the input photograph and a compact text listing of the graph (nodes
with type, kind, name, position, size, body and mass where carried; every relation) and
asks it to list what is in the picture and whether the graph has it:

  objects    every distinct visible object or group, the node that stands for it (or none),
             and whether that node's class, position and size are plausible
  relations  the physically important relations seen in the picture (rests_on, floats_in,
             attached_to, part_of, grows_from, leans_on, contains, occludes, adjacent) and
             whether the graph states each
  dynamics   what would move and how (wind sway, flow, float, rigid fall) and whether the
             graph carries what a physics engine needs (body, mass, material, stiffness, anchor)
  scores     object_coverage, relation_coverage, physical_readiness, overall, each 0-10

Each scene is judged --repeats times and the scores averaged. The result goes to
scratch/sg/<slug>/judge_<label>.json and one summary line is printed. The graph is read
from <run>/Scene Graph/scene_graph.json or <run>/scene_graph.json, whichever is newer.
The key comes from the keyring (pipeline.scene_plan.client.resolve_anthropic_key).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))

MODEL = "claude-sonnet-5-5"
RELATIONS = ["rests_on", "floats_in", "attached_to", "part_of", "grows_from", "leans_on", "contains", "occludes", "adjacent"]
MOTIONS = ["wind_sway", "flow", "float", "rigid_fall", "other"]
NEEDS = ["body", "mass", "material", "stiffness", "anchor"]
SCORES = ["object_coverage", "relation_coverage", "physical_readiness", "overall"]

SYSTEM = (
    "You audit a scene graph built from one photograph (or painting). The graph will drive a physics "
    "engine: rigid bodies, a wind field that bends plants, and a height-field water simulation. Judge "
    "only what the graph states, not what a renderer might show. Be specific and strict. A group node "
    "(Population, Surface, Backdrop, Mass) may stand for a group of like things; a single salient object "
    "(a landmark, a boat, a rock, a person, a building, a vehicle) needs its own node to count as present. "
    "A relation counts as present only when the graph has an edge that says it between the right nodes, "
    "under any predicate name with that meaning. A dynamics entry is ready only when the node, or the "
    "asset it is made of, carries the listed quantity. Scores: 10 = a physics engine could be set up from "
    "the graph alone with nothing visible left out; 5 = the main things are there but much must be guessed; "
    "0 = the graph says almost nothing about what is in the picture.")

SCHEMA = {"type": "object", "required": ["objects", "relations", "dynamics", "scores", "top_missing"], "properties": {
    "objects": {"type": "array", "items": {"type": "object", "required": ["name", "kind", "salience", "present_in_graph"], "properties": {
        "name": {"type": "string"}, "kind": {"type": "string", "description": "generic class, one or two words, lower case"},
        "count": {"type": "string", "description": "one, a few, many"},
        "salience": {"type": "string", "enum": ["hero", "major", "minor"]},
        "present_in_graph": {"type": ["string", "null"], "description": "node id, or null"},
        "class_ok": {"type": ["boolean", "null"]}, "position_ok": {"type": ["boolean", "null"]}, "size_ok": {"type": ["boolean", "null"]},
        "note": {"type": "string"}}}},
    "relations": {"type": "array", "items": {"type": "object", "required": ["subject", "predicate", "object", "present"], "properties": {
        "subject": {"type": "string"}, "predicate": {"type": "string", "enum": RELATIONS}, "object": {"type": "string"},
        "present": {"type": "boolean"}, "physics_weight": {"type": "string", "enum": ["high", "medium", "low"]}}}},
    "dynamics": {"type": "array", "items": {"type": "object", "required": ["what", "motion", "has", "ready"], "properties": {
        "what": {"type": "string"}, "node": {"type": ["string", "null"]}, "motion": {"type": "string", "enum": MOTIONS},
        "has": {"type": "object", "properties": {k: {"type": "boolean"} for k in NEEDS}},
        "ready": {"type": "boolean"}, "note": {"type": "string"}}}},
    "scores": {"type": "object", "required": SCORES, "properties": {k: {"type": "number"} for k in SCORES}},
    "top_missing": {"type": "array", "items": {"type": "object", "required": ["what", "category", "physics_weight"], "properties": {
        "what": {"type": "string"},
        "category": {"type": "string", "enum": ["object_node", "instance_nodes", "relation", "part_structure", "body_or_mass", "material",
                                                "stiffness_or_skeleton", "anchor_or_support", "wind", "water_body", "position_or_size", "other"]},
        "physics_weight": {"type": "string", "enum": ["high", "medium", "low"]}}}}}}

KEEP = ("position", "distance_m", "height_m", "width_m", "size_m", "count", "count_placed", "instances", "instances_placed", "area_m2",
        "mean_height_m", "median_distance_m", "bearing_deg", "material", "body", "collider", "mass_kg", "density_kg_m3",
        "friction_static", "restitution", "volume_m3", "present", "plan_species", "terrain_kind", "slope_pct", "height_m",
        "elevation_deg", "azimuth_deg", "haze_near_m", "place_name", "place_kind", "medium", "water_level_m", "flow", "speed", "wind",
        # round 2: whether a node is built or only seen, how it moves, a part's share of its plant
        "status", "moves", "part", "height_share", "mass_share")


def find_graph(run: Path) -> Path:
    cands = [p for p in (run / "Scene Graph" / "scene_graph.json", run / "scene_graph.json") if p.exists()]
    if not cands:
        raise SystemExit(f"no scene_graph.json under {run}")
    return max(cands, key=lambda p: p.stat().st_mtime)


def _short(v):
    if isinstance(v, float):
        return round(v, 2)
    if isinstance(v, list):
        return [_short(x) for x in v[:6]]
    if isinstance(v, dict):
        return {k: _short(x) for k, x in list(v.items())[:6]}
    if isinstance(v, str):
        return v[:90]
    return v


def listing(graph: dict) -> str:
    lines = []
    nodes = graph.get("nodes", [])
    rels = graph.get("relations", [])
    lines.append(f"NODES ({len(nodes)}; by type {dict(Counter(n.get('type') for n in nodes))})")
    lines.append("Positions are metres in the scene frame: camera at the origin, +Z along the photograph's view, +Y up.")
    for n in nodes:
        attrs = n.get("attrs") or {}
        kept = {}
        for k, a in attrs.items():
            if k in KEEP or any(t in k for t in ("stiff", "damp", "anchor", "wind", "flow", "skeleton", "joint", "spring",
                                                   # dynamics round 2: the fitted slots (frequency, lean per wind, bend shape, body)
                                                   "dynamics.", "field", "height_profile", "turbulence")):
                kept[k] = _short(a.get("value") if isinstance(a, dict) else a)
        extra = sorted(k for k in attrs if k not in kept)
        aff = n.get("affordances") or []
        lines.append(f"- {n.get('id')} | {n.get('type')} | kind={n.get('kind')} | name={str(n.get('name'))[:60]}"
                     + (f" | affordances={','.join(aff)}" if aff else "")
                     + (f" | {json.dumps(kept, separators=(',', ':'))}" if kept else "")
                     + (f" | other attrs: {', '.join(extra[:14])}{' ...' if len(extra) > 14 else ''}" if extra else ""))
    lines.append(f"RELATIONS ({len(rels)}; predicates {dict(Counter(r.get('p') for r in rels))})")
    for r in rels:
        lines.append(f"- {r.get('s')} --{r.get('p')}--> {r.get('o')}")
    warn = (graph.get("meta") or {}).get("warnings") or []
    if warn:
        lines.append("EXPORT WARNINGS: " + "; ".join(str(w) for w in warn))
    return "\n".join(lines)


def b64(im, w=1024) -> str:
    im = im.convert("RGB")
    if im.width > w:
        im = im.resize((w, int(w * im.height / im.width)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


def once(photo, text: str) -> dict:
    import anthropic
    from pipeline.scene_plan.client import resolve_anthropic_key
    client = anthropic.Anthropic(api_key=resolve_anthropic_key(), timeout=600, max_retries=2)
    content = [{"type": "text", "text": "The picture the scene was built from:"},
               {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64(photo)}},
               {"type": "text", "text": "The scene graph:\n" + text},
               {"type": "text", "text": (
                   "List every distinct visible object or object group in the picture (hero and major ones first, up to 25) and the "
                   "node that stands for each; the physically important relations you see (up to 20); what would move and whether the "
                   "graph carries what a physics engine needs for it; the four scores, each on a 0 to 10 scale; and the things most worth adding, most important "
                   "for physics first (up to 10). Call the tool.")}]
    for _ in range(3):
        msg = client.messages.create(model=MODEL, max_tokens=8000, system=SYSTEM,
                                     tools=[{"name": "audit", "description": "Record the audit.", "input_schema": SCHEMA}],
                                     tool_choice={"type": "auto"},
                                     messages=[{"role": "user", "content": content}])
        out = next((b.input for b in msg.content if b.type == "tool_use"), None)
        if out and all(k in (out.get("scores") or {}) for k in SCORES):
            vals = [float(out["scores"][k]) for k in SCORES]
            # All four at or under 1 with a fraction among them is the 0-1 scale, not 0-10: ask again.
            if max(vals) <= 1.0 and any(v != int(v) for v in vals):
                continue
            return out
    raise SystemExit("the model did not return a complete audit in three tries")


def summarise(res: list[dict]) -> dict:
    def frac(items, key):
        items = list(items)
        return round(sum(1 for x in items if key(x)) / len(items), 3) if items else None
    objs = [o for r in res for o in r.get("objects", [])]
    rels = [x for r in res for x in r.get("relations", [])]
    dyn = [x for r in res for x in r.get("dynamics", [])]
    out = {k: round(statistics.mean(float(r["scores"][k]) for r in res), 2) for k in SCORES}
    out["measured"] = {
        "objects_listed_per_run": round(len(objs) / len(res), 1),
        "objects_present": frac(objs, lambda o: bool(o.get("present_in_graph"))),
        "hero_major_present": frac([o for o in objs if o.get("salience") in ("hero", "major")], lambda o: bool(o.get("present_in_graph"))),
        "present_with_class_position_size_ok": frac([o for o in objs if o.get("present_in_graph")],
                                                    lambda o: o.get("class_ok") is not False and o.get("position_ok") is not False and o.get("size_ok") is not False),
        "relations_listed_per_run": round(len(rels) / len(res), 1),
        "relations_present": frac(rels, lambda x: x.get("present")),
        "dynamics_listed_per_run": round(len(dyn) / len(res), 1),
        "dynamics_ready": frac(dyn, lambda x: x.get("ready")),
        "dynamics_has": {k: frac(dyn, lambda x, k=k: (x.get("has") or {}).get(k)) for k in NEEDS},
    }
    out["missing_categories"] = dict(Counter(m.get("category") for r in res for m in r.get("top_missing", [])).most_common())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--label", default="base")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--slug", default=None, help="name for scratch/sg/<slug>; default from the graph's place or the run id")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--print-listing", action="store_true", help="print what the model is given and stop")
    a = ap.parse_args()
    run = a.run if a.run.is_absolute() else (Path.cwd() / a.run)
    gp = find_graph(run)
    graph = json.loads(gp.read_text())
    text = listing(graph)
    if a.print_listing:
        print(text)
        return
    from PIL import Image
    photo = Image.open(run / "input.png")
    slug = a.slug or re.sub(r"[^a-z0-9]+", "-", run.name.lower()).strip("-")
    res = [once(photo, text) for _ in range(max(1, a.repeats))]
    summ = summarise(res)
    summ.update({"slug": slug, "label": a.label, "run": run.name, "graph_file": str(gp.relative_to(run)),
                 "graph_created": graph.get("created"), "nodes": len(graph.get("nodes", [])), "relations": len(graph.get("relations", [])),
                 "model": MODEL, "runs": res})
    out = a.out or (ROOT / "scratch" / "sg" / slug / f"judge_{a.label}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summ, indent=1))
    m = summ["measured"]
    print(f"{slug} [{a.label}] overall {summ['overall']} objects {summ['object_coverage']} relations {summ['relation_coverage']} "
          f"physics {summ['physical_readiness']} | present: objects {m['objects_present']} hero/major {m['hero_major_present']} "
          f"relations {m['relations_present']} dynamics ready {m['dynamics_ready']}")


if __name__ == "__main__":
    main()
