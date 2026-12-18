"""What can be heard in a scene: read from what was built, judged by an agent.

inventory()  the scene as a listener needs it: the place, the ground, the water, the wind, and
             every kind of built object with its material, size, count and how it moves
fallback()   the plan without an agent: water laps, trees rustle, boats under way have engines
ask()        one agent call over the inventory and the photograph (cached, capped)
resolve()    the two as one list of sound specs: ambience beds, emitters on objects, the impacts of
             the materials that are there, splashes, and plants breaking

The agent chooses; it does not invent. An emitter must sit on something in the inventory. What
nothing in the scene shows (birds, a distant city) may only be ambience, and says "inferred".
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Callable, Optional

from . import materials as mat

VERSION = 1
MODEL = "anthropic:claude-sonnet-5-5"
DRIVERS = ("constant", "wind", "water", "speed")
MAX_AMBIENCE, MAX_EMITTERS = 3, 8
SKIP = ("card", "backdrop", "landmark", "terrain")


def _val(node: dict, name: str):
    v = (node.get("attrs") or {}).get(name)
    return v.get("value") if isinstance(v, dict) else v


def inventory(run_dir: Path, blocks_file: Optional[Path] = None) -> dict:
    run_dir = Path(run_dir)
    from physics import blocks as phys
    rows = phys.rows_of(run_dir)
    saved = {}
    cands = [Path(blocks_file)] if blocks_file else [run_dir / "Physics Blocks" / "physics_objects.json", run_dir / "physics_objects.json"]
    for c in cands:
        if c.is_file():
            saved = json.loads(c.read_text()).get("objects") or {}
            break
    nodes = {}
    for g in (run_dir / "Scene Graph" / "scene_graph.json", run_dir / "scene_graph.json"):
        if g.is_file():
            nodes = {n["id"]: n for n in json.loads(g.read_text())["nodes"]}
            break
    if not rows and not nodes:
        raise FileNotFoundError(f"{run_dir}: no Scene Graph to read")
    world, ground, water = (nodes.get(k) or {} for k in ("world", "ground", "water"))
    inv = dict(place=_val(world, "place_name"), place_kind=_val(world, "place_kind"), caption=_val(world, "caption"), ground=_val(ground, "ground_description"),
               time_of_day=_val(nodes.get("sun") or {}, "time_of_day"), water=None, grass=bool(_val(nodes.get("grass") or {}, "present")), objects=[])
    if water and (_val(water, "area_m2") or 0) > 0:
        inv["water"] = dict(kind=_val(water, "kind") or water.get("kind"), width_m=_val(water, "width_m"), nearest_m=_val(water, "min_distance_m"))
    motion = run_dir / "Scene Motion" / "scene_motion.json"
    if motion.is_file():
        m = json.loads(motion.read_text())
        inv["boats_under_way"] = m.get("boats_underway")
    groups: dict[str, dict] = {}
    for key, r in rows.items():
        if r.get("scene_kind") in SKIP or key.endswith("_card"):
            continue
        b = saved.get(key) or r
        g = groups.setdefault(r["base"], dict(id=r["base"], keys=[], cls=r["class"], what=b.get("what_it_is") or r["class"], material=(b.get("material") or {}).get("v") or "unknown",
                                              kind=b["kind"], size_m=b["size_m"], instances=0))
        heard = (b.get("acoustic") or {})
        if heard.get("v") in mat.CLASSES:                 # a probe struck it and listened (physics/probes impact_sound)
            g["heard"] = heard["v"]
        g["keys"].append(key); g["instances"] += int(r.get("instances") or 0)
    for g in groups.values():
        g["acoustic"] = g.pop("heard", None) or mat.acoustic_class(g["material"])
        g["keys"].sort()
    inv["objects"] = sorted(groups.values(), key=lambda g: g["id"])
    inv["ground_class"] = mat.acoustic_class(inv["ground"]) if inv["ground"] else "earth"
    if inv["ground_class"] not in mat._STRUCK:
        inv["ground_class"] = "earth"
    return inv


def is_tree(g) -> bool:
    return g["cls"] in ("tree", "bush") or (g["kind"] == "skeleton" and g["acoustic"] == "wood")


def sources(inv: dict) -> dict[str, dict]:
    """What an emitter may sit on: id -> {keys, what}. "trees" is every tree; "water" the water."""
    out = {g["id"]: dict(keys=g["keys"], what=g["what"]) for g in inv["objects"] if g["kind"] != "static" or g["acoustic"] != "plant"}
    trees = [k for g in inv["objects"] if is_tree(g) for k in g["keys"]]
    if trees:
        out["trees"] = dict(keys=trees, what="all the trees")
    if inv["water"]:
        out["water"] = dict(keys=[], what=f"the {inv['water']['kind']}")
    return out


# ── without an agent ──────────────────────────────────────────────────────────

def fallback(inv: dict) -> dict:
    beds = [dict(name="air", prompt="An open landscape under a light breeze. Audio: soft airy outdoor wind, very gentle and steady, a low breath of moving air.",
                 level_db=34, driven_by="wind", evidence="visible", pitched=False, why="there is always moving air outdoors")]
    em = []
    src = sources(inv)
    if "water" in src:
        if inv["water"]["kind"] == "sea":
            em.append(dict(source="water", name="surf", mode="loop", prompt="Ocean waves rolling onto a rocky shore. Audio: continuous surf washing in and drawing back with a broad hiss.",
                           level_db=72, audible_m=200, every_s=0, driven_by="water", pitched=False, why="open water on a shore"))
        else:
            em.append(dict(source="water", name="lapping", mode="loop", prompt="The surface of calm water beside its bank. Audio: steady gentle lapping and soft trickling of small waves, continuous and even.",
                           level_db=48, audible_m=40, every_s=0, driven_by="water", pitched=False, why="calm water at its edge"))
    if "trees" in src:
        em.append(dict(source="trees", name="leaves", mode="loop", prompt="The crown of a big leafy tree moving in the wind, close up. Audio: thousands of leaves rustling continuously in a steady breeze, a soft dry shimmering hiss.",
                       level_db=50, audible_m=60, every_s=0, driven_by="wind", pitched=False, why="leaves in the wind"))
    if inv.get("boats_under_way"):
        for g in inv["objects"]:
            if g["kind"] == "floating" and max(g["size_m"]) > 8:
                em.append(dict(source=g["id"], name="engine", mode="loop", prompt="The stern of a passenger boat moving at constant slow speed. Audio: a low steady marine diesel engine, an even deep throbbing at constant speed.",
                               level_db=76, audible_m=150, every_s=0, driven_by="speed", pitched=True, why="a motor vessel under way"))
                break
    return dict(ambience=beds, emitters=em, materials=[], ground_class=inv["ground_class"], source="rules")


# ── the agent ────────────────────────────────────────────────────────────────

TOOL = "record_soundscape"
_SOUND = {
    "name": {"type": "string", "description": "Two or three words: what is heard (leaves, engine, distant traffic)."},
    "prompt": {"type": "string", "description": "For a model that generates a short clip with sound: one sentence of what is seen close up, then 'Audio:' and what is heard, plainly, one sound source only. No music, no voices, no place names."},
    "level_db": {"type": "number"},
    "driven_by": {"type": "string", "enum": list(DRIVERS), "description": "What makes it louder or softer as the scene plays: constant, wind (the user can raise a gale), water (its waves), speed (an engine or a wake: silent when the thing is still)."},
    "pitched": {"type": "boolean", "description": "True when the sound itself has a tone (an engine, a bell, a bird); false for wind, water, leaves."},
    "why": {"type": "string"},
}
SCHEMA = {"type": "object", "required": ["ambience", "emitters", "ground_class"], "properties": {
    "ambience": {"type": "array", "maxItems": MAX_AMBIENCE, "items": {"type": "object", "required": ["name", "prompt", "level_db", "driven_by", "pitched", "evidence", "why"], "properties": dict(_SOUND,
        evidence={"type": "string", "enum": ["visible", "inferred"], "description": "visible: something in the photograph or the list makes it. inferred: likely at such a place, but nothing shown makes it."})}},
    "emitters": {"type": "array", "maxItems": MAX_EMITTERS, "items": {"type": "object", "required": ["source", "name", "mode", "prompt", "level_db", "audible_m", "driven_by", "pitched", "why"], "properties": dict(_SOUND,
        source={"type": "string", "description": "The id, from the list, of the thing that makes it."},
        mode={"type": "string", "enum": ["loop", "occasional"]},
        every_s={"type": "number", "description": "occasional: seconds from one to the next, on average."},
        audible_m={"type": "number", "description": "How far off it can still be made out here."})}},
    "materials": {"type": "array", "description": "Only where the class given for a material is wrong: what it sounds like when a rock hits it.", "items": {"type": "object", "required": ["id", "acoustic"], "properties": {
        "id": {"type": "string"}, "acoustic": {"type": "string", "enum": list(mat.CLASSES) + [mat.NONE]}}}},
    "ground_class": {"type": "string", "enum": ["stone", "earth", "gravel", "wood"], "description": "What the ground a thrown rock would land on near the viewer sounds like."},
}}
SYSTEM = (
    "You are the sound designer of a walkable 3D scene rebuilt from one photograph. A person stands at the photograph's viewpoint, "
    "looks round, raises the wind from calm to a gale, and throws rocks. Say what is heard, as a field recordist who has stood in such a place. "
    "Two kinds. AMBIENCE is a quiet bed with no direction, at most three layers; its level_db is the sound level where the listener stands "
    "(a quiet meadow is 30 dB, a city riverside 50). EMITTERS sit on things in the list, and are heard from where those things are; their "
    "level_db is at 1 m from the source (leaves in a breeze 45-55, water lapping 45-55, a river boat's diesel 75-85). Each emitter's source must be an id from the list. "
    "Nothing may be heard twice: what has an emitter is not also in the ambience. "
    "Be sparing: only what would really be heard and noticed from here. Do not give a sound to things that are silent. Sounds that nothing in "
    "the picture makes (birds, insects, far traffic) are allowed in ambience only, marked inferred. Never music, never intelligible voices. "
    "Do not describe impacts, splashes or breaking plants: those are made separately from the materials; only correct a material's class where it is wrong."
)


def _user(inv: dict) -> str:
    src = sources(inv)
    lines = []
    for g in inv["objects"]:
        if g["id"] in src:
            lines.append(f"- {g['id']}: {g['what']}; {g['kind']}; {g['material']} (sounds like {g['acoustic']}); {g['instances']} of them; about {'x'.join(f'{v:.3g}' for v in g['size_m'])} m")
    for k in ("trees", "water"):
        if k in src:
            lines.append(f"- {k}: {src[k]['what']}")
    head = {k: inv.get(k) for k in ("place", "place_kind", "caption", "ground", "time_of_day", "water", "grass", "boats_under_way")}
    return "The image is the photograph. What is known of the place:\n" + json.dumps(head, ensure_ascii=False) + "\n\nThe things in the scene (id: what; how it takes part; material; count; size):\n" + "\n".join(lines)


def ask(inv: dict, photo, cache_dir: Path, model_id: str = MODEL, no_api: bool = False, max_usd: float = 0.5) -> dict:
    from pipeline.scene_plan.client import PlanModel, SpendLedger
    user = _user(inv)
    ck = hashlib.sha256(json.dumps([model_id, SYSTEM, user, VERSION, SCHEMA], sort_keys=True).encode()).hexdigest()[:20]
    cache = Path(cache_dir) / f"plan_{ck}.json"
    if cache.is_file():
        return dict(json.loads(cache.read_text()), cached=True)
    ledger = SpendLedger(Path(cache_dir), run_cap_usd=max_usd)
    ledger.check(0.08, "soundscape")
    reply = PlanModel(model_id, no_api=no_api).read_photo(photo, SYSTEM, user, TOOL, SCHEMA, max_tokens=5000, purpose="Record what is heard in this scene.")
    ledger.record("Soundscape", reply, ck, "what is heard in the scene")
    rec = dict(reply=reply.data, model=reply.model, usd=round(float(reply.usd), 4), cached=False)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(rec, indent=1))
    return rec


# ── one list of specs ─────────────────────────────────────────────────────────

def _num(v, lo, hi, default):
    return float(min(max(v, lo), hi)) if isinstance(v, (int, float)) and not isinstance(v, bool) else float(default)


def _slug(s) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(s or "").lower()).strip("_")[:28] or "sound"


def _bed(a: dict, role: str) -> Optional[dict]:
    if not isinstance(a, dict) or len(str(a.get("prompt") or "")) < 12 or a.get("driven_by") not in DRIVERS:
        return None
    return dict(name=str(a.get("name"))[:40], role=role, kind="loop", prompt=str(a["prompt"])[:500], driven_by=a["driven_by"], pitched=bool(a.get("pitched")),
                lively=a["driven_by"] == "water", why=str(a.get("why") or "")[:200])


def resolve(inv: dict, agent: Optional[dict] = None) -> dict:
    """The plan: {"sounds": [spec...], "materials": {key: class}, "ground": class, "notes": [...]}."""
    base, notes = fallback(inv), []
    doc = agent if isinstance(agent, dict) and (agent.get("ambience") or agent.get("emitters")) else base
    src, taken, out = sources(inv), set(), []

    def unique(i):
        j, n = i, 2
        while j in taken:
            j, n = f"{i}_{n}", n + 1
        taken.add(j)
        return j
    for a in (doc.get("ambience") or [])[:MAX_AMBIENCE]:
        s = _bed(a, "ambience")
        if s is None or s["driven_by"] == "speed":
            notes.append(f"ambience {str(a)[:80]}: not usable"); continue
        s.update(id=unique("bed_" + _slug(s["name"])), level_db=_num(a.get("level_db"), 15, 65, 35), evidence="inferred" if a.get("evidence") != "visible" else "visible")
        out.append(s)
    for a in (doc.get("emitters") or [])[:MAX_EMITTERS]:
        s = _bed(a, "emitter")
        if s is None or a.get("source") not in src:
            notes.append(f"emitter {a.get('name') if isinstance(a, dict) else a} on {a.get('source') if isinstance(a, dict) else '?'}: not in the scene, or not usable"); continue
        shot = a.get("mode") == "occasional"
        s.update(id=unique("on_" + _slug(a["source"]).replace("category_mesh_", "") + "_" + _slug(s["name"])), source=a["source"], keys=src[a["source"]]["keys"],
                 mode="occasional" if shot else "loop", level_db=_num(a.get("level_db"), 20, 110, 50), audible_m=_num(a.get("audible_m"), 3, 400, 40), evidence="visible")
        if shot:
            s.update(kind="shot", every_s=_num(a.get("every_s"), 3, 600, 30), longest_s=4.0, attack_ms=600, keep=3)
        out.append(s)

    fixes = {m.get("id"): m.get("acoustic") for m in (doc.get("materials") or []) if isinstance(m, dict)}
    classes = {}
    for g in inv["objects"]:
        c = fixes.get(g["id"]) if fixes.get(g["id"]) in mat.CLASSES + (mat.NONE,) else g["acoustic"]
        if c != g["acoustic"]:
            notes.append(f"{g['id']}: {g['material']} heard as {c}, not {g['acoustic']}")
        for k in g["keys"]:
            classes[k] = c
    ground = doc.get("ground_class") if doc.get("ground_class") in mat._STRUCK else inv["ground_class"]

    # what can strike: a thrown rock always; loose bodies; the tops the wind snaps off trees
    strikers = {"stone"} | {classes[g["keys"][0]] for g in inv["objects"] if g["kind"] == "rigid"}
    if any(is_tree(g) for g in inv["objects"]):
        strikers.add("wood")
    struck = {ground} | {classes[g["keys"][0]] for g in inv["objects"]}
    for a in sorted(strikers):
        for b in sorted(struck):
            s = mat.impact(a, b)
            if s:
                out.append(s)
    if inv["water"]:
        out += mat.splashes()
    if any(is_tree(g) for g in inv["objects"]):
        out += mat.breaks("wood")
    if any(g["acoustic"] == "plant" for g in inv["objects"]):
        out += mat.breaks("stem")
    return dict(version=VERSION, sounds=out, materials=classes, ground=ground, notes=notes, planned_by="agent" if doc is not base else "rules")


def plan(run_dir: Path, cache_dir: Path, use_api: bool = True, model_id: str = MODEL, max_usd: float = 0.5, blocks_file=None, log: Callable[[str], None] = print) -> dict:
    inv = inventory(run_dir, blocks_file)
    agent, rec = None, dict(usd=0.0, cached=False, error=None)
    if use_api:
        try:
            from PIL import Image
            photo = next(p for p in (Path(run_dir) / "input.png", Path(run_dir) / "input.jpg") if p.is_file())
            r = ask(inv, Image.open(photo).convert("RGB"), cache_dir, model_id, max_usd=max_usd)
            agent = r["reply"]; rec.update(usd=0.0 if r["cached"] else r["usd"], cached=r["cached"], model=r["model"])
        except Exception as e:  # noqa: BLE001 -- the rules stand in
            rec["error"] = f"{type(e).__name__}: {e}"
            log(f"Soundscape: no agent ({rec['error']}); planned by rules")
    return dict(resolve(inv, agent), agent=rec, inventory=inv)
