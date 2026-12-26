"""The physics block: what a physics engine needs to know about one built object.

    {"key", "class", "kind": "static" | "rigid" | "skeleton" | "floating", "why",
     "size_m": [x, y, z], "collider": V,
     "mass_kg": V, "centre_of_mass": V ([x, y, z], model frame, metres from the model's origin),
     "friction": {"static": V, "dynamic": V}, "restitution": V,
     "drag": {"linear": V, "angular": V},              per second, the engine's own damping terms
     "wind": {"area_m2": V, "cd": V, "terminal_ms": V}, air resistance: F = 0.5 rho cd area |u_rel| u_rel
     "buoyancy": {"displaced_m3": V, "draft_m": V, "waterline_area_m2": V, "heave_hz": V, "damping_ratio": V},   floating only
     "skeleton": {archetype spec, physics/archetypes.py},                                                         skeleton only (and a moored floater's tether)
     "questions": [{"probe", "ask", "why"}],           what the agent would like a clip to answer
     "probes": [probe result ids that changed a value]}

Every V is {"v": value, "src": where it came from, "conf": 0-1, "unit", "note"}; src is one of

    geometry        measured from the model's mesh
    prior           the class table (scene_graph/physical.py): not a reading of this object
    llm             the agent's number for this object, having seen the photograph
    scaling         a physical law applied to other values here (mass = density x volume,
                    frequency from size, terminal speed from mass and area)
    physics         a law with nothing to choose (a pendulum's period)
    probe:<id>      read from a generated clip by a probe (probes/), and what kind of reading:
                    the id's record says whether it is a speed-free ratio or needed a clock

The first fill is priors and scaling (no network). `ask_agent` then corrects kind, material,
density and the coefficients for the objects it is shown, and poses its questions. A probe's
answer replaces a value only where its evidence is stronger (probes/base.py `apply`).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from physics import archetypes as arch

SCHEMA_VERSION = 1
KINDS = ("static", "rigid", "skeleton", "floating")
RHO_AIR, RHO_WATER, G = 1.225, 1000.0, 9.81
MODEL = "anthropic:claude-sonnet-5-5"
# the scene graph's body words -> kind
BODY_KIND = {"static": "static", "rooted": "skeleton", "floating": "floating", "dynamic": "rigid", "kinematic": "static",
             "none": "static", "fluid surface": "static"}
# drag coefficient and the share of the bounding box's face the wind really meets, by shape
SHAPE_CD = {"sphere": (0.47, 0.79), "box": (1.05, 1.0), "capsule": (0.8, 0.85), "convex": (0.9, 0.7), "mesh": (1.0, 0.7), "none": (1.0, 0.5)}
POROUS = {"tree": (0.35, 0.45), "bush": (0.4, 0.5), "shrub": (0.4, 0.5), "flower": (0.6, 0.25), "plant": (0.6, 0.25), "reed": (0.8, 0.2),
          "grass": (0.8, 0.2), "grass_tuft": (0.8, 0.2), "railing": (1.2, 0.25), "bicycle": (1.0, 0.3), "tower": (1.2, 0.2)}
PLANTS = ("tree", "bush", "shrub", "flower", "plant", "reed", "grass", "grass_tuft")       # rooted things a strong wind can break
WIND_NOTE = "the gust at the plant's own height that half of them do not survive"
CONF = {"geometry": 0.9, "physics": 0.9, "scaling": 0.5, "llm": 0.5, "prior": 0.3}


def V(value: Any, src: str, conf: Optional[float] = None, unit: str = "", note: str = "") -> dict:
    d: dict[str, Any] = {"v": _round(value), "src": src, "conf": round(float(CONF.get(src.split(":")[0], 0.5) if conf is None else conf), 2)}
    if unit:
        d["unit"] = unit
    if note:
        d["note"] = note
    return d


def _round(v: Any) -> Any:
    if isinstance(v, (float, np.floating)):
        return float(f"{float(v):.4g}")
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_round(x) for x in v]
    return v


def collider_word(text: Optional[str]) -> str:
    t = (text or "none").lower()
    for w in ("none", "sphere", "capsule", "box", "convex", "mesh"):
        if w in t:
            return w
    return "convex"


def from_prior(key: str, rec: dict) -> dict:
    """The block from one row of physical_properties.json (geometry + class prior) and scaling."""
    geom, phys = rec.get("geometry") or {}, rec.get("physical") or {}
    cls = str(rec.get("class") or "")
    kind = BODY_KIND.get(str(phys.get("body")), "static")
    if rec.get("kind") == "card":
        kind = "static"
    size = phys.get("size_m") or geom.get("extents") or [1.0, 1.0, 1.0]
    size = [float(s) for s in size]
    scale = rec.get("scale")
    ref = float(scale[1]) if isinstance(scale, (list, tuple)) and len(scale) >= 2 else float(scale or 1.0)
    col = collider_word(phys.get("collider"))
    b: dict[str, Any] = {"key": key, "class": cls, "kind": kind, "why": f"class prior: {phys.get('body')}", "size_m": _round(size),
                         "collider": V(col, "prior"), "instances": int(rec.get("instances") or 0), "material": V(phys.get("material") or "unknown", "prior"),
                         "questions": [], "probes": []}
    if rec.get("kind") == "card" or phys.get("mass_kg") is None:
        b["why"] = "no volume of its own" if rec.get("kind") == "card" else b["why"]
        if phys.get("friction_static") is not None:
            b["friction"] = {"static": V(phys["friction_static"], "prior"), "dynamic": V(phys.get("friction_dynamic", phys["friction_static"]), "prior")}
            b["restitution"] = V(phys.get("restitution", 0.1), "prior")
        return b
    mass = float(phys["mass_kg"])
    b["density_kg_m3"] = V(phys.get("density_kg_m3"), "prior", unit="kg/m3")
    b["volume_m3"] = V(phys.get("volume_m3"), "geometry" if "enclosed" in str(phys.get("volume_from")) else "scaling", unit="m3", note=str(phys.get("volume_from") or ""))
    b["mass_kg"] = V(mass, "scaling", 0.35, "kg", "density x volume x solid share")
    bounds = geom.get("bounds")
    if bounds:
        lo, hi = np.asarray(bounds[0], np.float64) * ref, np.asarray(bounds[1], np.float64) * ref
        com = 0.5 * (lo + hi)
        low = {"skeleton": 0.40, "floating": 0.35}.get(kind, 0.5)
        com[1] = lo[1] + low * (hi[1] - lo[1])
        b["centre_of_mass"] = V(com.tolist(), "scaling", 0.4, "m", f"the bounding box's centre, {low:.0%} of the way up")
    b["friction"] = {"static": V(phys.get("friction_static", 0.6), "prior"), "dynamic": V(phys.get("friction_dynamic", 0.45), "prior")}
    b["restitution"] = V(phys.get("restitution", 0.1), "prior")
    b["drag"] = {"linear": V(0.0, "physics", 0.9, "1/s", "air resistance is the wind force on the relative velocity (wind.area_m2, wind.cd), not a damping term"),
                 "angular": V(0.05, "prior", 0.3, "1/s")}
    fill_derived(b)
    if kind == "skeleton":
        b["skeleton"] = default_skeleton(b)
    return b


def fill_derived(b: dict) -> None:
    """Everything that follows from mass, size and shape by a physical law. Called again after
    the agent or a probe changes one of those; it never overwrites a value an agent or a probe set."""
    if "mass_kg" not in b:
        return
    size = b["size_m"]; mass = float(b["mass_kg"]["v"]); cls = b["class"]
    cd, fill = POROUS.get(cls) or SHAPE_CD.get(b["collider"]["v"], SHAPE_CD["convex"])
    w = b.setdefault("wind", {})
    if _derived(w.get("area_m2")):
        w["area_m2"] = V(max(size[0], size[2]) * size[1] * fill, "scaling", 0.4, "m2", f"{fill:g} of the larger upright face of its box")
    if _derived(w.get("cd")):
        w["cd"] = V(cd, "prior", 0.3)
    cda = float(w["cd"]["v"]) * float(w["area_m2"]["v"])
    if b["kind"] in ("rigid", "floating") and _derived(w.get("terminal_ms")):
        down = float(b["wind"]["cd"]["v"]) * size[0] * size[2] * fill
        w["terminal_ms"] = V(math.sqrt(2 * mass * G / (RHO_AIR * max(down, 1e-9))), "scaling", 0.4, "m/s", "sqrt(2 m g / (rho cd A_down))")
    if b["kind"] == "rigid":
        # the wind that slides it, and the wind that tips it: what a user's gust has to reach
        mu = float(b["friction"]["static"]["v"])
        w["slides_at_ms"] = V(math.sqrt(2 * mu * mass * G / (RHO_AIR * max(cda, 1e-9))), "scaling", 0.35, "m/s", "drag = mu_s m g")
        half_base = 0.5 * min(size[0], size[2]); arm = 0.5 * size[1]
        w["tips_at_ms"] = V(math.sqrt(2 * mass * G * half_base / (RHO_AIR * max(cda, 1e-9) * max(arm, 1e-9))), "scaling", 0.35, "m/s", "drag x half height = weight x half base")
    if b["kind"] == "floating":
        bu = b.setdefault("buoyancy", {})
        area = 0.7 * size[0] * size[2]
        if _derived(bu.get("waterline_area_m2")):
            bu["waterline_area_m2"] = V(area, "scaling", 0.4, "m2", "0.7 of its footprint")
        area = float(bu["waterline_area_m2"]["v"])
        disp = mass / RHO_WATER
        bu["displaced_m3"] = V(disp, "physics", 0.9 * b["mass_kg"]["conf"] + 0.05, "m3", "Archimedes: mass / 1000")
        if _derived(bu.get("draft_m")):
            bu["draft_m"] = V(disp / max(area, 1e-9), "scaling", 0.4, "m")
        if _derived(bu.get("heave_hz")):
            bu["heave_hz"] = V(math.sqrt(RHO_WATER * G * area / (1.5 * mass)) / (2 * math.pi), "scaling", 0.45, "Hz", "sqrt(rho g A_w / 1.5 m) / 2 pi (half its mass again in added water)")
        if _derived(bu.get("damping_ratio")):
            bu["damping_ratio"] = V(0.35, "prior", 0.3)
    if is_plant(b):
        fill_failure(b)
    else:
        b.pop("failure", None)


def is_plant(b: dict) -> bool:
    """A plant held by its root: the things the wind can break."""
    return b.get("kind") == "skeleton" and b.get("class") in PLANTS and (b.get("skeleton") or {}).get("archetype", "cantilever") == "cantilever"


def woody(b: dict) -> bool:
    return "wood" in str((b.get("material") or {}).get("v") or "").lower()


def fill_failure(b: dict) -> None:
    """How a plant fails in a wind, where nobody has judged it: the same numbers the engine
    takes when a bundle has none (Unity, IFPlantBreak.Register), so a prior changes nothing."""
    f = b.setdefault("failure", {})
    wood = woody(b); tall = float(b["size_m"][1])
    if _derived(f.get("wind_ms")):
        f["wind_ms"] = V(36.0 if wood else 8.0 * (max(tall, 0.1) / 0.5) ** -0.25, "prior", 0.2, "m/s", WIND_NOTE)
    if _derived(f.get("spread")):
        f["spread"] = V(0.18, "prior", 0.2, note="sigma of the natural log of that speed, from one plant to the next")
    if _derived(f.get("snap_share")):
        f["snap_share"] = V(0.5 if wood else 0.35, "prior", 0.2, note="share of the failures that snap; the rest go over at the root")
    if _derived(f.get("snap_at")):
        f["snap_at"] = V(0.35 if wood else 0.5, "prior", 0.2, note="where it snaps, as a share of its height")
    if _derived(f.get("piece_mass_kg")):
        left = 1.0 - float(f["snap_at"]["v"])
        m = float(b["mass_kg"]["v"]) * left * left if wood else 0.4 * float(b["wind"]["area_m2"]["v"]) * left
        f["piece_mass_kg"] = V(max(m, 0.001), "scaling", 0.2, "kg", "the snapped top at scale 1: " + ("mass x (1 - snap_at)^2" if wood else "0.4 kg per m2 of its face above the break"))


def apply_failure(b: dict, a: dict, conf: float) -> None:
    """The agent's reading of how this plant fails. Each number is an estimate from its species and size."""
    d = a.get("failure")
    if not is_plant(b) or "failure" not in b or not isinstance(d, dict):
        return
    f = b["failure"]
    for k in ("species", "manner"):
        if d.get(k):
            f[k] = V(str(d[k])[:160], "llm", conf)

    def num(name, lo, hi):
        v = d.get(name)
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi else None      # out of range: the prior stands
    lim = FAILURE_BOUNDS
    for k, unit, note in (("wind_ms", "m/s", WIND_NOTE + "; the agent's estimate for this species and size, not read from a clip"),
                          ("spread", "", "sigma of the natural log of that speed, from one plant to the next"),
                          ("snap_share", "", "share of the failures that snap; the rest go over at the root"),
                          ("snap_at", "", "where it snaps, as a share of its height")):
        v = num(k, *lim[k])
        if v is not None:
            f[k] = V(v, "llm", conf, unit, note)
    share = num("snapped_mass_share", 0.001, 0.95)
    if share is not None:
        # of the mass the agent itself gives the plant: the block's may be pulled up by the box it
        # fills (a 40 g flower spike in a box of air), which would make the piece a brick
        block = float(b["mass_kg"]["v"])                            # a smaller variant weighs less than the agent's one number
        own = min(float(a.get("mass_kg") or 0) or block, block)
        f["piece_mass_kg"] = V(max(share * own, 0.001), "llm", conf, "kg",
                               f"the snapped top at scale 1: the agent's {share:g} of {own:.4g} kg")


def _derived(v: Optional[dict]) -> bool:
    """A slot nobody has read yet: empty, a prior or a scaling (so a derived fill may rewrite it)."""
    return v is None or str(v.get("src", "")).split(":")[0] in ("scaling", "prior")


def default_skeleton(b: dict, archetype: Optional[str] = None, stiffness_class: str = "medium", **kw) -> dict:
    """The archetype for this object's class at its size and mass."""
    from pipeline.dynamics.skeleton import frequency_prior
    a = archetype or arch.BY_CLASS.get(b["class"], "cantilever")
    x, y, z = b["size_m"]; mass = float(b["mass_kg"]["v"]) if "mass_kg" in b else 1.0
    key = b["key"]
    if a == "hanging":
        return arch.hanging(key, kw.get("length_m", y), mass, bob_size_m=max(x, z), **{k: v for k, v in kw.items() if k in ("links", "damping_ratio")})
    if a == "sheet":
        return arch.sheet(key, kw.get("width_m", max(x, z)), kw.get("drop_m", y), mass, held=kw.get("held", "side"))
    if a == "rope":
        span = max(x, z)
        return arch.rope(key, kw.get("a", [-0.5 * span, y, 0]), kw.get("b", [0.5 * span, y, 0]), mass, pinned=kw.get("pinned", "both"))
    if a == "moored":
        return arch.moored(key, mass, max(x, z), min(x, z))
    f = kw.get("freq_hz") or frequency_prior(y, stiffness_class)
    area = float(b.get("wind", {}).get("area_m2", {}).get("v") or 0.3 * y * y)
    cd = float(b.get("wind", {}).get("cd", {}).get("v") or 0.6)
    return arch.cantilever(key, y, mass, f, damping_ratio=kw.get("damping_ratio", 0.08), frontal_area_m2=area, cd=cd,
                           segments=3 if y > 0.6 else 2, max_deflection_deg=kw.get("max_deflection_deg", 25.0 if y > 3 else 45.0),
                           taper_power=kw.get("taper_power", 2.0))


def retune_skeleton(b: dict) -> bool:
    """Rebuild a cantilever's joints from what its block now says (a probe changed its frequency,
    damping, bend shape, deflection limit or mass), keeping every value's record. Other archetypes
    keep their joints and only take a new damping. True if anything was rebuilt."""
    sk = b.get("skeleton")
    if not sk:
        return False
    keep = {k: sk[k] for k in ("freq_hz", "damping_ratio", "max_deflection_deg", "stiffness_class", "bend_exponent", "crown_over_trunk", "wind_curve") if k in sk}
    if sk.get("archetype") != "cantilever":
        z = float((sk.get("damping_ratio") or {}).get("v") or 0)
        old = float(sk.get("_damping_built", z) or z)
        if z > 0 and old > 0 and abs(z / old - 1) > 1e-3:
            for j in sk.get("joints") or []:
                j["d"] = float(f"{float(j.get('d', 0)) * z / old:.5g}")
            sk["_damping_built"] = z
        return False
    kw = dict(freq_hz=float(keep["freq_hz"]["v"]) if "freq_hz" in keep else None,
              damping_ratio=float(keep["damping_ratio"]["v"]) if "damping_ratio" in keep else 0.08,
              max_deflection_deg=float(keep["max_deflection_deg"]["v"]) if "max_deflection_deg" in keep and keep["max_deflection_deg"].get("v") else None)
    if "bend_exponent" in keep:
        kw["taper_power"] = arch.taper_for_exponent(float(keep["bend_exponent"]["v"]), 3 if float(b["size_m"][1]) > 0.6 else 2)
    kw = {k: v for k, v in kw.items() if v is not None}
    new = default_skeleton(b, "cantilever", str((keep.get("stiffness_class") or {}).get("v") or "medium"), **kw)
    for k, v in keep.items():
        new[k] = v
    if "taper_power" in kw:
        new["taper_power"] = V(kw["taper_power"], "scaling", float(keep["bend_exponent"]["conf"]), note="the joints' stiffness taper whose first mode bends as the clip showed")
    b["skeleton"] = new
    return True


# what any source may set, and what a block must hold (the engine clamps to the same)
FAILURE_BOUNDS = {"wind_ms": (3.0, 90.0), "spread": (0.02, 0.6), "snap_share": (0.0, 1.0), "snap_at": (0.1, 0.75)}


# ── the agent ────────────────────────────────────────────────────────────────

TOOL = "record_physics"
AGENT_SCHEMA = {
    "type": "object",
    "properties": {"objects": {"type": "array", "items": {"type": "object", "properties": {
        "key": {"type": "string"},
        "what_it_is": {"type": "string"},
        "kind": {"type": "string", "enum": list(KINDS),
                 "description": "static: built into the ground or a building, or far too heavy for a person or a storm to shift (walls, paving, bolted posts, anything over about 500 kg that is not afloat). rigid: a loose body that gravity, a person's push or a strong gust moves: furniture not bolted down (a bench, a chair, a table, a bin), crates, barrels, balls, bottles, bicycles, loose rocks a person could roll. When in doubt between static and rigid for something a person could shove, choose rigid: the engine keeps it asleep until something touches it. skeleton: held somewhere and bends, swings or streams (plants, flags, awnings, hanging lamps and signs, ropes, masts). floating: rides the water."},
        "archetype": {"type": "string", "enum": ["none"] + list(arch.ARCHETYPES),
                      "description": "For skeleton (and a moored floating thing): how it is held. cantilever: clamped at its base. hanging: pinned at its top. sheet: cloth held along an edge. rope: a line between pins. moored: a floating body on a tether."},
        "held": {"type": "string", "enum": ["n/a", "side", "top", "top+front"], "description": "sheet only: which edge holds the cloth."},
        "material": {"type": "string"},
        "density_kg_m3": {"type": "number", "description": "Of the material itself."},
        "solid_fraction": {"type": "number", "description": "Share of the object's bounding box that is material (a hollow hull, a leafy crown and a wire frame are mostly air)."},
        "mass_kg": {"type": "number", "description": "Of one instance at the stated size. Must agree with density x solid_fraction x box volume within a factor of two. Check it against what such a thing weighs: a 15 m street tree is 3-8 tonnes, a park bench 40-80 kg, a 12 m river launch 8-15 tonnes."},
        "friction_static": {"type": "number"}, "friction_dynamic": {"type": "number"}, "restitution": {"type": "number"},
        "drag_coefficient": {"type": "number", "description": "Cd on its frontal area: 0.47 sphere, 1.05 cube, 1.2 flat plate or cloth, 0.3-0.5 a leafy crown (porous)."},
        "frontal_fill": {"type": "number", "description": "Share of its upright bounding face the wind meets (1 solid, 0.2 a railing)."},
        "stiffness_class": {"type": "string", "enum": ["very flexible", "flexible", "medium", "stiff", "rigid"]},
        "damping_ratio": {"type": "number", "description": "Of its first sway, swing or bob mode: 0.02 (a steel sign on a chain) to 0.3 (a leafy crown, a hull in water)."},
        "max_deflection_deg": {"type": "number", "description": "skeleton: the most its tip or free end leans from rest in a strong gust before it would break or look wrong."},
        "collider": {"type": "string", "enum": ["none", "sphere", "capsule", "box", "convex", "mesh"]},
        "failure": {"type": "object", "description": "Only for a plant rooted in the ground (tree, bush, flower, reed, grass): how it fails when the wind is too strong. Leave it out for everything else.",
                    "properties": {
            "species": {"type": "string", "description": "What species (or genus, or kind) it looks like in the photograph."},
            "manner": {"type": "string", "description": "One sentence: how such a plant fails in a gale (the stem kinks, the trunk snaps below the crown, the root plate lifts...)."},
            "wind_ms": {"type": "number", "description": "The 3-second gust speed, m/s, AT THE PLANT'S OWN HEIGHT (0.7 of the way up it, not at the 10 m of a weather report: at 0.4 m above open ground the wind is roughly half the 10 m wind), that half of the plants like this, healthy and in leaf or flower as shown, do not survive."},
            "spread": {"type": "number", "description": "How much that speed varies from one such plant to the next: the standard deviation of its natural logarithm (0.1 very alike, 0.3 very mixed)."},
            "snap_share": {"type": "number", "description": "Of those that fail, the share whose stem or trunk snaps so the top comes away. The rest go over at the root or at the foot of the stem and stay attached."},
            "snap_at": {"type": "number", "description": "Where it snaps, as a share of its height from the ground (0.1-0.75)."},
            "snapped_mass_share": {"type": "number", "description": "The share of the plant's above-ground mass that comes away when it snaps there (a conifer's top is a small share, a flower head may be half)."}},
            "required": ["species", "manner", "wind_ms", "spread", "snap_share", "snap_at", "snapped_mass_share"]},
        "questions": {"type": "array", "maxItems": 2, "items": {"type": "object", "properties": {
            "probe": {"type": "string", "enum": ["sway_steady", "gust_response", "drop_bounce", "slide_slope", "slide_tilt", "fall_drag", "float_bob", "swing", "gale_failure"]},
            "ask": {"type": "string", "description": "The question in one sentence: what about this object's motion you want to see."},
            "why": {"type": "string", "description": "Which value above you are least sure of and how the answer would change it."}},
            "required": ["probe", "ask", "why"]}},
        "confidence": {"type": "number", "description": "0-1 in the numbers above."},
        "why": {"type": "string"},
    }, "required": ["key", "what_it_is", "kind", "archetype", "material", "density_kg_m3", "solid_fraction", "mass_kg", "friction_static", "friction_dynamic",
                    "restitution", "drag_coefficient", "frontal_fill", "stiffness_class", "damping_ratio", "collider", "questions", "confidence", "why"]}}},
    "required": ["objects"],
}
SYSTEM = (
    "You set up a physics engine (Unity: rigid bodies, joints, colliders) for a walkable 3D scene rebuilt from one "
    "photograph. A person will walk through it, raise the wind, trigger gusts, push things and touch the water. For "
    "each built object you are shown, decide how it takes part and give the numbers the engine needs, as a physicist "
    "who has handled such objects would. Numbers must be mutually consistent: mass with size and material, friction "
    "with the surfaces, drag with the shape. Then pose at most two questions per object that a short generated video "
    "clip of the object alone could answer (how far it leans in a breeze, how it settles after a gust, whether it "
    "bounces, how it bobs). Ask only where the answer would change a number you are unsure of; a clip can show the "
    "shape and proportions of a motion far better than its speed. For every plant rooted in the ground also fill "
    "`failure`: name the species it looks like, say how such a plant fails in a gale, and at what gust. Judge it as a "
    "forester or a botanist would, from what is known of that species at that size; the engine breaks plants one by "
    "one by chance around your number, so give the true median, not a convenient one."
)


def _agent_user(rows: list[dict]) -> str:
    lines = [f"- {r['key']}: class {r['class']}, {r['instances']} instance(s), size as placed (x, y up, z) {r['size_m']} m, "
             f"prior kind {r['kind']}, prior material {r['material']['v']}, prior mass {r.get('mass_kg', {}).get('v')} kg" for r in rows]
    return ("The image is the photograph the scene was built from. These are the distinct built objects that could take part in "
            "the physics (ground, water surface and painted backdrops are left out):\n\n" + "\n".join(lines) +
            "\n\nReturn one entry per key, with the same key. Probes you can ask for: sway_steady (a held thing in a constant breeze: "
            "how far it leans, where it bends), gust_response (one gust then calm: how many swings to settle), drop_bounce (dropped "
            "on hard ground: how much it bounces), slide_slope (on a ramp: whether and how readily it slides), slide_tilt (on a plank tilting steadily steeper: the slope at which it lets go), fall_drag (a long "
            "fall: whether the air slows it), float_bob (on water after a wave: how it bobs and settles), swing (a hanging thing "
            "pulled aside and let go: its period against its length, how it dies away), gale_failure (a plant in a rising gale: "
            "whether it snaps, goes over or only bends, and where it breaks; never at what wind).")


def ask_agent(rows: list[dict], photo, cache_dir: Optional[Path], model_id: str = MODEL, no_api: bool = False, max_usd: float = 0.5) -> dict:
    """One call for all the objects. {"reply": {"objects": [...]}, "usd", "cached"}; raises without the API."""
    from pipeline.scene_plan.client import PlanModel, SpendLedger
    user = _agent_user(rows)
    ck = hashlib.sha256(json.dumps([model_id, SYSTEM, user, SCHEMA_VERSION, AGENT_SCHEMA], sort_keys=True).encode()).hexdigest()[:20]
    cache = Path(cache_dir) / f"blocks_{ck}.json" if cache_dir else None
    if cache is not None and cache.is_file():
        rec = json.loads(cache.read_text()); rec["cached"] = True
        return rec
    ledger = SpendLedger(Path(cache_dir), run_cap_usd=max_usd) if cache_dir else None
    if ledger is not None:
        ledger.check(0.05 + 0.004 * len(rows), "physics blocks")
    reply = PlanModel(model_id, no_api=no_api).read_photo(photo, SYSTEM, user, TOOL, AGENT_SCHEMA, max_tokens=min(1200 + 620 * len(rows), 20000),
                                                          purpose="Record the physical set-up of each object and the questions a clip could answer.")
    if ledger is not None:
        ledger.record("Physics Blocks", reply, ck, "physical set-up of the built objects")
    rec = dict(reply=reply.data, model=reply.model, usd=round(float(reply.usd), 4), seconds=round(float(reply.seconds), 1), cached=False)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rec, indent=1))
    return rec


def apply_agent(b: dict, a: dict) -> list[str]:
    """The agent's entry onto a block. Returns notes (what was refused and why)."""
    notes = []
    conf = float(np.clip(a.get("confidence", 0.5), 0.1, 0.8))
    if a.get("kind") in KINDS and a["kind"] != b["kind"]:
        notes.append(f"kind {b['kind']} -> {a['kind']}: {str(a.get('why', ''))[:120]}")
        b["kind"] = a["kind"]
    b["why"] = str(a.get("why") or b["why"])[:240]
    b["what_it_is"] = str(a.get("what_it_is") or "")[:120]
    if a.get("material"):
        b["material"] = V(a["material"], "llm", conf)
    if a.get("collider"):
        b["collider"] = V(collider_word(a["collider"]), "llm", conf)
    size = b["size_m"]; box = float(np.prod(size))
    if "mass_kg" in b or b["kind"] != "static":
        rho, solid = float(a.get("density_kg_m3") or 0), float(np.clip(a.get("solid_fraction") or 0, 0.0, 1.0))
        scaled = rho * solid * box
        mass = float(a.get("mass_kg") or 0)
        if scaled > 0 and mass > 0 and not 0.5 <= mass / scaled <= 2.0:
            notes.append(f"the agent's mass {mass:.4g} kg disagrees with its own density x fill x box ({scaled:.4g} kg): the geometric mean is used")
            mass = math.sqrt(mass * scaled); conf = min(conf, 0.3)
        elif mass <= 0:
            mass = scaled
        if mass > 0:
            b["mass_kg"] = V(mass, "llm", conf, "kg", f"{a.get('material')}: {rho:g} kg/m3 x {solid:g} of its box")
            b["density_kg_m3"] = V(rho, "llm", conf, "kg/m3")
            if "centre_of_mass" not in b:
                low = {"skeleton": 0.40, "floating": 0.35}.get(b["kind"], 0.5)
                b["centre_of_mass"] = V([0.0, low * size[1], 0.0], "scaling", 0.3, "m", "on its axis (no mesh bounds)")
    if "mass_kg" in b:
        b["friction"] = {"static": V(float(np.clip(a.get("friction_static", 0.6), 0.02, 1.5)), "llm", conf),
                         "dynamic": V(float(np.clip(min(a.get("friction_dynamic", 0.45), a.get("friction_static", 0.6)), 0.01, 1.5)), "llm", conf)}
        b["restitution"] = V(float(np.clip(a.get("restitution", 0.1), 0.0, 0.95)), "llm", conf)
        b.setdefault("drag", {"linear": V(0.0, "physics", 0.9, "1/s"), "angular": V(0.05, "prior", 0.3, "1/s")})
        w = b.setdefault("wind", {})
        w["cd"] = V(float(np.clip(a.get("drag_coefficient", 1.0), 0.05, 2.5)), "llm", conf)
        fillv = float(np.clip(a.get("frontal_fill", 0.7), 0.02, 1.0))
        w["area_m2"] = V(max(size[0], size[2]) * size[1] * fillv, "scaling", conf, "m2", f"the agent's {fillv:g} of the larger upright face")
        for k in ("terminal_ms", "slides_at_ms", "tips_at_ms"):
            w.pop(k, None)
        if b["kind"] != "floating":
            b.pop("buoyancy", None)
        fill_derived(b)
        if b["kind"] == "skeleton" or (b["kind"] == "floating" and a.get("archetype") == "moored"):
            at = a.get("archetype") if a.get("archetype") in arch.ARCHETYPES else None
            if b["kind"] == "skeleton" and at == "moored":
                at = None
            kw = dict(damping_ratio=float(np.clip(a.get("damping_ratio", 0.08), 0.01, 0.5)))
            if a.get("held") in ("side", "top", "top+front"):
                kw["held"] = a["held"]
            if a.get("max_deflection_deg"):
                kw["max_deflection_deg"] = float(np.clip(a["max_deflection_deg"], 1.0, 150.0))
            sk = default_skeleton(b, at, a.get("stiffness_class") or "medium", **kw)
            sk["damping_ratio"] = V(kw["damping_ratio"], "llm", conf)
            if a.get("max_deflection_deg") and sk.get("max_deflection_deg", {}).get("v") is not None:
                sk["max_deflection_deg"] = V(kw["max_deflection_deg"], "llm", conf, "deg")
            sk["stiffness_class"] = V(a.get("stiffness_class") or "medium", "llm", conf)
            b["skeleton"] = sk
        else:
            b.pop("skeleton", None)
        if is_plant(b):
            fill_failure(b)
            apply_failure(b, a, float(np.clip(a.get("confidence", 0.5), 0.1, 0.8)))      # its own: a doubtful mass says nothing about this
        else:
            b.pop("failure", None)
        if b["kind"] == "floating" and "buoyancy" in b:
            b["buoyancy"]["damping_ratio"] = V(float(np.clip(a.get("damping_ratio", 0.35), 0.05, 0.9)), "llm", conf)
    b["questions"] = [q for q in (a.get("questions") or []) if isinstance(q, dict) and q.get("probe")][:2]
    return notes


# ── a run ────────────────────────────────────────────────────────────────────

SKIP_KINDS = ("terrain", "water", "backdrop", "landmark", "formation")


def rows_of(run_dir: Path) -> dict[str, dict]:
    """Prior blocks for every model of a run, by model key (variants of one model share a base key)."""
    from pipeline.scene_graph.physical import base_key
    import re
    f = Path(run_dir) / "Scene Graph" / "physical_properties.json"
    if not f.is_file():
        return {}
    table = json.loads(f.read_text())
    out: dict[str, dict] = {}
    for key, rec in table.items():
        b = from_prior(key, rec)
        b["base"] = base_key(re.sub(r"_hue\d+$", "", key))
        b["scene_kind"] = rec.get("kind")
        geom = rec.get("geometry") or {}
        if geom.get("file"):
            b["file"] = f"{geom.get('stage') or ''}/{geom['file']}".lstrip("/")
        out[key] = b
    return out


def build_run(run_dir: Path, out_dir: Path, cache_dir: Path, use_api: bool = True, model_id: str = MODEL, max_agent_objects: int = 40,
              log: Callable[[str], None] = print) -> dict:
    """Blocks for a run: priors, then the agent over the distinct objects that have a body.
    Writes <out>/physics_objects.json and returns it. The run directory is only read."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    blocks = rows_of(run_dir)
    groups: dict[str, list[str]] = {}
    for key, b in blocks.items():
        if b["scene_kind"] in SKIP_KINDS or b["scene_kind"] == "card":
            continue
        groups.setdefault(b["base"], []).append(key)
    heads = [blocks[min(ks, key=len)] for _, ks in sorted(groups.items())][:max_agent_objects]
    agent = dict(asked=0, usd=0.0, cached=False, error=None, notes=[])
    if use_api and heads:
        try:
            from PIL import Image
            photo = next((p for p in (run_dir / "input.png", run_dir / "input.jpg") if p.is_file()), None)
            rec = ask_agent(heads, Image.open(photo).convert("RGB"), cache_dir, model_id)
            agent.update(asked=len(heads), usd=rec["usd"], cached=rec["cached"], model=rec.get("model"))
            by = {str(o.get("key")): o for o in (rec["reply"].get("objects") or []) if isinstance(o, dict)}
            for h in heads:
                a = by.get(h["key"])
                if a is None:
                    agent["notes"].append(f"{h['key']}: no entry in the agent's reply")
                    continue
                for key in groups[h["base"]]:
                    for n in apply_agent(blocks[key], a):
                        if key == h["key"]:
                            agent["notes"].append(f"{key}: {n}")
        except Exception as exc:  # noqa: BLE001 -- priors stand without the agent
            agent["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
            log(f"physics blocks: agent not used ({agent['error']})")
    doc = dict(version=SCHEMA_VERSION, run=run_dir.name, objects=blocks, agent=agent, summary=summary(blocks, agent))
    try:
        # the ground's own materials and how they give under a load (physics/ground.py)
        from physics import ground as _ground
        doc["ground"] = _ground.blocks_for(run_dir, log=log)
    except Exception as exc:  # noqa: BLE001 -- the objects stand without it
        log(f"physics blocks: ground not written ({type(exc).__name__}: {exc})")
    (out_dir / "physics_objects.json").write_text(json.dumps(strip_tracks(doc), indent=1))
    return doc


def strip_tracks(o: Any) -> Any:
    """JSON-safe copy (numpy out, simulation tracks dropped)."""
    if isinstance(o, dict):
        return {k: strip_tracks(v) for k, v in o.items() if k != "track"}
    if isinstance(o, (list, tuple)):
        return [strip_tracks(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def summary(blocks: dict, agent: Optional[dict] = None) -> dict:
    kinds: dict[str, int] = {}; srcs: dict[str, int] = {}; arche: dict[str, int] = {}
    for b in blocks.values():
        kinds[b["kind"]] = kinds.get(b["kind"], 0) + 1
        if "skeleton" in b:
            a = b["skeleton"]["archetype"]; arche[a] = arche.get(a, 0) + 1
        for v in walk_values(b):
            s = str(v["src"]).split(":")[0]; srcs[s] = srcs.get(s, 0) + 1
    out = dict(objects=len(blocks), kinds=kinds, archetypes=arche, values_by_source=srcs,
               questions=sum(len(b.get("questions") or []) for b in blocks.values()))
    if agent:
        out["agent"] = {k: agent.get(k) for k in ("asked", "usd", "cached", "error")}
        out["agent_notes"] = len(agent.get("notes") or [])
    return out


def walk_values(o: Any):
    if isinstance(o, dict):
        if "v" in o and "src" in o:
            yield o
            return
        for k, v in o.items():
            if k != "sim":
                yield from walk_values(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk_values(v)


def validate(b: dict) -> list[str]:
    """What is wrong with a block (empty: nothing). The test and the exporter both run it."""
    bad = []
    if b.get("kind") not in KINDS:
        bad.append(f"kind {b.get('kind')!r}")
    for v in walk_values(b):
        if not 0.0 <= float(v.get("conf", -1)) <= 1.0:
            bad.append(f"confidence {v.get('conf')}")
        if not v.get("src"):
            bad.append("a value without a source")
    if b.get("kind") in ("rigid", "floating", "skeleton"):
        for k in ("mass_kg", "friction", "restitution", "wind"):
            if k not in b:
                bad.append(f"{b['kind']} without {k}")
        if "mass_kg" in b and not float(b["mass_kg"]["v"]) > 0:
            bad.append("mass not positive")
    if b.get("kind") == "skeleton" and "skeleton" not in b:
        bad.append("skeleton without a skeleton")
    if b.get("kind") == "floating" and "buoyancy" not in b:
        bad.append("floating without buoyancy")
    if "friction" in b and float(b["friction"]["dynamic"]["v"]) > float(b["friction"]["static"]["v"]) + 1e-9:
        bad.append("dynamic friction above static")
    wc = (b.get("skeleton") or {}).get("wind_curve")
    if wc is not None:                                               # a wind ladder's curve (probes/sweep.py)
        c = wc.get("v") if isinstance(wc, dict) else None
        ms = (c or {}).get("ms") or []; k = (c or {}).get("stiffness_scale") or []
        if not isinstance(c, dict) or len(ms) < 2 or len(k) != len(ms) or any(y <= x for x, y in zip(ms, ms[1:])) \
                or not all(0.05 <= float(x) <= 20.0 for x in k):
            bad.append("skeleton.wind_curve malformed (speeds rising, one stiffness factor each, 0.05-20)")
        elif c.get("damping_ratio") is not None and (len(c["damping_ratio"]) != len(ms) or not all(0.0 < float(z) <= 1.5 for z in c["damping_ratio"])):
            bad.append("skeleton.wind_curve damping malformed")
    f = b.get("failure")
    if f is not None and not is_plant(b):
        bad.append("failure on something that is not a rooted plant")
    elif f is None and is_plant(b) and "mass_kg" in b:
        bad.append("a rooted plant without failure")
    elif f is not None:
        for k, (lo, hi) in FAILURE_BOUNDS.items():
            if k not in f:
                bad.append(f"failure without {k}")
            elif not lo <= float(f[k]["v"]) <= hi:
                bad.append(f"failure.{k} {f[k]['v']} outside {lo}-{hi}")
        if not float((f.get("piece_mass_kg") or {}).get("v") or 0) > 0:
            bad.append("failure without a piece mass")
        elif "mass_kg" in b and float(f["piece_mass_kg"]["v"]) > max(float(b["mass_kg"]["v"]), 0.001) * 1.0001 and f["piece_mass_kg"]["src"] != "scaling":
            bad.append("the snapped piece outweighs the plant")
        if str(f.get("wind_ms", {}).get("src", "")).startswith("probe"):
            bad.append("failure.wind_ms from a clip (a clip shows no wind speed)")
    return bad


def compact(b: dict) -> dict:
    """The block as the bundle carries it: values kept with their sources, the reference
    mass-spring form kept (the engine may run it where joints do not fit), run-only fields dropped."""
    out = {k: v for k, v in b.items() if k not in ("base", "scene_kind", "file", "instances", "density_kg_m3", "volume_m3")}
    return strip_tracks(out)


def _probe_leaves(d, path=()):
    """(path, value record) of every probe-sourced value in a section."""
    if isinstance(d, dict) and "v" in d and "src" in d:
        if str(d["src"]).startswith("probe"):
            yield path, d
        return
    if isinstance(d, dict):
        for k, v in d.items():
            if k not in ("joints", "sim", "bones"):
                yield from _probe_leaves(v, path + (k,))


def _set_leaf(d: dict, path: tuple, rec: dict) -> None:
    for k in path[:-1]:
        d = d.setdefault(k, {})
    d[path[-1]] = rec


def graft(physics: dict, objects: dict, section: str = "failure", probe_only: bool = False) -> tuple[dict, list[str]]:
    """A bundle's physics.json with one section of its object blocks taken from newer blocks and
    nothing else touched. Returns it and the keys that got the section. A model the blocks do not
    have takes its base model's. A value a clip set in the bundle stays unless the newer block's
    is from a clip too. `probe_only`: only the newer blocks' clip-set values are taken."""
    import re
    out = json.loads(json.dumps(physics)); done = []
    for key, b in (out.get("objects") or {}).items():
        if probe_only:
            src = objects.get(key) or objects.get(re.sub(r"_v\d+$", "", key))
            if src is None or src.get(section) is None:
                continue
            leaves = list(_probe_leaves({section: src[section]}))
            if src.get("size_m") and b.get("size_m") and abs(float(src["size_m"][1]) / max(float(b["size_m"][1]), 1e-9) - 1.0) > 0.02:
                leaves = []
            for path, rec in leaves:
                if len(path) == 1:
                    b[section] = json.loads(json.dumps(rec))
                else:
                    _set_leaf(b, path, json.loads(json.dumps(rec)))
            if leaves:
                done.append(key)
            continue
        src = objects.get(key) or objects.get(re.sub(r"_v\d+$", "", key))
        if src is not None and section in ("mass_kg", "skeleton", "buoyancy") and src.get("size_m") and b.get("size_m") \
                and abs(float(src["size_m"][1]) / max(float(b["size_m"][1]), 1e-9) - 1.0) > 0.02:
            continue                                                 # a different size of model: its own numbers, not these
        if src is None or src.get(section) is None:
            continue
        kept = [(p, r) for p, r in _probe_leaves({section: b.get(section)}) if b.get(section) is not None]
        b[section] = strip_tracks(src[section]) if not isinstance(src[section], dict) else json.loads(json.dumps(strip_tracks(src[section])))
        if section == "skeleton":                                    # the bundle holds models in the GL frame
            b[section] = to_gl({"skeleton": b[section]})["skeleton"]
        for path, rec in kept:                                       # what a clip set stays unless a clip set it again
            new = b
            for k in path:
                new = new.get(k) if isinstance(new, dict) else None
            if not (isinstance(new, dict) and str(new.get("src", "")).startswith("probe")):
                if len(path) == 1:
                    b[section] = rec
                else:
                    _set_leaf(b, path, rec)
        if section == "failure" and "mass_kg" in b:                  # the bundle keeps its own mass: the piece stays under it
            p = b[section]["piece_mass_kg"]
            p["v"] = _round(min(float(p["v"]), max(float(b["mass_kg"]["v"]), 0.001)))
        b["probes"] = list(b.get("probes") or []) + [i for i in src.get("probes") or [] if i not in (b.get("probes") or [])
                                                     and any(str(v.get("src")) == f"probe:{i}" for v in walk_values(b[section]))]
        done.append(key)
    return out, done


def to_gl(b: dict) -> dict:
    """The block in the bundle's frame: a model in a bundle is the server's with x negated
    (scene/mesh.py writes GLBs that way), so every model-frame position here turns with it."""
    def flip(p):
        return [-p[0]] + list(p[1:]) if isinstance(p, list) and len(p) == 3 and p[0] is not None else p
    if isinstance(b.get("centre_of_mass"), dict):
        b["centre_of_mass"]["v"] = flip(b["centre_of_mass"]["v"])
    sk = b.get("skeleton")
    if sk:
        for bone in sk.get("bones") or []:
            bone["head"], bone["tail"] = flip(bone["head"]), flip(bone["tail"])
        for n in ((sk.get("sim") or {}).get("nodes") or []):
            n["p"] = flip(n["p"])
    b["frame"] = "model (GL: the bundle's GLB)"
    return b
