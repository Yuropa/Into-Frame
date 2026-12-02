"""The agent's reading of one asset: how it moves, what clip would show that, and its
prior for the numbers a clip cannot give (mass, friction, bounce, collider).

One call per asset. The agent sees the photograph and a clean render of the asset, and is
told the asset's class, its size as placed, how many instances stand in the scene and the
class prior from scene_graph/physical.py. It may ask for more than one clip (a steady
breeze for frequency and amplitude, a gust then calm for the decay) and may decline an
asset that does not move. Replies are cached by what was asked.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

MODEL = "anthropic:claude-sonnet-5-5"
TOOL = "record_dynamics"

SCHEMA = {
    "type": "object",
    "properties": {
        "what_it_is": {"type": "string", "description": "One line: what the object is, as seen."},
        "body": {"type": "string", "enum": ["rooted", "rigid", "floating", "static"],
                 "description": "rooted: fixed at its base and bends in wind (plants, flags, masts). rigid: a loose rigid body gravity and collisions move. floating: rides a water surface. static: never moves at the scale of the scene."},
        "moves": {"type": "boolean", "description": "False to decline: nothing here would visibly move in ordinary wind or water."},
        "why": {"type": "string"},
        "clips": {"type": "array", "maxItems": 2, "items": {"type": "object", "properties": {
            "kind": {"type": "string", "enum": ["steady", "gust_release", "bob"],
                     "description": "steady: a constant breeze (frequency, amplitude). gust_release: one strong gust that stops, then calm (decay). bob: a floating object settling after a wave."},
            "prompt": {"type": "string", "description": "The video prompt: this single object, what the wind or water does to it, in plain physical terms. The camera is locked off; say nothing of the camera."},
            "wind_ms": {"type": "number", "description": "The wind speed in m/s the prompt describes (0 for bob)."},
        }, "required": ["kind", "prompt", "wind_ms"]}},
        "mass_kg": {"type": "number", "description": "Mass of one instance at the stated size."},
        "stiffness_class": {"type": "string", "enum": ["very flexible", "flexible", "medium", "stiff", "rigid"]},
        "damping_ratio": {"type": "number", "description": "Prior damping ratio of the first sway (or bob) mode, 0.02-0.3."},
        "sway_freq_hz": {"type": "number", "description": "Prior first-mode sway (or bob) frequency at the stated size."},
        "friction_static": {"type": "number"}, "friction_dynamic": {"type": "number"}, "restitution": {"type": "number"},
        "collider": {"type": "string", "enum": ["none", "sphere", "capsule", "box", "convex hull", "mesh"]},
        "confidence": {"type": "number", "description": "0-1 in the numbers above."},
    },
    "required": ["what_it_is", "body", "moves", "why", "clips", "mass_kg", "stiffness_class", "damping_ratio",
                 "sway_freq_hz", "friction_static", "friction_dynamic", "restitution", "collider", "confidence"],
}

SYSTEM = (
    "You set up physics for objects in a 3D scene rebuilt from one photograph. For each object you decide how it "
    "moves and ask for short generated video clips of it moving, which are then measured to fit a mass-spring "
    "skeleton (sway frequency, amplitude, damping). A generated clip is a plausible motion, not a measurement, so "
    "say exactly what wind you are asking it to show: the fit is the response per unit of that wind. Ask only for "
    "motion a seven-second clip of the object alone on a plain background can show. Give numbers a physicist "
    "would accept for this object at this size."
)


def _user(asset: dict) -> str:
    size = asset.get("size_m") or []
    return (
        f"The first image is the photograph the scene was built from. The second is a clean render of one asset "
        f"from that scene, alone, side on.\n\n"
        f"Asset: {asset['key']}\nClass: {asset['cls']}\n"
        f"Size as placed (median instance), metres (x, y up, z): {[round(float(s), 2) for s in size]}\n"
        f"Instances in the scene: {asset.get('instances')}\n"
        f"Class prior (not a reading of this object): {json.dumps(asset.get('prior') or {})}\n\n"
        "Decide the body type and whether it moves. If it does, ask for one or two clips: 'steady' (a constant "
        "breeze: gives frequency and amplitude) and optionally 'gust_release' (one gust, then still air: gives the "
        "decay) for something rooted; 'bob' for something floating. Write each prompt for an image-to-video model "
        "that starts from the render: name the object, the wind in everyday words that match your wind_ms "
        "(light breeze 2-3 m/s, moderate 5-6, fresh 8-10), and that it stays rooted, keeps its shape and nothing "
        "else appears. Then give your priors for mass, stiffness class, damping ratio, first-mode frequency, "
        "friction, restitution and collider."
    )


def ask(asset: dict, photo, render_image, cache_dir: Optional[Path], model_id: str = MODEL, no_api: bool = False,
        max_usd: float = 0.25) -> dict:
    """{"reply": {...}, "model", "usd", "cached"}; raises on an unavailable API."""
    from pipeline.scene_plan.client import PlanModel
    user = _user(asset)
    key = hashlib.sha256(json.dumps([model_id, SYSTEM, user, asset.get("render_sha")], sort_keys=True).encode()).hexdigest()[:20]
    cache = Path(cache_dir) / f"agent_{key}.json" if cache_dir else None
    if cache is not None and cache.is_file():
        rec = json.loads(cache.read_text()); rec["cached"] = True
        return rec
    reply = PlanModel(model_id, no_api=no_api).read_photo(
        photo, SYSTEM, user, TOOL, SCHEMA, max_tokens=2000, extra_images=[render_image],
        purpose="Record how this object moves, the clips to generate, and the prior physical parameters.")
    rec = dict(reply=reply.data, model=reply.model, usd=round(float(reply.usd), 4), seconds=round(float(reply.seconds), 1), cached=False)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rec, indent=1))
    return rec


def from_prior(asset: dict) -> dict:
    """The reply the agent would be asked for, filled from the class prior alone (no API)."""
    from pipeline.dynamics.skeleton import frequency_prior
    pr = asset.get("prior") or {}
    body = {"rooted": "rooted", "floating": "floating", "dynamic": "rigid", "kinematic": "static"}.get(pr.get("body"), "static")
    h = float((asset.get("size_m") or [0, 1, 0])[1] or 1.0)
    clips = []
    if body == "rooted":
        clips = [dict(kind="steady", wind_ms=5.0, prompt=f"A single {asset['cls']} sways in a steady moderate breeze, rooted in place, keeping its shape. Nothing else appears.")]
    elif body == "floating":
        clips = [dict(kind="bob", wind_ms=0.0, prompt=f"A single {asset['cls']} floats on calm water, bobbing and rocking gently after a small wave passes. Nothing else appears.")]
    return dict(what_it_is=asset["cls"], body=body, moves=bool(clips), why="class prior (no agent call)", clips=clips,
                mass_kg=float(pr.get("mass_kg") or 1.0), stiffness_class="medium", damping_ratio=0.08,
                sway_freq_hz=frequency_prior(h), friction_static=float(pr.get("friction_static") or 0.6),
                friction_dynamic=float(pr.get("friction_dynamic") or 0.45), restitution=float(pr.get("restitution") or 0.1),
                collider=str(pr.get("collider") or "convex hull").split(" ")[0] if pr.get("collider") else "convex hull", confidence=0.2)
