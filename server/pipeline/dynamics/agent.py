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


# ── the agent looks at a clip ─────────────────────────────────────────────────

CHECK_TOOL = "record_clip_check"
CHECK_SCHEMA = {
    "type": "object",
    "properties": {
        "same_object": {"type": "boolean", "description": "The object keeps its identity, parts and size through the clip."},
        "plausible": {"type": "boolean", "description": "The motion is what this object would physically do in the stated wind or water."},
        "tempo": {"type": "string", "enum": ["real-time", "slow motion", "fast", "cannot tell"]},
        "slowdown": {"type": "number", "description": "How many times slower than real life the clip plays (1 = real time, 3 = a third of real speed)."},
        "amplitude": {"type": "string", "enum": ["too small", "about right", "exaggerated", "far exaggerated"],
                      "description": "The size of the motion against what the stated wind would really do to this object at this size."},
        "bends_where": {"type": "string", "enum": ["at the base (tilts as one piece)", "evenly along its length", "mostly in the upper part (stiff base, whippy top)", "parts move separately", "does not bend"]},
        "moves_as": {"type": "string", "enum": ["one piece", "stem and top separately", "many loose parts"]},
        "returns_to_rest": {"type": "string", "enum": ["yes, with visible swings", "yes, without swinging", "no", "not shown"]},
        "trust_shape": {"type": "boolean"}, "trust_amplitude": {"type": "boolean"}, "trust_tempo": {"type": "boolean"}, "trust_decay": {"type": "boolean"},
        "note": {"type": "string"},
    },
    "required": ["same_object", "plausible", "tempo", "slowdown", "amplitude", "bends_where", "moves_as", "returns_to_rest",
                 "trust_shape", "trust_amplitude", "trust_tempo", "trust_decay", "note"],
}
CHECK_SYSTEM = (
    "You check generated video clips that are used to set up physics for objects in a 3D scene. Each clip was made "
    "by an image-to-video model from a render of one object and a prompt naming a wind or a wave. Such clips are "
    "plausible pictures, not measurements: they often play in slow motion, exaggerate the motion, or change the "
    "object. Judge as a physicist would and say which readings from the clip deserve trust."
)


def check_clip(asset: dict, entry: dict, sheet, cache_dir: Optional[Path], model_id: str = MODEL, no_api: bool = False) -> dict:
    """The agent's reading of one clip from frames sampled through it (a contact sheet, each
    frame stamped with its time). {"reply": {...}, "usd", "cached"}; raises without the API."""
    from pipeline.scene_plan.client import PlanModel
    import io
    size = asset.get("size_m") or []
    user = (
        f"The image is {entry.get('frames_shown', 8)} frames sampled evenly through a 7 second clip at 24 fps, in reading order, each "
        f"stamped with its time.\n\nObject: {asset['key']} ({asset['cls']}), about {float(size[1]) if len(size) > 1 else 1.0:.2f} m tall as placed.\n"
        f"The clip was asked for as: \"{entry['prompt']}\"\nStated wind: {entry.get('wind_ms', 0)} m/s. Kind: {entry['kind']}.\n"
        f"Measured from the clip: {json.dumps(entry.get('summary') or {})}\n\n"
        "The first frame is a flat render; the video model usually repaints the backdrop and ground after it (a studio wall, "
        "soil at the foot) and may relight the object. That is expected and is not a change of identity: same_object is "
        "false only when the object itself turns into something else, grows or loses parts, or changes size.\n"
        "Say whether the object stays itself, whether the motion is physically plausible for it, whether the clip is in real "
        "time, how the size of the motion compares with reality, where along its length it bends, whether it moves as one "
        "piece, and whether it comes back to rest. Then say which of shape, amplitude, tempo and decay can be trusted."
    )
    buf = io.BytesIO(); sheet.save(buf, format="JPEG", quality=80)
    key = hashlib.sha256(json.dumps([model_id, CHECK_SYSTEM, user, hashlib.sha256(buf.getvalue()).hexdigest()], sort_keys=True).encode()).hexdigest()[:20]
    cache = Path(cache_dir) / f"check_{key}.json" if cache_dir else None
    if cache is not None and cache.is_file():
        rec = json.loads(cache.read_text()); rec["cached"] = True
        return rec
    reply = PlanModel(model_id, no_api=no_api).read_photo(sheet, CHECK_SYSTEM, user, CHECK_TOOL, CHECK_SCHEMA, max_tokens=1200,
                                                          purpose="Record whether this generated clip can be trusted and for what.")
    rec = dict(reply=reply.data, model=reply.model, usd=round(float(reply.usd), 4), cached=False)
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rec, indent=1))
    return rec
