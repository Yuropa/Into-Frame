"""What each object to be modelled is: one look by an agent at the photograph and at the present models.

Writes the part of a spec the geometry cannot say: what the thing really is at this place, what can be seen
of it, where in the photograph one is best seen, which parts it must have, and, where the present model's
proportions are wrong for such a thing, better ones (held to LIMITS of the size it is placed at).
"""
from __future__ import annotations

import json
from pathlib import Path

from .budget import Budget

MODEL = "claude-opus-5-5"
LIMITS = {"floats": (0.6, 1.7), "other": (0.85, 1.2)}
SCHEMA = {"type": "object", "required": ["objects"], "properties": {"objects": {"type": "array", "items": {
    "type": "object", "required": ["id", "what", "facts", "photo_box", "parts"], "properties": {
        "id": {"type": "string"},
        "what": {"type": "string", "description": "The kind of thing, precisely, as it stands at this place (a moored Dutch-type houseboat, a cast-iron street lamp of the 1860s)."},
        "facts": {"type": "string", "description": "For the modeller, 80 to 220 words. Where a close picture of it is given, go through it from one end to the other: what each part is, where, how large against the whole, what colour. form and proportions, the parts a person would name, materials, colours, wear. Where the photograph shows it, what is seen; else what is typical here. Where people hide part of it, what is behind them."},
        "photo_box": {"type": ["array", "null"], "items": {"type": "number"}, "description": "x0, y0, x1, y1 in 0..1 of the photograph: the best view of one such thing in it, with nothing cut off. null when the photograph shows none large enough to learn from."},
        "parts": {"type": "array", "items": {"type": "string"}, "description": "One or two words each, at most three: parts it must have (hull, trunk, leaves)."},
        "size_m": {"type": "array", "items": {"type": "number"}, "description": "Only when the size given is wrong for this thing: the real x, y, z in metres."},
        "wrong_thing": {"type": "string", "description": "Only when no such thing can stand there: why it must not be modelled."}}}}}}
SYSTEM = ("You brief a 3D artist. A photograph was rebuilt as a walkable 3D scene, and some of its objects are to be modelled again, properly. "
          "You see the photograph and, numbered, a render of each object's present model, which is poor: trust it for what kind of thing stands there and which way it faces, not for its look. "
          "Describe each object for someone who will model it from your words and a crop. Be concrete and true to the place and its period. People are left out of the scene: never ask for them. Call the tool once, with every id.")


def describe(cands, photo, pictures: dict, crops: dict, place: str, budget: Budget, cache: Path, model: str = MODEL, log=print, hints: dict | None = None) -> dict:
    """{id: entry} from the agent; kept in `cache` so that a second run does not pay again."""
    import anthropic
    from pipeline.scene_plan.client import resolve_anthropic_key
    from .modeller import _jpeg
    rows = [dict(id=c.id, called=c.cls, size_m=c.size_m, copies=c.copies, nearest_m=c.nearest_m, axes=c.axes,
                 stands_in_photo_at=c.photo_box, **({"known": h["text"]} if (h := (hints or {}).get(c.id) or {}).get("text") else {})) for c in cands]
    old = json.loads(cache.read_text()) if cache.is_file() else {}
    rows = [r for r in rows if r["id"] not in old or (old[r["id"]].get("size_for") != r["size_m"] and not ((hints or {}).get(r["id"]) or {}).get("fixed_size"))]
    if not rows:
        return old
    content = [{"type": "text", "text": f"The photograph{' (' + place + ')' if place else ''}:"}, _jpeg(photo, 1568)]
    for r in rows:
        content.append({"type": "text", "text": json.dumps(r, ensure_ascii=False)})
        if r["id"] in pictures:
            content.append(_jpeg(pictures[r["id"]], 420))
        if r["id"] in crops:
            content += [{"type": "text", "text": "and where it stands in the photograph, close:"}, _jpeg(crops[r["id"]], 1000)]
    content.append({"type": "text", "text": "Brief every object."})
    client = anthropic.Anthropic(api_key=resolve_anthropic_key(), timeout=600, max_retries=1)
    rid = budget.reserve("describe", 0.5)
    m = client.messages.create(model=model, max_tokens=14000, system=SYSTEM, messages=[{"role": "user", "content": content}],
                               tools=[{"name": "brief", "description": "Record the briefs.", "input_schema": SCHEMA}])
    usd = budget.settle(rid, "describe", model, m.usage)
    got = next((b.input for b in m.content if b.type == "tool_use"), None)
    if not isinstance(got, dict) or not got.get("objects"):
        raise RuntimeError(f"no briefs in the reply ({m.stop_reason})")
    size = {r["id"]: r["size_m"] for r in rows}
    new = {str(o["id"]): dict(o, size_for=size.get(str(o["id"]))) for o in got["objects"] if isinstance(o, dict) and o.get("id")}
    out = {**old, **new}
    log(f"object modelling: {len(new)} object(s) briefed, ${usd:.2f}")
    cache.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def corrected(size, wanted, floats: bool):
    """The agent's size where it gave one, held to LIMITS of the placed size; a 0 (free) side stays free."""
    if not (isinstance(wanted, (list, tuple)) and len(wanted) == 3):
        return list(size)
    lo, hi = LIMITS["floats" if floats else "other"]
    return [round(float(min(max(w, s * lo), s * hi)), 3) if s and w else s for s, w in zip(size, wanted)]
