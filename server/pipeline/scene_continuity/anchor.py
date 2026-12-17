"""What the photograph shows of the place, read by an agent as lines and boxes to build on.

read()    one call: along each bank, where the water's edge, the upper level and the tree tops run in the
          picture; the boats moored there and the trees that stand apart; the style every model shares
Anchor    the same as functions of the direction from the camera, in the scene's own frame

The picture's pixels map to directions as the panorama was built (util.captured_cone: linear in angle), so
that what is built on a line covers that line in the opening view.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np

MODEL = "claude-opus-5-5"
LINE = {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}
BOX = {"type": "array", "items": {"type": "number"}}
SCHEMA = {"type": "object", "required": ["banks", "boats", "trees", "style"], "properties": {
    "banks": {"type": "array", "items": {"type": "object", "required": ["side", "water_edge", "upper_edge", "tree_tops"], "properties": {
        "side": {"type": "string", "enum": ["left", "right"]},
        "water_edge": dict(LINE, description="Where the bank's wall or ground meets the water; behind moored boats, where it must run. [x, y] points from the picture's edge to the farthest place still told apart, 5 to 12 of them."),
        "upper_edge": dict(LINE, description="The edge (parapet or kerb) of the level the street and its row of trees stand on, over the same stretch: where there are several walls or decks one above the other, the highest. Empty when there is no upper level."),
        "tree_tops": dict(LINE, description="The outline of the tree tops against the sky over the same stretch, with each distinct crown's top and the dips between. Empty without trees.")}}},
    "boats": {"type": "array", "description": "Every boat MOORED at a bank that is at least 3 % of the picture wide, nearest first. Not those under way.", "items": {
        "type": "object", "required": ["what", "box", "near_waterline", "far_waterline"], "properties": {
            "what": {"type": "string", "description": "its type, build and colours, in 15 to 40 words"},
            "box": dict(BOX, description="x0, y0, x1, y1"),
            "near_waterline": dict(BOX, description="[x, y] where the hull's end nearer the camera meets the water; may lie outside the picture (below 0 or above 1) when the picture cuts the boat. Both points lie on the hull itself, at its ends, not beyond them"),
            "far_waterline": dict(BOX, description="[x, y] where its other end meets the water")}}},
    "trees": {"type": "array", "description": "Trees that stand apart from the row along the street: on the low quay or at the water, at most 12.", "items": {
        "type": "object", "required": ["kind", "box", "foot"], "properties": {
            "kind": {"type": "string", "description": "weeping willow, plane, poplar, ..."},
            "box": dict(BOX, description="x0, y0, x1, y1 of the crown and stem"), "foot": dict(BOX, description="[x, y] of the stem's foot, seen or estimated")}}},
    "style": {"type": "object", "required": ["palette", "brief"], "properties": {
        "palette": {"type": "object", "description": "sRGB 0-255 [r, g, b] as seen in the photograph, sunlit: stone, paving, foliage, metal, roof, render or plaster", "additionalProperties": dict(BOX)},
        "brief": {"type": "string", "description": "80 to 140 words for the artists who model the parts of this scene separately, so that they look as if they belong together: period and place, materials, how worn, light (direction, hardness, warmth), how strong the colours are, how much small detail shows."}}}}}
SYSTEM = ("You measure photographs for a 3D reconstruction. All coordinates are fractions of the picture, x from the left and y from the top, 0 to 1, read to three decimals. "
          "Be exact about the lines: models are built on them, and they are overlaid on the photograph. Call the tool once.")


def read(photo, place: str, budget, cache: Path, model: str = MODEL, log=print) -> Optional[dict]:
    """The agent's reading, kept in `cache`."""
    cache = Path(cache)
    if cache.is_file():
        return json.loads(cache.read_text())
    import anthropic
    from pipeline.object_modelling.modeller import _jpeg
    from pipeline.scene_plan.client import resolve_anthropic_key
    W, H = photo.size
    con = [{"type": "text", "text": f"The photograph{' (' + place + ')' if place else ''}:"}, _jpeg(photo, 1568)]
    for name, b in (("left third", (0, .35, .34, .85)), ("middle", (.33, .35, .67, .85)), ("right third", (.66, .35, 1, .85))):
        con += [{"type": "text", "text": f"Its {name}, larger: this crop spans x {b[0]} to {b[2]}, y {b[1]} to {b[3]} of the whole picture."},
                _jpeg(photo.crop((int(b[0] * W), int(b[1] * H), int(b[2] * W), int(b[3] * H))).resize((1200, int(1200 * (b[3] - b[1]) * H / ((b[2] - b[0]) * W)))), 1200)]
    con.append({"type": "text", "text": "Read the banks, the moored boats, the trees that stand apart and the style."})
    client = anthropic.Anthropic(api_key=resolve_anthropic_key(), timeout=600, max_retries=1)
    rid = budget.reserve("anchor", 0.5)
    m = client.messages.create(model=model, max_tokens=12000, system=SYSTEM, messages=[{"role": "user", "content": con}],
                               tools=[{"name": "layout", "description": "Record the reading.", "input_schema": SCHEMA}])
    usd = budget.settle(rid, "anchor", model, m.usage)
    got = next((b.input for b in m.content if b.type == "tool_use"), None)
    if not isinstance(got, dict) or not got.get("banks"):
        raise RuntimeError(f"no reading in the reply ({m.stop_reason})")
    got = clean(got)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(got, indent=1, ensure_ascii=False))
    log(f"anchor: {len(got['banks'])} bank(s), {len(got['boats'])} moored boat(s), {len(got['trees'])} tree(s) apart, ${usd:.2f}")
    return got


def clean(d: dict) -> dict:
    """Only well-formed lines, boxes and points."""
    def pts(v, n=2):
        return [[float(a) for a in p] for p in (v or []) if isinstance(p, (list, tuple)) and len(p) == n and all(isinstance(a, (int, float)) for a in p)]

    def vec(v, n):
        return [float(a) for a in v] if isinstance(v, (list, tuple)) and len(v) == n and all(isinstance(a, (int, float)) for a in v) else None
    out = {"banks": [], "boats": [], "trees": [], "style": d.get("style") if isinstance(d.get("style"), dict) else {}}
    for b in d.get("banks") or []:
        if isinstance(b, dict) and b.get("side") in ("left", "right") and len(pts(b.get("water_edge"))) >= 2:
            out["banks"].append({"side": b["side"], **{k: pts(b.get(k)) for k in ("water_edge", "upper_edge", "tree_tops")}})
    for b in d.get("boats") or []:
        v = [vec(b.get("box"), 4), vec(b.get("near_waterline"), 2), vec(b.get("far_waterline"), 2)] if isinstance(b, dict) else [None]
        if all(v):
            out["boats"].append(dict(what=str(b.get("what") or "moored boat"), box=v[0], near_waterline=v[1], far_waterline=v[2]))
    for t in d.get("trees") or []:
        v = [vec(t.get("box"), 4), vec(t.get("foot"), 2)] if isinstance(t, dict) else [None]
        if all(v):
            out["trees"].append(dict(kind=str(t.get("kind") or "tree"), box=v[0], foot=v[1]))
    return out


class Rays:
    """Picture coordinates (0..1) to directions, and back, in the terrain's frame (the camera over the origin)."""

    def __init__(self, hfov_deg: float, vfov_deg: float, pitch_deg: float, cam_y: float):
        self.h, self.v, self.p, self.cam_y = float(hfov_deg), float(vfov_deg), float(pitch_deg), float(cam_y)

    def angles(self, x, y):
        """(longitude to the right, latitude down), degrees."""
        return (np.asarray(x, float) - 0.5) * self.h, (np.asarray(y, float) - 0.5) * self.v + self.p

    def on_level(self, p, level: float, reach: float = 1e9) -> Optional[np.ndarray]:
        """Where the picture point p meets the horizontal plane y = level: (x, z), or None beyond `reach`."""
        lon, lat = self.angles(*p)
        drop = self.cam_y - level
        if lat * drop <= 0.02 * abs(drop):
            return None
        r = drop / math.tan(math.radians(lat))
        return None if r > reach or r <= 0 else r * np.array([math.sin(math.radians(lon)), math.cos(math.radians(lon))])

    def picture(self, x, y, z):
        """Picture coordinates of places in the world (outside 0..1: not in it)."""
        lon, lat = np.degrees(np.arctan2(x, z)), np.degrees(np.arctan2(self.cam_y - np.asarray(y, float), np.hypot(x, z)))
        return 0.5 + lon / self.h, 0.5 + (lat - self.p) / self.v

    def height(self, line, x, z, outside=np.nan):
        """World height of a picture line (polyline of [x, y]) at the places (x, z): where the line's direction
        passes over them. `outside`: the value off the line's ends."""
        lon = np.degrees(np.arctan2(x, z))
        L = np.array(sorted((list(p) for p in line), key=lambda p: p[0]), float).reshape(-1, 2)
        if len(L) < 2:
            return np.full(np.shape(lon), outside, float)
        lo, la = self.angles(L[:, 0], L[:, 1])
        h = self.cam_y - np.hypot(x, z) * np.tan(np.radians(np.interp(lon, lo, la)))
        return np.where((lon >= lo[0] - 0.5) & (lon <= lo[-1] + 0.5), h, outside)


ASSIGN = {"type": "object", "required": ["boats"], "properties": {"boats": {"type": "array", "items": {
    "type": "object", "required": ["index", "model"], "properties": {"index": {"type": "integer"}, "model": {"type": "string"}}}}}}


def assign(boats: list, existing: dict, most_new: int, budget, cache: Path, model: str = "claude-sonnet-5-5", log=print) -> list:
    """Which model each moored boat takes: the id of one the scene already has (`existing`: id -> what it is),
    or "new_<i>", i the index of the boat it is modelled after. One short call; kept in `cache`."""
    if not boats:
        return []
    cache = Path(cache)
    if cache.is_file() and len(old := json.loads(cache.read_text())) == len(boats):
        return old
    import anthropic
    from pipeline.scene_plan.client import resolve_anthropic_key
    text = ("Boats moored in a photograph, nearest first in each row of the list:\n" + "\n".join(f"{i}: {b['what']}; {b['length']:.0f} m long as placed, {b['near_m']:.0f} m from the camera" for i, b in enumerate(boats))
            + "\n\n3D boat models the scene has:\n" + "\n".join(f"{k}: {v}" for k, v in existing.items())
            + f"\n\nGive every boat a model: one the scene has only where a visitor would take it for this very vessel (the same hull colour, the same height over the water, the same deckhouses), else a new one, "
              f"written new_<i> where i is the index of the boat it is to be modelled on; boats alike share a new one. A row of copies of one model is what must not be seen. At most {most_new} new ones: use them for the "
              "nearest and for the type most of the others are. Call the tool.")
    client = anthropic.Anthropic(api_key=resolve_anthropic_key(), timeout=300, max_retries=1)
    rid = budget.reserve("anchor:boats", 0.05)
    m = client.messages.create(model=model, max_tokens=2500, messages=[{"role": "user", "content": text}],
                               tools=[{"name": "assign", "description": "Record the models.", "input_schema": ASSIGN}])
    budget.settle(rid, "anchor:boats", model, m.usage)
    got = next((b.input for b in m.content if b.type == "tool_use"), None) or {}
    ok = set(existing) | {f"new_{i}" for i in range(len(boats))}
    named = {int(r["index"]): r["model"] for r in got.get("boats") or [] if isinstance(r, dict) and r.get("model") in ok}
    out = settle(named, len(boats), most_new, next(iter(existing), None))
    cache.write_text(json.dumps(out))
    log(f"anchor: moored boats take {out}")
    return out


def settle(named: dict, n: int, most_new: int, fallback: Optional[str]) -> list:
    """A whole answer: at most `most_new` new models, each modelled on itself; what is missing takes `fallback`."""
    new = [m for m in dict.fromkeys(named.values()) if m.startswith("new_")][:most_new]
    first = fallback or (new[0] if new else "new_0")
    return [named[i] if named.get(i) in new or (named.get(i) and not named[i].startswith("new_")) else first for i in range(n)]
