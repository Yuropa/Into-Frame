"""Recreation: what the photograph shows, rebuilt as geometry and anchored to it
(server/pipeline/urban/recreate.py).

A scene built from one photograph keeps the photograph as pixels wherever it can: the banks
are the picture projected on the terrain, a line of trees is a curtain of its own pixels stood
at its depth, a row of boats is a cut-out. Outside the frame everything is built: quays,
paving, trees as meshes, under the scene's light. A viewer who turns round, or walks toward
the far bank, crosses from one representation to the other, and that seam is what reads as
two places (the user, 11 Dec 2026: "the whole scene should be recreated like the bridge is.
But it should be anchored with the photo").

Recreating an element means building it the way the invented parts are built, with the
photograph as the anchor: it stands where the photograph has it, at the photographed size,
and takes its colour from the photographed pixels it covers (Exposure Fit's colour gains,
which divide the fitted light out; a photographed colour used as albedo is lit twice). From
the photograph's own viewpoint the render must still match the photograph.

One agent call decides, per scene, `full` (everything in reach), `near` (what a viewer can
walk up to) or `off`, and per element recreate or keep_photo with a reason. This module
holds that call, the inventory it is shown, and the geometry of the first elements:

  treeline   the curtain of photographed canopy -> species tree meshes planted along it,
             each as tall as the curtain is there; the curtain's quads they replace are
             taken out (treeline_bins, plant_treeline, prune_treeline)
  banks      the quays inside the frame -> the same wall, coping and promenade the
             invented quays have (riverbank.build_riverbank(recreate=True))
  stand_ins  cut-outs the review asked for -> an instance of a model the photograph
             already gave (a boat), or nothing where the recreated quay stands (Graph Build)

Elements with no builder yet (the landmark card, projected blocks, the far shell, the
ground's own texture) are recorded as kept, with why.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_VERSION = 1
TOOL_NAME = "record_recreation"
MODES = ("full", "near", "off")
# What this module (and the stages that read its record) can build today.
BUILDABLE = ("treeline", "banks", "stand_ins")

SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["mode", "elements", "summary"],
    "properties": {
        "mode": {"type": "string", "enum": list(MODES),
                 "description": "full: every listed element in reach is rebuilt; near: only what a viewer on foot can come "
                                "close to; off: the photograph's pixels stay as they are"},
        "elements": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["element", "action", "why"],
            "properties": {"element": {"type": "string", "description": "the element's id, exactly as listed"},
                           "action": {"type": "string", "enum": ["recreate", "keep_photo"]},
                           "why": {"type": "string", "description": "one line: what decides it"}}}},
        "summary": {"type": "string", "description": "one or two sentences: how this place should be represented"},
    },
}

SYSTEM = """You decide how a 3D scene rebuilt from one photograph represents what the photograph shows. \
Two representations exist. PHOTO: the photograph's own pixels on a surface (projected on the ground, a curtain \
of tree pixels stood at its distance, a flat cut-out of a boat, a card of a landmark). It matches the photograph \
exactly from where it was taken and falls apart as the viewer moves or turns: flat, lit by the photograph's light, \
smeared at grazing angles. BUILT: geometry with materials under the scene's light, like everything invented outside \
the frame. It holds up from anywhere, and is anchored to the photograph: same position, same size, colour measured \
from the photographed pixels. Its detail is the builder's, not the photograph's.

Where both stand side by side the viewer sees a seam: a built quay ends and a smeared photographed bank begins; \
built trees stand next to a flat strip of tree pixels. Decide which elements should be BUILT so the place reads as \
one. Rules of thumb: something the viewer can walk or look closely at should be built; a repeated natural or \
man-made thing the builder already makes well (trees of a species it has, quay walls, paving, boats it has a \
model of) should be built when its neighbours are; something whose exact outline is the photograph's subject and \
which the builder cannot make as well (a famous landmark far away, a skyline) should stay PHOTO; things beyond \
reach, seen only from the photographed direction, may stay PHOTO.

mode: full when the scene is mostly a built place (a city river, a street, a square) and the list is what stands \
in it; near when only the part within walking reach matters; off when the photograph's subject is a natural view \
that the builder would make worse. Give an action for every listed element, each once."""


def plan_key(photo_sha: str, elements: list[dict], model: str, place: str = "") -> str:
    h = hashlib.sha256(f"recreate:v{SCHEMA_VERSION}:{model}:{photo_sha}:{place}:".encode())
    h.update(json.dumps([{k: e.get(k) for k in ("id", "what", "where")} for e in elements], sort_keys=True).encode())
    return h.hexdigest()


def user_text(elements: list[dict], place: str, built: list[str]) -> str:
    lines = [f"The place: {place or 'not named'}.", ""]
    if built:
        lines += ["Already built outside the frame: " + ", ".join(built) + ".", ""]
    lines.append("Elements the photograph shows, as they stand now (PHOTO):")
    for e in elements:
        can = "" if e["id"] in BUILDABLE else " [the builder has no model for this yet: recreate only if it clearly should be]"
        lines.append(f"- {e['id']}: {e['what']}. {e['where']}{can}")
    return "\n".join(lines)


def clean_reply(data: dict, elements: list[dict]) -> dict:
    ids = {e["id"] for e in elements}
    mode = str((data or {}).get("mode") or "off")
    out = {"mode": mode if mode in MODES else "off", "elements": {}, "summary": str((data or {}).get("summary") or "")}
    for d in (data or {}).get("elements") or []:
        if isinstance(d, dict) and d.get("element") in ids and d.get("action") in ("recreate", "keep_photo"):
            out["elements"].setdefault(str(d["element"]), {"action": str(d["action"]), "why": str(d.get("why") or "")})
    for i in ids:
        out["elements"].setdefault(i, {"action": "keep_photo", "why": "no decision given"})
    if out["mode"] == "off":
        for v in out["elements"].values():
            if v["action"] == "recreate":
                v["action"], v["why"] = "keep_photo", v["why"] + " (mode off)"
    return out


def forced(mode: str, elements: list[dict]) -> dict:
    """The decision a configured mode stands for, with no call: every buildable element is
    recreated (near: those the inventory marks as within reach)."""
    out = {"mode": mode, "elements": {}, "summary": f"configured: recreate = {mode}", "source": "config"}
    for e in elements:
        yes = mode in ("full", "near") and e["id"] in BUILDABLE and (mode == "full" or e.get("near", True))
        out["elements"][e["id"]] = {"action": "recreate" if yes else "keep_photo",
                                    "why": "configured" if yes else ("no builder yet" if e["id"] not in BUILDABLE else "configured")}
    return out


class RecreateDirector:
    def __init__(self, model: str = "anthropic:claude-sonnet-5-5", cache_dir: Optional[Path] = None,
                 max_usd_per_run: float = 0.5, no_api: bool = False, refresh: bool = False, timeout_s: float = 600.0,
                 retries: int = 1, max_tokens: int = 2000, base_url: Optional[str] = None, key_service: str = "anthropic",
                 key_user: str = "3dcodeverse", log: Optional[Callable[[str], None]] = None,
                 warn: Optional[Callable[[str], None]] = None, name: str = "Recreation"):
        from pipeline.scene_plan.client import PlanModel, SpendLedger
        self.model_id = str(model)
        self.cache_dir = Path(cache_dir) if cache_dir else _ROOT / "cache" / "recreate"
        self.ledger = SpendLedger(self.cache_dir, max_usd_per_run)
        self.refresh = bool(refresh)
        self.max_tokens = int(max_tokens)
        self.model = PlanModel(self.model_id, timeout_s=timeout_s, retries=retries, base_url=base_url,
                               key_service=key_service, key_user=key_user, no_api=no_api)
        self.log = log or (lambda s: None)
        self.warn = warn or self.log
        self.name = name

    def decide(self, photo, photo_sha: str, elements: list[dict], place: str = "", built: Optional[list[str]] = None,
               out_dir: Optional[Path] = None) -> Optional[dict]:
        """{mode, elements: {id: {action, why}}, summary, model, usage, source}, or None with no agent."""
        from pipeline.scene_plan.client import NoApiError, SpendCapError
        key = plan_key(photo_sha, elements, self.model_id, place)
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.is_file() and not self.refresh:
            try:
                record = json.loads(cache_file.read_text())
                record["source"] = "cache"
                self.log(f"{self.name}: cached decision {cache_file.name[:16]} (no call)")
                return record
            except ValueError:
                pass
        user = user_text(elements, place, built or [])
        if out_dir is not None:
            (Path(out_dir) / "recreate_prompt.txt").write_text(SYSTEM + "\n\n---\n\n" + user)
        try:
            self.ledger.check(0.1, self.name)
            self.log(f"{self.name}: {len(elements)} photographed elements to {self.model_id}")
            reply = self.model.read_photo(photo.convert("RGB"), SYSTEM, user, TOOL_NAME, SCHEMA, self.max_tokens,
                                          purpose="Record how the scene is represented.")
        except (NoApiError, SpendCapError) as exc:
            self.warn(f"{self.name}: {exc} -- no decision; the photograph's pixels stay")
            return None
        except Exception as exc:  # noqa: BLE001
            self.warn(f"{self.name}: call failed ({type(exc).__name__}: {exc}) -- no decision")
            return None
        record = clean_reply(reply.data if isinstance(reply.data, dict) else {}, elements)
        record.update({"schema_version": SCHEMA_VERSION, "model": f"{reply.provider}:{reply.model}", "source": "api",
                       "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                       "usage": {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
                                 "usd": round(reply.usd, 4), "seconds": round(reply.seconds, 1)}})
        self.ledger.record(self.name, reply, cache_file.name, "cache miss")
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(record, indent=2))
        self.log(f"{self.name}: answered in {reply.seconds:.0f} s, ~${reply.usd:.2f}; mode {record['mode']}; {record['summary']}")
        return record


def wants(record: Optional[dict], element: str) -> bool:
    """True when the decision recreates `element`."""
    if not isinstance(record, dict) or record.get("mode") not in ("full", "near"):
        return False
    return ((record.get("elements") or {}).get(element) or {}).get("action") == "recreate"


# ── the inventory the agent is shown ─────────────────────────────────────────────

def inventory(scene_objects: list, bins: list[dict], banks_in_frame: dict, ledger_builds: list[dict],
              reach_m: float = 250.0) -> list[dict]:
    """The photographed elements of a scene as [{id, what, where, near}], from what is placed.
    scene_objects: objects with .mesh/.name (or dicts); bins: treeline_bins() inside the frame;
    banks_in_frame: {side: (stations, nearest m, farthest m)}; ledger_builds: the review's
    unbuilt things (Graph Build stands them as cut-outs)."""
    def g(o, k):
        return o.get(k) if isinstance(o, dict) else getattr(o, k, None)
    out = []
    if bins:
        d = [b["depth"] for b in bins]
        h = [b["height"] for b in bins]
        out.append({"id": "treeline", "near": min(d) <= reach_m,
                    "what": "the line of trees, a curtain of the photograph's canopy pixels stood upright at its distance",
                    "where": f"{len(bins)} strips across the frame, {min(d):.0f}-{max(d):.0f} m away, {np.median(h):.0f} m tall"})
    if banks_in_frame:
        n = sum(v[0] for v in banks_in_frame.values())
        lo = min(v[1] for v in banks_in_frame.values())
        hi = max(v[2] for v in banks_in_frame.values())
        out.append({"id": "banks", "near": lo <= reach_m,
                    "what": "the banks' quay walls and promenades, the photograph projected on the terrain",
                    "where": f"{', '.join(sorted(banks_in_frame))} bank, {lo:.0f}-{hi:.0f} m away ({n * 2} m of bank in frame)"})
    cards = [b for b in ledger_builds if b.get("photo_box")]
    if cards:
        names = ", ".join(f"{b.get('name')} ({b.get('class')})" for b in cards[:8])
        out.append({"id": "stand_ins", "near": True,
                    "what": "things the review found in the photograph and not built, stood in as flat cut-outs of their pixels",
                    "where": names})
    keys = [str(g(o, "mesh") or "") for o in scene_objects]
    lm = [k for k in keys if k.startswith("landmark_card")]
    if lm:
        out.append({"id": "landmark", "near": False, "what": "the landmark, a card of its own pixels at its distance",
                    "where": f"{len(lm)} card(s), beyond walking reach"})
    st = [k for k in keys if k.startswith("structure_")]
    if st:
        out.append({"id": "structures", "near": False, "what": "photographed buildings, their pixels on simple blocks",
                    "where": f"{len(st)} block(s)"})
    names = {str(g(o, "name") or "") for o in scene_objects}
    if "backdrop" in names or any(k == "far_field_backdrop" for k in keys):
        out.append({"id": "far_backdrop", "near": False, "what": "everything beyond the terrain, the photograph on a far shell",
                    "where": "from about 200 m out to the horizon"})
    out.append({"id": "ground", "near": True, "what": "the ground itself, the photograph projected on the terrain mesh",
                "where": "inside the frame; outside it the terrain carries the outpainted surround"})
    return out


# ── the treeline as trees ─────────────────────────────────────────────────────────

def treeline_bins(tm) -> list[dict]:
    """The treeline curtain's quads (four vertices each: bottom-left, bottom-right, top-right,
    top-left, as TreelineBackdropStage writes them) as [{i, x, z, lon_deg, depth, bottom, top,
    height, width}] in the terrain frame."""
    V = np.asarray(tm.vertices, dtype=np.float64)
    if len(V) < 4 or len(V) % 4:
        return []
    Q = V.reshape(-1, 4, 3)
    out = []
    for i, q in enumerate(Q):
        c = q.mean(axis=0)
        bottom, top = float(max(q[0, 1], q[1, 1])), float(min(q[2, 1], q[3, 1]))
        out.append({"i": i, "x": float(c[0]), "z": float(c[2]), "lon_deg": math.degrees(math.atan2(c[0], c[2])),
                    "depth": float(math.hypot(c[0], c[2])), "bottom": bottom, "top": top, "height": top - bottom,
                    "width": float(np.linalg.norm(q[1, [0, 2]] - q[0, [0, 2]]))})
    return out


def plant_treeline(bins: list[dict], ground_y: Callable[[float, float], Optional[float]], water_y: Optional[float],
                   tree_keys: list[str], rng: np.random.Generator, spacing: float = 0.5, rows: int = 2,
                   height_m: tuple = (4.0, 32.0), blocked: Optional[Callable[[float, float], bool]] = None) -> tuple[list, list[int]]:
    """Trees along a run of curtain strips: [(key, x, y, z, heading_deg, height)] and the
    indices of the strips they replace. Each tree is as tall as the curtain stands above the
    ground there (the photographed silhouette), one every `spacing` x its height along the
    line, in `rows` staggered rows behind the curtain's line. A strip over water or on blocked
    ground keeps its pixels."""
    if not bins or not tree_keys:
        return [], []
    order = sorted(bins, key=lambda b: b["lon_deg"])
    trees, replaced = [], []
    due = [0.0] * rows
    run = 0.0
    prev = None
    for b in order:
        gy = ground_y(b["x"], b["z"])
        base = gy if gy is not None and np.isfinite(gy) else b["bottom"]
        wet = water_y is not None and base < water_y + 0.3
        if wet or (blocked is not None and blocked(b["x"], b["z"])):
            prev = None
            continue
        h = float(np.clip(b["top"] - base, *height_m))
        if b["top"] - base < height_m[0] * 0.6:
            prev = None
            continue
        if prev is not None and abs(prev["i"] - b["i"]) == 1:
            run += math.hypot(b["x"] - prev["x"], b["z"] - prev["z"])
        else:
            run, due = 0.0, [0.0, 0.5 * spacing * h][:rows] + [0.0] * max(0, rows - 2)
        prev = b
        replaced.append(b["i"])
        ux, uz = b["x"] / max(b["depth"], 1e-6), b["z"] / max(b["depth"], 1e-6)
        for r in range(rows):
            if run + 1e-6 < due[r]:
                continue
            back = r * 0.45 * h + float(rng.uniform(-0.6, 0.6))
            side = float(rng.uniform(-0.25, 0.25)) * b["width"]
            x, z = b["x"] + ux * back - uz * side, b["z"] + uz * back + ux * side
            gy2 = ground_y(x, z)
            y = gy2 if gy2 is not None and np.isfinite(gy2) and (water_y is None or gy2 >= water_y + 0.3) else base
            hh = h * (float(rng.uniform(0.94, 1.04)) if r == 0 else float(rng.uniform(0.85, 1.1))) + (base - y)
            trees.append((tree_keys[int(rng.integers(len(tree_keys)))], float(x), float(y), float(z), float(rng.uniform(0, 360)),
                          float(np.clip(hh, *height_m))))
            due[r] = run + spacing * h * float(rng.uniform(0.85, 1.15))
    return trees, replaced


def prune_treeline(tm, replaced: list[int]):
    """The curtain without the strips that became trees (a trimesh with the same texture), or
    None when nothing is left."""
    import trimesh
    n = len(tm.vertices) // 4
    keep = np.ones(n, dtype=bool)
    keep[[i for i in replaced if 0 <= i < n]] = False
    if not keep.any():
        return None
    F = np.asarray(tm.faces)
    fk = keep[F[:, 0] // 4]
    vmask = np.repeat(keep, 4)
    remap = np.cumsum(vmask) - 1
    out = trimesh.Trimesh(vertices=np.asarray(tm.vertices)[vmask], faces=remap[F[fk]],
                          vertex_normals=np.asarray(tm.vertex_normals)[vmask], process=False,
                          visual=trimesh.visual.TextureVisuals(uv=np.asarray(tm.visual.uv)[vmask], material=tm.visual.material))
    return out


# ── the bank under a line of trees the terrain has as water ─────────────────────────

def far_bank(bins: list[dict], ground_y: Callable[[float, float], Optional[float]], water_y: float, bank_y: float,
             cfg, depth_m: float = 13.0, min_strips: int = 4) -> Optional[dict]:
    """Where the photographed line of trees stands over what the terrain has as open water (the
    river was cut on past the bend, to the grid's edge), the bank the trees stand on is missing.
    Build it along the curtain's foot: the quay wall's face toward the camera, its coping and a
    promenade `depth_m` deep, at the tracked banks' own height. Returns {meshes: {recreated_far_*:
    trimesh}, ground_y: the ground including the new bank, note} or None when no run of
    `min_strips` strips is over water."""
    from pipeline.urban import riverbank as rb
    order = sorted(bins, key=lambda b: b["lon_deg"])
    wet = []
    for b in order:
        gy = ground_y(b["x"], b["z"])
        wet.append(gy is None or not np.isfinite(gy) or gy < water_y + 0.3)
    runs, i = [], 0
    while i < len(order):
        if wet[i]:
            j = i
            while j + 1 < len(order) and wet[j + 1] and abs(order[j + 1]["i"] - order[j]["i"]) == 1:
                j += 1
            if j - i + 1 >= min_strips:
                runs.append((i, j))
            i = j + 1
        else:
            i += 1
    if not runs:
        return None
    mbs = {k: rb.MeshBuilder() for k in ("recreated_far_quaywall", "recreated_far_coping", "recreated_far_cobbles")}
    lines, total = [], 0.0
    for a, b in runs:
        P = np.array([[o["x"], o["z"]] for o in order[a:b + 1]], dtype=np.float64)
        if len(P) >= 5:                                   # the curtain's depth jitters strip to strip
            k = np.array([1, 2, 3, 2, 1], dtype=np.float64) / 9.0
            Pp = np.pad(P, ((2, 2), (0, 0)), mode="edge")
            P = np.stack([np.convolve(Pp[:, c], k, mode="valid") for c in (0, 1)], axis=1)
        r = np.linalg.norm(P, axis=1, keepdims=True)
        N = P / np.maximum(r, 1e-6)                       # inland: away from the camera
        P = P - N * 2.0                                   # the wall's edge stands in front of the trunks
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        base = np.full(len(P), float(bank_y))
        co, ct = cfg.coping_overhang_m, cfg.coping_t_m
        rb.sweep(mbs["recreated_far_quaywall"], P, N, base, s, [(0.0, 0.0), (0.0, 0.0)], 3.2, 3.2,
                 y_of=np.stack([np.full(len(P), water_y - 0.8), base - ct + 0.02], 1), facing=("river",))
        rb.sweep(mbs["recreated_far_coping"], P, N, base, s, [(-co, -ct), (-co, 0.12), (cfg.coping_w_m, 0.12)], 1.5, 1.5,
                 facing=("river", "up"))
        rb.sweep(mbs["recreated_far_cobbles"], P, N, base, s, [(cfg.coping_w_m, 0.1), (depth_m, 0.1), (depth_m, -(bank_y - water_y) - 0.8)],
                 1.5, 1.5, facing=("up", "inland"))
        lines.append((P, N))
        total += float(s[-1])

    def ground(x: float, z: float) -> Optional[float]:
        gy = ground_y(x, z)
        if gy is not None and np.isfinite(gy) and gy >= water_y + 0.3:
            return gy
        for P, N in lines:
            k = int(np.argmin(np.hypot(P[:, 0] - x, P[:, 1] - z)))
            d = float((np.array([x, z]) - P[k]) @ N[k])
            if -0.5 <= d <= depth_m and math.hypot(x - P[k, 0], z - P[k, 1]) <= depth_m + 4.0:
                return float(bank_y) + 0.1
        return gy

    meshes = {k: mb.trimesh() for k, mb in mbs.items()}
    return {"meshes": {k: v for k, v in meshes.items() if v is not None}, "ground_y": ground, "length_m": round(total, 1),
            "note": f"{total:.0f} m of bank built under the photographed trees where the terrain has open water "
                    f"({len(runs)} stretch(es), top at y {bank_y:.1f})"}


# ── the treeline as a canopy: its silhouette, its colour, its species ────────────────
#
# plant_treeline above stands one tree of the curtain's height every so many metres: on Paris
# that read as rows of identical bright lollipops on bare stalks at even spacing, where the
# photograph shows a dense, irregular, darker canopy. What the curtain itself carries is used
# instead: per strip the canopy's top (the silhouette, column by column), how far down the
# leaves reach and what is under them, its delit leaf colour (the curtain is textured from
# PANORAMA_TERRAIN_DELIT, the light divided out), and whether it is canopy at all (the far
# bridge and the quay under the trees are strips of the same curtain).

def _leafy(rgb: np.ndarray) -> np.ndarray:
    """Leaf pixels of a delit canopy texture: green over red and blue, not bright sky. (n, 3) -> (n,)."""
    r, g, b = (rgb[..., k].astype(np.float32) for k in range(3))
    return (g >= 0.92 * r) & (g >= 1.04 * b) & (g < 235.0) & ((g - b) > 4.0)


def strip_profiles(tm, bins: list[dict], cols: int = 6, sample: int = 96) -> None:
    """Adds to each bin (treeline_bins of the curtain `tm`, read from its texture):
      tops        canopy-top y for `cols` columns across the strip (nan: no canopy there)
      foot_y      the y of the strip's foot (left to right, per column)
      crown_base  median y of the lowest leaves of the canopy that starts at the top
      leaf        share of the strip's opaque pixels that are leaves
      under       share of the rows between the crown base and the foot that are opaque
                  (shade, shrubs, a wall: no trunk stands against the sky there)
      px          up to `sample` leaf pixels (sRGB 0-255, delit) for the colour
    A curtain without a texture leaves every strip as plain canopy over the whole quad."""
    img = getattr(getattr(getattr(tm, "visual", None), "material", None), "baseColorTexture", None)
    uv = getattr(getattr(tm, "visual", None), "uv", None)
    V = np.asarray(tm.vertices, dtype=np.float64)
    a = None
    if img is not None and uv is not None and len(uv) == len(V):
        a = np.asarray(img.convert("RGBA"))
        uv = np.asarray(uv, dtype=np.float64)
    rng = np.random.default_rng(7)
    for b in bins:
        q = V[4 * b["i"]:4 * b["i"] + 4]
        fr = (np.arange(cols) + 0.5) / cols
        y_bot = q[0, 1] + (q[1, 1] - q[0, 1]) * fr
        y_top = q[3, 1] + (q[2, 1] - q[3, 1]) * fr
        b["foot_y"] = y_bot.tolist()
        if a is None:
            b.update({"tops": y_top.tolist(), "crown_base": float(np.mean(y_bot)), "leaf": 1.0, "under": 1.0, "px": None})
            continue
        H, W = a.shape[:2]
        t = uv[4 * b["i"]:4 * b["i"] + 4]
        tops, bases, leaf_n, opaque_n, under = [], [], 0, 0, []
        px = []
        u0, u1 = t[0, 0], t[1, 0]
        for k, f in enumerate(fr):
            u = u0 + (u1 - u0) * f
            vb = t[0, 1] + (t[1, 1] - t[0, 1]) * f
            vt = t[3, 1] + (t[2, 1] - t[3, 1]) * f
            r_top, r_bot = (1.0 - vt) * H, (1.0 - vb) * H
            c = int(np.clip(u * W, 0, W - 1))
            r0, r1 = int(np.clip(math.floor(min(r_top, r_bot)), 0, H - 1)), int(np.clip(math.ceil(max(r_top, r_bot)), 0, H))
            if r1 - r0 < 3:
                tops.append(np.nan)
                continue
            col = a[r0:r1, max(0, c - 1):c + 2].reshape(r1 - r0, -1, 4)
            op = (col[..., 3] > 127).mean(axis=1) > 0.5
            lf = op & (_leafy(col[..., :3]).mean(axis=1) > 0.5)
            leaf_n += int(lf.sum())
            opaque_n += int(op.sum())
            def y_of(row):
                return float(y_top[k] + (row + r0 + 0.5 - r_top) / max(r_bot - r_top, 1e-6) * (y_bot[k] - y_top[k]))
            idx = np.flatnonzero(lf)
            if idx.size == 0:
                tops.append(np.nan)
                continue
            top = int(idx[0])
            # The canopy that starts at the top runs down until a gap of more than a few rows.
            end = top
            for j in idx[1:]:
                if j - end > max(3, (r1 - r0) // 20):
                    break
                end = int(j)
            tops.append(y_of(top))
            bases.append(y_of(end))
            below = op[end + 1:]
            under.append(float(below.mean()) if below.size else 1.0)
            cc = col[top:end + 1, :, :3].reshape(-1, 3)
            cc = cc[_leafy(cc)]
            if len(cc):
                px.append(cc[rng.choice(len(cc), size=min(len(cc), 24), replace=False)])
        b["tops"] = [float(v) for v in tops]
        b["crown_base"] = float(np.median(bases)) if bases else float(np.mean(y_bot))
        b["leaf"] = leaf_n / max(opaque_n, 1)
        b["under"] = float(np.median(under)) if under else 0.0
        b["px"] = np.concatenate(px)[:sample] if px else None


def crowns_along(s: np.ndarray, h: np.ndarray, rng: np.random.Generator, min_h: float = 3.0,
                 sep: float = 0.55, touch: float = 0.72, smooth_m: float = 1.5) -> list[dict]:
    """The crowns a silhouette shows: s (m along the line, increasing) and h (canopy top above
    the ground there, nan where there is none) -> [{s, h, w, touch}], one per crown. A crown is a
    local top of the silhouette (smoothed over `smooth_m`), no nearer to a taller one than
    `sep` x its height; it reaches to the lowest point between it and each neighbour, and
    `touch` is True where that dip stays above `touch` x the lower crown (the canopy is
    continuous there, so the crowns are widened to meet). Where the silhouette drops under
    min_h there is a gap and no crown spans it."""
    s = np.asarray(s, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    ok = np.isfinite(h)
    if ok.sum() < 2 or s[-1] - s[0] < 1.0:
        return []
    step = 0.5
    g = np.arange(s[0], s[-1] + 1e-6, step)
    hg = np.interp(g, s[ok], h[ok])
    # No canopy across a stretch with no reading at all (a dropped strip, open sky).
    nearest = np.min(np.abs(g[:, None] - s[ok][None, :]), axis=1) if ok.sum() < 4000 else np.zeros_like(g)
    hg[nearest > 3.0] = 0.0
    r = max(1, int(round(2.5 * smooth_m / step)))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) * step / smooth_m) ** 2)
    hs = np.convolve(np.pad(hg, r, mode="edge"), k / k.sum(), mode="valid")
    peaks = []
    for i in np.argsort(-hs):
        if hs[i] < min_h:
            break
        if all(abs(g[i] - g[j]) >= sep * max(hs[i], hs[j], min_h * 2) for j in peaks):
            peaks.append(int(i))
    peaks.sort()
    out = []
    for n, i in enumerate(peaks):
        lo = g[0] if n == 0 else None
        hi = g[-1] if n == len(peaks) - 1 else None
        t_lo = t_hi = False
        if n > 0:
            j = peaks[n - 1]
            m = j + int(np.argmin(hs[j:i + 1]))
            lo, t_lo = g[m], hs[m] >= touch * min(hs[i], hs[j])
        if n < len(peaks) - 1:
            j = peaks[n + 1]
            m = i + int(np.argmin(hs[i:j + 1]))
            hi, t_hi = g[m], hs[m] >= touch * min(hs[i], hs[j])
        # an end crown reaches no further than the canopy does
        if n == 0:
            below = np.flatnonzero(hs[:i] < 0.5 * hs[i])
            lo = g[below[-1]] if below.size else lo
        if n == len(peaks) - 1:
            below = np.flatnonzero(hs[i:] < 0.5 * hs[i])
            hi = g[i + below[0]] if below.size else hi
        w = float(hi - lo)
        tch = bool(t_lo or t_hi)
        w = w * (1.15 if tch else 0.95)
        w = float(np.clip(w, 0.55 * hs[i], 1.3 * hs[i]))
        out.append({"s": float(g[i] + rng.uniform(-0.1, 0.1) * w), "h": float(hs[i]), "w": w, "touch": tch})
    return out


DENSITY_WEIGHT = {"dense": 1.0, "patchy": 0.5, "sparse": 0.15}
UNDERSTOREY_FORMS = ("shrub", "tuft", "weeping")


def species_mix(species_meshes: dict, plan_species: list, mesh_ok: Callable[[str], bool], max_variants: int = 4) -> dict:
    """{species mesh key: {"weight", "keys": [the key and its variants that exist], "form",
    "where", "understorey": bool}} for the trees the scene plan names, weighted by how the plan
    says they grow (dense / patchy / sparse) and by how many the photograph showed of them."""
    by_name = {str(p.get("name") or "").lower(): p for p in (plan_species or []) if isinstance(p, dict)}
    out = {}
    for k, v in (species_meshes or {}).items():
        if not str(k).startswith("category_mesh_tree_") or "variant_of" in v or not mesh_ok(k):
            continue
        p = by_name.get(str(v.get("species") or "").lower(), {})
        form = str(v.get("form") or p.get("form") or "").lower()
        if any(w in form for w in ("conifer", "palm", "column")) and len(species_meshes) > 1:
            continue
        w = DENSITY_WEIGHT.get(str(p.get("density") or "").lower(), 0.5)
        w *= 1.0 + 0.3 * math.log1p(float(v.get("members") or 0))
        keys = [k] + [f"{k}_v{i}" for i in range(1, max_variants) if mesh_ok(f"{k}_v{i}")]
        out[k] = {"weight": float(w), "keys": keys, "form": form, "where": str(p.get("where") or "").lower(),
                  "understorey": any(f in form for f in UNDERSTOREY_FORMS)}
    return out


def _side_factor(where: str, side: str) -> float:
    """A species the plan puts on one bank is rare on the other."""
    l, r = "left" in where, "right" in where
    if l == r or not side:
        return 1.0
    return 1.0 if (side == "left") == l else 0.12


def _draw(mix: dict, side: str, rng: np.random.Generator, prev: Optional[str], stay: float, understorey: bool = False) -> Optional[str]:
    names = [k for k, v in mix.items() if v["understorey"] == understorey] or list(mix)
    if not names:
        return None
    if prev in names and rng.random() < stay:
        return prev
    w = np.array([mix[k]["weight"] * _side_factor(mix[k]["where"], side) for k in names])
    return names[int(rng.choice(len(names), p=w / w.sum()))]


def plant_canopy(bins: list[dict], ground_y: Callable[[float, float], Optional[float]], water_y: Optional[float],
                 mix: dict, rng: np.random.Generator, side_of: Callable[[dict], str] = lambda b: "",
                 blocked: Optional[Callable[[float, float], bool]] = None, height_m: tuple = (4.0, 32.0),
                 min_leaf: float = 0.35, back_rows: int = 1, back_gap: float = 0.45, under_p: float = 0.6) -> dict:
    """The curtain's canopy as trees (strip_profiles must have run on `bins`). Returns
    {trees: [(key, x, y, z, heading, height, width, role)], planted: [strip i], pushed: [strip i],
    runs: n}. role: "crown" (a crown of the silhouette), "back" (the row behind, jittered, with
    gaps) or "under" (a low shrub where the photograph shows no trunk under the leaves).

    A strip is planted when it is canopy (`min_leaf` of its opaque pixels are leaves) standing
    on dry, free ground; every other strip is listed in `pushed` (not trees: the far bridge, the
    quay band; or nowhere to stand): it leaves the line of trees and goes to the far backdrop."""
    order = sorted(bins, key=lambda b: b["lon_deg"])
    good = []
    for b in order:
        gy = ground_y(b["x"], b["z"])
        base = gy if gy is not None and np.isfinite(gy) else None
        ok = base is not None and (water_y is None or base >= water_y + 0.3) and b.get("leaf", 1.0) >= min_leaf
        ok = ok and not (blocked is not None and blocked(b["x"], b["z"]))
        tops = np.asarray(b.get("tops") or [b["top"]], dtype=np.float64)
        ok = ok and np.isfinite(tops).any() and float(np.nanmax(tops)) - base >= height_m[0] * 0.6
        good.append((b, base if ok else None))
    runs, cur = [], []
    for (b, base) in good:
        if base is None:
            if cur:
                runs.append(cur)
            cur = []
            continue
        if cur and abs(cur[-1][0]["i"] - b["i"]) != 1:
            runs.append(cur)
            cur = []
        cur.append((b, base))
    if cur:
        runs.append(cur)
    planted = [b["i"] for run in runs for b, _ in run]
    pushed = [b["i"] for b, base in good if base is None]
    trees = []
    for run in runs:
        # The silhouette along the run: per column its point on the line and canopy height.
        P, S, Hh, G, U, CB = [], [], [], [], [], []
        s0 = 0.0
        last = None
        for b, base in run:
            tops = np.asarray(b.get("tops") or [b["top"]], dtype=np.float64)
            n = len(tops)
            ux, uz = b["x"] / max(b["depth"], 1e-6), b["z"] / max(b["depth"], 1e-6)
            tx, tz = uz, -ux                                    # along the line, left to right
            for k in range(n):
                f = (k + 0.5) / n - 0.5
                x, z = b["x"] + tx * f * b["width"], b["z"] + tz * f * b["width"]
                if last is not None:
                    s0 += math.hypot(x - last[0], z - last[1])
                last = (x, z)
                P.append((x, z))
                S.append(s0)
                Hh.append(tops[k] - base if np.isfinite(tops[k]) else np.nan)
                G.append(base)
            U.append(b.get("under", 0.0))
            CB.append(b.get("crown_base", base) - base)
        P, S, Hh, G = np.asarray(P), np.asarray(S), np.asarray(Hh), np.asarray(G)
        Hh = np.where(np.isfinite(Hh), np.clip(Hh, 0.0, height_m[1]), np.nan)
        crowns = crowns_along(S, Hh, rng, min_h=height_m[0])
        if not crowns and np.nanmax(Hh) >= height_m[0] * 0.6:          # a run too short to read: one tree
            m = int(np.nanargmax(Hh))
            crowns = [{"s": float(S[m]), "h": float(max(Hh[m], height_m[0])), "w": float(max(S[-1] - S[0], 0.5 * Hh[m])), "touch": False}]
        side = side_of(run[len(run) // 2][0])
        hidden = float(np.median(U)) > 0.6
        cbase = float(np.median(CB))
        prev = None
        for c in crowns:
            x = float(np.interp(c["s"], S, P[:, 0]))
            z = float(np.interp(c["s"], S, P[:, 1]))
            d = math.hypot(x, z)
            ux, uz = x / max(d, 1e-6), z / max(d, 1e-6)
            base = float(np.interp(c["s"], S, G))
            sp = _draw(mix, side, rng, prev, 0.65)
            if sp is None:
                break
            prev = sp
            keys = mix[sp]["keys"]
            h = float(np.clip(c["h"], *height_m))
            trees.append((keys[int(rng.integers(len(keys)))], x, base, z, float(rng.uniform(0, 360)), h, c["w"], "crown"))
            # The row behind: lower, set back, irregular, with gaps.
            for r in range(back_rows):
                if rng.random() < back_gap:
                    continue
                back = (0.35 + 0.25 * rng.random()) * h * (r + 1)
                side_off = float(rng.uniform(-0.5, 0.5)) * c["w"]
                bx, bz = x + ux * back - uz * side_off, z + uz * back + ux * side_off
                gy = ground_y(bx, bz)
                if gy is None or not np.isfinite(gy) or (water_y is not None and gy < water_y + 0.3) or \
                        (blocked is not None and blocked(bx, bz)):
                    continue
                hb = float(np.clip(h * rng.uniform(0.78, 1.0) + (base - gy), *height_m))
                keys_b = mix[_draw(mix, side, rng, sp, 0.5)]["keys"]
                trees.append((keys_b[int(rng.integers(len(keys_b)))], bx, float(gy), bz, float(rng.uniform(0, 360)), hb,
                              c["w"] * float(rng.uniform(0.85, 1.15)), "back"))
            # Under the leaves: where the photograph shows no trunk (the crowns come down onto
            # shade, shrubs or a wall), low shrubs fill the stalks' height in front of the crown.
            if hidden:
                for _ in range(int(rng.random() < under_p)):
                    us = _draw(mix, side, rng, None, 0.0, understorey=True)
                    if us is None or not mix[us]["understorey"] or _side_factor(mix[us]["where"], side) < 1.0:
                        us = sp                     # no shrub of the plan's grows on this side: the crown's own species, low
                    keys_u = mix[us]["keys"]
                    hu = float(np.clip(max(cbase, 0.3 * h) * rng.uniform(0.8, 1.15), 2.0, 0.5 * h))
                    off = float(rng.uniform(-0.45, 0.45)) * c["w"]
                    fwd = float(rng.uniform(0.5, 2.0))
                    sx, sz = x - ux * fwd - uz * off, z - uz * fwd + ux * off
                    gy = ground_y(sx, sz)
                    if gy is None or not np.isfinite(gy) or (water_y is not None and gy < water_y + 0.3):
                        continue
                    trees.append((keys_u[int(rng.integers(len(keys_u)))], sx, float(gy), sz, float(rng.uniform(0, 360)), hu,
                                  float(np.clip(c["w"] * rng.uniform(0.6, 0.95), hu, 2.5 * hu)), "under"))
    return {"trees": trees, "planted": planted, "pushed": pushed, "runs": len(runs)}


def canopy_pixels(bins: list[dict], idx: list[int]) -> Optional[np.ndarray]:
    """The delit leaf pixels of the strips `idx` (strip_profiles' samples), or None."""
    by = {b["i"]: b for b in bins}
    px = [by[i]["px"] for i in idx if i in by and by[i].get("px") is not None and len(by[i]["px"])]
    return np.concatenate(px).astype(np.float32) if px else None


def reshape_treeline(tm, drop: list[int], push: list[int], radius: float, centre=(0.0, 0.0, 0.0)):
    """The curtain without the strips `drop` (they became trees) and with the strips `push`
    moved out along their rays from `centre` (the photograph's viewpoint) to `radius` m:
    from the photograph they cover the same pixels, from anywhere else they are far
    backdrop, not a square of photograph floating among the new trees. A strip already
    farther than `radius` stays. None when nothing is left."""
    import trimesh
    n = len(tm.vertices) // 4
    keep = np.ones(n, dtype=bool)
    keep[[i for i in drop if 0 <= i < n]] = False
    if not keep.any():
        return None
    V = np.asarray(tm.vertices, dtype=np.float64).copy()
    c = np.asarray(centre, dtype=np.float64)
    for i in push:
        if not (0 <= i < n) or not keep[i]:
            continue
        q = V[4 * i:4 * i + 4]
        d = float(np.hypot(q[:, 0] - c[0], q[:, 2] - c[2]).mean())
        if d < radius:
            V[4 * i:4 * i + 4] = c + (q - c) * (radius / max(d, 1e-6))
    F = np.asarray(tm.faces)
    fk = keep[F[:, 0] // 4]
    vmask = np.repeat(keep, 4)
    remap = np.cumsum(vmask) - 1
    vis = tm.visual
    kw = {}
    if hasattr(vis, "uv") and vis.uv is not None:
        kw["visual"] = trimesh.visual.TextureVisuals(uv=np.asarray(vis.uv)[vmask], material=vis.material)
    return trimesh.Trimesh(vertices=V[vmask], faces=remap[F[fk]], vertex_normals=np.asarray(tm.vertex_normals)[vmask],
                           process=False, **kw)


def tree_lods(key: str, card: Optional[str], height: Optional[float], template: Optional[list] = None) -> Optional[list]:
    """A LOD list for a tree mesh `key` (its far card `card`, scaled to the mesh's height), in
    the form Scene Generation writes; the template's switch heights when one is given."""
    if not card or not height:
        return None
    sh = [0.02, 0.025]
    if template and len(template) >= 2:
        sh = [float(template[0].get("screenHeight", 0.02)), float(template[1].get("screenHeight", 0.025))]
    one = {"x": 1.0, "y": 1.0, "z": 1.0}
    zero = {"x": 0.0, "y": 0.0, "z": 0.0}
    return [{"mesh": key, "texture": "", "scale": one, "position": zero, "screenHeight": sh[0]},
            {"mesh": card, "texture": "", "scale": {"x": float(height), "y": float(height), "z": float(height)},
             "position": zero, "screenHeight": sh[1]}]


# ── moored boats: the photograph's own, one per photographed boat ─────────────────────
#
# Graph Build stood every boat the review listed as unbuilt as an instance of the scene's most
# common boat model, the review's box cut into `count` equal pieces: on Paris a generated cruiser
# a dozen times over, several on top of boats already placed, the right bank's barges among
# them. Instead: each photographed boat inside the review's box is a slot of its own, sized by
# its own box; only when the review counts more than were photographed are copies added, in
# the stretches of the box no boat covers; barges and houseboats are built as barges.

BARGE_WORDS = ("barge", "houseboat", "house boat", "peniche", "péniche", "narrowboat", "narrow boat", "lighter", "pontoon")


def _centre_in(b, box) -> bool:
    cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
    return box[0] <= cx <= box[2] and box[1] <= cy <= box[3]


def _iou_xyxy(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def boat_slots(item_box, count: int, detections: list, placed: list, aspect: float = 1.5,
               max_slots: int = 6, max_wh: float = 14.0, min_h: float = 0.004) -> list[dict]:
    """Where the boats of a review item stand in the photograph: [{box: [x0, y0, x1, y1], source:
    "photographed" | "copy", det}] (fractions of the photograph).

    item_box: the review's box; count: how many it says are there; detections: the
    photographed boats' boxes [(x0, y0, x1, y1), ...] (any number; those whose centre is not
    in item_box are ignored); placed: boxes of boats already standing in the scene. A detection
    that is a line (wider than `max_wh` x its height in pixels, `aspect` = photo width / height)
    or a sliver is not a boat. A detection a placed boat covers is not built again. Copies fill
    the stretches of the box no boat covers, as wide as the box shared among `count`."""
    x0, y0, x1, y1 = [float(v) for v in item_box]
    placed_in = [p for p in placed if _centre_in(p, item_box)]
    dets = []
    for n, d in enumerate(detections):
        d = [float(v) for v in d]
        w, h = d[2] - d[0], d[3] - d[1]
        if h < min_h or w <= 0 or (w * aspect) / max(h, 1e-9) > max_wh or not _centre_in(d, item_box):
            continue
        if any(_iou_xyxy(d, p) > 0.3 or _centre_in(d, p) or _centre_in(p, d) for p in placed):
            continue
        if any(_iou_xyxy(d, e["box"]) > 0.5 for e in dets):
            continue
        dets.append({"box": d, "source": "photographed", "det": n})
    dets.sort(key=lambda e: e["box"][0])
    want = max(int(count) - len(placed_in), len(dets))
    out = list(dets)
    n_copy = min(want - len(dets), max_slots - len(dets))
    if n_copy > 0:
        wslot = (x1 - x0) / max(int(count), 1)
        taken = sorted([(b[0], b[2]) for b in placed_in] + [(e["box"][0], e["box"][2]) for e in dets])
        free, at = [], x0
        for a, b in taken:
            if a > at:
                free.append((at, min(a, x1)))
            at = max(at, b)
        if at < x1:
            free.append((at, x1))
        hs = [e["box"][3] - e["box"][1] for e in dets] + [p[3] - p[1] for p in placed_in]
        hh = float(np.median(hs)) if hs else (y1 - y0)
        cands = []
        for a, b in free:
            k = int((b - a) // (0.8 * wslot))
            for j in range(k):
                c = a + (b - a) * (j + 0.5) / k
                cands.append(c)
        # the widest free stretches first, spread across the box
        cands.sort(key=lambda c: min([abs(c - 0.5 * (t[0] + t[1])) for t in taken] or [1.0]), reverse=True)
        for c in sorted(cands[:n_copy]):
            ww = min(wslot, (b := next(f for f in free if f[0] <= c <= f[1]))[1] - b[0])
            out.append({"box": [c - 0.5 * ww, y1 - hh, c + 0.5 * ww, y1], "source": "copy", "det": None})
    return out


def is_barge(entry: dict, length_m: Optional[float] = None, height_m: Optional[float] = None, ratio: float = 5.5) -> bool:
    """A barge or houseboat: named so by the review, or long and low as photographed."""
    text = " ".join(str(entry.get(k) or "") for k in ("name", "class", "note")).lower()
    if any(w in text for w in BARGE_WORDS):
        return True
    return bool(length_m and height_m and length_m / max(height_m, 0.1) >= ratio)


def length_from_box(width_m: float, view_deg: float, beam_m: float, fallback: float, lo: float = 6.0, hi: float = 45.0) -> float:
    """A boat's length from the width its box spans across the view (m at its distance) when its
    keel runs at view_deg to the line of sight: width = L |sin| + B |cos|. Seen nearly end-on the
    box says nothing about the length: `fallback`."""
    s, c = abs(math.sin(math.radians(view_deg))), abs(math.cos(math.radians(view_deg)))
    if s < 0.25:
        return float(np.clip(fallback, lo, hi))
    return float(np.clip((width_m - beam_m * c) / s, lo, hi))


def photo_colours(crop: np.ndarray, water_rgb: Optional[np.ndarray] = None) -> dict:
    """A boat's colours from its photographed box (sRGB 0-255, (h, w, 3)): the hull is the lower
    part's darker half (the waterline band, not the water), the superstructure the upper part's
    lighter half. {hull, cabin, roof} as RGB lists."""
    a = np.asarray(crop, dtype=np.float32)
    h = a.shape[0]
    if h < 2 or a.shape[1] < 2:
        return {"hull": [60, 60, 64], "cabin": [205, 205, 200], "roof": [150, 150, 150]}
    low = a[int(h * 0.55):].reshape(-1, 3)
    up = a[:int(h * 0.55)].reshape(-1, 3)
    if water_rgb is not None and len(low) > 20:
        far = np.linalg.norm(low - np.asarray(water_rgb, dtype=np.float32), axis=1) > 30.0
        low = low[far] if far.sum() >= 10 else low
    def half(px, dark):
        lum = px @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        m = lum <= np.median(lum) if dark else lum >= np.median(lum)
        return np.median(px[m], axis=0) if m.any() else np.median(px, axis=0)
    hull = half(low, True)
    cabin = half(up, False)
    roof = 0.5 * (cabin + half(up, True))
    return {k: [int(round(float(v))) for v in np.clip(c, 0, 255)] for k, c in (("hull", hull), ("cabin", cabin), ("roof", roof))}


def delit(rgb, ratio) -> list[int]:
    """A photographed colour with the light divided out: x the delit/lit ratio measured beside it."""
    r = np.clip(np.asarray(ratio, dtype=np.float32), 0.4, 2.5)
    return [int(v) for v in np.clip(np.asarray(rgb, dtype=np.float32) * r, 0, 255).round()]


def light_ratio(lit: np.ndarray, delit_img: np.ndarray, box_px, grow: float = 2.0, min_px: int = 200) -> Optional[list[float]]:
    """Per channel median(delit) / median(lit) over a window `grow` x the box (panorama pixels,
    (x0, y0, x1, y1)), sky excluded: how much light the photograph put on things there."""
    H, W = lit.shape[:2]
    x0, y0, x1, y1 = box_px
    cx, cy, hw, hh = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (x1 - x0) * grow + 4, 0.5 * (y1 - y0) * grow + 4
    a0, a1 = int(max(0, cx - hw)), int(min(W, cx + hw))
    b0, b1 = int(max(0, cy - hh)), int(min(H, cy + hh))
    L = lit[b0:b1, a0:a1].reshape(-1, 3).astype(np.float32)
    D = delit_img[b0:b1, a0:a1].reshape(-1, 3).astype(np.float32)
    if len(L) < min_px:
        return None
    sky = (L[:, 2] > L[:, 0] + 25) & (L.mean(axis=1) > 150)
    L, D = L[~sky], D[~sky]
    if len(L) < min_px // 2:
        return None
    return [round(float(np.median(D[:, k]) / max(np.median(L[:, k]), 1.0)), 3) for k in range(3)]


def barge_mesh(length: float, beam: float, height: float, colours: dict, houseboat: bool = False,
               rng: Optional[np.random.Generator] = None):
    """A river barge or houseboat as a Mesh (scene.mesh), its keel along local X, base at y 0:
    a long low hull with a raked bow and a square stern in the photographed hull colour, a
    deck, a cabin (most of the length on a houseboat, aft on a barge) and a wheelhouse aft.
    Colours {hull, cabin, roof} sRGB; a 4-swatch texture carries them."""
    import trimesh
    from PIL import Image as _Image
    from trimesh.visual.material import PBRMaterial
    from scene.mesh import Mesh
    rng = rng or np.random.default_rng(0)
    L, B, Ht = float(length), float(beam), float(height)
    hull_h = float(np.clip(0.42 * Ht, 0.9, 2.2))
    deck = [max(0, int(0.55 * c)) for c in colours.get("hull", [60, 60, 64])]
    sw = [colours.get("hull", [60, 60, 64]), deck, colours.get("cabin", [205, 205, 200]), colours.get("roof", [150, 150, 150])]
    tex = np.zeros((8, 32, 3), dtype=np.uint8)
    for k, c in enumerate(sw):
        tex[:, 8 * k:8 * k + 8] = np.asarray(c, dtype=np.uint8)
    uv_of = {k: ((8 * k + 4) / 32.0, 0.5) for k in range(4)}
    V, F, UV = [], [], []

    def prism(outline, y0, y1, sw_side, sw_top):
        """An upright prism over an XZ outline (counter-clockwise from above)."""
        n = len(outline)
        for i in range(n):
            (ax, az), (bx, bz) = outline[i], outline[(i + 1) % n]
            base = len(V)
            V.extend([(ax, y0, az), (bx, y0, bz), (bx, y1, bz), (ax, y1, az)])
            UV.extend([uv_of[sw_side]] * 4)
            F.extend([(base, base + 1, base + 2), (base, base + 2, base + 3)])
        base = len(V)
        V.extend([(x, y1, z) for x, z in outline])
        UV.extend([uv_of[sw_top]] * n)
        F.extend([(base, base + i + 1, base + i) for i in range(1, n - 1)])
    hb, hz = 0.5 * L, 0.5 * B
    bow = min(0.12 * L, 2.5 * B)
    hull = [(-hb, -hz), (hb - bow, -hz), (hb, -0.35 * hz), (hb, 0.35 * hz), (hb - bow, hz), (-hb, hz)][::-1]
    prism(hull, 0.0, hull_h, 0, 1)
    cab_h = max(Ht - hull_h, 1.0)
    inset = min(0.35, 0.12 * B)
    if houseboat:
        c0, c1 = -hb + 0.06 * L, hb - bow - 0.04 * L
        cab_h_main = cab_h
    else:
        c0, c1 = -hb + 0.05 * L, -hb + (0.32 + 0.1 * float(rng.random())) * L
        cab_h_main = 0.75 * cab_h
    cz = hz - inset
    prism([(c0, -cz), (c1, -cz), (c1, cz), (c0, cz)][::-1], hull_h, hull_h + cab_h_main, 2, 3)
    if not houseboat:
        # the wheelhouse over the cabin's aft end, and low hatch covers along the hold
        w0 = c0 + 0.02 * L
        prism([(w0, -0.6 * cz), (w0 + 0.12 * L, -0.6 * cz), (w0 + 0.12 * L, 0.6 * cz), (w0, 0.6 * cz)][::-1],
              hull_h + cab_h_main, hull_h + cab_h, 2, 3)
        prism([(c1 + 0.03 * L, -0.7 * hz), (hb - bow - 0.03 * L, -0.7 * hz), (hb - bow - 0.03 * L, 0.7 * hz),
               (c1 + 0.03 * L, 0.7 * hz)][::-1], hull_h, hull_h + 0.45, 1, 3)
    tm = trimesh.Trimesh(vertices=np.asarray(V, dtype=np.float64), faces=np.asarray(F, dtype=np.int64), process=False)
    tm.visual = trimesh.visual.TextureVisuals(uv=np.asarray(UV, dtype=np.float64),
                                              material=PBRMaterial(baseColorTexture=_Image.fromarray(tex, "RGB"),
                                                                   metallicFactor=0.0, roughnessFactor=0.75, doubleSided=True))
    return Mesh(tm)
