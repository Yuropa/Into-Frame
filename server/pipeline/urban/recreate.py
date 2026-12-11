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
