"""Which of a built scene's objects are worth modelling, from the scene alone.

find()    every placed model that is one object (or a run of one: a railing), with its real size, its
          copies, how near it comes and how much of the view all its copies fill
choose()  ranked by that, the model and the triangles by how large it is seen, as many as the money lasts

Left alone: photographs of things (cards, billboards, anything unlit), surfaces (ground, walls, fronts:
one mesh over many places), and people. Colour variants of one model, and plants of one class and
shape, are one candidate: one program, a seed for each.

Frames. server: the pipeline's, left-handed, Y up. gl: server with x negated. agent: the modeller's,
Blender's, Z up, metres; its glTF axes are (x, z, -y). A key's `frame` is the 4x4 from the agent's glTF
axes (real metres) to the key's own gl frame.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

S = np.diag([-1.0, 1.0, 1.0, 1.0])
ENV = {"terrain", "water", "water_apron", "treeline", "backdrop"}
PLANTS = {"tree", "bush", "shrub", "flower", "plant", "palm", "reed", "fern", "grass"}
FLOATS = {"boat", "ship", "barge", "buoy"}
NEVER = {"person", "people", "crowd", "animal", "bird", "grass", "cloud", "sky", "landmark"}
PX = 935.0                   # pixels a radian in a 1080-line view of 60 degrees
PANEL_M = 2.4                # about the length of one panel of a run
OPUS, SONNET = "claude-opus-5-5", "claude-sonnet-5-5"
COST = {OPUS: 1.4, SONNET: 0.45}        # what one object came to in the pilot, USD


def trs(position, rotation, scale) -> np.ndarray:
    """render-scene's transform(): Euler degrees applied z, x, y."""
    x, y, z = (math.radians(a) for a in rotation)
    cx, sx, cy, sy, cz, sz = math.cos(x), math.sin(x), math.cos(y), math.sin(y), math.cos(z), math.sin(z)
    R = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]) @ np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    M = np.eye(4)
    M[:3, :3] = R @ np.diag(scale)
    M[:3, 3] = position
    return M


def roty(a: float) -> np.ndarray:
    M = np.eye(4)
    M[0, 0] = M[2, 2] = math.cos(a)
    M[0, 2], M[2, 0] = math.sin(a), -math.sin(a)
    return M


def _v(d, one=False):
    f = 1.0 if one else 0.0
    return (f, f, f) if not d else tuple(float(d.get(k, f)) for k in "xyz")


def base_key(key: str) -> str:
    return re.sub(r"(_v\d+|_hue\d+|_far)+$", "", key)


def class_of(key: str, name: str = "", agent: Optional[dict] = None) -> str:
    if agent and agent.get("class"):
        return str(agent["class"]).lower()
    m = re.match(r"category_mesh_([a-z_]+?)_\d+", key)
    if m:
        return m.group(1)
    words = re.sub(r"^(urban|structure|graph|recreated|species)_", "", base_key(key))
    return re.sub(r"[_\d]+", " ", words).strip() or name or "object"


def _word(cls: str, words) -> bool:
    return bool(set(re.split(r"[^a-z]+", cls.lower())) & set(words))


@dataclass
class Key:
    key: str
    frame: np.ndarray                 # agent glTF axes -> the key's gl frame (at the reference copy's scale)
    size_m: list                      # real size in the agent's axes (x, y, z up)
    poses: list                       # each copy, gl: local -> world
    weight: float
    draft: float = 0.0                # how far it goes down under its origin (a hull)


@dataclass
class Candidate:
    id: str
    cls: str
    kind: str                         # object | run
    keys: list
    size_m: list
    copies: int
    nearest_m: float
    px: float                         # the largest side at the nearest copy, in pixels
    weight: float
    eye: list                         # the capture point in the agent's frame, at the copy that counts most
    axes: str = ""
    runs: list = field(default_factory=list)
    photo_box: Optional[list] = None  # where that copy falls in the photograph (0..1), if it does
    model: str = ""
    triangles: int = 0
    note: str = ""
    near_copies: int = -1             # copies seen larger than FAR_SCREEN of the view's height (the rest draw a far version); -1: all
    species: str = ""                 # what an earlier stage named it (Species Assets): plants of two species are never one model

    @property
    def plant(self):
        return _word(self.cls, PLANTS)

    @property
    def floats(self):
        return _word(self.cls, FLOATS)


def to_agent(p):
    p = np.atleast_2d(p)
    return np.c_[p[:, 0], -p[:, 2], p[:, 1]]


def photo_box(points_server, cam) -> Optional[list]:
    """The box (x0, y0, x1, y1 in 0..1) of world points in the photograph, or None when mostly outside."""
    if cam is None:
        return None
    R, t, fx, fy, px, py, W, H = cam
    c = (np.asarray(points_server) - t) @ R
    if (c[:, 2] < 0.3).any():
        return None
    u, v = (px + fx * c[:, 0] / c[:, 2]) / W, (py - fy * c[:, 1] / c[:, 2]) / H
    a = np.array([u.min(), v.min(), u.max(), v.max()])
    b = np.clip(a, 0, 1)
    if (b[2] - b[0]) * (b[3] - b[1]) < 0.6 * (a[2] - a[0]) * (a[3] - a[1]):
        return None
    return [round(float(x), 4) for x in b]


def _corners(lo, hi):
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def _see_through(tm) -> bool:
    mat = getattr(tm.visual, "material", None)
    im = getattr(mat, "baseColorTexture", None)
    if im is None or "A" not in im.getbands():
        return False
    return float((np.asarray(im.getchannel("A")) < 100).mean()) > 0.1


def find_runs(tm) -> list[dict]:
    """The straight runs of a see-through sheet standing upright (a railing, a fence): [{"a", "b" (x, z), "y", "height",
    "uv"}] in the mesh's frame, double faces counted once; [] when the mesh is anything else."""
    import trimesh
    n = np.asarray(tm.face_normals)
    if len(n) == 0 or len(n) > 4000 or (np.abs(n[:, 1]) > 0.1).any() or not _see_through(tm):
        return []
    q = np.unique(np.round(np.asarray(tm.vertices) * 1000).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    F = q[np.asarray(tm.faces)]
    edges = np.concatenate([F[:, [0, 1]], F[:, [1, 2]]])
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    k = int(q.max()) + 1
    lab = connected_components(coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), (k, k)), directed=False)[1][F[:, 0]]
    V, uv = np.asarray(tm.vertices), np.asarray(tm.visual.uv)
    out = []
    for c in np.unique(lab):
        for side in _planes(n[lab == c]):
            i = np.unique(np.asarray(tm.faces)[np.where(lab == c)[0][side]])
            P = V[i]
            xz = P[:, [0, 2]]
            u = np.linalg.svd(xz - xz.mean(0), full_matrices=False)[2][0]
            s = (xz - xz.mean(0)) @ u
            a, b = xz.mean(0) + u * s.min(), xz.mean(0) + u * s.max()
            L, h = float(np.ptp(s)), float(np.ptp(P[:, 1]))
            if not 0.2 < h < 3.0 or L < 2 * h:
                return []
            if any(min(np.linalg.norm(a - r["a"]) + np.linalg.norm(b - r["b"]), np.linalg.norm(a - r["b"]) + np.linalg.norm(b - r["a"])) < 0.4
                   and abs(r["y"] - P[:, 1].min()) < 0.2 for r in out):
                continue
            out.append(dict(a=a, b=b, y=float(P[:, 1].min()), height=h, uv=float(np.ptp(uv[i, 0]))))
    return out if out and max(r["uv"] for r in out) >= 2 else []


def _planes(n):
    """Faces (by position) of each direction in a connected patch."""
    left, out = np.arange(len(n)), []
    while len(left):
        same = np.abs(n[left] @ n[left[0]]) > 0.98
        out.append(left[same])
        left = left[~same]
    return out


def _seen(lo, hi, M, eye):
    """(distance to the box of a placed model, its largest side, the share of the view it fills in steradians)."""
    W = _corners(lo, hi) @ M[:3, :3].T + M[:3, 3]
    a, b = W.min(0), W.max(0)
    d = max(float(np.linalg.norm(np.maximum(np.maximum(a - eye, eye - b), 0))), 0.5)
    s = np.linalg.norm(M[:3, :3], axis=0) * (hi - lo)
    wide = max(s[0], s[2])
    return d, float(max(s)), min(wide * s[1] / d ** 2, 1.5)


def _key_frame(tm, M, cls, motion, water_y, forward=None):
    """(frame, size) of a key from its present mesh and reference copy M (gl, local -> world)."""
    scale = np.linalg.norm(M[:3, :3], axis=0)
    P = np.asarray(tm.vertices) * [-1, 1, 1] * scale                  # gl axes of the model, real metres
    lo, hi = P.min(0), P.max(0)
    psi = 0.0
    if _word(cls, FLOATS):
        if forward is not None:                                       # the course says which way the bow points
            psi = forward - math.pi / 2
        else:
            xz = P[:, [0, 2]] - P[:, [0, 2]].mean(0)
            u = np.linalg.svd(xz[:: max(len(xz) // 20000, 1)], full_matrices=False)[2][0]
            u = u * (1 if u[np.argmax(np.abs(u))] > 0 else -1)
            psi = math.atan2(u[0], u[1]) - math.pi / 2
    Q = P @ roty(psi)[:3, :3]                                         # = Ry(-psi) P: the agent's glTF axes
    lo, hi = Q.min(0), Q.max(0)
    c = (lo + hi) / 2
    floor = lo[1]
    if _word(cls, PLANTS):
        c, floor = np.zeros(3), 0.0                                   # the stem stands on the model's origin
    elif _word(cls, FLOATS) and water_y is not None:
        floor = float(np.clip(water_y - M[1, 3], lo[1], lo[1] + 0.4 * (hi[1] - lo[1])))
    elif abs(lo[1]) < 0.05 * (hi[1] - lo[1]):
        floor = 0.0
    T = np.eye(4)
    T[:3, 3] = [c[0], floor, c[2]]
    frame = np.diag([*(1 / scale), 1.0]) @ roty(psi) @ T
    e = hi - lo
    return frame, [round(float(v), 3) for v in (e[0], e[2], e[1])], float(floor - lo[1])


FAR_SCREEN = 0.1             # lod.py's default: a copy smaller than this share of the view's height draws the far version


def find(scene: dict, mesh_for: Callable, eye, cam=None, log=print, species: Optional[dict] = None,
         far_screen: float = FAR_SCREEN) -> tuple[list[Candidate], list[dict]]:
    """(candidates, what was left out and why). `scene` is the encoded scene; `mesh_for(key)` a pipeline Mesh.
    species: {model key: {"species": name, ...}} from Species Assets, where a scene has it."""
    species = species or {}
    eye_gl = np.asarray(eye, float) * [-1, 1, 1]
    placed: dict[str, list] = {}
    left: dict[str, str] = {}
    water_y = None
    for o in scene["objects"]:
        key, name = o.get("mesh") or "", str(o.get("name") or "")
        if name == "water" and key:
            m = mesh_for(key)
            if m is not None:
                water_y = float(np.median(np.asarray(m.mesh.vertices)[:, 1])) + _v(o.get("position"))[1]
        if name in ENV or name.startswith("formation") or not key:
            continue
        if o.get("unlit") or key.endswith("_card") or "_card_" in key or key.startswith("structure_"):   # a block wears the photograph too
            left[key] = "a photograph of the thing, which is what the viewpoint sees"
            continue
        cls = class_of(key, name, o.get("agent"))
        if _word(cls, NEVER):
            left[key] = f"a {cls} is not modelled"
            continue
        M = S @ trs(_v(o.get("position")), _v(o.get("rotation")), _v(o.get("scale"), True)) @ S
        placed.setdefault(key, []).append((M, o, cls))
    one: list[tuple[Candidate, Key]] = []
    forwards = {}
    for key, ps in placed.items():                # the bow's direction from any sister under way
        for M, o, _ in ps:
            mo = o.get("motion") or {}
            if mo.get("type") == "floating_underway" and mo.get("yawOffsetDeg") is not None:
                a = math.radians(float(mo["yawOffsetDeg"]))     # atan2(x, z) of the bow in the key's gl frame
                forwards[key] = a
                forwards.setdefault(base_key(key), a)
    for key, ps in sorted(placed.items()):
        m, cls = mesh_for(key), ps[0][2]
        if m is None or len(m.mesh.faces) == 0:
            left[key] = "no mesh"
            continue
        tm = m.mesh
        runs = find_runs(tm) if len(ps) == 1 else []
        if runs:
            one.append(_run_candidate(key, cls, runs, ps[0][0], eye_gl))
            continue
        glb = np.sort(np.array([tm.bounds[0] * [-1, 1, 1], tm.bounds[1] * [-1, 1, 1]]), axis=0)
        lo, hi = glb
        seen = [_seen(lo, hi, M, eye_gl) for M, _, _ in ps]
        size = max(s[1] for s in seen)
        if size > 60 or (len(ps) == 1 and size > 12 and min(s[0] for s in seen) < 1):
            left[key] = f"a surface over {size:.0f} m, not one object"
            continue
        ext = np.sort(tm.extents)
        if ext[0] < 0.02 * ext[1]:
            left[key] = "flat"
            continue
        boxes = [photo_box(_corners(lo, hi) @ M[:3, :3].T * [-1, 1, 1] + M[:3, 3] * [-1, 1, 1], cam) for M, _, _ in ps]
        w = [s[2] * (1.5 if b else 1.0) for s, b in zip(seen, boxes)]
        k = int(np.argmax(w))
        M = ps[k][0]
        frame, sz, under = _key_frame(tm, M, cls, ps[k][1].get("motion"), water_y, forwards.get(key, forwards.get(base_key(key))))
        e = np.linalg.inv(M @ frame) @ [*eye_gl, 1]
        c = Candidate(id=base_key(key), cls=cls, kind="object", keys=[Key(key, frame, sz, [p[0] for p in ps], sum(w), under)], size_m=sz, copies=len(ps),
                      nearest_m=min(s[0] for s in seen), px=max(s[1] / s[0] for s in seen) * PX, weight=sum(w), eye=to_agent(e[:3])[0].tolist(), photo_box=boxes[k],
                      near_copies=sum(1 for s in seen if s[1] / max(s[0], 1e-6) * PX / 1080.0 >= far_screen),
                      species=str(((species.get(key) or species.get(base_key(key)) or {}).get("species")) or ""))
        if c.floats:
            c.axes = f"x runs to the bow, y to port, z up. Origin amidships on the centre line at the WATERLINE: the hull goes down to about z = {-under:.2f}, and that depth is part of the height given."
        elif c.plant:
            c.axes = "z up, origin at the foot of the stem on the ground."
        else:
            c.axes = "z up, origin on the ground in the middle of the footprint."
        one.append((c, c.keys[0]))
    cands = _group([c for c, _ in one])
    for c in cands:
        c.nearest_m, c.px, c.weight = round(c.nearest_m, 2), round(c.px, 1), round(c.weight, 4)
    cands.sort(key=lambda c: -c.weight)
    return cands, [dict(key=k, why=v) for k, v in sorted(left.items())]


def _run_candidate(key, cls, runs, M, eye):
    rows, w, near, best = [], 0.0, 1e9, None
    for r in runs:
        A, B = (M @ [-p[0], r["y"], p[1], 1] for p in (r["a"], r["b"]))
        A, B = A[:3], B[:3]
        L = float(np.linalg.norm((B - A)[[0, 2]]))
        n = max(int(round(L / PANEL_M)), 1)
        u = (B - A) / max(np.linalg.norm(B - A), 1e-9)
        for i in range(n):
            p = A + (B - A) * (i + 0.5) / n
            yaw = math.atan2(-u[2], u[0])
            side = roty(yaw)[:3, :3] @ [0, 0, 1]
            if side @ (eye - p) < 0:                  # the panel's front (the agent's -y) to the viewer
                yaw += math.pi
            T = roty(yaw)
            T[:3, 3] = p
            d = max(float(np.linalg.norm(p + [0, r["height"] / 2, 0] - eye)) - 0.3 * L / n, 0.5)
            x = min(L / n * r["height"] / d ** 2, 1.5)
            w += x
            if d < near:
                near, best = d, T
            rows.append(dict(pose=T, length=L / n))
    h = float(np.median([r["height"] for r in runs]))
    L = float(np.median([r["length"] for r in rows]))
    for r in rows:
        r["scale_x"] = r["length"] / L
    e = np.linalg.inv(best) @ [*eye, 1]
    k = Key(key, np.eye(4), [round(L, 3), 0, round(h, 3)], [r["pose"] for r in rows], w)
    c = Candidate(id=key, cls=cls, kind="run", keys=[k], size_m=k.size_m, copies=len(rows), nearest_m=near, px=max(L, h) / near * PX, weight=w,
                  eye=to_agent(e[:3])[0].tolist(), runs=rows)
    c.axes = (f"one panel of a long run. x along it, y across it, z up; the viewer is on the -y side. Centred on x = 0, y = 0, standing on z = 0, "
              f"exactly from x = {-L / 2:.3f} to {L / 2:.3f} so that copies stand end to end without a gap (half a post at each end if it has posts); "
              f"thickness across y as the real thing has, under 0.25 m.")
    c.note = f"{len(runs)} run(s), {len(rows)} panels"
    return c, k


def _group(cands: list[Candidate]) -> list[Candidate]:
    out: list[Candidate] = []
    for c in sorted(cands, key=lambda c: -c.weight):
        shape = max(c.size_m[:2]) / max(c.size_m[2], 1e-6)
        for g in out:
            gs = max(g.size_m[:2]) / max(g.size_m[2], 1e-6)
            if c.kind == g.kind == "object" and (c.id == g.id or (c.plant and c.cls == g.cls and c.species == g.species and 0.65 < shape / gs < 1.55)):
                g.keys += c.keys
                g.copies += c.copies
                g.near_copies = -1 if min(g.near_copies, c.near_copies) < 0 else g.near_copies + c.near_copies
                g.weight += c.weight
                g.nearest_m, g.px = min(g.nearest_m, c.nearest_m), max(g.px, c.px)
                break
        else:
            out.append(c)
    return out


def choose(cands: list[Candidate], budget_usd: float, max_objects: int = 12, close_px: float = 350.0, min_px: float = 12.0,
           scene_triangles: int = 400000, max_triangles: int = 18000, near_model: str = OPUS, far_model: str = SONNET, ready=(),
           far_ratio: float = 0.35, **_) -> tuple[list[Candidate], list[dict]]:
    """The ones to model, best first, with `model` and `triangles` set; and the rest with the reason. `ready`: ids
    already modelled (this run's work, or an earlier run's to take): they cost nothing. The scene's triangles for one
    object count its far copies at `far_ratio` (they draw lod.py's far version)."""
    take, rest, money = [], [], float(budget_usd)
    for c in cands:
        fine = c.plant or c.kind == "run"             # leaves and openwork: the pilot's far model was not good enough
        c.model = near_model if c.px >= (60 if fine else close_px) else far_model
        drawn = c.copies if c.near_copies < 0 else c.near_copies + far_ratio * (c.copies - c.near_copies)
        c.triangles = int(round(np.clip(min(35 * c.px, scene_triangles / max(drawn, 1.0)), 300, max_triangles), -2))
        cost = 0.0 if c.id in ready else COST.get(c.model, 1.0)
        why = (f"only {c.px:.0f} px at its nearest" if c.px < min_px else f"a sheet is enough at {c.px:.0f} px" if c.kind == "run" and c.px < 60 else f"past the {max_objects} most visible" if len(take) >= max_objects
               else f"past the budget (about ${cost:.2f}, ${money:.2f} left)" if cost > money else "")
        if why:
            rest.append(dict(id=c.id, why=why))
            continue
        money -= cost
        take.append(c)
    return take, rest
