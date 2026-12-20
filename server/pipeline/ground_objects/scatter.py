"""The found things put back as 3D, where the texture had them.

The tile repeats `tile_factor` times over the terrain grid (`grid` metres, uv origin at the grid's corner, row 0 at
z = -grid/2), so a thing at tile pixel (px, py) lies at x = (i + px / W) * T - grid / 2, z = (j + py / H) * T - grid / 2
for every repeat (i, j), T = grid / tile_factor. A copy is placed at a repeat with the chance the layer has of being
seen there (its share of the splat blend weights, as the terrain shader mixes them), and only within `reach_m` of the
viewer. Each takes one of its kind's models (by the thing's own hash, so neighbours differ), is scaled to the width
the texture measured, turned at random about the vertical and, a stone, tipped a little and set into the ground as deep as the
texture showed it buried and its weight presses it (sink_depth). Heights come from the height map.
"""
from __future__ import annotations

import hashlib
import uuid

import numpy as np
from scipy.ndimage import map_coordinates


def _rand(*keys) -> np.random.Generator:
    h = hashlib.sha1(("|".join(str(k) for k in keys)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def layer_share(splat, layer_index: int, X: np.ndarray, Z: np.ndarray, grid: float) -> np.ndarray:
    """The layer's weight over the sum of all layers' weights at world (X, Z)."""
    ws = []
    for i in range(len(splat.layers)):
        bm = splat.blend_maps[i // 4] if i // 4 < len(splat.blend_maps) else None
        if bm is None:
            ws.append(np.zeros_like(X))
            continue
        a = np.asarray(bm, np.float32)[..., i % 4] / 255.0
        h, w = a.shape
        U, V = X / grid + 0.5, Z / grid + 0.5
        ws.append(map_coordinates(a, [V * (h - 1), U * (w - 1)], order=1, mode="nearest"))
    tot = np.sum(ws, 0) + 1e-6
    return ws[layer_index] / tot


def ground_y(height: np.ndarray, X: np.ndarray, Z: np.ndarray, grid: float) -> np.ndarray:
    h, w = height.shape
    return map_coordinates(height, [(Z / grid + 0.5) * (h - 1), (X / grid + 0.5) * (w - 1)], order=1, mode="nearest")


def places(found: list[dict], tile_size: tuple[int, int], tile_factor: float, grid: float, eye_xz, reach_m: float,
           share, seed: int = 0) -> list[dict]:
    """[{"kind", "x", "z", "width_m", "id"}] for every copy that stands. `share(X, Z)` -> the layer's share there."""
    W, H = tile_size
    T = grid / float(tile_factor)
    ex, ez = float(eye_xz[0]), float(eye_xz[1])
    i0, i1 = int(np.floor((ex - reach_m + grid / 2) / T)), int(np.floor((ex + reach_m + grid / 2) / T))
    j0, j1 = int(np.floor((ez - reach_m + grid / 2) / T)), int(np.floor((ez + reach_m + grid / 2) / T))
    cx, cy, kinds, widths, ids = [], [], [], [], []
    for n, f in enumerate(found):
        ys, xs = np.nonzero(f["mask"])
        cx.append(((xs.mean() + 0.5 + f["x"]) % W) / W)            # pixel centres
        cy.append(((ys.mean() + 0.5 + f["y"]) % H) / H)
        kinds.append(f["kind"]); widths.append(f["width_m"]); ids.append(n)
    cx, cy = np.array(cx), np.array(cy)
    out = []
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            X = (i + cx) * T - grid / 2
            Z = (j + cy) * T - grid / 2
            near = np.hypot(X - ex, Z - ez) <= reach_m
            if not near.any():
                continue
            p = np.zeros_like(X)
            p[near] = share(X[near], Z[near])
            u = np.array([_rand(seed, i, j, ids[k]).random() for k in range(len(X))])
            for k in np.nonzero(near & (u < p))[0]:
                out.append({"kind": kinds[k], "x": float(X[k]), "z": float(Z[k]), "width_m": float(widths[k]), "id": f"{i}.{j}.{ids[k]}"})
    return out


ROCK_DENSITY = 2600.0     # kg/m^3, a stone's (granite, sandstone: 2300-2700)


def rest_sink(mass_kg: float, radius_m: float, ground: dict | None) -> float:
    """How deep a body of this mass sinks into the ground under its own weight: a sphere of radius R pressed z in has the
    patch a^2 = 2 R z, and the ground gives until F = (bearing + bearing_per_m z) 2 pi R z (physics/ground.py, the model
    Unity's IFGround uses); never past the ground's loose layer (max_depth_m). 0 on hard ground or none given."""
    if not ground:
        return 0.0
    b = float(ground.get("bearing_kpa", 0.0)) * 1e3
    a = float(ground.get("bearing_per_m_kpa", 0.0)) * 1e3
    zmax = float(ground.get("max_depth_m", 0.0))
    if zmax <= 0.0 or b <= 0.0:
        return 0.0
    F, k = 9.81 * mass_kg, 2.0 * np.pi * max(radius_m, 1e-3)
    z = (-b * k + np.sqrt((b * k) ** 2 + 4.0 * a * k * F)) / (2.0 * a * k) if a > 0 else F / (b * k)
    return float(min(z, zmax))


def sink_depth(width_m: float, height_m: float, exposed_ratio: float | None, ground: dict | None, jitter: float = 0.0) -> float:
    """How far a stone of this size is set into the ground: as deep as the texture showed it buried (it showed
    `exposed_ratio` x its width standing above the ground; a model taller than that is set in by the rest, up to
    six tenths of it), and at least as deep as its weight presses it into that ground (rest_sink)."""
    buried = 0.0
    if exposed_ratio is not None and height_m > 0:
        buried = float(np.clip(height_m - exposed_ratio * width_m, 0.0, 0.6 * height_m))
    vol = np.pi / 6.0 * width_m * (0.85 * width_m) * height_m
    load = rest_sink(ROCK_DENSITY * vol, 0.5 * width_m, ground)
    return max(buried * (1.0 + jitter), load)


def objects(spots: list[dict], models: dict, kinds: list[dict], height: np.ndarray, grid: float, seed: int = 0,
            ground: dict | None = None) -> list:
    """Scene objects (scene.object.Object3D) for the spots; models: {kind index: [{"key", "size", "physics"}]};
    ground: the bare ground's material values (physics/ground.py MATERIALS), for how far a stone sinks."""
    from scene.object import Object3D, ObjectType, vec3
    objs = []
    for s in spots:
        ms = models.get(s["kind"]) or []
        if not ms:
            continue
        r = _rand(seed, s["id"])
        m = ms[int(r.integers(len(ms)))]
        kind = kinds[s["kind"]]
        rock = kind["kind"] == "rock"
        k = float(np.clip(s["width_m"] / max(0.5 * (m["size"][0] + m["size"][2]), 1e-3), 0.25, 4.0))
        y = float(ground_y(height, np.array([s["x"]]), np.array([s["z"]]), grid)[0])
        sy = k * float(r.uniform(0.85, 1.15)) if rock else k
        if rock:
            w = k * 0.5 * (m["size"][0] + m["size"][2])
            y -= sink_depth(w, sy * m["size"][1], kind.get("height_ratio"), ground, jitter=float(r.uniform(-0.15, 0.15)))
        o = Object3D()
        o.id = uuid.uuid4()
        o.type = ObjectType.MESH
        o.mesh = o.name = m["key"]
        o.position = vec3(s["x"], y, s["z"])
        tip = 7.0 if rock else 3.0
        o.rotation = vec3(float(r.normal(0, tip)), float(r.uniform(0, 360)), float(r.normal(0, tip)))
        o.scale = vec3(k, sy, k)
        if m.get("physics") and k * m["size"][0] >= 0.08:
            o.physics_mesh = m["physics"]
        objs.append(o)
    return objs
