"""The parts of Scene Review that need no renderer and no key: where things stand on screen, labels, fixes.

labels()   the placed things a view shows, largest first, each with a number drawn on the picture
fix()      one fault's remedy applied to scene objects: turn round, set down on the ground or the water, resize,
           take away; every remedy is undone by putting back the object's position, rotation and scale
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np

FAULTS = ["floating", "sunk", "wrong_way_round", "too_big", "too_small", "broken", "misplaced", "other"]
FIXES = {
    "turn_round": "turn it half round where it stands (a boat, bench or house front facing the wrong way)",
    "set_down": "set it down on the ground or the water under it (floating in the air, or sunk into the ground)",
    "smaller": "three quarters of its size", "larger": "a third larger",
    "remove": "take it away (broken, or something that should not be there)",
    "none": "nothing here can fix it: say what would",
}


def trs(position, rotation_deg, scale) -> np.ndarray:
    """Unity-style TRS in the server frame (as render-scene places things): Euler degrees applied z, x, y."""
    rx, ry, rz = (math.radians(float(a)) for a in rotation_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    M = np.eye(4)
    M[:3, :3] = Ry @ Rx @ Rz @ np.diag([float(s) for s in scale])
    M[:3, 3] = [float(p) for p in position]
    return M


def xyz(d) -> list:
    return [float(d["x"]), float(d["y"]), float(d["z"])]


def project(cam: dict, P: np.ndarray) -> tuple:
    """Picture coordinates (pixels) and depth of world points (n, 3) in a view written by render-scene --ids."""
    R, t = np.asarray(cam["rotation"], float), np.asarray(cam["position"], float)
    d = (np.asarray(P, float) - t) @ R                                  # right, up, forward
    f = np.maximum(d[:, 2], 1e-6)
    return np.stack([cam["cx"] + cam["fx"] * d[:, 0] / f, cam["cy"] - cam["fy"] * d[:, 1] / f], 1), d[:, 2]


def labels(objects: list, bounds: Callable, cam: dict, ids: np.ndarray, keys: list, most: int = 24, min_px: float = 24.0) -> list:
    """[(label, object index, (x, y) in 0..1, size px)] for the placed things this view shows, largest on screen first.
    bounds(key) -> (lo, hi) of its mesh or None; ids/keys: render-scene's object-id pass of the view."""
    index = {tuple(k)[1]: i for i, k in enumerate(keys, 1) if len(k) == 2}
    H, W = ids.shape
    k = W / float(cam["width"])
    seen = []
    for n, o in enumerate(objects):
        key = getattr(o, "mesh", "") or ""
        b = bounds(key) if key in index else None
        if b is None:
            continue
        lo, hi = np.asarray(b[0], float), np.asarray(b[1], float)
        M = trs(xyz(o.position), xyz(o.rotation), xyz(o.scale))
        c = (M @ np.r_[(lo + hi) / 2, 1.0])[:3]
        p, z = project(cam, c[None])
        if z[0] <= 0.5:
            continue
        x, y = p[0] * k
        size = float(np.linalg.norm((hi - lo) * np.abs(xyz(o.scale)))) * cam["fx"] / z[0]
        if not (0 <= x < W and 0 <= y < H) or size < min_px:
            continue
        r = max(2, int(0.15 * size * k))
        win = ids[max(int(y) - r, 0):int(y) + r + 1, max(int(x) - r, 0):int(x) + r + 1]
        if (win == index[key]).mean() < 0.15:                          # hidden behind something else
            continue
        seen.append((size, n, (x / W, y / H)))
    seen.sort(key=lambda s: -s[0])
    out, taken = [], []
    for size, n, (x, y) in seen:
        if any(abs(x - a) < 0.03 and abs(y - b) < 0.04 for a, b in taken):
            continue
        taken.append((x, y))
        out.append((len(out) + 1, n, (round(x, 3), round(y, 3)), round(size)))
        if len(out) >= most:
            break
    return out


def draw(img, marks: list):
    """The picture with each label's number on it."""
    from PIL import ImageDraw
    img = img.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    W, H = img.size
    for lab, _, (x, y), _ in marks:
        cx, cy = x * W, y * H
        d.rectangle([cx - 11, cy - 9, cx + 11, cy + 9], fill=(255, 235, 0), outline=(0, 0, 0))
        d.text((cx - 7 if lab > 9 else cx - 3, cy - 6), str(lab), fill=(0, 0, 0))
    return img


def surface(V: np.ndarray, F: np.ndarray) -> Callable:
    """(x, z) -> height of a ground mesh in the world frame (its highest face there), NaN off it."""
    from scipy.interpolate import LinearNDInterpolator
    keep = np.unique(F)
    return LinearNDInterpolator(V[keep][:, [0, 2]], V[keep][:, 1])


def snapshot(o) -> dict:
    return {"position": dict(o.position), "rotation": dict(o.rotation), "scale": dict(o.scale)}


def restore(o, s: dict) -> None:
    o.position, o.rotation, o.scale = dict(s["position"]), dict(s["rotation"]), dict(s["scale"])


def fix(o, how: str, bounds, ground: Optional[Callable], water_y: Optional[float]) -> Optional[str]:
    """One remedy on one object; what was done, or None when it cannot be done here."""
    b = bounds(o.mesh)
    if how == "turn_round":
        o.rotation = dict(o.rotation, y=(float(o.rotation["y"]) + 180.0) % 360.0)
        return "turned round"
    if how in ("smaller", "larger"):
        f = 0.75 if how == "smaller" else 4.0 / 3.0
        o.scale = {a: float(v) * f for a, v in o.scale.items()}
        if b is not None:                                              # its foot stays where it was
            M0 = trs(xyz(o.position), xyz(o.rotation), [v / f for v in xyz(o.scale)])
            M1 = trs(xyz(o.position), xyz(o.rotation), xyz(o.scale))
            foot = np.r_[(b[0][0] + b[1][0]) / 2, b[0][1], (b[0][2] + b[1][2]) / 2, 1.0]
            o.position = dict(o.position, y=float(o.position["y"]) + float((M0 @ foot)[1] - (M1 @ foot)[1]))
        return f"scaled x{f:.2f}"
    if how == "set_down" and b is not None:
        floats = str(((getattr(o, "motion", None) or {}).get("type")) or "").startswith("floating")
        M = trs(xyz(o.position), xyz(o.rotation), xyz(o.scale))
        lo, hi = np.asarray(b[0], float), np.asarray(b[1], float)
        corners = np.array([[x, y, z, 1.0] for x in (lo[0], hi[0]) for y in (lo[1],) for z in (lo[2], hi[2])]) @ M.T
        x, z = float(np.mean(corners[:, 0])), float(np.mean(corners[:, 2]))
        under = float(ground(x, z)) if ground is not None else float("nan")
        if floats and water_y is not None:
            to = water_y - 0.12 * float(hi[1] - lo[1]) * abs(float(o.scale["y"]))     # a hull sits a little in the water
        elif np.isfinite(under):
            to = under
        else:
            return None
        o.position = dict(o.position, y=float(o.position["y"]) + to - float(corners[:, 1].min()))
        return f"set down to {to:.2f} m"
    return None
