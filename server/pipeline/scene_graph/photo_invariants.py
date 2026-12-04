"""What Graph Build may never do to a scene: the photograph is ground truth from its own viewpoint.

Three rules, enforced for every action Graph Build takes on an object that already stands
(graph_build.py calls `verdict` after each one and puts the object back when it fails):

  1. Inside the photograph's field of view an object's bearing, elevation and apparent
     size are what the photograph shows. A reviewer's real-world height or distance may
     only slide it along its own viewing ray with its scale changing in proportion
     (`slide`), which leaves its picture unchanged; it never changes how big it looks.
  2. Nothing is placed beyond what every renderer draws: `far_limit` of the scene's far
     clip (render-scene clips at 1.5x the far clip, the viewer's sky dome sits inside its
     own; Scene Generation stands landmarks at 0.95x). The Eiffel Tower's card moved from
     438 m to 1500 m in a scene whose far clip is 461 m left only its base on screen.
  3. The photograph's own pixels stood up in the scene (landmark cards, photo cards,
     billboards, backdrops, the far field, the treeline) and the environment meshes are
     never moved or scaled: where they stand IS the photograph.

Pure numpy, no pipeline imports: the tests in tests/test_photo_invariants.py run alone.
"""
from __future__ import annotations

import math
import re
from typing import Optional, Sequence

import numpy as np

FROZEN_PREFIX = ("landmark_card", "graph_card_", "billboard", "image:", "terrain", "formation", "water_")
FROZEN_EXACT = ("water", "sky", "skybox")
# A member of a row of buildings (Structure Placeholders' rows: structure_<row>_<n>, a prism
# carrying the photograph or the model that replaced it): moved alone it leaves the row.
ROW_MEMBER = re.compile(r"^structure_.+_\d+$")
FROZEN_WITHIN = ("backdrop", "far_field", "treeline", "skyline")
IOU_MIN = 0.75        # a touched object's box in the photograph against the box it had
IOU_GAIN = 0.05       # ... or it must match its own detection better by this much
FAR_SHARE = 0.95      # of the scene's far clip


def is_frozen(o: dict) -> bool:
    """A photo cut-out, a backdrop or an environment mesh: never moved, never scaled.

    So is anything drawn unlit: it carries the photograph by projection from the camera (a
    row of houses, the skyline behind it), and a slide along its viewing ray keeps its
    picture while changing what it stands in front of. San Francisco's skyline, scaled to
    0.13 and drawn 58 m out, covered the houses it belongs behind (2026-12-04)."""
    if o.get("billboard") or o.get("isBillboard") or o.get("unlit"):
        return True
    for k in ("mesh", "name"):
        v = str(o.get(k) or "").lower()
        if v.startswith(FROZEN_PREFIX) or v in FROZEN_EXACT or any(m in v for m in FROZEN_WITHIN) or (k == "mesh" and ROW_MEMBER.match(v)):
            return True
    return False


def far_limit(far_clip: float, share: float = FAR_SHARE) -> float:
    return float(far_clip) * float(share) if far_clip and far_clip > 0 else float("inf")


def corners(lo: Sequence[float], hi: Sequence[float], scale: Sequence[float], yaw_deg: float, position: Sequence[float]) -> np.ndarray:
    """The eight world corners of a mesh's bounds under an object's scale, yaw and position."""
    lo, hi, sc = np.asarray(lo, float) * np.asarray(scale, float), np.asarray(hi, float) * np.asarray(scale, float), None
    yaw = math.radians(float(yaw_deg))
    cy, sy = math.cos(yaw), math.sin(yaw)
    pts = []
    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            for z in (lo[2], hi[2]):
                pts.append([cy * x + sy * z, y, -sy * x + cy * z])
    return np.asarray(pts, float) + np.asarray(position, float)


def project(R: np.ndarray, t: np.ndarray, fx: float, fy: float, px: float, py: float, width: float, height: float,
            pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World points -> photo fractions (u right, v down) and depth along the view axis.
    The camera frame is scene/camera.py's: x right, y up, z forward; world = t + R @ cam."""
    cam = (np.asarray(pts, float) - np.asarray(t, float)) @ np.asarray(R, float)       # = R.T @ (p - t), row-wise
    z = cam[:, 2]
    safe = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = (cam[:, 0] * fx / safe + px) / float(width)
    v = (py - cam[:, 1] * fy / safe) / float(height)
    return np.stack([u, v], axis=1), z


def screen_box(R, t, fx, fy, px, py, width, height, pts: np.ndarray) -> Optional[list]:
    """[u0, v0, u1, v1] of the points in the photograph; None when any is behind the camera."""
    uv, z = project(R, t, fx, fy, px, py, width, height, pts)
    if np.any(z <= 0.05):
        return None
    return [float(uv[:, 0].min()), float(uv[:, 1].min()), float(uv[:, 0].max()), float(uv[:, 1].max())]


def in_frame(box: Optional[Sequence[float]]) -> bool:
    """Does the box show in the photograph at all?"""
    if box is None:
        return False
    return min(box[2], 1.0) - max(box[0], 0.0) > 1e-4 and min(box[3], 1.0) - max(box[1], 0.0) > 1e-4


def iou(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> float:
    if a is None or b is None:
        return 0.0
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0


def slide(eye: Sequence[float], position: Sequence[float], scale: Sequence[float], k: float) -> tuple[np.ndarray, np.ndarray]:
    """The object k times as far along its viewing ray and k times as large: every point
    p of it goes to eye + k (p - eye), so its picture from `eye` is unchanged."""
    eye, position, scale = np.asarray(eye, float), np.asarray(position, float), np.asarray(scale, float)
    return eye + float(k) * (position - eye), scale * float(k)


def verdict(before: Optional[Sequence[float]], after: Optional[Sequence[float]], reference: Optional[Sequence[float]],
            distance_after: float, limit: float, iou_min: float = IOU_MIN, gain: float = IOU_GAIN) -> tuple[bool, str, dict]:
    """May an action stand? `before`/`after` are the object's boxes in the photograph,
    `reference` its detection's box when it has one, `distance_after` its distance from
    the camera, `limit` the far limit."""
    nums = {"distance_m": round(float(distance_after), 1), "far_limit_m": (round(float(limit), 1) if math.isfinite(limit) else None)}
    if distance_after > limit + 1e-6:
        return False, f"it would stand {distance_after:.0f} m away, past the {limit:.0f} m every renderer draws", nums
    if not in_frame(before):
        return True, "outside the photograph: nothing in it to hold to", nums
    i_same = iou(after, before)
    nums["iou_with_before"] = round(i_same, 3)
    if after is None or not in_frame(after):
        return False, "it would leave the photograph's view", nums
    if i_same >= iou_min:
        return True, "its picture in the photograph is unchanged", nums
    if reference is not None:
        i0, i1 = iou(before, reference), iou(after, reference)
        nums.update({"iou_detection_before": round(i0, 3), "iou_detection_after": round(i1, 3)})
        if i1 >= i0 + gain:
            return True, "it matches its own detection in the photograph better", nums
    return False, (f"its picture in the photograph would change (box overlap {i_same:.2f} with where it was, "
                   f"under {iou_min:g}): bearing, elevation and apparent size are the photograph's"), nums
