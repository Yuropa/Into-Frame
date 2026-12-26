"""First frames for physics probes: a plain studio with a ground line, drawn at a known scale.

Every shot is a dict {"image" uint8 (H,W,3), "background" (the same without the moving thing),
"size" (W, H), "px_per_m", "ground_row", "marker": {...}} so a measurement can turn pixels back
into metres. The moving thing is either drawn here (a ball of a saturated colour nothing else
in the frame has, so it can be followed by colour alone) or is a render of a scene asset
(pipeline/dynamics/clip.render_asset) pasted in at the shot's scale.

Reference objects with known physics, for the clip's own clock and ruler:
    drop       a ball at rest in the air at a known height (free fall: y = g t^2 / 2)
    pendulum   a ball on a string of known length held out at an angle (T = 2 pi sqrt(L / g))
    staff      a surveyor's staff of half-metre bands (length only; scenery, it never moves)
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

SKY = (206, 214, 222)
GROUND = (150, 150, 144)
BALL = (232, 92, 16)          # orange: the dropped / sliding / falling object
CLOCK = (214, 32, 38)         # red: the pendulum bob
G = 9.81


def studio(size=(640, 768), span_m: float = 4.0, ground_share: float = 0.10) -> dict:
    """An empty studio `span_m` metres tall from the ground line to the top of the frame."""
    W, H = size
    img = np.empty((H, W, 3), np.uint8); img[:] = SKY
    ground_row = int(round(H * (1.0 - ground_share)))
    img[ground_row:] = GROUND
    ppm = ground_row / span_m
    return dict(image=img, background=img.copy(), size=(W, H), px_per_m=float(ppm), ground_row=ground_row, span_m=float(span_m), markers={})


def _both(shot: dict):
    return (shot["image"], shot["background"])


def add_staff(shot: dict, x_share: float = 0.10, height_m: Optional[float] = None, band_m: float = 0.5) -> dict:
    """A staff of alternating bands standing on the ground: the picture's ruler."""
    import cv2
    W, H = shot["size"]; ppm = shot["px_per_m"]; gr = shot["ground_row"]
    height_m = height_m or math.floor(0.8 * shot["span_m"] / band_m) * band_m
    x = int(W * x_share); w = max(int(0.05 * ppm), 6)
    for im in _both(shot):
        for i in range(int(round(height_m / band_m))):
            y1 = int(gr - i * band_m * ppm); y0 = int(gr - (i + 1) * band_m * ppm)
            cv2.rectangle(im, (x - w, y0), (x + w, y1), (245, 245, 245) if i % 2 else (40, 40, 44), -1)
    shot["markers"]["staff"] = dict(x_px=x, height_m=float(height_m), band_m=float(band_m))
    return shot


def add_ball(shot: dict, height_m: float, diameter_m: float = 0.24, x_share: float = 0.5, colour=BALL, name: str = "ball") -> dict:
    """A ball whose lowest point is `height_m` above the ground (0: resting on it). Not in the background."""
    import cv2
    W, H = shot["size"]; ppm = shot["px_per_m"]; gr = shot["ground_row"]
    r = 0.5 * diameter_m * ppm
    cx, cy = W * x_share, gr - height_m * ppm - r
    cv2.circle(shot["image"], (int(round(cx)), int(round(cy))), int(round(r)), colour, -1, cv2.LINE_AA)
    cv2.circle(shot["image"], (int(round(cx - 0.3 * r)), int(round(cy - 0.3 * r))), max(int(0.22 * r), 1),
               tuple(min(c + 70, 255) for c in colour), -1, cv2.LINE_AA)
    shot["markers"][name] = dict(centre_px=(float(cx), float(cy)), radius_px=float(r), diameter_m=float(diameter_m),
                                 height_m=float(height_m), colour=list(colour))
    return shot


def add_pendulum(shot: dict, length_m: float = 1.0, start_deg: float = 25.0, x_share: float = 0.5, pivot_m: Optional[float] = None,
                 bob_m: float = 0.12) -> dict:
    """A bob on a string from a stand, held out at `start_deg`: the picture's clock."""
    import cv2
    W, H = shot["size"]; ppm = shot["px_per_m"]; gr = shot["ground_row"]
    pivot_m = pivot_m if pivot_m is not None else length_m + 0.5
    px, py = int(W * x_share), int(gr - pivot_m * ppm)
    arm = int(0.35 * length_m * ppm) + 20
    for im in _both(shot):                                       # the stand is scenery
        cv2.line(im, (px - arm, gr), (px - arm, py), (60, 60, 64), 6, cv2.LINE_AA)
        cv2.line(im, (px - arm, py), (px, py), (60, 60, 64), 6, cv2.LINE_AA)
    th = math.radians(start_deg)
    L = length_m * ppm
    bx, by = px + L * math.sin(th), py + L * math.cos(th)
    cv2.line(shot["image"], (px, py), (int(bx), int(by)), (30, 30, 30), 2, cv2.LINE_AA)
    cv2.circle(shot["image"], (int(bx), int(by)), max(int(0.5 * bob_m * ppm), 8), CLOCK, -1, cv2.LINE_AA)
    shot["markers"]["pendulum"] = dict(pivot_px=(float(px), float(py)), length_px=float(L), length_m=float(length_m), start_rad=float(th),
                                       period_s=float(2 * math.pi * math.sqrt(length_m / G)), colour=list(CLOCK))
    return shot


def add_ramp(shot: dict, angle_deg: float, length_m: float = 3.0, x_share: float = 0.2) -> dict:
    """A straight ramp falling to the right from `x_share`, its foot on the ground. Scenery."""
    import cv2
    W, H = shot["size"]; ppm = shot["px_per_m"]; gr = shot["ground_row"]
    a = math.radians(angle_deg)
    x0 = W * x_share; y0 = gr - length_m * math.sin(a) * ppm
    x1 = x0 + length_m * math.cos(a) * ppm; y1 = gr
    pts = np.array([[x0, y0], [x1, y1], [x0, gr]], np.int32)
    for im in _both(shot):
        cv2.fillPoly(im, [pts], (118, 104, 92), cv2.LINE_AA)
    shot["markers"]["ramp"] = dict(top_px=(float(x0), float(y0)), foot_px=(float(x1), float(y1)), angle_deg=float(angle_deg), length_m=float(length_m))
    return shot


PLANK = (28, 96, 214)          # blue: the side of a plank that tilts (its top is the surface named in the prompt)


def add_plank(shot: dict, angle_deg: float, length_m: float = 3.0, foot_x_share: float = 0.86, thick_m: float = 0.10) -> dict:
    """A plank whose right end (the foot) rests on the ground at `foot_x_share`, rising to the left at
    `angle_deg`: a thin grey top face over a blue side, so the plank's line can be followed by colour
    while it tilts. The marker keeps the foot, the top end and the angle; a block put on it with
    add_block(on_ramp=True) sits on the top face."""
    import cv2
    W, H = shot["size"]; ppm = shot["px_per_m"]; gr = shot["ground_row"]
    a = math.radians(angle_deg)
    fx, fy = W * foot_x_share, float(gr)
    tx, ty = fx - length_m * math.cos(a) * ppm, fy - length_m * math.sin(a) * ppm
    nx, ny = math.sin(a), -math.cos(a)                     # out of the top face (the plank runs down to the right)
    t = thick_m * ppm
    side = np.array([[tx, ty], [fx, fy], [fx - nx * t, fy - ny * t], [tx - nx * t, ty - ny * t]], np.float64)
    top = np.array([[tx, ty], [fx, fy], [fx + nx * 0.25 * t, fy + ny * 0.25 * t], [tx + nx * 0.25 * t, ty + ny * 0.25 * t]], np.float64)
    # the side hangs below the top face: shift the whole plank up so its lowest corner is on the ground
    lift = max(side[:, 1].max() - gr, 0.0)
    side[:, 1] -= lift; top[:, 1] -= lift; fy -= lift; ty -= lift
    im = shot["image"]
    cv2.fillPoly(im, [side.astype(np.int32)], PLANK, cv2.LINE_AA)
    cv2.fillPoly(im, [top.astype(np.int32)], (128, 124, 118), cv2.LINE_AA)
    # the block sits on the top face measured from the top end, as on a ramp
    shot["markers"]["ramp"] = dict(top_px=(float(tx + nx * 0.25 * t), float(ty + ny * 0.25 * t)), foot_px=(float(fx), float(fy)), angle_deg=float(angle_deg),
                                   length_m=float(length_m))
    shot["markers"]["plank"] = dict(foot_px=(float(fx), float(fy)), top_px=(float(tx), float(ty)), angle_deg=float(angle_deg), length_m=float(length_m),
                                    colour=list(PLANK), thick_m=float(thick_m))
    return shot


def add_block(shot: dict, on_ramp: bool = True, side_m: float = 0.3, along_m: float = 0.25, colour=BALL, name: str = "block") -> dict:
    """A block resting on the ramp, `along_m` down from its top (or on the ground)."""
    import cv2
    ppm = shot["px_per_m"]; gr = shot["ground_row"]
    s = side_m * ppm
    if on_ramp:
        rp = shot["markers"]["ramp"]; a = math.radians(rp["angle_deg"])
        ux, uy = math.cos(a), math.sin(a)                         # down the slope (image y grows downward)
        nx, ny = math.sin(a), -math.cos(a)                        # out of the slope
        bx = rp["top_px"][0] + ux * along_m * ppm; by = rp["top_px"][1] + uy * along_m * ppm
        quad = np.array([[bx, by], [bx + ux * s, by + uy * s], [bx + ux * s + nx * s, by + uy * s + ny * s], [bx + nx * s, by + ny * s]], np.int32)
    else:
        W = shot["size"][0]; bx = 0.5 * W
        quad = np.array([[bx, gr], [bx + s, gr], [bx + s, gr - s], [bx, gr - s]], np.int32)
    cv2.fillPoly(shot["image"], [quad], colour, cv2.LINE_AA)
    c = quad.mean(axis=0)
    shot["markers"][name] = dict(centre_px=(float(c[0]), float(c[1])), side_m=float(side_m), colour=list(colour))
    return shot


def paste_asset(shot: dict, render: dict, ref_scale: float, x_share: float = 0.5, lift_m: float = 0.0, name: str = "asset") -> dict:
    """A render of a scene asset (clip.render_asset) at the shot's own scale, its base on the
    ground (or `lift_m` above it). The asset's mask is kept for the measurement."""
    import cv2
    W, H = shot["size"]; ppm = shot["px_per_m"]; gr = shot["ground_row"]
    src_ppm = render["px_per_unit"] / max(ref_scale, 1e-9)
    k = ppm / src_ppm
    ys, xs = np.nonzero(render["mask"])
    if len(xs) == 0:
        raise ValueError("the asset's render is empty")
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop = render["image"][y0:y1, x0:x1]; m = render["mask"][y0:y1, x0:x1].astype(np.uint8)
    w, h = max(int(round((x1 - x0) * k)), 2), max(int(round((y1 - y0) * k)), 2)
    crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    left = int(round(W * x_share - 0.5 * w)); top = int(round(gr - lift_m * ppm - h))
    X0, Y0 = max(left, 0), max(top, 0); X1, Y1 = min(left + w, W), min(top + h, H)
    sub = (slice(Y0 - top, Y1 - top), slice(X0 - left, X1 - left))
    region = shot["image"][Y0:Y1, X0:X1]
    region[m[sub]] = crop[sub][m[sub]]
    mask = np.zeros((H, W), bool); mask[Y0:Y1, X0:X1] = m[sub]
    shot["markers"][name] = dict(mask=mask, base_px=(float(W * x_share), float(gr - lift_m * ppm)), height_px=float(h), height_m=float(h / ppm),
                                 lift_m=float(lift_m))
    return shot
