"""The clip a dynamics fit reads: a clean render of one asset to start the video from,
and the measurement of how the object moves in the video that comes back.

render_asset   one asset alone, side on, orthographic, on a plain studio ground (or flat
               water for something that floats), with its mask and the pixel scale
measure        points on the object tracked through the clip (pyramidal Lucas-Kanade with a
               forward-backward check; no learned tracker is installed offline), then per
               height band: mean lean, sway, dominant frequency, phase lag below the top,
               and the decay after a gust. Says when the clip cannot be trusted and why.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional

import numpy as np

from pipeline.dynamics.skeleton import dominant_frequency

SKY = (206, 214, 222)
GROUND = (150, 150, 144)
WATER = (78, 104, 124)
OBJECT_SHARE = 0.60          # of the image height
BASE_AT = 0.14               # object's base above the bottom edge, as a share of height
BANDS = 5


def load_asset(path: Path):
    """(vertices (N,3) in the GLB's units with +Y up and the base at y=0, faces, trimesh scene)."""
    import trimesh
    sc = trimesh.load(str(path), force="scene", process=False)
    tm = sc.to_geometry() if hasattr(sc, "to_geometry") else sc.dump(concatenate=True)
    v = np.asarray(tm.vertices, np.float64).copy()
    return v, np.asarray(tm.faces), sc


def render_asset(path: Path, floating: bool = False, size: Optional[tuple[int, int]] = None, yaw_deg: float = 0.0) -> dict:
    """Render the asset alone. Returns {"image" uint8 (H,W,3), "mask" bool (H,W), "background"
    uint8 (H,W,3), "px_per_unit", "base_px" (x, y of the base centre), "height_units"}."""
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    import pyrender
    import trimesh
    v, _, sc = load_asset(path)
    lo, hi = v.min(axis=0), v.max(axis=0)
    ext = hi - lo
    if yaw_deg == 0.0 and ext[2] > 1.25 * ext[0]:
        yaw_deg = 90.0                                # show the long side
        c = 0.5 * (lo + hi)
        v = np.c_[c[0] + (v[:, 2] - c[2]), v[:, 1], c[2] - (v[:, 0] - c[0])]
        lo, hi = v.min(axis=0), v.max(axis=0); ext = hi - lo
    if size is None:
        size = (1024, 640) if ext[0] > 1.6 * ext[1] or floating else (768, 768)
    W, H = size
    span_y = ext[1] / OBJECT_SHARE
    span_x = span_y * W / H
    if ext[0] > 0.8 * span_x:                         # a wide object: fit its width instead
        span_x = ext[0] / 0.8; span_y = span_x * H / W
    cx = 0.5 * (lo[0] + hi[0]); cy = lo[1] + (0.5 - BASE_AT) * span_y
    scene = pyrender.Scene(bg_color=[0, 0, 0, 0], ambient_light=[0.55, 0.55, 0.55])
    rot = trimesh.transformations.rotation_matrix(math.radians(yaw_deg), [0, 1, 0], [cx, 0, 0.5 * (lo[2] + hi[2])])
    psc = pyrender.Scene.from_trimesh_scene(sc)
    for node in list(psc.mesh_nodes):
        scene.add(node.mesh, pose=rot @ psc.get_pose(node))
    cam = pyrender.OrthographicCamera(xmag=0.5 * span_x, ymag=0.5 * span_y, znear=0.01, zfar=10 * max(ext.max(), 1.0) + 100)
    pose = np.eye(4); pose[:3, 3] = [cx, cy, hi[2] + 5 * max(ext.max(), 1.0)]
    scene.add(cam, pose=pose)
    lp = np.eye(4); lp[:3, :3] = trimesh.transformations.euler_matrix(math.radians(-35), math.radians(25), 0)[:3, :3]
    scene.add(pyrender.DirectionalLight(intensity=3.0), pose=lp)
    r = pyrender.OffscreenRenderer(W, H)
    try:
        rgba, _ = r.render(scene, flags=pyrender.RenderFlags.RGBA | pyrender.RenderFlags.SKIP_CULL_FACES)
    finally:
        r.delete()
    alpha = rgba[..., 3:4].astype(np.float32) / 255.0
    bg = np.empty((H, W, 3), np.uint8); bg[:] = SKY
    ppu = H / span_y
    base_row = int(round(H - BASE_AT * H))
    if floating:
        water_row = int(round(base_row - 0.18 * ext[1] * ppu))      # the hull sits 18% of its height in the water
        bg[water_row:] = WATER
    else:
        bg[base_row:] = GROUND
    img = (rgba[..., :3].astype(np.float32) * alpha + bg.astype(np.float32) * (1 - alpha)).astype(np.uint8)
    mask = alpha[..., 0] > 0.5
    if floating:
        sub = np.zeros_like(mask); sub[water_row:] = True
        img[sub & mask] = (0.45 * img[sub & mask] + 0.55 * np.array(WATER)).astype(np.uint8)
        mask = mask & ~sub
    return dict(image=img, mask=mask, background=bg, px_per_unit=float(ppu),
                base_px=(float(W / 2), float(base_row)), height_units=float(ext[1]), size=(W, H), yaw_deg=float(yaw_deg), centre_x_units=float(cx), base_y_units=float(lo[1]),
                water_row=(water_row if floating else None))


def decode_rgb(path: Path, size: Optional[tuple[int, int]] = None) -> np.ndarray:
    import av
    import cv2
    out = []
    with av.open(str(path)) as c:
        for f in c.decode(video=0):
            im = f.to_ndarray(format="rgb24")
            if size and (im.shape[1], im.shape[0]) != tuple(size):
                im = cv2.resize(im, tuple(size), interpolation=cv2.INTER_AREA)
            out.append(im)
    return np.stack(out) if out else np.zeros((0, 1, 1, 3), np.uint8)


def track(frames_rgb: np.ndarray, mask0: np.ndarray, max_points: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """(tracks (T, P, 2) px, alive (T, P) bool). A point that fails the forward-backward
    check once is dead from then on."""
    import cv2
    grey = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames_rgb]
    m = cv2.erode(mask0.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))
    p0 = cv2.goodFeaturesToTrack(grey[0], maxCorners=max_points, qualityLevel=0.01, minDistance=5, mask=m, blockSize=5)
    if p0 is None or len(p0) < 8:
        ys, xs = np.nonzero(m)
        if len(xs) < 8:
            return np.zeros((len(grey), 0, 2), np.float32), np.zeros((len(grey), 0), bool)
        sel = np.random.default_rng(0).choice(len(xs), min(max_points, len(xs)), replace=False)
        p0 = np.c_[xs[sel], ys[sel]].astype(np.float32).reshape(-1, 1, 2)
    P = len(p0)
    tracks = np.zeros((len(grey), P, 2), np.float32); alive = np.zeros((len(grey), P), bool)
    tracks[0] = p0[:, 0]; alive[0] = True
    lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
    cur = p0.copy(); ok = np.ones(P, bool)
    for k in range(1, len(grey)):
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(grey[k - 1], grey[k], cur, None, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(grey[k], grey[k - 1], nxt, None, **lk)
        fb = np.linalg.norm((back - cur)[:, 0], axis=1)
        ok = ok & (st[:, 0] == 1) & (st2[:, 0] == 1) & (fb < 1.0)
        cur = nxt
        tracks[k] = cur[:, 0]; alive[k] = ok
    return tracks, alive


def _object_mask(frame: np.ndarray, background: np.ndarray, thresh: int = 34) -> np.ndarray:
    return np.abs(frame.astype(np.int16) - background.astype(np.int16)).max(axis=2) > thresh


def _decay(a: np.ndarray, fps: float, f: float) -> Optional[dict]:
    """Damping ratio from the ring-down after the largest excursion: the log decrement of
    successive peaks of |a - its final level|. None when there are not three peaks falling."""
    if f <= 0 or len(a) < 24:
        return None
    k0 = int(np.argmax(np.abs(a - np.median(a[-max(len(a) // 6, 6):]))))
    tail = a[k0:] - np.median(a[-max(len(a) // 6, 6):])
    if len(tail) < 1.5 * fps / f:
        return None
    mag = np.abs(tail)
    pk = [i for i in range(1, len(mag) - 1) if mag[i] >= mag[i - 1] and mag[i] > mag[i + 1] and mag[i] > 0.05 * mag[0]]
    pk = [0] + [i for i in pk if i > 0.25 * fps / f]
    keep = [pk[0]]
    for i in pk[1:]:
        if i - keep[-1] >= 0.3 * fps / f:
            keep.append(i)
    if len(keep) < 3:
        return None
    t = np.array(keep) / fps; y = np.log(mag[keep] + 1e-9)
    slope, _ = np.polyfit(t, y, 1)
    if slope >= 0:
        return dict(damping_ratio=None, note="no decay after the largest excursion (the clip keeps driving it)")
    zeta = -slope / (2 * math.pi * f)
    fit = np.polyval([slope, _], t)
    r2 = 1 - ((y - fit) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9)
    return dict(damping_ratio=float(zeta), decay_per_s=float(-slope), peaks=len(keep), r2=float(r2), from_frame=k0)


def measure(video: Path, render: dict, fps: float = 24.0, floating: bool = False) -> dict:
    """Read one clip. Angles are from the base: horizontal displacement over height above
    the base, radians, positive to the right of the picture."""
    from pipeline.motion_priors.plant_motion import scene_frames
    import cv2
    W, H = render["size"]
    frames = decode_rgb(video, (W, H))
    out: dict = dict(video=str(video), frames=int(len(frames)), fps=fps, reject=None, notes=[])
    if len(frames) < 24:
        out["reject"] = "clip shorter than a second"
        return out
    grey = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames])
    n, why = scene_frames(grey)
    if n < len(frames):
        out["notes"].append(f"used the first {n} of {len(frames)} frames: {why}")
    if n < 2 * fps:
        out["reject"] = f"the clip leaves the asset after {n} frames ({why})"
        return out
    frames = frames[:n]
    mask0 = render["mask"]
    bx, by = render["base_px"]
    ys, xs = np.nonzero(mask0)
    top_row = float(ys.min()); h_px = max(by - top_row, 8.0) if not floating else max(float(ys.max()) - top_row, 8.0)
    # identity: silhouette area and height against frame 0, and scenery the model added
    areas, heights, added = [], [], []
    a0 = float(mask0.sum())
    far = cv2.dilate(mask0.astype(np.uint8), np.ones((1, 1), np.uint8), iterations=1)
    far = cv2.dilate(far, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.35 * h_px) | 1, int(0.35 * h_px) | 1))) == 0
    for k in range(0, len(frames), 4):
        mk = _object_mask(frames[k], render["background"])
        if floating and render.get("water_row") is not None:
            mk[render["water_row"]:] = False
        areas.append(mk.sum() / max(a0, 1.0))
        rows = np.nonzero(mk.any(axis=1))[0]
        heights.append((rows.max() - rows.min()) / max(float(ys.max() - ys.min()), 1.0) if len(rows) else 0.0)
        far_k = far.copy()
        if floating and render.get("water_row") is not None:
            far_k[render["water_row"]:] = False            # water may ripple
        added.append(float((mk & far_k).sum()) / max(float(far_k.sum()), 1.0))
    out["identity"] = dict(area_ratio=[round(float(min(areas)), 3), round(float(max(areas)), 3)],
                           height_ratio=[round(float(min(heights)), 3), round(float(max(heights)), 3)],
                           scenery_added=round(float(max(added)), 4))
    tracks, alive = track(frames, mask0)
    P = tracks.shape[1]
    surv = float(alive[-1].mean()) if P else 0.0
    out["points"] = int(P); out["survive"] = round(surv, 3)
    if min(areas) < 0.55 or max(areas) > 1.8:
        out["reject"] = f"the object's silhouette changes area x{min(areas):.2f}-{max(areas):.2f}: it changes shape or identity"
    elif max(heights) > 1.3 or min(heights) < 0.7:
        out["reject"] = f"the object's height changes x{min(heights):.2f}-{max(heights):.2f}"
    elif max(added) > 0.12:
        out["reject"] = f"the video adds scenery around the object ({max(added):.0%} of the empty background)"
    elif P < 12 or surv < 0.3:
        out["reject"] = f"too few points hold through the clip ({int(surv * P)} of {P})"
    if out["reject"]:
        return out
    good = alive[-1]
    tr = tracks[:, good]                                        # (T, G, 2)
    d = tr - tr[0][None]
    frac = np.clip((by - tr[0][:, 1]) / h_px, 0.0, 1.2) if not floating else np.clip((tr[0][:, 1] - top_row) / h_px, 0, 1)
    if floating:
        # heave: the median vertical motion; roll: the rotation that best explains the field
        heave_px = np.median(d[..., 1], axis=1)
        c0 = tr[0].mean(axis=0); r0 = tr[0] - c0
        roll = np.array([float(np.sum(r0[:, 0] * (tr[k][:, 1] - tr[k].mean(axis=0)[1] - r0[:, 1]) - r0[:, 1] * (tr[k][:, 0] - tr[k].mean(axis=0)[0] - r0[:, 0])) / max(np.sum(r0 ** 2), 1e-9)) for k in range(len(tr))])
        hf, hs = dominant_frequency(heave_px, fps); rf, rs = dominant_frequency(roll, fps)
        units = heave_px / render["px_per_unit"]
        out["heave"] = dict(rms_units=float(np.std(units)), freq_hz=hf, peak_share=round(hs, 3), decay=_decay(units, fps, hf))
        out["roll"] = dict(rms_rad=float(np.std(roll)), freq_hz=rf, peak_share=round(rs, 3), decay=_decay(roll, fps, rf))
        drift = float(np.median(d[-1, :, 0])) / render["px_per_unit"]
        out["drift_units"] = drift
        if np.std(heave_px) < 0.25 and np.std(roll) < 0.002:
            out["reject"] = "nothing moves in the clip (under a quarter of a pixel)"
        out["series"] = dict(heave_units=[round(float(x), 5) for x in units], roll_rad=[round(float(x), 5) for x in roll])
        return out
    base = frac < 0.1
    if base.sum() >= 5:
        cam = np.median(d[:, base], axis=1)                     # what the rooted base does is the camera's
        out["camera_px_rms"] = round(float(np.sqrt((cam ** 2).sum(axis=1).mean())), 3)
        d = d - cam[:, None, :]
    bands = []
    edges = np.linspace(0.0, 1.0, BANDS + 1)
    series = {}
    for i in range(BANDS):
        sel = (frac >= edges[i]) & (frac < edges[i + 1] + (1e-6 if i == BANDS - 1 else 0) + (0.25 if i == BANDS - 1 else 0))
        if sel.sum() < 4:
            bands.append(dict(band=i, points=int(sel.sum())))
            continue
        hmid = float(np.median(frac[sel])) * h_px
        ang = np.median(d[:, sel, 0], axis=1) / max(hmid, 1.0)
        f, share = dominant_frequency(ang, fps)
        series[i] = ang
        bands.append(dict(band=i, points=int(sel.sum()), height_frac=round(float(np.median(frac[sel])), 3),
                          mean_rad=float(ang.mean()), sway_rad=float(ang.std()), amp_rad=float(np.sqrt((ang ** 2).mean())),
                          px_rms=float(np.median(d[:, sel, 0], axis=1).std()), freq_hz=f, peak_share=round(share, 3)))
    have = [b for b in bands if "freq_hz" in b]
    if not have:
        out["reject"] = "no height band holds four points"
        return out
    top = have[-1]
    a = series[top["band"]]
    f = top["freq_hz"]
    # phase of each band behind the top, at the top's frequency
    t = np.arange(len(a)) / fps
    ref = np.exp(-2j * math.pi * f * t)
    ph_top = np.angle(((a - a.mean()) * np.hanning(len(a)) * ref).sum())
    for b in have:
        s = series[b["band"]]
        b["phase_lag_rad"] = float(np.angle(np.exp(1j * (ph_top - np.angle(((s - s.mean()) * np.hanning(len(s)) * ref).sum())))))
    out["bands"] = bands
    out["top"] = dict(band=top["band"], mean_rad=top["mean_rad"], sway_rad=top["sway_rad"], amp_rad=top["amp_rad"],
                      freq_hz=f, peak_share=top["peak_share"], px_rms=top["px_rms"])
    out["decay"] = _decay(a, fps, f)
    out["resolution_hz"] = round(fps / len(a), 3)
    out["series"] = dict(top_rad=[round(float(x), 5) for x in a])
    if top["px_rms"] < 0.3:
        out["reject"] = f"nothing moves in the clip (top sways {top['px_rms']:.2f} px)"
    elif f * len(a) / fps < 2.5:
        # one or two slow swings in the whole clip is a drift, not a frequency: generated
        # clips move in slow motion (a 3 m fir at 0.2 Hz, which is a 30 m tree's sway)
        out["notes"].append(f"under 2.5 cycles of the {f:.2f} Hz sway fit in the clip: frequency taken from the prior")
        out["top"]["freq_unclear"] = True
    elif top["peak_share"] < 0.25:
        out["notes"].append(f"no clear sway frequency (the peak holds {top['peak_share']:.0%} of the motion): frequency taken from the prior")
        out["top"]["freq_unclear"] = True
    return out
