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


def render_asset(path: Path, floating: bool = False, size: Optional[tuple[int, int]] = None, yaw_deg: float = 0.0,
                 object_share: float = OBJECT_SHARE, base_at: float = BASE_AT) -> dict:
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
    span_y = ext[1] / object_share
    span_x = span_y * W / H
    if ext[0] > 0.8 * span_x:                         # a wide object: fit its width instead
        span_x = ext[0] / 0.8; span_y = span_x * H / W
    cx = 0.5 * (lo[0] + hi[0]); cy = lo[1] + (0.5 - base_at) * span_y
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
    base_row = int(round(H - base_at * H))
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


CLOCK_RED = (214, 32, 38)


def add_clock(render: dict, ref_scale: float, period_s: float = 1.4) -> dict:
    """The render with a pendulum drawn beside the object: a red ball on a thin string from a
    small stand, held out at 25 degrees. Its length is real (the picture's own scale), so its
    period is known, T = 2 pi sqrt(L / g); a clip that keeps it physical gives the clip's
    time scale. Returns a copy of render with "clock" {pivot_px, length_px, length_m,
    period_s} and "ignore" (the region a sway measurement must leave out)."""
    import cv2
    W, H = render["size"]
    ppm = render["px_per_unit"] / max(ref_scale, 1e-9)            # px per metre
    L_m = 9.81 * (period_s / (2 * math.pi)) ** 2
    L_px = float(np.clip(L_m * ppm, 70.0, 0.36 * H))
    L_m = L_px / ppm
    img = render["image"].copy(); bg = render["background"].copy()
    cols = np.nonzero(render["mask"].any(axis=0))[0]
    right_room, left_room = W - 1 - cols.max(), cols.min()
    side = 1 if right_room >= left_room else -1
    px = int(cols.max() + 0.55 * right_room) if side > 0 else int(0.45 * left_room)
    base_row = int(render["base_px"][1])
    py = int(max(base_row - L_px - 0.10 * H, 0.08 * H))
    for im in (img, bg):                                          # the stand is scenery: in the background too
        cv2.line(im, (px - int(0.06 * W) * side, base_row), (px - int(0.06 * W) * side, py), (60, 60, 64), 5, cv2.LINE_AA)
        cv2.line(im, (px - int(0.06 * W) * side, py), (px, py), (60, 60, 64), 5, cv2.LINE_AA)
    th = math.radians(25.0) * side
    bx, by = int(px + L_px * math.sin(th)), int(py + L_px * math.cos(th))
    cv2.line(img, (px, py), (bx, by), (30, 30, 30), 2, cv2.LINE_AA)
    cv2.circle(img, (bx, by), max(int(0.016 * H), 9), CLOCK_RED, -1, cv2.LINE_AA)
    ignore = np.zeros((H, W), bool)
    x0, x1 = int(px - 1.25 * L_px - 0.08 * W), int(px + 1.25 * L_px + 0.08 * W)
    ignore[:, max(x0, 0): min(x1, W)] = True
    ignore &= ~cv2.dilate(render["mask"].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    out = dict(render, image=img, background=bg, ignore=ignore,
               clock=dict(pivot_px=(px, py), length_px=L_px, length_m=float(L_m), period_s=float(2 * math.pi * math.sqrt(L_m / 9.81)), start_rad=float(th)))
    return out


def measure_clock(video: Path, render: dict, fps: float = 24.0) -> dict:
    """The pendulum's own motion in the clip: its angle about the pivot per frame, the
    period, and whether it stayed a pendulum (ball present, string length steady, a clear
    single frequency, amplitude not growing). time_scale = clip period / real period
    (2 = the clip runs at half speed)."""
    import cv2
    ck = render["clock"]
    W, H = render["size"]
    frames = decode_rgb(video, (W, H))
    px, py = ck["pivot_px"]
    ang, rad, seen = [], [], 0
    for f in frames:
        r, g, b = (f[..., i].astype(np.int16) for i in range(3))
        red = (r > 140) & (r - g > 70) & (r - b > 60) & render["ignore"]
        ys, xs = np.nonzero(red)
        if len(xs) < 20:
            ang.append(np.nan); rad.append(np.nan); continue
        seen += 1
        cx, cy = float(xs.mean()), float(ys.mean())
        ang.append(math.atan2(cx - px, cy - py)); rad.append(math.hypot(cx - px, cy - py))
    ang = np.array(ang); rad = np.array(rad)
    out = dict(frames=int(len(frames)), ball_seen=round(seen / max(len(frames), 1), 3), real_period_s=round(ck["period_s"], 3), ok=False, why=None)
    if seen < 0.9 * len(frames):
        out["why"] = f"the ball is lost in {len(frames) - seen} of {len(frames)} frames"
        return out
    idx = np.arange(len(ang)); good = np.isfinite(ang)
    ang = np.interp(idx, idx[good], ang[good]); rad = np.interp(idx, idx[good], rad[good])
    f, share = dominant_frequency(ang, fps, band=(0.08, 6.0))
    out.update(freq_hz=round(f, 4), peak_share=round(share, 3), amp_rad=round(float(ang.std() * math.sqrt(2)), 4),
               length_ratio=[round(float(np.percentile(rad, 5) / ck["length_px"]), 3), round(float(np.percentile(rad, 95) / ck["length_px"]), 3)])
    n = len(ang) // 2
    first, second = float(ang[:n].std()), float(ang[n:].std())
    out["amp_second_over_first_half"] = round(second / max(first, 1e-9), 3)
    cycles = f * len(ang) / fps
    out["cycles"] = round(cycles, 2)
    if f <= 0 or ang.std() < math.radians(1.5):
        out["why"] = "the pendulum does not swing"
    elif cycles < 2.0:
        out["why"] = f"under two swings in the clip ({cycles:.1f})"
    elif share < 0.4:
        out["why"] = f"no single period (the peak holds {share:.0%} of the motion)"
    elif out["length_ratio"][0] < 0.8 or out["length_ratio"][1] > 1.2:
        out["why"] = f"the string's length changes x{out['length_ratio'][0]}-{out['length_ratio'][1]}"
    elif out["amp_second_over_first_half"] > 1.35:
        out["why"] = "the swing grows through the clip (nothing drives a real one)"
    else:
        out["ok"] = True
        out["time_scale"] = round((1.0 / f) / ck["period_s"], 3)
    if f > 0:
        out["time_scale_if_trusted"] = round((1.0 / f) / ck["period_s"], 3)
    return out


def contact_sheet(video: Path, count: int = 8, width: int = 384):
    """Frames sampled evenly through a clip, side by side in two rows, for a model to look at."""
    import cv2
    from PIL import Image
    fr = decode_rgb(video)
    if len(fr) == 0:
        return None
    pick = np.linspace(0, len(fr) - 1, count).round().astype(int)
    h = int(round(width * fr.shape[1] / fr.shape[2]))
    tiles = []
    for i in pick:
        t = cv2.resize(fr[i], (width, h), interpolation=cv2.INTER_AREA)
        cv2.putText(t, f"{i / 24.0:.1f} s", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2, cv2.LINE_AA)
        tiles.append(t)
    per = (count + 1) // 2
    rows = [np.concatenate(tiles[i: i + per], axis=1) for i in range(0, count, per)]
    if rows[-1].shape[1] < rows[0].shape[1]:
        rows[-1] = np.pad(rows[-1], ((0, 0), (0, rows[0].shape[1] - rows[-1].shape[1]), (0, 0)), constant_values=255)
    return Image.fromarray(np.concatenate(rows, axis=0))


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


def _until_cut(grey: np.ndarray, settle: int = 10) -> tuple[int, str, int]:
    """(end, why, start): the frames [start, end) are one shot of the object. The video
    model often repaints the backdrop over its first few frames (a new studio wall, soil at
    the foot) and then holds it: a jump inside the first `settle` frames moves the start
    past it instead of ending the clip. Unlike motion_priors.scene_frames this does not ask
    each frame to resemble frame 0: on a plain background a hard gust bends the object far
    from where it started, and the identity checks catch a clip that turns into something else."""
    import cv2
    small = np.stack([cv2.GaussianBlur(cv2.resize(f, (64, 64), interpolation=cv2.INTER_AREA), (0, 0), 1.0) for f in grey]).astype(np.float32)
    step = np.abs(np.diff(small, axis=0)).mean(axis=(1, 2))
    base = float(np.median(step)) + 1e-3
    start = 0
    for k in range(1, len(small)):
        if step[k - 1] > max(8.0 * base, 12.0):
            if k <= settle:
                start = k
                continue
            return k, f"cut at frame {k} (change x{step[k - 1] / base:.0f} the clip's median)", start
    return len(small), "whole clip", start


def _mask(frame: np.ndarray, render: dict, thresh: int = 34) -> np.ndarray:
    """The object's pixels above the ground line, against the frame's own backdrop: per
    row, the median colour of the columns well clear of the object. (The render's backdrop
    cannot be used: the video model often repaints it.)"""
    H, W = frame.shape[:2]
    clear = render.get("_clear")
    if clear is None:
        cols = np.nonzero(render["mask"].any(axis=0))[0]
        rows = np.nonzero(render["mask"].any(axis=1))[0]
        reach = int(0.45 * (rows.max() - rows.min() + 1))
        clear = np.ones(W, bool); clear[max(cols.min() - reach, 0): min(cols.max() + reach, W - 1) + 1] = False
        if render.get("ignore") is not None:
            clear &= ~render["ignore"].any(axis=0)
        if clear.sum() < 0.06 * W:                                  # a wide object: the frame's edges
            clear = np.zeros(W, bool); e = max(int(0.05 * W), 4); clear[:e] = True; clear[-e:] = True
        render["_clear"] = clear
    bg = np.median(frame[:, clear].astype(np.int16), axis=1)        # (H, 3)
    mk = np.abs(frame.astype(np.int16) - bg[:, None, :]).max(axis=2) > thresh
    ground = int(render["base_px"][1] - 0.02 * H)
    mk[ground:] = False
    return mk


def _rooted(out: dict, frames: np.ndarray, render: dict, fps: float, h_px: float, by: float) -> dict:
    """Sway of a rooted object from its silhouette: per height band, the horizontal centroid
    of the object's pixels in each frame (the background is plain and known, so this needs
    no tracked points and survives a crown of fluttering leaves). Tracked points, where
    they hold, give only the flutter about that."""
    H, W = frames.shape[1:3]
    ignore = render.get("ignore")
    edges = np.linspace(0.0, 1.0, BANDS + 1)
    xs_grid = np.arange(W, dtype=np.float32)[None, :]
    rows = []
    for i in range(BANDS):
        r1 = int(round(by - edges[i] * h_px))
        r0 = int(round(by - edges[i + 1] * h_px)) if i < BANDS - 1 else 0     # the top band takes what rises above
        rows.append((max(r0, 0), max(min(r1, H), 1)))
    # per row, the object's horizontal centroid; a band moves by the median over its rows of
    # how far each row's centroid went. (A band's own centroid jumps when a crown's lower
    # edge dips into the rows of the bare trunk; the median over rows does not.)
    rc = np.full((len(frames), H), np.nan, np.float32); cnt = np.zeros((len(frames), BANDS))
    for k, f in enumerate(frames):
        mk = _mask(f, render)
        if ignore is not None:
            mk &= ~ignore
        c = mk.sum(axis=1).astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            rc[k] = np.where(c >= 3, (mk * xs_grid).sum(axis=1) / np.maximum(c, 1.0), np.nan)
        for i, (r0, r1) in enumerate(rows):
            cnt[k, i] = float(c[r0:r1].sum())
    cx = np.full((len(frames), BANDS), np.nan)
    for i, (r0, r1) in enumerate(rows):
        ref = rc[0, r0:r1]
        if np.isfinite(ref).sum() < 4:
            continue
        diff = rc[:, r0:r1] - ref[None, :]
        valid = np.isfinite(diff)
        enough = valid.sum(axis=1) >= max(0.3 * np.isfinite(ref).sum(), 3)
        with np.errstate(all="ignore"):
            med = np.nanmedian(np.where(valid, diff, np.nan), axis=1)
        cx[:, i] = np.where(enough, med, np.nan)
    cx[0] = np.where(np.isfinite(cx[0]), 0.0, np.nan)
    bands, series = [], {}
    for i in range(BANDS):
        okf = np.isfinite(cx[:, i]) & (cnt[:, i] >= 0.3 * max(cnt[0, i], 1.0))
        if not np.isfinite(cx[0, i]) or okf.mean() < 0.8:
            bands.append(dict(band=i, points=int(cnt[0, i])))
            continue
        idx = np.arange(len(frames))
        dx = np.interp(idx, idx[okf], cx[okf, i]) - cx[0, i]
        frac = 0.5 * (edges[i] + edges[i + 1])
        ang = dx / max(frac * h_px, 1.0)
        f, share = dominant_frequency(ang, fps)
        series[i] = ang
        bands.append(dict(band=i, points=int(cnt[0, i]), height_frac=round(float(frac), 3), mean_rad=float(ang.mean()),
                          sway_rad=float(ang.std()), amp_rad=float(np.sqrt((ang ** 2).mean())), px_rms=float(dx.std()),
                          disp_px_rms=float(np.sqrt((dx ** 2).mean())), peak_px=float(np.abs(dx).max()), freq_hz=f, peak_share=round(share, 3)))
    have = [b for b in bands if "freq_hz" in b]
    if not have:
        out["reject"] = "no height band keeps its silhouette through the clip"
        return out
    top = have[-1]
    a = series[top["band"]]
    f = top["freq_hz"]
    t = np.arange(len(a)) / fps
    ref = np.exp(-2j * math.pi * f * t)
    ph_top = np.angle(((a - a.mean()) * np.hanning(len(a)) * ref).sum())
    for b in have:
        sr = series[b["band"]]
        b["phase_lag_rad"] = float(np.angle(np.exp(1j * (ph_top - np.angle(((sr - sr.mean()) * np.hanning(len(sr)) * ref).sum())))))
    # flutter, from whatever points hold
    d = frac_pts = None
    try:
        tracks, alive = track(frames, render["mask"])
        out["points"] = int(tracks.shape[1]); out["survive"] = round(float(alive[-1].mean()) if tracks.shape[1] else 0.0, 3)
        good = alive[-1]
        if good.sum() >= 6:
            tr = tracks[:, good]
            d = tr - tr[0][None]
            frac_pts = np.clip((by - tr[0][:, 1]) / h_px, 0.0, 1.2)
    except Exception:  # noqa: BLE001
        out["points"], out["survive"] = 0, 0.0
    out["method"] = "silhouette centroid per height band"
    out["shape"] = _shape(bands, series, d, frac_pts, top, a, fps)
    out["bands"] = bands
    out["top"] = dict(band=top["band"], mean_rad=top["mean_rad"], sway_rad=top["sway_rad"], amp_rad=top["amp_rad"],
                      freq_hz=f, peak_share=top["peak_share"], px_rms=top["px_rms"], peak_rad=float(np.abs(a).max()))
    out["decay"] = _decay(a, fps, f)
    if out["decay"] and out["decay"].get("damping_ratio"):
        out["shape"]["cycles_to_half"] = round(float(math.log(2.0) / (2 * math.pi * out["decay"]["damping_ratio"])), 2)
    out["resolution_hz"] = round(fps / len(a), 3)
    out["series"] = dict(top_rad=[round(float(x), 5) for x in a])
    if top["px_rms"] < 0.3:
        out["reject"] = f"nothing moves in the clip (top sways {top['px_rms']:.2f} px)"
    elif f * len(a) / fps < 2.5:
        out["notes"].append(f"under 2.5 cycles of the {f:.2f} Hz sway fit in the clip: no frequency read from it")
        out["top"]["freq_unclear"] = True
    elif top["peak_share"] < 0.25:
        out["notes"].append(f"no clear sway frequency (the peak holds {top['peak_share']:.0%} of the motion)")
        out["top"]["freq_unclear"] = True
    return out


def _shape(bands: list, series: dict, d: np.ndarray, frac: np.ndarray, top: dict, a: np.ndarray, fps: float) -> dict:
    """What the clip says that does not depend on how fast it plays or how hard its wind
    blows: where along the height the bending happens, how much is flutter, whether the
    object moves as one piece, and how many swings a disturbance lasts.

    mode_exponent  displacement ~ height^p over the bands. 1 = the whole thing tilts about
                   its base (all the bending at the foot); 2 = an even beam; above 2.5 = a
                   stiff stem with a whippy top.
    flutter_ratio  the points' own motion about their band's median, over the top band's sway
    coherence      correlation of each lower band's sway with the top's (1 = one piece)
    sway_over_lean unsteady part over the mean lean (how gusty the response is)
    """
    out: dict = {}
    have = [b for b in bands if b.get("disp_px_rms") and b.get("height_frac", 0) >= 0.15]
    if len(have) >= 3 and max(b["disp_px_rms"] for b in have) >= 0.5:
        x = np.log([b["height_frac"] for b in have]); y = np.log([max(b["disp_px_rms"], 1e-3) for b in have])
        p, c = np.polyfit(x, y, 1)
        fitv = np.polyval([p, c], x)
        out["mode_exponent"] = round(float(p), 3)
        out["mode_r2"] = round(float(1 - ((y - fitv) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-9)), 3)
        out["mode_bands"] = len(have)
    upper = (frac >= 0.6) if frac is not None else np.zeros(0, bool)
    if d is not None and upper.sum() >= 6 and top.get("px_rms", 0) > 0.2:
        res = d[:, upper, 0] - np.median(d[:, upper, 0], axis=1, keepdims=True)
        out["flutter_ratio"] = round(float(np.median(res.std(axis=0)) / max(top["px_rms"], 1e-6)), 3)
    cors = []
    for b in bands:
        s = series.get(b["band"])
        if s is not None and b["band"] != top["band"] and np.std(s) > 1e-9 and np.std(a) > 1e-9:
            cors.append(float(np.corrcoef(s, a)[0, 1]))
    if cors:
        out["coherence"] = round(float(np.mean(cors)), 3)
    if abs(top.get("mean_rad", 0.0)) > 1e-5:
        out["sway_over_lean"] = round(float(top["sway_rad"] / abs(top["mean_rad"])), 3)
    return out


def measure(video: Path, render: dict, fps: float = 24.0, floating: bool = False) -> dict:
    """Read one clip. Angles are from the base: horizontal displacement over height above
    the base, radians, positive to the right of the picture."""
    import cv2
    W, H = render["size"]
    frames = decode_rgb(video, (W, H))
    out: dict = dict(video=str(video), frames=int(len(frames)), fps=fps, reject=None, notes=[])
    if len(frames) < 24:
        out["reject"] = "clip shorter than a second"
        return out
    grey = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames])
    n, why, start = _until_cut(grey)
    if n < len(frames) or start:
        out["notes"].append(f"used frames {start}-{n} of {len(frames)}: {why}" + ("; the clip repaints its backdrop over the first frames" if start else ""))
    if n - start < 2 * fps:
        out["reject"] = f"the clip leaves the asset after {n} frames ({why})"
        return out
    frames = frames[start:n]
    out["frames_used"] = [int(start), int(n)]
    mask0 = render["mask"]
    bx, by = render["base_px"]
    ys, xs = np.nonzero(mask0)
    top_row = float(ys.min()); h_px = max(by - top_row, 8.0) if not floating else max(float(ys.max()) - top_row, 8.0)
    # identity: silhouette area and height against frame 0, and scenery the model added
    areas, heights, added = [], [], []
    if not floating:
        m_first = _mask(frames[0], render)
        if render.get("ignore") is not None:
            m_first &= ~render["ignore"]
        a0 = float(m_first.sum())
        rows0 = np.nonzero(m_first.any(axis=1))[0]
        span0 = float(rows0.max() - rows0.min()) if len(rows0) else 1.0
    else:
        a0 = float(mask0.sum()); span0 = float(ys.max() - ys.min())
    far = cv2.dilate(mask0.astype(np.uint8), np.ones((1, 1), np.uint8), iterations=1)
    far = cv2.dilate(far, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(0.35 * h_px) | 1, int(0.35 * h_px) | 1))) == 0
    ignore = render.get("ignore")
    if ignore is not None:
        far = far & ~ignore
    for k in range(0, len(frames), 4):
        mk = _object_mask(frames[k], render["background"]) if floating else _mask(frames[k], render)
        if ignore is not None:
            mk = mk & ~ignore
        if floating and render.get("water_row") is not None:
            mk[render["water_row"]:] = False
        areas.append(mk.sum() / max(a0, 1.0))
        rows = np.nonzero(mk.any(axis=1))[0]
        heights.append((rows.max() - rows.min()) / max(span0, 1.0) if len(rows) else 0.0)
        far_k = far.copy()
        if floating and render.get("water_row") is not None:
            far_k[render["water_row"]:] = False            # water may ripple
        added.append(float((mk & far_k).sum()) / max(float(far_k.sum()), 1.0))
    out["identity"] = dict(area_ratio=[round(float(min(areas)), 3), round(float(max(areas)), 3)],
                           height_ratio=[round(float(min(heights)), 3), round(float(max(heights)), 3)],
                           scenery_added=round(float(max(added)), 4))
    if not floating:
        if min(areas) < 0.55 or max(areas) > 1.8:
            out["reject"] = f"the object's silhouette changes area x{min(areas):.2f}-{max(areas):.2f}: it changes shape or identity"
        elif max(heights) > 1.3 or min(heights) < 0.7:
            out["reject"] = f"the object's height changes x{min(heights):.2f}-{max(heights):.2f}"
        elif max(added) > 0.12:
            out["reject"] = f"the video adds scenery around the object ({max(added):.0%} of the empty background)"
        if out["reject"]:
            return out
        return _rooted(out, frames, render, fps, h_px, by)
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
                          px_rms=float(np.median(d[:, sel, 0], axis=1).std()),
                          disp_px_rms=float(np.sqrt((np.median(d[:, sel, 0], axis=1) ** 2).mean())), freq_hz=f, peak_share=round(share, 3)))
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
    out["shape"] = _shape(bands, series, d, frac, top, a, fps)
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
