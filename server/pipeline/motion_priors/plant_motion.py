"""Plant motion priors from the generated video: how far, how fast and how much in
step the photographed plants sway, with a confidence, or nothing when the video
does not show it.

The first reading (scratch/r3/motion/learn_motion.py) measured each vegetation
patch's flow against the ring of background around it, high-passed by a 1.5 s
running mean, and called the result sway. On all three scenes that was the noise:
Paris's vegetation "swayed" 3.1 px against 4.3 px for the quay and the bridge that
do not move, Rainier 0.053 against 0.043; the running mean put a peak near
0.55-0.73 Hz in every patch whatever moved; and it read the whole clip, though
Paris's generated video leaves the panorama for another shot (a tripod on a river
bank) after about two seconds.

Here the same question is asked as a test against a measured null:

1. The scene's own frames only: the clip up to its first cut, or to where it no
   longer looks like its first frame (generated clips drift and cut).
2. Flow between frames, less the camera's: per patch, the median of the static
   patches (terrain, ground, built, road, trail, snow) around it, else an affine
   fit to all of them. What is left on a static patch is the video's own wobble:
   the noise every plant measurement carries.
3. Per patch a displacement track (the residual flow summed), its slow drift
   taken out by a quadratic in time, and its power spectrum (Welch, 0.15-4 Hz).
   The static patches' spectra are the null. A vegetation patch moves when its
   band power is above the 95th percentile of the static patches'; under the null
   one in twenty would.
4. Per kind of plant cover (canopy: the forest region; meadow: the vegetation
   region): the share of patches that move, the power above the null (the median
   vegetation spectrum less the median static one) as an RMS sway in pixels, in
   radians and, through the calibrated depth, in metres; the frequency where that
   excess peaks; the correlation of neighbouring patches' tracks (a gust moves a
   stand together, noise does not); and the same numbers on each half of the clip
   and on each half of the patches, whose agreement is the stability.
5. A confidence in 0-1 from all of that. Scene Motion uses a prior only above
   0.5, blends it with its wind model by the confidence, and keeps the wind model
   below.

Reads:  the generated video, the panorama's region type map, its metric depth
Writes: a dict (see measure); nothing on disk
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import numpy as np

# Panorama region types (panorama_region_result.RegionType).
SKY, WATER, TERRAIN, GROUND, VEGETATION, BUILT, OTHER, ROAD, TRAIL, FOREST, SNOW = range(11)
STATIC = (TERRAIN, GROUND, BUILT, ROAD, TRAIL, SNOW)
COVERS = {"canopy": (FOREST,), "meadow": (VEGETATION,)}

BAND_HZ = (0.15, 4.0)


def decode(path: Path, width: int, height: int) -> np.ndarray:
    """The clip as grey frames (T, height, width) uint8."""
    import av
    import cv2
    frames = []
    with av.open(str(path)) as c:
        for f in c.decode(video=0):
            im = cv2.resize(f.to_ndarray(format="gray"), (width, height), interpolation=cv2.INTER_AREA)
            frames.append(im)
    return np.stack(frames) if frames else np.zeros((0, height, width), np.uint8)


def scene_frames(frames: np.ndarray, min_corr: float = 0.6) -> tuple[int, str]:
    """How many leading frames are still the photographed scene: up to the first cut
    (a frame-to-frame change far above the clip's usual) or the first frame whose
    layout no longer correlates with frame 0. Returns (count, why it stopped)."""
    import cv2
    small = np.stack([cv2.resize(f, (64, 32), interpolation=cv2.INTER_AREA) for f in frames]).astype(np.float32)
    small = np.stack([cv2.GaussianBlur(s, (0, 0), 1.0) for s in small])
    n = len(small)
    if n < 2:
        return n, "too short"
    step = np.abs(np.diff(small, axis=0)).mean(axis=(1, 2))
    base = float(np.median(step)) + 1e-3
    a = (small[0] - small[0].mean()) / (small[0].std() + 1e-6)
    for k in range(1, n):
        if step[k - 1] > max(8.0 * base, 12.0):
            return k, f"cut at frame {k} (change x{step[k - 1] / base:.0f} the clip's median)"
        b = (small[k] - small[k].mean()) / (small[k].std() + 1e-6)
        if float((a * b).mean()) < min_corr:
            return k, f"layout correlation with frame 0 below {min_corr} at frame {k}"
    return n, "whole clip"


def _blocks(a: np.ndarray, p: int) -> np.ndarray:
    """(H, W, ...) -> (H//p, W//p, p*p, ...) blocks."""
    H, W = a.shape[:2]
    h, w = H // p, W // p
    a = a[: h * p, : w * p]
    rest = a.shape[2:]
    return a.reshape(h, p, w, p, *rest).swapaxes(1, 2).reshape(h, w, p * p, *rest)


def _patch_tracks(frames: np.ndarray, static: np.ndarray, p: int, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Per patch and frame step, the patch's median flow less the camera's (the
    static patches within `radius` patches, else an affine fit to them all), and
    the static patches' own residual the same way (themselves excluded).
    Returns (residual (h, w, T-1, 2), used (h, w) bool for static)."""
    import cv2
    T, H, W = frames.shape
    h, w = H // p, W // p
    ys, xs = np.mgrid[0:h, 0:w]
    centres = np.stack([(xs + 0.5) * p, (ys + 0.5) * p], -1).reshape(-1, 2).astype(np.float64)
    st = static.reshape(-1)
    st_idx = np.flatnonzero(st)
    # For every patch, the static patches near it (not itself).
    near = []
    if len(st_idx):
        sc = centres[st_idx]
        for i, c in enumerate(centres):
            d = np.hypot(*(sc - c).T) / p
            sel = st_idx[(d <= radius) & (st_idx != i)]
            near.append(sel)
    else:
        near = [np.zeros(0, int)] * len(centres)
    A = np.c_[centres, np.ones(len(centres))]
    out = np.zeros((h * w, T - 1, 2), np.float32)
    for k in range(T - 1):
        flow = cv2.calcOpticalFlowFarneback(frames[k], frames[k + 1], None, 0.5, 4, 15, 3, 5, 1.2, 0)
        med = np.median(_blocks(flow, p), axis=2).reshape(-1, 2)          # (h*w, 2)
        if len(st_idx) >= 6:
            # Affine camera motion from the static patches, two reweighted passes.
            wts = np.ones(len(st_idx))
            for _ in range(2):
                sw = np.sqrt(wts)[:, None]
                coef, *_ = np.linalg.lstsq(A[st_idx] * sw, med[st_idx] * sw, rcond=None)
                r = np.hypot(*(med[st_idx] - A[st_idx] @ coef).T)
                s = 1.4826 * np.median(r) + 1e-6
                wts = 1.0 / np.maximum(1.0, r / (2.0 * s))
            glob = A @ coef
        else:
            glob = np.zeros_like(med)
        ref = glob.copy()
        for i, sel in enumerate(near):
            if len(sel) >= 3:
                ref[i] = np.median(med[sel], axis=0)
        out[:, k] = med - ref
    return out.reshape(h, w, T - 1, 2), static


def _spectra(tracks: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Displacement tracks (n, T, 2) of residual flow per step -> (freqs, PSD (n, F)):
    the summed track with a quadratic drift removed, Welch over both axes."""
    from scipy.signal import welch
    disp = np.cumsum(tracks, axis=1)
    n, T, _ = disp.shape
    t = np.arange(T, dtype=np.float64)
    V = np.c_[np.ones(T), t, t * t]
    pinv = np.linalg.pinv(V)
    disp = disp - np.einsum("tk,nkc->ntc", V, np.einsum("kt,ntc->nkc", pinv, disp))
    seg = int(min(T, max(48, round(4.0 * fps))))
    f, pxx = welch(disp, fs=fps, nperseg=seg, noverlap=seg // 2, nfft=max(256, seg), axis=1, detrend=False)
    return f, pxx.sum(axis=2)                                             # (F,), (n, F)


def _summary(f: np.ndarray, veg: np.ndarray, null: np.ndarray) -> dict:
    band = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
    df = float(f[1] - f[0])
    v, z = np.median(veg, axis=0), np.median(null, axis=0)
    excess = np.clip(v - z, 0.0, None) * band
    pv, pz = float(v[band].sum() * df), float(z[band].sum() * df)
    out = {"rms_px": round(math.sqrt(float(excess.sum()) * df), 4), "noise_rms_px": round(math.sqrt(pz), 4),
           "snr": round(pv / max(pz, 1e-12), 3)}
    if excess.sum() > 0:
        i = int(np.argmax(excess))
        if 0 < i < len(f) - 1 and excess[i - 1] > 0 and excess[i + 1] > 0:
            a, b, c = np.log(excess[i - 1:i + 2] + 1e-12)
            shift = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
            fpk = float(f[i] + np.clip(shift, -1, 1) * df)
        else:
            fpk = float(f[i])
        out["peak_hz"] = round(fpk, 3)
        out["centroid_hz"] = round(float((f * excess).sum() / excess.sum()), 3)
        out["peak_share"] = round(float(excess[max(i - 2, 0):i + 3].sum() / excess.sum()), 3)
    return out


def _agree(a: Optional[float], b: Optional[float]) -> float:
    if a is None or b is None or (a + b) <= 0:
        return 0.0
    return float(1.0 - abs(a - b) / (a + b))


def measure(frames: np.ndarray, type_map: np.ndarray, depth_m: Optional[np.ndarray] = None, fps: float = 24.0,
            patch_px: int = 20, radius_patches: int = 8, max_lat_deg: float = 60.0, seed: int = 0) -> dict:
    """Plant motion priors from grey equirect frames (T, H, W) whose frame 0 is the
    panorama that `type_map` (and `depth_m`, metres) label, at any resolution."""
    import cv2
    T0, H, W = frames.shape
    used, why = scene_frames(frames)
    result: dict = {"method": "patch residual flow vs the static patches' null (plant_motion.py)",
                    "fps": fps, "frames": int(T0), "scene_frames": int(used), "scene_seconds": round(used / fps, 2),
                    "stopped": why, "covers": {}}
    if used < max(24, int(1.5 * fps)):
        result["skipped"] = f"only {used} frames of the scene ({used / fps:.1f} s): too short for a sway at 0.15-4 Hz"
        return result
    frames = frames[:used]
    p = patch_px
    h, w = H // p, W // p
    tm = cv2.resize(type_map.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST).astype(np.int16)
    lat = (0.5 - (np.arange(h) + 0.5) * p / H) * 180.0
    band_ok = (np.abs(lat) <= max_lat_deg)[:, None] & np.ones((1, w), bool)

    def cover(types, share=0.85) -> np.ndarray:
        m = np.isin(tm, types).astype(np.uint8)
        # Away from the region's edges: an occlusion edge's flow is not a sway.
        m = cv2.erode(m, np.ones((5, 5), np.uint8))
        return (_blocks(m, p).mean(axis=2) >= share) & band_ok

    static = cover(STATIC)
    covers = {name: cover(types) for name, types in COVERS.items()}
    result["patches"] = {"static": int(static.sum()), **{k: int(v.sum()) for k, v in covers.items()}}
    if static.sum() < 8 or not any(v.sum() >= 6 for v in covers.values()):
        result["skipped"] = "too few static or vegetation patches to measure against"
        return result
    res, _ = _patch_tracks(frames, static, p, radius_patches)
    f, null_psd = _spectra(res[static], fps)
    band = (f >= BAND_HZ[0]) & (f <= BAND_HZ[1])
    df = float(f[1] - f[0])
    null_power = null_psd[:, band].sum(axis=1) * df
    # A patch moves when its band power is x4 the static patches' median. The
    # static patches' own share over that line is the false-alarm rate (a
    # percentile of them is not: Rainier's clip grows a fence across its trail, and
    # the 95th percentile of the static patches is that fence).
    thresh = 4.0 * float(np.median(null_power))
    null_share = float((null_power > thresh).mean())
    null_med = np.median(null_psd, axis=0)
    rad_per_px = 2.0 * math.pi / W
    dep = None
    if depth_m is not None:
        d = cv2.resize(np.nan_to_num(depth_m.astype(np.float32), nan=0.0), (W, H), interpolation=cv2.INTER_NEAREST)
        dep = np.median(_blocks(d, p), axis=2)
    rng = np.random.default_rng(seed)
    half = (used - 1) // 2
    for name, mask in covers.items():
        n = int(mask.sum())
        if n < 6:
            continue
        tracks = res[mask]
        _, psd = _spectra(tracks, fps)
        power = psd[:, band].sum(axis=1) * df
        moving = power > thresh
        s = _summary(f, psd, null_psd)
        entry = {"patches": n, "moving_share": round(float(moving.mean()), 3), "null_share": round(null_share, 3), **s}
        entry["rms_deg"] = round(math.degrees(s["rms_px"] * rad_per_px), 4)
        if dep is not None:
            # Per moving patch: its power above the null's median, in metres at its depth.
            ex = np.sqrt(np.clip(power - float(null_med[band].sum() * df), 0.0, None)) * rad_per_px * dep[mask]
            ok = moving & (dep[mask] > 0.5) & (dep[mask] < 1000.0)
            if ok.sum() >= 3:
                entry["rms_m"] = round(float(np.median(ex[ok])), 4)
                entry["depth_m"] = round(float(np.median(dep[mask][ok])), 1)
        # A gust moves a stand together: neighbouring patches' tracks correlate.
        disp = np.cumsum(tracks, axis=1)[..., 0]
        disp = disp - disp.mean(axis=1, keepdims=True)
        idx = np.argwhere(mask)
        cs = []
        for a in range(len(idx)):
            for b in range(a + 1, min(a + 40, len(idx))):
                if abs(idx[a] - idx[b]).max() <= 2:
                    c = np.corrcoef(disp[a], disp[b])[0, 1]
                    if np.isfinite(c):
                        cs.append(c)
        sdisp = np.cumsum(res[static], axis=1)[..., 0]
        sdisp = sdisp - sdisp.mean(axis=1, keepdims=True)
        sidx = np.argwhere(static)
        nc = []
        for a in range(min(len(sidx), 400)):
            for b in range(a + 1, min(a + 40, len(sidx))):
                if abs(sidx[a] - sidx[b]).max() <= 2:
                    c = np.corrcoef(sdisp[a], sdisp[b])[0, 1]
                    if np.isfinite(c):
                        nc.append(c)
        entry["neighbour_corr"] = round(float(np.mean(cs)), 3) if cs else None
        entry["null_neighbour_corr"] = round(float(np.mean(nc)), 3) if nc else None
        # Stability: each half of the clip, each half of the patches.
        stab = []
        if half >= 36:
            fa, pa = _spectra(tracks[:, :half], fps)
            fb, pb = _spectra(tracks[:, half:2 * half], fps)
            _, za = _spectra(res[static][:, :half], fps)
            _, zb = _spectra(res[static][:, half:2 * half], fps)
            sa, sb = _summary(fa, pa, za), _summary(fb, pb, zb)
            entry["halves_time"] = [sa, sb]
            stab.append(_agree(sa["rms_px"], sb["rms_px"]))
            if sa.get("peak_hz") and sb.get("peak_hz"):
                stab.append(_agree(sa["peak_hz"], sb["peak_hz"]))
        perm = rng.permutation(n)
        ga, gb = perm[: n // 2], perm[n // 2:]
        sa, sb = _summary(f, psd[ga], null_psd), _summary(f, psd[gb], null_psd)
        entry["halves_patches"] = [sa, sb]
        stab.append(_agree(sa["rms_px"], sb["rms_px"]))
        if sa.get("peak_hz") and sb.get("peak_hz"):
            stab.append(_agree(sa["peak_hz"], sb["peak_hz"]))
        stability = float(np.mean(stab)) if stab else 0.0
        entry["stability"] = round(stability, 3)
        # Confidence: moving beyond the null, power beyond the noise, enough of the
        # clip and of the cover, and the same answer from each half.
        c_move = float(np.clip((entry["moving_share"] - null_share - 0.1) / 0.3, 0.0, 1.0))
        c_snr = float(np.clip((s["snr"] - 1.3) / 1.7, 0.0, 1.0))
        c_len = float(np.clip((used / fps) / 3.0, 0.0, 1.0))
        c_n = float(np.clip(n / 12.0, 0.0, 1.0))
        c_stab = float(np.clip((stability - 0.4) / 0.4, 0.0, 1.0))
        entry["confidence"] = round(c_move * math.sqrt(c_snr) * c_len * c_n * c_stab, 3)
        entry["confidence_parts"] = {"moving": round(c_move, 2), "snr": round(c_snr, 2), "length": round(c_len, 2),
                                     "patches": round(c_n, 2), "stability": round(c_stab, 2)}
        result["covers"][name] = entry
    return result


def measure_run(run_dir: Path, work_width: int = 1280) -> dict:
    """measure() on a run's Video Generation clip, Panorama Regions type map and
    Panorama Depth Calibration metric depth."""
    run_dir = Path(run_dir)
    video = run_dir / "Video Generation" / "generated_video.mp4"
    tmap_p = run_dir / "Panorama Regions" / "panorama_region_type_map.npy"
    if not video.exists() or not tmap_p.exists():
        return {"skipped": "no generated video or region type map"}
    depth_p = run_dir / "Panorama Depth Calibration" / "panorama_depth_metric.npy"
    frames = decode(video, work_width, work_width // 2)
    depth = np.load(depth_p) if depth_p.exists() else None
    return measure(frames, np.load(tmap_p), depth)


def plant_prior(measurement: Optional[dict], stiffness: str, height_m: float, min_confidence: float = 0.5) -> Optional[dict]:
    """The video's reading for one kind of plant: {"amplitude_deg", "frequency_hz",
    "confidence", "cover"} or None when the video does not say (no cover of its sort
    measured, or below min_confidence). A tree sways with the canopy, everything
    lower with the meadow. Amplitude: the top's bend for the measured RMS sway in
    metres at the crown (about 0.7 of the height), peak = RMS x sqrt 2."""
    covers = (measurement or {}).get("covers") or {}
    name = "canopy" if stiffness in ("conifer", "broadleaf", "willow", "palm") else "meadow"
    c = covers.get(name)
    if not c or float(c.get("confidence") or 0.0) < min_confidence:
        return None
    out = {"confidence": float(c["confidence"]), "cover": name}
    if c.get("peak_hz"):
        out["frequency_hz"] = float(c["peak_hz"])
    if c.get("rms_m") and height_m > 0.2:
        out["amplitude_deg"] = math.degrees(math.atan(math.sqrt(2.0) * float(c["rms_m"]) / (0.7 * height_m)))
    return out if len(out) > 2 else None
