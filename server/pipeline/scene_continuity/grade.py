"""The built parts' colours held to the photograph's.

Inside the picture the built quay, trees and boats stand where the photograph has its own: rendered from the
photograph's place under the scene's fitted lights, each group's pixels give one gain a channel that brings them
to the photographed ones. All copies and all variants of a
group take it, also those outside the picture, so nothing changes at the picture's edge.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]


def photo_view(run_dir: Path, scene: dict, out: Path, width: int = 1500, timeout: float = 900) -> dict:
    """The photo view as render-scene draws it (the viewer's own light, shade and air) and each pixel's model."""
    out.mkdir(parents=True, exist_ok=True)
    sc = out / "scene.json"
    sc.write_text(json.dumps(scene))
    cmd = [sys.executable, str(ROOT / "scripts" / "render-scene.py"), str(run_dir), "--out", str(out), "--views", "photo", "--width", str(width),
           "--light-passes", "--no-grass", "--scene", str(sc)]
    res = subprocess.run(cmd, cwd=str(ROOT / "server"), capture_output=True, text=True, timeout=timeout, env=dict({"PYOPENGL_PLATFORM": "egl"}, **os.environ))
    if res.returncode != 0:
        raise RuntimeError("render failed: " + (res.stderr or res.stdout)[-600:])
    ids = np.load(out / "photo_object_ids.npy")
    built = np.asarray(Image.open(out / "photo.png").convert("RGB").resize(ids.shape[::-1]), np.float32) / 255.0
    return dict(built=built, ids=ids, keys=json.loads((out / "photo_object_ids.json").read_text()))


def foliage(photo: np.ndarray) -> np.ndarray:
    """Pixels of a photograph (0..1) that are leaves: green to yellow, saturated."""
    mx, mn = photo.max(-1), photo.min(-1)
    r, g, b = photo[..., 0], photo[..., 1], photo[..., 2]
    hue = np.degrees(np.arctan2(np.sqrt(3.0) * (g - b), 2 * r - g - b)) % 360.0
    return (hue >= 45) & (hue <= 170) & ((mx - mn) / np.maximum(mx, 1e-3) >= 0.25) & (mx >= 0.08)


def keep_hue(g: np.ndarray, least: float, most: float) -> np.ndarray:
    """g held to [least, most] a channel. Where only one side is passed, the three channels are scaled together
    first, so that the hue the photograph asks for survives (a sunset-red rock stays red, only less dark);
    where both are, each channel is clipped on its own."""
    g = np.asarray(g, float)
    lo, hi = g.min() < least, g.max() > most
    if lo and not hi:
        g = g * (least / g.min())
    elif hi and not lo:
        g = g * (most / g.max())
    return np.clip(g, least, most)


def gains(photo: np.ndarray, p: dict, groups: dict, now: dict, common: float = 1.0, min_px: int = 400, min_leaf_share: float = 0.7,
          skipped: dict | None = None) -> dict:
    """{group: {"gain", "photo", "built", "after", "n_px"}}: per channel, in linear light, the photograph's median over
    the built one, on top of the gain a group has `now` ({mesh key: gain}, else `common`). groups: name -> (mesh keys,
    leafy?, (least, most) change); a leafy group is measured on photographed leaves, any other on what is not, and one
    whose leafy is None on all its pixels (a flowering plant: blooms and leaves together). A leafy group is only
    measured where it stands on the photograph's leaves: when less than `min_leaf_share` of the photographed pixels
    under it are leaves (dark conifers against a sunlit meadow, trees placed where the photograph has none), what
    shows between its models is not its colour, and it is left as it is. A group whose wanted gain falls below
    `least` in one channel and above `most` in another is left as it is too (its raw gain goes in `skipped`)."""
    leaves, want, built, out = foliage(photo), np.clip(photo, 0, 1) ** 2.2, np.clip(p["built"], 0, 1) ** 2.2, {}
    index = {k[1]: i for i, k in enumerate(p["keys"], 1) if isinstance(k, (list, tuple)) and len(k) == 2 and k[0] == "mesh"}
    for name, (keys, leafy, (least, most)) in groups.items():
        here = [k for k in keys if k in index]
        under = np.isin(p["ids"], [index[k] for k in here]) if here else np.zeros_like(leaves)
        m = under & (np.ones_like(leaves) if leafy is None else leaves if leafy else ~leaves)
        if not here or int(m.sum()) < min_px or (leafy and m.sum() < min_leaf_share * under.sum()):
            continue
        a, b = np.median(want[m], axis=0), np.median(built[m], axis=0)
        raw = a / np.maximum(b, 1e-4)
        if raw.min() < least and raw.max() > most:
            # One channel asked below the floor and another above the ceiling: what the photograph has under the
            # model is another thing's colour (sky behind a slab, water past a hull), not this model's in other light.
            if skipped is not None:
                skipped[name] = [round(float(v), 3) for v in raw]
            continue
        g = keep_hue(raw, least, most)
        back = lambda x: [round(float(v), 3) for v in np.clip(x, 0, 1) ** (1 / 2.2)]  # noqa: E731
        was = np.median([now.get(k) or [common] * 3 for k in here], axis=0)
        out[name] = {"gain": [round(float(v), 3) for v in g * was], "photo": back(a), "built": back(b), "after": back(b * g), "n_px": int(m.sum())}
    return out


# ── the scene's colour grade ──────────────────────────────────────────────────────────────────────────────
# One 3x3 matrix in linear RGB on every surface the renderers light (docs/viewer/lighting.glsl if_grade), fitted
# from the photo view: the lit, built pixels against the photograph's at the same place. The lights (Exposure
# Fit) hold the brightness and the per-model gains above each model's own colour; what neither holds is the
# scene's colour as a whole -- a meadow rendered grey-teal under a photograph of bright yellow-greens, a coast
# muddy brown under a sunset's oranges -- and the line where the photograph's own layers (the backdrop, the sky,
# a cut-out) meet what was built shows it as a seam.

def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """CIE Lab (D65) of sRGB values in 0..1, any leading shape."""
    c = np.clip(rgb, 0.0, 1.0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _chroma_spread(M: np.ndarray) -> tuple[float, float, float]:
    """How the matrix treats colour: (luminance gain, the largest and the smallest gain of the colour away from grey,
    each relative to the luminance gain). Grey in, grey-ish out is what a grade keeps; a chroma gain far from 1
    is a saturation the photograph did not ask for."""
    grey = np.ones(3) / np.sqrt(3.0)
    u = np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0)
    v = np.array([1.0, 1.0, -2.0]) / np.sqrt(6.0)
    P = np.stack([u, v])                                  # the plane of colour away from grey
    lum = float(grey @ M @ grey)
    s = np.linalg.svd(P @ M @ P.T, compute_uv=False)
    return lum, float(s[0] / max(lum, 1e-6)), float(s[-1] / max(lum, 1e-6))


def _sqrtm(S: np.ndarray) -> np.ndarray:
    w, V = np.linalg.eigh((S + S.T) / 2.0)
    return (V * np.sqrt(np.clip(w, 1e-12, None))) @ V.T


def _wmoment(x: np.ndarray, w: np.ndarray) -> np.ndarray:
    """The weighted second moment (not centred) of the rows of x."""
    return (x * w[:, None]).T @ x / max(float(w.sum()), 1e-12)


def colour_distance(a: np.ndarray, wa: np.ndarray, b: np.ndarray, wb: np.ndarray, qs=(0.1, 0.25, 0.5, 0.75, 0.9)) -> float:
    """How far apart two sets of sRGB colours are as distributions: the mean over L, a and b and over the quantiles
    qs of the difference of the weighted quantiles (CIE Lab units). Two renders of a scene that stand a little
    apart in the frame compare by this where a pixel-by-pixel difference compares where things are."""
    la, lb = _srgb_to_lab(a), _srgb_to_lab(b)
    out = []
    for c in range(3):
        qa = _wquantile(la[:, c], wa, qs)
        qb = _wquantile(lb[:, c], wb, qs)
        out.append(np.abs(qa - qb).mean())
    return float(np.mean(out))


def _wquantile(x: np.ndarray, w: np.ndarray, qs) -> np.ndarray:
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    cw = cw / max(float(cw[-1]), 1e-12)
    return np.interp(np.asarray(qs), cw, x[o])


def fit_grade(photo: np.ndarray, built: np.ndarray, lit: np.ndarray, ids: np.ndarray | None = None, erode: float = 0.025,
              reg: float = 0.1, lum_range: tuple = (0.6, 1.6), chroma_range: tuple = (0.6, 1.7), white_range: tuple = (0.8, 1.25),
              min_px: int = 4000, min_gain: float = 0.08, max_px: int = 200000) -> dict:
    """The colour grade (a 3x3 matrix, linear RGB, by rows) that brings the photo view's lit pixels to the photograph's.

    photo, built: H x W x 3 sRGB in 0..1, the same view; lit: the pixels the renderer lights (render-scene's light
    passes: where the sun or the ambient changes the pixel), shrunk by `erode` of the frame's height so that a ridge or
    a horizon the build placed a little off does not bring the photograph's sky in; ids: render-scene's object ids
    (0: no placed model), so that the placed models and the ground count alike. A built scene stands where the
    photograph's things are only roughly, so the grade is not fitted pixel by pixel: it is the linear map that gives
    the built colours the photograph's second moments over the same region (the Monge-Kantorovich map between the two,
    not centred, so it stays a matrix), held towards a plain gain (reg), and moved back towards that gain until its
    luminance gain, saturation and white balance are inside the ranges. Used when it brings the two colour
    distributions (colour_distance) closer by at least min_gain. Returns {"matrix", "dist_before", "dist_after",
    "n_px", "lum", "chroma", "used", "why"}."""
    from scipy.ndimage import binary_erosion
    eye = np.eye(3)
    out = {"matrix": eye.tolist(), "used": False}
    lit = np.asarray(lit, bool) & (built.max(-1) > 0.004)
    r = max(1, int(round(erode * lit.shape[0])))
    lit = binary_erosion(lit, iterations=r) if lit.any() else lit
    m = lit & (photo.max(-1) < 0.995) & (photo.max(-1) > 0.004)
    out["n_px"] = int(m.sum())
    if m.sum() < min_px:
        out["why"] = f"{int(m.sum())} lit pixels, fewer than {min_px}"
        return out
    idx = np.flatnonzero(m.ravel())
    if len(idx) > max_px:
        idx = np.random.default_rng(0).choice(idx, max_px, replace=False)
    P = (np.clip(photo, 0, 1).reshape(-1, 3)[idx]) ** 2.2
    B = (np.clip(built, 0, 1).reshape(-1, 3)[idx]) ** 2.2
    w = np.ones(len(idx))
    if ids is not None and ids.shape == lit.shape:
        obj = ids.ravel()[idx] > 0
        n_obj = int(obj.sum())
        if 0 < n_obj < len(idx):
            share = min(0.5, max(n_obj / len(idx), 0.2))    # the models count for at least a fifth, at most half
            w = np.where(obj, share / n_obj, (1 - share) / (len(idx) - n_obj))
        out["model_share"] = round(n_obj / len(idx), 3)
    Sb, Sp = _wmoment(B, w), _wmoment(P, w)
    Rb = _sqrtm(Sb)
    Rb_inv = np.linalg.inv(Rb + 1e-9 * eye)
    M = Rb_inv @ _sqrtm(Rb @ Sp @ Rb) @ Rb_inv           # M Sb M^T = Sp, M symmetric positive
    lumw = np.array([0.2126, 0.7152, 0.0722])
    s = float(np.clip(np.sqrt((lumw @ Sp @ lumw) / max(lumw @ Sb @ lumw, 1e-12)), *lum_range))
    M = (M + reg * s * eye) / (1.0 + reg)

    def within(X):
        lm, hi, lo = _chroma_spread(X)
        white = X @ np.ones(3)
        white = white / max(float(white.mean()), 1e-6)
        return (lum_range[0] <= lm <= lum_range[1] and hi <= chroma_range[1] and lo >= chroma_range[0]
                and white.min() >= white_range[0] and white.max() <= white_range[1])

    if not within(M):
        lo_t, hi_t = 0.0, 1.0                              # the share of M kept, against s I
        for _ in range(20):
            t = 0.5 * (lo_t + hi_t)
            lo_t, hi_t = (t, hi_t) if within(t * M + (1 - t) * s * eye) else (lo_t, t)
        M = lo_t * M + (1 - lo_t) * s * eye
        out["held_back"] = round(1.0 - lo_t, 3)
    enc = lambda x: np.clip(x, 0, 1) ** (1 / 2.2)  # noqa: E731
    before = colour_distance(enc(B), w, enc(P), w)
    after = colour_distance(enc(B @ M.T), w, enc(P), w)
    lm, hi, lo = _chroma_spread(M)
    out.update({"dist_before": round(before, 2), "dist_after": round(after, 2), "lum": round(lm, 3), "chroma": [round(lo, 3), round(hi, 3)]})
    if after <= before * (1.0 - min_gain):
        out.update({"matrix": [[round(float(v), 5) for v in row] for row in M], "used": True,
                    "why": f"colour distance {before:.1f} -> {after:.1f}"})
    else:
        out["why"] = f"colour distance {before:.1f} -> {after:.1f}: not enough closer"
    return out
