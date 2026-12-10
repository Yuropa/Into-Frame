"""Keeping an invented texture's layout, and breaking up its repeat (pipeline/urban/variation.py).

Two things went wrong with the urban dressing's tiles once they were redrawn by image
models, and both are handled here, on images, before any mesh is textured -- so the web
viewer, render-scene and Unity all get the result with no shader of their own:

  * a redraw may change what the tile is. An image-to-image pass at the strength that turns
    a drawing into a photograph sometimes returns another layout altogether (paving slabs
    one-and-a-half to a 4 m tile, photographed at an angle), and a style pass adds cracks of
    its own. `structure_agreement` measures whether a redraw kept the start's joints, so the
    caller can refuse it, and `lock_structure` takes from a redraw only its broad colour and
    its fine grain, keeping the start's joints and blocks where they were;

  * one tile repeated over a 300 m quay reads as a pattern: the same stain every 4 m.
    `atlas` lays n x n repeats into one larger image (the mesh's UVs are divided by n):
    each cell a different variant of the tile (same layout, so they cross-fade into each
    other at the cell borders), every block between joints given its own tone, and broad
    tone drift and blotchy staining laid over the whole at scales the single tile cannot
    hold. The repeat is then n tiles long (16 m of paving, not 4) and no stain is in it twice.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from PIL import Image

_Y = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def _blur(a: np.ndarray, sigma: float, wrap=(True, True)) -> np.ndarray:
    from scipy import ndimage as ndi
    if sigma <= 0:
        return a
    out = ndi.gaussian_filter1d(a, sigma, axis=0, mode="wrap" if wrap[1] else "nearest")
    return ndi.gaussian_filter1d(out, sigma, axis=1, mode="wrap" if wrap[0] else "nearest")


def _lum(img: Image.Image, size: Optional[int] = None) -> np.ndarray:
    im = img.convert("RGB")
    if size:
        im = im.resize((size, size), Image.LANCZOS)
    return (np.asarray(im, dtype=np.float32) / 255.0) @ _Y


def _band(lum: np.ndarray, lo: float, hi: float, wrap=(True, True)) -> np.ndarray:
    """What sits between the two scales: joints, block edges, courses."""
    return _blur(lum, lo, wrap) - _blur(lum, hi, wrap)


def structure_agreement(base: Image.Image, new: Image.Image, size: int = 256) -> float:
    """How much of the start's layout a redraw kept, -1..1: the correlation of their
    joint-scale luminance (between 1/170 and 1/20 of the tile). A start with no layout of
    its own (asphalt, plain render) agrees with anything: 1."""
    a = _band(_lum(base, size), size / 170.0, size / 20.0)
    b = _band(_lum(new, size), size / 170.0, size / 20.0)
    if a.std() < 0.006:
        return 1.0
    if b.std() < 1e-5:
        return 0.0
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def feature_scale(img: Image.Image, size: int = 256) -> float:
    """The size of a tile's joint-scale features as a fraction of the tile (the inverse of
    the mean spatial frequency of its joint band); 0 for a tile with none."""
    b = _band(_lum(img, size), size / 170.0, size / 20.0)
    if b.std() < 0.006:
        return 0.0
    F = np.abs(np.fft.fft2(b)) ** 2
    r = np.hypot(np.fft.fftfreq(size)[:, None], np.fft.fftfreq(size)[None, :])
    return float(F.sum() / max((F * r).sum(), 1e-9)) / size


def same_layout(base: Image.Image, new: Image.Image, min_agreement: float, scale=(0.75, 1.33)) -> tuple[bool, str]:
    """(kept, why not): the redraw has the start's joints where they were (structure_agreement,
    both ways round, so a layout drawn onto a plain start counts as a change) and its features
    are the start's size."""
    agree = min(structure_agreement(base, new), structure_agreement(new, base))
    if agree < min_agreement:
        return False, f"agreement {agree:.2f}, needs {min_agreement}"
    a, b = feature_scale(base), feature_scale(new)
    if a > 0 and b > 0 and not (scale[0] <= b / a <= scale[1]):
        return False, f"features {b / a:.2f} times the start's size"
    return True, ""


def lock_structure(base: Image.Image, new: Image.Image, wrap=(True, True), grain: float = 1.0) -> Image.Image:
    """`new`'s broad colour and fine grain on `base`'s layout: luminance = new's low pass
    + base's joint band (brought to new's own band contrast, within 0.6..1.6) + new's
    finest detail; colour = new's. So a redraw can change what the stone is, not where
    the joints are or how big the blocks are."""
    from skimage.color import lab2rgb, rgb2lab
    size = base.size
    A = rgb2lab(np.asarray(base.convert("RGB"), dtype=np.float32) / 255.0).astype(np.float32)
    B = rgb2lab(np.asarray(new.convert("RGB").resize(size, Image.LANCZOS), dtype=np.float32) / 255.0).astype(np.float32)
    S = float(min(size))
    lo, hi = S / 400.0, S / 20.0
    La, Lb = A[..., 0], B[..., 0]
    band_a, band_b = _band(La, lo, hi, wrap), _band(Lb, lo, hi, wrap)
    k = float(np.clip(band_b.std() / max(band_a.std(), 1e-3), 0.6, 1.6)) if band_a.std() > 0.5 else 1.0
    L = _blur(Lb, hi, wrap) + k * band_a + grain * (Lb - _blur(Lb, lo, wrap))
    if band_a.std() <= 0.5:              # the start has no layout to keep: the redraw's own, softened
        L = _blur(Lb, hi, wrap) + 0.5 * band_b + grain * (Lb - _blur(Lb, lo, wrap))
    out = np.stack([np.clip(L, 0, 100), _blur(B[..., 1], lo, wrap), _blur(B[..., 2], lo, wrap)], axis=-1)
    return Image.fromarray((np.clip(lab2rgb(out), 0, 1) * 255.0 + 0.5).astype(np.uint8), "RGB")


def _noise(shape, rng, period_px: float) -> np.ndarray:
    """Wrapping smooth noise in about [-1, 1] whose features are `period_px` across."""
    h, w = shape
    gh, gw = max(2, int(round(h / period_px))), max(2, int(round(w / period_px)))
    g = rng.standard_normal((gh, gw)).astype(np.float32)
    big = np.asarray(Image.fromarray(np.tile(g, (3, 3)), mode="F").resize((w * 3, h * 3), Image.BICUBIC))[h:2 * h, w:2 * w]
    return big / max(1e-6, float(np.abs(big).max()))


def _blocks(lum: np.ndarray, max_share: float = 0.2):
    """(labels, ids of real blocks): the areas between joints, wrapping. Joints are the pixels
    well under their neighbourhood's brightness; a label over `max_share` of the image is the
    ground the blocks sit in, or a texture with no blocks, and is no block."""
    from scipy import ndimage as ndi
    h, w = lum.shape
    s = min(h, w)
    local = _blur(lum, s / 60.0)
    joints = lum < local - max(0.03, 1.1 * float((lum - local).std()))
    joints = ndi.binary_dilation(joints, iterations=max(1, s // 1024))
    lab, n = ndi.label(np.tile(~joints, (2, 2)))
    # a block that crosses the edge is one label in the 2 x 2 copy: take the period that starts mid-image
    lab = np.roll(lab[h // 2:h // 2 + h, w // 2:w // 2 + w], (h // 2, w // 2), axis=(0, 1))
    ids, counts = np.unique(lab, return_counts=True)
    real = [int(i) for i, c in zip(ids, counts) if i != 0 and 16 <= c <= max_share * h * w]
    return lab, real


def even_out(tile: np.ndarray, wrap=(True, True), blocks: bool = True) -> np.ndarray:
    """One tile (float RGB 0..255) with what makes its repeat readable taken out: its own
    broad light and dark and its patches of another colour (a stain, a dirty corner:
    lightness divided by its low pass at an eighth of the tile, within 0.7..1.4, and the
    colour's low pass removed), and the one block that is darker than the rest (each
    block's mean brought to the tile's, within 0.6..1.6). The atlas puts variation back at
    scales the tile cannot repeat."""
    from skimage.color import lab2rgb, rgb2lab
    lab = rgb2lab(np.clip(tile, 0, 255) / 255.0).astype(np.float32)
    L = np.maximum(lab[..., 0], 1.0)
    sig = min(L.shape) / 8.0
    gain = np.clip(float(np.median(L)) / np.maximum(_blur(L, sig, wrap), 1.0), 0.7, 1.4)
    for c in (1, 2):
        lab[..., c] -= _blur(lab[..., c], sig, wrap) - float(np.median(lab[..., c]))
    if blocks:
        labels, real = _blocks(L * gain / 100.0)
        if len(real) >= 4:
            from scipy import ndimage as ndi
            # A dark fleck that is no joint (a notch in one slab, a hole in the setts) is the first thing
            # the eye finds again in the next cell: a dark blob under a twelfth of the tile across, standing
            # clear of the joints, is painted over with its surroundings.
            dark, n_dark = ndi.label(labels == 0)
            if n_dark:
                s_min = min(L.shape)
                boxes = ndi.find_objects(dark)
                fleck = np.zeros(L.shape, bool)
                for i, sl in enumerate(boxes, start=1):
                    if sl is not None and max(sl[0].stop - sl[0].start, sl[1].stop - sl[1].start) < s_min / 12.0:
                        fleck[sl] |= dark[sl] == i
                if fleck.any() and fleck.mean() < 0.05:
                    fleck = ndi.binary_dilation(fleck, iterations=max(2, s_min // 200))
                    for c in range(3):
                        ch = lab[..., c] if c else L
                        fill = _blur(np.where(fleck, 0.0, ch), s_min / 40.0, wrap) / np.maximum(_blur((~fleck).astype(np.float32), s_min / 40.0, wrap), 1e-3)
                        if c:
                            lab[..., c] = np.where(fleck, fill, ch)
                        else:
                            L = np.where(fleck, fill, ch)
                    labels, real = _blocks(L * gain / 100.0)
            means = np.asarray(ndi.mean(L * gain, labels, real), dtype=np.float32)
            g = np.ones(int(labels.max()) + 1, np.float32)
            g[real] = np.clip(float(np.median(means)) / np.maximum(means, 1.0), 0.6, 1.6)
            gain = gain * _blur(g[labels], max(0.6, min(L.shape) / 1500.0), wrap)
    lab[..., 0] = np.clip(L * gain, 0, 100)
    # A marked stain (a rust blotch on one block) survives all of the above and is found again in
    # every cell: what stands out from its surroundings at the scale of a hand to a forearm (a
    # fortieth to an eighth of the tile) is held to one and a half times the usual.
    s_min = min(L.shape)
    for c in range(3):
        d = _blur(lab[..., c], s_min / 40.0, wrap) - _blur(lab[..., c], s_min / 8.0, wrap)
        lim = 1.5 * float(d.std()) + 1e-3
        lab[..., c] -= d - np.clip(d, -lim, lim)
    return np.clip(lab2rgb(lab), 0, 1).astype(np.float32) * 255.0


def block_tones(lum: np.ndarray, rng, amount: float = 0.11) -> np.ndarray:
    """A gain per block between joints (wrapping), 1 +- amount. A texture with no closed
    blocks gets 1."""
    lab, real = _blocks(lum)
    if len(real) < 4:
        return np.ones(lum.shape, np.float32)
    gains = np.ones(int(lab.max()) + 1, np.float32)
    gains[real] = 1.0 + rng.uniform(-amount, amount, len(real)).astype(np.float32)
    return _blur(gains[lab], max(0.6, min(lum.shape) / 1500.0))


def atlas(variants: Sequence[Image.Image], n: int = 4, cell: int = 512, seed: int = 0, tile_m: float = 4.0,
          wrap=(True, True), blocks: bool = True, drift: float = 0.10, stain: float = 0.20, flip_v: bool = True,
          mirror: Optional[bool] = None) -> Image.Image:
    """n x n repeats of a tile in one image (n in u only for a texture that does not wrap in
    v, and so on). Each tile is first evened out (even_out). Then:
      * each cell is one of `variants` (all the same layout; no two neighbours the same
        when there are enough), cross-faded over a few hundredths of a cell at the borders;
      * with one variant only (`mirror`, by default then): columns are mirrored left to
        right and rows top to bottom at random (`flip_v` off for a wall, whose streaks run
        down). A mirrored tile meets its neighbour in its own reflection, so joints and
        courses run on across the border and the tile's features no longer line up cell
        after cell -- but a marked feature then shows as a butterfly, so real variants are
        the better cure and mirroring is left off when there are any;
      * each block gets its own tone; tone drift (features about 6 m across), staining
        (about 1.2 m and 0.35 m, in patches) and a slight warm/cool drift go over the whole.
    Wraps where the tile did."""
    rng = np.random.default_rng(7919 + seed)
    nu, nv = (n if wrap[0] else 1), (n if wrap[1] else 1)
    size = (cell, cell) if wrap[0] and wrap[1] else (cell, max(8, round(cell * variants[0].height / variants[0].width)))
    tiles = [even_out(np.asarray(v.convert("RGB").resize(size, Image.LANCZOS), dtype=np.float32), wrap, blocks) for v in variants]
    ch, cw = tiles[0].shape[:2]
    H, W = ch * nv, cw * nu

    def flips(k, on):
        # any pattern joins up: a mirrored cell shows its neighbour that neighbour's own edge
        f = np.zeros(k, bool)
        if on and k >= 2:
            f[rng.choice(k, size=int(rng.integers(1, k)), replace=False)] = True
        return f
    mirror = (len(variants) < 2) if mirror is None else mirror
    fu, fv = flips(nu, wrap[0] and mirror), flips(nv, wrap[1] and flip_v and mirror)

    def laid(t):
        rows = []
        for r in range(nv):
            row = [(t[:, ::-1] if fu[c] else t) for c in range(nu)]
            row = np.concatenate(row, axis=1)
            rows.append(row[::-1] if fv[r] else row)
        return np.concatenate(rows, axis=0)

    pick = np.zeros((nv, nu), int)
    for r in range(nv):
        for c in range(nu):
            taken = {int(pick[r, c - 1])} if c else set()
            if r:
                taken.add(int(pick[r - 1, c]))
            if c == nu - 1 and nu > 1:
                taken.add(int(pick[r, 0]))
            if r == nv - 1 and nv > 1:
                taken.add(int(pick[0, c]))
            free = [k for k in range(len(tiles)) if k not in taken] or list(range(len(tiles)))
            pick[r, c] = int(rng.choice(free))
    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W), np.float32)
    for k, t in enumerate(tiles):
        mask = np.kron((pick == k).astype(np.float32), np.ones((ch, cw), np.float32))
        if not mask.any():
            continue
        mask = _blur(mask, 0.02 * min(ch, cw), wrap) if len(tiles) > 1 else mask
        acc += laid(t) * mask[..., None]
        wsum += mask
    out = acc / np.maximum(wsum, 1e-4)[..., None]
    lum = (out / 255.0) @ _Y
    gain = np.ones((H, W), np.float32)
    if blocks:
        gain *= block_tones(lum, rng)
    px_per_m = cw / float(tile_m)
    gain *= 1.0 + drift * _noise((H, W), rng, 6.0 * px_per_m)
    blot = _noise((H, W), rng, 1.2 * px_per_m) * 0.6 + _noise((H, W), rng, 0.35 * px_per_m) * 0.4
    patches = np.clip(_noise((H, W), rng, 5.0 * px_per_m) + 0.25, 0.0, 1.0)         # staining comes in patches
    gain *= 1.0 - stain * np.clip(blot, 0.0, 1.0) * patches
    hue = 0.025 * _noise((H, W), rng, 5.0 * px_per_m)                               # warmer here, cooler there
    out = out * gain[..., None] * np.stack([1.0 + hue, np.ones_like(hue), 1.0 - hue], axis=-1)
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8), "RGB")


def repeat_score(img: Image.Image, n: int, size: int = 512) -> float:
    """How strongly an n-repeat image still repeats at the single tile's period, 0..1: the
    correlation of its mid-scale luminance with itself shifted by one cell."""
    L = _lum(img, size)
    b = _band(L, size / 100.0, size / 8.0)
    s = np.roll(b, size // n, axis=1)
    return float(max(0.0, np.corrcoef(b.ravel(), s.ravel())[0, 1]))
