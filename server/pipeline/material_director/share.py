"""A texture made of a photographed material (the Material Director's `share`).

The agent names a patch of the photograph that shows the material. What can be made of it
depends on how much of the material the patch really holds:

  direct   the patch is large and covers most of one texture repeat at the surface's texel
           scale: it is flattened of its light, brought to the repeat's size and made to wrap
           (pipeline.terrain.near_ground.make_seamless). No model.
  grown    the patch shows the material but is smaller than a repeat: a full repeat is laid
           out from it at its true scale (copies scattered at random offsets and flips,
           feathered into each other, wrapping). Every pixel is the photograph's. No model:
           growing the repeat with FLUX.1-dev image-to-image and the patch as its Redux
           reference was tried and came back stylised (a lawn as a clover mosaic, a cliff as
           an abstract painting), worse than the laid-out start it was given; `grow` remains
           as an optional hook and is off unless a caller passes grow_strength > 0.
  (none)   the patch is a few pixels: it cannot be a texture. The surface falls back to
           `transfer` with the patch as its reference.

The light is taken out the way the photographed layers are treated elsewhere: only the
low-frequency luminance is flattened (a soft gradient or a broad shadow across the patch);
the material's own grain and colour stay.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from PIL import Image

MIN_DIRECT_PX = 160      # short side of a patch used as it is
MIN_GROW_PX = 40         # short side of a patch a repeat can be grown from
DIRECT_COVER = 0.6       # of one repeat's width the patch must span to be used directly


def crop_box(photo: Image.Image, box) -> Optional[Image.Image]:
    """The photograph's pixels inside a fractional [x, y, w, h] box, or None."""
    if not box:
        return None
    W, H = photo.size
    x0, y0 = int(round(box[0] * W)), int(round(box[1] * H))
    x1, y1 = int(round((box[0] + box[2]) * W)), int(round((box[1] + box[3]) * H))
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return photo.convert("RGB").crop((x0, y0, x1, y1))


def classify(patch: Optional[Image.Image], m_per_px: Optional[float], tile_m: float) -> tuple[str, str]:
    """(how, why): 'direct', 'grown' or 'none' for a patch at `m_per_px` and a repeat of `tile_m` metres."""
    if patch is None:
        return "none", "no patch"
    short = min(patch.size)
    if short < MIN_GROW_PX:
        return "none", f"the patch is {patch.width}x{patch.height} px: too few pixels to hold a surface"
    if m_per_px is not None and m_per_px > 0:
        span = max(patch.size) * m_per_px
        if m_per_px > tile_m / 96.0:
            return "none", f"the patch shows {m_per_px * 100:.0f} cm a pixel: coarser than a texture of {tile_m:g} m can use"
        if short >= MIN_DIRECT_PX and span >= DIRECT_COVER * tile_m:
            return "direct", f"{patch.width}x{patch.height} px spanning {span:.1f} m of a {tile_m:g} m repeat"
        return "grown", f"{patch.width}x{patch.height} px spanning {span:.1f} m: a {tile_m:g} m repeat is grown from it"
    # no range for the patch: only its pixel count speaks
    if short >= MIN_DIRECT_PX * 2:
        return "direct", f"{patch.width}x{patch.height} px (no range measured)"
    return "grown", f"{patch.width}x{patch.height} px (no range measured): a repeat is grown from it"


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    from scipy import ndimage as ndi
    return ndi.gaussian_filter(a, sigma=(sigma, sigma) + (0,) * (a.ndim - 2), mode="reflect")


def delight(patch: Image.Image, keep: float = 0.15) -> Image.Image:
    """The patch with its broad light taken out: luminance divided by its own low-pass (a
    third of the patch), the mean kept. `keep` of the gradient stays so it is not dead flat."""
    a = np.asarray(patch.convert("RGB"), dtype=np.float32) / 255.0
    lum = a @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    low = _blur(lum, max(2.0, min(lum.shape) / 3.0))
    gain = (float(lum.mean()) / np.maximum(low, 1e-3)) ** (1.0 - keep)
    out = np.clip(a * np.clip(gain, 0.5, 2.0)[..., None], 0.0, 1.0)
    return Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), "RGB")


def lay_out(patch: Image.Image, size: int, m_per_px: Optional[float], tile_m: float, seed: int = 0) -> Image.Image:
    """`size` px square covering one repeat, filled with the patch at its true scale: copies
    scattered at random offsets and flips, feathered into each other, for the model that grows
    the repeat from it. (Mirrored copies side by side came back from the model as a
    kaleidoscope: the symmetry survives image-to-image.)"""
    if m_per_px is not None and m_per_px > 0:
        k = (m_per_px * size) / tile_m                     # output px per patch px
    else:
        k = size / (2.0 * max(patch.size))                 # unknown range: two patches across
    k = float(np.clip(k, 0.25, 8.0))
    p = patch.resize((max(8, int(round(patch.width * k))), max(8, int(round(patch.height * k)))), Image.LANCZOS)
    a = np.asarray(p, dtype=np.float32)
    ph, pw = a.shape[:2]
    # feather: 1 in the middle, falling to 0 over the outer fifth
    fy = np.clip(np.minimum(np.arange(ph) + 1, ph - np.arange(ph)) / max(1.0, 0.2 * ph), 0.0, 1.0)
    fx = np.clip(np.minimum(np.arange(pw) + 1, pw - np.arange(pw)) / max(1.0, 0.2 * pw), 0.0, 1.0)
    feather = (fy[:, None] * fx[None, :]) ** 2 + 1e-4
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size, 3), np.float32)
    wsum = np.zeros((size, size), np.float32)
    n = int(np.ceil(3.0 * size * size / float(ph * pw))) + 4
    ys, xs = np.arange(ph), np.arange(pw)
    for _ in range(n):
        y0, x0 = int(rng.integers(0, size)), int(rng.integers(0, size))
        t, f = a, feather
        if rng.random() < 0.5:
            t, f = t[:, ::-1], f[:, ::-1]
        yy, xx = (y0 + ys) % size, (x0 + xs) % size          # wraps, so the start already tiles
        acc[np.ix_(yy, xx)] += t * f[..., None]
        wsum[np.ix_(yy, xx)] += f
    out = acc / np.maximum(wsum, 1e-4)[..., None]
    out[wsum < 1e-3] = a.reshape(-1, 3).mean(axis=0)
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8), "RGB")


Grow = Callable[[Image.Image, str, float, int, Optional[Image.Image]], Optional[Image.Image]]


def shared_texture(patch: Image.Image, how: str, material: str, size: int, tile_m: float, m_per_px: Optional[float],
                   grow: Optional[Grow] = None, seed: int = 0, grow_strength: float = 0.0,
                   log: Callable[[str], None] = print) -> Optional[Image.Image]:
    """One repeat (size x size, wrapping) of the photographed material, or None when it
    cannot be made (`how` is 'none')."""
    from pipeline.terrain.material_tiles import match_albedo
    from pipeline.terrain.near_ground import make_seamless
    if how == "none":
        return None
    flat = delight(patch)
    if how == "direct":
        # One repeat's worth of the patch at its true scale (its middle square, no wider than the
        # repeat), brought to the texture's size.
        side = min(flat.size)
        if m_per_px is not None and m_per_px > 0:
            side = int(max(MIN_DIRECT_PX // 2, min(side, round(tile_m / m_per_px))))
        x0, y0 = (flat.width - side) // 2, (flat.height - side) // 2
        img = flat.crop((x0, y0, x0 + side, y0 + side)).resize((size, size), Image.LANCZOS)
        return make_seamless(img, None, band_fraction=0.25)
    start = lay_out(flat, size, m_per_px, tile_m, seed=seed)
    if grow is None or grow_strength <= 0.0:
        return start
    prompt = (f"{material}, the same surface continued, photographed square-on, evenly lit, sharp fine detail, "
              f"seamless texture, no objects, no lettering")
    got = grow(start, prompt, grow_strength, seed, flat)
    if got is None:
        return None
    got = match_albedo(got.convert("RGB").resize((size, size), Image.LANCZOS), flat)
    return make_seamless(got, None, band_fraction=0.25)
