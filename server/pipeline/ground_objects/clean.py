"""The found things taken out of a seamless ground tile, so that nothing is there twice once they stand in 3D.

LaMa (or FLUX.1-Fill with the bare ground the survey named) paints the outlines, grown a little. The tile repeats, so it is
done twice: once as it is, then rolled half a tile both ways and only the outlines that touch the tile's edges
painted again, with both sides of each edge as context. Outside the outlines every pixel is the tile's own, so the
tile stays seamless. The alpha (micro-height) is filled from round the holes; the packed PBR map is made again
from the cleaned colour (util.material_maps.terrain_layer_pbr), as Terrain Texture Generation makes it.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from scipy.ndimage import binary_dilation, gaussian_filter

SUFFIX = ", seen from straight above, flat soft overcast light, no shadows, an even seamless ground texture"


def _paint(inpainter, rgb: np.ndarray, mask: np.ndarray, prompt: str, work: Path, steps: int, seed: int) -> np.ndarray:
    out = inpainter.inpaint(Image.fromarray(rgb), Image.fromarray((mask * 255).astype(np.uint8)), work, prompt=prompt,
                            num_inference_steps=steps, guidance_scale=30.0, strength=1.0, seed=seed)
    out = out.convert("RGB")
    if out.size != (rgb.shape[1], rgb.shape[0]):
        out = out.resize((rgb.shape[1], rgb.shape[0]), Image.LANCZOS)
    return np.asarray(out)


def _blend(base: np.ndarray, new: np.ndarray, mask: np.ndarray, feather: float = 1.5) -> np.ndarray:
    m = np.clip(gaussian_filter(mask.astype(np.float32), feather, mode="wrap") * 1.6, 0, 1)
    m = np.maximum(m, mask.astype(np.float32))[..., None]
    return np.round(base.astype(np.float32) * (1 - m) + new.astype(np.float32) * m).astype(np.uint8)


def clean(tile: Image.Image, mask: np.ndarray, bare_ground: str, device, work: Path, steps: int = 28, seed: int = 0,
          grow: int = 1, band: int = 160, method: str = "lama", log=print, progress: Callable[[float], None] = lambda f: None) -> Image.Image:
    """The tile (RGBA) with `mask` painted out; same size, still seamless. method: "lama" (LaMa: continues the
    ground's own texture into small holes, no prompt, runs on a CPU too) or "flux" (FLUX.1-Fill with the survey's
    bare-ground prompt; better for large holes, needs a GPU)."""
    import torch
    from pipeline.inpainting.inpainting import InPainting, InPaintingType
    work.mkdir(parents=True, exist_ok=True)
    rgba = np.asarray(tile.convert("RGBA"))
    rgb, alpha = rgba[..., :3].copy(), rgba[..., 3].copy()
    H, W = mask.shape
    m = binary_dilation(np.pad(mask, grow, mode="wrap"), iterations=grow)[grow:-grow, grow:-grow] if grow else mask.copy()
    prompt = bare_ground.strip().rstrip(".") + SUFFIX
    device = torch.device(device) if isinstance(device, str) else device
    inp = InPainting(device=device, torch_dtype=torch.bfloat16, type=InPaintingType.LAMA if method == "lama" else InPaintingType.FLUX)
    try:
        log(f"ground objects: painting out {100 * m.mean():.1f} % of the tile ({W}x{H}) with {method}" + (f" as '{bare_ground}'" if method != "lama" else ""))
        first = _paint(inp, rgb, m, prompt, work, steps, seed)
        rgb1 = _blend(rgb, first, m)
        progress(0.5)
        # the edges: rolled to the middle, painted again with both sides seen
        sy, sx = H // 2, W // 2
        r_rgb = np.roll(rgb1, (sy, sx), (0, 1))
        r_m = np.roll(m, (sy, sx), (0, 1))
        yy, xx = np.mgrid[0:H, 0:W]
        near_edge = (np.abs(yy - sy) < band) | (np.abs(xx - sx) < band)
        touch = r_m & near_edge
        if touch.any():
            from scipy.ndimage import label
            lab, n = label(r_m)
            hit = np.unique(lab[touch & (np.abs(yy - sy) < 4) | touch & (np.abs(xx - sx) < 4)])
            again = np.isin(lab, hit[hit > 0])
            if again.any():
                second = _paint(inp, r_rgb, again, prompt, work, steps, seed + 1)
                r_rgb = _blend(r_rgb, second, again)
        rgb2 = np.roll(r_rgb, (-sy, -sx), (0, 1))
        progress(0.9)
    finally:
        inp.close()
        torch.cuda.empty_cache()
    try:
        import cv2
        a = cv2.inpaint(np.ascontiguousarray(alpha), (m * 255).astype(np.uint8), 5, cv2.INPAINT_TELEA)
    except Exception:  # noqa: BLE001
        a = np.where(m, np.median(alpha[~m]) if (~m).any() else 255, alpha).astype(np.uint8)
    out = Image.fromarray(np.dstack([rgb2, a]).astype(np.uint8), "RGBA")
    out.save(work / "cleaned.png")
    return out
