"""Swin2SR x2 (caidas/swin2SR-classical-sr-x2-64, in the HF cache) on an image, tiled, cached.

Used where a texture is drawn at the photograph's own resolution and a renderer can show
more: the photographed cone's patches in the web bundle (scripts/export-web-scene.py).
The panorama itself is super-resolved by the Panorama Supersampling stage with the same
model; this is the same tiling (512 px tiles, 64 px overlap, linear ramps), in process.

Device: INTOFRAME_SR_DEVICE (cuda / cpu); default cuda when torch sees one, else cpu
(about 10 s a 256 px tile on 16 cores). The caller holds scratch/gpu.lock for cuda.
Results are cached by content in cache/super-resolve/<sha1>.png."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
from PIL import Image

_MODEL = "caidas/swin2SR-classical-sr-x2-64"
_TILE, _OVERLAP = 512, 64
_CACHE = Path(__file__).resolve().parents[2] / "cache" / "super-resolve"
_model = None


def _load():
    global _model
    if _model is None:
        import torch
        from transformers import Swin2SRForImageSuperResolution, Swin2SRImageProcessor
        dev = os.environ.get("INTOFRAME_SR_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        if dev == "cpu":
            torch.set_num_threads(max(1, (os.cpu_count() or 2) // 2))
        _model = (Swin2SRImageProcessor.from_pretrained(_MODEL),
                  Swin2SRForImageSuperResolution.from_pretrained(_MODEL).to(dev).eval(), dev)
    return _model


def _tile(img: Image.Image) -> np.ndarray:
    import torch
    proc, model, dev = _load()
    with torch.no_grad():
        out = model(**proc(img, return_tensors="pt").to(dev)).reconstruction
    a = out.squeeze(0).clamp(0, 1).cpu().numpy().transpose(1, 2, 0)
    return a[: img.height * 2, : img.width * 2]       # the processor pads to its window size


def super_resolve_x2(image, log=None) -> Image.Image:
    """image: PIL or uint8 array (RGB). Returns the PIL RGB image at twice the size."""
    im = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
    im = im.convert("RGB")
    key = hashlib.sha1(np.asarray(im).tobytes() + f"{im.size}{_MODEL}".encode()).hexdigest()
    hit = _CACHE / f"{key}.png"
    if hit.exists():
        return Image.open(hit).convert("RGB")
    W, H = im.size
    arr = np.asarray(im)
    out = np.zeros((H * 2, W * 2, 3), np.float32)
    wsum = np.zeros((H * 2, W * 2, 1), np.float32)
    step = _TILE - _OVERLAP

    def starts(n):
        if n <= _TILE:
            return [0]
        s = list(range(0, n - _TILE + 1, step))
        if s[-1] < n - _TILE:
            s.append(n - _TILE)
        return s

    ys, xs = starts(H), starts(W)
    ov = _OVERLAP * 2
    ramp = np.linspace(0.0, 1.0, ov, dtype=np.float32)
    done = 0
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            t = _tile(Image.fromarray(arr[y:y + _TILE, x:x + _TILE]))
            th, tw = t.shape[:2]
            wy, wx = np.ones(th, np.float32), np.ones(tw, np.float32)
            if i > 0: wy[:ov] = ramp
            if i < len(ys) - 1: wy[-ov:] = ramp[::-1]
            if j > 0: wx[:ov] = ramp
            if j < len(xs) - 1: wx[-ov:] = ramp[::-1]
            wgt = (wy[:, None] * wx[None, :])[..., None]
            out[y * 2:y * 2 + th, x * 2:x * 2 + tw] += t * wgt
            wsum[y * 2:y * 2 + th, x * 2:x * 2 + tw] += wgt
            done += 1
            if log and (done % 8 == 0 or done == len(ys) * len(xs)):
                log(f"  super-resolve: tile {done}/{len(ys) * len(xs)}")
    res = Image.fromarray((np.clip(out / np.maximum(wsum, 1e-6), 0, 1) * 255.0 + 0.5).astype(np.uint8))
    _CACHE.mkdir(parents=True, exist_ok=True)
    res.save(hit)
    return res
