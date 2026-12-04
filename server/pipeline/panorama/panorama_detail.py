"""Panorama Detail: real detail for the half of the sphere the photograph never saw.

WorldGen paints the unseen sphere at 2048 x 1024 (5.7 px per degree) and Panorama
Supersampling doubles it with Swin2SR, which sharpens edges but invents nothing: behind
the viewer the cliffs, meadow and tree lines stay soft smudges at a screen density of
17-27 px per degree. This stage re-synthesises that detail with FLUX.1-dev img2img on
perspective tiles (90 degrees, 1024 px: the 4096-wide panorama's own density) at a low
denoise strength, and keeps only what FLUX adds above a low-pass cut: the tiles'
colours and layout stay the panorama's to the pixel, only texture (strata, grass, needles,
gravel) arrives. Tiles overlap and are blended back with sharpened feather weights so
each panorama pixel comes almost entirely from one tile; the photographed cone (plus a
feather) is left exactly as it is, since it carries the photograph.

Reads   ContextKey.PANORAMA (the supersampled panorama), ContextKey.SCENE_PLAN (the prompt)
Writes  ContextKey.PANORAMA (same size)
"""
from __future__ import annotations

import math
from logging import Logger
from typing import Any

import numpy as np
import torch
from PIL import Image as PILImage
from scipy.ndimage import gaussian_filter, map_coordinates

from pipeline.pipeline_stage import PipelineStageConfiguration, PipelineStage, SemanticKey
from pipeline.pipeline_context import PipelineContext, ContextKey
from util.device_utils import DeviceStrategy, preferred_device
from util.panorama_utils import Panorama


# ── geometry (GL-free numpy; the panorama convention used across the pipeline:
#    lon = atan2(x, z), col = (lon / 2pi + 0.5) W, row = (0.5 - lat / pi) H) ──────────────

def tile_basis(yaw_deg: float, pitch_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward, right and up unit vectors of a camera turned yaw right of +Z and pitched up."""
    p, t = math.radians(yaw_deg), math.radians(pitch_deg)
    f = np.array([math.sin(p) * math.cos(t), math.sin(t), math.cos(p) * math.cos(t)])
    r = np.array([math.cos(p), 0.0, -math.sin(p)])
    u = np.array([-math.sin(p) * math.sin(t), math.cos(t), -math.cos(p) * math.sin(t)])
    return f, r, u


def render_tile(pano: np.ndarray, yaw_deg: float, pitch_deg: float, fov_deg: float, size: int) -> np.ndarray:
    """A size x size perspective view of an equirectangular float image (H, W, C), bilinear."""
    H, W = pano.shape[:2]
    f, r, u = tile_basis(yaw_deg, pitch_deg)
    k = math.tan(math.radians(fov_deg) / 2.0)
    s = (np.arange(size) + 0.5) / size * 2.0 - 1.0
    uu, vv = np.meshgrid(s, -s)                      # vv: +1 at the top row
    d = f[None, None] + uu[..., None] * k * r[None, None] + vv[..., None] * k * u[None, None]
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    lon = np.arctan2(d[..., 0], d[..., 2])
    lat = np.arcsin(np.clip(d[..., 1], -1.0, 1.0))
    col = (lon / (2.0 * np.pi) + 0.5) * W - 0.5
    row = (0.5 - lat / np.pi) * H - 0.5
    out = np.empty((size, size, pano.shape[2]), dtype=np.float32)
    padded = np.concatenate([pano[:, -1:], pano, pano[:, :1]], axis=1)   # wrap in longitude
    for c in range(pano.shape[2]):
        out[..., c] = map_coordinates(padded[..., c], [row, col + 1.0], order=1, mode="nearest")
    return out


def tile_lookup(H: int, W: int, yaw_deg: float, pitch_deg: float, fov_deg: float, size: int,
                rows: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For the panorama rows `rows`: each pixel's (x, y) in the tile and its feather weight
    (0 outside the tile, 1 at its centre, a raised cosine to the edges)."""
    r0, r1 = rows.start, rows.stop
    lat = (0.5 - (np.arange(r0, r1) + 0.5) / H) * np.pi
    lon = ((np.arange(W) + 0.5) / W - 0.5) * 2.0 * np.pi
    LON, LAT = np.meshgrid(lon, lat)
    d = np.stack([np.cos(LAT) * np.sin(LON), np.sin(LAT), np.cos(LAT) * np.cos(LON)], axis=-1)
    f, r, u = tile_basis(yaw_deg, pitch_deg)
    k = math.tan(math.radians(fov_deg) / 2.0)
    zf = d @ f
    ok = zf > 1e-3
    zs = np.where(ok, zf, 1.0)
    uu = (d @ r) / zs / k
    vv = (d @ u) / zs / k
    inside = ok & (np.abs(uu) < 1.0) & (np.abs(vv) < 1.0)
    x = (uu + 1.0) / 2.0 * size - 0.5
    y = (1.0 - vv) / 2.0 * size - 0.5
    w = np.where(inside, np.cos(np.clip(uu, -1, 1) * np.pi / 2) * np.cos(np.clip(vv, -1, 1) * np.pi / 2), 0.0)
    return x, y, w.astype(np.float32)


def high_pass_merge(source: np.ndarray, generated: np.ndarray, sigma: float) -> np.ndarray:
    """generated's detail above a Gaussian low-pass of sigma px, on source's low frequencies."""
    lo_s = np.stack([gaussian_filter(source[..., c], sigma) for c in range(source.shape[2])], -1)
    lo_g = np.stack([gaussian_filter(generated[..., c], sigma) for c in range(generated.shape[2])], -1)
    return lo_s + (generated - lo_g)


def tile_plan(yaw_step_deg: float, pitches_deg: list[float]) -> list[tuple[float, float]]:
    n = max(1, int(round(360.0 / yaw_step_deg)))
    return [(-180.0 + (i + 0.5) * 360.0 / n, p) for p in pitches_deg for i in range(n)]


def cone_keep_weight(H: int, W: int, cone, feather_deg: float) -> np.ndarray:
    """1 inside the photographed cone (left as is), 0 outside it past the feather."""
    if cone is None:
        return np.zeros((H, W), np.float32)
    # The photo's box in longitude/latitude (CapturedCone maps photo pixels linearly to
    # both); its centre sits pitch_deg below the horizon.
    lat = (0.5 - (np.arange(H) + 0.5) / H) * 180.0
    lon = ((np.arange(W) + 0.5) / W - 0.5) * 360.0
    LON, LAT = np.meshgrid(lon, lat)
    hx, hy = cone.hfov_deg / 2.0, cone.vfov_deg / 2.0
    pitch = float(getattr(cone, "pitch_deg", 0.0) or 0.0)
    ex = np.clip((hx - np.abs(LON)) / feather_deg, 0.0, 1.0)
    ey = np.clip((hy - np.abs(LAT + pitch)) / feather_deg, 0.0, 1.0)
    w = ex * ey
    return (w * w * (3.0 - 2.0 * w)).astype(np.float32)


class PanoramaDetailConfiguration(PipelineStageConfiguration):
    def __init__(
        self,
        name: str,
        device: torch.device,
        torch_dtype: Any,
        log: Logger,
        keys=None,
        seed: int = 0,
        enabled_detail: bool = True,
        tile_size: int = 1024,
        tile_fov_deg: float = 90.0,
        yaw_step_deg: float = 45.0,
        pitches_deg: tuple = (0.0,),
        strength: float = 0.4,
        guidance_scale: float = 3.5,
        num_inference_steps: int = 28,
        low_pass_sigma_px: float = 6.0,
        weight_power: float = 4.0,
        cone_feather_deg: float = 4.0,
        lowest_lat_deg: float = -20.0,
        prompt_suffix: str = "sharp, highly detailed photograph, natural light",
        # > 0: detail only when the photograph is narrower than this (a telephoto frame is
        # walked at a wider field of view than it was taken, so most of what the viewer sees
        # is the generated surround at several times its own resolution); otherwise pass through.
        only_below_hfov_deg: float = 0.0,
    ):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        self.enabled_detail = bool(enabled_detail)
        self.tile_size = int(tile_size)
        self.tile_fov_deg = float(tile_fov_deg)
        self.yaw_step_deg = float(yaw_step_deg)
        self.pitches_deg = [float(p) for p in pitches_deg]
        self.strength = float(strength)
        self.guidance_scale = float(guidance_scale)
        self.num_inference_steps = int(num_inference_steps)
        # Detail kept from FLUX: what lies above this low-pass (tile pixels; a 90-degree
        # 1024 tile has 11.4 px per degree, so 6 px keeps detail finer than ~half a degree).
        self.low_pass_sigma_px = float(low_pass_sigma_px)
        # Feather weights are raised to this power before blending, so overlapping tiles,
        # whose invented detail differs, hand over in a narrow band instead of averaging
        # two textures into mush across the whole overlap.
        self.weight_power = float(weight_power)
        self.cone_feather_deg = float(cone_feather_deg)
        # Below this latitude the ground is the plate's and the material tiles' business:
        # FLUX invents pebbles and cobbles on outpainted sand, and a flat terrace near the
        # viewer projects them at the size of boulders (Shark Fin, round 6).
        self.lowest_lat_deg = float(lowest_lat_deg)
        self.prompt_suffix = str(prompt_suffix)
        self.only_below_hfov_deg = float(only_below_hfov_deg)


class PanoramaDetailStage(PipelineStage):
    @classmethod
    def config_class(cls) -> type[PipelineStageConfiguration]:
        return PanoramaDetailConfiguration

    def __init__(self, config: PipelineStageConfiguration) -> None:
        super().__init__(config)
        self._flux = None
        self.preferred_device, self.preferred_dtype = preferred_device(DeviceStrategy.MEMORY)

    def has_expected_output(self, context: PipelineContext) -> bool:
        return context.has_stage_output(self.output_key(ContextKey.PANORAMA))

    def run(self, context: PipelineContext) -> PipelineContext:
        input_key, output_key = self.input_key(ContextKey.PANORAMA), self.output_key(ContextKey.PANORAMA)
        panorama = context.input_panorama(input_key)
        if panorama is None:
            self.log_warning("No panorama in context; nothing to detail")
            return context
        src = panorama.image.convert("RGB")
        if not self.config.enabled_detail:
            context.add_panorama(output_key, Panorama(src))
            return context
        from pipeline.panorama.plan_prompt import panorama_prompt
        prompt = panorama_prompt(context.input_object(ContextKey.SCENE_PLAN))
        prompt = (prompt + " " if prompt else "") + self.config.prompt_suffix
        cone = None
        try:
            from util.captured_cone import captured_cone_from_context
            cone = captured_cone_from_context(context, src.width, src.height)
        except Exception as exc:
            self.log_warning(f"No captured cone ({type(exc).__name__}: {exc}); detailing the whole sphere")
        if self.config.only_below_hfov_deg > 0.0 and (cone is None or float(cone.hfov_deg) >= self.config.only_below_hfov_deg):
            self.log_info(f"Panorama Detail: the photograph is {float(cone.hfov_deg) if cone is not None else float('nan'):.0f} deg wide, "
                          f"not under {self.config.only_below_hfov_deg:.0f}; passed through")
            context.add_panorama(output_key, Panorama(src))
            return context
        out = self.detail(np.asarray(src, np.float32) / 255.0, cone, prompt)
        result = PILImage.fromarray((np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8))
        if self.temp is not None:
            result.save(self.temp / "panorama_detail.png")
        context.add_panorama(output_key, Panorama(result))
        return context

    def _flux_img2img(self, tile: np.ndarray, prompt: str, seed: int) -> np.ndarray:
        from pipeline.inpainting.inpainting import InPainting, InPaintingType
        if self._flux is None:
            self._flux = InPainting(self.preferred_device, self.preferred_dtype, InPaintingType.FLUX_DEV)
        img = PILImage.fromarray((np.clip(tile, 0, 1) * 255 + 0.5).astype(np.uint8))
        mask = PILImage.new("L", img.size, 255)
        res = self._flux.inpaint(img, mask, temp_path=self.temp, prompt=prompt,
                                 num_inference_steps=self.config.num_inference_steps,
                                 guidance_scale=self.config.guidance_scale,
                                 strength=self.config.strength, seed=seed)
        if res.size != img.size:
            res = res.resize(img.size, PILImage.LANCZOS)
        return np.asarray(res.convert("RGB"), np.float32) / 255.0

    def detail(self, pano: np.ndarray, cone, prompt: str, img2img=None) -> np.ndarray:
        """pano (H, W, 3) float 0..1 -> the same with FLUX detail outside the photographed cone.
        img2img(tile, prompt, seed) -> tile is injectable for tests."""
        cfg = self.config
        img2img = img2img or self._flux_img2img
        H, W = pano.shape[:2]
        keep = cone_keep_weight(H, W, cone, cfg.cone_feather_deg)
        r_lo = 0
        r_hi = int(min(H, math.ceil((0.5 - cfg.lowest_lat_deg / 180.0) * H)))
        rows = slice(r_lo, r_hi)
        acc = np.zeros((r_hi - r_lo, W, 3), np.float32)
        wsum = np.zeros((r_hi - r_lo, W), np.float32)
        tiles = tile_plan(cfg.yaw_step_deg, cfg.pitches_deg)
        self.log_info(f"Panorama Detail: {len(tiles)} tiles of {cfg.tile_fov_deg:.0f} deg at {cfg.tile_size} px, "
                      f"strength {cfg.strength}, prompt: {prompt}")
        for i, (yaw, pitch) in enumerate(tiles):
            x, y, w = tile_lookup(H, W, yaw, pitch, cfg.tile_fov_deg, cfg.tile_size, rows)
            w = w * (1.0 - keep[rows])
            if float(w.max()) < 0.05:
                continue
            src = render_tile(pano, yaw, pitch, cfg.tile_fov_deg, cfg.tile_size)
            gen = img2img(src, prompt, int(getattr(self, "seed", 0)) + i)
            # Only FLUX's detail layer travels back to the panorama; the low frequencies
            # are the panorama's own, never resampled.
            lo_g = np.stack([gaussian_filter(gen[..., c], cfg.low_pass_sigma_px) for c in range(3)], -1)
            det = gen - lo_g
            if self.temp is not None:
                PILImage.fromarray((np.clip(high_pass_merge(src, gen, cfg.low_pass_sigma_px), 0, 1) * 255).astype(np.uint8)).save(
                    self.temp / f"tile_{i:02d}_{yaw:+.0f}_{pitch:+.0f}.jpg")
            sel = w > 0
            ys, xs = y[sel], x[sel]
            for c in range(3):
                acc[..., c][sel] += (w[sel] ** cfg.weight_power) * map_coordinates(det[..., c], [ys, xs], order=1, mode="nearest")
            wsum[sel] += w[sel] ** cfg.weight_power
        out = pano.copy()
        have = wsum > 1e-6
        band = pano[rows]
        lo_p = np.stack([gaussian_filter(band[..., c], cfg.low_pass_sigma_px, mode=("nearest", "wrap")) for c in range(3)], -1)
        blended = np.where(have[..., None], lo_p + acc / np.maximum(wsum, 1e-6)[..., None], band)
        # How much of the detailed result a pixel takes: all of it outside the cone, fading
        # to none at the lowest rows (the nadir stays as it was) and inside the cone.
        lat = (0.5 - (np.arange(r_lo, r_hi) + 0.5) / H) * 180.0
        fade = np.clip((lat - cfg.lowest_lat_deg) / 8.0, 0.0, 1.0)[:, None]
        a = (1.0 - keep[rows]) * fade * have
        out[rows] = pano[rows] * (1.0 - a[..., None]) + blended * a[..., None]
        return out

    def clean_up(self):
        if self._flux is not None:
            try:
                self._flux.close()
            except Exception:
                pass
            self._flux = None
