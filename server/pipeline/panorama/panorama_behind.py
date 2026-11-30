"""Panorama Behind: what lies behind the viewer, from the Scene Plan.

WorldGen fills the sphere round the photograph from the photograph alone, so the half
behind the viewer is more of what the photograph shows: on Shark Fin a clifftop view of a
cove became a cove all the way round and the viewer stood in a walled sand pit. The plan
already says where the camera stands and what lies behind it (plan.camera.on_structure,
plan.behind.text). Regenerating the whole panorama with that prompt moved everything the
rest of the pipeline reads from the panorama (the sun found in it, the segmentation, the
front's own continuation) and could paint the named inland fields upside down across the
sky, so this stage repaints only the ground band behind the viewer -- longitudes past
back_from_deg (95) from the photo's direction, below top_lat_deg (15) -- with WorldGen's fill model,
conditioned on the rest of the panorama, which it leaves exactly as it was.

It runs after the panorama's depth is measured and calibrated, on the object-removed terrain
panorama the ground, backdrops and their textures are projected from (config keys): the
unseen ground's geometry is the Height Map's standing terrace, not this picture's depth,
and a rerun from here leaves the depth calibration (which anchors the whole scene's scale)
as it was.

Reads   the configured input panorama (panorama_terrain), ContextKey.SCENE_PLAN
Writes  the configured output panorama (same size)
"""
from __future__ import annotations

from logging import Logger
from typing import Any

import numpy as np
import torch
from PIL import Image as PILImage

from pipeline.pipeline_stage import PipelineStageConfiguration, PipelineStage
from pipeline.pipeline_context import PipelineContext, ContextKey
from util.device_utils import DeviceStrategy, preferred_device
from util.panorama_utils import Panorama


def behind_mask(W: int, H: int, back_from_deg: float, feather_deg: float, top_lat_deg: float,
                top_feather_deg: float) -> np.ndarray:
    """0..1 repaint weight: 1 behind (|lon| >= back_from + feather) and below the top
    latitude, smoothstepped over the feathers."""
    lat = (0.5 - (np.arange(H) + 0.5) / H) * 180.0
    lon = ((np.arange(W) + 0.5) / W - 0.5) * 360.0
    a = np.clip((np.abs(lon) - back_from_deg) / max(feather_deg, 1e-6), 0.0, 1.0)
    b = np.clip((top_lat_deg - lat) / max(top_feather_deg, 1e-6), 0.0, 1.0)
    a = a * a * (3.0 - 2.0 * a)
    b = b * b * (3.0 - 2.0 * b)
    return (b[:, None] * a[None, :]).astype(np.float32)


class PanoramaBehindConfiguration(PipelineStageConfiguration):
    def __init__(self, name: str, device: torch.device, torch_dtype: Any, log: Logger, keys=None, seed: int = 0,
                 back_from_deg: float = 95.0, feather_deg: float = 25.0,
                 top_lat_deg: float = 15.0, top_feather_deg: float = 6.0, fill_max_width: int = 2048):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        self.back_from_deg = float(back_from_deg)
        self.feather_deg = float(feather_deg)
        self.top_lat_deg = float(top_lat_deg)
        self.top_feather_deg = float(top_feather_deg)
        self.fill_max_width = int(fill_max_width)


class PanoramaBehindStage(PipelineStage):
    @classmethod
    def config_class(cls) -> type[PipelineStageConfiguration]:
        return PanoramaBehindConfiguration

    def __init__(self, config: PipelineStageConfiguration) -> None:
        super().__init__(config)
        self._gen = None
        self.preferred_device, _ = preferred_device(DeviceStrategy.MEMORY)

    def has_expected_output(self, context: PipelineContext) -> bool:
        return context.has_stage_output(self.output_key(ContextKey.PANORAMA))

    def run(self, context: PipelineContext) -> PipelineContext:
        in_key, out_key = self.input_key(ContextKey.PANORAMA), self.output_key(ContextKey.PANORAMA)
        panorama = context.input_panorama(in_key)
        if panorama is None:
            self.log_warning("No panorama; nothing to repaint")
            return context
        from pipeline.panorama.plan_prompt import panorama_prompt
        prompt = panorama_prompt(context.input_object(ContextKey.SCENE_PLAN), behind_only=True)
        src = panorama.image.convert("RGB")
        if not prompt:
            self.log_info("No Scene Plan prompt; the panorama is left as generated")
            context.add_panorama(out_key, Panorama(src))
            return context
        cfg = self.config
        m = behind_mask(src.width, src.height, cfg.back_from_deg, cfg.feather_deg, cfg.top_lat_deg, cfg.top_feather_deg)
        mask = PILImage.fromarray((m * 255.0 + 0.5).astype(np.uint8), mode="L")
        # WorldGen fills at its own 2048 x 1024; a larger (supersampled) panorama is filled
        # at that size and only the repainted band is scaled back in.
        fw = min(src.width, int(cfg.fill_max_width))
        fh = fw // 2
        small = src.resize((fw, fh), PILImage.LANCZOS) if fw != src.width else src
        small_mask = mask.resize((fw, fh), PILImage.BILINEAR) if fw != src.width else mask
        self.log_info(f"Repainting {float(m.mean()):.0%} of the panorama behind the viewer (|lon| > {cfg.back_from_deg:.0f} deg, "
                      f"below {cfg.top_lat_deg:.0f} deg) with WorldGen fill: {prompt}")
        if self._gen is None:
            from pipeline.panorama.image_panorama_worldgen import ImagePanoramaWorldGen
            self._gen = ImagePanoramaWorldGen(self.preferred_device)
        out = self._gen.fill(small, small_mask, self.temp, caption=prompt, seed=int(self.seed))
        filled = out.panorama.rgb().convert("RGB")
        if filled.size != src.size:
            filled = filled.resize(src.size, PILImage.LANCZOS)
        a = m[..., None]
        result = PILImage.fromarray((np.asarray(filled, np.float32) * a + np.asarray(src, np.float32) * (1.0 - a)
                                     + 0.5).clip(0, 255).astype(np.uint8))
        if self.temp is not None:
            result.save(self.temp / "panorama_behind.png")
            mask.save(self.temp / "panorama_behind_mask.png")
        pano = Panorama(result)
        context.add_panorama(out_key, pano)
        if out_key != ContextKey.PANORAMA:
            return context
        try:
            face_w = 512
            cube = context.input_cubemap(ContextKey.PANAORAMA_CUBENAME)
            if cube is not None:
                face_w = int(next(iter(cube.images.values())).width)
            context.add_cubemap(ContextKey.PANAORAMA_CUBENAME, pano.to_cubemap(face_w))
        except Exception as exc:
            self.log_warning(f"Cubemap not refreshed ({type(exc).__name__}: {exc})")
        return context

    def clean_up(self):
        if self._gen is not None:
            try:
                self._gen.close()
            except Exception:
                pass
            self._gen = None
