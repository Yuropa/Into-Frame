from path_utils import add_project_paths
add_project_paths()

import warnings
warnings.filterwarnings("ignore", message="No LoRA keys associated to CLIPTextModel")

import torch
import cv2
import numpy as np
import py360convert
import traceback
from pathlib import Path
from typing import Any
from PIL import Image

from remote_connection.remote_server import RemoteServer
from worldgen.pano_gen import build_pano_fill_model, gen_pano_fill_image
from worldgen.pano_depth import build_depth_model, pred_depth
from pano_utils import map_image_to_pano, perspective_rays, DEFAULT_HFOV_DEG

def _enforce_wrap_continuity(img: Image.Image, blend_px: int = 48) -> Image.Image:
    arr = np.array(img).astype(np.float32)
    w = arr.shape[1]
    t = np.linspace(1.0, 0.0, blend_px)[None, :, None]
    left_strip  = arr[:, :blend_px].copy()
    right_strip = arr[:, w - blend_px:].copy()
    avg = (left_strip + right_strip[:, ::-1]) / 2.0
    arr[:, :blend_px]     = left_strip  * (1 - t)          + avg          * t
    arr[:, w - blend_px:] = right_strip * (1 - t[:, ::-1]) + avg[:, ::-1] * t[:, ::-1]
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))

def _auto_low_vram() -> bool:
    if torch.cuda.is_available():
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        return total_gb < 24
    return False


class WorldGenPanoGenerator(RemoteServer):

    def setup(self):
        device_str = str(self.device)
        self.depth_model = build_depth_model(self.device)
        low_vram = _auto_low_vram()
        if low_vram:
            self.pano_model = build_pano_fill_model(device=device_str, low_vram=True)
        else:
            # build_pano_fill_model's standard path hands diffusers the LoRA's file path and
            # lets it guess the weight name, which it refuses to do offline (HF_HUB_OFFLINE=1).
            import os
            from huggingface_hub import hf_hub_download
            from worldgen.models.flux_pano_fill_pipeline import FluxFillPipeline
            lora = hf_hub_download(repo_id="LeoXie/WorldGen", filename="models--WorldGen-Flux-Lora/worldgen_img2scene.safetensors")
            pipe = FluxFillPipeline.from_pretrained("black-forest-labs/FLUX.1-Fill-dev", torch_dtype=torch.bfloat16)
            pipe.load_lora_weights(os.path.dirname(lora), weight_name=os.path.basename(lora))
            pipe.enable_model_cpu_offload()
            pipe.enable_vae_tiling()
            self.pano_model = pipe

    def _to_cubemap(self, pano_image: Image.Image) -> dict:
        cube_dict = py360convert.e2c(np.array(pano_image), face_w=512, cube_format="dict")
        return {
            k: Image.fromarray(np.clip(v, 0, 255).astype("uint8"))
            for k, v in cube_dict.items()
        }

    def _pano(self, input_image: Image.Image, seed: int, temp_path: Path, hfov_deg: float = DEFAULT_HFOV_DEG, caption: str = "") -> dict:
        self.report_progress(0.05, "Computing depth…")
        predictions = pred_depth(self.depth_model, input_image)

        # pred_depth assigns full-sphere equirectangular rays, which would
        # stretch the perspective input across the entire panorama. Replace with
        # rays matching the actual camera FOV so it occupies the right region.
        h, w = predictions["rgb"].shape[:2]
        predictions["rays"] = perspective_rays(h, w, hfov_deg, device=predictions["rgb"].device)

        self.report_progress(0.2, "Projecting image to panorama space…")
        pano_cond_img, cond_mask = map_image_to_pano(predictions, device=self.device)

        pano_w, pano_h = pano_cond_img.size

        self.report_progress(0.35, "Generating panorama fill…")
        pano_image = gen_pano_fill_image(
            self.pano_model,
            image=pano_cond_img,
            mask=cond_mask,
            prompt=caption,
            seed=seed,
            height=pano_h,
            width=pano_w,
        )

        self.report_progress(0.8, "Blending…")
        pano_image = pano_image.resize((pano_w, pano_h))
        mask_arr = np.array(cond_mask) / 255.0
        blended = (
            np.array(pano_image) * mask_arr[:, :, None]
            + np.array(pano_cond_img) * (1 - mask_arr[:, :, None])
        )
        pano_image = _enforce_wrap_continuity(Image.fromarray(blended.astype(np.uint8)))

        self.report_progress(0.9, "Projecting cubemap…")
        return {"image": pano_image, "faces": self._to_cubemap(pano_image)}

    def _fill(self, pano: Image.Image, mask: Image.Image, caption: str, seed: int) -> dict:
        """Repaint the masked part of an existing equirectangular panorama (mask white =
        repaint), conditioned on the rest of it, at the panorama's own size."""
        w, h = pano.size
        self.report_progress(0.1, "Filling panorama…")
        out = gen_pano_fill_image(self.pano_model, image=pano.convert("RGB"), mask=mask.convert("L"),
                                  prompt=caption, seed=seed, height=h, width=w)
        out = out.resize((w, h))
        m = np.array(mask.convert("L").resize((w, h)), dtype=np.float32)[..., None] / 255.0
        blended = np.array(out, dtype=np.float32) * m + np.array(pano.convert("RGB"), dtype=np.float32) * (1.0 - m)
        img = _enforce_wrap_continuity(Image.fromarray(blended.clip(0, 255).astype(np.uint8)))
        return {"image": img, "faces": self._to_cubemap(img)}

    def perform(self, action: str, temp_path: Path, input: Any) -> Any:
        if action == "fill":
            try:
                pano = input.get("image")
                mask = input.get("mask")
                if isinstance(pano, np.ndarray):
                    pano = Image.fromarray(pano)
                if isinstance(mask, np.ndarray):
                    mask = Image.fromarray(mask)
                return self._fill(pano, mask, input.get("caption", ""), int(input.get("seed", 0)))
            except Exception:
                traceback.print_exc()
                raise
        if action == "pano":
            try:
                input_image = input.get("image")
                if isinstance(input_image, np.ndarray):
                    input_image = Image.fromarray(input_image)
                fov = float(input.get("fov") or DEFAULT_HFOV_DEG)
                caption = input.get("caption", "")
                return self._pano(input_image, seed=int(input.get("seed", 0)), temp_path=temp_path, hfov_deg=fov, caption=caption)
            except Exception:
                traceback.print_exc()
                raise
        raise ValueError(f"Unknown action: {action}")


if __name__ == "__main__":
    WorldGenPanoGenerator.run()
