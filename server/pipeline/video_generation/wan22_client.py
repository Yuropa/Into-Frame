"""Wan 2.2 TI2V-5B image-to-video (Wan-AI/Wan2.2-TI2V-5B-Diffusers, Apache-2.0), in process.

The same call as LTX2VideoGenerator.generate, so a caller picks a backend by name
(`video_model: ltx2 | wan22_5b`). The 5B model conditions on a first frame through
diffusers' WanImageToVideoPipeline (`expand_timesteps`: the first latent frame is the
encoded image and is held at timestep 0); it has no image encoder. It runs in the main
environment (diffusers 0.38), in bfloat16 with model CPU offload, so only one of text
encoder, transformer and VAE is on the card at a time (peak about the transformer plus a
clip's activations). Width and height must be multiples of 32, frames 4k + 1, 24 fps.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

REPO = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
# what diffusers loads; the repository's pictures and example image are left out
FILES = "model_index.json,scheduler/*,text_encoder/*,tokenizer/*,transformer/*,vae/*"
VIDEO_MODELS = ("ltx2", "wan22_5b", "cogvideox_5b", "cosmos2_5_2b", "gemini_omni")


class Wan22VideoGenerator:
    def __init__(self, device, guidance_scale: float = 5.0, offload: str = "model") -> None:
        import torch
        from diffusers import AutoencoderKLWan, WanImageToVideoPipeline
        self.device = torch.device(device)
        self.guidance_scale = float(guidance_scale)
        # the snapshot's own folder: only the files diffusers loads were fetched (FILES), and a
        # pipeline asked for by repository name offline refuses a partly cached repository
        from huggingface_hub import snapshot_download
        root = snapshot_download(repo_id=REPO, allow_patterns=FILES.split(","), local_files_only=True)
        vae = AutoencoderKLWan.from_pretrained(root, subfolder="vae", torch_dtype=torch.float32)
        self.pipe = WanImageToVideoPipeline.from_pretrained(root, vae=vae, torch_dtype=torch.bfloat16)
        if offload == "sequential":
            self.pipe.enable_sequential_cpu_offload(device=self.device)
        elif offload == "model":
            self.pipe.enable_model_cpu_offload(device=self.device)
        else:
            self.pipe.to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.last = {}

    @classmethod
    def model_names(cls) -> list[str]:
        return [f"{REPO}::{FILES}"]

    def generate(self, image, prompt: str, negative_prompt: str, temp_path: Path, seed: int = 0, width: int = 768, height: int = 512,
                 num_frames: int = 121, frame_rate: float = 24.0, num_inference_steps: int = 30, on_progress=None) -> str:
        import torch
        if width % 32 or height % 32:
            raise ValueError(f"Wan 2.2 5B needs width and height in multiples of 32, got {width}x{height}")
        if (num_frames - 1) % 4:
            raise ValueError(f"Wan 2.2 5B needs 4k + 1 frames, got {num_frames}")
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        t0 = time.time()

        def step_end(pipe, i, t, kw):
            if on_progress is not None:
                on_progress((i + 1) / max(num_inference_steps, 1))
            return kw
        frames = self.pipe(image=image.convert("RGB").resize((width, height)), prompt=prompt, negative_prompt=negative_prompt, height=height, width=width,
                           num_frames=num_frames, num_inference_steps=num_inference_steps, guidance_scale=self.guidance_scale,
                           generator=torch.Generator("cpu").manual_seed(int(seed)), callback_on_step_end=step_end, output_type="np").frames[0]
        Path(temp_path).mkdir(parents=True, exist_ok=True)
        out = Path(temp_path) / f"wan22_{int(time.time() * 1000)}_{seed}.mp4"
        self._write(frames, out, frame_rate)
        self.last = dict(seconds=round(time.time() - t0, 1),
                         peak_vram_gb=round(torch.cuda.max_memory_allocated(self.device) / 2 ** 30, 2) if self.device.type == "cuda" else None,
                         frames=num_frames, size=[width, height], steps=num_inference_steps)
        return str(out)

    @staticmethod
    def _write(frames, out: Path, fps: float) -> None:
        """mp4 through OpenCV (diffusers' own exporter wants imageio-ffmpeg, which is not installed)."""
        import cv2
        import numpy as np
        arr = np.asarray(frames)
        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        h, w = arr.shape[1:3]
        vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
        if not vw.isOpened():
            raise RuntimeError(f"could not open a video writer for {out}")
        for f in arr:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()

    def close(self) -> None:
        import gc
        import torch
        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def make_generator(video_model: str, device, **ltx_kwargs):
    """The generator for a backend name. ltx_kwargs go to LTX2VideoGenerator."""
    if video_model == "wan22_5b":
        return Wan22VideoGenerator(device)
    if video_model == "cogvideox_5b":
        from pipeline.video_generation.cogvideox_client import CogVideoXGenerator
        return CogVideoXGenerator(device)
    if video_model == "cosmos2_5_2b":
        from pipeline.video_generation.cosmos_client import CosmosGenerator
        return CosmosGenerator(device)
    if video_model == "gemini_omni":         # paid, over the Gemini API: kw store / ledger / cap_usd
        from pipeline.video_generation.gemini_omni_client import GeminiOmniGenerator
        return GeminiOmniGenerator(device, **ltx_kwargs)
    if video_model in (None, "", "ltx2"):
        from pipeline.video_generation.ltx2_client import LTX2VideoGenerator
        return LTX2VideoGenerator(device, **ltx_kwargs)
    raise ValueError(f"unknown video_model {video_model!r} (one of {VIDEO_MODELS})")


def model_names_for(video_model: Optional[str]) -> list[str]:
    if video_model == "gemini_omni":
        return []
    if video_model == "wan22_5b":
        return Wan22VideoGenerator.model_names()
    if video_model == "cogvideox_5b":
        from pipeline.video_generation.cogvideox_client import CogVideoXGenerator
        return CogVideoXGenerator.model_names()
    if video_model == "cosmos2_5_2b":
        from pipeline.video_generation.cosmos_client import CosmosGenerator
        return CosmosGenerator.model_names()
    from pipeline.video_generation.ltx2_client import LTX2VideoGenerator
    return LTX2VideoGenerator.model_names()
