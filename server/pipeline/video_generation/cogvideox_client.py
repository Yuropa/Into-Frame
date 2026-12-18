"""CogVideoX-5B image-to-video (THUDM/CogVideoX-5b-I2V), in process.

The same call as LTX2VideoGenerator.generate, so a caller picks it by name (`video_model:
cogvideox_5b`). The model is fixed at 720x480, 49 frames, 8 fps (about 6 s); the clip is
made at that size and scaled back to the size asked for, so pixel positions in the first
frame (a waterline, a ball's start) hold in every frame. The frame rate written is the
model's own 8 fps, whatever was asked, so seconds read from the clip stay honest.

The text encoder is T5 v1.1 XXL, the same weights FLUX.1-dev carries as text_encoder_2, so
it is loaded from that snapshot when this repository's own copy is not cached. The tokenizer
is that snapshot's tokenizer_2 too (the same T5 vocabulary): it ships a tokenizer.json, so it
loads without sentencepiece, which this repository's own tokenizer needs. bfloat16 with
model CPU offload and a tiled VAE: one of text encoder, transformer and VAE on the card at a time.
"""
from __future__ import annotations

import time
from pathlib import Path

REPO = "THUDM/CogVideoX-5b-I2V"
FILES = "model_index.json,scheduler/*,transformer/*,vae/*"
T5_FALLBACK = ("black-forest-labs/FLUX.1-dev", "text_encoder_2", "tokenizer_2")
WIDTH, HEIGHT, FRAMES, FPS = 720, 480, 49, 8.0


class CogVideoXGenerator:
    def __init__(self, device, guidance_scale: float = 6.0, offload: str = "model") -> None:
        import torch
        from diffusers import CogVideoXImageToVideoPipeline
        from huggingface_hub import snapshot_download
        from transformers import T5EncoderModel, T5TokenizerFast
        self.device = torch.device(device)
        self.guidance_scale = float(guidance_scale)
        root = snapshot_download(repo_id=REPO, allow_patterns=FILES.split(","), local_files_only=True)
        if (Path(root) / "text_encoder" / "config.json").is_file():
            te = T5EncoderModel.from_pretrained(root, subfolder="text_encoder", torch_dtype=torch.bfloat16)
        else:
            te = T5EncoderModel.from_pretrained(T5_FALLBACK[0], subfolder=T5_FALLBACK[1], torch_dtype=torch.bfloat16, local_files_only=True)
        tok = T5TokenizerFast.from_pretrained(T5_FALLBACK[0], subfolder=T5_FALLBACK[2], local_files_only=True)
        self.pipe = CogVideoXImageToVideoPipeline.from_pretrained(root, text_encoder=te, tokenizer=tok, torch_dtype=torch.bfloat16)
        if offload == "sequential":
            self.pipe.enable_sequential_cpu_offload(device=self.device)
        elif offload == "model":
            self.pipe.enable_model_cpu_offload(device=self.device)
        else:
            self.pipe.to(self.device)
        self.pipe.vae.enable_tiling()
        self.pipe.vae.enable_slicing()
        self.pipe.set_progress_bar_config(disable=True)
        self.last = {}

    @classmethod
    def model_names(cls) -> list[str]:
        return [f"{REPO}::{FILES}", f"{T5_FALLBACK[0]}::{T5_FALLBACK[1]}/*,{T5_FALLBACK[2]}/*"]

    def generate(self, image, prompt: str, negative_prompt: str, temp_path: Path, seed: int = 0, width: int = 768, height: int = 512,
                 num_frames: int = 49, frame_rate: float = FPS, num_inference_steps: int = 50, on_progress=None) -> str:
        """num_frames and frame_rate are the model's own (49 at 8 fps) whatever is asked; width and height are the output size."""
        import torch
        if self.device.type == "cuda":
            torch.zeros(1, device=self.device)       # with CPU offload nothing is on the card yet: start its context first
            torch.cuda.reset_peak_memory_stats(self.device)
        t0 = time.time()

        def step_end(pipe, i, t, kw):
            if on_progress is not None:
                on_progress((i + 1) / max(num_inference_steps, 1))
            return kw
        frames = self.pipe(image=image.convert("RGB").resize((WIDTH, HEIGHT)), prompt=prompt, negative_prompt=negative_prompt,
                           height=HEIGHT, width=WIDTH, num_frames=FRAMES, num_inference_steps=num_inference_steps,
                           guidance_scale=self.guidance_scale, use_dynamic_cfg=True,
                           generator=torch.Generator("cpu").manual_seed(int(seed)), callback_on_step_end=step_end, output_type="np").frames[0]
        Path(temp_path).mkdir(parents=True, exist_ok=True)
        out = Path(temp_path) / f"cogvideox_{int(time.time() * 1000)}_{seed}.mp4"
        self._write(frames, out, FPS, (int(width), int(height)))
        self.last = dict(seconds=round(time.time() - t0, 1),
                         peak_vram_gb=round(torch.cuda.max_memory_allocated(self.device) / 2 ** 30, 2) if self.device.type == "cuda" else None,
                         frames=FRAMES, fps=FPS, size=[int(width), int(height)], steps=num_inference_steps)
        return str(out)

    @staticmethod
    def _write(frames, out: Path, fps: float, size) -> None:
        import cv2
        import numpy as np
        arr = np.asarray(frames)
        if arr.dtype != np.uint8:
            arr = (np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), tuple(size))
        if not vw.isOpened():
            raise RuntimeError(f"could not open a video writer for {out}")
        for f in arr:
            if (f.shape[1], f.shape[0]) != tuple(size):
                f = cv2.resize(f, tuple(size), interpolation=cv2.INTER_CUBIC)
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()

    def close(self) -> None:
        import gc
        import torch
        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
