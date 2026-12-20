"""Cosmos-Predict2.5-2B image-to-world (nvidia/Cosmos-Predict2.5-2B, diffusers branch), in process.

NVIDIA's world model, trained for physically plausible motion. The same call as
LTX2VideoGenerator.generate, so a caller picks it by name (`video_model: cosmos2_5_2b`).
The model makes 1280x704, 93 frames; the model's own examples write them at 16 fps (about
5.8 s) and nothing in its config says otherwise. The clip is made at that size and scaled
back to the size asked for, so pixel positions in the first frame hold in every frame; the
frame rate written is the model's own whatever was asked, so seconds read from the clip stay honest.

The weights are gated (licence accepted on the Hugging Face account) and the pipeline needs
NVIDIA's guardrail, the `cosmos_guardrail` package and its models: the licence requires it,
and diffusers refuses to run without it. It is not stubbed out here; without the package the
generator raises on load with what to install. bfloat16 with model CPU offload: the text
encoder (Qwen2.5-VL 7B, about 16 GB) and the 2B transformer take turns on the card.
"""
from __future__ import annotations

import time
from pathlib import Path

REPO = "nvidia/Cosmos-Predict2.5-2B"
REVISION = "diffusers/base/post-trained"
GUARDRAIL = "nvidia/Cosmos-Guardrail1"     # the guardrail's current repository (the package's default is the older Cosmos-1.0-Guardrail)
WIDTH, HEIGHT, FRAMES, FPS, STEPS, GUIDANCE = 1280, 704, 93, 16.0, 36, 7.0


class CosmosGenerator:
    def __init__(self, device, guidance_scale: float = GUIDANCE, offload: str = "model") -> None:
        import torch
        try:
            from cosmos_guardrail import CosmosSafetyChecker
        except ImportError as e:
            raise RuntimeError("cosmos2_5_2b needs NVIDIA's guardrail, which its licence requires: install the "
                               f"`cosmos_guardrail` package and accept {GUARDRAIL} on Hugging Face") from e
        from diffusers import Cosmos2_5_PredictBasePipeline
        from huggingface_hub import snapshot_download
        self.device = torch.device(device)
        self.guidance_scale = float(guidance_scale)
        root = snapshot_download(repo_id=REPO, revision=REVISION, local_files_only=True)
        checker = CosmosSafetyChecker(checkpoint_id=GUARDRAIL)      # on: it checks the prompt and blurs faces in the clip
        self.pipe = Cosmos2_5_PredictBasePipeline.from_pretrained(root, safety_checker=checker, torch_dtype=torch.bfloat16)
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
        return [f"{REPO}@{REVISION}", f"{GUARDRAIL}::blocklist/*,face_blur_filter/Resnet50_Final.pth", "Qwen/Qwen3Guard-Gen-0.6B"]

    def generate(self, image, prompt: str, negative_prompt: str, temp_path: Path, seed: int = 0, width: int = 768, height: int = 512,
                 num_frames: int = FRAMES, frame_rate: float = FPS, num_inference_steps: int = STEPS, on_progress=None) -> str:
        """num_frames and frame_rate are the model's own (93 at 16 fps) whatever is asked; width and height are the output size."""
        import torch
        if self.device.type == "cuda":
            torch.zeros(1, device=self.device)       # with CPU offload nothing is on the card yet: start its context first
            torch.cuda.reset_peak_memory_stats(self.device)
        t0 = time.time()

        def step_end(pipe, i, t, kw):
            if on_progress is not None:
                on_progress((i + 1) / max(num_inference_steps, 1))
            return kw
        frames = self.pipe(image=image.convert("RGB").resize((WIDTH, HEIGHT)), video=None, prompt=prompt, negative_prompt=negative_prompt,
                           height=HEIGHT, width=WIDTH, num_frames=FRAMES, num_inference_steps=num_inference_steps,
                           guidance_scale=self.guidance_scale, generator=torch.Generator("cpu").manual_seed(int(seed)),
                           callback_on_step_end=step_end, output_type="np").frames[0]
        Path(temp_path).mkdir(parents=True, exist_ok=True)
        out = Path(temp_path) / f"cosmos_{int(time.time() * 1000)}_{seed}.mp4"
        from pipeline.video_generation.cogvideox_client import CogVideoXGenerator
        CogVideoXGenerator._write(frames, out, FPS, (int(width), int(height)))
        self.last = dict(seconds=round(time.time() - t0, 1),
                         peak_vram_gb=round(torch.cuda.max_memory_allocated(self.device) / 2 ** 30, 2) if self.device.type == "cuda" else None,
                         frames=FRAMES, fps=FPS, size=[int(width), int(height)], steps=num_inference_steps)
        return str(out)

    def close(self) -> None:
        import gc
        import torch
        self.pipe = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
