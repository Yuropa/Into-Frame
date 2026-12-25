"""Clips for probes: image-to-video with a named backend (`ltx2` | `wan22_5b` | `cogvideox_5b` | `cosmos2_5_2b` | `gemini_omni`, paid), one generator
kept open across clips, each clip cached by what was asked and by which model made it."""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Callable

import numpy as np

NEGATIVE = ("camera movement, panning, zooming, handheld shake, new objects, scenery, landscape, people, animals, text, "
            "watermark, morphing, changing shape, growing, shrinking, flickering light, time-lapse, blurry, low quality")


class ClipMaker:
    def __init__(self, cache_dir: Path, temp_dir: Path, frames: int = 97, fps: float = 24.0, steps: int = 30, device=None,
                 video_model: str = "ltx2", log: Callable[[str], None] = print, video_usd: float = 0.0):
        self.cache_dir, self.temp_dir = Path(cache_dir), Path(temp_dir)
        self.frames, self.fps, self.steps, self.device, self.log = frames, fps, steps, device, log
        self.video_model = video_model or "ltx2"
        if self.video_model == "cogvideox_5b":       # the model's own length and rate: 49 frames at 8 fps, 50 steps
            from pipeline.video_generation.cogvideox_client import FPS, FRAMES
            self.frames, self.fps, self.steps = FRAMES, FPS, max(int(steps), 50)
        elif self.video_model == "cosmos2_5_2b":     # the model's own: 93 frames at 16 fps, 36 steps
            from pipeline.video_generation.cosmos_client import FPS, FRAMES, STEPS
            self.frames, self.fps, self.steps = FRAMES, FPS, max(int(steps), STEPS)
        elif self.video_model == "gemini_omni":      # paid per second: SECONDS at FPS, no steps; every clip is also kept in cache/video_api
            from pipeline.video_generation.gemini_omni_client import FPS, SECONDS
            self.frames, self.fps, self.steps = int(SECONDS * FPS), FPS, 0
        self.video_usd = float(video_usd)       # gemini_omni's spend cap for this run (0: it refuses to pay)
        self._gen = None
        self.seconds = 0.0
        self.made = 0
        self.stats: list[dict] = []          # per generated clip: seconds, peak VRAM where the backend reports it

    def frames_for(self, seconds=None) -> int:
        """The clip's frame count for a length in seconds (None: the maker's own). LTX-2 takes 8k+1 frames and
        Wan 2.2 4k+1; CogVideoX and Cosmos have one fixed length and keep it."""
        if seconds is None:
            return self.frames
        n = int(round(float(seconds) * self.fps))
        if self.video_model == "gemini_omni":
            from pipeline.video_generation.gemini_omni_client import SECONDS_RANGE
            if not SECONDS_RANGE[0] <= float(seconds) <= SECONDS_RANGE[1] or float(seconds) != int(seconds):
                raise ValueError(f"gemini_omni takes whole seconds from {SECONDS_RANGE[0]} to {SECONDS_RANGE[1]}, not {seconds}")
            return n
        if self.video_model in ("ltx2", "wan22_5b"):
            q = 8 if self.video_model == "ltx2" else 4
            return max(q * int(round((n - 1) / q)) + 1, q + 1)
        return self.frames

    def make(self, image: np.ndarray, prompt: str, seed: int = 0, negative: str = NEGATIVE, seconds=None) -> Path:
        """seconds: this clip's length (None: the maker's own). The cache key holds the frame count, so a clip of the
        maker's own length keeps the key it always had."""
        from PIL import Image
        frames = self.frames_for(seconds)
        key = [prompt, negative, seed, frames, self.steps, hashlib.sha256(image.tobytes()).hexdigest(), image.shape]
        if self.video_model != "ltx2":       # ltx2 keeps the key it always had, so its cached clips still hit
            key.append(self.video_model)
        h = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:20]
        out = self.cache_dir / "clips" / f"{h}.mp4"
        if out.is_file():
            return out
        if getattr(self, "cache_only", False):    # a re-read of clips already made: never start the model
            raise FileNotFoundError(f"clip {h} is not in the cache")
        if self._gen is None:
            from pipeline.video_generation.wan22_client import make_generator
            if self.device is None:
                from util.device_utils import DeviceStrategy, preferred_device
                self.device, _ = preferred_device(DeviceStrategy.MEMORY)
            kw = {}
            if self.video_model == "ltx2":
                from pipeline.video_generation.video_generation import DEFAULT_QUANTIZATION
                kw = dict(quantization=DEFAULT_QUANTIZATION, camera_lora_strength=1.0)
            elif self.video_model == "gemini_omni":
                kw = dict(cap_usd=self.video_usd)
            self._gen = make_generator(self.video_model, self.device, **kw)
        t0 = time.time()
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        kw = dict(seconds=int(round(frames / self.fps))) if self.video_model == "gemini_omni" else {}
        path = self._gen.generate(image=Image.fromarray(image), prompt=prompt, negative_prompt=negative, temp_path=self.temp_dir,
                                  seed=seed, width=image.shape[1], height=image.shape[0], num_frames=frames,
                                  frame_rate=self.fps, num_inference_steps=self.steps, **kw)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out)
        dt = time.time() - t0
        self.seconds += dt; self.made += 1
        st = dict(clip=h, seconds=round(dt, 1), **{k: v for k, v in (getattr(self._gen, "last", None) or {}).items() if k != "seconds"})
        self.stats.append(st)
        self.log(f"  clip {h} ({self.video_model}): {dt:.0f} s" + (f", peak {st['peak_vram_gb']} GB" if st.get("peak_vram_gb") else ""))
        return out

    def close(self):
        if self._gen is not None:
            self._gen.close()
            self._gen = None
