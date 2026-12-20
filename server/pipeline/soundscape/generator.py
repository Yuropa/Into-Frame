"""Where a sound comes from: an audio model behind one small interface, each take kept in a
content-addressed cache (model, prompt, seed, length), so scenes share sounds.

    gen = make_generator("ltx2", cache_dir, log)
    x = gen.take(prompt, seconds, seed)      # float32 (samples, 2) at RATE, or None

`ltx2` is the repo's video model, LTX-2.3, which makes stereo sound along with its clips; the
picture is small and thrown away. Another model is one more class with `_make` and an entry in
MODELS. Impacts it cannot give are synthesised (synth.py), and say so.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

RATE = 48000
TAIL = (" The sound is a clean close field recording: only this sound, no music, no voices, no talking. "
        "Static camera, real time, normal speed.")
NEGATIVE = ("music, melody, soundtrack, score, singing, speech, voice, talking, narration, crowd noise, beep, "
            "distorted audio, clipping, electrical hum, slow motion, camera movement, people, text, watermark")


def read_audio(path: Path) -> Optional[np.ndarray]:
    """The sound of a media file as float32 (samples, 2) at RATE, or None."""
    import av
    with av.open(str(path)) as c:
        if not c.streams.audio:
            return None
        rs = av.AudioResampler(format="fltp", layout="stereo", rate=RATE)
        parts = [f.to_ndarray() for fr in c.decode(c.streams.audio[0]) for f in rs.resample(fr)]
        parts += [f.to_ndarray() for f in rs.resample(None)]
    return np.concatenate(parts, 1).T.astype(np.float32) if parts else None


class AudioGenerator:
    name = "none"

    def __init__(self, cache_dir: Path, device=None, log: Callable[[str], None] = print):
        self.cache, self.device, self.log = Path(cache_dir), device, log
        self.made, self.seconds = 0, 0.0

    def path(self, prompt: str, seconds: float, seed: int) -> Path:
        h = hashlib.sha256(json.dumps([self.name, prompt, NEGATIVE, round(seconds, 2), seed]).encode()).hexdigest()[:20]
        return self.cache / "takes" / f"{h}.flac"

    def cached(self, prompt: str, seconds: float, seed: int) -> bool:
        return self.path(prompt + TAIL, seconds, seed).is_file()

    def take(self, prompt: str, seconds: float, seed: int) -> Optional[np.ndarray]:
        prompt = prompt.strip() + TAIL
        out = self.path(prompt, seconds, seed)
        if not out.is_file():
            t0 = time.time()
            x = self._make(prompt, seconds, seed)
            if x is None:
                return None
            from pipeline.soundscape.audio import write
            write(out, x)
            out.with_suffix(".json").write_text(json.dumps(dict(model=self.name, prompt=prompt, seconds=seconds, seed=seed)))
            self.made += 1; self.seconds += time.time() - t0
            self.log(f"  take {out.stem} ({prompt[:60]}...): {time.time() - t0:.0f} s")
        return read_audio(out)

    def _make(self, prompt, seconds, seed) -> Optional[np.ndarray]:
        raise NotImplementedError

    def close(self):
        pass


class LTX2Audio(AudioGenerator):
    name = "ltx2.3"
    FPS, STEPS, W, H = 24.0, 30, 512, 320

    _gen = None

    def _make(self, prompt, seconds, seed):
        if self._gen is None:
            from pipeline.video_generation.ltx2_client import LTX2VideoGenerator
            from pipeline.video_generation.video_generation import DEFAULT_QUANTIZATION
            # LTX-2.3 needs the card with the most memory, whatever the run's default device is
            # (on the 16 GB card every take ran out of memory)
            from util.device_utils import DeviceStrategy, preferred_device
            self.device, _ = preferred_device(DeviceStrategy.MEMORY)
            self._gen = LTX2VideoGenerator(self.device, quantization=DEFAULT_QUANTIZATION, camera_lora_strength=0.0)
        tmp = self.cache / "tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        clip = self._gen.generate(image=None, prompt=prompt, negative_prompt=NEGATIVE, temp_path=tmp, seed=seed, width=self.W, height=self.H,
                                  num_frames=int(round(seconds * self.FPS / 8)) * 8 + 1, frame_rate=self.FPS, num_inference_steps=self.STEPS)
        return read_audio(Path(clip))

    def close(self):
        if self._gen is not None:
            self._gen.close()
            self._gen = None


MODELS = {"ltx2": LTX2Audio}


def make_generator(model: str, cache_dir: Path, device=None, log=print) -> Optional[AudioGenerator]:
    if model in (None, "", "none"):
        return None
    if model not in MODELS:
        raise ValueError(f"audio_model {model!r}: not one of {sorted(MODELS)}")
    return MODELS[model](cache_dir, device, log)
