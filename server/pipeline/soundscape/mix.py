"""A bundle's sounds as one stereo track, heard from a camera: for a rendered video.

    x = mix(bundle_dir, seconds, camera=None, lap=False)     # float32 (samples, 2) at RATE, or None
    write_wav(path, x); mux(mp4_in, wav, mp4_out)

The same model of loudness as Unity's IFSound (docs/viewer/FORMAT.md "sounds"): a level in dB at
1 m, less 20 log10(distance), faded out toward `audible_m`, played at the share `SQUEEZE` of its
difference from `full_scale_db`. Each source is placed by equal-power panning on the camera's
right, a little quieter and duller behind, and delayed by its distance at the speed of sound.
Ambience is the stereo bed as it is. Movers go along their courses as the renderers move them
(render-scene sails a course once; the web viewer laps it after a 20 s pause: `lap`). Wind and
waves are the photographed day's, so `wind` and `water` sounds play at their level; an engine
(`speed`) is heard only while its boat moves. Occasional sounds fall at random (a fixed seed).
The mix is then brought to TARGET_DBFS RMS, gently limited: a video has no volume knob.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

RATE = 48000
SQUEEZE = 0.5
SOUND_MS = 343.0
TARGET_DBFS, MAX_MAKEUP_DB = -20.0, 30.0
BLOCK_S = 1.0 / 50


def _read(path: Path) -> np.ndarray | None:
    from pipeline.soundscape.generator import read_audio
    try:
        return read_audio(path)
    except Exception:  # noqa: BLE001
        return None


def _mover_track(mv: dict, t: np.ndarray, lap: bool) -> tuple[np.ndarray, np.ndarray]:
    """(positions [n, 3], moving [n] bool) of one mover at times t, as the renderers pose it."""
    base = np.array(((mv.get("base") or {}).get("position")) or [0, 0, 0], float)
    m = mv.get("motion") or {}
    P = np.repeat(base[None], len(t), 0)
    moving = np.zeros(len(t), bool)
    if m.get("type") == "floating_underway" and isinstance(m.get("path"), list) and len(m["path"]) >= 2:
        path = np.asarray(m["path"], float)
        seg = np.hypot(*np.diff(path, axis=0).T)
        cum = np.r_[0.0, np.cumsum(seg)]
        L, sp = float(cum[-1]), float(m.get("speedMs") or 2.0)
        if lap:
            d = np.minimum(sp * (t % (L / sp + 20.0)), L)
        else:
            d = np.minimum(sp * t, L)
        i = np.clip(np.searchsorted(cum, d) - 1, 0, len(seg) - 1)
        a = (d - cum[i]) / np.maximum(seg[i], 1e-9)
        xz = path[i] + a[:, None] * (path[i + 1] - path[i])
        P[:, 0], P[:, 2] = xz[:, 0], xz[:, 1]
        moving = d < L - 1e-6
    return P, moving


def _loop(x: np.ndarray, n: int, start: int) -> np.ndarray:
    idx = (start + np.arange(n)) % len(x)
    return x[idx]


def _dull(x: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """A one-pole low-pass mixed in by `amount` (0..1, per sample): what is behind the head."""
    if not np.any(amount > 0.01):
        return x
    from scipy.signal import lfilter
    y = lfilter([0.25], [1.0, -0.75], x)
    return x * (1 - amount) + y * amount


def mix(bundle: Path, seconds: float, camera: dict | None = None, lap: bool = False, seed: int = 0, log=print) -> np.ndarray | None:
    bundle = Path(bundle)
    man = json.loads((bundle / "manifest.json").read_text())
    if not (man.get("sounds") or {}).get("file"):
        return None
    doc = json.loads((bundle / man["sounds"]["file"]).read_text())
    inst = json.loads((bundle / man.get("instances", "instances.json")).read_text())
    movers = inst.get("movers") or []
    cam = camera or man.get("camera") or {}
    ear = np.array(cam.get("position") or [0, 0, 0], float)
    fwd = np.array(cam.get("forward") or [0, 0, 1], float); fwd /= max(np.linalg.norm(fwd), 1e-9)
    up = np.array(cam.get("up") or [0, 1, 0], float)
    right = np.cross(fwd, up); right /= max(np.linalg.norm(right), 1e-9)      # GL frame: forward x up points right
    full = float(doc.get("full_scale_db", 80.0))
    n = int(round(seconds * RATE))
    t = np.arange(n) / RATE
    out = np.zeros((n, 2), np.float32)
    rng = np.random.default_rng(seed)
    blocks = np.arange(0, n, int(BLOCK_S * RATE))
    tb = blocks / RATE
    made = []

    def gain_db(level):
        return (level - full) * SQUEEZE

    for s in doc.get("sounds") or []:
        role = s.get("role")
        if role not in ("ambience", "emitter"):
            continue
        clips = [c for c in (_read(bundle / f["file"]) for f in s.get("files") or []) if c is not None and len(c)]
        if not clips:
            continue
        level = float(s.get("level_db", 50.0))
        if role == "ambience":
            x = _loop(clips[0], n, int(rng.integers(len(clips[0]))))
            out += x * (10 ** (gain_db(level) / 20))
            made.append((s["id"], "bed", gain_db(level)))
            continue
        audible = max(float(s.get("audible_m", 60.0)), 1.0)
        srcs = []                                   # (positions per block [B, 3], on per block [B])
        for mi in s.get("movers") or []:
            if 0 <= mi < len(movers):
                P, moving = _mover_track(movers[mi], tb, lap)
                on = moving if s.get("driven_by") == "speed" else np.ones(len(tb), bool)
                srcs.append((P, on))
        pts = np.asarray(s.get("points") or [], float).reshape(-1, 3)
        if len(pts):
            if s.get("place") == "nearest":
                # one wide thing, from its nearest part, in the direction most of it lies
                to = pts - ear
                r = np.maximum(np.linalg.norm(to, axis=1), 0.5)
                w = 1 / r ** 2
                mean = (to / r[:, None] * w[:, None]).sum(0) / w.sum()
                d = r.min()
                P = ear + (mean / max(np.linalg.norm(mean), 1e-6)) * d
                srcs.append((np.repeat(P[None], len(tb), 0), np.ones(len(tb), bool) if s.get("driven_by") != "speed" else np.zeros(len(tb), bool)))
            elif s.get("driven_by") != "speed":
                for p in pts:
                    srcs.append((np.repeat(p[None], len(tb), 0), np.ones(len(tb), bool)))
        loudest = -200.0
        for P, on in srcs:
            to = P - ear
            d = np.maximum(np.linalg.norm(to, axis=1), 1.0)
            u = to / d[:, None]
            at_ear = level - 20 * np.log10(d)
            edge = 1 - np.clip((d / audible - 0.7) / 0.3, 0, 1) ** 2 * (3 - 2 * np.clip((d / audible - 0.7) / 0.3, 0, 1))
            g = 10 ** (gain_db(at_ear) / 20) * edge * on
            if g.max() < 1e-5:
                continue
            loudest = max(loudest, float(20 * np.log10(g.max() + 1e-12)))
            pan = np.clip(u @ right, -1, 1)
            behind = np.clip(-(u @ fwd), 0, 1)
            gl, gr = np.cos((pan + 1) * math.pi / 4), np.sin((pan + 1) * math.pi / 4)
            back = 1 - 0.3 * behind
            # per sample, by interpolating the blocks
            gs = np.interp(t, tb, g * back)
            L = np.interp(t, tb, gl) * gs
            R = np.interp(t, tb, gr) * gs
            delay = int(round(float(np.median(d)) / SOUND_MS * RATE))
            if s.get("mode") == "occasional":
                x = np.zeros(n, np.float32)
                every = max(float(s.get("every_s", 30.0)), 1.0)
                k = rng.exponential(every) * 0.5
                while k < seconds:
                    c = clips[int(rng.integers(len(clips)))].mean(1)
                    a = int(k * RATE) + delay
                    if a < n:
                        m = min(len(c), n - a)
                        x[a:a + m] += c[:m]
                    k += rng.exponential(every) + 1.0
            else:
                c = clips[int(rng.integers(len(clips)))].mean(1)
                x = _loop(c, n, int(rng.integers(len(c))))
            amount = np.interp(t, tb, 0.6 * behind)
            if np.any(amount > 0.01):
                x = _dull(x.astype(np.float64), amount).astype(np.float32)
            out[:, 0] += x * L
            out[:, 1] += x * R
        if loudest > -200:
            made.append((s["id"], f"{len(srcs)} source(s)", loudest))
    rms = float(np.sqrt(np.mean(out ** 2)))
    if rms < 1e-7:
        log("mix: silent")
        return out
    makeup = min(TARGET_DBFS - 20 * math.log10(rms), MAX_MAKEUP_DB)
    out *= 10 ** (makeup / 20)
    peak = float(np.abs(out).max())
    if peak > 0.9:                                  # a soft knee above -1 dBFS
        out = np.tanh(out / 0.9) * 0.9
    log(f"mix: {len(made)} sound(s) " + ", ".join(f"{i} {w} {db:+.0f} dB" for i, w, db in made) + f"; makeup {makeup:+.1f} dB")
    return out.astype(np.float32)


def write_wav(path: Path, x: np.ndarray) -> Path:
    import wave
    path = Path(path)
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2); w.setsampwidth(2); w.setframerate(RATE)
        w.writeframes(pcm.tobytes())
    return path


def mux(video: Path, x: np.ndarray, out: Path) -> Path:
    """The video with the track as AAC; the picture's packets are copied as they are (PyAV: there
    is no ffmpeg binary here)."""
    import av
    with av.open(str(video)) as src, av.open(str(out), mode="w") as dst:
        vin = src.streams.video[0]
        vout = dst.add_stream_from_template(vin)
        aout = dst.add_stream("aac", rate=RATE, layout="stereo")
        aout.bit_rate = 192000
        for pkt in src.demux(vin):
            if pkt.dts is None:
                continue
            pkt.stream = vout
            dst.mux(pkt)
        pcm = np.ascontiguousarray(np.clip(x, -1, 1).T.astype(np.float32))
        step = 1024
        for k in range(0, pcm.shape[1], step):
            fr = av.AudioFrame.from_ndarray(np.ascontiguousarray(pcm[:, k:k + step]), format="fltp", layout="stereo")
            fr.sample_rate = RATE
            fr.pts = k
            for p in aout.encode(fr):
                dst.mux(p)
        for p in aout.encode(None):
            dst.mux(p)
    return Path(out)
