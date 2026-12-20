"""From a take to something that can be played: measure it, cut loops and single hits out of it,
and refuse what does not measure as it should. Nobody listens here: every verdict is a number.

  loop   the steadiest stretch, its end crossfaded into its start at equal power; refused for
         silence, clipping, a level that wanders, a seam that jumps, or (unless the sound is
         meant to have pitch) tones that stand out and speech-like voicing: music or a voice.
  shots  each clear onset with its tail, down to 40 dB under its peak or the next onset; refused
         for a weak or slow onset, no decay, clipping, or a spectral centre out of place.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage, signal

RATE = 48000
LOOP_RMS = 10 ** (-23 / 20)      # a loop's level in the file; its loudness in the scene is the block's level_db
SHOT_PEAK = 10 ** (-1.5 / 20)


def mono(x):
    return x if x.ndim == 1 else x.mean(1)


def _clean(x):
    return signal.sosfiltfilt(signal.butter(2, 30, "high", fs=RATE, output="sos"), np.asarray(x, np.float64), axis=0)


def _rms(x, win):
    n = len(x) // win
    return np.sqrt((x[:n * win].reshape(n, win) ** 2).mean(1) + 1e-20)


def db(v):
    return 20 * np.log10(np.maximum(v, 1e-10))


def centroid(x) -> float:
    f, p = signal.welch(mono(x), RATE, nperseg=min(4096, len(x)))
    keep = f > 40
    return float((f[keep] * p[keep]).sum() / max(p[keep].sum(), 1e-20))


def clipped(x) -> float:
    """Share of samples sitting on the ceiling."""
    m = np.abs(x).max()
    return float((np.abs(x) > 0.995 * m).mean()) if m > 0.98 else 0.0


def tonal_share(x) -> float:
    """Share of the energy (over 100 Hz) in narrow lines that stand 12 dB over the spectrum round
    them for a quarter of a second or more: near 0 for wind, water and leaves, high for music."""
    f, _, S = signal.stft(mono(x), RATE, nperseg=4096, noverlap=3072)
    P = np.abs(S[(f > 100) & (f < 8000)]) ** 2
    floor = ndimage.median_filter(P, size=(31, 1)) + 1e-14
    held = ndimage.minimum_filter1d((ndimage.uniform_filter1d(P / floor, 5, axis=1) > 16).astype(np.uint8), 9, axis=1)
    held = ndimage.maximum_filter1d(held, 9, axis=1).astype(bool)
    return float(P[held].sum() / max(P.sum(), 1e-20))


def voiced_share(x) -> float:
    """Share of 40 ms frames periodic at a voice's pitch (90-350 Hz, correlation over 0.6)."""
    y = signal.resample_poly(mono(x), 1, 6); fs = RATE // 6
    n = int(0.04 * fs); hop = n // 2; hits = total = 0
    gate = 0.3 * np.sqrt((y ** 2).mean())
    for i in range(0, len(y) - 2 * n, hop):
        a = y[i:i + 2 * n] - y[i:i + 2 * n].mean()
        total += 1
        if np.sqrt((a ** 2).mean()) < gate:
            continue
        c = np.correlate(a, a, "full")[2 * n - 1:]
        lo, hi = fs // 350, fs // 90
        k = lo + int(np.argmax(c[lo:hi]))
        if c[k] / max(c[0] * (1 - k / (2 * n)), 1e-12) > 0.6 and c[k] > c[k - 1] and c[k] > c[k + 1]:
            hits += 1
    return hits / max(total, 1)


def loop(take, seconds: float = 7.0, fade: float = 1.0, pitched: bool = False, lively: bool = False, sparse: bool = False):
    """(samples or None, measurements). `lively`: surf and gusts may swell; a steady bed may not.
    `sparse`: calls with quiet between them (birds), whose level cannot be steady."""
    x = _clean(take); m = mono(x)
    win = int(0.25 * RATE)
    env = _rms(m, win)
    want = int(round((seconds + fade) / 0.25))
    edge = 2                                             # the model's first and last half second can ramp
    want = min(want, len(env) - 2 * edge)
    info = dict(rms_db=round(float(db(np.sqrt((m ** 2).mean()))), 1), clipped=round(clipped(take), 5))
    if want * 0.25 < fade + 3:
        return None, dict(info, why="too short")
    if info["rms_db"] < -55:
        return None, dict(info, why="silent")
    if info["clipped"] > 2e-4:
        return None, dict(info, why="clipped")
    d = db(env)
    score = [np.std(d[i:i + want]) + 0.5 * abs(d[i:i + 4].mean() - d[i + want - 4:i + want].mean()) for i in range(edge, len(d) - edge - want + 1)]
    i0 = (edge + int(np.argmin(score))) * win
    y = x[i0:i0 + want * win]
    info["wander_db"] = round(float(np.std(db(_rms(mono(y), win)))), 2)
    k = int(fade * RATE); n = len(y) - k
    ramp = np.linspace(0, np.pi / 2, k)[:, None] if y.ndim > 1 else np.linspace(0, np.pi / 2, k)
    z = y[:n].copy()
    z[:k] = y[:k] * np.sin(ramp) + y[n:] * np.cos(ramp)   # plays on from sample n-1 into y[n]
    info.update(tonal=round(tonal_share(z), 3), voiced=round(voiced_share(z), 3), centroid_hz=round(centroid(z)), seconds=round(len(z) / RATE, 2))
    info.update(seam(z))
    z = z * (LOOP_RMS / np.sqrt((z ** 2).mean()))
    info["crest_db"] = round(float(db(np.abs(z).max() / LOOP_RMS)), 1)
    if np.abs(z).max() > 0.97:
        z = z * (0.97 / np.abs(z).max())
    info["file_rms_db"] = round(float(db(np.sqrt((z ** 2).mean()))), 1)
    why = None
    if not sparse and info["wander_db"] > (6.0 if lively else 3.0):
        why = "its level wanders"
    elif not pitched and info["tonal"] > 0.25:
        why = "tones stand out of it (music?)"
    elif not pitched and info["voiced"] > 0.35:
        why = "periodic at a voice's pitch"
    elif info["seam_db"] > max(3.0, 2.5 * info["usual_step_db"]) or info["seam_sample"] > 6:
        why = "the seam jumps"
    return (None if why else z.astype(np.float32)), dict(info, why=why)


def seam(z) -> dict:
    """The step over the loop's seam against the steps inside it: level (50 ms) and sample to sample."""
    m = mono(z); w = int(0.05 * RATE)
    e = db(_rms(m, w)); steps = np.abs(np.diff(e))
    jump = abs(db(np.sqrt((m[:w] ** 2).mean())) - db(np.sqrt((m[-w:] ** 2).mean())))
    ds = np.abs(np.diff(m))
    return dict(seam_db=round(float(jump), 2), usual_step_db=round(float(np.percentile(steps, 90)), 2),
                seam_sample=round(float(abs(m[0] - m[-1]) / max(np.percentile(ds, 95), 1e-9)), 2))


def onsets(m) -> list[int]:
    """Samples where the level leaps 10 dB over the 60 ms before it, 250 ms apart or more."""
    w = int(0.004 * RATE)
    e = db(_rms(m, w))
    back = 15
    before = np.array([np.median(e[max(i - back, 0):max(i - 1, 1)]) for i in range(len(e))])
    rise = e - before
    out, last, top = [], -10 ** 9, e.max()
    for i in np.argsort(-e):                       # loudest first, then whatever stands clear of it
        if e[i] < top - 22:
            break
        j = i
        while j > 0 and e[j - 1] > e[i] - 25 and i - j < 60 and rise[j] < 10:
            j -= 1
        if rise[j] < 10 or any(abs(j - o) < 62 for o in out):
            continue
        out.append(int(j))
    return [max(o - 1, 0) * w for o in sorted(out)]


def shots(take, spec: dict):
    """([samples...], [measurements...]) for every onset; refused ones are None."""
    x = _clean(take); m = mono(x)
    got, infos = [], []
    if clipped(take) > 5e-4:
        return [], [dict(why="clipped")]
    on = onsets(m)
    floor = float(np.percentile(db(_rms(m, int(0.02 * RATE))), 10))
    for q, i0 in enumerate(on):
        end = min(i0 + int(spec["longest_s"] * RATE), on[q + 1] - int(0.01 * RATE) if q + 1 < len(on) else len(m))
        seg = m[i0:end]
        if len(seg) < int(0.05 * RATE):
            infos.append(dict(at_s=round(i0 / RATE, 2), why="cut short")); got.append(None); continue
        w = int(0.005 * RATE)
        e = db(_rms(seg, w)); p = int(np.argmax(e))
        tail = np.where(e[p:] < max(e[p] - 40, floor + 2))[0]
        stop = (p + int(tail[0]) + 1) * w if len(tail) else len(seg)
        seg = seg[:max(stop, int(0.06 * RATE))]
        e = e[:max(len(seg) // w, p + 1)]
        info = dict(at_s=round(i0 / RATE, 2), seconds=round(len(seg) / RATE, 2), attack_ms=round((p + 1) * 5.0), over_floor_db=round(float(e[p] - floor), 1),
                    decay_db=round(float(e[p] - e[-min(4, len(e)):].mean()), 1), centroid_hz=round(centroid(seg)))
        lo, hi = spec.get("centroid_hz", (0, 1e9))
        why = None
        if info["over_floor_db"] < spec.get("clear_db", 18):
            why = "does not stand clear of the noise"
        elif info["attack_ms"] > spec.get("attack_ms", 50):
            why = "too slow an onset"
        elif info["seconds"] < spec.get("shortest_s", 0.0):
            why = "over too soon: a fragment"
        elif info["decay_db"] < 15:
            why = "does not die away"
        elif not lo <= info["centroid_hz"] <= hi:
            why = "its spectral centre is out of place"
        info["why"] = why; infos.append(info)
        if why:
            got.append(None); continue
        k = min(int(0.03 * RATE), len(seg) // 3)
        seg = seg.copy(); seg[-k:] *= np.cos(np.linspace(0, np.pi / 2, k)); seg[:48] *= np.linspace(0, 1, 48)
        got.append((seg * (SHOT_PEAK / np.abs(seg).max())).astype(np.float32))
    return got, infos
