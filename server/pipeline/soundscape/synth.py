"""Impacts, cracks and splashes made from physics instead of a model, for what the model cannot
give cleanly. An impact is a short contact pulse through the struck body's damped modes; a
crack is a burst of such pulses; a splash is a slap of noise and the bubbles it traps, each
ringing at Minnaert's frequency (3.26 / radius Hz, r in metres). Marked source "synthesis"."""
from __future__ import annotations

import numpy as np
from scipy import signal

RATE = 48000
# lowest mode (Hz), how the modes spread, their decay (s at the lowest mode) and its fall with
# frequency, contact time (ms), and the share of broadband noise in the blow
_BODY = {
    "stone": (1450, 1.35, 0.035, 0.6, 0.12, 0.35), "metal": (620, 1.48, 0.55, 0.35, 0.08, 0.12), "wood": (230, 1.55, 0.050, 0.7, 0.5, 0.25),
    "glass": (1900, 1.5, 0.16, 0.5, 0.06, 0.15), "earth": (75, 1.4, 0.045, 0.8, 4.0, 0.35), "gravel": (1100, 1.3, 0.02, 0.6, 0.2, 0.8),
}


def _pulse(ms: float) -> np.ndarray:
    n = max(int(RATE * ms / 1000), 3)
    return np.hanning(n + 2)[1:-1] / (n / 2)


def impact(struck: str, seed: int, longest: float = 0.8) -> np.ndarray:
    f0, spread, tau, fall, contact, noise = _BODY[struck]
    r = np.random.default_rng(seed)
    n = int(RATE * longest); t = np.arange(n) / RATE
    x = np.zeros(n)
    f = f0 * r.uniform(0.9, 1.12)
    for k in range(14):
        fk = f * spread ** k ** 0.9 * r.uniform(0.96, 1.04)
        if fk > 18000:
            break
        x += r.uniform(0.5, 1.0) / (1 + 0.35 * k) * np.exp(-t / (tau * (f0 / fk) ** fall)) * np.sin(2 * np.pi * fk * t + r.uniform(0, 6.28))
    x = signal.fftconvolve(x, _pulse(contact))[:n]
    x /= np.abs(x).max()
    b = r.normal(size=n) * np.exp(-t / (0.5 * tau if struck != "metal" else 0.012))
    sos = signal.butter(2, min(3.0 * f0, 15000), "low", fs=RATE, output="sos")
    b = signal.sosfilt(sos, b); b /= np.abs(b).max()
    return _finish((1 - noise) * x + noise * b)


def crack(seed: int, longest: float = 0.6, small: bool = False) -> np.ndarray:
    """Fibres giving way: a few hard ticks close together, thinning out."""
    r = np.random.default_rng(seed)
    n = int(RATE * longest); x = np.zeros(n)
    count = 3 if small else 14
    at = np.sort(r.exponential(0.006 if small else 0.05, count)); at -= at[0]
    for i, s in enumerate(at):
        k = impact("wood", int(r.integers(1 << 30)), 0.12)
        if small:
            k = signal.resample(k, len(k) // 4)
        i0 = int(s * RATE); m = min(len(k), n - i0)
        if m > 0:
            x[i0:i0 + m] += k[:m] * (1.0 if i == 0 else r.uniform(0.15, 0.6))
    return _finish(x)


def splash(seed: int, longest: float = 1.2, large: bool = False) -> np.ndarray:
    r = np.random.default_rng(seed)
    n = int(RATE * longest); t = np.arange(n) / RATE
    slap = r.normal(size=n) * np.exp(-t / (0.16 if large else 0.03)) * (1 - np.exp(-t / 0.004))
    slap = signal.sosfilt(signal.butter(2, [200, 3500 if large else 6000], "band", fs=RATE, output="sos"), slap)
    x = 0.8 * slap / np.abs(slap).max()
    for _ in range(90 if large else 14):
        rad = np.exp(r.uniform(np.log(0.0012), np.log(0.016 if large else 0.006)))
        f, s = 3.26 / rad, r.gamma(2.0, 0.16 if large else 0.06)
        i0 = int(s * RATE)
        if i0 >= n - 64:
            continue
        u = t[:n - i0]
        x[i0:] += 0.5 * (rad / 0.016) ** 0.5 * r.uniform(0.3, 1) * np.sin(2 * np.pi * f * u * (1 + 1.5 * u)) * np.exp(-u * f / 22) * (1 - np.exp(-u * 900))
    return _finish(x)


def _finish(x):
    k = min(int(0.02 * RATE), len(x) // 4)
    x = x.copy(); x[-k:] *= np.linspace(1, 0, k)
    return (x / max(np.abs(x).max(), 1e-9)).astype(np.float32)


def make(spec: dict, seed: int):
    """One variation of a sound spec, or None when nothing here can make it."""
    how = spec.get("synth")
    if how == "impact" and spec.get("struck") in _BODY:
        return impact(spec["struck"], seed, spec["longest_s"])
    if how == "crack":
        return crack(seed, spec["longest_s"], small=spec.get("stuff") == "stem")
    if how == "splash":
        return splash(seed, spec["longest_s"], large=spec.get("upto_j") is None)
    return None
