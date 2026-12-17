"""The built parts' colours held to the photograph's.

Inside the picture the built quay, trees and boats stand where the photograph has its own: rendered from the
photograph's place under the scene's fitted lights, each group's pixels give one gain a channel that brings them
to the photographed ones. All copies and all variants of a
group take it, also those outside the picture, so nothing changes at the picture's edge.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]


def photo_view(run_dir: Path, scene: dict, out: Path, width: int = 1500, timeout: float = 900) -> dict:
    """The photo view as render-scene draws it (the viewer's own light, shade and air) and each pixel's model."""
    out.mkdir(parents=True, exist_ok=True)
    sc = out / "scene.json"
    sc.write_text(json.dumps(scene))
    cmd = [sys.executable, str(ROOT / "scripts" / "render-scene.py"), str(run_dir), "--out", str(out), "--views", "photo", "--width", str(width),
           "--light-passes", "--no-grass", "--scene", str(sc)]
    res = subprocess.run(cmd, cwd=str(ROOT / "server"), capture_output=True, text=True, timeout=timeout, env=dict({"PYOPENGL_PLATFORM": "egl"}, **os.environ))
    if res.returncode != 0:
        raise RuntimeError("render failed: " + (res.stderr or res.stdout)[-600:])
    ids = np.load(out / "photo_object_ids.npy")
    built = np.asarray(Image.open(out / "photo.png").convert("RGB").resize(ids.shape[::-1]), np.float32) / 255.0
    return dict(built=built, ids=ids, keys=json.loads((out / "photo_object_ids.json").read_text()))


def foliage(photo: np.ndarray) -> np.ndarray:
    """Pixels of a photograph (0..1) that are leaves: green to yellow, saturated."""
    mx, mn = photo.max(-1), photo.min(-1)
    r, g, b = photo[..., 0], photo[..., 1], photo[..., 2]
    hue = np.degrees(np.arctan2(np.sqrt(3.0) * (g - b), 2 * r - g - b)) % 360.0
    return (hue >= 45) & (hue <= 170) & ((mx - mn) / np.maximum(mx, 1e-3) >= 0.25) & (mx >= 0.08)


def gains(photo: np.ndarray, p: dict, groups: dict, now: dict, common: float = 1.0, min_px: int = 400) -> dict:
    """{group: {"gain", "photo", "built", "after", "n_px"}}: per channel, in linear light, the photograph's median over
    the built one, on top of the gain a group has `now` ({mesh key: gain}, else `common`). groups: name -> (mesh keys,
    leafy?, (least, most) change); a leafy group is measured on photographed leaves, any other on what is not."""
    leaves, want, built, out = foliage(photo), np.clip(photo, 0, 1) ** 2.2, np.clip(p["built"], 0, 1) ** 2.2, {}
    index = {k[1]: i for i, k in enumerate(p["keys"], 1) if isinstance(k, (list, tuple)) and len(k) == 2 and k[0] == "mesh"}
    for name, (keys, leafy, (least, most)) in groups.items():
        here = [k for k in keys if k in index]
        m = np.isin(p["ids"], [index[k] for k in here]) & (leaves if leafy else ~leaves)
        if not here or int(m.sum()) < min_px:
            continue
        a, b = np.median(want[m], axis=0), np.median(built[m], axis=0)
        g = np.clip(a / np.maximum(b, 1e-4), least, most)
        back = lambda x: [round(float(v), 3) for v in np.clip(x, 0, 1) ** (1 / 2.2)]  # noqa: E731
        was = np.median([now.get(k) or [common] * 3 for k in here], axis=0)
        out[name] = {"gain": [round(float(v), 3) for v in g * was], "photo": back(a), "built": back(b), "after": back(b * g), "n_px": int(m.sum())}
    return out
