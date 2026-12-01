"""Whether the generated sphere continues the picture, and a refill for when it does not.

WorldGen places the picture on the horizon and paints the rest of the sphere from it. Two
things can make that wrong:

- The surround is another place. Van Gogh's Irises, a close view of a flower bed with no sky
  and no horizon, came back as a brown room with the painting on its wall. A surround that
  continues the picture shares its colours at the picture's own latitudes
  (surround_coherence: Paris, Shark Fin, Mount Rainier, Iceland, San Francisco 0.58 to 0.65,
  a painted Paris street 0.49, the brown room 0.20).
- The camera looked steeply down or up, so the picture's centre is not on the horizon. Only a
  sea horizon measures that (PanoramaStage._measure_pitch); when there is none and the Scene
  Plan's pitch puts the horizon outside the frame, the plan's pitch is the evidence there is.

Both are repaired the same way: the picture is put where it belongs on the sphere and the
rest is repainted by WorldGen's fill model, prompted from the Scene Plan."""
from __future__ import annotations

import re

import numpy as np


def _dirs(h: int, w: int):
    lat = (0.5 - (np.arange(h) + 0.5) / h) * np.pi
    lon = ((np.arange(w) + 0.5) / w - 0.5) * 2.0 * np.pi
    lon, lat = np.meshgrid(lon, lat)
    return np.sin(lon) * np.cos(lat), np.sin(lat), np.cos(lon) * np.cos(lat)


def photo_mask(h: int, w: int, hfov_deg: float, vfov_deg: float, pitch_down_deg: float = 0.0,
               shrink_deg: float = 0.0) -> np.ndarray:
    """True where an equirectangular panorama (h x w) shows the picture, for a camera looking
    pitch_down_deg below the horizon."""
    x, y, z = _dirs(h, w)
    t = np.radians(pitch_down_deg)
    yc = y * np.cos(t) + z * np.sin(t)
    zc = -y * np.sin(t) + z * np.cos(t)
    tx = np.tan(np.radians(max(hfov_deg / 2.0 - shrink_deg, 0.1)))
    ty = np.tan(np.radians(max(vfov_deg / 2.0 - shrink_deg, 0.1)))
    zs = np.maximum(zc, 1e-6)
    return (zc > 0) & (np.abs(x / zs) < tx) & (np.abs(yc / zs) < ty)


def surround_coherence(panorama_rgb, photo_rgb, hfov_deg: float, vfov_deg: float,
                       pitch_down_deg: float = 0.0, margin_deg: float = 6.0,
                       reach_deg: float = 70.0, bins: int = 6) -> float:
    """Colour-histogram intersection (0 to 1) between the picture and the panorama beside it:
    the picture's own latitudes, from margin_deg outside its sides to reach_deg further."""
    from PIL import Image
    pano = panorama_rgb if isinstance(panorama_rgb, Image.Image) else Image.fromarray(np.asarray(panorama_rgb))
    photo = photo_rgb if isinstance(photo_rgb, Image.Image) else Image.fromarray(np.asarray(photo_rgb))
    a = np.asarray(pano.convert("RGB").resize((1024, 512)), np.float32)
    p = np.asarray(photo.convert("RGB").resize((256, max(8, int(256 * photo.height / photo.width)))), np.float32)
    h, w = a.shape[:2]
    lat = (0.5 - (np.arange(h) + 0.5) / h) * 180.0
    lon = ((np.arange(w) + 0.5) / w - 0.5) * 360.0
    rows = np.abs(lat + pitch_down_deg) < vfov_deg / 2.0
    cols = (np.abs(lon) > hfov_deg / 2.0 + margin_deg) & (np.abs(lon) < hfov_deg / 2.0 + margin_deg + reach_deg)
    side = a[np.ix_(rows, cols)].reshape(-1, 3)
    if len(side) == 0:
        return 1.0

    def hist(v):
        q = np.clip((v / 256.0 * bins).astype(int), 0, bins - 1)
        k = np.bincount(q[:, 0] * bins * bins + q[:, 1] * bins + q[:, 2], minlength=bins ** 3).astype(np.float64)
        return k / max(k.sum(), 1.0)

    return float(np.minimum(hist(side), hist(p.reshape(-1, 3))).sum())


def plan_body(plan) -> dict:
    if not isinstance(plan, dict):
        return {}
    return plan.get("plan") if isinstance(plan.get("plan"), dict) else plan


def plan_pitch_down(plan, vfov_deg: float, margin_deg: float = 2.0, max_deg: float = 40.0) -> float:
    """The Scene Plan's camera pitch as degrees looking down (negative: up), when it puts the
    horizon outside the frame by more than margin_deg; else 0. A pitch inside the frame's own
    half-height leaves the horizon in the picture, where a measurement would have found it."""
    cam = plan_body(plan).get("camera")
    try:
        p = -float(cam.get("pitch_deg"))
    except (AttributeError, TypeError, ValueError):
        return 0.0
    if abs(p) <= vfov_deg / 2.0 + margin_deg:
        return 0.0
    return float(np.clip(p, -max_deg, max_deg))


def is_painted(plan, caption: str = "") -> bool:
    """Whether the Scene Plan (or the caption) says the picture is a painting or drawing and
    not a photograph."""
    body = plan_body(plan)
    place = body.get("place") if isinstance(body.get("place"), dict) else {}
    text = " ".join(str(v) for v in (place.get("kind"), place.get("because"), caption) if v).lower()
    # Not "painted": San Francisco's Painted Ladies are photographed houses.
    return bool(re.search(r"\b(painting|not a photograph|oil on canvas|watercolou?r|drawing|illustration|"
                          r"fresco|woodblock print|engraving)\b", text))


def surround_prompt(plan, caption: str = "", max_chars: int = 600) -> str:
    """The fill prompt: the plan's panorama prompt without its bracketed asides ("(painting,
    not a photograph)" makes the generator hang a picture on a wall), and for a painted
    picture, the instruction to keep painting."""
    from pipeline.panorama.plan_prompt import panorama_prompt
    text = re.sub(r"\s*\([^)]*\)", "", panorama_prompt(plan, max_chars=max_chars)).strip()
    if is_painted(plan, caption):
        text = ("The same scene continued all round the viewer in the same hand-painted style, "
                "brushwork and colours. " + text).strip()
    return text[:max_chars]
