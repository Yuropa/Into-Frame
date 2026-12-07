"""Surround review: an agent looks at the generated sphere for things that cannot be there.

WorldGen paints the unseen sphere from the photograph, and with nothing else to go on it
paints more of what the photograph shows. On a from-scratch build of Paris it put a second
Eiffel Tower, four times the size of the photographed one, behind the viewer. Colour
coherence (surround.py) cannot see that: a second tower is the picture's own colours.

One call is shown the panorama with the photograph's place on it outlined, and the
photograph. It lists what cannot be outside the outline, each with a box: a second copy of
a landmark or of the photograph's subject, the photograph repeated as a picture, an object
with no ground to stand on. The stage repaints those boxes with the fill model, prompted
from the Scene Plan, and asks again (PanoramaStage._review_surround). The reply is cached
in cache/surround_review/ by (panorama, photograph, model). Without a key, with no_api, or
past the spend cap there is no review and the panorama stands as generated.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image, ImageDraw

_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_VERSION = 1
TOOL_NAME = "record_surround_faults"
KINDS = ("repeated_landmark", "repeated_subject", "picture_in_picture", "impossible_object")

SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["faults", "summary"],
    "properties": {
        "faults": {"type": "array", "items": {
            "type": "object", "additionalProperties": False, "required": ["kind", "what", "box", "why"],
            "properties": {
                "kind": {"type": "string", "enum": list(KINDS)},
                "what": {"type": "string", "description": "the thing, in a few words"},
                "box": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
                        "description": "[x, y, w, h] as fractions of image 1, round the whole thing down to where it meets "
                                       "the ground; a thing that crosses the left/right edge gets one entry per side"},
                "why": {"type": "string", "description": "one line"},
            }}},
        "summary": {"type": "string", "description": "one sentence on the surround"},
    },
}

SYSTEM = """You check a generated 360 degree panorama before a 3D scene is built from it. Image 2 is a photograph. \
Image 1 is an equirectangular panorama an image model painted round it: the photograph sits inside the red outline, \
and everything outside the outline was invented. The left and right edges of image 1 are the same direction \
(directly behind the viewer); the bottom is the ground at the viewer's feet.

List only what cannot be there, outside the red outline:
- repeated_landmark: a second copy of a one-of-a-kind landmark the photograph shows (its tower, its monument, its \
peak, its bridge), anywhere else on the sphere, at any size.
- repeated_subject: the photograph's main subject painted again (the same boat, the same building, the same rock).
- picture_in_picture: the photograph, or part of it, hung as a framed picture, a screen or a billboard.
- impossible_object: a large object that floats, is cut off in mid-air, or stands in the sky.

Do not list ordinary continuation: more water, more trees, more buildings of the same kind, a road, a bridge deck \
or a quay under the viewer, clouds, the sun. Do not list anything inside the red outline. Do not list blur, \
stretching near the top and bottom, or seams. An empty list is the usual answer."""


def outlined(panorama: Image.Image, keep: np.ndarray, width: int = 2048) -> Image.Image:
    """The panorama at `width` with the outline of `keep` (True where the photograph is) in red."""
    from scipy.ndimage import binary_dilation, binary_erosion
    im = panorama.convert("RGB").resize((width, width // 2), Image.LANCZOS)
    k = np.asarray(Image.fromarray(keep.astype(np.uint8) * 255).resize(im.size, Image.NEAREST)) > 127
    edge = binary_dilation(k, iterations=2) & ~binary_erosion(k, iterations=1)
    a = np.asarray(im).copy()
    a[edge] = (255, 30, 30)
    return Image.fromarray(a)


def clean_faults(data: Any) -> list[dict]:
    """The agent's faults held to the schema: a known kind and a box inside the image."""
    out = []
    for f in (data.get("faults") or []) if isinstance(data, dict) else []:
        if not isinstance(f, dict) or f.get("kind") not in KINDS:
            continue
        b = f.get("box")
        if not isinstance(b, (list, tuple)) or len(b) != 4:
            continue
        try:
            x, y, w, h = (float(v) for v in b)
        except (TypeError, ValueError):
            continue
        x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
        w, h = min(w, 1.0 - x), min(h, 1.0 - y)
        if w < 0.004 or h < 0.004:
            continue
        out.append({"kind": f["kind"], "what": str(f.get("what") or "")[:120],
                    "box": [round(x, 4), round(y, 4), round(w, 4), round(h, 4)], "why": str(f.get("why") or "")[:300]})
    return out


def fault_mask(faults: list[dict], h: int, w: int, keep: Optional[np.ndarray] = None, grow: float = 0.12,
               max_fraction: float = 0.45) -> np.ndarray:
    """True where the panorama (h x w) is to be repainted: each fault's box grown by `grow` of
    its size (the box wraps round the left/right edge when grown past it), never the
    photograph (`keep`). Empty when the faults would repaint more than max_fraction of the
    sphere: that is another panorama, not a repair."""
    m = np.zeros((h, w), bool)
    for f in faults:
        x, y, bw, bh = f["box"]
        x0, x1 = (x - grow * bw) * w, (x + bw + grow * bw) * w
        y0, y1 = max(0, int((y - grow * bh) * h)), min(h, int(np.ceil((y + bh + grow * bh) * h)))
        cols = np.arange(int(np.floor(x0)), int(np.ceil(x1))) % w
        m[y0:y1, cols] = True
    if keep is not None:
        m &= ~keep
    return m if m.mean() <= max_fraction else np.zeros((h, w), bool)


def review_key(panorama: Image.Image, photo: Image.Image, model: str) -> str:
    h = hashlib.sha256(f"surround:v{SCHEMA_VERSION}:{model}:".encode())
    for im in (panorama, photo):
        small = im.convert("RGB").resize((256, 128), Image.BILINEAR)
        h.update(small.tobytes())
    return h.hexdigest()[:40]


class SurroundReviewer:
    def __init__(self, model: str = "anthropic:claude-sonnet-5-5", cache_dir: Optional[Path] = None,
                 max_usd_per_run: float = 0.5, no_api: bool = False, timeout_s: float = 300.0, retries: int = 1,
                 max_tokens: int = 2000, key_service: str = "anthropic", key_user: str = "3dcodeverse",
                 log: Optional[Callable[[str], None]] = None, warn: Optional[Callable[[str], None]] = None,
                 name: str = "Surround review"):
        from pipeline.scene_plan.client import PlanModel, SpendLedger
        self.model_id = str(model)
        self.cache_dir = Path(cache_dir) if cache_dir else _ROOT / "cache" / "surround_review"
        self.ledger = SpendLedger(self.cache_dir, max_usd_per_run)
        self.max_tokens = int(max_tokens)
        self.model = PlanModel(self.model_id, timeout_s=timeout_s, retries=retries, key_service=key_service,
                               key_user=key_user, no_api=no_api)
        self.log = log or (lambda s: None)
        self.warn = warn or self.log
        self.name = name

    def review(self, panorama: Image.Image, photo: Image.Image, keep: np.ndarray, plan_words: str = "",
               out_dir: Optional[Path] = None) -> Optional[list[dict]]:
        """The faults (possibly none), or None when there was no review."""
        from pipeline.scene_plan.client import NoApiError, SpendCapError
        key = review_key(panorama, photo, self.model_id)
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.is_file():
            try:
                record = json.loads(cache_file.read_text())
                self.log(f"{self.name}: cached review {cache_file.name[:16]} (no call)")
                return record["faults"]
            except (ValueError, KeyError):
                pass
        shown = outlined(panorama, keep)
        user = (f"The place: {plan_words}.\n" if plan_words else "") + "List what cannot be outside the red outline."
        if out_dir is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            shown.save(Path(out_dir) / f"surround_review_{key[:8]}.jpg", quality=88)
        try:
            self.ledger.check(0.1, self.name)
            reply = self.model.read_photo(shown, SYSTEM, user, TOOL_NAME, SCHEMA, self.max_tokens,
                                          extra_images=[photo.convert("RGB")], purpose="Record what cannot be in the surround.")
        except (NoApiError, SpendCapError) as exc:
            self.warn(f"{self.name}: {exc} -- the panorama stands as generated")
            return None
        except Exception as exc:  # noqa: BLE001
            self.warn(f"{self.name}: call failed ({type(exc).__name__}: {exc}) -- the panorama stands as generated")
            return None
        data = reply.data if isinstance(reply.data, dict) else {}
        faults = clean_faults(data)
        record = {"schema_version": SCHEMA_VERSION, "model": f"{reply.provider}:{reply.model}",
                  "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "faults": faults, "summary": str(data.get("summary", "")),
                  "usage": {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens, "usd": round(reply.usd, 4)}}
        self.ledger.record(self.name, reply, cache_file.name, "cache miss")
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(record, indent=2))
        self.log(f"{self.name}: answered in {reply.seconds:.0f} s, ~${reply.usd:.2f}; {len(faults)} fault(s); {record['summary']}")
        return faults
