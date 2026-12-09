"""Material Director: the agent's call on what each invented surface is made of.

A scene built from one photograph has two kinds of surface. Some carry the photograph (the
terrain plate, the projected blocks, the meshes reconstructed from crops); the rest are
invented outside the frame (a quay wall, a bridge deck, a street of facades, lamps) and
textured from prompts. The invented ones looked out of place: each got a generated texture
moved to the picture's palette, whether or not the photograph already shows that very
material a hundred metres away.

One call decides, per invented surface:

  share     the photograph shows this material on a named thing (the embankment wall, the
            bridge, a roof): the surface is built from those pixels (share.py), so the
            invented wall is the photographed wall's stone.
  transfer  nothing in the photograph shows that material's surface: the generated texture
            is redrawn in the look of the nearest related surface the agent names, however
            thin (transfer.py: a style-only image reference; a thin strip gives its colour
            and the photograph as a whole the look).

The agent may say that nothing in the photograph is a valid source. Its reply is cached in
cache/material_director/ by (photograph, surfaces, sources, model); a rerun costs nothing.
Without a key, with no_api, or past the spend cap there is no plan and every consumer keeps
what it did before.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Callable, Optional

from PIL import Image, ImageDraw, ImageFont

_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_VERSION = 3
TOOL_NAME = "record_materials"

BOX = {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
       "description": "[x, y, w, h] as fractions of the photograph, or null"}

SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["surfaces", "summary"],
    "properties": {
        "surfaces": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["surface", "decision", "source", "patch_box", "reference_box", "material", "why"],
            "properties": {
                "surface": {"type": "string", "description": "the invented surface's id, exactly as listed"},
                "decision": {"type": "string", "enum": ["share", "transfer"],
                             "description": "share: the photograph shows this same material and the surface should be made of it; "
                                            "transfer: the photograph shows no such material, restyle a generated texture"},
                "source": {"type": ["integer", "null"],
                           "description": "share: the number of the photographed thing whose material this is, or null when the "
                                          "material is in the photograph but on nothing numbered (give patch_box). transfer: null"},
                "patch_box": {**BOX, "description": "share: the cleanest patch of that material in the photograph, as large as it "
                                                    "can be with nothing else in it (no people, plants, windows, sky, water, hard "
                                                    "shadow edge), [x, y, w, h] as fractions of the photograph. transfer: null"},
                "reference_box": {**BOX, "description": "transfer: the nearest related surface in the photograph, tight on it, whose "
                                                        "look (colour, grain, weathering, light) the generated texture takes, "
                                                        "[x, y, w, h] as fractions; null when nothing is related. share: null"},
                "material": {"type": "string", "description": "the material in four to twelve words an image model can draw "
                                                              "(weathered pale limestone ashlar with dark water stains)"},
                "why": {"type": "string", "description": "one line: what in the photograph decides this"},
            }}},
        "summary": {"type": "string", "description": "one or two sentences on what the photograph offers as material sources"},
    },
}

SYSTEM = """You decide what the invented parts of a 3D scene are made of. The scene is rebuilt from one photograph. \
Image 1 is the photograph with the things extracted from it boxed and numbered. Image 2 is the clean photograph. \
Everything inside the frame is built from the photograph's own pixels. Outside the frame the builder invents surfaces \
(listed below with what each one is) and textures them. A viewer turns round and sees both, so an invented surface \
must look like part of the same place, photographed by the same camera in the same light.

For each invented surface choose:
- share: the photograph shows this same material on something real there (the invented quay wall continues the \
photographed embankment; the invented bridge parapet is the stone of the photographed bridge; an invented roof is the \
roofing of the photographed roofs). Name the numbered thing if it is numbered, and give patch_box: the cleanest, \
largest patch of that material, with nothing else in it. The surface is then made from those pixels. Sharing is right \
only when it is really the same material in the real place, not merely a similar colour, and only when the patch \
shows the material's surface (a far silhouette of a few pixels shows none: then it is transfer with that patch as \
reference_box).
- transfer: nothing in the photograph is that material at a size that shows its surface (the photograph has no \
paving; the only stone is a far strip). A generated texture is redrawn in the look of reference_box: the model takes \
the reference's colour, grain, weathering and light and none of its shapes, so name the part of the photograph that \
is the nearest related surface in the same light, however thin or small (the far strip of quay wall for stone walls \
and copings; a stretch of bank, path or deck for paving; a distant building's wall for facades and roofs; a boat's \
dark fittings for painted metal). Keep the box tight on that surface: what else is inside sets the colour too (trees \
make it green, water makes it blue). Give null only when nothing in the photograph is a related surface at all.

It is normal for a photograph to offer no patch to share for most surfaces: say transfer then, with the nearest related reference. Do not share a material \
across different materials to be helpful (water is not paving, foliage is not a wall, sky is nothing). Give a \
decision for every listed surface, each once."""


def _font(size: int):
    try:
        return ImageFont.load_default(size=size)
    except Exception:  # noqa: BLE001
        return ImageFont.load_default()


def boxed_photo(photo: Image.Image, sources: list[dict]) -> Image.Image:
    """The photograph with each source's box drawn and numbered."""
    im = photo.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    W, H = im.size
    lw = max(2, round(min(W, H) / 400))
    font = _font(max(14, round(min(W, H) / 48)))
    palette = [(255, 60, 60), (60, 200, 255), (255, 200, 0), (120, 255, 120), (255, 120, 255), (255, 150, 60)]
    for n, s in enumerate(sources):
        x, y, w, h = (float(v) for v in s["box"])
        col = palette[n % len(palette)]
        d.rectangle([x, y, x + w, y + h], outline=col, width=lw)
        label = str(s["idx"])
        tw, th = d.textbbox((0, 0), label, font=font)[2:]
        tx, ty = min(max(0.0, x), W - tw - 6), (y - th - 6 if y - th - 6 >= 0 else y + 2)
        d.rectangle([tx, ty, tx + tw + 6, ty + th + 4], fill=col)
        d.text((tx + 3, ty + 1), label, fill=(0, 0, 0), font=font)
    return im


def user_text(surfaces: list[dict], sources: list[dict], W: int, H: int, plan_words: str = "") -> str:
    lines = [f"The photograph is {W}x{H} px."]
    if plan_words:
        lines.append(f"The place: {plan_words}.")
    lines.append(f"\nThings extracted from the photograph ({len(sources)}), box as fractions [x, y, w, h]:")
    for s in sources:
        x, y, w, h = s["box"]
        lines.append(f"  {s['idx']}: {s.get('class')} \"{s.get('name')}\" [{x / W:.3f}, {y / H:.3f}, {w / W:.3f}, {h / H:.3f}]")
    lines.append(f"\nInvented surfaces ({len(surfaces)}):")
    for s in surfaces:
        lines.append(f"  {s['id']}: {s['what']}" + (f" (made by {s['maker']})" if s.get("maker") else ""))
    lines.append("\nGive a decision for every invented surface.")
    return "\n".join(lines)


def plan_key(photo_sha: str, surfaces: list[dict], sources: list[dict], model: str) -> str:
    h = hashlib.sha256(f"materials:v{SCHEMA_VERSION}:{model}:{photo_sha}:".encode())
    h.update(json.dumps([[s["id"], s["what"]] for s in surfaces]).encode())
    h.update(json.dumps([[s["idx"], s.get("class"), s.get("name"), [round(float(v)) for v in s["box"]]] for s in sources]).encode())
    return h.hexdigest()[:40]


def _box(v) -> Optional[list[float]]:
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        return None
    try:
        x, y, w, h = (float(t) for t in v)
    except (TypeError, ValueError):
        return None
    x, y = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
    w, h = min(w, 1.0 - x), min(h, 1.0 - y)
    return [round(x, 4), round(y, 4), round(w, 4), round(h, 4)] if w > 0.002 and h > 0.002 else None


def clean_reply(data: dict, surfaces: list[dict], sources: list[dict]) -> list[dict]:
    """The agent's decisions held to what was asked: known surfaces, each once, known sources,
    boxes inside the frame. A share with no usable patch is not a share."""
    ids = {s["id"] for s in surfaces}
    known = {int(s["idx"]) for s in sources}
    out, seen = [], set()
    for d in (data.get("surfaces") or []) if isinstance(data, dict) else []:
        if not isinstance(d, dict) or d.get("surface") not in ids or d["surface"] in seen:
            continue
        seen.add(d["surface"])
        decision = d.get("decision") if d.get("decision") in ("share", "transfer") else "transfer"
        src = d.get("source")
        src = int(src) if isinstance(src, (int, float)) and int(src) in known else None
        patch, ref = _box(d.get("patch_box")), _box(d.get("reference_box"))
        note = None
        if decision == "share" and patch is None:
            decision, note = "transfer", "share without a patch of the material: transfer"
        if decision == "transfer":
            ref = ref or patch
            patch, src = None, None
        out.append({"surface": d["surface"], "decision": decision, "source": src, "patch_box": patch,
                    "reference_box": ref if decision == "transfer" else None,
                    "material": str(d.get("material") or "")[:200], "why": str(d.get("why") or "")[:300],
                    **({"note": note} if note else {})})
    return out


class MaterialDirector:
    def __init__(self, model: str = "anthropic:claude-sonnet-5-5", cache_dir: Optional[Path] = None,
                 max_usd_per_run: float = 0.5, no_api: bool = False, refresh: bool = False, timeout_s: float = 600.0,
                 retries: int = 1, max_tokens: int = 4000, base_url: Optional[str] = None, key_service: str = "anthropic",
                 key_user: str = "3dcodeverse", log: Optional[Callable[[str], None]] = None,
                 warn: Optional[Callable[[str], None]] = None, name: str = "Material Director"):
        from pipeline.scene_plan.client import PlanModel, SpendLedger
        self.model_id = str(model)
        self.cache_dir = Path(cache_dir) if cache_dir else _ROOT / "cache" / "material_director"
        self.ledger = SpendLedger(self.cache_dir, max_usd_per_run)
        self.refresh = bool(refresh)
        self.max_tokens = int(max_tokens)
        self.model = PlanModel(self.model_id, timeout_s=timeout_s, retries=retries, base_url=base_url,
                               key_service=key_service, key_user=key_user, no_api=no_api)
        self.log = log or (lambda s: None)
        self.warn = warn or self.log
        self.name = name

    def decide(self, photo: Image.Image, photo_sha: str, surfaces: list[dict], sources: list[dict],
               plan_words: str = "", out_dir: Optional[Path] = None) -> Optional[dict]:
        """The record {decisions: [...], summary, model, usage, source}, or None with no agent."""
        from pipeline.scene_plan.client import NoApiError, SpendCapError
        key = plan_key(photo_sha, surfaces, sources, self.model_id)
        cache_file = self.cache_dir / f"{key}.json"
        if cache_file.is_file() and not self.refresh:
            try:
                record = json.loads(cache_file.read_text())
                record["source"] = "cache"
                self.log(f"{self.name}: cached decisions {cache_file.name[:16]} (no call)")
                return record
            except ValueError:
                pass
        W, H = photo.size
        annotated = boxed_photo(photo, sources)
        user = user_text(surfaces, sources, W, H, plan_words)
        if out_dir is not None:
            annotated.save(Path(out_dir) / "sources.jpg", quality=90)
            (Path(out_dir) / "prompt.txt").write_text(SYSTEM + "\n\n---\n\n" + user)
        try:
            self.ledger.check(0.15, self.name)
            self.log(f"{self.name}: {len(surfaces)} invented surfaces, {len(sources)} photographed things to {self.model_id}")
            reply = self.model.read_photo(annotated, SYSTEM, user, TOOL_NAME, SCHEMA, self.max_tokens,
                                          extra_images=[photo.convert("RGB")], purpose="Record the material decisions.")
        except (NoApiError, SpendCapError) as exc:
            self.warn(f"{self.name}: {exc} -- no material plan; surfaces keep their generated textures")
            return None
        except Exception as exc:  # noqa: BLE001
            self.warn(f"{self.name}: call failed ({type(exc).__name__}: {exc}) -- no material plan")
            return None
        data = reply.data if isinstance(reply.data, dict) else {}
        record = {"schema_version": SCHEMA_VERSION, "model": f"{reply.provider}:{reply.model}", "source": "api",
                  "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                  "usage": {"input_tokens": reply.input_tokens, "output_tokens": reply.output_tokens,
                            "usd": round(reply.usd, 4), "seconds": round(reply.seconds, 1)},
                  "decisions": clean_reply(data, surfaces, sources), "summary": str(data.get("summary", ""))}
        self.ledger.record(self.name, reply, cache_file.name, "cache miss")
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(record, indent=2))
        self.log(f"{self.name}: answered in {reply.seconds:.0f} s, {reply.input_tokens}+{reply.output_tokens} tokens, "
                 f"~${reply.usd:.2f}; {record['summary']}")
        return record
