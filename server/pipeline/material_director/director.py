"""Material Director: the agent's call on what each invented surface is made of.

A scene built from one photograph has two kinds of surface. Some carry the photograph (the
terrain plate, the projected blocks, the meshes reconstructed from crops); the rest are
invented outside the frame (a quay wall, a bridge deck, a street of facades, lamps) and
textured from prompts. The invented ones looked out of place: each got a generated texture
moved to the picture's palette, whether or not the photograph already shows that very
material a hundred metres away.

One call decides, per invented surface, the highest rung of a ladder the photograph supports:

  share     the photograph shows this very material on a named thing, at a size that shows
            its surface: the surface is built from those pixels (share.py).
  related   it shows the nearest related material at such a size: the surface is laid out
            from those pixels the same way.
  colour    the related material is there only small, thin or far: the generated texture
            takes that thing's colour and contrast (and the photograph's look as a whole:
            transfer.py, a style-only image reference).
  generate  nothing related is in the photograph: generated, in the photograph's look.

and which optional elements (shop signs, road markings, street furniture) not to invent at
all in this place.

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
SCHEMA_VERSION = 4
TOOL_NAME = "record_materials"

BOX = {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 4, "maxItems": 4,
       "description": "[x, y, w, h] as fractions of the photograph, or null"}

RUNGS = ("share", "related", "colour", "generate")

SCHEMA: dict[str, Any] = {
    "type": "object", "additionalProperties": False, "required": ["surfaces", "omit", "summary"],
    "properties": {
        "surfaces": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["surface", "decision", "source", "patch_box", "reference_box", "shaded", "material", "why"],
            "properties": {
                "surface": {"type": "string", "description": "the invented surface's id, exactly as listed"},
                "decision": {"type": "string", "enum": list(RUNGS),
                             "description": "the highest rung of the ladder the photograph supports for this surface"},
                "source": {"type": ["integer", "null"],
                           "description": "the number of the photographed thing the material, patch or colour is taken from; null when "
                                          "it is on nothing numbered (give the box) or the decision is generate"},
                "patch_box": {**BOX, "description": "share, related: the cleanest patch of the material, as large as it can be with "
                                                    "nothing else in it (no people, plants, windows, sky, water, hard shadow edge), "
                                                    "[x, y, w, h] as fractions of the photograph. Otherwise null"},
                "reference_box": {**BOX, "description": "colour: the part of the named thing whose colour and contrast the surface "
                                                        "takes, tight on it, in the sun if any of it is, [x, y, w, h] as fractions. "
                                                        "Otherwise null"},
                "shaded": {"type": "boolean", "description": "true when the box given lies in shade or against the light"},
                "material": {"type": "string", "description": "the material in four to twelve words an image model can draw "
                                                              "(weathered pale limestone ashlar with dark water stains)"},
                "why": {"type": "string", "description": "one line: what in the photograph decides this"},
            }}},
        "omit": {"type": "array", "description": "optional elements that should not be invented in this place", "items": {
            "type": "object", "additionalProperties": False, "required": ["element", "why"],
            "properties": {"element": {"type": "string", "description": "the optional element's id, exactly as listed"},
                           "why": {"type": "string", "description": "one line: what in the photograph speaks against it"}}}},
        "summary": {"type": "string", "description": "one or two sentences on what the photograph offers as material sources"},
    },
}

SYSTEM = """You decide what the invented parts of a 3D scene are made of. The scene is rebuilt from one photograph. \
Image 1 is the photograph with the things extracted from it boxed and numbered. Image 2 is the clean photograph. \
Everything inside the frame is built from the photograph's own pixels. Outside the frame the builder invents surfaces \
(listed below with what each one is) and textures them. A viewer turns round and sees both, so an invented surface \
must look like part of the same place, photographed by the same camera in the same light. The more of each invented \
surface comes from the photograph itself, the better: take the highest rung of this ladder that the photograph supports.

1. share: the photograph shows this very material on something real there, at a size that shows its surface (the \
invented quay wall continues the photographed embankment). Give patch_box: the cleanest, largest patch of it. The \
surface is made from those pixels.
2. related: the photograph does not show this material, but shows the nearest related one at a size that shows its \
surface (a photographed building's stone for an invented building's wall; a boat's deck planking for a wooden \
landing stage; the photographed trees' leaves for invented trees of the same kind). Give patch_box on it. The \
surface is laid out from those pixels.
3. colour: the related material is in the photograph only small, thin or far (a far strip of quay wall, a distant \
building, a line of trees), so its pixels cannot be the texture, but its colour and contrast can be the surface's. \
Give reference_box tight on it: what else is in the box sets the colour too (trees make it green, water blue). Box \
the sunlit part when some of it is in the sun, and say shaded when the box is in shade.
4. generate: nothing in the photograph is related at all. The surface is generated and takes only the \
photograph's general look. This is the last resort.

Do not climb the ladder to be helpful: water is not paving, foliage is not a wall, sky is nothing. But a thin or \
far source is a good colour source: prefer colour to generate whenever the related material is anywhere in the frame.

Some invented elements are optional (listed separately when there are any). Put one in omit when the photograph \
gives no sign that such a thing belongs in this place and it would stand out as invented (shop signs and awnings on \
a quiet embankment; road markings where no road is seen). A plainer version is built instead. Leave it out of omit \
when it is ordinary for the place.

Give a decision for every listed surface, each once."""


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


def user_text(surfaces: list[dict], sources: list[dict], W: int, H: int, plan_words: str = "",
              elements: Optional[list[dict]] = None) -> str:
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
    if elements:
        lines.append(f"\nOptional elements ({len(elements)}):")
        for e in elements:
            lines.append(f"  {e['id']}: {e['what']}")
    lines.append("\nGive a decision for every invented surface.")
    return "\n".join(lines)


def plan_key(photo_sha: str, surfaces: list[dict], sources: list[dict], model: str, elements: Optional[list[dict]] = None) -> str:
    h = hashlib.sha256(f"materials:v{SCHEMA_VERSION}:{model}:{photo_sha}:".encode())
    h.update(json.dumps([[s["id"], s["what"]] for s in surfaces]).encode())
    h.update(json.dumps([[e["id"], e["what"]] for e in (elements or [])]).encode())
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
    boxes inside the frame. `rung` is the ladder's rung as the agent chose it; `decision` is
    what the builders act on: 'share' (a patch of the photograph becomes the texture: rungs
    share and related) or 'transfer' (the texture is generated and takes the photograph's
    colour or look: rungs colour and generate). A share or related with no patch drops to
    colour when it has any box, else to generate."""
    ids = {s["id"] for s in surfaces}
    known = {int(s["idx"]) for s in sources}
    out, seen = [], set()
    for d in (data.get("surfaces") or []) if isinstance(data, dict) else []:
        if not isinstance(d, dict) or d.get("surface") not in ids or d["surface"] in seen:
            continue
        seen.add(d["surface"])
        rung = d.get("decision") if d.get("decision") in RUNGS else ("generate" if d.get("decision") != "transfer" else "colour")
        src = d.get("source")
        src = int(src) if isinstance(src, (int, float)) and int(src) in known else None
        patch, ref = _box(d.get("patch_box")), _box(d.get("reference_box"))
        note = None
        if rung in ("share", "related") and patch is None:
            note = f"{rung} without a patch of the material: " + ("its colour" if ref else "generated")
            rung = "colour" if ref else "generate"
        if rung == "colour" and (ref or patch) is None:
            rung, note = "generate", "colour without a box: generated"
        if rung in ("colour", "generate"):
            ref = (ref or patch) if rung == "colour" else None
            patch = None
            src = src if rung == "colour" else None
        else:
            ref = None
        out.append({"surface": d["surface"], "decision": "share" if rung in ("share", "related") else "transfer", "rung": rung,
                    "source": src, "patch_box": patch, "reference_box": ref, "shaded": bool(d.get("shaded")),
                    "material": str(d.get("material") or "")[:200], "why": str(d.get("why") or "")[:300],
                    **({"note": note} if note else {})})
    return out


def clean_omit(data: dict, elements: Optional[list[dict]]) -> dict:
    """{element id: why} for the optional elements the agent would leave out."""
    ids = {e["id"] for e in (elements or [])}
    out = {}
    for o in (data.get("omit") or []) if isinstance(data, dict) else []:
        if isinstance(o, dict) and o.get("element") in ids:
            out.setdefault(o["element"], str(o.get("why") or "")[:300])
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
               plan_words: str = "", out_dir: Optional[Path] = None, elements: Optional[list[dict]] = None) -> Optional[dict]:
        """The record {decisions: [...], summary, model, usage, source}, or None with no agent."""
        from pipeline.scene_plan.client import NoApiError, SpendCapError
        key = plan_key(photo_sha, surfaces, sources, self.model_id, elements)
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
        user = user_text(surfaces, sources, W, H, plan_words, elements)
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
                  "decisions": clean_reply(data, surfaces, sources), "omit": clean_omit(data, elements), "summary": str(data.get("summary", ""))}
        self.ledger.record(self.name, reply, cache_file.name, "cache miss")
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(record, indent=2))
        self.log(f"{self.name}: answered in {reply.seconds:.0f} s, {reply.input_tokens}+{reply.output_tokens} tokens, "
                 f"~${reply.usd:.2f}; {record['summary']}")
        return record
