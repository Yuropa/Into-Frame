"""What lies on the ground the viewer walks over, painted into its texture: found, measured and checked.

The ground under and round the viewer is a tiled texture (the near-ground plate: a no-macro layer of the
splat material, a few tens of metres across, centred on the camera). Generated or photographed, it often
carries stones, tufts, leaves and sticks painted flat. Here:

    survey()   an agent looks at the texture (and the photograph's ground) and names the kinds of thing in it
               that should be 3D, each with a detector prompt and a size range, and the bare ground under them
    detect()   SAM 2.1 outlines everything on overlapping crops; CLIP names each outline among the kinds and bare ground
    verify()   the outlines drawn over the texture, the agent says per kind whether they are that thing
    stats()    per kind: count, sizes (m), colour (sRGB of the texture under the outline), coverage

Nothing here knows a scene. All sizes come from the texture's own scale (metres per pixel of the tile).
"""
from __future__ import annotations

import io
import json
import base64
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageDraw

MODEL = "claude-sonnet-5-5"
SAM_ID = "facebook/sam2.1-hiera-large"
CLIP_ID = "openai/clip-vit-large-patch14"
GROUND_WORDS = ["bare soil", "flat ground", "a shadow on the ground", "sand"]

SURVEY_SCHEMA = {"type": "object", "required": ["bare_ground", "kinds"], "properties": {
    "bare_ground": {"type": "string", "description": "A text-to-image prompt for the bare ground once every such thing is taken away (material, colour, grain), 10 to 30 words."},
    "kinds": {"type": "array", "items": {"type": "object", "required": ["name", "prompt", "kind", "size_m", "height_ratio", "brief", "should_be_3d"], "properties": {
        "name": {"type": "string", "description": "short snake_case name, e.g. pebble, grass_tuft"},
        "prompt": {"type": "string", "description": "a short noun phrase for an open-vocabulary detector seeing it from straight above (\"pebble\", \"grass tuft\")"},
        "kind": {"type": "string", "enum": ["rock", "plant", "debris"]},
        "size_m": {"type": "array", "items": {"type": "number"}, "description": "[smallest, largest] width in metres seen in the texture"},
        "height_ratio": {"type": "number", "description": "typical height over width (pebble 0.5, boulder 0.7, grass tuft 1.2)"},
        "brief": {"type": "string", "description": "For a 3D artist, 40 to 90 words: what it is at this place, form, colour, surface, how individuals differ."},
        "should_be_3d": {"type": "boolean", "description": "false for what is flat or too fine to model (cracks, stains, sand grain, moss film)"}}}}}}
SURVEY_SYSTEM = ("You look at ground textures of a walkable 3D reconstruction of a photograph. The texture is seen from straight above; a person walks on it. "
                 "Things that stand up from the ground (stones, pebbles, rocks, tufts, small plants, sticks, logs, leaves in heaps, litter, kerbs) look wrong painted flat, "
                 "and are to be replaced by 3D models. Name the kinds of such thing the texture really shows, most common first, at most four, each large enough to "
                 "matter (wider than about 4 cm). Do not name what is flat. Call the tool once.")

VERIFY_SCHEMA = {"type": "object", "required": ["kinds"], "properties": {"kinds": {"type": "array", "items": {
    "type": "object", "required": ["name", "right_fraction", "keep", "missed_fraction"], "properties": {
        "name": {"type": "string"},
        "right_fraction": {"type": "number", "description": "0..1, of the outlines of this colour, how many are one such thing"},
        "missed_fraction": {"type": "number", "description": "0..1, of the real such things in the texture, how many have no outline"},
        "keep": {"type": "boolean", "description": "true when replacing the outlined ones by 3D models would improve the ground"},
        "note": {"type": "string"}}}}}}
VERIFY_SYSTEM = ("You check a detector's work on a ground texture seen from straight above. Each kind of thing has outlines of one colour. "
                 "Say per kind how many outlines are right and how many such things were missed, and whether replacing the outlined ones by 3D models would "
                 "improve the ground. Call the tool once.")

COLOURS = [(255, 40, 40), (40, 220, 255), (255, 220, 0), (200, 60, 255)]


def _jpeg(im: Image.Image, side: int) -> dict:
    im = im.convert("RGB")
    s = side / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=88)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(b.getvalue()).decode()}}


def _call(content, system, schema, budget, what: str, model: str = MODEL, max_tokens: int = 6000) -> dict:
    import anthropic
    from pipeline.scene_plan.client import resolve_anthropic_key
    key = resolve_anthropic_key()
    if not key:
        raise RuntimeError("no Anthropic key")
    client = anthropic.Anthropic(api_key=key, timeout=600, max_retries=1)
    rid = budget.reserve(what, 0.25)
    try:
        m = client.messages.create(model=model, max_tokens=max_tokens, system=system, messages=[{"role": "user", "content": content}],
                                   tools=[{"name": "answer", "description": "Record the answer.", "input_schema": schema}])
    except anthropic.BadRequestError:
        budget.settle(rid, what, model, type("U", (), {"input_tokens": 0, "output_tokens": 0})())   # refused before any work: nothing billed
        raise
    budget.settle(rid, what, model, m.usage)
    got = next((b.input for b in m.content if b.type == "tool_use"), None)
    if not isinstance(got, dict):
        raise RuntimeError(f"no answer ({m.stop_reason})")
    return got


def survey(tile: Image.Image, m_per_px: float, ground_photo: Optional[Image.Image], budget, cache: Path, model: str = MODEL, log=print) -> dict:
    """{"bare_ground", "kinds": [...]}: the agent's reading of the texture; cached in `cache`."""
    if cache.is_file():
        return json.loads(cache.read_text())
    side = tile.width * m_per_px
    content = [{"type": "text", "text": f"The ground texture round the viewer, {side:.1f} m across ({100 * m_per_px:.2f} cm a pixel of the original; shown smaller):"},
               _jpeg(tile, 1400)]
    w = tile.width // 4
    content += [{"type": "text", "text": f"A quarter of it at full resolution ({w * m_per_px:.1f} m across):"}, _jpeg(tile.crop((w, w, 2 * w, 2 * w)), 1000)]
    if ground_photo is not None:
        content += [{"type": "text", "text": "The ground as the photograph shows it, for what really lies there:"}, _jpeg(ground_photo, 1000)]
    content.append({"type": "text", "text": "Name the kinds of thing to be made 3D, and the bare ground."})
    got = _call(content, SURVEY_SYSTEM, SURVEY_SCHEMA, budget, "ground survey", model)
    got["kinds"] = [k for k in got.get("kinds") or [] if isinstance(k, dict) and k.get("should_be_3d") and k.get("prompt")][:4]
    for k in got["kinds"]:
        lo, hi = (list(k.get("size_m") or [0.05, 0.3]) + [0.3])[:2]
        k["size_m"] = [max(0.03, float(min(lo, hi))), max(0.06, float(max(lo, hi)))]
        k["height_ratio"] = float(np.clip(float(k.get("height_ratio") or 0.6), 0.15, 3.0))
        k["name"] = "".join(c if c.isalnum() else "_" for c in str(k["name"]).lower()).strip("_") or "thing"
    cache.write_text(json.dumps(got, indent=1))
    log(f"ground objects: survey {[k['name'] for k in got['kinds']]}; bare ground: {got.get('bare_ground')}")
    return got


def _nms(boxes: np.ndarray, scores: np.ndarray, iou: float = 0.5) -> list[int]:
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(int(i))
        if len(order) == 1:
            break
        b = boxes[order[1:]]
        x0 = np.maximum(boxes[i, 0], b[:, 0]); y0 = np.maximum(boxes[i, 1], b[:, 1])
        x1 = np.minimum(boxes[i, 2], b[:, 2]); y1 = np.minimum(boxes[i, 3], b[:, 3])
        inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
        a = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        ab = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        order = order[1:][inter / np.maximum(a + ab - inter, 1e-6) < iou]
    return keep


def detect(tile: Image.Image, kinds: list[dict], m_per_px: float, device: str, crop: int = 384, stride: int = 352,
           min_prob: float = 0.4, log=print, progress: Callable[[float], None] = lambda f: None, raw_cache: Optional[Path] = None,
           points: int = 32) -> list[dict]:
    """Every found thing: {"kind": i, "x", "y" (its box's corner in tile px), "mask" (bool, its box), "score", "width_m"}.

    SAM 2.1's automatic masks outline everything on small overlapping crops (a pebble of a few cm is a few pixels:
    the crop is enlarged to SAM's 1024); outlines seen from two crops are one. CLIP names each outline among the
    survey's kinds and the bare ground; an outline the ground wins, or of a size its kind does not have, is dropped.
    The tile wraps, so crops run past its right and bottom edges into its left and top. `raw_cache` keeps SAM's
    outlines (the slow part), so that a change of kinds or names only runs CLIP again."""
    import pickle
    rgb = np.asarray(tile.convert("RGB"))
    H, W = rgb.shape[:2]
    big = np.pad(rgb, ((0, crop), (0, crop), (0, 0)), mode="wrap")
    lo_m = 0.6 * min(k["size_m"][0] for k in kinds)
    hi_m = 4.0 * max(k["size_m"][1] for k in kinds)      # a texture's things run larger than the survey guesses
    lo_px, hi_px = np.pi * (lo_m / 2 / m_per_px) ** 2, np.pi * (hi_m / 2 / m_per_px) ** 2
    raw = None
    if raw_cache is not None and raw_cache.is_file():
        with open(raw_cache, "rb") as fh:
            got = pickle.load(fh)
        raw = got["raw"] if got.get("key") == (lo_px, hi_px, crop, stride, points) else None
    if raw is None:
        raw = _outline(big, H, W, crop, stride, lo_px, hi_px, device, progress, points)
        if raw_cache is not None:
            with open(raw_cache, "wb") as fh:
                pickle.dump({"key": (lo_px, hi_px, crop, stride, points), "raw": raw}, fh)
    progress(0.7)
    if not raw:
        return []
    return _name(raw, rgb, kinds, m_per_px, device, min_prob, log, progress)


def _outline(big, H, W, crop, stride, lo_px, hi_px, device, progress, points=32):
    """SAM 2.1's automatic masks on each crop: [{"x", "y", "mask", "score", "area"}], one per thing."""
    import torch
    from sam2.build_sam import build_sam2_hf
    from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
    sam = build_sam2_hf(SAM_ID, device=device)
    amg = SAM2AutomaticMaskGenerator(model=sam, points_per_side=points, pred_iou_thresh=0.72, stability_score_thresh=0.85,
                                     min_mask_region_area=int(max(lo_px * 0.5, 4)), box_nms_thresh=0.6)
    raw = []
    cells = [(y, x) for y in range(0, H, stride) for x in range(0, W, stride)]
    with torch.no_grad():
        for n, (y, x) in enumerate(cells):
            for r in amg.generate(np.ascontiguousarray(big[y:y + crop, x:x + crop])):
                m = r["segmentation"]
                area = int(r["area"])
                if area < lo_px or area > min(hi_px, 0.2 * crop * crop):
                    continue
                bx, by, bw, bh = (int(round(v)) for v in r["bbox"])
                if bx <= 1 or by <= 1 or bx + bw >= crop - 1 or by + bh >= crop - 1:
                    continue                                  # cut by the crop: another crop sees it whole
                if area < 0.3 * bw * bh:
                    continue                                  # a thin line or a ring: a crack, an edge
                raw.append({"x": x + bx, "y": y + by, "mask": m[by:by + bh + 1, bx:bx + bw + 1].copy(), "score": float(r["predicted_iou"]), "area": area})
            progress(0.7 * (n + 1) / len(cells))
    del amg, sam
    torch.cuda.empty_cache()
    if not raw:
        return []
    # one outline per thing: wrap the corners into the tile, keep the best of boxes that overlap much
    for f in raw:
        f["x"] %= W
        f["y"] %= H
    B = np.array([[f["x"], f["y"], f["x"] + f["mask"].shape[1], f["y"] + f["mask"].shape[0]] for f in raw], float)
    keep = _nms(B, np.array([f["score"] + 1e-4 * f["area"] for f in raw]), 0.4)
    return [raw[i] for i in keep]


def _lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB 0..255 (... x 3) -> CIE Lab (D65)."""
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    xyz = c @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def contrast(f: dict, lab: np.ndarray) -> float:
    """How far an outline stands out from the ground right round it: the CIE Lab distance between the mean
    inside and the mean of a ring half its radius wide outside (the tile wraps). A stone, a tuft, a stick
    stands out; a patch of the ground's own grain, a shadow's soft edge, does not."""
    from scipy.ndimage import binary_dilation as _dil
    H, W = lab.shape[:2]
    m = f["mask"]
    h, w = m.shape
    r = max(2, int(round(0.5 * np.sqrt(f["area"] / np.pi))))
    big = np.pad(m, r)
    ring = _dil(big, iterations=r) & ~big
    ys, xs = np.nonzero(big)
    ry, rx = np.nonzero(ring)
    oy, ox = f["y"] - r, f["x"] - r
    inside = lab[(ys + oy) % H, (xs + ox) % W]
    around = lab[(ry + oy) % H, (rx + ox) % W]
    if len(inside) == 0 or len(around) == 0:
        return 0.0
    return float(np.linalg.norm(inside.mean(0) - around.mean(0)))


def kind_by_size(kinds: list[dict], ktype: str, width_m: float) -> Optional[int]:
    """Among the kinds of one type (rock, plant, ...), the one whose size range fits the measured width best (on a log
    scale); None if it is far outside all of them. The survey's kinds of one type differ by size more than by look,
    which CLIP tells apart poorly on a few pixels."""
    best, bd = None, None
    for i, k in enumerate(kinds):
        if k["kind"] != ktype:
            continue
        lo, hi = k["size_m"]
        d = 0.0 if lo <= width_m <= hi else min(abs(np.log(width_m / lo)), abs(np.log(width_m / hi)))
        if bd is None or d < bd:
            best, bd = i, d
    return best if bd is not None and bd <= np.log(3.0) else None


def _name(raw, rgb, kinds, m_per_px, device, min_prob, log, progress, min_contrast: float = 7.0):
    """Which outlines are things lying on the ground, and of which kind.

    A thing stands out from the ground round it (contrast(), CIE Lab) -- that, not CLIP, says thing or ground; a
    faint outline counts only where CLIP is also sure it is not ground. CLIP then says which TYPE it is (rock,
    plant, ...: the survey's kinds' types), and the measured width which kind of that type (kind_by_size)."""
    import torch
    from transformers import CLIPModel, CLIPProcessor
    H, W = rgb.shape[:2]
    lab = _lab(rgb)
    model = CLIPModel.from_pretrained(CLIP_ID).to(device).eval()
    proc = CLIPProcessor.from_pretrained(CLIP_ID)
    texts = [f"a top-down photo of a {k['prompt']} on the ground" for k in kinds] + [f"a top-down photo of {g}" for g in GROUND_WORDS]
    pad = np.pad(rgb, ((H // 4, H // 4), (W // 4, W // 4), (0, 0)), mode="wrap")
    found, faint = [], 0
    with torch.no_grad():
        t = proc(text=texts, return_tensors="pt", padding=True).to(device)
        te = model.get_text_features(**t)
        te = getattr(te, "pooler_output", te)                 # transformers 5 returns an output object
        te = te / te.norm(dim=-1, keepdim=True)
        for s in range(0, len(raw), 64):
            batch = raw[s:s + 64]
            ims = []
            for f in batch:
                h, w = f["mask"].shape
                r = int(max(h, w) * 0.8) + 4
                cy, cx = f["y"] + h // 2 + H // 4, f["x"] + w // 2 + W // 4
                ims.append(Image.fromarray(pad[cy - r:cy + r, cx - r:cx + r]).resize((224, 224), Image.BICUBIC))
            ie = model.get_image_features(**proc(images=ims, return_tensors="pt").to(device))
            ie = getattr(ie, "pooler_output", ie)
            ie = ie / ie.norm(dim=-1, keepdim=True)
            p = (100.0 * ie @ te.T).softmax(-1).cpu().numpy()
            for f, row in zip(batch, p):
                c = contrast(f, lab)
                thing = float(row[:len(kinds)].sum())
                if c < min_contrast and not (c >= 0.5 * min_contrast and thing >= max(min_prob, 0.6)):
                    faint += 1
                    continue
                types = {}
                for i, k in enumerate(kinds):
                    types[k["kind"]] = types.get(k["kind"], 0.0) + float(row[i])
                ktype = max(types, key=types.get)
                wm = float(2.0 * np.sqrt(f["area"] / np.pi) * m_per_px)
                k = kind_by_size(kinds, ktype, wm)
                if k is None:
                    continue
                found.append({"kind": k, "x": f["x"], "y": f["y"], "mask": f["mask"], "score": float(row[k]), "width_m": wm,
                              "contrast": round(c, 1)})
            progress(0.7 + 0.3 * min(1.0, (s + 64) / len(raw)))
    del model
    torch.cuda.empty_cache()
    log(f"ground objects: {len(raw)} outline(s), {faint} too faint against the ground round them, {len(found)} named: "
        + ", ".join(f"{k['name']} {sum(1 for f in found if f['kind'] == i)}" for i, k in enumerate(kinds)))
    return found


def cache_key(tile: Image.Image, kinds: list[dict]) -> str:
    """What a detection depends on: the tile's pixels and the kinds' prompts and sizes."""
    import hashlib
    h = hashlib.sha1(np.asarray(tile.convert("RGB")).tobytes())
    h.update(json.dumps([[k["prompt"], k["size_m"]] for k in kinds]).encode())
    h.update(b"naming 2: contrast, type, size")     # how outlines are named (_name); a change re-names them
    return h.hexdigest()


def detect_cached(tile: Image.Image, kinds: list[dict], m_per_px: float, device: str, folder: Path, log=print, progress=lambda f: None,
                  points: int = 32) -> list[dict]:
    """detect(), kept in `folder` (found.pkl, found.key) and taken from there while the tile and the kinds are the same."""
    import pickle
    key = cache_key(tile, kinds)
    f, k = folder / "found.pkl", folder / "found.key"
    if f.is_file() and k.is_file() and k.read_text() == key:
        with open(f, "rb") as fh:
            found = pickle.load(fh)
        log(f"ground objects: {len(found)} outline(s) from the earlier detection")
        return found
    found = detect(tile, kinds, m_per_px, device, log=log, progress=progress, raw_cache=folder / "outlines.pkl", points=points)
    with open(f, "wb") as fh:
        pickle.dump(found, fh)
    k.write_text(key)
    return found


def union_mask(found: list[dict], shape: tuple[int, int], kinds_kept: Optional[set] = None, grow: int = 0, grow_frac: float = 0.0) -> np.ndarray:
    """The outlines of the kept kinds as one bool mask of the tile (wrapping), each grown by `grow` px plus
    `grow_frac` of its own width (the shadow and the dark rim a stone leaves round it)."""
    from scipy.ndimage import binary_dilation
    H, W = shape
    M = np.zeros((H, W), bool)
    for f in found:
        if kinds_kept is not None and f["kind"] not in kinds_kept:
            continue
        m = f["mask"]
        g = int(round(grow + grow_frac * np.sqrt(m.sum())))
        if g > 0:
            m = binary_dilation(np.pad(m, g), iterations=g)
        h, w = m.shape
        ys = (np.arange(h) + f["y"] - g) % H
        xs = (np.arange(w) + f["x"] - g) % W
        M[np.ix_(ys, xs)] |= m
    return M


def overlay(tile: Image.Image, found: list[dict], kinds: list[dict]) -> Image.Image:
    """The outlines drawn over the tile, one colour a kind."""
    from scipy.ndimage import binary_erosion
    im = np.asarray(tile.convert("RGB")).copy()
    H, W = im.shape[:2]
    for i, _ in enumerate(kinds):
        M = union_mask([f for f in found if f["kind"] == i], (H, W))
        edge = M & ~binary_erosion(M, iterations=2)
        im[edge] = COLOURS[i % len(COLOURS)]
    return Image.fromarray(im)


def verify(tile: Image.Image, found: list[dict], kinds: list[dict], budget, cache: Path, model: str = MODEL, log=print) -> dict:
    """{kind index: {"keep", "right_fraction", "missed_fraction", "note"}}; cached while the outlines are the same."""
    import hashlib
    key = hashlib.sha1(json.dumps([[int(f["kind"]), int(f["x"]), int(f["y"])] for f in found]).encode()).hexdigest()
    got = json.loads(cache.read_text()) if cache.is_file() else None
    if got is None or got.get("_found") != key:
        ov = overlay(tile, found, kinds)
        w = tile.width // 4
        legend = "; ".join(f"{k['name']}: {'rgb' + str(COLOURS[i % len(COLOURS)])}" for i, k in enumerate(kinds))
        content = [{"type": "text", "text": f"Outline colours: {legend}. The whole texture:"}, _jpeg(ov, 1400),
                   {"type": "text", "text": "A quarter of it at full resolution:"}, _jpeg(ov.crop((w, w, 2 * w, 2 * w)), 1000),
                   {"type": "text", "text": "The same quarter without outlines:"}, _jpeg(tile.crop((w, w, 2 * w, 2 * w)), 1000)]
        got = _call(content, VERIFY_SYSTEM, VERIFY_SCHEMA, budget, "ground verify", model)
        got["_found"] = key
        cache.write_text(json.dumps(got, indent=1))
    out = {}
    for row in got.get("kinds") or []:
        i = next((j for j, k in enumerate(kinds) if k["name"] == row.get("name")), None)
        if i is not None:
            out[i] = row
    log("ground objects: verified " + ", ".join(f"{kinds[i]['name']} keep={r.get('keep')} right={r.get('right_fraction')} missed={r.get('missed_fraction')}"
                                                for i, r in out.items()))
    return out


def stats(tile: Image.Image, found: list[dict], kinds: list[dict], m_per_px: float) -> list[dict]:
    """Per kind: count, density (/m2), widths (m, percentiles), colour (median sRGB under the outlines), coverage."""
    rgb = np.asarray(tile.convert("RGB"))
    H, W = rgb.shape[:2]
    area_m2 = H * W * m_per_px ** 2
    rows = []
    for i, k in enumerate(kinds):
        fs = [f for f in found if f["kind"] == i]
        if not fs:
            rows.append({"name": k["name"], "count": 0})
            continue
        M = union_mask(fs, (H, W))
        wd = np.array([f["width_m"] for f in fs])
        px = rgb[M].astype(float) if M.any() else np.full((1, 3), 128.0)
        lum = px @ [0.2126, 0.7152, 0.0722]
        col = px[lum >= np.median(lum)].mean(0)      # the lit side: a thing's shaded side is the viewer's to draw
        rows.append({"name": k["name"], "count": len(fs), "per_m2": round(len(fs) / area_m2, 3),
                     "width_m": {p: round(float(np.percentile(wd, p)), 3) for p in (10, 50, 90)},
                     "colour_srgb": [int(c) for c in col], "coverage": round(float(M.mean()), 4)})
    return rows
