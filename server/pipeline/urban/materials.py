"""Textures for the urban dressing (server/pipeline/urban/materials.py).

Each material is one tileable image and the metres one repeat covers on the surface,
which the riverbank geometry's UVs already assume (riverbank.py: the swept sections'
u/v scales, a facade bay per texture repeat). Two sources:

  * generated: FLUX.1-Fill with the seamless-texture LoRA (the Terrain Texture
    Generation stage's own generator), prompted for the material and matched in colour
    to the photograph's built pixels when there are any -- the stage passes a
    `generate(prompt, size, seed)` callable;
  * procedural: drawn here, deterministic, always available -- the fallback, and the
    parts a diffusion model will not lay out on a grid (a facade bay whose window must
    sit exactly in its repeat, a lamp's colour atlas).

A facade bay is composed: a generated stone surface with the window, its frame,
balcony and lintel drawn on top, so the windows land on the block's bays exactly and
the texture repeats by bay and storey.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from pipeline.material_director.transfer import tone_to
from pipeline.urban import variation as var

# metres one texture repeat covers (u, v), matching riverbank.py's UV scales
TILE_M = {
    "urban_ashlar": (3.2, 3.2), "urban_coping": (1.5, 1.5), "urban_cobbles": (1.5, 1.5),
    "urban_flagstones": (4.0, 4.0), "urban_asphalt": (6.0, 6.0), "urban_plain": (4.0, 4.0),
    "urban_zinc": (3.0, 3.0), "urban_bridge_deck": (4.0, 4.0), "urban_bridge_stone": (3.0, 3.0),
}

PROMPTS = {
    "urban_ashlar": "frontal photograph of a weathered ashlar stone retaining wall of a river quay, long rectangular cut "
                    "stone blocks laid in staggered courses with thin mortar joints, grime streaks and water stains",
    "urban_coping": "frontal photograph of smooth dressed pale limestone blocks, long rectangular coping stones with fine "
                    "joints, slightly weathered",
    "urban_cobbles": "photograph from above of a riverside quay paved with many small square granite setts, rows of "
                     "ten centimetre grey and beige stones with tight sandy joints, worn flat by feet",
    "urban_flagstones": "photograph from above of a city pavement, light grey asphalt sidewalk with a few square stone slabs, "
                        "worn and clean",
    "urban_asphalt": "photograph from above of dark grey city road asphalt, fine aggregate, faint patching, no markings",
    "urban_plain": "frontal photograph of a pale cream limestone building wall, smooth ashlar blocks with fine joints",
    "urban_zinc": "photograph of a grey-blue zinc roof with standing seams, city rooftop, slightly weathered",
    "urban_stone_face": "frontal photograph of a cream limestone city building facade surface, smooth ashlar with very "
                        "fine horizontal joints, no windows",
}


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(1009 + seed)


def _noise(h: int, w: int, rng: np.random.Generator, octaves=((64, 0.5), (16, 0.3), (4, 0.2))) -> np.ndarray:
    """Tileable value noise in [-1, 1] (each octave a wrapped bicubic upsample)."""
    out = np.zeros((h, w), dtype=np.float32)
    for cells, amp in octaves:
        g = rng.standard_normal((max(2, h // cells), max(2, w // cells))).astype(np.float32)
        im = Image.fromarray(g, mode="F")
        # wrap: tile 3x3, resize, crop the centre
        big = np.tile(g, (3, 3))
        im = Image.fromarray(big, mode="F").resize((w * 3, h * 3), Image.BICUBIC)
        out += amp * np.asarray(im)[h:2 * h, w:2 * w]
    return out / max(1e-6, np.abs(out).max())


def _to_img(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _blocks(size, courses, len_range, base, var, joint, joint_px, rng, offset=0.5, bevel=True):
    """Coursed blocks filling a tileable square: per-block tone, darker joints."""
    S = size
    a = np.zeros((S, S, 3), dtype=np.float32)
    ch = S / courses
    yy = np.arange(S)
    for c in range(courses):
        y0, y1 = int(round(c * ch)), int(round((c + 1) * ch))
        x = (offset * c * S / 3.0 + rng.uniform(0, S / 6)) % S
        start = x
        xs = []
        acc = 0.0
        while acc < S - 1e-6:
            L = rng.uniform(*len_range) * S
            if S - acc < len_range[0] * S * 1.5:
                L = S - acc
            xs.append((start + acc, L))
            acc += L
        for x0, L in xs:
            tone = np.asarray(base, dtype=np.float32) * (1.0 + rng.uniform(-var, var)) + rng.uniform(-1.5, 1.5, 3)
            cols = (np.arange(int(x0), int(x0 + L)) % S)
            a[y0:y1][:, cols] = tone
            # joints
            jc = int(x0) % S
            a[y0:y1, [(jc + k) % S for k in range(joint_px)]] = joint
        a[y0:min(S, y0 + joint_px)] = joint
    return a


def procedural(key: str, seed: int = 0, size: int = 1024) -> Image.Image:
    rng = _rng(seed + sum(map(ord, key)))
    S = size
    n = _noise(S, S, rng)
    if key in ("urban_ashlar", "urban_bridge_stone"):
        a = _blocks(S, 4, (0.28, 0.5), (196, 188, 168), 0.06, (128, 120, 104), 3, rng)
        a += n[..., None] * 14
        a *= (1.0 - 0.10 * np.clip(_noise(S, S, rng, ((8, 1.0),)), 0, 1))[..., None]
    elif key == "urban_coping":
        a = _blocks(S, 2, (0.45, 0.7), (182, 175, 160), 0.04, (130, 124, 110), 3, rng)
        a += n[..., None] * 8
    elif key == "urban_plain":
        a = _blocks(S, 10, (0.15, 0.3), (214, 202, 178), 0.03, (176, 166, 146), 2, rng)
        a += n[..., None] * 8
    elif key == "urban_cobbles":
        a = np.zeros((S, S, 3), dtype=np.float32) + (70, 68, 64)
        rows, cols = 24, 16
        ph, pw = S / rows, S / cols
        img = _to_img(a)
        d = ImageDraw.Draw(img)
        for r in range(rows):
            off = (r % 2) * pw / 2
            for c in range(cols + 1):
                x0 = c * pw + off + rng.uniform(-2, 2)
                y0 = r * ph + rng.uniform(-1, 1)
                g = rng.uniform(105, 160)
                tone = (g * rng.uniform(0.95, 1.08), g * rng.uniform(0.95, 1.02), g * rng.uniform(0.88, 0.98))
                for dx in (-S, 0):
                    d.rounded_rectangle([x0 + dx + 2, y0 + 2, x0 + dx + pw - 2, y0 + ph - 2], radius=int(ph * 0.35),
                                        fill=tuple(int(v) for v in tone))
        a = np.asarray(img, dtype=np.float32) + n[..., None] * 10
    elif key == "urban_flagstones":
        a = _blocks(S, 6, (0.12, 0.22), (168, 166, 160), 0.05, (120, 118, 112), 2, rng, offset=0.0)
        a += n[..., None] * 10
    elif key in ("urban_asphalt", "urban_bridge_deck"):
        a = np.zeros((S, S, 3), dtype=np.float32) + (86, 86, 88)
        a += n[..., None] * 9 + rng.normal(0, 9, (S, S, 1))
        speck = rng.uniform(size=(S, S)) < 0.012
        a[speck] += rng.uniform(25, 60, (int(speck.sum()), 1))          # pale aggregate
        a = np.asarray(_to_img(a).filter(ImageFilter.GaussianBlur(0.7)), dtype=np.float32)
    elif key == "urban_zinc":
        a = np.zeros((S, S, 3), dtype=np.float32) + (118, 126, 134)
        seam = (np.arange(S) % (S // 6)) < 5
        a[:, seam] = (150, 156, 162)
        a += n[..., None] * 8
    else:
        a = np.zeros((S, S, 3), dtype=np.float32) + 128
    return _to_img(a)


def _stone_bg(size_px: tuple[int, int], tone, rng, stone: Optional[Image.Image] = None) -> np.ndarray:
    w, h = size_px
    if stone is not None:
        st = stone.convert("RGB").resize((w, h), Image.LANCZOS)
        a = np.asarray(st, dtype=np.float32)
        a = a / max(a.reshape(-1, 3).mean(axis=0).mean(), 1.0) * np.mean(tone)
        a = a * (np.asarray(tone) / np.mean(tone))
        return a
    a = np.zeros((h, w, 3), dtype=np.float32) + tone
    a += _noise(h, w, rng, ((32, 0.6), (8, 0.4)))[..., None] * 8
    # fine horizontal joints every 0.4 m
    for y in range(0, h, max(4, h // 8)):
        a[y:y + 2] *= 0.86
    return a


FACADE_BAYS = 3          # bays per facade texture repeat: windows differ within it


def facade_column(variant: int, storeys: int, px_per_m: int = 110, stone: Optional[Image.Image] = None, seed: int = 0,
                  bay_m: float = 3.4, storey_m: float = 3.2, repeats: int = 1) -> Image.Image:
    """One bay of a Haussmann street wall, every storey above the shops: the first floor
    with balconettes, the second (the 'etage noble') and the top floor with a continuous
    balcony, the others with a rail inside the window. Tiles by bay (u); v runs 0..1 from
    the first floor to the cornice. `repeats`: so many texture repeats side by side, every
    bay its own (curtains, blinds, closed shutters), for a mesh whose UVs are divided by it."""
    rows = []
    for k in range(storeys):
        if k == 1 or k == storeys - 1:
            style = "full"
        elif k == 0:
            style = "window"
        else:
            style = "rail"
        bays = [facade_bay(variant, px_per_m=px_per_m, stone=stone, seed=seed + 31 * k + 7 * b, bay_m=bay_m,
                           storey_m=storey_m, style=style, tall=1.08 if k == 1 else (0.92 if k == storeys - 1 else 1.0))
                for b in range(FACADE_BAYS * repeats)]
        W1, H1 = bays[0].size
        row = Image.new("RGB", (W1 * FACADE_BAYS * repeats, H1))
        for b, im in enumerate(bays):
            row.paste(im, (b * W1, 0))
        rows.append(row)
    W, H = rows[0].size
    out = Image.new("RGB", (W, H * storeys))
    for k, im in enumerate(rows):
        out.paste(im, (0, H * (storeys - 1 - k)))     # floor k from the bottom
    return out


def facade_bay(variant: int, px_per_m: int = 160, stone: Optional[Image.Image] = None, seed: int = 0,
               bay_m: float = 3.4, storey_m: float = 3.2, style: Optional[str] = None, tall: float = 1.0) -> Image.Image:
    """One bay of one storey of a six-storey Paris street wall: stone, a tall French window
    with its frame, a wrought-iron balcony rail, a moulded surround and the storey's band.
    Tiles by bay (u) and storey (v); the window sits in the middle so neighbours meet in
    stone. v = 0 is the storey's floor (the image's bottom row)."""
    rng = _rng(seed * 7 + variant)
    tones = [(214, 200, 172), (200, 194, 182), (222, 208, 182)]
    tone = tones[variant % 3]
    W, H = int(bay_m * px_per_m), int(storey_m * px_per_m)
    a = _stone_bg((W, H), tone, rng, stone)
    img = _to_img(a)
    d = ImageDraw.Draw(img)
    m = px_per_m
    ww, wh = 1.25 * m, min(2.3 * tall, storey_m - 0.55) * m
    x0 = (W - ww) / 2
    y_floor = H - 0.15 * m          # image rows grow downward; the storey's floor is near the bottom
    y0 = y_floor - wh - 0.1 * m
    # surround (slightly lighter moulding)
    sur = tuple(int(min(255, c * 1.06)) for c in tone)
    d.rectangle([x0 - 0.14 * m, y0 - 0.28 * m, x0 + ww + 0.14 * m, y_floor], fill=sur)
    d.rectangle([x0 - 0.2 * m, y0 - 0.34 * m, x0 + ww + 0.2 * m, y0 - 0.24 * m], fill=tuple(int(c * 0.92) for c in tone))
    # glass and frame: two casements with transoms
    glass = (52, 62, 72)
    d.rectangle([x0, y0, x0 + ww, y_floor - 0.02 * m], fill=(236, 232, 222))
    fw = 0.06 * m
    for cx in (x0 + fw, x0 + ww / 2 + fw / 2):
        cw = ww / 2 - 1.5 * fw
        for (a0, a1) in ((y0 + fw, y0 + wh * 0.33), (y0 + wh * 0.33 + fw, y0 + wh * 0.66), (y0 + wh * 0.66 + fw, y_floor - fw)):
            f = rng.uniform(0.85, 1.25)
            g = tuple(int(c * f) for c in glass)
            d.rectangle([cx, a0, cx + cw, a1], fill=g)
            # a sky reflection streak in the upper panes
            if a0 < y0 + wh * 0.4:
                d.polygon([(cx + cw * 0.1, a1), (cx + cw * 0.5, a0), (cx + cw * 0.7, a0), (cx + cw * 0.3, a1)],
                          fill=tuple(int(min(255, c * 1.6 + 20)) for c in g))
    # Curtains in some windows, drawn inside the glass: pale panels at the casements' outer edges.
    if rng.uniform() < 0.55:
        lv = rng.uniform(195, 232)
        cur = (int(lv), int(lv * 0.97), int(lv * 0.9))         # white to cream
        cw2 = ww * rng.uniform(0.14, 0.24)
        d.rectangle([x0 + fw, y0 + fw, x0 + fw + cw2, y_floor - fw], fill=cur)
        d.rectangle([x0 + ww - fw - cw2, y0 + fw, x0 + ww - fw, y_floor - fw], fill=cur)
    # A blind drawn part of the way down in some windows, and now and then closed shutters:
    # a street wall where every window is the same open window reads as a stamp.
    u = rng.uniform()
    if u < 0.3:
        lv = rng.uniform(205, 235)
        d.rectangle([x0 + fw, y0 + fw, x0 + ww - fw, y0 + fw + (wh - 2 * fw) * rng.uniform(0.25, 0.8)],
                    fill=(int(lv), int(lv * 0.97), int(lv * 0.9)))
    elif u < 0.42:
        sh = rng.uniform(0.82, 1.0)
        col = tuple(int(c * sh) for c in ((168, 172, 166) if rng.uniform() < 0.6 else (214, 210, 198)))
        d.rectangle([x0, y0, x0 + ww, y_floor - 0.02 * m], fill=col)
        yy = y0 + 0.05 * m
        while yy < y_floor - 0.05 * m:
            d.line([(x0 + 0.04 * m, yy), (x0 + ww - 0.04 * m, yy)], fill=tuple(int(c * 0.8) for c in col), width=max(1, int(0.012 * m)))
            yy += 0.06 * m
        d.line([(x0 + ww / 2, y0), (x0 + ww / 2, y_floor)], fill=tuple(int(c * 0.6) for c in col), width=max(2, int(0.02 * m)))
    # balcony: railing across the window's lower 0.95 m (every second variant a full-width balcony)
    rail_top = y_floor - 0.95 * m
    style = style or ("full" if variant == 1 else "window")
    full = style == "full"
    bx0, bx1 = (0, W) if full else ((x0 - 0.18 * m, x0 + ww + 0.18 * m) if style == "window" else (x0, x0 + ww))
    if full:
        # the balcony's stone slab and its shadow under it
        d.rectangle([0, y_floor - 0.02 * m, W, y_floor + 0.12 * m], fill=tuple(int(c * 0.86) for c in tone))
    iron = (32, 32, 34)
    d.rectangle([bx0, rail_top, bx1, rail_top + 0.05 * m], fill=iron)
    d.rectangle([bx0, y_floor - 0.08 * m, bx1, y_floor], fill=tuple(int(c * 0.8) for c in tone))
    step = 0.11 * m
    x = bx0 + step / 2
    while x < bx1:
        d.line([(x, rail_top), (x, y_floor - 0.08 * m)], fill=iron, width=max(2, int(0.018 * m)))
        x += step
    # scrollwork: a band of small circles under the top rail
    x = bx0 + step
    while x < bx1 - step / 2:
        r = 0.035 * m
        d.ellipse([x - r, rail_top + 0.12 * m - r, x + r, rail_top + 0.12 * m + r], outline=iron, width=max(1, int(0.012 * m)))
        x += step * 2
    # storey band at the floor line
    d.rectangle([0, H - 0.08 * m, W, H], fill=tuple(int(c * 0.9) for c in tone))
    # weathering: a faint darkening under the sill
    out = np.asarray(img, dtype=np.float32)
    shade = np.ones((H, W), dtype=np.float32)
    ys = int(y_floor)
    shade[ys:min(H, ys + int(0.4 * m)), int(x0):int(x0 + ww)] *= np.linspace(0.9, 1.0, min(H, ys + int(0.4 * m)) - ys)[:, None]
    out *= shade[..., None]
    return _to_img(out).filter(ImageFilter.GaussianBlur(0.6))


def shopfront_bay(px_per_m: int = 120, stone: Optional[Image.Image] = None, seed: int = 0,
                  bay_m: float = 3.4, height_m: float = 4.4, awning: int = 0, plain: bool = False) -> Image.Image:
    """One ground-floor bay: rusticated stone pier and a dark shop window or doorway, an
    awning in one of a few colours across the bay. `plain`: no shop -- the rusticated stone
    with one tall dark opening in a stone surround (a door or a window, by the seed)."""
    rng = _rng(seed + 11)
    W, H = int(bay_m * px_per_m), int(height_m * px_per_m)
    m = px_per_m
    tone = (206, 194, 168)
    a = _stone_bg((W, H), tone, rng, stone)
    # rustication: deep horizontal grooves every 0.45 m
    for y in range(0, H, int(0.45 * m)):
        a[y:y + 4] *= 0.7
    img = _to_img(a)
    d = ImageDraw.Draw(img)
    if plain:
        door = rng.uniform() < 0.35
        ow = (1.5 if door else 1.2) * m
        ox0, otop, obot = (W - ow) / 2, (1.0 if door else 1.3) * m, (H if door else H - 1.0 * m)
        d.rectangle([ox0 - 0.14 * m, otop - 0.2 * m, ox0 + ow + 0.14 * m, obot], fill=tuple(int(min(255, c * 1.05)) for c in tone))
        g = rng.uniform(30, 60)
        d.rectangle([ox0, otop, ox0 + ow, obot - (0.0 if door else 0.05 * m)], fill=((58, 46, 36) if door else (int(g), int(g * 1.05), int(g * 1.12))))
        d.line([(ox0 + ow / 2, otop), (ox0 + ow / 2, obot)], fill=(24, 24, 26), width=max(2, int(0.03 * m)))
        return img.filter(ImageFilter.GaussianBlur(0.5))
    x0, x1 = 0.35 * m, W - 0.35 * m
    top = 0.9 * m
    d.rectangle([x0, top, x1, H], fill=(28, 30, 32))
    # glazing with interior hints
    for k in range(3):
        gx0 = x0 + 0.08 * m + k * (x1 - x0 - 0.16 * m) / 3
        gx1 = gx0 + (x1 - x0 - 0.16 * m) / 3 - 0.06 * m
        g = rng.uniform(40, 85)
        col = (int(g * 1.05), int(g), int(g * 0.92))           # a dim, warm-neutral interior
        d.rectangle([gx0, top + 0.15 * m, gx1, H - 0.5 * m], fill=col)
        d.polygon([(gx0 + 10, H - 0.5 * m), (gx0 + (gx1 - gx0) * 0.5, top + 0.15 * m), (gx0 + (gx1 - gx0) * 0.7, top + 0.15 * m),
                   (gx0 + (gx1 - gx0) * 0.2, H - 0.5 * m)], fill=tuple(int(min(255, c * 1.5 + 25)) for c in col))
    awn = [None, (120, 32, 32), (28, 60, 46), (36, 44, 78)][awning % 4]
    if awn is None:
        # no awning: a sign band in dark paint with a fanlight above the door
        d.rectangle([x0, top - 0.05 * m, x1, top + 0.3 * m], fill=(40, 46, 44))
        return img.filter(ImageFilter.GaussianBlur(0.5))
    d.polygon([(x0 - 0.1 * m, top - 0.05 * m), (x1 + 0.1 * m, top - 0.05 * m), (x1 + 0.1 * m, top + 0.55 * m),
               (x0 - 0.1 * m, top + 0.55 * m)], fill=awn)
    for k in range(int((x1 - x0) / (0.25 * m))):
        if k % 2:
            xx = x0 + k * 0.25 * m
            d.rectangle([xx, top - 0.05 * m, xx + 0.25 * m, top + 0.55 * m], fill=tuple(int(c * 1.25) for c in awn))
    d.rectangle([0, 0, W, 0.12 * m], fill=tuple(int(c * 0.85) for c in tone))
    return img.filter(ImageFilter.GaussianBlur(0.5))


def mansard_bay(px_per_m: int = 120, seed: int = 0, bay_m: float = 3.4, slope_m: float = 3.9,
                zinc: Optional[Image.Image] = None) -> Image.Image:
    """One bay of a mansard's steep face: grey-blue zinc with standing seams and a dormer
    window with a small pediment. v = 0 at the eaves (the image's bottom row)."""
    rng = _rng(seed + 23)
    W, H = int(bay_m * px_per_m), int(slope_m * px_per_m)
    m = px_per_m
    if zinc is not None:
        a = np.asarray(zinc.convert("RGB").resize((W, H), Image.LANCZOS), dtype=np.float32)
    else:
        a = np.zeros((H, W, 3), dtype=np.float32) + (112, 120, 130)
        for x in range(0, W, int(0.45 * m)):
            a[:, x:x + 3] = (146, 152, 160)
        a += _noise(H, W, rng, ((16, 1.0),))[..., None] * 6
    img = _to_img(a)
    d = ImageDraw.Draw(img)
    dw, dh = 1.1 * m, 1.6 * m
    x0 = (W - dw) / 2
    y1 = H - 0.35 * m
    y0 = y1 - dh
    stone = (214, 204, 182)
    d.rectangle([x0 - 0.12 * m, y0, x0 + dw + 0.12 * m, y1], fill=stone)
    d.polygon([(x0 - 0.22 * m, y0), (x0 + dw / 2, y0 - 0.45 * m), (x0 + dw + 0.22 * m, y0)], fill=stone)
    d.rectangle([x0 + 0.08 * m, y0 + 0.1 * m, x0 + dw - 0.08 * m, y1 - 0.08 * m], fill=(40, 46, 54))
    d.line([(x0 + dw / 2, y0 + 0.1 * m), (x0 + dw / 2, y1 - 0.08 * m)], fill=(225, 222, 214), width=max(2, int(0.04 * m)))
    d.line([(x0 + 0.08 * m, y0 + dh * 0.4), (x0 + dw - 0.08 * m, y0 + dh * 0.4)], fill=(225, 222, 214), width=max(2, int(0.04 * m)))
    # gutter at the eaves
    d.rectangle([0, H - 0.12 * m, W, H], fill=(96, 100, 106))
    return img


def road_markings(asphalt: Image.Image, width_m: float = 14.0, tile_m: float = 6.0, px_per_m: int = 96,
                  paint_lines: bool = True) -> Image.Image:
    """A roadway one texture wide: u along (repeats every tile_m), v across the whole
    width (0..1, no repeat): white edge lines and a dashed centre line on the asphalt."""
    W, H = int(tile_m * px_per_m), int(width_m * px_per_m)
    base = np.asarray(asphalt.convert("RGB").resize((W, W), Image.LANCZOS), dtype=np.float32)
    a = np.tile(base, (int(math.ceil(H / W)), 1, 1))[:H]
    paint = np.array([214, 212, 204], dtype=np.float32)
    def band(v0, v1, x0=0, x1=W):
        r0, r1 = int(H - v1 * H), int(H - v0 * H)
        a[r0:r1, x0:x1] = a[r0:r1, x0:x1] * 0.25 + paint * 0.75
    if not paint_lines:
        return _to_img(a)
    lw = 0.13 / width_m
    band(0.5 / width_m, 0.5 / width_m + lw)
    band(1 - 0.5 / width_m - lw, 1 - 0.5 / width_m)
    band(0.5 - lw / 2, 0.5 + lw / 2, 0, W // 2)
    return _to_img(a)


def railing(px_per_m: int = 160, panel_m: float = 1.2, height_m: float = 0.73) -> Image.Image:
    """One 1.2 m panel of a cast-iron railing, RGBA (alpha cuts it out): a heavy top rail,
    a bottom rail and a mid rail, square balusters with a collar, posts at the panel ends.
    Straight members only: rings and scrolls alias into jagged cut-outs at a distance.
    The iron is dark green-grey with a lit upper edge on each member. v = 0 at the curb."""
    W, H = int(panel_m * px_per_m), int(height_m * px_per_m)
    a = np.zeros((H, W, 4), dtype=np.uint8)
    iron = np.array([44, 54, 50], dtype=np.float32)
    m = px_per_m
    def put(x0, y0, x1, y1, shade=1.0):
        x0, x1 = max(0, int(x0)), min(W, int(x1))
        y0, y1 = max(0, int(y0)), min(H, int(y1))
        if x1 <= x0 or y1 <= y0:
            return
        g = np.linspace(1.25, 0.8, x1 - x0)[None, :, None] * shade    # rounded: lit on one side
        a[y0:y1, x0:x1, :3] = np.clip(iron * g, 0, 255).astype(np.uint8)
        a[y0:y1, x0:x1, 3] = 255
    t = 0.05 * m
    put(0, 0, W, t * 1.3, 1.15)                       # top rail (image row 0 is the top)
    put(0, H - t, W, H)                                # bottom rail
    put(0, 0.3 * H, W, 0.3 * H + t * 0.6)              # mid rail
    n = 10
    for k in range(n):
        x = (k + 0.5) * W / n
        put(x - t * 0.35, 0, x + t * 0.35, H)
        put(x - t * 0.6, 0.62 * H, x + t * 0.6, 0.62 * H + t * 0.7, 1.1)   # collar
    put(0, 0, t * 0.9, H, 1.05)                        # post at the panel end
    return Image.fromarray(a, "RGBA")


def prop_atlas(key: str, lit: bool = False) -> Image.Image:
    """Colour atlases the prop meshes' UVs point into."""
    S = 64
    a = np.zeros((S, S, 3), dtype=np.uint8)
    if key == "urban_lamp":
        a[:, : S // 2] = (34, 44, 38)          # lamp-post green-black
        a[:, S // 2: 3 * S // 4] = (40, 40, 40)
        # Lantern glass: unlit by day, the frosted pane takes the sky's grey (lit pale cream it
        # glowed white in a sunny scene); lit only when the scene is at dusk or night.
        a[:, 3 * S // 4:] = (236, 226, 196) if lit else (150, 156, 158)
    elif key == "urban_bench":
        a[:, : S // 2] = (36, 40, 38)
        a[:, S // 2:] = (124, 88, 54)          # wood slats
    elif key == "urban_bollard":
        a[:] = (30, 32, 34)
    return Image.fromarray(a)


def _recolour(img: Image.Image, target_rgb: tuple, strength: float = 0.8) -> Image.Image:
    """An image's opaque pixels moved toward target_rgb's colour, their own light and dark kept (alpha untouched)."""
    rgba = np.asarray(img.convert("RGBA"), dtype=np.float32)
    rgb = rgba[..., :3]
    opaque = rgba[..., 3] > 8
    if not opaque.any():
        return img
    mean = rgb[opaque].mean(axis=0)
    lum = (rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)) / max(float(mean @ np.array([0.299, 0.587, 0.114])), 1.0)
    moved = np.asarray(target_rgb, dtype=np.float32)[None, None, :] * lum[..., None]
    rgba[..., :3] = np.clip(rgb * (1.0 - strength) + moved * strength, 0, 255)
    out = Image.fromarray(rgba.astype(np.uint8), "RGBA")
    return out if img.mode == "RGBA" else out.convert(img.mode)


def tint_match(img: Image.Image, target_rgb: Optional[tuple], strength: float = 0.6) -> Image.Image:
    """Move an image's brightness toward target_rgb's (the photograph's built pixels), keeping
    its own hue: the built pixels mix stone with foliage and sky glare, and a full colour
    match turned the limestone green (r6 dev)."""
    if target_rgb is None:
        return img
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    lum = float((a.reshape(-1, 3) @ np.array([0.299, 0.587, 0.114])).mean())
    tl = float(np.asarray(target_rgb, dtype=np.float32) @ np.array([0.299, 0.587, 0.114]))
    gain = float(np.clip((tl / max(lum, 1.0)) ** strength, 0.75, 1.15))
    return _to_img(a * gain)


def slabs(grain: Optional[Image.Image], size: int = 1024, seed: int = 0, tone=(176, 172, 164), rows: int = 5,
          len_range=(0.18, 0.32)) -> Image.Image:
    """Paving slabs laid out here (no repeats inside the tile) with a generated stone's grain:
    each slab a crop of the grain at its own offset and tone, darker worn joints."""
    rng = _rng(seed + 401)
    if grain is not None:
        g = np.asarray(grain.convert("L").resize((size, size), Image.LANCZOS), dtype=np.float32)
        g = (g - g.mean()) / max(g.std(), 1e-3)
    else:
        g = _noise(size, size, rng, ((128, 0.25), (32, 0.35), (8, 0.25), (2, 0.15))) * 2.2
        g += rng.normal(0, 0.35, (size, size))
    layout = _blocks(size, rows, len_range, tone, 0.05, (96, 94, 90), 3, rng, offset=0.0)
    joint = np.all(np.abs(layout - np.array([96, 94, 90])) < 1, axis=-1)
    shift = np.roll(np.roll(g, int(rng.integers(size)), 0), int(rng.integers(size)), 1)
    a = layout + (0.5 * g + 0.5 * shift)[..., None] * 9.0
    a[joint] = a[joint] * 0.55 + 30
    a *= (1.0 - 0.06 * np.clip(_noise(size, size, rng, ((4, 1.0),)), 0, 1))[..., None]
    return _to_img(a).filter(ImageFilter.GaussianBlur(0.6))


# what an image-to-image pass is told each composed texture shows (the manner comes from the source's style)
REPAINT = {
    "urban_facade": ("frontal view of the stone facade of a nineteenth-century city apartment building, rows of tall "
                     "windows with shutters and wrought-iron balconies, weathered masonry, shadows under the balconies and cornices", "facade"),
    "urban_shopfront": ("frontal view of ground-floor shopfronts of a nineteenth-century city street, painted timber "
                        "shop windows under canvas awnings, weathered", "facade"),
    "urban_mansard": ("frontal view of a mansard roof with dormer windows, weathered zinc and slate", "roof"),
    "urban_flagstones": ("view from above of worn stone pavement slabs, stained and weathered, uneven joints", "paving"),
    "urban_cobbles": ("view from above of worn granite setts, uneven, stained", "paving"),
    "urban_ashlar": ("frontal view of a weathered ashlar stone retaining wall, grime streaks and stains", "quay"),
    "urban_plain": ("frontal view of a weathered stone building wall", "wall"),
    "urban_coping": ("frontal view of weathered dressed coping stones", "quay"),
}
# role of every texture key for the final colour match (prefix match)
ROLE = (("urban_facade", "facade"), ("urban_shopfront", "facade"), ("urban_mansard", "roof"), ("urban_zinc", "roof"),
        ("urban_flagstones", "paving"), ("urban_cobbles", "paving"), ("urban_bridge_walk", "paving"),
        ("urban_asphalt", "road"), ("urban_road", "road"), ("urban_bridge_road", "road"), ("urban_bridge_deck", "road"),
        ("urban_quaywall", "quay"), ("urban_ashlar", "quay"), ("urban_coping", "quay"), ("urban_bridge_stone", "quay"),
        ("urban_plain", "wall"), ("urban_bridge_railing", "metal"), ("urban_balcony_rail", "metal"),
        ("urban_lamp", "metal"), ("urban_bench", "metal"), ("urban_bollard", "metal"))
# which way each composed texture repeats (u, v): a facade column repeats by bay only
WRAPS = {"urban_facade": (True, False), "urban_shopfront": (True, False), "urban_mansard": (True, False)}


# pixels per metre of the composed textures (their builders' px_per_m)
PX_PER_M = {"urban_facade": 110.0, "urban_shopfront": 120.0, "urban_mansard": 120.0, "urban_bridge_railing": 160.0,
            "urban_balcony_rail": 160.0}


def _role(key: str) -> str:
    return next((r for p, r in ROLE if key.startswith(p)), "wall")


# The invented surfaces as the Material Director is told of them (pipeline/material_director):
# one entry per material, with what it is in the scene and the metres one repeat covers.
SURFACES = [
    {"id": "urban_ashlar", "what": "quay retaining walls, parapets and bridge stonework: large cut stone blocks in courses", "tile_m": 3.2},
    {"id": "urban_coping", "what": "coping stones along the top of the quay walls and the kerbs", "tile_m": 1.5},
    {"id": "urban_cobbles", "what": "the lower quay's paving beside the water: small stone setts", "tile_m": 1.5},
    {"id": "urban_flagstones", "what": "pavements and the bridge's footway: paving slabs", "tile_m": 4.0},
    {"id": "urban_asphalt", "what": "the roadway of the streets and the bridge", "tile_m": 6.0},
    {"id": "urban_stone_face", "what": "the walls of the street's buildings (windows, balconies and shopfronts are drawn into them)", "tile_m": 4.0},
    {"id": "urban_plain", "what": "plain side and back walls of those buildings", "tile_m": 4.0},
    {"id": "urban_zinc", "what": "the buildings' mansard roofs", "tile_m": 3.0},
    {"id": "urban_metalwork", "what": "railings of the bridge and balconies, lamp posts, benches and bollards: painted metal", "tile_m": 1.2},
]
# What the dressing adds that a place may not have; the Material Director may say to leave one out
# (its plan's `omit`), and the plainer thing is built: a ground floor of stone and plain openings, a
# road with no paint, no lamps, benches or bollards.
OPTIONAL_ELEMENTS = [
    {"id": "urban_shopfronts", "what": "shopfronts with awnings and sign bands along the ground floor of the invented street "
                                       "buildings (left out: a plain stone ground floor with dark openings)"},
    {"id": "urban_road_markings", "what": "painted edge and centre lines on the invented roadways (left out: bare asphalt)"},
    {"id": "urban_street_furniture", "what": "lamp posts, benches and bollards along the invented quays and bridge (left out: none)"},
]
# texture key (prefix) -> the surface whose decision it follows
SURFACE_OF = (("urban_facade", "urban_stone_face"), ("urban_shopfront", "urban_stone_face"), ("urban_mansard", "urban_zinc"),
              ("urban_zinc", "urban_zinc"), ("urban_flagstones", "urban_flagstones"), ("urban_bridge_walk", "urban_flagstones"),
              ("urban_cobbles", "urban_cobbles"), ("urban_asphalt", "urban_asphalt"), ("urban_road", "urban_asphalt"),
              ("urban_bridge_road", "urban_asphalt"), ("urban_bridge_deck", "urban_asphalt"),
              ("urban_quaywall", "urban_ashlar"), ("urban_ashlar", "urban_ashlar"), ("urban_bridge_stone", "urban_ashlar"),
              ("urban_coping", "urban_coping"), ("urban_plain", "urban_plain"), ("urban_stone_face", "urban_stone_face"),
              ("urban_bridge_railing", "urban_metalwork"), ("urban_balcony_rail", "urban_metalwork"),
              ("urban_lamp", "urban_metalwork"), ("urban_bench", "urban_metalwork"), ("urban_bollard", "urban_metalwork"))


def surface_of(key: str) -> Optional[str]:
    return next((sid for p, sid in SURFACE_OF if key.startswith(p)), None)


# The photograph as a whole is not shown to the repaint as a reference: its image tokens
# carry what is in it, and at a third of a crop's strength a river view still painted tour
# boats and towers into the paving and a river into the shop windows. With no part of the
# photograph to refer to, a texture is held to the picture's measured tones as before
# (pipeline/urban/style.py). A style-only image reference needs a model this repository
# does not have.
PHOTO_REFERENCE_SCALE = 0.0


FACADE_REPEATS = 2       # facade texture repeats laid side by side, each bay its own
# which way each tile's repeat is broken up by variation.atlas (u, v). A road keeps its v: it
# runs once across the road's width, with the markings.
ATLAS = {"urban_zinc": (True, True), "urban_ashlar": (True, True), "urban_quaywall": (True, True), "urban_bridge_stone": (True, True),
         "urban_coping": (True, True), "urban_cobbles": (True, True), "urban_flagstones": (True, True),
         "urban_bridge_walk": (True, True), "urban_asphalt": (True, True), "urban_plain": (True, True),
         "urban_road": (True, False), "urban_bridge_road": (True, False)}
VARIANT_STRENGTH = 0.5          # image-to-image strength of a variant, from the accepted repaint
MIN_VARIANT_AGREEMENT = 0.4     # variation.same_layout between a variant and the repaint it came from (four
#                                 repaints of one wall measured 0.5 to 0.58 with each other, unlike ones under 0.25)
MIN_STRUCTURE = 0.18     # variation.structure_agreement a repaint must keep with its start (kept layouts
#                          measured 0.28 to 0.33, a tile redrawn as something else 0.02)


def shows_surface(crop: Image.Image) -> bool:
    """A crop big and square enough to show a surface, not only a colour."""
    return min(crop.size) >= 64 and max(crop.size) <= 4 * min(crop.size)


def tone_source(crop: Image.Image, min_share: float = 0.3) -> Optional[Image.Image]:
    """The pixels of a reference crop that can be a built surface's colour: not sky or water
    (blue), not foliage (green). None when they are under `min_share` of the crop -- a
    bridge seen across a river is mostly the river."""
    from skimage.color import rgb2lab
    a = np.asarray(crop.convert("RGB"), dtype=np.float32).reshape(-1, 3)
    lab = rgb2lab(a.reshape(-1, 1, 3) / 255.0).reshape(-1, 3)
    keep = ~(lab[:, 2] < -8.0) & ~((lab[:, 1] < -8.0) & (lab[:, 2] > 6.0))
    if keep.mean() < min_share or keep.sum() < 24:
        return None
    return Image.fromarray(a[keep].astype(np.uint8).reshape(-1, 1, 3), "RGB")


def _reference(materials: Optional[dict], photo: Optional[Image.Image], key: str):
    """(the picture a texture is restyled toward, its strength or None for the stage's own,
    a patch of the surface's own material to hold its colour to, or None): the Material
    Director's reference crop or shared patch for the texture's surface; the whole
    photograph, weakly, when it named none; (None, None, None) with no plan."""
    e = (materials or {}).get(surface_of(key) or "")
    if not e or photo is None or e.get("agent_decision") is None:
        return None, None, None
    from pipeline.material_director.share import crop_box
    if e.get("tone_box") and not e.get("reference_box"):
        return None, None, crop_box(photo, e["tone_box"])
    crop = crop_box(photo, e.get("reference_box") or e.get("patch_box"))
    if crop is None:
        return (photo, PHOTO_REFERENCE_SCALE, None) if PHOTO_REFERENCE_SCALE > 0.0 else (None, None, None)
    return crop, None, (crop if e.get("agent_decision") == "share" else None)


def apply_style(out: dict, style, repaint: Optional[Callable] = None, seed: int = 0,
                log: Callable[[str], None] = print, where: str = "", materials: Optional[dict] = None,
                photo: Optional[Image.Image] = None, locked: Optional[set] = None, restyle: Optional[Callable] = None,
                variants: Optional[dict] = None, n_variants: int = 4) -> dict:
    """Every urban texture moved to the source picture's look (pipeline/urban/style.py):
    colour-matched per role, and -- with `repaint(image, prompt, strength, seed)` -- repainted
    image-to-image from that colour-matched start, so the drawn windows, awnings and slabs
    come back weathered and lit (or brushed, for a painting) instead of drawn. Returns the
    measured style distances {key: {"before": .., "after": ..}}."""
    from pipeline.urban import style as sty
    report = {}
    if style is None:
        return report
    pending: list = []
    done: dict[int, Image.Image] = {}                 # shared images (bridge walk = flagstones) are styled once
    # A composed texture's wall is the facade's stone, whatever share of it is glass or zinc.
    fac = next((out[k] for k in sorted(out) if k.startswith("urban_facade")), None)
    wall_body = np.median(sty.rgb_to_lab(np.asarray(fac.convert("RGB"), dtype=np.float32)).reshape(-1, 3), axis=0) if fac is not None else None
    # A shared image (the bridge's footway is the flagstones) is styled once, under the key that
    # has a repaint: sorted alone, "urban_bridge_walk" came first, has none, and the slabs
    # stayed a drawing.
    has_spec = lambda k: any(k.startswith(p) for p in REPAINT)
    for key in sorted(out, key=lambda k: (not has_spec(k), k)):
        img = out[key]
        if id(img) in done:
            out[key] = done[id(img)]
            continue
        if locked and id(img) in locked:
            # made of the photograph's own material (the Material Director's `share`): it is
            # already the picture's look, and a repaint or a palette match would take it away
            report[key] = {"role": _role(key), "shared": True}
            continue
        role = _role(key)
        before = sty.distance(img, style, role)
        ppm = PX_PER_M.get(next((p for p in PX_PER_M if key.startswith(p)), ""), None) or (
            img.width / TILE_M[key][0] if key in TILE_M else img.width / 4.0)
        kw = {"px_per_m": ppm, "body": wall_body if key.startswith(("urban_facade", "urban_shopfront")) else None}
        # metal cut-outs and prop atlases keep their drawing; their tone moves a little
        base = (sty.condition(img, style, role, seed, **kw) if img.mode != "RGBA"
                else sty.restyle(img, style, role, seed, add_detail=False, brushwork=0.0, **kw))
        new = base
        spec = next((v for p, v in REPAINT.items() if key.startswith(p)), None)
        if repaint is not None and spec is not None and img.mode != "RGBA":
            try:
                # how far the repaint may leave the composed layout: a roof's dormer came back in
                # perspective at 0.62, so a roof gets less
                # (at 0.46 a drawn facade stayed a drawing; at 0.62 it came back as masonry or paint)
                # A photograph needs more: at 0.62 flat drawn glass and zinc stayed flat graphics.
                strength = (0.62 if style.painted else 0.78) - (0.1 if role == "roof" else 0.0)
                if not style.painted and key.startswith(("urban_facade", "urban_shopfront", "urban_mansard")):
                    # Drawn glass, awnings and a dormer are flat fills, and from a flat fill the
                    # repaint at 0.78 gave the same fills back (vector shop windows, a cartoon
                    # dormer); masonry, which starts with grain, came back photographed.
                    strength = {"urban_facade": 0.86, "urban_shopfront": 0.84, "urban_mansard": 0.88}[
                        next(p for p in ("urban_facade", "urban_shopfront", "urban_mansard") if key.startswith(p))]
                # `where`: the Scene Plan's place, so the period and the stone are the place's own
                # "flat" in this prompt gave flat-design illustrations (vector shop windows, a
                # cartoon dormer): the view is asked for as a camera's, square to the surface.
                material = (spec[0] + ", photographed square-on with a long lens, no perspective distortion, no lettering"
                            + (f", {where}" if where else ""))
                # The Material Director's reference for this surface: the repaint is shown that
                # part of the photograph (image tokens beside the prompt), and a plain material
                # is then held to the reference's own colour, not to the palette statistics.
                ref, ref_scale, own_material = _reference(materials, photo, key)
                e = (materials or {}).get(surface_of(key) or "") or {}
                if (ref is not None or own_material is not None) and e.get("material"):
                    material = material.replace(spec[0], f"{spec[0]}; {e['material']}", 1)
                if ref is not None:
                    got = repaint(base, sty.repaint_prompt(style, material), strength, seed + sum(map(ord, key)),
                                  reference=ref, reference_scale=ref_scale)
                else:
                    got = repaint(base, sty.repaint_prompt(style, material), strength, seed + sum(map(ord, key)))
                composed = key.startswith(("urban_facade", "urban_shopfront", "urban_mansard"))
                if got is not None and not composed:
                    # The repaint may only change the surface, not what the tile is: at this strength it
                    # sometimes returns another layout (paving as slabs three metres across, seen at an
                    # angle). Asked again more gently, then refused.
                    for gentler in (strength - 0.2, None):
                        agree = var.structure_agreement(base, got)
                        a, b = var.feature_scale(base), var.feature_scale(got)
                        if agree >= MIN_STRUCTURE and not (a > 0 and b > 0 and not 0.7 <= b / a <= 1.25):
                            break
                        log(f"urban texture {key}: the repaint left the tile's layout (agreement {agree:.2f}, needs {MIN_STRUCTURE}; "
                            f"features {b / a if a > 0 else 1.0:.2f} times the start's size); "
                            + (f"asked again at strength {gentler:.2f}" if gentler else "refused, the laid-out texture stands"))
                        got = repaint(base, sty.repaint_prompt(style, material), gentler, seed + sum(map(ord, key)) + 1) if gentler else None
                        if got is None:
                            break
                if got is not None:
                    wu, wv = next((v for p, v in WRAPS.items() if key.startswith(p)), (True, True))
                    # toward its edges it returns to the start, in its own colour (returning to the
                    # start's left a pale frame round every repeat)
                    got = sty.edge_keep(got, tone_to(base, got), wu, wv)
                    hold = own_material if own_material is not None else (ref if ref is not photo else None)
                    styling = (restyle is not None and photo is not None and e.get("agent_decision") is not None
                               and not key.startswith(("urban_shopfront", "urban_mansard")))
                    def held(g):
                        if hold is not None and not composed and (own_material is not None or shows_surface(hold)):
                            # the colour of the photograph's own patch or of the agent's clean reference
                            from pipeline.terrain.material_tiles import match_albedo
                            return match_albedo(g, hold)
                        # the repaint drifts in colour: hold it to the source again, without adding noise
                        return sty.restyle(g, style, role, seed, add_detail=False, brushwork=0.35, strength=0.6, **kw)
                    new = held(got)
                    # Variants for the atlas (variation.atlas): the accepted repaint repainted again, gently,
                    # from other seeds -- the same stones with other stains. (Repainting the start again
                    # at full strength gave other layouts: setts of another size, a carved relief on a
                    # coping; laid side by side they made a patchwork.) Each returns to the first at its
                    # edges, so any of them tiles against any other.
                    gots = [got]
                    if variants is not None and not composed and wu and wv and n_variants > 1:
                        for j in range(1, n_variants):
                            g = repaint(got, sty.repaint_prompt(style, material), VARIANT_STRENGTH, seed + sum(map(ord, key)) + 1000 * j)
                            if g is not None and var.same_layout(got, g, MIN_VARIANT_AGREEMENT)[0]:
                                gots.append(sty.edge_keep(g, tone_to(got, g), wu, wv))
                    news = [new] + [held(g) for g in gots[1:]]
                    if len(news) > 1:
                        variants[id(new)] = news
                    if styling:
                        # The Material Director's `transfer`, done after every repaint (the two models
                        # do not fit on one card together): see the pass below.
                        pending.append((key, gots, news, material, hold, seed + sum(map(ord, key)), composed, wu, wv))
            except Exception as exc:     # noqa: BLE001 -- the colour-matched texture stands
                log(f"urban texture {key}: repaint failed ({type(exc).__name__}: {exc}); colour-matched only")
        done[id(img)] = new
        out[key] = new
        report[key] = {"role": role, "before": before, "after": sty.distance(new, style, role)}
    # The Material Director's `transfer`: each repainted surface redrawn in the look of the
    # photograph (material_director/transfer.py: a style-only image reference). What the pass
    # may change is the surface's colour and grain, never its layout or scale (variation.
    # lock_structure: on the bridge it had turned paving into slabs metres across, cracked).
    #   * a reference that shows a surface (64 px and more on its short side, no longer than
    #     four times that) is the look, and the colour (lightness moved 40 at most);
    #   * a thinner or smaller one (a far quay wall is a band 20 px high) is the colour only,
    #     and that in part: lightness moved 25 at most and half the hue (the strip is in shade,
    #     and shade is dark and blue); the photograph as a whole is the look, and gives no
    #     colour (it is mostly water and sky);
    #   * a reference that is mostly water, sky or foliage gives no colour: the surface keeps
    #     the picture's measured tone for its role, as before.
    # A facade's composed bay is left less far, so its windows stay where the block's bays are;
    # a drawn shopfront and dormer are not redrawn (they came back melted). Each plain tile is
    # variant (the same start repainted from other seeds) is redrawn the same way. A failure
    # leaves the colour-held repaint.
    for key, gots, fallbacks, material, hold, sd, composed, wu, wv in pending:
        try:
            surface = hold is not None and shows_surface(hold)
            colour = tone_source(hold) if hold is not None else None
            if colour is None:
                surface = False
            made = []
            for j, (got, fallback) in enumerate(zip(gots, fallbacks)):
                # how far the colour is taken: a patch that shows the surface, whole; a colour source the
                # agent named, whole unless it lies in shade; a strip nobody vouched for, in part
                named = (materials or {}).get(surface_of(key) or "", {}).get("rung") == "colour"
                shaded = bool((materials or {}).get(surface_of(key) or "", {}).get("shaded"))
                max_dl, chroma = (40.0, 1.0) if surface else ((40.0, 1.0) if named and not shaded else (25.0, 0.5 if not named else 0.7))
                start = fallback.convert("RGB") if colour is None else tone_to(got, colour, max_dl, chroma)
                styled = restyle(start, material, hold if surface else photo, sd + 101 * j, composed, whole=not surface)
                if styled is None:
                    break
                styled = var.lock_structure(start, styled, (wu, wv))
                if not surface:
                    styled = tone_to(styled, start)
                made.append(sty.edge_keep(styled, start, wu, wv))
            if not made:
                continue
        except Exception as exc:  # noqa: BLE001
            log(f"urban texture {key}: style transfer failed ({type(exc).__name__}: {exc}); colour-held repaint")
            continue
        old = out[key]
        for k in out:
            if out[k] is old:
                out[k] = made[0]
                report.setdefault(k, {})["transfer"] = "the reference's look" if surface else "the photograph's look" + (
                    ", the reference's colour in part" if colour is not None else "")
        if variants is not None:
            variants.pop(id(old), None)
            if len(made) > 1:
                variants[id(made[0])] = made
        log(f"urban texture {key}: redrawn in the look of " + (f"its reference ({hold.width}x{hold.height} px)" if surface else
            "the photograph" + (f", toward the colour of its reference ({hold.width}x{hold.height} px)" if colour is not None else
                                (" (its reference is mostly water, sky or foliage: no colour taken)" if hold is not None else "")))
            + (f"; {len(made)} variants" if len(made) > 1 else ""))
    return report


def build_textures(generate: Optional[Callable[[str, int, int], Optional[Image.Image]]] = None,
                   seed: int = 0, built_rgb: Optional[tuple] = None, log: Callable[[str], None] = print,
                   style=None, repaint: Optional[Callable] = None, report: Optional[dict] = None, where: str = "",
                   lamps_lit: bool = False, materials: Optional[dict] = None, photo: Optional[Image.Image] = None,
                   restyle: Optional[Callable] = None, repeats: Optional[dict] = None, atlas_n: int = 4,
                   atlas_cell: int = 512, omit: Optional[dict] = None) -> dict:
    """{mesh key: PIL image} for every urban mesh key. `generate(prompt, size, seed)` makes a
    seamless material (None: procedural only). With `style` (urban/style.py's measurement
    of the source picture) every texture is then moved to the picture's look (apply_style);
    `report` receives the style distances."""
    # The Material Director's decisions ({surface id: entry}; None: none were made). A surface
    # it says is the photograph's own material is made from the photographed patch
    # (material_director/share.py) and then left alone; the rest are restyled toward the
    # reference it names (apply_style).
    locked: set = set()
    shared_made: dict[str, Optional[Image.Image]] = {}

    def shared(sid: str) -> Optional[Image.Image]:
        if sid in shared_made:
            return shared_made[sid]
        shared_made[sid] = None
        e = (materials or {}).get(sid)
        if not e or e.get("decision") != "share" or photo is None:
            return None
        try:
            from pipeline.material_director import share as shr
            patch = shr.crop_box(photo, e.get("patch_box"))
            tile_m = next((float(s["tile_m"]) for s in SURFACES if s["id"] == sid), 3.0)
            grow = None
            if repaint is not None:
                grow = lambda img, prompt, strength, sd, ref: repaint(img, prompt, strength, sd, reference=ref, reference_scale=1.0)
            tex = shr.shared_texture(patch, e.get("how") or "none", e.get("material") or "", 1024, tile_m,
                                     e.get("m_per_px"), grow=grow, seed=seed + sum(map(ord, sid)), log=log) if patch is not None else None
            if tex is not None:
                log(f"urban texture {sid}: the photograph's own material ({e.get('how')}, from {e.get('source_name') or 'a patch'})")
                locked.add(id(tex))
            else:
                log(f"urban texture {sid}: the shared material could not be made ({e.get('how')}); generated and restyled toward its patch")
            shared_made[sid] = tex
        except Exception as exc:  # noqa: BLE001 -- the generated texture stands
            log(f"urban texture {sid}: sharing failed ({type(exc).__name__}: {exc}); generated")
        return shared_made[sid]

    gen: dict[str, Optional[Image.Image]] = {}
    if generate is not None:
        # Asphalt and zinc stay drawn: FLUX gave rubber tiles and a corrugated roof with artefacts.
        for key in ("urban_ashlar", "urban_coping", "urban_cobbles", "urban_flagstones", "urban_plain", "urban_stone_face"):
            try:
                gen[key] = generate(PROMPTS[key], 1024, seed + len(gen))
                if gen[key] is not None:
                    log(f"urban texture {key}: generated")
            except Exception as exc:     # a failed generation falls back to the drawn texture
                log(f"urban texture {key}: generation failed ({type(exc).__name__}: {exc}); procedural")
                gen[key] = None
    out = {}
    for key in ("urban_ashlar", "urban_coping", "urban_cobbles", "urban_flagstones", "urban_asphalt", "urban_plain", "urban_zinc"):
        img = gen.get(key) or procedural(key, seed)
        if key == "urban_ashlar" and repaint is not None and style is not None:
            # The generator lays ashlar as a grid of square tiles whatever it is asked; with a
            # repaint to follow, the courses are drawn here (long blocks, staggered joints) and
            # the repaint gives them a photographed surface.
            img = procedural(key, seed)
        if key in ("urban_ashlar", "urban_coping", "urban_plain"):
            img = tint_match(img, built_rgb, 0.5)
        out[key] = shared(key) or img
    # Paving: slabs laid out procedurally over generated stone grain (FLUX's own flagstones
    # repeated inside the image, a visible grid on the bridge footway).
    out["urban_flagstones"] = shared("urban_flagstones") or slabs(None, seed=seed)
    # The river face below the coping: the same masonry, darker and greener toward the water line.
    qa = np.asarray(out["urban_ashlar"].convert("RGB"), dtype=np.float32)
    rows = np.linspace(0.0, 1.0, qa.shape[0])[:, None, None]          # 0 top .. 1 bottom of one repeat
    out["urban_quaywall"] = _to_img(qa * (0.80 - 0.14 * rows) * np.array([0.98, 1.0, 0.97]))
    if id(out["urban_ashlar"]) in locked:
        locked.add(id(out["urban_quaywall"]))            # the same photographed stone, wet
    lines = "urban_road_markings" not in (omit or {})
    out["urban_road"] = road_markings(out["urban_asphalt"], paint_lines=lines)
    out["urban_bridge_road"] = road_markings(out["urban_asphalt"], width_m=14.9, paint_lines=lines)
    out["urban_bridge_walk"] = out["urban_flagstones"]
    out["urban_bridge_stone"] = out["urban_ashlar"]
    out["urban_bridge_railing"] = railing()
    out["urban_balcony_rail"] = railing(height_m=0.95)
    stone = shared("urban_stone_face")
    if stone is None:
        stone = gen.get("urban_stone_face")
        if stone is not None:
            stone = tint_match(stone, built_rgb, 0.5)
    for v in range(3):
        for n in (5, 6):
            out[f"urban_facade_{v}_{n}"] = facade_column(v, n, stone=stone, seed=seed, repeats=FACADE_REPEATS if repeats is not None else 1)
    for k in range(3):
        out[f"urban_shopfront_{k}"] = shopfront_bay(stone=stone, seed=seed + 5 * k, awning=k, plain="urban_shopfronts" in (omit or {}))
    out["urban_mansard"] = mansard_bay(seed=seed, zinc=(out["urban_zinc"] if id(out["urban_zinc"]) in locked else gen.get("urban_zinc")))
    for k in ("urban_lamp", "urban_bench", "urban_bollard"):
        out[k] = prop_atlas(k, lit=lamps_lit)
    # Painted metal that the photograph shows (a railing, a lamp post) takes that paint's colour.
    metal = (materials or {}).get("urban_metalwork") or {}
    if photo is not None and metal.get("decision") == "share" and metal.get("patch_box"):
        from pipeline.material_director.share import crop_box
        mp = crop_box(photo, metal["patch_box"])
        if mp is not None:
            dark = np.asarray(mp, dtype=np.float32).reshape(-1, 3)
            dark = dark[dark.sum(axis=1) <= np.percentile(dark.sum(axis=1), 50)].mean(axis=0)   # the metal, not what shows through it
            for k in ("urban_bridge_railing", "urban_balcony_rail", "urban_lamp", "urban_bench", "urban_bollard"):
                out[k] = _recolour(out[k], tuple(float(v) for v in dark))
                locked.add(id(out[k]))
            log(f"urban metalwork: the photographed paint's colour {tuple(int(v) for v in dark)}")
    variants: dict = {}
    if "urban_shopfronts" in (omit or {}):
        for k in range(3):
            locked.add(id(out[f"urban_shopfront_{k}"]))        # not repainted: the repaint is what writes shop signs
    if style is not None:
        rep = apply_style(out, style, repaint, seed, log, where=where, materials=materials, photo=photo, locked=locked,
                          restyle=restyle, variants=variants if repeats is not None else None)
        if report is not None:
            report.update(rep)
    if "urban_shopfronts" in (omit or {}):
        # the plain ground floor in the colour of the storeys above it, as they now stand
        fac = next((out[k] for k in sorted(out) if k.startswith("urban_facade")), None)
        if fac is not None:
            wall = tone_source(fac.resize((256, 256))) or fac
            for k in range(3):
                out[f"urban_shopfront_{k}"] = tone_to(out[f"urban_shopfront_{k}"], wall, 40.0)
    if repeats is not None:
        # The repeat broken up (variation.atlas): each plain tile becomes atlas_n x atlas_n repeats in
        # one image, and `repeats` tells the caller what to divide that mesh's UVs by.
        for k in out:
            if k.startswith("urban_facade"):
                repeats[k] = (FACADE_REPEATS, 1)
        made: dict[int, Image.Image] = {}
        for k in sorted(out):
            n = next((v for p, v in ATLAS.items() if k.startswith(p)), None)
            if n is None or atlas_n < 2 or out[k].mode == "RGBA":
                continue
            img = out[k]
            if id(img) not in made:
                tile_m = next((v[0] for p, v in TILE_M.items() if k.startswith(p)), 4.0)
                made[id(img)] = var.atlas(variants.get(id(img)) or [img], n=atlas_n, cell=atlas_cell, seed=seed + sum(map(ord, k)),
                                          tile_m=tile_m, wrap=n, blocks=k not in ("urban_asphalt", "urban_road", "urban_bridge_road"),
                                          flip_v=_role(k) in ("paving", "road"))
                log(f"urban texture {k}: {atlas_n} repeats a side in one image, {len(variants.get(id(img)) or [img])} variant(s), "
                    f"repeat now {tile_m * atlas_n:g} m")
            out[k] = made[id(img)]
            repeats[k] = (atlas_n if n[0] else 1, atlas_n if n[1] else 1)
        if repeats.get("urban_ashlar") and "urban_quaywall" in out:
            # the river face is the same masonry as it now stands, darker and greener toward the water
            # line of each repeat (made before the styling above, it had kept the unstyled stone)
            qa = np.asarray(out["urban_ashlar"].convert("RGB"), dtype=np.float32)
            nv = repeats["urban_ashlar"][1]
            rows = np.tile(np.linspace(0.0, 1.0, qa.shape[0] // nv), nv)[:qa.shape[0], None, None]
            out["urban_quaywall"] = _to_img(qa * (0.80 - 0.14 * rows) * np.array([0.98, 1.0, 0.97]))
            repeats["urban_quaywall"] = repeats["urban_ashlar"]
    return out
