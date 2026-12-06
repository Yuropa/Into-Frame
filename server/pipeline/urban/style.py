"""The look of what the pipeline invents for the built environment, taken from the source image
(server/pipeline/urban/style.py).

A quay wall, a facade or a pavement the photograph never showed is generated or drawn, and
left alone it looks like what it is: clean, pale, evenly lit computer graphics standing in
a photograph's (or a painting's) world. This module measures the picture's own built
surfaces and makes every invented surface answer to them:

  * `measure(context)` -> SourceStyle: the built pixels inside the photographed cone
    (region type "built"), their palette (k-means in Lab: the wall tone, the roof tone,
    the dark of openings and shadow), their value range and chroma limit, how much detail
    they carry at three scales, whether the picture is a painting, and a few crops of them.
  * `restyle(image, style, role)`: one texture moved to that palette -- mean and spread in
    Lab toward the role's cluster, luminance held inside the source's range, chroma held
    under the source's limit, detail raised to the source's where the texture is flatter
    (a generated ashlar is far smoother than a photographed wall), and for a painting
    the picture's own brushwork laid in (`brush`).
  * `repaint_prompt(style, material)` and `condition(image, style)`: what an image-to-image
    pass is asked for and started from, so the generator works from the source's own
    colours rather than from a prompt's idea of "pale limestone".

Nothing here is keyed on a scene: a photograph of brick terraces gives brick-red walls and
a painting of a grey boulevard gives grey paint.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image, ImageFilter

BUILT_TYPE = 5                    # PANORAMA_REGION_TYPE_MAP_TERRAIN's "built"
MIN_BUILT_PX = 400

# role -> which measured tone it answers to, and how far it is pulled (0..1)
ROLES = {
    "wall": ("wall", 0.85), "stone": ("wall", 0.85), "facade": ("wall", 0.8), "quay": ("wall", 0.8),
    "paving": ("ground", 0.8), "road": ("ground", 0.6), "roof": ("roof", 0.8), "metal": ("dark", 0.5),
}


# ---- colour ------------------------------------------------------------------------------

def _srgb_to_lin(c):
    c = np.asarray(c, dtype=np.float32) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055) * 255.0


def rgb_to_lab(rgb) -> np.ndarray:
    lin = _srgb_to_lin(rgb)
    m = np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.0721750], [0.0193339, 0.1191920, 0.9503041]],
                 dtype=np.float32)
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], axis=-1)


def lab_to_rgb(lab) -> np.ndarray:
    lab = np.asarray(lab, dtype=np.float32)
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], axis=-1)
    xyz = np.where(f > 0.206893, f ** 3, (f - 16 / 116) / 7.787) * np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
    m = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]],
                 dtype=np.float32)
    return _lin_to_srgb(xyz @ m.T)


def _blur(a: np.ndarray, sigma: float, wrap: bool = False) -> np.ndarray:
    """Gaussian blur of a 2D float array (wrap: the image tiles)."""
    if sigma <= 0:
        return a
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(np.asarray(a, dtype=np.float32), sigma, mode="wrap" if wrap else "nearest")


def _kmeans(x: np.ndarray, k: int, seed: int = 0, iters: int = 20):
    rng = np.random.default_rng(seed)
    c = x[rng.choice(len(x), k, replace=False)].copy()
    lab = np.zeros(len(x), dtype=int)
    for _ in range(iters):
        d = ((x[:, None, :] - c[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        for j in range(k):
            if (lab == j).any():
                c[j] = x[lab == j].mean(0)
    return c, lab


# ---- measurement -------------------------------------------------------------------------

DETAIL_SIGMAS = (1.5, 6.0, 24.0)          # px at a 256 px reference: fine grain, block, stain
DETAIL_CAP = (0.8, 1.2, 1.5)              # most L std of noise added per band


@dataclass
class SourceStyle:
    painted: bool = False
    n_px: int = 0
    lab_mean: tuple = (70.0, 0.0, 8.0)
    lab_std: tuple = (12.0, 3.0, 5.0)
    tones: dict = field(default_factory=dict)      # "wall" | "roof" | "dark" | "ground" -> (L, a, b)
    spread: dict = field(default_factory=dict)     # same keys -> L std inside the cluster
    l_range: tuple = (15.0, 92.0)                  # 2nd..98th percentile of L over the built pixels
    chroma_max: float = 30.0                       # 98th percentile of chroma
    detail: tuple = (2.0, 3.0, 4.0)                # L std of the band at each DETAIL_SIGMAS
    crops: list = field(default_factory=list)      # PIL crops of built surface, source resolution
    why: str = ""

    def summary(self) -> dict:
        r = lambda v: [round(float(x), 1) for x in v]
        return {"painted": self.painted, "built_px": self.n_px, "lab_mean": r(self.lab_mean), "lab_std": r(self.lab_std),
                "tones": {k: r(v) for k, v in self.tones.items()}, "l_range": r(self.l_range),
                "chroma_max": round(float(self.chroma_max), 1), "detail": r(self.detail), "crops": len(self.crops)}


def _band_detail(L: np.ndarray, mask: Optional[np.ndarray] = None, wrap: bool = False) -> tuple:
    """L std of three band-passed copies (between successive DETAIL_SIGMAS), over mask."""
    out, prev = [], L
    for s in DETAIL_SIGMAS:
        lo = _blur(L, s, wrap)
        band = prev - lo
        out.append(float(band[mask].std()) if mask is not None and mask.any() else float(band.std()))
        prev = lo
    return tuple(out)


def measure_image(photo: Image.Image, built: np.ndarray, painted: bool = False, ground: Optional[np.ndarray] = None,
                  seed: int = 0) -> Optional[SourceStyle]:
    """SourceStyle from a picture and a boolean mask of its built surfaces (same size)."""
    rgb = np.asarray(photo.convert("RGB"), dtype=np.float32)
    built = np.asarray(built, dtype=bool)
    if built.shape != rgb.shape[:2] or int(built.sum()) < MIN_BUILT_PX:
        return None
    lab = rgb_to_lab(rgb)
    px = lab[built]
    st = SourceStyle(painted=painted, n_px=int(len(px)))
    st.lab_mean, st.lab_std = tuple(px.mean(0)), tuple(px.std(0))
    st.l_range = (float(np.percentile(px[:, 0], 2)), float(np.percentile(px[:, 0], 98)))
    st.chroma_max = float(np.percentile(np.hypot(px[:, 1], px[:, 2]), 98))
    rng = np.random.default_rng(seed)
    sample = px[rng.choice(len(px), min(len(px), 20000), replace=False)]
    k = 4 if len(sample) > 4000 else 3
    cen, lab_i = _kmeans(sample, k, seed)
    share = np.bincount(lab_i, minlength=k) / len(lab_i)
    order = np.argsort(cen[:, 0])                         # dark .. light
    dark = int(order[0])
    lights = [int(j) for j in order[k // 2:]]
    wall = max(lights, key=lambda j: share[j])            # the commonest light tone is the wall
    rest = [int(j) for j in order if j not in (dark, wall)]
    # the roof: of what is left, the least warm (zinc, slate, lead) -- else a darkened wall
    roof = min(rest, key=lambda j: cen[j, 2]) if rest else None
    st.tones["wall"], st.spread["wall"] = tuple(cen[wall]), float(sample[lab_i == wall][:, 0].std())
    st.tones["dark"], st.spread["dark"] = tuple(cen[dark]), float(sample[lab_i == dark][:, 0].std())
    if roof is not None and share[roof] > 0.05:
        st.tones["roof"], st.spread["roof"] = tuple(cen[roof]), float(sample[lab_i == roof][:, 0].std())
    else:
        w = np.array(cen[wall]); st.tones["roof"], st.spread["roof"] = (w[0] * 0.7, w[1] * 0.5, w[2] * 0.3), st.spread["wall"]
    if ground is not None and np.asarray(ground, dtype=bool).sum() >= MIN_BUILT_PX:
        g = lab[np.asarray(ground, dtype=bool)]
        st.tones["ground"], st.spread["ground"] = tuple(np.median(g, 0)), float(g[:, 0].std())
    else:                                                  # paving: the wall's stone, a little greyer and darker
        w = np.array(cen[wall]); st.tones["ground"], st.spread["ground"] = (w[0] * 0.9, w[1] * 0.6, w[2] * 0.6), st.spread["wall"]
    # detail at a 256 px reference: the built area's bounding box scaled so its short side is 256
    ys, xs = np.nonzero(built)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sub_l, sub_m = lab[y0:y1, x0:x1, 0], built[y0:y1, x0:x1]
    st.detail = _band_detail(sub_l, sub_m)
    # crops: the squarest windows that are mostly built
    side = int(max(24, min(y1 - y0, x1 - x0, 192)))
    ii = np.pad(built.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best = []
    for yy in range(y0, max(y0 + 1, y1 - side + 1), max(4, side // 4)):
        for xx in range(x0, max(x0 + 1, x1 - side + 1), max(4, side // 4)):
            f = (ii[yy + side, xx + side] - ii[yy, xx + side] - ii[yy + side, xx] + ii[yy, xx]) / float(side * side)
            if f >= 0.8:
                best.append((f, yy, xx))
    best.sort(reverse=True)
    taken = []
    for f, yy, xx in best:
        if all(abs(yy - ty) >= side // 2 or abs(xx - tx) >= side // 2 for ty, tx in taken):
            taken.append((yy, xx))
        if len(taken) >= 6:
            break
    st.crops = [photo.convert("RGB").crop((xx, yy, xx + side, yy + side)) for yy, xx in taken]
    return st


SKY_TYPE = 0
SKY_LIKE_DE = 14.0                # a "built" pixel this close to the sky's colour is sky seen through a lattice or a window


def _not_sky_like(lab: np.ndarray, built: np.ndarray, sky: np.ndarray) -> np.ndarray:
    """built without the pixels that are the sky's colour (an iron lattice's gaps, glass that
    mirrors the sky): they would be measured as a pale blue wall."""
    if int(sky.sum()) < 100:
        return built
    s = np.median(lab[sky], axis=0)
    keep = built & (np.linalg.norm(lab - s[None, None, :], axis=-1) > SKY_LIKE_DE)
    # A hazy painting's buildings are the sky's colour: when most of the built surface would
    # go, the rule does not apply.
    return keep if int(keep.sum()) >= 0.5 * int(built.sum()) else built


def measure(context, log=None) -> Optional[SourceStyle]:
    """SourceStyle of the run's picture and of the world already built round it, or None when
    neither shows a built surface to answer to. The palette is measured over the whole
    panorama's built pixels (the photograph is inlaid in it, and the surround painted from
    it is the built world the invented surfaces stand beside); the crops come from the
    photograph itself when it shows enough built surface, at its own resolution."""
    try:
        from pipeline.pipeline_context import ContextKey
        from pipeline.panorama.surround import is_painted
        from util.captured_cone import captured_cone_from_context
        tmap = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP_TERRAIN)
        pano = context.input_panorama(ContextKey.PANORAMA)
        if tmap is None or pano is None:
            return None
        t = np.asarray(tmap.depth if hasattr(tmap, "depth") else tmap).astype(int)
        h, w = t.shape[:2]
        pimg = pano.image.convert("RGB").resize((w, h), Image.BILINEAR)
        lab = rgb_to_lab(np.asarray(pimg, dtype=np.float32))
        built = _not_sky_like(lab, t == BUILT_TYPE, t == SKY_TYPE)
        caption = context.input_object(ContextKey.INPUT_CAPTION)
        painted = bool(is_painted(context.input_object(ContextKey.SCENE_PLAN), str(caption or "")))
        ground = np.isin(t, (2, 6))                        # ground, trail: paved or trodden surface
        st = measure_image(pimg, built, painted, ground if ground.sum() >= MIN_BUILT_PX else None)
        if st is None:
            if log:
                log(f"Source style: under {MIN_BUILT_PX} built pixels in the picture and its surround; "
                    "invented surfaces keep their defaults")
            return None
        st.why = f"{st.n_px} built px of the panorama"
        # The roof: built pixels just under the sky (what a building ends in), not a colour cluster.
        sky = t == SKY_TYPE
        band = max(2, h // 160)
        under = np.zeros_like(sky)
        under[band:] = sky[:-band]
        top = built & under
        if int(top.sum()) >= MIN_BUILT_PX // 2:
            r = lab[top]
            st.tones["roof"], st.spread["roof"] = tuple(np.median(r, axis=0)), float(r[:, 0].std())
            st.why += f"; roof tone from {int(top.sum())} skyline px"
        # crops from the photograph itself where it shows built surface (its own resolution)
        photo = context.input_image(ContextKey.INPUT)
        cc = captured_cone_from_context(context, w, h)
        if photo is not None and cc is not None:
            (u0, u1), (v0, v1) = cc.u_range, cc.v_range
            sub = np.zeros((h, w), dtype=bool)
            sub[int(max(0, v0)):int(min(h, v1)), int(max(0, u0)):int(min(w, u1))] = True
            cut = built[int(max(0, v0)):int(min(h, v1)), int(max(0, u0)):int(min(w, u1))]
            img = photo.image.convert("RGB")
            if cut.size and cut.mean() >= 0.05:
                m = np.asarray(Image.fromarray(cut.astype(np.uint8) * 255).resize(img.size, Image.NEAREST)) > 127
                ph = measure_image(img, m, painted)
                if ph is not None:
                    # The picture shows enough built surface to be its own reference: its tones,
                    # range and chroma stand (the surround was painted from it, a copy of a copy).
                    for k in ("wall", "dark", "ground"):
                        st.tones[k], st.spread[k] = ph.tones[k], ph.spread[k]
                    st.lab_mean, st.lab_std, st.l_range, st.chroma_max = ph.lab_mean, ph.lab_std, ph.l_range, ph.chroma_max
                    st.detail = ph.detail
                    if ph.crops:
                        st.crops = ph.crops
                    in_top = top & sub
                    if int(in_top.sum()) >= MIN_BUILT_PX // 2:
                        r = lab[in_top]
                        st.tones["roof"], st.spread["roof"] = tuple(np.median(r, axis=0)), float(r[:, 0].std())
                    st.why += f"; tones, crops and detail from the picture itself ({int(m.sum())} built px)"
        if log:
            log(f"Source style ({st.why}): {st.summary()}")
        return st
    except Exception as exc:  # noqa: BLE001 -- style is a refinement; its failure must not cost the stage
        if log:
            log(f"Source style not measured ({type(exc).__name__}: {exc})")
        return None


# ---- applying it -------------------------------------------------------------------------

def _tile_noise(h: int, w: int, sigma: float, rng) -> np.ndarray:
    n = _blur(rng.normal(0, 1, (h, w)).astype(np.float32), sigma, wrap=True)
    return n / max(float(n.std()), 1e-6)


STROKE_M = 0.22                   # a brush stroke's width on a painted building, in scene metres


def _paint_grain(style: "SourceStyle", h: int, w: int, rng, scale: float = 1.0) -> np.ndarray:
    """The picture's own paint texture as a (h, w) field of lightness offsets: the crops' fine
    detail (what is left after a blur), tiled at random offsets and flips. Zero-mean."""
    out = np.zeros((h, w), dtype=np.float32)
    crops = [c for c in (style.crops or []) if min(c.size) >= 24]
    if not crops:
        return _tile_noise(h, w, 1.2, rng) * style.detail[0]
    for _ in range(3):                                           # three overlapping layers hide the tiling
        c = crops[int(rng.integers(len(crops)))]
        if scale != 1.0:
            c = c.resize((max(24, int(c.width * scale)), max(24, int(c.height * scale))), Image.BICUBIC)
        L = rgb_to_lab(np.asarray(c, dtype=np.float32))[..., 0]
        hp = L - _blur(L, max(2.0, min(L.shape) / 12.0))
        if rng.random() < 0.5:
            hp = hp[:, ::-1]
        reps = (h // hp.shape[0] + 2, w // hp.shape[1] + 2)
        t = np.tile(np.concatenate([hp, hp[::-1]], axis=0), reps)          # mirrored so tiles meet
        oy, ox = int(rng.integers(hp.shape[0])), int(rng.integers(hp.shape[1]))
        out += t[oy:oy + h, ox:ox + w]
    return out / np.sqrt(3.0)


def brush(img: Image.Image, style: "SourceStyle", seed: int = 0, stroke_px: Optional[float] = None,
          amount: float = 1.0) -> Image.Image:
    """Lay brushwork into an image (a painted source, when no image-to-image pass is available,
    and lightly after one): edges pushed about along a smooth random field the width of a
    stroke, colour gathered into dabs (a median over the stroke), and the picture's own
    paint texture added. `stroke_px`: a stroke's width in this image's pixels."""
    if amount <= 0:
        return img
    rng = np.random.default_rng(seed + 77)
    w, h = img.size
    s = float(stroke_px or max(4.0, min(w, h) / 60.0))
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    dx = (_tile_noise(h, w, s * 1.5, rng) * s * 0.45 * amount).round().astype(int)
    dy = (_tile_noise(h, w, s * 1.5, rng) * s * 0.45 * amount).round().astype(int)
    yy, xx = np.mgrid[0:h, 0:w]
    a = a[(yy + dy) % h, (xx + dx) % w]
    # dabs: a median at a reduced size (a stroke about 3 px there), back up softly
    k = max(1.0, s / 3.0)
    small = Image.fromarray(np.uint8(np.clip(a, 0, 255))).resize((max(8, int(w / k)), max(8, int(h / k))), Image.BOX)
    small = small.filter(ImageFilter.MedianFilter(3 if amount < 0.75 else 5))
    dab = np.asarray(small.resize((w, h), Image.BICUBIC), dtype=np.float32)
    o = a * (1 - amount) + dab * amount if amount < 1 else dab
    lab = rgb_to_lab(o)
    # each dab its own slight value (broken colour), then the paint's grain
    lab[..., 0] += _tile_noise(h, w, s * 0.6, rng) * min(4.0, style.detail[1] * 0.6) * amount
    lab[..., 0] += _paint_grain(style, h, w, rng, scale=max(0.25, min(4.0, s / 10.0))) * 0.35 * amount
    return Image.fromarray(np.uint8(np.clip(lab_to_rgb(lab), 0, 255)), "RGB")


def restyle(img: Image.Image, style: Optional[SourceStyle], role: str = "wall", seed: int = 0,
            strength: Optional[float] = None, keep_alpha: bool = True, add_detail: bool = True,
            body=None, px_per_m: Optional[float] = None, brushwork: float = 1.0) -> Image.Image:
    """One invented texture moved to the source's look (module docstring). An RGBA cut-out keeps
    its alpha. `strength` overrides the role's pull. `body` (Lab): the tone of the texture
    that stands for the role's surface when its median does not (a shopfront is mostly
    glass; its wall is the facade's). `px_per_m`: the texture's scale, for a painting's
    stroke width. `brushwork`: how much brush a painted source lays in (0 none)."""
    if style is None:
        return img
    tone_key, pull = ROLES.get(role, ("wall", 0.7))
    if strength is not None:
        pull = float(strength)
    alpha = img.getchannel("A") if (img.mode == "RGBA" and keep_alpha) else None
    lab = rgb_to_lab(np.asarray(img.convert("RGB"), dtype=np.float32))
    sel = (np.asarray(alpha) > 127) if alpha is not None else np.ones(lab.shape[:2], dtype=bool)
    if not sel.any():
        return img
    tgt = np.asarray(style.tones.get(tone_key) or style.lab_mean, dtype=np.float32)
    cur = lab[sel]
    # the texture's own "body" tone is its median: drawn windows and awnings are outliers that
    # must move with the wall, not drag the wall away from its target
    med = np.asarray(body, dtype=np.float32) if body is not None else np.median(cur, axis=0)
    if tone_key == "dark":
        # iron, paint, a lamp: its lightness moves toward the picture's darks, its hue stays its own
        lab[..., 0] += (tgt[0] - med[0]) * pull
    else:
        lab = lab + (tgt - med)[None, None, :] * pull
    # spread of lightness: a flat texture is opened toward the source cluster's spread; a
    # texture with drawn openings (large spread) is left, only held inside the source's range
    cur_std = float(np.percentile(cur[:, 0], 84) - np.percentile(cur[:, 0], 16)) / 2.0
    want = float(style.spread.get(tone_key, style.lab_std[0]))
    if cur_std > 1e-3 and cur_std < want:
        g = float(np.clip((want / cur_std) ** pull, 1.0, 2.0))
        m = float(np.median(lab[sel][:, 0]))
        lab[..., 0] = m + (lab[..., 0] - m) * g
    # detail the source has and the texture lacks, per band, as tileable noise
    if add_detail:
        h, w = lab.shape[:2]
        ref = 256.0 / max(1.0, min(h, w))
        small = np.asarray(Image.fromarray(lab[..., 0].astype(np.float32), "F").resize((max(8, int(w * ref)), max(8, int(h * ref))),
                                                                                      Image.BILINEAR), dtype=np.float32)
        have = _band_detail(small, wrap=True)
        rng = np.random.default_rng(seed + 31)
        for i, s in enumerate(DETAIL_SIGMAS):
            lack = float(np.sqrt(max(style.detail[i] ** 2 - have[i] ** 2, 0.0))) * pull
            # noise stands in for weathering, not for structure: grain is kept faint, stains may show
            if lack > 0.3:
                lab[..., 0] += _tile_noise(h, w, s / ref, rng) * min(lack, DETAIL_CAP[i])
    # hold inside the source: lightness range (soft), chroma limit
    lo, hi = style.l_range
    L = lab[..., 0]
    lab[..., 0] = np.where(L > hi, hi + (L - hi) * 0.35, np.where(L < lo, lo + (L - lo) * 0.35, L))
    # hue: no colour the picture's built surfaces do not have (a drawn window's blue glass in a
    # grey-ochre painting) -- a and b held within three of the source's deviations of its mean
    for c in (1, 2):
        m, sd = float(style.lab_mean[c]), max(float(style.lab_std[c]), 2.0)
        lab[..., c] = m + np.clip(lab[..., c] - m, -3.0 * sd, 3.0 * sd)
    ch = np.hypot(lab[..., 1], lab[..., 2])
    lim = max(style.chroma_max * 1.1, 6.0)
    k = np.where(ch > lim, lim / np.maximum(ch, 1e-3), 1.0)
    lab[..., 1] *= k
    lab[..., 2] *= k
    out = Image.fromarray(np.uint8(np.clip(lab_to_rgb(lab), 0, 255)), "RGB")
    if style.painted and brushwork > 0:
        out = brush(out, style, seed, stroke_px=(STROKE_M * px_per_m if px_per_m else None), amount=brushwork)
    if alpha is not None:
        out = out.convert("RGBA")
        out.putalpha(alpha)
    return out


def distance(img: Image.Image, style: Optional[SourceStyle], role: str = "wall") -> Optional[dict]:
    """How far a texture stands from the source's look: Lab distance of its body tone from the
    role's tone, lightness-spread ratio, and detail ratio per band (1 = the source's)."""
    if style is None:
        return None
    tone_key = ROLES.get(role, ("wall", 0))[0]
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    lab = rgb_to_lab(a)
    if img.mode == "RGBA":
        sel = np.asarray(img.getchannel("A")) > 127
        if sel.any():
            lab_px = lab[sel]
        else:
            lab_px = lab.reshape(-1, 3)
    else:
        lab_px = lab.reshape(-1, 3)
    med = np.median(lab_px, axis=0)
    tgt = np.asarray(style.tones.get(tone_key) or style.lab_mean)
    h, w = lab.shape[:2]
    ref = 256.0 / max(1.0, min(h, w))
    small = np.asarray(Image.fromarray(lab[..., 0].astype(np.float32), "F").resize((max(8, int(w * ref)), max(8, int(h * ref))),
                                                                                  Image.BILINEAR), dtype=np.float32)
    have = _band_detail(small, wrap=True)
    return {"delta_e": round(float(np.linalg.norm(med - tgt)), 1),
            "detail_ratio": [round(have[i] / max(style.detail[i], 1e-3), 2) for i in range(3)],
            "over_range": round(float(((lab_px[:, 0] > style.l_range[1] + 2) | (lab_px[:, 0] < style.l_range[0] - 2)).mean()), 3),
            "over_chroma": round(float((np.hypot(lab_px[:, 1], lab_px[:, 2]) > style.chroma_max * 1.1).mean()), 3)}


# ---- image-to-image conditioning ----------------------------------------------------------

def manner(style: Optional[SourceStyle]) -> str:
    """The phrase a generator is given for the picture's manner."""
    if style is not None and style.painted:
        return ("an oil painting with loose visible brushstrokes and thick broken dabs of paint, soft edges, "
                "no photographic detail, no sharp lines")
    return ("a real photograph taken with a camera, photorealistic, real materials with depth, relief and small "
            "shadows, natural weathering, dirt and stains, slightly worn, sharp detail")


def condition(img: Image.Image, style: Optional[SourceStyle], role: str = "wall", seed: int = 0, **kw) -> Image.Image:
    """The image an image-to-image pass starts from: the texture already in the source's palette."""
    return restyle(img.convert("RGB"), style, role, seed, add_detail=True, **kw)


def edge_keep(new: Image.Image, base: Image.Image, wrap_u: bool = True, wrap_v: bool = True, frac: float = 0.06) -> Image.Image:
    """A repainted texture that still tiles: `base` tiles, so toward each wrapping edge the
    result returns to it (a smooth ramp over `frac` of the side)."""
    a = np.asarray(new.convert("RGB").resize(base.size, Image.LANCZOS), dtype=np.float32)
    b = np.asarray(base.convert("RGB"), dtype=np.float32)
    h, w = a.shape[:2]
    m = np.ones((h, w), dtype=np.float32)
    def ramp(n):
        k = max(2, int(n * frac))
        r = np.ones(n, dtype=np.float32)
        t = np.linspace(0.0, 1.0, k)
        t = t * t * (3 - 2 * t)
        r[:k], r[-k:] = t, t[::-1]
        return r
    if wrap_u:
        m *= ramp(w)[None, :]
    if wrap_v:
        m *= ramp(h)[:, None]
    return Image.fromarray(np.uint8(np.clip(a * m[..., None] + b * (1 - m[..., None]), 0, 255)), "RGB")


def repaint_prompt(style: Optional[SourceStyle], material: str) -> str:
    """What an image-to-image pass is asked for: the material, in the picture's manner."""
    if style is not None and style.painted:
        return f"{material}, painted: {manner(style)}"
    return f"{material}; {manner(style)}"


def style_texture(style: Optional[SourceStyle], img: Image.Image, role: str = "wall", seed: int = 0,
                  px_per_m: Optional[float] = None) -> Image.Image:
    """For other builders (structure placeholders, rows of buildings): a texture they invented,
    moved to the source's look. `style` is `measure(context)`, None leaves the image as it is.
    Not for a texture projected from the picture itself: that already is the source."""
    return restyle(img, style, role, seed, px_per_m=px_per_m)
