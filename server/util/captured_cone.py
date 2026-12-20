"""
The photographed cone of the panorama, and the mapping between panorama pixels
and the original photo's pixels inside it.

Only one part of the generated 360° panorama was ever observed: the input
photograph, which PanoramaStage (WorldGen) embeds at the panorama's centre and
outpaints around. Everything else is a generative guess, and a guess that tends
to repeat the hero content around the sphere (a sea stack three times, a ridge
twice). Stages that read the panorama as if it were a capture -- object
detection above all -- need to know where the capture ends.

The embedding is WorldGen's `perspective_rays` (server/pipeline/panorama/
pano_utils.py): photo pixel (u, v) in [0, 1] maps to longitude
(u - 0.5) * hfov and latitude (v - 0.5) * vfov, with
vfov = 2 * atan(tan(hfov / 2) * h / w). Note that is linear in angle, not a true
pinhole projection -- the photo is slightly warped on its way into the
panorama, so a reconstruction that wants real pixels should go back to the
photo through this exact mapping rather than through the intrinsics.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional


# Context object written by PanoramaStage: the pitch the panorama was levelled by.
PANORAMA_PITCH_KEY = "panorama_pitch_deg"


@dataclass(frozen=True)
class CapturedCone:
    hfov_deg: float
    vfov_deg: float
    pano_w: int
    pano_h: int
    photo_w: int
    photo_h: int
    # The camera's pitch when it took the photo, degrees, positive looking DOWN.
    # The panorama was levelled by this much (util.equirect_rotate), so the photo's
    # centre sits this far BELOW the panorama's horizon. 0 when the horizon was not
    # measured (no sea horizon in the frame) or the panorama was not rotated.
    pitch_deg: float = 0.0

    @classmethod
    def from_fov(cls, hfov_deg: float, pano_w: int, pano_h: int, photo_w: int, photo_h: int,
                 pitch_deg: float = 0.0) -> "CapturedCone":
        hfov = math.radians(hfov_deg)
        vfov = 2.0 * math.atan(math.tan(hfov / 2.0) * photo_h / photo_w)
        return cls(hfov_deg, math.degrees(vfov), pano_w, pano_h, photo_w, photo_h, float(pitch_deg))

    @property
    def centre_row(self) -> float:
        """Panorama row of the photo's centre: the horizon row plus the pitch."""
        return self.pano_h / 2.0 + self.pitch_deg / 180.0 * self.pano_h

    # -- panorama-space extent of the capture ------------------------------

    @property
    def u_range(self) -> tuple[float, float]:
        """Panorama columns [left, right) covered by the photo."""
        half = self.hfov_deg / 360.0 * self.pano_w / 2.0
        return self.pano_w / 2.0 - half, self.pano_w / 2.0 + half

    @property
    def v_range(self) -> tuple[float, float]:
        """Panorama rows [top, bottom) covered by the photo."""
        half = self.vfov_deg / 180.0 * self.pano_h / 2.0
        return self.centre_row - half, self.centre_row + half

    def contains_box(self, box, margin_deg: float = 0.0, min_fraction: float = 0.5) -> bool:
        """True when at least `min_fraction` of a panorama-space [x, y, w, h] box
        lies inside the cone widened by `margin_deg` on every side.

        A margin, because a real object straddling the photo's edge is still a
        real object -- the outpainter continues it rather than inventing it --
        and because WorldGen's embedding is not pixel-exact at the border."""
        x, y, w, h = box
        if w <= 0 or h <= 0:
            return False
        mu = margin_deg / 360.0 * self.pano_w
        mv = margin_deg / 180.0 * self.pano_h
        u0, u1 = self.u_range
        v0, v1 = self.v_range
        u0, u1, v0, v1 = u0 - mu, u1 + mu, v0 - mv, v1 + mv
        ix0, ix1 = max(x, u0), min(x + w, u1)
        iy0, iy1 = max(y, v0), min(y + h, v1)
        if ix1 <= ix0 or iy1 <= iy0:
            return False
        return ((ix1 - ix0) * (iy1 - iy0)) / (w * h) >= min_fraction

    # -- panorama pixel <-> photo pixel -------------------------------------

    def pano_to_photo(self, u: float, v: float) -> tuple[float, float]:
        """Panorama pixel -> photo pixel (unclamped; may fall outside the photo)."""
        lon = (u / self.pano_w - 0.5) * 360.0
        lat = (v / self.pano_h - 0.5) * 180.0 - self.pitch_deg
        px = (lon / self.hfov_deg + 0.5) * self.photo_w
        py = (lat / self.vfov_deg + 0.5) * self.photo_h
        return px, py

    def photo_to_pano(self, px: float, py: float) -> tuple[float, float]:
        lon = (px / self.photo_w - 0.5) * self.hfov_deg
        lat = (py / self.photo_h - 0.5) * self.vfov_deg + self.pitch_deg
        u = (lon / 360.0 + 0.5) * self.pano_w
        v = (lat / 180.0 + 0.5) * self.pano_h
        return u, v

    def photo_box(self, box, pad_fraction: float = 0.05) -> Optional[list[int]]:
        """Panorama-space [x, y, w, h] -> integer photo-space [x, y, w, h], padded
        by `pad_fraction` of its own size and clamped to the photo. None when the
        box does not reach the photo at all."""
        x, y, w, h = box
        px0, py0 = self.pano_to_photo(x, y)
        px1, py1 = self.pano_to_photo(x + w, y + h)
        pw, ph = px1 - px0, py1 - py0
        px0 -= pw * pad_fraction
        py0 -= ph * pad_fraction
        px1 += pw * pad_fraction
        py1 += ph * pad_fraction
        px0, py0 = max(0, int(math.floor(px0))), max(0, int(math.floor(py0)))
        px1, py1 = min(self.photo_w, int(math.ceil(px1))), min(self.photo_h, int(math.ceil(py1)))
        if px1 - px0 < 2 or py1 - py0 < 2:
            return None
        return [px0, py0, px1 - px0, py1 - py0]

    def scale_gain(self) -> float:
        """How many photo pixels one panorama pixel inside the cone is worth,
        horizontally. > 1 means the photo is the higher-resolution source."""
        u0, u1 = self.u_range
        return self.photo_w / max(u1 - u0, 1.0)


def captured_cone_from_context(context, pano_w: int, pano_h: int) -> Optional[CapturedCone]:
    """Build the cone from the context's camera intrinsics and input image, or
    None when either is missing (no Depth Generation stage, or no photo)."""
    from pipeline.pipeline_context import ContextKey
    from pipeline.panorama.placement import placement_fov_deg

    intrinsics = context.input_intrinsics(ContextKey.INTRINSICS)
    photo = context.input_image(ContextKey.INPUT)
    if intrinsics is None or photo is None:
        return None
    fov = float(getattr(intrinsics, "fov", 0.0) or 0.0)
    if fov <= 0.0:
        return None
    # The width the photo was actually embedded at, not the camera's own FOV --
    # see placement.py; the two differ by PLACEMENT_FOV_SCALE.
    pitch = float(context.input_object(PANORAMA_PITCH_KEY) or 0.0)
    return CapturedCone.from_fov(placement_fov_deg(fov), pano_w, pano_h, photo.width, photo.height, pitch_deg=pitch)


def inlay_photo(panorama, photo, cone: CapturedCone, keep=None, max_width: int = 8192,
                feather_deg: float = 1.5, edge_feather_deg: float | None = None):
    """The panorama upscaled to carry the photograph at its own resolution inside
    the cone, the photograph's pixels inlaid there.

    The panorama embeds the photo downscaled (Rainier: 1200 photo px across 652
    panorama px), and the terrain, treeline and far backdrop are all textured from
    the panorama, so from the capture camera every one of them showed half the
    photo's detail (blocky snow on the mountain, pixelated canopy on Paris's far
    bank). The output width is the panorama's times cone.scale_gain(), capped at
    max_width; outside the cone it is a plain resize.

    keep: optional bool array (any resolution) of panorama pixels whose content is
    still the photograph's -- pass ~removal_mask for an object-removed panorama,
    or the removed tour boat comes back painted on the water. The inlay fades out
    over feather_deg at keep's edge and over edge_feather_deg (default feather_deg)
    at the cone's own edge.

    panorama, photo: PIL images. Returns a PIL RGB image."""
    import numpy as np
    from PIL import Image as PILImage
    from scipy.ndimage import distance_transform_edt, map_coordinates

    w, h = panorama.size
    scale = min(max(1.0, cone.scale_gain()), max_width / float(w))
    W, H = int(round(w * scale)), int(round(h * scale))
    base = np.asarray(panorama.convert("RGB").resize((W, H), PILImage.LANCZOS), dtype=np.float32)
    big = CapturedCone(cone.hfov_deg, cone.vfov_deg, W, H, cone.photo_w, cone.photo_h, cone.pitch_deg)
    u0, u1 = big.u_range
    v0, v1 = big.v_range
    c0, c1 = max(int(np.floor(u0)), 0), min(int(np.ceil(u1)), W)
    r0, r1 = max(int(np.floor(v0)), 0), min(int(np.ceil(v1)), H)
    if c1 <= c0 or r1 <= r0:
        return PILImage.fromarray(base.astype(np.uint8))
    cols = np.arange(c0, c1, dtype=np.float64) + 0.5
    rows = np.arange(r0, r1, dtype=np.float64) + 0.5
    lon = (cols / W - 0.5) * 360.0
    lat = (rows / H - 0.5) * 180.0
    px = (lon / cone.hfov_deg + 0.5) * cone.photo_w - 0.5
    py = ((lat - cone.pitch_deg) / cone.vfov_deg + 0.5) * cone.photo_h - 0.5
    PX, PY = np.meshgrid(px, py)
    ph = np.asarray(photo.convert("RGB").resize((cone.photo_w, cone.photo_h)), dtype=np.float32)
    sample = np.stack([map_coordinates(ph[..., c], [PY, PX], order=1, mode="nearest") for c in range(3)], -1)

    # Weight: 1 well inside the photo, fading to 0 over feather_deg at its edge.
    fpx = feather_deg / 360.0 * W
    epx = (feather_deg if edge_feather_deg is None else edge_feather_deg) / 360.0 * W
    inside = (PX >= 0) & (PX <= cone.photo_w - 1) & (PY >= 0) & (PY <= cone.photo_h - 1)
    edge = np.minimum.reduce([PX, cone.photo_w - 1 - PX, PY, cone.photo_h - 1 - PY]) * (scale / max(cone.scale_gain(), 1e-6))
    weight = np.clip(edge / max(epx, 1.0), 0.0, 1.0) * inside
    if edge_feather_deg is not None:
        weight = weight * weight * (3.0 - 2.0 * weight)     # smoothstep: no crease where a wide fade starts
    if keep is not None:
        k = np.asarray(PILImage.fromarray(np.asarray(keep, dtype=np.uint8) * 255).resize((W, H), PILImage.NEAREST))[r0:r1, c0:c1] > 127
        weight *= np.clip(distance_transform_edt(k) / max(fpx, 1.0), 0.0, 1.0)
    region = base[r0:r1, c0:c1]
    base[r0:r1, c0:c1] = region + weight[..., None] * (sample - region)
    return PILImage.fromarray(base.clip(0, 255).astype(np.uint8))


def photo_detail_ratio(panorama, photo, cone: CapturedCone, keep=None, max_width: int = 8192):
    """(ratio, scale): the photograph's fine detail as a multiplicative field at
    `scale` x the panorama's resolution, 1 wherever there is none to add.

    ratio = inlay / panorama-upsampled: the photograph where it was photographed,
    relative to what the panorama made of it. A texture built at panorama resolution --
    the treeline strip with its colour matching and restored canopy, the far
    backdrop -- is upsampled and multiplied by it, which sharpens it inside the
    photographed cone while keeping whatever gain or delighting it carries."""
    import numpy as np
    from PIL import Image as PILImage
    w, h = panorama.size
    hi = inlay_photo(panorama, photo, cone, keep=keep, max_width=max_width)
    W, H = hi.size
    # Against the panorama itself upsampled, not the inlay's own low-pass: the
    # panorama's super-resolution artifacts (Paris's dithered far-bank canopy) are
    # in the texture being multiplied, and only the full photo/panorama ratio
    # replaces them. Outside the inlay the two are the same resize: ratio 1.
    base = panorama.convert("RGB").resize((W, H), PILImage.LANCZOS)
    a = np.asarray(hi, dtype=np.float32)
    b = np.asarray(base, dtype=np.float32)
    ratio = np.clip((a + 4.0) / (b + 4.0), 0.33, 3.0)
    return ratio, W / float(w)


def apply_detail(texture_rgb, ratio, row0: int, scale: float):
    """Upsample a panorama-resolution strip (rows row0.. of the panorama, full
    width) by `scale` and multiply in the matching rows of `ratio`."""
    import numpy as np
    from PIL import Image as PILImage
    th, tw = texture_rgb.shape[:2]
    W = ratio.shape[1]
    Ht = int(round(th * scale))
    up = np.asarray(PILImage.fromarray(texture_rgb).resize((W, Ht), PILImage.BICUBIC), dtype=np.float32)
    r0 = int(round(row0 * scale))
    rr = ratio[r0:r0 + Ht]
    if rr.shape[0] < Ht:
        rr = np.concatenate([rr, np.ones((Ht - rr.shape[0], W, 3), np.float32)], 0)
    return (up * rr).clip(0, 255).astype(np.uint8)


def sharpen_strip(context, panorama, rgb_strip, alpha_strip, row0: int, max_width: int = 8192, plain=None):
    """An environment strip texture (rows row0.. of `panorama`, full width, at its
    resolution) rebuilt at the photograph's resolution with photo_detail_ratio.
    Returns an RGBA PIL image, or None when there is no photo or cone, or nothing
    to gain. Pixels the foreground removal repainted get no detail, nor do the
    strip's pixels under `plain` (a mask the strip's size: what the caller painted
    there is not what was photographed there)."""
    import numpy as np
    from PIL import Image as PILImage
    from pipeline.pipeline_context import ContextKey
    photo = context.input_image(ContextKey.INPUT)
    w, h = panorama.width, panorama.height
    cone = captured_cone_from_context(context, w, h)
    if photo is None or cone is None or cone.scale_gain() <= 1.05 or max_width <= w:
        return None
    keep = None
    removal = context.input_image(ContextKey.PANORAMA_FOREGROUND_MASK)
    if removal is not None:
        keep = np.asarray(removal.image.convert("L").resize((w, h), PILImage.NEAREST)) <= 127
    ratio, scale = photo_detail_ratio(panorama.image.convert("RGB"), photo.image, cone, keep=keep, max_width=max_width)
    rgb = apply_detail(np.ascontiguousarray(rgb_strip), ratio, row0, scale)
    if plain is not None and np.asarray(plain).any():
        size = (rgb.shape[1], rgb.shape[0])
        up = np.asarray(PILImage.fromarray(np.ascontiguousarray(rgb_strip)).resize(size, PILImage.BICUBIC), dtype=np.float32)
        m = np.asarray(PILImage.fromarray(np.asarray(plain, dtype=np.uint8) * 255).resize(size, PILImage.BILINEAR),
                       dtype=np.float32)[..., None] / 255.0
        rgb = (rgb * (1.0 - m) + up * m).clip(0, 255).astype(np.uint8)
    a = PILImage.fromarray((np.clip(alpha_strip, 0, 1) * 255).astype(np.uint8)).resize(
        (rgb.shape[1], rgb.shape[0]), PILImage.BILINEAR)
    return PILImage.fromarray(np.dstack([rgb, np.asarray(a)]), "RGBA")


def cone_patch_rect(cone: CapturedCone, margin_deg: float = 3.0) -> tuple[int, int, int, int]:
    """Integer pixel rect (c0, r0, c1, r1) of the photographed cone widened by margin_deg,
    clamped to the panorama. A patch cut there from a texture that carries the photograph
    at its own resolution (inlay_photo) gives a renderer the photo's detail without the
    whole sphere at that resolution: the cone is a twentieth of the sphere."""
    import math as _m
    u0, u1 = cone.u_range
    v0, v1 = cone.v_range
    mu = margin_deg / 360.0 * cone.pano_w
    mv = margin_deg / 180.0 * cone.pano_h
    c0, c1 = max(int(_m.floor(u0 - mu)), 0), min(int(_m.ceil(u1 + mu)), cone.pano_w)
    r0, r1 = max(int(_m.floor(v0 - mv)), 0), min(int(_m.ceil(v1 + mv)), cone.pano_h)
    return c0, r0, c1, r1


def sky_cone_patch(context, sky, sky_mask=None, margin_deg: float = 3.0, max_width: int = 8192, whole: bool = False):
    """(patch, (u0, v0, u1, v1)): the sky panorama inside the photographed cone at the
    photograph's resolution (the photo inlaid where both call it sky), and that patch's
    place in the sky image's uv (v from the top row). None when there is no photo or
    nothing to gain. sky: PIL equirect; sky_mask: bool array (any size), True = sky.
    whole: return the whole inlaid sky instead (an offline renderer has no texture budget),
    with the patch's rect as before."""
    import numpy as np
    from PIL import Image as PILImage
    from pipeline.pipeline_context import ContextKey
    photo = context.input_image(ContextKey.INPUT)
    w, h = sky.size
    cone = captured_cone_from_context(context, w, h)
    if photo is None or cone is None or cone.scale_gain() <= 1.05:
        return None
    keep = None
    if sky_mask is not None:
        keep = np.asarray(PILImage.fromarray(np.asarray(sky_mask, dtype=np.uint8) * 255).resize((w, h), PILImage.NEAREST)) > 127
    # A narrow feather at the skyline: the clouds just over a ridge are what a viewer looks at.
    # A wide one at the cone's own edges: past them is the regenerated sky, whose clouds do
    # not continue the photograph's, and at 0.5 deg the change drew as a vertical line and an
    # arc across the viewer's sky (Shark Fin, Rainier r5). It stays inside the patch (whose
    # rect is the cone and margin_deg round it).
    hi = inlay_photo(sky, photo.image, cone, keep=keep, max_width=max_width, feather_deg=0.5,
                     edge_feather_deg=6.0)
    s = hi.width / float(w)
    c0, r0, c1, r1 = cone_patch_rect(cone, margin_deg)
    box = (int(round(c0 * s)), int(round(r0 * s)), int(round(c1 * s)), int(round(r1 * s)))
    rect = (box[0] / hi.width, box[1] / hi.height, box[2] / hi.width, box[3] / hi.height)
    return (hi if whole else hi.crop(box)), rect


def harmonise_to_photo(panorama, cone: CapturedCone, layer=None, band_deg: float = 3.0, reach_deg: float = 40.0,
                       max_gain: float = 1.6, work_width: int = 512):
    """The outpainted panorama brought to the photograph's colours at the photographed cone's edge, and left as
    generated further out: a panorama in which the photograph sits as a rectangle of deeper blue sky and greener
    water in a paler, warmer outpainting (Paris, Rainier) shows that rectangle wherever a renderer draws the sky,
    the water or a backdrop from it.

    Along the cone's edge the photograph's pixels just inside (band_deg) are compared with the outpainting's just
    outside, each averaged along the edge, net of the slope each side shows on its own over the next band (so a
    real gradient across the edge is left alone); that ratio (linear light, a channel each) is carried out from the edge
    and fades to nothing over reach_deg. layer: an optional bool array (any size; True = sky) -- the sky and the
    rest are measured and carried apart, so that a sky's colour is never put on a hill. Inside the cone nothing
    changes. Gains are held to [1/max_gain, max_gain]. panorama: PIL image; returns (PIL RGB image, info dict)."""
    import numpy as np
    from PIL import Image as PILImage
    from scipy.ndimage import distance_transform_edt, gaussian_filter

    img = panorama.convert("RGB")
    W0, H0 = img.size
    w = min(work_width, W0)
    h = max(2, int(round(H0 * w / W0)))
    lo = (np.asarray(img.resize((w, h), PILImage.BILINEAR), np.float64) / 255.0) ** 2.2
    deg = w / 360.0                                         # work pixels a degree
    small = CapturedCone(cone.hfov_deg, cone.vfov_deg, w, h, cone.photo_w, cone.photo_h, cone.pitch_deg)
    u0, u1 = small.u_range
    v0, v1 = small.v_range
    cols, rows = np.arange(w) + 0.5, np.arange(h) + 0.5
    du = np.maximum(np.maximum(u0 - cols, cols - u1), 0.0)[None, :] / deg
    dv = np.maximum(np.maximum(v0 - rows, rows - v1), 0.0)[:, None] / deg
    out_d = np.hypot(du, dv)                                # degrees outside the cone (0 inside)
    in_d = np.minimum(np.minimum(cols - u0, u1 - cols)[None, :], np.minimum(rows - v0, v1 - rows)[:, None]) / deg
    inside = out_d <= 0.0
    if layer is not None:
        lay = np.asarray(PILImage.fromarray(np.asarray(layer, np.uint8) * 255).resize((w, h), PILImage.NEAREST)) > 127
        layers = [lay, ~lay]
    else:
        layers = [np.ones((h, w), bool)]
    sig_edge = max(1.0, 2.0 * band_deg * deg)
    gain = np.zeros((h, w, 3))
    info = {"layers": []}
    for L in layers:
        inner = (inside & (in_d < band_deg) & L).astype(np.float64)
        outer = (~inside & (out_d < band_deg) & L).astype(np.float64)
        inner2 = (inside & (in_d >= band_deg) & (in_d < 2 * band_deg) & L).astype(np.float64)
        outer2 = (~inside & (out_d >= band_deg) & (out_d < 2 * band_deg) & L).astype(np.float64)
        if min(inner.sum(), outer.sum(), inner2.sum(), outer2.sum()) < 20:
            info["layers"].append(None)
            continue

        def band(m):
            return np.log(np.maximum(gaussian_filter(lo * m[..., None], (sig_edge, sig_edge, 0)) / np.maximum(gaussian_filter(m, sig_edge), 1e-6)[..., None], 1e-4))
        i1, i2, o1, o2 = band(inner), band(inner2), band(outer), band(outer2)
        ok = outer * (gaussian_filter(inner, sig_edge) > 1e-3) * (gaussian_filter(inner2, sig_edge) > 1e-3) * (gaussian_filter(outer2, sig_edge) > 1e-3)
        # The step across the edge, net of the slope on either side: a sky that brightens toward a sun inside the
        # photograph does so across the edge too, and that is no seam. (Bands one and two on each side; the change
        # expected from the inner band to the outer is the mean of the two sides' own changes band to band.)
        logr = (i1 - o1) + 0.5 * ((i1 - i2) + (o2 - o1))
        # A step no bigger than the change either side shows band to band (cloud, texture) is not trusted: shrunk
        # by that much, so only a step that stands out of its surroundings is carried.
        noise = 0.5 * (np.abs(i1 - i2) + np.abs(o2 - o1))
        logr = np.sign(logr) * np.maximum(np.abs(logr) - noise, 0.0)
        logr = np.clip(logr, -np.log(max_gain), np.log(max_gain))
        # Each outside pixel takes the ratio of the nearest edge point of its own layer, smoothed a little so the
        # nearest-point regions do not show as rays; then it fades with the distance from the cone.
        _, (iy, ix) = distance_transform_edt(ok <= 0, return_indices=True)
        spread = gaussian_filter(logr[iy, ix] * L[..., None], (sig_edge, sig_edge, 0)) / np.maximum(gaussian_filter(L.astype(np.float64), sig_edge), 1e-6)[..., None]
        t = np.clip(1.0 - out_d / reach_deg, 0.0, 1.0)
        fade = t * t * (3.0 - 2.0 * t)                      # smoothstep: no crease where it ends
        here = (~inside & L)[..., None]
        gain = np.where(here, spread * fade[..., None], gain)
        edge = logr[ok > 0]
        info["layers"].append({"edge_gain": [round(float(v), 3) for v in np.exp(np.median(edge, axis=0))], "n_edge": int(ok.sum())})
    up = np.stack([np.asarray(PILImage.fromarray(gain[..., c].astype(np.float32), mode="F").resize((W0, H0), PILImage.BILINEAR)) for c in range(3)], -1)
    fu0, fu1 = cone.u_range
    fv0, fv1 = cone.v_range
    fc, fr = np.arange(W0) + 0.5, np.arange(H0) + 0.5
    up = up * ~(((fc >= fu0) & (fc <= fu1))[None, :] & ((fr >= fv0) & (fr <= fv1))[:, None])[..., None]   # the photograph stays
    full = np.asarray(img, np.float32) / 255.0
    outv = np.clip(full ** 2.2 * np.exp(up), 0.0, 1.0) ** (1 / 2.2)
    return PILImage.fromarray(np.clip(outv * 255.0 + 0.5, 0, 255).astype(np.uint8)), info


def repair_sky_lines(img, sky_mask=None, min_run: float = 1.0 / 32.0, ratio: float = 3.0, floor: float = 0.8):
    """(image, rows repaired): thin horizontal lines across the sky taken out. The sky is painted in tiles and
    bands, and where two of them meet a row or two can come out darker or lighter than both neighbours over a
    long stretch -- seen from the ground a line, and looking up an arc across the whole sky (Shark Fin at 28
    degrees, Paris's high view). A row is a line where, over at least min_run of the width, it stands off the
    mean of the rows two above and two below by `ratio` times the usual such step nearby (and `floor` grey
    levels); there it is redrawn from the rows either side of it, column by column. Only inside sky_mask
    (True = sky, any resolution), when given. img: PIL; returns a PIL image of the same mode."""
    import numpy as np
    from PIL import Image as PILImage
    from scipy.ndimage import uniform_filter1d, median_filter, binary_dilation
    mode = img.mode
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    H, W = a.shape[:2]
    L = a.mean(axis=2)
    d2 = np.zeros_like(L)
    d2[2:-2] = np.abs(L[2:-2] - 0.5 * (L[:-4] + L[4:]))
    m = None
    if sky_mask is not None:
        m = np.asarray(PILImage.fromarray(np.asarray(sky_mask, dtype=np.uint8) * 255).resize((W, H), PILImage.NEAREST)) > 127
        d2 = d2 * m
    run = max(8, int(W * min_run))
    score = uniform_filter1d(d2, run, axis=1, mode="wrap")
    usual = median_filter(score, size=(21, 1), mode="nearest")
    line = (score > ratio * usual) & (score > floor)
    line = binary_dilation(line, structure=np.ones((3, 1), bool))
    if m is not None:
        line &= m
    rows = np.flatnonzero(line.any(axis=1))
    if rows.size == 0:
        return img, 0
    out = a.copy()
    for c in np.flatnonzero(line.any(axis=0)):
        bad = line[:, c]
        good = np.flatnonzero(~bad)
        if good.size < 2:
            continue
        idx = np.flatnonzero(bad)
        for ch in range(3):
            out[idx, c, ch] = np.interp(idx, good, a[good, c, ch])
    res = PILImage.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    return (res.convert(mode) if mode != "RGB" else res), int(rows.size)

