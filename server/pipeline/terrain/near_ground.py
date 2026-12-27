"""
Near-ground plate: the terrain material around the camera, baked top-down and
handed to a generative model as the starting image.

The ground the player stands on is where the material is weakest. Within a few
metres the photograph projects onto the ground as a radial smear (one panorama
row covers centimetres at 2 m and metres at 20 m), so beyond ~2 m the pipeline
has nothing real to paint there and falls back to small tiles repeated fifty
times across the terrain, colour-corrected by a blurred macro map. The tiles
carry no structure larger than four metres and the macro carries no structure
smaller than half a metre, so the near field reads as noise at every scale the
eye can resolve from standing height.

This module takes what the material already knows about the near field -- the
blend of panorama projection, region tiles and macro colour that the shader
would draw -- bakes it top-down over a square plate centred on the camera, and
lets a diffusion model repaint that bake as one photograph of the ground seen
from above. The layout survives (where the trail is, where the soil shows, where
the meadow is green) and the detail becomes coherent ground instead of a
repeat. The result is a single world-space layer whose tile factor is an odd
integer: the terrain grid is centred on the camera, so with an odd number of
repeats the centre tile lands exactly on the camera and the shader needs no
offset to place it. Its blend weight is a soft disc, so it fades back into the
tiled layers at its edge.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import PIL.Image
from scipy.ndimage import map_coordinates

from scene.splat_material import SplatLayer, SplatMaterial


def plate_tile_factor(grid_size_m: float, plate_m: float) -> int:
    """The odd repeat count whose cell is closest to plate_m across a grid of
    grid_size_m, at least 1. Odd so the centre cell is centred on the camera."""
    n = max(1.0, grid_size_m / max(plate_m, 1e-3))
    odd = int(round((n - 1.0) / 2.0)) * 2 + 1
    return max(1, odd)


def _sample(img: PIL.Image.Image, u: np.ndarray, v: np.ndarray, wrap: bool) -> np.ndarray:
    arr = np.asarray(img.convert("RGBA"), dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    if wrap:
        cols = np.mod(u, 1.0) * w - 0.5
        rows = np.mod(v, 1.0) * h - 0.5
        mode = "wrap"
    else:
        cols = u * (w - 1)
        rows = v * (h - 1)
        mode = "nearest"
    return np.stack([
        map_coordinates(arr[..., c], [rows.ravel(), cols.ravel()], order=1, mode=mode).reshape(u.shape)
        for c in range(4)
    ], axis=-1)


def bake_material_window(
    material: SplatMaterial,
    height_map: np.ndarray,
    half: float,
    size: int,
    plate_half: float,
    height_blend_sharpness: float = 4.0,
    pano_uv_at: Optional[Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]] = None,
    include_equirect: bool = True,
) -> np.ndarray:
    """TerrainSplat.shader evaluated on a top-down grid over the square
    [-plate_half, plate_half]^2 around the camera (the world origin): blend maps
    at the grid UV, tiled layers at uv * tile_factor, the equirect layer at the
    texel's direction from the camera (or `pano_uv_at(X, Z)` when the caller has
    the mesh's own baked UV), height-biased weights, macro colour on the tiled
    layers that take it. Row 0 is Z = -plate_half, the canvas convention the
    blend maps and the macro map use. Returns (size, size, 3) float32 in [0, 1].

    include_equirect=False leaves the projected panorama out and renormalises
    the tiled layers among themselves: within the plate the projection is the
    radial smear this module exists to replace, and a diffusion model given it
    as the starting image keeps it (the streaks are low-frequency along the
    ray). The tiles and the macro map carry the layout without it."""
    t = (np.arange(size, dtype=np.float64) + 0.5) / size
    PX, PZ = np.meshgrid(t, t)
    X = (PX - 0.5) * 2.0 * plate_half
    Z = (PZ - 0.5) * 2.0 * plate_half
    U = (X + half) / (2.0 * half)
    V = (Z + half) / (2.0 * half)
    hm_h, hm_w = height_map.shape
    Y = map_coordinates(
        height_map, [(V * (hm_h - 1)).ravel(), (U * (hm_w - 1)).ravel()], order=1, mode="nearest",
    ).reshape(size, size)

    layers = list(material.layers)
    weights = []
    for i in range(len(layers)):
        bm = material.blend_maps[i // 4] if i // 4 < len(material.blend_maps) else None
        if bm is None:
            weights.append(np.zeros((size, size), dtype=np.float32))
            continue
        weights.append(_sample(bm, U, V, wrap=False)[..., i % 4])

    texs = []
    biased = []
    for i, layer in enumerate(layers):
        if layer.equirect and not include_equirect:
            texs.append(np.zeros((size, size, 4), dtype=np.float32))
            biased.append(np.zeros((size, size), dtype=np.float32))
            continue
        if layer.equirect:
            if pano_uv_at is not None:
                u, v = pano_uv_at(X, Z)
            else:
                lon = np.arctan2(X, Z)
                lat = np.arctan2(Y, np.sqrt(X ** 2 + Z ** 2).clip(1e-6))
                u = (lon + np.pi) / (2.0 * np.pi)
                v = 0.5 - lat / np.pi
            tex = _sample(layer.tile, u, v, wrap=True)
            tex[..., 3] = 1.0
        else:
            tf = float(layer.tile_factor)
            tex = _sample(layer.tile, U * tf, V * tf, wrap=True)
        texs.append(tex)
        biased.append(weights[i] * np.power(tex[..., 3] + 1e-4, height_blend_sharpness))
    total = sum(biased) + 1e-4

    macro_mod = np.ones((size, size, 3), dtype=np.float32)
    macro = getattr(material, "macro", None)
    strength = float(getattr(material, "macro_strength", 0.0) or 0.0)
    if macro is not None and strength > 0.0:
        mean = np.asarray(getattr(material, "macro_mean", None) or (0.5, 0.5, 0.5), dtype=np.float32)
        m = _sample(macro, U, V, wrap=False)[..., :3]
        macro_mod = 1.0 + strength * (m / np.maximum(mean, 0.02) - 1.0)

    albedo = np.zeros((size, size, 3), dtype=np.float32)
    for i, layer in enumerate(layers):
        w = (biased[i] / total)[..., None]
        colour = texs[i][..., :3]
        if not layer.equirect and getattr(layer, "macro", True):
            colour = colour * macro_mod
        albedo += colour * w
    return albedo.clip(0.0, 1.0).astype(np.float32)


def near_weight_map(size: int, half: float, plate_half: float, full_fraction: float, edge_fraction: float) -> np.ndarray:
    """A soft disc over the blend-map grid (row 0 at Z = -half): 1 within
    full_fraction * plate_half of the camera, smoothstep to 0 at
    edge_fraction * plate_half. The plate is square; the disc stays inside it."""
    t = (np.arange(size, dtype=np.float64) + 0.5) / size
    X, Z = np.meshgrid((t - 0.5) * 2.0 * half, (t - 0.5) * 2.0 * half)
    r = np.sqrt(X ** 2 + Z ** 2)
    r0 = plate_half * full_fraction
    r1 = max(plate_half * edge_fraction, r0 + 1e-3)
    s = ((r - r0) / (r1 - r0)).clip(0.0, 1.0)
    return (1.0 - s * s * (3.0 - 2.0 * s)).astype(np.float32)


def blend_crops(size: int, crop: int, stride: int, generate: Callable[[int, int, PIL.Image.Image], PIL.Image.Image],
                source: PIL.Image.Image, wrap: bool = False) -> PIL.Image.Image:
    """Regenerate `source` (size x size) as overlapping crop x crop windows at
    `stride`, each passed through `generate(x0, y0, crop_image)`, blended back with
    a raised-cosine window so no window edge shows.

    wrap=True treats the image as a torus: windows start every `stride` px all
    the way round and the last ones wrap past the edge, so a seamless input
    stays seamless (with stride = crop / 2 the raised-cosine windows sum to a
    constant everywhere)."""
    acc = np.zeros((size, size, 3), dtype=np.float32)
    wsum = np.zeros((size, size, 1), dtype=np.float32)
    ramp = 0.5 - 0.5 * np.cos(2.0 * np.pi * (np.arange(crop) + 0.5) / crop)
    window = (np.outer(ramp, ramp) + 1e-3)[..., None].astype(np.float32)
    src = np.asarray(source.convert("RGB"))
    if wrap:
        starts = list(range(0, size, stride))
    else:
        starts = sorted(set(list(range(0, size - crop + 1, stride)) + [size - crop]))
    for y0 in starts:
        for x0 in starts:
            if wrap:
                rolled = np.roll(src, (-y0, -x0), axis=(0, 1))[:crop, :crop]
                piece = PIL.Image.fromarray(rolled, "RGB")
            else:
                piece = source.crop((x0, y0, x0 + crop, y0 + crop))
            out = np.asarray(generate(x0, y0, piece).convert("RGB").resize((crop, crop), PIL.Image.LANCZOS),
                             dtype=np.float32)
            if wrap:
                a = np.zeros((size, size, 3), dtype=np.float32)
                w = np.zeros((size, size, 1), dtype=np.float32)
                a[:crop, :crop] = out * window
                w[:crop, :crop] = window
                acc += np.roll(a, (y0, x0), axis=(0, 1))
                wsum += np.roll(w, (y0, x0), axis=(0, 1))
            else:
                acc[y0:y0 + crop, x0:x0 + crop] += out * window
                wsum[y0:y0 + crop, x0:x0 + crop] += window
    merged = acc / np.maximum(wsum, 1e-6)
    return PIL.Image.fromarray(merged.clip(0, 255).astype(np.uint8), "RGB")


def _min_cut_path(cost: np.ndarray) -> np.ndarray:
    """Minimum-cost 8-connected path from the first row of `cost` (rows x cols)
    to the last: the classic image-quilting seam. Returns one column per row."""
    h, w = cost.shape
    acc = cost.astype(np.float64).copy()
    back = np.zeros((h, w), dtype=np.int8)
    for r in range(1, h):
        prev = acc[r - 1]
        left = np.concatenate(([np.inf], prev[:-1]))
        right = np.concatenate((prev[1:], [np.inf]))
        stack = np.stack([left, prev, right])
        k = np.argmin(stack, axis=0)
        acc[r] += stack[k, np.arange(w)]
        back[r] = k - 1
    path = np.zeros(h, dtype=np.int64)
    path[-1] = int(np.argmin(acc[-1]))
    for r in range(h - 1, 0, -1):
        path[r - 1] = path[r] + back[r, path[r]]
    return path


def make_seamless(image: PIL.Image.Image, repaint: Callable[[PIL.Image.Image, PIL.Image.Image], PIL.Image.Image] | None,
                  band_fraction: float = 0.2, lowpass_fraction: float = 0.05) -> PIL.Image.Image:
    """Make `image` wrap without touching its middle (the ground under the camera).

    Rolled by half, the image's edges meet in a cross through the middle with a
    hard join; the unrolled image is continuous there (it is the image's own
    middle). Inside a band of `band_fraction` around the cross the result takes
    the unrolled image, outside it the rolled one, and the switch between them
    runs along minimum-difference cuts (image quilting): one path on each side
    of each arm, found where the two images' fine detail agrees best, so no
    pebble is cut visibly. Only the low frequencies are cross-faded across the
    band, to carry the brightness over. Earlier versions cross-faded the whole
    band and then repainted it (`repaint`): the cross-fade ghosted the pebbles
    and the repaint turned the ghosting into a smooth, stone-free strip -- a
    grid of paths at every repeat of the plate. `repaint` is accepted for
    compatibility and no longer used."""
    from scipy.ndimage import gaussian_filter
    w, h = image.size
    src = np.asarray(image.convert("RGB"), dtype=np.float32)
    rolled = np.roll(src, (h // 2, w // 2), axis=(0, 1))
    sigma = max(lowpass_fraction * w, 1.0)
    lo = lambda a: np.stack([gaussian_filter(a[..., c], sigma, mode="wrap") for c in range(3)], axis=-1)
    lo_src, lo_rolled = lo(src), lo(rolled)
    hi_src, hi_rolled = src - lo_src, rolled - lo_rolled

    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.minimum(np.abs(xx + 0.5 - w / 2.0) / w, np.abs(yy + 0.5 - h / 2.0) / h)
    half_band = band_fraction / 2.0
    t = (1.0 - dist / max(half_band, 1e-6)).clip(0.0, 1.0)
    alpha = (t * t * (3.0 - 2.0 * t))[..., None].astype(np.float32)
    lo_out = lo_rolled * (1.0 - alpha) + lo_src * alpha

    # Where the fine detail switches from the rolled image to the unrolled one:
    # inside the cuts (towards the cross) it is the unrolled image's.
    diff = ((hi_src - hi_rolled) ** 2).sum(axis=-1)
    bw = max(int(half_band * w), 8)
    cx, cy = w // 2, h // 2
    inside = np.zeros((h, w), dtype=bool)
    # Vertical arm: two top-to-bottom paths, left and right of the centre column.
    pl = _min_cut_path(diff[:, cx - bw:cx]) + (cx - bw)
    pr = _min_cut_path(diff[:, cx:cx + bw]) + cx
    inside |= (xx >= pl[:, None]) & (xx <= pr[:, None])
    # Horizontal arm: two left-to-right paths, above and below the centre row.
    pt = _min_cut_path(diff[cy - bw:cy, :].T) + (cy - bw)
    pb = _min_cut_path(diff[cy:cy + bw, :].T) + cy
    inside |= (yy >= pt[None, :]) & (yy <= pb[None, :])
    hi_out = np.where(inside[..., None], hi_src, hi_rolled)

    merged = np.roll(lo_out + hi_out, (-(h // 2), -(w // 2)), axis=(0, 1))
    return PIL.Image.fromarray(merged.clip(0, 255).astype(np.uint8), "RGB")


def wrap_padded(image: PIL.Image.Image, pad: int, fn: Callable[[PIL.Image.Image], PIL.Image.Image]) -> PIL.Image.Image:
    """Run an image filter that looks at neighbours (supersampling, delighting)
    on `image` padded with its own wrapped-around content, then crop the padding
    off, so a seamless image stays seamless. Handles filters that rescale."""
    arr = np.asarray(image.convert("RGB"))
    padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="wrap")
    res = fn(PIL.Image.fromarray(padded, "RGB")).convert("RGB")
    scale = res.width / padded.shape[1]
    p = int(round(pad * scale))
    out_w, out_h = int(round(image.width * scale)), int(round(image.height * scale))
    return res.crop((p, p, p + out_w, p + out_h))


def seam_error(image: PIL.Image.Image) -> tuple[float, float]:
    """(wrap-edge difference, interior neighbour difference): mean absolute
    difference between the last and first column/row, and between adjacent
    columns/rows inside. Seamless when the first is close to the second."""
    a = np.asarray(image.convert("RGB"), dtype=np.float32)
    edge = (np.abs(a[:, -1] - a[:, 0]).mean() + np.abs(a[-1] - a[0]).mean()) / 2.0
    inner = (np.abs(np.diff(a, axis=1)).mean() + np.abs(np.diff(a, axis=0)).mean()) / 2.0
    return float(edge), float(inner)


def with_layer(material: SplatMaterial, layer: SplatLayer, weight: np.ndarray) -> SplatMaterial:
    """`material` with `layer` appended at blend weight `weight` (blend-map grid,
    [0, 1]); every existing layer's weight is scaled by (1 - weight) so the
    weights still sum to one."""
    weight = weight.astype(np.float32).clip(0.0, 1.0)
    size = weight.shape[0]
    weights: dict[str, np.ndarray] = {}
    for i, existing in enumerate(material.layers):
        bm = material.blend_maps[i // 4]
        arr = np.asarray(bm.convert("RGBA"), dtype=np.float32)[..., i % 4] / 255.0
        if arr.shape != weight.shape:
            arr = np.asarray(PIL.Image.fromarray((arr * 255).astype(np.uint8)).resize((size, size), PIL.Image.BILINEAR),
                             dtype=np.float32) / 255.0
        weights[existing.name] = arr * (1.0 - weight)
    weights[layer.name] = weight
    layers = list(material.layers) + [layer]
    out = SplatMaterial.from_weight_maps(layers=layers, weight_maps=weights)
    out.macro = material.macro
    out.macro_strength = material.macro_strength
    out.macro_mean = material.macro_mean
    return out


def ring_score(image: PIL.Image.Image) -> float:
    """How much the image is arranged around its centre: the mean correlation of
    its band-passed luminance (within the inscribed disc) with itself rotated by 45,
    90, 135 and 180 degrees. An isotropic ground scores near 0 (-0.03 to 0.04 on the
    three scenes' good candidates); rings, a crater or spokes around the camera score
    well above it (Shark Fin's crater 0.54, Rainier's concentric gravel 0.13).
    FLUX sometimes paints the plate that way, which tiles as a repeating bullseye.

    Until 2026-11 this scored the local orientation against the circles' tangents,
    which read Shark Fin's crater as 0.004 and an even gravel as -0.23, and kept
    the crater."""
    from scipy.ndimage import gaussian_filter, rotate
    g = np.asarray(image.convert("L").resize((256, 256), PIL.Image.LANCZOS), dtype=np.float32)
    g = gaussian_filter(g, 2.0) - gaussian_filter(g, 24.0)
    yy, xx = np.mgrid[0:256, 0:256] - 127.5
    disc = np.hypot(yy, xx) < 115
    a = g[disc] - g[disc].mean()
    scores = []
    for angle in (45, 90, 135, 180):
        r = rotate(g, angle, reshape=False, order=1)[disc]
        r = r - r.mean()
        scores.append(float((a * r).sum() / np.sqrt((a * a).sum() * (r * r).sum() + 1e-9)))
    return float(np.mean(scores))


def layout_difference(image: PIL.Image.Image, layout: PIL.Image.Image) -> float:
    """RMS difference (0-255) of the two images' large-scale structure, each about
    its own mean: how far a candidate strays from the layout it was started from
    (Shark Fin's third candidate painted a coastline with the sea in it, 9.5,
    against 6.6 for the plain ground it should be)."""
    from scipy.ndimage import gaussian_filter
    def low(img):
        a = np.asarray(img.convert("RGB").resize((64, 64), PIL.Image.LANCZOS), dtype=np.float32)
        a = gaussian_filter(a, (4.0, 4.0, 0.0))
        return a - a.mean(axis=(0, 1))
    return float(np.sqrt(((low(image) - low(layout)) ** 2).mean()))


def _value_noise(x: np.ndarray, z: np.ndarray, wavelength: float, seed: int) -> np.ndarray:
    """Smooth value noise in [-1, 1] over world X/Z (metres), one octave."""
    gx, gz = x / wavelength, z / wavelength
    ix, iz = np.floor(gx).astype(np.int64), np.floor(gz).astype(np.int64)
    fx, fz = gx - ix, gz - iz
    fx, fz = fx * fx * (3.0 - 2.0 * fx), fz * fz * (3.0 - 2.0 * fz)

    def h(a, b):
        k = (a * 73856093) ^ (b * 19349663) ^ (seed * 83492791)
        k = (k ^ (k >> 13)) * 1274126177
        return ((k ^ (k >> 16)) & 0xFFFF).astype(np.float64) / 32767.5 - 1.0

    n0 = h(ix, iz) * (1 - fx) + h(ix + 1, iz) * fx
    n1 = h(ix, iz + 1) * (1 - fx) + h(ix + 1, iz + 1) * fx
    return n0 * (1 - fz) + n1 * fz


def plate_blend_weights(x: np.ndarray, z: np.ndarray, disc: np.ndarray, pano: np.ndarray, plate_half: float,
                        inner=0.62, outer=1.3, wobble: float = 0.22, seed: int = 7
                        ) -> tuple[np.ndarray, np.ndarray]:
    """The plate's and the panorama layer's blend weights at terrain points (x, z
    metres from the camera), given the material's own: `disc`, the plate's soft disc
    (near_weight_map), and `pano`, the panorama layer's weight, which with_layer
    scaled by (1 - disc). The disc's edge is a circle the eye picks out at once
    from standing height (the pebbles stop, the photograph starts, along an arc
    around the player); here the plate fades over a wider band, from `inner` to
    `outer` x plate_half (the plate is seamless and tiles, so it may run past its
    square), along a radius wobbled by +-`wobble` of two octaves of world-space
    noise, and the panorama takes over where it fades. Returns (plate, pano)
    weights in [0, 1]; the tiled base keeps (1 - plate) x (1 - pano_original).
    `inner` and `outer` may be per-point arrays (the plate reaches further where
    the panorama around it is outpainting rather than photograph)."""
    r = np.hypot(x, z)
    n = 0.65 * _value_noise(x, z, 4.0, seed) + 0.35 * _value_noise(x, z, 1.3, seed + 1)
    inner, outer = np.asarray(inner, dtype=np.float64), np.asarray(outer, dtype=np.float64)
    t = ((r * (1.0 + wobble * n) - inner * plate_half) / np.maximum((outer - inner) * plate_half, 1e-3)).clip(0.0, 1.0)
    plate = 1.0 - t * t * (3.0 - 2.0 * t)
    plate = np.where(disc >= 0.98, 1.0, np.maximum(plate, disc))
    pano_orig = np.where(disc < 0.98, pano / np.maximum(1.0 - disc, 1e-3), 0.0).clip(0.0, 1.0)
    return plate.astype(np.float32), (pano_orig * (1.0 - plate)).astype(np.float32)


def harmonise_plate(tile: PIL.Image.Image, plate_rgb: np.ndarray, ground_rgb: np.ndarray,
                    std_range: tuple[float, float] = (0.7, 1.3), log=None,
                    detail_gain=1.0, detail_sigma_px=0.0) -> PIL.Image.Image:
    """The plate re-coloured so the ground under the player continues the
    photographed ground around it: CIELAB mean and spread of the plate (sampled
    where it shows fully, `plate_rgb`, N x 3 in [0, 1]) moved to those of the
    panorama layer just past it (`ground_rgb`). The plate is repainted from a
    blurred bake and delit, so its colour drifts from the photograph's (Shark Fin's
    plate came out grey gravel on red-brown sand). One affine map per channel,
    so the plate's own layout and detail stay. `detail_gain` < 1 also softens the
    plate's detail (per band, below each of `detail_sigma_px`) to the photographed
    ground's contrast: the repaint's cobbles and their long shadows on Shark Fin's
    smooth sand."""
    from skimage.color import lab2rgb, rgb2lab
    if len(plate_rgb) < 50 or len(ground_rgb) < 50:
        return tile
    ps = rgb2lab(plate_rgb.reshape(-1, 1, 3).clip(0, 1)).reshape(-1, 3)
    gs = rgb2lab(ground_rgb.reshape(-1, 1, 3).clip(0, 1)).reshape(-1, 3)
    mp, mg = ps.mean(0), gs.mean(0)
    k = (gs.std(0) / np.maximum(ps.std(0), 1e-3)).clip(*std_range)
    img = tile.convert("RGBA")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    lab = rgb2lab(arr[..., :3])
    # Band by band, finest first: detail_gain[i] scales the plate's detail between
    # detail_sigma_px[i - 1] and detail_sigma_px[i] (a scalar pair is one band).
    gains, sigmas = np.atleast_1d(detail_gain).astype(float), np.atleast_1d(detail_sigma_px).astype(float)
    if (gains < 0.999).any() and (sigmas > 0.0).all():
        from scipy.ndimage import gaussian_filter
        levels = [lab] + [gaussian_filter(lab, (sg, sg, 0.0), mode="wrap") for sg in sigmas]
        lab = levels[-1] + sum(g * (levels[i] - levels[i + 1]) for i, g in enumerate(gains))
    lab = (lab - mp) * k + mg
    lab[..., 0] = lab[..., 0].clip(0.0, 100.0)
    rgb = lab2rgb(lab).clip(0.0, 1.0)
    if log is not None:
        log(f"  terrain: plate harmonised to the photographed ground around it: Lab mean "
            f"({mp[0]:.1f}, {mp[1]:.1f}, {mp[2]:.1f}) -> ({mg[0]:.1f}, {mg[1]:.1f}, {mg[2]:.1f}), spread x({k[0]:.2f}, {k[1]:.2f}, {k[2]:.2f}), "
            f"detail x{', '.join(f'{g:.2f}' for g in np.atleast_1d(detail_gain))}")
    out = np.concatenate([rgb, arr[..., 3:]], -1)
    return PIL.Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), "RGBA")


def plate_detail_from_tiles(material: SplatMaterial, plate: PIL.Image.Image, plate_factor: float, half: float,
                            sigma_m: float = 0.6, chroma: float = 0.5, ground_rgb: Optional[np.ndarray] = None,
                            match_de: float = 10.0) -> tuple[PIL.Image.Image, Optional[PIL.Image.Image]]:
    """The plate with its detail finer than `sigma_m` replaced by the region tiles'
    (the material's macro-coloured tiled layers, weighted as the blend maps weight
    them under the plate): the plate keeps its layout, the ground under the player
    takes the texture of the photographed ground. Used when the repaint invented a
    surface the photograph does not show -- Shark Fin's plate is a field of 45 cm
    cobbles with long low-sun shadows (they read as streaks fanning out from the
    player) on what the photograph and its own ground tile show as fine sand.

    Each tile is resampled to a whole number of repeats per plate cell (within a
    few per cent of its own scale), so the plate stays seamless. The blend maps' weights are scaled
    (and, where they give the tiles none under the plate, replaced) by how calm each one's detail is (this runs because the plate was far
    busier than the photograph, so the calmest tile is the likeliest; weight 1/std^2 of
    the detail's lightness) and by how near its mean colour is to `ground_rgb` (the
    photographed ground's colours, 0..1, any shape ending in 3; exp(-dE / match_de) in
    Lab), not mixed equally: a mossy slope typed as mountain took a cracked-rock tile at
    half strength over all of its walkable ground. Returns the new
    plate (RGBA, the plate's own alpha) and a packed PBR map mixed the same way
    from the tiles' (None when no tile has one). The tiles' colour detail is taken
    at `chroma` strength (their own colour patches read as blotches at the plate's
    scale)."""
    from scipy.ndimage import gaussian_filter
    from skimage.color import lab2rgb, rgb2lab
    S = plate.size[0]
    tf = float(plate_factor)
    k = np.floor(tf / 2.0)                   # the plate cell around the camera
    t = (np.arange(S, dtype=np.float64) + 0.5) / S
    PU, PV = np.meshgrid(t, t)
    U, V = (k + PU) / tf, (k + PV) / tf      # grid UV of the central cell's texels
    tiled = [(i, l) for i, l in enumerate(material.layers) if not l.equirect and getattr(l, "macro", True)]
    if not tiled:
        return plate, None
    ws, details, pbrs, means = [], [], [], []
    sig = sigma_m / (2.0 * half / tf) * S
    for i, layer in tiled:
        bm = material.blend_maps[i // 4]
        ws.append(_sample(bm, U, V, wrap=False)[..., i % 4])
        n = max(1, int(round(float(layer.tile_factor) / tf)))
        tex = _sample(layer.tile, PU * n, PV * n, wrap=True)[..., :3]
        lab = rgb2lab(tex.clip(0, 1))
        means.append(lab.reshape(-1, 3).mean(0))
        d = lab - gaussian_filter(lab, (sig, sig, 0.0), mode="wrap")
        d[..., 1:] *= chroma                 # the tiles' colour patches (grey-blue on red sand) at half strength
        details.append(d)
        pbrs.append(_sample(layer.pbr, PU * n, PV * n, wrap=True) if getattr(layer, "pbr", None) is not None else None)
    W = np.stack(ws)
    calm = np.array([float(d[..., 0].std()) for d in details])
    fallback = (calm.min() / np.maximum(calm, 1e-6)) ** 2
    if ground_rgb is not None and np.size(ground_rgb) >= 3:
        g = rgb2lab(np.asarray(ground_rgb, dtype=np.float64).reshape(-1, 1, 3).clip(0, 1)).reshape(-1, 3)
        de = np.array([np.linalg.norm(np.median(g, 0) - m) for m in means])
        fallback = fallback * np.exp(-(de - de.min()) / max(float(match_de), 1e-3))
    W = W * fallback[:, None, None]
    W = np.where(W.sum(0, keepdims=True) > 1e-3, W, fallback[:, None, None])
    W = W / W.sum(0, keepdims=True)
    arr = np.asarray(plate.convert("RGBA"), dtype=np.float32) / 255.0
    lab = rgb2lab(arr[..., :3])
    lab = gaussian_filter(lab, (sig, sig, 0.0), mode="wrap") + sum(W[j][..., None] * details[j] for j in range(len(tiled)))
    lab[..., 0] = lab[..., 0].clip(0.0, 100.0)
    out = np.concatenate([lab2rgb(lab).clip(0, 1), arr[..., 3:]], -1)
    new_plate = PIL.Image.fromarray((out * 255.0 + 0.5).astype(np.uint8), "RGBA")
    pbr = None
    if all(p is not None for p in pbrs):
        mix = sum(W[j][..., None] * pbrs[j] for j in range(len(tiled)))
        pbr = PIL.Image.fromarray((mix.clip(0, 1) * 255.0 + 0.5).astype(np.uint8), "RGBA")
    return new_plate, pbr


def turf_plate(px: int, plate_m: float, rgb: tuple[float, float, float], seed: int = 0) -> PIL.Image.Image:
    """A mown lawn seen from standing height, made rather than generated: a kept lawn has no
    structure a diffusion model can add (asked for one from above it draws clover leaves a
    foot across, or shrubs), only grain. Three bands of periodic noise (so the plate tiles
    without a seam): the blades' grain at 2-6 cm, tufts at 0.25-0.7 m and patches of wear at
    2-7 m, on the lawn's own colour `rgb` (0-255), drier and yellower where the patches run
    light. `plate_m` is the plate's width in metres."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(px)[:, None]
    fx = np.fft.fftfreq(px)[None, :]
    f = np.hypot(fx, fy)                                  # cycles per texel
    m_per_px = plate_m / px

    def band(lo_m: float, hi_m: float) -> np.ndarray:
        f_hi, f_lo = m_per_px / lo_m, m_per_px / hi_m     # wavelengths lo..hi metres
        gain = np.exp(-0.5 * ((np.log(np.maximum(f, 1e-9)) - np.log(math_sqrt(f_lo * f_hi))) / max(0.35, 0.5 * np.log(f_hi / f_lo))) ** 2)
        gain[0, 0] = 0.0
        n = np.fft.ifft2(np.fft.fft2(rng.standard_normal((px, px))) * gain).real
        return (n / max(float(n.std()), 1e-9)).astype(np.float32)

    grain = band(max(2.0 * m_per_px, 0.02), max(5.0 * m_per_px, 0.06))
    tufts = band(0.25, 0.7)
    wear = band(2.0, min(7.0, plate_m / 2.5))
    dry = band(1.5, min(5.0, plate_m / 3.0))
    luma = 1.0 + 0.20 * grain + 0.06 * tufts + 0.07 * wear
    base = np.asarray(rgb, dtype=np.float32)[None, None, :] / 255.0
    y = float(base[0, 0] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32))
    straw = np.array([1.18, 1.04, 0.72], dtype=np.float32)[None, None, :] * y    # the same lightness, drier
    k = (0.22 * np.clip(dry, 0.0, 2.0))[..., None]
    out = (base * (1.0 - k) + straw * k) * luma[..., None]
    return PIL.Image.fromarray((out.clip(0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), "RGB")


def math_sqrt(v: float) -> float:
    return float(np.sqrt(v))
