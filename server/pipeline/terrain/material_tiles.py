"""Material tiles for the terrain's tiled layers: generated sharp, coloured from the photograph.

The tiled layers repeat every few metres under everything the photograph does not cover (the
banks beside the camera, the ground behind it). Cut from the photograph's near field
(tile_source: patch), a tile is a few hundred photo pixels supersampled to 1024: soft, and
made to wrap by cross-fading its rolled copy, which leaves a blurred cross in every repeat --
from the viewer the ground read as a smeared checker (Paris's banks, Rainier's pale curved
streaks). The FLUX fallback for vegetation and forest came back nearly flat.

Here each layer's tile is generated as a material swatch -- FLUX.1-dev with the seamless-texture
LoRA, from a prompt naming the region's material in this kind of place (a city quay, a sea
cove, a mountain meadow) -- made to wrap along minimum-difference cuts (near_ground.make_seamless,
no cross-fade), and then given the photographed tile's colour: its mean and spread in Lab, the
lightness spread split between the two (the photographed tile is blurred, so its own spread
underestimates the material's). The photograph decides the colour, the generator the detail.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image as PILImage

COAST_WORDS = frozenset("beach beaches cove coast coastal coastline sea ocean shore shoreline surf cliff cliffs bay "
                        "headland sand sandy tide waves wave".split())
MOUNTAIN_WORDS = frozenset("mountain mountains alpine meadow meadows peak peaks summit glacier volcano ridge "
                           "wildflowers wildflower subalpine forest pine fir firs conifer conifers".split())
URBAN_WORDS = frozenset(
    "city cities town urban street streets quay quays quayside embankment promenade harbour harbor plaza piazza "
    "square bridge cathedral church palace castle eiffel downtown boulevard avenue pier docks dock marina canal "
    "skyline buildings village market station monument temple museum parliament".split())

# label -> setting -> material. Positive terms only (FLUX reads "no stones" as stones). The
# vegetation and forest floors are what is under the plants: the grass, the flowers and the
# trees are geometry.
_MATERIALS: dict[str, dict[str, str]] = {
    "ground": {
        "urban": "pale limestone paving slabs with thin gravel joints, worn stone surface",
        "coast": "coarse beach sand with scattered small pebbles and grit",
        "mountain": "dry alpine soil and fine grit with small embedded stones",
        "natural": "bare dry earth, fine soil and grit with small embedded stones",
    },
    "terrain": {
        "urban": "worn granite setts in packed gravel",
        "coast": "eroded sandstone rock surface with cracks, pits and grit",
        "mountain": "loose fine grey volcanic gravel and small pebbles densely scattered over grit",
        "natural": "angular rock fragments in fine gravel",
    },
    "vegetation": {
        "urban": "dark earth with short worn grass roots",
        "coast": "sandy soil with dry grass stems",
        "mountain": "dark moist soil with moss, short sedge stubble and small stones",
        "natural": "dark crumbly earth with short grass stubble",
    },
    "forest": {
        "urban": "packed brown dirt with scattered fallen dry leaves and small twigs",
        "coast": "sandy soil with dry pine needles and twigs",
        "mountain": "fallen conifer needles, moss, small cones and twigs on dark humus",
        "natural": "leaf litter, needles, moss and twigs on dark soil",
    },
    "road": {k: "weathered asphalt with coarse aggregate and fine cracks" for k in ("urban", "coast", "mountain", "natural")},
    "trail": {k: "packed dirt with small stones" for k in ("urban", "coast", "mountain", "natural")},
    "snow": {k: "old granular snow with dirt specks and needles" for k in ("urban", "coast", "mountain", "natural")},
}
_SUFFIX = "flat orthographic top-down texture swatch, uniform soft light, sharp fine detail, photorealistic"


def setting_of(caption) -> str:
    words = set(re.findall(r"[a-z]+", str(caption or "").lower()))
    if words & URBAN_WORDS:
        return "urban"
    if words & COAST_WORDS:
        return "coast"
    if words & MOUNTAIN_WORDS:
        return "mountain"
    return "natural"


# A kept lawn (the Scene Plan says so) is its own surface: the green is the turf, there is no
# soil floor under standing plants to show (San Francisco: "dark earth with short worn grass
# roots" under a park lawn read as scales).
LAWN = "dense short mown lawn grass seen from directly above, fine even green blades, a few clover leaves"


def material_prompt(label: str, caption, lawn: bool = False) -> Optional[str]:
    table = _MATERIALS.get(str(label).lower())
    if table is None:
        return None
    if lawn and str(label).lower() in ("vegetation", "terrain", "ground"):   # the stand's ground types come from the generated nadir
        return f"{LAWN}, {_SUFFIX}"
    return f"{table[setting_of(caption)]}, {_SUFFIX}"


def _srgb_to_lab(a: np.ndarray) -> np.ndarray:
    from skimage.color import rgb2lab
    return rgb2lab(np.clip(a, 0.0, 1.0))


def _lab_to_srgb(a: np.ndarray) -> np.ndarray:
    from skimage.color import lab2rgb
    return np.clip(lab2rgb(a), 0.0, 1.0)


def match_albedo(generated: PILImage.Image, photographed: PILImage.Image) -> PILImage.Image:
    """The generated tile in the photographed tile's colour: Lab mean taken over, the a/b
    spread taken over, the lightness spread the geometric mean of the two (the photographed
    tile is soft, so its spread is low; the generated tile's alone can be far off)."""
    g = _srgb_to_lab(np.asarray(generated.convert("RGB"), dtype=np.float64) / 255.0)
    p = _srgb_to_lab(np.asarray(photographed.convert("RGB").resize((256, 256), PILImage.BILINEAR), dtype=np.float64) / 255.0)
    out = np.empty_like(g)
    for c in range(3):
        gm, gs = g[..., c].mean(), g[..., c].std() + 1e-6
        pm, ps = p[..., c].mean(), p[..., c].std() + 1e-6
        ts = np.sqrt(gs * ps) if c == 0 else min(ps * 1.25, max(ps, 0.5 * gs))
        out[..., c] = pm + (g[..., c] - gm) * (ts / gs)
    return PILImage.fromarray((_lab_to_srgb(out) * 255.0 + 0.5).astype(np.uint8), "RGB")


Generate = Callable[[str, int, int], PILImage.Image]


def flux_generator(device=None, dtype=None, lora_scale: float = 0.8, steps: int = 28, guidance: float = 3.5,
                   cache: Path | None = None, log: Callable[[str], None] = print):
    """generate(prompt, size, seed) -> RGB: FLUX.1-dev txt2img with the seamless-texture LoRA,
    cached by prompt on disk. Returns (generate, close)."""
    from pipeline.panorama.panorama_lora import PanoramaLoraType, lora_prompt_prefix, lora_prompt_suffix
    lora = PanoramaLoraType.FLUX_SEAMLESS_TEXTURE
    state = {"gen": None}
    cache = cache or Path(__file__).resolve().parents[3] / "cache" / "terrain-materials"
    cache.mkdir(parents=True, exist_ok=True)

    def generate(prompt: str, size: int, seed: int) -> PILImage.Image:
        full = f"{lora_prompt_prefix(lora)}{prompt}{lora_prompt_suffix(lora)}"
        h = hashlib.sha1(f"{full}|{size}|{seed}|{steps}|{guidance}|{lora_scale}".encode()).hexdigest()[:16]
        path = cache / f"{h}.png"
        if path.is_file():
            return PILImage.open(path).convert("RGB")
        if state["gen"] is None:
            from pipeline.inpainting.inpainting import InPainting, InPaintingType
            dev, dt = device, dtype
            if dev is None:
                from util.device_utils import DeviceStrategy, preferred_device
                dev, dt = preferred_device(DeviceStrategy.MEMORY)
            state["gen"] = InPainting(dev, dt, InPaintingType.FLUX_DEV, lora_type=lora, lora_scale=lora_scale)
        log(f"material tile: generating '{prompt[:80]}...' ({size} px, seed {seed})")
        base = PILImage.new("RGB", (size, size), (128, 128, 128))
        mask = PILImage.new("L", (size, size), 255)
        img = state["gen"].inpaint(input_image=base, mask_image=mask, temp_path=None, prompt=full,
                                   num_inference_steps=steps, guidance_scale=guidance, strength=1.0, seed=seed).convert("RGB")
        if img.size != (size, size):
            img = img.resize((size, size), PILImage.LANCZOS)
        img.save(path)
        return img

    def close():
        if state["gen"] is not None:
            try:
                state["gen"].close()
            except Exception:  # noqa: BLE001
                pass
            state["gen"] = None

    return generate, close


def material_tile(label: str, photographed: PILImage.Image, caption, generate: Generate, size: int = 1024,
                  seed: int = 7, lawn: bool = False) -> Optional[PILImage.Image]:
    """One layer's tile: generated, wrapped, in the photographed colour (RGB, size x size), or
    None for a label with no material."""
    from pipeline.terrain.near_ground import make_seamless
    prompt = material_prompt(label, caption, lawn=lawn)
    if prompt is None:
        return None
    raw = generate(prompt, size, seed)
    wrapped = make_seamless(raw, None, band_fraction=0.25)
    return match_albedo(wrapped, photographed)


_WALLS = {
    "urban": "weathered pale limestone ashlar wall, long rectangular stone blocks in courses with thin mortar joints and water stains",
    "coast": "natural layered sedimentary rock cliff surface, irregular wavy horizontal strata lines, rough eroded organic stone",
    "mountain": "rough natural granite rock surface with irregular fractures and lichen, organic",
    "natural": "rough natural rock surface with irregular cracks, organic",
}
_WALL_SUFFIX = "flat orthographic frontal texture swatch, uniform soft light, sharp fine detail, photorealistic"


def wall_tile(caption, generate: Generate, size: int = 1024, seed: int = 31) -> PILImage.Image:
    """The steep faces' material (quay walls, cliffs), seamless, in its own colour: the
    renderer tints it to the photographed walls."""
    from pipeline.terrain.near_ground import make_seamless
    raw = generate(f"{_WALLS[setting_of(caption)]}, {_WALL_SUFFIX}", size, seed)
    return make_seamless(raw, None, band_fraction=0.25)
