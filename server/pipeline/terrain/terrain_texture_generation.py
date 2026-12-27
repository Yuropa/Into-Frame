import math
import re
from typing import Any, Optional
from logging import Logger

import numpy as np
import PIL.Image
import PIL.ImageEnhance
import PIL.ImageFilter
import torch
from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, zoom
from scipy.ndimage import map_coordinates

from pipeline.pipeline_stage import PipelineStageConfiguration, PipelineStage
from pipeline.pipeline_context import PipelineContext, ContextKey
from pipeline.captioning.image_captioning import ImageCaptioning, CaptioningModel
from pipeline.inpainting.inpainting import InPainting, InPaintingType
from pipeline.intrinsic_images.image_intrinsics import ImageIntrinsics
from pipeline.supersampling.image_supersampling import ImageSupersampling
from pipeline.panorama.panorama_lora import PanoramaLoraType, lora_prompt_prefix, lora_prompt_suffix
from pipeline.panorama_segmentation.panorama_region_result import RegionType
from pipeline.terrain.pattern_texture import (
    bake_projected_colour,
    bake_real_layer, bake_real_layer_from_mesh, synthesize_region_layer, vegetation_bleed_mask,
    make_tileable, bake_macro_colour,
)
from pipeline.terrain.terrain_generator import TerrainMeshGenerator
from pipeline.terrain.near_ground import (
    bake_material_window, blend_crops, layout_difference, make_seamless, near_weight_map, plate_tile_factor, ring_score, seam_error,
    with_layer, wrap_padded,
    turf_plate,
)
from scene.splat_material import SplatLayer, SplatMaterial
from util.image_utils import Image, lab_color_transfer
from util.delight import delight_preserving_chroma
from util.device_utils import DeviceStrategy, preferred_device
from util.panorama_utils import Panorama
from util.seam_repair import close_wrap_seam


_GROUND_TYPES: frozenset[RegionType] = frozenset({
    RegionType.GROUND,
    RegionType.TERRAIN,
    RegionType.VEGETATION,
    RegionType.ROAD,
    RegionType.FOREST,
    RegionType.SNOW,
})

# Short on purpose: at FLUX Fill's guidance_scale (see TerrainTextureGenerationConfiguration)
# the text prompt strongly dominates the img2img seed, so an elaborate, hyper-specific
# description would fight the actual photo reference instead of following it. These name
# the material and its 1-2 defining traits only — the real reference crops
# (_extract_reference_patches) and per-region LAB colour transfer carry the rest.
# Words in the scene caption that make its bare GROUND paving rather than earth.
# RegionType.GROUND folds earth, field, sand and pavement together, and with no
# photo reference (Paris's quays are too far and too foreshortened to sample) the
# generic prompt made the Seine's embankments mudflats. The caption is the one
# scene-level description every stage has; "eiffel tower", "city street",
# "harbour" say paved ground as surely as "meadow" says soil.
_URBAN_WORDS = frozenset(
    "city cities town urban street streets quay quays quayside embankment promenade "
    "harbour harbor plaza piazza square bridge cathedral church palace castle eiffel "
    "downtown boulevard avenue pier docks dock marina canal skyline buildings village "
    "market station monument temple museum parliament".split()
)
_URBAN_GROUND_PROMPT = (
    "macro close-up photograph of worn pale grey stone paving slabs of a city quay, "
    "large weathered limestone flagstones with narrow joints, fine wear scratches and grit"
)
_URBAN_NEAR_GROUND_SURFACE = (
    "worn pale grey stone paving of a city quay, large weathered limestone flagstones with "
    "narrow joints, even and continuous"
)


def _is_urban_scene(caption: Any) -> bool:
    if not caption:
        return False
    words = re.findall(r"[a-z]+", str(caption).lower())
    return any(w in _URBAN_WORDS for w in words)


_BASE_PROMPTS: dict[RegionType, str] = {
    RegionType.GROUND: (
        "macro close-up photograph of loose soil grit, tiny sharp gravel stones, "
        "cracked dry mud crumbs, fine earthen detail grains"
    ),
    RegionType.TERRAIN: (
        "macro close-up photograph of sharp jagged broken rocks, angular stone fragments, "
        "slate striations and granite micro-crevices"
    ),
    # What is UNDER the grass, not the grass: the grass itself is geometry (Grass
    # Cover), and a ground texture with grass painted into it shows as flat grass
    # under the standing blades -- "grass baked into the ground" (user, 2026-10-16).
    # Soil, with only traces of litter: the grass and the flowers are geometry, and
    # a floor with stems and moss painted into it read as "grass baked into the
    # ground" under them (user, 2026-10-16 and again 2026-10-19).
    RegionType.VEGETATION: (
        "overhead macro photograph of bare meadow soil: dark brown crumbly earth, fine grit "
        "and small pebbles with a sparse scatter of dry stems, the soil exposed from edge to edge"
    ),
    RegionType.ROAD: (
        "macro close-up photograph of weathered coarse aggregate asphalt, embedded "
        "granite grit pebbles, sharp porous tarmac texture"
    ),
    RegionType.FOREST: (
        "overhead macro photograph of forest floor, fallen pine needles, moss, twigs, "
        "dark humus soil"
    ),
    RegionType.SNOW: (
        "overhead macro photograph of packed snow crust, granular firn, small ice "
        "crystals, soft shadows"
    ),
}

# What each region type is when seen as the ground plane from above -- the
# near-ground plate (see pipeline/terrain/near_ground.py) is one photograph of
# the floor, not a material swatch, so these describe surfaces, not macro grains.
_NEAR_GROUND_PHRASES: dict[RegionType, str] = {
    RegionType.GROUND: "bare earth",
    RegionType.TERRAIN: "stony ground",
    RegionType.VEGETATION: "bare meadow soil",
    RegionType.ROAD: "paving",
    RegionType.TRAIL: "a dirt footpath",
    RegionType.FOREST: "forest floor",
    RegionType.SNOW: "snow",
    RegionType.WATER: "a shallow pool",
}

# The surface the plate is mostly made of, described only in positive terms:
# FLUX.1-dev reads "no boulders" or "a few small stones" as a request for
# stones and filled the meadow plate with rocks and puddles.
_NEAR_GROUND_SURFACES: dict[RegionType, str] = {
    # The floor under the meadow, for the same reason as _BASE_PROMPTS: the grass
    # stands on this plate as geometry.
    RegionType.VEGETATION: (
        "the bare floor of a meadow, dark brown crumbly soil and fine grit with a "
        "sparse scatter of dry stems, the soil exposed, even and continuous"
    ),
    RegionType.FOREST: (
        "an open forest floor, an even carpet of fallen needles, moss and low leafy plants, "
        "fine and continuous"
    ),
    RegionType.GROUND: (
        # "small pebbles" came back as a riverbed of fist-sized rounded stones with
        # surf breaking across it on the Shark Fin capture, whose caption says
        # ocean; the ground is asked for as fine and dry, stones embedded and sparse.
        "bare earth, fine dry soil and grit with a sparse scatter of small embedded stones, "
        "matte and dusty, even and continuous"
    ),
    RegionType.TERRAIN: (
        "stony mountain ground, fine gravel and grit with low cushion plants, even and continuous"
    ),
    RegionType.TRAIL: "a packed-dirt footpath of fine soil and grit, fine and even",
    RegionType.ROAD: "weathered asphalt paving, fine and even",
    RegionType.SNOW: "old granular snow, fine and even",
    RegionType.WATER: "a shallow pool over fine silt",
}

# PBR smoothness per region: 0 = perfectly rough/matte, 1 = mirror-smooth.
# Soil/grass/gravel are all near-zero (diffuse).
_LAYER_SMOOTHNESS: dict[RegionType, float] = {
    RegionType.GROUND:      0.05,
    RegionType.TERRAIN:     0.08,
    RegionType.VEGETATION:  0.04,
    RegionType.ROAD:        0.18,
    RegionType.FOREST:      0.04,
    RegionType.SNOW:        0.30,
}

# How far Telea marches inward from a removed occluder's boundary when refilling its
# footprint with real ground (see _ground_colour_panorama). This is a neighbourhood
# radius in panorama pixels, not a hole size -- the algorithm fills a hole of any
# size, this only sets how much boundary context each step averages over. Measured on
# the Rainier capture: footprints there run to a 75 px inscribed radius (p95 41 px)
# and 5 px resolves their grass structure without smearing it. The whole 4096x2048
# pass costs ~0.3 s.
_OCCLUDER_INPAINT_RADIUS_PX = 5

_TILE_SUFFIX = (
    ", viewed from directly above at 30 centimetres, flat lay macro photography, "
    "filling the entire frame edge to edge, seamless tileable surface material, "
    "photorealistic PBR diffuse albedo texture, no directional shadows, "
    "soft overcast flat lighting, no depth of field, no horizon, no sky, no background, "
    "ultra-sharp high-frequency surface detail, extreme micro-texture visible, 8K quality"
)


class TerrainTextureGenerationConfiguration(PipelineStageConfiguration):
    def __init__(
        self,
        name: str,
        device: torch.device,
        torch_dtype: Any,
        log: Logger,
        keys=None,
        seed: int = 42,
        tile_size: int = 1024,
        blend_map_size: int = 512,
        blend_sigma: float = 0.05,
        min_region_fraction: float = 0.02,
        inpainting_type: str = "FLUX",
        num_inference_steps: int = 35,  # Higher headroom to resolve fine grains
        guidance_scale: float = 3.5,
        tile_seam_fix: str = "offset",
        seam_width_fraction: float = 0.08,
        seam_dilation_px: int = 4,
        # Real pixels of context kept on each side of the seam band when _seam_fix_band
        # crops it out -- gives FLUX genuine surrounding texture to condition on rather
        # than a crop whose edge is exactly the mask boundary (which reads as a hard
        # image border, the same reasoning as heal_wrap_seam's crop_context_px for the
        # skybox panorama's own wrap-seam repair).
        seam_fix_context_px: int = 64,
        # Longest edge (px) the cropped seam band is downscaled to before FLUX, then
        # LANCZOS'd back up to the crop's real size. Deliberately well under tile_size:
        # running FLUX directly at full tile resolution on a strip this narrow tends to
        # stamp a crisp, mismatched patch of new high-frequency detail right on the seam
        # (the same blocky "patch/grid" artifact noted in skybox_inpainting for FLUX run
        # above its comfortable resolution) instead of a smoother fill that blends into
        # its real neighbours on both sides.
        seam_fix_max_size: int = 512,
        # Gaussian feather radius (px, at the crop's own resolution) on the seam band mask
        # before compositing the healed crop back over the original -- wide enough that the
        # fix fades in as a soft transition rather than a hard-edged patch, so real detail
        # everywhere outside the band is preserved untouched.
        seam_fix_feather_px: float = 24.0,
        # Width (as a fraction of tile_size) of the ring around all four tile edges that
        # Pass 1 actually has to generate -- everything inside it is real reference-patch
        # content (see _build_reference_canvas), tiled edge to edge to fill the interior.
        # This is a genuine outpaint (extend a large real photo's edge a little) rather
        # than extrapolating most of the tile from a small inset island of real content,
        # which is what a large border_fill_fraction relative to the patches' own coverage
        # used to mean here (an earlier version of this stage kept a small patch at native
        # size and stretched a blurry copy of it across the *whole* tile as a "background"
        # while marking most of the canvas "generate" anyway -- the model never actually
        # saw that background, since both LaMa and diffusion inpainting zero out or heavily
        # denoise whatever sits under a "generate" pixel before it's ever conditioned on).
        outpaint_border_fraction: float = 0.08,
        use_panorama_layer: bool = True,
        # Exponent applied to the latitude-ramp visibility weight below. 1.0 = the
        # plain ramp; higher sharpens the transition into the nadir/horizon fades.
        panorama_blend_power: float = 1.0,
        # Viewing-latitude cutoffs for the panorama layer's coverage (see
        # _panorama_visibility_weight). Wide by design: the real photo should
        # dominate almost the whole terrain, with synthetic tiles only filling the
        # narrow nadir hole under the camera and a thin band right at the horizon.
        nadir_cutoff_deg: float = -85.0,
        nadir_fade_deg: float = 4.0,
        horizon_fade_deg: float = 1.5,
        # Withhold the panorama layer from ground texels whose own panorama pixel is
        # upright vegetation/structure rather than ground -- see
        # _panorama_visibility_weight for the radial-pinwheel failure this fixes.
        panorama_upright_gate: bool = True,
        panorama_upright_feather_frac: float = 0.01,
        panorama_upright_full_radius_m: float = 6.0,
        panorama_upright_falloff_radius_m: float = 25.0,
        # Longest-edge cap (px) for the panorama layer's own tile -- deliberately
        # decoupled from tile_size, which sizes the *synthetic* FLUX tiles (a real
        # generation constraint that doesn't apply here). This layer is just a
        # resize of the real photo, so it should carry as much of that photo's
        # actual resolution as reasonable, not the same 1024px budget the FLUX
        # model needs. Also stops forcing the panorama's native ~2:1 equirect
        # aspect into a square, which discarded vertical resolution for no
        # reason -- the shader samples it with independent U/V in [0,1], so a
        # non-square texture is not a problem. Native resolution is used as-is
        # whenever it's already under this cap.
        panorama_layer_max_resolution: int = 4096,
        # The panorama layer is upscaled to carry the input photograph at its own
        # resolution inside the photographed cone, with the photo's pixels inlaid
        # there (util.captured_cone.inlay_photo), up to this width; 0 disables.
        panorama_inlay_max_width: int = 8192,
        # Columns at each end over which the panorama layer's left/right edge
        # mismatch is spread so the two match exactly -- see
        # util.seam_repair.close_wrap_seam. This layer is equirect=True and wraps the
        # viewer, so its edges are adjacent in the scene. 0 disables.
        wrap_seam_band_px: int = 512,
        # 200 m terrain / 4 m per tile = 50 repeats → ~4 cm/texel at 1024 px
        synthetic_tile_factor: float = 50.0,
        synthetic_tile_world_m: float = 4.0,
        use_photo_reference: bool = True,
        # Flatten each reference patch (_extract_reference_patches) from its own real
        # depth points (Panorama.unwarp_box) instead of a plain perspective reprojection
        # -- removes true oblique-view foreshortening (the ground was genuinely
        # photographed at an angle), not just equirect distortion. Falls back to
        # perspective_crop automatically per-patch if PANORAMA_DEPTH is unavailable or a
        # given patch doesn't have enough valid depth points to fit a plane. Set False to
        # force the old perspective_crop-only behaviour.
        use_point_cloud_unwarp: bool = True,
        # Caption the real reference crop with Florence-2 (_describe_material) and use that
        # description as the prompt's subject instead of the generic per-region-type phrase
        # in _BASE_PROMPTS -- e.g. "a close-up of cracked, sun-bleached mud" instead of the
        # generic "macro close-up photograph of loose soil grit...". Falls back to
        # _BASE_PROMPTS if there's no reference crop, or captioning fails/yields nothing.
        describe_material: bool = True,
        # How many reference crops (_extract_reference_patches) to tile across the tile's
        # interior grid (_build_reference_canvas). Multiple patches give Pass 1 more than
        # one real colour/lighting anchor to match against instead of extrapolating a
        # single patch's colour across the whole interior -- helps with colour drift far
        # from it, at the cost of a visible cell boundary between differently-lit patches.
        num_reference_patches: int = 3,
        # Each extracted patch's own resolution (independent of its on-tile size, which the
        # interior grid resizes to fill its own cell regardless) -- this fraction of the
        # tile's linear size when there's only one; with num_reference_patches > 1, each
        # patch is scaled down by 1/sqrt(n) so total sampled area stays comparable.
        reference_patch_fraction: float = 0.5,
        # Run each real-photo reference patch through IntrinsicDiffusion before it's used
        # as a Pass 1 guidance seed, and swap its RGB for the model's predicted albedo
        # (delit, lighting-free reflectance) while keeping the patch's own region-mask
        # alpha channel untouched. The raw photo patch carries whatever sun/shadow/exposure
        # the source panorama happened to have, which then gets stamped across the whole
        # tile at synthetic_tile_factor repeats -- a lighting pattern that doesn't tile and
        # fights the target tile's own "flat overcast, no directional shadows" prompt.
        # Falls back to the raw patch if the model errors on a given crop.
        use_intrinsic_delighting: bool = True,
        intrinsic_backend: str = "intrinsicdiffusion",
        # Blend factor toward the predicted albedo: 1.0 = pure albedo (fully delit), 0.0 =
        # the raw patch untouched. IntrinsicDiffusion's albedo can look unnaturally flat/
        # washed out at full strength -- a partial blend keeps some of the patch's own real
        # shading/micro-contrast while still knocking down the baked-in directional sun/
        # shadow that fights the tile's own flat-overcast prompt.
        intrinsic_delight_strength: float = 0.6,
        # Working resolution for the delighting pass -- independent of tile_size since
        # patches are much smaller than a full tile; upsampled internally then resized
        # back down to the patch's own size.
        intrinsic_resolution: int = 768,
        # Samples averaged per delit patch (IntrinsicDiffusion's agg_num). Lower than the
        # model's own default (4) since this is a guidance seed, not final output -- trades
        # a bit of denoising quality for roughly proportionally faster inference.
        intrinsic_agg_num: int = 2,
        # Run each (optionally delit) reference patch through Swin2SR 2x super-resolution,
        # then LANCZOS back down to patch_size, before it's composited onto the Pass 1
        # canvas. patch_size is well under tile_size (see reference_patch_fraction), so the
        # canvas background fill (_build_reference_canvas pastes the largest patch, then
        # LANCZOS-stretches a copy of it up to the full tile) is normally the single
        # biggest upscale in this whole stage -- stretching directly from a native
        # diffusion-resolution patch leaves it visibly soft. Supersampling first means that
        # stretch (and the patches' own pasted-in detail) comes from a sharper, denoised
        # source instead, the same "render bigger, downsample for quality" trick already
        # used for Flux fills elsewhere (see PanoramaInpaintingConfiguration.supersample_inpaint).
        use_patch_supersampling: bool = True,
        # Pass 1 (_pass1_extend_patch): extend the real patch to fill the whole tile, using
        # it purely as guidance, not something to hard-preserve.
        #   LAMA (default) -- classical texture-completion inpainting (no prompt, no LoRA,
        #     no hallucination): propagates the patch's own real texture into the
        #     surrounding hole via genuine local image statistics. The patch region is
        #     masked as "keep" here since LaMa has no img2img/strength concept to loosely
        #     guide from -- protecting it via mask is the only way to reference it at all.
        #   FLUX -- ordinary img2img over the same canvas (full mask, reference_strength,
        #     this stage's own FLUX pipeline with its LoRA temporarily disabled) -- loosely
        #     guided by the patch without hard-preserving it.
        # Either way, Pass 2 (FLUX + FLUX_SEAMLESS_TEXTURE LoRA) then repaints the *entire*
        # tile again -- including the original patch region -- to push toward genuine
        # tileability and the photorealistic macro finish.
        pass1_inpainting_type: str = "LAMA",
        # Gaussian feather radius (px) on the Pass-1 mask boundary (FLUX option only --
        # LaMa thresholds its own mask internally, so feathering there is a no-op).
        mask_feather_px: float = 12.0,
        # Diffusers `strength`: used for Pass 1 when pass1_inpainting_type is FLUX (ordinary
        # img2img strength), and for Pass 2's FLUX+LoRA repaint over the full Pass-1 tile
        # (full mask there -- this is the only thing keeping it anchored to Pass 1's real-
        # texture content rather than inventing something else entirely).
        reference_strength: float = 0.60,
        # Region types whose visible cover is placed geometry (grass): their tiles
        # depict the ground under it, from understorey prompts at understorey_strength.
        understorey_types: list[str] | None = None,
        understorey_strength: float = 0.85,
        # Post-process LAB colour nudge toward the Pass-1 (real-texture-grounded) tile.
        color_transfer_strength: float = 0.60,
        # FLUX_SEAMLESS_TEXTURE LoRA strength. Lower than full (1.0) so its seamless-tiling
        # bias steers generation without overpowering the per-region material prompt or the
        # reference crop's genuine detail.
        lora_scale: float = 0.8,
        # Temporarily disabled -- was producing visible artifacts. When False, all FLUX
        # calls in this stage (Pass 1 fallback, Pass 2, seam-fix) run on plain
        # FLUX.1-Fill-dev with no LoRA loaded at all (not just zero-weighted).
        use_lora: bool = True,
        # "generated": every repeating tile regenerated as a sharp material swatch in its
        # photographed colour, plus a wall material for the steep faces
        # (pipeline/terrain/material_tiles.py); "photo": the tiles as cut and painted above.
        material_tiles: str = "photo",
        material_lora_scale: float = 0.8,
        material_steps: int = 28,
        material_guidance: float = 3.5,
        # Debug: save every intermediate image of the generation process (reference patch,
        # Pass 1 canvas/mask/result, Pass 2 raw/seam-fixed/sharpened/final) per region to
        # self.temp/texture_generation/, so each step can be inspected. No-op unless
        # self.temp is set.
        debug_save_steps: bool = True,
        # Real-material pattern texturing (see pipeline/terrain/pattern_texture.py) --
        # tried first for every region type; today's FLUX generation above is the
        # explicit last-resort fallback when this returns nothing (no usable real
        # reference for that type, or the terrain mesh isn't available yet).
        use_pattern_texture: bool = True,
        # A triangle "needs synthesis" (pattern-texture territory, not left to the
        # panorama layer) when _panorama_visibility_weight at its centroid is below
        # this. Matches the panorama layer's own certainty gate so the two never
        # fight over the same ground -- see _pattern_texture_context.
        pattern_certainty_threshold: float = 0.5,
        # Reference crops for the pattern-texture library reuse _extract_reference_patches
        # (same mechanism the FLUX path uses), just with different sizing --  library
        # samples are small triangular crops, not a whole tile's guidance seed.
        pattern_reference_patch_size: int = 512,
        pattern_num_reference_patches: int = 4,
        # Working resolution of one triangular library sample.
        pattern_sample_res: int = 128,
        # Fraction of a sample's inradius blended toward the shared border colour.
        # Wide and low-contrast (not a thin flat ring) reads as one continuous
        # material rather than a visibly "faceted" tiling -- see pattern_texture.py.
        pattern_border_width_frac: float = 0.45,
        # Image-space feather (px, at pattern_canvas_size) blending the synthesized
        # region back toward real photo content at its boundary with the panorama
        # layer's own territory.
        pattern_feather_band_px: float = 48.0,
        pattern_feather_sigma_px: float = 8.0,
        # Skip a region type's pattern-texture layer (fall back to FLUX) if its
        # needs-synthesis footprint is smaller than this fraction of the canvas --
        # not worth a dedicated bake.
        pattern_min_coverage_fraction: float = 0.002,
        # Resolution of the baked pattern-texture layer (a one-shot world-space
        # bake, tile_factor=1.0 -- not tiled like the FLUX layers, so this alone
        # sets its on-terrain texel density).
        pattern_canvas_size: int = 2048,
        # Reference patches for a region's material are cut only from panorama
        # pixels within this many metres of the camera (0 disables). The ground
        # texture is built from these patches, and a patch cut from 30 m out is a
        # radial smear: at 1.8 m eye height a panorama row covers centimetres of
        # ground at 5 m and metres of it at 30 m, so every "reference" on the
        # Rainier run (build/texture_generation/*_reference_patch_*.png) was a
        # starburst and the synthesised tiles were starbursts of starbursts. Inside
        # ~3x the eye height the projection is sound. Falls back to the unrestricted
        # search when a region has no pixels this close (rock on the far ridge).
        reference_max_distance_m: float = 8.0,
        reference_max_footprint_m: float = 0.35,
        # Withhold the panorama layer from texels where one panorama pixel would
        # cover more than this much ground (0 disables). Computed from distance and
        # the view ray's grazing angle against the height map's own surface, so a
        # steep mountain face at 100 m keeps its photographed snow (a pixel spans
        # ~0.2 m there) while flat ground beyond ~25 m, where a pixel spans a metre
        # or more and the equirect compresses the whole far field into a few rows,
        # hands over to the tiled material. Ramps from full weight at half this
        # value to zero at it.
        panorama_max_texel_m: float = 0.6,
        panorama_occluder_depth_ratio: float = 0.0,
        panorama_water_hard_radius_m: float = 60.0,
        # Beyond this radius, unobserved terrain (the ridge envelope / outpainted
        # dome) keeps the projected panorama regardless of the texel-size and
        # upright gates -- see _panorama_visibility_weight. 0 disables.
        panorama_far_ring_radius_m: float = 30.0,
        panorama_far_ring_feather_m: float = 8.0,
        # Inside the photographed cone the texel-size gate fades out between these
        # radii: the projection is exact from the capture point and the viewer walks
        # a few metres, so a coarse photographed pixel at 60 m is still the truth
        # there, and the tiled material that replaced it read as a repeating pattern
        # (Shark Fin's sunlit cliff top: scales of the rock tile through a panorama
        # weight of 0.35-0.66). 0 disables.
        panorama_cone_far_start_m: float = 25.0,
        panorama_cone_far_full_m: float = 50.0,
        # Delight the panorama layer with the same shading-only operation the object
        # crops and reference patches get (use_intrinsic_delighting /
        # intrinsic_delight_strength), so the one surface that is lit by the client
        # with a photograph of the sun already in it stops being the odd one out.
        delight_panorama_layer: bool = True,
        # Snow keeps its brightness through the delighting: the model reads a
        # sunlit snow patch as light on a grey surface and divides it out (Rainier:
        # the mid-ground patches went from L 84 to L 57, "a grey-blue sheet that
        # looks like water"), when snow's albedo IS near white. Pixels the original
        # panorama typed SNOW keep at least this fraction of their lit lightness,
        # with their chroma (the blue of the sky on them) reduced to snow_lift_chroma.
        snow_lift: float = 0.92,
        snow_lift_chroma: float = 0.6,
        # Publish a delit copy of the object-removed panorama for the treeline strip
        # and far-field backdrop, at this strength (0 disables).
        environment_delight_strength: float = 0.75,
        # Where a region's detail tile comes from. "patch": the largest near-field
        # reference patch itself (delit, supersampled, made tileable by a
        # cross-fade with its own half-rolled copy) -- real material, no
        # hallucination; falls back to FLUX when the region has no near-field
        # pixels. "flux": the two-pass FLUX generation as before.
        tile_source: str = "patch",
        # Sample every tiled layer stochastically in the shader (hex grid of random
        # offsets, blended), so a tile never visibly repeats and a cross-faded patch
        # reads as continuous material.
        stochastic_tiling: bool = True,
        # Macro colour map: a top-down bake of the panorama over the terrain grid
        # at this resolution, blurred by macro_blur_texels, multiplied into the
        # tiled layers in the shader (tile / macro_mean). The projection smear is
        # high-frequency; at ~0.4 m per texel and a texel of blur only the
        # photograph's large-scale colour is left -- snow patches, bare dirt, the
        # green and brown of the meadow -- which is exactly what a repeating tile
        # cannot know. 0 disables.
        macro_map_size: int = 512,
        macro_blur_texels: float = 1.5,
        macro_strength: float = 1.0,
        macro_vegetation_chroma: float = 0.35,
        # Low-pass applied in the panorama's ANGULAR domain before the macro bake
        # (see pattern_texture.bake_macro_colour): a conifer is a few columns wide
        # there and a spoke metres long on the ground, so this is where the smear
        # can be averaged away.
        macro_angular_sigma_deg: float = 2.0,
        macro_max_texel_m: float = 3.0,
        macro_depth_tolerance: float = 0.6,
        macro_depth_near_tolerance: float = 0.6,
        # The macro map takes the photograph's colour only from panorama pixels the
        # photograph covers (pattern_texture.bake_projected_colour's cone).
        macro_photo_cone_only: bool = True,
        # Region types whose detail tile may be cut from a near-field photo patch
        # (tile_source "patch"). Surfaces only: dirt, rock, road are flat and a
        # patch flattened onto its own plane is a texture of them. Vegetation is
        # not -- a meadow photographed from eye level is upright plants, and
        # flattening it onto the ground plane is the starburst this stage exists
        # to avoid -- so it keeps the FLUX overhead-material tile, colour-matched
        # by the macro map like every other tiled layer.
        patch_tile_types: list[str] | None = None,
        # Near-ground plate (pipeline/terrain/near_ground.py): the material as the
        # shader would draw it, baked top-down over a square of about this many
        # metres centred on the camera, repainted by FLUX as one photograph of the
        # ground seen from above, and added as a world-space layer (odd tile
        # factor, so no shader offset) under a soft disc. 0 disables.
        near_plate_m: float = 24.0,
        # Resolution of the plate. FLUX paints it at 1024; the detail pass below
        # brings it to this size.
        near_plate_px: int = 2048,
        # img2img strength of the full-plate repaint: low enough that the bake's
        # layout (trail, soil, meadow) survives, high enough to replace the tile
        # repeat with coherent ground.
        near_strength: float = 0.55,
        # Second pass over the upscaled plate in overlapping 1024 px crops (nine
        # for a 2048 plate) at this strength, adding detail at the plate's own
        # texel size. 0 skips it (the plate is then a 2x supersample of the 1024
        # repaint).
        near_detail_strength: float = 0.3,
        # The plate's blend weight is 1 within near_full_fraction of its half-size
        # and fades to 0 at near_edge_fraction of it.
        near_full_fraction: float = 0.7,
        near_edge_fraction: float = 0.96,
        # Divide the repaint's low-frequency shading out (same operation as the
        # reference patches), so the client's sun lights it like everything else.
        near_delight: bool = True,
        # Include the projected panorama in the starting image. Inside the plate
        # the projection is a radial smear, so the start is blurred to colour only
        # (near_init_blur_m) and the repaint invents the structure; without the
        # panorama the start is the tiles and the macro map, which are darker and
        # know nothing of the near meadow.
        near_init_panorama: bool = True,
        # Gaussian blur of the starting image, in metres of ground: wide enough to
        # dissolve the projection's streaks (0 keeps every pixel).
        near_init_blur_m: float = 0.6,
        # Gaussian noise (fraction of full scale) added to the blurred start. A
        # blurred photograph is in-distribution and the model returns it blurred
        # at any strength below ~0.95; grain over it is not, and the model
        # replaces the grain with ground while keeping the colour under it.
        near_init_noise: float = 0.15,
        # After the repaint, the start's low frequencies (the same blur) are put
        # back under the generated detail at this strength: 1 keeps the bake's
        # colour layout exactly (snow patch, bare soil, the sunlit side), 0
        # keeps the model's own.
        near_layout_strength: float = 0.9,
        # Classifier-free guidance of the repaint; lower than the tiles' 3.5 keeps
        # FLUX.1-dev from its dramatic drone-shot look (boulders, long shadows).
        near_guidance_scale: float = 2.5,
        # Make the plate wrap: its edges are repainted to meet (a band of this
        # fraction of the plate, rolled to the middle, never touching the ground
        # under the camera) and every later step treats it as a torus. With an
        # odd tile factor the shader already repeats it every plate width, so a
        # seamless plate can carry the ground beyond its disc too. 0 disables.
        near_seam_band: float = 0.2,
        near_seam_strength: float = 0.65,
        # Replace the start image within this radius of the camera by the ring
        # just outside it: straight down is the panorama's outpainted nadir, a
        # grey blob the repaint turns into a boulder under the player's feet.
        near_nadir_fill_m: float = 2.0,
        # Paint this many candidates (consecutive seeds) and keep the one whose
        # texture is least arranged in rings around the camera (near_ground.ring_score).
        near_candidates: int = 3,
        # Packed PBR detail per tiled layer (util.material_maps.terrain_layer_pbr):
        # normal from the tile's micro-height, cavity occlusion, smoothness. The
        # panorama layer has none (its relief is the mesh's own).
        pbr_maps: bool = True,
        pbr_normal_strength: float = 1.5,
        pbr_cavity_strength: float = 0.5,
    ):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        self.near_plate_m = float(near_plate_m)
        self.near_plate_px = int(near_plate_px)
        self.near_strength = float(near_strength)
        self.near_detail_strength = float(near_detail_strength)
        self.near_full_fraction = float(near_full_fraction)
        self.near_edge_fraction = float(near_edge_fraction)
        self.near_delight = bool(near_delight)
        self.near_init_panorama = bool(near_init_panorama)
        self.near_init_blur_m = float(near_init_blur_m)
        self.near_init_noise = float(near_init_noise)
        self.near_layout_strength = float(near_layout_strength)
        self.near_guidance_scale = float(near_guidance_scale)
        self.near_seam_band = float(near_seam_band)
        self.near_seam_strength = float(near_seam_strength)
        self.near_nadir_fill_m = float(near_nadir_fill_m)
        self.near_candidates = max(1, int(near_candidates))
        self.pbr_maps = bool(pbr_maps)
        self.pbr_normal_strength = float(pbr_normal_strength)
        self.pbr_cavity_strength = float(pbr_cavity_strength)
        self.tile_source = str(tile_source).lower()
        self.macro_angular_sigma_deg = float(macro_angular_sigma_deg)
        # bake_projected_colour's validity gates: a panorama pixel describes a texel
        # only if it covers at most macro_max_texel_m of ground along the ray and the
        # panorama's depth there agrees with the texel's distance within this fraction.
        # "offset": make_tileable cross-fade; "flux": repaint the seam cross with FLUX.
        self.tile_seam_fix = str(tile_seam_fix)
        self.macro_max_texel_m = float(macro_max_texel_m)
        self.macro_depth_tolerance = float(macro_depth_tolerance)
        # Tighter on the near side (see pattern_texture.bake_projected_colour).
        self.macro_depth_near_tolerance = float(macro_depth_near_tolerance)
        self.macro_photo_cone_only = bool(macro_photo_cone_only)
        self.patch_tile_types = frozenset(
            patch_tile_types if patch_tile_types is not None else ["ground", "terrain", "road", "trail"]
        )
        self.stochastic_tiling = bool(stochastic_tiling)
        self.macro_map_size = int(macro_map_size)
        self.macro_blur_texels = float(macro_blur_texels)
        self.macro_strength = float(macro_strength)
        # The macro map is the photograph's colour, and on a meadow that is the
        # grass's green; multiplied into a soil tile it made the floor green moss.
        # Over VEGETATION cells the macro colour keeps this fraction of its chroma
        # (1 = the photograph's, 0 = its luminance only), so the soil stays soil
        # and the standing grass carries the green.
        self.macro_vegetation_chroma = float(macro_vegetation_chroma)
        self.reference_max_distance_m = float(reference_max_distance_m)
        # When nothing of a region lies within reference_max_distance_m, a reference
        # crop may still come from farther pixels, but only ones whose ground
        # footprint is at most this (see _extract_reference_patches); 0 = any.
        self.reference_max_footprint_m = float(reference_max_footprint_m)
        self.panorama_max_texel_m = float(panorama_max_texel_m)
        # A texel whose panorama pixel was measured nearer than this fraction of
        # the texel's own distance is looking at something in front of its ground
        # (see _panorama_visibility_weight); 0 disables. Off by default: on the
        # Rainier capture the calibrated depth within 60 m reads about HALF the
        # texel distance on bare terrain (median ratio 0.54), so any threshold that
        # catches a wall on Paris (ratios 0.9-1.3 there) strips the whole meadow.
        self.panorama_occluder_depth_ratio = float(panorama_occluder_depth_ratio)
        # Within this radius the water gate survives the far-ring restoration
        # (see _panorama_visibility_weight).
        self.panorama_water_hard_radius_m = float(panorama_water_hard_radius_m)
        self.panorama_far_ring_radius_m = float(panorama_far_ring_radius_m)
        self.panorama_far_ring_feather_m = float(panorama_far_ring_feather_m)
        self.panorama_cone_far_start_m = float(panorama_cone_far_start_m)
        self.panorama_cone_far_full_m = float(panorama_cone_far_full_m)
        self.delight_panorama_layer = bool(delight_panorama_layer)
        self.snow_lift = float(snow_lift)
        self.snow_lift_chroma = float(snow_lift_chroma)
        self.environment_delight_strength = float(environment_delight_strength)
        self.tile_size = tile_size
        self.blend_map_size = blend_map_size
        self.blend_sigma = blend_sigma
        self.min_region_fraction = min_region_fraction
        self.inpainting_type = InPaintingType[inpainting_type]
        self.num_inference_steps = num_inference_steps
        self.guidance_scale = guidance_scale
        self.seam_width_fraction = seam_width_fraction
        self.seam_dilation_px = seam_dilation_px
        self.seam_fix_context_px = seam_fix_context_px
        self.seam_fix_max_size = seam_fix_max_size
        self.seam_fix_feather_px = seam_fix_feather_px
        self.outpaint_border_fraction = outpaint_border_fraction
        self.use_panorama_layer = use_panorama_layer
        self.panorama_blend_power = panorama_blend_power
        self.nadir_cutoff_deg = nadir_cutoff_deg
        self.nadir_fade_deg = nadir_fade_deg
        self.panorama_upright_gate = panorama_upright_gate
        self.panorama_upright_feather_frac = panorama_upright_feather_frac
        self.panorama_upright_full_radius_m = panorama_upright_full_radius_m
        self.panorama_upright_falloff_radius_m = panorama_upright_falloff_radius_m
        self.horizon_fade_deg = horizon_fade_deg
        self.panorama_layer_max_resolution = panorama_layer_max_resolution
        self.panorama_inlay_max_width = int(panorama_inlay_max_width)
        self.wrap_seam_band_px = int(wrap_seam_band_px)
        # UV tiling factor for synthetic region tiles (panorama layer always uses 1.0).
        # At 50× over a 200 m grid one tile covers 4 m → ~0.4 cm/texel at 1024 px.
        self.synthetic_tile_factor = synthetic_tile_factor
        # Metres one synthetic tile covers on the ground. The repeat count is the
        # grid's size over this, so a 400 m grid (Paris, Shark Fin -- see Panorama
        # Depth Calibration's adaptive_grid) tiles at the same ground scale as a
        # 200 m one instead of stretching every tile twofold. 0 falls back to the
        # fixed synthetic_tile_factor.
        self.synthetic_tile_world_m = float(synthetic_tile_world_m)
        self.use_photo_reference = use_photo_reference
        self.use_point_cloud_unwarp = use_point_cloud_unwarp
        self.describe_material = describe_material
        self.num_reference_patches = num_reference_patches
        self.reference_patch_fraction = reference_patch_fraction
        self.use_intrinsic_delighting = use_intrinsic_delighting
        # See pipeline.intrinsic_images.image_intrinsics.ImageIntrinsics.BACKENDS.
        self.intrinsic_backend = str(intrinsic_backend)
        self.intrinsic_delight_strength = intrinsic_delight_strength
        self.intrinsic_resolution = intrinsic_resolution
        self.intrinsic_agg_num = intrinsic_agg_num
        self.use_patch_supersampling = use_patch_supersampling
        self.pass1_inpainting_type = pass1_inpainting_type
        self.mask_feather_px = mask_feather_px
        self.reference_strength = reference_strength
        self.understorey_types = frozenset(
            str(t).lower() for t in (understorey_types if understorey_types is not None else ["vegetation"])
        )
        self.understorey_strength = float(understorey_strength)
        self.color_transfer_strength = color_transfer_strength
        self.lora_scale = lora_scale
        self.use_lora = use_lora
        self.material_tiles = str(material_tiles)
        self.material_lora_scale = float(material_lora_scale)
        self.material_steps = int(material_steps)
        self.material_guidance = float(material_guidance)
        self.debug_save_steps = debug_save_steps
        self.use_pattern_texture = use_pattern_texture
        self.pattern_certainty_threshold = pattern_certainty_threshold
        self.pattern_reference_patch_size = pattern_reference_patch_size
        self.pattern_num_reference_patches = pattern_num_reference_patches
        self.pattern_sample_res = pattern_sample_res
        self.pattern_border_width_frac = pattern_border_width_frac
        self.pattern_feather_band_px = pattern_feather_band_px
        self.pattern_feather_sigma_px = pattern_feather_sigma_px
        self.pattern_min_coverage_fraction = pattern_min_coverage_fraction
        self.pattern_canvas_size = pattern_canvas_size


class TerrainTextureGenerationStage(PipelineStage):
    """
    Generates high-quality tileable region textures and packages them as a SplatMaterial.

    For each ground region type present in the REGION_MAP (above min_region_fraction):
      1. If a real photo is available (PANORAMA_TERRAIN + PANORAMA_REGION_TYPE_MAP_TERRAIN),
         crop num_reference_patches squares directly from the most solid,
         mutually distant locations of that region in the panorama's own
         pixels (_extract_reference_patches), reprojected to a perspective
         (rectilinear) view via Panorama.perspective_crop to remove
         equirectangular distortion — no top-down/orthographic reprojection,
         which produced radial/pinwheel artefacts near the camera. Each patch
         is one real, contiguous location — coherent lighting/exposure,
         genuine continuous texture — unlike stitching many small patches
         from potentially very different lighting conditions within the same
         region label, which produces a hard-seamed, visibly patchy mosaic;
         using several well-separated patches instead of just one also gives
         later steps more than one real colour/lighting anchor to match
         against.
      1b. If use_intrinsic_delighting, each patch is run through
         IntrinsicDiffusion (_delight_patch) and its RGB swapped for the
         model's predicted albedo — the raw photo patch's own baked-in sun/
         shadow/exposure would otherwise get stamped across the whole tile at
         synthetic_tile_factor repeats, which doesn't tile and fights the
         target tile's own flat-overcast prompt.
      2. Pass 1 (_pass1_extend_patch): tile those crops edge to edge across a
         grid that fills the tile's whole interior (_build_reference_canvas)
         — 1 patch fills it entirely, more are tiled with no gaps — leaving
         only a thin outpaint_border_fraction ring around the four edges for
         Pass 1 to actually generate. This is a genuine, bounded outpaint of
         real photo content past its own edge, not extrapolating most of the
         tile from a small inset patch. By default LaMa (classical texture-
         completion, no prompt/LoRA/hallucination — it propagates the
         patches' own real texture into that ring), or plain FLUX img2img
         with the LoRA disabled. A region with no pixels at all falls back
         to plain text generation.
      3. Pass 2: FLUX + FLUX_SEAMLESS_TEXTURE LoRA repaints the *entire* Pass-1
         tile again (full mask, moderate reference_strength) — including the
         original patch regions, not hard-preserved — pushing toward genuine
         tileability and the photorealistic macro finish. Sharpen/contrast-
         boost recovers detail softened by inpainting, and colour statistics
         nudge back toward the Pass-1 tile. Seam fix (circular-shift +
         crop/downscale/inpaint/upscale-back per seam arm, see _seam_fix) runs
         last, against this final sharpened/colour-graded tile, rather than
         in the middle where later passes could re-disturb it. A local
         micro-height map derived from the tile's own high-frequency detail
         is packed into its alpha channel (_pack_local_height_channel) so the
         terrain shader can do height-biased blending between layers instead
         of a flat linear cross-fade.

    SplatMaterial.from_region_map handles weight computation, normalisation, and
    RGBA blend map packing.  The first layer tile is also written to TERRAIN_TEXTURE
    so the terrain mesh can embed a preview in the GLB (with alpha stripped —
    see TerrainMeshGenerator.generate — since that channel holds height, not opacity).

    Reads:
      ContextKey.REGION_MAP              — top-down region type grid (optional)
      ContextKey.PANORAMA_TERRAIN        — real photo, source for the reference crop (optional)
      ContextKey.PANORAMA_REGION_TYPE_MAP_TERRAIN — panorama-space per-pixel region type,
                                            classified from the same panorama_terrain (not the
                                            original-panorama PANORAMA_REGION_TYPE_MAP), source
                                            for picking reference crop locations (optional)
      ContextKey.PANORAMA_DEPTH          — panorama-aligned depth, used to flatten each
                                            reference crop from its own real 3D points
                                            (optional; falls back to perspective_crop only)
      ContextKey.PANORAMA_FOREGROUND_MASK — ObjectClear's dilated foreground-removal mask;
                                            excluded from reference-crop candidates so fabricated
                                            fill in PANORAMA_TERRAIN is never picked as a "real"
                                            texture source (optional)
      ContextKey.HEIGHT_MAP              — for the panorama blend layer's visibility ramp (optional)
      ContextKey.INPUT_CAPTION           — scene caption for prompt context (optional)

    Writes:
      ContextKey.TERRAIN_MATERIAL — SplatMaterial (tiles + blend maps)
      ContextKey.TERRAIN_TEXTURE  — first layer tile (GLB preview only)
    """

    @classmethod
    def config_class(cls) -> type[TerrainTextureGenerationConfiguration]:
        return TerrainTextureGenerationConfiguration

    def __init__(self, config: TerrainTextureGenerationConfiguration) -> None:
        super().__init__(config)
        self._inpainter: Optional[InPainting] = None
        self._lama_inpainter: Optional[InPainting] = None
        self._captioner: Optional[ImageCaptioning] = None
        self._intrinsics: Optional[ImageIntrinsics] = None
        self._samp: Optional[ImageSupersampling] = None

    def _init_inpainter(self) -> None:
        if self._inpainter is None:
            cfg: TerrainTextureGenerationConfiguration = self.config
            inpaint_device, inpaint_dtype = preferred_device(DeviceStrategy.MEMORY)
            self._inpainter = InPainting(
                inpaint_device, inpaint_dtype, cfg.inpainting_type,
                lora_type=PanoramaLoraType.FLUX_SEAMLESS_TEXTURE if cfg.use_lora else None,
                lora_scale=cfg.lora_scale,
            )

    def _init_lama_inpainter(self) -> None:
        """Lazily load LaMa for Pass 1 (real-texture extension) — only if actually used."""
        if self._lama_inpainter is None:
            device, dtype = preferred_device(DeviceStrategy.MEMORY)
            self._lama_inpainter = InPainting(device, dtype, InPaintingType.LAMA)

    def _init_captioner(self) -> None:
        """Lazily load Florence-2 for material captioning — only if actually used."""
        if self._captioner is None:
            device, _ = preferred_device(DeviceStrategy.MEMORY)
            self._captioner = ImageCaptioning(device, model=CaptioningModel.FLORENCE2)

    def _init_intrinsics(self) -> None:
        """Lazily load IntrinsicDiffusion for reference-patch delighting — only if actually used."""
        if self._intrinsics is None:
            device, _ = preferred_device(DeviceStrategy.MEMORY)
            self._intrinsics = ImageIntrinsics(device, backend=self.config.intrinsic_backend)

    def _init_supersampler(self) -> None:
        """Lazily load Swin2SR for reference-patch supersampling — only if actually used."""
        if self._samp is None:
            device, _ = preferred_device(DeviceStrategy.MEMORY)
            self._samp = ImageSupersampling(device)

    # Each secondary helper below (LaMa, Florence-2, IntrinsicDiffusion, Swin2SR) is only
    # needed for one narrow step per region, sequentially -- unlike self._inpainter (the
    # Pass 2/seam-fix FLUX+LoRA pipeline), which is genuinely needed for every region and
    # stays loaded for the whole run. Closing each of these the moment its step finishes,
    # instead of caching it for the rest of the run like self._inpainter, keeps at most one
    # of them resident in memory alongside the always-loaded FLUX pipeline rather than all
    # four accumulating on top of it across the region loop -- the latter is what has caused
    # OOMs in the past. The _init_* methods above make re-creating one on the next region (or
    # the next call to _generate_tileable_tile_high_fidelity) a no-op cost beyond the reload
    # itself.

    def _close_lama_inpainter(self) -> None:
        if self._lama_inpainter is not None:
            self._lama_inpainter.close()
            self._lama_inpainter = None

    def _close_captioner(self) -> None:
        if self._captioner is not None:
            self._captioner.close()
            self._captioner = None

    def _close_intrinsics(self) -> None:
        if self._intrinsics is not None:
            self._intrinsics.close()
            self._intrinsics = None

    def _close_supersampler(self) -> None:
        if self._samp is not None:
            self._samp.close()
            self._samp = None

    def run(self, context: PipelineContext) -> PipelineContext:
        cfg: TerrainTextureGenerationConfiguration = self.config
        caption = context.input_object(ContextKey.INPUT_CAPTION)
        # A painted picture keeps its paint (docs/agentic-scene-graph-plan.md section 9): its
        # light is the painter's, so nothing is delit; the repeating tiles stay the ones cut
        # from the picture, brushwork and all, instead of photographic swatches; and what
        # FLUX is asked for is paint.
        from pipeline.panorama.surround import is_painted
        self._painted = is_painted(context.input_object(ContextKey.SCENE_PLAN), str(caption or ""))
        if self._painted:
            import copy
            cfg = copy.copy(cfg)
            cfg.use_intrinsic_delighting = False
            cfg.material_tiles = "photo"
            self.config = cfg
            self.log_info("The picture is a painting: no delighting, tiles cut from the picture, painted prompts")

        # Determine which region types to generate tiles for
        region_map_depth = context.input_depth(ContextKey.REGION_MAP)
        present_types = self._present_region_types(
            region_map_depth, cfg.min_region_fraction,
        )
        self.log_info(f"Terrain regions: {[rt.label for rt in present_types]}")

        task = self.create_progress(len(present_types) * 2 + 1, "Terrain Texture Generation…")

        self._init_inpainter()

        reference = self._bake_reference(context, cfg) if cfg.use_photo_reference else None
        pattern_ctx = self._pattern_texture_context(context, cfg) if cfg.use_pattern_texture else None

        # Real-content base layer for every region type's pattern texture,
        # computed once and shared (doesn't depend on region_val) -- see
        # bake_real_layer_from_mesh's own docstring for why this projects
        # from the terrain mesh's own (already correct, cached-preferring)
        # per-vertex panorama UV instead of re-deriving position/height from
        # a synthetic top-down world grid. `reference`'s panorama is the same
        # PANORAMA_TERRAIN TerrainMeshStage built panorama_uv against (see
        # that stage's own SemanticKey.PANORAMA resolution), so this stays in
        # the same coordinate space pattern_ctx["panorama_uv"] was computed in.
        real_everywhere = None
        if pattern_ctx is not None and reference is not None:
            real_everywhere = bake_real_layer_from_mesh(
                pattern_ctx["vertices"], pattern_ctx["faces"], pattern_ctx["panorama_uv"],
                reference[0], cfg.pattern_canvas_size, pattern_ctx["half"], pattern_ctx["half"],
            )

        tiles: dict[str, PIL.Image.Image] = {}
        tile_factors: dict[str, float] = {}
        try:
            for idx, rt in enumerate(present_types):
                pattern_layer = None
                if pattern_ctx is not None and reference is not None:
                    panorama, type_map, depth_arr, exclude_mask = reference
                    ref_patches = self._extract_reference_patches(
                        panorama, type_map, int(rt),
                        patch_size=cfg.pattern_reference_patch_size,
                        num_patches=cfg.pattern_num_reference_patches,
                        depth=depth_arr if cfg.use_point_cloud_unwarp else None,
                        exclude_mask=exclude_mask,
                        max_distance_m=cfg.reference_max_distance_m,
                    )
                    if ref_patches:
                        pattern_layer = self._synthesize_pattern_layer(
                            pattern_ctx, real_everywhere, int(rt), ref_patches, cfg, seed_offset=idx,
                        )

                if pattern_layer is not None:
                    tiles[rt.label] = pattern_layer
                    tile_factors[rt.label] = 1.0  # one-shot world-space bake, not a repeating tile
                    self.log_info(f"Generated {rt.label} layer via real-material pattern texturing")
                    self.advance_progress(task)
                    self.advance_progress(task)
                    continue

                if cfg.tile_source == "patch" and reference is not None and rt.label in cfg.patch_tile_types:
                    panorama, type_map, depth_arr, exclude_mask = reference
                    patch_tile = self._patch_tile(
                        panorama, type_map, int(rt),
                        depth_arr if cfg.use_point_cloud_unwarp else None, exclude_mask, cfg, rt.label,
                    )
                    if patch_tile is not None:
                        tiles[rt.label] = patch_tile
                        tile_factors[rt.label] = cfg.synthetic_tile_factor
                        self.log_info(f"Generated {rt.label} tile from a near-field photo patch ({cfg.tile_size}px)")
                        self.advance_progress(task)
                        self.advance_progress(task)
                        continue
                    self.log_info(f"{rt.label}: no near-field patch to build a tile from; falling back to FLUX")

                # Last-resort fallback: no usable real reference for this region type
                # (or pattern texturing disabled / mesh not yet available) -- today's
                # FLUX generation path, unchanged.
                prompt = self._build_prompt(rt, caption)
                if reference is not None:
                    panorama, type_map, depth_arr, exclude_mask = reference
                    tiles[rt.label] = self._generate_tileable_tile_high_fidelity(
                        prompt, cfg, seed_offset=idx,
                        panorama=panorama,
                        type_map=type_map,
                        region_val=int(rt),
                        depth=depth_arr if cfg.use_point_cloud_unwarp else None,
                        exclude_mask=exclude_mask,
                        debug_label=rt.label,
                    )
                else:
                    tiles[rt.label] = self._generate_tileable_tile(
                        prompt, cfg, seed_offset=idx, debug_label=rt.label,
                    )
                tile_factors[rt.label] = cfg.synthetic_tile_factor
                self.log_info(
                    f"Generated {rt.label} tile ({cfg.tile_size}px, seamless"
                    f"{', photo-referenced (largest-region crop)' if reference is not None else ''})"
                )
                self.advance_progress(task)
                self.advance_progress(task)
        finally:
            self._inpainter.close()
            self._inpainter = None
            # Safety net -- each of these is normally already closed right after its one
            # narrow use per region (see the _close_* helpers), not held for the whole loop.
            self._close_lama_inpainter()
            self._close_intrinsics()
            self._close_supersampler()
            self._close_captioner()

        if cfg.material_tiles == "generated":
            tiles, wall = self._generated_material_tiles(context, cfg, tiles, tile_factors)
        else:
            wall = None
        material = self._build_material(context, cfg, present_types, tiles, region_map_depth, tile_factors)
        material.wall_tile = wall
        # After the Fill pipeline is closed: the plate loads FLUX.1-dev, a second
        # 24 GB pipeline that must not sit beside the first.
        material = self._near_ground_layer(context, cfg, material)
        if cfg.pbr_maps:
            self._add_pbr_maps(material, cfg)

        context.add_splat_material(ContextKey.TERRAIN_MATERIAL, material)

        # Embed first tile in TERRAIN_TEXTURE so the mesh GLB has a preview texture
        if material.layers:
            context.add_image(ContextKey.TERRAIN_TEXTURE, Image(material.layers[0].tile))

        if self.temp is not None:
            material.save(self.temp / "splat_material")
            self._save_debug(material, self.temp / "splat_material")

        self.log_info(
            f"SplatMaterial: {material.layer_count} layer(s), "
            f"{len(material.blend_maps)} blend map(s) at {cfg.blend_map_size}px"
        )

        self._texture_formations(context, cfg)

        self.advance_progress(task)
        self.finish_progress(task)
        return context

    def _kept_lawn(self, context: PipelineContext) -> bool:
        """The Scene Plan calls the ground a kept lawn (ScenePlan.kept_lawn). Remembered for
        the macro colour map, which has no context."""
        try:
            from pipeline.scene_plan import ScenePlan
            plan = ScenePlan.from_context(context)
            self._lawn = bool(plan is not None and plan.kept_lawn())
        except Exception:  # noqa: BLE001
            self._lawn = False
        return self._lawn

    def _generated_material_tiles(self, context: PipelineContext, cfg, tiles: dict, tile_factors: dict):
        """Each repeating tile regenerated as a sharp material swatch in its photographed
        colour (pipeline/terrain/material_tiles.py), and the steep faces' wall material.
        A layer that fails keeps its tile."""
        from pipeline.terrain.material_tiles import flux_generator, material_tile, wall_tile
        caption = context.input_object(ContextKey.INPUT_CAPTION)
        lawn = self._kept_lawn(context)
        generate, close = flux_generator(None, None, lora_scale=cfg.material_lora_scale,
                                         steps=cfg.material_steps, guidance=cfg.material_guidance, log=self.log_info)
        out = dict(tiles)
        wall = None
        try:
            for k, (label, tile) in enumerate(tiles.items()):
                if abs(float(tile_factors.get(label, 0.0)) - 1.0) < 1e-6:
                    continue        # a one-shot world-space bake, not a repeating tile
                try:
                    # seed 8 + k: the k-th region layer (layer 1 + k of the material, after the
                    # panorama), the seeds the tiles were chosen on; cache/terrain-materials keeps them
                    t = material_tile(label, tile, caption, generate, size=cfg.tile_size, seed=8 + k, lawn=lawn)
                except Exception as exc:  # noqa: BLE001
                    self.log_warning(f"{label}: material tile not generated ({exc}); the photographed tile stays")
                    continue
                if t is None:
                    continue
                out[label] = self._pack_local_height_channel(t)
                self._save_debug_step(cfg, label, "m1_material", t)
                self.log_info(f"{label}: generated material tile in the photographed colour")
            try:
                wall = wall_tile(caption, generate, size=cfg.tile_size, seed=31)
                self.log_info("wall: generated steep-face material")
            except Exception as exc:  # noqa: BLE001
                self.log_warning(f"wall material not generated ({exc}); the renderers draw a procedural wall")
        finally:
            close()
        return out, wall

    # ── Formation meshes ─────────────────────────────────────────────────────

    def _texture_formations(
        self,
        context: PipelineContext,
        cfg: "TerrainTextureGenerationConfiguration",
    ) -> None:
        """
        Bake and apply each non-primary ground component's own texture (see
        TerrainMeshStage / ContextKey.TERRAIN_FORMATIONS) directly onto its
        mesh's own UVs -- unlike the base terrain, a formation mesh has no
        separately-transmitted SplatMaterial to fall back on (confirmed
        against the Unity client: mesh/material association is name-matched
        to "terrain" specifically), so its final texture has to be baked
        into its own GLB, the same standard glTF texturing every other
        object mesh in this codebase already uses.

        A formation is, by construction, made entirely of directly-observed
        cells (component membership in
        HeightMapGenerator._label_ground_components requires real height
        data) -- essentially never the nadir hole, horizon band, or an
        occlusion gap a synthesized/library layer exists for. So this skips
        the library/assignment machinery entirely and just bakes real,
        dewarped, delit photo content (pattern_texture.bake_real_layer),
        the same operation the main terrain's own panorama layer performs.
        """
        formations = context.input_object(ContextKey.TERRAIN_FORMATIONS)
        if not formations:
            return

        panorama_terrain = context.input_panorama(ContextKey.PANORAMA_TERRAIN)
        height_map_depth = context.input_depth(ContextKey.HEIGHT_MAP)
        height_map_params = context.input_object(ContextKey.HEIGHT_MAP_PARAMS)
        if panorama_terrain is None or height_map_depth is None:
            self.log_warning("Formations present but no panorama/height map — leaving them untextured")
            return
        grid_size = (height_map_params.get("grid_size_meters") if height_map_params else None) or 100.0
        terrain_half = grid_size / 2.0

        sky_mask = context.input_sky_mask()

        # Panorama-space region typing of the same image being sampled, used to
        # keep tree-line foliage out of a rock formation's bake -- see
        # vegetation_bleed_mask for why this is done on the sampled result rather
        # than by correcting the sampling angle.
        region_type_depth = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP_TERRAIN)
        region_type_map = region_type_depth.depth if region_type_depth is not None else None

        for i, formation in enumerate(formations):
            mesh = context.mesh(formation["mesh_key"])
            if mesh is None:
                continue

            exclude_mask = None
            if region_type_map is not None:
                exclude_mask = vegetation_bleed_mask(
                    panorama_terrain, height_map_depth.depth, region_type_map, terrain_half,
                    formation["x_half"], formation["z_half"], cfg.pattern_canvas_size,
                    formation["x_center"], formation["z_center"],
                )
                if exclude_mask is None:
                    self.log_info(
                        f"  formation {formation['id']}: mostly vegetation, keeping foliage as-is"
                    )

            layer = bake_real_layer(
                panorama_terrain, height_map_depth.depth, terrain_half,
                formation["x_half"], formation["z_half"], cfg.pattern_canvas_size,
                formation["x_center"], formation["z_center"],
                sky_mask=sky_mask,
                exclude_mask=exclude_mask,
            )
            tile = PIL.Image.fromarray((layer.clip(0.0, 1.0) * 255.0).astype("uint8"), "RGB")
            if cfg.use_intrinsic_delighting:
                tile = self._delight_patch(tile, cfg)

            TerrainMeshGenerator.apply_component_texture(
                mesh, tile,
                formation["x_center"], formation["z_center"],
                formation["x_half"], formation["z_half"],
            )
            context.add_mesh(formation["mesh_key"], mesh)

            self.log_info(f"Textured formation {formation['id']} ({formation['mesh_key']})")
            if self.temp is not None:
                tile.save(self.temp / f"terrain_formation_{formation['id']}_texture.png")

        self._close_intrinsics()

    # ── Material construction ─────────────────────────────────────────────────

    def _build_material(
        self,
        context: PipelineContext,
        cfg: "TerrainTextureGenerationConfiguration",
        present_types: list[RegionType],
        tiles: dict[str, PIL.Image.Image],
        region_map_depth,
        tile_factors: Optional[dict[str, float]] = None,
    ) -> SplatMaterial:
        """
        Assemble the SplatMaterial with an optional panorama layer prepended.

        When PANORAMA_TERRAIN and HEIGHT_MAP are both available and
        use_panorama_layer is True, the real (unbaked, equirect) panorama is
        inserted as layer 0 with a viewing-latitude visibility blend weight
        (see _panorama_visibility_weight) that keeps it dominant across
        almost the whole terrain. The synthetic region layer weights are
        scaled by (1 − panorama_weight) so all weights sum to 1 everywhere.

        tile_factors: per-label UV tiling factor override. A pattern-texture
        layer (see _synthesize_pattern_layer) is a one-shot world-space bake
        covering the whole terrain, not a small repeating tile, so it needs
        tile_factor=1.0 like the panorama layer; a FLUX-generated layer keeps
        cfg.synthetic_tile_factor. Falls back to cfg.synthetic_tile_factor
        for any label not present (e.g. if called by older/other code).
        """
        tile_factors = tile_factors or {}
        # ── Compute raw synthetic region weights ──────────────────────────────
        sigma_px = max(4.0, cfg.blend_sigma * cfg.blend_map_size)
        synth_weight_maps: dict[str, np.ndarray] = {}

        if region_map_depth is not None:
            rm = region_map_depth.depth
            for rt in present_types:
                if rt.label not in tiles:
                    continue
                mask = zoom(
                    (rm == int(rt)).astype(np.float32),
                    (cfg.blend_map_size / rm.shape[0], cfg.blend_map_size / rm.shape[1]),
                    order=1,
                )
                synth_weight_maps[rt.label] = gaussian_filter(mask, sigma=sigma_px)

        if not synth_weight_maps and tiles:
            # Fallback: uniform cover with the first available tile
            label = next(iter(tiles))
            synth_weight_maps[label] = np.ones((cfg.blend_map_size, cfg.blend_map_size), dtype=np.float32)

        # Normalise synthetic weights so they sum to 1
        synth_total = sum(synth_weight_maps.values()) + 1e-6
        for label in synth_weight_maps:
            synth_weight_maps[label] = synth_weight_maps[label] / synth_total

        self._publish_delit_environment(context, cfg)

        # ── Panorama layer ────────────────────────────────────────────────────
        panorama_terrain = context.input_panorama(ContextKey.PANORAMA_TERRAIN) if cfg.use_panorama_layer else None
        if panorama_terrain is not None:
            # Real ground colour where the removal mask ate the ground rather
            # than an occluder -- see _ground_colour_panorama.
            panorama_terrain = self._ground_colour_panorama(context, panorama_terrain)
        height_map_depth = context.input_depth(ContextKey.HEIGHT_MAP)
        height_map_params = context.input_object(ContextKey.HEIGHT_MAP_PARAMS)
        observed_depth = context.input_depth(ContextKey.HEIGHT_MAP_OBSERVED_MASK)

        if panorama_terrain is not None and height_map_depth is not None:
            grid_size = (height_map_params.get("grid_size_meters") if height_map_params else None) or 100.0
            half = grid_size / 2.0
            if cfg.synthetic_tile_world_m > 0:
                synth_factor = float(grid_size) / cfg.synthetic_tile_world_m
                tile_factors = {
                    k: (synth_factor if abs(float(v) - cfg.synthetic_tile_factor) < 1e-6 else v)
                    for k, v in tile_factors.items()
                }
                if abs(synth_factor - cfg.synthetic_tile_factor) > 1e-6:
                    self.log_info(
                        f"Synthetic tiles repeat {synth_factor:.0f}x across the {grid_size:.0f} m grid "
                        f"({cfg.synthetic_tile_world_m:.0f} m per tile), not the configured {cfg.synthetic_tile_factor:.0f}x"
                    )
            else:
                synth_factor = cfg.synthetic_tile_factor

            pano_tile = self._panorama_tile(
                panorama_terrain, cfg.panorama_layer_max_resolution,
                band_px=cfg.wrap_seam_band_px, log_fn=self.log_info,
            )
            pano_tile = self._inlay_photo(context, pano_tile, cfg)
            snow_types = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP)
            pano_tile = self._delight_panorama_tile(
                pano_tile, cfg,
                snow_mask=(np.asarray(snow_types.depth).astype(np.int64) == int(RegionType.SNOW)) if snow_types is not None else None,
            )
            # The ORIGINAL-photo typing, not the terrain-scoped one, because this has
            # to describe the pixels this layer actually paints. _ground_colour_panorama
            # above puts the original photograph's pixels back wherever foreground
            # removal ate the ground -- which in a ground-level capture is the entire
            # near field -- so the tile carries the real, upright wildflower meadow even
            # though the terrain panorama has fabricated gravel there and types it
            # GROUND. Asking the terrain pass gives 100% "ground" across the whole 0-5 m
            # disc and gates nothing; asking the original pass gives 1%, which is the
            # truth about what is being painted.
            upright_region_depth = (
                context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP)
                if cfg.panorama_upright_gate else None
            )
            if cfg.panorama_upright_gate and upright_region_depth is None:
                self.log_warning(
                    "panorama_upright_gate is on but PANORAMA_REGION_TYPE_MAP "
                    "is not in context — the panorama layer will keep painting upright "
                    "vegetation onto the ground plane"
                )
            pano_depth_for_gate = (
                context.input_depth(ContextKey.PANORAMA_DEPTH) if cfg.panorama_occluder_depth_ratio > 0.0 else None
            )
            from util.captured_cone import captured_cone_from_context
            pano_cone = captured_cone_from_context(context, panorama_terrain.width, panorama_terrain.height)
            pano_weight = self._panorama_visibility_weight(
                height_map_depth.depth, half, cfg.blend_map_size, cfg.panorama_blend_power,
                nadir_cutoff_deg=cfg.nadir_cutoff_deg,
                nadir_fade_deg=cfg.nadir_fade_deg,
                horizon_fade_deg=cfg.horizon_fade_deg,
                region_type_map=(
                    upright_region_depth.depth if upright_region_depth is not None else None
                ),
                upright_feather_frac=cfg.panorama_upright_feather_frac,
                upright_full_radius_m=cfg.panorama_upright_full_radius_m,
                upright_falloff_radius_m=cfg.panorama_upright_falloff_radius_m,
                max_texel_m=cfg.panorama_max_texel_m,
                pano_rows=panorama_terrain.height,
                observed_mask=(observed_depth.depth if observed_depth is not None else None),
                far_ring_radius_m=cfg.panorama_far_ring_radius_m,
                far_ring_feather_m=cfg.panorama_far_ring_feather_m,
                pano_depth=(pano_depth_for_gate.depth if pano_depth_for_gate is not None else None),
                occluder_depth_ratio=cfg.panorama_occluder_depth_ratio,
                water_hard_radius_m=cfg.panorama_water_hard_radius_m,
                cone=pano_cone,
                cone_far_start_m=cfg.panorama_cone_far_start_m,
                cone_far_full_m=cfg.panorama_cone_far_full_m,
            )
            # Land the river course made of outpainted water: the panorama there shows
            # the water the outpainter drew, at any distance, so the layer stays off it
            # and the land wears its own region's tiles like the ground beside it.
            conv_depth = context.input_depth("terrain_plan_converted")
            if conv_depth is not None:
                conv = np.asarray(conv_depth.depth, dtype=np.float32)
                conv = zoom(conv, (cfg.blend_map_size / conv.shape[0], cfg.blend_map_size / conv.shape[1]), order=1)
                off = np.clip(gaussian_filter(conv, sigma=1.0) * 1.5, 0.0, 1.0).astype(np.float32)
                if off.any():
                    pano_weight = (pano_weight * (1.0 - off)).astype(np.float32)
                    self.log_info(f"Panorama layer: off {(off > 0.5).mean() * 100:.1f}% of the map "
                                  "(land the river course made of outpainted water)")
            # Water the object removal painted over land: a boat moored against a quay
            # is removed with the quay behind it, and the fill is water to the top of
            # the wall, which the terrain pass types as the ground around it (see
            # _removal_water). The layer would lay that water flat on the bank.
            gate = self._land_showing_water(context, height_map_depth.depth, half, cfg.blend_map_size,
                                            panorama_terrain.width, panorama_terrain.height)
            if gate is not None and gate.any():
                off = np.clip(gaussian_filter(gate.astype(np.float32), sigma=1.0) * 1.5, 0.0, 1.0).astype(np.float32)
                pano_weight = (pano_weight * (1.0 - off)).astype(np.float32)
                self.log_info(f"Panorama layer: off {(off > 0.5).mean() * 100:.2f}% of the map (land whose pixel is "
                              "the water an object removal painted over it)")
            self.log_info(
                f"Panorama layer: mean weight {pano_weight.mean():.2f}, "
                f"coverage {(pano_weight > 0.1).mean() * 100:.0f}%"
            )

            # Scale synthetic weights by (1 − panorama_weight)
            synth_scale = (1.0 - pano_weight).clip(0.0, 1.0)
            weight_maps: dict[str, np.ndarray] = {"panorama": pano_weight}
            for label, sw in synth_weight_maps.items():
                weight_maps[label] = sw * synth_scale

            layers = [SplatLayer(name="panorama", tile=pano_tile, tile_factor=1.0, equirect=True, smoothness=0.1)]
            layers += [
                SplatLayer(
                    name=rt.label,
                    tile=tiles[rt.label],
                    tile_factor=tile_factors.get(rt.label, synth_factor),
                    smoothness=_LAYER_SMOOTHNESS.get(rt, 0.1),
                    # A world-space bake (tile_factor 1) must not be re-offset.
                    stochastic=cfg.stochastic_tiling and tile_factors.get(rt.label, synth_factor) > 1.0,
                )
                for rt in present_types if rt.label in tiles
            ]
            macro, macro_mean = self._macro_map(panorama_terrain, height_map_depth.depth, half, cfg, context)
        else:
            weight_maps = synth_weight_maps
            layers = [
                SplatLayer(
                    name=rt.label,
                    tile=tiles[rt.label],
                    tile_factor=tile_factors.get(rt.label, synth_factor),
                    smoothness=_LAYER_SMOOTHNESS.get(rt, 0.1),
                    stochastic=cfg.stochastic_tiling and tile_factors.get(rt.label, synth_factor) > 1.0,
                )
                for rt in present_types if rt.label in tiles
            ]
            macro, macro_mean = None, None

        if not layers:
            label, tile = next(iter(tiles.items()))
            return SplatMaterial.from_single_layer(label, tile, cfg.blend_map_size)

        material = SplatMaterial.from_weight_maps(layers=layers, weight_maps=weight_maps)
        if macro is not None:
            material.macro = macro
            material.macro_mean = macro_mean
            material.macro_strength = cfg.macro_strength
        return material

    def _add_pbr_maps(self, material: SplatMaterial, cfg: "TerrainTextureGenerationConfiguration") -> None:
        """Packed normal/occlusion/smoothness for every tiled layer, in place.
        Tiles and the near plate are seamless, so every filter wraps."""
        from util.material_maps import terrain_layer_pbr
        for layer in material.layers:
            if layer.equirect:
                continue
            layer.pbr = terrain_layer_pbr(
                layer.tile, layer.smoothness, normal_strength=cfg.pbr_normal_strength,
                cavity_strength=cfg.pbr_cavity_strength, wrap=True,
            )
            arr = np.asarray(layer.pbr, dtype=np.float32) / 255.0
            self.log_info(
                f"PBR maps for layer '{layer.name}': mean occlusion {arr[..., 2].mean():.2f}, "
                f"smoothness {arr[..., 3].mean():.2f}"
            )
            if self.temp is not None:
                layer.pbr.save(self.temp / f"pbr_{layer.name}.png")

    def _near_ground_layer(
        self,
        context: PipelineContext,
        cfg: "TerrainTextureGenerationConfiguration",
        material: SplatMaterial,
    ) -> SplatMaterial:
        """The near-ground plate -- see pipeline/terrain/near_ground.py. Returns
        `material` unchanged when disabled or when the height map is missing."""
        if cfg.near_plate_m <= 0.0 or cfg.near_plate_px <= 0:
            return material
        height_map_depth = context.input_depth(ContextKey.HEIGHT_MAP)
        height_map_params = context.input_object(ContextKey.HEIGHT_MAP_PARAMS)
        if height_map_depth is None:
            self.log_info("Near-ground plate: no height map, skipped")
            return material
        if len(material.layers) >= 8:
            self.log_warning("Near-ground plate: the material already has 8 layers, skipped")
            return material
        grid_size = (height_map_params.get("grid_size_meters") if height_map_params else None) or 100.0
        half = grid_size / 2.0
        factor = plate_tile_factor(grid_size, cfg.near_plate_m)
        plate_half = grid_size / factor / 2.0
        px = cfg.near_plate_px

        # What the shader would draw there today, top-down.
        init = bake_material_window(
            material, height_map_depth.depth, half, px, plate_half, include_equirect=cfg.near_init_panorama,
        )
        init_img = PIL.Image.fromarray((init * 255.0 + 0.5).astype(np.uint8), "RGB")
        self._save_debug_step(cfg, "near", "01_init_bake", init_img)

        prompt = self._near_ground_prompt(context, half, plate_half)
        self.log_info(
            f"Near-ground plate: {2 * plate_half:.1f} m square (tile factor {factor}), {px}px "
            f"({200.0 * plate_half / px:.1f} cm/texel); prompt \"{prompt}\""
        )

        # A kept lawn (the Scene Plan says so) is made, not generated: see near_ground.turf_plate.
        turf = None
        if self._kept_lawn(context) and not getattr(self, "_painted", False):
            lawn_rgb = getattr(self, "_lawn_rgb", None)
            if lawn_rgb is None:
                lawn_rgb = tuple(float(v) for v in np.median(np.asarray(init_img, dtype=np.float32).reshape(-1, 3), axis=0))
            turf = turf_plate(px, 2.0 * plate_half, lawn_rgb, seed=cfg.seed + 101)
            self._save_debug_step(cfg, "near", "02_turf", turf)
            self.log_info(f"Near-ground plate: the ground is a kept lawn; a turf plate in the lawn's colour "
                          f"({lawn_rgb[0]:.0f}, {lawn_rgb[1]:.0f}, {lawn_rgb[2]:.0f}) replaces the generated one")
            plate = turf
            seamless = True
        if turf is None:
            base = 1024
            seed = cfg.seed + 101
            work = init_img.resize((base, base), PIL.Image.LANCZOS)
            if cfg.near_nadir_fill_m > 0.0:
                arr = np.asarray(work, dtype=np.float32)
                t = (np.arange(base) + 0.5) / base * 2.0 * plate_half - plate_half
                r = np.hypot(*np.meshgrid(t, t))
                r0 = cfg.near_nadir_fill_m
                ring = (r > r0) & (r < 2.0 * r0)
                fill = arr[ring].mean(axis=0) if ring.any() else arr.reshape(-1, 3).mean(axis=0)
                k = ((r - 0.75 * r0) / (0.5 * r0)).clip(0.0, 1.0)
                k = (k * k * (3.0 - 2.0 * k))[..., None]
                work = PIL.Image.fromarray((arr * k + fill * (1.0 - k)).clip(0, 255).astype(np.uint8), "RGB")
            sigma_px = cfg.near_init_blur_m / (2.0 * plate_half) * base if cfg.near_init_blur_m > 0.0 else 0.0
            layout = work.filter(PIL.ImageFilter.GaussianBlur(radius=sigma_px)) if sigma_px > 0 else work
            start = layout
            if cfg.near_init_noise > 0.0:
                rng = np.random.default_rng(seed)
                arr = np.asarray(layout, dtype=np.float32) / 255.0
                arr = arr + rng.normal(0.0, cfg.near_init_noise, arr.shape).astype(np.float32)
                start = PIL.Image.fromarray((arr.clip(0, 1) * 255.0 + 0.5).astype(np.uint8), "RGB")
            self._save_debug_step(cfg, "near", "01b_init_start", start)
            full_mask = PIL.Image.new("L", (base, base), 255)
            dev_device, dev_dtype = preferred_device(DeviceStrategy.MEMORY)
            painter = InPainting(dev_device, dev_dtype, InPaintingType.FLUX_DEV)
            try:
                candidates = []
                for k in range(cfg.near_candidates):
                    img = painter.inpaint(
                        input_image=start, mask_image=full_mask, temp_path=self.temp, prompt=prompt,
                        num_inference_steps=cfg.num_inference_steps, guidance_scale=cfg.near_guidance_scale,
                        strength=cfg.near_strength, seed=seed + 1000 * k,
                    ).convert("RGB")
                    # Rings around the camera weigh most; straying from the layout a little.
                    score = ring_score(img)
                    strays = layout_difference(img, start)
                    candidates.append((3.0 * max(score, 0.0) + 0.02 * strays, k, img, score, strays))
                    self._save_debug_step(cfg, "near", f"02_repaint_candidate_{k}", img)
                best_score, best_k, painted = min(candidates, key=lambda c: c[0])[:3]
                self.log_info(
                    "Near-ground plate candidates, ring score (0 = nothing arranged around the camera) "
                    "/ layout difference: "
                    + ", ".join(f"{k}: {sc:.3f} / {st:.1f}" for _, k, _, sc, st in candidates) + f" -> kept {best_k}"
                )
                self._save_debug_step(cfg, "near", "02_repaint", painted)
                if cfg.near_layout_strength > 0.0 and sigma_px > 0:
                    gen = np.asarray(painted, dtype=np.float32)
                    gen_lo = np.asarray(painted.filter(PIL.ImageFilter.GaussianBlur(radius=sigma_px)), dtype=np.float32)
                    init_lo = np.asarray(layout, dtype=np.float32)
                    mixed = gen + cfg.near_layout_strength * (init_lo - gen_lo)
                    painted = PIL.Image.fromarray(mixed.clip(0, 255).astype(np.uint8), "RGB")
                    self._save_debug_step(cfg, "near", "02b_layout", painted)

                seamless = cfg.near_seam_band > 0.0
                if seamless:
                    before = seam_error(painted)
                    painted = make_seamless(
                        painted,
                        lambda img, mask: painter.inpaint(
                            input_image=img, mask_image=mask, temp_path=self.temp, prompt=prompt,
                            num_inference_steps=cfg.num_inference_steps, guidance_scale=cfg.near_guidance_scale,
                            strength=cfg.near_seam_strength, seed=seed + 50,
                        ),
                        band_fraction=cfg.near_seam_band,
                    )
                    after = seam_error(painted)
                    self.log_info(
                        f"Near-ground plate made seamless: wrap-edge difference {before[0]:.1f} -> {after[0]:.1f} "
                        f"(interior neighbour difference {after[1]:.1f})"
                    )
                    self._save_debug_step(cfg, "near", "02c_seamless", painted)
                pad = base // 16

                # Up to the plate's resolution: Swin2SR where the ratio is exactly 2x,
                # LANCZOS otherwise.
                if px == 2 * base and cfg.use_patch_supersampling:
                    self._init_supersampler()
                    try:
                        def supersample(img: PIL.Image.Image) -> PIL.Image.Image:
                            return self._samp.supersample(Image(img), self.temp).image.convert("RGB")
                        plate = wrap_padded(painted, pad, supersample) if seamless else supersample(painted)
                    finally:
                        self._close_supersampler()
                    plate = plate.resize((px, px), PIL.Image.LANCZOS)
                else:
                    plate = painted.resize((px, px), PIL.Image.LANCZOS)

                if cfg.near_detail_strength > 0.0 and px > base:
                    # Detail at the plate's own texel size, nothing new: asking for
                    # "every pebble" here scattered stones across the whole plate.
                    detail_prompt = prompt + ", crisp fine texture"

                    def regenerate(x0: int, y0: int, piece: PIL.Image.Image) -> PIL.Image.Image:
                        return painter.inpaint(
                            input_image=piece, mask_image=PIL.Image.new("L", piece.size, 255),
                            temp_path=self.temp, prompt=detail_prompt,
                            num_inference_steps=cfg.num_inference_steps, guidance_scale=cfg.near_guidance_scale,
                            strength=cfg.near_detail_strength, seed=seed + 1 + (y0 * 7 + x0) // 64,
                        )

                    plate = blend_crops(px, base, base // 2, regenerate, plate, wrap=seamless)
                    self._save_debug_step(cfg, "near", "03_detail", plate)
            finally:
                painter.close()

        if turf is None and cfg.near_delight and cfg.use_intrinsic_delighting:
            if seamless:
                plate = wrap_padded(plate, px // 8, lambda img: self._delight_patch(img, cfg))
            else:
                plate = self._delight_patch(plate, cfg)
            self._close_intrinsics()
            self._save_debug_step(cfg, "near", "04_delit", plate)
        if seamless:
            edge, inner = seam_error(plate)
            self.log_info(f"Near-ground plate final wrap-edge difference {edge:.1f} (interior {inner:.1f})")

        tile = self._pack_local_height_channel(plate.convert("RGB"))
        weight = near_weight_map(cfg.blend_map_size, half, plate_half, cfg.near_full_fraction, cfg.near_edge_fraction)
        layer = SplatLayer(name="near", tile=tile, tile_factor=float(factor), smoothness=0.05,
                           stochastic=False, macro=False)
        material = with_layer(material, layer, weight)
        self.log_info(
            f"Near-ground plate added as layer {len(material.layers) - 1}: full weight within "
            f"{plate_half * cfg.near_full_fraction:.1f} m, gone at {plate_half * cfg.near_edge_fraction:.1f} m"
        )
        return material

    def _near_ground_prompt(self, context: PipelineContext, half: float, plate_half: float) -> str:
        """One aerial photograph of the ground: the surface sentence of the region
        type that covers most of the plate, the others named as minor parts."""
        region_depth = context.input_depth(ContextKey.REGION_MAP)
        ranked: list[tuple[RegionType, float]] = []
        if region_depth is not None:
            rm = region_depth.depth
            h, w = rm.shape
            r0 = int((0.5 - plate_half / (2 * half)) * h)
            r1 = int((0.5 + plate_half / (2 * half)) * h) + 1
            c0 = int((0.5 - plate_half / (2 * half)) * w)
            c1 = int((0.5 + plate_half / (2 * half)) * w) + 1
            window = rm[max(r0, 0):r1, max(c0, 0):c1]
            values, counts = np.unique(window.astype(np.int32), return_counts=True)
            total = float(counts.sum()) or 1.0
            for idx in np.argsort(-counts):
                try:
                    rt = RegionType(int(values[idx]))
                except ValueError:
                    continue
                if rt in _NEAR_GROUND_SURFACES:
                    ranked.append((rt, counts[idx] / total))
        dominant = ranked[0][0] if ranked else RegionType.VEGETATION
        caption = context.input_object(ContextKey.INPUT_CAPTION)
        urban = _is_urban_scene(caption)
        minor = [
            "paving" if (rt == RegionType.GROUND and urban) else _NEAR_GROUND_PHRASES[rt]
            for rt, frac in ranked[1:] if frac >= 0.15
        ]
        surface = _URBAN_NEAR_GROUND_SURFACE if (dominant == RegionType.GROUND and urban) else _NEAR_GROUND_SURFACES[dominant]
        if minor:
            surface += ", with some " + " and ".join(minor)
        # A viewer who looks down on the scene stands on ground the photograph never
        # shows: Height Map raised it, and the region types under it are the outpainted
        # nadir's. The plan says what it is (Shark Fin: a bluff top of dry grass and dirt
        # above the beach; the TERRAIN sentence paved it with cobbles).
        params = context.input_object(ContextKey.HEIGHT_MAP_PARAMS) or {}
        plan_obj = context.input_object(ContextKey.SCENE_PLAN) or {}
        plan_body = plan_obj.get("plan") if isinstance(plan_obj, dict) and isinstance(plan_obj.get("plan"), dict) else {}
        standing_on = str(((plan_body or {}).get("camera") or {}).get("standing_on") or "").strip().rstrip(".")
        if not standing_on:
            # A plan read before `standing_on` existed: what it says lies behind the
            # camera starts with the ground the camera is on. Its first clause, cut
            # before "and a ..." (a trail, a fence: one thing, which a tiled plate
            # would repeat).
            behind = str(((plan_body or {}).get("behind") or {}).get("text") or "").strip()
            standing_on = re.split(r",|;|\.| and (?:a|an|the) ", behind, maxsplit=1)[0].strip()
        if params.get("standing_pedestal") and standing_on and dominant != RegionType.WATER:
            surface = standing_on + ", seen from far enough above that single stones and blades are too small to make out"
            self.log_info(f"Near-ground plate: the viewer stands on raised ground; the plan's surface ({standing_on!r}) "
                          f"replaces the {dominant.name} sentence")
        # The prompt names the surface and nothing else. The caption used to follow it
        # ("The place is: ...") with a list of what to leave out, and FLUX.1-dev drew
        # both: the caption's subject and every thing the list named. Rainier's meadow
        # floor came back strewn with maple leaves ("no leaves"), Shark Fin's ground
        # with surf and red pebbles ("waves crashing", "no foam"), Paris's water with
        # boats and a quay ("no boats, no shore"). The colours are the init image's.
        # "High-altitude aerial" sets the scale: asked for a close photograph of
        # ground, FLUX.1-dev draws metre-wide herbs and boulders whatever width
        # the prompt states.
        return (
            "flat overcast daylight: high-altitude aerial photograph straight down onto "
            + surface + ", the same surface evenly spread from edge to edge of the frame."
            + (" Dry land all the way to every edge."
               if dominant != RegionType.WATER else " Open water all the way to every edge, its surface empty.")
            + " Diffuse even light, uniform exposure, photorealistic, sharp"
        ) if not getattr(self, "_painted", False) else (
            "oil painting in thick visible impasto brushstrokes, looking straight down onto "
            + surface + ", the same painted surface evenly spread from edge to edge of the frame."
            + " Short directional brush marks, flat even colour, no objects, no shadows"
        )

    def _removal_water(self, context: PipelineContext, width: int, height: int,
                       removal_only: bool = True) -> "Optional[np.ndarray]":
        """Panorama pixels (height, width) the terrain pass's raw segmentation reads as
        water -- only those inside the object removal's mask, dilated a few pixels,
        when removal_only. The resolved terrain typing retypes a removed object's
        area to its surroundings ("Removed-object areas ... retyped"), so where the
        removal filled a moored boat's place with water up over the quay, that water
        is typed ground; the raw reading still calls it water."""
        raw = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP_RAW_TERRAIN)
        if raw is None:
            return None
        # The raw reading keeps the water Panorama Regions dried because the Scene Plan saw none in the photograph
        # (a painting's wet street read 87% water): that water is no evidence of anything here.
        try:
            from pipeline.scene_plan import ScenePlan
            plan = ScenePlan.from_context(context)
            if (plan is not None and str(plan.get("water.kind") or "").lower() == "none"
                    and plan.evidence("water") == "visible"):
                return None
        except Exception:  # noqa: BLE001
            pass
        r = np.asarray(raw.depth)
        if r.shape != (height, width):
            r = np.asarray(PIL.Image.fromarray(np.rint(r).astype(np.uint8)).resize((width, height), PIL.Image.NEAREST))
        water = np.rint(r).astype(np.int32) == int(RegionType.WATER)
        if not removal_only:
            return water
        mask = context.input_image(ContextKey.PANORAMA_FOREGROUND_MASK)
        if mask is None:
            return None
        from scipy.ndimage import binary_dilation
        removed = np.asarray(mask.image.convert("L").resize((width, height), PIL.Image.NEAREST)) > 127
        removed = binary_dilation(removed, iterations=4)
        return water & removed

    def _land_showing_water(self, context: PipelineContext, height_map: np.ndarray, half: float, size: int,
                            width: int, height: int) -> "Optional[np.ndarray]":
        """(size, size) bool over the terrain grid (row 0 at Z = -half): land texels whose
        panorama pixel is water an object removal painted (_removal_water)."""
        water = self._removal_water(context, width, height, removal_only=True)
        region_depth = context.input_depth(ContextKey.REGION_MAP)
        if water is None or region_depth is None or not water.any():
            return None
        from scipy.ndimage import map_coordinates as _map, zoom as _zoom
        ys, xs = np.mgrid[0:size, 0:size].astype(np.float64)
        Z = ys / size * (2.0 * half) - half
        X = xs / size * (2.0 * half) - half
        hm_h, hm_w = height_map.shape
        Y = np.nan_to_num(_map(height_map, [((Z + half) / (2.0 * half) * (hm_h - 1)).clip(0, hm_h - 1),
                                            ((X + half) / (2.0 * half) * (hm_w - 1)).clip(0, hm_w - 1)],
                               order=1, mode="nearest"), nan=0.0)
        lat = np.arctan2(Y, np.hypot(X, Z).clip(1e-6))
        lon = np.arctan2(X, Z)
        pu = np.clip(np.rint((lon + np.pi) / (2.0 * np.pi) * (width - 1)).astype(np.int64), 0, width - 1)
        pv = np.clip(np.rint((0.5 - lat / np.pi) * (height - 1)).astype(np.int64), 0, height - 1)
        rm = region_depth.depth
        region = np.rint(_zoom(np.asarray(rm, dtype=np.float32), (size / rm.shape[0], size / rm.shape[1]), order=0)).astype(np.int32)
        return water[pv, pu] & (region != int(RegionType.WATER))

    def _macro_map(
        self, panorama, height_map: np.ndarray, half: float,
        cfg: "TerrainTextureGenerationConfiguration", context: PipelineContext,
    ) -> "tuple[Optional[PIL.Image.Image], Optional[tuple[float, float, float]]]":
        """The photograph's large-scale ground colour over the terrain grid -- see
        macro_map_size. Same grid convention as the blend maps (row 0 at Z = -half)."""
        if cfg.macro_map_size <= 0 or cfg.macro_strength <= 0.0:
            return None, None
        type_depth = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP_TERRAIN)
        if type_depth is None:
            return None, None
        type_map = type_depth.depth
        if type_map.shape != (panorama.height, panorama.width):
            type_map = np.array(PIL.Image.fromarray(type_map.astype(np.uint8)).resize(
                (panorama.width, panorama.height), PIL.Image.NEAREST,
            ))
        depth_depth = context.input_depth(ContextKey.PANORAMA_DEPTH)
        depth = depth_depth.depth if depth_depth is not None else None
        region_depth = context.input_depth(ContextKey.REGION_MAP)
        region_map = region_depth.depth if region_depth is not None else None
        # Only the photographed cone is evidence of the ground's colour; the
        # outpainted rest, projected beside the camera, is radial blur.
        macro_cone = None
        if cfg.macro_photo_cone_only:
            from util.captured_cone import captured_cone_from_context
            macro_cone = captured_cone_from_context(context, panorama.width, panorama.height)
        canvas, valid = bake_projected_colour(
            panorama, height_map, half, cfg.macro_map_size, type_map, depth, region_map,
            max_texel_m=cfg.macro_max_texel_m, depth_tolerance=cfg.macro_depth_tolerance,
            blur_texels=cfg.macro_blur_texels, near_depth_tolerance=cfg.macro_depth_near_tolerance,
            water_shown=self._removal_water(context, panorama.width, panorama.height, removal_only=False),
            cone=macro_cone,
        )
        if not np.asarray(valid).any():
            # Nothing was a sound projection: the fill has nothing to spread and the canvas is zeros, which the
            # renderers would paint as black wherever they fall back to the macro colour.
            self.log_info("Macro colour map: no texel is a sound projection of the photograph; no macro map")
            return None, None
        self.log_info(
            f"Macro colour map: {valid.mean():.1%} of texels are a sound projection of the photograph "
            f"(pixel shows a surface{' inside the photographed cone' if macro_cone is not None else ''}, depth agrees, "
            f"footprint ≤ {cfg.macro_max_texel_m:.2f} m); the rest filled per region type from them"
        )
        conv_depth = context.input_depth("terrain_plan_converted")
        if conv_depth is not None and region_map is not None:
            # Land the river course made of outpainted water projects the water the
            # outpainter painted there; it takes the colour of the sound land beside
            # it instead (never the river's, never another converted texel). The
            # nearest sound texel alone smeared one colour across the strip (a pale
            # slab beside the photographed bank); the land is mirrored across its
            # edge instead, so the strip carries its neighbour's own mottling, of
            # the same region type where the mirror allows.
            from scipy.ndimage import distance_transform_edt
            size = canvas.shape[:2]
            conv = np.asarray(PIL.Image.fromarray((np.asarray(conv_depth.depth) > 0.5).astype(np.uint8) * 255).resize(
                (size[1], size[0]), PIL.Image.NEAREST)) > 127
            rm_c = np.asarray(PIL.Image.fromarray(np.rint(region_map).astype(np.uint8)).resize((size[1], size[0]), PIL.Image.NEAREST))
            donors = np.asarray(valid, dtype=bool) & ~conv & (rm_c != int(RegionType.WATER))
            if conv.any() and donors.any():
                _, (iy, ix) = distance_transform_edt(~donors, return_indices=True)
                yy, xx = np.nonzero(conv)
                qy, qx = iy[yy, xx], ix[yy, xx]
                sy, sx = qy.copy(), qx.copy()
                todo = np.ones(len(yy), dtype=bool)
                mirrored = 0
                for same_type in (True, False):
                    for k in (1.0, 0.7, 0.4, 0.2):
                        my = np.rint(qy + k * (qy - yy)).astype(np.int64)
                        mx = np.rint(qx + k * (qx - xx)).astype(np.int64)
                        inside = (my >= 0) & (my < size[0]) & (mx >= 0) & (mx < size[1])
                        my_c, mx_c = my.clip(0, size[0] - 1), mx.clip(0, size[1] - 1)
                        ok = todo & inside & donors[my_c, mx_c]
                        if same_type:
                            ok &= rm_c[my_c, mx_c] == rm_c[yy, xx]
                        sy[ok], sx[ok] = my_c[ok], mx_c[ok]
                        mirrored += int(ok.sum())
                        todo &= ~ok
                canvas = canvas.copy()
                canvas[yy, xx] = canvas[sy, sx]
                # Soften the mirror's texel steps inside the strip only.
                soft = np.stack([gaussian_filter(canvas[..., c], sigma=1.0) for c in range(3)], axis=-1)
                canvas[conv] = soft[conv]
                self.log_info(f"Macro colour map: {conv.mean():.1%} of texels (land the river course made of "
                              f"outpainted water) mirrored from the sound land beside it "
                              f"({mirrored / max(len(yy), 1):.0%} mirrored, the rest from the nearest sound texel)")
        if self.temp is not None:
            PIL.Image.fromarray((valid * 255).astype(np.uint8)).save(self.temp / "macro_valid.png")
        if region_map is not None and context is not None and self._kept_lawn(context):
            # A kept lawn is one surface. Where the photograph did not show the ground the
            # fill took a colour per region type, and the outpainted types drew the lawn as
            # two-tone patches with hard edges (San Francisco). The land the photograph
            # did not show takes the photographed lawn's own colour instead.
            rm = np.asarray(PIL.Image.fromarray(np.rint(region_map).astype(np.uint8)).resize(
                (canvas.shape[1], canvas.shape[0]), PIL.Image.NEAREST))
            land = np.isin(rm, [int(RegionType.VEGETATION), int(RegionType.TERRAIN), int(RegionType.GROUND)])
            sound = np.asarray(valid, dtype=bool) & (rm == int(RegionType.VEGETATION))
            if sound.sum() < 16:
                sound = np.asarray(valid, dtype=bool) & land
            if sound.sum() >= 16:
                lawn = np.median(canvas[sound].reshape(-1, 3), axis=0)
                self._lawn_rgb = tuple(float(v) * 255.0 for v in lawn)
                fill = land & ~np.asarray(valid, dtype=bool)
                canvas = canvas.copy()
                canvas[fill] = lawn
                soft = np.stack([gaussian_filter(canvas[..., c], sigma=2.0) for c in range(3)], axis=-1)
                edge = land & (gaussian_filter(fill.astype(np.float32), sigma=2.0) > 0.02)
                canvas[edge] = soft[edge]
                self.log_info(f"Macro colour map: the ground is a kept lawn; {fill.mean():.0%} of texels the photograph did not show "
                              f"take the photographed lawn's colour ({self._lawn_rgb[0]:.0f}, {self._lawn_rgb[1]:.0f}, {self._lawn_rgb[2]:.0f})")
            else:
                self.log_info("Macro colour map: the ground is a kept lawn, its vegetation texels keep their green")
        elif region_map is not None and cfg.macro_vegetation_chroma < 1.0:
            rm = np.asarray(PIL.Image.fromarray(np.rint(region_map).astype(np.uint8)).resize(
                (canvas.shape[1], canvas.shape[0]), PIL.Image.NEAREST))
            veg = rm == int(RegionType.VEGETATION)
            if veg.any():
                luma = canvas @ np.array([0.2126, 0.7152, 0.0722], dtype=canvas.dtype)
                grey = np.repeat(luma[..., None], 3, axis=-1)
                k = float(cfg.macro_vegetation_chroma)
                canvas = np.where(veg[..., None], grey + k * (canvas - grey), canvas)
                self.log_info(
                    f"Macro colour map: chroma over {veg.mean():.0%} vegetation texels kept at {k:.2f} "
                    f"(the standing grass carries the green, the floor stays soil)"
                )
        mean = tuple(float(v) for v in canvas.reshape(-1, 3).mean(axis=0))
        macro = PIL.Image.fromarray((canvas.clip(0, 1) * 255.0 + 0.5).astype(np.uint8), "RGB")
        self.log_info(
            f"Macro colour map: {cfg.macro_map_size}px over the grid, blur {cfg.macro_blur_texels:.1f} texel(s), "
            f"mean rgb ({mean[0]:.2f}, {mean[1]:.2f}, {mean[2]:.2f}), strength {cfg.macro_strength:.2f}"
        )
        if self.temp is not None:
            macro.save(self.temp / "macro_map.png")
        return macro, mean

    def _ground_colour_panorama(self, context: PipelineContext, panorama_terrain):
        """PANORAMA_TERRAIN with real ground colour restored from the original photo.

        PANORAMA_TERRAIN is the right *geometry* source -- occluders removed, so
        nothing punches a hole in the ridgeline or anchors a fake crest -- and it
        is what the height/region chain is built against. It is the wrong
        *colour* source, because PanoramaForegroundInpaintingStage's removal test
        is `depth < foreground_distance_m`, and in a ground-level capture that
        catches the ground itself across the whole lower hemisphere: on the
        Rainier capture it replaced a wildflower meadow with fabricated gravel,
        which the panorama layer (dominant across almost the entire terrain, see
        _panorama_visibility_weight) then painted over everything the user walks
        on.

        So this takes the original panorama's own pixels back wherever all three
        hold:
          - the ORIGINAL panorama's region typing calls it vegetation or ground
            (it is a photograph of the surface, not of something standing on it),
          - it is below the horizon (anything rising above eye level is an
            occluder or a distant landform, neither of which is ground here),
          - PANORAMA_FOREGROUND_OCCLUDER_MASK does not cover it (that is the
            genuine tree/building removal, which must stay removed -- restoring
            it would put canopy colour on the ground the canopy was hiding).

        Returns panorama_terrain unchanged if the inputs for that test aren't
        available, which is the pre-existing behaviour.
        """
        type_map_depth = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP)
        panorama_original = context.input_panorama(ContextKey.PANORAMA)
        if type_map_depth is None or panorama_original is None:
            return panorama_terrain

        original = panorama_original.image.convert("RGB")
        terrain = panorama_terrain.image.convert("RGB")
        if original.size != terrain.size:
            self.log_info(
                f"Original panorama {original.size} != terrain panorama {terrain.size}; "
                "keeping the object-removed panorama as the colour source"
            )
            return panorama_terrain

        type_map = type_map_depth.depth
        width, height = terrain.size
        if type_map.shape != (height, width):
            type_map = np.array(PIL.Image.fromarray(type_map.astype(np.uint8)).resize(
                (width, height), PIL.Image.NEAREST,
            ))

        restore = np.isin(type_map, [int(RegionType.VEGETATION), int(RegionType.GROUND), int(RegionType.SNOW)])
        restore[: height // 2, :] = False
        # Ground the occluder exclusion below is allowed to carve out of, kept so the
        # holes it makes can be filled from real neighbours rather than left as
        # fabricated gravel -- see the fill block further down.
        restore_candidate = restore.copy()
        occluder_hole = None

        occluder_image = context.input_image(ContextKey.PANORAMA_FOREGROUND_OCCLUDER_MASK)
        if occluder_image is not None:
            occluder = np.array(occluder_image.image.convert("L"))
            if occluder.shape != (height, width):
                occluder = np.array(PIL.Image.fromarray(occluder).resize(
                    (width, height), PIL.Image.NEAREST,
                ))
            occluder_hole = restore_candidate & (occluder > 127)
            restore &= occluder <= 127

        if not restore.any():
            return panorama_terrain

        source = np.asarray(original)

        # ── Fill the occluder footprints from neighbouring real ground ────────
        # An occluder's own pixels must not be restored -- that would paint canopy
        # onto the ground the canopy was hiding, which is what the exclusion above
        # is for. But LEAVING those pixels is not neutral either: what stays behind
        # is ObjectClear's fabricated fill, and on a ground-level capture that fill
        # is gravel invented in the middle of a wildflower meadow.
        #
        # Measured on the Rainier capture: of the below-horizon pixels whose final
        # terrain texture still matches the inpainted panorama rather than the
        # photograph, 86.8% are occluder-masked. They are the pale, object-shaped
        # blobs scattered through the meadow -- every one of them the silhouette of
        # a flower or plant that foreground removal took out, filled with gravel.
        #
        # Neither restoring nor keeping is right, because both answer the wrong
        # question. The ground under a removed occluder is not that occluder, and it
        # is not invented gravel -- it is whatever the ground immediately around it
        # is. Telea inpainting answers that one: it marches inward from the hole
        # boundary and propagates both colour and the direction of the structure it
        # finds there, so grass entering a footprint carries on across it.
        #
        # Two cheaper fills were tried against this capture and both are worse.
        # Nearest-neighbour from the boundary (a distance transform with
        # return_indices) carries real texture but assigns each pixel one boundary
        # sample, so every footprint fills with hard radial wedges. Normalised-
        # convolution diffusion has no wedges but no structure either, leaving soft
        # green smudges. Splitting them by frequency does not rescue it -- the wedge
        # EDGES are high-frequency, so a low-pass swap leaves them intact.
        if occluder_hole is not None and occluder_hole.any():
            import cv2

            filled = cv2.inpaint(
                cv2.cvtColor(source, cv2.COLOR_RGB2BGR),
                (occluder_hole * 255).astype(np.uint8),
                _OCCLUDER_INPAINT_RADIUS_PX,
                cv2.INPAINT_TELEA,
            )
            source = cv2.cvtColor(filled, cv2.COLOR_BGR2RGB)
            restore = restore | occluder_hole

        # Feather the boundary -- a hard switch between a real photo and
        # ObjectClear's fill shows up as a visible outline once it is baked into
        # the terrain texture and magnified across several metres of ground.
        alpha = PIL.Image.fromarray((restore * 255).astype(np.uint8), "L").filter(
            PIL.ImageFilter.GaussianBlur(6)
        )
        self.log_info(
            f"Ground colour: restored real photo over {restore.mean():.1%} of the panorama "
            f"({restore[height // 2:].mean():.1%} of the lower half)"
            + (f", {occluder_hole.sum() / max(restore.sum(), 1):.1%} of it filled from "
               f"neighbouring ground where an occluder was removed"
               if occluder_hole is not None and occluder_hole.any() else "")
        )
        return Panorama(Image(PIL.Image.composite(
            PIL.Image.fromarray(source, "RGB"), terrain, alpha,
        )))

    @staticmethod
    def _panorama_tile(panorama, max_resolution: int, band_px: int = 512, log_fn=None) -> PIL.Image.Image:
        """
        Prepare the full equirectangular panorama as a texture for storage.

        The full image is kept (not cropped to the lower half) so mountain detail
        near and above the horizon is preserved.  The shader uses standard equirect
        UV projection:
            U = atan2(X, Z) / (2π) + 0.5
            V = 0.5 − φ / π   where φ = atan2(Y, √(X²+Z²))
        Mountains at φ > 0 (above camera level) sit at V < 0.5 in the tile.
        Terrain below the horizon sits at V > 0.5.  Nadir maps to V = 1.0.

        Unlike the synthetic FLUX tiles, this layer is just a resize of a real
        photo with no generation-resolution constraint, so it keeps its native
        ~2:1 equirect aspect ratio (U and V are sampled independently in [0,1]
        anyway — a square texture was never required) and is only downscaled if
        its longest edge exceeds max_resolution. This is also what the
        ground_point_cloud.glb debug export samples color from (at a pixel
        stride, but no resize) — matching resolution here keeps the mesh's
        real-photo layer as close to that reference as reasonable.
        """
        img = panorama.image.convert("RGB")
        w, h = img.size
        scale = min(1.0, max_resolution / max(w, h))
        if scale < 1.0:
            img = img.resize((round(w * scale), round(h * scale)), PIL.Image.LANCZOS)
        # This layer is declared equirect=True and wraps the viewer through a full
        # 360 degrees, so its left and right edges are adjacent in the rendered
        # scene and any mismatch between them is a vertical line on the ground.
        # Panorama LoRA Correction, which produces the panorama this resizes, leaves
        # one: measured on its stored output for the five sample captures the wrap
        # column is the single largest column step in the whole image every time --
        # Iceland 66.22 against a 99th-percentile 8.58, Paris 15.20 against 8.46.
        # It sits at the same longitude as the sky's own seam (see
        # SkyboxInpaintingStage's Pass 4), so untreated the two read as one line
        # running from underfoot up through the sky. Closed here rather than at the
        # source because this is where the image becomes a wrap.
        if band_px > 0:
            img = close_wrap_seam(img, band_px=band_px, log_fn=log_fn, label="terrain wrap")
        return img

    @staticmethod
    def _panorama_visibility_weight(
        height_map: np.ndarray,
        half: float,
        blend_map_size: int,
        blend_power: float,
        nadir_cutoff_deg: float = -85.0,
        nadir_fade_deg: float = 4.0,
        horizon_fade_deg: float = 1.5,
        region_type_map: Optional[np.ndarray] = None,
        upright_feather_frac: float = 0.01,
        upright_full_radius_m: float = 6.0,
        upright_falloff_radius_m: float = 25.0,
        max_texel_m: float = 0.0,
        pano_rows: int = 2048,
        observed_mask: Optional[np.ndarray] = None,
        far_ring_radius_m: float = 0.0,
        far_ring_feather_m: float = 8.0,
        pano_depth: Optional[np.ndarray] = None,
        occluder_depth_ratio: float = 0.75,
        occluder_depth_feather: float = 0.10,
        occluder_max_distance_m: float = 80.0,
        water_hard_radius_m: float = 60.0,
        cone=None,
        cone_far_start_m: float = 0.0,
        cone_far_full_m: float = 0.0,
    ) -> np.ndarray:
        """
        Per-texel visibility weight for the panorama layer, based on the
        viewing latitude from the camera (at the world origin), and on whether
        the panorama pixel each ground texel would sample is actually GROUND.

        An earlier version weighted by surface-normal facing instead, but for
        typical rolling/flat terrain viewed from a ~1-2 m camera height, the
        facing dot product collapses to near-zero within a few metres of the
        camera (it decays as camera_height / distance) — so nearly the whole
        terrain fell back to synthetic FLUX tiles instead of the real photo.

        Latitude-based weighting (delegated to Panorama.mesh_visibility_weight,
        the one shared implementation of this ramp) keeps the real panorama
        dominant across the terrain.
        It gates on the *magnitude* of the elevation angle from the camera to
        each ground point, not its sign: a point sitting above the camera's
        own height is exactly as visible in the source panorama as one below
        it, since both are genuine, photographed ground. The only two
        equirectangular failure modes are viewing angles near-vertical (the
        nadir/zenith pole singularity directly under — or, for a tall rise,
        directly toward — the camera) and near-horizontal (a thin band right
        at the horizon, where distant ground is compressed into just a few
        panorama pixel rows and starts to look blocky when magnified).
        Gating on sign instead of magnitude would zero out real, visible
        terrain whenever the height map's values don't happen to fall below
        the camera's zero reference.

        This used to also gate on HEIGHT_MAP_OBSERVED_MASK, dropping weight
        wherever a cell had no direct point-cloud measurement, on the theory
        that unobserved terrain's height is unreliable enough to misdirect a
        world-position-based panorama lookup. That reasoning no longer
        applies: the shader doesn't do a live position-based lookup for this
        layer any more (see TerrainSplat.shader's LayerUV/panoUV) — it
        samples the server-baked panoUV (TEXCOORD_1), which already prefers
        each vertex's own true observed panorama pixel and only falls back to
        a position-derived one where there's no observation, so the
        uncertainty this gate was defending against is already handled at
        the UV level, once, upstream. Re-gating here on top of that just
        threw away most of the real photo for no remaining benefit.

        The latitude ramp alone is not enough, and this is the failure it misses.
        Projecting an equirect panorama onto a horizontal ground plane assumes the
        content at elevation phi IS the ground at radius h/tan(-phi). That holds for
        bare terrain and fails completely for anything UPRIGHT: a 0.5 m flower spans
        a range of elevations, and each of those elevations lands at a different
        ground radius, so one flower is smeared into a streak metres long. Rendering
        the baked result top-down on the Rainier capture gives a textbook radial
        pinwheel -- the near field is a starburst of stretched wildflowers, and by
        20 m the mid-ground conifers have become huge dark spokes crossing everything.
        It is not confined to the nadir: it happens wherever the panorama holds
        vertical structure, which in a meadow-and-forest scene is nearly everywhere.
        Meanwhile the panorama layer's weight was 1.00 across the whole 0-5 m disc,
        so pattern_texture.py -- which exists precisely to supply real ground material
        without any projective smear -- contributed exactly nothing where the viewer
        actually looks.

        The scene also places those same trees and flowers as real 3D instances on
        top of this terrain, so a smeared copy baked into the ground is not just
        wrong, it is double-counted.

        RegionType.ground_valid already encodes exactly the needed distinction, for
        exactly this reason ("Vegetation canopies and built structures occlude the
        ground"). So where a texel's own panorama pixel is VEGETATION or BUILT, the
        panorama is not showing that texel's ground and its weight is dropped,
        handing the texel to the synthetic/pattern layers. Feathered rather than
        binary, so the handover doesn't produce a hard-edged stencil of the canopy.

        The far ring is the exception to every gate above. Beyond far_ring_radius_m,
        wherever the height map was never observed (the ridge envelope and the
        outpainted dome, 60-140 m on Rainier), the texel-size gate and the upright
        gate stripped the photograph off exactly the geometry nobody can walk to and
        everybody looks at: the region map labels that ring FOREST (the treeline's
        panorama rows, projected outward), so the blend maps handed the mountain to
        the forest tile at 50x repeat, 70-90% weight, with the panorama under 12%.
        The projected panorama is exact from the capture point and is the only real
        information about that ring, so there it keeps the plain latitude weight
        (observed_mask False, feathered in over far_ring_feather_m).

        Returns a float32 array of shape (blend_map_size, blend_map_size) in [0, 1].
        """
        us = np.linspace(0.0, 1.0, blend_map_size, dtype=np.float32)
        ug, vg = np.meshgrid(us, us)
        X = (ug - 0.5) * (2.0 * half)
        Z = (vg - 0.5) * (2.0 * half)

        hm_h, hm_w = height_map.shape
        row_c = ((Z + half) / (2.0 * half) * (hm_h - 1)).clip(0, hm_h - 1)
        col_c = ((X + half) / (2.0 * half) * (hm_w - 1)).clip(0, hm_w - 1)
        Y = map_coordinates(
            height_map, [row_c.ravel(), col_c.ravel()], order=1, mode="nearest"
        ).reshape(blend_map_size, blend_map_size).astype(np.float32)
        Y = np.nan_to_num(Y, nan=0.0)

        grid_verts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
        weight = Panorama.mesh_visibility_weight(
            grid_verts,
            nadir_cutoff_deg=nadir_cutoff_deg,
            nadir_fade_deg=nadir_fade_deg,
            horizon_fade_deg=horizon_fade_deg,
        ).reshape(blend_map_size, blend_map_size)
        base_weight = weight.copy()
        # Gates the far-ring restoration below must respect: a texel whose panorama
        # pixel is water, or something standing in front of its ground, has no
        # photograph of its ground at all, observed or not.
        hard_gate = np.ones_like(weight)

        if max_texel_m > 0.0:
            # Ground covered by ONE panorama pixel at this texel: distance times the
            # pixel's angular height, divided by the sine of the view ray's grazing
            # angle against the local surface. This is the size of the smear the
            # equirect projection paints here -- the pinwheel is nothing but this
            # number growing past what a texture can hide. Flat ground at 30 m from
            # a 1.8 m eye reads ~0.8 m per pixel; a 45-degree mountain face at 100 m
            # reads ~0.2 m, so the face keeps its photograph and the flat far field
            # hands over to the tiled material.
            cell = (2.0 * half) / max(blend_map_size - 1, 1)
            dY_dz, dY_dx = np.gradient(Y, cell)
            normal = np.stack([-dY_dx, np.ones_like(Y), -dY_dz], axis=-1)
            normal /= np.linalg.norm(normal, axis=-1, keepdims=True).clip(1e-6)
            ray = np.stack([X, Y, Z], axis=-1)
            dist = np.linalg.norm(ray, axis=-1).clip(1e-3)
            ray /= dist[..., None]
            grazing = np.abs((ray * normal).sum(axis=-1)).clip(0.02, 1.0)
            footprint = dist * (np.pi / max(pano_rows, 1)) / grazing
            f1, f0 = max_texel_m, max_texel_m * 0.5
            texel_gate = np.clip((f1 - footprint) / max(f1 - f0, 1e-6), 0.0, 1.0)
            if cone is not None and cone_far_full_m > cone_far_start_m > 0.0:
                # Inside the photographed cone the smear is foreshortened to nothing
                # from where the viewer stands (a few metres from the capture point),
                # so far out the photograph is kept however coarse its pixel.
                lon = np.degrees(np.arctan2(X, Z))
                lat = np.degrees(np.arctan2(Y, np.sqrt(X ** 2 + Z ** 2).clip(1e-6)))
                (r0, r1) = cone.v_range
                lat_hi = (0.5 - r0 / max(float(cone.pano_h), 1.0)) * 180.0
                lat_lo = (0.5 - r1 / max(float(cone.pano_h), 1.0)) * 180.0
                # Feathered over 8 degrees inside the cone's edge, so the photograph's
                # far field hands over to the tiles gradually where the capture ends.
                ramp = lambda x: np.clip(x / 8.0, 0.0, 1.0)  # noqa: E731
                inside = (ramp(cone.hfov_deg / 2.0 - np.abs(lon)) * ramp(lat - lat_lo) * ramp(lat_hi - lat)).astype(np.float32)
                far = np.clip((np.sqrt(X ** 2 + Z ** 2) - cone_far_start_m) / (cone_far_full_m - cone_far_start_m), 0.0, 1.0)
                relax = inside * far
                texel_gate = texel_gate + (1.0 - texel_gate) * relax
            weight = weight * texel_gate.astype(np.float32)

        if region_type_map is not None:
            # Same projection HeightMapGenerator._panorama_uv_from_height and
            # Panorama.mesh_uvs use, so this asks about the very pixel the shader
            # will sample for this texel -- not an approximation of it.
            lon = np.arctan2(X, Z)
            r_xz = np.sqrt(X ** 2 + Z ** 2).clip(1e-6)
            lat = np.arctan2(Y, r_xz)
            u = (lon + np.pi) / (2.0 * np.pi)
            v = 0.5 + lat / np.pi

            rt_h, rt_w = region_type_map.shape
            # Row from (1 - v): mesh_uvs stores V flipped for glTF, so v = 0 is the
            # bottom of the image, not the top.
            rt_row = ((1.0 - v) * (rt_h - 1)).clip(0, rt_h - 1)
            rt_col = (u * (rt_w - 1)).clip(0, rt_w - 1)
            sampled = map_coordinates(
                region_type_map, [rt_row.ravel(), rt_col.ravel()], order=0, mode="nearest"
            ).reshape(blend_map_size, blend_map_size)

            # VEGETATION/BUILT only, rather than "everything not ground_valid".
            # SKY deliberately does not gate here: Panorama.mesh_uvs already snaps a
            # mountainside vertex's UV down off sky to the nearest real content in its
            # own column, so a texel this function believes samples sky usually does
            # not. Penalising it here would strip the real photo off exactly the
            # distant terrain that snap exists to keep -- an error in this estimate,
            # not a defect in the texture.
            # The meadow counts as upright too: its pixels are flowers and grass
            # standing 0.3-0.5 m tall, which the projection smears along the ray
            # (plant height x distance / camera height), and the scene places those
            # plants as instances anyway. The photograph is kept for surfaces
            # (ground, snow, rock, trail, water), where it is sharp.
            upright = np.isin(
                np.rint(sampled).astype(np.int32),
                [int(RegionType.FOREST), int(RegionType.BUILT), int(RegionType.VEGETATION), int(RegionType.SKY)],
            ).astype(np.float32)

            # Distance-weighted, because the artifact is: the panorama layer is a
            # view-dependent texture that is EXACT from the capture point and decays
            # as the viewer leaves it. A radial smear pointing away from the origin is
            # foreshortened to nothing when seen from the origin, so what makes it
            # visible is parallax from the viewer's own movement -- roughly d/r in
            # angular terms for a head movement d. At the ~2 m of movement this scene
            # is built for that is 40% at 5 m and 4% at 50 m. The smear itself is
            # proportional to radius (dr = r*v/(h-v) for an upright object of height v
            # under a camera h above ground, so dr/r is constant), but its visibility
            # is not, and stripping the far field would cost real photographic detail
            # to fix something nobody can see.
            if upright_falloff_radius_m > upright_full_radius_m:
                t = (r_xz - upright_full_radius_m) / (upright_falloff_radius_m - upright_full_radius_m)
                strength = np.clip(1.0 - t, 0.0, 1.0).astype(np.float32)
            else:
                strength = (r_xz <= upright_full_radius_m).astype(np.float32)
            # The distance falloff reasons about FLAT ground, where a smear is
            # foreshortened from the origin. A steep face (the ridge ring, a cliff)
            # shows its texture broadside, and the forest band or sky stretched up
            # it is the "blue streaked dome": gate at full strength wherever the
            # surface is steep, however far.
            texel_m = 2.0 * half / blend_map_size
            gy, gx = np.gradient(Y, texel_m)
            steep = (np.hypot(gx, gy) > 0.35).astype(np.float32)
            strength = np.maximum(strength, steep)

            sigma = max(1.0, upright_feather_frac * blend_map_size)
            keep = np.clip(gaussian_filter(1.0 - upright, sigma=sigma), 0.0, 1.0)
            # strength 1 -> the gate applies in full; strength 0 -> weight unchanged.
            weight = weight * (1.0 - strength * (1.0 - keep))

            # Whatever stands between the camera and this texel's ground is not its
            # ground, whatever type it carries. The panorama pixel a texel samples
            # was measured at a depth; the texel itself sits at a known distance.
            # Where the pixel is much NEARER than the texel it shows something in
            # front of the ground -- a quay wall, a moored boat, a person on the
            # bank -- and the projection paints that thing flat along the ground
            # behind it, stretched by its height over the camera's. On Paris the
            # low quay behind the left bank's wall was a 20 m streak of the wall's
            # stones and the people on it, all typed GROUND/TERRAIN, so neither
            # gate above touched it. Flat ground reads depth ~= distance and
            # passes; the ratio is tolerant (0.75) because both numbers are noisy.
            if pano_depth is not None and occluder_depth_ratio > 0.0:
                pd_h, pd_w = pano_depth.shape
                pd_row = ((1.0 - v) * (pd_h - 1)).clip(0, pd_h - 1)
                pd_col = (u * (pd_w - 1)).clip(0, pd_w - 1)
                d_pix = map_coordinates(
                    np.asarray(pano_depth, dtype=np.float32), [pd_row.ravel(), pd_col.ravel()],
                    order=1, mode="nearest",
                ).reshape(blend_map_size, blend_map_size)
                dist_t = np.sqrt(X ** 2 + Y ** 2 + Z ** 2).clip(1e-3)
                ratio = np.where(np.isfinite(d_pix) & (d_pix > 0), d_pix / dist_t, 1.0)
                lo = occluder_depth_ratio - occluder_depth_feather
                in_front = 1.0 - np.clip((ratio - lo) / max(occluder_depth_feather, 1e-6), 0.0, 1.0)
                # Near field only. Farther out the depth map saturates (Paris: 200 m
                # against texels at 280 m) and the far ring's own case is a ridge
                # pixel at 110 m describing a texel at 150 m, which this test would
                # call an occluder; both are exactly what the ring exists to keep.
                in_front = np.where(dist_t < occluder_max_distance_m, in_front, 0.0)
                in_front = gaussian_filter(in_front.astype(np.float32), sigma=sigma)
                weight = weight * (1.0 - in_front.astype(np.float32))
                hard_gate = hard_gate * (1.0 - in_front.astype(np.float32))

            # Water is never ground texture. The water sheet covers real water, and
            # where a bank slope or a quay wall samples a water pixel (the panorama's
            # depth put the shoreline a few metres off) the photograph's river was
            # painted up the bank as a pale band that moved with the viewer and met
            # the real water sheet along a hard line (Paris, both banks). At full
            # strength at every distance: a smear of water is wrong wherever it is.
            water = (np.rint(sampled).astype(np.int32) == int(RegionType.WATER)).astype(np.float32)
            if water.any():
                keep_water = np.clip(gaussian_filter(1.0 - water, sigma=sigma), 0.0, 1.0)
                weight = weight * keep_water
                # Absolute within water_hard_radius_m, where a land texel wearing
                # the river is a flat painted smear at the viewer's feet (Paris's
                # low quay, 25-45 m). Farther out the far ring may still restore
                # it: past the plan's banks in the unphotographed directions the
                # outpainted panorama shows river where the plan laid land, and a
                # bank of bare ground tile there read as a mudflat across the whole
                # back view, where the painted water at least continues the river
                # the panorama shows all round.
                r_tex = np.sqrt(X ** 2 + Z ** 2)
                hard_gate = hard_gate * np.where(r_tex < water_hard_radius_m, keep_water, 1.0).astype(np.float32)

        if (
            far_ring_radius_m > 0.0
            and observed_mask is not None
            and np.shape(observed_mask) == height_map.shape
        ):
            observed = map_coordinates(
                np.asarray(observed_mask, dtype=np.float32), [row_c.ravel(), col_c.ravel()],
                order=1, mode="nearest",
            ).reshape(blend_map_size, blend_map_size)
            r_ring = np.sqrt(X ** 2 + Z ** 2)
            ring = np.clip((r_ring - far_ring_radius_m) / max(far_ring_feather_m, 1e-6), 0.0, 1.0)
            ring = (ring * (1.0 - observed.clip(0.0, 1.0))).astype(np.float32)
            # Restored to the plain latitude weight, but never past the hard gates:
            # on Paris every unobserved cell past 30 m -- the whole left bank's low
            # quay among them -- took the outpainted panorama at full weight, and
            # what that quay's pixels show is water and the far quay's crowd.
            weight = weight + ring * (base_weight * hard_gate - weight)

        return (weight ** blend_power).astype(np.float32)

    # ── Photo reference (weak img2img seed) ─────────────────────────────────────

    def _bake_reference(
        self,
        context: PipelineContext,
        cfg: "TerrainTextureGenerationConfiguration",
    ) -> Optional[tuple[Panorama, np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]]:
        """
        Fetch the real photo, its panorama-space region typing, and its
        aligned depth, for use as a weak img2img seed per region tile.
        Returns (panorama, type_map, depth, exclude_mask), or None if the
        source imagery is missing. depth is None if PANORAMA_DEPTH isn't
        available (callers fall back to plain perspective_crop for reference
        patches in that case).

        exclude_mask (bool, True = don't crop reference patches from here) is
        PANORAMA_FOREGROUND_MASK — ObjectClear's own dilated removal mask —
        resized onto panorama_terrain's grid. panorama_terrain has that same
        region filled in with fabricated (if plausible) content, not a real
        photograph; it's there so the *region classification and geometry*
        chain has a with-objects-removed version to work from, not so that
        fill can stand in as ground truth. Left unfiltered, that fabricated
        region is often the single most homogeneous ("solid") patch of
        whatever it got inpainted as, so _extract_reference_patches's own
        distance-transform peak search would preferentially pick it over
        genuine, more textured real photo content elsewhere in the same
        region type — the exact way a real wildflower meadow removed as
        foreground ended up replaced by flat inpainted dirt as the terrain's
        actual reference texture.

        Deliberately does *not* reproject the whole scene to a top-down/
        orthographic grid — that reprojection collapses to a radial/pinwheel
        singularity right around the camera (the single largest "ground"
        blob is almost always the area immediately around it) and stretches
        distant ground into blocky artefacts near the horizon. Reference
        crops are instead cut straight out of the panorama's own
        equirectangular pixels (_extract_reference_patches), then flattened
        per-crop from that one crop's own real depth points
        (Panorama.unwarp_box) — local in scope, so it never touches the
        camera-adjacent singularity that broke the whole-scene version.
        """
        panorama_terrain = context.input_panorama(ContextKey.PANORAMA_TERRAIN)
        type_map_depth = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP_TERRAIN)
        if panorama_terrain is None or type_map_depth is None:
            return None
        # Reference patches are what every synthetic layer's material is built
        # from, so they need the same real-ground colour restoration the panorama
        # layer gets -- otherwise the fallback material for the ground is cut from
        # the fabricated gravel this exists to stop using.
        panorama_terrain = self._ground_colour_panorama(context, panorama_terrain)
        depth_depth = context.input_depth(ContextKey.PANORAMA_DEPTH)
        depth_arr = (
            depth_depth.depth
            if depth_depth is not None and depth_depth.depth.shape == (panorama_terrain.height, panorama_terrain.width)
            else None
        )

        exclude_mask = None
        foreground_mask_img = context.input_image(ContextKey.PANORAMA_FOREGROUND_MASK)
        if foreground_mask_img is not None:
            mask_arr = np.array(foreground_mask_img.image.convert("L"))
            if mask_arr.shape != type_map_depth.depth.shape:
                mask_arr = np.array(
                    PIL.Image.fromarray(mask_arr).resize(
                        (type_map_depth.depth.shape[1], type_map_depth.depth.shape[0]),
                        PIL.Image.NEAREST,
                    )
                )
            exclude_mask = mask_arr > 127

        return panorama_terrain, type_map_depth.depth, depth_arr, exclude_mask

    def _pattern_texture_context(
        self,
        context: PipelineContext,
        cfg: "TerrainTextureGenerationConfiguration",
    ) -> Optional[dict]:
        """
        Precompute what every region type's pattern-texture layer needs, once,
        shared across all of them: the actual terrain mesh (so the triangles
        used for library assignment are exactly the render mesh's own, per
        the pattern-texture plan -- no separate texture-mesh resolution to
        keep in sync), which of its triangles the panorama layer already
        rejects (needs_synthesis -- reusing _panorama_visibility_weight's own
        certainty formula, evaluated at each triangle's centroid instead of a
        blend-map grid, so the two layers never fight over the same ground),
        and which region type each triangle belongs to (top-down REGION_MAP
        sampled at the same centroids).

        Returns None if the terrain mesh, height map, or region map isn't
        available yet (e.g. Terrain Mesh stage was skipped) -- callers fall
        back to FLUX.
        """
        terrain_mesh = context.mesh(ContextKey.TERRAIN_MESH)
        height_map_depth = context.input_depth(ContextKey.HEIGHT_MAP)
        height_map_params = context.input_object(ContextKey.HEIGHT_MAP_PARAMS)
        region_map_depth = context.input_depth(ContextKey.REGION_MAP)
        if terrain_mesh is None or height_map_depth is None or region_map_depth is None:
            return None
        # extra_uv (TEXCOORD_1): the same already-correct, cached-preferring,
        # per-vertex panorama UV TerrainMeshGenerator.generate() computed once
        # for the live panorama layer -- see bake_real_layer_from_mesh, which
        # reuses it directly instead of re-deriving a second, less trustworthy
        # position/height-based projection of its own. No panorama was ever
        # supplied to generate() if this is None (e.g. no PANORAMA_TERRAIN),
        # in which case there's nothing this whole module can usefully bake.
        panorama_uv = getattr(terrain_mesh, "extra_uv", None)
        if panorama_uv is None:
            return None

        grid_size = (height_map_params.get("grid_size_meters") if height_map_params else None) or 100.0
        half = grid_size / 2.0

        vertices = np.asarray(terrain_mesh.mesh.vertices, dtype=np.float64)
        faces = np.asarray(terrain_mesh.mesh.faces, dtype=np.int64)
        if len(faces) == 0 or len(panorama_uv) != len(vertices):
            return None
        centroids = vertices[faces].mean(axis=1)  # (M, 3) world XYZ

        pano_weight_grid = self._panorama_visibility_weight(
            height_map_depth.depth, half, cfg.blend_map_size, cfg.panorama_blend_power,
            nadir_cutoff_deg=cfg.nadir_cutoff_deg,
            nadir_fade_deg=cfg.nadir_fade_deg,
            horizon_fade_deg=cfg.horizon_fade_deg,
            max_texel_m=cfg.panorama_max_texel_m,
        )
        row_c = ((centroids[:, 2] + half) / (2.0 * half) * (cfg.blend_map_size - 1)).clip(0, cfg.blend_map_size - 1)
        col_c = ((centroids[:, 0] + half) / (2.0 * half) * (cfg.blend_map_size - 1)).clip(0, cfg.blend_map_size - 1)
        face_pano_weight = map_coordinates(pano_weight_grid, [row_c, col_c], order=1, mode="nearest")
        face_needs_synthesis = face_pano_weight < cfg.pattern_certainty_threshold

        rm = region_map_depth.depth
        rm_h, rm_w = rm.shape
        row_rm = ((centroids[:, 2] + half) / (2.0 * half) * (rm_h - 1)).clip(0, rm_h - 1)
        col_rm = ((centroids[:, 0] + half) / (2.0 * half) * (rm_w - 1)).clip(0, rm_w - 1)
        face_region_idx = map_coordinates(rm, [row_rm, col_rm], order=0, mode="nearest").astype(np.int32)

        self.log_info(
            f"Pattern texture: {int(face_needs_synthesis.sum())}/{len(faces)} triangles "
            f"need synthesis (panorama weight < {cfg.pattern_certainty_threshold:.2f})"
        )

        return {
            "vertices": vertices,
            "faces": faces,
            "face_needs_synthesis": face_needs_synthesis,
            "face_region_idx": face_region_idx,
            "panorama_uv": panorama_uv,
            "half": half,
        }

    def _synthesize_pattern_layer(
        self,
        pattern_ctx: dict,
        real_everywhere: np.ndarray,
        region_val: int,
        ref_patches: list[PIL.Image.Image],
        cfg: "TerrainTextureGenerationConfiguration",
        seed_offset: int,
    ) -> Optional[PIL.Image.Image]:
        """
        Delight each real reference crop (same operation the FLUX path's own
        patches go through -- see _delight_patch) before handing them to
        pattern_texture.build_library, so library samples match the same
        flat-lighting convention as the panorama layer's own observed-mask-
        gated content and don't visually clash at the boundary between them
        ("use the un-lit panorama, not hallucination" applies here too).
        """
        delit_patches = (
            [self._delight_patch(p, cfg) for p in ref_patches]
            if cfg.use_intrinsic_delighting else ref_patches
        )

        face_region_mask = pattern_ctx["face_region_idx"] == region_val
        return synthesize_region_layer(
            vertices=pattern_ctx["vertices"],
            faces=pattern_ctx["faces"],
            face_needs_synthesis=pattern_ctx["face_needs_synthesis"],
            face_region_mask=face_region_mask,
            reference_patches=delit_patches,
            real_everywhere=real_everywhere,
            x_half=pattern_ctx["half"],
            z_far=pattern_ctx["half"],
            canvas_size=cfg.pattern_canvas_size,
            seed=cfg.seed + seed_offset,
            sample_res=cfg.pattern_sample_res,
            border_width_frac=cfg.pattern_border_width_frac,
            feather_band_px=cfg.pattern_feather_band_px,
            feather_sigma_px=cfg.pattern_feather_sigma_px,
            min_coverage_fraction=cfg.pattern_min_coverage_fraction,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _present_region_types(
        self,
        region_map_depth,
        min_fraction: float,
    ) -> list[RegionType]:
        if region_map_depth is None:
            return [RegionType.GROUND]
        rm = region_map_depth.depth
        total = rm.size
        present = [
            rt for rt in _GROUND_TYPES
            if (rm == int(rt)).sum() / total >= min_fraction
        ]
        if not present:
            return [RegionType.GROUND]
        present.sort(key=lambda rt: -(rm == int(rt)).sum())
        return present[:8]

    def _build_prompt(self, rt: RegionType, caption: Any) -> str:
        base = _BASE_PROMPTS.get(rt, "close-up macro photo of natural outdoor ground surface material")
        if rt == RegionType.GROUND and _is_urban_scene(caption):
            base = _URBAN_GROUND_PROMPT
            self.log_info("ground: the caption describes a built-up place; its bare ground is paving, not earth")
        return self._material_prompt(base)

    def _material_prompt(self, description: str) -> str:
        if getattr(self, "_painted", False):
            description = (re.sub(r"\b(close-up |macro )?(photo|photograph)( of)?\b", "", description).strip()
                           + ", painted in oil with thick visible impasto brushstrokes")
            suffix = (", seen from directly above, filling the entire frame edge to edge, seamless tileable "
                      "painted surface, short directional brush marks, no objects, no horizon, no sky")
            if not self.config.use_lora:
                return f"{description}{suffix}"
            lora = PanoramaLoraType.FLUX_SEAMLESS_TEXTURE
            return f"{lora_prompt_prefix(lora)}{description}{suffix}{lora_prompt_suffix(lora)}"
        if not self.config.use_lora:
            # No LoRA loaded -- its "smlstxtr"/"seamless texture" trigger wording is
            # meaningless (and potentially confusing) to plain FLUX.1-Fill-dev.
            return f"{description}{_TILE_SUFFIX}"
        lora = PanoramaLoraType.FLUX_SEAMLESS_TEXTURE
        return f"{lora_prompt_prefix(lora)}{description}{_TILE_SUFFIX}{lora_prompt_suffix(lora)}"

    def _describe_material(self, patch: PIL.Image.Image) -> Optional[str]:
        """
        Caption the real reference crop with Florence-2 to get a concrete
        material description grounded in what's actually in the photo (e.g.
        "a close-up of cracked, sun-bleached mud with small pebbles") instead
        of guessing from the coarse region label alone.

        patch may be RGBA (see _extract_reference_patches): ImageCaptioning's
        own alpha-aware conversion fills anything outside the region mask
        with the mean colour of the region itself before captioning, so
        neighbouring materials at the crop's edges don't leak into the
        description.

        Returns None (caller falls back to the generic per-region prompt) if
        there's no usable text or captioning fails outright.
        """
        self._init_captioner()
        try:
            text = self._captioner.caption(Image(patch)).strip()
        except Exception as exc:
            self.log_info(f"Material captioning failed, falling back to generic prompt: {exc}")
            return None
        text = text.rstrip(". ")
        # Florence-2 in this environment can return token soup ("produce Lol produce
        # Hand ... hooked hooked hooked", Paris 2026-10-18) that then became the
        # forest tile's FLUX prompt. A material description is a short phrase of
        # plain words; anything else falls back to the generic prompt.
        words = text.split()
        if (not text or len(words) > 40 or not text.isascii()
                or len(set(w.lower() for w in words)) < 0.5 * len(words)):
            if text:
                self.log_info(f"Material caption rejected as noise ({len(words)} words), generic prompt instead")
            return None
        return text

    def _delight_patch(
        self,
        patch: PIL.Image.Image,
        cfg: "TerrainTextureGenerationConfiguration",
    ) -> PIL.Image.Image:
        """
        Blend `patch`'s RGB toward IntrinsicDiffusion's predicted albedo (delit,
        lighting-free reflectance) by cfg.intrinsic_delight_strength, keeping its
        own region-mask alpha channel (see _extract_reference_patches) untouched.
        Falls back to the raw patch if the model errors on this particular crop.
        """
        self._init_intrinsics()
        try:
            result = self._intrinsics.intrinsic_images(
                Image(patch.convert("RGB")),
                temp_path=self.temp,
                resolution=cfg.intrinsic_resolution,
                agg_num=cfg.intrinsic_agg_num,
            )
            albedo = result.albedo_image()
        except Exception as exc:
            self.log_info(f"IntrinsicDiffusion delighting failed, using raw patch: {exc}")
            return patch

        # Shading only; the patch keeps its own colour (see util.delight). The old
        # linear blend toward the model's albedo desaturated every reference patch
        # and, through them, every synthesised ground tile.
        opaque = np.asarray(patch.split()[-1]) > 8 if patch.mode == "RGBA" else None
        return delight_preserving_chroma(
            patch, albedo, strength=cfg.intrinsic_delight_strength, mask=opaque,
        )

    def _publish_delit_environment(self, context: PipelineContext, cfg: "TerrainTextureGenerationConfiguration") -> None:
        """PANORAMA_TERRAIN_DELIT: the object-removed panorama with its shading
        divided out, for the treeline strip and far-field backdrop.

        Those two are textured straight from panorama pixels -- sunlit mountain
        faces, shadowed gullies, the bright side of every conifer -- and were drawn
        unlit so that light would not be applied twice. Delit, the client can light
        them with the same sun as everything in front of them. Sky is excluded from
        the exposure reference; the gain field is applied everywhere, and the strips
        mask the sky out themselves."""
        if cfg.environment_delight_strength <= 0.0 or not cfg.use_intrinsic_delighting:
            return
        panorama = context.input_panorama(ContextKey.PANORAMA_TERRAIN)
        if panorama is None:
            return
        image = panorama.image.convert("RGB")
        work_w = min(image.width, 1536)
        work = image.resize((work_w, max(1, int(image.height * work_w / image.width))), PIL.Image.LANCZOS)
        self._init_intrinsics()
        try:
            albedo = self._intrinsics.intrinsic_images(
                Image(work), temp_path=self.temp,
                resolution=cfg.intrinsic_resolution, agg_num=cfg.intrinsic_agg_num,
            ).albedo_image()
        except Exception as exc:
            self.log_info(f"Environment delighting failed, backdrops stay lit: {exc}")
            return
        finally:
            self._close_intrinsics()
        reference = np.ones((image.height, image.width), dtype=bool)
        type_depth = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP_TERRAIN)
        if type_depth is not None and type_depth.depth.shape == reference.shape:
            reference = type_depth.depth.astype(np.int64) != int(RegionType.SKY)
        delit = delight_preserving_chroma(
            image, albedo, strength=cfg.environment_delight_strength, blur_fraction=0.01, mask=reference,
        )
        context.add_panorama(ContextKey.PANORAMA_TERRAIN_DELIT, delit)
        self._save_debug_step(cfg, "environment", "delit_panorama", delit)
        self.log_info(f"Environment panorama delit at strength {cfg.environment_delight_strength:.2f} for the backdrops")

    def _inlay_photo(self, context: PipelineContext, tile: PIL.Image.Image,
                     cfg: "TerrainTextureGenerationConfiguration") -> PIL.Image.Image:
        """The panorama layer carrying the photograph at its own resolution in the
        photographed cone. The panorama embeds the photo at about half its
        resolution (Rainier 1.84x, Paris 1.91x), which put blocky snow on the
        mountain from the capture camera. Photo pixels go everywhere in the cone
        but under real occluders, the same split _ground_colour_panorama uses."""
        from util.captured_cone import captured_cone_from_context, inlay_photo
        if cfg.panorama_inlay_max_width <= tile.width:
            return tile
        photo = context.input_image(ContextKey.INPUT)
        cone = captured_cone_from_context(context, tile.width, tile.height)
        if photo is None or cone is None or cone.scale_gain() <= 1.05:
            return tile
        keep = None
        occluder = (context.input_image(ContextKey.PANORAMA_FOREGROUND_OCCLUDER_MASK)
                    or context.input_image(ContextKey.PANORAMA_FOREGROUND_MASK))
        if occluder is not None:
            keep = np.asarray(occluder.image.convert("L").resize(tile.size, PIL.Image.NEAREST)) <= 127
        out = inlay_photo(tile, photo.image, cone, keep=keep, max_width=cfg.panorama_inlay_max_width)
        self.log_info(f"Panorama layer: photo inlaid at {out.width}x{out.height} "
                      f"({cone.scale_gain():.2f}x the panorama inside the cone)")
        return out

    def _delight_panorama_tile(
        self, tile: PIL.Image.Image, cfg: "TerrainTextureGenerationConfiguration",
        snow_mask: "np.ndarray | None" = None,
    ) -> PIL.Image.Image:
        """The panorama layer with its low-frequency shading divided out, so the
        client's own sun and sky light it the way they light every delit object
        beside it. The model runs on a downscaled copy; the correction it yields is
        a smooth gain field, so the tile's own resolution is untouched."""
        if not (cfg.delight_panorama_layer and cfg.use_intrinsic_delighting):
            return tile
        work_w = min(tile.width, 1536)
        work = tile.convert("RGB").resize((work_w, max(1, int(tile.height * work_w / tile.width))), PIL.Image.LANCZOS)
        self._init_intrinsics()
        try:
            result = self._intrinsics.intrinsic_images(
                Image(work), temp_path=self.temp,
                resolution=cfg.intrinsic_resolution, agg_num=cfg.intrinsic_agg_num,
            )
            albedo = result.albedo_image()
        except Exception as exc:
            self.log_info(f"Panorama layer delighting failed, keeping the lit panorama: {exc}")
            return tile
        finally:
            self._close_intrinsics()
        # Exposure reference from the ground half only: the sky is not something
        # this layer textures, and its brightness must not set the gain.
        ground = np.zeros((tile.height, tile.width), dtype=bool)
        ground[tile.height // 2:, :] = True
        delit = delight_preserving_chroma(
            tile, albedo, strength=cfg.intrinsic_delight_strength, blur_fraction=0.01,
            mask=ground,
        )
        self.log_info(
            f"Panorama layer delit at strength {cfg.intrinsic_delight_strength:.2f} "
            "(shading only, colour preserved)"
        )
        if snow_mask is not None and cfg.snow_lift > 0 and snow_mask.any():
            delit = self._lift_snow(tile, delit, snow_mask, cfg.snow_lift, cfg.snow_lift_chroma)
        return delit

    def _lift_snow(self, lit: PIL.Image.Image, delit: PIL.Image.Image, snow_mask: np.ndarray,
                   keep: float, chroma: float) -> PIL.Image.Image:
        """Snow pixels keep at least `keep` of their lit lightness and `chroma` of
        their chroma (Lab), feathered 3 px at the mask's edge."""
        from skimage import color as skcolor
        w, h = delit.size
        mask = np.asarray(PIL.Image.fromarray((snow_mask * 255).astype(np.uint8)).resize((w, h), PIL.Image.BILINEAR),
                          dtype=np.float32) / 255.0
        # Feathered at the edge, whole in the middle: the blur alone left the
        # patch's core at 0.7 and the lift short of its target.
        mask = np.clip(gaussian_filter(mask, 3.0) * 1.6, 0.0, 1.0)
        if mask.max() <= 0:
            return delit
        lit_lab = skcolor.rgb2lab(np.asarray(lit.convert("RGB").resize((w, h), PIL.Image.LANCZOS), dtype=np.float32) / 255.0)
        out_lab = skcolor.rgb2lab(np.asarray(delit.convert("RGB"), dtype=np.float32) / 255.0)
        target = out_lab.copy()
        target[..., 0] = np.maximum(out_lab[..., 0], keep * lit_lab[..., 0])
        target[..., 1:] = out_lab[..., 1:] * chroma
        lab = out_lab + (target - out_lab) * mask[..., None]
        before = float(np.median(out_lab[..., 0][mask > 0.5])) if (mask > 0.5).any() else float("nan")
        after = float(np.median(lab[..., 0][mask > 0.5])) if (mask > 0.5).any() else float("nan")
        rgb = np.clip(skcolor.lab2rgb(lab), 0.0, 1.0)
        self.log_info(f"Snow kept its brightness through the delighting: {int((mask > 0.5).sum())} px, "
                      f"L {before:.0f} -> {after:.0f} (lit {float(np.median(lit_lab[..., 0][mask > 0.5])):.0f})")
        return PIL.Image.fromarray((rgb * 255).astype(np.uint8), "RGB")

    def _supersample_patch(
        self,
        patch: PIL.Image.Image,
    ) -> PIL.Image.Image:
        """
        Swin2SR 2x `patch`'s RGB, then LANCZOS it back down to its own original
        size -- the same "render bigger, downsample for quality" trick used for
        Flux fills elsewhere (see _supersample_flux in panorama_inpainting/
        generation.py). Run right before compositing so the sharper, denoised
        result -- not the raw (optionally delit) patch -- is what gets pasted
        into the Pass 1 canvas and what the canvas's own background fill
        (_build_reference_canvas, which LANCZOS-stretches a copy of one patch up
        to the full tile) stretches from. Keeps the patch's own alpha (region
        mask) and size unchanged, so placement/canvas geometry is unaffected.
        Falls back to the input patch if supersampling errors on this crop.
        """
        self._init_supersampler()
        size = patch.size
        try:
            hq = self._samp.supersample(Image(patch.convert("RGB")), self.temp).image
        except Exception as exc:
            self.log_info(f"Patch supersampling failed, using un-supersampled patch: {exc}")
            return patch
        result = hq.resize(size, PIL.Image.LANCZOS)
        if patch.mode == "RGBA":
            result = result.convert("RGBA")
            result.putalpha(patch.split()[-1])
        return result

    @staticmethod
    def _fill_transparent(patch: PIL.Image.Image) -> PIL.Image.Image:
        """RGB of an RGBA patch with its transparent pixels filled from the opaque
        ones (push-pull), instead of dropping to black or to one flat mean. A
        near-field reference patch is cut from a top-down bake and so carries the
        unobserved wedges behind every occluder; black wedges seeded FLUX with
        black streaks, and a flat mean tiled into blotches."""
        from pipeline.terrain.pattern_texture import _push_pull
        if patch.mode != "RGBA":
            return patch.convert("RGB")
        rgba = np.asarray(patch, dtype=np.float32)
        alpha = np.clip(rgba[..., 3] / 255.0, 0.0, 1.0)
        if alpha.min() >= 0.99:
            return patch.convert("RGB")
        if alpha.max() <= 0.01:
            return patch.convert("RGB")
        filled = _push_pull(rgba[..., :3] / 255.0, alpha)
        return PIL.Image.fromarray((filled.clip(0, 1) * 255.0 + 0.5).astype(np.uint8), "RGB")

    def _patch_tile(
        self, panorama, type_map, region_val: int, depth, exclude_mask,
        cfg: "TerrainTextureGenerationConfiguration", debug_label: str,
    ) -> Optional[PIL.Image.Image]:
        """A detail tile cut from the photograph: the region's largest near-field
        patch, delit and supersampled, with its own half-rolled copy cross-faded in
        so its borders meet. Returns None when the region has no near-field pixels
        (see reference_max_distance_m) -- the caller falls back to FLUX."""
        patches = self._extract_reference_patches(
            panorama, type_map, region_val, patch_size=cfg.tile_size, num_patches=1,
            depth=depth, exclude_mask=exclude_mask,
            max_distance_m=cfg.reference_max_distance_m, require_near=True,
        )
        if not patches:
            return None
        patch = patches[0]
        self._save_debug_step(cfg, debug_label, "p1_near_patch", patch)
        if cfg.use_intrinsic_delighting:
            patch = self._delight_patch(patch, cfg)
            self._close_intrinsics()
        if cfg.use_patch_supersampling:
            patch = self._supersample_patch(patch)
            self._close_supersampler()
        # Outside the region mask the patch holds a neighbouring material or the
        # unobserved wedge behind an occluder; fill it from the region's own pixels.
        tile = make_tileable(self._fill_transparent(patch.convert("RGBA")))
        self._save_debug_step(cfg, debug_label, "p2_tileable", tile)
        return self._pack_local_height_channel(tile)

    def _generate_tileable_tile(
        self,
        prompt: str,
        cfg: TerrainTextureGenerationConfiguration,
        seed_offset: int,
        inpainter: Optional[InPainting] = None,
        debug_label: str = "tile",
    ) -> PIL.Image.Image:
        """
        Pure text-to-image tile generation for regions with no usable photo
        reference at all (either the whole scene has none, or this specific
        region has no trustworthy pixels in the baked photo).

        inpainter: override the stage's own self._inpainter. Defaults to
        self._inpainter.
        """
        inpainter = inpainter if inpainter is not None else self._inpainter
        T = cfg.tile_size
        seed = cfg.seed + seed_offset

        base_image = PIL.Image.new("RGB", (T, T), (128, 128, 128))
        full_mask = PIL.Image.new("L", (T, T), 255)
        generated = inpainter.inpaint(
            input_image=base_image,
            mask_image=full_mask,
            temp_path=self.temp,
            prompt=prompt,
            num_inference_steps=cfg.num_inference_steps,
            guidance_scale=cfg.guidance_scale,
            strength=1.0,
            seed=seed,
        )
        self._save_debug_step(cfg, debug_label, "05_pass2_raw", generated)

        result_img = self._seam_fix(generated, cfg, prompt, seed, inpainter=inpainter)
        self._save_debug_step(cfg, debug_label, "06_pass2_seamfixed", result_img)
        return self._pack_local_height_channel(result_img)

    def _generate_tileable_tile_high_fidelity(
        self,
        prompt: str,
        cfg: TerrainTextureGenerationConfiguration,
        seed_offset: int,
        panorama: Panorama,
        type_map: np.ndarray,
        region_val: int,
        depth: Optional[np.ndarray] = None,
        exclude_mask: Optional[np.ndarray] = None,
        inpainter: Optional[InPainting] = None,
        debug_label: str = "tile",
    ) -> PIL.Image.Image:
        """
        Two-pass tile generation guided by a few real crops of this region cut
        directly from the panorama's own pixels (_extract_reference_patches)
        — each a single contiguous, coherently-lit location — tiled edge to
        edge across the tile's interior (_build_reference_canvas) so Pass 1
        only has to genuinely outpaint a thin border ring, not extrapolate
        most of the tile from one small inset patch.

        If cfg.describe_material, the first patch is also captioned
        (_describe_material) and the prompt's subject is swapped for that
        description — e.g. "a close-up of cracked, sun-bleached mud with
        small pebbles" — in place of the generic per-region-type phrase in
        _BASE_PROMPTS, so generation is grounded in what this specific crop
        actually shows rather than just its coarse region label.

        Pass 1 (_pass1_extend_patch) extends them to fill the whole tile using
        them purely as guidance, not something to hard-preserve. Pass 2
        (below) then repaints the *entire* Pass-1 tile with FLUX + the
        FLUX_SEAMLESS_TEXTURE LoRA — including the original patch regions — to
        push toward genuine tileability and the photorealistic macro finish.
        Falls back to plain text generation if the region has no pixels at all.

        type_map: panorama-space per-pixel RegionType index array (see
        ContextKey.PANORAMA_REGION_TYPE_MAP_TERRAIN), used to locate crop candidates
        (see _extract_reference_patches).
        depth: optional panorama-aligned depth (ContextKey.PANORAMA_DEPTH),
        used to flatten each crop from its own real 3D points
        (Panorama.unwarp_box) instead of a plain perspective reprojection.
        None falls back to perspective_crop for every patch.
        inpainter: override the stage's own self._inpainter for Pass 2. Defaults
        to self._inpainter.
        debug_label: filename prefix for step-by-step debug images (see
        _save_debug_step), typically the region label (e.g. "ground").
        """
        pass2_inpainter = inpainter if inpainter is not None else self._inpainter
        T = cfg.tile_size
        seed = cfg.seed + seed_offset

        n = max(1, cfg.num_reference_patches)
        patch_size = max(16, int(T * cfg.reference_patch_fraction / math.sqrt(n)))
        patches = self._extract_reference_patches(
            panorama=panorama,
            type_map=type_map,
            region_val=region_val,
            patch_size=patch_size,
            num_patches=n,
            depth=depth,
            exclude_mask=exclude_mask,
            max_distance_m=cfg.reference_max_distance_m,
        )
        if not patches:
            return self._generate_tileable_tile(prompt, cfg, seed_offset, inpainter=pass2_inpainter, debug_label=debug_label)
        for i, p in enumerate(patches):
            self._save_debug_step(cfg, debug_label, f"01_reference_patch_{i}", p)

        if cfg.use_intrinsic_delighting:
            patches = [self._delight_patch(p, cfg) for p in patches]
            for i, p in enumerate(patches):
                self._save_debug_step(cfg, debug_label, f"01b_reference_patch_delit_{i}", p)
            self._close_intrinsics()

        if cfg.use_patch_supersampling:
            patches = [self._supersample_patch(p) for p in patches]
            for i, p in enumerate(patches):
                self._save_debug_step(cfg, debug_label, f"01c_reference_patch_supersampled_{i}", p)
            self._close_supersampler()

        # A region whose cover is geometry (see understorey_types) is retextured as
        # what lies under it: its photo patches are grass, so their caption would ask
        # for grass again, and the repaint has to move further from them.
        understorey = RegionType(region_val).label in cfg.understorey_types
        pass2_strength = cfg.understorey_strength if understorey else cfg.reference_strength
        if understorey:
            self.log_info(f"{debug_label}: understorey tile -> \"{prompt[:80]}...\" at strength {pass2_strength:.2f}")
        elif cfg.describe_material:
            material_description = self._describe_material(patches[0])
            if material_description:
                prompt = self._material_prompt(material_description)
                self.log_info(f"{debug_label}: material caption -> \"{material_description}\"")
            self._close_captioner()

        pass1_image = self._pass1_extend_patch(patches, prompt, cfg, seed, debug_label)
        self._save_debug_step(cfg, debug_label, "04_pass1_result", pass1_image)

        # Pass 2: FLUX + LoRA repaints the whole tile again, full mask — free to change
        # anything, including the original patch region, since Pass 1 already gave the
        # whole canvas plausible real-texture coverage. reference_strength is the only
        # thing anchoring this to Pass 1's content rather than inventing something else.
        full_mask = PIL.Image.new("L", (T, T), 255)
        generated = pass2_inpainter.inpaint(
            input_image=pass1_image,
            mask_image=full_mask,
            temp_path=self.temp,
            prompt=prompt,
            num_inference_steps=cfg.num_inference_steps,
            guidance_scale=cfg.guidance_scale,
            strength=pass2_strength,
            seed=seed,
        )
        self._save_debug_step(cfg, debug_label, "05_pass2_raw", generated)

        # Pass 3: detail recovery — the two inpainting passes can soften the
        # reference crop's crisp stones/grass structure, so restore local contrast.
        result_img = generated.filter(PIL.ImageFilter.UnsharpMask(radius=2, percent=150, threshold=1))
        result_img = PIL.ImageEnhance.Contrast(result_img).enhance(1.15)
        result_img = PIL.ImageEnhance.Sharpness(result_img).enhance(1.20)
        self._save_debug_step(cfg, debug_label, "06_pass2_sharpened", result_img)

        # Pass 4: nudge final colour statistics back toward the Pass-1 (real-texture-
        # grounded) tile, not just the small patch, since Pass 1 now covers the whole tile.
        if cfg.color_transfer_strength > 0.0:
            result_img = lab_color_transfer(
                source=pass1_image, target=result_img, strength=cfg.color_transfer_strength,
            )
        self._save_debug_step(cfg, debug_label, "07_pass2_final", result_img)

        # Pass 5: seam fix — last, deliberately, so it repairs the actual final tile
        # (post sharpen/contrast/colour-transfer) rather than being run in the middle and
        # then potentially re-disturbed by those later passes.
        result_img = self._seam_fix(result_img, cfg, prompt, seed, inpainter=pass2_inpainter)
        self._save_debug_step(cfg, debug_label, "08_pass2_seamfixed", result_img)

        return self._pack_local_height_channel(result_img)

    def _pass1_extend_patch(
        self,
        patches: list[PIL.Image.Image],
        prompt: str,
        cfg: "TerrainTextureGenerationConfiguration",
        seed: int,
        debug_label: str,
    ) -> PIL.Image.Image:
        """
        Extend `patches` to fill a whole tile_size canvas, using them purely
        as guidance (see cfg.pass1_inpainting_type for the LAMA vs FLUX
        choice).
        """
        T = cfg.tile_size
        use_lama = cfg.pass1_inpainting_type == "LAMA"
        canvas, mask, placements = self._build_reference_canvas(
            patches, T,
            feather_px=0.0 if use_lama else cfg.mask_feather_px,
            border_fill_px=int(T * cfg.outpaint_border_fraction),
        )
        self._save_debug_step(cfg, debug_label, "02_pass1_canvas", canvas)
        self._save_debug_step(cfg, debug_label, "03_pass1_mask", mask)

        if use_lama:
            self._init_lama_inpainter()
            result = self._lama_inpainter.inpaint(input_image=canvas, mask_image=mask, temp_path=self.temp)
            # LaMa has no prompt to anchor colour/exposure and can drift away from its real
            # anchors, especially over the larger distances between multiple spread-out
            # patches -- nudge its whole fill back toward the real patches' own colour
            # statistics before compositing them back over it.
            if cfg.color_transfer_strength > 0.0:
                patches_ref = PIL.Image.fromarray(
                    np.concatenate([np.array(p.convert("RGB")) for p in patches], axis=0)
                )
                result = lab_color_transfer(source=patches_ref, target=result, strength=cfg.color_transfer_strength)
            self._close_lama_inpainter()
            # LaMa is trained to reproduce the unmasked region closely but isn't guaranteed
            # pixel-exact — composite the real patches back to be sure Pass 2 actually starts
            # from genuine material, not a LaMa approximation of it.
            return self._composite_patches_over(result, patches, placements, mask, T)

        # Plain FLUX img2img with the LoRA disabled: loosely guided by the patches (via
        # `image` + reference_strength) without hard-preserving them, and no seamless-
        # texture LoRA bias at this stage. Full mask -- nothing here is meant to be kept
        # verbatim, unlike the LaMa path where the mask is the only way to reference the
        # patches at all.
        self._inpainter.set_lora_enabled(False)
        try:
            full_mask = PIL.Image.new("L", (T, T), 255)
            return self._inpainter.inpaint(
                input_image=canvas,
                mask_image=full_mask,
                temp_path=self.temp,
                prompt=prompt,
                num_inference_steps=cfg.num_inference_steps,
                guidance_scale=cfg.guidance_scale,
                strength=cfg.reference_strength,
                seed=seed,
            )
        finally:
            self._inpainter.set_lora_enabled(True)

    @staticmethod
    def _build_reference_canvas(
        patches: list[PIL.Image.Image],
        tile_size: int,
        feather_px: float,
        border_fill_px: int = 0,
    ) -> tuple[PIL.Image.Image, PIL.Image.Image, list[tuple[int, int, int, int]]]:
        """
        Tile `patches` across a simple row-major grid sized to fill the
        tile's whole interior (tile_size minus a border_fill_px ring on
        every side) edge to edge, each resized up to its own cell — 1 patch
        fills the entire interior; more are tiled with no gaps between them.
        Only border_fill_px's ring is left for Pass 1 to actually generate.

        This makes Pass 1 a genuine, bounded outpaint (extend real photo
        content a little past its own edge) instead of extrapolating most of
        the tile from a small inset island of real content while marking the
        rest "generate" regardless of how plausible a background preview
        looks there — both LaMa and diffusion inpainting zero out or heavily
        denoise whatever sits under a "generate" pixel before it's ever
        conditioned on, so a bigger genuinely-real interior is the only fix
        that actually changes what the model sees, not better pixels under a
        mask it never looks at.

        The mask is black (0, keep) over each cell's genuine same-region
        pixels (from the resized patch's own alpha channel — see
        _extract_reference_patches), white (255, generate) everywhere else —
        any non-region sliver inside a cell, plus the whole outer ring —
        boundary Gaussian-feathered (when feather_px > 0) so the transition
        blends rather than leaving a hard rectangular seam. Used as-is by the
        LaMa Pass-1 path (real inpainting mask); the FLUX Pass-1 path only
        uses the canvas and builds its own full-white mask, since it never
        asks the model to hard-preserve anything.

        The outer ring's own background (before Pass 1 fills it) is a
        reflect-padded extension of the interior mosaic, not a fresh blurry
        stretch of one patch across the whole tile — relevant only to the
        FLUX Pass-1 fallback (ordinary img2img actually uses it as a
        starting point); LaMa ignores background pixels under "generate"
        entirely and reconstructs purely from context.

        Returns (canvas RGB, mask L, placements — (offset_y, offset_x, w, h)
        per patch in `patches`' own order, for _composite_patches_over to
        restore them verbatim afterwards).
        """
        T = tile_size
        n = len(patches)
        cols = max(1, math.ceil(math.sqrt(n)))
        rows = max(1, math.ceil(n / cols))
        interior = max(1, T - 2 * border_fill_px)
        base_cell_w = max(1, interior // cols)
        base_cell_h = max(1, interior // rows)

        canvas_arr = np.zeros((T, T, 3), dtype=np.uint8)
        mask_arr = np.full((T, T), 255, dtype=np.uint8)
        placements: list[tuple[int, int, int, int]] = []

        for i, patch in enumerate(patches):
            r, c = divmod(i, cols)
            # Last row/column absorbs the integer-division remainder so the grid
            # exactly fills `interior` with no gap or overshoot.
            w = base_cell_w if c < cols - 1 else interior - base_cell_w * (cols - 1)
            h = base_cell_h if r < rows - 1 else interior - base_cell_h * (rows - 1)
            oy = border_fill_px + r * base_cell_h
            ox = border_fill_px + c * base_cell_w

            resized = patch.resize((w, h), PIL.Image.LANCZOS)
            canvas_arr[oy:oy + h, ox:ox + w] = np.array(
                TerrainTextureGenerationStage._fill_transparent(resized)
            )
            keep = (
                np.array(resized.split()[-1]) > 127
                if resized.mode == "RGBA" else np.ones((h, w), dtype=bool)
            )
            mask_arr[oy:oy + h, ox:ox + w][keep] = 0
            placements.append((oy, ox, w, h))

        if border_fill_px > 0:
            b = border_fill_px
            interior_arr = canvas_arr[b:T - b, b:T - b]
            canvas_arr = np.pad(interior_arr, ((b, b), (b, b), (0, 0)), mode="reflect")

        canvas = PIL.Image.fromarray(canvas_arr)
        mask = PIL.Image.fromarray(mask_arr, "L")
        if feather_px > 0:
            mask = mask.filter(PIL.ImageFilter.GaussianBlur(radius=feather_px))

        return canvas, mask, placements

    @staticmethod
    def _composite_patches_over(
        generated: PIL.Image.Image,
        patches: list[PIL.Image.Image],
        placements: list[tuple[int, int, int, int]],
        mask: PIL.Image.Image,
        tile_size: int,
    ) -> PIL.Image.Image:
        """
        Paste the real reference patches back over the generated tile, at the
        same grid cells and with the same feathered mask used to build the
        input canvas (_build_reference_canvas) — `1 - mask` is exactly the
        right blend weight, since `mask` is generate(255)/keep(0). This is the
        actual guarantee that the real patches survive and blend smoothly;
        see the call site for why the model's own mask handling can't be
        trusted to do this itself.
        """
        T = tile_size
        keep_weight = 1.0 - (np.array(mask, dtype=np.float32) / 255.0)
        gen_arr = np.array(generated.convert("RGB"), dtype=np.float32)
        patches_placed = np.zeros((T, T, 3), dtype=np.float32)
        for patch, (oy, ox, w, h) in zip(patches, placements):
            resized = patch.resize((w, h), PIL.Image.LANCZOS).convert("RGB")
            patches_placed[oy:oy + h, ox:ox + w] = np.array(resized, dtype=np.float32)

        blended = keep_weight[..., None] * patches_placed + (1.0 - keep_weight[..., None]) * gen_arr
        return PIL.Image.fromarray(blended.clip(0, 255).astype(np.uint8))

    def _seam_fix(
        self,
        generated: PIL.Image.Image,
        cfg: TerrainTextureGenerationConfiguration,
        prompt: str,
        seed: int,
        inpainter: Optional[InPainting] = None,
    ) -> PIL.Image.Image:
        """
        Circular-shift the tile by half its size so all four original tile
        edges land at the centre as a "+"-shaped seam, repair each arm of
        that cross separately (_seam_fix_band), then shift back.
        """
        if cfg.tile_seam_fix != "flux":
            # Offset-and-feather (make_tileable): FLUX's repainted band came back
            # at its own brightness, a visible frame around every repeat; the
            # cross-fade's soft bands are hidden by the client's stochastic tiling.
            return make_tileable(generated.convert("RGB"))
        inpainter = inpainter if inpainter is not None else self._inpainter
        T = cfg.tile_size
        arr = np.array(generated.convert("RGB"), dtype=np.uint8)
        half = T // 2
        shifted = np.roll(np.roll(arr, half, axis=0), half, axis=1)

        sw = max(2, int(T * cfg.seam_width_fraction / 2))
        shifted = self._seam_fix_band(
            shifted, axis=0, center=half, half_width=sw, cfg=cfg,
            prompt=prompt, seed=seed + 1000, inpainter=inpainter,
        )
        shifted = self._seam_fix_band(
            shifted, axis=1, center=half, half_width=sw, cfg=cfg,
            prompt=prompt, seed=seed + 1001, inpainter=inpainter,
        )

        result = np.roll(np.roll(shifted, -half, axis=0), -half, axis=1)
        return PIL.Image.fromarray(result)

    def _seam_fix_band(
        self,
        arr: np.ndarray,
        axis: int,
        center: int,
        half_width: int,
        cfg: TerrainTextureGenerationConfiguration,
        prompt: str,
        seed: int,
        inpainter: InPainting,
    ) -> np.ndarray:
        """
        Repair one arm of the seam cross -- axis=0: a horizontal band
        spanning the tile's full width at row `center`; axis=1: a vertical
        band spanning its full height at column `center`.

        Unlike inpainting the whole tile, this crops tightly around just the
        band (plus seam_fix_context_px of real surrounding pixels so FLUX has
        genuine texture to condition on, not a crop edge that reads as a hard
        image border), downscales that crop to seam_fix_max_size before
        inpainting, then LANCZOS's the result back up and feathers it into
        the original crop. Running FLUX directly at the tile's own full
        resolution on a strip this narrow tends to stamp a crisp, mismatched
        patch of new high-frequency noise right on the seam; downscaling
        first produces a smoother fill that actually blends into its real
        neighbours on both sides -- the same "crop, downscale, inpaint,
        upscale back" trick used for the skybox panorama's own wrap-seam
        repair (see skybox_inpainting's _sky_seam_inpaint /
        util.seam_repair.heal_wrap_seam's crop_context_px). Feathering the
        composite back over the original crop (rather than pasting the FLUX
        result verbatim) means real detail everywhere outside the band is
        untouched.

        arr: full tile, already rolled so the seam sits at `center`.
        Returns the tile with this one band repaired (same shape as `arr`).
        """
        T = arr.shape[0]
        context = cfg.seam_fix_context_px
        lo = max(0, center - half_width - context)
        hi = min(T, center + half_width + context)
        crop = arr[lo:hi, :] if axis == 0 else arr[:, lo:hi]
        crop_h, crop_w = crop.shape[:2]

        band_lo = (center - half_width) - lo
        band_hi = (center + half_width) - lo
        mask = np.zeros((crop_h, crop_w), dtype=np.uint8)
        if axis == 0:
            mask[max(0, band_lo):min(crop_h, band_hi), :] = 255
        else:
            mask[:, max(0, band_lo):min(crop_w, band_hi)] = 255
        if cfg.seam_dilation_px > 0:
            mask = (binary_dilation(mask, iterations=cfg.seam_dilation_px).astype(np.uint8) * 255)

        scale = min(1.0, cfg.seam_fix_max_size / max(crop_w, crop_h))
        fw = max(16, int(round(crop_w * scale)))
        fh = max(16, int(round(crop_h * scale)))
        crop_pil = PIL.Image.fromarray(crop)
        mask_pil = PIL.Image.fromarray(mask, "L")
        flux_input = crop_pil.resize((fw, fh), PIL.Image.LANCZOS) if scale < 1.0 else crop_pil
        flux_mask = mask_pil.resize((fw, fh), PIL.Image.NEAREST) if scale < 1.0 else mask_pil

        healed = inpainter.inpaint(
            input_image=flux_input,
            mask_image=flux_mask,
            temp_path=self.temp,
            prompt=prompt,
            num_inference_steps=cfg.num_inference_steps,
            guidance_scale=cfg.guidance_scale,
            seed=seed,
        )
        if scale < 1.0:
            healed = healed.resize((crop_w, crop_h), PIL.Image.LANCZOS)
        healed_arr = np.array(healed.convert("RGB"), dtype=np.float32)

        alpha = mask.astype(np.float32) / 255.0
        if cfg.seam_fix_feather_px > 0:
            alpha = gaussian_filter(alpha, sigma=cfg.seam_fix_feather_px)
            # A feather this wide relative to the (deliberately narrow) band washes its
            # whole peak down below 1.0 -- renormalise back up so the seam's own centre
            # still gets the fix at full strength; only the taper shape (the actual "wide,
            # soft transition") is what the blur is for. Same idiom as heal_seam.
            peak = float(alpha.max())
            if 0 < peak < 1.0:
                alpha = np.clip(alpha / peak, 0.0, 1.0)
        alpha = alpha[..., None]

        blended = crop.astype(np.float32) * (1.0 - alpha) + healed_arr * alpha
        result = arr.copy()
        if axis == 0:
            result[lo:hi, :] = blended.clip(0, 255).astype(np.uint8)
        else:
            result[:, lo:hi] = blended.clip(0, 255).astype(np.uint8)
        return result

    def _extract_reference_patches(
        self,
        panorama: Panorama,
        type_map: np.ndarray,
        region_val: int,
        patch_size: int,
        num_patches: int = 1,
        depth: Optional[np.ndarray] = None,
        exclude_mask: Optional[np.ndarray] = None,
        max_distance_m: float = 0.0,
        require_near: bool = False,
    ) -> list[PIL.Image.Image]:
        """
        Crop up to num_patches squares directly from the most solid, mutually
        distant areas of this region in the panorama's own equirectangular
        pixels. Each crop's bounding box is picked here in panorama pixel
        space; the box itself is then flattened one of two ways:

          - depth given (Panorama.unwarp_box): the box's own pixels are
            unprojected forward into real 3D points, a local plane is fit to
            that small point cluster, and the box is rasterized onto it —
            removes true oblique-view foreshortening (the ground here was
            genuinely photographed at an angle), not just equirect
            distortion. Falls back to perspective_crop for a given patch if
            there aren't enough valid depth points in its box (see
            unwarp_box's min_points) or its points are too close to
            collinear to fit a plane.
          - depth is None: Panorama.perspective_crop (rectilinear
            reprojection) — removes the equirect stretch only, not
            foreshortening from viewing angle.

        Either way, nothing is ever resampled onto a world-space grid larger
        than this one box. These are guidance patches pasted into a larger
        tile canvas (see _build_reference_canvas), not necessarily the full
        tile.

        A patch's bounding box is picked for being deep inside this region,
        but a square box isn't guaranteed to be *entirely* this region right
        up to its edges (e.g. right at a boundary with another material).
        The same region mask used to find the box is reprojected alongside
        the colour (via perspective_crop's own `mask` argument) and returned
        as each patch's alpha channel, so _build_reference_canvas can treat
        only genuine same-region pixels as "real" and let anything else
        within the box's own footprint be regenerated instead of hard-
        preserved.

        An earlier version baked the *entire* panorama top-down (one
        world-space XZ grid spanning the whole terrain, one sample per grid
        cell) before cropping. That reprojection collapses to a radial/
        pinwheel singularity right around the camera — the single largest
        "ground" blob is almost always the area immediately around it — and
        stretches distant ground near the horizon into blocky artefacts,
        because a global grid has to back-sample the panorama from every
        cell, including ones arbitrarily close to that singularity.
        unwarp_box's local flattening doesn't have this problem even though
        it also rasterizes onto a grid: its grid only ever spans one already-
        solid, well-separated box, and it forward-projects that box's own
        pixels rather than back-sampling toward a singularity.

        A version before that scattered many small patches from anywhere in
        the region into a collage. That produced a hard-seamed, visibly
        patchy mosaic whenever the region spanned meaningfully different
        lighting or exposure (sunlit rock vs. shadow vs. a warm sunset glow,
        all the same region label) — each patch only feathered against its
        own mask boundary, never against its neighbours on the canvas, so
        adjacent patches could clash violently. A version after that used a
        single crop from one real, contiguous patch — inherently coherent,
        but with only one real colour/lighting anchor, generated fill can
        drift far from it. This version keeps the "one coherent crop per
        patch" property but samples num_patches of them, each from a
        distinct, well-separated location (via a distance transform over the
        region's panorama-space mask — the most "interior," safest point of
        whatever solid material is left, not just a bounding-box centre),
        so Pass 1 has more than one real anchor to match against wherever
        it's generating. Each area is excluded before picking the next one so
        patches don't overlap or crowd each other.

        Returns fewer than num_patches (down to an empty list) if there isn't
        enough distinct material of this type — the caller falls back to
        plain text-to-image generation if the list ends up empty.

        exclude_mask (bool, True = never pick from here — see _bake_reference):
        typically ObjectClear's own foreground-removal mask. Applied before the
        search starts, not just as a tie-breaker — a fabricated-fill region is
        often the most homogeneous ("solid") blob of its type in the whole
        panorama, so left unfiltered it would consistently win the distance-
        transform peak search over genuine, more textured real photo content.
        """
        H, W = type_map.shape
        region_mask = (type_map == region_val).astype(np.float32)
        remaining = region_mask > 0.5
        if exclude_mask is not None:
            remaining &= ~exclude_mask
        # Near field only (see reference_max_distance_m): a patch is a texture
        # sample, and the projection is only a texture sample within a few metres
        # of the camera. Falls back to the whole region when nothing of this type
        # is that close -- a far-only material still needs SOME reference.
        if max_distance_m > 0.0 and depth is not None and depth.shape == (H, W):
            near = np.isfinite(depth) & (depth > 1e-3) & (depth <= max_distance_m)
            near_remaining = remaining & near
            if distance_transform_edt(near_remaining).max() >= 4.0:
                remaining = near_remaining
                self.log_info(
                    f"  reference patches for region {region_val}: restricted to "
                    f"{int(near_remaining.sum()):,} px within {max_distance_m:.0f} m"
                )
            elif require_near:
                return []
            else:
                # Not the whole region: only pixels whose projection is sound, i.e.
                # one panorama pixel covers at most reference_max_footprint_m of
                # ground along its ray (depth x the pixel's angle over the sine of
                # the ray's dip; flat ground assumed, which is the case that
                # smears). The whole-region search on Paris -- a camera on a
                # bridge, no ground within 8 m -- picked the far quay at 60 m,
                # a radial smear of trees and a crowd, and FLUX dutifully made a
                # 1024 px tile of it that repeated as a grid across every bank.
                # With nothing sound left the caller generates from the prompt
                # alone, which is the honest fallback.
                max_fp = float(getattr(self.config, "reference_max_footprint_m", 0.0) or 0.0)
                if max_fp > 0.0:
                    lat = (0.5 - (np.arange(H) + 0.5) / H) * np.pi
                    dip = np.maximum(np.abs(np.sin(lat)), 0.02)[:, None]
                    footprint = np.where(np.isfinite(depth), depth, np.inf) * (np.pi / H) / dip
                    sound = remaining & (footprint <= max_fp)
                    if distance_transform_edt(sound).max() >= 4.0:
                        remaining = sound
                        self.log_info(
                            f"  reference patches for region {region_val}: nothing solid within "
                            f"{max_distance_m:.0f} m; restricted to {int(sound.sum()):,} px whose pixel "
                            f"covers at most {max_fp:.2f} m of ground"
                        )
                    else:
                        self.log_info(
                            f"  reference patches for region {region_val}: nothing solid within "
                            f"{max_distance_m:.0f} m and no pixel covers {max_fp:.2f} m of ground or less "
                            f"-- no photo reference (generated from the prompt alone)"
                        )
                        return []
                else:
                    self.log_info(
                        f"  reference patches for region {region_val}: nothing solid within "
                        f"{max_distance_m:.0f} m, searching the whole region (expect projection smear)"
                    )
        patches: list[PIL.Image.Image] = []

        for _ in range(max(1, num_patches)):
            if not remaining.any():
                break
            dist = distance_transform_edt(remaining)
            peak = float(dist.max())
            if peak < 4.0:   # nothing left big enough to be worth a patch
                break
            cy, cx = np.unravel_index(int(np.argmax(dist)), dist.shape)
            side = min(max(16, int(2 * peak)), H, W)
            half = side // 2
            sr0 = int(np.clip(cy - half, 0, H - side))
            sc0 = int(np.clip(cx - half, 0, W - side))

            box = [sc0, sr0, side, side]
            crop = (
                panorama.unwarp_box(depth, box, mask=region_mask, out_size=patch_size)
                if depth is not None else None
            )
            if crop is None:
                crop = panorama.perspective_crop(box, mask=region_mask).resize(
                    (patch_size, patch_size), PIL.Image.LANCZOS,
                )
            patches.append(crop)

            # Exclude this area (out to its own safe radius) so the next pick
            # lands somewhere distinct rather than immediately adjacent.
            yy, xx = np.ogrid[:H, :W]
            remaining &= (yy - cy) ** 2 + (xx - cx) ** 2 > peak ** 2

        return patches

    @staticmethod
    def _pack_local_height_channel(rgb_img: PIL.Image.Image) -> PIL.Image.Image:
        """
        Derive a seamless local micro-height/displacement map from the tile's
        own illumination detail and pack it into the alpha channel, so the
        terrain shader can do height-biased blending between layers (e.g.
        grass poking through the cracks between dirt clumps) instead of a
        flat linear cross-fade. A high-pass filter isolates local structural
        bumps (rocks, blades, grain) while removing the broad lighting
        gradient, since the tile is meant to be lit flat/overcast already.
        """
        gray = np.array(rgb_img.convert("L"), dtype=np.float32)
        # Wrap: every image packed here is a tile meant to repeat; a reflecting
        # filter broke the height at the edges (2-3.5x the interior step).
        high_freq = gray - gaussian_filter(gray, sigma=8.0, mode="wrap")

        h_min, h_max = high_freq.min(), high_freq.max()
        if h_max - h_min > 1e-5:
            height = (high_freq - h_min) / (h_max - h_min) * 255.0
        else:
            height = np.full_like(gray, 128.0)
        # Smooth slightly to avoid single-pixel flicker in the shader's blend weights.
        height = gaussian_filter(height, sigma=1.0, mode="wrap").clip(0, 255).astype(np.uint8)

        rgba = np.dstack([np.array(rgb_img.convert("RGB"), dtype=np.uint8), height])
        return PIL.Image.fromarray(rgba, "RGBA")

    # ── Debug output ─────────────────────────────────────────────────────────

    def _save_debug_step(
        self,
        cfg: "TerrainTextureGenerationConfiguration",
        debug_label: str,
        step_name: str,
        image: PIL.Image.Image,
    ) -> None:
        """
        Save one intermediate image of the generation process, if debugging is
        on. No-op unless both cfg.debug_save_steps and self.temp are set, so
        this is free to call liberally at every step without extra guards at
        each call site.
        """
        if not cfg.debug_save_steps or self.temp is None:
            return
        step_dir = self.temp / "texture_generation"
        step_dir.mkdir(parents=True, exist_ok=True)
        image.convert("RGB" if image.mode != "L" else "L").save(step_dir / f"{debug_label}_{step_name}.png")

    @staticmethod
    def _save_debug(material: SplatMaterial, path: "Path") -> None:
        """Write human-readable debug images alongside the raw splat files."""
        import numpy as np
        from PIL import Image as PILImage

        if not material.blend_maps:
            return

        # Distinct colours per layer for the dominant-region overlay
        palette = [
            (106, 190, 106),   # green
            (139, 90,  43),    # brown
            (80,  140, 200),   # blue
            (80,  80,  80),    # grey
            (200, 180, 100),   # tan
            (169, 80,  80),    # red-brown
            (160, 110, 180),   # purple
            (60,  180, 180),   # teal
        ]

        # Unpack all blend map channels into a list of weight arrays
        weight_arrays: list[np.ndarray] = []
        for bm in material.blend_maps:
            arr = np.array(bm).astype(np.float32) / 255.0   # (H, W, 4)
            for ch in range(4):
                if len(weight_arrays) < material.layer_count:
                    weight_arrays.append(arr[:, :, ch])

        if not weight_arrays:
            return

        h, w = weight_arrays[0].shape
        stack = np.stack(weight_arrays, axis=-1)   # (H, W, N)

        # Dominant-region colour map
        dominant_idx = stack.argmax(axis=-1)       # (H, W) — index of winning layer
        color_map = np.zeros((h, w, 3), dtype=np.uint8)
        for idx in range(material.layer_count):
            color_map[dominant_idx == idx] = palette[idx % len(palette)]
        PILImage.fromarray(color_map).save(path / "blend_dominant.png")

        # Per-layer greyscale weight maps
        for idx, layer in enumerate(material.layers):
            grey = (weight_arrays[idx] * 255).clip(0, 255).astype(np.uint8)
            PILImage.fromarray(grey, "L").save(path / f"blend_weight_{layer.name}.png")

    # ── Stage bookkeeping ─────────────────────────────────────────────────────

    def has_expected_output(self, context: PipelineContext) -> bool:
        return context.has_stage_output(ContextKey.TERRAIN_MATERIAL)

    def model_names(self) -> list[str]:
        names = InPainting.model_names(
            self.config.inpainting_type,
            lora_type=PanoramaLoraType.FLUX_SEAMLESS_TEXTURE if self.config.use_lora else None,
        )
        if self.config.pass1_inpainting_type == "LAMA":
            names = names + InPainting.model_names(InPaintingType.LAMA)
        if self.config.near_plate_m > 0.0:
            names = names + InPainting.model_names(InPaintingType.FLUX_DEV)
        if self.config.describe_material and self.config.use_photo_reference:
            names = names + [CaptioningModel.FLORENCE2.value]
        if self.config.use_intrinsic_delighting and self.config.use_photo_reference:
            names = names + ImageIntrinsics.model_names()
        if self.config.use_patch_supersampling and self.config.use_photo_reference:
            names = names + ImageSupersampling.model_names()
        return names

    def clean_up(self):
        if self._inpainter is not None:
            self._inpainter.close()
            self._inpainter = None
        # Normally already closed right after their one narrow use per region (see the
        # _close_* helpers above) -- these remain as a safety net for early-exit/exception
        # paths that skip past that point.
        self._close_lama_inpainter()
        self._close_intrinsics()
        self._close_supersampler()
        self._close_captioner()
        super().clean_up()

    def contribute_report(self, context: PipelineContext):
        from pipeline.report.report_section import ReportSection
        material: Optional[SplatMaterial] = context.splat_material(ContextKey.TERRAIN_MATERIAL)
        if material is None:
            return None
        cfg: TerrainTextureGenerationConfiguration = self.config
        return ReportSection(
            stage_name=self.name,
            title="Terrain Texture Generation",
            body=(
                f"High-quality seamlessly tileable textures were generated for "
                f"{material.layer_count} ground region(s) using FLUX inpainting "
                "(two-pass: full-mask generation then circular-shift seam repair). "
                f"Region weights were packed into {len(material.blend_maps)} RGBA "
                "blend map(s) for runtime per-region blending."
            ),
            images=[(layer.tile, layer.name) for layer in material.layers],
            stats={
                "Regions": ", ".join(l.name for l in material.layers),
                "Tile size": f"{cfg.tile_size} × {cfg.tile_size} px",
                "Blend maps": str(len(material.blend_maps)),
                "Blend map size": f"{cfg.blend_map_size} × {cfg.blend_map_size} px",
            },
        )
