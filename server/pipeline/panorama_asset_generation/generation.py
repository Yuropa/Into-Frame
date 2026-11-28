import json
import numpy as np
import torch
from logging import Logger
from typing import Any

from pipeline.pipeline_stage import PipelineStageConfiguration, PipelineStage
from pipeline.model_generation.model_generation import ModelGenerator, ModelGeneratorType
from pipeline.model_generation.model_generation_base import read_toward_camera
from pipeline.pipeline_context import PipelineContext, ContextKey
from pipeline.object_typing.categories import (
    ENVIRONMENT_CATEGORIES as _ENV_CATEGORIES, CategoryFilter, normalize_category,
    VEGETATION_CATEGORIES, GRASS_TUFT_CATEGORY, ALWAYS_MESH_CATEGORIES, OUTPAINTED_PLACEABLE_CATEGORIES,
)
from pipeline.grass_cover.cards import crossed_card_mesh, defringe_rgba, recolour_canvas_cast, reference_cut_side
from util.lod_metrics import angular_height_px_from_box
from pipeline.panorama_segmentation.panorama_region_result import RegionType
from PIL import Image as PILImage


# How far a candidate's width:height may disagree with its bucket's median before it
# is refused as that bucket's CARD TEXTURE -- see the card_sources block in _curate.
# Deliberately the same 4x as scene_generation's _MAX_MESH_ASPECT_RATIO, which asks
# the same question of a reconstruction against its detection: these are both "does
# this thing describe the subject it claims to", and there is no reason for the two
# to disagree about how much shape mismatch is too much.
_MAX_CARD_ASPECT_RATIO = 4.0


def _largest_consistent(pool: list[dict], reference: list[dict]) -> "dict | None":
    """Pick the highest-RESOLUTION candidate from `pool` whose shape fits its group.

    Used for both things this stage builds out of one crop: the card texture and
    the mesh representative. Both were previously taken from composite_score's
    ranking, and composite_score has no size term at all -- it ranks on
    confidence, fill ratio, depth proximity and occlusion -- so its winner is
    routinely the smallest usable crop in the group. For an image that is about
    to be stretched over metres of geometry, or fed to a single-view 3D
    reconstructor, pixel count is the property that decides whether the result is
    anything at all.

    `reference` supplies the aspect median the shape guard compares against, and
    is deliberately a different (wider) list than `pool`: the pool a mesh may be
    drawn from is already filtered down by distance, occlusion and size and can
    be a single entry, whose "median" says nothing. The group's whole candidate
    set is the stable shape reference.

    Returns None when nothing is measurable, so the caller can keep its old
    behaviour rather than being handed a bad pick.
    """
    def measurable(s) -> bool:
        b = s.get("box")
        return bool(b) and b[2] > 0 and b[3] > 0

    # Degenerate boxes are dropped, not clamped: a zero height gives an aspect of
    # 1/epsilon, which as a member of the list the median is taken over drags the
    # reference far enough to reject every real crop in the group.
    candidates = [s for s in pool if measurable(s)]
    if not candidates:
        return None
    shapes = sorted(s["box"][2] / s["box"][3] for s in reference if measurable(s)) \
        or sorted(s["box"][2] / s["box"][3] for s in candidates)
    median_aspect = shapes[len(shapes) // 2]

    def agrees(s) -> bool:
        aspect = s["box"][2] / s["box"][3]
        return max(aspect / median_aspect, median_aspect / aspect) <= _MAX_CARD_ASPECT_RATIO

    # If the guard rejects everything, the group has no self-consistent shape to
    # appeal to -- fall back to raw size rather than to nothing.
    shaped = [s for s in candidates if agrees(s)] or candidates
    return max(shaped, key=lambda s: s["box"][2] * s["box"][3])


def _delit_key(idx: int) -> str:
    """Asset name for a crop with its baked-in lighting removed.

    SceneGenerationStage prefers this over crop_{idx} when it exists, and the
    client resolves whichever name lands in Object3D.texture by string, so no
    client change is needed for a billboard to pick up the delit image.
    """
    return f"crop_delit_{idx}"
from util.device_utils import DeviceStrategy, preferred_device
from util.crop_scoring import composite_score, occlusion_score, mask_fill_ratio
from util.delight import delight_preserving_chroma
from util.image_utils import Image as UtilImage
from pipeline.segmentation.hires_crops import prefer_hires, is_photographed, CAPTURED_FOV_RESTRICTED_KEY
from pipeline.supersampling.image_supersampling import ImageSupersampling

# Written by ObjectCompletionStage (pipeline/object_completion/completion.py), which
# imports this module's curation helpers -- so the key is spelled here rather than
# imported from there.
_COMPLETE_KEY = "crop_complete_{idx}"
_REFERENCE_KEY = "crop_reference_{idx}"

# Super-resolved source crop, written by _source_crop the first time any consumer
# (delighting, meshing, cards) asks for a crop that is smaller than min_source_px.
_SR_KEY = "crop_sr_{idx}"
# {category_mesh_{class}_{bucket}: {"idx", "class", "bucket", "depth"}} for every
# group this stage chose a mesh representative for (see run()).
MESH_SOURCES_KEY = "mesh_sources"
# {mesh_key: [x, y, z]}: the unit direction from each reconstructed mesh to the
# photographer, in the mesh's own frame (model_generation_base.read_toward_camera).
# Scene Generation turns a photographed instance so this points at the capture
# point: the side the photograph shows is the side the viewer sees.
MESH_FRONTS_KEY = "mesh_fronts"
# What became of each mesh group: "mesh", or why it has none ("empty_mask",
# "meshify_failed"). Lets has_expected_output tell a group that was tried and fell
# back to its card or billboard from one that was never reached.
MESH_OUTCOMES_KEY = "mesh_outcomes"

# Widest a detection box may be relative to its height and still be believed as a
# picture of this class. A card or a reconstruction is a picture of the SUBJECT, and
# a 215x48 px box labelled "tree" (crop_29 on the Rainier run -- a strip of road the
# classifier's caption fallback called a tree) is not one: stretched over a 5 m
# conifer card it rendered as a grey smear on every tree_4 instance. Classes not
# listed have no useful prior (a bush, a rock or a boat can be any shape).
_MAX_WIDTH_OVER_HEIGHT: dict[str, float] = {
    "tree": 1.6, "plant": 1.6, "flower": 1.6, "person": 1.0, "tower": 0.8,
    "skyscraper": 1.0, "forest": 20.0,
}


def _opaque_fraction(image) -> float:
    """Share of an RGBA image's bounding box that is opaque."""
    rgba = image.rgba() if hasattr(image, "rgba") else getattr(image, "image", image).convert("RGBA")
    a = np.asarray(rgba.getchannel("A")) > 127
    if not a.any():
        return 0.0
    rows = np.flatnonzero(a.any(axis=1)); cols = np.flatnonzero(a.any(axis=0))
    return float(a[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].mean())


def _plausible_shape(obj_class: "str | None", box) -> bool:
    limit = _MAX_WIDTH_OVER_HEIGHT.get(obj_class or "")
    if limit is None or not box or box[3] <= 0:
        return True
    return (box[2] / box[3]) <= limit


# Classes whose crops are the thing itself (a crown of foliage), so their median
# colour is the class's colour. Not flowers: a flower crop is a patch of meadow
# around a bloom, and matching to it would turn the bloom green.
_COLOUR_FROM_PHOTO_CLASSES = {"tree", "bush", "shrub"}


def _match_rgba_colour(image: PILImage.Image, target, min_gain: float = 0.4, max_gain: float = 2.0):
    """Scale an RGBA image per channel so its opaque mean is `target`. Returns
    (image, mean before), or (image, None) when nothing is opaque."""
    arr = np.asarray(image.convert("RGBA"), dtype=np.float32)
    opaque = arr[..., 3] > 127
    if opaque.sum() < 16:
        return image, None
    before = arr[..., :3][opaque].mean(axis=0)
    gain = np.clip(np.asarray(target, dtype=np.float32) / np.maximum(before, 1.0), min_gain, max_gain)
    arr[..., :3] = np.clip(arr[..., :3] * gain, 0, 255)
    return PILImage.fromarray(arr.astype(np.uint8), "RGBA"), before


def _trim_ground_patch(image: PILImage.Image, spread: float = 2.5) -> "tuple[PILImage.Image, int]":
    """Clear the tuft of ground a generated tree stands on (the reference views
    are "a tree standing alone", drawn on a little mound of grass that a card
    then carries as a green skirt at its foot). The trunk is the narrowest
    opaque row in the bottom quarter; rows below it wider than `spread` times
    that are ground. Returns (image, rows cleared)."""
    arr = np.asarray(image.convert("RGBA")).copy()
    opaque = arr[..., 3] > 127
    rows = np.nonzero(opaque.any(axis=1))[0]
    if rows.size < 8:
        return image, 0
    top, bottom = int(rows[0]), int(rows[-1])
    widths = opaque.sum(axis=1)
    lower = np.arange(bottom - (bottom - top) // 4, bottom + 1)
    lower = lower[widths[lower] > 0]
    if lower.size == 0:
        return image, 0
    trunk_row = int(lower[np.argmin(widths[lower])])
    trunk = max(int(widths[trunk_row]), 1)
    cut = bottom
    while cut > trunk_row and widths[cut] > spread * trunk:
        cut -= 1
    if cut >= bottom:
        return image, 0
    arr[cut + 1:, :, 3] = 0
    return PILImage.fromarray(arr, "RGBA"), bottom - cut


class PanoramaAssetGenerationConfiguration(PipelineStageConfiguration):
    def __init__(
        self,
        name: str,
        device: torch.device,
        torch_dtype: Any,
        log: Logger,
        keys=None,
        seed: int = 0,
        billboard_distance_m: float = 10.0,
        min_mesh_angular_px: float = 90.0,
        far_mesh_angular_px: float = 270.0,
        level_tilted_meshes_deg: float = 35.0,
        min_view_depth_ratio: dict | None = None,
        viewer_px_per_degree: float = 34.0,
        generator_type: str = "SAM3D",
        category_generators: dict[str, str] | None = None,
        include_categories: list[str] | None = None,
        exclude_categories: list[str] | None = None,
        billboard_top_k: int = 4,
        score_weight_confidence: float = 0.35,
        score_weight_fill_ratio: float = 0.25,
        score_weight_depth: float = 0.25,
        score_weight_occlusion: float = 0.6,
        occlusion_covered_fraction_threshold: float = 0.35,
        occlusion_disqualify_fraction: float = 0.6,
        occlusion_depth_margin: float = 0.10,
        max_background_fraction: float = 0.5,
        mask_background_fraction: bool = True,
        use_intrinsic_delighting: bool = True,
        intrinsic_backend: str = "intrinsicdiffusion",
        intrinsic_delight_strength: float = 0.6,
        intrinsic_resolution: int = 768,
        intrinsic_agg_num: int = 2,
        max_mesh_faces: int = 8000,
        repair_meshes: bool = False,
        card_categories: list[str] | None = None,
        card_planes: int = 3,
        min_source_px: int = 384,
        refine_alpha: bool = True,
        max_sr_passes: int = 2,
        delight_blur_fraction: float = 0.02,
        always_mesh_classes: list[str] | None = None,
        outpainted_classes: list[str] | None = None,
        match_texture_colour: bool = True,
        min_class_likeness: float = 0.5,
        far_landmark_classes: list[str] | None = None,
    ):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        # See categories.ALWAYS_MESH_CATEGORIES: every bucket of these classes is
        # reconstructed, whatever its distance or size on screen.
        self.always_mesh_classes = frozenset(
            always_mesh_classes if always_mesh_classes is not None else ALWAYS_MESH_CATEGORIES
        )
        # Landmarks stand beyond the depth map's reach by nature (the Eiffel Tower
        # is a kilometre from the Seine bank), so "unmeasured depth" is no evidence
        # against them: they keep the sky test but skip the far-clamp one. Placed at
        # the clamp, angular size x distance still gives them the right size on screen.
        self.far_landmark_classes = frozenset(
            far_landmark_classes if far_landmark_classes is not None
            else ["tower", "monument", "landmark", "statue", "skyscraper", "lighthouse"]
        )
        # See Mesh.match_texture_colour.
        self.match_texture_colour = bool(match_texture_colour)
        # Vegetation meshes that rendered do not look like their class to CLIP
        # (scene.mesh_check) fall back to the card/billboard; 0 disables.
        self.min_class_likeness = float(min_class_likeness)
        # See hires_crops.is_photographed.
        self.outpainted_classes = frozenset(
            outpainted_classes if outpainted_classes is not None else OUTPAINTED_PLACEABLE_CATEGORIES
        )
        # Classes that get a crossed-card LOD alongside (or instead of) their
        # reconstruction, published under category_mesh_{class}_{bucket}_card.
        #
        # Vegetation, because that is where a camera-facing billboard fails and where
        # single-view reconstruction cannot succeed. SAM3D reconstructs a shallow
        # relief from one crop, which for a conifer is a card with the thickness of a
        # card -- measured at 0.083 and 0.097 of its second-largest extent on two runs
        # of the Rainier capture, rejected as a sheet by SceneGenerationStage, and
        # every tree fell back to a quad that turns to face the viewer. In stereo, at
        # the distance trees actually stand, that quad reads as flat and swings as the
        # head moves. Three fixed planes carry the same photograph with parallax
        # between them and cost 12 triangles.
        #
        # grass_tuft is excluded because GrassCoverStage builds its own cards from
        # exemplar patches and applies a blade silhouette to them; these crops are
        # already alpha cutouts of one instance and need no silhouette.
        self.card_categories = frozenset(
            card_categories if card_categories is not None
            else (VEGETATION_CATEGORIES - {GRASS_TUFT_CATEGORY})
        )
        self.card_planes = int(card_planes)
        # Super-resolve any source crop whose longer side is under this before it is
        # delit, reconstructed or put on a card. The crops the scene is built from
        # are small: on the Rainier run the flower that fills 388 instances came from
        # a 47x125 px cutout and the plant card from 21x128 px, and SAM3D given that
        # few pixels returns a different object (a pancake the shape gates then
        # refuse). Swin2SR is 2x per pass; max_sr_passes bounds the cost (and the
        # amount of invented detail) at 4x. 0 disables.
        self.min_source_px = int(min_source_px)
        # BiRefNet matte in place of the detection mask on every card/billboard source.
        self.refine_alpha = bool(refine_alpha)
        self.max_sr_passes = int(max_sr_passes)
        # Low-pass radius of the shading estimate delighting divides out, as a
        # fraction of the crop's longer side -- see util.delight.
        self.delight_blur_fraction = float(delight_blur_fraction)
        # Face budget per category mesh. SAM3D returns its reconstruction undecimated
        # and nothing here used to touch it, which is affordable for a hero object and
        # is not what these are: a category mesh is shared by every instance of its
        # (class, bucket), and those run to four figures. Measured on the Rainier
        # capture -- category_mesh_flower_0 at 348,650 faces x 1,187 placed instances
        # is 414 M triangles on its own, and the scene's category meshes totalled
        # 961 M across 21,185 objects.
        #
        # GrassCoverStage already reached this conclusion for its own assets and set
        # max_near_mesh_faces to 4000, measuring p95 surface error at 0.19% of the
        # bounding-box diagonal there (8000 -> 0.12%). 8000 here because these are
        # subjects the viewer looks AT rather than ground cover underfoot, and because
        # Mesh.decimate returns the original untouched when it is already inside
        # budget -- so a small asset pays nothing. 0 disables.
        self.max_mesh_faces = int(max_mesh_faces)
        # Run Mesh.repair() (Poisson reconstruction + MeshFix) on each reconstruction
        # before decimating it. OFF, because it is what makes every category mesh
        # untextured.
        #
        # Poisson reconstruction discards the input topology, so a UV-mapped texture
        # cannot survive it -- repair() bakes the texture down to per-vertex colour
        # instead and returns a colour-only mesh. Every category mesh in a run
        # therefore shipped with zero materials and zero images, wearing one averaged
        # RGB per vertex over a 4000-vertex budget. Reported on the Paris capture as
        # the Seine riverboats being untextured: SAM3D reconstructs each one from its
        # crop with hull lettering, windows and railings baked into a texture atlas
        # (with_texture_baking=True, see ModelGenerator.meshify) and repair() threw
        # all of it away before the mesh ever reached the client.
        #
        # Off is also safe on the geometry side, which is the only thing repair()
        # was ever for: this stage's generator is SAM3D, whose own postprocessing
        # already runs a decimation + pymeshfix hole-filling pass before it bakes
        # the texture (see setup_sam3d's simplify= patch in scripts/setup.sh), so
        # the watertightness repair() is chasing has largely already happened
        # upstream -- on the topology the UVs actually belong to. Meshes that come
        # back WITHOUT a texture (the OOM fallback path retries vertex-colour-only)
        # are still repaired regardless of this flag: there is nothing to lose.
        #
        # Turn back on to bisect against the old behaviour, or if a reconstruction
        # renders with holes that SAM3D's own pass did not close.
        self.repair_meshes = bool(repair_meshes)
        # Strip the baked-in sun out of the crops that become billboards and
        # category meshes, the same way TerrainTextureGenerationStage already
        # strips it out of its reference patches -- and, critically, by the same
        # amount.
        #
        # This is the colour mismatch between objects and the ground they stand
        # on. Both come from the same panorama pixels, but they arrive at the
        # renderer through paths that disagree about what a texture IS: terrain
        # reference patches are blended 60% toward IntrinsicDiffusion's predicted
        # albedo, while object crops were passed through raw, at full baked
        # lighting. The client then lights BOTH again with the estimated sun and
        # ambient probe (SceneParamManager.ApplySun), so the same tree photographed
        # once renders at one brightness and saturation baked into the terrain
        # texture and a visibly different one as a billboard beside it -- reported
        # on the Rainier capture as background trees not matching the terrain's.
        #
        # Delighting objects rather than re-lighting terrain is the direction that
        # is also more correct: a renderer applying its own light wants albedo, not
        # a photograph of a lit surface. Matching strengths matters more than the
        # absolute value -- keep this equal to the terrain stage's own
        # intrinsic_delight_strength, and change them together.
        self.use_intrinsic_delighting = bool(use_intrinsic_delighting)
        # See pipeline.intrinsic_images.image_intrinsics.ImageIntrinsics.BACKENDS.
        self.intrinsic_backend = str(intrinsic_backend)
        self.intrinsic_delight_strength = float(intrinsic_delight_strength)
        self.intrinsic_resolution = int(intrinsic_resolution)
        self.intrinsic_agg_num = int(intrinsic_agg_num)
        # A detection whose box is mostly BACKGROUND is not an object, whatever it
        # got typed as. Two independent readings of "background", both already
        # computed by earlier stages, and a box failing either is rejected:
        #
        #   sky      -- fraction of the box PanoramaRegionStage types RegionType.SKY
        #   unmeasured depth -- fraction of the box sitting at the panorama depth
        #                       map's far clamp (max_depth_m, 100 m). Depth there is
        #                       not a measurement; it is the value assigned to
        #                       everything the map could not place, and 43% of a
        #                       typical panorama is at it.
        #
        # This is the gate that matters for the "large floating object" failure,
        # because the two defects compound. Size is angular_extent x depth (see
        # scene_generation/projection.py), so a box the depth map could not measure
        # is not merely mispositioned -- its metre size is angular_extent x 100,
        # a fabricated number that grows with how far away the thing looked.
        # Measured across five captures, every object over 10 m came from such a
        # box: a 38 m "lighthouse" of blank sky standing in the sea (Shark Fin
        # Cove), an 11.7 m moon hanging over a meadow (Mount Rainier), and in one
        # Paris capture a 37 m tower, a 21 m boat, a 16 m boat and a 14 m boat, all
        # at 99.9 m median depth with 59-100% of their pixels at the clamp.
        #
        # 0.5 rather than something stricter because a real structure legitimately
        # silhouettes against sky: over those same captures the genuine buildings
        # and boats measured 0.00-0.47 on both fractions and the rejects 0.54-1.00.
        # 1.0 disables the gate.
        self.max_background_fraction = float(max_background_fraction)
        # Measure both fractions over the detection's own alpha MASK rather than over
        # the whole bounding box.
        #
        # The box form asks "how much of this rectangle is background", which is the
        # wrong question for anything that does not fill its rectangle. An open
        # lattice is the extreme case and it is exactly what the gate lost: the Eiffel
        # Tower on the Paris capture is a clean 126x529 SAM cutout of a tower, and its
        # BOX reads 60% sky / 65% unmeasured depth purely because you can see through
        # it. Its own pixels read 2% and 10%. It was rejected as background, and the
        # capture's one landmark never reached the scene.
        #
        # Nothing else moves. Replayed over the five sample captures' stored region
        # maps, depth maps and crops, all 107 boxes the box form rejects: exactly two
        # verdicts flip the permissive way, both Paris towers -- the Eiffel Tower
        # (0.02/0.10 by mask) and a second real tower (0.08/0.04). The other 105 read
        # the same way through their masks and stay rejected: the blank-sky
        # "lighthouse" at 1.00/1.00, the sky "aircraft", the "boats" in the clouds.
        # One flips the strict way, and is a correction too -- Iceland's aircraft::0
        # representative is a featureless grey blob of cloud, 54% sky by mask.
        #
        # false restores the box form for bisecting. Note this is only ever a
        # fallback, not a switch: a detection with no crop, or with a crop that has no
        # alpha, is still measured over its whole box.
        self.mask_background_fraction = bool(mask_background_fraction)
        self.billboard_distance_m = float(billboard_distance_m)
        # A group only earns a bespoke category mesh if some instance of it
        # subtends at least this many display pixels of HEIGHT. Meshing is
        # otherwise gated on distance alone (billboard_distance_m), which lets a
        # tiny-but-close subject through -- e.g. foreground alpine-meadow flowers
        # sit 0.6-1 m from the camera yet each occupy only 20-80 px of the frame
        # and, split into a bucket per colour, spawn a separate 3D mesh apiece
        # (observed: 7 flower meshes, several from singleton buckets, one from a
        # conf-0.03 "sheep in grass" miscrop). Bespoke meshes are meant for
        # prominent subjects; anything below this stays billboard-only (its pool
        # is still curated, so it isn't dropped -- just not meshified). 0 disables
        # the size gate (distance-only, prior behaviour).
        #
        # Replaced min_mesh_area_fraction, which measured the same intent as box
        # AREA over panorama area. Area is the wrong axis for the same reason
        # SceneGenerationStage scales meshes by height: an equirect box's width
        # depends on the subject's yaw relative to the camera and its height does
        # not, so an area gate rejects a broadside subject and admits the same
        # subject seen edge-on. Height is measured directly off the box with no
        # depth sample involved -- an equirect row IS an angle. See
        # util/lod_metrics.py.
        #
        # MUST STAY BELOW SceneGenerationStage's own min_mesh_angular_px, and by a
        # wide margin, or a group gets meshed here and nothing renders the asset.
        # The two are not the same measurement: this one is the RAW detected
        # angle, while Scene Generation measures the placed size, which carries
        # object_scale.py's correction on top (4.45x on the Rainier capture, and
        # it is fitted per run, so the ratio is not a constant to tune against).
        # 60 px here against 250 px there leaves room for a correction as low as
        # ~0.25x before the ordering inverts.
        self.min_mesh_angular_px = float(min_mesh_angular_px)
        # A subject beyond billboard_distance_m is still reconstructed when its box
        # stands this many display pixels tall: Shark Fin's sea stack, the subject of
        # the photograph, is 17 degrees of the view at 60.1 m and stood as a billboard
        # because the distance gate is 60.0. Plants are left out (Species Assets builds
        # those). 0 keeps the distance gate alone.
        self.far_mesh_angular_px = float(far_mesh_angular_px)
        # The reconstructor returns its own guess at where the camera stood. When that
        # is further than this from level, the mesh is turned until it is level: the
        # photographs are taken standing, and a rock face "seen from 73 degrees below"
        # is a rock face lying on the ground (Shark Fin's rock_0: a slab 0.18 thick,
        # the crop's outline when seen from above). 0 leaves the pose as returned.
        self.level_tilted_meshes_deg = float(level_tilted_meshes_deg)
        # Class -> the least depth along the view, as a fraction of the smaller of the
        # mesh's width and height. One photograph says nothing about how deep a rock
        # is, and the reconstructor's answer is often a shell; a boulder or a stack is
        # about as deep as it is wide.
        self.min_view_depth_ratio = {str(k).lower(): float(v) for k, v in
                                     (min_view_depth_ratio if min_view_depth_ratio is not None else {"rock": 0.6}).items()}
        # Display angular resolution the threshold above is quoted against; must
        # match Scene Generation's for the two to be comparable at all.
        self.viewer_px_per_degree = float(viewer_px_per_degree)
        self.generator_type = ModelGeneratorType[generator_type.upper()]
        # Per-class override of generator_type ({class: generator name}). SAM3D bakes
        # the photograph onto a single coherent surface and is the right tool for
        # anything rigid (boats, bridges, people, furniture), but reconstructs foliage
        # as a relief sheet; TRELLIS.2 is generative and gives a plant volume with
        # stems and heads, at the cost of needing several draws and repainting the
        # object from its prior. Route by what the object is.
        self.category_generators = {
            str(k).lower(): ModelGeneratorType[str(v).upper()]
            for k, v in (category_generators or {}).items()
        }
        self.category_filter = CategoryFilter(include_categories, exclude_categories)
        self.billboard_top_k = billboard_top_k
        self.score_weight_confidence = score_weight_confidence
        self.score_weight_fill_ratio = score_weight_fill_ratio
        self.score_weight_depth = score_weight_depth
        self.score_weight_occlusion = score_weight_occlusion
        self.occlusion_covered_fraction_threshold = occlusion_covered_fraction_threshold
        self.occlusion_disqualify_fraction = occlusion_disqualify_fraction
        self.occlusion_depth_margin = occlusion_depth_margin


class PanoramaAssetGenerationStage(PipelineStage):
    """
    For each (class, bucket) visual-similarity group present in the scene (see
    ObjectCategoryClusteringStage -- bucket sub-divides a class into visually
    distinct variants, e.g. flower colors), curates a top-K billboard crop pool
    (billboard_top_k, ranked by the same composite score regardless of
    distance -- SceneGenerationStage draws from this pool at ANY distance) and,
    if any instance of the group is closer than billboard_distance_m, meshifies
    its best-scoring eligible instance as category_mesh_{class}_{bucket}.
    Groups where every instance is farther than billboard_distance_m stay
    billboard-only.

    metadata_{i}['position_only'] (ObjectCategoryClusteringStage -- a low-confidence
    crop visually corroborated against some class, trusted only for its world
    position) is always excluded here: never a mesh representative, never in a
    billboard pool, regardless of its class/bucket/score. So is
    metadata_{i}['synthetic'] (DistributionSynthesisStage's painted points, which
    run before this stage and are already counted in OBJECT_COUNT) -- a painted
    point has no crop of its own and only ever consumes a pool, never supplies one.

    Reads:  ContextKey.OBJECT_COUNT, metadata_{i} (with 'class', 'bucket', 'box'),
            crop_{i}, ContextKey.PANORAMA_OBJECT_DEPTH (depth on the ORIGINAL panorama,
            matching what objects were detected against), ContextKey.PANORAMA
    Writes: category_mesh_{class}_{bucket} for each qualifying group,
            "billboard_pools" ({"{class}::{bucket}": [idx, ...]}) for every group
    Config: billboard_distance_m (default 10.0 m), billboard_top_k (default 4),
            min_mesh_angular_px (default 90 -- a group whose largest box subtends
            less screen height than this stays billboard-only),
            viewer_px_per_degree (default 34.0 -- display the above is quoted in),
            generator_type (default SAM3D),
            category_generators (default {} -- {class: generator} overrides, e.g.
            flower/plant/bush -> TRELLIS),
            max_mesh_faces (default 8000 -- per-mesh face budget; 0 disables)
    """

    @classmethod
    def config_class(cls):
        return PanoramaAssetGenerationConfiguration

    def __init__(self, config: PanoramaAssetGenerationConfiguration) -> None:
        super().__init__(config)
        self.preferred_device, _ = preferred_device(DeviceStrategy.MEMORY)
        # Swin2SR client for _source_crop's super-resolution; opened on first use,
        # closed before SAM3D takes the GPU and again in clean_up.
        self._samp = None
        self._matter = None

    def run(self, context: PipelineContext) -> PipelineContext:
        object_count = context.input_object(ContextKey.OBJECT_COUNT)
        if not object_count:
            self.log_info("No objects to process, skipping")
            return context

        panorama_depth = context.input_depth(ContextKey.PANORAMA_OBJECT_DEPTH)
        panorama = context.input_panorama(ContextKey.PANORAMA)
        pano_w = panorama.width if panorama is not None else None
        pano_h = panorama.height if panorama is not None else None

        # The ORIGINAL panorama's region typing (not the _terrain one, which is
        # derived from the object-removed panorama and so has nothing to say about
        # where the objects were). Optional: absent, the background gate falls back
        # to its depth half alone.
        region_type_depth = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP)
        region_type_map = region_type_depth.depth if region_type_depth is not None else None

        (group_best, billboard_pools, card_sources, skipped_debug,
         disqualified_debug, synthetic_skipped) = self._curate(
            object_count, context.input_object, context.input_image, panorama_depth, pano_w, pano_h,
            region_type_map=region_type_map,
        )

        context.add_object("billboard_pools", billboard_pools)
        # Which crop each category mesh is (or would be) reconstructed from, so a
        # later stage can re-reconstruct a group with a different generator and
        # shadow this stage's mesh under the same key (TreeMeshGenerationStage does
        # this for the tree-like groups, whose single-view SAM3D result is a sheet).
        context.add_object(MESH_SOURCES_KEY, {
            f"category_mesh_{obj_class}_{bucket}": {
                "idx": int(idx), "class": obj_class, "bucket": int(bucket),
                "depth": float(depth) if depth is not None else None,
            }
            for (obj_class, bucket), (idx, depth, _score) in group_best.items()
        })
        # Detections this stage judged to be BACKGROUND rather than objects, handed
        # forward so SceneGenerationStage can decline to place them.
        #
        # max_background_fraction already identifies them correctly -- the whole
        # "large floating object" failure it was built for -- but it only gated what
        # this stage BUILDS. Scene Generation places every surviving metadata_{i}
        # regardless of whether an asset was curated for it, so a detection rejected
        # here still arrived in the scene, just without a curated pool behind it.
        # Measured on the Rainier capture (2026-08-17 13:33 run), all three of them
        # standing on the mountainside at 60-96 m: a 20.3 x 7.7 m "aircraft" with 74%
        # of its box at the depth clamp, a 16.7 x 8.5 m "animal" at 67%, and a
        # 4.8 x 9.2 m "person" whose box is 100% sky AND 100% unmeasured depth.
        #
        # Only the `background` reason travels. The others must not: `environment`
        # and `indeterminate` are already skipped independently by Scene Generation,
        # `category_filter` is a rendering preference rather than a claim the thing
        # is not real, and `position_only`/`too_small_for_mesh` are explicitly still
        # meant to be placed (as billboards) -- forwarding those would empty the scene.
        context.add_object(
            "background_rejected",
            sorted({d["idx"] for d in skipped_debug if d.get("reason") == "background"}),
        )
        self._write_debug(skipped_debug, group_best, disqualified_debug, billboard_pools, synthetic_skipped)

        # Everything that will actually be rendered: every curated billboard pool
        # plus every mesh representative. Done after curation so the rejected
        # crops -- environment, background, position_only -- cost nothing.
        rendered = {i for pool in billboard_pools.values() for i in pool}
        rendered.update(idx for idx, _depth, _score in group_best.values())
        # Card textures are picked by resolution, not by pool rank, so the crop a
        # card uses is routinely NOT in its group's top-K -- it has to be delit
        # explicitly or the card ends up the one asset in the scene still carrying
        # baked-in sunlight while everything around it is albedo.
        rendered.update(
            idx for key, idx in card_sources.items()
            if key.partition("::")[0] in self.config.card_categories
        )
        if self.config.use_intrinsic_delighting:
            written = self._delight_crops(context, rendered)
            self.log_info(
                f"Delit {written}/{len(rendered)} rendered crop(s) at strength "
                f"{self.config.intrinsic_delight_strength:.2f} to match the terrain texture"
            )

        # Before the group_best early-out below: a card is built from a curated crop,
        # not from a reconstruction, so it exists for every pooled group regardless of
        # whether anything was close enough to mesh. A scene where nothing qualified
        # for 3D still wants its vegetation on cards rather than on quads.
        cards = self._build_card_meshes(context, billboard_pools, card_sources)
        if cards:
            self.log_info(f"Built {cards} crossed-card LOD mesh(es)")

        if not group_best:
            self.log_info("No objects within 3D generation distance")
            self._close_supersampler()
            return context

        # Second pass: generate one mesh per qualifying (class, bucket) group.
        # Every source crop a mesh needs was already super-resolved by the delight
        # pass above (it runs over the same set), so Swin2SR can go before SAM3D
        # takes the GPU.
        self._close_supersampler()
        asset_task = self.create_progress(len(group_best), "Generating 3D assets…")
        self._mesh_outcomes: dict[str, str] = {}
        self._mesh_fronts: dict[str, list[float]] = dict(context.input_object(MESH_FRONTS_KEY) or {})
        # One generator process at a time: the groups are batched by the generator
        # their class routes to (category_generators), the default generator's
        # batch first, so the two models never share the GPU.
        batches: dict[ModelGeneratorType, list] = {self.config.generator_type: []}
        for key, val in group_best.items():
            batches.setdefault(self._generator_for(key[0]), []).append((key, val))
        for gen_type, batch in batches.items():
            if not batch:
                continue
            self.log_info(
                f"{gen_type.name}: {len(batch)} group(s) "
                f"({', '.join(f'{c}_{b}' for (c, b), _ in batch)})"
            )
            super().clean_up()
            gen = ModelGenerator(self.preferred_device, type=gen_type)
            try:
                self._meshify_groups(context, gen, batch, asset_task)
            finally:
                gen.close()

        self.finish_progress(asset_task)
        context.add_object(MESH_OUTCOMES_KEY, self._mesh_outcomes)
        context.add_object(MESH_FRONTS_KEY, self._mesh_fronts)
        return context

    def _generator_for(self, obj_class: str) -> ModelGeneratorType:
        return self.config.category_generators.get(
            str(obj_class).lower(), self.config.generator_type
        )

    def _settle_pose(self, mesh_key: str, mesh, obj_class: str) -> bool:
        """Level a reconstruction whose own camera pose is far from level, and give a
        class with a least depth (rocks) that depth along the view. Returns whether
        the mesh changed; the stored front is the levelled one."""
        front = self._mesh_fronts.get(mesh_key)
        if front is None:
            return False
        changed = False
        f = np.asarray(front, dtype=np.float64)
        f /= max(float(np.linalg.norm(f)), 1e-9)
        flat = np.array([f[0], 0.0, f[2]])
        tilt = float(np.degrees(np.arcsin(np.clip(abs(f[1]), 0.0, 1.0))))
        limit = self.config.level_tilted_meshes_deg
        if limit > 0 and tilt > limit and float(np.linalg.norm(flat)) > 1e-3:
            flat /= np.linalg.norm(flat)
            mesh.mesh.apply_transform(_rotation_between(f, flat))
            self.log_info(f"  {mesh_key}: the reconstructor placed the camera {tilt:.0f} deg "
                          f"{'below' if f[1] < 0 else 'above'} level; mesh turned to stand level")
            f = flat
            self._mesh_fronts[mesh_key] = [float(v) for v in f]
            changed = True
        ratio = self.config.min_view_depth_ratio.get(str(obj_class).lower(), 0.0)
        if ratio > 0 and abs(f[1]) < 0.5:
            view = np.array([f[0], 0.0, f[2]])
            view /= max(float(np.linalg.norm(view)), 1e-9)
            across = np.array([view[2], 0.0, -view[0]])
            verts = np.asarray(mesh.mesh.vertices, dtype=np.float64)
            depth, width, height = (float(np.ptp(verts @ view)), float(np.ptp(verts @ across)), float(np.ptp(verts[:, 1])))
            want = ratio * min(width, height)
            if 1e-6 < depth < want:
                stretch = np.eye(4)
                stretch[:3, :3] += (want / depth - 1.0) * np.outer(view, view)
                mesh.mesh.apply_transform(stretch)
                self.log_info(f"  {mesh_key}: {depth / max(min(width, height), 1e-6):.2f} as deep as it is wide or tall; "
                              f"deepened along the view to {ratio:.2f}")
                changed = True
        return changed

    def _meshify_groups(self, context: PipelineContext, gen: ModelGenerator, batch: list, asset_task) -> None:
        for (obj_class, bucket), (idx, depth, score) in batch:
            mesh_key = f"category_mesh_{obj_class}_{bucket}"

            cached = context.mesh(mesh_key)
            if cached is not None:
                self.log_info(f"  {mesh_key}: cached ({cached.vertex_count}v {cached.face_count}f)")
                self._mesh_outcomes[mesh_key] = "mesh"
                if mesh_key not in self._mesh_fronts and self.temp is not None:
                    front = read_toward_camera(self.temp / mesh_key)
                    if front is not None:
                        self._mesh_fronts[mesh_key] = [float(v) for v in front]
                # A mesh cached before the pose was levelled is levelled now (a level
                # one is left alone, so this happens once).
                if self._settle_pose(mesh_key, cached, obj_class):
                    cached.fit_to_box(1.0, 1.0)
                    context.add_mesh(mesh_key, cached)
                self.advance_progress(asset_task)
                continue

            self.log_info(f"  {mesh_key}: {depth:.1f} m, score {score:.2f} → 3D mesh (crop_{idx})")
            # Prefer the delit crop: meshify BAKES this image into the GLB's
            # texture, so a lit crop here bakes the sun into geometry that the
            # client then lights again -- the same double-lighting the
            # billboard path has, but permanent. Falls back to the raw crop
            # when delighting is off or failed for this one image.
            # ... and prefer the native-resolution cut from the photograph over the
            # panorama's downsampled copy when one exists (see hires_crops.py).
            # The delit variant is itself made from the hi-res crop when there
            # is one, so this order keeps both preferences.
            # A generator whose texture is its own albedo (TRELLIS.2) gets the
            # photographed crop instead: it needs the shading as a depth cue
            # and de-lights on its own.
            if gen.produces_albedo:
                crop = self._source_crop(context, idx) or context.image(_delit_key(idx))
            else:
                crop = context.image(_delit_key(idx)) or self._source_crop(context, idx)
            # A rigid object reconstructs from its generated reference view when it
            # has one (ObjectCompletionStage._reference_views): whole, at eye level,
            # on white -- the view a single-image reconstructor is built for.
            # Any class Object Completion drew a reference view for (rigid objects,
            # flowers) is reconstructed from it rather than from its crop.
            reference = context.input_image(_REFERENCE_KEY.format(idx=idx))
            if reference is not None:
                self.log_info(f"  {mesh_key}: reconstructing from the reference view of crop_{idx}")
                crop = reference

            fill_ratio = mask_fill_ratio(crop)
            if fill_ratio is not None and fill_ratio <= 0.0:
                self.log_info(f"  {mesh_key}: crop_{idx} has an empty mask, skipping mesh (billboard-only)")
                self._mesh_outcomes[mesh_key] = "empty_mask"
                self.advance_progress(asset_task)
                continue

            temp_path = self.temp / mesh_key if self.temp is not None else None
            if temp_path is not None:
                temp_path.mkdir(parents=True, exist_ok=True)
            super().clean_up()
            try:
                mesh = gen.meshify(crop, temp_path, seed=self.seed)
                front = getattr(mesh, "toward_camera", None)
                if front is not None:
                    self._mesh_fronts[mesh_key] = [float(v) for v in front]
                    self.log_info(f"  {mesh_key}: photographed from {np.degrees(np.arctan2(front[0], front[2])):+.0f} deg of its local +Z")
                else:
                    self._mesh_fronts.pop(mesh_key, None)
                # See repair_meshes: Poisson reconstruction cannot carry a UV
                # texture through, so it only runs when asked for, or when the
                # reconstruction came back colour-only anyway (SAM3D's
                # out-of-memory fallback) and there is no texture to protect.
                if self.config.repair_meshes or not mesh.has_texture:
                    mesh = mesh.repair()
                raw_faces = mesh.face_count
                # rebake: the texture is drawn again for the decimated triangles (see
                # Mesh.decimate; without it the boats and the rock came out marbled).
                mesh = mesh.decimate(self.config.max_mesh_faces, rebake=True)
                if not mesh.has_texture:
                    # Colour-only reconstruction (SAM3D's out-of-memory fallback):
                    # the client ignores COLOR_0, so bake it into a texture.
                    mesh = mesh.bake_vertex_colours()
                self._settle_pose(mesh_key, mesh, obj_class)
                mesh.fit_to_box(1.0, 1.0)
                # Plants have no flat faces. When the reconstructor gives up on one
                # it returns boxes (Rainier's flower_0, 99% of its area on axis-aligned
                # faces, rendered as marble pillars; Paris's tree_1, 90%); a billboard
                # is better than that.
                if obj_class in VEGETATION_CATEGORIES:
                    boxy = _axis_aligned_fraction(mesh)
                    if boxy > 0.6:
                        raise ValueError(f"{boxy:.0%} of its surface is axis-aligned faces (a box, not a plant)")
                    _check_class_likeness(mesh, obj_class, self.config.min_class_likeness, self.log_info, mesh_key)
                    if obj_class == "flower":
                        # One upright plant is taller than it is wide; Rainier's
                        # flower_2 came back a 1 x 1 x 1.2 cluster of buds that
                        # stood in the meadow like a pile of grey rocks.
                        ext = mesh.extents
                        spread = float(max(ext[0], ext[2]) / max(ext[1], 1e-6))
                        if spread > 0.8:
                            raise ValueError(f"{spread:.2f} times as wide as it is tall (a clump, not one plant)")
                if self.config.match_texture_colour:
                    ref = crop.rgba() if hasattr(crop, "rgba") else getattr(crop, "image", crop)
                    target = (self._photographed_class_colour(context, obj_class)
                              if obj_class in _COLOUR_FROM_PHOTO_CLASSES else None)
                    if target is not None:
                        # The photographed colour of the class, not the one crop's:
                        # Rainier's tree mesh came from an outpainted, golden-lit
                        # tree and was matched to khaki.
                        ref = PILImage.new("RGBA", (8, 8), tuple(int(round(c)) for c in target) + (255,))
                    matched = mesh.match_texture_colour(ref, min_gain=0.6 if target is not None else 0.85)
                    if matched is not None:
                        before, after = matched
                        self.log_info(
                            f"  {mesh_key}: texture mean {np.round(before).astype(int).tolist()} "
                            f"-> {np.round(after).astype(int).tolist()} to match crop_{idx}"
                        )
                    # The surface the crop did not show comes back near black (Shark
                    # Fin's rock: a quarter of it at luminance 13 against the crop's 37).
                    crop_rgba = crop.rgba() if hasattr(crop, "rgba") else getattr(crop, "image", crop)
                    if mesh.face_count > 100 and isinstance(crop_rgba, PILImage.Image):
                        lifted = mesh.lift_dark_tail(crop_rgba)
                        if lifted is not None:
                            self.log_info(f"  {mesh_key}: darker quarter lifted {lifted[0]:.0f} -> {lifted[1]:.0f} toward crop_{idx}")
            except Exception as e:
                # A single degenerate crop (e.g. a near-empty mask the
                # generator's own preprocessing collapses to nothing)
                # shouldn't take down every other group's mesh --
                # scene_generation.py already falls back to this group's
                # billboard pool when category_mesh_{class}_{bucket} is
                # absent.
                self.log_info(f"  {mesh_key}: meshify failed ({e}), falling back to billboard-only")
                self._mesh_outcomes[mesh_key] = "meshify_failed"
                self.advance_progress(asset_task)
                continue
            context.add_mesh(mesh_key, mesh)
            self._mesh_outcomes[mesh_key] = "mesh"
            decimated = (
                f" (decimated from {raw_faces}f)" if mesh.face_count < raw_faces else ""
            )
            self.log_info(
                f"  {mesh_key}: {mesh.vertex_count}v {mesh.face_count}f{decimated}"
                + (" textured" if mesh.has_texture else " vertex-colour only")
            )
            self.advance_progress(asset_task)

    def _build_card_meshes(
        self, context: PipelineContext, billboard_pools: dict, card_sources: dict,
    ) -> int:
        """Publish a crossed-card LOD for every configured group with a curated pool.

        Textured with the group's HIGHEST-RESOLUTION eligible crop (card_sources, see
        _curate) rather than its top-ranked one, preferring the delit variant for the
        same reason the mesh path does: the client lights the card again, so it wants
        albedo rather than a photograph with the sun in it. The crop's own alpha is the
        silhouette (crossed_card_mesh masks at 0.5), which is why no shaping pass is
        needed here.

        Keyed category_mesh_{class}_{bucket}_card, which SceneGenerationStage already
        resolves generically -- it takes the card beyond the mesh LOD distance, when a
        bucket never got a reconstruction, and now when a reconstruction was rejected.
        """
        if not self.config.card_categories or self.config.card_planes < 1:
            return 0

        built = 0
        for pool_key, pool in billboard_pools.items():
            obj_class, _, bucket = pool_key.partition("::")
            if obj_class not in self.config.card_categories or not pool:
                continue

            key = f"category_mesh_{obj_class}_{bucket}_card"
            if context.mesh(key) is not None:
                continue

            # No plausibly-shaped crop in this group (see _plausible_shape): no card.
            # The group keeps its billboard pool.
            source = card_sources.get(pool_key)
            if source is None and obj_class not in VEGETATION_CATEGORIES:
                self.log_info(f"  {key}: no plausibly-shaped crop to texture a card with, skipping")
                continue
            # A plant group with no plausibly-shaped crop still gets a card from a
            # reference view (its own or a borrowed, recoloured one): without one
            # its instances fall back to crop billboards, and a flower crop's
            # billboard is a rectangle of meadow (Rainier's bucket 3).
            crop = (context.image(_delit_key(source)) or self._source_crop(context, source)) if source is not None else None
            # A plant's crop is a patch of meadow around a bloom (Rainier's
            # paintbrush card was 66% opaque, a green strip 91%: slabs in the
            # scene). Its generated reference view is the whole plant cut out on
            # white, which is what a card needs.
            from_reference = False
            if obj_class in VEGETATION_CATEGORIES:
                # Its own pool first, then any reference view of the class: a crop
                # card of a tree carries the sky between its branches (Rainier's
                # far trees stood as blue-grey cones).
                same_class = [
                    i for i in range(int(context.input_object(ContextKey.OBJECT_COUNT) or 0))
                    if (context.input_object(f"metadata_{i}") or {}).get("class") == obj_class
                ]
                # The group's own bloom colour: a borrowed reference must match it
                # (Rainier's red paintbrush bucket took a yellow flower's card).
                from pipeline.object_completion.completion import _bloom_colour_name, bloom_colours_agree
                from collections import Counter
                group_colours = Counter(
                    c for c in (_bloom_colour_name(img.image.convert("RGBA")) for img in
                                (context.input_image(f"crop_{i}") for i in pool) if img is not None) if c
                ) if obj_class == "flower" else Counter()
                group_colour = group_colours.most_common(1)[0][0] if group_colours else None
                borrowable = None
                # A plant cut out of a white canvas is mostly air, so a matte over
                # half full is the canvas the model painted in (crop_92's gravel:
                # grey boxes across the meadow). A tree's crown fills most of its
                # box by nature (Paris's bank trees ran 51% and lost their whole-
                # tree references to blurry crop cards), so only a near-rectangle
                # is a painted background there.
                max_opaque = 0.5 if obj_class in ("flower", "plant") else 0.9
                for candidate in ([source] if source is not None else []) + [i for i in pool if i != source] + [i for i in same_class if i not in pool and i != source]:
                    ref = context.input_image(_REFERENCE_KEY.format(idx=candidate))
                    if ref is not None and _opaque_fraction(ref) > max_opaque:
                        self.log_info(f"  {key}: reference view of crop_{candidate} is {_opaque_fraction(ref):.0%} opaque, "
                                      "a painted background, skipped")
                        ref = None
                    if ref is not None and group_colour is not None:
                        ref_colour = _bloom_colour_name(ref.rgba() if hasattr(ref, "rgba") else ref.image)
                        if not bloom_colours_agree(group_colour, ref_colour):
                            if borrowable is None and ref.image.width <= 0.8 * ref.image.height:
                                borrowable = (candidate, ref)
                            ref = None
                    if ref is not None and obj_class == "flower" and ref.image.width > 0.8 * ref.image.height:
                        ref = None  # a bloom macro or a clump, not one plant (see Object Completion)
                    if ref is not None:
                        cut = reference_cut_side(ref.rgba() if hasattr(ref, "rgba") else ref.image)
                        if cut is not None:
                            self.log_info(f"  {key}: reference view of crop_{candidate} is cut along its {cut} side, skipped")
                            ref = None
                    if ref is not None:
                        # References written before Object Completion cleared these.
                        from pipeline.object_completion.completion import drop_white_fragments
                        cleaned, cleared = drop_white_fragments(ref.rgba() if hasattr(ref, "rgba") else ref.image)
                        crop = UtilImage(cleaned) if cleared else ref
                        source, from_reference = candidate, True
                        self.log_info(f"  {key}: card from the reference view of crop_{candidate}"
                                      + (f" ({cleared} px of white canvas cleared)" if cleared else ""))
                        break
                if not from_reference and borrowable is not None:
                    # No reference in the group's colour: another flower's, its
                    # blooms turned to the group's hue, beats the meadow-patch crop.
                    from pipeline.object_completion.completion import bloom_hue, recolour_blooms
                    hue = bloom_hue([img.image.convert("RGBA") for img in
                                     (context.input_image(f"crop_{i}") for i in pool) if img is not None])
                    if hue is not None:
                        b_idx, b_ref = borrowable
                        crop = UtilImage(recolour_blooms(b_ref.rgba() if hasattr(b_ref, "rgba") else b_ref.image, hue))
                        source, from_reference = b_idx, True
                        self.log_info(f"  {key}: reference of crop_{b_idx} with its blooms recoloured to {group_colour} ({hue:.0f} deg)")
            if crop is None:
                self.log_info(f"  {key}: no crop or reference view to texture a card with, skipping")
                continue
            texture = crop.rgba() if hasattr(crop, "rgba") else crop
            if from_reference and obj_class in _COLOUR_FROM_PHOTO_CLASSES:
                texture, trimmed = _trim_ground_patch(texture)
                if trimmed:
                    self.log_info(f"  {key}: trimmed {trimmed} px of ground from under the trunk")
            if from_reference and obj_class in _COLOUR_FROM_PHOTO_CLASSES:
                # Before the colours are scaled: the pale strands are told from the
                # leaves by how grey they are.
                texture, recoloured = recolour_canvas_cast(texture)
                if recoloured:
                    self.log_info(f"  {key}: {recoloured} px of pale strands (half canvas) took the foliage's colour")
            if from_reference and self.config.match_texture_colour and obj_class in _COLOUR_FROM_PHOTO_CLASSES:
                # A generated reference is a catalogue tree in noon light (Rainier's
                # cards were lime green against the photo's dark firs): bring it to
                # the colour of the class as photographed.
                target = self._photographed_class_colour(context, obj_class)
                if target is not None:
                    texture, before = _match_rgba_colour(texture, target)
                    if before is not None:
                        self.log_info(
                            f"  {key}: reference colour {np.round(before).astype(int).tolist()} -> "
                            f"{np.round(target).astype(int).tolist()} (photographed {obj_class} median)"
                        )

            try:
                # A reference view's card keeps the plant's own proportions and is
                # scaled by height alone (SceneGenerationStage): stretched to a
                # bloom's detection box, a tall paintbrush became a pink block.
                mesh = crossed_card_mesh(
                    texture, plane_count=self.config.card_planes,
                    aspect=(texture.width / max(texture.height, 1)) if from_reference else None,
                )
            except Exception as e:
                # One unusable crop costs one group its card, not the whole stage its
                # cards -- that group simply falls back to a billboard as before.
                self.log_info(f"  {key}: card build failed ({e}), skipping")
                continue

            context.add_mesh(key, mesh)
            self.log_info(
                f"  {key}: {self.config.card_planes} planes from crop_{source} "
                f"({texture.width}x{texture.height} px)"
            )
            built += 1
        return built

    def _photographed_class_colour(self, context: PipelineContext, obj_class: str):
        """Median colour of the class's crops inside the photographed cone (each
        crop's opaque mean; crops under 200 opaque px or bluer than they are
        green -- sky through branches -- skipped). None under three crops."""
        cache = self.__dict__.setdefault("_class_colour_cache", {})
        if obj_class in cache:
            return cache[obj_class]
        means = []
        for i in range(int(context.input_object(ContextKey.OBJECT_COUNT) or 0)):
            meta = context.input_object(f"metadata_{i}") or {}
            if normalize_category(meta.get("class")) != obj_class or not meta.get("in_captured_fov", False):
                continue
            if meta.get("synthetic"):
                continue
            crop = prefer_hires(context, i)
            if crop is None:
                continue
            pil = crop.rgba() if hasattr(crop, "rgba") else getattr(crop, "image", crop)
            arr = np.asarray(pil.convert("RGBA"), dtype=np.float32)
            opaque = arr[..., 3] > 127
            if opaque.sum() < 200:
                continue
            mean = arr[..., :3][opaque].mean(axis=0)
            if obj_class in VEGETATION_CATEGORIES and mean[2] > mean[1]:
                continue
            means.append(mean)
        target = np.median(np.stack(means), axis=0) if len(means) >= 3 else None
        cache[obj_class] = target
        if target is not None:
            self.log_info(f"  photographed {obj_class} colour {np.round(target).astype(int).tolist()} from {len(means)} crop(s)")
        return target

    def _source_crop(self, context: PipelineContext, idx: int):
        """The best pixels available for crop `idx`: the hi-res cut from the photo
        when there is one, super-resolved up to min_source_px (see that option).
        Cached in the context as crop_sr_{idx} so delighting, meshing and the card
        all share one upscale."""
        cached = context.image(_SR_KEY.format(idx=idx))
        if cached is not None:
            return cached
        # A completed picture of the object (ObjectCompletionStage: occluded parts
        # painted in, cut out on white, at canvas resolution) beats any crop of it.
        completed = context.input_image(_COMPLETE_KEY.format(idx=idx))
        if completed is not None:
            return completed
        crop = prefer_hires(context, idx)
        if crop is None:
            return None
        if self.config.max_sr_passes <= 0 or self.config.min_source_px <= 0:
            return crop
        pil = crop.rgba() if hasattr(crop, "rgba") else crop.convert("RGBA")
        original = pil.size
        passes = 0
        while passes < self.config.max_sr_passes and max(pil.size) < self.config.min_source_px:
            up = self._supersample_rgba(pil)
            if up is None:
                break
            pil = up
            passes += 1
        if passes:
            self.log_info(
                f"  crop_{idx}: super-resolved {original[0]}x{original[1]} -> "
                f"{pil.width}x{pil.height} px ({passes} pass{'es' if passes > 1 else ''})"
            )
        refined = self._refine_alpha(pil) if self.config.refine_alpha else None
        if refined is not None:
            pil = refined
        elif passes == 0:
            return crop
        context.add_image(_SR_KEY.format(idx=idx), pil)
        return context.image(_SR_KEY.format(idx=idx))

    def _refine_alpha(self, pil: "PILImage.Image") -> "PILImage.Image | None":
        """Replace the crop's detection-mask alpha with a BiRefNet matte of the
        same crop, confined to a dilated band of the original mask. SAM's mask at
        panorama resolution is a few pixels loose around every leaf and stem, and
        on a card or billboard that loose border is a halo of background. The
        matte is cut at the crop's own resolution, so edges are tight; the band
        keeps it from picking up a neighbour the mask never included."""
        from PIL import ImageFilter
        from pipeline.segmentation.foreground_segmentation import ForegroundSeg
        rgba = np.asarray(pil.convert("RGBA"), dtype=np.float32)
        alpha = rgba[..., 3] / 255.0
        if alpha.max() <= 0.0 or min(pil.size) < 48:
            return None
        if self._matter is None:
            self._matter = ForegroundSeg(self.preferred_device)
        # Composite onto the cutout's mean colour so the matte sees an object on a
        # plain ground rather than on black.
        opaque = alpha > 0.5
        mean = rgba[opaque][:, :3].mean(axis=0) if opaque.any() else np.full(3, 128.0)
        rgb = rgba[..., :3] * alpha[..., None] + mean * (1.0 - alpha[..., None])
        seg = self._matter.segment(UtilImage(PILImage.fromarray(rgb.clip(0, 255).astype(np.uint8), "RGB")))
        if seg.is_empty():
            return None
        matte = np.asarray(seg.masks[0], dtype=bool)
        band_px = max(2, int(0.03 * max(pil.size)))
        band = np.asarray(
            PILImage.fromarray(opaque.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(2 * band_px + 1))
        ) > 127
        new_alpha = matte & band
        if new_alpha.sum() < 0.5 * opaque.sum():
            return None                                    # the matte lost the object: keep the mask
        out = rgba.copy()
        out[..., 3] = new_alpha.astype(np.float32) * 255.0
        return PILImage.fromarray(out.clip(0, 255).astype(np.uint8), "RGBA")

    def _close_matter(self) -> None:
        if self._matter is not None:
            self._matter.unload()
            self._matter = None

    def _supersample_rgba(self, pil: "PILImage.Image") -> "PILImage.Image | None":
        """One Swin2SR 2x pass over an RGBA cutout. The model sees RGB only, so the
        transparent padding is first filled with the cutout's own mean colour (a
        black fringe would otherwise be sharpened into a dark halo along every
        silhouette); alpha is upscaled separately and reattached."""
        if self._samp is None:
            self._samp = ImageSupersampling(self.preferred_device)
        rgba = np.asarray(pil.convert("RGBA"), dtype=np.float32)
        alpha = rgba[..., 3] / 255.0
        opaque = alpha > 0.03
        rgb = rgba[..., :3]
        if opaque.any() and not opaque.all():
            mean = rgb[opaque].mean(axis=0)
            rgb = rgb * alpha[..., None] + mean * (1.0 - alpha[..., None])
        try:
            hq = self._samp.supersample(
                UtilImage(PILImage.fromarray(rgb.clip(0, 255).astype(np.uint8), "RGB")), self.temp,
            ).image
        except Exception as exc:
            self.log_info(f"  super-resolution failed ({exc}); using the crop as is")
            return None
        out = hq.convert("RGBA")
        out.putalpha(pil.split()[-1].resize(hq.size, PILImage.BICUBIC))
        return out

    def _close_supersampler(self) -> None:
        if self._samp is not None:
            self._samp.close()
            self._samp = None
        self._close_matter()

    def _delight_crops(self, context: PipelineContext, indices: "set[int]") -> int:
        """Write crop_delit_{i} for every crop that will be rendered.

        Only the crops that actually reach the client are delit -- the mesh
        representatives and the curated billboard pools -- rather than all of
        OBJECT_COUNT. IntrinsicDiffusion is a diffusion model and this is a
        per-image cost, so on a capture with hundreds of detections the
        difference is the whole run.

        Deliberately a NEW key rather than an overwrite of crop_{i}.
        VideoObjectExtractionStage runs after this one and matches crop_{i}
        against the generated video with SAM2; that video is rendered from the
        original, fully-lit panorama, so handing the tracker a delit crop would
        make it match its own subject worse. Rendering wants albedo, tracking
        wants the photograph, and they can have one each.
        """
        if not indices or not self.config.use_intrinsic_delighting:
            return 0
        from pipeline.intrinsic_images.image_intrinsics import ImageIntrinsics
        from util.image_utils import Image as UtilImage

        task = self.create_progress(len(indices), "Delighting object crops…")
        intrinsics = ImageIntrinsics(self.preferred_device, backend=self.config.intrinsic_backend)
        written = 0
        try:
            for idx in sorted(indices):
                # The hi-res photo cut when there is one: everything rendered
                # from crop_delit_{i} (meshes, cards, billboards) then gets the
                # photograph's pixels rather than the panorama's.
                crop = self._source_crop(context, idx)
                if crop is None:
                    self.advance_progress(task)
                    continue
                pil = crop.rgba() if hasattr(crop, "rgba") else crop
                try:
                    result = intrinsics.intrinsic_images(
                        UtilImage(pil.convert("RGB")),
                        temp_path=self.temp,
                        resolution=self.config.intrinsic_resolution,
                        agg_num=self.config.intrinsic_agg_num,
                    )
                    albedo = result.albedo_image()
                except Exception as exc:
                    # One crop the model chokes on must not cost the whole scene
                    # its delighting -- and a crop with no delit variant falls
                    # back to crop_{i} downstream, which is exactly the old
                    # behaviour for that one object.
                    self.log_info(f"  crop_{idx}: delighting failed ({exc}), leaving it lit")
                    self.advance_progress(task)
                    continue

                # Shading only, colour untouched -- see util.delight for why the
                # previous linear blend toward the albedo washed every crop out. The
                # cutout's alpha is kept (a billboard without it is an opaque
                # rectangle of sky around its subject) and also tells the helper
                # which pixels set the exposure reference.
                opaque = (
                    np.asarray(pil.split()[-1]) > 8 if pil.mode == "RGBA" else None
                )
                delit = delight_preserving_chroma(
                    pil, albedo,
                    strength=self.config.intrinsic_delight_strength,
                    blur_fraction=self.config.delight_blur_fraction,
                    mask=opaque,
                )
                # The client samples this as a billboard with bilinear filtering and
                # mipmaps and clips at alpha 0.5, so the texels under alpha 0 (the
                # sky or the completion canvas behind the subject) blend into every
                # edge pixel as a pale outline. Same treatment the cards already get
                # in crossed_card_mesh: mixed edge pixels dropped, the opaque colour
                # bled out under the transparent area. SAM3D reads only the alpha.
                if getattr(delit, "mode", "") == "RGBA":
                    delit = defringe_rgba(delit)

                context.add_image(_delit_key(idx), delit)
                written += 1
                self.advance_progress(task)
        finally:
            intrinsics.close()
        self.finish_progress(task)
        return written

    @staticmethod
    def _box_patch(array, box, pano_w, pano_h):
        """The `box` region of a full-sphere map, rescaled to that map's own resolution.

        Boxes are in panorama pixel space, and neither map is guaranteed to share
        it -- the depth map in particular is routinely a different resolution (see
        _sample_object_depth, which does the same rescale for the same reason).
        Indexing a half-size map with panorama coordinates reads the wrong region
        entirely, and for a box near the bottom simply reads nothing.
        """
        if array is None or box is None or not pano_w or not pano_h:
            return None
        rows, cols = array.shape[:2]
        sx, sy = cols / float(pano_w), rows / float(pano_h)
        x1 = max(0, int(round(float(box[0]) * sx)))
        y1 = max(0, int(round(float(box[1]) * sy)))
        x2 = min(cols, max(x1 + 1, int(round((float(box[0]) + float(box[2])) * sx))))
        y2 = min(rows, max(y1 + 1, int(round((float(box[1]) + float(box[3])) * sy))))
        patch = array[y1:y2, x1:x2]
        return patch if patch.size else None

    @staticmethod
    def _crop_mask(crop, shape) -> "np.ndarray | None":
        """The crop's own alpha silhouette, resampled to a _box_patch's shape.

        crop_{i} is cut tight to its detection box, so its alpha is that box's mask
        in the same pixel space -- nearest-neighbour is the right resampler onto a
        map at a different resolution, and the only one that keeps a one-pixel
        lattice member from dissolving. None when there is no usable mask.
        """
        if crop is None or shape is None:
            return None
        image = getattr(crop, "image", None)
        if image is None or image.mode != "RGBA":
            return None
        from PIL import Image as PILImage

        alpha = image.getchannel("A").resize((shape[1], shape[0]), PILImage.NEAREST)
        mask = np.asarray(alpha) > 0
        return mask if mask.any() else None

    def _background_fractions(
        self, box, crop, region_type_map, panorama_depth, far_depth, pano_w, pano_h,
    ) -> tuple[float, float]:
        """(sky fraction, unmeasured-depth fraction) of this detection.

        Measured over the detection's own SEGMENTATION MASK where it has one, and
        only over the whole box as a fallback. See max_background_fraction for what
        the two readings mean and mask_background_fraction for why the mask.
        """
        sky = clamped = 0.0
        patch = self._box_patch(region_type_map, box, pano_w, pano_h)
        if patch is not None:
            mask = self._crop_mask(crop, patch.shape) if self.config.mask_background_fraction else None
            sampled = patch[mask] if mask is not None else patch
            sky = float(np.mean(sampled == int(RegionType.SKY)))
        if panorama_depth is not None and far_depth:
            patch = self._box_patch(panorama_depth.depth, box, pano_w, pano_h)
            if patch is not None:
                mask = self._crop_mask(crop, patch.shape) if self.config.mask_background_fraction else None
                sampled = patch[mask] if mask is not None else patch
                clamped = float(np.mean(sampled >= far_depth * 0.99))
        return sky, clamped

    def _curate(
        self, object_count: int, get_metadata, get_image, panorama_depth, pano_w, pano_h,
        region_type_map=None,
    ) -> tuple[dict[tuple[str, int], tuple[int, float, float]], dict[str, list[int]], list, list, int]:
        """Shared by run() and has_expected_output() (callers pass either the
        input_* accessors to see state as of the previous stage, or the plain
        accessors to see this stage's own already-cached output).

        Returns (group_best, billboard_pools, skipped_debug, disqualified_debug,
        synthetic_skipped).
        group_best: (class, bucket) -> (idx, depth, score) of the winning mesh
        representative, only for groups with at least one instance closer than
        billboard_distance_m. billboard_pools: "{class}::{bucket}" -> top-K
        crop indices by score, for EVERY (class, bucket) group regardless of
        distance -- a group's billboard pool must stay usable even when no
        instance qualified for meshing.
        """
        threshold = self.config.billboard_distance_m
        skipped_debug = []
        synthetic_skipped = 0
        depth_by_idx: dict[int, tuple[list, float]] = {}
        candidates_by_group: dict[tuple[str, int], list[dict]] = {}
        far_depth = (
            float(np.nanmax(panorama_depth.depth)) if panorama_depth is not None else None
        )

        fov_restricted = bool(get_metadata(CAPTURED_FOV_RESTRICTED_KEY) or False)
        for idx in range(object_count):
            metadata = get_metadata(f"metadata_{idx}")
            if metadata is None:
                continue

            # Out-of-cone detections get no mesh and no place in a billboard pool:
            # nothing downstream will place them, and a pool of generated crops
            # would otherwise be what a synthetic instance ends up wearing.
            if not is_photographed(metadata, fov_restricted, self.config.outpainted_classes):
                skipped_debug.append({"idx": idx, "class": metadata.get("class"), "reason": "outside_captured_fov"})
                continue

            box = metadata.get("box")
            depth = self._sample_object_depth(box, panorama_depth, pano_w, pano_h)
            if box is not None and depth is not None:
                depth_by_idx[idx] = (box, depth)

            # Detections created after ObjectTypingStage (ObjectDetectionStage runs
            # 17 stages later) carry free-text GroundingDINO labels rather than one
            # of this module's category names, so the membership test below cannot
            # see them for what they are -- "moon moonlight", "cloud", "sea water"
            # and "stone" all read as placeable objects. See normalize_category.
            obj_class = normalize_category(metadata.get("class"))
            if obj_class in _ENV_CATEGORIES or obj_class == "indeterminate":
                skipped_debug.append({
                    "idx": idx,
                    "class": obj_class,
                    "reason": "environment" if obj_class in _ENV_CATEGORIES else "indeterminate",
                })
                continue

            if not metadata.get("synthetic") and self.config.max_background_fraction < 1.0:
                sky_fraction, clamped_fraction = self._background_fractions(
                    box, get_image(f"crop_{idx}"),
                    region_type_map, panorama_depth, far_depth, pano_w, pano_h,
                )
                limit = self.config.max_background_fraction
                if obj_class in self.config.far_landmark_classes:
                    clamped_fraction = 0.0
                if sky_fraction > limit or clamped_fraction > limit:
                    skipped_debug.append({
                        "idx": idx,
                        "class": obj_class,
                        "reason": "background",
                        "sky_fraction": round(sky_fraction, 3),
                        "unmeasured_depth_fraction": round(clamped_fraction, 3),
                    })
                    continue
            if not self.config.category_filter.allows(obj_class or ""):
                skipped_debug.append({
                    "idx": idx,
                    "class": obj_class,
                    "reason": "category_filter",
                })
                continue
            if metadata.get("position_only"):
                # ObjectCategoryClusteringStage visually corroborated this
                # low-confidence crop enough to trust its position for
                # ObjectDistributionStage, but not enough to anchor a bucket,
                # get meshed, or appear as a billboard from its own crop.
                skipped_debug.append({
                    "idx": idx,
                    "class": obj_class,
                    "reason": "position_only",
                })
                continue
            if metadata.get("synthetic"):
                # DistributionSynthesisStage runs BEFORE this stage and bumps
                # OBJECT_COUNT, so the loop above walks its painted points too --
                # but a painted point has no detection box and no crop_{idx} of
                # its own; it exists to CONSUME a pool, never to populate one.
                # Left in, each one scored on pure defaults (confidence and
                # fill_ratio both fall back to 0.5, depth is unsamplable so it's
                # forced to the far value, giving a flat ~0.30) and so outranked
                # every real detection in a bucket whose instances all sit past
                # billboard_distance_m with a typical sub-0.5 CLIP confidence.
                # Those buckets' billboard_pools then filled with indices that
                # have no image behind them, and SceneGenerationStage rendered
                # crop_{idx} for a crop that was never written -- observed as
                # distant classes (trees) disappearing from the scene while close
                # ones (flowers) survived on their nonzero depth score.
                #
                # Counted rather than listed per-index: a painted population is
                # routinely thousands of points, which would swamp asset_debug.json
                # with entries carrying no information beyond their own count.
                synthetic_skipped += 1
                continue

            bucket = metadata.get("bucket") or 0
            key = (obj_class, int(bucket))
            # A box touching the panorama's left/right edge is a cut across the wrap
            # seam: its crop holds one side of the object, stretched (Rainier's
            # crop_212, the texture of a whole tree bucket's card). Still placed and
            # pooled, never picked as the picture a mesh or card is made from.
            on_seam = bool(box is not None and pano_w and (box[0] <= 2 or box[0] + box[2] >= pano_w - 2))
            # Likewise a crop in deep shadow: Rainier's crop_181 averages (12, 20, 13)
            # and its tree meshed as black slabs.
            too_dark = _crop_too_dark(get_image(f"crop_{idx}"))
            candidates_by_group.setdefault(key, []).append({
                "idx": idx, "box": box, "depth": depth, "metadata": metadata, "on_seam": on_seam or too_dark,
            })

        group_best: dict[tuple[str, int], tuple[int, float, float]] = {}
        billboard_pools: dict[str, list[int]] = {}
        card_sources: dict[str, int] = {}
        disqualified_debug = []
        for (obj_class, bucket), candidates in candidates_by_group.items():
            scored = []
            for candidate in candidates:
                # A candidate whose depth couldn't be sampled still belongs in
                # the billboard pool (it just can't be scored on depth or
                # compared for occlusion) -- treat it as "far" rather than
                # dropping it, so a bad depth sample doesn't silently shrink
                # the billboard pool.
                depth = candidate["depth"] if candidate["depth"] is not None else threshold * 10.0
                occlusion = occlusion_score(
                    candidate["idx"], candidate["box"], depth, depth_by_idx, self.config.occlusion_depth_margin,
                )
                crop = get_image(f"crop_{candidate['idx']}")
                score = composite_score(
                    candidate["metadata"], crop, depth, occlusion, threshold,
                    self.config.score_weight_confidence, self.config.score_weight_fill_ratio,
                    self.config.score_weight_depth, self.config.score_weight_occlusion,
                    self.config.occlusion_covered_fraction_threshold,
                )
                disqualified = occlusion >= self.config.occlusion_disqualify_fraction
                scored.append({**candidate, "depth": depth, "occlusion": occlusion, "score": score, "disqualified": disqualified})

            scored_by_rank = sorted(scored, key=lambda s: s["score"], reverse=True)
            pool_key = f"{obj_class}::{bucket}"
            billboard_pools[pool_key] = [s["idx"] for s in scored_by_rank[: self.config.billboard_top_k]]

            # Card texture, chosen by RESOLUTION rather than by composite_score.
            #
            # A card is one image stretched over 3-5 m of geometry and viewed from
            # a few metres away, so the only property that matters is how many
            # pixels the crop actually has. composite_score ranks on confidence,
            # fill ratio, depth proximity and occlusion and -- as the size gate
            # below says of the same defect -- size is not one of its terms, so its
            # winner is routinely a small nearby instance.
            #
            # Measured on the Rainier capture, where this produced the scene's most
            # conspicuous artefact: every one of tree::0's 106 instances rendered as
            # a card up to 5.3 m tall wearing crop_392, a 67x63 px `split_watershed`
            # fragment of the treeline at the horizon captioned "a close up of a
            # tree with a brown background" -- a featureless pale-green smudge with
            # no tree in it. The same group holds crop_170 at 119x325 px: nine times
            # the pixels, and conifer-shaped. plant::0 is 39x77 against 39x366
            # available, flower::0 78x79 against 73x153.
            #
            # Ranked over the group's whole eligible candidate set, not over the
            # top-K pool -- the pool is four entries deep and its best (51x165) is
            # still a third of what the group has. Occlusion-disqualified crops are
            # excluded where possible: a crop that is half some other object is a
            # bad texture no matter how many pixels it has.
            #
            # Guarded on ASPECT, because "largest" on its own will happily pick a
            # large MISdetection. A bucket is a visual-similarity cluster, so its
            # members agree about the subject's shape, and a candidate that does not
            # is the one that does not belong. Same test the placement-side mesh
            # gates use (_MAX_MESH_ASPECT_RATIO, also 4x) and the same reasoning:
            # compared as a ratio-of-ratios against the group's MEDIAN aspect, so it
            # is symmetric and a single outlier cannot move the reference.
            #
            # Rainier again: flower::4's largest candidate is crop_69, 133x69 px --
            # a landscape crop of a SNOW PATCH, captioned "there is a white vase
            # with a bird on it", carrying a perfectly ordinary 0.94 detection score
            # and 0.71 confidence, so nothing else in the pipeline separates it. Its
            # bucket's other seven members are all portrait (median aspect 0.35);
            # crop_69 is 1.93, a 5.5x disagreement. With the guard the bucket picks
            # crop_268 (38x128, "a yellow flower that is on a stick"). Across every
            # carded group on that capture this changes only flower::4.
            undisqualified = [s for s in scored if not s["disqualified"] and not s.get("on_seam")] or scored
            # A crop whose box cannot be a picture of this class (see
            # _MAX_WIDTH_OVER_HEIGHT) is never the card texture; a group with no
            # plausibly-shaped crop gets no card at all and stays on billboards.
            plausible = [s for s in undisqualified if _plausible_shape(obj_class, s.get("box"))]
            if len(plausible) < len(undisqualified):
                skipped_debug.append({
                    "class": obj_class, "bucket": bucket, "reason": "implausible_shape",
                    "indices": [s["idx"] for s in undisqualified if s not in plausible],
                })
            card_source = _largest_consistent(plausible, scored) if plausible else None
            if card_source is not None:
                card_sources[pool_key] = card_source["idx"]

            always_mesh = obj_class in self.config.always_mesh_classes
            far_px = self.config.far_mesh_angular_px if obj_class not in VEGETATION_CATEGORIES else 0.0

            def _prominent_far(s) -> bool:
                b = s.get("box")
                return bool(far_px > 0 and pano_h and b is not None and angular_height_px_from_box(
                    b[3], pano_h, self.config.viewer_px_per_degree) >= far_px)

            within_threshold = scored if always_mesh else [s for s in scored if s["depth"] < threshold or _prominent_far(s)]
            if not always_mesh and within_threshold and all(s["depth"] >= threshold for s in within_threshold):
                self.log_info(f"  {obj_class}::{bucket}: nothing within {threshold:.0f} m, but "
                              f"{len(within_threshold)} instance(s) stand tall enough in the view to reconstruct")
            if not within_threshold:
                continue  # nothing close enough to mesh -- billboard-only group

            eligible = (
                [s for s in within_threshold if not s["disqualified"] and not s.get("on_seam")]
                or [s for s in within_threshold if not s["disqualified"]]
                or within_threshold
            )

            # Size gate: a bespoke mesh is only worth generating for a prominent
            # subject. A group whose instances are ALL close-but-tiny (e.g. a bucket
            # of single meadow flowers) stays billboard-only -- its pool was already
            # curated above, so it isn't lost, just not meshified. Skipped when
            # panorama dims or a candidate's box are unavailable (can't measure),
            # preserving distance-only behaviour; disabled entirely at
            # min_mesh_angular_px == 0.
            #
            # Applied to the CANDIDATE SET, with the winner then chosen among whatever
            # survives -- deliberately not to the score-winner alone, which is what it
            # used to do. composite_score ranks on confidence, fill ratio, depth
            # proximity and occlusion; SIZE IS NOT ONE OF ITS TERMS. So the winner is
            # routinely a small nearby instance, and testing the gate against it threw
            # away entire groups that contained a genuinely prominent subject.
            #
            # Measured on a Paris capture (4096x2048 panorama), where the previous
            # area form of this gate rejected 14 of 17 billboard-only groups:
            #
            #     group      score-winner        largest instance in the same group
            #     tower::1   44x44 px            126x529 px  <- the Eiffel Tower
            #     boat::0    46x46 px            297x189 px
            #
            # Both are well ABOVE the gate on their largest instance and both were
            # denied a mesh, so every one of the tower's 14 instances rendered as a
            # billboard. The other 12 rejected groups have largest == winner, i.e.
            # they really are all-tiny, and they stay billboard-only under this too.
            #
            # Note what changed with the switch from area to height: the boat is
            # 297 WIDE by 189 tall, so it scored far higher on area than on height,
            # while the tower is 126x529 and scores far higher on height. Height is
            # the honest one -- 529 rows of panorama is 46 degrees of elevation no
            # matter which way the tower faces, whereas the boat's 297 columns are
            # 297 only because it happens to sit broadside.
            if self.config.min_mesh_angular_px > 0 and pano_h and not always_mesh:
                def _angular_px(s) -> "float | None":
                    b = s.get("box")
                    return None if b is None else angular_height_px_from_box(
                        b[3], pano_h, self.config.viewer_px_per_degree
                    )

                measured = [(s, _angular_px(s)) for s in eligible]
                # An unmeasurable box passes, same as before -- "can't measure" has
                # never meant "reject".
                prominent = [
                    s for s, px in measured
                    if px is None or px >= self.config.min_mesh_angular_px
                ]
                if not prominent:
                    # Every px is a real number here (a None would have passed), so
                    # report the closest this group came to clearing the gate.
                    best, best_px = max(measured, key=lambda pair: pair[1])
                    skipped_debug.append({
                        "idx": best["idx"],
                        "class": obj_class,
                        "reason": "too_small_for_mesh",
                        "bucket": bucket,
                        "angular_px": round(best_px, 1),
                    })
                    continue
                eligible = prominent

            # Mesh representative, by RESOLUTION among what survived the gates above
            # -- not by composite_score, for the same reason the card texture is not.
            #
            # This is the single most consequential crop choice the stage makes:
            # SAM3D reconstructs the whole bucket's geometry from it, every instance
            # of the bucket renders that geometry, and a single-view reconstructor
            # given too few pixels does not return a worse object, it returns a
            # DIFFERENT one -- a flat pancake that scene_generation's shape gates
            # then correctly refuse, so the whole bucket falls back to billboards.
            #
            # Measured on the Rainier capture (2026-08-17 13:33 run), where 205 of
            # 471 placed instances were refused this way and every single refused
            # bucket had been reconstructed from a crop far smaller than its own
            # group held:
            #
            #     mesh          score-winner   largest available   gate verdict
            #     person_0      27x65          50x197  (5.6x)      h_frac 0.059, aspect 16.9 -> all 15 refused
            #     tree_0        67x63          119x325 (9.2x)      thickness 0.099 -> all 76 refused
            #     flower_1      32x78          117x166 (7.8x)      thickness 0.311 -> all 59 refused
            #     plant_2       52x40          69x180  (6.0x)      h_frac 0.012, aspect 80.6 -> all 26 refused
            #     rock_0        23x73          44x187  (4.9x)      aspect 1.00 vs 0.23 -> 3 refused
            #
            # A 27x65 crop of a person is not enough evidence for a person, and the
            # pancake SAM3D returned from it is the honest answer to the question it
            # was asked. Asking a better question is this fix.
            #
            # Drawn from `eligible`, so it still respects every quality filter above
            # (within billboard_distance_m, not occlusion-disqualified, over
            # min_mesh_angular_px) -- resolution replaces score only as the final
            # choice among crops already judged usable. The aspect guard's reference
            # is the group's whole candidate set rather than `eligible`, which can be
            # a single entry whose own median means nothing.
            eligible = [s for s in eligible if _plausible_shape(obj_class, s.get("box"))]
            if not eligible:
                continue  # nothing with a believable shape to reconstruct from
            winner = _largest_consistent(eligible, scored) or max(eligible, key=lambda s: s["score"])

            group_best[(obj_class, bucket)] = (winner["idx"], winner["depth"], winner["score"])
            for s in within_threshold:
                if s["disqualified"]:
                    disqualified_debug.append({
                        "idx": s["idx"],
                        "class": obj_class,
                        "bucket": bucket,
                        "occlusion": round(s["occlusion"], 3),
                        "chosen_anyway": s["idx"] == winner["idx"],
                    })

        return (group_best, billboard_pools, card_sources, skipped_debug,
                disqualified_debug, synthetic_skipped)

    def _write_debug(
        self, skipped: list, group_best: dict, disqualified: list, billboard_pools: dict,
        synthetic_skipped: int = 0,
    ):
        if self.output is None:
            return
        payload = {
            "billboard_distance_m": self.config.billboard_distance_m,
            "billboard_top_k": self.config.billboard_top_k,
            "min_mesh_angular_px": self.config.min_mesh_angular_px,
            "viewer_px_per_degree": self.config.viewer_px_per_degree,
            "summary": {
                "skipped_env_or_filtered": len(skipped),
                "skipped_synthetic": synthetic_skipped,
                "groups_billboard_only": len(billboard_pools) - len(group_best),
                "groups_meshified": len(group_best),
            },
            "skipped": skipped,
            "occlusion_disqualified": disqualified,
            "groups": [
                {"class": cls, "bucket": bucket, "representative_idx": idx, "depth_m": round(depth, 2), "score": round(score, 3)}
                for (cls, bucket), (idx, depth, score) in group_best.items()
            ],
            "billboard_pools": billboard_pools,
        }
        with open(self.output / "asset_debug.json", "w") as f:
            json.dump(payload, f, indent=2)

    def _sample_object_depth(self, box, panorama_depth, pano_w, pano_h) -> float | None:
        """Sample median depth in a patch around the bbox centre in the panorama depth map."""
        if box is None or panorama_depth is None or pano_w is None or pano_h is None:
            return None

        bx, by, bw, bh = box
        cx = bx + bw / 2.0
        cy = by + bh / 2.0

        sx = panorama_depth.width / pano_w
        sy = panorama_depth.height / pano_h
        dx = int(round(cx * sx))
        dy = int(round(cy * sy))

        r = 5
        x1 = max(0, dx - r)
        x2 = min(panorama_depth.width, dx + r)
        y1 = max(0, dy - r)
        y2 = min(panorama_depth.height, dy + r)

        patch = panorama_depth.depth[y1:y2, x1:x2]
        valid = patch[(patch > 0) & np.isfinite(patch)]
        return float(np.median(valid)) if len(valid) > 0 else None

    def has_expected_output(self, context: PipelineContext) -> bool:
        count = context.input_object(ContextKey.OBJECT_COUNT)
        if count is None:
            # No OBJECT_COUNT anywhere upstream means Object Segmentation is
            # disabled (permanent, not "pending") -- nothing to generate
            # assets for and never will be. Matches what count == 0 would
            # already return below (the loop is simply skipped); treating
            # None differently forced this stage, and everything after it via
            # the dirty cascade, to rerun on every single invocation.
            return True
        if context.object("billboard_pools") is None:
            return False
        panorama_depth = context.input_depth(ContextKey.PANORAMA_OBJECT_DEPTH)
        panorama = context.input_panorama(ContextKey.PANORAMA)
        pano_w = panorama.width if panorama is not None else None
        pano_h = panorama.height if panorama is not None else None

        region_type_depth = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP)
        group_best, _pools, _cards, _skipped, _disq, _syn = self._curate(
            count, context.object, context.image, panorama_depth, pano_w, pano_h,
            region_type_map=region_type_depth.depth if region_type_depth is not None else None,
        )
        # A group whose reconstruction was tried and failed (empty mask, meshify
        # error) has no mesh and never will without a --rerun; the outcome record
        # says it was tried, so it doesn't hold the stage, and every stage after it,
        # incomplete on every invocation.
        outcomes = context.object(MESH_OUTCOMES_KEY) or {}
        for obj_class, bucket in group_best:
            key = f"category_mesh_{obj_class}_{bucket}"
            if context.mesh(key) is None and key not in outcomes:
                return False
        # Deliberately NOT checking for the _card meshes, even though run() publishes
        # them. _build_card_meshes skips a group whose crop is missing or whose card
        # build raised, by design -- so requiring the full set here would leave any
        # such group reporting this stage incomplete on every single invocation, and
        # with it every stage downstream via the dirty cascade. A context carrying
        # cards built under an older texture-selection rule is a --rerun, not a
        # cache-validity question.
        # Deliberately NOT checking for crop_delit_{i}. run() tolerates
        # IntrinsicDiffusion failing on an individual crop and leaves that one lit,
        # so requiring the full set here would make a permanently-failing crop
        # report this stage incomplete on every invocation -- and with it every
        # stage downstream, forever. This mirrors run()'s own tolerance, which is
        # the rule that keeps the dirty cascade from latching on.
        #
        # The cost is that turning use_intrinsic_delighting on for an
        # already-cached scene doesn't retroactively delight it; billboards fall
        # back to crop_{i} until the stage is rerun with --rerun.
        #
        # Card LODs are left out for the same reason and with the same cost.
        # _build_card_meshes skips a group whose top crop is missing or whose card
        # fails to build, so requiring the full set here could latch the cascade on a
        # group that can never produce one -- and SceneGenerationStage already treats
        # a missing card as "billboard instead", which is exactly the old behaviour.
        # Enabling cards on a cached scene therefore needs --rerun too.
        return True

    def model_names(self) -> list[str]:
        names: list[str] = []
        for gen_type in {self.config.generator_type, *self.config.category_generators.values()}:
            names = names + ModelGenerator.model_names(type=gen_type)
        if self.config.use_intrinsic_delighting:
            from pipeline.intrinsic_images.image_intrinsics import ImageIntrinsics
            names = names + ImageIntrinsics.model_names()
        return names

    def contribute_report(self, context: PipelineContext):
        from pipeline.report.report_section import ReportSection
        count = context.object(ContextKey.OBJECT_COUNT)
        if count is None or count == 0:
            return None

        seen_groups: set[tuple[str, int]] = set()
        images = []
        total_verts = 0
        total_faces = 0

        for i in range(count):
            meta = context.object(f"metadata_{i}") or {}
            obj_class = meta.get("class", f"Object {i + 1}")
            bucket = int(meta.get("bucket") or 0)
            group = (obj_class, bucket)
            mesh_key = f"category_mesh_{obj_class}_{bucket}"
            mesh = context.mesh(mesh_key)
            crop = context.image(f"crop_{i}")

            if group not in seen_groups:
                seen_groups.add(group)
                if mesh is not None:
                    total_verts += mesh.vertex_count
                    total_faces += mesh.face_count
                if crop is not None and len(images) < 6:
                    label = f"{obj_class} #{bucket}" if bucket else obj_class
                    if mesh is not None:
                        label += f" ({mesh.vertex_count:,}v)"
                    images.append((crop.image, label))

        reconstructed = len(seen_groups)
        stats = {"Categories reconstructed": str(reconstructed)}
        if reconstructed > 0:
            stats["Total vertices"] = f"{total_verts:,}"
            stats["Total triangles"] = f"{total_faces:,}"
            stats["Generator"] = self.config.generator_type.name
            if self.config.category_generators:
                stats["Generator overrides"] = ", ".join(
                    f"{c}: {t.name}" for c, t in sorted(self.config.category_generators.items())
                )
        return ReportSection(
            stage_name=self.name,
            title="3D Object Reconstruction",
            body=(
                "One 3D mesh is generated per visual-similarity bucket within each object "
                "category, using the closest instance in that bucket as the representative "
                f"crop. The {self.config.generator_type.name} model reconstructs a textured "
                "mesh, which is normalised to a 1 m canonical box. At scene placement, "
                "instances closer than the mesh distance threshold use the bucket's mesh "
                "(with a random rotation); farther instances use a billboard drawn from the "
                "bucket's curated crop pool."
            ),
            images=images,
            stats=stats,
        )

    def clean_up(self):
        self._close_supersampler()
        super().clean_up()


def _crop_too_dark(crop, min_mean: float = 30.0) -> bool:
    """True when the crop's opaque pixels average darker than min_mean (0-255)."""
    if crop is None:
        return False
    try:
        arr = np.asarray(crop.image.convert("RGBA"), dtype=np.float32)
    except Exception:
        return False
    opaque = arr[..., 3] > 127
    if opaque.sum() < 16:
        return False
    return float(arr[..., :3][opaque].mean()) < min_mean


def _check_class_likeness(mesh, cls: str, threshold: float, log, label: str) -> None:
    """Raise when a rendered mesh does not look like its class to CLIP (see
    scene.mesh_check); a check that cannot run is not a rejection."""
    if threshold <= 0:
        return
    try:
        from scene.mesh_check import class_likeness
        score = class_likeness(mesh.mesh, cls)
    except Exception as exc:
        log(f"  {label}: class-likeness check unavailable ({exc})")
        return
    log(f"  {label}: looks like a {cls} with p={score:.2f}")
    if score < threshold:
        raise ValueError(f"rendered, it does not look like a {cls} (p={score:.2f} < {threshold:.2f})")


def _rotation_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The 4x4 rotation that takes unit vector a onto unit vector b by the shortest way."""
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    out = np.eye(4)
    if c < -1.0 + 1e-9:
        return out
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    out[:3, :3] = np.eye(3) + vx + vx @ vx / (1.0 + c)
    return out


def _axis_aligned_fraction(mesh) -> float:
    """Share of the surface area on faces whose normal is within ~11 deg of an axis."""
    t = mesh.mesh
    normals = np.abs(np.asarray(t.face_normals))
    area = np.asarray(t.area_faces)
    total = float(area.sum())
    return float(area[normals.max(axis=1) > 0.98].sum() / total) if total > 0 else 0.0
