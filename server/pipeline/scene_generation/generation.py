import json
import math
from typing import Optional, Any
from logging import Logger

import torch

from pipeline.pipeline_stage import PipelineStageConfiguration, PipelineStage, SemanticKey
from pipeline.pipeline_context import PipelineContext, ContextKey
from pipeline.object_typing.categories import (
    ENVIRONMENT_CATEGORIES as _ENV_CATEGORIES, normalize_category,
)
from pipeline.object_typing.categories import (
    GRASS_TUFT_CATEGORY, ALWAYS_MESH_CATEGORIES, OUTPAINTED_PLACEABLE_CATEGORIES,
)
from pipeline.scene_generation.projection import (
    height_map_y_at,
    mesh_y_at,
    terrain_local_xz,
    unproject_bbox,
    unproject_bbox_equirect,
    class_height_range,
    class_typical_height,
)
from pipeline.scene_generation.object_scale import collect_anchor, fit_object_scale, is_metric_authored
from pipeline.scene_generation.photo_box_fit import (
    appearance_match, box_angles, fit_to_box, silhouette_iou, surface_samples,
)
from pipeline.segmentation.hires_crops import is_photographed, hires_key, CAPTURED_FOV_RESTRICTED_KEY
from util.captured_cone import captured_cone_from_context
from util.lod_metrics import angular_height_px
from scene.scene import Scene
from scene.object import Object3D
import re
import numpy as np
from PIL import Image as PILImage


class SceneGenerationConfiguration(PipelineStageConfiguration):
    def __init__(
        self,
        name: str,
        device: torch.device,
        torch_dtype: Any,
        log: Logger,
        keys=None,
        seed: int = 0,
        eye_height_meters: float = 1.8,
        min_mesh_height_fraction: float | None = None,
        min_mesh_angular_px: float = 250.0,
        viewer_px_per_degree: float = 34.0,
        viewer_move_radius_m: float = 2.0,
        object_scale_correction: bool = True,
        object_scale_max_correction: float = 8.0,
        object_scale_min_anchors: int = 6,
        object_scale_num_bins: int = 6,
        metric_height_m: dict[str, float] | None = None,
        metric_height_jitter: float = 0.25,
        overlap_rejection: bool = True,
        overlap_min_separation: float = 0.35,
        overlap_min_separation_overrides: dict[str, float] | None = None,
        overlap_exempt_classes: list[str] | None = None,
        runtime_lods: bool = True,
        card_preferred_classes: "list[str] | None" = None,
        lod_mesh_screen_fraction: float = 0.12,
        species_lod_mesh_screen_fraction: float = 0.02,
        lod_card_screen_fraction: float = 0.025,
        lod_billboard_screen_fraction: float = 0.003,
        lod_exempt_classes: list[str] | None = None,
        water_allowed_classes: list[str] | None = None,
        water_only_classes: list[str] | None = None,
        water_draft_fraction: float = 0.15,
        landform_draft_fraction: float = 0.03,
        footprint_seat_classes: list[str] | None = None,
        footprint_max_relief: float = 1.5,
        always_mesh_classes: list[str] | None = None,
        outpainted_classes: list[str] | None = None,
        skip_far_objects: bool = True,
        sliver_min_box_px: float = 8.0,
        sliver_max_box_aspect: float = 12.0,
        sliver_exempt_classes: list[str] | None = None,
        far_landmark_classes: list[str] | None = None,
        landmark_distance_fraction: float = 0.75,
        plan_landmark_distance: bool = True,
        borrow_mesh_classes: list[str] | None = None,
        mesh_near_distance_m: float = 15.0,
        mesh_shape_min_ratio: float = 1.4,
        species_mesh_near_distance_m: float = 60.0,
        plan_size_anchor: bool = True,
        plan_size_classes: list[str] | None = None,
        plan_size_tolerance: float = 2.0,
        plan_bands: bool = True,
        plan_band_region: dict[str, str] | None = None,
        plan_band_rows: int = 6,
        plan_population: bool = True,
        plan_population_classes: list[str] | None = None,
        plan_population_near_m: float = 15.0,
        plan_population_fill: bool = True,
        plan_population_density_m2: dict[str, float] | None = None,
        plan_population_margin_deg: float = 20.0,
        plan_population_drift: float = 1.0,
        plan_population_drift_wavelength_m: tuple = (2.5, 8.0),
        plan_population_clump: float = 0.0,
        vegetation_lean_deg: dict | None = None,
        plan_population_jitter_m: float = 0.12,
        species_min_mesh_angular_px: float = 40.0,
    ):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        # The scene plan's standing height for a class replaces CLASS_HEIGHT_RANGE_M
        # with [size/tol, size*tol]: a detection outside it is moved along its ray
        # until it stands inside (unproject_bbox_equirect), a painted copy outside it
        # is dropped, and a plan region (forest) becomes a band of plan-sized
        # instances at the furthest ground the world has (plan_bands.py).
        self.plan_size_anchor = bool(plan_size_anchor)
        self.plan_size_classes = list(plan_size_classes if plan_size_classes is not None else ["tree", "building", "person"])
        self.plan_size_tolerance = float(plan_size_tolerance)
        self.plan_bands = bool(plan_bands)
        self.plan_band_region = dict(plan_band_region if plan_band_region is not None else {"forest": "tree"})
        self.plan_band_rows = int(plan_band_rows)
        # The painted population of these classes is re-dealt across the plan's
        # species by density and where (plan_population.py): the painter copies each
        # bucket as often as its detections suggest, and on Rainier a junk bucket
        # was the meadow's most common flower.
        self.plan_population = bool(plan_population)
        self.plan_population_classes = list(plan_population_classes if plan_population_classes is not None else ["flower"])
        self.plan_population_near_m = float(plan_population_near_m)
        # ...and brought up to the plan's density inside plan_population_near_m across
        # the photographed cone (plus a margin either side): plants per m2 per density
        # word, the shortfall sampled by area on vegetation (plan_population.py).
        self.plan_population_fill = bool(plan_population_fill)
        self.plan_population_density_m2 = {str(k).lower(): float(v) for k, v in (plan_population_density_m2 or {}).items()}
        self.plan_population_margin_deg = float(plan_population_margin_deg)
        # A species is dealt in drifts a few metres across rather than plant by plant
        # (plan_population.SpeciesDrifts; 0 deals every plant on its own).
        self.plan_population_drift = float(plan_population_drift)
        self.plan_population_drift_wavelength_m = tuple(float(v) for v in plan_population_drift_wavelength_m)
        # Strength of the foreground fill's density field (0: an even spread).
        self.plan_population_clump = float(plan_population_clump)
        # Standard deviation of a plant's lean from upright, per class (degrees).
        self.vegetation_lean_deg = {str(k).lower(): float(v) for k, v in (vegetation_lean_deg or {}).items()}
        # ...and moved up to this far off the painter's grid (relabel_population).
        self.plan_population_jitter_m = float(plan_population_jitter_m)
        # A species mesh (one plant, a few hundred faces, its own card beyond the
        # runtime LOD) is worth keeping as geometry far smaller on screen than a
        # reconstruction: a 0.4 m flower at 15 m is 1.5 deg, 52 px at 34 px/deg.
        self.species_min_mesh_angular_px = float(species_min_mesh_angular_px)
        # See categories.ALWAYS_MESH_CATEGORIES: placed as a reconstruction at any
        # size, borrowing a sibling bucket's when their own has none, and given no
        # camera-facing billboard LOD.
        self.always_mesh_classes = frozenset(
            always_mesh_classes if always_mesh_classes is not None else ALWAYS_MESH_CATEGORIES
        )
        # Exempt from the _MAX_OBJECT_SIZE_M cull: a landmark (the Eiffel Tower)
        # really is taller than 25 m, and placed at the depth clamp its size is
        # angular extent x that distance -- right on screen, which is what matters
        # for something that far away.
        # Named landmarks are placed at this fraction of the far clip plane (0 = where
        # the depth map put them); see run.
        self.landmark_distance_fraction = float(landmark_distance_fraction)
        # Scene Plan (docs/hybrid-scene-plan.md): a landmark the plan read with a
        # distance (visible or inferred) is pushed to that distance instead of the
        # fixed fraction of the far clip, capped just inside the far clip.
        self.plan_landmark_distance = bool(plan_landmark_distance)
        # Non-always-mesh classes that also wear a sibling bucket's mesh when their
        # own has none (see run).
        self.borrow_mesh_classes = frozenset(borrow_mesh_classes if borrow_mesh_classes is not None else ["tree"])
        # A card-preferred class (flowers, trees) still stands as its reconstruction
        # when the instance is within mesh_near_distance_m of the viewer AND the
        # mesh has the surface complexity of the real thing: surface area over
        # convex-hull area >= mesh_shape_min_ratio (Rainier's conifers: 1.90 and
        # 1.57 for the two that look like firs, 1.20 and 1.06 for the two smooth
        # cones). Far instances keep the card, which is their photograph. "Everything
        # looks like billboards" (user, 2026-10-19) was the near trees.
        self.mesh_near_distance_m = float(mesh_near_distance_m)
        self.mesh_shape_min_ratio = float(mesh_shape_min_ratio)
        # A Species Assets mesh (procedural, coloured from the photo) is the point of
        # the near field: it stays a mesh this far out, whatever its hull ratio.
        self.species_mesh_near_distance_m = float(species_mesh_near_distance_m)
        self.far_landmark_classes = frozenset(
            far_landmark_classes if far_landmark_classes is not None
            else ["tower", "monument", "landmark", "statue", "skyscraper", "lighthouse"]
        )
        # See hires_crops.is_photographed.
        self.outpainted_classes = frozenset(
            outpainted_classes if outpainted_classes is not None else OUTPAINTED_PLACEABLE_CATEGORIES
        )
        # Runtime LODs. The mesh-vs-card choice (min_mesh_angular_px) is made ONCE,
        # from the start position; walk up to a card and it stays a card, walk away
        # from a mesh and it stays an 8,000-triangle mesh. With this on, every
        # placed instance also carries its other representations (reconstruction,
        # crossed card, camera-facing billboard) as Object3D.lods, and the client
        # builds a LODGroup that swaps between them by projected screen height. The
        # fractions are Unity's screenRelativeTransitionHeight: the level is shown
        # while the instance fills at least that fraction of the screen height, and
        # the last one's value is the cull threshold (0 = never culled).
        self.skip_far_objects = bool(skip_far_objects)
        # A detection box thinner than sliver_min_box_px, or more than
        # sliver_max_box_aspect times longer than it is tall (or the reverse), is
        # not a picture of an object: Paris's object 51 was a "boat" box of 787 x 4
        # panorama pixels -- the far quay's waterline -- and stood in the river as
        # a 14 m blue panel. Classes that really are that elongated are exempt.
        self.sliver_min_box_px = float(sliver_min_box_px)
        self.sliver_max_box_aspect = float(sliver_max_box_aspect)
        self.sliver_exempt_classes = frozenset(
            sliver_exempt_classes if sliver_exempt_classes is not None
            else ["bridge", "fence", "wall", "railing", "train", "pier", "jetty", "dock", "road", "river"]
        )
        self.runtime_lods = bool(runtime_lods)
        # Classes whose card stands in for their reconstruction whenever both
        # exist: a wildflower's card is its reference view at full resolution,
        # while TRELLIS made Rainier's flowers leafy stalks with specks of bloom.
        self.card_preferred_classes = frozenset(str(c).lower() for c in (card_preferred_classes or []))
        self.lod_mesh_screen_fraction = float(lod_mesh_screen_fraction)
        # A species mesh is a plant, cheap (600-2900 faces) and coloured from the
        # photo; its card is a photo crop with the meadow in its matte. Keep the mesh
        # to a smaller screen height than a reconstruction (Rainier: 1,650 of 2,200
        # mid-field flowers were cards at 10-28 m and read as blobs).
        self.species_lod_mesh_screen_fraction = float(species_lod_mesh_screen_fraction)
        self.lod_card_screen_fraction = float(lod_card_screen_fraction)
        self.lod_billboard_screen_fraction = float(lod_billboard_screen_fraction)
        # Ground cover is thousands of instances sharing one card; a LODGroup and
        # two extra children per tuft is cost without a visible gain.
        self.lod_exempt_classes = frozenset(
            lod_exempt_classes if lod_exempt_classes is not None else [GRASS_TUFT_CATEGORY]
        )
        # Classes that may stand on the water surface; everything else that snaps
        # onto the water mesh is dropped (see ground_y_at / dropped_in_water).
        self.water_allowed_classes = frozenset(
            water_allowed_classes if water_allowed_classes is not None
            # ... and what is built in water: a fountain in a lagoon was dropped as if it were a shrub
            else ["boat", "ship", "animal", "person", "rock", "bird", "fountain", "buoy", "pier", "dock", "jetty"]
        )
        # Classes that float: a painted instance whose snap lands on ground is
        # dropped (Paris: boats standing on the quay 5-11 m from the river), and
        # one on water sits water_draft_fraction of its height below the surface.
        # Detections are kept wherever they land; they are evidence.
        self.water_only_classes = frozenset(
            water_only_classes if water_only_classes is not None else ["boat", "ship"]
        )
        self.water_draft_fraction = water_draft_fraction
        # A modelled landform standing in water (a sea stack) is sunk by this part of
        # its height, so the underside's rim is below the surface all the way round.
        self.landform_draft_fraction = float(landform_draft_fraction)
        # A rigid thing that lies on the ground (a rock) sits at the lowest ground under its footprint, not at the
        # ground under its centre: on a steep slope the centre's height left a slab's downhill side metres in the
        # air. A painted copy whose footprint spans more relief than footprint_max_relief times its own height
        # would be mostly buried uphill and is dropped; one the photograph shows is kept, seated low.
        self.footprint_seat_classes = frozenset(footprint_seat_classes if footprint_seat_classes is not None else ["rock"])
        self.footprint_max_relief = float(footprint_max_relief)
        # Sent to the client as the target world-space depth of the terrain
        # center below the viewer; the client pushes the whole scene down to match.
        self.eye_height_meters = eye_height_meters
        # Floor on a category mesh's own vertical extent, as a fraction of its
        # largest, below which the instance is billboarded rather than scaled to
        # match its detection's height. Resolved here rather than as a default
        # argument because _MIN_MESH_HEIGHT_FRACTION is defined below this class;
        # see it for the four-capture sweep behind the value.
        self.min_mesh_height_fraction = (
            _MIN_MESH_HEIGHT_FRACTION if min_mesh_height_fraction is None
            else float(min_mesh_height_fraction)
        )
        # Bake-time mesh-vs-billboard cutoff, as the screen height the instance
        # subtends rather than its distance from the camera. An instance that
        # renders at least this many display pixels tall uses its bucket's 3D
        # mesh; anything smaller takes the card or billboard LOD. See
        # util/lod_metrics.py for why projected size and not distance, and why
        # height and not area.
        #
        # This replaced mesh_lod_distance_m and its per-class override table. The
        # override table only ever had one entry -- grass_tuft, pinned at 3 m to
        # undo a global cutoff tuned for subjects you look AT -- and that entry is
        # exactly the mismatch a size metric removes: grass measures p50 44 px /
        # p90 111 px on the Rainier capture and falls below any useful threshold
        # on its own, with no class named anywhere.
        self.min_mesh_angular_px = float(min_mesh_angular_px)
        # Display angular resolution the threshold above is quoted against. 34
        # px/deg is Vision Pro class. This exists so the threshold can be read as
        # what it actually is (a resolvability limit) and so it tracks the target
        # display instead of silently meaning something else on new hardware --
        # the product min_mesh_angular_px / viewer_px_per_degree is the real
        # quantity, ~7.4 deg at the defaults.
        self.viewer_px_per_degree = float(viewer_px_per_degree)
        # How far the viewer may walk from the capture origin. Angular size is
        # evaluated at the CLOSEST they can get (distance minus this), not at the
        # bake position -- see angular_height_px. The old distance cutoff did not
        # need this because distance changes by at most the distance walked;
        # angular size goes as 1/d and does not share that property.
        self.viewer_move_radius_m = float(viewer_move_radius_m)
        # Learn a depth -> size-correction curve from objects with known real-world
        # heights and apply it to every placed object's extent. See
        # scene_generation/object_scale.py for why object size arrives compressed and
        # why the correction belongs here rather than in the depth map.
        self.object_scale_correction = object_scale_correction
        # Ceiling (and, reciprocally, floor) on that correction. Bounds the damage
        # when a scene's anchors are few and unrepresentative -- a wrong 8x is bad,
        # an unbounded one takes an object across the whole terrain grid.
        self.object_scale_max_correction = object_scale_max_correction
        # Minimum anchors before any correction is attempted. Below this the fit is
        # skipped entirely and objects keep their uncorrected size.
        self.object_scale_min_anchors = object_scale_min_anchors
        # Depth bins used to resolve the correction's depth dependence. Adapts down
        # automatically when there are too few anchors to fill them.
        self.object_scale_num_bins = object_scale_num_bins
        # {class: real-world height in metres}. For classes where the detector boxes a
        # PART of what has to be placed, so the measurement is accurate but describes
        # the wrong object -- see the metric-height block in run(). Empty by default:
        # measuring is the right answer everywhere it works, and each entry here is an
        # explicit claim that it does not for that class.
        self.metric_height_m = dict(metric_height_m or {})
        # Fractional spread around the authored height, so an authored class does not
        # render as a field of identical clones. Mirrors grass's tuft_height_jitter.
        self.metric_height_jitter = float(metric_height_jitter)
        # Drop an object whose footprint lands too far inside one already placed.
        # Objects arrive from several independent producers -- detections, painted
        # distribution points, per-class scatter -- none of which can see what the
        # others put down, so nothing upstream is in a position to prevent two of
        # them occupying the same ground.
        self.overlap_rejection = bool(overlap_rejection)
        # Centre separation as a fraction of the two footprint radii summed: 1.0 is
        # exactly touching, 0 is concentric. An object is rejected below this.
        # Deliberately well under 1 -- real scenes are full of legitimately
        # overlapping footprints (a chair tucked under a table, a boat against a
        # dock), and the target here is the pathological case, not contact.
        self.overlap_min_separation = float(overlap_min_separation)
        # Per-class override of that separation, {class_name: fraction}. The global
        # value is deliberately permissive because the scene is mostly discrete
        # objects whose footprints legitimately touch. It is far too permissive for
        # a class placed as a POPULATION, where the same "pathological case only"
        # reasoning stops applying: those instances come from several producers at
        # once (real detections, painted distribution points) and are dense enough
        # that ordinary overlap IS the artefact.
        #
        # Measured on the Rainier capture. 44 real flower detections land within
        # 1.5 m of the camera (median 0.57 m) because the panorama's near-nadir band
        # over-splits one flower mass into dozens of boxes, and Distribution
        # Synthesis then paints 275 more on top of them. Their median centre
        # separation is 0.118 m against a median footprint width of 0.137 m -- so
        # they overlap by default, while the global 0.35 only rejects centres inside
        # 5.2 cm and passed 63 of the 115 instances within 3 m as interpenetrating.
        #
        # 0.8 rather than 1.0 (exactly tangent): real vegetation does grow into its
        # neighbours and demanding tangency reads as a planted grid, plus it starts
        # culling real detections rather than the painted surplus -- at 1.0, 20 of
        # 44 real flowers are dropped by each other, against 14 at 0.8. Measured
        # effect at 0.8: 63 -> 16 interpenetrating within 3 m, near-field flower
        # density 21.6 -> 12.1 per m2, 82 vegetation instances rejected of which 56
        # are synthetic.
        #
        # NOTE what this does NOT fix: the near field stays far denser than the rest
        # of the disc (12.1 per m2 inside 1 m against 0.1 past 5 m). That gradient is
        # not overlap -- it is 44 real detections genuinely occupying the first
        # metre, and Distribution Synthesis painting at the density they imply out to
        # its full_density_radius_m floor of 3 m. Removing it means either deleting
        # real detections or emptying the meadow (see the group_radius block in
        # distribution_synthesis.py for why that radius only ever extends), so it is
        # deliberately left alone here.
        self.overlap_min_separation_overrides = dict(overlap_min_separation_overrides or {})
        # Classes exempt from the test entirely, and from the occupancy set that
        # feeds it. Ground cover is the case this exists for: it is placed BY a
        # density, thousands of instances deliberately interpenetrating to read as
        # continuous cover, and testing it would both reject most of it and make the
        # check O(n^2) over the whole population instead of over the few dozen
        # discrete objects that actually matter.
        self.overlap_exempt_classes = frozenset(
            overlap_exempt_classes if overlap_exempt_classes is not None else [GRASS_TUFT_CATEGORY]
        )

# Objects whose estimated real-world largest dimension exceeds this threshold (meters)
# are assumed to be large scene elements (mountains, hills, sky) and are skipped.
#
# This is a backstop, not the primary defence: an object this big is nearly always
# a background crop whose depth the panorama map could not measure, and Panorama
# Asset Generation's max_background_fraction gate rejects those on the evidence
# rather than on the symptom. What survives to here is the residue -- a box with a
# real depth sample that still unprojects absurdly large.
#
# Lowered 40 -> 25. At 40 the gate only ever caught the truly degenerate (a 349 m
# crop of sky on a Shark Fin Cove capture) while passing a 38.1 m "lighthouse" of
# blank sky, and on a Paris capture a 38.5 m and a 21.3 m "boat" on the Seine. 25 m
# still clears everything those captures place legitimately -- the largest are a
# 14.1 m building at 31.8 m and a 12.1 m riverboat -- and it is above the height of
# any class in OBJECT_HEIGHT_PRIORS by a wide margin. Raise it for a capture whose
# subject genuinely is a single large structure filling the frame.
_MAX_OBJECT_SIZE_M = 25.0
# The same backstop for a detection a model was built from (see `modelled` in the stage).
_MODELLED_OBJECT_SIZE_FACTOR = 4.0

# A category mesh is scaled to match its instance's detected HEIGHT (see the mesh
# branch in run()), which needs its own vertical extent as the divisor. Below this
# fraction of its largest extent the mesh is effectively a flat sheet, that divisor
# is noise, and matching height would blow the other axes up by 1/extent_y -- so the
# instance is billboarded instead.
#
# Config default only; the live value is SceneGenerationConfiguration's
# min_mesh_height_fraction. See config.yaml for the sweep this was chosen from.
#
# Lowered 0.25 -> 0.10. At 0.25 this is not the sheet test it reads as: dividing by
# the LARGEST extent makes it "is this taller than a quarter of its length?", which a
# low-profile subject fails by being correctly shaped. On the Paris capture it
# rejected all four boat reconstructions -- category_mesh_boat_0 is [1.000, 0.560,
# 2.613], a 2.6-long, 1.0-wide, 0.56-tall riverboat, and it missed the bar by 0.036 --
# and with them all 27 boat instances on the Seine, which is the whole subject of that
# capture. building_0 (0.205) went the same way.
#
# Replayed over every instance of all four landscape captures, the threshold turns out
# to be almost entirely inert. Instances admitted to a mesh, by threshold:
#
#     thresh   Paris     Rainier    Iceland   Shark Fin
#     0.25     49/86     294/473    0/80      0/42
#     0.20     54/86     294/473    0/80      0/42
#     0.15     69/86     294/473    0/80      0/42
#     0.10     70/86     294/473    0/80      0/42
#     0.00     70/86     294/473    0/80      0/42
#
# Rainier does not move at all -- not the count and not the class histogram (211
# flower, 46 plant, 15 person, 11 tree, 6 rock, 3 bush, 2 boat at 0.25 and at 0.00
# alike) -- and neither do Iceland or Shark Fin. Only Paris ever depended on it.
#
# What makes that safe is that the three gates below already catch everything this one
# was raised to catch. Rainier's own Y-gate rejections all fail the aspect test
# independently: aircraft_0 at 12.8:1 against its box, animal_0 at 11.9:1, and ship_0,
# whose extents are [0.926, 1.000, 41.182] -- 41x longer in Z than tall, and note it
# passes the THICKNESS test at min/mid 0.926, so aspect is the only thing standing
# between that mesh and the scene. The original 47.2 m other_0 sheet is likewise an
# aspect and rendered-size failure, not a Y failure.
#
# 0.10 rather than 0.00 because the divisor still wants a floor: extent_y is what
# scale divides by, and while the rendered-size backstop bounds the result, leaving
# the ratio unguarded means a near-degenerate mesh reaches that backstop by way of a
# 1000x scale. 0.10 sits below Paris's lowest legitimate keeper (boat_3 at 0.156, and
# table_0 at 0.134) with room, and 2.5x under the old value.
_MIN_MESH_HEIGHT_FRACTION = 0.10

# "Is this a flat picture, or does it have volume in the round?", asked as the thinnest
# extent over the SECOND largest -- which is what catches a mesh that is a flat CARD
# rather than a flat pancake.
#
# _MIN_MESH_HEIGHT_FRACTION above only ever looks at extent_y, so it sees a horizontal
# sheet and is blind to a vertical one -- an upright card has extent_y == its largest
# extent and scores a perfect h_frac of 1.000. Measured on the Rainier capture,
# category_mesh_tree_0 came back [0.965, 1.000, 0.0829]: a panel twelve times wider
# than it is thick, h_frac 1.000, and 67 of its 108 instances were placed, rendering
# up to 5.3 m tall x 5.1 m wide x 0.44 m thick. That is the "large rectangular slab"
# in the scene, and it is a tree. category_mesh_forest_0 (0.0814) is the same shape.
#
# The cause is upstream and not fixable here: SAM3D reconstructs a shallow single-view
# relief from a foliage crop, and Mesh.repair()'s Poisson pass seals that relief into a
# thin closed shell. A billboard is the honest representation of a subject that was
# never reconstructed in the round, and rejecting here is what falls back to one.
#
# Measured against the LARGEST extent this reads as a sheet test but is really an
# "is it tall and narrow" test, and those are different shapes: a sheet has one small
# axis and two large (a tree card, [0.95, 1.00, 0.10]), while a mast, a trunk or a
# person has TWO small axes ([0.15, 1.00, 0.14]). Only the second largest tells them
# apart, and dividing by the largest cannot: on the 2026-08-08 run the sheets sat at
# 0.044-0.111 of their largest and the keepers at 0.131-0.866, a gap of 1.18x, so the
# threshold sat inside SAM3D's own run-to-run drift -- the same tree bucket measured
# 0.083 one run and 0.097 the next.
#
# Over the second largest the two populations separate by 6x instead: sheets score
# 0.082 (forest), 0.084 (statue), 0.101 (tree), 0.108 (rock), 0.159 (bush), 0.207
# (bench), 0.225 (aircraft); keepers score 0.657 (table), 0.811 (traffic_light), 0.850
# (boat), 0.866 (a grass card), 0.878-0.994 (every flower, person, building, tower,
# plant). 0.4 sits in the middle of that gap with ~4x of margin on either side, which
# is what makes it robust to a reconstruction that comes back slightly different.
#
# It also has to admit a deliberately narrow card: a 3-plane fan is [W, 1.0, 0.866W]
# for any width W, which scores a constant 0.866 here and would have been rejected
# outright by the old test for any conifer narrower than about 1:8.
#
# 2026-10-14: lowered to 0.3 for TRELLIS.2 reconstructions. Its upright lupine
# (category_mesh_flower_1, the one draw of six Rainier crops that agreed with its
# picture, plausibility 0.11) measured 0.38: a 1 m wide, 0.4 m deep flower stalk is
# the real shape, not a card, and 0.4 billboarded all 14 of its instances. The worst
# genuine sheet in the table above sits at 0.225, so 0.3 keeps 1.3x of margin.
_MIN_MESH_THICKNESS_FRACTION = 0.3

# A reconstructed category mesh describes the same object its instance's 2D box
# measured, so the two have to agree about that object's shape. This is the ratio
# between the mesh's own width:height and the detection's, above which they don't:
# the mesh is a bad reconstruction of something else, and the instance is billboarded
# rather than scaled to fit.
#
# This is the check that actually catches unbounded mesh scaling, because it looks at
# the mismatch rather than at either side alone -- and both `other` instances that
# blew up on the Rainier capture fail it by two orders of magnitude:
#
#     idx 77   detection 0.70 x 3.00 m  -> 0.23:1      mesh 15.7:1   ratio 67x
#     idx 7    detection 1.81 x 1.01 m  -> 1.79:1      mesh 15.7:1   ratio 8.8x
#
# while the legitimate meshes sit near 1: the same capture's flowers are a 0.42:1
# mesh against a ~0.36:1 detection, a ratio of 1.2. 4.0 leaves a wide margin over
# that and still rejects everything measured to have gone wrong. It would also have
# caught the 38.1 m Shark Fin Cove "lighthouse", which was a sky crop meshed as a
# broad flat shell against a tall narrow box.
_MAX_MESH_ASPECT_RATIO = 4.0

# How horizontally elongated a mesh must be before the aspect test above will judge
# it against its END-ON silhouette instead of its broadside one.
#
# The relaxation only makes sense for a shape that HAS a distinct end-on view. For a
# compact or upright mesh the two horizontal extents are nearly equal and the
# relaxation is free permissiveness. Measured elongation, max(x,z)/min(x,z):
#
#     Paris   boat_3      7.86     boat_2  3.92     boat_0  2.41     building_0 8.79
#     Rainier tree_0      1.76     plant_2 1.09     flower_0 1.11    person_0   1.05
#
# 2.0 sits in the gap. Above it are the long, low subjects the gate was mis-reading;
# below it are the upright ones it was reading correctly all along.
#
# Replayed over every instance of all four landscape captures, with the band form
# below: Rainier and Shark Fin come out BYTE-IDENTICAL (294/473 and 0/42, same class
# histograms), Paris gains 6 boats on the 2026-08-24 run and 7 boats plus 2 landmark
# on the 2026-08-18 one, and no capture loses an instance.
#
# The one cost is Iceland, which gains 3 `animal` meshes (category_mesh_animal_2,
# [1.000, 0.560, 2.833] -- elongated enough to qualify, and it clears the height and
# sheet gates on its own). Those are hallucinated detections and this makes them
# meshes rather than billboards. Judged acceptable because they were junk either way
# and the junk vetoes are the right place to remove them, but it is a real cost and
# worth re-checking if Iceland's typing improves.
_MIN_MESH_ELONGATION_FOR_END_ON = 2.0



def mesh_instance_scale(
    mesh_extents: "np.ndarray",
    width: float,
    height: float,
    min_height_fraction: float = _MIN_MESH_HEIGHT_FRACTION,
    by_length: bool = False,
    max_size_m: "float | None" = None,
) -> tuple[float, str | None, str | None]:
    """Uniform scale that renders `mesh_extents` at the instance's detected size.

    by_length: a long, low body (a hull, a vehicle) is scaled so its horizontal
    length matches the detection's larger side, which is its length whichever way
    it was seen (from a bridge above, Paris's boats are taller than wide in the
    photo); scaled by height they came out with hulls as tall as they are long.
    max_size_m: the rendered-size backstop for this instance (a named landmark is
    meant to be 150 m tall); None = _MAX_OBJECT_SIZE_M.

    Returns (scale, rejection_reason, gate). A non-None reason means this mesh does
    not describe this detection and the caller should billboard the instance instead
    -- the scale is still returned for the log line, not for use. `gate` names which
    of the four tests fired, as a stable short slug ("height", "sheet", "aspect",
    "rendered_size", "degenerate"), so a run's rejections can be attributed without
    re-parsing the prose reason. It is None exactly when the reason is.

    Scale is set by HEIGHT, for the reason object_scale.py's prior table documents:
    an equirectangular box's horizontal extent depends on the object's yaw relative
    to the camera (a tree seen through a gap vs. broadside differ by a lot) while its
    vertical extent does not. Width is the unreliable axis, so it must not be what
    sets scale.

    The gates below exist because that divisor is unbounded. Dividing by a small
    extent_y is how a mesh of one object becomes a scene-spanning sheet over another,
    and neither the detected size cull (_MAX_OBJECT_SIZE_M, which reads the box, not
    the render) nor the classifier that assigned the class can see it happen. Note
    that the height gate is the WEAKEST of the four and deliberately so -- see
    _MIN_MESH_HEIGHT_FRACTION for the sweep showing the other three do the work.
    """
    extent_y = float(mesh_extents[1])
    extent_max = float(max(mesh_extents))
    extent_x, extent_z = float(mesh_extents[0]), float(mesh_extents[2])
    if extent_max <= 0.0 or extent_y <= 0.0:
        return 0.0, "mesh has no extent", "degenerate"

    if extent_y < min_height_fraction * extent_max:
        return (
            float(height) / extent_y,
            f"flat in Y (extent_y {extent_y:.4f} is {extent_y / extent_max:.3f} of "
            f"its largest {extent_max:.4f}, under {min_height_fraction})",
            "height",
        )

    # Flat in ANY axis -- an upright card clears the vertical test above with a perfect
    # h_frac and is still a sheet. See _MIN_MESH_THICKNESS_FRACTION.
    extent_sorted = sorted(float(v) for v in mesh_extents)
    extent_min, extent_mid = extent_sorted[0], extent_sorted[1]
    if extent_mid > 0.0 and extent_min < _MIN_MESH_THICKNESS_FRACTION * extent_mid:
        return (
            float(height) / extent_y,
            f"a flat sheet (thinnest axis {extent_min:.4f} is "
            f"{extent_min / extent_mid:.3f} of its second largest {extent_mid:.4f}, "
            f"under {_MIN_MESH_THICKNESS_FRACTION})",
            "sheet",
        )

    # Aspect agreement: does the detection's width:height match a silhouette this
    # mesh could actually cast? Compared as a ratio-of-ratios so it stays symmetric.
    #
    # The original test used max(extent_x, extent_z) / extent_y -- the mesh seen
    # BROADSIDE -- and so assumed the detection caught the mesh along its longest
    # horizontal axis. Anything photographed end-on fails that on its merits.
    # Measured on the 2026-08-24 Paris run it rejected 5 of the 7 boat instances that
    # reached it, the hero riverboat among them: idx 66 is a bow-on detection whose
    # box is 334x355 px -- nearly square, correctly, because you are looking at the
    # stern -- against a correct 1.00 x 0.58 x 2.41 reconstruction. The gate took the
    # 2.41 LENGTH, called the mesh 4.13:1, compared it to the box's 0.72:1 and
    # rejected at 5.8x. category_mesh_building_0 failed the same way at 20.3x.
    #
    # So a box NARROWER than broadside is measured against the end-on extent instead.
    # But only for a mesh that is actually elongated horizontally, which is the whole
    # of the fix and the reason for _MIN_MESH_ELONGATION_FOR_END_ON: for a compact or
    # upright mesh the two extents are nearly equal, "end-on" is not a meaningfully
    # different view, and applying the relaxation there just weakens the gate for
    # everything. Rainier is what forces that restraint -- ungated, the same
    # relaxation admits category_mesh_tree_0, normalised extents
    # [0.567, 0.285, 1.000] (a tree reconstructed lying down) and 15 more instances
    # of it, which is exactly the flat-slab artefact this gate family exists to stop.
    #
    # A box WIDER than broadside is left exactly as it was: no yaw can explain it, so
    # it is real evidence, and touching that branch costs well-formed upright meshes
    # the old test passed.
    if height > 1e-6 and width > 1e-6:
        aspect_broadside = max(extent_x, extent_z) / extent_y
        aspect_end_on = min(extent_x, extent_z) / extent_y
        elongation = max(extent_x, extent_z) / max(min(extent_x, extent_z), 1e-6)
        box_aspect = float(width) / float(height)

        # For an elongated mesh, every silhouette between end-on and broadside is
        # reachable by some yaw, so a box anywhere in that band is no evidence at
        # all. For anything else the band collapses to a point and this reduces
        # exactly to the original symmetric test.
        if elongation >= _MIN_MESH_ELONGATION_FOR_END_ON:
            reachable_lo, reachable_hi = aspect_end_on, aspect_broadside
        else:
            reachable_lo = reachable_hi = aspect_broadside

        if box_aspect < reachable_lo:
            disagreement, reference, view = reachable_lo / box_aspect, reachable_lo, "end-on"
        elif box_aspect > reachable_hi:
            disagreement, reference, view = box_aspect / reachable_hi, reachable_hi, "broadside"
        else:
            disagreement, reference, view = 1.0, box_aspect, "within range"
        if disagreement > _MAX_MESH_ASPECT_RATIO:
            return (
                float(height) / extent_y,
                f"aspect {reference:.2f}:1 ({view}) disagrees with the detection's "
                f"{box_aspect:.2f}:1 by {disagreement:.1f}x "
                f"(over {_MAX_MESH_ASPECT_RATIO:.1f}x)",
                "aspect",
            )

    scale = float(height) / extent_y
    if by_length and max(extent_x, extent_z) > extent_y:
        scale = float(max(width, height)) / max(extent_x, extent_z)
    # The backstop is relative to the detection as well: a mesh scaled to its
    # instance's own height cannot legitimately render much larger than the box
    # it was scaled to, but it may well render larger than 25 m when the box is
    # (Shark Fin's sea stack is a 21 m detection whose SAM3D mesh is wider than
    # tall: scaled to height it renders 25.2 m across on one run and just under
    # 25 on the next, and the flat limit turned the stack into a billboard on the
    # unlucky runs). 1.5 x the box allows a squat rock; the Rainier sheet -- a 3 m
    # detection rendering 47 m -- is still caught by the 25 m floor.
    # Measured against the box's DIAGONAL, not its longer side: a mesh scaled to the
    # box's height may legitimately be wider than the box is (Shark Fin's 17 x 16 m
    # stack rendered 27.2 m across from a 1.68:1 mesh and the 1.5 x 17 m = 26 m limit
    # turned it into a billboard), and the diagonal is the box's size whichever way
    # the mesh's long axis lands. The Rainier sheet, a 3 m detection, is still caught
    # by the 25 m floor.
    size_limit = float(max_size_m) if max_size_m else max(_MAX_OBJECT_SIZE_M, 1.5 * float(np.hypot(width, height)))

    # Backstop on the RENDERED size. _MAX_OBJECT_SIZE_M above culls on the detected
    # box, which is the wrong quantity for this failure and always passes it: the
    # 47.2 m Rainier sheet was a 3.0 m detection, well inside a 25 m cull. What
    # reaches the scene is scale * extents, so that is what has to be bounded.
    #
    # This is also what bounds the height gate's relaxation: a low-profile mesh scaled
    # by a small extent_y arrives here at a large scale, and this is where it stops.
    rendered_max = scale * extent_max
    if rendered_max > size_limit:
        return scale, (
            f"would render {rendered_max:.1f} m across at {scale:.1f}x, "
            f"over the {size_limit:.0f} m limit"
        ), "rendered_size"

    return scale, None, None


def _mesh_geometry_record(
    mesh_geometry: dict, mesh_key: str, cls: str, extents, idx: int, scale: float
) -> dict:
    """Create-or-update this mesh's entry in the per-run geometry report.

    Shared by the reconstruction path and the card path so a scene where every
    instance ended up on a card still reports what was placed and at what size --
    reading "no record" as "nothing rendered" is exactly the confusion
    _log_mesh_geometry exists to prevent.
    """
    record = mesh_geometry.get(mesh_key)
    if record is None:
        ex = [float(v) for v in extents]
        largest = max(ex) or 1.0
        ordered = sorted(ex)
        record = mesh_geometry[mesh_key] = {
            "class": cls,
            "extents": [round(v, 4) for v in ex],
            "height_fraction": round(ex[1] / largest, 4),
            # Over the SECOND largest, matching what _MIN_MESH_THICKNESS_FRACTION
            # actually tests.
            "thickness_fraction": round(ordered[0] / (ordered[1] or 1.0), 4),
            "aspect": round(max(ex[0], ex[2]) / ex[1], 3) if ex[1] > 0 else None,
            "instances": 0,
            "rejected": 0,
            # Running extremes, not per-instance lists. Ground cover puts tens of
            # thousands of instances through one card mesh (16,031 grass tufts
            # across 3 on the Rainier capture), and keeping every value would
            # write a debug file of raw numbers that buries the handful that
            # matter. The extremes plus a few named examples are what a blow-up
            # actually shows up in.
            "scale_min": None, "scale_max": None,
            "rendered_min_m": None, "rendered_max_m": None,
            "examples": [],
        }
    record["instances"] += 1
    scale_v = round(float(scale), 3)
    rendered_v = round(float(scale) * max(record["extents"]), 3)
    for lo, hi, value in (
        ("scale_min", "scale_max", scale_v),
        ("rendered_min_m", "rendered_max_m", rendered_v),
    ):
        if record[lo] is None or value < record[lo]:
            record[lo] = value
        if record[hi] is None or value > record[hi]:
            record[hi] = value
    # Keep the biggest few by rendered size -- those are the ones to look at, and a
    # reader wants an index to go and find them by.
    record["examples"].append({"idx": idx, "scale": scale_v, "rendered_m": rendered_v})
    record["examples"].sort(key=lambda e: -e["rendered_m"])
    del record["examples"][8:]
    return record


def _extend_landmark_top(rgba, box, panorama, max_fraction: float = 0.3, sky_levels: float = 36.0,
                         slack_px: int = 3):
    """Grow a landmark's cutout upward past its detection box to take in a spire
    the box stopped short of (Paris: the Eiffel Tower's antenna). Rows above the
    box in the panorama are scanned up from the matte's top: pixels that differ
    from the sky there by more than `sky_levels` and sit within `slack_px` of
    the previous row's span are kept, until a row keeps nothing. Returns
    (rgba, box, rows added), the box raised to cover the growth."""
    if panorama is None or not box or rgba is None:
        return rgba, box, 0
    try:
        pano = np.asarray(panorama.rgb(), dtype=np.float32)
    except Exception:
        return rgba, box, 0
    ph, pw = pano.shape[:2]
    x, y, w, h = (float(v) for v in box)
    if h < 8 or w < 2:
        return rgba, box, 0
    top = int(round(y)); x0 = int(round(x)); x1 = int(round(x + w))
    extra = int(round(h * max_fraction))
    if top <= 0 or extra < 2:
        return rgba, box, 0
    y0 = max(0, top - extra)
    cols = np.arange(x0, x1) % pw
    region = pano[y0:top][:, cols]                         # rows above the box
    sky = np.median(np.concatenate([region[:, :2], region[:, -2:]], axis=1).reshape(-1, 3), axis=0)
    solid = np.abs(region - sky).mean(axis=2) > sky_levels
    # The matte's span along its own top row, in panorama columns.
    a = np.asarray(rgba.getchannel("A")) > 127
    rows = np.flatnonzero(a.any(axis=1))
    if rows.size == 0:
        return rgba, box, 0
    sx = w / max(rgba.width, 1)
    span_cols = np.flatnonzero(a[rows[0]])
    lo, hi = int(span_cols[0] * sx), int(span_cols[-1] * sx)
    kept = np.zeros_like(solid)
    for r in range(solid.shape[0] - 1, -1, -1):           # upward from the box top
        lo_r, hi_r = max(0, lo - slack_px), min(solid.shape[1] - 1, hi + slack_px)
        row = np.flatnonzero(solid[r, lo_r:hi_r + 1]) + lo_r
        if row.size == 0:
            break
        kept[r, row] = True
        lo, hi = int(row[0]), int(row[-1])
    grown_rows = np.flatnonzero(kept.any(axis=1))
    if grown_rows.size == 0:
        return rgba, box, 0
    first = int(grown_rows[0])
    grown = solid.shape[0] - first
    # Compose: the panorama rows, scaled to the crop's resolution, above the crop.
    scale_y = rgba.height / h
    new_h = int(round(grown * scale_y))
    if new_h < 1:
        return rgba, box, 0
    strip_rgb = PILImage.fromarray(np.clip(region[first:], 0, 255).astype(np.uint8), "RGB").resize((rgba.width, new_h), PILImage.LANCZOS)
    strip_a = PILImage.fromarray((kept[first:] * 255).astype(np.uint8), "L").resize((rgba.width, new_h), PILImage.BILINEAR)
    strip = strip_rgb.convert("RGBA"); strip.putalpha(strip_a)
    out = PILImage.new("RGBA", (rgba.width, rgba.height + new_h), (0, 0, 0, 0))
    out.paste(strip, (0, 0)); out.paste(rgba, (0, new_h))
    new_box = [x, y - grown, w, h + grown]
    return out, new_box, grown


class SceneGenerationStage(PipelineStage):
    """
    Assembles the final 3D scene by unprojecting each detected object's bounding box
    into world space (using depth + camera parameters) and placing its mesh or billboard
    at the computed position. Also adds the terrain mesh (if present) at the origin.

    Input keys:
      SemanticKey.INPUT        → ContextKey.INPUT          (Image, used for bbox scale)
      SemanticKey.DEPTH        → ContextKey.DEPTH          (Depth, for world-space placement)
      SemanticKey.INTRINSICS   → ContextKey.INTRINSICS     (CameraIntrinsics)
      SemanticKey.EXTRINSICS   → ContextKey.EXTRINSICS     (CameraExtrinsics)
      SemanticKey.PANORAMA     → ContextKey.PANORAMA       (Image, used as scene skybox)
      SemanticKey.OBJECT_COUNT → ContextKey.OBJECT_COUNT   (int)

    Dynamic context keys per object (index i):
      crop_{i}                            → Image  (object texture)
      metadata_{i}                        → object ({"box": [...], "score": float,
                                                       "class": str, "bucket": int})
      category_mesh_{class}_{bucket}      → Mesh   (optional, from Panorama Asset
                                                       Generation; used when this
                                                       instance renders at least
                                                       min_mesh_angular_px tall,
                                                       card/billboard otherwise)
      "billboard_pools" (generic object)  → {"{class}::{bucket}": [crop idx, ...]}
                                             (curated top-K pool per bucket, from
                                             Panorama Asset Generation)

    Optional:
      ContextKey.TERRAIN_MESH        → Mesh        (placed at origin if present)
      ContextKey.WATER_MESH          → Mesh        (placed at origin if present)
      ContextKey.HEIGHT_MAP          → Depth       (dense grid the terrain mesh was
                                        built from; sampled as the ground-height
                                        fallback when the mesh raycast misses)
      ContextKey.HEIGHT_MAP_PARAMS   → dict        (that grid's extent, for the above)
      ContextKey.TERRAIN_FORMATIONS  → list[dict]  (each references a dynamic
                                        "terrain_formation_{id}" Mesh key, already
                                        in absolute world space -- placed at origin)

    Output key (SemanticKey.OUTPUT) → ContextKey.SCENE (Scene)
    """

    def __init__(self, config: SceneGenerationConfiguration) -> None:
        super().__init__(config)
        self._gen = None

    @classmethod
    def config_class(cls) -> type[SceneGenerationConfiguration]:
        return SceneGenerationConfiguration

    def _resolved_keys(self):
        return self.keys({
            SemanticKey.OBJECT_COUNT: ContextKey.OBJECT_COUNT,
            SemanticKey.EXTRINSICS: ContextKey.EXTRINSICS,
            SemanticKey.INTRINSICS: ContextKey.INTRINSICS,
            SemanticKey.INPUT: ContextKey.INPUT,
            SemanticKey.DEPTH: ContextKey.DEPTH,
            SemanticKey.PANORAMA: ContextKey.PANORAMA,
            SemanticKey.OUTPUT: ContextKey.SCENE
        })

    @staticmethod
    def _captured_half_fov_deg(context: PipelineContext) -> float:
        intr = context.input_intrinsics(ContextKey.INTRINSICS)
        fov = float(getattr(intr, "fov", 0.0) or 0.0) if intr is not None else 0.0
        if fov <= 0.0:
            return 0.0
        from pipeline.panorama.placement import placement_fov_deg
        return placement_fov_deg(fov) / 2.0

    def _plan_landmark_distance(self, context: PipelineContext, metadata: dict, cls: str, offset) -> Optional[float]:
        """The Scene Plan's distance for this landmark, matched by class word and bearing
        (within 25 deg), when the claim is visible or inferred; None otherwise."""
        plan = getattr(self, "_plan", None)
        if plan is None:
            try:
                from pipeline.scene_plan import ScenePlan
                plan = ScenePlan.from_context(context)
            except Exception:
                return None
            self._plan = plan
        if plan is None:
            return None
        bearing = float(np.degrees(np.arctan2(float(offset[0]), float(offset[2]))))
        name = str(metadata.get("name") or "").lower()
        words = {w for w in (cls or "").lower().replace("_", " ").split() if len(w) > 2}
        best = None
        for lm in plan.items("landmarks", "inferred"):
            lm_words = set((str(lm.get("class", "")) + " " + str(lm.get("name", ""))).lower().split())
            if not (words & lm_words) and not (name and name in str(lm.get("name", "")).lower()):
                continue
            b = lm.get("bearing_deg")
            d = lm.get("distance_m")
            if not isinstance(d, (int, float)) or d <= 0:
                continue
            dbearing = abs(((float(b) if isinstance(b, (int, float)) else bearing) - bearing + 180.0) % 360.0 - 180.0)
            if dbearing > 25.0:
                continue
            if best is None or dbearing < best[0]:
                best = (dbearing, float(d), lm)
        if best is None:
            return None
        _, dist, lm = best
        self.log_info(f"Scene Plan: landmark '{lm.get('name')}' ({lm.get('evidence')}) at {dist:.0f} m, "
                      f"bearing {lm.get('bearing_deg')} deg -- {lm.get('because', '')}")
        plan.overrides.append({"field": f"landmark distance (m): {lm.get('name')}", "measured": None,
                               "measured_source": "landmark_distance_fraction", "plan": dist,
                               "evidence": lm.get("evidence"), "because": lm.get("because", ""),
                               "used": dist, "source": "plan", "note": "pushed along its ray to the plan distance"})
        return dist

    def _plan_container_distance(self, offset) -> Optional[float]:
        """The plan distance of the built landmark whose outline (its plan height seen from
        the camera, as a half-width either side of its bearing, 4 deg at least) holds this
        direction; None when no visible landmark with a height does. _plan_landmark_distance
        has loaded the plan."""
        plan = getattr(self, "_plan", None)
        if plan is None:
            return None
        bearing = float(np.degrees(np.arctan2(float(offset[0]), float(offset[2]))))
        best = None
        for lm in plan.items("landmarks", "visible"):
            b, d, h = lm.get("bearing_deg"), lm.get("distance_m"), lm.get("height_m")
            if not all(isinstance(v, (int, float)) for v in (b, d, h)) or d <= 0 or h <= 0:
                continue
            if str(lm.get("category") or "").lower() in ("environment", "rock", "tree", "forest", "water", "terrain"):
                continue
            half = max(4.0, float(np.degrees(np.arctan2(0.5 * float(h), float(d)))))
            db = abs((float(b) - bearing + 180.0) % 360.0 - 180.0)
            if db <= half and (best is None or db < best[0]):
                best = (db, float(d), lm)
        if best is None:
            return None
        self.log_info(f"Scene Plan: bearing {bearing:.0f} deg lies on '{best[2].get('name')}' ({best[1]:.0f} m): a part of it stands at its distance")
        return best[1]

    def run(self, context: PipelineContext) -> PipelineContext:
        count_key, extrinsics_key, intrinsics_key, input_key, depth_key, panorama_key, output_key = self._resolved_keys()

        object_count = context.input_object(count_key)
        intrinsics = context.input_intrinsics(intrinsics_key)
        extrinsics = context.input_extrinsics(extrinsics_key)
        depth = context.input_depth(depth_key)
        input = context.input_image(input_key)
        # Objects were detected on the ORIGINAL panorama, so their bounding boxes must be
        # unprojected using depth measured on that same original panorama (PANORAMA_OBJECT_DEPTH)
        # — not PANORAMA_DEPTH, which is recomputed after foreground inpainting and no longer
        # has real depth at removed-object locations (it has the reconstructed background
        # instead), which would silently misplace exactly the near-camera objects most likely
        # to have been removed.
        panorama_depth = context.input_depth(ContextKey.PANORAMA_OBJECT_DEPTH)
        panorama = context.input_panorama(panorama_key)
        terrain_mesh = context.input_mesh(ContextKey.TERRAIN_MESH)

        # Every mesh an object can stand on. Formations are separate landmasses sitting
        # ON TOP of the base terrain, which is deliberately depressed beneath them (see
        # TerrainMeshGenerator's formation_depression_m) -- snapping to terrain_mesh
        # alone therefore buries anything standing on one, by the depression depth plus
        # the formation's own height. Highest surface at the query point wins.
        #
        # The water surface is in here for the same reason. The base terrain is NOT
        # holed at water -- TerrainMeshGenerator carves its water vertices
        # water_depression_m (0.5 m) BELOW the water surface so an animated water plane
        # can never expose the lakebed, and emits WATER_MESH over those same faces at
        # the un-depressed elevation. So the raycast does hit something at every water
        # cell; it just hits the lakebed, and everything standing on a shoreline or in
        # shallow water came out exactly that depression depth underground. Water only
        # ever wins the max() where that carve happened, since WATER_MESH has no faces
        # anywhere else.
        water_mesh = context.input_mesh(ContextKey.WATER_MESH)
        ground_meshes = [terrain_mesh, water_mesh]
        for formation in context.input_object(ContextKey.TERRAIN_FORMATIONS) or []:
            ground_meshes.append(context.input_mesh(formation["mesh_key"]))
        ground_meshes = [m for m in ground_meshes if m is not None]

        # Dense grid fallback for the raycast (see height_map_y_at). Same frame as the
        # ground meshes' own vertices, so it is queried with the same terrain-local XZ.
        height_map = context.input_depth(ContextKey.HEIGHT_MAP)
        height_map_grid_m = float(
            (context.input_object(ContextKey.HEIGHT_MAP_PARAMS) or {}).get("grid_size_meters", 0.0)
        )
        if height_map is None or height_map_grid_m <= 0.0:
            height_map = None

        # The camera's own world XZ, which terrain_local_xz has to remove before undoing
        # the yaw -- the terrain grids are all built with the camera at their origin while
        # object positions carry the full extrinsics translation.
        camera_xz = (
            (float(extrinsics.translation[0]), float(extrinsics.translation[2]))
            if extrinsics is not None else (0.0, 0.0)
        )

        # How each placed object got its ground height. A missed raycast used to fall
        # silently through to the object's raw unprojected Y, which is the one value
        # guaranteed NOT to agree with the reconstructed terrain -- so a wholesale snap
        # failure looked identical to a scene that simply had no terrain, and read in
        # the client as objects floating above or buried under the ground.
        snap_counts = {"mesh": 0, "height_map": 0, "unsnapped": 0}
        last_hit = {"water": False}
        dropped_in_water: dict[str, int] = {}
        dropped_on_slope: dict[str, int] = {}
        seated_low: list[float] = []
        dropped_off_water: dict[str, int] = {}
        unsnapped_examples: list[str] = []

        # Category meshes refused for an instance by mesh_instance_scale, per mesh key.
        # Summarised after the loop because the per-instance warning fires once per
        # instance and a bad bucket mesh is shared by all of them -- the count is the
        # signal that a whole reconstruction is wrong, not just one placement.
        mesh_rejections: dict[str, int] = {}
        # How many instances got a runtime LOD set, by level count.
        lod_counts: dict[int, int] = {}

        # Per category mesh: its own normalised shape, and what every instance that
        # used it actually renders at. A bucket mesh is shared, so one bad
        # reconstruction is a defect repeated across the scene -- and the quantity
        # that matters (scale * extents) appears nowhere else in a run's output. The
        # 47 m Rainier sheet was a 3.0 m detection scaled 47.2x by a mesh 0.064 tall;
        # every number in that sentence was invisible before this.
        mesh_geometry: dict[str, dict] = {}

        def ground_y_at(world_x: float, world_z: float, yaw_degrees: float) -> float | None:
            local_x, local_z = terrain_local_xz(
                world_x, world_z, yaw_degrees, camera_x=camera_xz[0], camera_z=camera_xz[1]
            )
            hits = [(mesh_y_at(local_x, local_z, m), m is water_mesh) for m in ground_meshes]
            hits = [(y, w) for y, w in hits if y is not None]
            if hits:
                snap_counts["mesh"] += 1
                best_y, on_water = max(hits, key=lambda h: h[0])
                # Remembered for the caller: a snap that landed ON the water surface
                # is a plant standing in the lake unless the class belongs there.
                last_hit["water"] = bool(on_water)
                return best_y
            last_hit["water"] = False
            if height_map is not None:
                sampled = height_map_y_at(local_x, local_z, height_map, height_map_grid_m)
                if sampled is not None:
                    snap_counts["height_map"] += 1
                    return sampled
            snap_counts["unsnapped"] += 1
            return None

        scene = Scene()
        scene.extrinsics = extrinsics
        # camera_height = world Y of the camera = terrain_y_at_nadir + camera_height_meters.
        # Using the extrinsics translation directly is equivalent and simpler.
        scene.camera_height = float(extrinsics.translation[1]) if extrinsics is not None else 0.0

        scene.eye_height_meters = self.config.eye_height_meters
        if terrain_mesh is not None:
            terrain_center_y = mesh_y_at(0.0, 0.0, terrain_mesh)
            scene.terrain_center_y = float(terrain_center_y) if terrain_center_y is not None else 0.0

        # Rotate the skybox to align the panorama center with the camera's forward direction.
        # The panorama center (theta=0) = +Z in camera space; the extrinsics rotation tells
        # us where +Z ended up in world space.  The skybox _Rotation (Y-axis, degrees) must
        # match that yaw so terrain and panorama line up.
        if extrinsics is not None:
            cam_forward = extrinsics.rotation @ np.array([0.0, 0.0, 1.0])
            scene.skybox_rotation = float(np.degrees(np.arctan2(cam_forward[0], cam_forward[2])))

        # Both of these are load-bearing for the terrain snap below (see
        # terrain_local_xz) and neither is otherwise visible in a run's logs, so a
        # scene whose objects don't sit on the ground can't currently be told apart
        # from one where the camera pose was never the problem. One line, once.
        self.log_info(
            f"Camera pose: yaw {scene.skybox_rotation:.2f}°, "
            f"translation ({camera_xz[0]:.3f}, {scene.camera_height:.3f}, {camera_xz[1]:.3f}) m"
            + ("" if height_map is not None else " — no height map available as a snap fallback")
        )

        # Far clip. The old rule was p99 of the HERO PHOTO's depth x 1.5, floored at
        # 10 m -- derived from the one image in the scene whose depth says nothing
        # about how far the scene extends. On a close-up (the Irises painting) that
        # shipped farClipPlane = 10.0, and the client clipped the 200 m terrain and
        # every tuft beyond ten metres. The terrain grid is the thing being viewed,
        # so its diagonal is the floor; the photo depth only ever raises it.
        far_clip = 100.0
        if depth is not None:
            valid = depth.depth[np.isfinite(depth.depth) & (depth.depth > 0)]
            if len(valid) > 0:
                far_clip = float(np.percentile(valid, 99)) * 1.5
        if height_map_grid_m > 0.0:
            # Half-diagonal from the camera at the grid centre to a corner, with
            # headroom for the mountain ring that stands above the corners.
            far_clip = max(far_clip, height_map_grid_m * math.sqrt(0.5) * 1.5)
        far_field = context.input_object("far_field_backdrop_summary") or {}
        if far_field.get("radius_max"):
            far_clip = max(far_clip, float(far_field["radius_max"]) * 1.3)
        scene.far_clip_plane = max(50.0, min(far_clip, 2000.0))
        try:
            from util.captured_cone import PANORAMA_PITCH_KEY
            scene.capture_pitch_deg = float(context.input_object(PANORAMA_PITCH_KEY) or 0.0)
        except Exception:  # noqa: BLE001
            scene.capture_pitch_deg = 0.0

        if panorama is not None:
            scene.skybox = panorama_key

        if object_count is not None:
            # Curated per-(class, bucket) billboard pools from Panorama Asset
            # Generation -- top-K crops by quality score, usable at any
            # distance, not just "every crop in the class" (which included
            # poorly-scored/occluded crops with no ranking).
            billboard_pools: dict[str, list[int]] = context.input_object("billboard_pools") or {}
            # Indices Panorama Asset Generation rejected as background rather than
            # objects. Absent on a context written before that key existed, in which
            # case nothing is skipped and this behaves exactly as it used to.
            background_rejected: set[int] = set(context.input_object("background_rejected") or [])
            background_skipped = 0
            # Occluders Panorama Foreground Inpainting left in the terrain plate
            # because they stand at the depth model's far clamp: the treeline and
            # far-field backdrop already show them as photographed.
            backdrop_kept: set[int] = set(context.input_object("backdrop_kept") or [])
            backdrop_skipped = 0
            # Real length of each category mesh whose source crop Object Completion
            # typed (a 35 m tour boat, a 4 m rowing boat). A boat's detection is
            # often a piece of it -- Paris's tour boat was cut into a bow-on strip
            # and its stern, placed 12 m long -- and painted boats inherit those
            # sizes.
            object_kinds = context.input_object("object_kinds") or {}
            kind_length_m: dict[str, float] = {}
            kind_height_m: dict[str, float] = {}
            for key, src in (context.input_object("mesh_sources") or {}).items():
                kind = object_kinds.get(str(src.get("idx")))
                if kind and kind.get("length_m"):
                    kind_length_m[key] = float(kind["length_m"])
                if kind and kind.get("height_m"):
                    kind_height_m[key] = float(kind["height_m"])
            # The longest typed member of each class: the detected-size cull below
            # is a backstop against misdetections the size of a house, and a class
            # whose typed exemplar is a 35 m tour boat has 35 m members (Paris's
            # right-bank barge was culled at 25.8 m).
            class_kind_length_m: dict[str, float] = {}
            for kind in object_kinds.values():
                if kind and kind.get("class") and kind.get("length_m"):
                    cls_name = str(kind["class"])
                    class_kind_length_m[cls_name] = max(class_kind_length_m.get(cls_name, 0.0), float(kind["length_m"]))
            # Detections a model was built from. The stages before this one took such
            # an object off the ground's picture and reconstructed it; culled here it
            # is in neither (Shark Fin's sea stack, measured 25.3 m against the 25 m
            # backstop once a recovered rock was merged into its box, left open sea
            # where the photograph's subject stands).
            modelled: set[int] = set()
            for src in (context.input_object("mesh_sources") or {}).values():
                try:
                    modelled.add(int(src.get("idx")))
                except (TypeError, ValueError):
                    pass
            # Cone policy from the detection stages (see hires_crops.is_photographed).
            fov_restricted = bool(context.input_object(CAPTURED_FOV_RESTRICTED_KEY) or False)
            unphotographed_skipped = 0
            far_skipped = 0
            far_start_m = float(context.input_object(ContextKey.FAR_FIELD_START_M) or 0.0)
            # Scene plan sizes (docs/hybrid-scene-plan.md): the plan is the first input
            # to the height gate, CLASS_HEIGHT_RANGE_M the fallback. Rainier's treeline
            # landed at 7-27 m as 2 m saplings and the painter copied it over the
            # meadow; with the fir's 18 m the same boxes stand at the back of the world.
            plan = None
            size_bands: dict[str, tuple[float, float, float, str]] = {}
            if self.config.plan_size_anchor or self.config.plan_bands:
                try:
                    from pipeline.scene_plan import ScenePlan
                    plan = ScenePlan.from_context(context)
                except Exception:
                    plan = None
            self._plan = plan
            if plan is not None and self.config.plan_size_anchor:
                tol = max(1.0, self.config.plan_size_tolerance)
                for pcls in self.config.plan_size_classes:
                    sp = plan.size_prior(pcls)
                    if sp is None:
                        continue
                    size_m, ev, pname = sp
                    size_bands[pcls] = (size_m / tol, size_m * tol, size_m, ev)
                    self.log_info(f"Scene Plan: {pcls} stands {size_m:g} m ({ev}, {pname}); height band "
                                  f"{size_m / tol:.1f}-{size_m * tol:.1f} m replaces the class range {class_height_range(pcls)}")
            # The furthest an object can stand on reconstructed ground: the far-field
            # start when a backdrop shell stands there, else the terrain grid's reach.
            terrain_reach = 0.0
            if terrain_mesh is not None and len(terrain_mesh.mesh.vertices):
                tv = np.asarray(terrain_mesh.mesh.vertices, dtype=float)
                terrain_reach = float(np.abs(tv[:, [0, 2]]).max())
            usable_far_m = 0.95 * float(scene.far_clip_plane)
            if terrain_reach > 0.0:
                usable_far_m = min(usable_far_m, 0.95 * terrain_reach)
            if far_start_m > 0.0:
                usable_far_m = min(usable_far_m, far_start_m)
            # Where the ground stops being ground: the reconstructed terrain climbs
            # into the compressed far field (Rainier: the mountain's flank rises from
            # 25 m, so a tree pushed out to 73 m along its ray stood 20 m up it).
            # Horizontal rays from the camera across the photographed bearings; the
            # median distance at which they meet the terrain is the slope's foot.
            ground_reach_m = None
            if terrain_mesh is not None:
                try:
                    half = self._captured_half_fov_deg(context)
                    bearings = np.radians(np.linspace(-half, half, 25)) if half > 0 else np.radians(np.linspace(-180, 180, 36, endpoint=False))
                    yaw0 = math.radians(float(scene.skybox_rotation or 0.0))
                    dirs = np.stack([np.sin(bearings - yaw0), np.zeros_like(bearings), np.cos(bearings - yaw0)], axis=1)
                    locs, ray_idx, _ = terrain_mesh.mesh.ray.intersects_location(np.zeros_like(dirs), dirs, multiple_hits=False)
                    hits = [float(np.hypot(l[0], l[2])) for l in locs] if locs is not None and len(locs) else []
                    if len(hits) >= max(3, len(bearings) // 3):
                        ground_reach_m = float(np.median(hits))
                        self.log_info(f"Ground reach: the terrain rises to the camera's height {ground_reach_m:.0f} m out "
                                      f"(median of {len(hits)}/{len(bearings)} horizontal rays); objects stand no further")
                        usable_far_m = min(usable_far_m, ground_reach_m)
                except Exception as exc:
                    self.log_info(f"Ground reach not measured: {exc}")
            painted_outside_band: dict[str, int] = {}
            anchored_classes: dict[str, list[tuple[float, float]]] = {}

            # Which visual variants each class actually has, taken from the pool
            # keys Panorama Asset Generation just wrote ("{class}::{bucket}").
            # Used only to give an unbucketed instance a plausible variant to
            # render -- see the `bucket is None` branch below.
            class_variants: dict[str, list[int]] = {}
            # Bucket meshes the species layer replaced (see SpeciesAssetsStage).
            species_info = context.input_object(ContextKey.SPECIES_MESHES) or {}
            species_keys = set(species_info.keys())

            def is_species_key(key: str) -> bool:
                """A species bucket mesh or one of its variants (a `_v{k}` key the
                context may hold from an earlier build of the bucket)."""
                return key in species_keys or re.sub(r"_v\d+$", "", key) in species_keys
            if species_keys:
                self.log_info(f"Species meshes: {len(species_keys)} bucket(s) kept as meshes to "
                              f"{self.config.species_mesh_near_distance_m:.0f} m")
            for pool_key in billboard_pools:
                pool_class, _, pool_bucket = pool_key.rpartition("::")
                if pool_class and pool_bucket.isdigit():
                    class_variants.setdefault(pool_class, []).append(int(pool_bucket))
            for variants in class_variants.values():
                variants.sort()

            camera_position = (
                np.array(extrinsics.translation, dtype=float) if extrinsics is not None else np.zeros(3)
            )
            # Which way each reconstructed mesh was photographed from (Panorama
            # Asset Generation's MESH_FRONTS_KEY), so a photographed instance can
            # show the viewer the side the photograph shows.
            mesh_fronts: dict[str, np.ndarray] = {}
            for key, vec in (context.input_object("mesh_fronts") or {}).items():
                vec = np.asarray(vec, dtype=float)
                if vec.shape == (3,) and np.hypot(vec[0], vec[2]) > 1e-3:
                    mesh_fronts[key] = vec
            faced_photographer = 0
            photo_cone = (
                captured_cone_from_context(context, panorama.width, panorama.height) if panorama is not None else None
            )

            rng = np.random.default_rng(self.seed)

            near_mesh_kept: dict[str, int] = {}
            shape_ratio_cache: dict[str, float] = {}

            def mesh_shape_ratio(key: str, mesh) -> float:
                """Surface area over convex-hull area: ~1 for a smooth blob, 1.5+
                for foliage. Cached per asset key."""
                if key not in shape_ratio_cache:
                    try:
                        tm = mesh.mesh
                        shape_ratio_cache[key] = float(tm.area / max(tm.convex_hull.area, 1e-6))
                    except Exception:
                        shape_ratio_cache[key] = 0.0
                    self.log_info(f"  {key}: surface/hull area {shape_ratio_cache[key]:.2f}"
                                  f" ({'stands as a mesh near the viewer' if shape_ratio_cache[key] >= self.config.mesh_shape_min_ratio else 'card at every distance'})")
                return shape_ratio_cache[key]

            def unproject_box(box, cls=None):
                """Bbox -> (world position, width, height), in whichever space this run has."""
                if panorama_depth is not None and panorama is not None:
                    band = size_bands.get(normalize_category(cls)) if cls else None
                    return unproject_bbox_equirect(
                        box, panorama.width, panorama.height,
                        pano_depth=panorama_depth, extrinsics=extrinsics,
                        height_range_m=(band[0], band[1]) if band else class_height_range(cls),
                        max_distance_m=usable_far_m if band else None,
                    )
                return unproject_bbox(
                    box, input.width, input.height,
                    depth_map=depth, intrinsics=intrinsics, extrinsics=extrinsics,
                )

            # Learn the scene's size compression before placing anything, so that
            # every object -- including the very first -- is corrected against the
            # whole scene's evidence rather than whatever happened to precede it.
            #
            # This re-unprojects the anchor-eligible subset rather than reusing the
            # placement loop's own results, because the fit has to be complete before
            # that loop starts. Only classes in OBJECT_HEIGHT_PRIORS qualify, so this
            # is a small fraction of a typical detection set.
            scale_model = None
            if self.config.object_scale_correction:
                anchors = []
                for idx in range(object_count):
                    metadata = context.input_object(f"metadata_{idx}") or {}
                    box = metadata.get("box")
                    if not box:
                        continue
                    result = unproject_box(box)
                    if result is None:
                        continue
                    anchor_position, _, anchor_height = result
                    anchor_depth = float(np.linalg.norm(
                        np.array(anchor_position, dtype=float) - camera_position
                    ))
                    anchor = collect_anchor(
                        idx, metadata.get("class"), metadata, anchor_depth, anchor_height
                    )
                    if anchor is not None:
                        anchors.append(anchor)

                scale_model = fit_object_scale(
                    anchors,
                    num_bins=self.config.object_scale_num_bins,
                    min_anchors=self.config.object_scale_min_anchors,
                    max_correction=self.config.object_scale_max_correction,
                )

                if scale_model is None:
                    self.log_info(
                        f"Object scale correction: {len(anchors)} usable anchors "
                        f"(need {self.config.object_scale_min_anchors}) — leaving object sizes uncorrected"
                    )
                else:
                    by_class: dict[str, int] = {}
                    for a in anchors:
                        by_class[a.cls] = by_class.get(a.cls, 0) + 1
                    self.log_info(
                        f"Object scale correction fitted: {scale_model.describe()}; "
                        f"anchor classes: {dict(sorted(by_class.items()))}"
                    )
                    if self.temp is not None:
                        import json
                        debug = {
                            "model": scale_model.to_dict(),
                            "anchors": [
                                {
                                    "index": a.index, "class": a.cls,
                                    "depth_m": round(a.depth, 2),
                                    "measured_height_m": round(a.measured_height, 3),
                                    "prior_height_m": a.prior_height,
                                    "ratio": round(a.ratio, 3),
                                    "weight": round(a.weight, 3),
                                }
                                for a in sorted(anchors, key=lambda a: a.depth)
                            ],
                        }
                        (self.temp / "object_scale_debug.json").write_text(json.dumps(debug, indent=2))

            # Occupancy of the ground, as (x, z, radius, y_low, y_high) per placed
            # object, and the order they get to claim it in. Whoever is placed first
            # keeps its spot, so the order decides who survives a collision:
            # real detections before painted fill (a measured object is evidence, a
            # synthesized one is decoration), and within each, higher detector score
            # first. That ordering is also what makes this robust against two
            # detections of the SAME subject -- the weaker one now loses its ground
            # instead of being placed inside the stronger one.
            # Parallel arrays rather than a list of tuples so each test is one
            # vectorised pass instead of a Python loop over everything placed so far.
            # The test is inherently O(n^2), and while ground cover is exempt (the
            # only population in the millions), a painted non-grass distribution is
            # still capped at DistributionSynthesisStage's max_instances_per_group
            # (12,000) -- enough that an interpreted inner loop would dominate the
            # whole stage.
            # Plan bands: a region the plan says is there (forest) and the region map
            # shows becomes a band of plan-sized instances at the furthest ground the
            # world has, replacing the painter's copies of mis-scaled exemplars.
            # Instances this stage authors itself (plan bands). Kept beside the
            # context because an object added here is this stage's OUTPUT and
            # input_object() does not see it until the stage completes.
            extra_metadata: dict[int, dict] = {}
            if self.config.plan_bands and plan is not None and size_bands:
                from pipeline.scene_generation.plan_bands import band_instances
                from pipeline.panorama_segmentation.panorama_region_result import RegionType
                region_map = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP)
                plan_cats = plan.categories("inferred")
                for region_name, bcls in self.config.plan_band_region.items():
                    band = size_bands.get(bcls)
                    region_value = getattr(RegionType, region_name.upper(), None)
                    if band is None or region_map is None or region_value is None:
                        continue
                    if region_name not in plan_cats:
                        self.log_info(f"Scene Plan: no {region_name} in the plan; no {bcls} band")
                        continue
                    band_bucket = None
                    for key in sorted(species_keys):
                        m = re.match(rf"category_mesh_{bcls}_(\d+)$", key)
                        if m:
                            band_bucket = int(m.group(1))
                            break
                    if band_bucket is None and class_variants.get(bcls):
                        band_bucket = int(class_variants[bcls][0])
                    # Where a panorama ray meets the reconstructed ground. The terrain
                    # mesh is in its native frame (+Z = panorama theta 0, camera at the
                    # origin), so the ray needs no rotation; the hit is turned into
                    # world XZ by undoing terrain_local_xz.
                    yaw_rad = math.radians(float(scene.skybox_rotation or 0.0))
                    ray_mesh = terrain_mesh.mesh if terrain_mesh is not None else None

                    def ground_hit(theta: float, el: float):
                        if ray_mesh is None:
                            return None
                        d = np.array([[math.cos(el) * math.sin(theta), math.sin(el), math.cos(el) * math.cos(theta)]])
                        try:
                            locs, _, _ = ray_mesh.ray.intersects_location(np.zeros((1, 3)), d, multiple_hits=False)
                        except Exception:
                            return None
                        if locs is None or len(locs) == 0:
                            return None
                        lx, lz = float(locs[0][0]), float(locs[0][2])
                        wx = lx * math.cos(yaw_rad) + lz * math.sin(yaw_rad) + camera_xz[0]
                        wz = -lx * math.sin(yaw_rad) + lz * math.cos(yaw_rad) + camera_xz[1]
                        return wx, wz, float(math.hypot(lx, lz))

                    def ground_y(wx: float, wz: float):
                        """The terrain's height under a world point, relative to the camera."""
                        if ray_mesh is None:
                            return None
                        dx, dz = wx - camera_xz[0], wz - camera_xz[1]
                        lx = dx * math.cos(yaw_rad) - dz * math.sin(yaw_rad)
                        lz = dx * math.sin(yaw_rad) + dz * math.cos(yaw_rad)
                        try:
                            locs, _, _ = ray_mesh.ray.intersects_location(
                                np.array([[lx, 1000.0, lz]]), np.array([[0.0, -1.0, 0.0]]), multiple_hits=False)
                        except Exception:
                            return None
                        if locs is None or len(locs) == 0:
                            return None
                        return float(locs[0][1])

                    def ground_at(theta: float, dist: float) -> tuple[float, float]:
                        """World XZ of a point `dist` out along panorama bearing theta."""
                        lx, lz = dist * math.sin(theta), dist * math.cos(theta)
                        wx = lx * math.cos(yaw_rad) + lz * math.sin(yaw_rad) + camera_xz[0]
                        wz = -lx * math.sin(yaw_rad) + lz * math.cos(yaw_rad) + camera_xz[1]
                        return wx, wz

                    band_depth = context.input_depth(ContextKey.PANORAMA_DEPTH_METRIC)
                    new_instances, summary = band_instances(
                        np.asarray(region_map.depth), int(region_value), ground_hit,
                        size_m=band[2], size_band=(band[0], band[1]), far_m=usable_far_m,
                        cls=bcls, bucket=band_bucket, rows=self.config.plan_band_rows, seed=self.seed,
                        camera_xz=(float(camera_xz[0]), float(camera_xz[1])), ground_y=ground_y,
                        depth=np.asarray(band_depth.depth, dtype=np.float64) if band_depth is not None else None,
                        ground_at=ground_at,
                    )
                    for meta in new_instances:
                        context.add_object(f"metadata_{object_count}", meta)
                        extra_metadata[object_count] = meta
                        object_count += 1
                    if new_instances:
                        context.add_object(count_key, int(object_count))
                    self.log_info(
                        f"Scene Plan: {region_name} band -> {len(new_instances)} {bcls}(s) from {summary['columns']} column(s)"
                        f" in {summary['spans']} span(s) (bucket {band_bucket}; {summary['thin']} thin, {summary['missed']} off"
                        f" the terrain, {summary['depth_feet']} footed by the depth map, {summary['beyond']} beyond"
                        f" {usable_far_m:.0f} m): distance {summary['distance_m']} m,"
                        f" height {summary['height_m']} m: {summary['tips']} skyline tips ({summary['lone']} lone crowns)"
                        f" and {summary['fill']} fill {summary['rows']} rows deep; the band's angle implies {summary['implied_m']} m")
                    plan.overrides.append({
                        "field": f"{region_name} band: {bcls}", "measured": None, "measured_source": "painted copies",
                        "plan": band[2], "evidence": band[3], "because": "",
                        "used": len(new_instances), "source": "plan",
                        "note": f"{len(new_instances)} {bcls}(s) from {summary['columns']} columns; distance {summary['distance_m']} m",
                    })

            if self.config.plan_population and plan is not None and species_info:
                from pipeline.scene_generation.plan_population import SpeciesDrifts, relabel_population
                drifts = SpeciesDrifts(self.seed, strength=self.config.plan_population_drift,
                                       wavelength_m=self.config.plan_population_drift_wavelength_m)
                clumps = SpeciesDrifts(self.seed + 1, strength=self.config.plan_population_clump, wavelength_m=(2.0, 6.0))
                yaw_rad = math.radians(float(scene.skybox_rotation or 0.0))
                half_fov = self._captured_half_fov_deg(context)

                def bearing_frac_of(wx: float, wz: float) -> tuple[float, float]:
                    dx, dz = wx - camera_xz[0], wz - camera_xz[1]
                    lx = dx * math.cos(yaw_rad) - dz * math.sin(yaw_rad)
                    lz = dx * math.sin(yaw_rad) + dz * math.cos(yaw_rad)
                    bearing = math.degrees(math.atan2(lx, lz))
                    return bearing / max(half_fov, 1.0), float(math.hypot(dx, dz))

                species_bucket: dict[tuple[str, str], int] = {}
                for key, info in species_info.items():
                    if not isinstance(info, dict) or info.get("variant_of") or not info.get("species"):
                        continue
                    km = re.match(r"category_mesh_(\w+?)_(\d+)$", key)
                    if km:
                        species_bucket.setdefault((km.group(1), str(info["species"])), int(km.group(2)))
                for pcls in self.config.plan_population_classes:
                    plan_species = [sp for sp in plan.items("species", "inferred")
                                    if normalize_category(sp.get("class")) == pcls]
                    buckets = {name: b for (c, name), b in species_bucket.items() if c == pcls}
                    painted = []
                    for idx in range(object_count):
                        m = extra_metadata.get(idx) or context.input_object(f"metadata_{idx}") or {}
                        if m.get("synthetic") and not m.get("source") and normalize_category(m.get("class")) == pcls:
                            painted.append((idx, m))
                    if not plan_species or not buckets or not painted:
                        self.log_info(f"Scene Plan: {pcls} population kept as painted ({len(painted)} painted,"
                                      f" {len(plan_species)} plan species, {len(buckets)} with a species mesh)")
                        continue
                    relabelled, psum = relabel_population(
                        painted, plan_species, buckets, bearing_frac_of,
                        near_m=self.config.plan_population_near_m, rng=np.random.default_rng((self.seed, 23)),
                        drifts=drifts, jitter_m=self.config.plan_population_jitter_m,
                    )
                    for idx, meta in relabelled.items():
                        extra_metadata[idx] = meta
                    if self.config.plan_population_fill:
                        from pipeline.scene_generation.plan_population import fill_population
                        from pipeline.panorama_segmentation.panorama_region_result import RegionType
                        region_map_td = context.input_depth(ContextKey.REGION_MAP)
                        grid_m = float((context.input_object(ContextKey.HEIGHT_MAP_PARAMS) or {}).get("grid_size_meters", 0.0))

                        def ok_ground(wx: float, wz: float) -> bool:
                            if region_map_td is None or grid_m <= 0.0:
                                return True
                            dx, dz = wx - camera_xz[0], wz - camera_xz[1]
                            lx = dx * math.cos(yaw_rad) - dz * math.sin(yaw_rad)
                            lz = dx * math.sin(yaw_rad) + dz * math.cos(yaw_rad)
                            rm = np.asarray(region_map_td.depth)
                            rr = int((lz + grid_m / 2.0) / grid_m * rm.shape[0])
                            cc = int((lx + grid_m / 2.0) / grid_m * rm.shape[1])
                            if not (0 <= rr < rm.shape[0] and 0 <= cc < rm.shape[1]):
                                return False
                            return int(round(float(rm[rr, cc]))) == int(RegionType.VEGETATION)

                        existing_xz = np.array([[float(m["world_position"][0]), float(m["world_position"][2])]
                                                for m in (relabelled.get(i, m0) for i, m0 in painted)
                                                if m.get("world_position")], dtype=float)
                        bf_max = 1.0 + self.config.plan_population_margin_deg / max(half_fov, 1.0)
                        cone_fraction = min(1.0, 2.0 * (half_fov + self.config.plan_population_margin_deg) / 360.0)
                        filled, fsum = fill_population(
                            existing_xz, plan_species, buckets, bearing_frac_of,
                            (float(camera_xz[0]), float(camera_xz[1])), self.config.plan_population_near_m,
                            bf_max, cone_fraction, pcls, np.random.default_rng((self.seed, 29)),
                            ok_ground=ok_ground, density_table=self.config.plan_population_density_m2,
                            drifts=drifts, clumps=clumps,
                        )
                        for meta in filled:
                            context.add_object(f"metadata_{object_count}", meta)
                            extra_metadata[object_count] = meta
                            object_count += 1
                        if filled:
                            context.add_object(count_key, int(object_count))
                        self.log_info(f"Scene Plan: {pcls} foreground filled to the plan's density: {fsum['filled']} added"
                                      f" to {fsum['existing']} painted within {self.config.plan_population_near_m:.0f} m"
                                      f" across the cone ({fsum.get('area_m2')} m2 at {fsum['target_m2']:g}/m2;"
                                      f" {fsum['tried']} samples)")
                    self.log_info(f"Scene Plan: {pcls} population re-dealt from the plan: {len(relabelled)} of"
                                  f" {len(painted)} painted copies; by bucket before {psum['before']}; by species after"
                                  f" {psum['after']}; weights {{{', '.join(f'{k}: {v['weight']:g} ({v['where']})' for k, v in psum['species'].items())}}}"
                                  + (f"; no mesh for {psum['unplaced']}" if psum['unplaced'] else ""))
                    plan.overrides.append({
                        "field": f"{pcls} population", "measured": psum["before"], "measured_source": "painted copies",
                        "plan": psum["after"], "evidence": "visible", "because": "species density and where",
                        "used": len(relabelled), "source": "plan",
                    })

            occ_x = np.zeros(object_count, dtype=np.float64)
            occ_z = np.zeros(object_count, dtype=np.float64)
            occ_r = np.zeros(object_count, dtype=np.float64)
            occ_y_low = np.zeros(object_count, dtype=np.float64)
            occ_y_high = np.zeros(object_count, dtype=np.float64)
            occ_n = 0
            # Rigid reconstructions (always-mesh classes) by their placed model's own
            # horizontal reach. The footprint test above uses the detection's width,
            # and a boat seen bow-on is a fraction of the hull its model is scaled to
            # (Paris: painted boats stacked inside the tour boat's hull).
            rigid_placed: list[tuple[float, float, float, str]] = []
            rejected_rigid = 0
            rejected_overlap = 0
            rejected_overlap_by_class: dict[str, int] = {}
            rejected_examples: list[str] = []

            def _placement_rank(i: int) -> tuple[int, float, int]:
                m = extra_metadata.get(i) or context.input_object(f"metadata_{i}") or {}
                return (1 if m.get("synthetic") else 0, -float(m.get("score") or 0.0), i)

            placement_order = sorted(range(object_count), key=_placement_rank)

            def billboard_texture_key(idx: int, cls: str, pool_key: str, metadata: dict) -> "tuple[str, int] | None":
                """(texture key, crop index) for a camera-facing billboard of this
                instance, drawn from its bucket's curated pool (any pool of the
                class for a synthetic point whose own bucket has none), preferring
                the delit crop. None when the class has no crop to show."""
                crop_pool = billboard_pools.get(pool_key) or ([] if metadata.get("synthetic") else [idx])
                if not crop_pool and metadata.get("synthetic"):
                    crop_pool = [
                        i
                        for key, pool in billboard_pools.items()
                        if key.split("::", 1)[0] == cls
                        for i in pool
                    ]
                if not crop_pool:
                    return None
                chosen_idx = int(rng.choice(crop_pool))
                texture_key = f"crop_delit_{chosen_idx}"
                if context.input_image(texture_key) is None:
                    texture_key = f"crop_{chosen_idx}"
                return texture_key, chosen_idx

            def runtime_lods(
                cls: str, idx: int, pool_key: str, metadata: dict,
                width: float, height: float, terrain_y: "float | None",
                container_y: float, container_scale: tuple,
                recon_mesh, recon_key: str, card_mesh, card_key: str,
            ) -> list[dict]:
                """Every representation this instance has, nearest first, as LOCAL
                transforms under the placed object. See Object3D.lods."""
                if not self.config.runtime_lods or cls in self.config.lod_exempt_classes:
                    return []
                if terrain_y is None:
                    return []
                levels: list[tuple[str, str, tuple, float, float]] = []  # kind, key, world scale, world origin y, screen
                if recon_mesh is not None:
                    extents = recon_mesh.mesh.bounds[1] - recon_mesh.mesh.bounds[0]
                    scale, rejection, _gate = mesh_instance_scale(
                        extents, width, height, min_height_fraction=self.config.min_mesh_height_fraction,
                    )
                    if rejection is not None and is_species_key(recon_key) and _gate in ("aspect", "sheet"):
                        rejection = None  # see the placement gate below: one plant vs a clump box
                    if rejection is None:
                        origin_y = terrain_y - float(recon_mesh.mesh.bounds[0][1]) * scale
                        levels.append(("mesh", recon_key, (scale, scale, scale), origin_y,
                                       self.config.species_lod_mesh_screen_fraction if is_species_key(recon_key)
                                       else self.config.lod_mesh_screen_fraction))
                if card_mesh is not None:
                    ext = card_mesh.mesh.bounds[1] - card_mesh.mesh.bounds[0]
                    sx = float(width) / (float(ext[0]) or 1.0)
                    sy = float(height) / (float(ext[1]) or 1.0)
                    if abs((float(ext[0]) or 1.0) / (float(ext[1]) or 1.0) - 1.0) > 0.05:
                        sx = sy  # authored at its picture's aspect (see crossed_card_mesh)
                    origin_y = terrain_y - float(card_mesh.mesh.bounds[0][1]) * sy
                    levels.append(("mesh", card_key, (sx, sy, sx), origin_y,
                                   self.config.lod_card_screen_fraction))
                # A rigid object keeps its geometry at every distance (see
                # ALWAYS_MESH_CATEGORIES); with no billboard level the mesh level
                # carries the cull threshold instead.
                # A card-preferred class keeps its card to the cull: its billboard is
                # the photo crop, whose matte around a meadow flower is the meadow
                # (Rainier: flat yellow rectangles at 20-40 m).
                chosen = (
                    None if (cls in self.config.always_mesh_classes
                             or (cls in self.config.card_preferred_classes and card_mesh is not None)) and levels
                    else billboard_texture_key(idx, cls, pool_key, metadata)
                )
                if chosen is not None:
                    levels.append(("texture", chosen[0], (float(width), float(height), 1.0),
                                   terrain_y + float(height) / 2.0,
                                   self.config.lod_billboard_screen_fraction))
                if len(levels) < 2:
                    return []
                csx, csy, csz = (float(v) or 1.0 for v in container_scale)
                lods = []
                for kind, key, (wx, wy, wz), origin_y, screen in levels:
                    lods.append({
                        "mesh": key if kind == "mesh" else "",
                        "texture": key if kind == "texture" else "",
                        "scale": {"x": wx / csx, "y": wy / csy, "z": wz / csz},
                        "position": {"x": 0.0, "y": (origin_y - container_y) / csy, "z": 0.0},
                        "screenHeight": float(screen),
                    })
                return lods

            def class_card_keys(cls: str, max_bucket: int = 32) -> list[str]:
                """Every published card of the class, for a bucket with none of its own."""
                return [k for k in (f"category_mesh_{cls}_{b}_card" for b in range(max_bucket))
                        if context.input_mesh(k) is not None]

            generation_task = self.create_progress(object_count, "Creating Objects…")
            for idx in placement_order:
                metadata = extra_metadata.get(idx) or context.input_object(f"metadata_{idx}") or {}

                # Normalized for the same reason Panorama Asset Generation normalizes
                # it (see normalize_category): post-typing detections carry free-text
                # detector labels the environment test cannot recognize. It has to
                # happen in BOTH stages or not at all -- this is also the name that
                # builds mesh_key/pool_key below, and those have to match the keys
                # asset generation published under.
                cls = normalize_category(metadata.get("class"))
                if cls in _ENV_CATEGORIES or cls == "indeterminate":
                    self.log_info(f"Skipping {cls} object {idx}")
                    self.advance_progress(generation_task)
                    continue

                if metadata.get("position_only"):
                    # ObjectCategoryClusteringStage visually corroborated this
                    # low-confidence crop against class `cls` but it's still not
                    # trustworthy enough to render from its own crop -- only its
                    # position feeds ObjectDistributionStage's spatial pattern for
                    # `cls`. Never placed, meshed, or video-tracked.
                    self.advance_progress(generation_task)
                    continue

                if not is_photographed(metadata, fov_restricted, self.config.outpainted_classes):
                    # Detected in the outpainted part of the panorama: a guess
                    # about a guess, and usually a duplicate of something real.
                    # Synthesis fills that ground from the photographed exemplars.
                    unphotographed_skipped += 1
                    self.advance_progress(generation_task)
                    continue

                # A named landmark kept in the plate stands as a card cut from the
                # photograph instead (the shell grid turned the Eiffel Tower's top
                # into stepped blocks); the far backdrop leaves its pixels out.
                landmark_card = (
                    idx in backdrop_kept and bool(metadata.get("name"))
                    and cls in self.config.far_landmark_classes
                )
                if idx in backdrop_kept and not landmark_card:
                    backdrop_skipped += 1
                    self.advance_progress(generation_task)
                    continue

                if idx in background_rejected:
                    # Panorama Asset Generation measured this box to be mostly sky
                    # and/or mostly unmeasured depth and declined to build anything
                    # for it (max_background_fraction). That is a claim the detection
                    # is not an object at all, not merely that it isn't worth an
                    # asset, so placing it anyway put a fabricated metre size at a
                    # fabricated distance -- the three worst objects in the scene on
                    # the Rainier capture were all this. Its size comes from
                    # angular_extent x depth and its depth is the far clamp, so both
                    # numbers are invented and no amount of downstream gating can
                    # recover a real one.
                    background_skipped += 1
                    self.advance_progress(generation_task)
                    continue

                if metadata.get("synthetic"):
                    # Points painted across a region by DistributionSynthesisStage carry
                    # their world XZ + footprint directly — there's no detection bbox to
                    # unproject. Y is a placeholder; it gets replaced by the terrain snap
                    # below, same as every other object.
                    syn_x, _, syn_z = metadata["world_position"]
                    position = (syn_x, 0.0, syn_z)
                    width = metadata["world_width"]
                    height = metadata["world_height"]
                    band = size_bands.get(cls)
                    if band and metadata.get("source") != "plan_band" and not (band[0] <= float(height) <= band[1]):
                        # A copy of an exemplar the depth mis-sized: the far forest
                        # the plan band stands in for.
                        painted_outside_band[cls] = painted_outside_band.get(cls, 0) + 1
                        self.advance_progress(generation_task)
                        continue
                else:
                    # A missing box here means metadata_{idx} is an incomplete/stale cache
                    # entry (e.g. a resumed run whose OBJECT_COUNT outran what actually got
                    # written) rather than a real detection or synthesized point -- skip it
                    # the same way a failed unprojection below is skipped, instead of
                    # crashing on a KeyError three stages downstream of the real gap.
                    box = metadata.get("box")
                    if not box:
                        self.log_warning(f"No box for object {idx} (incomplete metadata), skipping")
                        self.advance_progress(generation_task)
                        continue

                    bw, bh = float(box[2]), float(box[3])
                    thin = min(bw, bh) < self.config.sliver_min_box_px
                    long = max(bw, bh) > self.config.sliver_max_box_aspect * max(min(bw, bh), 1e-6)
                    if (thin or long) and cls not in self.config.sliver_exempt_classes:
                        self.log_info(
                            f"Skipping object {idx} ({cls}): detection box {bw:.0f}x{bh:.0f} px is a sliver, "
                            f"not a picture of a {cls}"
                        )
                        self.advance_progress(generation_task)
                        continue

                    result = unproject_box(box, metadata.get("class"))
                    if result is None:
                        self.log_warning(f"Could not unproject bbox for object {idx}, skipping")
                        self.advance_progress(generation_task)
                        continue
                    position, width, height = result
                    if cls in size_bands:
                        anchored_classes.setdefault(cls, []).append((
                            float(np.hypot(position[0] - camera_position[0], position[2] - camera_position[2])),
                            float(height)))

                    # A far object the depth brought near (see CLASS_TYPICAL_HEIGHT_M):
                    # at its angular height it would have to stand beyond the
                    # far-field start to be a typical one of its class. The far
                    # backdrop shows it already; a 3-D copy is a knee-high tree.
                    typical = class_typical_height(cls) if self.config.skip_far_objects else None
                    if typical and far_start_m > 0.0 and height > 1e-6:
                        r_here = float(np.hypot(position[0] - camera_position[0], position[2] - camera_position[2]))
                        r_typical = typical * r_here / float(height)
                        if r_typical > far_start_m:
                            far_skipped += 1
                            self.log_info(
                                f"Skipping object {idx} ({cls}): {height:.1f} m tall at {r_here:.0f} m would be a "
                                f"{typical:.0f} m one at {r_typical:.0f} m, beyond the far-field start {far_start_m:.0f} m"
                            )
                            self.advance_progress(generation_task)
                            continue

                max_dim = max(width, height)
                size_cull_m = max(_MAX_OBJECT_SIZE_M, 1.3 * class_kind_length_m.get(cls, 0.0))
                if idx in modelled:
                    # Its own model stands for it: the backstop is the misdetection
                    # the size of a hillside, not the sea stack a metre over the line.
                    if max_dim > size_cull_m:
                        self.log_info(f"Object {idx} ({cls}): estimated size {max_dim:.1f}m is over the {size_cull_m:.0f}m "
                                      f"backstop; kept, a model was built from it")
                    size_cull_m = max(size_cull_m, _MODELLED_OBJECT_SIZE_FACTOR * _MAX_OBJECT_SIZE_M)
                if max_dim > size_cull_m and cls not in self.config.far_landmark_classes:
                    self.log_info(f"Skipping object {idx} ({cls}): estimated size {max_dim:.1f}m exceeds limit {size_cull_m:.0f}m")
                    self.advance_progress(generation_task)
                    continue

                # Author this class's height in metres instead of measuring it -- the
                # same call GrassCoverStage._tuft_height already makes for tufts, for
                # the same reason, and applied here for the classes where the detector
                # boxes a PART of the thing that has to be placed.
                #
                # `flower` is the case this exists for. GroundingDINO boxes the bloom,
                # not the plant: on the Rainier meadow that is 0.04-0.17 m (median
                # 0.10), and the measurement is not wrong -- a paintbrush bloom really
                # is that big, and at 1.7-2.5 m it sits in the depth map's identity
                # region where there is no compression to blame. But the thing that
                # belongs in the scene is a plant standing in a meadow, and 33 of 33
                # flowers came out shorter than the SHORTEST grass tuft around them
                # (0.25 m, median 0.35 m), so every one of them was placed correctly
                # and buried completely.
                #
                # Deliberately after the size cull, like the scale correction below:
                # the cull judges whether the raw measurement describes a discrete
                # object at all, and that judgement belongs on what was measured.
                #
                # Width scales with height so the crop keeps its own aspect ratio --
                # the billboard and the category mesh are both pictures of the bloom,
                # and stretching one axis alone would shear them.
                metric_height = self.config.metric_height_m.get(cls) if cls else None
                if metadata.get("source") == "plan_population":
                    metric_height = None  # sized from the plan's species (plan_population.py)
                if metric_height and height > 1e-6:
                    jitter = 1.0 + float(rng.uniform(
                        -self.config.metric_height_jitter, self.config.metric_height_jitter
                    ))
                    target = float(metric_height) * jitter
                    width *= target / height
                    height = target
                    # Authored in metres, so it must never also be multiplied by a
                    # fitted depth->size correction. Same exemption grass already has.
                    metadata = {**(metadata or {}), "metric_size": True}

                # Undo the scene's measured size compression. Deliberately AFTER the
                # cull above, not before it: the cull's job is to reject things that
                # were never discrete objects (a mountainside, a hillside, sky), and
                # that judgement belongs on the raw measurement. Applying it to
                # corrected sizes would start culling exactly the large-but-legitimate
                # objects this correction exists to restore, and would make the set of
                # placed objects depend on the fit -- so the same capture would gain
                # and lose objects as the anchors changed.
                #
                # Size only. Position is untouched, so the object still stands where
                # the depth map put it and still snaps to the same terrain point --
                # terrain and both depth maps are left exactly as they were.
                if scale_model is not None and not is_metric_authored(cls, metadata):
                    object_depth = float(np.linalg.norm(
                        np.array(position, dtype=float) - camera_position
                    ))
                    scale_factor = scale_model.factor_at(object_depth)
                    if abs(scale_factor - 1.0) > 1e-3:
                        width *= scale_factor
                        height *= scale_factor

                # A named landmark (the Eiffel Tower) is kilometres away, but the
                # depth map's ceiling put it at the grid's edge: a 30 m tower standing
                # in the river at 100 m, which a viewer walks up to. Pushed out along
                # its own ray toward the far clip and scaled with the distance, it
                # covers the same pixels from the capture point and keeps its place
                # behind the far bank. It stands at the ground height it was snapped
                # to before the move (the grid has no ground out there).
                landmark_ground_y = None
                if (
                    self.config.landmark_distance_fraction > 0
                    and not metadata.get("synthetic") and metadata.get("name")
                    and cls in self.config.far_landmark_classes
                ):
                    offset = np.array(position, dtype=float) - camera_position
                    d_old = float(np.hypot(offset[0], offset[2]))
                    # The blind push is for a thing the depth model could not range (kept in
                    # the plate at its far clamp). One it did range and the plan does not name
                    # stays where it was measured: a statue on the Palace of Fine Arts
                    # rotunda's frieze, ranged at 130 m, went to 488 m and stood 21 m tall.
                    target = (self.config.landmark_distance_fraction * float(scene.far_clip_plane)
                              if idx in backdrop_kept else 0.0)
                    if self.config.plan_landmark_distance:
                        planned = self._plan_landmark_distance(context, metadata, cls, offset)
                        if planned is None and idx in backdrop_kept:
                            # Unranged, and inside the outline of a building the plan names:
                            # a part of it, at the building's distance, not the far clip's.
                            planned = self._plan_container_distance(offset)
                        if planned is not None:
                            target = min(planned, 0.95 * float(scene.far_clip_plane))
                    if d_old > 1e-3 and target > 1.2 * d_old:
                        k = target / d_old
                        landmark_ground_y = ground_y_at(position[0], position[2], scene.skybox_rotation)
                        position = (
                            float(camera_position[0] + offset[0] * k), float(position[1]),
                            float(camera_position[2] + offset[2] * k),
                        )
                        width *= k
                        height *= k
                        self.log_info(
                            f"Landmark {idx} ({metadata.get('name')}): moved from {d_old:.0f} m to "
                            f"{target:.0f} m along its ray, now {height:.0f} m tall"
                        )

                # Snap the object's base to the terrain surface. The Y offset that
                # lands the *bottom* of the object on the terrain depends on the
                # object's actual placed vertical extent, which differs between the
                # billboard (scaled exactly to `height`) and category-mesh (scaled
                # uniformly to `mesh_scale`) branches below — so it's resolved per
                # branch rather than once here.
                #
                # position[0]/position[2] are in WORLD space (extrinsics.rotation is
                # already baked in by unproject_bbox/unproject_bbox_equirect above),
                # but the ground meshes' own vertices are stored in their native,
                # unrotated frame (+Z = panorama theta 0) — the same yaw compensation
                # applied to the terrain Object3D's own rotation (see
                # scene.skybox_rotation above) has to be undone before raycasting, or
                # the query lands at the wrong point whenever that yaw isn't ~0: near
                # the finite terrain grid's edges this misses the mesh outright
                # (silently falling back to the object's raw unprojected Y below — the
                # floating/sinking objects this was reported as), and even where it
                # still hits the mesh, it samples the wrong patch of terrain relief.
                # ground_y_at handles that, and takes the highest of the base terrain
                # and every formation standing on it.
                if landmark_ground_y is not None:
                    terrain_y = landmark_ground_y
                    last_hit["water"] = False
                else:
                    terrain_y = ground_y_at(position[0], position[2], scene.skybox_rotation)
                if (
                    terrain_y is not None and last_hit["water"]
                    and cls not in self.config.water_allowed_classes
                ):
                    # The grass, flowers and trees the region map or the scatter put
                    # on cells the lake now covers: nothing grows on a water surface.
                    dropped_in_water[cls] = dropped_in_water.get(cls, 0) + 1
                    continue
                on_water = terrain_y is not None and last_hit["water"]
                if (terrain_y is not None and not on_water and landmark_ground_y is None
                        and cls in self.config.footprint_seat_classes and width > 0):
                    r = 0.5 * float(width)
                    ring = [ground_y_at(position[0] + r * np.cos(a), position[2] + r * np.sin(a), scene.skybox_rotation)
                            for a in np.linspace(0.0, 2 * np.pi, 8, endpoint=False)]
                    ys = [float(terrain_y)] + [float(y) for y in ring if y is not None]
                    relief = max(ys) - min(ys)
                    if (metadata or {}).get("synthetic") and relief > self.config.footprint_max_relief * max(float(height), 0.1):
                        dropped_on_slope[cls] = dropped_on_slope.get(cls, 0) + 1
                        continue
                    if min(ys) < terrain_y - 1e-3:
                        seated_low.append(float(terrain_y) - min(ys))
                        terrain_y = min(ys)
                if cls in self.config.water_only_classes and not on_water and (metadata or {}).get("synthetic"):
                    dropped_off_water[cls] = dropped_off_water.get(cls, 0) + 1
                    continue

                if terrain_y is None and len(unsnapped_examples) < 5:
                    unsnapped_examples.append(
                        f"{idx} ({cls}) at x={position[0]:.1f} z={position[2]:.1f}, "
                        f"left at its unprojected y={position[1]:.2f}"
                    )

                place_y = terrain_y + height / 2.0 if terrain_y is not None else position[1]

                # Rejection sampling against the ground already claimed. Done here,
                # after the terrain snap has resolved the object's final footprint and
                # height, and before anything is added to the scene.
                #
                # Footprints are circles of radius width/2 in world XZ, tested only
                # between objects whose vertical extents actually overlap -- two things
                # at the same (x, z) but different heights (a lamp head over a bench)
                # are not intersecting, and rejecting one of them would be wrong.
                # Exemption is by class alone, deliberately NOT via is_metric_authored:
                # that answers "was this size authored in metres" (so the scale
                # correction must skip it), which is a different question from "is this
                # ground cover that is supposed to interpenetrate".
                if self.config.overlap_rejection and cls not in self.config.overlap_exempt_classes:
                    radius = max(float(width) / 2.0, 1e-3)
                    y_low, y_high = place_y - height / 2.0, place_y + height / 2.0
                    # Asymmetric by construction: the threshold is the ARRIVING
                    # object's, tested against ground already claimed. That makes
                    # the result depend on placement_order, which is exactly the
                    # precedence wanted here -- _placement_rank puts real detections
                    # ahead of synthetic ones and orders each by descending score, so
                    # the painted surplus yields to real evidence and a weak
                    # detection yields to a strong one, rather than whichever
                    # happened to be enumerated first.
                    min_separation = self.config.overlap_min_separation_overrides.get(
                        cls, self.config.overlap_min_separation
                    )
                    # A plan band authors its own spacing: a forest's crowns overlap.
                    if metadata.get("overlap_min_separation") is not None:
                        min_separation = float(metadata["overlap_min_separation"])
                    blocker = None
                    if occ_n:
                        reach = np.maximum(occ_r[:occ_n] + radius, 1e-9)
                        separation = np.hypot(
                            occ_x[:occ_n] - position[0], occ_z[:occ_n] - position[2]
                        ) / reach
                        # Only against objects this one actually shares height with.
                        overlaps_vertically = (y_high > occ_y_low[:occ_n]) & (y_low < occ_y_high[:occ_n])
                        conflicting = overlaps_vertically & (separation < min_separation)
                        if conflicting.any():
                            blocker = float(separation[conflicting].min())
                    if blocker is not None:
                        rejected_overlap += 1
                        rejected_overlap_by_class[cls] = rejected_overlap_by_class.get(cls, 0) + 1
                        if len(rejected_examples) < 5:
                            rejected_examples.append(
                                f"{idx} ({cls}) at x={position[0]:.1f} z={position[2]:.1f}, "
                                f"separation {blocker:.2f} < {min_separation:.2f}"
                            )
                        self.advance_progress(generation_task)
                        continue
                    occ_x[occ_n], occ_z[occ_n] = position[0], position[2]
                    occ_r[occ_n] = radius
                    occ_y_low[occ_n], occ_y_high[occ_n] = y_low, y_high
                    occ_n += 1

                context.add_object(f"metadata_{idx}", {
                    **(metadata or {}),
                    "world_position": list(map(float, (position[0], place_y, position[2]))),
                    "world_width": float(width),
                    "world_height": float(height),
                })

                # An unbucketed instance is one ObjectCategoryClusteringStage never
                # reached -- it had no crop to embed, or it was created after that
                # stage ran (Object Detection / Instance Refinement splits). It is
                # NOT a member of variant 0.
                #
                # Reading it as `metadata.get("bucket") or 0` made it one anyway,
                # and that silently collapsed the whole population onto a single
                # asset: on the Rainier capture 11 of 17 placed flowers had no
                # bucket, so every one of them rendered category_mesh_flower_0
                # while the other 22 generated flower meshes went unused. Spread
                # them instead, deterministically per index, across the variants
                # this class actually has -- an arbitrary-but-stable variant is a
                # far better guess than "always the first one".
                bucket = metadata.get("bucket")
                if bucket is None:
                    variants = class_variants.get(cls)
                    bucket = (
                        variants[np.random.default_rng((self.seed, idx)).integers(len(variants))]
                        if variants else 0
                    )
                bucket = int(bucket)
                mesh_key = f"category_mesh_{cls}_{bucket}"
                pool_key = f"{cls}::{bucket}"
                category_mesh = context.input_mesh(mesh_key)
                always_mesh = cls in self.config.always_mesh_classes
                # Trees too: a bucket whose reconstruction failed its checks is
                # left with a card cut from its crop, and a tree crop is often a
                # piece of one (Rainier: rectangles of needles standing as dark
                # pillars). A sibling bucket's accepted tree, with its card, reads
                # far better.
                if category_mesh is None and (always_mesh or cls in self.config.borrow_mesh_classes):
                    # Its own bucket was never reconstructed (no usable crop, or the
                    # reconstruction failed): wear a sibling bucket's rather than
                    # fall back to a billboard. Nearest bucket number first, which is
                    # arbitrary but stable.
                    for sibling in sorted(class_variants.get(cls, []), key=lambda b: (abs(b - bucket), b)):
                        sibling_mesh = context.input_mesh(f"category_mesh_{cls}_{sibling}")
                        if sibling_mesh is not None:
                            mesh_key = f"category_mesh_{cls}_{sibling}"
                            category_mesh = sibling_mesh
                            break
                # The reconstruction as such, before the card substitutions below
                # overwrite category_mesh/mesh_key -- the runtime LOD set needs
                # every representation the instance has, not just the one chosen
                # for the start position.
                # The bucket's own key: its far card is published under it, whichever
                # variant of the mesh this instance wears.
                bucket_key = mesh_key
                if is_species_key(mesh_key):
                    # A species bucket with variants: this instance wears one of them,
                    # deterministically per index.
                    n_variants = int((species_info.get(mesh_key) or {}).get("variants", 1) or 1)
                    if n_variants > 1:
                        k = int(np.random.default_rng((self.seed, idx, 7)).integers(n_variants))
                        if k > 0:
                            variant_mesh = context.input_mesh(f"{mesh_key}_v{k}")
                            if variant_mesh is not None:
                                mesh_key, category_mesh = f"{mesh_key}_v{k}", variant_mesh
                recon_mesh, recon_key = category_mesh, mesh_key

                # Optional far-LOD mesh for classes a camera-facing billboard
                # can't represent. Ground cover is the case this exists for: a
                # billboard is a single quad that turns to face the viewer, which
                # works for an upright subject seen from eye level and collapses
                # to a line -- then swings through the ground plane -- for grass
                # underfoot. GrassCoverStage builds a fixed-orientation crossed-
                # card mesh under this key instead (see grass_cover/cards.py).
                #
                # Kept generic rather than special-cased on the class: any group
                # that publishes a _card mesh gets the same treatment, and any
                # group that doesn't falls through to the billboard pool exactly
                # as before.
                # A variant's card is its bucket's (Rainier: every `_v1`/`_v2` lupine,
                # bistort and seed head past the mesh distance looked for a card under
                # its own key, found none and borrowed bucket 0's, the magenta
                # paintbrush -- two thirds of every other species turned pink at 60 m).
                card_mesh_key = f"{bucket_key}_card"
                card_mesh = context.input_mesh(card_mesh_key)
                if card_mesh is None and cls in self.config.card_preferred_classes and not landmark_card:
                    # This bucket has no card: another bucket of the class lends
                    # its own before the instance can fall to a crop billboard,
                    # which for a flower is a rectangle of meadow (Rainier's
                    # bucket 3 stood as grey slabs at 25 m).
                    for other_key in class_card_keys(cls):
                        card_mesh_key, card_mesh = other_key, context.input_mesh(other_key)
                        self.log_info(f"Object {idx} ({cls}): {mesh_key} has no card, using {other_key}")
                        break
                    if card_mesh is None:
                        self.log_info(f"Skipping {cls} object {idx}: no card for {mesh_key} or any {cls} bucket")
                        self.advance_progress(generation_task)
                        continue
                if card_mesh is not None and cls in self.config.card_preferred_classes:
                    near = float(np.hypot(float(position[0]) - float(camera_position[0]),
                                          float(position[2]) - float(camera_position[2])))
                    is_species = is_species_key(recon_key)
                    keep_mesh = (
                        recon_mesh is not None
                        and near <= (self.config.species_mesh_near_distance_m if is_species else self.config.mesh_near_distance_m)
                        and (is_species or mesh_shape_ratio(recon_key, recon_mesh) >= self.config.mesh_shape_min_ratio)
                    )
                    if keep_mesh:
                        near_mesh_kept[cls] = near_mesh_kept.get(cls, 0) + 1
                    else:
                        category_mesh = recon_mesh = None
                landmark_rows = None
                if landmark_card:
                    built = self._landmark_card(context, idx)
                    if built is not None:
                        card_mesh_key, card_mesh, landmark_rows = built
                        category_mesh = recon_mesh = None
                    else:
                        landmark_card = False

                # Bake-time projected-size LOD: mesh if this instance renders big
                # enough to resolve AND its bucket actually has one (a bucket only
                # gets a mesh if some instance of it qualified during Panorama
                # Asset Generation -- this instance itself may still be too small
                # even when a sibling instance in the same bucket was prominent
                # enough to trigger meshing).
                #
                # `height` here is the placed, scale-corrected extent, i.e. what
                # the viewer actually sees, not the raw detected angle Panorama
                # Asset Generation gates on. That is deliberate: a mesh is worth
                # spending on what looks big, and object_scale.py's correction is
                # part of how big it looks. It also means the two stages' pixel
                # thresholds are not interchangeable -- see min_mesh_angular_px.
                camera_distance = float(np.linalg.norm(
                    np.array((position[0], place_y, position[2]), dtype=float) - camera_position
                ))
                rendered_px = angular_height_px(
                    height, camera_distance, self.config.viewer_px_per_degree,
                    viewer_move_radius_m=self.config.viewer_move_radius_m,
                )
                mesh_gate_px = (self.config.species_min_mesh_angular_px if is_species_key(recon_key)
                                else self.config.min_mesh_angular_px)
                use_mesh = (
                    category_mesh is not None
                    and (always_mesh or rendered_px >= mesh_gate_px)
                )
                using_card = False
                if not use_mesh and card_mesh is not None:
                    # Too small to resolve as geometry (or this bucket never got a
                    # reconstructed mesh at all) but a card LOD exists -- take it
                    # rather than the billboard. Everything below is shared: the
                    # card is an ordinary mesh, so it gets the same base snap,
                    # random yaw, and CategoryMeshRiggingStage will rig it for sway
                    # just like the near-LOD asset.
                    category_mesh, mesh_key, use_mesh = card_mesh, card_mesh_key, True
                    using_card = True

                # A card is authored here, not reconstructed: crossed_card_mesh builds
                # it to a known shape from a crop that is already the instance's own
                # cutout, and it is scaled to the detection's own width and height
                # below. The gates exist to catch a RECONSTRUCTION that turned out to
                # describe something other than its detection, which is a question a
                # card cannot fail -- so it is not asked.
                # A named landmark's own reconstruction is fitted to its photographed box: taller
                # and narrower (or the reverse) by up to a quarter, as a row's houses are
                # (structures/rows.fit_model). What hides its foot in the photograph (trees
                # before a rotunda) gives the generator a squat building, and scaled to its
                # height alone it came out a third too wide, past the size gate, and stood as a
                # flat billboard. Not for a long body: its width in the picture depends on its yaw.
                stretch_u = stretch_v = 1.0
                if use_mesh and not using_card and landmark_ground_y is not None and width > 1e-6 and height > 1e-6:
                    _ext = category_mesh.mesh.bounds[1] - category_mesh.mesh.bounds[0]
                    _hor, _low = float(max(_ext[0], _ext[2])), float(min(_ext[0], _ext[2]))
                    if float(_ext[1]) > 1e-6 and _low > 1e-6 and _hor / _low < _MIN_MESH_ELONGATION_FOR_END_ON:
                        squat = (_hor / float(_ext[1])) / (float(width) / float(height))
                        stretch_v = float(np.clip(np.sqrt(squat), 0.8, 1.25))
                        stretch_u = float(np.clip(1.0 / np.sqrt(squat), 0.8, 1.25))
                        if abs(stretch_v - 1.0) > 0.02:
                            self.log_info(f"  landmark {idx} ({cls}): its model is {_hor / float(_ext[1]):.2f}:1 against "
                                          f"{float(width) / float(height):.2f}:1 photographed; x{stretch_v:.2f} taller, x{stretch_u:.2f} wider")
                if use_mesh and not using_card:
                    # Does this mesh actually describe this instance's detection, and
                    # what does it render at if so? Both questions are answered before
                    # anything is placed, because a mesh that fails either one has to
                    # fall through to the billboard branch below -- a billboard is
                    # scaled directly to (width, height) and so cannot blow up the way
                    # an unbounded 1/extent_y can.
                    mesh_extents = category_mesh.mesh.bounds[1] - category_mesh.mesh.bounds[0]
                    mesh_scale, mesh_rejection, mesh_gate = mesh_instance_scale(
                        mesh_extents * np.array([stretch_u, stretch_v, stretch_u]), width, height,
                        min_height_fraction=self.config.min_mesh_height_fraction,
                        by_length=cls in ("boat", "ship", "car", "truck", "bus") or mesh_key in kind_length_m,
                        # A landmark moved out along its ray is meant to be big.
                        max_size_m=(1.2 * max(width, height)) if landmark_ground_y is not None else None,
                    )

                    if mesh_rejection is not None and is_species_key(mesh_key) and mesh_gate in ("aspect", "sheet"):
                        # A species mesh is one plant; the detection box is often a
                        # clump of them (Rainier: a 4.3:1 box of pasqueflower heads).
                        # The shape gates compare a reconstruction's silhouette to the
                        # box it was cut from and do not apply; size gates still do.
                        mesh_rejection, mesh_gate = None, None

                    record = _mesh_geometry_record(
                        mesh_geometry, mesh_key, cls, mesh_extents, idx, mesh_scale
                    )

                    if mesh_rejection is not None:
                        # A rejected reconstruction prefers the card LOD over a
                        # billboard when its group has one. Both are pictures of the
                        # subject, but a card is fixed-orientation crossed planes with
                        # parallax between them, while a billboard is one quad that
                        # turns to face the viewer -- and for the subjects that fail
                        # these gates (trees above all) that swing is the artefact
                        # being traded for. This ordering only exists because the card
                        # substitution above happens BEFORE the gates: without it,
                        # publishing a tree card would change nothing, since the
                        # reconstruction is found first and its rejection went straight
                        # to the billboard branch.
                        fallback = "carding" if card_mesh is not None else "billboarding"
                        self.log_warning(
                            f"Category mesh {mesh_key} rejected for object {idx} ({cls}): "
                            f"{mesh_rejection}; {fallback} instead"
                        )
                        mesh_rejections[mesh_key] = mesh_rejections.get(mesh_key, 0) + 1
                        record["rejected"] += 1
                        record.setdefault("reason", mesh_rejection)
                        # Which gate fired, tallied per mesh. The prose reason above
                        # only survives for the FIRST rejected instance of a bucket
                        # (setdefault), but every instance is judged separately and a
                        # bucket can fail different gates for different detections --
                        # aspect is per-instance, height and sheet are not. Counting
                        # them is what makes the threshold sweep reproducible from a
                        # debug bundle instead of re-derived from GLB extents.
                        if mesh_gate is not None:
                            gates = record.setdefault("gates", {})
                            gates[mesh_gate] = gates.get(mesh_gate, 0) + 1
                        if card_mesh is not None:
                            category_mesh, mesh_key = card_mesh, card_mesh_key
                            using_card = True
                        else:
                            use_mesh = False

                if use_mesh:
                    # Use the shared bucket mesh with a random Y rotation.
                    # Mesh.fit_to_box recenters on the mesh's centroid, not its bounding-box
                    # center, so the mesh's lowest vertex is not reliably at -extent/2 --
                    # for a bottom-heavy shape (e.g. a tree trunk) the centroid sits below
                    # the bbox center, and assuming symmetry would still leave a gap above
                    # the terrain. Sample the mesh's actual lowest vertex (bounds[0][1])
                    # and offset by exactly that, so the true bottom -- not an assumed one
                    # -- lands on terrain_y.
                    #
                    # mesh_scale was resolved above by mesh_instance_scale, which also
                    # decides whether this mesh may be used for this instance at all;
                    # reaching here means it passed. See that function for why height,
                    # and not max(width, height), sets the scale.
                    #
                    # A card is the exception, and is scaled per axis to the detection's
                    # own width and height. Uniform scaling exists because a
                    # reconstruction's proportions are its own evidence and must not be
                    # distorted; a card has no proportions of its own to preserve -- it
                    # is a picture on planes, and a conifer boxed at 1:8 rendered
                    # uniformly would stand as wide as it is tall. Horizontal scale is
                    # shared between X and Z so the yaw fan stays isotropic, and the
                    # card's base sits at y=0 by construction (see cards.py), so the
                    # snap below resolves to 0 either way. Grass is unaffected: its
                    # synthetic instances carry world_width == world_height.
                    if using_card:
                        card_extents = category_mesh.mesh.bounds[1] - category_mesh.mesh.bounds[0]
                        horizontal = float(card_extents[0]) or 1.0
                        vertical = float(card_extents[1]) or 1.0
                        scale_x = scale_z = float(width) / horizontal
                        scale_y = float(height) / vertical
                        if abs(horizontal / vertical - 1.0) > 0.05:
                            # A card authored at its picture's own aspect (a
                            # reference view, see crossed_card_mesh) keeps it.
                            scale_x = scale_z = scale_y
                        _mesh_geometry_record(
                            mesh_geometry, mesh_key, cls, card_extents, idx, scale_y
                        )
                    else:
                        if mesh_key in kind_length_m:
                            # Within 0.7-1.4x of its kind's length: the detection
                            # still sets one tour boat apart from another, but not
                            # a fragment's size. After the gates, which bound a
                            # reconstruction by its detection (25 m) and would
                            # refuse a real-size tour boat.
                            length = mesh_scale * float(max(mesh_extents[0], mesh_extents[2]))
                            prior = kind_length_m[mesh_key]
                            if length > 1e-6:
                                mesh_scale *= float(np.clip(length, 0.7 * prior, 1.4 * prior)) / length
                            # And no taller than its kind (1.4x length / aspect, or a
                            # fifth of its length for kinds published without a
                            # height): a river boat is long and low, but its reference
                            # view can come back a three-deck ferry (Paris), 15 m tall
                            # at 35 m long.
                            cap = 1.4 * kind_height_m[mesh_key] if mesh_key in kind_height_m else 0.2 * prior
                            tall = mesh_scale * float(mesh_extents[1])
                            if tall > cap:
                                mesh_scale *= cap / tall
                        scale_x = scale_z = mesh_scale * stretch_u
                        scale_y = mesh_scale * stretch_v
                    mesh_min_y = float(category_mesh.mesh.bounds[0][1]) * scale_y
                    mesh_place_y = terrain_y - mesh_min_y if terrain_y is not None else position[1]
                    if landmark_rows is not None:
                        # Spans exactly the rows the photograph shows it over, at its
                        # distance: its base is behind the far bank's trees, and
                        # snapped to the ground the visible part came out low and short.
                        pano_h = float(context.input_panorama(ContextKey.PANORAMA).height)
                        dist = float(np.hypot(position[0] - camera_position[0], position[2] - camera_position[2]))
                        lat_top, lat_bottom = ((0.5 - r / pano_h) * np.pi for r in landmark_rows)
                        y_top = float(camera_position[1]) + dist * float(np.tan(lat_top))
                        y_bottom = float(camera_position[1]) + dist * float(np.tan(lat_bottom))
                        vertical = float(category_mesh.mesh.bounds[1][1] - category_mesh.mesh.bounds[0][1]) or 1.0
                        scale_x = scale_y = scale_z = (y_top - y_bottom) / vertical
                        mesh_place_y = y_bottom - float(category_mesh.mesh.bounds[0][1]) * scale_y
                    if on_water and cls in self.config.water_only_classes:
                        mesh_place_y -= self.config.water_draft_fraction * float(
                            category_mesh.mesh.bounds[1][1] - category_mesh.mesh.bounds[0][1]) * scale_y
                    self.log_info(
                        f"Creating {'card' if using_card else 'mesh'} for {idx} "
                        f"({cls}, bucket {bucket}, {camera_distance:.1f}m, "
                        f"{rendered_px:.0f}px)"
                    )
                    mesh_obj = Object3D.mesh(mesh_key, x=position[0], y=mesh_place_y, z=position[2])
                    if landmark_card:
                        # Square to the capture camera: the card's picture is the
                        # photograph's view of it. Local +Z points away from the
                        # camera, so the picture reads unmirrored (see cards.py).
                        away = np.array(position, dtype=float) - camera_position
                        mesh_obj.set_rotation(0.0, float(np.degrees(np.arctan2(away[0], away[2]))) % 360.0, 0.0)
                        # The photograph's own pixels, lit already.
                        mesh_obj.unlit = True
                    elif metadata.get("yaw_deg") is not None:
                        # Painted along a feature (a boat along the bank, see
                        # distribution_synthesis.features): the yaw puts local +X on
                        # the edge's tangent, so turn a mesh whose long horizontal
                        # axis is Z by a further 90 degrees, and either way round.
                        ext = category_mesh.mesh.bounds[1] - category_mesh.mesh.bounds[0]
                        yaw = float(metadata["yaw_deg"]) + (90.0 if ext[2] > ext[0] else 0.0)
                        yaw += 180.0 * int(rng.integers(2)) + float(rng.uniform(-8.0, 8.0))
                        mesh_obj.set_rotation(0.0, yaw % 360.0, 0.0)
                    elif (
                        mesh_key in mesh_fronts
                        and metadata.get("in_captured_fov")
                        and not metadata.get("synthetic")
                    ):
                        # A photographed object wearing a reconstruction: turn the
                        # side the photograph shows toward the capture point.
                        # Shark Fin's sea stack and Paris's tour boat got a random
                        # yaw before this -- the fin's hooked back, the boat's
                        # hallucinated side, from exactly where the photo was taken.
                        # The same mesh on a sibling detection (both stacks share
                        # rock_0) faces the photographer too: it is still the
                        # photographed side that reads as that object.
                        front = mesh_fronts[mesh_key]
                        toward = camera_position - np.asarray(position, dtype=float)
                        yaw = float(np.degrees(np.arctan2(toward[0], toward[2]) - np.arctan2(front[0], front[2])))
                        # The pose is SAM3D's opinion; the detection box is the
                        # photograph's. Paris's tour boat (box 39x131 px, seen
                        # stern-on from the bridge) came back with its long axis
                        # across the pose's view, so faced "correctly" it lay
                        # broadside, 24 m wide, where the photo shows a 4 m stern.
                        # When the silhouette the pose would present disagrees
                        # with the box by over 2.5x and a quarter turn agrees at
                        # least twice as well, the quarter turn wins.
                        ext = category_mesh.mesh.bounds[1] - category_mesh.mesh.bounds[0]
                        if width > 1e-6 and height > 1e-6 and float(ext[1]) > 1e-6:
                            box_aspect = float(width) / float(height)
                            across = np.array([toward[2], -toward[0]], dtype=float)
                            across /= max(float(np.hypot(*across)), 1e-9)

                            def presented(theta_deg: float) -> float:
                                t = np.radians(theta_deg)
                                local_x = np.array([np.cos(t), -np.sin(t)])
                                local_z = np.array([np.sin(t), np.cos(t)])
                                w = abs(float(ext[0]) * float(local_x @ across)) + abs(float(ext[2]) * float(local_z @ across))
                                return w / float(ext[1])

                            def disagreement(theta_deg: float) -> float:
                                a = max(presented(theta_deg), 1e-6)
                                return max(a / box_aspect, box_aspect / a)

                            d0, d90 = disagreement(yaw), disagreement(yaw + 90.0)
                            if d0 > 2.5 and d0 >= 2.0 * d90:
                                self.log_info(
                                    f"  object {idx} ({cls}): the pose's side would show {presented(yaw):.2f}:1 against the "
                                    f"detection's {box_aspect:.2f}:1 ({d0:.1f}x off); a quarter turn shows "
                                    f"{presented(yaw + 90.0):.2f}:1 ({d90:.1f}x) -- turned"
                                )
                                yaw += 90.0
                        mesh_obj.set_rotation(0.0, float(yaw) % 360.0, 0.0)
                        faced_photographer += 1
                        if (
                            idx in modelled and mesh_key in kind_length_m and not using_card
                            and on_water and cls in self.config.water_only_classes
                            and panorama is not None and metadata.get("box")
                        ):
                            # The detection this model was built from, afloat: the four
                            # edges of its box in the photograph settle where it stands,
                            # how big it is and how wide for its length (see
                            # photo_box_fit). One depth and "the longer side is the
                            # length" say little about a boat seen stern-on from above:
                            # Paris's tour boat stood 28 x 5.5 x 5.7 m, 52 m out, half
                            # the photographed width on screen; fitted, 20.5 x 7.3 x
                            # 4.2 m at 48 m. Its kind's length still bounds it, wider
                            # below than for a sibling detection: the box is this
                            # boat's own.
                            prior = kind_length_m[mesh_key]
                            # As it stands, unfitted. A fit outside the kind's bounds is
                            # still taken when it brings the boat nearer its kind's length
                            # than leaving it does: the kind's length is a guess of the
                            # real boat, the distance is the depth model's, and the box is
                            # this boat's own (Paris from scratch: a tour boat directed as
                            # 45 m fitted its box exactly at 17 m, was refused under the
                            # 18 m bound and stayed a 12 m boat off its place).
                            _b = category_mesh.mesh.bounds
                            stood_m = float(max(scale_z * (_b[1][2] - _b[0][2]), scale_x * (_b[1][0] - _b[0][0])))

                            def length_ok(length_m: float) -> bool:
                                if 0.4 * prior <= length_m <= 1.4 * prior:
                                    return True
                                return length_m > 0 and stood_m > 0 and prior > 0 and \
                                    abs(math.log(length_m / prior)) < abs(math.log(stood_m / prior))

                            def fitted_at(yaw_deg: float, max_error: float = 0.1):
                                f = fit_to_box(
                                    category_mesh.mesh.bounds, float(yaw_deg), (position[0], position[2]),
                                    float(terrain_y), self.config.water_draft_fraction, camera_position,
                                    box_angles(metadata["box"], panorama.width, panorama.height), float(scale_y),
                                )
                                f_y = ground_y_at(f.x, f.z, scene.skybox_rotation) if f is not None else None
                                good = (
                                    f is not None and f.error < max_error and length_ok(f.length_m)
                                    and f_y is not None and last_hit["water"] and abs(f_y - terrain_y) < 0.05
                                )
                                return f, good

                            fit, fits = fitted_at(yaw)
                            if not fits:
                                # The box has no boat of this kind in it on the side the
                                # pose faces the camera with: Paris's tour boat, its box
                                # grown over the whole boat (1.3:1, seen stern-on from the
                                # bridge), fitted broadside as a 14.5 m boat with the
                                # edges 25% out, under the quarter-turn test's 2x margin
                                # (2.6x off against 1.35x). End-on the same box holds a
                                # 26 m boat with the edges 13% out (the model is taller
                                # for its length than the boat, so no pose closes it).
                                # When the box end-on does hold a boat of its kind's
                                # length, and closer than broadside, the boat is end-on.
                                for turn in (90.0, -90.0):
                                    turned, turned_fits = fitted_at(yaw + turn, 0.2)
                                    if turned_fits and (fit is None or turned.error < fit.error):
                                        self.log_info(
                                            f"  object {idx} ({cls}): broadside its box holds no {prior:g} m boat "
                                            f"({fit.describe() if fit is not None else 'no fit'}); end-on it does -- turned {turn:+.0f} deg"
                                        )
                                        yaw += turn
                                        mesh_obj.set_rotation(0.0, float(yaw) % 360.0, 0.0)
                                        fit, fits = turned, True
                                        break
                            cut = context.input_image(hires_key(idx)) if fits else None
                            if cut is not None and photo_cone is not None and metadata.get("photo_box"):
                                # The box holds the boat at any heading near the pose's, the
                                # beam taking up the difference: Paris's tour boat, rebuilt
                                # as the wide open-deck boat it is, stood 21 degrees off the
                                # camera's line where the photograph has it nearly stern-on,
                                # and was fitted at half its beam (6.7 m for 12.7). Its
                                # outline in the photograph says which heading: the fitted
                                # model's silhouette is laid on the cut-out's at each small
                                # turn, and a turn that fills it better is kept.
                                pb = [float(v) for v in metadata["photo_box"]]
                                u0, v0 = photo_cone.photo_to_pano(pb[0], pb[1])
                                u1, v1 = photo_cone.photo_to_pano(pb[0] + pb[2], pb[1] + pb[3])
                                own_angles = box_angles([u0, v0, u1 - u0, v1 - v0], panorama.width, panorama.height)
                                outline = np.asarray(cut.image.convert("RGBA").getchannel("A")) > 127

                                def filled_by(f, yaw_deg: float) -> float:
                                    return silhouette_iou(
                                        category_mesh.mesh.vertices, category_mesh.mesh.faces, category_mesh.mesh.bounds, f,
                                        float(yaw_deg), float(terrain_y), self.config.water_draft_fraction, camera_position,
                                        own_angles, outline,
                                    )

                                straight = filled_by(fit, yaw)
                                best_turn, best_fit, best_filled = 0.0, fit, straight
                                for turn in (-5.0, 5.0, -10.0, 10.0, -15.0, 15.0, -20.0, 20.0, -25.0, 25.0, -30.0, 30.0):
                                    turned, turned_fits = fitted_at(yaw + turn)
                                    if not turned_fits:
                                        continue
                                    filled = filled_by(turned, yaw + turn)
                                    if filled > best_filled:
                                        best_turn, best_fit, best_filled = turn, turned, filled
                                if best_turn and best_filled >= straight + 0.03:
                                    self.log_info(
                                        f"  object {idx} ({cls}): turned {best_turn:+.0f} deg to its outline in the photograph "
                                        f"(filled {best_filled:.2f}, {straight:.2f} unturned)"
                                    )
                                    yaw += best_turn
                                    mesh_obj.set_rotation(0.0, float(yaw) % 360.0, 0.0)
                                    fit = best_fit
                            if fits:
                                ext = category_mesh.mesh.bounds[1] - category_mesh.mesh.bounds[0]
                                self.log_info(
                                    f"  object {idx} ({cls}): fitted to its box in the photograph, {fit.describe()}; "
                                    f"it stood {scale_z * float(ext[2]):.1f} x {scale_x * float(ext[0]):.1f} x "
                                    f"{scale_y * float(ext[1]):.1f} m (z x x x y) at x={position[0]:.1f} z={position[2]:.1f}"
                                )
                                position = (fit.x, float(position[1]), fit.z)
                                scale_x, scale_y, scale_z = fit.scale
                                mesh_place_y = (
                                    terrain_y - float(category_mesh.mesh.bounds[0][1]) * scale_y
                                    - self.config.water_draft_fraction * float(ext[1]) * scale_y
                                )
                                mesh_obj.set_position(position[0], mesh_place_y, position[2])
                            elif fit is not None:
                                self.log_info(
                                    f"  object {idx} ({cls}): not fitted to its box in the photograph ({fit.describe()}; "
                                    f"its kind is {prior:g} m long)"
                                )
                        elif (
                            idx in modelled and not using_card and on_water
                            and cls not in self.config.water_only_classes
                            and photo_cone is not None and metadata.get("photo_box")
                        ):
                            # A photographed landform standing in water, wearing its own
                            # reconstruction: Shark Fin's sea stack. Its panorama box had
                            # grown over a rock recovered beside it (268 px where the stack
                            # is 207), so sized by that box it stood 29.7 m wide where the
                            # photograph has it about 21, and the pose's front was some
                            # 20 degrees round from the photographed side: a dome where the
                            # photograph has a sheer face and a ramp. The box of the cut-out
                            # the model was built from settles the size and the place (the
                            # model's hull against the four edges, see photo_box_fit), and
                            # of the yaws near the pose's the one at which
                            # the model shows the photographed side best is kept: the one
                            # whose surface colours, seen from the camera, follow the
                            # cut-out's (the reconstruction wears the photograph on the side
                            # it was made from). The outline alone does not say: the rebuilt
                            # stack filled its outline 0.78 to 0.84 at every yaw of the full
                            # turn, and the 0.84 was a broad face 50 degrees round. A model
                            # with no texture to read is turned by its outline.
                            pb = [float(v) for v in metadata["photo_box"]]
                            u0, v0 = photo_cone.photo_to_pano(pb[0], pb[1])
                            u1, v1 = photo_cone.photo_to_pano(pb[0] + pb[2], pb[1] + pb[3])
                            own_angles = box_angles([u0, v0, u1 - u0, v1 - v0], panorama.width, panorama.height)
                            cut = context.input_image(hires_key(idx))
                            outline = np.asarray(cut.image.convert("RGBA").getchannel("A")) > 127 if cut is not None else None
                            # Only a model of the cut-out itself shows the photographed outline.
                            own_view = outline is not None and context.input_image(f"crop_reference_{idx}") is None
                            bounds = category_mesh.mesh.bounds
                            hull = np.asarray(category_mesh.mesh.convex_hull.vertices, dtype=float)
                            draft = self.config.landform_draft_fraction
                            samples = surface_samples(category_mesh.mesh) if own_view else None
                            tried = []
                            for turn in ((0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0, -40.0, 40.0, -50.0, 50.0) if own_view else (0.0,)):
                                f = fit_to_box(
                                    bounds, float(yaw + turn), (position[0], position[2]), float(terrain_y), draft,
                                    camera_position, own_angles, float(scale_y), beam_limits=(0.8, 1.25), points=hull,
                                )
                                if f is None or f.error > 0.15:
                                    continue
                                f_y = ground_y_at(f.x, f.z, scene.skybox_rotation)
                                if f_y is None or not last_hit["water"] or abs(f_y - terrain_y) > 0.05:
                                    continue
                                if not own_view:
                                    filled = 0.0
                                elif samples is not None:
                                    filled = appearance_match(
                                        samples[0], samples[1], bounds, f, float(yaw + turn), float(terrain_y), draft,
                                        camera_position, own_angles, cut.image,
                                    )
                                else:
                                    filled = silhouette_iou(
                                        category_mesh.mesh.vertices, category_mesh.mesh.faces, bounds, f, float(yaw + turn),
                                        float(terrain_y), draft, camera_position, own_angles, outline,
                                    )
                                tried.append((turn, f, filled))
                            if tried:
                                straight = next((t for t in tried if t[0] == 0.0), None)
                                turn, fit, filled = max(tried, key=lambda t: t[2])
                                if straight is not None and filled < straight[2] + 0.03:
                                    turn, fit, filled = straight
                                ext = bounds[1] - bounds[0]
                                self.log_info(
                                    f"  object {idx} ({cls}): fitted to its cut-out in the photograph, {fit.describe()}"
                                    + (f", turned {turn:+.0f} deg from the pose's front "
                                       f"({'likeness to the cut-out' if samples is not None else 'outline filled'} {filled:.2f}"
                                       + (f", {straight[2]:.2f} unturned)" if straight is not None else ")") if own_view else "")
                                    + f"; it stood {scale_x * float(ext[0]):.1f} x {scale_z * float(ext[2]):.1f} x "
                                    f"{scale_y * float(ext[1]):.1f} m at x={position[0]:.1f} z={position[2]:.1f}"
                                )
                                yaw += turn
                                mesh_obj.set_rotation(0.0, float(yaw) % 360.0, 0.0)
                                position = (fit.x, float(position[1]), fit.z)
                                scale_x, scale_y, scale_z = fit.scale
                                mesh_place_y = (
                                    terrain_y - float(bounds[0][1]) * scale_y - draft * float(ext[1]) * scale_y
                                )
                                mesh_obj.set_position(position[0], mesh_place_y, position[2])
                            else:
                                self.log_info(f"  object {idx} ({cls}): not fitted to its cut-out in the photograph")
                    else:
                        lean = self.config.vegetation_lean_deg.get(cls, 0.0) if not using_card else 0.0
                        if lean > 0.0:
                            # No two plants stand quite plumb (the ring judge, r5: cloned
                            # firs, flowers in rows): a lean about the plant's base, which
                            # the species meshes stand on.
                            lrng = np.random.default_rng((self.seed, idx, 31))
                            lx, lz = (float(np.clip(v, -2.5 * lean, 2.5 * lean)) for v in lrng.normal(0.0, lean, 2))
                            mesh_obj.set_rotation(lx, float(rng.uniform(0.0, 360.0)), lz)
                        else:
                            mesh_obj.set_rotation(0.0, float(rng.uniform(0.0, 360.0)), 0.0)
                    mesh_obj.set_scale(scale_x, scale_y, scale_z)
                    if always_mesh and not using_card:
                        ext = category_mesh.mesh.bounds[1] - category_mesh.mesh.bounds[0]
                        reach = 0.5 * max(float(ext[0]) * float(scale_x), float(ext[2]) * float(scale_z))
                        # Painted instances yield to anything placed; a detection
                        # yields to a stronger one of its own class -- the detector
                        # boxed Paris's tour boat three times (hull, deck, crowd),
                        # and all three were placed in one spot.
                        synthetic = bool(metadata.get("synthetic"))
                        if any(
                            math.hypot(position[0] - rx, position[2] - rz) < reach + rr
                            and (synthetic or rc == cls)
                            for rx, rz, rr, rc in rigid_placed
                        ):
                            rejected_rigid += 1
                            self.advance_progress(generation_task)
                            continue
                        rigid_placed.append((float(position[0]), float(position[2]), reach, cls))
                    mesh_obj.name = mesh_key
                    mesh_obj.source_index = idx
                    mesh_obj.lods = runtime_lods(
                        cls, idx, pool_key, metadata, width, height, terrain_y,
                        mesh_place_y, (scale_x, scale_y, scale_z),
                        recon_mesh, recon_key, card_mesh, card_mesh_key,
                    )
                    if mesh_obj.lods:
                        lod_counts[len(mesh_obj.lods)] = lod_counts.get(len(mesh_obj.lods), 0) + 1
                    scene.add_object(mesh_obj)
                else:
                    # Pick a random billboard crop from this bucket's curated pool.
                    # Synthetic points have no crop of their own, so they must draw
                    # from a real detection's pool; if none exists there's nothing
                    # to render.
                    # A painted instance whose own bucket lost its curated pool falls
                    # back to any pool of the class (see billboard_texture_key): a
                    # sibling variant beats silently deleting an instance whose whole
                    # purpose is filling the environment. Prefers the delit crop so
                    # the billboard carries albedo like everything beside it.
                    chosen = billboard_texture_key(idx, cls, pool_key, metadata)
                    if chosen is None:
                        self.log_warning(f"No billboard crop available for synthetic object {idx} ({cls}), skipping")
                        self.advance_progress(generation_task)
                        continue
                    texture_key, chosen_idx = chosen
                    self.log_info(f"Creating billboard for {idx} ({cls}, bucket {bucket}, {camera_distance:.1f}m) using {texture_key}")
                    billboard = Object3D.billboard(
                        texture_key,
                        width=width,
                        height=height,
                        x=position[0],
                        y=place_y,
                        z=position[2],
                    )
                    billboard.name = f"billboard_{idx}"
                    billboard.source_index = idx
                    # Record whose crop is actually on screen -- see
                    # Object3D.texture_source_index. SceneAnimationStage keys the
                    # object_video_{i} lookup on this, so a pooled or synthetic
                    # billboard animates with the clip belonging to the crop it
                    # displays instead of a different instance's (or, for synthetic
                    # points, none at all).
                    billboard.texture_source_index = chosen_idx
                    scene.add_object(billboard)
                self.advance_progress(generation_task)

            self.finish_progress(generation_task)

            # Loud on purpose, same reasoning as DistributionSynthesisStage's failure
            # report: an object that never found the ground renders as one floating in
            # the air or buried in the hillside, and until now that was completely
            # silent -- indistinguishable from an object the terrain genuinely placed
            # there. A run where these counts are anything other than "almost all mesh"
            # is a run whose placement should not be trusted.
            snapped = snap_counts["mesh"] + snap_counts["height_map"]
            if snap_counts["height_map"] or snap_counts["unsnapped"]:
                level = (
                    self.log_error
                    if snap_counts["unsnapped"] or snap_counts["mesh"] == 0
                    else self.log_warning
                )
                level(
                    f"Terrain snap: {snap_counts['mesh']} object(s) hit a ground mesh, "
                    f"{snap_counts['height_map']} fell back to the height map, "
                    f"{snap_counts['unsnapped']} found no ground at all"
                )
                for example in unsnapped_examples:
                    level(f"    no ground under object {example}")
            elif snapped:
                self.log_info(f"Terrain snap: all {snapped} placed object(s) hit a ground mesh")
        if dropped_off_water:
            self.log_info(
                "Dropped painted off the water: "
                + ", ".join(f"{n} {c}" for c, n in sorted(dropped_off_water.items(), key=lambda kv: -kv[1]))
            )
        if dropped_on_slope:
            self.log_info(
                "Dropped painted where the ground under them climbs more than "
                f"{self.config.footprint_max_relief:g}x their height: "
                + ", ".join(f"{n} {c}" for c, n in sorted(dropped_on_slope.items(), key=lambda kv: -kv[1]))
            )
        if seated_low:
            self.log_info(f"Seated {len(seated_low)} object(s) at the lowest ground under their footprint "
                          f"(down by up to {max(seated_low):.1f} m)")
        if dropped_in_water:
            self.log_info(
                "Dropped on the water surface: "
                + ", ".join(f"{n} {c}" for c, n in sorted(dropped_in_water.items(), key=lambda kv: -kv[1]))
            )

        if backdrop_skipped:
            self.log_info(f"Backdrop: skipped {backdrop_skipped} detection(s) left in the terrain plate at the far clamp")
        if background_skipped:
            self.log_info(
                f"Background rejection: skipped {background_skipped} detection(s) "
                f"Panorama Asset Generation measured as sky/unmeasured-depth rather "
                f"than objects"
            )
        if unphotographed_skipped:
            self.log_info(
                f"Captured-cone policy: skipped {unphotographed_skipped} detection(s) "
                f"from the outpainted part of the panorama"
            )
        if far_skipped:
            self.log_info(
                f"Far objects: {far_skipped} detection(s) left to the far backdrop -- at their angular size "
                f"a typical one of their class would stand beyond the far-field start {far_start_m:.0f} m"
            )
        for acls, pairs in sorted(anchored_classes.items()):
            d = np.array([p[0] for p in pairs]); h = np.array([p[1] for p in pairs])
            lo, hi, size_m, ev = size_bands[acls]
            self.log_info(
                f"Scene Plan: {len(pairs)} {acls} detection(s) unprojected inside the plan's {lo:.1f}-{hi:.1f} m band: "
                f"distance {np.percentile(d, 5):.0f}/{np.median(d):.0f}/{np.percentile(d, 95):.0f} m, "
                f"height {np.percentile(h, 5):.1f}/{np.median(h):.1f}/{np.percentile(h, 95):.1f} m"
                + (f"; {painted_outside_band[acls]} painted {acls} copies outside the band dropped" if painted_outside_band.get(acls) else "")
            )
            if self._plan is not None:
                self._plan.overrides.append({
                    "field": f"object height (m): {acls}", "measured": round(float(np.median(h)), 2),
                    "measured_source": "angular size x depth, inside the band", "plan": size_m, "evidence": ev, "because": "",
                    "used": [round(lo, 1), round(hi, 1)], "source": "plan",
                    "note": f"{len(pairs)} detection(s) at {np.median(d):.0f} m median; {painted_outside_band.get(acls, 0)} painted copies dropped",
                })
        if self._plan is not None:
            self._plan.publish(context, "scene_generation")

        if faced_photographer:
            self.log_info(f"Facing the photographer: {faced_photographer} photographed object(s) turned so the reconstructed side the photo shows faces the capture point")
        if rejected_rigid:
            self.log_info(
                f"Rigid overlap: dropped {rejected_rigid} object(s) inside another "
                f"rigid model's reach ({len(rigid_placed)} kept)"
            )
        if rejected_overlap:
            self.log_info(
                f"Overlap rejection: dropped {rejected_overlap} object(s) landing inside "
                f"one already placed (min separation "
                f"{self.config.overlap_min_separation:.2f}, {occ_n} kept)"
            )
            # Broken out by class because the threshold now varies by class, so
            # one total cannot say whether a population is being thinned as
            # intended or a discrete class is being culled by accident.
            for key, count in sorted(rejected_overlap_by_class.items(), key=lambda kv: -kv[1]):
                used = self.config.overlap_min_separation_overrides.get(
                    key, self.config.overlap_min_separation
                )
                self.log_info(f"    {key}: {count} instance(s) at separation {used:.2f}")
            for example in rejected_examples:
                self.log_info(f"    rejected object {example}")

        if lod_counts:
            self.log_info(
                "Runtime LODs: "
                + ", ".join(f"{n} instance(s) with {k} level(s)" for k, n in sorted(lod_counts.items()))
            )
        if mesh_rejections:
            self.log_warning(
                f"Category mesh rejection: {sum(mesh_rejections.values())} instance(s) "
                f"across {len(mesh_rejections)} mesh(es) billboarded instead of meshed"
            )
            for key, count in sorted(mesh_rejections.items(), key=lambda kv: -kv[1]):
                self.log_warning(f"    {key}: {count} instance(s)")

        # Reporting must never be able to fail the stage. This exact call took
        # a completed 85-minute run down at the last stage with a NameError on
        # a debug-file write -- every object placed, the scene assembled, and
        # the run discarded by a log line. A diagnostic that can destroy the
        # thing it is diagnosing is worse than no diagnostic.
        try:
            self._log_mesh_geometry(mesh_geometry)
        except Exception as e:
            self.log_warning(f"Could not report mesh geometry ({type(e).__name__}: {e})")

        # Terrain/water/formation vertices were built directly in the panorama's
        # own frame (+Z = theta 0), matching the skybox's UNROTATED orientation --
        # not the camera's actual world orientation, which the extrinsics rotation
        # may yaw away from +Z by an arbitrary amount (see scene.skybox_rotation
        # above). Detected objects don't need this: unproject_bbox/
        # unproject_bbox_equirect already bake extrinsics.rotation into their
        # world_position. Terrain/water/formations get no such per-vertex
        # transform, so without applying the same yaw here they'd disagree with
        # the skybox (and every detected object) on which way is "forward"
        # whenever extrinsics.rotation isn't ~identity.
        ground_rotation = (0.0, scene.skybox_rotation, 0.0)

        terrain_mesh = context.input_mesh(ContextKey.TERRAIN_MESH)
        if terrain_mesh is not None:
            self.log_info("Adding terrain mesh to scene")
            terrain = Object3D.mesh(ContextKey.TERRAIN_MESH, x=0.0, y=0.0, z=0.0)
            terrain.set_rotation(*ground_rotation)
            terrain.name = "terrain"
            # Coarse geometry-only collision proxy (TerrainMeshGenerator.
            # generate_physics_mesh) -- Unity attaches this, not the dense
            # textured render mesh above, as a MeshCollider.
            if context.input_mesh(ContextKey.TERRAIN_PHYSICS_MESH) is not None:
                terrain.physics_mesh = ContextKey.TERRAIN_PHYSICS_MESH
            scene.add_object(terrain)

        water_mesh = context.input_mesh(ContextKey.WATER_MESH)
        if water_mesh is not None:
            self.log_info("Adding water mesh to scene")
            water = Object3D.mesh(ContextKey.WATER_MESH, x=0.0, y=0.0, z=0.0)
            water.set_rotation(*ground_rotation)
            water.name = "water"
            scene.add_object(water)

        # The far field's water apron (FarFieldBackdropStage._water_apron): the
        # sheet continued from the grid's edge to the far bank. Named with "water"
        # so the client gives it the water shader.
        apron_mesh = context.input_mesh(ContextKey.WATER_APRON_MESH)
        if apron_mesh is not None:
            self.log_info("Adding water apron to scene")
            apron = Object3D.mesh(ContextKey.WATER_APRON_MESH, x=0.0, y=0.0, z=0.0)
            apron.set_rotation(*ground_rotation)
            apron.name = "water_apron"
            scene.add_object(apron)

        # Non-primary ground components (see TerrainMeshStage / HeightMapGenerator.
        # _label_ground_components) -- a separate landmass, an isolated rock
        # formation, anything real but genuinely disconnected from the base terrain.
        # Each already carries its own absolute-world-space vertices (built by
        # TerrainMeshGenerator.generate_component_mesh) and its own baked texture
        # (TerrainTextureGenerationStage._texture_formations), so it's placed at the
        # origin exactly like terrain/water above.
        #
        # Object3D.name deliberately does NOT contain "terrain" -- the Unity client's
        # TerrainMaterialManager matches meshes to apply the shared, separately-
        # transmitted SplatMaterial by a case-insensitive substring check against
        # "terrain" (confirmed this session), and a formation mesh already carries
        # its own baked-in texture; it must not be swept up by that name match.
        formations = context.input_object(ContextKey.TERRAIN_FORMATIONS) or []
        for formation in formations:
            formation_mesh = context.input_mesh(formation["mesh_key"])
            if formation_mesh is None:
                continue
            self.log_info(f"Adding formation mesh {formation['id']} to scene")
            formation_obj = Object3D.mesh(formation["mesh_key"], x=0.0, y=0.0, z=0.0)
            formation_obj.set_rotation(*ground_rotation)
            formation_obj.name = f"formation_{formation['id']}"
            # Own collision proxy (see TerrainMeshStage.run's physics_result) --
            # without it, the base terrain's own depression under this formation
            # would be an unfilled hole in the collision surface.
            physics_mesh_key = formation.get("physics_mesh_key")
            if physics_mesh_key and context.input_mesh(physics_mesh_key) is not None:
                formation_obj.physics_mesh = physics_mesh_key
            scene.add_object(formation_obj)

        # The photographed forest band at its measured depth (TreelineBackdropStage).
        # Same frame and yaw as the terrain: its vertices were unprojected from the
        # panorama with the camera at the origin.
        treeline_mesh = context.input_mesh(ContextKey.TREELINE_BACKDROP)
        if treeline_mesh is not None:
            self.log_info("Adding treeline backdrop to scene")
            treeline = Object3D.mesh(ContextKey.TREELINE_BACKDROP, x=0.0, y=0.0, z=0.0)
            treeline.set_rotation(*ground_rotation)
            treeline.name = "treeline"
            scene.add_object(treeline)

        # The far field (FarFieldBackdropStage): the panorama beyond the terrain
        # grid as a relief shell, in the same frame as the terrain. Named
        # "backdrop" so the client renders it unlit like the skybox it fronts.
        backdrop_mesh = context.input_mesh(ContextKey.FAR_FIELD_BACKDROP)
        if backdrop_mesh is not None:
            self.log_info("Adding far-field backdrop to scene")
            backdrop = Object3D.mesh(ContextKey.FAR_FIELD_BACKDROP, x=0.0, y=0.0, z=0.0)
            backdrop.set_rotation(*ground_rotation)
            backdrop.name = "backdrop"
            # FarFieldBackdropStage textures it with the photographed light unless
            # configured `lit`; then it must not be lit a second time.
            from pipeline.terrain.far_field_backdrop import FAR_FIELD_SUMMARY_KEY
            far_summary = context.input_object(FAR_FIELD_SUMMARY_KEY) or {}
            backdrop.unlit = not bool(far_summary.get("lit", True))
            scene.add_object(backdrop)

        lighting = context.input_lighting(ContextKey.LIGHTING)
        if lighting is not None:
            self.log_info("Adding environment lighting to scene")
            scene.lighting = lighting

        # Grass Cover's blade field, when it ran in blades mode (grass_field.py).
        grass_field = context.input_object("grass_field")
        if grass_field:
            scene.grass_field = dict(grass_field)
            self.log_info(f"Grass field: {grass_field.get('sizeMeters', 0):.0f} m square for client-side blades")

        context.add_scene(output_key, scene)
        return context

    def _log_mesh_geometry(self, mesh_geometry: dict[str, dict]) -> None:
        """Report every category mesh's own shape and what it rendered at.

        The scale a shared bucket mesh gets is per-instance (height / extent_y), so
        the same reconstruction can be fine for one detection and catastrophic for
        the next -- and neither the mesh's shape nor the resulting world size was
        recorded anywhere before this. Without them a scene-spanning slab and a
        correctly-placed object produce identical logs.

        height_fraction and aspect are the two inputs mesh_instance_scale actually
        judges on, printed whether or not it rejected, so a mesh sitting just inside
        the thresholds is visible before it becomes a bug report.
        """
        if not mesh_geometry:
            return

        self.log_info("Category mesh geometry (normalised extents → rendered size):")
        for key, rec in sorted(mesh_geometry.items(), key=lambda kv: -(kv[1]["rendered_max_m"] or 0.0)):
            status = (
                f"ALL {rec['rejected']} REJECTED" if rec["rejected"] == rec["instances"]
                else f"{rec['rejected']}/{rec['instances']} rejected" if rec["rejected"]
                else f"{rec['instances']} placed"
            )
            aspect = "n/a" if rec["aspect"] is None else f"{rec['aspect']:.2f}"
            self.log_info(
                f"    {key:<34} extents {rec['extents']} "
                f"h_frac {rec['height_fraction']:.3f} thin {rec['thickness_fraction']:.3f} "
                f"aspect {aspect}  "
                f"scale {rec['scale_min']:.1f}-{rec['scale_max']:.1f}x  "
                f"rendered {rec['rendered_min_m']:.2f}-{rec['rendered_max_m']:.2f} m  [{status}]"
            )
            if rec.get("reason"):
                self.log_info(f"        reason: {rec['reason']}")
            if rec["examples"]:
                biggest = ", ".join(
                    f"obj {e['idx']} @ {e['scale']:.1f}x = {e['rendered_m']:.2f} m"
                    for e in rec["examples"][:3]
                )
                self.log_info(f"        largest: {biggest}")

        if self.temp is not None or self.output is not None:
            out = (self.temp or self.output) / "mesh_geometry_debug.json"
            try:
                out.write_text(json.dumps({
                    "thresholds": {
                        "min_mesh_height_fraction": self.config.min_mesh_height_fraction,
                        "min_mesh_thickness_fraction": _MIN_MESH_THICKNESS_FRACTION,
                        "max_mesh_aspect_ratio": _MAX_MESH_ASPECT_RATIO,
                        "max_object_size_m": _MAX_OBJECT_SIZE_M,
                        "min_mesh_angular_px": self.config.min_mesh_angular_px,
                        "viewer_px_per_degree": self.config.viewer_px_per_degree,
                        "viewer_move_radius_m": self.config.viewer_move_radius_m,
                    },
                    "meshes": mesh_geometry,
                }, indent=2))
            except Exception as e:
                self.log_warning(f"Could not write mesh_geometry_debug.json: {e}")

    def _landmark_card(self, context: PipelineContext, idx: int):
        """(key, mesh, (top_row, bottom_row)): one plane carrying the photograph's own
        cutout of landmark `idx` (its hi-res crop, matte as alpha), at the cutout's
        aspect, and the panorama rows the cutout spans. None when there is no
        usable crop."""
        from pipeline.segmentation.hires_crops import prefer_hires
        from pipeline.grass_cover.cards import crossed_card_mesh
        crop = prefer_hires(context, idx)
        if crop is None:
            return None
        rgba = crop.rgba() if hasattr(crop, "rgba") else getattr(crop, "image", crop).convert("RGBA")
        meta = context.input_object(f"metadata_{idx}") or {}
        box = meta.get("box")
        rgba, box, grown = _extend_landmark_top(rgba, box, context.input_panorama(ContextKey.PANORAMA))
        if grown:
            self.log_info(f"Landmark {idx}: matte extended {grown} panorama rows up to the top of its spire")
        bbox = rgba.getchannel("A").point(lambda a: 255 if a > 127 else 0).getbbox()
        if bbox is None:
            return None
        # Panorama rows of the cutout's top and bottom: the crop spans its box.
        rows = None
        if box:
            sy = float(box[3]) / max(rgba.height, 1)
            rows = (float(box[1]) + bbox[1] * sy, float(box[1]) + bbox[3] * sy)
        rgba = rgba.crop(bbox)
        key = f"landmark_card_{idx}"
        mesh = crossed_card_mesh(rgba, plane_count=1, aspect=rgba.width / max(rgba.height, 1))
        context.add_mesh(key, mesh)
        self.log_info(f"Landmark {idx}: card from the photograph ({rgba.width}x{rgba.height} px)")
        return key, mesh, rows

    def has_expected_output(self, context: PipelineContext) -> bool:
        _, _, _, _, _, _, output_key = self._resolved_keys()

        return context.scene(output_key) is not None