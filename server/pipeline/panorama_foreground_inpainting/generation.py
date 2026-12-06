from pipeline.pipeline_stage import PipelineStageConfiguration, PipelineStage, SemanticKey
from pipeline.pipeline_context import PipelineContext, ContextKey
from pipeline.inpainting.inpainting import InPainting, InPaintingType
from pipeline.supersampling.image_supersampling import ImageSupersampling
from util.device_utils import DeviceStrategy, preferred_device
from util.image_utils import Image
from util.panorama_utils import Panorama
import numpy as np
from PIL import Image as PILImage, ImageFilter
from scipy.ndimage import binary_dilation, binary_closing, label

# Vegetation categories large enough that a mid-ground crop the depth threshold
# doesn't reach (foreground_distance_m) is still a real occluder of the terrain
# behind it. Deliberately narrower than object_typing.categories.VEGETATION_CATEGORIES
# (which also has bush/flower/plant) -- those are exactly the small, individually
# salient blobs foreground_distance_m's own docstring explains SAM fragments into a
# scatter of tiny holes rather than one solid region.
_FOREGROUND_VEGETATION_CATEGORIES = frozenset({"tree", "forest"})

# Built structures with the same property: large, solid, non-terrain vertical
# features (a tower, a distant building, a monument) that can sit well beyond
# foreground_distance_m and still occlude the ground behind them, and whose SAM2
# crop is itself one coherent region rather than the small-blob scatter that
# rules out routing e.g. street furniture through this path. Deliberately
# excludes small OBJECT_CATEGORIES entries (sign, streetlight, fire_hydrant,
# bench, trash_bin, ...) -- those are small enough that if they're really
# occluding the ground they're already caught by foreground_distance_m, and
# unioning them in here would reintroduce the fragmentation problem.
_FOREGROUND_STRUCTURE_CATEGORIES = frozenset({
    "building", "skyscraper", "tower", "monument", "landmark", "statue",
    "lighthouse", "gazebo", "fountain", "wind_turbine", "bridge", "dock",
})

# Rigid objects that always stand in the scene as their own 3D model
# (object_typing.categories.ALWAYS_MESH_CATEGORIES) and are big enough to be one
# coherent crop. Left in the terrain plate, a boat was painted flat onto the
# water under its own model (Paris: the tour boat and its crowd, seen again
# from behind).
# A person is one too: left in the plate, the figure lies painted on the sand
# at the feet of its own model.
_FOREGROUND_RIGID_CATEGORIES = frozenset({"boat", "ship", "car", "truck", "bus", "person"})

# A rock is reconstructed as its own 3D model too (ALWAYS_MESH_CATEGORIES). Left
# in the terrain plate it is also a bump in the height map: Shark Fin's fin rock,
# 17 degrees tall, stood as its model on a dark island of itself, 2.5 to 5 m out
# of the sea, and a rock in the water is a flat picture of itself on the surface
# under its model. Under landform_min_height_deg it is a pebble and stays ground.
_FOREGROUND_LANDFORM_CATEGORIES = frozenset({"rock"})


# Indices of occluder crops left in the terrain plate as backdrop (see keep_far_objects).
BACKDROP_KEPT_KEY = "backdrop_kept"

class PanoramaForegroundInpaintingConfiguration(PipelineStageConfiguration):
    """
    Stage-specific config for PanoramaForegroundInpaintingStage.

    foreground_distance_m (float, default 5.0):
        A pixel counts as a removable foreground occluder if its real (metric)
        depth is closer than this many metres. These panoramas are shot from
        ~1-2m off the ground, so this is a direct physical-proximity cutoff:
        "is this standing between the camera and the ground it's trying to
        reconstruct".

        The mask is built straight from the depth map (depth < threshold),
        not from SAM object proposals — a dense per-pixel question like this
        doesn't need an object detector in the loop, and routing it through
        one fragments the result: SAM's automatic mask generator finds masks
        for individually salient blobs (one per flower cluster, one per grass
        tuft) and skips plain texture-less patches between them (bare dirt,
        shadow gaps), leaving a scatter of small holes rather than one solid
        near-field region. Requires PANORAMA_OBJECT_DEPTH (or PANORAMA_DEPTH)
        in context; the stage no-ops without it.

        Separately, crops already classified as one of
        _FOREGROUND_VEGETATION_CATEGORIES ("tree", "forest") or
        _FOREGROUND_STRUCTURE_CATEGORIES ("building", "skyscraper", "tower",
        "monument", "landmark", "statue", "lighthouse", "gazebo", "fountain",
        "wind_turbine", "bridge", "dock") — by the Object Segmentation/
        Classification/Typing stages, which now run before this one
        specifically to feed it — are unioned in regardless of
        foreground_distance_m. A mid-ground tree, tower, or building well
        beyond the near-field cutoff still occludes the terrain behind it, and
        unlike flowers/grass/street-furniture a whole classified crop for one
        of these is large and coherent enough that folding it in doesn't
        reintroduce the small-blob fragmentation problem above.

    min_region_area_px (int, default 200):
        Connected components of the raw depth-threshold mask smaller than this
        are dropped before closing/dilation — denoises stray single-pixel (or
        few-pixel) depth-model glitches that would otherwise show up as tiny
        isolated removal spots.

    closing_radius_px (int, default 12):
        Morphological closing applied to the denoised mask: bridges small real
        gaps (a thin bare patch between two close bushes, sensor noise) into
        one contiguous region before dilation, so the removal mask reads as
        solid rather than pockmarked.

    mask_dilation_px (int, default 15):
        Pixels to dilate the closed foreground mask before removal, giving
        ObjectClear boundary context to blend cleanly.

    guidance_scale (float, default 2.5):
        ObjectClear's removal-strength knob. Higher = stronger removal, lower
        = better background preservation (ObjectClear's own benchmark used 1.0).

    num_inference_steps (int, default 30):
        Diffusion steps for the ObjectClear pass.

    supersample_result (bool, default True):
        ObjectClear runs at a 512px short side. When True, run Swin2SR on its
        output before the final LANCZOS upscale back to panorama resolution —
        same trick PanoramaInpaintingStage uses for Flux — instead of a single
        large LANCZOS stretch, which halves the (typically ~8x) blow-up ratio
        and keeps the removed region close to the surrounding panorama's
        sharpness.
    """
    def __init__(
        self,
        *args,
        # Whether the depth test below contributes to the removal mask at all.
        #
        # OFF by default now. The depth test removes everything closer than
        # foreground_distance_m, and in a ground-level capture that is the
        # ground: on the Rainier capture it covered 48.5% of the panorama and
        # replaced the wildflower meadow -- the subject of the photograph -- with
        # bare gravel; on the Irises painting it replaced every pixel with sand
        # and the terrain pass typed the whole map as OTHER. Grass Cover and
        # Distribution Synthesis then existed largely to put back what this stage
        # had taken out, from a panorama that no longer showed it.
        #
        # Ground cover is texture, not an occluder. The classified occluder crops
        # (_FOREGROUND_VEGETATION_CATEGORIES / _FOREGROUND_STRUCTURE_CATEGORIES)
        # are what actually stand between the camera and the terrain, and they are
        # still removed. Set True to restore the old near-field sweep.
        remove_near_field: bool = False,
        foreground_distance_m: float = 5.0,
        min_region_area_px: int = 200,
        closing_radius_px: int = 12,
        mask_dilation_px: int = 15,
        guidance_scale: float = 2.5,
        num_inference_steps: int = 30,
        supersample_result: bool = True,
        # Occluders the depth model could not range -- median depth within
        # far_depth_fraction of the map's own maximum, where it saturates -- are
        # backdrop, not objects in front of the terrain: Paris's far bank (trees,
        # bridge, moored barges, the Eiffel Tower) all read the 100 m clamp, and
        # removing them had ObjectClear paint a ghost ferry and haze over the far
        # end of the river. They stay in the terrain plate, for the treeline and
        # far-field backdrop to show as photographed, and are published as
        # BACKDROP_KEPT_KEY so Scene Generation does not place them a second time.
        keep_far_objects: bool = True,
        far_depth_fraction: float = 0.95,
        # A standing object small in the picture and well out in the depth map's
        # range is backdrop too, though the depth model ranged it: Paris's right
        # bank (plane trees 2 to 5 degrees tall at 42-48 of 100, moored barges at
        # 35-47) was removed, repainted by ObjectClear as one smeared green mass,
        # and the few crops worth a model came back as generic trees and 28 m
        # boats standing in front of it. Below keep_small_max_deg of box height
        # and past keep_small_fraction of the map's maximum they stay as
        # photographed. 0 turns the rule off.
        keep_small_fraction: float = 0.0,
        keep_small_max_deg: float = 5.0,
        # Things that move are never left painted in: a boat kept in the plate cannot
        # sail (Paris's moored barges and the tour boats up the river stayed pictures on
        # the water). The small-and-far rule above passes them over; past the depth
        # map's far clamp they stay, as there is no ground out there to stand them on.
        keep_small_exempt_classes: tuple = ("boat", "ship", "car", "truck", "bus", "bicycle", "motorcycle",
                                            "animal", "bird", "horse", "cow", "sheep", "dog"),
        # See _FOREGROUND_LANDFORM_CATEGORIES; 0 leaves every rock in the plate.
        landform_min_height_deg: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.landform_min_height_deg = float(landform_min_height_deg)
        self.keep_far_objects = bool(keep_far_objects)
        self.far_depth_fraction = float(far_depth_fraction)
        self.keep_small_fraction = float(keep_small_fraction)
        self.keep_small_max_deg = float(keep_small_max_deg)
        self.keep_small_exempt_classes = frozenset(str(c) for c in (keep_small_exempt_classes or ()))
        self.remove_near_field = bool(remove_near_field)
        self.foreground_distance_m = foreground_distance_m
        self.min_region_area_px = min_region_area_px
        self.closing_radius_px = closing_radius_px
        self.mask_dilation_px = mask_dilation_px
        self.guidance_scale = guidance_scale
        self.num_inference_steps = num_inference_steps
        self.supersample_result = supersample_result


class PanoramaForegroundInpaintingStage(PipelineStage):
    """
    Removes near-camera foreground occluders from the panorama using metric
    depth thresholding and ObjectClear, producing a clean terrain plate for
    downstream terrain reconstruction.

    Input key  (SemanticKey.PANORAMA) → ContextKey.PANORAMA
    Depth key  (SemanticKey.DEPTH)    → ContextKey.PANORAMA_OBJECT_DEPTH
    Output key (SemanticKey.OUTPUT)   → ContextKey.PANORAMA_TERRAIN

    Unlike PanoramaInpaintingStage, this stage does not classify objects by
    category and does not update the visual ContextKey.PANORAMA — it only
    produces the clean terrain plate consumed by the second PanoramaDepthStage
    → HeightMapStage → terrain reconstruction chain.
    """

    def __init__(self, config: PipelineStageConfiguration) -> None:
        super().__init__(config)
        self._objectclear = None
        self._samp = None
        self.preferred_device, self.preferred_dtype = preferred_device(DeviceStrategy.MEMORY)

    @classmethod
    def config_class(cls) -> type[PipelineStageConfiguration]:
        return PanoramaForegroundInpaintingConfiguration

    def _resolved_keys(self):
        return self.keys({
            SemanticKey.PANORAMA: ContextKey.PANORAMA,
            SemanticKey.DEPTH: ContextKey.PANORAMA_OBJECT_DEPTH,
            SemanticKey.OUTPUT: ContextKey.PANORAMA_TERRAIN,
        })

    def run(self, context: PipelineContext) -> PipelineContext:
        panorama_key, depth_key, output_key = self._resolved_keys()

        panorama = context.input_panorama(panorama_key)
        if panorama is None:
            self.log_warning("No panorama in context, skipping")
            return context

        original_pil = panorama.image.convert("RGB")
        h, w = original_pil.height, original_pil.width

        if self._objectclear is None:
            self._objectclear = InPainting(self.preferred_device, self.preferred_dtype, InPaintingType.OBJECTCLEAR)

        self.set_total_tasks(1)  # remove

        remove_task = self.create_progress(1, "Removing foreground occluders…")

        depth = context.input_depth(depth_key) or context.input_depth(ContextKey.PANORAMA_DEPTH)
        if depth is None and self.config.remove_near_field:
            self.log_warning("No depth in context; the near-field sweep is unavailable, removing classified occluders only")

        self._depth_for_mask = depth.depth if depth is not None else None
        if depth is None and not self.config.remove_near_field and self._extracted_object_mask(context, h, w) is None:
            self.log_info("No occluder crops to remove, keeping the panorama as the terrain plate")
            terrain_pil = original_pil
        else:
            near_mask = np.zeros((h, w), dtype=bool)
            if self.config.remove_near_field and depth is not None:
                depth_arr = depth.depth
                if depth_arr.shape != (h, w):
                    depth_arr = np.array(
                        PILImage.fromarray(depth_arr, mode="F").resize((w, h), PILImage.NEAREST)
                    )

                near_mask = np.isfinite(depth_arr) & (depth_arr < self.config.foreground_distance_m)

                # Denoise the depth-threshold mask alone: drop connected components too
                # small to be a real occluder (stray depth-model glitches). Classified
                # vegetation/structure crops below are unioned in afterward, since
                # they've already been validated by SAM2 + CLIP and don't need this
                # filter.
                if near_mask.any():
                    labeled, num_labels = label(near_mask)
                    if num_labels > 0:
                        counts = np.bincount(labeled.ravel())
                        small_labels = np.flatnonzero(counts < self.config.min_region_area_px)
                        if small_labels.size:
                            near_mask &= ~np.isin(labeled, small_labels)

            extracted_mask = self._extracted_object_mask(context, h, w)
            kept = getattr(self, "_kept_far", [])
            context.add_object(BACKDROP_KEPT_KEY, kept)
            if kept:
                self.log_info(f"Kept {len(kept)} occluder(s) at the depth model's far clamp, or small and far out, in the terrain plate "
                              f"(backdrop, not removed): {', '.join(sorted(set(self._kept_names)))}")
            orphans = getattr(self, "_orphans", [])
            if orphans:
                self.log_info(f"Left {len(orphans)} fragment(s) in the terrain plate whose landmark is no longer in the inventory: "
                              + ", ".join(f"{n} x{orphans.count(n)}" for n in sorted(set(orphans))))
            if extracted_mask is not None:
                near_mask = near_mask | extracted_mask

            removed_fraction = float(near_mask.mean()) if near_mask.size else 0.0
            self.log_info(
                f"Removal mask covers {removed_fraction * 100:.1f}% of the panorama "
                f"({'near-field sweep + ' if self.config.remove_near_field else ''}classified occluders)"
            )

            if not near_mask.any():
                self.log_info("Nothing to remove, keeping the panorama as the terrain plate")
                terrain_pil = original_pil
            else:
                # Close small real gaps (a thin bare patch between two close bushes)
                # into one solid region before dilation.
                closed_mask = binary_closing(
                    near_mask,
                    iterations=self.config.closing_radius_px,
                )

                dilated_union = (binary_dilation(
                    closed_mask,
                    iterations=self.config.mask_dilation_px,
                ).astype(np.uint8)) * 255
                mask_pil = PILImage.fromarray(dilated_union, mode="L")

                # Persist the exact dilated removal mask (Image, L mode, 255 = removed/
                # synthetic) to context -- downstream stages can use it to know which
                # pixels are ObjectClear's fabrication rather than real photo content
                # (e.g. a second correction pass, or a depth-domain patch, over just
                # this region; or a confidence/certainty term). Previously this only
                # ever reached disk as a debug dump, never as a context value other
                # stages could read.
                context.add_image(ContextKey.PANORAMA_FOREGROUND_MASK, Image(mask_pil))

                # The occluder-only half of that mask, persisted separately.
                #
                # The full mask above conflates two very different things: real
                # occluders standing between the camera and the ground (the
                # _extracted_object_mask categories -- a tree, a building), and
                # the ground *itself*, swept in wholesale by the
                # foreground_distance_m depth test because in a ground-level
                # capture the ground is within a few metres across the entire
                # lower hemisphere. On the Rainier capture that test covered 48.5%
                # of the panorama and 100% of every row below ~60% height, and the
                # wildflower meadow it erased came back as bare gravel.
                #
                # For geometry that conflation is harmless -- both cases want the
                # occluder gone before height solving. For *colour* it is not:
                # TerrainTextureGenerationStage was left texturing the ground with
                # fabricated gravel when a real photograph of that same ground was
                # sitting in the original panorama the whole time. Splitting the
                # mask lets it take real colour back for the ground while still
                # keeping genuine occluders removed.
                occluder_pil = PILImage.fromarray(
                    (binary_dilation(
                        extracted_mask if extracted_mask is not None else np.zeros_like(near_mask),
                        iterations=self.config.mask_dilation_px,
                    ).astype(np.uint8)) * 255,
                    mode="L",
                )
                context.add_image(ContextKey.PANORAMA_FOREGROUND_OCCLUDER_MASK, Image(occluder_pil))

                if self.temp is not None:
                    mask_pil.save(self.temp / "foreground_mask.png")
                    occluder_pil.save(self.temp / "foreground_occluder_mask.png")

                objectclear_pil = self._objectclear.inpaint(
                    original_pil,
                    mask_pil,
                    temp_path=self.temp,
                    guidance_scale=self.config.guidance_scale,
                    num_inference_steps=self.config.num_inference_steps,
                )

                if self.temp is not None:
                    objectclear_pil.save(self.temp / "panorama_objectclear_raw.png")

                # ObjectClear returns at its native ~512px-short-side inference resolution.
                # Supersample before the final upscale to panorama resolution — halves the
                # LANCZOS stretch ratio (same trick PanoramaInpaintingStage uses for Flux)
                # so the removed region isn't visibly softer than the rest of the panorama.
                if objectclear_pil.size != (w, h):
                    if self.config.supersample_result:
                        if self._samp is None:
                            self._samp = ImageSupersampling(self.preferred_device)
                        objectclear_pil = self._samp.supersample(Image(objectclear_pil), self.temp).image
                    if objectclear_pil.size != (w, h):
                        objectclear_pil = objectclear_pil.resize((w, h), PILImage.LANCZOS)

                if self.temp is not None:
                    objectclear_pil.save(self.temp / "panorama_objectclear_upscaled.png")

                # ObjectClear's own output is a full-panorama resample (it runs inference on
                # the whole image, not just the masked region), so pixels outside the mask
                # drift from the source even though nothing there should change. Feather-
                # composite back onto original_pil, restoring everything but the dilated
                # foreground region — mirrors PanoramaInpaintingStage's compositing.
                feather_radius = max(8, min(w, h) // 100)
                feather_arr = np.array(
                    mask_pil.filter(ImageFilter.GaussianBlur(radius=feather_radius))
                ).astype(np.float32)[..., np.newaxis] / 255.0
                composited = (
                    np.array(original_pil) * (1.0 - feather_arr)
                    + np.array(objectclear_pil) * feather_arr
                ).astype(np.uint8)
                terrain_pil = PILImage.fromarray(composited)

                if self.temp is not None:
                    terrain_pil.save(self.temp / "panorama_terrain.png")

        self.finish_progress(remove_task)

        context.add_panorama(output_key, Panorama(terrain_pil))
        return context

    def _extracted_object_mask(self, context: PipelineContext, pano_h: int, pano_w: int) -> np.ndarray | None:
        """Union of vegetation + non-terrain structure crop masks (from Object
        Segmentation/Classification/Typing, which run earlier specifically to
        feed this), pasted directly at each crop's own box position in panorama
        pixel space. See _FOREGROUND_VEGETATION_CATEGORIES and
        _FOREGROUND_STRUCTURE_CATEGORIES for the exact class list.

        Object Segmentation/Detection now run directly on the panorama (see
        config.yaml's `keys: input: panorama`), so metadata_{i}["box"] is already
        panorama-pixel-space -- no reprojection needed here any more (an earlier
        version reprojected from the hero photo's perspective space via
        util.panorama_projection.project_mask_to_pano, which needed intrinsics).

        Returns None if there's nothing to add (no objects, or no crop classified
        into one of the unioned categories), so callers can skip the union cheaply.
        """
        object_count = context.input_object(ContextKey.OBJECT_COUNT)
        if not object_count:
            return None

        mask = np.zeros((pano_h, pano_w), dtype=bool)
        found = False
        self._kept_far, self._kept_names = [], []
        depth = getattr(self, "_depth_for_mask", None) if self.config.keep_far_objects else None
        far_depth = small_depth = None
        if depth is not None:
            finite = depth[np.isfinite(depth)]
            if finite.size:
                far_depth = self.config.far_depth_fraction * float(finite.max())
                if 0.0 < self.config.keep_small_fraction < self.config.far_depth_fraction:
                    small_depth = self.config.keep_small_fraction * float(finite.max())
        # A fragment Object Labeling folded into a named landmark goes with that landmark --
        # when the landmark is still in the inventory. The Palace of Fine Arts rotunda was
        # labelled on its arch opening, sixteen fragments were folded into that, Inventory
        # Review dropped the arch as a part of a rotunda no box covered, and the fragments
        # were removed all the same: the photograph's subject painted out to sky with
        # nothing standing in its place. A fragment whose landmark is gone stays in the plate.
        carriers = []
        for idx in range(object_count):
            m = context.input_object(f"metadata_{idx}") or {}
            # A structure still in the inventory: one of the landmark's name, or one whose
            # box holds the fragment (a tree in front of the building does not carry it).
            if m.get("part_of") or not m.get("box") or m.get("class") not in _FOREGROUND_STRUCTURE_CATEGORIES:
                continue
            carriers.append((str(m.get("name") or ""), [float(v) for v in m["box"]]))

        def orphan(metadata: dict) -> bool:
            part_of = metadata.get("part_of")
            # Only the named-landmark fold (labeling: part_of is the landmark's own name);
            # a person folded into the boat carrying them is removed with or without it.
            if not isinstance(part_of, str) or part_of != metadata.get("name") or not metadata.get("box"):
                return False
            x, y, w, h = (float(v) for v in metadata["box"])
            cx, cy = x + w / 2.0, y + h / 2.0
            for name, (bx, by, bw, bh) in carriers:
                # of its name and beside it (the same phrase may label something elsewhere
                # in the panorama), or any structure whose box holds it
                if name == part_of and bx - bw <= cx <= bx + 2.0 * bw and by - bh <= cy <= by + 2.0 * bh:
                    return False
                if bx <= cx <= bx + bw and by <= cy <= by + bh and bw * bh >= 2.0 * w * h:
                    return False
            return True

        self._orphans = []
        for idx in range(object_count):
            metadata = context.input_object(f"metadata_{idx}") or {}
            object_class = metadata.get("class")
            if metadata.get("part_of") and orphan(metadata):
                self._orphans.append(str(metadata.get("part_of")))
                continue
            landform_box = metadata.get("box") if object_class in _FOREGROUND_LANDFORM_CATEGORIES else None
            tall_landform = bool(
                landform_box and self.config.landform_min_height_deg > 0
                and float(landform_box[3]) * 180.0 / pano_h >= self.config.landform_min_height_deg)
            # Marked by Inventory Review: a class the scene does without (people).
            erase = bool(metadata.get("erase"))
            if (
                not tall_landform
                and not erase
                and object_class not in _FOREGROUND_VEGETATION_CATEGORIES
                and object_class not in _FOREGROUND_STRUCTURE_CATEGORIES
                and object_class not in _FOREGROUND_RIGID_CATEGORIES
                # Folded into a carrier or a named landmark by Object Labeling
                # (the crowd aboard a boat, a fragment of the tower): it goes
                # with the object it is part of.
                and not metadata.get("part_of")
            ):
                continue

            box = metadata.get("box")
            crop = context.input_image(f"crop_{idx}")
            if not box or crop is None or crop.image.mode != "RGBA":
                continue

            crop_mask = np.array(crop.image.getchannel("A")) > 127
            x, y, w, h = (int(round(v)) for v in box)
            ch, cw = crop_mask.shape
            y0, y1 = max(0, y), min(pano_h, y + ch)
            if y1 <= y0:
                continue
            # Columns wrapped modulo pano_w: a crop whose box straddles the
            # panorama's own left/right seam (rare -- only an object too large
            # for any tile-merge candidate to land on the non-wrapping side,
            # see util/instance_merge.py) still pastes into the right place.
            cols = (x + np.arange(cw)) % pano_w
            rows = np.arange(y0, y1)
            # What the scene graph's to-do sent here to be built is built: left in the plate
            # as backdrop it is skipped again by Scene Generation.
            if far_depth is not None and not erase and not metadata.get("graph_todo"):
                dh, dw = depth.shape
                ry, rx = np.nonzero(crop_mask[y0 - y: y1 - y, :])
                if ry.size:
                    d = depth[(rows[ry] * dh) // pano_h, (cols[rx] * dw) // pano_w]
                    d = d[np.isfinite(d)]
                    # Not a rock: left in the plate it is a bump in the height
                    # map and a flat picture of itself on the water.
                    small = (small_depth is not None and h * 180.0 / pano_h < self.config.keep_small_max_deg
                             and object_class not in _FOREGROUND_LANDFORM_CATEGORIES
                             and object_class not in self.config.keep_small_exempt_classes)
                    if d.size and float(np.median(d)) >= (small_depth if small else far_depth):
                        self._kept_far.append(idx)
                        self._kept_names.append(str(metadata.get("name") or object_class))
                        continue
            mask[np.ix_(rows, cols)] |= crop_mask[y0 - y: y1 - y, :]
            found = True

        return mask if found else None

    def has_expected_output(self, context: PipelineContext) -> bool:
        _, _, output_key = self._resolved_keys()
        return context.panorama(output_key) is not None

    def model_names(self) -> list[str]:
        names = InPainting.model_names(type=InPaintingType.OBJECTCLEAR)
        if self.config.supersample_result:
            names = names + ImageSupersampling.model_names()
        return names

    def clean_up(self):
        if self._objectclear is not None:
            self._objectclear.close()
            self._objectclear = None
        if self._samp is not None:
            self._samp.close()
            self._samp = None
        super().clean_up()
