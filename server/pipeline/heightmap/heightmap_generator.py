import json
import warnings
import numpy as np
import PIL.Image
from pathlib import Path
from scipy.ndimage import binary_closing, distance_transform_edt, gaussian_filter, generate_binary_structure, label, maximum_filter, median_filter, minimum_filter, uniform_filter, zoom
from typing import Optional
from util.depth_utils import Depth
from util.panorama_utils import Panorama
from util.projection_utils import (
    ground_projection_certainty,
    inverse_map_panorama_to_grid,
    nearest_sample_grid,
)
from util.terrain_noise_utils import diffuse_heightmap
from scene.camera import CameraIntrinsics
from pipeline.panorama_segmentation.panorama_region_result import RegionType

# Integer indices of region types that produce reliable ground-plane depth.
_VALID_REGION_INDICES = np.array(
    [rt for rt in RegionType if rt.height_valid], dtype=np.int32
)


class HeightMapGenerator:
    @staticmethod
    def generate(
        depth: Depth,
        intrinsics: Optional[CameraIntrinsics],
        grid_size_meters: float = 100.0,
        grid_resolution: int = 4096,
        ground_y_max: float = -0.5,
        use_equirectangular: bool = False,
        smooth_sigma: float = 0.0,
        camera_height_meters: float = 1.0,
        sky_mask: Optional[np.ndarray] = None,
        flood_fill: bool = True,
        flood_fill_max_step: float = 1.5,
        label_smooth_sigma: float = 1.5,
        panorama_depth: Optional[Depth] = None,
        region_type_mask: Optional[np.ndarray] = None,
        region_ambiguous_mask: Optional[np.ndarray] = None,
        reclaimed_certainty_factor: float = 0.5,
        nadir_exclusion_radius: float = 0.0,
        nadir_ramp_width: float = 5.0,
        far_exclusion_radius: Optional[float] = None,
        flat_zone_certainty: float = 0.15,
        certainty_falloff_meters: float = 20.0,
        elevation_distortion_power: float = 1.0,
        min_forward_samples: int = 4,
        fill_boundary_falloff_cells: float = 6.0,
        min_component_area_fraction: float = 0.001,
        despike_threshold_m: float = 0.3,
        despike_window: int = 5,
        despike_reference_distance_m: float = 10.0,
        despike_dense_threshold_scale: float = 2.5,
        despike_dense_min_real_support: float = 0.6,
        pinnacle_threshold_m: float = 1.0,
        pinnacle_window: int = 31,
        wall_relief_m: float = 4.0,
        wall_rock_fraction: float = 0.5,
        wall_min_distance_m: float = 10.0,
        wall_shoulder_factor: float = 2.0,
        wall_shoulder_min_m: float = 6.0,
        wall_shoulder_max_m: float = 30.0,
        wall_bin_m: float = 2.0,
        densify_radius_m: float = 0.6,
        densify_min_samples: int = 3,
        densify_min_distance_m: float = 20.0,
        densify_far_fraction: float = 0.5,
        wall_far_fraction: float = 0.33,
        wall_max_distance_m: float = 0.0,
        wall_photo_u_range: Optional[tuple] = None,
        wall_photo_margin_deg: float = 15.0,
        far_start_m: Optional[float] = None,
        region_closing_iterations: int = 2,
        single_sample_blur_sigma: float = 1.5,
        debug_dir: Optional[Path] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Project ground points from a depth map onto a top-down height grid.

        Returns (height_array, certainty_array, cell_relief_array, cell_slope_array,
        true_observed_array, component_id_array, pano_uv_u_array, pano_uv_v_array,
        real_sample_mask_array). The first four are (grid_resolution, grid_resolution)
        float32; true_observed_array and real_sample_mask_array are bool;
        component_id_array is int32. certainty is in [0, 1]:
        sin²(depression_angle) for cells with any direct observation (primary or
        panorama depth), 0 for pure interpolation -- but it decays with distance and
        is nonzero even on the synthetic flat-ground-prior cells, so it is a "how
        much do we trust this" signal, not a "is this a real point" signal.
        true_observed_array is that latter signal: True only for cells with a
        genuine direct measurement (primary projection, dense forward-projected
        stats, or panorama fill), independent of distance-based certainty decay and
        excluding both the flat-ground prior and interpolated fill -- including the
        nadir disc's ramp band, which real_sample_mask_array does not exclude.
        real_sample_mask_array is true_observed_array as it stood before that ramp
        band was folded into the flat-ground prior: still True for a ramp-band cell,
        since it did come from a genuine sample even though it's not trusted enough
        to pin as elevation ground truth. Use true_observed_array to decide "should
        this be treated as elevation ground truth" (hard-pinning/restoring in Terrain
        Reconstruction and Terrain Noise Refinement); use real_sample_mask_array to
        decide "does this cell have a real, trustworthy cached panorama UV" (the
        nadir ramp band's cached UV is still good even though its height isn't).
        component_id_array
        labels which connected walkable-ground component each cell belongs to (see
        _label_ground_components): 0 = none/interpolated gap, 1 = the largest
        component (the base terrain), 2, 3, ... = smaller components ranked by size
        -- a separate landmass, an isolated rock formation across water, anything
        genuinely disconnected from the base terrain by a real discontinuity, kept
        as real geometry rather than discarded. Downstream stages route non-primary
        components to their own separate mesh instead of folding them into the base
        terrain. cell_relief is the raw Y range
        (max - min, in metres) among all depth samples that landed in that one grid
        cell before being collapsed to their mean -- evidence of real vertical
        structure (e.g. a cliff face narrower than one grid cell) that survives only
        here, since it is destroyed by the very next step (averaging) and therefore
        invisible to any gradient computed on the output height map. cell_slope is
        the surface tilt (degrees from horizontal, 0-90) measured directly from a
        local least-squares plane fit through the raw points in that cell -- a
        direct 3-D orientation measurement rather than a proxy inferred from either
        a 2-D height gradient or the scalar Y range.

        In pinhole mode, every depth pixel is forward-projected and binned, so
        cell_relief is populated everywhere multiple samples land in one cell;
        cell_slope is not computed in pinhole mode (out of scope for this change)
        and is all zeros. In equirectangular mode, the primary projection
        (inverse_map_panorama_to_grid) takes a single inverse-mapped sample per
        cell -- necessary far from the camera, where one panorama pixel covers a
        huge ground area and forward projection would leave most cells empty --
        so on its own it has no intra-cell distribution to measure. Near the
        camera the opposite is true: many panorama pixels legitimately land in one
        fine grid cell. _forward_project_cell_stats recovers that near-field
        density via true forward projection, and wherever a cell collects
        min_forward_samples or more independent points its mean/relief/slope
        override the single-sample result; elsewhere the inverse-mapped value
        stands as before.

        camera_height_meters: assumed height of the camera above the ground plane
                              (used to derive the Y floor filter and flood-fill seed).
        ground_y_max: upper Y bound in camera space; points with Y <= this are ground
                      candidates (e.g. -0.5 = at least 0.5 m below camera). Only
                      enforced where region_type_mask is unavailable -- a real
                      slope, hill, or cliff can genuinely rise above the camera's
                      own eye level (someone standing partway up a mountain still
                      looks at more mountain going up), so wherever a pixel is
                      semantically classified as ground-valid (see
                      RegionType.ground_valid), that classification alone is
                      trusted and this ceiling is skipped for it. Without a region
                      mask there's no way to distinguish real elevated terrain from
                      a depth-model sky/artifact glitch, so the ceiling still
                      applies as a fallback guard in that case.
        sky_mask: optional bool (H, W) array from the depth model where True = sky.
                  Sky pixels are excluded before projection, preventing the horizon
                  artefacts that come from sky pixels being assigned far depth values.
        region_ambiguous_mask: equirectangular mode only. Optional bool (h, w) panorama-
                  space array (see ContextKey.PANORAMA_REGION_AMBIGUOUS_MASK) marking
                  pixels PanoramaRegionStage resolved from an uncorroborated ambiguous
                  label (e.g. ADE20K's "wall" firing on a sunlit cliff face, with no
                  independent unambiguous built evidence anywhere else in the panorama)
                  to a ground-valid runner-up type. region_type_mask already reflects
                  that resolution -- the same gating logic passes these cells through
                  unchanged -- so this mask's only effect is on certainty (see
                  reclaimed_certainty_factor / _build_certainty): these cells came from
                  an inference, not a direct classification, and the solver should trust
                  them a bit less. None disables (no cells get the reduced factor).
        reclaimed_certainty_factor: multiplier applied to certainty for cells flagged by
                  region_ambiguous_mask. Fixed rather than scaled by the (distrusted)
                  original label's own confidence -- a confidently-wrong original call
                  should not suppress the reclaim.
        flood_fill: if True, label connected walkable-ground components (see
                    _label_ground_components) and keep every one large enough to
                    qualify, instead of every cell in the grid; stops at height
                    discontinuities and empty cells (sky gaps).
        flood_fill_max_step: maximum Y change (metres) between adjacent cells allowed
                             within one component; larger steps are treated as walls.
        min_component_area_fraction: components smaller than this fraction of the
                             grid are folded into the interpolated-gap fallback
                             instead of kept as their own component.
        label_smooth_sigma: Gaussian sigma (grid cells) for a NaN-aware smoothed
                             copy used only to decide flood-fill connectivity (see
                             _label_ground_components) -- absorbs depth-model noise
                             that would otherwise spuriously sever a small patch
                             from a larger formation it should belong to, without
                             altering the actual returned height values. 0 disables.
        grid_size_meters: side length of the square grid; both X and Z span ±half.
        use_equirectangular: treat depth as equirectangular (radial distances); otherwise
                             use pinhole unprojection via intrinsics.
        panorama_depth: optional 360° equirectangular depth map (radial metres). After
                        the primary depth is projected and flood-filled, any still-empty
                        grid cells are filled from this source before interpolation.
        nadir_exclusion_radius: when use_equirectangular=True, ground pixels whose
                                horizontal distance from the camera is less than this
                                value (metres) are discarded.  Equirectangular depth
                                models are unreliable near the nadir (bottom of the
                                panorama), where distortion peaks; those bad estimates
                                project directly under the camera and generate a deep
                                bowl.  The excluded cells are later filled by
                                interpolation from the surrounding reliable ring.
        far_exclusion_radius: when use_equirectangular=True, the mirror image of
                                nadir_exclusion_radius at the opposite end of the
                                range. The single-ray inverse mapping assumes flat
                                ground and computes phi_grid = -arctan(camera_height
                                / r); as r grows, phi_grid -> 0, so Y = sampled_depth
                                * sin(phi_grid) crushes any real elevation signal
                                toward a coincidentally-plausible near-zero height
                                regardless of the real depth value -- the same
                                fundamental instability as the nadir case, just
                                suppressing height information instead of amplifying
                                depth-model noise into it. Beyond this radius (metres),
                                a cell backed only by that single ray (no genuine
                                forward-projected sample -- see "any real forward-
                                projected sample" below, which is exempt since it's a
                                real 3-D unprojection, not the flat-ground guess) stops
                                counting as true_observed: it keeps its computed height
                                and certainty (certainty already decays continuously
                                with r and needs no special-casing here) as a
                                reasonable placeholder, but Terrain Reconstruction and
                                Terrain Noise Refinement no longer hard-pin/restore it
                                as elevation ground truth, leaving the harmonic solve
                                free to shape that cell from real neighbours and ridge-
                                chain anchors instead. None disables (no far exclusion,
                                matching prior behaviour).
        certainty_falloff_meters: distance at which observed-ground certainty decays
                                  to 0.5 (see util.projection_utils.ground_projection_certainty).
                                  This is a depth-model-trust radius, not the physical
                                  camera height — using camera height here (as before)
                                  collapses certainty within a couple of metres, well
                                  under any usable confidence_threshold downstream.
        elevation_distortion_power: exponent on cos(phi) (phi = true camera-relative
                                  elevation angle to each observed cell), multiplied
                                  into certainty. This is the standard equirectangular
                                  areal-distortion factor: 1 at the horizon ("straight
                                  ahead", least warped), falling to 0 at the top/bottom
                                  of the source panorama (looking straight up or down,
                                  where equirectangular stretching -- and therefore raw
                                  depth-estimate reliability -- is worst). Independent
                                  of certainty_falloff_meters: that captures how much a
                                  depth error amplifies into ground-position error at
                                  grazing incidence; this captures source-image
                                  reliability by row, regardless of ground distance.
                                  0 disables (cos^0 == 1, neutral). See _build_certainty.
        min_forward_samples: equirectangular mode only. Minimum number of independent
                            forward-projected panorama pixels that must land in a grid
                            cell before its single inverse-mapped sample is overridden
                            by real per-cell statistics (mean/relief/slope). Below this,
                            a plane fit is either impossible (<3 points) or too noisy to
                            trust over the existing inverse-mapped value.
        fill_boundary_falloff_cells: see _interpolate — how many cells (at each
                            octave's own resolution) beyond a real observation the
                            synthetic fill's injected noise needs before reaching full
                            amplitude. Cells nearer a real observation than this stay
                            close to its diffused trend instead of drifting via noise.
        despike_threshold_m: equirectangular mode only. A cell whose height
                            differs from its own despike_window-sized
                            neighbourhood median by more than this (scaled by
                            despike_dense_threshold_scale for dense_mask/
                            any_forward_mask cells) is replaced by that median.
                            Applies to every real cell, not just the flat-ground-
                            assumed single ray -- see _despike_cells for why a
                            multi-sample mean can still need this. 0 disables.
                            Also reused, unscaled, as
                            _forward_project_cell_stats' outlier_threshold_m --
                            the analogous per-*point* outlier rejection during a
                            dense cell's own mean/relief/slope pooling, a
                            different mechanism (within one cell's raw samples,
                            not across neighbouring cells) that this despike
                            pass doesn't replace.
        despike_window: odd cell-window size for the local median used above.
        despike_reference_distance_m: equirectangular mode only. Per-pixel depth-
                            model noise grows with sampled radial range, and is
                            further amplified for elevated/steep rays via
                            Y = depth * sin(phi) -- a single fixed
                            despike_threshold_m tuned for near, roughly-flat
                            ground under-catches real noise on longer, steeper
                            rays. The effective threshold shrinks below
                            despike_threshold_m (never grows past it) for cells
                            sampled beyond this distance, scaled by
                            despike_reference_distance_m / sampled_depth. See
                            _despike_cells.
        despike_dense_threshold_scale: extra multiplier (>= 1.0) on the
                            effective despike threshold for dense_mask/
                            any_forward_mask cells only -- they're already
                            averaged over multiple forward-projected samples, so
                            genuine sensor noise should mostly have cancelled;
                            a bigger deviation is required to flag one as a
                            spike than a single-ray cell needs. See
                            _despike_cells.
        despike_dense_min_real_support: minimum fraction (0-1) of real (non-
                            interpolated) cells required within a dense_mask/
                            any_forward_mask cell's own despike_window before it
                            can be flagged at all -- protects a real, sparsely-
                            surrounded sample (e.g. an isolated distant ridge
                            point) from being judged against a mostly-fabricated
                            local median and flattened. 0 disables this
                            safeguard (not recommended once dense/forward cells
                            are despike candidates). See _despike_cells.
        region_closing_iterations: equirectangular mode only. Binary closing
                            iterations applied to the ground-valid classification
                            (see _ground_valid_mask) before it gates which pixels
                            count as ground. Per-pixel semantic segmentation is
                            noisy right at class boundaries; closing removes
                            single-pixel holes/islands that would otherwise show
                            up as salt-and-pepper speckle in both the observed
                            mask and the height values sampled from it. 0 disables.
        single_sample_blur_sigma: equirectangular mode only. Gaussian sigma (in
                            grid cells) for a partial blur applied only to
                            single-inverse-mapped-sample cells (not backed by
                            _forward_project_cell_stats' dense_mask), blended in
                            per-cell by (1 - certainty) -- confident single-sample
                            cells stay close to their raw value, poorly-
                            conditioned ones (see elevation_distortion_power) lean
                            further toward the local average. Dense cells are
                            never touched: they already average multiple real
                            samples, so there's no single-ray noise to correct.
                            Targets pervasive per-pixel depth-model dither that
                            despiking's outlier test can't catch (neighbouring
                            single-sample cells usually carry similar-magnitude
                            noise, so no individual cell stands out from a clean
                            local median). 0 disables.
        """
        d = depth.depth.astype(np.float32)
        h, w = d.shape
        half = grid_size_meters / 2.0
        ground_y_min = -(camera_height_meters + 5.0)
        # Grid-space cells whose ground validity came from an uncorroborated-
        # ambiguous-label reclaim (see region_ambiguous_mask docstring above) --
        # only ever populated in the equirectangular path below; None elsewhere,
        # which _build_certainty treats as "no reclaimed cells".
        reclaimed_grid = None

        if use_equirectangular:
            # Inverse mapping: for each grid cell, look up the panorama pixel that
            # would observe a ground point there, then sample depth directly.
            # Every cell gets exactly one clean lookup, avoiding the spatial stretching
            # that plagues forward projection near the horizon.
            d_masked = d.copy()
            if sky_mask is not None and sky_mask.shape == d.shape:
                d_masked[sky_mask] = np.nan

            sampled_depth, pano_u, pano_v, X_grid, Z_grid = inverse_map_panorama_to_grid(
                Depth(d_masked), grid_size_meters, grid_resolution, camera_height_meters
            )
            r_grid = np.sqrt(
                X_grid.astype(np.float64) ** 2 + Z_grid.astype(np.float64) ** 2
            ).astype(np.float32)
            phi_grid = -np.arctan2(camera_height_meters, np.maximum(r_grid, 1e-6)).astype(np.float32)
            Y_grid = (sampled_depth * np.sin(phi_grid)).astype(np.float32)

            region_valid = None
            if region_type_mask is not None:
                ground_valid_pano = HeightMapGenerator._ground_valid_mask(
                    region_type_mask, d.shape, closing_iterations=region_closing_iterations
                )
                region_valid = nearest_sample_grid(
                    ground_valid_pano.astype(np.uint8), pano_u, pano_v
                ).astype(bool)

            # Same resample as region_valid above, for cells whose ground validity
            # came from an uncorroborated-ambiguous-label reclaim rather than a
            # direct classification (see region_ambiguous_mask docstring) -- used
            # below to scale certainty down for exactly those cells, regardless of
            # which sub-path (primary single-sample or dense forward-projected)
            # ends up producing the cell's final height.
            if region_ambiguous_mask is not None and region_ambiguous_mask.shape == d.shape:
                reclaimed_grid = nearest_sample_grid(
                    region_ambiguous_mask.astype(np.uint8), pano_u, pano_v
                ).astype(bool)

            valid = np.isfinite(sampled_depth) & (sampled_depth > 0) & (Y_grid >= ground_y_min)
            if region_valid is not None:
                # A semantically-classified ground/terrain pixel (mountain, hill,
                # cliff, trail, ...) can legitimately sit above the camera's own eye
                # level -- someone standing partway up a slope still looks at more
                # slope going up. ground_y_max below is only a fallback sky/artifact
                # guard for when there's no classification to trust instead.
                valid &= region_valid
            else:
                valid &= Y_grid <= ground_y_max
            if sky_mask is not None and sky_mask.shape == d.shape:
                valid &= ~nearest_sample_grid(sky_mask.astype(np.uint8), pano_u, pano_v).astype(bool)
            if nadir_exclusion_radius > 0:
                valid &= r_grid >= nadir_exclusion_radius

            if not np.any(valid):
                zeros = np.zeros((grid_resolution, grid_resolution), dtype=np.float32)
                return zeros, zeros.copy(), zeros.copy(), zeros.copy(), np.zeros((grid_resolution, grid_resolution), dtype=bool)

            height_map = np.full((grid_resolution, grid_resolution), np.nan, dtype=np.float32)
            height_map[valid] = Y_grid[valid]
            # Single inverse-mapped sample per cell -- no intra-cell distribution to measure
            # on its own; overridden below wherever forward projection finds enough real
            # samples in the same cell.
            cell_relief = np.zeros((grid_resolution, grid_resolution), dtype=np.float32)

            dense_mask, fwd_mean_y, fwd_relief, fwd_slope_deg, any_forward_mask, fwd_crest, fwd_raw_relief, fwd_coarse_mean, fwd_rock_frac = (
                HeightMapGenerator._forward_project_cell_stats(
                    d, sky_mask, region_type_mask, grid_size_meters, grid_resolution,
                    ground_y_max, ground_y_min, nadir_exclusion_radius, min_forward_samples,
                    region_closing_iterations, outlier_threshold_m=despike_threshold_m,
                    coarse_bin_cells=max(1, int(round(wall_bin_m / (grid_size_meters / grid_resolution)))),
                )
            )
            if dense_mask.any():
                height_map[dense_mask] = fwd_mean_y[dense_mask]
                cell_relief[dense_mask] = fwd_relief[dense_mask]
            cell_slope_deg = fwd_slope_deg

            # The primary single-sample ray always assumes its target lies on a
            # flat ground plane at the camera's own height (phi_grid <= 0
            # identically), so Y_grid can never represent a point above camera
            # height even when the real surface there does -- it's a correct
            # position along *some* fixed downward ray, just not necessarily the
            # one that would actually reach whatever is really at this cell's
            # (X, Z). Any real forward-projected sample -- dense or not -- is a
            # genuine unprojection using that pixel's own true ray angle, so it's
            # always at least as correctly positioned/signed as the primary ray's
            # flat-ground guess (an earlier version of this tried to gate this on
            # a flat-ground depth-consistency check first; real outdoor terrain
            # routinely isn't flat -- rolling meadow, a slope, a distant ridge --
            # so that consistency check fired on the majority of ordinary cells
            # and collapsed coverage. Real forward-projected data is simply
            # always preferred instead, unconditionally, whenever it exists).
            #
            # NOT additionally gated on `valid`: valid is the *primary ray's own*
            # verdict (sampled at the flat-ground-assumed pixel, a different pixel
            # than the one any real forward sample actually came from), so ANDing
            # it in here re-imposes exactly the flat-ground assumption this
            # override exists to bypass. Concretely, for a real point well above
            # eye level (a mountain slope tens of metres up), the flat-ground
            # assumed ray for that same (X, Z) typically samples sky or fails
            # ground_y_max well before reaching that real elevation, so `valid`
            # is false there almost by construction -- gating on it silently
            # discarded the large majority of real forward-projected mountain/
            # slope samples (observed on one capture: ~167k cells at 50-90 m with
            # a real ground-valid sample averaging +24 m of elevation, of which
            # under 0.4% made it into the final height map; four in five of those
            # cells fell through to pure synthetic interpolation with no real
            # signal at all) instead of using the perfectly good real data they
            # already had.
            if any_forward_mask.any():
                use_weak = ~dense_mask & any_forward_mask
                height_map[use_weak] = fwd_mean_y[use_weak]
                cell_relief[use_weak] = fwd_relief[use_weak]

            # The depth is trusted for stand-up detail only well inside its far
            # start: Mount Rainier's far start is 80 m and the mountain -- really
            # kilometres away -- is compressed into 30-80 m, where keeping its
            # sparse samples raised a snow-textured slab across the meadow. Shark
            # Fin (far start 1152 m) and Paris (371 m) keep their whole grid.
            far_known = float(far_start_m) if far_start_m else (float(far_exclusion_radius) if far_exclusion_radius else half * 2.0)
            densify_limit = min(half, densify_far_fraction * far_known) if densify_far_fraction > 0 else half
            wall_limit = min(half, wall_far_fraction * far_known) if wall_far_fraction > 0 else half
            # The wall rule stays inside the depth's trusted radius whatever the
            # far start: let out to 200 m on Shark Fin it raised 176k shoulder
            # cells and boxed the sea stack into a flat-topped block with needle
            # spikes nearer in. The 45 m ceiling is where the viewer's own cliff
            # edge lives; distant cliffs are left to the depth as it is.
            if wall_max_distance_m and wall_max_distance_m > 0:
                wall_limit = min(wall_limit, float(wall_max_distance_m))
            # Densify the far field. Beyond ~20 m one panorama pixel covers several
            # cells (at 80 m a sample every 240 cm2 against 24 cm2 cells), so real
            # forward-projected samples sit one cell in ten, each surrounded by the
            # single-ray flat-ground guess, and the component test below -- 8-
            # connectivity on cells -- never joins them: every far slope was
            # discarded as a scatter of one-cell components and refilled from the
            # flat-plane lookup (Shark Fin's headlands at 80-100 m, 2-17 m above the
            # camera in the panorama, came out at sea level; Rainier's slopes needed
            # the ridge chains to exist at all). Each cell within densify_radius_m
            # of at least densify_min_samples real samples takes their mean instead
            # of the flat-ground guess; those cells count as observed. Near the
            # camera the samples are dense and the flat-ground single ray is close
            # to right, so nothing changes inside densify_min_distance_m.
            densified_mask = np.zeros((grid_resolution, grid_resolution), dtype=bool)
            if densify_radius_m > 0 and any_forward_mask.any():
                cell_m_d = grid_size_meters / grid_resolution
                k = max(3, int(round(densify_radius_m / cell_m_d)) | 1)
                w_f = any_forward_mask.astype(np.float32)
                num = uniform_filter(np.where(any_forward_mask, height_map, 0.0).astype(np.float32), size=k, mode="constant")
                den = uniform_filter(w_f, size=k, mode="constant")
                cnt = den * float(k * k)
                densified_mask = (
                    ~any_forward_mask & (cnt >= float(densify_min_samples) - 0.5)
                    & (r_grid > densify_min_distance_m)
                    & (r_grid < densify_limit)
                )
                if densified_mask.any():
                    with np.errstate(invalid="ignore", divide="ignore"):
                        local = num / np.maximum(den, 1e-9)
                    height_map[densified_mask] = local[densified_mask]
                    cell_relief[densified_mask] = 0.0
                    cell_slope_deg[densified_mask] = 0.0
                    HeightMapGenerator._last_densify_report = (
                        int(densified_mask.sum()), int(any_forward_mask.sum()), k * cell_m_d,
                    )

            if despike_threshold_m > 0:
                # dense_mask/any_forward_mask cells are candidates too, not just the
                # single-ray fallback: on this pipeline's own captures, forward-
                # projected cells within ~20 m of the camera measure 200-400x
                # rougher than cells further out, and none of that ever reached a
                # despike check before -- dense_mask was excluded outright on the
                # theory that a multi-sample mean doesn't need it, but a mixed-pixel
                # cell straddling a real depth discontinuity can still average out
                # to something that disagrees sharply with its neighbours. The two
                # strict_* safeguards below exist specifically so this doesn't
                # regress the reason dense/forward cells were excluded in the first
                # place: a real, sparsely-surrounded feature (a distant ridge point
                # with mostly empty/interpolated neighbours) must not get flattened
                # back toward a mostly-synthetic local median. See _despike_cells.
                height_map, spike_mask = HeightMapGenerator._despike_cells(
                    height_map, strict_mask=dense_mask | any_forward_mask | densified_mask,
                    threshold_m=despike_threshold_m, window=despike_window,
                    distance_m=sampled_depth, reference_distance_m=despike_reference_distance_m,
                    strict_threshold_scale=despike_dense_threshold_scale,
                    strict_min_real_support=despike_dense_min_real_support,
                )
                if spike_mask.any():
                    cell_relief[spike_mask] = 0.0
                    cell_slope_deg[spike_mask] = 0.0

            if pinnacle_threshold_m > 0 and pinnacle_window > 1:
                # Tall narrow features are not terrain. The despike above catches
                # single-cell outliers; a tree trunk and its lower canopy at 10-20 m
                # land as a cluster of cells 2-3 m above the meadow and a metre
                # across, which a 5-cell median accepts as a coherent step and the
                # solve then pins as a rock pinnacle. A grey-scale opening with a
                # pinnacle_window-wide footprint removes anything narrower than the
                # window; where it lowers a cell by more than pinnacle_threshold_m,
                # the opened (ground) height replaces the measurement.
                height_map, pinnacle_mask = HeightMapGenerator._flatten_pinnacles(
                    height_map, pinnacle_threshold_m, pinnacle_window,
                )
                if pinnacle_mask.any():
                    cell_relief[pinnacle_mask] = 0.0
                    cell_slope_deg[pinnacle_mask] = 0.0
                    if debug_dir is not None:
                        PIL.Image.fromarray((spike_mask * 255).astype(np.uint8), "L").save(
                            debug_dir / "heightmap_despiked_cells.png"
                        )

            # Walls: a cliff face seen side-on. Every filter above is written for
            # a surface the viewer could walk on, and a vertical face fails all of
            # them -- its samples span metres inside one cell (the within-cell
            # outlier test keeps a 0.3 m slice of them), the slice disagrees with
            # its neighbours (despike), the surviving crest is one or two cells
            # wide (pinnacle), and the walkability test below severs it. Shark
            # Fin's headlands measured 9-21 m above the camera in the panorama and
            # came out at sea level in every map. A cell whose RAW forward samples
            # span wall_relief_m or more, nearer than the depth's reliable range,
            # takes the top of that span as its height: the terrain surface at a
            # cliff's (x, z) is its crest, the face hangs below it. The land behind
            # a crest is not lower than the crest (that is what makes it a cliff),
            # so a shoulder of wall_shoulder_factor x the relief (clamped to
            # wall_shoulder_min_m..wall_shoulder_max_m) along the ray away from
            # the camera is raised to the crest too; both are kept through the
            # component test and the blur as the measured geometry they are.
            wall_mask = np.zeros((grid_resolution, grid_resolution), dtype=bool)
            if wall_relief_m > 0 and any_forward_mask.any():
                cell_m_w = grid_size_meters / grid_resolution
                reliable = wall_limit
                wall = (
                    any_forward_mask
                    & (fwd_raw_relief >= wall_relief_m)
                    & (r_grid >= wall_min_distance_m) & (r_grid <= reliable)
                    & np.isfinite(height_map)
                    & (fwd_crest > height_map + 0.5 * wall_relief_m)
                    & (fwd_rock_frac >= wall_rock_fraction)
                )
                # Only where the photograph (or just past its edge) shows the face. Behind the viewer the panorama
                # is generated and its crags are the generator's: an invented dark crag behind an Iceland slope rose
                # as a 58 m wall 14 m behind the camera. There the depth's own heights stand, unraised.
                if wall_photo_u_range is not None and wall.any():
                    cell_m_p = grid_size_meters / grid_resolution
                    ax_p = (np.arange(grid_resolution) + 0.5) * cell_m_p - half
                    zz_p, xx_p = np.meshgrid(ax_p, ax_p, indexing="ij")
                    u_cell = (np.arctan2(xx_p, zz_p) + np.pi) / (2 * np.pi)
                    u0p, u1p = float(wall_photo_u_range[0]), float(wall_photo_u_range[1])
                    m_u = float(wall_photo_margin_deg) / 360.0
                    mid, hw = 0.5 * (u0p + u1p), 0.5 * (u1p - u0p) + m_u
                    du = np.abs((u_cell - mid + 0.5) % 1.0 - 0.5)
                    outside = wall & (du > hw)
                    HeightMapGenerator._last_wall_unseen = int(outside.sum())
                    wall &= ~outside
                if wall.any():
                    zi_w, xi_w = np.nonzero(wall)
                    cx = (xi_w + 0.5) * cell_m_w - half
                    cz = (zi_w + 0.5) * cell_m_w - half
                    rr = np.hypot(cx, cz).clip(1e-6)
                    ux, uz = cx / rr, cz / rr
                    relief_w = fwd_raw_relief[zi_w, xi_w].astype(np.float64)
                    crest_w = fwd_crest[zi_w, xi_w].astype(np.float64)
                    # Only a face that FACES the camera has land at crest height
                    # behind it. The viewer's own cliff edge is a wall too (Shark
                    # Fin: the drop from the clifftop to the beach at 16-45 m),
                    # and behind that one lies the beach. The sign of the coarse
                    # mean height along the ray tells them apart: rising away
                    # from the camera is a face seen from across.
                    def _coarse_at(dist_m):
                        px_ = cx + ux * dist_m
                        pz_ = cz + uz * dist_m
                        xi_ = np.clip(np.floor((px_ + half) / cell_m_w).astype(np.int64), 0, grid_resolution - 1)
                        zi_ = np.clip(np.floor((pz_ + half) / cell_m_w).astype(np.int64), 0, grid_resolution - 1)
                        v = fwd_coarse_mean[zi_, xi_]
                        return np.where(np.isfinite(v) & (v != 0.0), v, np.nan)
                    near_y, far_y = _coarse_at(-wall_bin_m), _coarse_at(wall_bin_m)
                    facing = np.isfinite(near_y) & np.isfinite(far_y) & (far_y > near_y + 0.25 * relief_w)
                    reach = np.where(facing, np.clip(wall_shoulder_factor * relief_w, wall_shoulder_min_m, wall_shoulder_max_m), 0.0)
                    step = 2.0 * cell_m_w
                    K = max(1, int(np.ceil(float(reach.max()) / step)))
                    steps = (np.arange(1, K + 1) * step)
                    canvas = np.full((grid_resolution, grid_resolution), -np.inf, dtype=np.float64)
                    # Chunked so a large wall does not materialise K x N points at once.
                    chunk = max(1, 4_000_000 // max(K, 1))
                    for a in range(0, len(zi_w), chunk):
                        b = a + chunk
                        px = cx[a:b, None] + ux[a:b, None] * steps[None, :]
                        pz = cz[a:b, None] + uz[a:b, None] * steps[None, :]
                        ok = steps[None, :] <= reach[a:b, None]
                        xi_s = np.floor((px + half) / cell_m_w).astype(np.int64)
                        zi_s = np.floor((pz + half) / cell_m_w).astype(np.int64)
                        ok &= (xi_s >= 0) & (xi_s < grid_resolution) & (zi_s >= 0) & (zi_s < grid_resolution)
                        cr = np.broadcast_to(crest_w[a:b, None], px.shape)
                        np.maximum.at(canvas, (zi_s[ok], xi_s[ok]), cr[ok])
                    shoulder = np.isfinite(canvas) & ~wall & (
                        np.isnan(height_map) | (height_map < canvas)
                    )
                    height_map[wall] = fwd_crest[wall]
                    cell_relief[wall] = fwd_raw_relief[wall]
                    height_map[shoulder] = canvas[shoulder].astype(np.float32)
                    cell_relief[shoulder] = 0.0
                    cell_slope_deg[shoulder] = 0.0
                    wall_mask = wall | shoulder
                    if debug_dir is not None:
                        PIL.Image.fromarray((wall_mask * 255).astype(np.uint8), "L").save(
                            debug_dir / "heightmap_wall_cells.png"
                        )
                    HeightMapGenerator._last_wall_report = (
                        int(wall.sum()), int(shoulder.sum()), int(facing.sum()),
                        float(np.percentile(relief_w, 50)), float(np.percentile(relief_w, 90)),
                        float(np.percentile(crest_w, 50)), float(np.percentile(crest_w, 90)),
                        float(rr.min()), float(rr.max()),
                    )

        else:
            wall_mask = np.zeros((grid_resolution, grid_resolution), dtype=bool)
            densified_mask = np.zeros((grid_resolution, grid_resolution), dtype=bool)
            if sky_mask is not None and sky_mask.shape == d.shape:
                d = d.copy()
                d[sky_mask] = np.nan

            cx = np.arange(w, dtype=np.float32)
            cy = np.arange(h, dtype=np.float32)
            cx, cy = np.meshgrid(cx, cy)
            X = (cx - intrinsics.px) * d / intrinsics.fx
            Y = -((cy - intrinsics.py) * d / intrinsics.fy)
            Z = d

            ground_mask = (
                (Y >= ground_y_min)
                & (np.abs(Z) <= half) & (np.abs(X) <= half)
                & np.isfinite(d)
            )
            if region_type_mask is not None:
                # See the equirectangular path above: classified ground/terrain is
                # allowed above the camera's own eye level; ground_y_max is only a
                # fallback guard for when there's no classification to trust instead.
                ground_mask &= HeightMapGenerator._ground_valid_mask(
                    region_type_mask, d.shape, closing_iterations=region_closing_iterations
                )
            else:
                ground_mask &= Y <= ground_y_max

            Xg, Yg, Zg = X[ground_mask], Y[ground_mask], Z[ground_mask]
            if len(Xg) == 0:
                zeros = np.zeros((grid_resolution, grid_resolution), dtype=np.float32)
                return zeros, zeros.copy(), zeros.copy(), zeros.copy(), np.zeros((grid_resolution, grid_resolution), dtype=bool)

            x_edges = np.linspace(-half, half, grid_resolution + 1)
            z_edges = np.linspace(-half, half, grid_resolution + 1)
            xi = np.digitize(Xg, x_edges) - 1
            zi = np.digitize(Zg, z_edges) - 1
            in_bounds = (
                (xi >= 0) & (xi < grid_resolution)
                & (zi >= 0) & (zi < grid_resolution)
            )
            xi, zi, Yg = xi[in_bounds], zi[in_bounds], Yg[in_bounds]

            height_sum = np.zeros((grid_resolution, grid_resolution), dtype=np.float64)
            height_cnt = np.zeros((grid_resolution, grid_resolution), dtype=np.int32)
            np.add.at(height_sum, (zi, xi), Yg)
            np.add.at(height_cnt, (zi, xi), 1)

            height_map = np.full((grid_resolution, grid_resolution), np.nan, dtype=np.float32)
            has_data = height_cnt > 0
            height_map[has_data] = (height_sum[has_data] / height_cnt[has_data]).astype(np.float32)

            # Intra-cell relief: the Y range spanned by every sample that landed in
            # this cell, captured *before* they get collapsed to the mean above. A
            # near-vertical face narrower than one grid cell puts many samples in
            # the same (x, z) column spanning a large Y range; averaging smears
            # that into one flat point, and no gradient computed on height_map
            # downstream can ever recover it. Cells with only one sample get 0
            # (nothing to measure a range from), same as truly flat ground.
            height_max = np.full((grid_resolution, grid_resolution), -np.inf, dtype=np.float64)
            height_min = np.full((grid_resolution, grid_resolution),  np.inf, dtype=np.float64)
            np.maximum.at(height_max, (zi, xi), Yg)
            np.minimum.at(height_min, (zi, xi), Yg)
            cell_relief = np.zeros((grid_resolution, grid_resolution), dtype=np.float32)
            cell_relief[has_data] = (height_max[has_data] - height_min[has_data]).astype(np.float32)
            # Plane-fit slope is only computed for the equirectangular path above.
            cell_slope_deg = np.zeros((grid_resolution, grid_resolution), dtype=np.float32)

        # Label connected walkable ground components (see _label_ground_components):
        # component 1 is the largest -- the base terrain -- component 2, 3, ... are
        # smaller components (a separate landmass, a rock formation across water,
        # anything genuinely disconnected from the base terrain by a real
        # discontinuity) kept as real geometry rather than discarded. Cells not in
        # any qualifying component are set to NaN and filled by _interpolate's
        # synthetic fill, same as the old single-component flood fill did for
        # everything outside its one kept component.
        if flood_fill:
            component_id = HeightMapGenerator._label_ground_components(
                height_map, flood_fill_max_step, min_component_area_fraction, label_smooth_sigma
            )
            accepted = component_id > 0
            if wall_mask.any() or densified_mask.any():
                # A crest and its shoulder are measured geometry (see the wall
                # rule above): the step at their edge is what the walkability test
                # exists to find, and it must not cost them their heights. They
                # join the component beside them -- the plateau behind a wall when
                # it qualified on its own, else the largest neighbour.
                orphan = (wall_mask | densified_mask) & ~accepted & np.isfinite(height_map)
                if orphan.any():
                    near_id = maximum_filter(component_id, size=7)
                    component_id[orphan] = np.where(near_id[orphan] > 0, near_id[orphan], 1)
                    accepted = component_id > 0
            height_map[~accepted] = np.nan
            cell_relief[~accepted] = 0.0
            cell_slope_deg[~accepted] = 0.0
        else:
            component_id = (~np.isnan(height_map)).astype(np.int32)

        # Fill remaining NaN cells from the panorama depth (360° coverage) before
        # falling back to pure interpolation. Only cells that are still empty after
        # the primary projection are touched, so rectilinear data always wins.
        if panorama_depth is not None:
            height_map = HeightMapGenerator._fill_from_panorama_depth(
                height_map=height_map,
                panorama_depth=panorama_depth,
                sky_mask=sky_mask,
                grid_size_meters=grid_size_meters,
                grid_resolution=grid_resolution,
                ground_y_max=ground_y_max,
                ground_y_min=ground_y_min,
                camera_height_meters=camera_height_meters,
                region_type_mask=region_type_mask,
                nadir_exclusion_radius=nadir_exclusion_radius,
                region_closing_iterations=region_closing_iterations,
            )

        # True observed mask: cells with a genuine direct measurement (primary
        # projection, dense forward-projected stats, or panorama fill) that survived
        # flood-fill -- captured before the synthetic flat-ground prior below
        # overwrites cells with a fabricated value, and before _interpolate fills
        # remaining gaps, so it never includes anything but real point-cloud data.
        # Unlike `certainty` (continuous, decays with distance and is nonzero even
        # on the synthetic flat-prior cells), this is what downstream stages should
        # use to decide "is this a real point" rather than "how much do we trust it."
        true_observed = ~np.isnan(height_map)

        # Snapshot of true_observed before the nadir flat-prior disc below clears it
        # for hard-pin purposes (see that block). A cell in the disc's ramp band
        # still came from a genuine depth sample -- untrustworthy as *elevation*
        # ground truth (that's what the clearing below is for), but its panorama UV,
        # cached below from that same real sample, is still exactly the right UV for
        # this cell's position and far more reliable than one re-derived later from
        # a synthetic diffused height near nadir (see pano_uv_u/pano_uv_v comment --
        # UV-from-height error blows up right there). real_sample_mask preserves that
        # distinction for whichever downstream consumer needs "was this ever a real
        # sample" rather than "should this be pinned/restored as ground truth."
        real_sample_mask = true_observed.copy()

        # Each observed cell's own panorama UV, captured now from this cell's own
        # (X, height, Z) -- before Terrain Reconstruction's DEM solve, Terrain
        # Noise Refinement, single_sample_blur_sigma below, _smooth_edge_preserving,
        # or the mesh generator's own Poisson-resampling/vertex noise get anywhere
        # near this value. All of those exist to make the *visual*/geometric height
        # look better and are fine to perturb Y by a few centimetres -- but right
        # where a slope's incline happens to match the current viewing angle to it,
        # equirectangular elevation angle is nearly insensitive to distance walked
        # up-slope, which makes the *inverse* -- how much the sampled panorama row
        # shifts per unit of height error -- blow up. Any of those downstream
        # perturbations would otherwise get amplified into a visible mismatch
        # between the mesh's own silhouette and the photographed ridge line right
        # there. Recomputing UV from Y at that point instead of here inherits that
        # amplification; storing it now, from the height as actually measured,
        # avoids it entirely for any cell true_observed marks as real.
        pano_uv_u, pano_uv_v = HeightMapGenerator._panorama_uv_from_height(
            height_map, grid_size_meters, grid_resolution,
        )

        # Ground-under-the-user prior: the equirectangular depth model is unreliable
        # near the nadir, so cells within the nadir exclusion radius get a synthetic
        # value rather than a direct sample. Rather than assuming a hard-flat plane
        # at -camera_height_meters, interpolate inward from the real terrain just
        # outside the disc via pure Laplacian diffusion (no injected noise, unlike
        # _interpolate's synthetic multi-octave fill for large gaps) -- this follows
        # whatever local slope the real surrounding ground actually has, while still
        # deferring entirely to real data at the boundary. These cells receive a low
        # fixed certainty so the solver treats them as a soft prior rather than an
        # observation, letting the Laplacian blend them smoothly into real terrain
        # observations beyond the zone.
        #
        # The disc radius is nadir_exclusion_radius + nadir_ramp_width, not just
        # nadir_exclusion_radius: cells in the ramp band are still real (non-NaN)
        # samples, but the ramp exists specifically because the depth model is known
        # to be least reliable there too -- Y = depth * sin(phi) makes ordinary
        # depth-model noise translate almost directly into height error the closer
        # phi gets to nadir. Leaving those samples in place let them get pinned as
        # hard Dirichlet ground truth downstream (Terrain Reconstruction only reads
        # the binary observed mask, not certainty), producing a ring-shaped bump at
        # a consistent radius/height in every direction -- a dead giveaway it's a
        # projection artifact, not real terrain. Folding the ramp band into the
        # diffused prior instead means the whole zone the model itself doesn't
        # trust gets treated the same way: synthetic, deferring to real data only
        # once it starts past the ramp.
        cell_m = grid_size_meters / grid_resolution
        _x_c = np.linspace(-half + cell_m / 2.0, half - cell_m / 2.0, grid_resolution, dtype=np.float32)
        _X_cell, _Z_cell = np.meshgrid(_x_c, _x_c)
        _r_cell = np.sqrt(_X_cell.astype(np.float64) ** 2 + _Z_cell.astype(np.float64) ** 2).astype(np.float32)

        flat_prior_mask = np.zeros((grid_resolution, grid_resolution), dtype=bool)
        prior_radius = nadir_exclusion_radius
        if nadir_exclusion_radius > 0:
            prior_radius = nadir_exclusion_radius + max(nadir_ramp_width, 0.0)
            flat_prior_mask = _r_cell <= prior_radius

            # The disc is always centred on the grid; diffuse over a small local
            # crop around it (padded well past the disc radius to reach real
            # boundary data) rather than the whole grid -- the disc's resolved
            # value only depends on its immediate surroundings.
            radius_cells = prior_radius / cell_m
            pad = max(int(radius_cells * 6), 64)
            c0 = grid_resolution // 2
            lo, hi = max(0, c0 - pad), min(grid_resolution, c0 + pad)

            crop_hm = height_map[lo:hi, lo:hi]
            crop_disc = flat_prior_mask[lo:hi, lo:hi]
            crop_known = ~np.isnan(crop_hm) & ~crop_disc

            if crop_known.any():
                seed = np.where(np.isnan(crop_hm), 0.0, crop_hm).astype(np.float32)
                diffused = diffuse_heightmap(
                    seed, crop_known, n_iters=max(200, int(radius_cells) * 8), seed_from='nearest',
                )
                height_map[lo:hi, lo:hi] = np.where(crop_disc, diffused, crop_hm)
            else:
                # No real terrain nearby yet to interpolate from -- fall back to
                # the flat assumption.
                height_map[flat_prior_mask] = -camera_height_meters

            # Any measured relief/slope here belonged to a height value we just
            # discarded in favour of the prior -- it's no longer evidence of
            # anything.
            cell_relief[flat_prior_mask] = 0.0
            cell_slope_deg[flat_prior_mask] = 0.0

            # The ramp band held real (if untrusted) samples, so true_observed was
            # already True for it -- clear it now that its value has been replaced
            # by fabricated fill, or downstream stages that hard-pin/restore
            # true_observed cells (Terrain Reconstruction, Terrain Noise
            # Refinement) would still treat this ring as ground truth and undo the
            # fix above.
            true_observed[flat_prior_mask] = False

        # Far-range exclusion: the mirror image of the nadir disc above, at the
        # opposite end of the range -- see far_exclusion_radius's docstring for why
        # sin(phi_grid) -> 0 as r grows crushes real elevation signal the same way
        # phi_grid -> -90 deg near the nadir amplifies depth-model noise into it.
        # any_forward_mask cells are exempt: those are genuine forward-projected 3-D
        # unprojections (see "any real forward-projected sample" above), not the
        # flat-ground single ray, so they don't suffer from this at all. Only
        # use_equirectangular has an any_forward_mask (the pinhole branch below does
        # true per-pixel unprojection with no flat-ground guess to begin with, so
        # this doesn't apply there).
        #
        # Unlike the nadir disc, this doesn't touch height_map/cell_relief/certainty:
        # certainty already decays continuously with r (ground_projection_certainty)
        # without any special-casing, and the single-ray value is still a reasonable
        # placeholder for a cell the solve would otherwise have nothing at all to go
        # on. What actually needs fixing is Terrain Reconstruction/Terrain Noise
        # Refinement hard-pinning/restoring true_observed cells regardless of
        # certainty or range -- past far_exclusion_radius, a single-ray cell with no
        # corroborating real sample stops getting that authority and becomes a free
        # node the harmonic solve can shape from real neighbours and ridge-chain
        # anchors instead.
        if use_equirectangular and far_exclusion_radius is not None and far_exclusion_radius > 0:
            # Densified cells are not exempt: beyond the far start the depth they
            # average is the saturated band (Rainier's mountain folded into the
            # last 20 m of the grid), and the ridge chains shape that, not a pin.
            far_exclusion_mask = (_r_cell > far_exclusion_radius) & ~any_forward_mask
            true_observed[far_exclusion_mask] = False

        # Cells filled by the panorama-depth fallback or the nadir flat-ground prior
        # above weren't part of the walkable-component analysis (they're
        # supplementary data / a synthetic prior, not connectivity evidence), but
        # they're still real content the base terrain owns -- fold them into the
        # primary component rather than leaving them at 0 (which downstream stages
        # would otherwise treat as an untethered, roughly one-cell-wide "component"
        # scattered wherever panorama-fill happened to land).
        component_id[(component_id == 0) & ~np.isnan(height_map)] = 1

        # Certainty: sin²(elevation) × smooth nadir ramp. The ramp rises from 0 at
        # prior_radius (the outer edge of the flat-prior disc -- nadir_exclusion_radius
        # + nadir_ramp_width once the ramp band is folded in above, same as
        # nadir_exclusion_radius when there's no disc at all) to full geometric
        # certainty one more nadir_ramp_width beyond that. Anchoring the ramp's start
        # at prior_radius rather than the bare nadir_exclusion_radius matters now that
        # flat_prior_mask covers the whole disc: the ramp used to be sized to exactly
        # match the (smaller) old disc, so it reached full strength precisely at the
        # old disc's edge -- with the disc enlarged to include the ramp band, an
        # unshifted ramp is already saturated at 1.0 well before flat_prior_mask ends,
        # so certainty would jump straight from flat_zone_certainty to ~full strength
        # in one cell right at the (new, larger) disc boundary -- the exact hard-step
        # artifact this ramp exists to avoid, just relocated outward. Flat-prior cells
        # get a fixed low certainty (flat_zone_certainty) instead of whatever this
        # ramp would say, applied below.
        observed = ~np.isnan(height_map)
        certainty = HeightMapGenerator._build_certainty(
            observed, height_map, grid_size_meters, grid_resolution, certainty_falloff_meters,
            nadir_exclusion_radius=prior_radius,
            nadir_ramp_width=nadir_ramp_width,
            elevation_distortion_power=elevation_distortion_power,
            reclaimed_mask=reclaimed_grid,
            reclaimed_certainty_factor=reclaimed_certainty_factor,
        )
        if flat_prior_mask.any():
            certainty[flat_prior_mask] = flat_zone_certainty

        # Partial, density-gated blur: single-inverse-mapped-sample cells (not
        # backed by _forward_project_cell_stats' dense_mask, and with no real
        # forward-projected sample of their own either -- see any_forward_mask)
        # have no intra-cell averaging to fall back on, so per-pixel depth-model
        # noise survives as visible per-cell dither -- not sharp enough for
        # despiking's outlier test (a cell disagreeing with an otherwise-agreeing
        # neighbourhood), since neighbouring single-sample cells usually carry
        # similar-magnitude noise rather than one cell standing out from a clean
        # local median. Blur is blended in per-cell by (1 - certainty), which by
        # this point already reflects both distance and projection-distortion
        # trust (see _build_certainty) -- confident single-sample cells stay
        # close to their raw value, poorly-conditioned ones lean further toward
        # the local average. Dense cells are never blurred: they're already a
        # real multi-sample average, so there's no single-ray noise here to
        # correct. any_forward_mask cells (a weak but still genuine forward-
        # projected 3-D measurement, just short of dense_mask's sample count) are
        # excluded for the same reason, and because they're disproportionately
        # far-range/sparse -- exactly where certainty (and so 1 - certainty, the
        # blend weight) is lowest, meaning an unprotected real sample there would
        # get blended almost entirely away into the local blurred average instead
        # of correcting the flat-ground guess the way it's meant to.
        if use_equirectangular and single_sample_blur_sigma > 0:
            blurred = gaussian_filter(
                np.where(observed, height_map, 0.0), sigma=single_sample_blur_sigma
            )
            blur_weight = np.where(observed & ~dense_mask & ~any_forward_mask & ~wall_mask & ~densified_mask, 1.0 - certainty, 0.0)
            height_map = np.where(
                observed, height_map * (1.0 - blur_weight) + blurred * blur_weight, height_map
            ).astype(np.float32)

        if debug_dir is not None:
            PIL.Image.fromarray((observed * 255).astype(np.uint8), "L").save(
                debug_dir / "heightmap_observed_mask.png"
            )
            # Raw height map before interpolation: NaN cells shown as the minimum value.
            raw_viz = height_map.copy()
            fill_val = float(np.nanmin(raw_viz)) if observed.any() else 0.0
            raw_viz[~observed] = fill_val
            Depth(raw_viz).normalize().save_debug_image(debug_dir / "heightmap_raw.png")
            Depth(certainty.copy()).normalize().save_debug_image(
                debug_dir / "heightmap_certainty.png"
            )
            if cell_relief.any():
                Depth(cell_relief.copy()).normalize().save_debug_image(
                    debug_dir / "heightmap_cell_relief.png"
                )
            if cell_slope_deg.any():
                Depth(cell_slope_deg.copy()).normalize().save_debug_image(
                    debug_dir / "heightmap_cell_slope.png"
                )

        result = HeightMapGenerator._interpolate(
            height_map, boundary_falloff_cells=fill_boundary_falloff_cells
        )
        if smooth_sigma > 0:
            result = HeightMapGenerator._smooth_edge_preserving(result, max_sigma=smooth_sigma)

        if debug_dir is not None:
            HeightMapGenerator._save_radial_profile(
                result, certainty, grid_size_meters, debug_dir / "heightmap_radial_profile.json"
            )
            PIL.Image.fromarray((true_observed * 255).astype(np.uint8), "L").save(
                debug_dir / "heightmap_true_observed_mask.png"
            )
            n_components = int(component_id.max())
            if n_components > 0:
                # Distinct intensities per component id (0 stays black); mainly
                # useful to eyeball how many components exist and their relative
                # size/shape, not precise values.
                viz = (component_id.astype(np.float32) / max(n_components, 1) * 255).astype(np.uint8)
                PIL.Image.fromarray(viz, "L").save(debug_dir / "heightmap_component_id.png")

        return result, certainty, cell_relief, cell_slope_deg, true_observed, component_id, pano_uv_u, pano_uv_v, real_sample_mask

    @staticmethod
    def _panorama_uv_from_height(
        height_map: np.ndarray,
        grid_size_meters: float,
        grid_resolution: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Per-cell normalised [0, 1] panorama UV from each grid cell's own (X,
        height, Z) -- the exact same projection Panorama.mesh_uvs/_lat_lon uses
        per-vertex (same u = (lon+pi)/(2*pi), v = 0.5 + lat/pi, matching the
        V-flip convention mesh_uvs already applies for glTF export), just
        evaluated once here at native grid resolution against this cell's own
        raw height, so it can be cached and reused verbatim wherever a cell is
        genuinely observed (HEIGHT_MAP_OBSERVED_MASK) instead of being re-
        derived later from whatever geometry-only-motivated smoothing/noise
        stages happen to leave in Y by then (see the call site's comment).

        NaN height produces NaN UV -- callers must gate on the observed mask
        (or otherwise treat NaN as "no reasonable UV yet") before using this;
        there is no defensible UV for a height that hasn't been measured.

        Returns (u, v), each (grid_resolution, grid_resolution) float32.
        """
        half = grid_size_meters / 2.0
        cell_m = grid_size_meters / grid_resolution
        x_c = np.linspace(-half + cell_m / 2.0, half - cell_m / 2.0, grid_resolution, dtype=np.float64)
        X_grid, Z_grid = np.meshgrid(x_c, x_c)  # rows = Z, cols = X -- same convention as height_map

        lon = np.arctan2(X_grid, Z_grid)
        r_xz = np.sqrt(X_grid ** 2 + Z_grid ** 2).clip(1e-6)
        lat = np.arctan2(height_map.astype(np.float64), r_xz)

        u = ((lon + np.pi) / (2.0 * np.pi)).astype(np.float32)
        v = (0.5 + lat / np.pi).astype(np.float32)
        return u, v

    @staticmethod
    def _ground_valid_mask(
        region_type_mask: np.ndarray,
        target_shape: tuple[int, int],
        closing_iterations: int = 2,
    ) -> np.ndarray:
        """
        Boolean ground-valid mask (see RegionType.ground_valid) from a per-pixel
        semantic region classification, resized to target_shape with small
        holes/islands closed.

        Per-pixel semantic segmentation is noisy right at class boundaries
        (grass vs rock vs vegetation): a single stray pixel misclassified on
        either side of the boundary otherwise becomes a hole in an
        otherwise-solid ground region, or a false-positive island inside an
        otherwise-solid occluded one. Sampled directly (as every caller of this
        mask does), that shows up as a salt-and-pepper flicker in which cells
        count as observed -- and since each affected cell has no intra-cell
        averaging to fall back on, the flicker shows up as visible speckle in
        the height values themselves, not just the mask. A small binary closing
        (dilate then erode) removes holes/islands up to its own size while
        leaving real, multi-pixel occlusion boundaries (an actual patch of
        vegetation) untouched.
        """
        rm = np.round(region_type_mask).astype(np.int32)
        if rm.shape != target_shape:
            rm = zoom(rm, (target_shape[0] / rm.shape[0], target_shape[1] / rm.shape[1]), order=0)
        valid = np.isin(rm, _VALID_REGION_INDICES)
        if closing_iterations > 0:
            valid = binary_closing(valid, iterations=closing_iterations)
        return valid

    @staticmethod
    def _forward_project_cell_stats(
        d: np.ndarray,
        sky_mask: Optional[np.ndarray],
        region_type_mask: Optional[np.ndarray],
        grid_size_meters: float,
        grid_resolution: int,
        ground_y_max: float,
        ground_y_min: float,
        nadir_exclusion_radius: float,
        min_samples: int,
        region_closing_iterations: int = 2,
        outlier_threshold_m: float = 0.0,
        coarse_bin_cells: int = 40,
    ) -> tuple[np.ndarray, ...]:
        """
        Forward-project every panorama pixel (rather than one inverse-mapped ray per
        output cell) and compute real per-cell statistics wherever any independent
        samples land in the same cell to support them.

        Near the camera, many panorama pixels legitimately land in one fine grid
        cell -- that intra-cell distribution is exactly what the single-sample
        inverse mapping in the equirectangular branch above cannot see. Far from
        the camera the opposite is true (one pixel covers a huge ground area, most
        cells stay empty), which is why inverse mapping is used as the primary
        projection there. This recovers:

          mean_y    -- per-cell mean elevation from real forward-projected samples,
                       instead of a single assumed-flat-ground ray. Populated for
                       any cell with >= 1 sample (see any_mask), not just dense
                       ones: unlike the primary inverse-mapped path (which always
                       assumes the target lies on a flat ground plane at the
                       camera's own height, and so can never represent a point
                       above camera height even when the real sample does), every
                       forward-projected point is a genuine, correctly-signed and
                       correctly-positioned 3-D unprojection regardless of count --
                       it just lacks intra-cell averaging below the dense
                       threshold, same as the primary path's single sample.
          relief    -- per-cell Y range (max - min); the same intra-cell-relief
                       signal the pinhole branch already produces, previously
                       always zero here. Also populated for any populated cell
                       (0 for a lone sample, same as "nothing to measure a range
                       from").
          slope_deg -- per-cell surface tilt (0 = flat, 90 = vertical) from the
                       smallest-eigenvalue eigenvector of the points' 3x3
                       covariance matrix (a local least-squares plane fit) -- a
                       direct measurement of true 3-D orientation, not a proxy
                       inferred from a 2-D gradient or a scalar Y range. Requires
                       >= min_samples (dense_mask), since a plane fit needs >= 3
                       points and is noisy just above that.

        Grouping is done via a unique-linear-index groupby (np.unique +
        return_inverse) rather than scattering into full (grid_resolution,
        grid_resolution) accumulators, so cost and memory scale with the number
        of valid points / populated cells, not the square of grid_resolution.

        outlier_threshold_m: cells with >= min_samples raw points are pooled
                       straight into mean_y/relief/slope_deg with no outlier
                       rejection by default -- this is a *within-cell* check on
                       the raw points a cell's own mean is pooled from, distinct
                       from _despike_cells downstream (see HeightMapGenerator.
                       generate), which only ever compares a cell's already-
                       pooled mean against its *neighbouring* cells' pooled
                       means and so can't see a cell whose own raw samples
                       disagreed with each other before pooling. Without this,
                       a lone flying-pixel sample can skew a dense cell's mean
                       enough to trip _label_ground_components' walkability
                       step check, fragmenting otherwise-continuous ground into
                       spurious components that get discarded and replaced by
                       _interpolate's synthetic fill. When > 0, points in an
                       initially-dense cell that disagree with that cell's own
                       preliminary mean by more than this (metres) are dropped
                       before the real mean/relief/slope are computed -- unless
                       every one of the cell's points would be dropped, in which
                       case the cell keeps its original, unfiltered points rather
                       than losing its data entirely. A cell whose surviving
                       point count then falls below min_samples is demoted out of
                       dense_mask (but keeps its filtered mean_y via any_mask).
                       0 disables (matches prior behaviour exactly).

        Returns (dense_mask, mean_y, relief, slope_deg, any_mask, crest, raw_relief, coarse_mean), all
        (grid_resolution, grid_resolution) except any_mask/dense_mask which are
        bool. any_mask marks every cell with >= 1 forward-projected sample;
        dense_mask (a subset) marks cells with >= min_samples (post outlier-
        rejection) surviving points, the only ones with a real slope_deg.
        mean_y/relief are populated wherever any_mask is set; slope_deg only
        wherever dense_mask is set.
        """
        empty = (
            np.zeros((grid_resolution, grid_resolution), dtype=bool),
            np.zeros((grid_resolution, grid_resolution), dtype=np.float32),
            np.zeros((grid_resolution, grid_resolution), dtype=np.float32),
            np.zeros((grid_resolution, grid_resolution), dtype=np.float32),
            np.zeros((grid_resolution, grid_resolution), dtype=bool),
            np.zeros((grid_resolution, grid_resolution), dtype=np.float32),
            np.zeros((grid_resolution, grid_resolution), dtype=np.float32),
            np.zeros((grid_resolution, grid_resolution), dtype=np.float32),
            np.zeros((grid_resolution, grid_resolution), dtype=np.float32),
        )

        d_masked = d.copy()
        if sky_mask is not None and sky_mask.shape == d.shape:
            d_masked[sky_mask] = np.nan

        X, Y, Z = Panorama.equirectangular_unproject(Depth(d_masked))

        half = grid_size_meters / 2.0
        valid = (
            np.isfinite(d_masked) & (d_masked > 0)
            & (Y >= ground_y_min)
            & (np.abs(X) <= half) & (np.abs(Z) <= half)
        )
        if nadir_exclusion_radius > 0:
            valid &= np.hypot(X, Z) >= nadir_exclusion_radius
        if region_type_mask is not None:
            # See the primary equirectangular projection above: a classified
            # ground/terrain pixel is allowed above the camera's own eye level;
            # ground_y_max is only a fallback guard when there's no classification.
            valid &= HeightMapGenerator._ground_valid_mask(
                region_type_mask, d.shape, closing_iterations=region_closing_iterations
            )
        else:
            valid &= Y <= ground_y_max

        # Each sample's panorama type, for the wall rule: a face of ROCK
        # (RegionType.TERRAIN) is a cliff; the same relief in a tree canopy
        # (Mount Rainier's forest at 30 m read as 4.7 m "walls") is not.
        if region_type_mask is not None:
            from scipy.ndimage import zoom as _zoom
            from pipeline.panorama_segmentation.panorama_region_result import RegionType as _RT
            tm = np.asarray(region_type_mask)
            if tm.shape != d.shape:
                tm = _zoom(tm, (d.shape[0] / tm.shape[0], d.shape[1] / tm.shape[1]), order=0)
            rock_full = np.rint(tm).astype(np.int32) == int(_RT.TERRAIN)
            Rg = rock_full[valid].astype(np.float64)
        else:
            Rg = np.ones(int(valid.sum()), dtype=np.float64)
        Xg, Yg, Zg = X[valid], Y[valid], Z[valid]
        if len(Xg) == 0:
            return empty

        x_edges = np.linspace(-half, half, grid_resolution + 1)
        z_edges = np.linspace(-half, half, grid_resolution + 1)
        xi = np.digitize(Xg, x_edges) - 1
        zi = np.digitize(Zg, z_edges) - 1
        in_bounds = (xi >= 0) & (xi < grid_resolution) & (zi >= 0) & (zi < grid_resolution)
        xi, zi = xi[in_bounds], zi[in_bounds]
        Xg, Yg, Zg, Rg = Xg[in_bounds], Yg[in_bounds], Zg[in_bounds], Rg[in_bounds]
        if len(Xg) == 0:
            return empty

        lin = zi.astype(np.int64) * grid_resolution + xi.astype(np.int64)
        uniq_lin, inverse, counts = np.unique(lin, return_inverse=True, return_counts=True)
        n = counts.astype(np.float64)

        # The raw span of every sample in a COARSE bin (coarse_bin_cells fine
        # cells a side, ~2 m), before the outlier rejection below trims anything:
        # the crest (top) and relief of a vertical face, which the trimmed
        # per-cell statistics cannot see. A face 90 m out lands its rows across a
        # few metres of cells (one panorama column is three cells wide there and
        # the depth jitters by metres), so no single 5 cm cell holds the span --
        # a 2 m bin does. Each fine cell inherits its bin's crest and relief. See
        # the wall rule in generate().
        f = max(1, int(coarse_bin_cells))
        cres = (grid_resolution + f - 1) // f
        coarse_lin = (zi // f).astype(np.int64) * cres + (xi // f).astype(np.int64)
        uniq_c, inv_c = np.unique(coarse_lin, return_inverse=True)
        c_max = np.full(len(uniq_c), -np.inf)
        c_min = np.full(len(uniq_c), np.inf)
        np.maximum.at(c_max, inv_c, Yg)
        np.minimum.at(c_min, inv_c, Yg)
        c_sum = np.zeros(len(uniq_c)); np.add.at(c_sum, inv_c, Yg.astype(np.float64))
        c_mean = c_sum / np.maximum(np.bincount(inv_c, minlength=len(uniq_c)), 1)
        zi_u = (uniq_lin // grid_resolution).astype(np.int64)
        xi_u = (uniq_lin % grid_resolution).astype(np.int64)
        parent = np.searchsorted(uniq_c, (zi_u // f) * cres + (xi_u // f))
        raw_max_y = c_max[parent]
        raw_min_y = c_min[parent]
        # The coarse mean on the full grid (every fine cell of a populated bin),
        # for the wall rule's facing test.
        coarse_mean_grid = np.zeros((grid_resolution, grid_resolution), dtype=np.float32)
        cz_u = (uniq_c // cres).astype(np.int64)
        cx_u = (uniq_c % cres).astype(np.int64)
        small = np.zeros((cres, cres), dtype=np.float32)
        small[cz_u, cx_u] = c_mean.astype(np.float32)
        coarse_mean_grid[:] = np.repeat(np.repeat(small, f, axis=0), f, axis=1)[:grid_resolution, :grid_resolution]
        # Fraction of each coarse bin's samples that are rock, on the full grid.
        c_cnt = np.maximum(np.bincount(inv_c, minlength=len(uniq_c)), 1)
        c_rock = np.bincount(inv_c, weights=Rg, minlength=len(uniq_c)) / c_cnt
        small_r = np.zeros((cres, cres), dtype=np.float32)
        small_r[cz_u, cx_u] = c_rock.astype(np.float32)
        coarse_rock_grid = np.repeat(np.repeat(small_r, f, axis=0), f, axis=1)[:grid_resolution, :grid_resolution].copy()

        def scatter_sum(vals: np.ndarray) -> np.ndarray:
            out = np.zeros(len(uniq_lin), dtype=np.float64)
            np.add.at(out, inverse, vals.astype(np.float64))
            return out

        if outlier_threshold_m > 0:
            dense0 = counts >= max(3, min_samples)
            if dense0.any():
                # The preliminary centre must be robust to the very outliers it's
                # being used to detect -- a plain mean is itself dragged toward a
                # single flying-pixel sample (e.g. 5 clean points near 10.0 plus
                # one at 15.0 pulls the mean to ~10.8, which is then *closer* to
                # the outlier than to the clean points, so a tight threshold
                # rejects the good points too and trips the zero-survivors
                # fallback below -- silently keeping the outlier instead of
                # dropping it). A per-cell median tolerates up to just under half
                # the group being contaminated instead of being skewed by it.
                order = np.lexsort((Yg, inverse))
                sorted_inverse, sorted_Yg = inverse[order], Yg[order]
                n_int = counts.astype(np.int64)
                group_starts = np.searchsorted(sorted_inverse, np.arange(len(uniq_lin)), side='left')
                mid_lo = group_starts + (n_int - 1) // 2
                mid_hi = group_starts + n_int // 2
                median_y = (sorted_Yg[mid_lo] + sorted_Yg[mid_hi]) / 2.0

                is_dense_point = dense0[inverse]
                residual = np.abs(Yg - median_y[inverse])
                candidate_inlier = ~is_dense_point | (residual <= outlier_threshold_m)
                candidate_counts = np.bincount(inverse[candidate_inlier], minlength=len(uniq_lin))
                # A dense cell that loses every point to the threshold (every
                # sample disagrees with the group median by more than it) keeps
                # its original, unfiltered points rather than losing its data
                # entirely.
                zero_survivors = dense0 & (candidate_counts == 0)
                inlier = candidate_inlier | zero_survivors[inverse]
                if not inlier.all():
                    Xg, Yg, Zg, inverse = Xg[inlier], Yg[inlier], Zg[inlier], inverse[inlier]
                    n = np.bincount(inverse, minlength=len(uniq_lin)).astype(np.float64)

        sum_x, sum_y, sum_z = scatter_sum(Xg), scatter_sum(Yg), scatter_sum(Zg)
        sum_xx, sum_yy, sum_zz = scatter_sum(Xg * Xg), scatter_sum(Yg * Yg), scatter_sum(Zg * Zg)
        sum_xy, sum_xz, sum_yz = scatter_sum(Xg * Yg), scatter_sum(Xg * Zg), scatter_sum(Yg * Zg)

        max_y = np.full(len(uniq_lin), -np.inf)
        min_y = np.full(len(uniq_lin), np.inf)
        np.maximum.at(max_y, inverse, Yg)
        np.minimum.at(min_y, inverse, Yg)

        mean_y = sum_y / n
        relief_1d = (max_y - min_y).astype(np.float64)

        # Need >= 3 points for a well-defined plane; min_samples is expected to
        # already be at least that (see HeightMapConfiguration), but never trust
        # a caller-supplied value below the mathematical minimum. Computed from n
        # (post outlier-rejection above, identical to counts when disabled), so a
        # cell whose quorum turned out to be mostly outliers no longer qualifies
        # once its bad samples are dropped.
        dense = n >= max(3, min_samples)
        dense_idx = np.nonzero(dense)[0]

        slope_1d = np.zeros(len(uniq_lin), dtype=np.float64)
        if len(dense_idx) > 0:
            nd = n[dense_idx]
            mx = sum_x[dense_idx] / nd
            my = sum_y[dense_idx] / nd
            mz = sum_z[dense_idx] / nd
            cov_xx = sum_xx[dense_idx] / nd - mx * mx
            cov_yy = sum_yy[dense_idx] / nd - my * my
            cov_zz = sum_zz[dense_idx] / nd - mz * mz
            cov_xy = sum_xy[dense_idx] / nd - mx * my
            cov_xz = sum_xz[dense_idx] / nd - mx * mz
            cov_yz = sum_yz[dense_idx] / nd - my * mz

            cov = np.zeros((len(dense_idx), 3, 3), dtype=np.float64)
            cov[:, 0, 0], cov[:, 1, 1], cov[:, 2, 2] = cov_xx, cov_yy, cov_zz
            cov[:, 0, 1] = cov[:, 1, 0] = cov_xy
            cov[:, 0, 2] = cov[:, 2, 0] = cov_xz
            cov[:, 1, 2] = cov[:, 2, 1] = cov_yz

            # Ascending eigenvalues; eigvecs[:, :, 0] is the smallest-eigenvalue
            # eigenvector for each matrix in the batch -- the local plane normal.
            _, eigvecs = np.linalg.eigh(cov)
            normal_y = np.clip(np.abs(eigvecs[:, 1, 0]), 0.0, 1.0)
            slope_1d[dense_idx] = np.degrees(np.arccos(normal_y))

        dense_mask = np.zeros((grid_resolution, grid_resolution), dtype=bool)
        any_mask = np.zeros((grid_resolution, grid_resolution), dtype=bool)
        mean_y_grid = np.zeros((grid_resolution, grid_resolution), dtype=np.float32)
        relief_grid = np.zeros((grid_resolution, grid_resolution), dtype=np.float32)
        slope_grid = np.zeros((grid_resolution, grid_resolution), dtype=np.float32)

        zi_all = (uniq_lin // grid_resolution).astype(np.int64)
        xi_all = (uniq_lin % grid_resolution).astype(np.int64)
        any_mask[zi_all, xi_all] = True
        mean_y_grid[zi_all, xi_all] = mean_y.astype(np.float32)
        relief_grid[zi_all, xi_all] = relief_1d.astype(np.float32)
        crest_grid = np.zeros((grid_resolution, grid_resolution), dtype=np.float32)
        raw_relief_grid = np.zeros((grid_resolution, grid_resolution), dtype=np.float32)
        crest_grid[zi_all, xi_all] = raw_max_y.astype(np.float32)
        raw_relief_grid[zi_all, xi_all] = (raw_max_y - raw_min_y).astype(np.float32)

        d_lin = uniq_lin[dense_idx]
        zi_d = (d_lin // grid_resolution).astype(np.int64)
        xi_d = (d_lin % grid_resolution).astype(np.int64)

        dense_mask[zi_d, xi_d] = True
        slope_grid[zi_d, xi_d] = slope_1d[dense_idx].astype(np.float32)

        return dense_mask, mean_y_grid, relief_grid, slope_grid, any_mask, crest_grid, raw_relief_grid, coarse_mean_grid, coarse_rock_grid

    @staticmethod
    def _flatten_pinnacles(height_map: np.ndarray, threshold_m: float, window: int) -> tuple[np.ndarray, np.ndarray]:
        """Grey-scale opening of the measured heights (NaN-aware): features narrower
        than `window` cells and taller than threshold_m over their surroundings are
        lowered to the opened surface. Returns (height_map, changed mask)."""
        from scipy.ndimage import minimum_filter, maximum_filter
        finite = np.isfinite(height_map)
        if not finite.any():
            return height_map, np.zeros_like(finite)
        filled = np.where(finite, height_map, np.inf).astype(np.float32)
        eroded = minimum_filter(filled, size=window, mode="nearest")
        # Cells whose whole window was empty stay +inf: no opinion there.
        eroded_f = np.where(np.isfinite(eroded), eroded, -np.inf)
        opened = maximum_filter(eroded_f, size=window, mode="nearest")
        changed = finite & np.isfinite(opened) & ((height_map - opened) > threshold_m)
        out = height_map.copy()
        out[changed] = opened[changed]
        return out, changed

    @staticmethod
    def _despike_cells(
        height_map: np.ndarray,
        strict_mask: np.ndarray,
        threshold_m: float,
        window: int,
        distance_m: Optional[np.ndarray] = None,
        reference_distance_m: float = 10.0,
        strict_threshold_scale: float = 1.0,
        strict_min_real_support: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Replace isolated height outliers with their local neighbourhood median.

        Every cell with a real sample (~isnan(height_map)) is a candidate,
        including strict_mask cells (dense_mask | any_forward_mask -- backed by
        multiple forward-projected samples, not just the flat-ground-assumed
        single ray). A "flying pixel" edge, where the depth model flickers
        between two competing surfaces from one equirectangular pixel to the
        next, lands directly as an alternating checkerboard of wildly different
        heights between adjacent grid cells instead of the smooth gradient a
        real slope would produce -- and averaging a handful of forward-projected
        samples doesn't fully protect a dense cell from this if most of its
        samples land on the same wrong surface (a mixed-pixel cell straddling a
        real depth discontinuity), so this isn't purely a single-ray problem.

        A cell is only corrected if it diverges from its own window-sized
        neighbourhood median by more than threshold_m (scaled by
        strict_threshold_scale for strict_mask cells -- see below). A genuine,
        spatially coherent step edge (a real cliff/ridge) moves many
        neighbouring cells together, so the local median there already reflects
        the step and isn't flagged; only a cell disagreeing with a neighbourhood
        that mostly agrees with itself gets touched -- the same principle as a
        standard median/Hampel despike filter for salt-and-pepper sensor noise.

        strict_mask cells get two extra safeguards single-ray cells don't,
        since they're otherwise-trustworthy multi-sample measurements and a
        real, sparsely-surrounded feature (e.g. a distant ridge/slope point
        with mostly empty or nearest-neighbour-filled cells around it) must
        not be mistaken for noise and flattened back toward its synthetic
        neighbourhood:
          1. strict_threshold_scale (>= 1.0) raises the bar before a strict_mask
             cell is even considered a deviation -- dense/forward data is
             already averaged over multiple rays, so genuine sensor noise
             should mostly have cancelled; a spike surviving that averaging
             needs to be more extreme to justify overriding it.
          2. strict_min_real_support requires the cell's own window to be
             mostly *real* data (not nearest-neighbour-filled gap-fill) before
             a deviation counts at all -- computed from the true (pre-fill)
             observed mask, so a real isolated sample surrounded by sparse/
             synthetic coverage never has enough real neighbours to trip this,
             regardless of how far its value sits from the (mostly-fabricated)
             local median. Only a strict_mask cell embedded in a neighbourhood
             of other real, mutually-agreeing measurements -- exactly the
             setting where "this one disagrees with its real neighbours" is a
             meaningful statement -- can be flagged.

        distance_m (optional): per-cell sampled radial depth (e.g. equirectangular
        sampled_depth), same shape as height_map. Per-pixel depth-model noise
        grows with range, and Y = depth * sin(phi) further amplifies it for
        elevated/steep rays -- a fixed threshold_m tuned for near, roughly-flat
        ground silently under-catches real noise further out. When given, the
        effective threshold shrinks below threshold_m (never above it) for cells
        sampled beyond reference_distance_m, scaled by
        reference_distance_m / distance_m -- near cells keep the base threshold,
        far cells are held to a stricter one. Applies before strict_threshold_scale.

        Returns (height_map, spike_mask) -- a new array (input is not mutated)
        and the bool mask of cells that were replaced, so callers can also clear
        any relief/slope measurement that belonged to the discarded value.
        """
        valid = ~np.isnan(height_map)
        empty_spikes = np.zeros_like(valid)
        if not valid.any():
            return height_map, empty_spikes

        # The local median needs a real value at every cell to be meaningful --
        # fill NaN gaps with their nearest valid neighbour first (cheap,
        # vectorized) rather than letting missing cells pollute the window.
        filled = height_map
        if not valid.all():
            nearest_idx = distance_transform_edt(~valid, return_distances=False, return_indices=True)
            filled = height_map[tuple(nearest_idx)]

        local_median = median_filter(filled, size=window)

        if distance_m is not None:
            scale = np.clip(reference_distance_m / np.maximum(distance_m, 1e-6), 0.0, 1.0)
            effective_threshold = (threshold_m * scale).astype(np.float64)
        else:
            effective_threshold = np.full(height_map.shape, threshold_m, dtype=np.float64)
        effective_threshold = effective_threshold.copy()
        effective_threshold[strict_mask] *= strict_threshold_scale

        spike = valid & (np.abs(height_map - local_median) > effective_threshold)

        if strict_min_real_support > 0 and strict_mask.any():
            real_support = uniform_filter(valid.astype(np.float32), size=window)
            insufficient_support = strict_mask & (real_support < strict_min_real_support)
            spike &= ~insufficient_support

        if not spike.any():
            return height_map, empty_spikes

        despiked = height_map.copy()
        despiked[spike] = local_median[spike]
        return despiked, spike

    @staticmethod
    def _build_certainty(
        observed: np.ndarray,
        height_map: np.ndarray,
        grid_size_meters: float,
        grid_resolution: int,
        certainty_falloff_meters: float,
        nadir_exclusion_radius: float = 0.0,
        nadir_ramp_width: float = 5.0,
        elevation_distortion_power: float = 1.0,
        reclaimed_mask: Optional[np.ndarray] = None,
        reclaimed_certainty_factor: float = 0.5,
    ) -> np.ndarray:
        """
        Build a [0, 1] certainty map over the top-down grid.

        Observed cells are scored by three multiplied factors, plus a fourth
        applied only where reclaimed_mask is set:

          1. Distance-decayed certainty (see ground_projection_certainty;
             falloff_m=certainty_falloff_meters, a depth-model-trust radius, not
             physical camera height).
          2. A smooth nadir ramp rising from 0 at nadir_exclusion_radius to 1 at
             nadir_exclusion_radius + nadir_ramp_width (squared so it has zero
             slope at the start, avoiding a visible ring in the solver output).
          3. cos(phi)^elevation_distortion_power, phi = the true camera-relative
             elevation angle to each cell's observed point (arctan2(Y, horizontal
             distance) -- not the flat-ground-assumed depression angle used
             elsewhere, since dense forward-projected cells can carry real
             elevation above the camera). This is the standard equirectangular
             areal-distortion factor: 1 straight ahead at the horizon (phi=0,
             least warped, one image pixel ~= one true solid angle), falling to 0
             at the top and bottom of the panorama (phi -> +-90 deg, zenith/nadir,
             where equirectangular stretching is worst and a single image pixel
             represents an increasingly ambiguous/compressed true direction).
             This is a real, independent degradation from (1): (1) captures how
             much a given depth error amplifies into ground-position error at
             grazing incidence; this captures how reliable the raw depth
             estimate itself tends to be, purely as a function of where in the
             source image it came from. 0 disables (cos^0 == 1, neutral).
          4. reclaimed_certainty_factor, wherever reclaimed_mask is set -- these
             cells passed ground-validity via PANORAMA_REGION_AMBIGUOUS_MASK
             (an uncorroborated ambiguous label, e.g. "wall" on a cliff face,
             resolved to a ground-valid runner-up type) rather than a direct
             classification, so they're an inference rather than an
             observation and get trusted less regardless of how confident the
             original (distrusted) label happened to be.

        Unobserved cells get 0.
        """
        half = grid_size_meters / 2.0
        x_centers = np.linspace(-half, half, grid_resolution, endpoint=False, dtype=np.float32) + half / grid_resolution
        z_centers = np.linspace(-half, half, grid_resolution, endpoint=False, dtype=np.float32) + half / grid_resolution
        X_grid, Z_grid = np.meshgrid(x_centers, z_centers)
        r_grid = np.sqrt(X_grid.astype(np.float64) ** 2 + Z_grid.astype(np.float64) ** 2).astype(np.float32)
        nadir_ramp = np.clip(
            (r_grid - nadir_exclusion_radius) / max(float(nadir_ramp_width), 1e-6),
            0.0, 1.0,
        ).astype(np.float32) ** 2
        certainty_field = ground_projection_certainty(X_grid, Z_grid, certainty_falloff_meters) * nadir_ramp

        if elevation_distortion_power > 0:
            phi_true = np.arctan2(
                np.where(observed, height_map, 0.0).astype(np.float64), np.maximum(r_grid, 1e-6)
            )
            distortion = np.clip(np.cos(phi_true), 0.0, 1.0) ** elevation_distortion_power
            certainty_field = certainty_field * distortion.astype(np.float32)

        if reclaimed_mask is not None:
            certainty_field = np.where(reclaimed_mask, certainty_field * reclaimed_certainty_factor, certainty_field)

        return np.where(observed, certainty_field, 0.0).astype(np.float32)

    @staticmethod
    def _label_ground_components(
        height_map: np.ndarray,
        max_step: float,
        min_component_area_fraction: float = 0.001,
        label_smooth_sigma: float = 1.5,
    ) -> np.ndarray:
        """
        Connected-component labeling of walkable ground, ranked by size.

        A cell is walkable if it has data and its 3x3 neighbourhood height range
        (max - min) does not exceed max_step -- i.e. no discontinuity passes
        through it. Empty cells (NaN) can never bridge a gap, so they are excluded
        from both the max and min before the range is taken (sky-masked regions
        near the horizon naturally stop a component, as before).

        label_smooth_sigma: the walkability test above runs on height_map before
        _smooth_edge_preserving ever touches it (that pass needs a NaN-free grid,
        which doesn't exist until after this labeling + interpolation), so raw
        depth-model noise -- small multi-cell waviness too broad for despiking's
        single-outlier-cell test -- can push a local max-min range over max_step
        and sever a patch that should logically belong to its neighbour, producing
        a small spurious "formation" downstream. To avoid that without touching
        the real returned height_map, the max/min range is computed from a NaN-
        aware Gaussian-smoothed copy (weighted blur normalised by observed-data
        weight, i.e. only ever averaging real neighbouring cells) used solely for
        this connectivity decision. 0 disables (uses height_map directly, as
        before).

        Unlike an earlier single-seed version of this function (which kept only
        the component connected to the camera's own position and discarded
        every other component to NaN, later overwritten by _interpolate's
        synthetic fill), every sufficiently large component is kept here. A
        physically separate landmass or rock formation across water -- or
        across any other genuine discontinuity, real depth data with nothing
        connecting it back to the camera's own footing -- is real observed
        geometry, not noise; discarding it and replacing it with fabricated
        terrain was never correct just because it happens to be unreachable
        from the seed. Downstream stages use the ranking here (see
        HEIGHT_MAP_COMPONENT_ID) to keep the largest component as the base
        terrain mesh and route every other qualifying component to its own
        separate mesh instead.

        Uses 8-connectivity rather than 4-connectivity: 4-connectivity measures
        reachability in Manhattan distance, which grows a diamond/star from any
        seed regardless of the actual terrain -- purely a grid-connectivity
        artifact. 8-connectivity approximates a circular ball much more closely.

        Returns an int32 (H, W) label array: 0 = not part of any qualifying
        component (falls through to _interpolate's synthetic fill, as the
        discarded region always did), 1 = the largest component, 2, 3, ... =
        smaller components ranked by size descending.

        min_component_area_fraction: components smaller than this fraction of
        the grid are folded into 0 (gap) rather than kept as their own
        component -- avoids spurious few-cell noise clusters becoming a
        "formation" of their own.
        """
        grid_h, grid_w = height_map.shape
        has_data = ~np.isnan(height_map)

        if label_smooth_sigma > 0:
            filled = np.where(has_data, height_map, 0.0).astype(np.float32)
            weight = has_data.astype(np.float32)
            blurred_sum = gaussian_filter(filled, sigma=label_smooth_sigma)
            blurred_weight = gaussian_filter(weight, sigma=label_smooth_sigma)
            step_source = np.divide(
                blurred_sum, blurred_weight,
                out=height_map.astype(np.float32).copy(),
                where=blurred_weight > 1e-6,
            )
        else:
            step_source = height_map

        # -inf/+inf for missing cells so they never win the max/min at a boundary.
        local_max = maximum_filter(np.where(has_data, step_source, -np.inf), size=3)
        local_min = minimum_filter(np.where(has_data, step_source,  np.inf), size=3)
        walkable = has_data & (local_max - local_min <= max_step)

        structure = generate_binary_structure(2, 2)  # 8-connectivity
        labels, n_labels = label(walkable, structure=structure)
        if n_labels == 0:
            return np.zeros((grid_h, grid_w), dtype=np.int32)

        counts = np.bincount(labels.ravel())
        counts[0] = 0  # background (unwalkable / no data) is never a component
        min_cells = max(1, int(min_component_area_fraction * grid_h * grid_w))

        qualifying = np.flatnonzero(counts >= min_cells)
        if len(qualifying) == 0:
            return np.zeros((grid_h, grid_w), dtype=np.int32)
        qualifying = qualifying[np.argsort(-counts[qualifying])]  # largest first

        remap = np.zeros(n_labels + 1, dtype=np.int32)
        for new_id, old_label in enumerate(qualifying, start=1):
            remap[old_label] = new_id

        return remap[labels]

    @staticmethod
    def _fill_from_panorama_depth(
        height_map: np.ndarray,
        panorama_depth: "Depth",
        sky_mask: Optional[np.ndarray],
        grid_size_meters: float,
        grid_resolution: int,
        ground_y_max: float,
        ground_y_min: float,
        camera_height_meters: float,
        region_type_mask: Optional[np.ndarray] = None,
        nadir_exclusion_radius: float = 0.0,
        region_closing_iterations: int = 2,
    ) -> np.ndarray:
        """
        Fill empty (NaN) grid cells from a 360° equirectangular depth map via inverse
        mapping.  Existing data is never overwritten.
        """
        missing = np.isnan(height_map)
        if not np.any(missing):
            return height_map

        d_excl = panorama_depth.depth.astype(np.float32).copy()
        if sky_mask is not None and sky_mask.shape == d_excl.shape:
            d_excl[sky_mask] = np.nan
        if region_type_mask is not None:
            valid_region = HeightMapGenerator._ground_valid_mask(
                region_type_mask, panorama_depth.depth.shape, closing_iterations=region_closing_iterations
            )
            d_excl[~valid_region] = np.nan

        sampled_depth, _, _, X_grid, Z_grid = inverse_map_panorama_to_grid(
            Depth(d_excl), grid_size_meters, grid_resolution, camera_height_meters
        )
        r_grid = np.sqrt(
            X_grid.astype(np.float64) ** 2 + Z_grid.astype(np.float64) ** 2
        ).astype(np.float32)
        phi_grid = -np.arctan2(camera_height_meters, np.maximum(r_grid, 1e-6)).astype(np.float32)
        Y_grid = (sampled_depth * np.sin(phi_grid)).astype(np.float32)

        pano_valid = (
            np.isfinite(sampled_depth) & (sampled_depth > 0)
            & (Y_grid >= ground_y_min)
            & (r_grid >= nadir_exclusion_radius)
        )
        if region_type_mask is None:
            # d_excl above already NaN'd out non-ground-valid pixels when a region
            # mask was supplied, so classified ground/terrain is already allowed
            # above the camera's own eye level; ground_y_max is only a fallback
            # guard for when there's no classification to trust instead.
            pano_valid &= Y_grid <= ground_y_max
        result = height_map.copy()
        result[missing & pano_valid] = Y_grid[missing & pano_valid]
        return result

    @staticmethod
    def _smooth_edge_preserving(
        height_map: np.ndarray,
        max_sigma: float,
        edge_sensitivity: float = 1.0,
        n_levels: int = 5,
    ) -> np.ndarray:
        """
        Spatially-varying, edge-preserving Gaussian smooth.

        Each pixel's smoothing amount is driven by two weights multiplied together:

          distance weight  — 0 at grid centre (camera position, most reliable),
                             1 at corners (least reliable).  Same as before.

          flatness weight  — 1 where the local gradient is small (likely noise,
                             smooth freely), 0 where the gradient is large (real
                             structure, preserve it).

        The gradient threshold is set adaptively at the 85th percentile of all
        gradient magnitudes so it scales with the scene.  edge_sensitivity > 1
        preserves more structures; < 1 smooths more aggressively.

        Implementation: pre-compute n_levels+1 Gaussian blurs, then for each
        pixel pick between them according to the combined weight.
        """
        h, w = height_map.shape

        y = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        x = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        dist = np.clip(np.sqrt(y ** 2 + x ** 2) / np.sqrt(2.0), 0.0, 1.0)

        gy, gx = np.gradient(height_map)
        grad_mag = np.sqrt(gx ** 2 + gy ** 2).astype(np.float32)

        scale = np.percentile(grad_mag, 85) / edge_sensitivity + 1e-6
        edge_weight = np.tanh(grad_mag / scale)
        edge_weight = gaussian_filter(edge_weight, sigma=2.0)
        flat_weight = (1.0 - edge_weight).clip(0.0, 1.0)

        smooth_weight = (dist * flat_weight).astype(np.float32)

        sigmas = np.linspace(0.0, max_sigma, n_levels + 1)
        levels = np.stack(
            [height_map if s == 0 else gaussian_filter(height_map, sigma=s)
             for s in sigmas],
            axis=0,
        )

        idx  = smooth_weight * n_levels
        lo   = np.floor(idx).astype(np.int32).clip(0, n_levels - 1)
        hi   = (lo + 1).clip(0, n_levels)
        frac = (idx - lo).astype(np.float32)

        rows, cols = np.mgrid[0:h, 0:w]
        return (levels[lo, rows, cols] * (1.0 - frac) +
                levels[hi, rows, cols] * frac).astype(np.float32)

    @staticmethod
    def _interpolate(
        height_map: np.ndarray,
        n_octaves: int = 4,
        noise_seed: int = 0,
        boundary_falloff_cells: float = 6.0,
    ) -> np.ndarray:
        """
        Multi-scale noise inpainting for unknown (NaN) cells.

        Coarse-to-fine: at the coarsest level, known cells are diffused outward
        via 4-neighbor Laplacian diffusion to seed a structurally coherent base.
        At each finer level the previous result is upsampled bicubically, noise
        with cubically-decreasing amplitude is injected into still-unknown cells
        (front-loading large-scale structure), and diffusion propagates boundary
        values inward.  Known cells are hard constraints throughout.

        boundary_falloff_cells: the injected noise at each level is additionally
        scaled by distance (in that level's own cells) to the nearest real known
        cell — 0 right at the boundary, ramping to full amplitude
        boundary_falloff_cells away. Without this, a cell immediately next to a
        real observation (e.g. the occluded top of a cliff whose base is
        directly observed) could get just as much random noise as a cell deep in
        a large unobserved region with no nearby evidence at all — every level
        already diffuses in the value from known neighbours, but the noise
        term itself didn't defer to how close a real observation actually was.
        Gating it means fill immediately adjacent to real data continues that
        data's trend (diffusion-dominated, "close to known neighbours"), while
        only cells with no nearby observation get real freedom to wander.
        """
        known_mask = ~np.isnan(height_map)
        if np.all(known_mask):
            return height_map
        if not np.any(known_mask):
            return np.zeros_like(height_map)

        rng = np.random.default_rng(noise_seed)
        h, w = height_map.shape

        noise_scale = float(np.std(height_map[known_mask]))

        def nan_downsample(factor: int) -> np.ndarray:
            sh, sw = max(1, h // factor), max(1, w // factor)
            crop = height_map[: sh * factor, : sw * factor]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return np.nanmean(
                    crop.reshape(sh, factor, sw, factor), axis=(1, 3)
                ).astype(np.float32)

        ZI: Optional[np.ndarray] = None

        for octave in range(n_octaves - 1, -1, -1):
            factor = 2 ** octave
            ds = nan_downsample(factor) if factor > 1 else height_map.copy()
            ds_mask = ~np.isnan(ds)
            sh, sw = ds.shape
            ds_vals = np.where(ds_mask, ds, 0.0)

            if ZI is None:
                # Coarsest level: seed from nearest known neighbour so diffusion
                # starts at the last-seen boundary height, not the global mean.
                ZI = diffuse_heightmap(ds_vals, ds_mask, n_iters=max(200, sh * 4), seed_from='nearest')
            else:
                # Upsample bicubically and inject noise with cubic amplitude scaling.
                # Cubic front-loads structure at coarse levels; fine levels are near
                # noise-free so diffusion — not randomness — sets the last detail.
                ZI_up = zoom(ZI, (sh / ZI.shape[0], sw / ZI.shape[1]), order=3)
                amplitude = noise_scale * (octave ** 3) * 1e-2
                dist_to_known = distance_transform_edt(~ds_mask)
                boundary_gate = np.clip(
                    dist_to_known / max(boundary_falloff_cells, 1e-6), 0.0, 1.0
                ).astype(np.float32)
                noise = rng.standard_normal((sh, sw)).astype(np.float32) * amplitude * boundary_gate
                ZI = np.where(ds_mask, ds_vals, ZI_up + noise)

            n_iters = max(20, sh * 2 if octave == n_octaves - 1 else sh // 4)
            # 'keep': preserve the upsampled+noise state already set above.
            ZI = diffuse_heightmap(ZI, ds_mask, n_iters=n_iters, seed_from='keep')

        # Restore original known values exactly — diffusion must not drift them.
        return np.where(known_mask, height_map, ZI).astype(np.float32)

    @staticmethod
    def _save_radial_profile(
        height_map: np.ndarray,
        certainty: np.ndarray,
        grid_size_meters: float,
        path: Path,
        n_bins: int = 64,
    ) -> None:
        """
        Compute mean height and certainty as a function of radial distance from the
        camera origin and write the result as JSON.  Useful for spotting concentric
        ring artifacts: a ripple shows up as an oscillation in mean_height_m.
        """
        h, w = height_map.shape
        half = grid_size_meters / 2.0
        x_c = np.linspace(-half, half, w, endpoint=False) + half / w
        z_c = np.linspace(-half, half, h, endpoint=False) + half / h
        X_g, Z_g = np.meshgrid(x_c, z_c)
        r_2d = np.sqrt(X_g ** 2 + Z_g ** 2).ravel()

        hm_flat   = height_map.ravel()
        cert_flat = certainty.ravel()

        max_r    = float(r_2d.max())
        r_edges  = np.linspace(0.0, max_r, n_bins + 1)
        r_mids   = ((r_edges[:-1] + r_edges[1:]) / 2.0).tolist()
        bin_idx  = np.digitize(r_2d, r_edges) - 1
        bin_idx  = bin_idx.clip(0, n_bins - 1)

        height_means: list = []
        cert_means:   list = []
        for i in range(n_bins):
            mask = bin_idx == i
            height_means.append(float(hm_flat[mask].mean()) if mask.any() else None)
            cert_means.append(float(cert_flat[mask].mean()) if mask.any() else None)

        with open(path, "w") as f:
            json.dump({
                "radius_m":       r_mids,
                "mean_height_m":  height_means,
                "mean_certainty": cert_means,
            }, f, indent=2)
