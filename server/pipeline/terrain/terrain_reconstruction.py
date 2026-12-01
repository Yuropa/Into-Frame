"""
TerrainReconstructionStage — Landlab harmonic heightmap reconstruction.

Replaces the weighted sparse least-squares solver with steady-state diffusion:

  1. Mark high-confidence observed terrain as Dirichlet (fixed) boundary conditions.
  2. Mark distant mountain ridge anchor points as fixed at their extracted elevation.
  3. Mark river path nodes as fixed at a lowered elevation to carve valleys.
  4. Mark water chain nodes as fixed at their water surface elevation.
  5. Solve ∇²h = 0 on all remaining (free) nodes.

The harmonic solution is the unique smooth surface through all fixed boundary
values — the exact steady state that Landlab's LinearDiffuser converges to,
reached here in one direct sparse solve rather than hundreds of thousands of
explicit timesteps.

Landlab's RasterModelGrid manages node statuses (CORE vs FIXED_VALUE).
scipy assembles and solves the resulting Laplacian system.

Each mountain chain operates independently: it only influences its local
neighbourhood through diffusion spreading from its fixed nodes. There is no
global coupling between distant chains. The noise refinement stage's
Landlab LinearDiffuser then handles hillslope shaping and smoothing.
"""
from __future__ import annotations

import numpy as np
import torch
from typing import Any, Optional
from logging import Logger
from scipy.ndimage import zoom as nd_zoom, gaussian_filter, distance_transform_edt, label, binary_dilation, map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from pipeline.pipeline_stage import PipelineStageConfiguration, PipelineStage
from pipeline.pipeline_context import PipelineContext, ContextKey
from pipeline.panorama_segmentation.panorama_region_result import RegionType
from util.depth_utils import Depth
from util.terrain_noise_utils import ridge_chain_jaggedness_map


def carve_below_far_sight_lines(hm: np.ndarray, grid_size_m: float, metric_depth: np.ndarray, type_map: np.ndarray,
                                far_start_m: float, keep: Optional[np.ndarray] = None, min_drop_deg: float = 3.0,
                                margin_deg: float = 2.0, smooth_deg: float = 6.0) -> tuple[np.ndarray, int, tuple[float, float]]:
    """Lower unmeasured cells under the camera's lines of sight to far ground.

    Per panorama column, the far ground (not sky, not water, at the far-field start or beyond)
    is followed down from the horizon; its lowest row is a sight line nothing nearer may stand
    above. Where that line dips min_drop_deg or more, cells outside `keep` are held under it
    (less margin_deg), the limit smoothed over smooth_deg of azimuth so its ends are ramps.
    Heights are relative to the eye. Returns (heights, cells lowered, (min, max) dip in degrees)."""
    from pipeline.panorama_segmentation.panorama_region_result import RegionType

    h, w = metric_depth.shape
    tm = np.asarray(type_map)
    if tm.shape != (h, w):
        from PIL import Image as _PILImage
        tm = np.asarray(_PILImage.fromarray(np.rint(tm).astype(np.uint8)).resize((w, h), _PILImage.NEAREST))
    tm = np.rint(tm).astype(np.int32)
    sky = tm == int(RegionType.SKY)
    far = (metric_depth >= 0.98 * far_start_m) & ~sky & (tm != int(RegionType.WATER))
    r0 = h // 2
    through = far[r0:] | sky[r0:]                       # rows a far sight line may pass through
    run = np.cumprod(through, axis=0).astype(bool) & far[r0:]
    rows = np.arange(h - r0)[:, None]
    last = np.where(run, rows, -1).max(axis=0)          # lowest far row under the horizon, per column
    # No steeper than 35 deg: a far reading nearer the nadir than that is a depth error.
    dip = np.minimum(np.where(last >= 0, (last + 1) * 180.0 / h, 0.0), 35.0)
    gated = dip >= min_drop_deg
    if not gated.any():
        return hm, 0, (0.0, 0.0)
    # Limit angle per column: below the horizon by (dip - margin) where gated, a harmless
    # +20 deg elsewhere; smoothed round the circle.
    lim = np.where(gated, -(dip + margin_deg), 20.0)
    k = max(3, int(round(smooth_deg / 360.0 * w)) | 1)
    ring = np.concatenate([lim[-k:], lim, lim[:k]])
    lim = np.convolve(ring, np.ones(k) / k, mode="same")[k:-k]
    n = hm.shape[0]
    axis = (np.arange(n, dtype=np.float32) + 0.5) / n * grid_size_m - grid_size_m / 2.0
    zz, xx = np.meshgrid(axis, axis, indexing="ij")
    col = np.clip(((np.arctan2(xx, zz) / (2.0 * np.pi) + 0.5) * w).astype(np.intp), 0, w - 1)
    cap = np.hypot(xx, zz) * np.tan(np.radians(lim[col])).astype(np.float32)
    low = hm > cap
    if keep is not None:
        low &= ~np.asarray(keep, dtype=bool)
    out = np.where(low, cap, hm).astype(hm.dtype)
    return out, int(low.sum()), (float(dip[gated].min()), float(dip[gated].max()))


class TerrainReconstructionConfiguration(PipelineStageConfiguration):
    def __init__(
        self,
        name: str,
        device: torch.device,
        torch_dtype: Any,
        log: Logger,
        keys=None,
        seed: int = 0,
        solve_resolution: int = 512,
        max_relief_inflation: float = 4.0,
        ridge_min_anchor_distance: float = 0.5,
        ridge_max_slope_angle_deg: float = 38.0,
        ridge_override_min_distance_m: float = 30.0,
        ridge_override_feather_m: float = 15.0,
        ridge_max_metric_depth_m: float = 0.0,
        ridge_anchor_per_point: bool = True,
        ridge_crest_sample_rows: tuple = (12, 24),
        meadow_restore_factor: float = 0.25,
        restore_blur_m: float = 1.0,
        river_valley_depth: float = 0.5,
        river_drop_per_segment: float = 0.05,
        lake_y_range_threshold: float = 0.3,
        upsample_noise_amplitude: float = 0.02,
        upsample_noise_octaves: int = 3,
        # Cliff handling: cliff strength is a [0,1] map combining (a) measured
        # slope on directly-observed terrain (HEIGHT_MAP_OBSERVED_MASK) —
        # trustworthy ground truth, strongest close to the camera, taken as the
        # stronger of the inter-cell gradient and the intra-cell relief measured
        # before HeightMapGenerator's binning step averaged it away — and (b)
        # distant ridge-chain silhouette jaggedness, the only steepness signal
        # available beyond depth range. It relaxes the max-slope envelope locally
        # and restores measured detail the coarse solve would otherwise smooth away.
        cliff_slope_angle_low_deg: float = 50.0,
        cliff_slope_angle_high_deg: float = 75.0,
        cliff_max_slope_angle_deg: float = 82.0,
        # Cliff-top shelf: a directly-observed cliff face (measured_cliff) whose top
        # edge borders occluded terrain (the camera never saw over the edge) would
        # otherwise leave that plateau as free nodes with no local anchor, letting
        # the harmonic solve ramp it down toward whatever low ground happens to be
        # fixed nearby. Instead, project a shallow "shelf" outward from each cliff
        # blob's crest and pin any free cell the shelf would place above its current
        # value -- same "push up only" mechanism as the ridge slope envelope above,
        # just with a near-flat angle instead of a steep talus descent.
        cliff_shelf_angle_deg: float = 8.0,
        cliff_shelf_crest_percentile: float = 85.0,
        cliff_shelf_min_blob_cells: int = 20,
        # Both envelopes above (ridge talus cone, cliff-top shelf) are built from
        # distance_transform_edt against a *nearest-crest* lookup -- exact right up
        # to the crest source's own extent, but wherever the nearest crest source
        # is itself an extended, roughly straight run of anchor points (e.g. a
        # ridge-chain segment spanning tens of metres of azimuth at the shell
        # radius, not a single point), the envelope's own "am I still influenced
        # by this crest" edge inherits that near-straight-line shape too --
        # visible as an axis-aligned-looking box/seam in the reconstructed
        # heightmap, sharpest exactly at a crest segment's own endpoint (where
        # nearest-crest hands off to a different, competing source). A small blur
        # on profile_best before it's used to decide/set fixed nodes softens that
        # handoff into a gradual transition instead of a hard step for the solve
        # to carry forward. 0 disables (the previous, unsmoothed behaviour).
        envelope_smooth_m: float = 3.0,
        # Neither envelope has any notion of "too close to the camera to assume
        # this" -- a real, correctly-identified summit's own worst-case talus
        # slope (elevation / tan(ridge_max_slope_angle_deg)) routinely reaches
        # 60-70+ m from its own crest, easily covering the *entire* grid back to
        # the camera itself for a summit within ordinary anchoring range. That
        # residual "the mountain's slope hasn't fully bottomed out yet" elevation
        # then gets hard-pinned as a Dirichlet boundary right at the camera's own
        # position -- measured on one capture: 0.65 m raw -> 5.2 m reconstructed,
        # flattened into a plateau (std dropping to ~0.09 m), even with only the
        # correctly-identified real summit anchored (see prominence_min_m above).
        # A distant mountain's steepest-plausible-slope assumption is a reasonable
        # prior for genuinely unobserved *mid-range* terrain, but it's a *worse*
        # prior than the one this pipeline already has specifically for the area
        # right around the camera (the nadir flat-ground disc + real sparse
        # observed coverage -- see HeightMapGenerator's flat_prior_mask) -- that
        # more specific prior should always win. Neither envelope is allowed to
        # pin a free node within this radius of the camera at all, regardless of
        # what its projected profile says; the harmonic solve interpolates that
        # zone from real nearby data (or the flat prior) instead, same as if no
        # envelope existed there. Matches the same "camera_dist_m >=" gating
        # pattern already used for ridge_override_min_distance_m below.
        envelope_min_radius_m: float = 15.0,
        # How far from its own crest either envelope is allowed to pin anything.
        #
        # Both envelopes are LOWER BOUNDS, not predictions: "terrain this close to
        # a crest of height H cannot have descended below H - dist*tan(theta),
        # because nothing sustains a slope steeper than theta." That bound is
        # tight right below the crest and gets looser with every metre, until it
        # says nothing at all (the cone reaches the ground and keeps going).
        # Pinning it as a hard Dirichlet boundary asserts the terrain sits exactly
        # ON the bound -- i.e. that it descends at its steepest sustainable rate,
        # without interruption, the whole way -- which is only a defensible
        # reading of the evidence near the crest.
        #
        # Nothing previously bounded that reach. A 54 m crest at 70 m with the
        # 38 deg talus angle has a 69 m run-out, so its cone still carried 15-20 m
        # of elevation when it arrived back at the camera, and got pinned there:
        # measured on one capture, 91% of the 15-20 m annulus around the camera
        # was pinned above 1 m, at 15-20 m of fabricated elevation, sitting on top
        # of directly-observed ground that averaged -0.09 m in the same band. That
        # ring read as a complete second mountain encircling the viewer, with the
        # real one behind it. envelope_min_radius_m carved out a small disc at the
        # camera but did nothing about the reach itself -- it just moved where the
        # fabricated ring started.
        #
        # Past envelope_max_reach_m the envelope tapers back to the observed
        # height over envelope_reach_feather_m (a hard cutoff would just relocate
        # the ring to the cutoff radius), and beyond that proposes nothing, so the
        # harmonic solve interpolates from real data and ridge anchors as if no
        # envelope existed there. 0 disables the limit (the old, unbounded
        # behaviour).
        envelope_max_reach_m: float = 25.0,
        envelope_reach_feather_m: float = 10.0,
        # Radial-spoke removal. The equirectangular->grid projection maps each
        # panorama COLUMN onto a radial line, so a per-column depth bias (the depth
        # model is noisier column-to-column than it is smooth along a column) turns
        # into a radial streak -- a "spoke". Those land in the observed data and get
        # pinned as Dirichlet BCs (measured: ~89% of solve nodes are fixed), so the
        # harmonic solve cannot remove them. This pass subtracts only the tangential
        # (per-azimuth) high-frequency component, computed as a polar round-trip
        # DIFFERENCE so the polar-resample error cancels (a naive resample injects
        # ~1.2 m of concentric-ring artifact; the spoke component itself is ~0.2 m).
        # Radial detail and large angular features (mountains span tens of degrees)
        # are preserved. Gaussian sigma in degrees of azimuth; 0 disables.
        despoke_angular_sigma_deg: float = 3.0,
        # Never touch the nadir singularity (azimuth is undefined at r=0); the
        # correction ramps in from despoke_min_radius_m over despoke_feather_m.
        despoke_min_radius_m: float = 4.0,
        despoke_feather_m: float = 3.0,
    ):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        self.solve_resolution = solve_resolution
        # Ceiling on how far this stage may inflate the measured height span, as a
        # multiple of it. See the "Relief inflation ceiling" block in run().
        self.max_relief_inflation = float(max_relief_inflation)
        self.ridge_min_anchor_distance = ridge_min_anchor_distance
        self.ridge_max_slope_angle_deg = ridge_max_slope_angle_deg
        self.ridge_override_min_distance_m = ridge_override_min_distance_m
        self.ridge_override_feather_m = ridge_override_feather_m
        # Judge the photographed part of a ridge chain point by point (see the loop
        # in run()): one chain can trace the whole horizon, and its median depth is
        # then the outpainted far content while the photographed headlands inside it
        # are measured well inside the grid. The crest pixel reads the sky's depth, so
        # each point's range is the median of the metric depth these rows under it.
        self.ridge_anchor_per_point = bool(ridge_anchor_per_point)
        self.ridge_crest_sample_rows = tuple(int(v) for v in ridge_crest_sample_rows)
        # A ridge chain whose METRIC depth (PANORAMA_DEPTH_METRIC, before the far
        # range was compressed into the grid) is beyond this is not raised in the
        # grid at all: it is the far field, and FarFieldBackdropStage stands it up
        # at its own scale behind the grid. 0 means the grid's half-size. Without
        # this the kilometre-away mountain was pulled into the 60-100 m band and
        # modelled as a ring of rock around the meadow. 0 means the far-field start
        # Panorama Depth Calibration measured (FAR_FIELD_START_M), falling back to
        # the grid's half-size.
        self.ridge_max_metric_depth_m = float(ridge_max_metric_depth_m)
        self.meadow_restore_factor = float(meadow_restore_factor)
        self.restore_blur_m = float(restore_blur_m)
        self.river_valley_depth = river_valley_depth
        self.river_drop_per_segment = river_drop_per_segment
        self.lake_y_range_threshold = lake_y_range_threshold
        self.upsample_noise_amplitude = upsample_noise_amplitude
        self.upsample_noise_octaves = upsample_noise_octaves
        self.cliff_slope_angle_low_deg = cliff_slope_angle_low_deg
        self.cliff_slope_angle_high_deg = cliff_slope_angle_high_deg
        self.cliff_max_slope_angle_deg = cliff_max_slope_angle_deg
        self.cliff_shelf_angle_deg = cliff_shelf_angle_deg
        self.cliff_shelf_crest_percentile = cliff_shelf_crest_percentile
        self.cliff_shelf_min_blob_cells = cliff_shelf_min_blob_cells
        self.envelope_smooth_m = envelope_smooth_m
        self.envelope_min_radius_m = envelope_min_radius_m
        self.envelope_max_reach_m = envelope_max_reach_m
        self.envelope_reach_feather_m = envelope_reach_feather_m
        self.despoke_angular_sigma_deg = despoke_angular_sigma_deg
        self.despoke_min_radius_m = despoke_min_radius_m
        self.despoke_feather_m = despoke_feather_m


class TerrainReconstructionStage(PipelineStage):
    """
    Builds a globally coherent heightmap via harmonic interpolation.

    Observed terrain, ridge anchors, rivers, and water bodies become Dirichlet
    boundary conditions; the solver finds the unique smooth surface through all
    of them. Mountains reach their correct elevation because their nodes are
    pinned directly — no weight tuning required.
    """

    @classmethod
    def config_class(cls) -> type[TerrainReconstructionConfiguration]:
        return TerrainReconstructionConfiguration

    def __init__(self, config: TerrainReconstructionConfiguration) -> None:
        super().__init__(config)

    def run(self, context: PipelineContext) -> PipelineContext:
        cfg: TerrainReconstructionConfiguration = self.config
        task = self.create_progress(4, "Terrain Reconstruction…")

        # ── Load inputs ───────────────────────────────────────────────────────
        hm_depth = context.input_depth(ContextKey.HEIGHT_MAP)
        if hm_depth is None:
            self.log_warning("No height map — skipping terrain reconstruction")
            self.finish_progress(task)
            return context

        heightmap = hm_depth.depth.copy()   # (H, W) float32, Y in metres
        H, W = heightmap.shape

        relief_depth = context.input_depth(ContextKey.HEIGHT_MAP_CELL_RELIEF)
        cell_relief = (
            relief_depth.depth if relief_depth is not None and relief_depth.depth.shape == (H, W)
            else None
        )

        slope_depth = context.input_depth(ContextKey.HEIGHT_MAP_CELL_SLOPE)
        cell_slope_deg = (
            slope_depth.depth if slope_depth is not None and slope_depth.depth.shape == (H, W)
            else None
        )

        # True observed mask: cells with a genuine direct point-cloud measurement,
        # independent of HEIGHT_MAP_CERTAINTY's distance-based decay (see
        # HeightMapGenerator.generate docstring). This is what "was this cell
        # actually observed" means throughout this stage -- certainty answers "how
        # much do we trust it," not "do we have it."
        observed_depth = context.input_depth(ContextKey.HEIGHT_MAP_OBSERVED_MASK)
        true_observed = (
            observed_depth.depth.astype(bool) if observed_depth is not None and observed_depth.depth.shape == (H, W)
            else np.zeros((H, W), dtype=bool)
        )

        # Broader than true_observed: also True for the nadir disc's ramp band,
        # which true_observed excludes for elevation hard-pinning purposes (see
        # HeightMapGenerator.generate) even though those cells came from a genuine
        # depth sample with a genuinely correct cached panorama UV. Used below only
        # for the HEIGHT_MAP_PANO_UV_TRUST_MASK publish, never for fixed_mask/
        # restore_mask -- those must keep using true_observed so the ramp band still
        # isn't hard-pinned or spliced back in as elevation ground truth. Falls back
        # to true_observed if absent so an older cached context still works.
        real_sample_depth = context.input_depth(ContextKey.HEIGHT_MAP_REAL_SAMPLE_MASK)
        real_sample_mask = (
            real_sample_depth.depth.astype(bool)
            if real_sample_depth is not None and real_sample_depth.depth.shape == (H, W)
            else true_observed
        )

        # HEIGHT_MAP_CERTAINTY: continuous real-data trust (see
        # HeightMapGenerator._build_certainty). Used below to scale how hard the
        # "Restore observed data" step reverts to the raw measured value -- see
        # that section for why a purely binary true_observed restore is wrong.
        certainty_depth = context.input_depth(ContextKey.HEIGHT_MAP_CERTAINTY)
        certainty = (
            certainty_depth.depth.astype(np.float32)
            if certainty_depth is not None and certainty_depth.depth.shape == (H, W)
            else np.ones((H, W), dtype=np.float32)
        )

        params = context.input_object(ContextKey.HEIGHT_MAP_PARAMS) or {}
        grid_size = float(params.get("grid_size_meters", 100.0))

        ridge_chains = context.input_object(ContextKey.MOUNTAIN_RIDGE_CHAINS) or []

        # ── Cliff mask ───────────────────────────────────────────────────────
        # measured_cliff: from directly-observed, high-certainty terrain — real
        # steep gradient in the height map itself is trustworthy ground truth,
        # and is the dominant signal close to the camera where depth is best.
        # distant_cliff: ridge-chain silhouette jaggedness, the only steepness
        # signal available for mountains beyond depth range (no ground samples
        # to measure a slope from out there).
        measured_cliff = TerrainReconstructionStage._measured_slope_cliff_strength(
            heightmap, true_observed, grid_size / H,
            angle_low_deg=cfg.cliff_slope_angle_low_deg,
            angle_high_deg=cfg.cliff_slope_angle_high_deg,
            cell_relief=cell_relief,
            cell_slope_deg=cell_slope_deg,
        )
        distant_cliff = ridge_chain_jaggedness_map(ridge_chains, H, W, grid_size)
        cliff_mask = np.maximum(measured_cliff, distant_cliff).astype(np.float32)
        context.add_depth(ContextKey.CLIFF_MASK, Depth(cliff_mask))
        self.log_info(
            f"Cliff mask: measured {int((measured_cliff > 0.1).sum())} px "
            f"(incl. intra-cell relief: {'yes' if cell_relief is not None else 'no'}, "
            f"plane-fit slope: {'yes' if cell_slope_deg is not None else 'no'}), "
            f"distant {int((distant_cliff > 0.1).sum())} px "
            f"(gated on direct observation, "
            f"{cfg.cliff_slope_angle_low_deg:.0f}–{cfg.cliff_slope_angle_high_deg:.0f}°)"
        )
        if self.temp is not None:
            Depth(cliff_mask).save_debug_image(self.temp / "cliff_mask.png")

        # ── Downsample to solve_resolution ────────────────────────────────────
        solve_res = min(cfg.solve_resolution, H, W)
        if solve_res < H:
            scale = solve_res / H
            hm_s = nd_zoom(heightmap, (scale, scale), order=1).astype(np.float64)
        else:
            hm_s = heightmap.astype(np.float64)
        H_s, W_s = hm_s.shape
        cell_size_m = grid_size / H_s

        self.log_info(f"Terrain reconstruction: solving at {H_s}×{W_s} (original {H}×{W})")
        self.advance_progress(task)

        # ── Initialise fixed-elevation grid and mask ──────────────────────────
        # fixed_elev: what each fixed node is held at (starts from observed HM)
        # fixed_mask: True → hold that cell at fixed_elev in the solve. Driven by
        # true_observed (a real point-cloud measurement), not certainty -- certainty
        # decays with distance and would leave most real terrain beyond ~43 m
        # unpinned, treated identically to an unobserved gap.
        fixed_elev = hm_s.copy()
        fixed_mask = TerrainReconstructionStage._downsample_observed_max(true_observed, H_s, W_s)
        # Snapshot of "was this cell trusted as observed ground truth" before ridge
        # anchors/overrides start mutating fixed_mask below -- needed so the ridge
        # override step (see "Ridge override of observed data") can tell an
        # originally-observed cell apart from one a ridge anchor pins directly.
        observed_fixed_mask_s = fixed_mask.copy()

        x_half = z_half = grid_size / 2.0

        def world_to_grid(xyz: np.ndarray):
            """Project world XYZ array (N,3) → (rows, cols) on the solve grid."""
            col = np.clip((xyz[:, 0] + x_half) / grid_size * (W_s - 1), 0, W_s - 1)
            row = np.clip((xyz[:, 2] + z_half) / grid_size * (H_s - 1), 0, H_s - 1)
            return row.round().astype(np.int32), col.round().astype(np.int32)

        # Per-cell horizontal distance from the camera (grid origin), used to keep
        # the ridge override below from reaching into near-camera real geometry --
        # see "Ridge override of observed data".
        _grid_x = np.linspace(-x_half, x_half, W_s)
        _grid_z = np.linspace(-z_half, z_half, H_s)
        camera_dist_m = np.hypot(_grid_x[None, :], _grid_z[:, None])

        # ── Ridge anchors: distant mountain chains ────────────────────────────
        # Foreground chains (close to camera) are already captured by the high-
        # confidence observed terrain; anchoring them would conflict with the
        # rising slope toward the mountains.
        cliff_mask_s = (
            nd_zoom(cliff_mask, (H_s / H, W_s / W), order=1) if (H_s, W_s) != (H, W)
            else cliff_mask
        ).astype(np.float64)
        # Measured-only (no distant ridge-silhouette jaggedness mixed in), since the
        # shelf mechanism below needs blobs with real elevation data behind them --
        # distant_cliff has no ground truth to anchor a crest to.
        measured_cliff_s = (
            nd_zoom(measured_cliff, (H_s / H, W_s / W), order=1) if (H_s, W_s) != (H, W)
            else measured_cliff
        ).astype(np.float64)
        min_anchor_m = cfg.ridge_min_anchor_distance * z_half
        n_anchored, n_skipped = 0, 0

        metric_depth = context.input_depth(ContextKey.PANORAMA_DEPTH_METRIC)
        far_start = context.input_object(ContextKey.FAR_FIELD_START_M)
        # Chains inside the grid are this stage's, however saturated their depth:
        # the Far Field Backdrop starts at the grid's edge (see that stage), so a
        # chain skipped here for being "beyond the far start" but inside the grid
        # would be nowhere. The far start only ever moves the limit outward.
        metric_limit = (
            cfg.ridge_max_metric_depth_m if cfg.ridge_max_metric_depth_m > 0
            else max(float(far_start or 0.0), z_half)
        )
        n_far = 0
        n_far_points = 0

        def chain_metric_depth(chain: np.ndarray) -> "float | None":
            """Median metric depth of the panorama pixels this chain was lifted from."""
            if metric_depth is None:
                return None
            dh, dw = metric_depth.depth.shape[:2]
            lon = np.arctan2(chain[:, 0], chain[:, 2])
            lat = np.arctan2(chain[:, 1], np.hypot(chain[:, 0], chain[:, 2]).clip(1e-6))
            cols = np.clip(((lon / (2.0 * np.pi) + 0.5) * dw).astype(int), 0, dw - 1)
            rows = np.clip(((0.5 - lat / np.pi) * dh).astype(int), 0, dh - 1)
            d = metric_depth.depth[rows, cols]
            d = d[np.isfinite(d) & (d > 0)]
            return float(np.median(d)) if d.size else None

        def chain_point_ranges(chain: np.ndarray) -> "np.ndarray | None":
            """Per point: the metric range of the panorama a few rows under the
            crest (the crest pixel itself carries the sky's depth), NaN where the
            reading is missing or saturated."""
            if metric_depth is None:
                return None
            dh, dw = metric_depth.depth.shape[:2]
            lon = np.arctan2(chain[:, 0], chain[:, 2])
            lat = np.arctan2(chain[:, 1], np.hypot(chain[:, 0], chain[:, 2]).clip(1e-6))
            cols = np.clip(((lon / (2.0 * np.pi) + 0.5) * dw).astype(int), 0, dw - 1)
            rows = np.clip(((0.5 - lat / np.pi) * dh).astype(int), 0, dh - 1)
            lo, hi = cfg.ridge_crest_sample_rows
            samples = np.stack([metric_depth.depth[np.clip(rows + k, 0, dh - 1), cols]
                                for k in range(int(lo), int(hi) + 1, 4)], axis=0).astype(np.float64)
            d_max = float(np.nanmax(metric_depth.depth)) if np.isfinite(metric_depth.depth).any() else 0.0
            samples = np.where(np.isfinite(samples) & (samples > 0) & (samples < 0.97 * d_max), samples, np.nan)
            with np.errstate(all="ignore"):
                return np.nanmedian(samples, axis=0)

        from util.captured_cone import captured_cone_from_context
        cone = captured_cone_from_context(context, 2, 1) if metric_depth is not None else None
        n_points_dropped = 0
        n_relifted = 0
        anchored_chains: list[np.ndarray] = []
        for raw_chain in ridge_chains:
            chain = np.asarray(raw_chain, dtype=np.float32)
            if len(chain) < 2:
                continue
            horiz = np.sqrt(chain[:, 0] ** 2 + chain[:, 2] ** 2)
            if float(np.median(horiz)) < min_anchor_m:
                n_skipped += 1
                continue
            d_metric = chain_metric_depth(chain)
            if d_metric is not None and d_metric > metric_limit:
                if not (cfg.ridge_anchor_per_point and cone is not None):
                    n_far += 1
                    continue
                # The chain as a whole is far, but the photographed part of it may
                # not be: Shark Fin's headlands stand 115-190 m under their crests
                # while the horizon chain they belong to runs round the outpainted
                # 360 degrees. Keep the points inside the cone whose range under
                # the crest lies inside the grid, moved out to that range.
                r_pt = chain_point_ranges(chain)
                lon_deg = np.degrees(np.arctan2(chain[:, 0], chain[:, 2]))
                near = (np.isfinite(r_pt) & (r_pt <= min(metric_limit, 0.95 * z_half))
                        & (np.abs(lon_deg) <= cone.hfov_deg / 2.0))
                if near.sum() < 2:
                    n_far += 1
                    continue
                scale = (r_pt[near] / horiz[near].clip(1e-6)).astype(np.float32)
                chain = chain[near] * scale[:, None]   # y = r tan(lat) scales with r too
                horiz = horiz[near] * scale
                n_relifted += int(near.sum())
                n_far += 1   # the rest of the chain still goes to the far field
            elif cfg.ridge_anchor_per_point and cone is not None:
                # The chain as a whole is near -- Rainier's runs round the whole
                # outpainted 360 along the meadow's horizon at 22 m -- but the
                # photographed part of it carries the mountain: points whose range
                # under the crest is saturated or beyond the limit go to the far
                # field, the rest anchor.
                r_pt = chain_point_ranges(chain)
                if r_pt is not None:
                    far_pt = ~np.isfinite(r_pt) | (r_pt > metric_limit)
                    if far_pt.any():
                        n_far_points += int(far_pt.sum())
                        chain = chain[~far_pt]
                        horiz = horiz[~far_pt]
                        if len(chain) < 2:
                            n_far += 1
                            continue
            # A chain can clear the median-distance qualification above while
            # still dipping past individual points close to the camera (noisy
            # silhouette tracing) -- anchoring those as hard Dirichlet BCs pins
            # near-camera terrain to a far-away chain's elevation, producing the
            # same near-camera spike failure mode ridge_override_min_distance_m
            # guards against below. Drop just the close points; the rest of the
            # chain still anchors normally.
            near_camera = horiz < cfg.ridge_override_min_distance_m
            if near_camera.any():
                n_points_dropped += int(near_camera.sum())
                chain = chain[~near_camera]
                if len(chain) == 0:
                    n_skipped += 1
                    continue
            rows_c, cols_c = world_to_grid(chain)
            fixed_mask[rows_c, cols_c] = True
            fixed_elev[rows_c, cols_c] = chain[:, 1].astype(np.float64)  # Y = elevation
            n_anchored += 1
            anchored_chains.append(chain)

        self.log_info(
            f"Ridge chains: {n_anchored} anchored (≥{min_anchor_m:.0f} m), "
            f"{n_skipped} foreground skipped, {n_points_dropped} near-camera "
            f"point(s) dropped (<{cfg.ridge_override_min_distance_m:.0f} m), "
            f"{n_far} beyond {metric_limit:.0f} m metric handed to the far-field backdrop"
            + (f"; {n_relifted} photographed point(s) of those re-lifted to their measured range inside the grid"
               if n_relifted else "")
            + (f"; {n_far_points} point(s) of anchored chains beyond {metric_limit:.0f} m handed to the far-field backdrop"
               if n_far_points else "")
        )
        context.add_object(ContextKey.MOUNTAIN_RIDGE_CHAINS_ANCHORED,
                           [np.asarray(c, dtype=float).tolist() for c in anchored_chains])

        # ── Critical-slope envelope ───────────────────────────────────────────
        # The harmonic solve with only crest nodes produces a smooth ramp whose
        # shape depends on whatever other fixed nodes surround it. Pinning slope
        # nodes under a physical maximum-slope constraint gives the solver the
        # correct gradient: we know the crest elevation exactly, and the steepest
        # a natural mountain can sustain is roughly the angle of repose for the
        # dominant material (~35° loose talus, ~38–45° consolidated rock).
        # From each crest pixel, elevation must drop by at least tan(θ) metres per
        # horizontal metre — this is the tightest envelope consistent with the
        # observed crest heights without assuming any particular cross-sectional
        # shape (Gaussian, parabola, etc.).
        # profile_best is shared by the ridge envelope below and the cliff-shelf
        # envelope that follows it -- both only ever raise a free cell's floor, so
        # accumulating into one array before applying means whichever mechanism
        # implies the higher floor for a given cell wins, regardless of which one
        # runs first. Applying each separately would let the first mechanism to
        # touch a cell "claim" it via ~fixed_mask, silently discarding a higher
        # floor the other mechanism would have proposed for the same cell.
        profile_best = np.full((H_s, W_s), -np.inf)

        def taper_by_reach(profile: np.ndarray, dist_m: np.ndarray) -> np.ndarray:
            """
            Fade an envelope profile back to the observed surface as it gets far
            from its own crest -- see envelope_max_reach_m for why an unbounded
            lower bound must not be pinned as an equality.

            Blends toward hm_s (the untouched downsampled observation), not
            toward fixed_elev: fixed_elev has already had ridge anchors written
            into it, and the question here is "what would this cell be if this
            envelope never spoke," which is the observation. Once the profile
            equals hm_s the `profile > fixed_elev + 0.1` tests downstream stop
            firing on their own, so the envelope disables itself smoothly rather
            than needing a separate mask.
            """
            if cfg.envelope_max_reach_m <= 0.0:
                return profile
            feather = max(cfg.envelope_reach_feather_m, 1e-6)
            w = np.clip(
                (cfg.envelope_max_reach_m + feather - dist_m) / feather, 0.0, 1.0
            )
            return hm_s + w * (profile - hm_s)

        if cfg.ridge_max_slope_angle_deg > 0.0 and n_anchored > 0:
            # Spatially-varying envelope angle: talus angle everywhere, ramped up
            # to cliff_max_slope_angle_deg wherever the cliff mask says this patch
            # of ridgeline is a steep face rather than a scree slope.
            envelope_angle = cfg.ridge_max_slope_angle_deg + (
                cfg.cliff_max_slope_angle_deg - cfg.ridge_max_slope_angle_deg
            ) * cliff_mask_s
            max_slope_tan_map = np.tan(np.radians(envelope_angle))

            # Only the chains that were anchored, as they were anchored: a chain
            # handed to the far field (or the far part of one whose photographed
            # points were re-lifted) is not a crest in this grid, and walking the
            # raw chains here built a ridge ring round the viewer at the shell's
            # radius from the whole outpainted horizon.
            for chain in anchored_chains:
                rows_c, cols_c = world_to_grid(chain)

                # Per-cell crest elevation (max where multiple chain points overlap)
                crest_elev_map = np.zeros((H_s, W_s), dtype=np.float64)
                np.maximum.at(crest_elev_map, (rows_c, cols_c), chain[:, 1].astype(np.float64))
                crest_mask = np.zeros((H_s, W_s), dtype=bool)
                crest_mask[rows_c, cols_c] = True

                dist_px, src = distance_transform_edt(~crest_mask, return_indices=True)
                nearest_elev = crest_elev_map[src[0], src[1]]
                dist_m = dist_px * cell_size_m
                # Linear cone: elevation drops at max_slope_tan m/m from the crest.
                # The tangent is taken at each destination cell (not the crest), so
                # steep-marked terrain below/beside the crest still gets the relaxed
                # cap even though the crest pixel itself may be tame.
                profile = taper_by_reach(nearest_elev - dist_m * max_slope_tan_map, dist_m)
                profile_best = np.maximum(profile_best, profile)

        # ── Ridge override of observed data ───────────────────────────────────
        # Distant mountain ridge chains come from the sky-terrain silhouette, a
        # completely different (and, at range, more reliable) signal than the
        # monocular/point-cloud depth that produced the height map -- depth
        # estimation is at its weakest exactly out where ridge_min_anchor_distance
        # requires a chain to be before it's used at all. true_observed's binary
        # "was there a real sample here" carries no distance/certainty decay, so a
        # noisy far-range depth reading can otherwise sit as an unmovable Dirichlet
        # BC even when the ridge envelope says this location should be much higher
        # (e.g. a false valley cut into what the silhouette confirms is a
        # mountainside). Captured as its own snapshot (pre-shelf) so only the ridge
        # envelope -- not the cliff-shelf mechanism below, which targets
        # near-camera measured cliffs and should keep protecting observed data --
        # gets this authority to override real depth samples.
        #
        # Gated on ridge_override_min_distance_m: the linear talus cone from a
        # tall/close ridge anchor is still large at short range (e.g. a crest
        # anchored right at the lowered ridge_min_anchor_distance and multiple
        # competing ridge directions around a 360° panorama can together push the
        # envelope well above real ground for tens of metres around the camera),
        # so without a floor here the override reaches in and overwrites good
        # near-camera measured terrain -- surfacing as unrealistic elevation
        # spikes and mismatched crossing seams close to the user. The override is
        # only meant to correct far terrain depth estimation is weak on, so cells
        # nearer than this stay on real observed data no matter what the envelope
        # implies.
        #
        # ridge_override_feather_m ramps the override in linearly over the band
        # [ridge_override_min_distance_m, +feather] instead of switching it on at
        # full strength right at the distance floor -- a hard on/off still leaves
        # a visible step where real ground jumps straight to the envelope's
        # value at that one radius. Cells at/beyond min_distance + feather get
        # the full override, same as before; cells inside min_distance never do.
        ridge_profile_only = profile_best.copy()
        observed_override = (
            observed_fixed_mask_s
            & (ridge_profile_only > fixed_elev + 0.1)
            & np.isfinite(ridge_profile_only)
            & (camera_dist_m >= cfg.ridge_override_min_distance_m)
        )
        if observed_override.any():
            feather_m = max(cfg.ridge_override_feather_m, 1e-6)
            blend_weight = np.clip(
                (camera_dist_m - cfg.ridge_override_min_distance_m) / feather_m, 0.0, 1.0
            )
            w = blend_weight[observed_override]
            fixed_elev[observed_override] = (
                fixed_elev[observed_override] * (1.0 - w) + ridge_profile_only[observed_override] * w
            )
        self.log_info(
            f"Ridge override: {int(observed_override.sum())} observed node(s) "
            f"blended toward the mountain ridge envelope over "
            f"{cfg.ridge_override_min_distance_m:.0f}–"
            f"{cfg.ridge_override_min_distance_m + cfg.ridge_override_feather_m:.0f} m "
            f"(trusted over raw depth beyond that)"
        )

        # ── Cliff-top shelf ────────────────────────────────────────────────────
        # A directly-observed cliff face (measured_cliff) whose top edge borders
        # occluded terrain -- the camera saw the face but never the plateau beyond
        # its top -- leaves that plateau as free nodes with no local anchor, so the
        # harmonic solve ramps it down toward whatever low ground happens to be
        # fixed nearby (usually the base of the cliff). Anchor a shallow shelf
        # outward from each cliff blob's crest so those cells settle near the
        # cliff-top elevation instead.
        if cfg.cliff_shelf_angle_deg > 0.0 and measured_cliff.any():
            cliff_blobs, n_cliff_blobs = label(
                measured_cliff_s > 0.5, structure=np.ones((3, 3))
            )
            # Fixed (observed) cells that border free (occluded) territory -- the
            # true observed/occluded boundary, cheaper and more robust than
            # computing a per-cell gradient direction.
            free_adjacent = binary_dilation(~fixed_mask, structure=np.ones((3, 3))) & fixed_mask

            shelf_crest_mask = np.zeros((H_s, W_s), dtype=bool)
            shelf_crest_elev_map = np.zeros((H_s, W_s), dtype=np.float64)
            n_shelf_blobs = 0

            for blob_id in range(1, n_cliff_blobs + 1):
                blob_mask = cliff_blobs == blob_id
                if int(blob_mask.sum()) < cfg.cliff_shelf_min_blob_cells:
                    continue
                elev_cutoff = np.percentile(fixed_elev[blob_mask], cfg.cliff_shelf_crest_percentile)
                candidate = blob_mask & (fixed_elev >= elev_cutoff) & free_adjacent
                if not candidate.any():
                    continue
                # Collapse to one median elevation per blob rather than trusting
                # individual pixels: grazing-incidence depth noise is worst right
                # at a cliff's top edge, exactly the cells being selected here.
                shelf_crest_mask[candidate] = True
                shelf_crest_elev_map[candidate] = np.median(fixed_elev[candidate])
                n_shelf_blobs += 1

            if shelf_crest_mask.any():
                dist_px, src = distance_transform_edt(~shelf_crest_mask, return_indices=True)
                nearest_elev = shelf_crest_elev_map[src[0], src[1]]
                dist_m = dist_px * cell_size_m
                shelf_profile = taper_by_reach(
                    nearest_elev - dist_m * np.tan(np.radians(cfg.cliff_shelf_angle_deg)),
                    dist_m,
                )
                profile_best = np.maximum(profile_best, shelf_profile)
                self.log_info(
                    f"Cliff shelf: {n_shelf_blobs} crest blob(s) "
                    f"(angle={cfg.cliff_shelf_angle_deg:.0f}°, "
                    f"crest ≥ p{cfg.cliff_shelf_crest_percentile:.0f} of blob)"
                )
                if self.temp is not None:
                    Depth(shelf_crest_mask.astype(np.float32)).save_debug_image(
                        self.temp / "cliff_shelf_crest.png"
                    )
                    Depth(
                        np.where(np.isfinite(shelf_profile), shelf_profile, 0.0).astype(np.float32)
                    ).save_debug_image(self.temp / "cliff_shelf_profile.png")

        # Soften the envelope handoff -- see envelope_smooth_m's own docstring.
        # NaN/inf-aware weighted blur (same idiom as HeightMapGenerator's
        # label_smooth_sigma): only ever averages cells profile_best actually
        # has a finite value at, so an area with no envelope coverage at all
        # stays -inf (never applied) rather than getting dragged toward 0 by
        # neighbouring -inf cells.
        if cfg.envelope_smooth_m > 0:
            finite = np.isfinite(profile_best)
            if finite.any():
                sigma_cells = cfg.envelope_smooth_m / cell_size_m
                filled = np.where(finite, profile_best, 0.0).astype(np.float64)
                weight = finite.astype(np.float64)
                blurred_sum = gaussian_filter(filled, sigma=sigma_cells)
                blurred_weight = gaussian_filter(weight, sigma=sigma_cells)
                profile_best = np.divide(
                    blurred_sum, blurred_weight,
                    out=np.full_like(profile_best, -np.inf),
                    where=blurred_weight > 1e-6,
                )

        # Pin free nodes that either envelope places notably above observed terrain.
        # No absolute elevation threshold: each envelope is relative to its own crest.
        # Gated on envelope_min_radius_m -- see that parameter's own docstring: a
        # distant summit's own worst-case talus slope routinely still has residual
        # elevation left by the time it reaches the camera, and neither envelope
        # has any way to know that's too close to trust over the camera's own
        # much better-justified flat-ground-ish prior there.
        apply = (
            ~fixed_mask
            & (profile_best > fixed_elev + 0.1)
            & np.isfinite(profile_best)
            & (camera_dist_m >= cfg.envelope_min_radius_m)
        )
        fixed_mask[apply] = True
        fixed_elev[apply] = profile_best[apply]
        self.log_info(
            f"Slope/shelf envelope: {int(apply.sum())} free nodes pinned "
            f"(talus={cfg.ridge_max_slope_angle_deg:.0f}°, "
            f"cliff={cfg.cliff_max_slope_angle_deg:.0f}° where cliff_mask > 0, "
            f"shelf={cfg.cliff_shelf_angle_deg:.0f}°, "
            f"excluded within {cfg.envelope_min_radius_m:.0f} m of camera, "
            f"reach ≤ {cfg.envelope_max_reach_m:.0f} m from crest "
            f"+{cfg.envelope_reach_feather_m:.0f} m feather)"
        )

        self.advance_progress(task)

        # ── River constraints ─────────────────────────────────────────────────
        graph = context.input_object(ContextKey.LINEAR_GRAPH)
        n_rivers = 0
        if graph is not None:
            for structure in graph.structures:
                if structure.type != "river":
                    continue
                path = np.asarray(structure.path, dtype=np.float32)
                rows_r, cols_r = world_to_grid(path)
                base = hm_s[rows_r, cols_r]  # original observed elevation as base
                drop = np.arange(len(path), dtype=np.float64) * cfg.river_drop_per_segment
                fixed_mask[rows_r, cols_r] = True
                fixed_elev[rows_r, cols_r] = base - cfg.river_valley_depth - drop
                n_rivers += 1

        # ── Water chains ──────────────────────────────────────────────────────
        water_chains = context.input_object(ContextKey.WATER_CHAINS) or []
        n_water = 0
        for raw_chain in water_chains:
            chain = np.asarray(raw_chain, dtype=np.float32)
            if len(chain) < 2:
                continue
            y_range = float(chain[:, 1].max() - chain[:, 1].min())
            water_y: Any = (
                float(np.median(chain[:, 1])) if y_range < cfg.lake_y_range_threshold
                else chain[:, 1].astype(np.float64)
            )
            rows_w, cols_w = world_to_grid(chain)
            fixed_mask[rows_w, cols_w] = True
            fixed_elev[rows_w, cols_w] = water_y
            n_water += 1

        # ── Planned water ─────────────────────────────────────────────────────
        # The terrain plan (Region Map) put every planned water cell on one plane
        # at the photographed water level and its banks above it. Only the water
        # CHAINS were pinned here, so the solve interpolated the unphotographed
        # river from the outpainted panorama's low land: on Paris the sheet ended
        # up -15..-11 m across a plane at -11.7 m, Noise Refinement levelled it to
        # the broken shore's p25 (-13.4 m), and the banks stood 1.7 m proud of the
        # water. Every planned water cell is a fixed node at the plane, and after
        # the solve no land sits under it (the Height Map's own rule, re-applied).
        plan = context.input_object(ContextKey.TERRAIN_PLAN) or {}
        plan_water_y = plan.get("water_y") if isinstance(plan, dict) else None
        plan_water = None
        if plan_water_y is not None and np.isfinite(float(plan_water_y)):
            region_depth_plan = context.input_depth(ContextKey.REGION_MAP)
            if region_depth_plan is not None:
                region_plan = region_depth_plan.depth
                if region_plan.shape != (H, W):
                    region_plan = nd_zoom(region_plan.astype(np.float32), (H / region_plan.shape[0], W / region_plan.shape[1]), order=0)
                plan_water = np.rint(region_plan).astype(np.int32) == int(RegionType.WATER)
                if plan_water.any():
                    water_s = TerrainReconstructionStage._downsample_observed_max(plan_water, H_s, W_s)
                    fixed_mask[water_s] = True
                    fixed_elev[water_s] = float(plan_water_y)
                    self.log_info(
                        f"Planned water: {int(water_s.sum())} solve node(s) held at the plane {float(plan_water_y):+.2f} m"
                    )
                else:
                    plan_water = None

        # ── Land the river course made of outpainted water ───────────────────
        # Region Map gave it the photographed banks' profile up to the height of the
        # land beside it. Left free, the solve interpolated it between the pinned
        # water plane and that land: on Paris a grey ramp from the quays down into
        # the river where the outpainter had drawn a bay. Held where the plan put it.
        converted = None
        conv_depth = context.input_depth("terrain_plan_converted")
        if conv_depth is not None:
            conv = np.asarray(conv_depth.depth, dtype=np.float32)
            if conv.shape != (H, W):
                conv = nd_zoom(conv, (H / conv.shape[0], W / conv.shape[1]), order=0)
            converted = (conv > 0.5) & np.isfinite(heightmap)
            if converted.any():
                conv_s = TerrainReconstructionStage._downsample_observed_max(converted, H_s, W_s)
                fixed_mask[conv_s] = True
                fixed_elev[conv_s] = hm_s[conv_s]
                self.log_info(f"River course banks: {int(conv_s.sum())} solve node(s) held at the planned bank heights")
            else:
                converted = None

        self.log_info(
            f"Terrain reconstruction: {n_rivers} river(s), {n_water} water chain(s); "
            f"{int(fixed_mask.sum())} / {H_s * W_s} nodes fixed"
        )
        self.advance_progress(task)

        # Native-resolution footprint of cells the ridge envelope overrode, so the
        # "Restore observed data" step below can exclude them -- otherwise it would
        # simply splice the raw (overridden) depth value straight back in, undoing
        # the override above unconditionally.
        observed_override_native = np.zeros((H, W), dtype=bool)
        if observed_override.any():
            observed_override_native = (
                nd_zoom(observed_override.astype(np.float64), (H / H_s, W / W_s), order=0) > 0.5
                if (H_s, W_s) != (H, W) else observed_override
            )

        # ── Solve: harmonic interpolation ─────────────────────────────────────
        if fixed_mask.any():
            new_hm_s = TerrainReconstructionStage._landlab_harmonic_solve(
                fixed_elev, fixed_mask, cell_size_m,
            )
        else:
            # Nothing measured and nothing planned to hold the solve (a close view of a
            # flower bed: no ground was seen at all). A harmonic solve without one fixed node
            # has no level, and returned zero: the ground at the camera's own height. The
            # Height Map's ground, set from the camera height, is the answer there is.
            self.log_warning("Terrain reconstruction: no fixed nodes, so nothing to interpolate; "
                             "the Height Map's ground is kept as it is")
            new_hm_s = hm_s.astype(np.float64)

        # ── Upsample back to original resolution ──────────────────────────────
        # order=1 (bilinear), not cubic: a harmonic solution has no interior local
        # extrema almost everywhere, EXCEPT exactly at a hard-pinned Dirichlet
        # node -- e.g. the critical-slope/cliff-shelf envelope's own fixed_elev
        # override just above, which (even smoothed by envelope_smooth_m) can
        # still step sharply where one crest source's nearest-neighbour region
        # hands off to another's. Cubic interpolation overshoots/rings right at
        # a sharp step like that (classic Gibbs-phenomenon behaviour) -- measured
        # on one capture as height oscillating within a ~14 m range over barely
        # 1 m of horizontal distance, right at an envelope handoff seam, with
        # nothing physically real behind it. Bilinear can't overshoot past the
        # local min/max of its own source cells, eliminating that ringing outright,
        # at the minor cost of very slightly less smooth curvature elsewhere (the
        # solve is already smoothed further by TerrainNoiseRefinementStage).
        if H_s < H or W_s < W:
            new_hm = nd_zoom(new_hm_s, (H / H_s, W / W_s), order=1).astype(np.float32)
        else:
            new_hm = new_hm_s.astype(np.float32)

        # ── Fine-grain noise on the upsampled grid ────────────────────────────
        # Runs BEFORE the observed-data restore below, not after -- this noise is
        # meant to texture the solver's smooth interpolation, not real point-cloud
        # geometry. Applying it first means the restore step (which splices real
        # elevation back in) also undoes any noise that landed on genuinely
        # observed cells, instead of permanently baking a couple of centimetres of
        # random offset onto real data with nothing downstream to revert it.
        if cfg.upsample_noise_amplitude > 0.0:
            rng = np.random.default_rng(cfg.seed)
            noise = np.zeros((H, W), dtype=np.float32)
            for octave in range(cfg.upsample_noise_octaves):
                amplitude = 0.5 ** octave
                raw = rng.standard_normal((H, W)).astype(np.float32) * amplitude
                sigma = max(1.0, min(H, W) / (4.0 * (2 ** octave)))
                noise += gaussian_filter(raw, sigma=sigma)
            peak = float(np.abs(noise).max())
            if peak > 0.0:
                noise /= peak
            new_hm += noise * cfg.upsample_noise_amplitude

        # ── Restore observed data ───────────────────────────────────────────────
        # The solve_resolution downsample + bicubic upsample above necessarily loses
        # native-resolution precision, regardless of how confidently a cell was
        # observed. Splice the original native-resolution height back in wherever
        # we have a genuine direct point-cloud measurement -- that's real geometry,
        # not something the harmonic solve or the fine-grain noise above should be
        # allowed to touch. This subsumes the narrower cliff-only restoration this
        # replaced: measured_cliff is now always a subset of true_observed (same
        # observed gate, plus a steepness requirement). Feathering only softens the
        # transition right at the observed/gap boundary -- cells deep inside real
        # regions stay at ~full restore weight.
        # Cells the ridge envelope overrode above are deliberately excluded here --
        # restoring them would silently splice the raw (untrusted) depth value
        # back in and undo that override.
        #
        # Scaled by HEIGHT_MAP_CERTAINTY, not just the true_observed boolean: near
        # the nadir, equirectangular unprojection (Y = depth * sin(phi)) amplifies
        # ordinary depth-model noise almost directly into height noise, exactly
        # where certainty is already lowest (the nadir ramp). A binary restore
        # spliced that raw noisy value back in at full strength regardless,
        # undoing the harmonic solve's smoothing precisely where the real data is
        # least trustworthy -- visible as a jagged, un-smoothable halo of "real"
        # noise a few metres out from the nadir disc, sitting on top of terrain
        # that should read as smooth ground. A high-certainty true_observed cell
        # (most real data beyond the ramp) still restores at ~full weight, same
        # as before; only the low-certainty/near-nadir band is now actually
        # allowed to keep some of the solve's smoothing instead of being
        # unconditionally overwritten by its own noise.
        restore_mask = true_observed & ~observed_override_native
        if restore_mask.any():
            # A meadow's measured heights are the tops of its plants, each a bump
            # of 0.3-0.5 m beside the next, so there the smoothed solve is closer to
            # the ground than the measurement is: restore it only by
            # meadow_restore_factor. Surfaces (rock, bare ground, snow) keep full weight.
            restore_certainty = certainty
            if cfg.meadow_restore_factor < 1.0:
                region_depth = context.input_depth(ContextKey.REGION_MAP)
                if region_depth is not None:
                    region = region_depth.depth
                    if region.shape != (H, W):
                        region = nd_zoom(region.astype(np.float32), (H / region.shape[0], W / region.shape[1]), order=0)
                    meadow = np.isin(np.rint(region).astype(np.int32), [int(RegionType.VEGETATION), int(RegionType.FOREST)])
                    restore_certainty = np.where(meadow, certainty * cfg.meadow_restore_factor, certainty).astype(np.float32)
                    self.log_info(
                        f"Observed-data restoration: meadow cells ({meadow[restore_mask].mean():.0%} of the "
                        f"restorable area) restored at x{cfg.meadow_restore_factor:.2f}"
                    )
            restore_weight = gaussian_filter(
                restore_mask.astype(np.float32) * restore_certainty, sigma=1.0
            ).astype(np.float32)
            # Restore the measured SHAPE, not the measured noise: the depth model's
            # per-cell error and every plant top is a bump narrower than
            # restore_blur_m, so the measurement is low-passed (over observed cells
            # only) before it is spliced back. Terrain itself varies over metres and
            # survives the blur.
            measured = heightmap.astype(np.float32)
            if cfg.restore_blur_m > 0:
                sigma = max(0.5, cfg.restore_blur_m / (grid_size / max(H, W)))
                w = restore_mask.astype(np.float32)
                num = gaussian_filter(np.where(restore_mask, measured, 0.0), sigma=sigma)
                den = gaussian_filter(w, sigma=sigma)
                measured = np.where(den > 1e-4, num / np.maximum(den, 1e-4), measured).astype(np.float32)
            new_hm = (
                new_hm * (1.0 - restore_weight) + measured * restore_weight
            ).astype(np.float32)
            self.log_info(
                f"Observed-data restoration: {int(restore_mask.sum())} px eligible "
                f"(mean certainty {float(certainty[restore_mask].mean()):.2f}), reverted "
                f"toward measured elevation "
                f"({int(observed_override_native.sum())} px excluded as ridge-overridden)"
            )

        # Radial-spoke removal (see despoke_angular_sigma_deg). Runs last, on the
        # fully assembled surface -- the spokes live in the observed data the restore
        # step just spliced back at full resolution, so this has to come after it to
        # reach them, not before. Subtracts only the tangential high-frequency
        # component, so restored real elevation and mountain shape are preserved.
        if cfg.despoke_angular_sigma_deg > 0.0:
            spoked = new_hm
            new_hm = TerrainReconstructionStage._despoke(
                new_hm, grid_size, cfg.despoke_angular_sigma_deg,
                cfg.despoke_min_radius_m, cfg.despoke_feather_m,
            )
            self.log_info(
                f"De-spoke: tangential high-freq removed (sigma "
                f"{cfg.despoke_angular_sigma_deg:.0f}deg azimuth), "
                f"mean |Δ| {float(np.abs(new_hm - spoked).mean()):.2f} m"
            )

        # ── Relief inflation ceiling ──────────────────────────────────────────
        # Everything above -- ridge anchoring, the slope envelopes, the harmonic
        # solve -- can only ever ADD relief to the measured surface, and nothing
        # bounds how much. Measured span of the input height map against this
        # stage's own output, on the four landscape captures of the 2026-08-18 run:
        #
        #     Paris       5.8 m ->  90.2 m   15.55x
        #     Shark Fin  12.9 m ->  98.3 m    7.62x
        #     Iceland    23.2 m ->  78.7 m    3.39x
        #     Rainier    20.0 m ->  57.7 m    2.89x
        #
        # Note this is THIS stage, not TerrainNoiseRefinementStage, which was the
        # obvious suspect and is not the culprit: it lands at 0.93-0.95x on every
        # one of those captures, i.e. it slightly reduces the span it inherits.
        #
        # 4.0 clears Rainier by 39% and Iceland -- the binding constraint -- by 18%,
        # while capping Shark Fin and Paris. Paris should fall under it on its own
        # now that RegionMapGenerator's min_terrain_silhouette_frac refuses to
        # anchor a ridgeline to a city skyline; this is the backstop for the case
        # that gate passes (Shark Fin's silhouette is 100% terrain) and still
        # reconstructs a 13 m cove into 98 m of cliff.
        #
        # Compresses the SYNTHETIC COMPONENT (new_hm - heightmap) rather than the
        # surface. That difference is NOT zero on observed cells -- the restore
        # above is weighted by certainty and excludes ridge-overridden cells, so a
        # low-certainty real cell can sit tens of metres off its own measurement --
        # which means scaling it down moves observed cells TOWARD their measured
        # elevation, never away. Replayed on the two captures this fires on, it
        # moves 100% of observed cells closer, and their mean error against the
        # measurement drops from 0.111 m to 0.028 m (Paris) and from 7.227 m to
        # 3.811 m (Shark Fin). Scaling the surface instead would have no such
        # property, which is the whole reason for taking the difference.
        #
        # Bisected rather than solved because span() is not affine in the scale
        # factor; 24 iterations is well past float32 resolution on a range of tens
        # of metres. 0 disables.
        if cfg.max_relief_inflation > 0.0:
            measured_span = float(np.nanmax(heightmap) - np.nanmin(heightmap))
            current_span = float(np.nanmax(new_hm) - np.nanmin(new_hm))
            limit = cfg.max_relief_inflation * measured_span
            if measured_span > 1e-6 and current_span > limit:
                delta = new_hm - heightmap.astype(np.float32)
                low, high = 0.0, 1.0
                for _ in range(24):
                    mid = 0.5 * (low + high)
                    trial = heightmap.astype(np.float32) + delta * mid
                    if float(np.nanmax(trial) - np.nanmin(trial)) > limit:
                        high = mid
                    else:
                        low = mid
                new_hm = (heightmap.astype(np.float32) + delta * low).astype(np.float32)
                self.log_info(
                    f"Relief inflation ceiling: {current_span:.1f} m span was "
                    f"{current_span / measured_span:.2f}x the measured {measured_span:.1f} m "
                    f"(limit {cfg.max_relief_inflation:.1f}x); synthetic relief scaled "
                    f"to {low:.3f}, span now "
                    f"{float(np.nanmax(new_hm) - np.nanmin(new_hm)):.1f} m"
                )
            else:
                self.log_info(
                    f"Relief inflation: {current_span / max(measured_span, 1e-6):.2f}x "
                    f"the measured {measured_span:.1f} m span, under the "
                    f"{cfg.max_relief_inflation:.1f}x ceiling"
                )

        if plan_water is not None:
            y_w = float(plan_water_y)
            new_hm[plan_water] = y_w
            # Land the solve sank under the plane comes up to the plan's bank
            # height: the channel's measured bank when the plan has a channel
            # (Terrain Mesh retypes flat land within half a metre of the sheet as
            # water, so a lowland skimming the plane would widen the river into
            # it), else just clear of the surface. Only ALONG the water, though:
            # a floor applied to the whole map lifted 12.6 M cells of the Rainier
            # meadow (its lake is two cells, and its plane sits above the meadow's
            # dips) -- the rule is about banks, not about the map's minimum.
            channel = plan.get("channel") if isinstance(plan.get("channel"), dict) else {}
            bank_y = channel.get("bank_y")
            if bank_y is not None and np.isfinite(float(bank_y)):
                bank_y, band_m = max(float(bank_y), y_w + 0.6), 20.0
            else:
                bank_y, band_m = y_w + 0.3, 6.0
            cell_m = grid_size / max(W, 1)
            water_area_m2 = float(plan_water.sum()) * cell_m * cell_m
            sunk_n = 0
            if water_area_m2 >= 25.0:
                near = distance_transform_edt(~plan_water) * cell_m <= band_m
                land = ~plan_water & near & np.isfinite(new_hm)
                sunk = land & (new_hm < bank_y)
                new_hm[sunk] = bank_y
                sunk_n = int(sunk.sum())
            self.log_info(
                f"Planned water: {int(plan_water.sum())} cell(s) ({water_area_m2:.0f} m2) set to the plane {y_w:+.2f} m; "
                f"{sunk_n} land cell(s) within {band_m:.0f} m raised to {bank_y:+.2f} m"
            )
        if converted is not None:
            # At full resolution, after everything above: the quay's step stays a step.
            new_hm[converted] = heightmap[converted]

        # On a hillside or a ridge (plan) the camera looks down past the ground it stands on
        # to far country below the horizon. The cells nobody measured out that way were
        # filled level, and stood as a table at eye height with the valley painted on it.
        try:
            from pipeline.scene_plan import ScenePlan as _SPc
            _plc = _SPc.from_context(context)
            _kind = str((_plc.get("terrain.kind") if _plc is not None else "") or "")
            _pct = float((_plc.get("terrain.slope_pct") if _plc is not None else 0.0) or 0.0)
        except Exception:
            _kind, _pct = "", 0.0
        if _kind == "ridge" or (_kind == "slope" and _pct >= 30.0):
            _types = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP_TERRAIN)
            if metric_depth is not None and far_start and _types is not None:
                new_hm, n_cut, deg = carve_below_far_sight_lines(
                    new_hm, grid_size, np.asarray(metric_depth.depth), np.asarray(_types.depth),
                    float(far_start), keep=real_sample_mask)
                if n_cut:
                    self.log_info(f"Sight-line carve: {n_cut:,} unmeasured cell(s) lowered under the lines of sight to far "
                                  f"ground seen {deg[0]:.0f} to {deg[1]:.0f} deg below the horizon (the {_kind} falls away there)")

        context.add_depth(ContextKey.HEIGHT_MAP, Depth(new_hm))

        # Publish a ridge-override-aware trust mask, DISTINCT from
        # HEIGHT_MAP_OBSERVED_MASK, for TerrainMeshGenerator.generate()'s
        # per-vertex panorama-UV selection specifically. Deliberately not
        # overwriting HEIGHT_MAP_OBSERVED_MASK itself: TerrainNoiseRefinementStage's
        # final hard-restore and terrain_texture_generation.py's panorama-
        # visibility weighting both still want ridge-overridden cells treated as
        # trustworthy real data (the ridge envelope is a legitimate, silhouette-
        # derived correction, not a fabricated gap-fill) -- narrowing that shared
        # mask would wrongly let noise/diffusion/erosion reshape corrected peaks
        # and would wrongly cede those texels to synthetic FLUX texture.
        # TerrainMeshGenerator's cached-UV decision is the one place a
        # ridge-overridden cell must NOT be trusted: its UV was cached by
        # HeightMapGenerator._panorama_uv_from_height from the ORIGINAL
        # (pre-override, often badly wrong at range) height, while its geometry
        # has since moved to match the ridge envelope -- producing a
        # geometry/texture mismatch (stretching) confined to exactly the
        # distant-mountain cells the ridge override was introduced to correct.
        # Built from real_sample_mask, not restore_mask/true_observed: the nadir
        # disc's ramp band is deliberately excluded from true_observed (so it isn't
        # hard-pinned/restored as elevation ground truth), but its cached panorama UV
        # came from that same genuine sample and is still correct -- starving it of
        # that cached UV instead sends TerrainMeshGenerator to re-derive UV from the
        # ramp band's synthetic diffused height, which is exactly where UV-from-
        # height error is worst (near nadir), and was the actual source of "sky
        # visible on near-camera ground" after the ramp band was folded into the
        # flat-ground prior.
        pano_uv_trust_mask = real_sample_mask & ~observed_override_native
        context.add_depth(ContextKey.HEIGHT_MAP_PANO_UV_TRUST_MASK, Depth(pano_uv_trust_mask.astype(np.float32)))

        if self.temp is not None:
            Depth(new_hm).save_debug_image(self.temp / "heightmap_reconstructed.png")
            diff = np.abs(new_hm - heightmap)
            Depth(diff).save_debug_image(self.temp / "heightmap_reconstruction_diff.png")
            from pipeline.heightmap.heightmap_generator import HeightMapGenerator
            cert = context.input_depth(ContextKey.HEIGHT_MAP_CERTAINTY)
            cert_arr = cert.depth if cert is not None else np.zeros_like(new_hm)
            HeightMapGenerator._save_radial_profile(
                new_hm, cert_arr, grid_size,
                self.temp / "heightmap_reconstructed_radial_profile.json",
            )

        y_before = (heightmap.min(), heightmap.max())
        y_after  = (new_hm.min(),   new_hm.max())
        self.log_info(
            f"Y range: [{y_before[0]:.2f}, {y_before[1]:.2f}] → "
            f"[{y_after[0]:.2f}, {y_after[1]:.2f}]"
        )

        self.finish_progress(task)
        return context

    @staticmethod
    def _despoke(
        hm: np.ndarray,
        grid_size_m: float,
        sigma_theta_deg: float,
        min_radius_m: float,
        feather_m: float,
    ) -> np.ndarray:
        """
        Remove radial-streak spokes (per-azimuth depth bias, see
        despoke_angular_sigma_deg) by subtracting only the tangential
        high-frequency component of the surface.

        The component is taken as pol - gaussian_smooth_theta(pol) in polar
        space, then mapped back to the cartesian grid. Both the round-trip and
        its resample error are identical for pol and its angular blur, so the
        DIFFERENCE carries essentially none of that error -- this is what keeps
        the correction free of the concentric-ring artifact a naive
        polar->smooth->cartesian round-trip would bake in. Only the (small)
        genuine spoke signal survives; the angularly-smooth surface -- radial
        gradients and any feature broad in azimuth, i.e. real mountains -- is
        returned untouched.
        """
        if sigma_theta_deg <= 0.0:
            return hm
        G = hm.shape[0]
        cx = cy = G / 2.0
        nr, nth = G * 2, 2160
        r = np.linspace(0, G / 2.0 - 1, nr)
        th = np.linspace(0, 2 * np.pi, nth, endpoint=False)
        R, TH = np.meshgrid(r, th)
        pol = map_coordinates(
            hm.astype(np.float64), [cy + R * np.sin(TH), cx + R * np.cos(TH)],
            order=3, mode="nearest",
        )
        sm = gaussian_filter(pol, (sigma_theta_deg / (360.0 / nth), 0.0), mode="wrap")

        yy, xx = np.mgrid[0:G, 0:G]
        rr = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        tt = np.arctan2(yy - cy, xx - cx) % (2 * np.pi)
        spokes = map_coordinates(
            pol - sm,
            [tt / (2 * np.pi) * nth, rr / (G / 2.0 - 1) * (nr - 1)],
            order=3, mode="grid-wrap",
        )
        cell = grid_size_m / G
        w = np.clip((rr * cell - min_radius_m) / max(feather_m, 1e-6), 0.0, 1.0)
        return (hm - spokes * w).astype(hm.dtype)

    @staticmethod
    def _downsample_observed_max(mask: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
        """
        Block-max downsample of a boolean observed mask: an output cell is True if
        ANY native cell within its block was truly observed. A bilinear/mean
        downsample (fine for the smooth, continuous certainty field) would dilute
        or entirely lose small clusters of real data before they reach the solve
        grid -- a single directly-observed native cell is enough to anchor a fixed
        solve node, so max pooling is the only downsample that can't silently
        discard real coverage.
        """
        in_h, in_w = mask.shape
        if in_h % out_h == 0 and in_w % out_w == 0:
            fh, fw = in_h // out_h, in_w // out_w
            return mask[: out_h * fh, : out_w * fw].reshape(out_h, fh, out_w, fw).any(axis=(1, 3))
        # Fallback for non-integer ratios: any partial coverage in a bilinear
        # resample of the boolean-as-float mask counts.
        zoomed = nd_zoom(mask.astype(np.float64), (out_h / in_h, out_w / in_w), order=1)
        return zoomed > 1e-9

    @staticmethod
    def _measured_slope_cliff_strength(
        heightmap: np.ndarray,
        observed_mask: np.ndarray,
        cell_size_m: float,
        angle_low_deg: float = 50.0,
        angle_high_deg: float = 75.0,
        cell_relief: Optional[np.ndarray] = None,
        cell_slope_deg: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Depth-measured cliff strength: (H, W) float32 in [0, 1].

        Wherever the observed height map itself carries a genuinely steep local
        gradient AND that cell was directly observed (a real point-cloud
        measurement, not solver/interpolation fill), treat the steepness as ground
        truth — no semantic label needed, and strongest exactly where depth is most
        reliable: terrain close to the camera.

        cell_relief (optional): HEIGHT_MAP_CELL_RELIEF, the raw Y range spanned by
        every raw depth sample that landed in each cell before HeightMapGenerator
        collapsed them to their mean. A cliff face narrower than one grid cell
        leaves no trace in the inter-cell gradient above — every neighbouring
        cell's mean already absorbed it — so it's converted to its own effective
        slope angle (arctan(relief / cell_size)) and combined via max() with the
        inter-cell gradient. This is a second, independent measurement of the same
        underlying thing (real steepness in the raw samples), not a fallback, so
        the stronger of the two always wins rather than one overriding the other.

        cell_slope_deg (optional): HEIGHT_MAP_CELL_SLOPE, a per-cell surface tilt
        already expressed in degrees from a local least-squares plane fit through
        the raw forward-projected points in that cell (see
        HeightMapGenerator._forward_project_cell_stats). Unlike cell_relief (a
        scalar Y range, only a proxy for slope) this is a direct 3-D orientation
        measurement, so it is combined via max() alongside the other two rather
        than converted through another arctan.

        angle_low_deg/angle_high_deg define the ramp from "not a cliff" to
        "fully a cliff"; observed_mask gates out cells whose elevation came from
        interpolation rather than a real depth sample (a sharp edge in inpainted
        noise is not evidence of a cliff).
        """
        gy, gx = np.gradient(heightmap.astype(np.float64), cell_size_m)
        slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

        if cell_relief is not None:
            relief_slope_deg = np.degrees(np.arctan(cell_relief.astype(np.float64) / cell_size_m))
            slope_deg = np.maximum(slope_deg, relief_slope_deg)

        if cell_slope_deg is not None:
            slope_deg = np.maximum(slope_deg, cell_slope_deg.astype(np.float64))

        strength = np.clip(
            (slope_deg - angle_low_deg) / max(angle_high_deg - angle_low_deg, 1e-6),
            0.0, 1.0,
        )
        # Soften the observed gate itself so restoration doesn't leave a hard
        # seam exactly at the observed/interpolated boundary.
        observed = gaussian_filter(observed_mask.astype(np.float64), sigma=1.0)
        return (strength * observed).astype(np.float32)

    @staticmethod
    def _landlab_harmonic_solve(
        fixed_elev: np.ndarray,
        fixed_mask: np.ndarray,
        cell_size_m: float,
    ) -> np.ndarray:
        """
        Solve ∇²h = 0 on free (CORE) nodes with Dirichlet BCs at fixed nodes.

        Landlab's RasterModelGrid sets up node boundary statuses.
        scipy assembles and solves the sparse Laplacian system in one direct pass.

        This is the exact steady-state solution that Landlab's LinearDiffuser
        converges to — solved here without the O((L/dx)²) explicit timesteps.
        Each fixed-node cluster (mountain chain, flat terrain, river) operates
        independently; the harmonic solution smoothly bridges between them.
        """
        from landlab import RasterModelGrid

        H, W = fixed_elev.shape
        mg = RasterModelGrid((H, W), xy_spacing=cell_size_m)
        z = mg.add_field("topographic__elevation", fixed_elev.ravel().copy(), at="node")

        # Mark only explicitly-specified nodes as fixed — do not pin the grid
        # perimeter. Boundary free nodes get natural Neumann (zero-flux) BCs:
        # adjacent_nodes_at_node returns -1 for out-of-grid directions, so those
        # nodes simply have lower degree in the Laplacian (2 or 3 instead of 4).
        mg.status_at_node[:] = mg.BC_NODE_IS_CORE
        mg.status_at_node[fixed_mask.ravel()] = mg.BC_NODE_IS_FIXED_VALUE

        core = mg.core_nodes   # all non-fixed nodes
        n_core = len(core)
        if n_core == 0:
            return fixed_elev.copy()

        core_map = np.full(mg.number_of_nodes, -1, dtype=np.int64)
        core_map[core] = np.arange(n_core)

        # adjacent_nodes_at_node: (N, 4) — -1 where no grid neighbour exists.
        # Handles perimeter nodes correctly without special-casing.
        all_nb = mg.adjacent_nodes_at_node[core]  # (n_core, 4)
        valid = all_nb >= 0
        degree = valid.sum(axis=1).astype(np.float64)

        is_fixed = mg.status_at_node != mg.BC_NODE_IS_CORE

        ki, di = np.where(valid)
        nb = all_nb[ki, di]
        is_fixed_nb = is_fixed[nb]

        # RHS: sum fixed-neighbour elevations for each core node.
        rhs = np.zeros(n_core, dtype=np.float64)
        np.add.at(rhs, ki[is_fixed_nb], z[nb[is_fixed_nb]])

        # Off-diagonal: -1 coupling to each free neighbour.
        ki_off = ki[~is_fixed_nb]
        j_off = core_map[nb[~is_fixed_nb]]

        rows = np.concatenate([np.arange(n_core), ki_off])
        cols = np.concatenate([np.arange(n_core), j_off])
        vals = np.concatenate([degree, np.full(len(ki_off), -1.0)])

        A = csr_matrix((vals, (rows, cols)), shape=(n_core, n_core))
        x = spsolve(A, rhs)

        result = z.copy()
        result[core] = x
        return result.reshape(H, W)

    def has_expected_output(self, context: PipelineContext) -> bool:
        return context.has_stage_output(ContextKey.HEIGHT_MAP)

    def model_names(self) -> list[str]:
        return []
