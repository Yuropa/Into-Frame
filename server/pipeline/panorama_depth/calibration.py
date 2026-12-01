from typing import Any, Optional
from logging import Logger

import math
import numpy as np
from util.captured_cone import PANORAMA_PITCH_KEY
import torch

from pipeline.pipeline_stage import PipelineStageConfiguration, PipelineStage, SemanticKey
from pipeline.pipeline_context import PipelineContext, ContextKey
from pipeline.panorama.placement import placement_fov_deg
from util.depth_utils import Depth

# {"meters", "source", ...}: the camera height the scene is built at. Read by
# Height Map and Region Map in preference to their own camera_height_meters.
CAMERA_HEIGHT_KEY = "camera_height_estimate"

# Classes whose real height is narrow enough to set the scene's scale, with the
# height:width a plausible single instance has (a "person" box 76x92 is a crowd).
_HEIGHT_ANCHORS = {
    "person": (1.70, 1.6), "car": (1.50, 0.25), "bus": (3.20, 0.25), "motorcycle": (1.10, 0.4),
    "bicycle": (1.10, 0.4), "bench": (0.90, 0.2), "fire_hydrant": (0.75, 0.8), "trash_bin": (1.00, 0.6),
}


class PanoramaDepthCalibrationConfiguration(PipelineStageConfiguration):
    def __init__(
        self,
        name: str,
        device: torch.device,
        torch_dtype: Any,
        log: Logger,
        keys=None,
        seed: int = 0,
        num_bins: int = 14,
        min_samples: int = 300,
        max_extrapolation_factor: float = 20.0,
        max_depth_m: Optional[float] = None,
        far_fraction: float = 0.7,
        anchor_to_camera_height: bool = True,
        camera_height_meters: float = 1.0,
        anchor_min_elevation_deg: float = 45.0,
        estimate_camera_height: bool = True,
        max_camera_height_m: float = 60.0,
        plan_prior: bool = True,
        plan_height_tolerance: float = 0.25,
        plan_far_anchor: bool = True,
        plan_far_min_ratio: float = 1.5,
        waterline_anchor: bool = True,
        waterline_min_plane_m: float = 15.0,
        waterline_captured_only: bool = False,
        max_anchor_spread: float = 2.5,
        min_anchor_depth_px: float = 10.0,
        adaptive_grid: bool = True,
        grid_half_min_m: float = 100.0,
        grid_half_max_m: float = 200.0,
        grid_step_m: float = 50.0,
    ):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        # Number of quantile bins used to build the raw-prediction -> metric-depth lookup
        # curve. More bins track a non-linear response curve more closely but need more
        # overlap samples per bin to stay robust to outliers (inpainted foreground objects).
        self.num_bins = num_bins
        # Minimum number of valid (non-sky, finite, positive) overlap samples required to
        # attempt calibration at all. Below this, a scene's hero photo barely overlaps the
        # panorama (extreme FOV, mostly-sky shot) and any fit would be unreliable — skip and
        # leave the panorama depth as DAP produced it.
        self.min_samples = min_samples
        # Caps _apply_panorama_depth_curve's log-space extrapolation for raw predictions
        # beyond the fitted (near-field-only) range at this many times the farthest/nearest
        # fitted median, instead of letting a slope estimated from a handful of tail bins
        # extrapolate unbounded — see that function's docstring for why unbounded blow-up
        # silently discards real distant terrain (mountains) as "out of bounds" once it
        # dominates the metric scale.
        self.max_extrapolation_factor = max_extrapolation_factor
        # Hard ceiling (metres) on the farthest calibrated depth, matching the terrain
        # grid's own footprint (Height Map's grid_size_meters / 2 — anything farther
        # can never land inside that grid anyway). Enforced by compressing only the
        # FAR end of the range (see _compress_far_range), leaving the near field at
        # its calibrated metric scale.
        #
        # This used to be a uniform rescale of the whole map (scale = max_depth_m /
        # farthest non-sky pixel). That preserved relative distances exactly, but the
        # scale is set by the most distant thing in the scene — unbounded for any
        # landscape photo — and it silently broke the pipeline's other metric anchor,
        # camera_height_meters, which HeightMapGenerator relies on to place ground at
        # -camera_height under the camera. Measured on a Mount Rainier capture: a
        # kilometres-distant summit forced a ~6.5x global shrink, ground 1.37 m below
        # the camera came back at 0.21 m of depth, and the reconstructed terrain
        # surface ended up ~0.9 m ABOVE eye level with the camera buried inside it.
        # A flat clamp is still wrong for the opposite reason (it collapses a 120 m
        # ridge and a 900 m peak onto one wall); the compression curve keeps far
        # content ordered and distinguishable without touching the near field.
        # None disables (only the relative max_extrapolation_factor cap above applies).
        self.max_depth_m = max_depth_m
        # The terrain grid's half-size follows the depth's reliable range. A fixed
        # 100 m half left the far bank of the Seine (160 m) and Shark Fin's
        # headlands (130-220 m) outside the terrain, to be faked by the far-field
        # skirt; a fixed 200 m half would pull Rainier's saturated mountain (far
        # start 80 m) into the grid as a hill. The half is the far-field start
        # measured below, clamped to grid_half_min_m..grid_half_max_m and rounded
        # up to grid_step_m, written as TERRAIN_GRID_SIZE_M for Height Map and
        # Region Map, and it replaces max_depth_m as the compression ceiling (the
        # two must agree: nothing deeper than the half can land in the grid).
        self.adaptive_grid = bool(adaptive_grid)
        self.grid_half_min_m = float(grid_half_min_m)
        self.grid_half_max_m = float(grid_half_max_m)
        self.grid_step_m = float(grid_step_m)
        # Where the far field begins, as a fraction of the deepest non-sky metric
        # depth. Neither depth model measures distance past a few tens of metres: on
        # the Rainier capture DA3 puts the summit at 53 m with a 55 m maximum and the
        # calibrated panorama tops out at 36 m, for a mountain that is kilometres
        # away. The saturated band -- everything at or near the maximum -- is the
        # far field, whatever number it carries, and FarFieldBackdropStage stands it
        # up behind the terrain grid while TerrainReconstructionStage keeps its
        # ridges out of the grid. Written as FAR_FIELD_START_M for both.
        self.far_fraction = float(far_fraction)
        # DA3's metric scale on a single photograph is only approximately metric
        # (the Rainier capture came out ~3x too small: the ground straight below the
        # camera at 0.3 m). The one metric fact the pipeline already commits to is
        # camera_height_meters (Height Map pins the nadir to it), so after the curve
        # fit both maps are rescaled so the ground under the camera sits at that
        # height: the nadir ray at elevation -e below the horizon hits flat ground at
        # h / sin(e), and the median of depth * sin(e) over the rows steeper than
        # anchor_min_elevation_deg is the camera height the depth map implies.
        self.anchor_to_camera_height = bool(anchor_to_camera_height)
        self.camera_height_meters = float(camera_height_meters)
        self.anchor_min_elevation_deg = float(anchor_min_elevation_deg)
        # Measure the camera height from the photograph instead of assuming
        # camera_height_meters, when the photo carries the evidence: the ground
        # plane fitted to DA3's photo depth gives the height in DA3's units, and
        # people / cars of known size give the scale of those units. Paris was shot
        # from a bridge ~10 m up; built at 1 m everything near the camera came out
        # ~10x small and the Seine a pool. Without a usable anchor (Rainier has none)
        # or with anchors that disagree by more than max_anchor_spread, the
        # configured height stands. Published as CAMERA_HEIGHT_KEY for Height Map
        # and Region Map.
        self.estimate_camera_height = bool(estimate_camera_height)
        self.max_camera_height_m = float(max_camera_height_m)
        # Scene Plan (docs/hybrid-scene-plan.md): the plan's camera height stands in
        # when the photo offered no anchor (Rainier: 1 m config vs the plan's 1.2 m),
        # bounds a measured one when the claim is visible, and is only logged when it
        # is inferred and disagrees with a measurement that passed sanity.
        self.plan_prior = bool(plan_prior)
        # The far field from the plan (docs/hybrid-scene-plan.md section 5): the depth
        # model saturates past the near field (Rainier: the treeline at 11-29 m, the
        # mountain at 25-104 m, the plateau 104 m), so a monotone remap in log depth
        # takes the forest band to the distance the plan's tree size implies from
        # its angular height, and a far landmark (a mountain) to its plan distance.
        # Identity below 0.4 x the forest's measured depth; the near field keeps the
        # camera-height anchor. Off unless the implied distance is at least
        # plan_far_min_ratio x the measured one.
        self.plan_far_anchor = bool(plan_far_anchor)
        self.plan_far_min_ratio = float(plan_far_min_ratio)
        self.plan_height_tolerance = float(plan_height_tolerance)
        # Scale whatever stands in the water to the distance where its waterline
        # row meets the water plane (see _waterline_scale). Shark Fin's sea stack
        # stood 84 m out by the depth model, 51 m by its own waterline.
        self.waterline_anchor = bool(waterline_anchor)
        self.waterline_min_plane_m = float(waterline_min_plane_m)
        # The anchor over the whole panorama by default: Paris's outpainted back
        # bank read 300 m where its waterline said 160 m, so the far shell stood
        # it 9 m under the water and the apron stopped short of it. The scale
        # clamp and the median over neighbouring columns keep a bad outpainted
        # waterline from doing much harm; True limits it to the photographed cone.
        self.waterline_captured_only = bool(waterline_captured_only)
        self.max_anchor_spread = float(max_anchor_spread)
        self.min_anchor_depth_px = float(min_anchor_depth_px)


def _hero_photo_rays(h: int, w: int, hfov_deg: float, pitch_deg: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Per-pixel unit ray directions for the hero photo's pinhole camera, looking down +Z.

    Reproduces perspective_rays() from server/pipeline/panorama/pano_utils.py in plain numpy.
    That module is not imported directly here because its top-level import of
    worldgen.utils.general_utils ties it to the panorama-generation worker environment; this
    stage runs locally alongside HeightMapStage/RegionMapStage and only needs this one
    self-contained formula.
    """
    hfov = np.radians(hfov_deg)
    vfov = 2.0 * np.arctan(np.tan(hfov / 2.0) * h / w)

    u = (np.arange(w, dtype=np.float64) + 0.5) / w
    v = (np.arange(h, dtype=np.float64) + 0.5) / h
    uu, vv = np.meshgrid(u, v)

    phi = (uu - 0.5) * hfov
    theta = (vv - 0.5) * vfov

    x = np.cos(theta) * np.sin(phi)
    y = np.sin(theta)
    z = np.cos(theta) * np.cos(phi)
    if pitch_deg:
        # The camera looked down by pitch_deg and the panorama was levelled
        # (util.equirect_rotate), so the photo's rays point that much below the
        # panorama's horizon. y is DOWN here.
        t = np.radians(float(pitch_deg))
        y, z = y * np.cos(t) + z * np.sin(t), -y * np.sin(t) + z * np.cos(t)
    norm = np.sqrt(x * x + y * y + z * z)
    return x / norm, y / norm, z / norm


def _equirect_uv_for_rays(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equirectangular UV in [0, 1) for unit ray directions — matches the
    phi=atan2(x,z) / theta=asin(y) convention in pano_utils.map_image_to_pano."""
    phi = np.arctan2(x, z)
    theta = np.arcsin(np.clip(y, -1.0, 1.0))
    u = (phi / np.pi + 1.0) / 2.0
    v = theta / np.pi + 0.5
    return u, v


def _fit_panorama_depth_curve(
    da3_depth: np.ndarray,
    da3_placement_fov_deg: float,
    dap_pred_raw: np.ndarray,
    sky_mask: Optional[np.ndarray],
    num_bins: int = 14,
    min_samples: int = 300,
    pitch_deg: float = 0.0,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """
    Fits a monotonic lookup curve from DAP's raw (0-1) prediction to real metric depth, using
    the region where the hero photo (metric depth `da3_depth`, from Depth Anything 3) was
    placed into the panorama.

    da3_placement_fov_deg must be the horizontal FOV actually used to place the photo into the
    panorama (server/pipeline/panorama/panorama.py sends 2x the camera's own estimated FOV to
    WorldGen) — the correspondence has to match the real placement, not the true camera FOV.

    dap_pred_raw is DAP's native 0-1 output (i.e. panorama depth with the *100 metres
    assumption undone) — same shape as the target panorama.

    Returns (centers_sorted, medians_monotonic) — apply via _apply_panorama_depth_curve — or
    None if too few valid overlap samples survive filtering, signalling the caller should leave
    the panorama depth uncalibrated.
    """
    h, w = da3_depth.shape
    dap_h, dap_w = dap_pred_raw.shape

    x, y, z = _hero_photo_rays(h, w, da3_placement_fov_deg, pitch_deg=pitch_deg)
    u, v = _equirect_uv_for_rays(x, y, z)
    u_pix = np.clip(np.round(u * (dap_w - 1)).astype(np.int64), 0, dap_w - 1).ravel()
    v_pix = np.clip(np.round(v * (dap_h - 1)).astype(np.int64), 0, dap_h - 1).ravel()

    da3_samples = da3_depth.astype(np.float64).ravel()
    dap_samples = dap_pred_raw[v_pix, u_pix].astype(np.float64)

    valid = np.isfinite(da3_samples) & (da3_samples > 0) & np.isfinite(dap_samples) & (dap_samples > 0)
    if sky_mask is not None and sky_mask.shape == dap_pred_raw.shape:
        valid &= ~sky_mask[v_pix, u_pix]

    if valid.sum() < min_samples:
        return None

    da3_valid = da3_samples[valid]
    dap_valid = dap_samples[valid]

    edges = np.quantile(dap_valid, np.linspace(0.0, 1.0, num_bins + 1))
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    bin_idx = np.clip(np.digitize(dap_valid, edges) - 1, 0, num_bins - 1)

    centers, medians = [], []
    for b in range(num_bins):
        in_bin = bin_idx == b
        if not np.any(in_bin):
            continue
        centers.append(float(np.median(dap_valid[in_bin])))
        medians.append(float(np.median(da3_valid[in_bin])))

    if len(centers) < 2:
        return None

    order = np.argsort(centers)
    centers_sorted = np.array(centers)[order]
    # Depth should not decrease as DAP's raw prediction increases — enforce that prior so a
    # noisy bin can't punch a dip into the curve.
    medians_monotonic = np.maximum.accumulate(np.array(medians)[order])
    return centers_sorted, medians_monotonic


def _apply_panorama_depth_curve(
    dap_pred_raw: np.ndarray,
    centers_sorted: np.ndarray,
    medians_monotonic: np.ndarray,
    max_extrapolation_factor: float = 20.0,
) -> np.ndarray:
    """Applies a curve fitted by _fit_panorama_depth_curve to a (possibly different) raw
    DAP prediction array — the fitted raw→metric response curve is treated as a property of
    the DAP model, not of the specific image it ran on.

    The hero photo's overlap with the panorama only ever covers its own near-field content
    (a few to a few tens of metres) — it never sees genuinely distant terrain (mountains,
    open horizons). np.interp flat-clamps any raw value outside the fitted range to the
    curve's nearest endpoint, which collapses every one of those far pixels onto a single
    depth (whatever the hero photo's own farthest point happened to be) — mountains a
    kilometre away and a tree just past the fitted range end up at the *same* calibrated
    depth. Extrapolate instead, in log-depth space (DAP's raw output approaches its ceiling
    asymptotically as true depth grows, so metric depth should keep growing past the fitted
    range, not flatten) using the slope from a small tail of the fitted curve.

    DAP's raw output saturates well before true distance does: a mountainside a few hundred
    metres out and hard-clamped sky pixels both read at (or past) the same near-1.0 ceiling,
    right at the edge of a curve fit only against tens of metres of hero-photo overlap. A
    slope estimated from that fit's last few bins, applied over the (potentially large) gap
    out to the ceiling, is extremely sensitive to noise once exponentiated — a small slope
    error compounds into a wildly oversized, effectively fabricated depth (observed: tens of
    kilometres) for every pixel sharing that saturated raw value. That single huge, near-
    uniform outlier then dominates anything downstream that treats panorama depth as a
    trustworthy metric scale (height-map Y-bounds checks, the debug point-cloud export's
    colour normalization), silently discarding real terrain — mountains included — as
    "out of bounds" instead of just "far".

    Cap the extrapolated result at max_extrapolation_factor times the farthest (nearest)
    fitted median instead of letting it grow unbounded. This can't recover the true distance
    for pixels the model genuinely can't resolve — there's no signal left to extrapolate from
    once DAP saturates — but it keeps "far" bounded to a plausible multiple of the fit's own
    scale, monotonically ordered past the fitted range, rather than an arbitrary, ungrounded
    number.
    """
    x = dap_pred_raw.astype(np.float64).ravel()
    corrected = np.interp(x, centers_sorted, medians_monotonic)

    tail = min(3, len(centers_sorted) - 1)
    if tail >= 1:
        log_med = np.log(np.maximum(medians_monotonic, 1e-3))

        far_mask = x > centers_sorted[-1]
        if np.any(far_mask):
            dx = centers_sorted[-1] - centers_sorted[-1 - tail]
            slope = (log_med[-1] - log_med[-1 - tail]) / dx if abs(dx) > 1e-9 else 0.0
            extrapolated = np.exp(log_med[-1] + slope * (x[far_mask] - centers_sorted[-1]))
            far_cap = medians_monotonic[-1] * max_extrapolation_factor
            corrected[far_mask] = np.minimum(extrapolated, far_cap)

        near_mask = x < centers_sorted[0]
        if np.any(near_mask):
            dx = centers_sorted[tail] - centers_sorted[0]
            slope = (log_med[tail] - log_med[0]) / dx if abs(dx) > 1e-9 else 0.0
            extrapolated = np.exp(log_med[0] + slope * (x[near_mask] - centers_sorted[0]))
            near_floor = medians_monotonic[0] / max_extrapolation_factor
            corrected[near_mask] = np.maximum(extrapolated, near_floor)

    corrected = np.clip(corrected, 1e-3, 1e6)
    return corrected.reshape(dap_pred_raw.shape).astype(np.float32)


def _waterline_scale(
    depth: np.ndarray, type_map: np.ndarray, camera_height_m: float, water_type: int, sky_type: int,
    min_plane_m: float = 15.0, max_plane_m: float = 1000.0, min_below_deg: float = 0.75,
    run_floor_fraction: float = 0.8, smooth_cols: int = 9, scale_range: tuple[float, float] = (0.4, 3.0),
    column_mask: "np.ndarray | None" = None,
) -> tuple[np.ndarray, dict]:
    """Per-pixel scale that stands whatever meets the water at its waterline.

    A thing that touches the water surface at panorama row r is at the distance
    where that row's ray meets the water plane, h / tan(-lat): a sea stack, a far
    bank, a moored boat. The depth model has no such constraint and on Shark Fin
    put the stack's foot at 84 m where the plane says 51 m (the water beside it
    read 80 m too), so the stack stood 30 m behind its own surf. Every land pixel
    with water directly below it is a waterline; the run of non-water, non-sky
    pixels above it, where the model reads at least run_floor_fraction of the
    waterline's depth (the thing itself and what stands on it, not a nearer shore
    sloping down to it), is scaled by plane / model. Each waterline's ratio is
    median-smoothed with the waterlines of the smooth_cols neighbouring columns
    that sit within a few rows of it, and clamped to scale_range. column_mask
    limits the rule to columns (the photographed cone, where the segmentation and
    the camera height are the photograph's). Returns the (H, W) scale (1 where
    nothing applies) and a summary."""
    H, W = depth.shape
    scale = np.ones((H, W), dtype=np.float64)
    if camera_height_m <= 0.0:
        return scale, {"columns": 0, "pixels": 0}
    water = type_map == water_type
    sky = type_map == sky_type
    land = ~water & ~sky & np.isfinite(depth)
    lat = (0.5 - (np.arange(H) + 0.5) / H) * np.pi
    with np.errstate(divide="ignore", invalid="ignore"):
        plane = np.where(lat < -np.radians(min_below_deg), camera_height_m / np.tan(-lat), np.inf)
    usable = (plane >= min_plane_m) & (plane <= max_plane_m)
    wl = np.zeros((H, W), dtype=bool)
    wl[:-1] = land[:-1] & water[1:]
    wl &= usable[:, None]
    wl &= depth > 0
    if column_mask is not None:
        wl &= np.asarray(column_mask, dtype=bool)[None, :]
    rows_wl, cols_wl = np.nonzero(wl)
    if rows_wl.size < 3:
        return scale, {"columns": 0, "pixels": 0}
    ratio = plane[rows_wl] / depth[rows_wl, cols_wl]
    # Smooth each waterline's ratio with its neighbours: same run of coast, i.e.
    # within half of smooth_cols columns (circular) and 8 rows.
    k = max(1, smooth_cols // 2)
    order = np.lexsort((rows_wl, cols_wl))
    rows_s, cols_s, ratio_s = rows_wl[order], cols_wl[order], ratio[order]
    smoothed = np.empty_like(ratio_s)
    by_col: dict[int, np.ndarray] = {}
    for i in np.unique(cols_s):
        by_col[int(i)] = np.flatnonzero(cols_s == i)
    for n in range(rows_s.size):
        c, r = int(cols_s[n]), int(rows_s[n])
        acc = []
        for dc in range(-k, k + 1):
            cc = (c + dc) % W
            idx = by_col.get(cc)
            if idx is None:
                continue
            near = idx[np.abs(rows_s[idx] - r) <= 8]
            if near.size:
                acc.append(ratio_s[near])
        smoothed[n] = np.median(np.concatenate(acc)) if acc else ratio_s[n]
    smoothed = np.clip(smoothed, scale_range[0], scale_range[1])
    changed = 0
    for n in range(rows_s.size):
        c, r = int(cols_s[n]), int(rows_s[n])
        floor = run_floor_fraction * float(depth[r, c])
        r0 = r
        while r0 - 1 >= 0 and land[r0 - 1, c]:
            r0 -= 1
        seg = slice(r0, r + 1)
        take = depth[seg, c] >= floor
        scale[seg, c] = np.where(take, smoothed[n], scale[seg, c])
        changed += int(take.sum())
    return scale, {
        "columns": int(np.unique(cols_wl).size), "waterlines": int(rows_wl.size), "pixels": changed,
        "scale_p10": float(np.percentile(smoothed, 10)), "scale_p50": float(np.median(smoothed)),
        "scale_p90": float(np.percentile(smoothed, 90)),
    }


def _camera_height_scale(
    depth: np.ndarray,
    camera_height_m: float,
    min_elevation_deg: float,
    sky_mask: Optional[np.ndarray],
) -> tuple[float, float]:
    """Scale that puts the ground under the camera at camera_height_m.

    Every pixel in the rows steeper than min_elevation_deg below the horizon is
    assumed to be ground (flat enough there: at 45 deg and below, a 1 m camera
    sees at most 1.4 m away). Each gives a camera-height estimate
    depth * sin(elevation); the median is robust to the odd rock or flower.
    Returns (scale, implied_height), or (1.0, nan) when nothing can be measured.
    """
    h, w = depth.shape
    rows = np.arange(h)
    elevation = (0.5 - (rows + 0.5) / h) * 180.0          # +90 at the top row, -90 at the bottom
    steep = elevation <= -abs(min_elevation_deg)
    if not steep.any():
        return 1.0, float("nan")
    band = depth[steep]
    sin_e = np.sin(np.radians(-elevation[steep]))[:, None]
    valid = np.isfinite(band) & (band > 0)
    if sky_mask is not None and np.asarray(sky_mask).shape == depth.shape:
        valid &= ~np.asarray(sky_mask, dtype=bool)[steep]
    if valid.sum() < 100:
        return 1.0, float("nan")
    implied = float(np.median((band * sin_e)[valid]))
    if not np.isfinite(implied) or implied <= 1e-3:
        return 1.0, float("nan")
    return float(camera_height_m / implied), implied


def _saturation_plateau(depth: np.ndarray, sky_mask: Optional[np.ndarray]) -> float:
    """The depth the model saturates at: the largest non-sky value that survives a
    median filter. The mountain can be a tiny fraction of the non-sky pixels (under
    0.5 % on Rainier, with the meadow filling the lower hemisphere), so no high
    percentile finds it; the filtered maximum does, while a lone hot pixel does not."""
    from scipy.ndimage import median_filter
    h, w = depth.shape
    step = max(1, w // 1024)
    small = depth[::step, ::step].astype(np.float32)
    valid = np.isfinite(small) & (small > 0)
    if sky_mask is not None and np.asarray(sky_mask).shape == depth.shape:
        valid &= ~np.asarray(sky_mask, dtype=bool)[::step, ::step]
    if not valid.any():
        return float(np.nanmax(depth))
    filled = np.where(valid, small, 0.0)
    filtered = median_filter(filled, size=5)
    return float(filtered[valid].max())


_FAR_LANDMARK_WORDS = ("mountain", "peak", "summit", "ridge", "volcano", "massif", "hill", "range", "glacier")


def plan_far_knots(
    depth: np.ndarray,
    region_map: Optional[np.ndarray],
    sky_mask: Optional[np.ndarray],
    plan,
    columns: Optional[tuple[float, float]],
    min_ratio: float = 1.5,
    max_plan_m: Optional[float] = None,
) -> tuple[list[tuple[float, float]], dict]:
    """Depth knots (measured_m, plan_m) the far field should be remapped through.

    Forest: in each photographed column showing forest (region FOREST), the band's
    angular height and the plan's tree size imply a distance; the knot is the
    median implied distance against the median measured depth of those pixels.
    A far landmark (a mountain the plan puts kilometres away): the TERRAIN pixels
    above the horizon within 25 deg of its bearing, their median measured depth
    against its plan distance. Returns ([], stats) when there is nothing to do."""
    from pipeline.panorama_segmentation.panorama_region_result import RegionType

    stats: dict = {}
    if plan is None or region_map is None:
        return [], stats
    h, w = depth.shape
    rm = np.asarray(region_map)
    if rm.shape != depth.shape:
        from PIL import Image as _PILImage
        rm = np.asarray(_PILImage.fromarray(rm.astype(np.uint8)).resize((w, h), _PILImage.NEAREST))
    rm = np.rint(rm).astype(np.int32)
    valid = np.isfinite(depth) & (depth > 0)
    if sky_mask is not None and np.asarray(sky_mask).shape == depth.shape:
        valid &= ~np.asarray(sky_mask, dtype=bool)
    if columns is None:
        c0, c1 = 0, w
    else:
        c0, c1 = int(max(0, math.floor(columns[0]))), int(min(w, math.ceil(columns[1])))
    col_mask = np.zeros(w, dtype=bool)
    col_mask[c0:c1] = True
    knots: list[tuple[float, float]] = []

    sp = plan.size_prior("tree")
    forest = (rm == int(RegionType.FOREST)) & valid
    if sp is not None and forest[:, col_mask].any():
        size_m = float(sp[0])
        rows = np.arange(h)[:, None]
        has = forest.any(axis=0) & col_mask
        top = np.where(has, np.where(forest, rows, h).min(axis=0), np.nan).astype(float)
        bot = np.where(has, np.where(forest, rows, -1).max(axis=0), np.nan).astype(float)
        count = forest.sum(axis=0).astype(float)
        measured, implied = [], []
        smooth = max(3, w // 170)
        pad = smooth // 2
        for c in range(c0, c1):
            win_t = top[max(0, c - pad):c + pad + 1]
            win_b = bot[max(0, c - pad):c + pad + 1]
            win_t, win_b = win_t[np.isfinite(win_t)], win_b[np.isfinite(win_b)]
            if win_t.size < pad or win_b.size < pad or count[c] < 3:
                continue
            t, b = float(np.median(win_t)), float(np.median(win_b))
            if (count[c] / max(b - t + 1.0, 1.0)) < 0.35:
                continue
            el_t, el_b = (0.5 - t / h) * math.pi, (0.5 - b / h) * math.pi
            ang = math.tan(min(max(el_t, -1.2), 1.2)) - math.tan(min(max(el_b, -1.2), 1.2))
            if ang <= 1e-4:
                continue
            d = depth[:, c][forest[:, c]]
            if d.size == 0:
                continue
            measured.append(float(np.median(d)))
            implied.append(size_m / ang)
        if len(measured) >= max(8, (c1 - c0) // 40):
            m_f, p_f = float(np.median(measured)), float(np.median(implied))
            stats["forest"] = {"columns": len(measured), "measured_m": round(m_f, 1), "implied_m": round(p_f, 1),
                               "tree_m": size_m, "species": sp[2]}
            if max_plan_m is not None and p_f > max_plan_m:
                # The band must land on terrain the grid holds (Rainier: 209 m implied,
                # 200 m grid -> the band stood at 58 m, 3 m firs again).
                stats["forest"]["capped_m"] = round(max_plan_m, 1)
                p_f = max_plan_m
            if p_f >= min_ratio * m_f:
                knots.append((m_f, p_f))

    terrain = (rm == int(RegionType.TERRAIN)) & valid
    for lm in plan.items("landmarks", "inferred"):
        words = " ".join(str(lm.get(k) or "") for k in ("class", "phrase", "name")).lower()
        dist = lm.get("distance_m")
        bearing = lm.get("bearing_deg")
        if not any(wd in words for wd in _FAR_LANDMARK_WORDS) or not isinstance(dist, (int, float)) or dist < 500:
            continue
        if not isinstance(bearing, (int, float)):
            continue
        cc = (float(bearing) / 360.0 + 0.5) * w
        half = 25.0 / 360.0 * w
        lm_cols = np.zeros(w, dtype=bool)
        lm_cols[max(0, int(cc - half)):min(w, int(cc + half))] = True
        m = terrain & lm_cols[None, :]
        m[h // 2:, :] = False  # above the horizon
        if m.sum() < 200:
            continue
        m_m = float(np.median(depth[m]))
        stats.setdefault("landmarks", []).append({"name": lm.get("name"), "measured_m": round(m_m, 1), "plan_m": float(dist),
                                                  "pixels": int(m.sum())})
        if float(dist) >= min_ratio * m_m:
            knots.append((m_m, float(dist)))
    # Monotone in both coordinates, nearest first.
    knots.sort()
    out: list[tuple[float, float]] = []
    for m, p in knots:
        if out and (m <= out[-1][0] * 1.05 or p <= out[-1][1] * 1.05):
            continue
        out.append((m, p))
    return out, stats


def attached_hillside_mask(region_map: np.ndarray, depth: np.ndarray, near_m: float, max_step: float = 1.12) -> np.ndarray:
    """Non-sky pixels above the horizon that are the ground the camera stands on, climbing:
    each column is walked up from the horizon row for as long as the surface goes on without
    a break (depth within max_step of the row below) and nearer than near_m. A mountain behind
    a valley is a jump in depth and stays out; a hillside rising beside the path stays in."""
    from pipeline.panorama_segmentation.panorama_region_result import RegionType

    h, w = depth.shape
    rm = np.asarray(region_map)
    if rm.shape != (h, w):
        from PIL import Image as _PILImage
        rm = np.asarray(_PILImage.fromarray(rm.astype(np.uint8)).resize((w, h), _PILImage.NEAREST))
    solid = np.rint(rm).astype(np.int32) != int(RegionType.SKY)
    d = np.asarray(depth, dtype=np.float64)
    out = np.zeros((h, w), dtype=bool)
    r0 = h // 2
    alive = solid[r0] & np.isfinite(d[r0]) & (d[r0] < near_m)
    for r in range(r0 - 1, -1, -1):
        below, here = d[r + 1], d[r]
        ok = np.isfinite(here) & (here < near_m) & (here < below * max_step) & (here > below / max_step)
        alive = alive & solid[r] & ok
        if not alive.any():
            break
        out[r] = alive
    return out


def far_landform_mask(region_map: Optional[np.ndarray], shape: tuple[int, int],
                      depth: Optional[np.ndarray] = None, forest_far_m: Optional[float] = None) -> Optional[np.ndarray]:
    """Landform (TERRAIN, SNOW) pixels standing above the forest's skyline in their
    column, or above the horizon where no forest stands: the mountain. The depth
    model reads its foot at the treeline's own 25-33 m (Rainier), so a depth
    threshold alone splits the flank between the grid and the far-field shell
    (band8: a floating slab with its lower slopes missing); these pixels are the
    far field whatever their depth."""
    from pipeline.panorama_segmentation.panorama_region_result import RegionType

    if region_map is None:
        return None
    h, w = shape
    rm = np.asarray(region_map)
    if rm.shape != (h, w):
        from PIL import Image as _PILImage
        rm = np.asarray(_PILImage.fromarray(rm.astype(np.uint8)).resize((w, h), _PILImage.NEAREST))
    rm = np.rint(rm).astype(np.int32)
    landform = (rm == int(RegionType.TERRAIN)) | (rm == int(RegionType.SNOW))
    forest = rm == int(RegionType.FOREST)
    sky = rm == int(RegionType.SKY)
    rows = np.arange(h)[:, None]
    has = forest.any(axis=0)
    # A treeline is a band, not a column: forest in runs of columns narrower than a degree
    # (specks typed as trees on a bare slope) sent everything above them in those columns to
    # the far field, and the shell drew them as vertical streaks under the horizon.
    k = max(3, int(round(w / 360.0)))
    if has.any() and not has.all():
        ring = np.concatenate([has[-k:], has, has[:k]]).astype(np.int32)
        win = np.lib.stride_tricks.sliding_window_view(ring, k)
        full = win.all(axis=1)                      # windows of k columns all carrying forest
        keep = np.zeros(ring.shape[0], dtype=bool)
        for i in np.flatnonzero(full):
            keep[i:i + k] = True
        has = has & keep[k:-k]
        forest = forest & has[None, :]
    top = np.where(has, np.where(forest, rows, h).min(axis=0), h // 2)
    # Above the column's own treeline everything that is not sky is the far
    # side of the forest -- the mountain, and the green knolls at its foot the
    # region map types as vegetation (band15: a strip of sky between the
    # treeline and the mountain where those stayed in the grid as flat ground).
    # Where no forest stands, landform above the horizon only.
    above_tree = (rows < top[None, :]) & has[None, :] & ~sky & ~forest
    above_horizon = (rows < h // 2) & ~has[None, :] & landform
    out = above_tree | above_horizon
    if depth is not None and forest_far_m is not None and depth.shape == (h, w):
        # The far part of the forest itself -- the photographed treeline, not the
        # shrubs on the meadow -- goes with the mountain: the shell carries the
        # photograph's own canopy at its radius and the plan band's trees stand
        # in front of it. Left in the grid it lay flat on the ground at the
        # grid's edge and the sky showed between the spires and the mountain's
        # foot (band16). The whole run of forest rows under a far canopy pixel
        # goes with it: the depth model reads a tree's lower rows nearer than its
        # top (Rainier: 13-93 m under a canopy at 100-180 m), and lifted by depth
        # alone the canopy stood on the shell while its lower rows built a low
        # phantom hill in the grid with a strip of sky between (band17).
        far_forest = forest & (depth >= forest_far_m)
        if far_forest.any():
            starts = forest & ~np.roll(forest, 1, axis=0)
            starts[0] = forest[0]
            run_id = np.cumsum(starts, axis=0) * forest
            keyed = run_id + np.arange(w)[None, :] * (h + 1)
            hit = np.unique(keyed[far_forest])
            out |= forest & np.isin(keyed, hit)
    return out


def apply_far_knots(depth: np.ndarray, knots: list[tuple[float, float]]) -> np.ndarray:
    """Remap depth through the knots: identity up to 0.4 x the first knot's measured
    depth, then piecewise linear in log-log through the knots, the last segment's
    slope continued beyond them. Strictly monotone, continuous."""
    if not knots:
        return depth
    d0 = max(1.0, 0.4 * knots[0][0])
    xs = [math.log(d0)] + [math.log(m) for m, _ in knots]
    ys = [math.log(d0)] + [math.log(p) for _, p in knots]
    d = np.asarray(depth, dtype=np.float64)
    pos = np.isfinite(d) & (d > 0)
    ld = np.log(np.where(pos, d, 1.0))
    out = np.interp(ld, xs, ys)
    beyond = ld > xs[-1]
    if beyond.any():
        slope = (ys[-1] - ys[-2]) / max(xs[-1] - xs[-2], 1e-6)
        out[beyond] = ys[-1] + slope * (ld[beyond] - xs[-1])
    result = np.where(pos & (ld > xs[0]), np.exp(out), d)
    return result.astype(np.float32)


def _compress_far_range(
    depth: np.ndarray,
    max_depth_m: float,
    knee_fraction: float = 0.6,
) -> np.ndarray:
    """
    Fit `depth` inside max_depth_m by compressing the FAR end only, leaving the
    near field metrically intact.

    This replaces a uniform global rescale (scale = max_depth_m / farthest
    non-sky pixel, applied to every pixel). That rescale preserved relative
    distances exactly -- a ridge twice as far as another stayed twice as far --
    which sounds like the conservative choice and is the wrong invariant to
    protect. The pipeline has a second, independent, and far more load-bearing
    metric anchor: camera_height_meters. HeightMapGenerator unprojects ground
    as Y = depth * sin(phi) and expects flat ground under the camera to land at
    -camera_height_meters; every panorama UV, grid placement and elevation
    downstream is referred to that same origin. A uniform scale silently
    invalidates it.

    And the scale is set by the single most distant thing in the scene, which
    for any landscape photo is effectively unbounded. Measured on a Mount
    Rainier capture: the mountain is kilometres away, so fitting it into 100 m
    divided the whole map by ~6.5x. Ground 1.37 m below the camera came back as
    0.21 m of depth, putting the terrain surface ~0.9 m ABOVE the eye instead of
    1 m below it -- 97% of the reconstructed grid ended up above camera height,
    the camera was buried inside its own terrain, and every near-field panorama
    UV collapsed into a thin band either side of the horizon (v in [0.29, 0.54]),
    which is what turned the baked ground texture into a radial pinwheel of sky
    and snow. None of that is visible as a depth-map artifact; it only surfaces
    three stages later as geometry and texturing failures.

    So: identity below the knee, then a bounded exponential approach to
    max_depth_m above it.

        d' = d                                                    d <= knee
        d' = knee + (max - knee) * (1 - exp(-(d - knee)/(max - knee)))

    Continuous and C1 at the knee (both sides have unit slope there), strictly
    monotonic everywhere, and asymptotic to max_depth_m so nothing can exceed
    the budget without a hard clamp. Distant content keeps its ordering and
    stays distinguishable -- the real concern behind the original flat-clamp
    objection -- it just stops being proportional, which it never meaningfully
    was once a 15 km mountain had to fit in a 200 m grid.

    No sky_mask parameter: the curve is fixed by (max_depth_m, knee_fraction)
    alone rather than by the data's own maximum, so there is no basis pool to
    contaminate, and sky saturating at the ceiling can no longer drag real
    terrain down with it. That also makes it trivially reproducible across the
    two depth maps that must agree (PANORAMA_DEPTH and PANORAMA_OBJECT_DEPTH):
    applying the same deterministic function to both places the same real-world
    point at the same distance, with no scale factor to thread between them.

    knee_fraction: where identity ends, as a fraction of max_depth_m.
    """
    if max_depth_m is None or max_depth_m <= 0:
        return depth.astype(np.float32)

    knee = float(np.clip(knee_fraction, 0.0, 0.99)) * max_depth_m
    tail = max_depth_m - knee
    if tail <= 0:
        return np.minimum(depth, max_depth_m).astype(np.float32)

    d = depth.astype(np.float64)
    over = d > knee
    out = d.copy()
    out[over] = knee + tail * (1.0 - np.exp(-(d[over] - knee) / tail))
    # Asymptotic, so this only guards float error and non-finite input.
    return np.minimum(out, max_depth_m).astype(np.float32)


def calibrate_panorama_depth(
    da3_depth: np.ndarray,
    da3_placement_fov_deg: float,
    dap_pred_raw: np.ndarray,
    sky_mask: Optional[np.ndarray],
    num_bins: int = 14,
    min_samples: int = 300,
    max_extrapolation_factor: float = 20.0,
    max_depth_m: Optional[float] = None,
) -> Optional[np.ndarray]:
    """Fits a curve (see _fit_panorama_depth_curve) and applies it to dap_pred_raw in one call.
    Returns None if too few valid overlap samples survive filtering."""
    curve = _fit_panorama_depth_curve(
        da3_depth, da3_placement_fov_deg, dap_pred_raw, sky_mask, num_bins, min_samples
    )
    if curve is None:
        return None
    corrected = _apply_panorama_depth_curve(dap_pred_raw, *curve, max_extrapolation_factor=max_extrapolation_factor)
    if max_depth_m is not None:
        corrected = _compress_far_range(corrected, max_depth_m)
    return corrected


class PanoramaDepthCalibrationStage(PipelineStage):
    """
    Recalibrates both panorama depth maps (DAP's equirectangular depth, which converts its
    raw 0-1 output to metres via a flat, unverified *100 assumption and hard-clamps sky to
    1.0 — see server/pipeline/panorama_depth/pano_depth_imp.py) against ContextKey.DEPTH, the
    genuine metric depth Depth Anything 3 already estimated for the original hero photo before
    the panorama existed.

    The hero photo was placed into the panorama by WorldGen using a known ray mapping (see
    server/pipeline/panorama/pano_utils.py); this stage reproduces that mapping to find which
    panorama pixels came from the real photo, fits a monotonic lookup curve from DAP's raw
    prediction to DA3's metric depth over that overlap, and applies it across the whole
    panorama — replacing the fixed *100 guess with a scene-specific, empirically anchored
    scale. Distant terrain (very often beyond DAP's uncalibrated ~100 m ceiling, where it was
    previously indistinguishable from the hard-clamped sky value) is no longer flattened onto
    a uniform-radius arc.

    The curve is fit against ContextKey.PANORAMA_OBJECT_DEPTH (DAP run on the original,
    unmodified panorama) rather than ContextKey.PANORAMA_DEPTH (DAP run on panorama_terrain,
    after foreground inpainting) — the overlap region has to be real, untouched photo content
    to match DA3's genuine hero-photo depth. If part of the hero photo's footprint fell inside
    the foreground-removal mask, PANORAMA_DEPTH there is a hallucinated re-estimate, not the
    same scene DA3 measured. The fitted curve (a property of DAP's raw→metric response, not of
    a specific image) is then applied to both depth maps: PANORAMA_OBJECT_DEPTH (consumed by
    region/object analysis on the original panorama) and PANORAMA_DEPTH (consumed by Height
    Map / terrain reconstruction on the post-inpainting terrain plate).

    If too little of the hero photo's real (non-hallucinated) footprint survives filtering
    (e.g. a very narrow FOV, or a mostly-sky photo), calibration is skipped and both depth
    maps are left as DAP produced them.

    Input keys  (SemanticKey.DEPTH, SemanticKey.INTRINSICS) → ContextKey.DEPTH, ContextKey.INTRINSICS
    Output key  (SemanticKey.OUTPUT)                        → ContextKey.PANORAMA_DEPTH (overwritten in place)
                                                               ContextKey.PANORAMA_OBJECT_DEPTH (overwritten in place, if present)
    """

    @classmethod
    def config_class(cls) -> type[PanoramaDepthCalibrationConfiguration]:
        return PanoramaDepthCalibrationConfiguration

    def __init__(self, config: PanoramaDepthCalibrationConfiguration) -> None:
        super().__init__(config)

    def _resolved_keys(self):
        return self.keys({
            SemanticKey.DEPTH: ContextKey.DEPTH,
            SemanticKey.INTRINSICS: ContextKey.INTRINSICS,
            SemanticKey.OUTPUT: ContextKey.PANORAMA_DEPTH,
        })

    def run(self, context: PipelineContext) -> PipelineContext:
        cfg: PanoramaDepthCalibrationConfiguration = self.config
        depth_key, intrinsics_key, panorama_depth_key = self._resolved_keys()

        task = self.create_progress(1, "Panorama Depth Calibration…")

        da3_depth = context.input_depth(depth_key)
        intrinsics = context.input_intrinsics(intrinsics_key)
        panorama_depth = context.input_depth(panorama_depth_key)
        panorama_object_depth = context.input_depth(ContextKey.PANORAMA_OBJECT_DEPTH)
        sky_mask = context.input_sky_mask()

        if da3_depth is None or intrinsics is None or panorama_depth is None:
            self.log_warning("Missing metric depth, intrinsics, or panorama depth — skipping calibration")
            self.finish_progress(task)
            return context

        # Fit against the original (pre-foreground-inpainting) panorama depth when available —
        # see class docstring for why. Falls back to PANORAMA_DEPTH itself if it's missing.
        fit_source = panorama_object_depth if panorama_object_depth is not None else panorama_depth
        dap_pred_raw_fit = fit_source.depth.astype(np.float64) / 100.0

        # The photo is placed into the panorama at PLACEMENT_FOV_SCALE x its measured
        # FOV (see pipeline/panorama/placement.py) -- the correspondence here has to
        # use the same width or the overlap compares the wrong pixels.
        # A picture of a picture has no relief: the depth model reads a painting as the flat
        # canvas it is (Van Gogh's Irises: 1.93 to 2.08 m edge to edge), and a curve fitted to
        # that maps the whole panorama onto one distance (every depth 1.6 to 1.7 m). The
        # panorama's own depth then stands, scaled by the camera height below.
        hero = np.asarray(da3_depth.depth, dtype=np.float64)
        hero = hero[np.isfinite(hero) & (hero > 0)]
        flat_hero = hero.size > 0 and float(np.percentile(hero, 95) / max(np.percentile(hero, 5), 1e-6)) < 1.15
        if flat_hero:
            own = dap_pred_raw_fit[np.isfinite(dap_pred_raw_fit) & (dap_pred_raw_fit > 0) & (dap_pred_raw_fit < 0.99)]
            if sky_mask is not None and sky_mask.shape == dap_pred_raw_fit.shape:
                own = dap_pred_raw_fit[~sky_mask & np.isfinite(dap_pred_raw_fit) & (dap_pred_raw_fit > 0)]
        if flat_hero and own.size >= cfg.min_samples:
            centers = np.unique(np.quantile(own, np.linspace(0.01, 0.99, max(int(cfg.num_bins), 2))))
            curve = (centers, centers * 100.0) if len(centers) >= 2 else None
            self.log_warning(
                f"The picture's own depth is flat ({np.percentile(hero, 5):.2f} to {np.percentile(hero, 95):.2f} m, "
                f"5th to 95th percentile): a flat picture, not a scene measured in depth. The panorama's depth is "
                f"kept as estimated and scaled by the camera height")
        else:
          curve = _fit_panorama_depth_curve(
            da3_depth.depth,
            placement_fov_deg(intrinsics.fov),
            dap_pred_raw_fit,
            sky_mask,
            pitch_deg=float(context.input_object(PANORAMA_PITCH_KEY) or 0.0),
            num_bins=cfg.num_bins,
            min_samples=cfg.min_samples,
        )

        if curve is None:
            self.log_warning(
                "Not enough hero-photo/panorama overlap to calibrate — leaving panorama depth unchanged"
            )
            self.finish_progress(task)
            return context

        before_min, before_max = panorama_depth.min(), panorama_depth.max()
        dap_pred_raw = panorama_depth.depth.astype(np.float64) / 100.0
        calibrated_arr = _apply_panorama_depth_curve(
            dap_pred_raw, *curve, max_extrapolation_factor=cfg.max_extrapolation_factor
        )
        camera_height = cfg.camera_height_meters
        estimate = {"meters": camera_height, "source": "config"}
        if cfg.estimate_camera_height:
            try:
                measured = self._measure_camera_height(context, da3_depth.depth, intrinsics, panorama_depth.depth.shape)
            except Exception as exc:   # an estimate must never cost the run
                self.log_warning(f"Camera height estimate failed ({exc}); using {camera_height:.2f} m")
                measured = None
            if measured is not None:
                estimate = measured
                camera_height = measured["meters"]
        if cfg.plan_prior and estimate.get("source") == "photo":
            try:
                bound = self._structure_height_bound(context)
            except Exception as exc:
                self.log_warning(f"Structure height bound failed ({type(exc).__name__}: {exc})")
                bound = None
            if bound is not None and camera_height >= bound["height_m"]:
                from pipeline.scene_plan import ScenePlan as _SP
                _plan = _SP.from_context(context)
                planned = _plan.get("camera.height_m") if _plan is not None else None
                if isinstance(planned, (int, float)) and 0.3 <= planned < bound["height_m"]:
                    ratio = float(planned) / float(camera_height)
                    self.log_info(
                        f"Camera height: the size anchors say {camera_height:.2f} m, but {bound['name']} "
                        f"({bound['height_m']:.0f} m tall) rises {bound['top_deg']:.0f} deg above the horizon in the photograph, "
                        f"so the camera is below its top; the plan's {float(planned):.1f} m is, and is used (scale x{ratio:.2f})")
                    estimate = dict(estimate, meters=float(planned), scale=float(estimate.get("scale", 1.0)) * ratio,
                                    anchors_meters=float(camera_height), bounded_by=bound)
                    camera_height = float(planned)
        plan = None
        if cfg.plan_prior:
            from pipeline.scene_plan import ScenePlan
            plan = ScenePlan.from_context(context)
            if plan is not None:
                r = plan.prior(
                    "camera.height_m", measured=camera_height,
                    measured_source="photo" if estimate.get("source") == "photo" else "config",
                    tolerance=cfg.plan_height_tolerance,
                    sanity=lambda h: 0.3 <= h <= cfg.max_camera_height_m, label="camera height (m)",
                )
                self.log_info("Scene Plan: " + r.note)
                if r.changed:
                    camera_height = float(r.value)
                    estimate = {"meters": camera_height, "source": "plan", "evidence": r.evidence,
                                "measured": r.measured, "measured_source": estimate.get("source")}
                plan.publish(context, "calibration")
        context.add_object(CAMERA_HEIGHT_KEY, estimate)
        anchor_scale = 1.0
        if estimate.get("source") == "photo":
            # Measured from the photograph: its size anchors give DA3's metric scale
            # directly, and the curve maps the panorama onto DA3's units. The nadir
            # is generated content and disagreed with the photo by 1.55x on Paris
            # (tour boat 66 m away instead of ~40), so it is reported, not used.
            anchor_scale = float(estimate["scale"])
            _, implied = _camera_height_scale(calibrated_arr, camera_height, cfg.anchor_min_elevation_deg, sky_mask)
            calibrated_arr = calibrated_arr * anchor_scale
            self.log_info(
                f"Depth scaled x{anchor_scale:.2f} by the photo's size anchors (camera {camera_height:.2f} m); "
                f"the generated nadir would have implied {implied * anchor_scale:.2f} m"
            )
        elif cfg.anchor_to_camera_height:
            anchor_scale, implied = _camera_height_scale(
                calibrated_arr, camera_height, cfg.anchor_min_elevation_deg, sky_mask,
            )
            if anchor_scale != 1.0:
                calibrated_arr = calibrated_arr * anchor_scale
                self.log_info(
                    f"Depth anchored to the camera height: the nadir implies {implied:.2f} m, "
                    f"camera height is {camera_height:.2f} m ({estimate['source']}) -> both maps scaled x{anchor_scale:.2f}"
                )
            else:
                self.log_info("Depth anchor: nadir height could not be measured, scale unchanged")
        # Whatever meets the water stands at its waterline (see _waterline_scale).
        waterline_scale = None
        type_depth = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP_TERRAIN)
        if cfg.waterline_anchor and type_depth is not None and camera_height > 0:
            from pipeline.panorama_segmentation.panorama_region_result import RegionType
            from PIL import Image as _PILImage
            type_map = np.asarray(type_depth.depth)
            if type_map.shape != calibrated_arr.shape:
                type_map = np.asarray(_PILImage.fromarray(type_map.astype(np.uint8)).resize(
                    (calibrated_arr.shape[1], calibrated_arr.shape[0]), _PILImage.NEAREST))
            type_map = np.rint(type_map).astype(np.int32)
            column_mask = None
            cone = None
            if cfg.waterline_captured_only:
                try:
                    from util.captured_cone import captured_cone_from_context
                    cone = captured_cone_from_context(context, calibrated_arr.shape[1], calibrated_arr.shape[0])
                except Exception:
                    cone = None
            if cone is not None:
                W_ = calibrated_arr.shape[1]
                u0, u1 = cone.u_range
                margin = 5.0 / 360.0 * W_
                cols_ = np.arange(W_)
                column_mask = ((cols_ - (u0 - margin)) % W_) <= ((u1 + margin) - (u0 - margin)) % W_
            waterline_scale, wl_stats = _waterline_scale(
                calibrated_arr, type_map, camera_height, int(RegionType.WATER), int(RegionType.SKY),
                min_plane_m=cfg.waterline_min_plane_m, column_mask=column_mask,
            )
            if wl_stats.get("pixels", 0) > 0:
                calibrated_arr = calibrated_arr * waterline_scale
                self.log_info(
                    f"Waterline anchor: {wl_stats['columns']} column(s) meet the water at {cfg.waterline_min_plane_m:.0f}+ m; "
                    f"{wl_stats['pixels']} px standing on the water scaled to their waterline distance "
                    f"(scale p10/p50/p90 {wl_stats['scale_p10']:.2f}/{wl_stats['scale_p50']:.2f}/{wl_stats['scale_p90']:.2f})"
                )
            else:
                waterline_scale = None
        # Far-range compression, not a global scale: the near field has to stay
        # metric because camera_height_meters anchors everything downstream to it.
        # The curve depends only on max_depth_m, so applying the identical
        # function to PANORAMA_OBJECT_DEPTH below keeps both maps agreeing on
        # where any given real-world point sits, with no scale factor to thread
        # between them. See _compress_far_range.
        # The UNCOMPRESSED calibrated depth, kept alongside. PANORAMA_DEPTH below is
        # compressed into max_depth_m because everything that builds the near
        # terrain grid is tuned to that budget; the far field (the mountain that
        # really is kilometres away) is represented by FarFieldBackdropStage from
        # this map instead, at a scale the grid cannot hold. Ridge chains whose
        # metric depth lies beyond the grid are handed to that stage too (see
        # TerrainReconstructionStage.ridge_max_metric_depth_m).
        far_knots: list[tuple[float, float]] = []
        far_force = None
        region_depth = None
        if cfg.plan_far_anchor and plan is not None:
            region_depth = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP)
            cone_cols = None
            try:
                from util.captured_cone import captured_cone_from_context
                cone_ = captured_cone_from_context(context, calibrated_arr.shape[1], calibrated_arr.shape[0])
                if cone_ is not None:
                    cone_cols = cone_.u_range
            except Exception:
                cone_cols = None
            far_knots, far_stats = plan_far_knots(
                calibrated_arr, np.asarray(region_depth.depth) if region_depth is not None else None,
                sky_mask, plan, cone_cols, min_ratio=cfg.plan_far_min_ratio,
                max_plan_m=0.75 * cfg.grid_half_max_m if cfg.adaptive_grid else None,
            )
            if far_knots:
                calibrated_arr = apply_far_knots(calibrated_arr, far_knots)
                self.log_info("Scene Plan: far field remapped through "
                              + ", ".join(f"{m:.0f} m -> {p:.0f} m" for m, p in far_knots)
                              + f" (identity below {0.4 * far_knots[0][0]:.0f} m); " + str(far_stats))
                plan.overrides.append({
                    "field": "far field depth", "measured": [m for m, _ in far_knots], "measured_source": "panorama depth",
                    "plan": [p for _, p in far_knots], "evidence": "visible", "because": "forest band angle and landmark distances",
                    "used": [p for _, p in far_knots], "source": "plan", "note": str(far_stats),
                })
                plan.publish(context, "calibration")
            else:
                self.log_info(f"Scene Plan: far field left as measured; {far_stats}")
        metric = Depth(calibrated_arr.astype(np.float32))
        context.add_depth(ContextKey.PANORAMA_DEPTH_METRIC, metric)
        non_sky = calibrated_arr
        if sky_mask is not None and np.asarray(sky_mask).shape == calibrated_arr.shape:
            non_sky = calibrated_arr[~np.asarray(sky_mask, dtype=bool)]
        finite = non_sky[np.isfinite(non_sky)]
        far_start = 0.0
        if finite.size:
            # The saturation plateau is the top of the distribution, not a high
            # percentile of it: on Rainier the mountain is under 0.5 % of non-sky
            # pixels, so p99.5 (15 m) sat on the meadow and the far field started at
            # 10.8 m. p99.9 stays off single-pixel outliers.
            p50, p90, p995 = np.percentile(finite, [50, 90, 99.5])
            plateau = _saturation_plateau(calibrated_arr, sky_mask)
            far_start = float(cfg.far_fraction * plateau)
            context.add_object(ContextKey.FAR_FIELD_START_M, far_start)
            self.log_info(
                f"Metric panorama depth (uncompressed, non-sky): p50 {p50:.1f} m, p90 {p90:.1f} m, "
                f"p99.5 {p995:.1f} m, saturation plateau {plateau:.0f} m — far field starts at "
                f"{far_start:.1f} m ({cfg.far_fraction:.2f} x the plateau)"
            )
        max_depth_m = cfg.max_depth_m
        if cfg.adaptive_grid and finite.size:
            step = max(cfg.grid_step_m, 1.0)
            half = float(np.clip(far_start, cfg.grid_half_min_m, cfg.grid_half_max_m))
            half = float(np.ceil(half / step - 1e-6) * step)
            context.add_object(ContextKey.TERRAIN_GRID_SIZE_M, 2.0 * half)
            max_depth_m = half
            self.log_info(
                f"Terrain grid: {2.0 * half:.0f} m across (half {half:.0f} m from the far-field start "
                f"{far_start:.0f} m, clamped to {cfg.grid_half_min_m:.0f}-{cfg.grid_half_max_m:.0f} m); "
                f"depth ceiling {max_depth_m:.0f} m"
            )
        if far_knots and cfg.adaptive_grid and finite.size and far_start > max_depth_m:
            # With the far field metric (plan-anchored), "far" begins where the grid
            # ends: pixels deeper than the grid's half go to the far-field shell
            # (Height Map's far exclusion, Terrain Reconstruction's ridge handover)
            # instead of standing as a wall at the grid's edge, and the mountain's
            # summit is the shell's silhouette, not the grid's clipped crest.
            far_start = float(max_depth_m)
            context.add_object(ContextKey.FAR_FIELD_START_M, far_start)
            self.log_info(f"Far field starts at the grid's edge, {far_start:.0f} m (plan-anchored far field)")
            far_force = far_landform_mask(np.asarray(region_depth.depth) if region_depth is not None else None,
                                          calibrated_arr.shape, depth=calibrated_arr, forest_far_m=0.5 * float(max_depth_m))
            # On a steep hillside (plan: slope of 30% or more) the ground the camera stands on
            # climbs above the horizon beside it. That is near terrain, not the far field:
            # lifted to the shell it stood as flat sheets in the sky with level ground under them.
            if far_force is not None and far_force.any() and plan is not None and region_depth is not None:
                try:
                    steep = str(plan.get("terrain.kind") or "") == "slope" and float(plan.get("terrain.slope_pct") or 0.0) >= 30.0
                except (TypeError, ValueError):
                    steep = False
                if steep:
                    hill = attached_hillside_mask(np.asarray(region_depth.depth), calibrated_arr, near_m=float(max_depth_m))
                    kept = int((far_force & hill).sum())
                    if kept:
                        far_force = far_force & ~hill
                        self.log_info(f"Far field: {kept} landform px above the horizon are the hillside the camera stands on "
                                      f"(unbroken from the ground at the horizon, nearer than {max_depth_m:.0f} m) and stay terrain")
            if far_force is not None and far_force.any():
                floor_m = 1.1 * float(max_depth_m)
                lifted = int((far_force & (calibrated_arr < floor_m)).sum())
                calibrated_arr = np.where(far_force, np.maximum(calibrated_arr, floor_m), calibrated_arr)
                self.log_info(f"Far field: {int(far_force.sum())} landform px above the treeline are the far field;"
                              f" {lifted} of them read nearer than {floor_m:.0f} m and were lifted to it")
                # The metric map was published above; the shell and the ridge
                # handover read it, so it must carry the lift too.
                context.add_depth(ContextKey.PANORAMA_DEPTH_METRIC, Depth(calibrated_arr.astype(np.float32)))
        if max_depth_m is not None:
            calibrated_arr = _compress_far_range(calibrated_arr, max_depth_m)
        calibrated = Depth(calibrated_arr)
        if self.temp is not None:
            calibrated.save_debug_image(self.temp / "pano_depth_calibrated.png")

        self.log_info(
            f"Calibrated panorama depth {before_min:.1f} → {before_max:.1f} m (raw) "
            f"into {calibrated.min():.1f} → {calibrated.max():.1f} m (calibrated"
            + (
                f", far range compressed above {0.6 * max_depth_m:.0f} m "
                f"to fit {max_depth_m:.0f} m)"
                if max_depth_m is not None else ")"
            )
        )
        context.add_depth(panorama_depth_key, calibrated)

        if panorama_object_depth is not None:
            obj_before_min, obj_before_max = panorama_object_depth.min(), panorama_object_depth.max()
            calibrated_object_arr = _apply_panorama_depth_curve(
                dap_pred_raw_fit, *curve, max_extrapolation_factor=cfg.max_extrapolation_factor
            )
            calibrated_object_arr = calibrated_object_arr * anchor_scale
            if waterline_scale is not None:
                calibrated_object_arr = calibrated_object_arr * waterline_scale
            if far_knots:
                calibrated_object_arr = apply_far_knots(calibrated_object_arr, far_knots)
                if far_force is not None and far_force.shape == calibrated_object_arr.shape:
                    calibrated_object_arr = np.where(
                        far_force, np.maximum(calibrated_object_arr, 1.1 * float(max_depth_m)), calibrated_object_arr)
            if max_depth_m is not None:
                # The identical curve PANORAMA_DEPTH got above -- it's a pure
                # function of max_depth_m, so both maps place the same real-world
                # point at the same distance without sharing any fitted state.
                calibrated_object_arr = _compress_far_range(
                    calibrated_object_arr, max_depth_m
                )
            calibrated_object = Depth(calibrated_object_arr)
            if self.temp is not None:
                calibrated_object.save_debug_image(self.temp / "pano_object_depth_calibrated.png")
            self.log_info(
                f"Calibrated panorama object depth {obj_before_min:.1f} → {obj_before_max:.1f} m (raw) "
                f"into {calibrated_object.min():.1f} → {calibrated_object.max():.1f} m (calibrated"
                + (
                    f", far range compressed to fit {max_depth_m:.0f} m)"
                    if max_depth_m is not None else ")"
                )
            )
            context.add_depth(ContextKey.PANORAMA_OBJECT_DEPTH, calibrated_object)

        self.advance_progress(task)
        self.finish_progress(task)
        return context

    def _structure_height_bound(self, context) -> "dict | None":
        """The lowest plan landmark building that the photograph shows rising above the
        horizon: {"name", "height_m", "top_deg"}, or None. A camera that sees a roofline
        above its horizon is below that roof, whatever the size anchors say (a handful of
        painted pedestrians put Pissarro's hotel window 25 m up, above the 22 m blocks whose
        mansards fill the top of his canvas; every placed building then sat under the horizon)."""
        from pipeline.scene_plan import ScenePlan
        from pipeline.panorama_segmentation.panorama_region_result import RegionType
        plan = ScenePlan.from_context(context)
        tmap = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP)
        if plan is None or tmap is None:
            return None
        tm = np.rint(np.asarray(getattr(tmap, "depth", tmap))).astype(np.int32)
        H, W = tm.shape
        # Only the photographed rows count: above the frame the panorama is generated,
        # and its sky is often typed "wall".
        from util.captured_cone import captured_cone_from_context
        cone = captured_cone_from_context(context, W, H)
        if cone is None:
            return None
        v_top = int(max(0, np.ceil(cone.v_range[0])))
        half_fov = float(cone.hfov_deg) / 2.0
        best = None
        for lm in plan.get("landmarks") or []:
            if not isinstance(lm, dict) or lm.get("evidence") != "visible":
                continue
            if str(lm.get("category") or "").lower() not in ("building", "tower", "church", "house"):
                continue
            h, b = lm.get("height_m"), lm.get("bearing_deg")
            if not isinstance(h, (int, float)) or not isinstance(b, (int, float)) or h <= 0:
                continue
            c0 = int(round(((b - 4.0) / 360.0 + 0.5) * W)) % W
            c1 = int(round(((b + 4.0) / 360.0 + 0.5) * W)) % W
            cols = tm[:, c0:c1] if c0 < c1 else np.concatenate([tm[:, c0:], tm[:, :c1]], axis=1)
            built = (cols == int(RegionType.BUILT)).mean(axis=1) >= 0.5
            # A visible landmark is in the frame; a plan bearing past its edge is the plan's
            # wider guess of the lens, so the landmark is looked for at that edge.
            b = float(np.clip(float(b), -(half_fov - 5.0), half_fov - 5.0))
            rows = v_top + np.flatnonzero(built[v_top: H // 2])
            if rows.size < 4:
                continue
            top_deg = (0.5 - (rows.min() + 0.5) / H) * 180.0
            if top_deg < 3.0:
                continue
            if best is None or h < best["height_m"]:
                best = {"name": str(lm.get("name") or lm.get("class") or "a building"), "height_m": float(h),
                        "top_deg": float(top_deg)}
        return best

    def _measure_camera_height(self, context: PipelineContext, da3: np.ndarray, intrinsics, pano_shape) -> Optional[dict]:
        """Camera height from the photograph, or None when the evidence is not there.

        1. Ground plane: RANSAC over DA3's photo point cloud below the image middle,
           normal within 20 deg of vertical; the plane's distance from the camera is
           the height in DA3 units.
        2. Scale: every photographed person / car / ... (by its photo box, kept only
           when its height:width is one instance's) measured at DA3's median depth in
           its box; prior height / measured height is the metric scale.
        Needs at least one anchor; several must agree within max_anchor_spread."""
        from util.captured_cone import captured_cone_from_context
        from pipeline.object_typing.categories import normalize_category
        cfg: PanoramaDepthCalibrationConfiguration = self.config
        depth = np.asarray(da3, dtype=np.float64)
        dh, dw = depth.shape[:2]
        # Intrinsics are given at their own resolution; bring them to the depth map's.
        iw = float(getattr(intrinsics, "width", dw) or dw)
        ih = float(getattr(intrinsics, "height", dh) or dh)
        fx = float(intrinsics.fx) * dw / iw
        fy = float(intrinsics.fy) * dh / ih
        px = float(getattr(intrinsics, "px", iw / 2.0)) * dw / iw
        py = float(getattr(intrinsics, "py", ih / 2.0)) * dh / ih

        v, u = np.mgrid[0:dh, 0:dw]
        pts = np.stack([(u + 0.5 - px) / fx * depth, (v + 0.5 - py) / fy * depth, depth], axis=-1)
        sel = (v > dh * 0.55) & np.isfinite(depth) & (depth > 0)
        cloud = pts[sel]
        if len(cloud) < 500:
            return None
        rng = np.random.default_rng(self.config.seed)
        tol = 0.03 * float(np.median(cloud[:, 2]))
        best = None
        for _ in range(400):
            a = cloud[rng.choice(len(cloud), 3, replace=False)]
            n = np.cross(a[1] - a[0], a[2] - a[0])
            norm = np.linalg.norm(n)
            if norm < 1e-12:
                continue
            n = n / norm
            n = n if n[1] > 0 else -n            # image y points down, toward the ground
            if n[1] < np.cos(np.radians(20.0)):
                continue
            inliers = np.abs((cloud - a[0]) @ n) < tol
            if best is None or inliers.sum() > best.sum():
                best = inliers
        if best is None or best.mean() < 0.4:
            self.log_info("Camera height: no clean ground plane in the photo, keeping the configured height")
            return None
        q = cloud[best]
        centre = q.mean(axis=0)
        normal = np.linalg.svd(q - centre, full_matrices=False)[2][2]   # thin: the full U is N x N
        normal = normal if normal[1] > 0 else -normal
        height_da3 = float(abs(centre @ normal))

        cone = captured_cone_from_context(context, pano_shape[1], pano_shape[0])
        if cone is None:
            return None
        sx, sy = dw / float(cone.photo_w), dh / float(cone.photo_h)
        ratios, weights, used, tall = [], [], [], []
        # The labeler's photo detections when it published them, else the blobs.
        candidates = context.input_object("photo_detections")
        if candidates is None:
            count = int(context.input_object(ContextKey.OBJECT_COUNT) or 0)
            candidates = [context.input_object(f"metadata_{i}") or {} for i in range(count)]
        for idx, m in enumerate(candidates):
            cls = normalize_category(m.get("vetoed_class") or m.get("class"))
            box = m.get("photo_box")
            if cls not in _HEIGHT_ANCHORS or not box or m.get("synthetic"):
                continue
            prior, min_aspect = _HEIGHT_ANCHORS[cls]
            x, y, w, h = (float(b) for b in box)
            if w <= 0 or h / w < min_aspect or h * sy < 4:
                continue
            patch = depth[int(y * sy):int((y + h) * sy) + 1, int(x * sx):int((x + w) * sx) + 1]
            patch = patch[np.isfinite(patch) & (patch > 0)]
            if patch.size == 0:
                continue
            measured = h * sy * float(np.median(patch)) / fy
            if measured <= 1e-4:
                continue
            ratios.append(prior / measured)
            weights.append(float(m.get("confidence") or m.get("score") or 0.5))
            used.append(f"{cls} {int(w)}x{int(h)} px x{prior / measured:.1f}")
            tall.append(h * sy)
        # An anchor only a few depth-map pixels tall is measured at whatever depth
        # surrounds it (the lawn in front of a parked car, the wall behind it) and at a
        # height the box rounds; both make it look small, so the scale comes out large
        # (San Francisco: cars 18 and 24 photo px tall gave x4.5 and x3.7 beside a 55 px
        # car's x1.9, and the camera 16 m up). With a resolved anchor in the photo the
        # unresolved ones are left out; alone they are still better than nothing.
        resolved = [t >= cfg.min_anchor_depth_px for t in tall]
        if any(resolved) and not all(resolved):
            dropped = [u for u, r in zip(used, resolved) if not r]
            ratios = [x for x, r in zip(ratios, resolved) if r]
            weights = [x for x, r in zip(weights, resolved) if r]
            used = [x for x, r in zip(used, resolved) if r]
            self.log_info(
                f"Camera height: {len(dropped)} anchor(s) under {cfg.min_anchor_depth_px:.0f} depth-map px tall "
                f"left out beside {len(used)} resolved one(s): {', '.join(dropped)}"
            )
        if not ratios:
            self.log_info(
                f"Camera height: ground plane {height_da3:.2f} (DA3 units) but nothing of known size "
                f"in the photo to scale it, keeping the configured {cfg.camera_height_meters:.2f} m"
            )
            return None
        ratios_arr = np.asarray(ratios)
        spread = float(ratios_arr.max() / ratios_arr.min())
        if spread > cfg.max_anchor_spread:
            self.log_info(
                f"Camera height: size anchors disagree {spread:.1f}x ({', '.join(used)}), "
                f"keeping the configured {cfg.camera_height_meters:.2f} m"
            )
            return None
        scale = float(np.exp(np.average(np.log(ratios_arr), weights=np.asarray(weights))))
        meters = height_da3 * scale
        if not np.isfinite(meters) or meters < 0.5 or meters > cfg.max_camera_height_m:
            self.log_info(f"Camera height: measured {meters:.1f} m is out of range, keeping the configured height")
            return None
        self.log_info(
            f"Camera height measured from the photo: {meters:.2f} m (ground plane {height_da3:.2f} DA3 units "
            f"x scale {scale:.2f} from {len(ratios)} anchor(s): {', '.join(used)})"
        )
        return {"meters": round(meters, 3), "source": "photo", "anchors": len(ratios),
                "plane_da3": round(height_da3, 4), "scale": round(scale, 4)}

    def has_expected_output(self, context: PipelineContext) -> bool:
        # context.depth() would also match ContextKey.PANORAMA_DEPTH written by the earlier
        # "Panorama Depth" stage (it walks all prior stages), which would make this always
        # look "already done" even before it ever ran. has_stage_output() is scoped to this
        # stage's own writes only.
        _, _, panorama_depth_key = self._resolved_keys()
        return context.has_stage_output(panorama_depth_key)

    def model_names(self) -> list[str]:
        return []
