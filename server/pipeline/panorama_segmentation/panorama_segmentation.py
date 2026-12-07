import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from PIL import Image as PILImage
from scipy.ndimage import uniform_filter1d, zoom as ndimage_zoom

from remote_connection.remote_client import RemoteClient
from pipeline.panorama.placement import placement_fov_deg
from pipeline.pipeline_stage import PipelineStageConfiguration, PipelineStage, SemanticKey
from pipeline.pipeline_context import PipelineContext, ContextKey
from pipeline.panorama_segmentation.panorama_region_result import (
    PanoramaRegionResult,
    PanoramaRegion,
    RegionType,
    coarse_type_for_label,
    ambiguity_strategy_for_label,
    AMBIGUITY_CORROBORATION,
    AMBIGUITY_CONFIDENCE,
    build_type_idx_map,
    colorize_region_type_map,
)
from util.image_utils import Image

# Minimum fraction of panorama pixels a connected component must cover to be
# reported as an individual region entry.
_MIN_REGION_FRACTION = 0.005

_MODEL_ID = "nvidia/segformer-b5-finetuned-ade-640-640"
_MODEL_IDS = {
    "segformer": "nvidia/segformer-b5-finetuned-ade-640-640",
    "mask2former": "facebook/mask2former-swin-large-ade-semantic",
}


class PanoramaSegmentationClient(RemoteClient):
    def __init__(self, device) -> None:
        script_path = Path(__file__).parent / "panorama_segmentation_imp.py"
        super().__init__(device=device, conda_env="frame", script_path=script_path)

    @classmethod
    def model_names(cls) -> list[str]:
        return [_MODEL_ID]

    def segment(
        self, panorama: PILImage.Image, temp_path: Path, photo: PILImage.Image | None = None,
        photo_hfov_deg: float | None = None, model: str = "segformer", views: dict | None = None,
    ) -> dict:
        return self.send(
            action="segment", temp_path=temp_path,
            input={
                "panorama": panorama, "photo": photo, "photo_hfov_deg": photo_hfov_deg,
                "model": model, "views": views or {},
            },
        )


def _connected_components(mask: np.ndarray) -> tuple[np.ndarray, int]:
    from scipy.ndimage import label as ndimage_label
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int32)
    labels, n = ndimage_label(mask, structure=structure)
    return labels, n


class _SegmentationResult(NamedTuple):
    result: PanoramaRegionResult
    type_idx_map: np.ndarray            # raw per-pixel coarse type, straight from argmax
    resolved_type_idx_map: np.ndarray   # type_idx_map with uncorroborated-ambiguous pixels overwritten by their runner-up type
    confidence_map: np.ndarray          # per-pixel top-1 softmax confidence
    runnerup_type_idx_map: np.ndarray   # per-pixel coarse type of the model's 2nd-best class
    ambiguous_mask: np.ndarray          # bool; True where resolved_type_idx_map differs from type_idx_map


def _build_result(raw: dict, confidence_margin_threshold: float = 0.2) -> _SegmentationResult:
    label_map = np.array(raw["label_map"], dtype=np.int16)
    confidence_map = np.asarray(raw["confidence_map"], dtype=np.float32)
    runnerup_label_map = np.asarray(raw["runnerup_label_map"], dtype=np.int16)
    runnerup_confidence_map = np.asarray(raw["runnerup_confidence_map"], dtype=np.float32)
    id2label: dict[int, str] = {int(k): v for k, v in raw["id2label"].items()}
    h, w = label_map.shape
    total_pixels = h * w
    n_types = len(RegionType)

    # top1 >= top2 by construction (topk), so this is never negative.
    margin_map = confidence_map - runnerup_confidence_map

    type_idx_map = build_type_idx_map(label_map, id2label)
    runnerup_type_idx_map = build_type_idx_map(runnerup_label_map, id2label)
    resolved_type_idx_map = type_idx_map.copy()
    ambiguous_mask = np.zeros((h, w), dtype=bool)

    result = PanoramaRegionResult()
    type_pixel_counts: dict[RegionType, int] = {rt: 0 for rt in RegionType}

    # Group ADE20K class IDs by coarse region type.
    ids_for_type: dict[RegionType, list[int]] = {rt: [] for rt in RegionType}
    for class_id, label_name in id2label.items():
        region_type = coarse_type_for_label(label_name)
        ids_for_type[region_type].append(class_id)

    for region_type, class_ids in ids_for_type.items():
        if not class_ids:
            continue

        # Build a boolean mask for all pixels of this coarse type.
        type_mask = np.zeros((h, w), dtype=bool)
        for cid in class_ids:
            type_mask |= (label_map == cid)

        type_pixel_counts[region_type] = int(type_mask.sum())
        if type_pixel_counts[region_type] == 0:
            continue

        # Find connected components above the minimum area threshold. First
        # pass gathers each component's own stats -- including its own
        # dominant label (previously computed once from the whole
        # type_mask and shared across every component of this type, which
        # would silently blend a real, unambiguous component's identity
        # into a nearby ambiguous one's; the checks below need each
        # component's true, individual stats to mean anything).
        comp_labels, n_comps = _connected_components(type_mask)
        components: list[dict] = []
        for comp_id in range(1, n_comps + 1):
            comp_mask = comp_labels == comp_id
            comp_pixels = int(comp_mask.sum())
            area_fraction = comp_pixels / total_pixels
            if area_fraction < _MIN_REGION_FRACTION:
                continue

            dominant_label_name = _dominant_label_name(label_map, comp_mask, class_ids, id2label)
            ys, xs = np.where(comp_mask)
            runnerup_counts = np.bincount(
                runnerup_type_idx_map[comp_mask].astype(np.int64), minlength=n_types
            )
            components.append({
                "mask": comp_mask,
                "label_name": dominant_label_name,
                "strategy": ambiguity_strategy_for_label(dominant_label_name),
                "area_fraction": area_fraction,
                "bbox": (int(xs.min()), int(ys.min()), int(xs.max()) - int(xs.min()) + 1, int(ys.max()) - int(ys.min()) + 1),
                "centroid": (float(xs.mean()), float(ys.mean())),
                "mean_confidence": float(confidence_map[comp_mask].mean()),
                "mean_margin": float(margin_map[comp_mask].mean()),
                # Majority vote of this component's own pixels' runner-up
                # type, not just the single dominant pixel's -- a component-
                # level summary for AMBIGUITY_CONFIDENCE's ground-valid check
                # below. Per-pixel resolution below still uses the full
                # per-pixel runnerup_type_idx_map, not this summary.
                "dominant_runnerup_type": RegionType(int(np.argmax(runnerup_counts))),
            })

        # Corroboration support: is a *different* component of this same
        # coarse type present with no ambiguity strategy at all (i.e. an
        # unquestionable label)? Only consulted by AMBIGUITY_CORROBORATION
        # components below -- see that strategy's docstring in
        # panorama_region_result.py. Every component remaining here already
        # cleared _MIN_REGION_FRACTION, so this needs no extra size check.
        unambiguous_present = any(c["strategy"] is None for c in components)

        for c in components:
            strategy = c["strategy"]
            if strategy == AMBIGUITY_CORROBORATION:
                # Two components that are each the same confusable call (e.g.
                # two "wall"-labeled cliff faces) don't corroborate each
                # other -- corroboration has to come from a component with no
                # ambiguity strategy at all.
                well_supported = unambiguous_present
            elif strategy == AMBIGUITY_CONFIDENCE:
                # Only distrust a genuinely close call (low margin) against a
                # plausible ground-valid alternative -- a confidently-called
                # region, or one whose only alternative isn't ground-valid
                # either, is left alone.
                well_supported = (
                    c["mean_margin"] >= confidence_margin_threshold
                    or not c["dominant_runnerup_type"].ground_valid
                )
            else:
                well_supported = True

            if strategy is not None and not well_supported:
                ambiguous_mask[c["mask"]] = True
                resolved_type_idx_map[c["mask"]] = runnerup_type_idx_map[c["mask"]]

            result.regions.append(
                PanoramaRegion(
                    region_type=region_type.label,
                    label_name=c["label_name"],
                    area_fraction=round(c["area_fraction"], 4),
                    bbox=c["bbox"],
                    centroid=(round(c["centroid"][0], 1), round(c["centroid"][1], 1)),
                    mean_confidence=round(c["mean_confidence"], 4),
                    mean_margin=round(c["mean_margin"], 4),
                    ambiguity_strategy=strategy,
                    well_supported=well_supported,
                )
            )

    result.regions.sort(key=lambda r: r.area_fraction, reverse=True)

    result.type_fractions = {
        rt.label: round(count / total_pixels, 4)
        for rt, count in type_pixel_counts.items()
        if count > 0
    }
    result.present_types = [
        rt.label for rt in RegionType if type_pixel_counts.get(rt, 0) > 0
    ]
    return _SegmentationResult(
        result=result,
        type_idx_map=type_idx_map,
        resolved_type_idx_map=resolved_type_idx_map,
        confidence_map=confidence_map,
        runnerup_type_idx_map=runnerup_type_idx_map,
        ambiguous_mask=ambiguous_mask,
    )


def _clean_nadir_band(
    type_idx_map: np.ndarray,
    nadir_cutoff_deg: float,
    nadir_band_deg: float,
) -> np.ndarray:
    """
    Replace the panorama's near-nadir rows (looking almost straight down at the
    tripod/rig) with an estimate borrowed from the reliable ring just above them,
    rather than trusting SegFormer there directly. That band is heavily warped
    by the equirectangular projection and shows content (the rig, the operator's
    feet, extreme close-range blur) a model trained on rectilinear photos wasn't
    trained on, so its labels there are close to noise (e.g. flagging distorted
    ground as WATER).

    Equirectangular rows map linearly to elevation angle (row 0 = +90°/zenith,
    row h-1 = -90°/nadir), independent of scene geometry, so the cutoff can be
    computed directly from image height. Everything at/below nadir_cutoff_deg is
    replaced by a per-column majority vote taken over the nadir_band_deg of rows
    immediately above the cutoff, then smoothed circularly along the row (it's a
    full 360° ring — the left and right edges are adjacent, not a hard border)
    to remove single-column segmentation noise before extending it straight down
    through the excluded band.
    """
    h, w = type_idx_map.shape
    n_types = len(RegionType)

    # Row -> elevation angle (deg) is linear and independent of world geometry.
    cutoff_row = int(np.clip(np.ceil((90.0 - nadir_cutoff_deg) / 180.0 * h - 0.5), 0, h))
    band_row = int(np.clip(np.floor((90.0 - (nadir_cutoff_deg + nadir_band_deg)) / 180.0 * h - 0.5), 0, cutoff_row))
    if cutoff_row >= h or cutoff_row <= band_row:
        return type_idx_map

    band = type_idx_map[band_row:cutoff_row]
    one_hot = band[:, None, :] == np.arange(n_types, dtype=type_idx_map.dtype)[None, :, None]
    ring = one_hot.sum(axis=0).argmax(axis=0).astype(type_idx_map.dtype)  # (w,) majority vote per column

    kernel_px = max(1, int(round(w * 0.01)))  # ~3.6° of azimuth
    scores = np.stack([
        uniform_filter1d((ring == t).astype(np.float32), size=2 * kernel_px + 1, mode="wrap")
        for t in range(n_types)
    ])
    ring = scores.argmax(axis=0).astype(type_idx_map.dtype)

    cleaned = type_idx_map.copy()
    cleaned[cutoff_row:] = ring[np.newaxis, :]
    return cleaned


def _reject_unreferenced_water(
    type_idx_map: np.ndarray,
    runnerup_type_idx_map: np.ndarray,
    reference_type_idx_map: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Drop WATER pixels that a reference segmentation of the same scene doesn't also
    call water, replacing each with its own runner-up type (GROUND if that's water
    too). Returns (corrected map, mask of corrected pixels).

    This exists for the terrain-scoped pass, whose input is the object-removed +
    LoRA-corrected panorama. Removing foreground objects is meant to reveal the
    ground behind them -- it must never be able to CREATE water that the actual
    photograph never showed. It reliably does: on the Rainier capture, inpainting
    replaced a wildflower meadow with a smooth grey gravel wash, which SegFormer
    then called "water"/"sea" across whole tiles of the near field. Those calls
    weren't low-margin enough for AMBIGUITY_CONFIDENCE to catch (0.43-0.67, well
    over the 0.2 threshold) and _clean_nadir_band then extended them straight down
    every affected column, so 21.7% of the nadir band read as water. Downstream
    that became a lake surface half a metre ABOVE its own shoreline, directly
    under the viewer, with every near-field flower and tree submerged beneath it.

    The original panorama is the right reference: it's the same scene, same
    geometry, same model, but with the pixels that were actually photographed.
    Water it doesn't see isn't there.
    """
    reference = reference_type_idx_map
    if reference.shape != type_idx_map.shape:
        zoom = (type_idx_map.shape[0] / reference.shape[0], type_idx_map.shape[1] / reference.shape[1])
        reference = ndimage_zoom(reference, zoom, order=0)

    water = int(RegionType.WATER)
    unreferenced = (type_idx_map == water) & (reference != water)
    if not unreferenced.any():
        return type_idx_map, unreferenced

    corrected = type_idx_map.copy()
    fallback = np.where(runnerup_type_idx_map == water, int(RegionType.GROUND), runnerup_type_idx_map)
    # Where the photograph's own segmentation says snow, it is snow: Rainier's snow
    # patch read as water once the flowers in front of it were painted out, and its
    # runner-up there is ground, so the patch was textured as gravel.
    fallback = np.where(reference == int(RegionType.SNOW), int(RegionType.SNOW), fallback)
    corrected[unreferenced] = fallback[unreferenced].astype(corrected.dtype)
    return corrected, unreferenced


def _reject_planned_no_water(
    type_idx_map: np.ndarray,
    runnerup_type_idx_map: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Every WATER pixel to its runner-up type when that is something one stands on
    (ground, terrain, snow), else GROUND. Returns (corrected map, mask of corrected pixels).

    For a scene whose plan says, from the photograph itself, that it holds no water. A
    rain-wet street mirrors the sky and the facades, and both segmenters agree it is
    "water" (Pissarro's Avenue de l'Opera: 35% of the panorama, the whole square and
    avenue; the terrain plan then fitted a 17 m river, the height map pinned it 25 m
    below the camera, and the carriages and trees standing on it could not be placed).
    The model that read the photograph named the surface (wet paving) and said there is
    no body of water; nothing later in the pipeline sees more than it did.
    """
    water = int(RegionType.WATER)
    wet = type_idx_map == water
    if not wet.any():
        return type_idx_map, wet
    standable = [int(RegionType.GROUND), int(RegionType.TERRAIN), int(RegionType.SNOW)]
    fallback = np.where(np.isin(runnerup_type_idx_map, standable), runnerup_type_idx_map, int(RegionType.GROUND))
    corrected = type_idx_map.copy()
    corrected[wet] = fallback[wet].astype(corrected.dtype)
    return corrected, wet


def _reject_snow_water(
    type_idx_map: np.ndarray,
    runnerup_type_idx_map: np.ndarray,
    panorama_rgb: np.ndarray,
    value_threshold: float,
    saturation_threshold: float,
    min_snow_fraction: float,
    min_ground_runnerup_fraction: float,
    cone_mask: "np.ndarray | None" = None,
    colour_only_max_saturation: float = 0.23,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Reclassify WATER regions that are really SNOW, per connected component.
    Returns (corrected map, mask of corrected pixels).

    2026-10-14: the components are taken INSIDE the photographed cone when
    `cone_mask` is given, and VEGETATION counts as a ground-like runner-up. On the
    current segmentation the Rainier snowfield's raw component ran into the
    outpainted "water" under the camera and became one 2.1 M px blob with a
    snow-like fraction of 0.00, and its runner-up is now the meadow around it
    (VEGETATION 0.9), so the test never fired and the snowfield went through the
    whole pipeline as a lake 3.6 m from the viewer. Inside the cone the two snow
    bodies score 0.40/0.54 snow-like with 0.93/0.67 ground-or-vegetation
    runner-ups; the Seine 0.13/0.00, the Shark Fin ocean 0.16/0.13, and the other
    samples' in-cone water 0.24/0.28 at most. Corrected pixels become SNOW where
    they are snow-like and their runner-up elsewhere.

    ADE20K has a `snow` class and _LABEL_RULES already maps it to GROUND, so the
    taxonomy is not the problem -- SegFormer simply calls a sunlit snowfield
    "water"/"lake"/"sea". On the Rainier capture that is 8.9% of the raw panorama,
    concentrated at -6 to -28 degrees elevation, exactly where the mid-ground snow
    patches are. Nothing downstream questions it: WATER carries no ambiguity
    strategy (it is the type everything else is checked against), the regions'
    own margins are 0.59-0.81 so a confidence test would clear them comfortably,
    and _reject_unreferenced_water only guards the terrain pass against the
    original-photo pass -- here the original photo pass is the one that is wrong,
    so there is no reference that disagrees.

    Downstream it became a water chain 10 m from the viewer and, after
    RegionMapRefinementStage's elevation-based water growth, reached the viewer's
    own grid cell.

    TWO signals, both required, because each on its own is unsafe. Measured over
    the four captures in the sample set that have any WATER at all:

        capture                 snow-like %   runner-up=GROUND %
        Paris (real Seine)            11.0                  0.3
        Shark Fin (real ocean)         6.9                 30.1
        Irises                         0.9                  0.9
        Mount Rainier (snow)          46.6                 75.9

    Snow-like colour alone would put the real Seine at 11% -- bright sky glare on
    open water is genuinely snow-coloured, and that is uncomfortably close for a
    test that deletes water. Runner-up alone would put the real ocean at 30% --
    a coastline's second choice is legitimately the land beside it. Neither
    capture is close to Rainier on BOTH, and requiring both is what makes the
    test specific rather than merely sensitive.

    Per connected component, not globally: a capture can hold a real lake and a
    snowfield at once, and a whole-map average would either spare both or delete
    both. Corrected pixels take their own runner-up type (GROUND when the runner-up
    is itself WATER), matching _reject_unreferenced_water's convention.
    """
    water = int(RegionType.WATER)
    water_mask = type_idx_map == water
    if not water_mask.any():
        return type_idx_map, np.zeros_like(water_mask)

    rgb = panorama_rgb.astype(np.float32) / 255.0
    if rgb.shape[:2] != type_idx_map.shape:
        zoom_factors = (
            type_idx_map.shape[0] / rgb.shape[0],
            type_idx_map.shape[1] / rgb.shape[1],
            1.0,
        )
        rgb = ndimage_zoom(rgb, zoom_factors, order=1)

    # HSV value/saturation without a full colourspace conversion: snow is bright
    # and achromatic, and those are exactly max(RGB) and the normalised spread.
    mx = rgb.max(axis=2)
    mn = rgb.min(axis=2)
    value = mx
    saturation = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    snow_like = (value > value_threshold) & (saturation < saturation_threshold)

    scope = water_mask & cone_mask if cone_mask is not None and cone_mask.shape == water_mask.shape else water_mask
    labels, n_components = _connected_components(scope)
    corrected = type_idx_map.copy()
    rejected = np.zeros_like(water_mask)
    groundish = [int(RegionType.GROUND), int(RegionType.SNOW), int(RegionType.TERRAIN), int(RegionType.VEGETATION)]
    fallback = np.where(
        snow_like | np.isin(runnerup_type_idx_map, [int(RegionType.GROUND), int(RegionType.SNOW)])
        | (runnerup_type_idx_map == water),
        int(RegionType.SNOW), runnerup_type_idx_map,
    )

    for component in range(1, n_components + 1):
        comp_mask = labels == component
        snow_fraction = float(snow_like[comp_mask].mean())
        ground_fraction = float(np.isin(runnerup_type_idx_map[comp_mask], groundish).mean())
        # When the runner-up is itself water ("lake" behind "water"), it says
        # nothing, and colour has to carry the call alone -- so it must be
        # achromatic as a whole, not just in its brightest pixels. The full rerun
        # of Rainier (2026-10-18) put its snowfields at runner-up WATER 0.78/0.67,
        # median saturation 0.20/0.17; real water in the sample set sits at 0.27
        # (Shark Fin's sunset ocean), 0.32 (the Seine), 0.38.
        water_runnerup = float((runnerup_type_idx_map[comp_mask] == water).mean())
        achromatic = float(np.median(saturation[comp_mask])) < colour_only_max_saturation
        if snow_fraction >= min_snow_fraction and (
            ground_fraction >= min_ground_runnerup_fraction
            or (water_runnerup >= 0.5 and achromatic)
        ):
            corrected[comp_mask] = fallback[comp_mask].astype(corrected.dtype)
            rejected |= comp_mask

    return corrected, rejected


def _dominant_label_name(
    label_map: np.ndarray,
    type_mask: np.ndarray,
    class_ids: list[int],
    id2label: dict[int, str],
) -> str:
    """Return the ADE20K label name with the most pixels within type_mask."""
    best_id = class_ids[0]
    best_count = 0
    for cid in class_ids:
        count = int(((label_map == cid) & type_mask).sum())
        if count > best_count:
            best_count = count
            best_id = cid
    return id2label.get(best_id, "unknown")


def _graph_todo_surfaces(context, type_idx_map: np.ndarray, temp, log) -> tuple[np.ndarray, list[str]]:
    """
    Surfaces the scene graph's review saw in the photograph and the region map never
    typed (Iceland's dirt trail, read as ground; a meltwater channel read as a trail):
    each is cut out of the photograph inside the review's box (box-prompted SAM2), carried
    onto the panorama through the captured cone, and the pixels under it take its type.
    Only pixels of a surface change (never sky, a building or an object), and only inside
    the photograph: the review saw nothing outside it. Returns (map, notes).
    """
    from pathlib import Path
    run_dir = getattr(context, "loaded_from", None)
    if run_dir is None:
        return type_idx_map, []
    try:
        from pipeline.scene_graph.graph_build import surface_entries
        entries = surface_entries(Path(run_dir))
    except Exception as exc:  # noqa: BLE001
        return type_idx_map, [f"the scene graph's to-do was not read ({type(exc).__name__}: {exc})"]
    if not entries:
        return type_idx_map, []
    from pipeline.segmentation.image_segmentation import ImageSeg
    from pipeline.segmentation.photo_detection import detection_photo
    from util.captured_cone import captured_cone_from_context
    from util.device_utils import DeviceStrategy, preferred_device
    H, W = type_idx_map.shape[:2]
    cone = captured_cone_from_context(context, W, H)
    if cone is None:
        return type_idx_map, ["no captured cone: the to-do's surfaces stay a record"]
    device, _ = preferred_device(DeviceStrategy.MEMORY)
    photo_img, _factor = detection_photo(context, device, 1.0, temp, log)
    if photo_img is None:
        return type_idx_map, []
    pw, ph = photo_img.image.size
    boxes = []
    for e in entries:
        x0, y0, x1, y1 = (min(1.0, max(0.0, v)) for v in e["photo_box"])
        boxes.append([int(x0 * pw), int(y0 * ph), max(1, int((x1 - x0) * pw)), max(1, int((y1 - y0) * ph))])
    seg = ImageSeg(device)
    try:
        masks = seg.segment_boxes(photo_img, boxes, temp)
    finally:
        seg.close()
    surface = [int(RegionType.GROUND), int(RegionType.TERRAIN), int(RegionType.VEGETATION), int(RegionType.TRAIL),
               int(RegionType.ROAD), int(RegionType.WATER), int(RegionType.OTHER)]
    out = type_idx_map.copy()
    notes = []
    for e, bx, m in zip(entries, boxes, masks):
        m = np.asarray(m, dtype=bool)
        inside = m[bx[1]:bx[1] + bx[3], bx[0]:bx[0] + bx[2]]
        frac = float(inside.mean()) if inside.size else 0.0
        if not (0.05 <= frac <= 0.92):
            notes.append(f"{e['name']!r}: the cut-out fills {frac:.0%} of its box; not typed")
            continue
        only = np.zeros_like(m)
        only[bx[1]:bx[1] + bx[3], bx[0]:bx[0] + bx[2]] = inside
        # panorama pixels of the box, each looked up in the photograph's mask
        (u0, v0), (u1, v1) = cone.photo_to_pano(e["photo_box"][0] * cone.photo_w, e["photo_box"][1] * cone.photo_h), \
            cone.photo_to_pano(e["photo_box"][2] * cone.photo_w, e["photo_box"][3] * cone.photo_h)
        us = np.arange(int(np.floor(min(u0, u1))), int(np.ceil(max(u0, u1))) + 1)
        vs = np.arange(max(0, int(np.floor(min(v0, v1)))), min(H, int(np.ceil(max(v0, v1))) + 1))
        if us.size == 0 or vs.size == 0:
            continue
        uu, vv = np.meshgrid(us, vs)
        px, py = cone.pano_to_photo(uu.astype(np.float64), vv.astype(np.float64))
        ix = np.clip((px / cone.photo_w * pw).astype(int), 0, pw - 1)
        iy = np.clip((py / cone.photo_h * ph).astype(int), 0, ph - 1)
        ok = (px >= 0) & (px < cone.photo_w) & (py >= 0) & (py < cone.photo_h) & only[iy, ix]
        cols = np.mod(uu, W)
        ok &= np.isin(out[vv, cols], surface)
        t = int(getattr(RegionType, e["type"]))
        changed = ok & (out[vv, cols] != t)
        out[vv[changed], cols[changed]] = t
        notes.append(f"{e['name']!r}: {int(changed.sum())} px typed {e['type']} "
                     f"(the scene graph's review saw it in the photograph; cut-out fills {frac:.0%} of its box)")
    return out, notes


class PanoramaRegionConfiguration(PipelineStageConfiguration):
    def __init__(
        self,
        name: str,
        device,
        torch_dtype,
        log,
        keys=None,
        seed: int = 0,
        model: str = "mask2former",
        view_count: int = 8,
        view_fov_deg: float = 90.0,
        view_size_px: int = 768,
        view_pitches_deg: list[float] | None = None,
        use_photo: bool = True,
        photo_weight: float = 2.0,
        # Second model consulted on WATER pixels only (see the server's
        # _check_water): a pixel stays water only where it agrees. "" disables.
        water_check_model: str = "",
        nadir_cutoff_deg: float = -55.0,
        nadir_band_deg: float = 15.0,
        removed_area_ring_fraction: float = 0.7,
        confidence_margin_threshold: float = 0.2,
        water_reference_type_map: str | None = None,
        # Snow-mislabelled-as-water rejection -- see _reject_snow_water for the
        # cross-capture measurements behind every one of these four numbers.
        reject_snow_water: bool = True,
        # The Scene Plan saw the whole photograph and says there is no water in it
        # (water.kind "none", evidence "visible"): WATER calls are a misread -- see
        # _reject_planned_no_water.
        plan_no_water: bool = True,
        snow_water_value_threshold: float = 0.60,
        snow_water_saturation_threshold: float = 0.25,
        snow_water_min_snow_fraction: float = 0.30,
        snow_water_min_ground_runnerup_fraction: float = 0.50,
    ):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        # Which ADE20K model, and how the panorama is shown to it: rendered as
        # view_count pinhole views of view_fov_deg at each pitch (0 = the old
        # equirect tiling), with the hero photograph as one more view inside its
        # cone at photo_weight times a rendered view's weight (use_photo; off for the
        # pass over the object-removed terrain panorama, whose content differs from
        # the photograph where objects were removed).
        self.model = str(model)
        self.view_count = int(view_count)
        self.view_fov_deg = float(view_fov_deg)
        self.view_size_px = int(view_size_px)
        self.view_pitches_deg = [float(p) for p in (view_pitches_deg or [50.0, 0.0, -50.0])]
        self.use_photo = bool(use_photo)
        self.photo_weight = float(photo_weight)
        self.water_check_model = str(water_check_model or "")
        self.nadir_cutoff_deg = nadir_cutoff_deg
        self.nadir_band_deg = nadir_band_deg
        # Object-removed areas take their surroundings' type when one type holds
        # this share of the ring around them (terrain panorama only; 0 disables).
        self.removed_area_ring_fraction = float(removed_area_ring_fraction)
        # Context key of another already-computed region type map to sanity-check
        # this one's WATER calls against -- see _reject_unreferenced_water. Only
        # meaningful for a pass over a DERIVED panorama (the terrain-scoped run over
        # the object-removed + LoRA-corrected image), pointed at the pass over the
        # original photograph. None disables the check entirely.
        self.water_reference_type_map = water_reference_type_map
        # AMBIGUITY_CONFIDENCE threshold (see panorama_region_result.py):
        # below this top1-vs-runner-up softmax margin, a region using that
        # strategy (currently VEGETATION) is considered a genuinely close
        # call rather than a comfortable one. Untuned against real model
        # output as of introduction -- couldn't run the model locally to
        # calibrate (broken scipy in the local dev env); revisit once this
        # has run against real captures.
        self.confidence_margin_threshold = confidence_margin_threshold
        # Unlike water_reference_type_map above, this one is meaningful on EVERY pass,
        # including the original-photo one -- a snowfield is mislabelled in the real
        # photograph, so no cross-check against that photograph can catch it.
        self.reject_snow_water = reject_snow_water
        self.plan_no_water = bool(plan_no_water)
        self.snow_water_value_threshold = snow_water_value_threshold
        self.snow_water_saturation_threshold = snow_water_saturation_threshold
        self.snow_water_min_snow_fraction = snow_water_min_snow_fraction
        self.snow_water_min_ground_runnerup_fraction = snow_water_min_ground_runnerup_fraction


class PanoramaRegionStage(PipelineStage):
    """
    Identifies coarse semantic regions in the equirectangular panorama.

    Runs SegFormer-B5 (ADE20K, 150 classes) on the panorama, maps the 150 class
    labels to six coarse types — sky, water, terrain, ground, vegetation, built —
    and finds connected components within each type.  Each component above a
    minimum area threshold is recorded as a PanoramaRegion with its type, bounding
    box, centroid, and area fraction.

    Rows at/below nadir_cutoff_deg elevation (the tripod/rig, heavily warped by
    the equirectangular projection) are excluded from SegFormer's raw output and
    replaced via _clean_nadir_band — see that function's docstring.

    Per-pixel top-1/top-2 confidence and the model's runner-up class are also
    kept (see panorama_segmentation_imp.py's _segment). A region whose
    dominant label matches a rule with an ambiguity strategy in
    panorama_region_result.py's _LABEL_RULES (a keyword group routinely
    confused with a different plausible coarse type in natural scenes -- e.g.
    ADE20K's "wall" class firing on a sunlit cliff face, or "tree" firing on
    dark, mottled rock texture) is only trusted if that strategy's own check
    passes: AMBIGUITY_CORROBORATION requires a *different*, unambiguous
    region of the same coarse type elsewhere in the panorama (safe for BUILT,
    which is rare in nature photography, so total absence elsewhere is
    itself strong evidence); AMBIGUITY_CONFIDENCE requires either a
    comfortable top1-vs-runner-up margin or a runner-up that isn't
    ground-valid either (used for VEGETATION instead, since real vegetation
    is common and unremarkable outdoors -- absence elsewhere proves nothing,
    but a genuinely close call against a plausible ground-valid alternative
    still does). See both strategies' docstrings for the full reasoning.
    Regions that fail their check have every pixel resolved to their own
    runner-up coarse type instead (see _build_result, PanoramaRegion.
    well_supported). This corrected map -- not the raw argmax output -- is
    what's written to the type-map output key, so every existing consumer of
    that key (HeightMapGenerator, RegionMapGenerator, skybox inpainting,
    terrain texture generation) benefits automatically without any change on
    their end.

    Input and all five output keys are overridable via config (keys: input,
    regions, type_map, type_map_raw, confidence_map, runnerup_type_map,
    ambiguous_mask), the same pattern PanoramaDepthStage uses for
    PANORAMA_DEPTH vs PANORAMA_OBJECT_DEPTH -- this stage is run twice in
    config.yaml, once (default keys) on ContextKey.PANORAMA for anything that
    needs to know what was really photographed (object detection/
    distribution, skybox inpainting), and once more (keys: input:
    panorama_terrain, ... _terrain output keys) on the object-removed +
    LoRA-corrected panorama for anything that shapes or textures the terrain
    itself, which should never see objects that were deliberately removed.

    Reads:  ContextKey.PANORAMA                       (default; overridable via keys.input)
    Writes: ContextKey.PANORAMA_REGIONS               (PanoramaRegionResult; keys.regions)
            ContextKey.PANORAMA_REGION_TYPE_MAP        (resolved, nadir-cleaned; keys.type_map)
            ContextKey.PANORAMA_REGION_TYPE_MAP_RAW    (raw argmax output, not nadir-cleaned; keys.type_map_raw)
            ContextKey.PANORAMA_REGION_CONFIDENCE_MAP  (per-pixel top-1 softmax confidence; keys.confidence_map)
            ContextKey.PANORAMA_REGION_RUNNERUP_TYPE_MAP (per-pixel coarse type of the 2nd-best class; keys.runnerup_type_map)
            ContextKey.PANORAMA_REGION_AMBIGUOUS_MASK  (bool; True where the raw and resolved maps differ; keys.ambiguous_mask)
    Debug:  self.output/regions.json               (reflects SegFormer's raw output —
                                                     not nadir-cleaned)
            self.output/label_overlay.png           (raw, not nadir-cleaned or resolved)
            self.output/label_overlay_resolved.png  (nadir-cleaned + ambiguity-resolved -- matches the type-map output)
            self.output/ambiguous_mask.png          (pixels resolved from a failed ambiguity check)
    """

    @classmethod
    def config_class(cls) -> type[PanoramaRegionConfiguration]:
        return PanoramaRegionConfiguration

    def __init__(self, config: PanoramaRegionConfiguration) -> None:
        super().__init__(config)
        self._client: PanoramaSegmentationClient | None = None

    def _resolved_keys(self):
        return self.keys({
            SemanticKey.INPUT: ContextKey.PANORAMA,
            SemanticKey.REGIONS: ContextKey.PANORAMA_REGIONS,
            SemanticKey.TYPE_MAP: ContextKey.PANORAMA_REGION_TYPE_MAP,
            SemanticKey.TYPE_MAP_RAW: ContextKey.PANORAMA_REGION_TYPE_MAP_RAW,
            SemanticKey.CONFIDENCE_MAP: ContextKey.PANORAMA_REGION_CONFIDENCE_MAP,
            SemanticKey.RUNNERUP_TYPE_MAP: ContextKey.PANORAMA_REGION_RUNNERUP_TYPE_MAP,
            SemanticKey.AMBIGUOUS_MASK: ContextKey.PANORAMA_REGION_AMBIGUOUS_MASK,
        })

    def run(self, context: PipelineContext) -> PipelineContext:
        (
            input_key, regions_key, type_map_key, type_map_raw_key,
            confidence_key, runnerup_key, ambiguous_key,
        ) = self._resolved_keys()

        panorama = context.input_panorama(input_key)
        if panorama is None:
            self.log_info("No panorama in context, skipping")
            return context

        cfg: PanoramaRegionConfiguration = self.config
        task = self.create_progress(3, "Segmenting panorama regions…")

        if self._client is None:
            self._client = PanoramaSegmentationClient(self.device)
        self.advance_progress(task)

        photo, photo_hfov = None, None
        if cfg.use_photo:
            photo_image = context.input_image(ContextKey.INPUT)
            intrinsics = context.input_intrinsics(ContextKey.INTRINSICS)
            if photo_image is not None and intrinsics is not None:
                photo, photo_hfov = photo_image.rgb(), placement_fov_deg(intrinsics.fov)
                self.log_info(f"Hero photograph segmented as a view inside its {photo_hfov:.1f}° cone")
        if cfg.view_count > 0:
            self.log_info(
                f"Segmenting with {cfg.model}: {cfg.view_count} x {len(cfg.view_pitches_deg)} perspective "
                f"view(s) of {cfg.view_fov_deg:.0f}° at {cfg.view_size_px} px"
            )
        raw = self._client.segment(
            panorama.rgb(), self.temp, photo=photo, photo_hfov_deg=photo_hfov, model=cfg.model,
            views={
                "count": cfg.view_count, "fov_deg": cfg.view_fov_deg, "size_px": cfg.view_size_px,
                "pitches_deg": cfg.view_pitches_deg, "photo_weight": cfg.photo_weight,
                "water_check_model": cfg.water_check_model,
            },
        )
        self.advance_progress(task)

        seg = _build_result(raw, confidence_margin_threshold=cfg.confidence_margin_threshold)
        result = seg.result

        resolved_type_idx_map = seg.resolved_type_idx_map
        # Before the nadir band is filled in, not after: _clean_nadir_band extends
        # the ring just above the cutoff straight down every column, so a phantom
        # water call anywhere in that ring gets smeared across the ground directly
        # under the viewer. Correcting the ring first stops it at the source.
        water_reference = (
            context.input_depth(cfg.water_reference_type_map)
            if cfg.water_reference_type_map else None
        )
        if water_reference is not None:
            before_check = resolved_type_idx_map
            resolved_type_idx_map, rejected = _reject_unreferenced_water(
                resolved_type_idx_map,
                seg.runnerup_type_idx_map,
                water_reference.depth.astype(resolved_type_idx_map.dtype),
            )
            # The check is against phantom water in the generated surround. Water inside the
            # photographed frame, in a scene whose plan reads water there, is the photograph's
            # own: a lagoon carrying a building's reflection was missed by the first pass and
            # then struck out of this one, and the pond was built as a dirt path.
            try:
                plan = context.input_object(ContextKey.SCENE_PLAN)
                body = (plan.get("plan") if isinstance(plan.get("plan"), dict) else plan) if isinstance(plan, dict) else {}
                water_kind = str((body.get("water") or {}).get("kind") or "none").lower()
                photo_in = context.input_image(ContextKey.INPUT)
                intr_in = context.input_intrinsics(ContextKey.INTRINSICS)
                if water_kind not in ("none", "") and rejected.any() and photo_in is not None and intr_in is not None:
                    from util.captured_cone import CapturedCone, PANORAMA_PITCH_KEY
                    H_c, W_c = rejected.shape
                    cone_c = CapturedCone.from_fov(placement_fov_deg(intr_in.fov), W_c, H_c, photo_in.rgb().width, photo_in.rgb().height,
                                                   pitch_deg=float(context.input_object(PANORAMA_PITCH_KEY) or 0.0))
                    (u0, u1), (v0, v1) = cone_c.u_range, cone_c.v_range
                    inside = np.zeros((H_c, W_c), dtype=bool)
                    inside[int(max(0, v0)):int(min(H_c, v1)), int(max(0, u0)):int(min(W_c, u1))] = True
                    back = rejected & inside
                    if back.any():
                        resolved_type_idx_map = np.where(back, before_check, resolved_type_idx_map)
                        rejected = rejected & ~back
                        self.log_info(f"  Kept {back.sum() / back.size * 100:.2f}% of panorama as water inside the photographed "
                                      f"frame (the scene plan reads {water_kind} there) though the first pass did not")
            except Exception as exc:  # noqa: BLE001
                self.log_warning(f"  water kept-in-frame check skipped ({type(exc).__name__}: {exc})")
            n_rejected = int(rejected.sum())
            if n_rejected > 0:
                self.log_info(
                    f"  Rejected {n_rejected / rejected.size * 100:.2f}% of panorama "
                    f"labelled water with no support in '{cfg.water_reference_type_map}'"
                )
        elif cfg.water_reference_type_map:
            self.log_warning(
                f"water_reference_type_map '{cfg.water_reference_type_map}' not in "
                f"context — skipping the water cross-check"
            )

        # Also before the nadir fill, and for the same reason as the cross-check
        # above. Unlike that check this one runs on every pass: it needs no
        # reference map, because a snowfield is mislabelled in the original
        # photograph itself and there is no second opinion to appeal to.
        if cfg.reject_snow_water:
            cone_mask = None
            if photo is not None and photo_hfov:
                from util.captured_cone import CapturedCone, PANORAMA_PITCH_KEY
                H_t, W_t = resolved_type_idx_map.shape
                cone = CapturedCone.from_fov(photo_hfov, W_t, H_t, photo.width, photo.height,
                                             pitch_deg=float(context.input_object(PANORAMA_PITCH_KEY) or 0.0))
                u0, u1 = cone.u_range
                v0, v1 = cone.v_range
                cone_mask = np.zeros((H_t, W_t), dtype=bool)
                cone_mask[int(max(0, v0)):int(min(H_t, v1)), int(max(0, u0)):int(min(W_t, u1))] = True
            resolved_type_idx_map, snow_rejected = _reject_snow_water(
                resolved_type_idx_map,
                seg.runnerup_type_idx_map,
                np.asarray(panorama.rgb()),
                value_threshold=cfg.snow_water_value_threshold,
                saturation_threshold=cfg.snow_water_saturation_threshold,
                min_snow_fraction=cfg.snow_water_min_snow_fraction,
                min_ground_runnerup_fraction=cfg.snow_water_min_ground_runnerup_fraction,
                cone_mask=cone_mask,
            )
            n_snow = int(snow_rejected.sum())
            if n_snow > 0:
                self.log_info(
                    f"  Reclassified {n_snow / snow_rejected.size * 100:.2f}% of panorama "
                    f"from water to its runner-up type: bright, desaturated, and "
                    f"second-guessed as ground — snow, not water"
                )

        if cfg.plan_no_water:
            from pipeline.scene_plan import ScenePlan
            scene_plan = ScenePlan.from_context(context)
            if (scene_plan is not None and str(scene_plan.get("water.kind") or "").lower() == "none"
                    and scene_plan.evidence("water") == "visible"):
                resolved_type_idx_map, dried = _reject_planned_no_water(
                    resolved_type_idx_map, seg.runnerup_type_idx_map)
                if dried.any():
                    self.log_info(
                        f"  Reclassified {dried.mean() * 100:.2f}% of panorama from water to ground: "
                        f"the Scene Plan saw no water in the photograph ({scene_plan.get('water.because') or 'no reason given'})")

        if getattr(cfg, "graph_todo_surfaces", True):
            try:
                resolved_type_idx_map, todo_notes = _graph_todo_surfaces(context, resolved_type_idx_map, self.temp, self.log_info)
            except Exception as exc:  # noqa: BLE001
                todo_notes = [f"not applied ({type(exc).__name__}: {exc})"]
            for note in todo_notes:
                self.log_info(f"  Scene graph to-do surface {note}")

        # Nadir cleanup only needs to run on the map that actually becomes the
        # canonical output; the raw map is kept purely for debugging (see
        # the type_map_raw output / regions.json, both intentionally left
        # un-nadir-cleaned, matching this stage's existing convention).
        resolved_type_idx_map = _clean_nadir_band(
            resolved_type_idx_map, cfg.nadir_cutoff_deg, cfg.nadir_band_deg
        )
        context.add_panorama_regions(regions_key, result)
        # Only for the object-removed panorama: an area ObjectClear repainted is
        # typed from whatever it painted, and a poor repaint leaves a ghost of the
        # object (Paris: the tour boat's outline typed GROUND/OTHER/SKY in the
        # middle of the river, which stood up as a strip of land in the water).
        # Each removed area takes the type of its surroundings when one type
        # clearly dominates the ring around it.
        if input_key == ContextKey.PANORAMA_TERRAIN and cfg.removed_area_ring_fraction > 0:
            occluder = context.input_image(ContextKey.PANORAMA_FOREGROUND_OCCLUDER_MASK)
            if occluder is not None:
                resolved_type_idx_map, retyped = _retype_removed_areas(
                    resolved_type_idx_map, occluder, cfg.removed_area_ring_fraction,
                    _removed_object_masks(context),
                )
                if retyped:
                    self.log_info(f"Removed-object areas: {retyped} px retyped to their surroundings' type")
        context.add_depth(type_map_key, resolved_type_idx_map.astype(np.float32))
        context.add_depth(type_map_raw_key, seg.type_idx_map.astype(np.float32))
        context.add_depth(confidence_key, seg.confidence_map)
        context.add_depth(runnerup_key, seg.runnerup_type_idx_map.astype(np.float32))
        context.add_depth(ambiguous_key, seg.ambiguous_mask.astype(np.float32))

        n_ambiguous = int(seg.ambiguous_mask.sum())
        if n_ambiguous > 0:
            frac = n_ambiguous / seg.ambiguous_mask.size
            self.log_info(
                f"  Resolved {frac * 100:.2f}% of panorama from a failed ambiguity "
                f"check (corroboration or confidence) to its runner-up type"
            )

        for region_type in result.present_types:
            frac = result.type_fractions.get(region_type, 0.0)
            self.log_info(f"  {region_type}: {frac * 100:.1f}% of panorama")

        self.advance_progress(task)
        self.finish_progress(task)
        self._write_debug(result, seg.type_idx_map, resolved_type_idx_map, seg.ambiguous_mask, panorama.rgb())
        return context

    def _write_debug(
        self,
        result: PanoramaRegionResult,
        type_idx_map: np.ndarray,
        resolved_type_idx_map: np.ndarray,
        ambiguous_mask: np.ndarray,
        panorama_rgb: PILImage.Image,
        overlay_alpha: float = 0.5,
    ):
        if self.output is None:
            return

        with open(self.output / "regions.json", "w") as f:
            json.dump(result.encode(), f, indent=2)

        def save_overlay(type_map: np.ndarray, name: str) -> None:
            region_rgb = colorize_region_type_map(type_map)
            PILImage.fromarray(region_rgb).save(self.output / f"{name}.png")

            # Blend the colorized region map over the source panorama so regions
            # can be checked against the actual photo content, not just the flat map.
            pano_arr = np.array(panorama_rgb.convert("RGB").resize(
                (type_map.shape[1], type_map.shape[0]), PILImage.LANCZOS
            )).astype(np.float32)
            blended = (pano_arr * (1.0 - overlay_alpha) + region_rgb.astype(np.float32) * overlay_alpha).clip(0, 255)
            PILImage.fromarray(blended.astype(np.uint8)).save(self.output / f"{name}_on_panorama.png")

        save_overlay(type_idx_map, "label_overlay")
        save_overlay(resolved_type_idx_map, "label_overlay_resolved")

        if ambiguous_mask.any():
            PILImage.fromarray((ambiguous_mask * 255).astype(np.uint8), "L").save(
                self.output / "ambiguous_mask.png"
            )

    def has_expected_output(self, context: PipelineContext) -> bool:
        # Resolved, not the hardcoded default -- this stage runs twice (see
        # class docstring), and checking the literal default key here would
        # make the terrain-scoped instance falsely report cached output
        # already present as soon as the first (original-panorama) instance
        # has run, skipping it entirely.
        _, regions_key, *_ = self._resolved_keys()
        return context.panorama_regions(regions_key) is not None

    def model_names(self) -> list[str]:
        return [_MODEL_IDS.get(self.config.model, self.config.model)]

    def clean_up(self):
        if self._client is not None:
            self._client.close()
            self._client = None
        super().clean_up()


def _removed_object_masks(context) -> list:
    """(x0, y0, mask) per rigid or built object Panorama Foreground Inpainting
    removed, in panorama pixels (its own class lists and box/crop convention)."""
    # Not vegetation: ObjectClear repaints the ground or canopy behind a tree
    # well, and a skyline tree's ring is mostly sky, so retyping it from the ring
    # cut the Rainier treeline (FOREST -> SKY 21k px). Boats, vehicles and
    # buildings are what it leaves ghosts of.
    from pipeline.panorama_foreground_inpainting.generation import (
        _FOREGROUND_STRUCTURE_CATEGORIES, _FOREGROUND_RIGID_CATEGORIES,
    )
    removed = _FOREGROUND_STRUCTURE_CATEGORIES | _FOREGROUND_RIGID_CATEGORIES
    out = []
    for idx in range(int(context.input_object(ContextKey.OBJECT_COUNT) or 0)):
        meta = context.input_object(f"metadata_{idx}") or {}
        if meta.get("class") not in removed and not meta.get("part_of"):
            continue
        box = meta.get("box")
        crop = context.input_image(f"crop_{idx}")
        if not box or crop is None or crop.image.mode != "RGBA":
            continue
        alpha = np.asarray(crop.image.getchannel("A")) > 127
        if alpha.any():
            out.append((int(round(box[0])), int(round(box[1])), alpha))
    return out


def _retype_removed_areas(
    type_map: np.ndarray, occluder_image, min_fraction: float, objects: "list | None" = None,
) -> "tuple[np.ndarray, int]":
    """Give each removed object's area the type of the ring around it when one
    type holds at least min_fraction of that ring. Judged per object (the union
    mask joins the Seine's tour boat to the whole far bank), and only where the
    occluder mask says the pixels were repainted. Objects against mixed
    surroundings (a tower half sky, half trees) keep their own typing."""
    from PIL import Image as PILImage
    from scipy.ndimage import binary_dilation
    H, W = type_map.shape
    mask = np.asarray(occluder_image.image.convert("L").resize((W, H), PILImage.NEAREST)) > 127
    if not mask.any() or not objects:
        return type_map, 0
    out = type_map.copy()
    retyped = 0
    # The removal mask is the crops closed and dilated (Panorama Foreground
    # Inpainting's closing + mask_dilation_px), so an object's repainted area
    # reaches well past its crop: grow into the mask within `grow` px of it.
    grow = 40
    pad = grow + 12
    for x0, y0, alpha in objects:
        h, w = alpha.shape
        ya, yb = max(0, y0 - pad), min(H, y0 + h + pad)
        if yb <= ya:
            continue
        cols = (np.arange(x0 - pad, x0 + w + pad)) % W
        rows = np.arange(ya, yb)
        local = np.zeros((len(rows), len(cols)), dtype=bool)
        # Paste the crop's alpha into the padded window.
        ys = np.arange(h) + y0
        keep = (ys >= ya) & (ys < yb)
        local[(ys[keep] - ya)[:, None], (np.arange(w) + pad)[None, :]] = alpha[keep]
        mwin = mask[np.ix_(rows, cols)]
        area = binary_dilation(local, iterations=grow) & mwin
        ring = binary_dilation(area, iterations=6) & ~mwin
        if ring.sum() < 20 or not area.any():
            continue
        twin = out[np.ix_(rows, cols)]
        orig = type_map[np.ix_(rows, cols)]
        values, counts = np.unique(orig[ring], return_counts=True)
        top = int(np.argmax(counts))
        # The ring above the object and the ring below it must agree: a boat in
        # the river has water on all sides, while a strip along a bank (Paris's
        # far quay, boxed 787 px wide as "bridge"/"dock"/"boat") has trees above
        # and water below, and retyping it drowned the far bank's treeline.
        ys = np.nonzero(area)[0]
        mid = 0.5 * (ys.min() + ys.max())
        rr = np.arange(len(rows))[:, None]
        halves_agree = True
        for half in (ring & (rr < mid), ring & (rr >= mid)):
            if half.sum() >= 10:
                hv, hc = np.unique(orig[half], return_counts=True)
                share = hc[hv == values[top]].sum() / hc.sum() if (hv == values[top]).any() else 0.0
                halves_agree &= share >= min_fraction
        if halves_agree and counts[top] / counts.sum() >= min_fraction:
            change = area & (twin != values[top])
            twin[change] = values[top]
            out[np.ix_(rows, cols)] = twin
            retyped += int(change.sum())

    # Islands of ghost: whatever is left non-water inside the repainted area and
    # walled in by water is water. Per object, a boat detected in pieces fails the
    # halves test on the piece reaching the far bank (Paris's full rerun: 3.8k px
    # of the tour boat's ghost typed GROUND, a hole in the water sheet showing the
    # ghost on the backdrop through it).
    from scipy.ndimage import label as _label
    water = int(RegionType.WATER)
    # Whole non-water components (a ghost spills past the mask's edge), mostly
    # inside the repainted area; small ones only -- the land itself is one too.
    ghost_labels, n_ghost = _label(out != water)
    sizes = np.bincount(ghost_labels.ravel(), minlength=n_ghost + 1)
    in_mask = np.bincount(ghost_labels[mask].ravel(), minlength=n_ghost + 1)
    for k in range(1, n_ghost + 1):
        if sizes[k] > 0.01 * H * W or in_mask[k] < 0.5 * sizes[k]:
            continue
        comp = ghost_labels == k
        ys, xs = np.nonzero(comp)
        y0, y1 = max(ys.min() - 3, 0), min(ys.max() + 4, H)
        x0, x1 = max(xs.min() - 3, 0), min(xs.max() + 4, W)
        local = comp[y0:y1, x0:x1]
        ring = binary_dilation(local, iterations=3) & ~local
        if ring.sum() < 20:
            continue
        if float((out[y0:y1, x0:x1][ring] == water).mean()) >= 0.9:
            out[y0:y1, x0:x1][local] = water
            retyped += int(local.sum())
    return out, retyped
