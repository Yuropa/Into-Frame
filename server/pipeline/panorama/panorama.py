from typing import Any
from logging import Logger
import torch

from pipeline.pipeline_stage import PipelineStageConfiguration, PipelineStage, SemanticKey
from pipeline.panorama.image_panorama import ImagePanorama, PanoramaGeneratorType
from pipeline.pipeline_context import PipelineContext, ContextKey
from util.depth_utils import Depth
from util.device_utils import DeviceStrategy, preferred_device
from scene.camera import CameraIntrinsics, CameraExtrinsics
from util.captured_cone import PANORAMA_PITCH_KEY

_MEMORY_STRATEGY_TYPES = {
    PanoramaGeneratorType.DREAMCUBE,
    PanoramaGeneratorType.FLUX,
    PanoramaGeneratorType.WORLDGEN,
}


class PanoramaConfiguration(PipelineStageConfiguration):
    """
    Configuration for PanoramaStage.

    generator_type: one of CUBEDIFF, DREAMCUBE, FLUX (default), WORLDGEN.
    WORLDGEN extends the input image into a full panorama using WorldGen's depth model and
    FLUX.1-Fill LoRA. Its prompt is written from the Scene Plan (place, vantage, what lies
    behind the viewer; pipeline/panorama/plan_prompt.py) when prompt_from_plan is on, else empty.
    """

    def __init__(
        self,
        name: str,
        device: torch.device,
        torch_dtype: Any,
        log: Logger,
        keys=None,
        seed: int = 0,
        generator_type: str = "FLUX",
        level_horizon: bool = True,
        level_horizon_min_deg: float = 1.0,
        level_horizon_min_columns: float = 0.3,
        prompt_from_plan: bool = False,
        prompt_candidates: int = 3,
        prompt_max_sky_score: float = 1.6,
        surround_min_coherence: float = 0.35,
        surround_candidates: int = 3,
        pitch_from_plan: bool = False,
        surround_review: bool = True,
        surround_review_model: str = "anthropic:claude-sonnet-5-5",
        surround_review_rounds: int = 2,
        surround_review_max_usd: float = 0.5,
        edge_colour: bool = True,
    ):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        # With an empty prompt WorldGen fills the unseen sphere with more of what the
        # photograph shows (Shark Fin: a clifftop view of a cove became a cove all the way
        # round, the viewer on a knoll in a walled sand pit). The plan says where the camera
        # stands and what lies behind it.
        self.prompt_from_plan = bool(prompt_from_plan)
        # The outpainting's colour brought to the photograph's at the photographed cone's edge
        # (util.captured_cone.harmonise_to_photo): the photograph showed as a rectangle of deeper
        # sky and greener water in every sky, water and backdrop made from the panorama.
        self.edge_colour = bool(edge_colour)
        self.prompt_candidates = int(prompt_candidates)
        self.prompt_max_sky_score = float(prompt_max_sky_score)
        # The sphere must continue the picture (pipeline.panorama.surround): under
        # surround_min_coherence, or when the Scene Plan's camera pitch puts the horizon
        # outside the frame (pitch_from_plan), the picture is set where it belongs and the
        # rest is repainted by the fill model, the best of surround_candidates seeds.
        self.surround_min_coherence = float(surround_min_coherence)
        self.surround_candidates = int(surround_candidates)
        # pitch_from_plan is off: util.captured_cone maps picture to panorama linearly in
        # longitude and latitude, which holds near the horizon (Shark Fin, 3.8 deg) and is a
        # keystone's width out at 35 deg down (Irises). Until that mapping is a true
        # perspective one, a steep picture stays centred on the horizon.
        self.pitch_from_plan = bool(pitch_from_plan)
        # An agent looks at the sphere for what cannot be there (a second copy of the
        # photograph's landmark behind the viewer) and those boxes are repainted
        # (pipeline.panorama.surround_review), up to surround_review_rounds times.
        self.surround_review = bool(surround_review)
        self.surround_review_model = str(surround_review_model)
        self.surround_review_rounds = int(surround_review_rounds)
        self.surround_review_max_usd = float(surround_review_max_usd)
        self.generator_type = PanoramaGeneratorType[generator_type]
        # Level the panorama to the photographed sea horizon (util.equirect_rotate):
        # the generator embeds the photo with its centre on the horizon row whatever
        # the camera's pitch, so a cliff-top shot looking down 5 deg puts the real
        # horizon 5 deg up the sky and the far sea above eye level. Only a water/sky
        # boundary is level by definition, so this needs one across at least
        # level_horizon_min_columns of the frame's width, and ignores pitches under
        # level_horizon_min_deg.
        self.level_horizon = bool(level_horizon)
        self.level_horizon_min_deg = float(level_horizon_min_deg)
        self.level_horizon_min_columns = float(level_horizon_min_columns)


class PanoramaStage(PipelineStage):
    """
    Generates a 360° equirectangular panorama and cubemap from the input image,
    guided by the caption and depth map.

    Input key      (SemanticKey.INPUT)      → ContextKey.INPUT             (Image)
    Depth key      (SemanticKey.DEPTH)      → ContextKey.DEPTH             (Depth)
    Caption key    (SemanticKey.CAPTION)    → ContextKey.INPUT_CAPTION     (str)
    Intrinsics key (SemanticKey.INTRINSICS) → ContextKey.INTRINSICS        (CameraIntrinsics)
    Output key     (SemanticKey.OUTPUT)     → ContextKey.PANORAMA          (Image, equirectangular)
    Cubemap key    (SemanticKey.CUBEMAP)    → ContextKey.PANAORAMA_CUBENAME (CubeMap)

    Set generator_type in config.yaml to select the backend:
      FLUX (default), CUBEDIFF, DREAMCUBE, WORLDGEN
    """

    @classmethod
    def config_class(cls) -> type[PanoramaConfiguration]:
        return PanoramaConfiguration

    def __init__(self, config: PanoramaConfiguration) -> None:
        super().__init__(config)
        self._pano = None

        strategy = DeviceStrategy.MEMORY if config.generator_type in _MEMORY_STRATEGY_TYPES else DeviceStrategy.AUTO
        self.preferred_device, _ = preferred_device(strategy)

    def _resolved_keys(self):
        return self.keys({
            SemanticKey.INPUT: ContextKey.INPUT, 
            SemanticKey.DEPTH: ContextKey.DEPTH,
            SemanticKey.OUTPUT: ContextKey.PANORAMA,
            SemanticKey.CUBEMAP: ContextKey.PANAORAMA_CUBENAME,
            SemanticKey.CAPTION: ContextKey.INPUT_CAPTION,
            SemanticKey.INTRINSICS: ContextKey.INTRINSICS
        })

    def _prompted_worldgen(self, input_image, depth_gray, fov, caption, pano_task):
        """WorldGen with the plan's prompt, checked: up to prompt_candidates seeds, the first
        whose band above the horizon (outside the photo) reads as sky (plan_prompt.
        sky_band_score <= prompt_max_sky_score) is kept; if none does, the empty prompt's
        panorama is (a prompt naming wide inland fields can paint them upside down over the
        upper sphere)."""
        import math
        import numpy as np
        from pipeline.panorama.plan_prompt import sky_band_score
        from pipeline.panorama.placement import placement_fov_deg
        rgb = input_image.rgb()
        h_fov = placement_fov_deg(float(fov)) if fov else 60.0
        w, h = rgb.size if hasattr(rgb, "size") and not isinstance(rgb, np.ndarray) else (rgb.shape[1], rgb.shape[0])
        v_fov = math.degrees(2.0 * math.atan(math.tan(math.radians(h_fov) / 2.0) * h / max(w, 1)))
        for i in range(max(1, int(self.config.prompt_candidates))):
            seed = int(self.seed) + i
            pano = self._pano.pano(rgb, depth_gray, self.temp, fov, caption, seed=seed,
                                   on_progress=self.make_progress_callback(pano_task))
            score = sky_band_score(np.asarray(pano.panorama.rgb()), h_fov, v_fov, 0.0)
            self.log_info(f"WorldGen candidate {i} (seed {seed}): sky band score {score:.2f} "
                          f"(keep at <= {self.config.prompt_max_sky_score:.2f})")
            if self.temp is not None:
                pano.panorama.rgb().save(self.temp / f"worldgen_candidate_{i}.jpg") if hasattr(pano.panorama.rgb(), "save") else None
            if score <= self.config.prompt_max_sky_score:
                return pano
        self.log_warning("No prompted WorldGen candidate kept a clean sky; falling back to the empty prompt")
        return self._pano.pano(rgb, depth_gray, self.temp, fov, "", seed=self.seed,
                               on_progress=self.make_progress_callback(pano_task))

    def _edge_colour(self, context, panorama, cubemap):
        """The panorama with the outpainting's colour held to the photograph's at the cone's edge."""
        try:
            from util.captured_cone import captured_cone_from_context, harmonise_to_photo
            from util.panorama_utils import Panorama
            rgb = panorama.rgb()
            cone = captured_cone_from_context(context, *rgb.size)
            if cone is None:
                return panorama, cubemap
            out, info = harmonise_to_photo(rgb, cone)
            self.log_info(f"Panorama: outpainting's colour at the photograph's edge carried outward (edge gain {[l['edge_gain'] for l in info['layers'] if l]})")
            new = Panorama(out)
            face_w = 512
            try:
                face_w = int(next(iter(cubemap.images.values())).width)
            except Exception:  # noqa: BLE001
                pass
            return new, new.to_cubemap(face_w)
        except Exception as e:  # noqa: BLE001
            self.log_warning(f"Panorama: edge colour kept ({type(e).__name__}: {e})")
            return panorama, cubemap

    def run(self, context: PipelineContext) -> PipelineContext:
        pano_task = self.create_progress(2, "Panorama…")

        input_key, depth_key, output_key, cubemap_key, caption_key, intrinsics_key = self._resolved_keys()

        generator_type = self.config.generator_type
        if self._pano is None:
            self._pano = ImagePanorama(self.preferred_device, type=generator_type)
        self.advance_progress(pano_task)

        intrinsics = context.intrinsics(intrinsics_key)
        caption = context.object(caption_key) or ""
        input_image = context.input_image(input_key)
        depth_image = context.input_depth(depth_key)

        if input_image is not None:
            if generator_type == PanoramaGeneratorType.WORLDGEN:
                full_caption = ""
                if self.config.prompt_from_plan:
                    from pipeline.panorama.plan_prompt import panorama_prompt
                    full_caption = panorama_prompt(context.input_object(ContextKey.SCENE_PLAN))
                    self.log_info(f"WorldGen prompt from the Scene Plan: {full_caption or '(no plan: empty)'}")
            else:
                full_caption = "360 view. seamless. outdoor scene. clear in-focus. smooth background. open air. 360 degree panorama. no people." + caption

            fov = intrinsics.fov if intrinsics is not None else 0.0
            depth_gray = depth_image.gray() if depth_image is not None else None

            if generator_type == PanoramaGeneratorType.WORLDGEN and full_caption:
                pano = self._prompted_worldgen(input_image, depth_gray, fov, full_caption, pano_task)
            else:
                pano = self._pano.pano(input_image.rgb(), depth_gray, self.temp, fov, full_caption, seed=self.seed, on_progress=self.make_progress_callback(pano_task))
            panorama, cubemap = pano.panorama, pano.cubemap
            pitch = 0.0
            if self.config.level_horizon and intrinsics is not None:
                measured = self._measure_pitch(input_image.rgb(), intrinsics, context.input_object(ContextKey.SCENE_PLAN))
                if measured is not None and abs(measured) >= self.config.level_horizon_min_deg:
                    from util.equirect_rotate import rotate_equirect_pitch
                    from util.panorama_utils import Panorama
                    pitch = float(measured)
                    levelled = rotate_equirect_pitch(panorama.rgb(), pitch)
                    panorama = Panorama(levelled)
                    face_w = 512
                    try:
                        face_w = int(next(iter(cubemap.images.values())).width)
                    except Exception:
                        pass
                    cubemap = panorama.to_cubemap(face_w)
                    self.log_info(
                        f"Panorama levelled: the camera looked {'down' if pitch > 0 else 'up'} "
                        f"{abs(pitch):.2f} deg ({self._pitch_source}), panorama rotated so the horizon is on its middle row"
                    )
                elif measured is not None:
                    self.log_info(f"Camera pitch {measured:+.2f} deg from the {self._pitch_source} — under "
                                  f"{self.config.level_horizon_min_deg:.1f} deg, panorama left as generated")
            if generator_type == PanoramaGeneratorType.WORLDGEN and intrinsics is not None:
                panorama, cubemap, pitch = self._continue_picture(
                    panorama, cubemap, pitch, input_image, fov, context, caption, pano_task)
                if self.config.surround_review:
                    panorama, cubemap = self._review_surround(
                        panorama, cubemap, pitch, input_image, fov, context, caption, pano_task)
            context.add_object(PANORAMA_PITCH_KEY, pitch)
            if self.config.edge_colour:
                panorama, cubemap = self._edge_colour(context, panorama, cubemap)
            context.add_panorama(output_key, panorama)
            context.add_cubemap(cubemap_key, cubemap)

        self.advance_progress(pano_task)
        self.finish_progress(pano_task)

        return context

    def _continue_picture(self, panorama, cubemap, pitch, input_image, fov, context, caption, pano_task):
        """The panorama, its cubemap and the camera pitch, refilled when the generated sphere
        does not continue the picture or the Scene Plan says the camera looked steeply down
        or up (pipeline.panorama.surround)."""
        import math
        import numpy as np
        from PIL import Image as PILImage
        from pipeline.panorama.placement import placement_fov_deg
        from pipeline.panorama.surround import (photo_mask, plan_pitch_down, surround_coherence,
                                                surround_prompt)
        cfg = self.config
        rgb = input_image.rgb()
        h_fov = placement_fov_deg(float(fov)) if fov else 60.0
        v_fov = math.degrees(2.0 * math.atan(math.tan(math.radians(h_fov) / 2.0) * rgb.height / max(rgb.width, 1)))
        plan = context.input_object(ContextKey.SCENE_PLAN)
        turn = plan_pitch_down(plan, v_fov) if (cfg.pitch_from_plan and not pitch) else 0.0
        base = panorama.rgb().convert("RGB")
        before = surround_coherence(base, rgb, h_fov, v_fov, pitch)
        self.log_info(f"Panorama surround: colour coherence with the picture {before:.2f} "
                      f"(refill under {cfg.surround_min_coherence:.2f})"
                      + (f"; the Scene Plan's camera looks {abs(turn):.0f} deg {'down' if turn > 0 else 'up'}, "
                         f"horizon outside the frame" if turn else ""))
        if before >= cfg.surround_min_coherence and not turn:
            return panorama, cubemap, pitch
        new_pitch = float(pitch) + turn
        if turn:
            from util.equirect_rotate import rotate_equirect_pitch
            base = rotate_equirect_pitch(base, turn)
        keep = photo_mask(base.height, base.width, h_fov, v_fov, new_pitch, shrink_deg=0.5)
        mask = PILImage.fromarray(np.where(keep, 0, 255).astype(np.uint8), mode="L")
        prompt = surround_prompt(plan, caption or "")
        self.log_info(f"Panorama surround refill prompt: {prompt or '(empty)'}")
        best = None
        for i in range(max(1, cfg.surround_candidates)):
            out = self._pano.generator.fill(base, mask, self.temp, caption=prompt, seed=int(self.seed) + i,
                                            on_progress=self.make_progress_callback(pano_task))
            score = surround_coherence(out.panorama.rgb(), rgb, h_fov, v_fov, new_pitch)
            self.log_info(f"Surround refill candidate {i} (seed {int(self.seed) + i}): coherence {score:.2f}")
            if best is None or score > best[0]:
                best = (score, out)
            if score >= cfg.surround_min_coherence:
                break
        if not turn and best[0] <= before:
            self.log_warning(f"No refill continued the picture better ({best[0]:.2f} <= {before:.2f}); "
                             f"panorama left as generated")
            return panorama, cubemap, pitch
        self.log_info(f"Panorama surround refilled: coherence {before:.2f} -> {best[0]:.2f}"
                      + (f", picture centred {new_pitch:.0f} deg below the horizon" if turn else ""))
        return best[1].panorama, best[1].cubemap, new_pitch

    def _review_surround(self, panorama, cubemap, pitch, input_image, fov, context, caption, pano_task):
        """The panorama and its cubemap after the surround review: what the agent says cannot
        be there (pipeline.panorama.surround_review) is repainted by the fill model, and the
        result is reviewed again. The panorama with the fewest faults is kept."""
        import math
        import os
        import numpy as np
        from PIL import Image as PILImage
        from pipeline.panorama.placement import placement_fov_deg
        from pipeline.panorama.surround import photo_mask, plan_body, surround_prompt
        from pipeline.panorama.surround_review import SurroundReviewer, fault_mask
        cfg = self.config
        rgb = input_image.rgb()
        h_fov = placement_fov_deg(float(fov)) if fov else 60.0
        v_fov = math.degrees(2.0 * math.atan(math.tan(math.radians(h_fov) / 2.0) * rgb.height / max(rgb.width, 1)))
        plan = context.input_object(ContextKey.SCENE_PLAN)
        body = plan_body(plan)
        place = body.get("place") if isinstance(body.get("place"), dict) else {}
        marks = [str(m.get("name")) for m in (body.get("landmarks") or []) if isinstance(m, dict) and m.get("name")]
        words = "; ".join(v for v in (str(place.get("name") or place.get("kind") or ""),
                                      ("landmarks in the photograph: " + ", ".join(marks)) if marks else "") if v)
        reviewer = SurroundReviewer(model=cfg.surround_review_model, max_usd_per_run=cfg.surround_review_max_usd,
                                    log=self.log_info, warn=self.log_warning)
        best = None
        current = (panorama, cubemap)
        for round_ in range(max(1, cfg.surround_review_rounds) + 1):
            base = current[0].rgb().convert("RGB")
            keep = photo_mask(base.height, base.width, h_fov, v_fov, pitch, shrink_deg=0.5)
            faults = reviewer.review(base, rgb, keep, words, out_dir=self.temp)
            if faults is None:
                return best[1] if best is not None else (panorama, cubemap)
            for f in faults:
                self.log_info(f"  surround fault ({f['kind']}): {f['what']} at {f['box']} -- {f['why']}")
            if best is None or len(faults) < best[0]:
                best = (len(faults), current)
            if not faults or round_ >= cfg.surround_review_rounds:
                break
            m = fault_mask(faults, base.height, base.width, keep)
            if not m.any():
                self.log_warning("Surround review: the faults cover too much of the sphere to repaint; panorama left as it is")
                break
            mask = PILImage.fromarray(np.where(m, 255, 0).astype(np.uint8), mode="L")
            prompt = surround_prompt(plan, caption or "")
            self.log_info(f"Surround review: repainting {m.mean():.1%} of the sphere ({len(faults)} fault(s)), "
                          f"round {round_ + 1}; prompt: {prompt or '(empty)'}")
            out = self._pano.generator.fill(base, mask, self.temp, caption=prompt, seed=int(self.seed) + 11 + round_,
                                            on_progress=self.make_progress_callback(pano_task))
            current = (out.panorama, out.cubemap)
        if best[0]:
            self.log_warning(f"Surround review: {best[0]} fault(s) left after {cfg.surround_review_rounds} repaint(s)")
        return best[1]

    _pitch_source = "sea horizon"

    def _measure_pitch(self, photo, intrinsics, plan=None) -> "float | None":
        """Camera pitch in degrees (positive looking down) from the sky/water
        boundary in the photograph, or None when the frame has no sea horizon.

        Without a sea horizon, a pond or lake the Scene Plan reads as broad gives it too:
        its far waterline lies only atan(eye height above the water / distance) under the
        horizon, a degree or two. Left at zero, a camera tilted 5 degrees up to take in a
        building read its lagoon's far shore 7 degrees down, so 110 m of water became a
        24 m strip and the lawn a hillside.

        SegFormer (the same model Panorama Regions uses) labels the photo; in
        every column the bottom of the top sky run is checked for water right
        under it. Those rows are the horizon, level by definition (the dip of a
        sea horizon from a 13 m cliff is 0.1 deg). Pitch = atan((py - row) / fy).
        """
        import numpy as np
        from pipeline.panorama_segmentation.panorama_segmentation import PanoramaSegmentationClient
        client = None
        try:
            client = PanoramaSegmentationClient(self.preferred_device)
            raw = client.segment(photo, self.temp, model="segformer", views={"count": 0})
        except Exception as exc:
            self.log_warning(f"Horizon levelling skipped: photo segmentation failed ({exc})")
            return None
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass
        label = np.asarray(raw["label_map"], dtype=np.int64)
        id2label = {int(k): str(v).lower() for k, v in raw["id2label"].items()}
        sky_ids = {k for k, v in id2label.items() if v == "sky"}
        water_ids = {k for k, v in id2label.items() if v.split(",")[0].strip() in ("water", "sea", "river", "lake", "ocean")}
        if not sky_ids or not water_ids:
            return None
        h, w = label.shape
        is_sky = np.isin(label, list(sky_ids))
        is_water = np.isin(label, list(water_ids))
        rows = []
        for c in range(w):
            col = is_sky[:, c]
            if not col[0]:
                continue
            bottom = int(np.argmin(col)) if not col.all() else h
            if bottom >= h - 3:
                continue
            if is_water[bottom:bottom + 4, c].any():
                rows.append(bottom - 0.5)
        fraction = len(rows) / float(w)
        iw = float(getattr(intrinsics, "width", w) or w)
        ih = float(getattr(intrinsics, "height", h) or h)
        fy = float(intrinsics.fy) * h / ih
        py = float(getattr(intrinsics, "py", ih / 2.0) or ih / 2.0) * h / ih
        self._pitch_source = "sea horizon"
        if fraction < self.config.level_horizon_min_columns:
            self.log_info(f"No sea horizon in the photograph ({fraction:.0%} of columns have water under sky)")
            far = self._far_waterline_row(is_water, plan, fy)
            if far is None:
                self.log_info("No broad still water either — panorama left as generated")
                return None
            row, note = far
            pitch = float(np.degrees(np.arctan2(py - row, fy)))
            self._pitch_source = "far waterline of the plan's still water"
            self.log_info(f"{note} -> horizon at row {row:.0f} of {h}, camera pitch {pitch:+.2f} deg")
            return pitch
        row = float(np.median(rows))
        pitch = float(np.degrees(np.arctan2(py - row, fy)))
        self.log_info(f"Sea horizon at row {row:.0f} of {h} in {fraction:.0%} of columns -> camera pitch {pitch:+.2f} deg")
        return pitch

    def _far_waterline_row(self, is_water, plan, fy: float):
        """(the horizon's row, a note) from the far shore of a pond or lake the Scene Plan
        reads as at least 40 m across, or None. The far waterline is the top of the water
        in the columns where it reaches highest (a tree or a bank hides it in the others)."""
        import numpy as np
        if not isinstance(plan, dict):
            return None
        body = plan.get("plan") if isinstance(plan.get("plan"), dict) else plan
        water = body.get("water") if isinstance(body.get("water"), dict) else {}
        kind = str(water.get("kind") or "").lower()
        width = float(water.get("width_m") or 0.0)
        if kind not in ("pond", "lake") or width < 40.0:
            return None
        h, w = is_water.shape
        cols = is_water.any(axis=0)
        if cols.mean() < 0.2 or is_water.mean() < 0.02:
            return None
        tops = np.argmax(is_water, axis=0)[cols].astype(np.float64)
        far_row = float(np.percentile(tops, 10.0))
        if (np.abs(tops - far_row) <= 0.02 * h).mean() < 0.15:
            return None                       # no level run of far shore: the water's top is ragged
        below = float(water.get("level_below_camera_m") or 2.0)
        dip = min(float(np.degrees(np.arctan2(max(below, 0.5), width))), 3.0)
        row = far_row - fy * float(np.tan(np.radians(dip)))
        return row, (f"Far waterline of the {kind} at row {far_row:.0f} ({cols.mean():.0%} of columns have water); "
                     f"it lies {dip:.1f} deg under the horizon ({below:.1f} m below the eye, {width:.0f} m out)")

    def has_expected_output(self, context: PipelineContext) -> bool:
        _, _, output_key, cubemap_key, _, _ = self._resolved_keys()
        return (
            context.panorama(output_key) is not None and
            context.cubemap(cubemap_key) is not None
        )

    def model_names(self) -> list[str]:
        return ImagePanorama.model_names(self.config.generator_type)

    def contribute_report(self, context: PipelineContext):
        from pipeline.report.report_section import ReportSection
        _, _, output_key, _, _, _ = self._resolved_keys()
        pano = context.panorama(output_key)
        if pano is None:
            return None
        pil = pano.rgb()
        stats = {
            "Generator": self.config.generator_type.name,
            "Resolution": f"{pano.width} × {pano.height} px",
        }
        return ReportSection(
            stage_name=self.name,
            title="360° Panorama Synthesis",
            body=(
                "The input image was extended into a full 360° equirectangular panorama "
                f"using the {self.config.generator_type.name} generator. The panorama "
                "provides a complete spherical view of the environment and is used as the "
                "primary source for terrain texturing, environment lighting estimation, "
                "and skybox rendering."
            ),
            images=[(pil, "Generated 360° equirectangular panorama")],
            stats=stats,
        )

    def clean_up(self):
        if self._pano is not None:
            self._pano.close()
            self._pano = None
        super().clean_up()