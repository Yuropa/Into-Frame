"""Dynamics Fit stage: physical dynamics for the scene's assets, guided by generated video.

After Scene Graph (it reads that stage's physical_properties.json for the list of placed
model files, their classes, scales and class priors). For each distinct movable asset an
agent says how it moves and which clips to generate; each clip starts from a clean render
of the asset alone; points tracked through the clip give sway frequency, amplitude and
decay; a mass-spring skeleton (rooted things) or a floating / rigid body is fitted to
them. See pipeline/dynamics/fit.py and skeleton.py.

Output (this stage's folder): dynamics.json, and per asset render.png, the clips and
compare.mp4 (clip beside the fitted skeleton). The context is unchanged: the scene graph
links dynamics.json from its nodes and the scene bundle carries it.

Off by default: it needs the video model on the GPU (about a minute and a half per clip)
and one small agent call per asset. A failure is a warning, never a failed run.
"""
from __future__ import annotations

from logging import Logger
from pathlib import Path
from typing import Any

from pipeline.pipeline_context import PipelineContext
from pipeline.pipeline_stage import PipelineStage, PipelineStageConfiguration

DYNAMICS_FILE = "dynamics.json"


class DynamicsFitConfiguration(PipelineStageConfiguration):
    def __init__(self, name: str, device, torch_dtype: Any, log: Logger, keys=None, seed: int = 0,
                 max_assets: int = 8, use_api: bool = True, use_video: bool = True, clips_per_request: int = 1,
                 num_frames: int = 169, num_inference_steps: int = 30, only: Any = None,
                 video_per_class: int = 2, clock: bool = False, check_clips: bool = True):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        self.max_assets = int(max_assets)            # the most numerous assets first
        self.use_api = bool(use_api)                 # False: class priors stand in for the agent
        self.use_video = bool(use_video)             # False: fit from priors alone, no GPU
        self.clips_per_request = int(clips_per_request)   # seeds per requested clip (2 shows the spread)
        self.num_frames = int(num_frames)            # 8k+1; 169 = 7 s at 24 fps
        self.num_inference_steps = int(num_inference_steps)
        self.only = list(only) if only else None     # asset keys, for a replay on a few
        self.video_per_class = int(video_per_class)  # clips for this many assets per class; the rest take a sibling's shape
        self.clock = bool(clock)                     # a pendulum in frame (the video model rarely keeps it physical)
        self.check_clips = bool(check_clips)         # the agent looks at each kept clip


class DynamicsFitStage(PipelineStage):
    @classmethod
    def config_class(cls):
        return DynamicsFitConfiguration

    def run(self, context: PipelineContext) -> PipelineContext:
        cfg: DynamicsFitConfiguration = self.config
        task = self.create_progress(1)
        try:
            if self.output is None:
                self.log_info("Dynamics Fit: files are not saved in this run; nothing fitted")
                return context
            from pipeline.dynamics import fit
            run_dir = Path(getattr(context, "loaded_from", None) or self.output.parent)
            cache = Path(__file__).resolve().parents[3] / "cache" / "dynamics_fit"
            super().clean_up()
            doc = fit.fit_run(run_dir, self.output, cache, only=cfg.only, max_assets=cfg.max_assets, use_api=cfg.use_api,
                              use_video=cfg.use_video, seeds=tuple(self.seed + i for i in range(max(cfg.clips_per_request, 1))),
                              frames=cfg.num_frames, steps=cfg.num_inference_steps, log=self.log_info,
                              opts=dict(clock=cfg.clock, check=cfg.check_clips), video_per_class=cfg.video_per_class)
            s = doc["summary"]
            self.log_info(f"Dynamics Fit: by source {s.get('by_source')}")
            self.log_info(f"Dynamics Fit: {s['assets']} asset(s), {s['skeletons']} skeleton(s), {s['clips']} clip(s) "
                          f"({s['clips_rejected']} rejected), agent ${s['agent_usd']:.2f}, {s['seconds']:.0f} s -> {self.output / DYNAMICS_FILE}")
        except Exception as e:  # noqa: BLE001
            self.log_warning(f"Dynamics Fit: not written ({type(e).__name__}: {e})")
        finally:
            self.finish_progress(task)
        return context

    def has_expected_output(self, context: PipelineContext) -> bool:
        return self.output is not None and (self.output / DYNAMICS_FILE).is_file()
