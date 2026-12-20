"""Physics Blocks stage: what a physics engine needs for every built object.

After Scene Graph (it reads that stage's physical_properties.json). Per model: a physics
block (physics/blocks.py): kind (static | rigid | skeleton | floating), mass, centre of
mass, friction, restitution, drag, wind area, buoyancy, and a skeleton for whatever bends,
hangs or streams (physics/archetypes.py), every value with where it came from and how
far it is trusted. Priors and physical scaling first; one agent call over the distinct
objects then corrects them and poses questions a generated clip could answer.

With `probes` on, those questions are answered, and every object of the scene that matters
most (the agent's questions first, then the most numerous; `max_objects` of them) gets the
probes its kind always gets (physics/probes/library.py DEFAULT_BY_KIND): a floating thing
how deep it floats (its mass), how it bobs and what it sounds like struck; a loose thing
its bounce, how far a known ball knocks it (its mass) and its sound; a plant its gust
response and how it fails in a gale. A probe sets up a shot, the video model animates it,
the clip is measured, the agent looks at frames and accepts, retries or rejects, and
accepted readings replace values in the blocks. About two GPU minutes a clip. What a clip
may set: ratios, poses and thresholds always; anything in seconds only against a ball let
go in the same clip (`clock`), or a `time_scale` a calibration found usable.

Output (this stage's folder): physics_objects.json (and probes.json with every probe's
record and frames). The scene bundle's physics section carries the blocks ("objects");
the scene graph links them on its next pass. A failure is a warning, never a failed run.
"""
from __future__ import annotations

from logging import Logger
from pathlib import Path
from typing import Any

from pipeline.pipeline_context import PipelineContext
from pipeline.pipeline_stage import PipelineStage, PipelineStageConfiguration

BLOCKS_FILE = "physics_objects.json"


class PhysicsBlocksConfiguration(PipelineStageConfiguration):
    def __init__(self, name: str, device, torch_dtype: Any, log: Logger, keys=None, seed: int = 0,
                 use_api: bool = True, model: str = "anthropic:claude-sonnet-5-5", probes: bool = False, max_objects: int = 3,
                 only: Any = None, probe_names: Any = None, num_frames: int = 97, num_inference_steps: int = 30,
                 time_scale: Any = None, video_model: str = "ltx2", seeds: Any = None, max_usd: Any = 1.0, clock: bool = True):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        self.use_api = bool(use_api)                 # False: priors and scaling alone
        self.model = str(model)
        self.probes = bool(probes)                   # generate and measure clips for the agent's questions
        self.max_objects = int(max_objects)          # objects probed, the most numerous first
        self.only = list(only) if only else None
        self.probe_names = list(probe_names) if probe_names else None
        self.num_frames = int(num_frames)            # 8k+1; 97 = 4 s at 24 fps
        self.num_inference_steps = int(num_inference_steps)
        self.video_model = video_model or "ltx2"     # the probes' clips: ltx2 | wan22_5b | cogvideox_5b | cosmos2_5_2b
        self.time_scale = float(time_scale) if time_scale else None   # clip seconds per real second, only if a calibration found one
        self.seeds = [int(x) for x in seeds] if seeds else None      # None: each probe's own count (a combined probe asks several)
        self.max_usd = float(max_usd) if max_usd is not None else None   # the reviews' spend cap
        self.clock = bool(clock)                     # a ball let go beside the object: the clip's own clock


class PhysicsBlocksStage(PipelineStage):
    @classmethod
    def config_class(cls):
        return PhysicsBlocksConfiguration

    def run(self, context: PipelineContext) -> PipelineContext:
        cfg: PhysicsBlocksConfiguration = self.config
        task = self.create_progress(1)
        clips = None
        try:
            if self.output is None:
                self.log_info("Physics Blocks: files are not saved in this run; nothing written")
                return context
            from physics import blocks
            run_dir = Path(getattr(context, "loaded_from", None) or self.output.parent)
            cache = Path(__file__).resolve().parents[3] / "cache" / "physics_blocks"
            super().clean_up()
            if cfg.probes:
                from physics.probes import base
                from physics.probes.clips import ClipMaker
                clips = ClipMaker(cache.parent / "physics_probes", cache.parent / "physics_probes" / "tmp", frames=cfg.num_frames,
                                  steps=cfg.num_inference_steps, device=self.config.device, video_model=cfg.video_model, log=self.log_info)
                doc = base.probe_run(run_dir, self.output, cache, clips, only=cfg.only, probes=cfg.probe_names, max_objects=cfg.max_objects,
                                     use_api=cfg.use_api, seeds=cfg.seeds, time_scale=cfg.time_scale, max_usd=cfg.max_usd, clock=cfg.clock,
                                     log=self.log_info)
            else:
                doc = blocks.build_run(run_dir, self.output, cache, use_api=cfg.use_api, model_id=cfg.model, log=self.log_info)
            s = doc["summary"]
            self.log_info(f"Physics Blocks: {s['objects']} object(s) {s['kinds']}, skeletons {s['archetypes']}, values by source {s['values_by_source']}, "
                          f"{s['questions']} question(s) posed, agent ${float((s.get('agent') or {}).get('usd') or 0):.2f}"
                          + (f", probes {s['probes']}" if s.get("probes") else "") + f" -> {self.output / BLOCKS_FILE}")
        except Exception as e:  # noqa: BLE001
            self.log_warning(f"Physics Blocks: not written ({type(e).__name__}: {e})")
        finally:
            if clips is not None:
                clips.close()
            self.finish_progress(task)
        return context

    def model_names(self) -> list[str]:
        # `main.py download` fetches the probes' video model when probes are on and it is not LTX-2
        # (LTX-2 comes from setup.sh)
        if self.config.probes and self.config.video_model != "ltx2":
            from pipeline.video_generation.wan22_client import model_names_for
            return model_names_for(self.config.video_model)
        return []

    def has_expected_output(self, context: PipelineContext) -> bool:
        return self.output is not None and (self.output / BLOCKS_FILE).is_file()
