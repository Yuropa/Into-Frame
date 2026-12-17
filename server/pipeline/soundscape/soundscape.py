"""Soundscape stage: what the scene sounds like, and the sounds.

After Physics Blocks (it reads that stage's materials and the Scene Graph). An agent looks at
the photograph and the list of what was built and says what is heard: a quiet bed of ambience,
sounds that sit on objects, what drives each (wind, water, speed), how loud. The impacts of the
materials that are really there, splashes and breaking plants follow from the physics blocks.
Each sound is then generated (`audio_model`), cut, measured, and refused if it does not measure
as it should; another seed is tried, then for impacts physical synthesis, then it is listed as
missing. Takes are cached by prompt and seed, so scenes share them.

Output (this stage's folder): soundscape.json, with the plan, every measurement and where each
sound came from; sounds/*.ogg. The scene bundle carries them (bundle.py; docs/viewer/FORMAT.md
"sounds"). A failure is a warning, never a failed run.
"""
from __future__ import annotations

from logging import Logger
from pathlib import Path
from typing import Any

from pipeline.pipeline_context import PipelineContext
from pipeline.pipeline_stage import PipelineStage, PipelineStageConfiguration


class SoundscapeConfiguration(PipelineStageConfiguration):
    def __init__(self, name: str, device, torch_dtype: Any, log: Logger, keys=None, seed: int = 0, use_api: bool = True,
                 model: str = "anthropic:claude-sonnet-5-5", max_usd: float = 0.5, audio_model: str = "ltx2", max_seeds: int = 3):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        self.use_api = bool(use_api)          # False: the rules alone say what is heard
        self.model, self.max_usd = str(model), float(max_usd)
        self.audio_model = audio_model or "none"      # generator.MODELS; none: synthesis and cached takes only
        self.max_seeds = int(max_seeds)       # takes tried for a sound before it is given up


class SoundscapeStage(PipelineStage):
    @classmethod
    def config_class(cls):
        return SoundscapeConfiguration

    def run(self, context: PipelineContext) -> PipelineContext:
        cfg: SoundscapeConfiguration = self.config
        task = self.create_progress(1)
        gen = None
        try:
            if self.output is None:
                self.log_info("Soundscape: files are not saved in this run; nothing written")
                return context
            from pipeline.soundscape import build
            from pipeline.soundscape.generator import make_generator
            run_dir = Path(getattr(context, "loaded_from", None) or self.output.parent)
            cache = Path(__file__).resolve().parents[3] / "cache" / "soundscape"
            super().clean_up()
            gen = make_generator(cfg.audio_model, cache, cfg.device, self.log_info)
            doc = build.make_run(run_dir, self.output, cache, gen, cfg.use_api, cfg.model, cfg.max_usd, cfg.max_seeds, self.seed, log=self.log_info,
                                 progress=lambda f: self.update_progress(task, 0.99 * f))
            s = doc["summary"]
            self.log_info(f"Soundscape: {s['sounds']} sound(s), {s['by_source']}, {s['files']} file(s), {s['bytes'] / 2 ** 20:.1f} MB, agent ${s['agent_usd']:.2f}"
                          + (f"; missing: {', '.join(s['missing'])}" if s["missing"] else "") + f" -> {self.output / build.FILE}")
        except Exception as e:  # noqa: BLE001
            self.log_warning(f"Soundscape: not written ({type(e).__name__}: {e})")
        finally:
            if gen is not None:
                gen.close()
            self.finish_progress(task)
        return context

    def has_expected_output(self, context: PipelineContext) -> bool:
        return self.output is not None and (self.output / "soundscape.json").is_file()

    def contribute_report(self, context: PipelineContext):
        import json
        from pipeline.report.report_section import ReportSection
        f = self.output / "soundscape.json" if self.output is not None else None
        if f is None or not f.is_file():
            return None
        doc = json.loads(f.read_text())
        stats = {s["id"]: f"{s['role']}, {s['level_db']:.0f} dB, " + (f"{len(s['files'])} from {s['files'][0]['source']}" if s["files"] else "missing") for s in doc["sounds"]}
        return ReportSection(stage_name=self.name, title="Soundscape", body=f"What is heard, planned by {doc['planned_by']}; every sound cut and checked by measurement.", stats=stats)
