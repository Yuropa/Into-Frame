"""Scene Graph: the run's whole representation as one page a person can explore.

Last stage of the first pass. It reads the run the way scripts/scene-graph.py does (the
saved context, never the models), builds the semantic scene graph, adds an Asset node per
placed model file with its measured geometry and its estimated physical properties
(scene_graph/physical.py: class priors, marked `default` until something measures them),
and writes into its own folder:

    scene_graph.html           self-contained page: graph, top-down map, photograph with the
                               detections, tables, and the raw documents (open it in a browser)
    scene_graph.json           the graph the page shows (nodes, attributes with evidence, relations)
    physical_properties.json   per model file: geometry, material, mass, friction, collider
    scene_graph_todo.json      what a reviewing model saw that the run never built or got wrong
                               (review.py): objects to build, sizes and types to fix

The agent's working graph (<run>/scene_graph.json) is refreshed to the same graph, with
the edits and notes in its log applied again on top. It runs on the CPU in a few seconds and never fails a run: anything
that goes wrong is a warning and the scene passes through.

Input   the saved run (every stage before this one has been written to disk)
Output  files only; the context is unchanged
"""
from __future__ import annotations

import json
import time
from logging import Logger
from pathlib import Path
from typing import Any

from pipeline.pipeline_context import PipelineContext
from pipeline.pipeline_stage import PipelineStage, PipelineStageConfiguration

PAGE_FILE = "scene_graph.html"
GRAPH_FILE = "scene_graph.json"
PHYSICAL_FILE = "physical_properties.json"
TODO_FILE = "scene_graph_todo.json"


class SceneGraphConfiguration(PipelineStageConfiguration):
    def __init__(self, name: str, device, torch_dtype: Any, log: Logger, keys=None, seed: int = 0,
                 sample_points: int = 5000, title: str = "", agent_review: str = "cached",
                 review_model: str = "anthropic:claude-sonnet-5-5"):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        # Points sampled on each model's surface for the page's turntable (0: none).
        self.sample_points = int(sample_points)
        # Page title; empty: the sample photograph's name, else the run id.
        self.title = str(title or "")
        # The reviewing model's reading of the photograph against the graph (review.py):
        # "call" makes one paid call when this graph has not been reviewed, "cached" uses
        # what is in cache/scene_graph_review and never calls, "off" skips it.
        self.agent_review = str(agent_review or "cached")
        self.review_model = str(review_model or "anthropic:claude-sonnet-5-5")


class SceneGraphStage(PipelineStage):
    @classmethod
    def config_class(cls):
        return SceneGraphConfiguration

    def run(self, context: PipelineContext) -> PipelineContext:
        cfg: SceneGraphConfiguration = self.config
        task = self.create_progress(1)
        try:
            if self.output is None:
                self.log_info("Scene Graph: files are not saved in this run; nothing written")
                return context
            # The run directory: the one the context was loaded from (also under replay-stage,
            # whose output goes elsewhere), else the parent of this stage's own folder.
            run_dir = Path(getattr(context, "loaded_from", None) or self.output.parent)
            self._write(run_dir, cfg)
        except Exception as e:  # a page for people must not cost the run its scene
            self.log_warning(f"Scene Graph: not written ({type(e).__name__}: {e})")
        finally:
            self.finish_progress(task)
        return context

    def _write(self, run_dir: Path, cfg: SceneGraphConfiguration) -> None:
        from pipeline.scene_graph import view

        t0 = time.time()
        doc = view.build_view(run_dir, title=cfg.title or None, sample_points=cfg.sample_points,
                              agent_review=cfg.agent_review, review_model=cfg.review_model, log=self.log_info)
        page = view.render_html(doc)
        (self.output / PAGE_FILE).write_text(page, encoding="utf-8")
        (self.output / GRAPH_FILE).write_text(json.dumps(doc["graph"], indent=1), encoding="utf-8")
        (self.output / PHYSICAL_FILE).write_text(json.dumps(view.physical_table(doc), indent=1), encoding="utf-8")
        if doc.get("todo"):
            # what the review found that only geometry can settle: objects to build, sizes to fix
            (self.output / TODO_FILE).write_text(json.dumps(doc["todo"], indent=1), encoding="utf-8")

        # The run's top-level scene_graph.json is the agent's working copy. It is kept in
        # step with this graph (a stale one beside a fresh page misleads); what agents wrote
        # in its edit log is applied again on top, and the log itself is left as it is.
        try:
            from pipeline.scene_graph.graph import LOG_FILE, SceneGraph
            working = SceneGraph.from_json(json.loads(json.dumps(doc["graph"])))
            log, applied = run_dir / LOG_FILE, 0
            if log.is_file():
                for line in log.read_text().splitlines():
                    try:
                        e = json.loads(line)
                    except Exception:
                        continue
                    n = working.find(str(e.get("node")))
                    if n is None:
                        continue
                    if e.get("attr"):
                        old = n.attrs.get(e["attr"])
                        n.set(e["attr"], e.get("new"), e.get("evidence") or "fitted", old.unit if old else "", 1.0, str(e.get("who") or "agent"))
                        applied += 1
                    elif e.get("note"):
                        n.notes.append(f"[{e.get('who') or 'agent'}] {e['note']}")
                        applied += 1
            (run_dir / GRAPH_FILE).write_text(json.dumps(working.to_json(), indent=1), encoding="utf-8")
            if applied:
                self.log_info(f"Scene Graph: the run's working copy refreshed with {applied} logged agent edit(s) and note(s) on top")
        except Exception as e:
            self.log_warning(f"Scene Graph: the run's working copy was not refreshed ({type(e).__name__}: {e})")

        graph = doc["graph"]
        meshes = sum(1 for r in doc["placements"]["rows"] if not r[6] & 8)
        self.log_info(
            f"Scene Graph: {len(graph['nodes'])} nodes, {len(graph['relations'])} relations, "
            f"{len(doc['detections'])} detections, {len(doc['models'])} model files, "
            f"{len(doc['placements']['rows'])} placements ({meshes} as meshes); "
            f"{self.output / PAGE_FILE} ({len(page) / 1e6:.1f} MB, {time.time() - t0:.1f}s)")
        for w in doc.get("warnings") or []:
            self.log_info(f"Scene Graph: {w}")
