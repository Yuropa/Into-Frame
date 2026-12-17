#!/usr/bin/env python3
"""The Object Modelling stage (server/pipeline/object_modelling) on a run already built, written into it:

    scripts/model-scene-objects.py output/<run> --plan                      what would be modelled; spends nothing
    scripts/model-scene-objects.py output/<run> --max-usd 10 [--only ID ..] [--rework ID ..] [--ledger FILE] [--jobs 4] [--no-graph]

Work on a copy of a run you want to keep. Every number comes from config.yaml unless given here. The results
count in later reads of the run even while the stage is off in config.yaml (PipelineContext.load, by_hand).
Afterwards the Scene Graph and Physics Blocks stages run again, without paid calls, so that masses and
colliders are the new models' (--no-graph leaves that out). Then export with scripts/export-web-scene.py.
--continuity runs the Scene Continuity stage (server/pipeline/scene_continuity) instead: the photographed part
of the scene built like the rest. It takes the same options; run it after the objects are modelled.
--max-usd is the most the ledger may ever hold (default <run>/Object Modelling/spend.jsonl). CPU only.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGE = "Object Modelling"
CONTINUITY = "Scene Continuity"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--max-usd", type=float)
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--rework", nargs="+", metavar="ID", help="brief and model these again; what else was made is used as it is")
    ap.add_argument("--ledger", type=Path)
    ap.add_argument("--jobs", type=int)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="any other value of the stage's config")
    ap.add_argument("--no-graph", action="store_true")
    ap.add_argument("--continuity", action="store_true", help="the Scene Continuity stage instead of Object Modelling")
    a = ap.parse_args()
    if a.continuity and a.plan:
        ap.error("--plan is Object Modelling's")
    which = CONTINUITY if a.continuity else STAGE
    if not a.plan and a.max_usd is None:
        ap.error("--max-usd is required: this spends money")
    run = a.run.resolve()
    sys.path.insert(0, str(ROOT / "server"))
    from pipeline.pipeline_context import BY_HAND_FILE

    def stage(name, sets, save=True):
        cmd = [sys.executable, str(ROOT / "scripts" / "replay-stage.py"), str(run), name, "--out", str(run / name)] + (["--save"] if save else [])
        return subprocess.run(cmd + [x for s in sets for x in ("--set", s)]).returncode
    sets = list(a.set) + ([f"plan_only={'true'}"] if a.plan else [])
    if a.max_usd is not None:
        sets.append(f"max_usd={a.max_usd}")
    if a.only:
        sets.append("only=[" + ", ".join(a.only) + "]")
    if a.rework:
        sets.append("rework=[" + ", ".join(a.rework) + "]")
    if a.ledger:
        sets.append(f"ledger={a.ledger.resolve()}")
    if a.jobs:
        sets.append(f"jobs={a.jobs}")
    if a.plan:
        return stage(STAGE, sets, save=False)
    (run / which).mkdir(exist_ok=True)
    (run / which / BY_HAND_FILE).write_text("run by scripts/model-scene-objects.py\n")
    rc = stage(which, sets)
    if rc == 0 and not a.no_graph:
        rc = stage("Scene Graph", ["agent_review=cached"]) or stage("Physics Blocks", ["use_api=false"])
    return rc


if __name__ == "__main__":
    sys.exit(main())
