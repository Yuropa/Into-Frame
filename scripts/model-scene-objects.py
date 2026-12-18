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
--review then runs the Scene Review stage (server/pipeline/scene_review): an agent looks at the result and fixes
the gross faults it can, on the same ledger and cap (--review-only: that alone).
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
    ap.add_argument("--review", action="store_true", help="then the Scene Review stage")
    ap.add_argument("--review-only", action="store_true", help="only the Scene Review stage")
    a = ap.parse_args()
    if a.continuity and a.plan:
        ap.error("--plan is Object Modelling's")
    which = CONTINUITY if a.continuity else STAGE
    if not a.plan and a.max_usd is None:
        ap.error("--max-usd is required: this spends money")
    run = a.run.resolve()
    sys.path.insert(0, str(ROOT / "server"))
    from pipeline.pipeline_context import BY_HAND_FILE

    def stage(name, sets, save=True, out=None):
        cmd = [sys.executable, str(ROOT / "scripts" / "replay-stage.py"), str(run), name, "--out", str(out or run / name)] + (["--save"] if save else [])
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
    if a.plan:                                       # a plan writes nothing into the run: its record and log go to a scratch folder
        import json
        import tempfile
        with tempfile.TemporaryDirectory(prefix="plan.") as d:
            rc = stage(STAGE, sets, save=False, out=Path(d))
            f = Path(d) / "record.json"
            if f.is_file():
                rec = json.loads(f.read_text())
                for o in rec.get("objects") or []:
                    print(f"would model {o['id']}: {o.get('cls')}, {o.get('copies')} copies, keys {', '.join(o.get('keys') or [])}, by {o.get('model')}, {o.get('triangles')} triangles")
                print(f"{len(rec.get('not_chosen') or [])} candidate(s) not chosen, {len(rec.get('left_alone') or [])} key(s) left alone")
        return rc
    review = "Scene Review"
    common = [x for x in sets if x.split("=")[0] in ("max_usd", "ledger")]
    rc = 0
    if not a.review_only:
        (run / which).mkdir(exist_ok=True)
        (run / which / BY_HAND_FILE).write_text("run by scripts/model-scene-objects.py\n")
        rc = stage(which, sets)
    if rc == 0 and (a.review or a.review_only):
        (run / review).mkdir(exist_ok=True)
        (run / review / BY_HAND_FILE).write_text("run by scripts/model-scene-objects.py\n")
        rc = stage(review, common + (list(a.set) if a.review_only else []))
    if rc == 0 and not a.no_graph:
        rc = stage("Scene Graph", ["agent_review=cached"]) or stage("Physics Blocks", ["use_api=false"])
    return rc


if __name__ == "__main__":
    sys.exit(main())
