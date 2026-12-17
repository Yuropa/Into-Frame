#!/usr/bin/env python3
"""Have an agent model objects: write Blender code, render, compare with the photograph, rework.

    scripts/model-object.py <specs.json> <out-dir> [--model claude-opus-5-5 ...] [--only id ...]
                            [--cap 25] [--per-object 2.0] [--builds 9] [--jobs 5]

specs.json is a list of specs (server/pipeline/object_modelling/modeller.py says what one holds).
Writes <out-dir>/<id>/<model>/{model.glb, collision.glb, object.json, model.py, work/}; a spec with
seeds > 1 also gives model_s1.glb and on. --cap is the most all runs into <out-dir> may ever
spend together, from the tokens the API reports (<out-dir>/spend.jsonl). CPU only.
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))


def main() -> int:
    from pipeline.object_modelling.budget import Budget
    from pipeline.object_modelling.modeller import Modeller, variants
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("specs", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--model", nargs="+", default=["claude-opus-5-5"])
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--cap", type=float, default=25.0)
    ap.add_argument("--per-object", type=float, default=2.0)
    ap.add_argument("--builds", type=int, default=9)
    ap.add_argument("--effort", default="high")
    ap.add_argument("--jobs", type=int, default=5)
    a = ap.parse_args()
    specs = [s for s in json.loads(a.specs.read_text()) if not a.only or s["id"] in a.only]
    budget = Budget(a.out / "spend.jsonl", a.cap)

    def one(job):
        spec, model = job
        d = a.out / spec["id"] / model
        try:
            r = Modeller(model, budget, a.per_object, a.builds, effort=a.effort, log=lambda s: print(s, flush=True)).run(spec, d)
            if r["best_build"] and int(spec.get("seeds", 1)) > 1:
                variants(d, int(spec["seeds"]))
            return r
        except Exception as e:  # noqa: BLE001 -- one object's failure must not stop the others
            print(f"{spec['id']}:{model} failed: {type(e).__name__}: {e}", flush=True)
            return None
    with ThreadPoolExecutor(a.jobs) as ex:
        rs = list(ex.map(one, [(s, m) for s in specs for m in a.model]))
    print(f"spent ${budget.spent():.2f} of ${a.cap:.2f}")
    return 0 if all(r and r["best_build"] for r in rs) else 1


if __name__ == "__main__":
    sys.exit(main())
