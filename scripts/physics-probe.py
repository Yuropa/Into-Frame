#!/usr/bin/env python3
"""Physics probes (server/physics/probes): generate a clip of a physical question and measure it.

    scripts/physics-probe.py calibrate --out scratch/phys2/calibration [--seeds 0 1 2 3] [--frames 97]
    scripts/physics-probe.py blocks output/<run> --out scratch/phys2/<name> [--no-api]
    scripts/physics-probe.py run output/<run> --out scratch/phys2/<name> [--only KEY ...] [--probes sway_steady ...]
                             [--max-objects 3] [--no-api] [--seeds 0]
    scripts/physics-probe.py list

calibrate   reference objects with known physics (a dropped ball, a pendulum): does the clip keep time?
blocks      the physics block of every built object of a run (priors + one agent call), no video
run         blocks, then for the objects that move the agent poses questions, probes answer them with
            clips, and the answers go into the blocks (physics_objects.json)
Video needs the GPU: run under `flock scratch/gpu.lock`. The run directory is only read.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))


def clip_maker(a):
    from pipeline.dynamics.fit import ClipMaker
    return ClipMaker(ROOT / "cache" / "physics_probes", ROOT / "cache" / "physics_probes" / "tmp", frames=a.frames, steps=a.steps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate"); c.add_argument("--out", required=True); c.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3])
    c.add_argument("--cases", nargs="*")
    b = sub.add_parser("blocks"); b.add_argument("run"); b.add_argument("--out", required=True); b.add_argument("--no-api", action="store_true")
    r = sub.add_parser("run"); r.add_argument("run"); r.add_argument("--out", required=True); r.add_argument("--only", nargs="*")
    r.add_argument("--probes", nargs="*"); r.add_argument("--max-objects", type=int, default=3); r.add_argument("--no-api", action="store_true")
    r.add_argument("--seeds", nargs="*", type=int, default=[0]); r.add_argument("--no-video", action="store_true")
    sub.add_parser("list")
    for p in (c, r):
        p.add_argument("--frames", type=int, default=97); p.add_argument("--steps", type=int, default=30)
    a = ap.parse_args()
    if a.cmd == "list":
        from physics.probes import library
        for name, p in library.PROBES.items():
            print(f"{name:14s} {p.question}")
        return 0
    if a.cmd == "calibrate":
        from physics.probes import calibrate
        cases = [x for x in calibrate.CASES if not a.cases or x["name"] in a.cases]
        clips = clip_maker(a)
        try:
            doc = calibrate.run(Path(a.out), clips, seeds=tuple(a.seeds), cases=cases)
        finally:
            clips.close()
        print(json.dumps(doc["summary"], indent=1))
        return 0
    from physics import blocks
    if a.cmd == "blocks":
        doc = blocks.build_run(Path(a.run), Path(a.out), ROOT / "cache" / "physics_blocks", use_api=not a.no_api)
        print(json.dumps(doc["summary"], indent=1))
        return 0
    from physics.probes import base
    clips = None if a.no_video else clip_maker(a)
    try:
        doc = base.probe_run(Path(a.run), Path(a.out), ROOT / "cache" / "physics_blocks", clips, only=a.only, probes=a.probes,
                             max_objects=a.max_objects, use_api=not a.no_api, seeds=tuple(a.seeds))
    finally:
        if clips is not None:
            clips.close()
    print(json.dumps(doc["summary"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
