#!/usr/bin/env python3
"""Fit physical dynamics to the assets of a built scene (server/pipeline/dynamics).

    python scripts/dynamics-fit.py output/<run> --out scratch/fit/<name> [--only KEY ...]
                                   [--max-assets 8] [--seeds 0 1] [--no-api] [--no-video]

The run directory is only read. Per asset: an agent says how it moves and which clips to
generate, the clips are measured, and a mass-spring skeleton (or a floating / rigid body)
is fitted. Writes <out>/dynamics.json and per asset the render, the clips and compare.mp4.
Video generation needs the GPU (run under `flock scratch/gpu.lock`); --no-video fits from
the agent's priors alone.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run"); ap.add_argument("--out", required=True)
    ap.add_argument("--only", nargs="*"); ap.add_argument("--max-assets", type=int, default=8)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--frames", type=int, default=169); ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--no-api", action="store_true"); ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--prompt", choices=["v1", "v2"], default="v2", help="v2: real time, and a gust that stops (default)")
    ap.add_argument("--framing", choices=["tight", "wide"], default="tight")
    ap.add_argument("--clock", action="store_true", help="a pendulum in frame, to read the clip's time scale")
    ap.add_argument("--no-check", action="store_true", help="skip the agent's look at each kept clip")
    ap.add_argument("--video-per-class", type=int, default=2, help="clips for this many assets of each class; the rest take a sibling's shape")
    a = ap.parse_args()
    from pipeline.dynamics import fit
    if a.list:
        for x in fit.assets_of(Path(a.run)):
            print(f"{x['key']:36s} {x['cls']:10s} x{x['instances']:<5d} {x['size_m'][1]:.2f} m  {x['prior'].get('body')}  {x['prior'].get('mass_kg')} kg")
        return
    doc = fit.fit_run(Path(a.run), Path(a.out), ROOT / "cache" / "dynamics_fit", only=a.only, max_assets=a.max_assets,
                      use_api=not a.no_api, use_video=not a.no_video, seeds=tuple(a.seeds), frames=a.frames, steps=a.steps,
                      opts=dict(prompt=a.prompt, framing=a.framing, clock=a.clock, check=not a.no_check), video_per_class=a.video_per_class)
    print(json.dumps(doc["summary"]))


if __name__ == "__main__":
    main()
