#!/usr/bin/env python3
"""From-scratch test: build a sample with the pipeline alone and check the scene is about as
good as the one that stands.

    scripts/scratch-test.py Paris [--improve N] [--no-lock] [--judge-only] [--record]
    scripts/scratch-test.py --list

The sample's photograph is copied with one byte added, so it hashes to a run directory of
its own (output/<md5>) and no cached stage, snapshot or hand-made to-do of the standing
scene is used. `main.py run` builds it with server/config.yaml: every stage, then the
improvement loop the build ends with (config `improve`, or --improve N). Nobody steers.
The result is exported to its own viewer, judged (ring judge, photo fidelity, coverage)
and compared with the sample's entry in server/samples/baselines.json:

    ring score          not more than `ring_tol` (0.5) below the baseline: two builds of one
                        scene differ by about 0.4 and two judgments by about 0.3
    photo fidelity      frame similarity not more than 0.06 below
    hero outlines       each landmark's outline match at least 0.7 of its baseline
                        (a landmark that left the picture fails here)
    coverage            not more than 1.0 below

Exit 0 on a pass, 1 on a fail, 2 when the build or its judging did not complete.
Result: output/scratch-test/<slug>/result.json and the judges' folders beside it.
--record judges the standing build of the sample and writes it as the baseline.
--judge-only skips the build (the scratch run is already there).
A full build is about two hours on this machine and each loop iteration 20-110 minutes.
"""
import argparse
import hashlib
import importlib.util
import json
import shlex
import subprocess
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
BASELINES = ROOT / "server" / "samples" / "baselines.json"
TOL = {"ring_tol": 0.5, "frame_tol": 0.06, "hero_ratio": 0.7, "coverage_tol": 1.0}


def loop_module():
    spec = importlib.util.spec_from_file_location("scene_loop", ROOT / "scripts" / "scene-loop.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def run_of(photo: Path) -> Path:
    return ROOT / "output" / str(uuid.UUID(bytes=hashlib.md5(photo.read_bytes()).digest()))


def judge(sl, run: Path, slug: str, name: str, work: Path, lock: list) -> dict:
    """Export the run to a viewer of its own and judge it. {} when a judge gave nothing."""
    site = work / "site"
    scene_dir = site / "viewer" / "scenes" / slug
    server, port = sl.serve(site)
    try:
        if sl.sh(lock + [PY, "scripts/export-web-scene.py", str(run), "--out", str(scene_dir), "--slug", slug, "--name", name,
                         "--round", "scratch"], sl.ENV, work / "export.log") != 0:
            return {}
        fov = (sl.load(scene_dir / "manifest.json", {}) or {}).get("camera", {}).get("fovYDeg") or 60
        q = ["--query", "fov=55"] if float(fov) < 30 else []
        sl.sh([PY, "scripts/ring-judge.py", str(run), slug, str(work / "ring"), "--port", str(port)] + q, sl.CPU, work / "ring.log")
        sl.sh([PY, "scripts/photo-fidelity.py", str(run), slug, str(work / "fid"), "--port", str(port)], sl.CPU, work / "fid.log")
        sl.sh([PY, "scripts/scene-graph-judge.py", str(run), "--slug", slug, "--label", "scratch"], sl.CPU, work / "cov.log")
    finally:
        server.terminate()
    ring = sl.load(work / "ring" / "judge.json") or {}
    fid = sl.load(work / "fid" / "fidelity.json") or {}
    cov = sl.load(ROOT / "scratch" / "sg" / slug / "judge_scratch.json") or {}
    if ring.get("overall") is None or fid.get("frame") is None:
        return {}
    heroes = {}
    for h in fid.get("heroes") or []:
        k = str(h.get("name") or h.get("id") or len(heroes))
        v = h.get("shape")
        if v is not None and h.get("landmark"):
            heroes[k] = max(float(v), heroes.get(k, 0.0))
    return {"ring": ring["overall"], "photo_view": (ring.get("per_view_lifelike") or {}).get("0"),
            "frame": fid["frame"], "frame_shape": fid.get("frame_shape"), "heroes": heroes, "coverage": cov.get("overall")}


def compare(got: dict, base: dict) -> list:
    t = dict(TOL, **{k: base[k] for k in TOL if k in base})
    rows = [("ring score", got["ring"], base["ring"], got["ring"] >= base["ring"] - t["ring_tol"]),
            ("photo fidelity (frame)", got["frame"], base["frame"], got["frame"] >= base["frame"] - t["frame_tol"])]
    if base.get("coverage") is not None and got.get("coverage") is not None:
        rows.append(("coverage", got["coverage"], base["coverage"], got["coverage"] >= base["coverage"] - t["coverage_tol"]))
    for name, b in (base.get("heroes") or {}).items():
        g = (got.get("heroes") or {}).get(name)
        rows.append((f"hero outline: {name}", g, b, g is not None and g >= b * t["hero_ratio"]))
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scene", nargs="?")
    ap.add_argument("--improve", type=int, default=None, help="loop iterations after the build (default: config.yaml)")
    ap.add_argument("--no-lock", action="store_true", help="the caller already holds scratch/gpu.lock")
    ap.add_argument("--judge-only", action="store_true")
    ap.add_argument("--record", action="store_true", help="judge the standing build and write it as the baseline")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    baselines = json.loads(BASELINES.read_text()) if BASELINES.is_file() else {}
    if a.list or not a.scene:
        for k, v in baselines.items():
            print(f"{k}: ring {v.get('ring')}, frame {v.get('frame')}, coverage {v.get('coverage')}, heroes {v.get('heroes')}")
        return 0
    sl = loop_module()
    sample = ROOT / "server" / "samples" / f"{a.scene}.jpg"
    if not sample.is_file():
        sys.exit(f"no sample at {sample}")
    lock = [] if a.no_lock else ["flock", "scratch/gpu.lock"]
    slug = a.scene.lower().replace(" ", "-") + ("" if a.record else "-scratch")
    work = ROOT / "output" / "scratch-test" / slug
    work.mkdir(parents=True, exist_ok=True)
    if a.record:
        got = judge(sl, run_of(sample), slug, a.scene, work, lock)
        if not got:
            sys.exit("the standing build could not be judged (see " + str(work) + ")")
        baselines[a.scene] = dict(got, recorded=time.strftime("%Y-%m-%d"))
        BASELINES.write_text(json.dumps(baselines, indent=1) + "\n")
        print(f"baseline for {a.scene}: {got}")
        return 0
    base = baselines.get(a.scene)
    if not base:
        sys.exit(f"no baseline for {a.scene} in {BASELINES}; --record writes one from the standing build")
    photo = work / f"{a.scene} Scratch.jpg"
    photo.write_bytes(sample.read_bytes() + b"\n")       # same picture, its own run directory
    run = run_of(photo)
    name = f"{a.scene} Scratch"
    loop_slug = name.lower().replace(" ", "-")
    t0 = time.time()
    improve = a.improve
    if improve is None:        # --rerun alone would turn the loop off: name the configured number outright
        import yaml
        improve = int(((yaml.safe_load((ROOT / "server" / "config.yaml").read_text()) or {}).get("improve") or {}).get("iterations") or 0)
    if not a.judge_only:
        cmd = ("source ~/miniconda3/etc/profile.d/conda.sh; conda activate frame; cd server; exec python main.py --log-mode plain run "
               f"{shlex.quote(str(photo))} --output {shlex.quote(str(ROOT / 'output'))} --rerun --no-debug-archive"
               + f" --improve {improve}")
        rc = sl.sh(lock + ["bash", "-c", cmd], dict(sl.ENV, RENDER_GRASS_MAX="60000"), work / "build.log")
        if rc != 0 or not run.is_dir():
            print(f"FAIL: the build did not complete (exit {rc}; {work / 'build.log'})")
            return 2
    got = judge(sl, run, loop_slug, name, work, lock)
    if not got:
        print(f"FAIL: the build could not be judged (see {work})")
        return 2
    rows = compare(got, base)
    ok = all(r[3] for r in rows)
    result = {"scene": a.scene, "run": run.name, "minutes": round((time.time() - t0) / 60.0), "got": got, "baseline": base,
              "checks": [{"check": r[0], "got": r[1], "baseline": r[2], "ok": r[3]} for r in rows], "pass": ok,
              "loop": sl.load(ROOT / "output" / "improve" / loop_slug / "history.json")}
    (work / "result.json").write_text(json.dumps(result, indent=1) + "\n")
    for r in rows:
        print(f"{'ok  ' if r[3] else 'FAIL'} {r[0]}: {r[1]} (baseline {r[2]})")
    print("PASS" if ok else "FAIL", f"{a.scene} from scratch in {result['minutes']} min; {work / 'result.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
