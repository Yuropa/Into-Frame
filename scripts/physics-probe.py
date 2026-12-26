#!/usr/bin/env python3
"""Physics probes (server/physics/probes): generate a clip of a physical question and measure it.

    scripts/physics-probe.py calibrate --out scratch/phys2/calibration [--seeds 0 1 2 3] [--frames 97]
    scripts/physics-probe.py blocks output/<run> --out scratch/phys2/<name> [--no-api]
    scripts/physics-probe.py run output/<run> --out scratch/phys2/<name> [--only KEY ...] [--probes sway_steady ...]
                             [--max-objects 3] [--no-api] [--seeds 0]
    scripts/physics-probe.py graft <bundle>/physics.json <physics_objects.json> --out <new physics.json> [--section failure]
    scripts/physics-probe.py sweep output/<run> --only KEY ... --out scratch/windsweep/<name> [--seeds 0 1] [--ladder 2 5 9 14 20]
                             [--anchor] [--no-api] [--max-usd 3] [--spend-log scratch/windsweep/spend.jsonl] [--sheets scratch/windsweep]
    scripts/physics-probe.py sweep output/<run> --ramp --only KEY ... --out scratch/omni/ramp [--seeds 0 1] [--clip-seconds 10]
                             [--ramp-styles words numbers | --takes 0:words 1:numbers] [--anchor [--anchor-seed 0]] [--render-from scratch/omni/final] ...
    scripts/physics-probe.py list

calibrate   reference objects with known physics (a dropped ball, a pendulum): does the clip keep time?
blocks      the physics block of every built object of a run (priors + one agent call), no video
run         blocks, then for the objects that move the agent poses questions, probes answer them with
            clips, and the answers go into the blocks (physics_objects.json)
sweep       the wind ladder (probes/sweep.py) on named plants, from the run's own Physics Blocks (no agent call
            for the blocks): physics_objects.json with the curve applied, sweep.json with every rung.
            --ramp: one clip per take in a wind rising from calm to a gale (probes/ramp.py), its time read as wind
            speed and binned into rungs for the same fit; a take per seed, the styles taken in turn
graft       a copy of a bundle's physics.json with one section of its blocks taken from newer ones
Video needs the GPU: run under `flock scratch/gpu.lock`. The run directory is only read.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))


def _device(name):
    if not name:
        return None
    import torch
    return torch.device(name)


def clip_maker(a):
    from physics.probes.clips import ClipMaker
    return ClipMaker(ROOT / "cache" / "physics_probes", ROOT / "cache" / "physics_probes" / "tmp", frames=a.frames, steps=a.steps,
                     video_model=a.video_model, device=_device(getattr(a, "device", None)), video_usd=getattr(a, "video_usd", 0.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate"); c.add_argument("--out", required=True); c.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3])
    c.add_argument("--cases", nargs="*")
    b = sub.add_parser("blocks"); b.add_argument("run"); b.add_argument("--out", required=True); b.add_argument("--no-api", action="store_true")
    r = sub.add_parser("run"); r.add_argument("run"); r.add_argument("--out", required=True); r.add_argument("--only", nargs="*")
    r.add_argument("--probes", nargs="*"); r.add_argument("--max-objects", type=int, default=3); r.add_argument("--no-api", action="store_true")
    r.add_argument("--seeds", nargs="*", type=int, default=None, help="default: each probe's own count")
    r.add_argument("--no-video", action="store_true"); r.add_argument("--no-clock", action="store_true", help="no ball let go beside the object")
    r.add_argument("--max-usd", type=float, default=None, help="stop asking for clips when the reviews (and the blocks' call) have cost this much")
    g = sub.add_parser("graft"); g.add_argument("bundle_physics"); g.add_argument("objects"); g.add_argument("--out", required=True)
    g.add_argument("--section", nargs="*", default=["failure"], help="block sections to take (failure mass_kg buoyancy skeleton material acoustic ...)")
    g.add_argument("--probe-only", action="store_true", help="take only values a clip set; everything else stays as the bundle has it")
    sw = sub.add_parser("sweep"); sw.add_argument("run"); sw.add_argument("--out", required=True); sw.add_argument("--only", nargs="+", required=True)
    sw.add_argument("--seeds", nargs="*", type=int, default=[0, 1]); sw.add_argument("--ladder", nargs="*", type=float, default=None)
    sw.add_argument("--no-api", action="store_true"); sw.add_argument("--max-usd", type=float, default=None)
    sw.add_argument("--spend-log", default=None); sw.add_argument("--sheets", default=None, help="also write sheet_<key>.jpg here")
    sw.add_argument("--blocks", default=None, help="physics_objects.json to start from (default: the run's Physics Blocks)")
    sw.add_argument("--no-video", action="store_true"); sw.add_argument("--style", default="plain", choices=["plain", "visible", "words"])
    sw.add_argument("--anchor", action="store_true", help="start the ladder from the last frame of a calm clip made from the render (the model's own drawing)")
    sw.add_argument("--cache-only", action="store_true", help="read clips already made; a missing one is an unread rung, the model never starts")
    sw.add_argument("--ramp", action="store_true", help="one clip per take in a wind rising from calm to a gale (probes/ramp.py)")
    sw.add_argument("--clip-seconds", type=int, default=None, help="the ramp clip's length (default 10); the calm anchor clip keeps the maker's own")
    sw.add_argument("--ramp-styles", nargs="+", default=None, choices=["words", "numbers"], help="the schedule named in words or in speeds, per take in turn")
    sw.add_argument("--takes", nargs="+", default=None, help="--ramp: the takes as seed:style (e.g. 0:words 1:numbers 2:numbers), in place of --seeds and --ramp-styles")
    sw.add_argument("--anchor-seed", type=int, default=None, help="--ramp --anchor: the seed of the calm clip the first frame comes from (default the first take's)")
    sw.add_argument("--render-from", default=None, help="a sweep's out dir: take <dir>/<key>/render.npz as the first frame where --out has none")
    sub.add_parser("list")
    dl = sub.add_parser("download", help="fetch a video backend's weights with the pipeline's own mechanism"); dl.add_argument("--video-model", default="wan22_5b")
    for p in (c, r, sw):
        p.add_argument("--frames", type=int, default=97); p.add_argument("--steps", type=int, default=30)
        p.add_argument("--video-model", default="ltx2", choices=["ltx2", "wan22_5b", "cogvideox_5b", "cosmos2_5_2b", "gemini_omni"])
        p.add_argument("--video-usd", type=float, default=0.0, help="gemini_omni (paid): the most its clips may cost in total (cache/video_api/gemini_omni/spend.jsonl)")
        p.add_argument("--device", default=None, help="e.g. cuda:1 (physical index; default: the card with the most free memory)")
    a = ap.parse_args()
    if a.cmd == "download":
        from pipeline.pipeline import Pipeline
        from pipeline.video_generation.wan22_client import model_names_for
        for m in model_names_for(a.video_model):
            print("fetching", m, flush=True)
            print(" ->", Pipeline.fetch_model(m), flush=True)
        return 0
    if a.cmd == "list":
        from physics.probes import library
        for name, p in library.PROBES.items():
            print(f"{name:14s} {p.question}")
        return 0
    if a.cmd == "graft":
        from physics import blocks
        doc = json.loads(Path(a.bundle_physics).read_text()); objs = json.loads(Path(a.objects).read_text())["objects"]; done = []
        for sec in a.section:
            doc, d = blocks.graft(doc, objs, sec, probe_only=a.probe_only)
            done += [k for k in d if k not in done]
        bad = {k: blocks.validate(doc["objects"][k]) for k in done if blocks.validate(doc["objects"][k])}
        if bad:
            print("not written:", json.dumps(bad, indent=1))
            return 1
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(doc, separators=(",", ":")))
        print(f"{' '.join(a.section)} on {len(done)} of {len(doc['objects'])} objects -> {a.out}")
        return 0
    if a.cmd == "calibrate":
        from physics.probes import calibrate
        cases = [x for x in calibrate.CASES if not a.cases or x["name"] in a.cases]
        clips = clip_maker(a)
        try:
            doc = calibrate.run(Path(a.out), clips, seeds=tuple(a.seeds), cases=cases)
        finally:
            clips.close()
            (Path(a.out) / "clip_stats.json").write_text(json.dumps(dict(video_model=a.video_model, clips=clips.stats), indent=1))
        print(json.dumps(doc["summary"], indent=1))
        return 0
    from physics import blocks
    if a.cmd == "sweep":
        return sweep_cmd(a)
    if a.cmd == "blocks":
        doc = blocks.build_run(Path(a.run), Path(a.out), ROOT / "cache" / "physics_blocks", use_api=not a.no_api)
        print(json.dumps(doc["summary"], indent=1))
        return 0
    from physics.probes import base
    clips = None if a.no_video else clip_maker(a)
    try:
        doc = base.probe_run(Path(a.run), Path(a.out), ROOT / "cache" / "physics_blocks", clips, only=a.only, probes=a.probes,
                             max_objects=a.max_objects, use_api=not a.no_api, seeds=tuple(a.seeds) if a.seeds else None, max_usd=a.max_usd,
                             clock=not a.no_clock)
    finally:
        if clips is not None:
            clips.close()
            Path(a.out).mkdir(parents=True, exist_ok=True)
            (Path(a.out) / "clip_stats.json").write_text(json.dumps(dict(video_model=a.video_model, clips=clips.stats), indent=1))
    print(json.dumps(doc["summary"], indent=1))
    return 0


def sweep_cmd(a):
    import numpy as np
    from PIL import Image
    from physics import blocks
    from physics.probes import base, sweep
    run = Path(a.run)
    src = Path(a.blocks) if a.blocks else run / "Physics Blocks" / "physics_objects.json"
    doc = json.loads(src.read_text())
    objs = doc["objects"]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    clips = None if a.no_video else clip_maker(a)
    if clips is not None:
        clips.cache_only = a.cache_only
    fps = float(getattr(clips, "fps", 24.0))
    results, spent = [], 0.0
    try:
        for key in a.only:
            b = objs.get(key)
            if b is None or b.get("kind") != "skeleton" or not blocks.is_plant(b):
                print(f"{key}: not a rooted plant in {src}, skipped"); continue
            ctx = base.context_for(b, run, fps)
            if ctx is None:
                print(f"{key}: no model file, skipped"); continue
            ctx["sweep_style"] = a.style
            given = [out / key / "render.npz"] + ([Path(a.render_from) / key / "render.npz"] if a.render_from else [])
            have = next((g for g in given if g.is_file()), None)
            if have is not None:                             # the first frame the clips were made from
                ctx["sweep_render"] = sweep.load_render(have)
                print(f"{key}: first frame from {have}")
            common = dict(cache_dir=ROOT / "cache" / "physics_blocks", use_api=not a.no_api, spend_log=Path(a.spend_log) if a.spend_log else None,
                          max_usd=a.max_usd, spent=spent, anchor=a.anchor)
            if a.ramp:
                from physics.probes import ramp
                tk = [(int(x.split(":")[0]), x.split(":")[1]) for x in a.takes] if a.takes else None
                r = ramp.run(b, ctx, clips, out / key, seeds=tuple(a.seeds), styles=tuple(a.ramp_styles or ramp.STYLES),
                             seconds=int(a.clip_seconds or ramp.SECONDS), takes=tk, anchor_seed=a.anchor_seed, **common)
            else:
                r = sweep.run(b, ctx, clips, out / key, seeds=tuple(a.seeds), ladder=tuple(a.ladder) if a.ladder else sweep.LADDER, **common)
            spent += float(r.get("usd") or 0.0)
            before = json.loads(json.dumps(b))
            if r["accepted"]:
                for k2, o in objs.items():
                    if o.get("base", k2) == b.get("base", key):
                        base.apply(o, json.loads(json.dumps(r))) if k2 != key else base.apply(o, r)
            r["before"] = {p: (before.get("skeleton") or {}).get(p) for p in ("max_deflection_deg", "crown_over_trunk", "damping_ratio", "wind_curve")}
            results.append(r)
            if a.sheets:
                ims = [Image.open(out / key / s["sheet"]) for s in r["seeds"]]
                W = max(i.width for i in ims); H = sum(i.height for i in ims) + 22 * len(ims)
                sheet = Image.new("RGB", (W, H), (255, 255, 255))
                from PIL import ImageDraw
                d = ImageDraw.Draw(sheet); y = 0
                for s, im in zip(r["seeds"], ims):
                    d.text((6, y + 5), f"{key}  seed {s['seed']}{' ' + s['style'] if s.get('style') else ''}  ({getattr(clips, 'video_model', 'no video')}): own check "
                           f"{'ok' if s['validity']['ok'] else s['validity']['why']}; review {s['review']['reply'].get('decision')}", fill=(0, 0, 0))
                    sheet.paste(im, (0, y + 22)); y += im.height + 22
                Path(a.sheets).mkdir(parents=True, exist_ok=True)
                sheet.save(Path(a.sheets) / f"sheet_{key}.jpg", quality=85)
    finally:
        if clips is not None:
            clips.close()
            (out / "clip_stats.json").write_text(json.dumps(dict(video_model=a.video_model, clips=clips.stats), indent=1))
    bad = {k: blocks.validate(objs[k]) for k in a.only if k in objs and blocks.validate(objs[k])}
    doc["sweeps"] = [r["id"] for r in results]
    (out / "physics_objects.json").write_text(json.dumps(blocks.strip_tracks(doc), indent=1))
    (out / ("ramp.json" if a.ramp else "sweep.json")).write_text(json.dumps(blocks.strip_tracks(results), indent=1, default=str))
    for r in results:
        f = r["fit"]
        print(f"{r['key']}: {'ACCEPTED' if r['accepted'] else 'rejected'} {f.get('why') or ''} lean {f.get('lean_deg')} n {f.get('n')} "
              f"conf {f.get('conf')} applied {r.get('applied')}")
    print(f"reviews ${spent:.3f}" + (f"; invalid blocks {bad}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
