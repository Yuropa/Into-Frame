"""A run's soundscape: the plan, then every sound made, measured, and kept or owned up to.

    make_run(run_dir, out_dir, cache_dir, generator, ...) -> the document, also out_dir/soundscape.json
                                                           with its sounds in out_dir/sounds/*.ogg

Every sound tries seeds in turn until the cuts measure well (cut.py). An impact, splash or crack
that no take gives is synthesised (synth.py). What has neither is listed as missing, with why.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Optional

from . import audio, cut, plan as plan_mod, synth

FILE = "soundscape.json"
LOOP_TAKE_S, SHOT_TAKE_S = 10.0, 5.0


def make_sound(spec: dict, gen, seeds: int, seed0: int, log) -> tuple[list, dict]:
    """(variations, how it went): the source of what was kept, and each take's measurements."""
    tries, kept, keep = [], [], int(spec.get("keep", 1))
    if gen is not None:
        for seed in range(seed0, seed0 + seeds):
            try:
                take = gen.take(spec["prompt"], LOOP_TAKE_S if spec["kind"] == "loop" else SHOT_TAKE_S, seed)
            except Exception as e:  # noqa: BLE001 -- one take lost, not the scene
                tries.append(dict(seed=seed, why=f"{type(e).__name__}: {e}")); continue
            if take is None:
                tries.append(dict(seed=seed, why="no sound in the take")); continue
            if spec["kind"] == "loop":
                x, info = cut.loop(take, pitched=spec.get("pitched", False), lively=spec.get("lively", False),
                                   sparse=spec["role"] == "ambience" and spec.get("pitched", False))
                tries.append(dict(seed=seed, **info))
                if x is not None:
                    kept = [(x, gen.name, seed, info)]
                    break
            else:
                xs, infos = cut.shots(take, spec)
                tries.append(dict(seed=seed, onsets=infos))
                kept += [(x, gen.name, seed, i) for x, i in zip(xs, infos) if x is not None]
                if len(kept) >= keep:
                    break
        kept = kept[:keep]
    if len(kept) < keep and spec["kind"] == "shot" and not kept:
        for k in range(keep):
            x = synth.make(spec, 100 + k)
            if x is not None:
                kept.append((x, "synthesis", 100 + k, dict(seconds=round(len(x) / cut.RATE, 2), centroid_hz=round(cut.centroid(x)))))
    log(f"  {spec['id']}: {len(kept)} kept" + (f" ({kept[0][1]})" if kept else "") + ("" if kept else ": missing"))
    return kept, dict(takes=tries)


def make_run(run_dir: Path, out_dir: Path, cache_dir: Path, gen=None, use_api: bool = True, model_id: str = plan_mod.MODEL, max_usd: float = 0.5,
             seeds: int = 3, seed: int = 0, blocks_file: Optional[Path] = None, log: Callable[[str], None] = print, progress=None) -> dict:
    out_dir = Path(out_dir); (out_dir / "sounds").mkdir(parents=True, exist_ok=True)
    doc = plan_mod.plan(run_dir, cache_dir, use_api, model_id, max_usd, blocks_file, log)
    log(f"Soundscape: {len(doc['sounds'])} sound(s) planned by {doc['planned_by']}" + (f"; notes: {'; '.join(doc['notes'])}" if doc["notes"] else ""))
    for q, spec in enumerate(doc["sounds"]):
        kept, how = make_sound(spec, gen, seeds, seed, log)
        files = []
        for k, (x, source, sd, info) in enumerate(kept):
            # a hit or a thing in the world is a point: one channel. Only the bed round the listener is stereo.
            if spec["role"] != "ambience":
                x = cut.mono(x)
            f = audio.write(out_dir / "sounds" / f"{spec['id']}_{k}.ogg", x)
            files.append(dict(file=f.name, bytes=f.stat().st_size, source=source, seed=sd, measured=info))
        spec["files"], spec["made"] = files, how
        spec["missing"] = None if files else "nothing that measured as it should" + ("" if gen else " (no audio model)")
        if progress:
            progress((q + 1) / len(doc["sounds"]))
    keep = {f["file"] for s in doc["sounds"] for f in s["files"]}
    for old in (out_dir / "sounds").glob("*.ogg"):
        if old.name not in keep:
            old.unlink()
    by = {}
    for s in doc["sounds"]:
        src = s["files"][0]["source"] if s["files"] else "missing"
        by[src] = by.get(src, 0) + 1
    doc["summary"] = dict(sounds=len(doc["sounds"]), by_source=by, files=len(keep), bytes=sum(f["bytes"] for s in doc["sounds"] for f in s["files"]),
                          missing=[s["id"] for s in doc["sounds"] if not s["files"]], agent_usd=doc["agent"]["usd"], takes_made=getattr(gen, "made", 0))
    (out_dir / FILE).write_text(json.dumps(doc, indent=1, ensure_ascii=False))
    return doc
