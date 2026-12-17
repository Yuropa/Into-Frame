"""The probe loop: a question -> a shot -> a clip -> a measurement -> a fit -> a look -> the block.

    run_probe     one probe on one object: plan the shot, generate the clip (cached by what was
                  asked), measure it, work out what it would change, let the agent look at frames
                  and decide (accept / retry with its prompt once / reject)
    apply         put an accepted result's changes on the block, each with src "probe:<id>",
                  and redo what follows from them by scaling
    probe_run     a whole run: blocks (priors + agent), then the agent's questions (or the default
                  probe for a kind), most-instanced objects first

A result is kept whether or not it changed anything: {"id", "key", "probe", "question",
"prompt", "clip", "sheet", "reading", "updates", "review", "accepted", "applied": [...]}.
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from physics import blocks as blocks_mod
from physics.probes import agent as agent_mod
from physics.probes import library, measure

# hard limits on what a clip may set, whatever it shows
BOUNDS = {("restitution",): (0.0, 0.95), ("friction", "static"): (0.02, 1.5), ("friction", "dynamic"): (0.01, 1.5), ("wind", "cd"): (0.05, 2.5),
          ("skeleton", "max_deflection_deg"): (1.0, 150.0), ("buoyancy", "heave_hz"): (0.02, 5.0),
          ("failure", "snap_share"): (0.0, 1.0), ("failure", "snap_at"): (0.1, 0.75), ("failure", "lean_deg"): (3.0, 120.0)}


def probe_id(key: str, probe: str, prompt: str, seed: int) -> str:
    return f"{probe}:{hashlib.sha256(json.dumps([key, probe, prompt, seed]).encode()).hexdigest()[:10]}"


def run_probe(probe: library.Probe, block: dict, ctx: dict, clips, out_dir: Path, seed: int = 0, question: Optional[str] = None,
              cache_dir: Optional[Path] = None, use_api: bool = True, max_retries: int = 1, log: Callable[[str], None] = print) -> dict:
    """One probe on one object. `clips` is a ClipMaker (or None: plan only, nothing generated)."""
    from PIL import Image
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    plan = probe.plan(block, ctx)
    prompt = plan["prompt"]
    result: dict = dict(key=block["key"], probe=probe.name, question=question or probe.question, meta=plan.get("meta") or {}, attempts=[])
    Image.fromarray(plan["shot"]["image"]).save(out_dir / f"{probe.name}_first.png")
    if clips is None:
        result.update(id=probe_id(block["key"], probe.name, prompt, seed), prompt=prompt, reading=dict(ok=False, why="no video generated"), updates=[],
                      review=None, accepted=False, applied=[])
        return result
    for attempt in range(max_retries + 1):
        pid = probe_id(block["key"], probe.name, prompt, seed + attempt)
        video = clips.make(plan["shot"]["image"], prompt + library.TAIL, seed=seed + attempt, negative=library.NEGATIVE)
        local = out_dir / f"{probe.name}_{attempt}.mp4"
        shutil.copyfile(video, local)
        try:
            reading = probe.read(block, plan, local, ctx)
        except Exception as exc:  # noqa: BLE001 -- a clip that cannot be read is a rejected clip
            reading = dict(ok=False, why=f"the measurement failed ({type(exc).__name__}: {str(exc)[:120]})")
        updates = probe.updates(block, reading, ctx) if reading.get("ok") else []
        frames = measure.decode(local, plan["shot"]["size"])
        sheet = measure.contact_sheet(frames, ctx["fps"])
        sheet.save(out_dir / f"{probe.name}_{attempt}.jpg", quality=85)
        rec = dict(id=pid, prompt=prompt, clip=local.name, sheet=f"{probe.name}_{attempt}.jpg", seconds=len(frames) / ctx["fps"],
                   reading={k: v for k, v in reading.items() if k != "track"}, updates=updates, probe=probe.name, question=result["question"])
        try:
            rv = agent_mod.review(block, rec, sheet, cache_dir, no_api=not use_api) if use_api else agent_mod.by_rule(rec)
        except Exception as exc:  # noqa: BLE001
            rv = agent_mod.by_rule(rec); rv["reply"]["note"] += f" (agent unavailable: {type(exc).__name__})"
        rec["review"] = rv
        result["attempts"].append(rec)
        d = rv["reply"]
        if d.get("decision") not in ("accept", "retry", "reject"):  # a malformed reply decides nothing
            d["decision"] = "reject"
            d["note"] = f"(reply had no valid decision) {d.get('note') or ''}"
        log(f"  {block['key']} {probe.name} #{attempt}: reading ok={reading.get('ok')} ({reading.get('why') or ''}) -> {d['decision']} by {rv['by']}: {str(d.get('note'))[:140]}")
        if d["decision"] == "retry" and attempt < max_retries and str(d.get("retry_prompt") or "").strip():
            prompt = str(d["retry_prompt"]).strip()
            continue
        break
    last = result["attempts"][-1]
    result.update({k: last[k] for k in ("id", "prompt", "clip", "sheet", "reading", "updates", "review")})
    result["accepted"] = last["review"]["reply"]["decision"] == "accept"
    result["applied"] = []
    return result


def _get(block: dict, path: list):
    o = block
    for p in path:
        if not isinstance(o, dict) or p not in o:
            return None
        o = o[p]
    return o


def _set(block: dict, path: list, value) -> None:
    o = block
    for p in path[:-1]:
        o = o.setdefault(p, {})
    o[path[-1]] = value


def apply(block: dict, result: dict) -> list[dict]:
    """An accepted result's changes onto the block. An update lands when the review trusts its
    kind, it is inside the hard bounds, and its confidence is at least the present value's
    (a prior or a scaling always gives way to a reading; an agent's number gives way to a
    reading of equal confidence). A bound ("min" / "max") moves the value only if it breaks it.
    Returns what was applied, with the value it replaced."""
    applied = []
    reply = ((result.get("review") or {}).get("reply")) or {}
    for u in result.get("updates") or []:
        if u.get("apply") is False or not agent_mod.allowed(u, reply):
            continue
        path = list(u["path"]); value = u["value"]
        lim = BOUNDS.get(tuple(path))
        if lim and isinstance(value, (int, float)) and not lim[0] <= value <= lim[1]:
            continue
        cur = _get(block, path)
        cur_v = cur.get("v") if isinstance(cur, dict) else None
        cur_conf = float(cur.get("conf", 0.0)) if isinstance(cur, dict) else 0.0
        cur_src = str(cur.get("src", "")) if isinstance(cur, dict) else ""
        if u.get("bound") == "min" and isinstance(cur_v, (int, float)) and cur_v >= value:
            continue
        if u.get("bound") == "max" and isinstance(cur_v, (int, float)) and cur_v <= value:
            continue
        if cur is not None and cur_src.split(":")[0] not in ("prior", "scaling") and u["conf"] < cur_conf:
            continue
        _set(block, path, blocks_mod.V(value, f"probe:{result['id']}", u["conf"], u.get("unit", ""), f"[{u['kind']}] {u.get('note', '')}"))
        applied.append(dict(path=".".join(path), was=cur_v, now=blocks_mod._round(value), kind=u["kind"]))
    if applied:
        block.setdefault("probes", []).append(result["id"])
        if path_touches(applied, "friction.static"):
            s, d = block["friction"]["static"], block["friction"]["dynamic"]
            if float(d["v"]) > float(s["v"]):
                block["friction"]["dynamic"] = blocks_mod.V(0.8 * float(s["v"]), "scaling", 0.3, note="kept under the static value a probe set")
        if path_touches(applied, "wind.cd"):
            for k in ("terminal_ms", "slides_at_ms", "tips_at_ms"):
                block["wind"].pop(k, None)
        if path_touches(applied, "failure.snap_at"):
            # the same top, cut elsewhere: a crown tapers (the square), a soft stem's leaves do not
            f = block["failure"]; was = next(a["was"] for a in applied if a["path"] == "failure.snap_at")
            if isinstance(was, (int, float)) and "piece_mass_kg" in f and f["piece_mass_kg"]["src"] == "llm":
                p = f["piece_mass_kg"]
                m = float(p["v"]) * ((1 - float(f["snap_at"]["v"])) / max(1 - was, 0.05)) ** (2 if blocks_mod.woody(block) else 1)
                f["piece_mass_kg"] = blocks_mod.V(min(m, float(block["mass_kg"]["v"])), "llm", min(p["conf"], 0.4), "kg",
                                                  f"the agent's {p['v']:g} kg, moved to the break a clip showed")
        blocks_mod.fill_derived(block)
        sk = block.get("skeleton")
        if sk and path_touches(applied, "skeleton.max_deflection_deg") and sk.get("joints"):
            total = float(sk["max_deflection_deg"]["v"]); n = len(sk["joints"])
            for i, j in enumerate(sk["joints"]):
                if sk["archetype"] == "cantilever":
                    j["limit_deg"] = round(total / n * (1.0 + i / max(n - 1, 1)) / 1.5, 2)
                else:
                    j["limit_deg"] = round(total, 2)
    result["applied"] = applied
    return applied


def combine_results(probe: library.Probe, block: dict, results: list[dict], ctx: dict) -> dict:
    """The seeds of one question as one result `apply` can take. `combine` has already dropped
    whatever a clip's own review does not trust, so nothing passes here that a single clip could not."""
    ups = probe.combine(block, [r for r in results if r["accepted"]], ctx)
    ids = sorted(r["id"] for r in results if r["accepted"])
    return dict(id=f"{probe.name}:{hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:10]}", key=block["key"], probe=probe.name, clips=ids, updates=ups,
                review=dict(by="the clips' own reviews", reply=dict(decision="accept" if ups else "reject", same_object=True, answers_question=True,
                                                                  trust=dict(ratio=True, angle=True, timing=False))))


def path_touches(applied: list[dict], path: str) -> bool:
    return any(a["path"] == path for a in applied)


def context_for(block: dict, run_dir: Path, fps: float, time_scale: Optional[float] = None) -> Optional[dict]:
    """The asset's render for a probe's first frame (None when the model file is missing)."""
    from pipeline.dynamics import clip as clip_mod
    f = block.get("file")
    if not f:
        return None
    path = Path(run_dir) / f
    if not path.is_file():
        hits = sorted(Path(run_dir).glob(f"*/{Path(f).name}"))
        if not hits:
            return None
        path = hits[-1]
    floating = block["kind"] == "floating"
    render = clip_mod.render_asset(path, floating=floating)
    ext_y = float(render["height_units"]) or 1.0
    ref = float(block["size_m"][1]) / ext_y
    return dict(render=render, ref_scale=ref, fps=fps, time_scale=time_scale, path=str(path))


def probe_run(run_dir: Path, out_dir: Path, cache_dir: Path, clips, only=None, probes=None, max_objects: int = 3, use_api: bool = True,
              seeds=(0,), time_scale: Optional[float] = None, max_usd: Optional[float] = None, log: Callable[[str], None] = print) -> dict:
    """Blocks for the run, then probes on the objects that move. Writes physics_objects.json
    (blocks with probe values in) and probes.json (every result) to `out_dir`."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    doc = blocks_mod.build_run(run_dir, out_dir, cache_dir, use_api=use_api, log=log)
    objs = doc["objects"]
    heads: dict[str, dict] = {}
    for key, b in objs.items():
        if b["kind"] == "static" or "mass_kg" not in b or not b.get("file"):
            continue
        if only and key not in only and b["base"] not in only:
            continue
        h = heads.get(b["base"])
        if h is None or len(key) < len(h["key"]):
            heads[b["base"]] = b
    order = sorted(heads.values(), key=lambda b: -(sum(o.get("instances", 0) for o in objs.values() if o["base"] == b["base"]) + (1000 if b.get("questions") else 0)))
    results = []
    combined = []
    spent = float((doc.get("agent") or {}).get("usd") or 0.0) if not (doc.get("agent") or {}).get("cached") else 0.0
    fps = float(getattr(clips, "fps", 24.0))
    for b in order[:max_objects]:
        ctx = context_for(b, run_dir, fps, time_scale)
        if ctx is None:
            log(f"  {b['key']}: no model file, skipped")
            continue
        asked = [(q["probe"], q.get("ask")) for q in (b.get("questions") or []) if q.get("probe") in library.PROBES]
        if probes:
            asked = [(p, None) for p in probes]
        if not asked:
            asked = [(p, None) for p in library.DEFAULT_BY_KIND.get(b["kind"], [])]
        for name, ask in asked:
            p = library.PROBES[name]
            if not p.applies(b) and not probes:
                continue
            mine = []
            for seed in seeds:
                if max_usd is not None and spent + 0.04 > max_usd:       # a clip and its retry
                    log(f"  {b['key']} {name}: stopped at seed {seed}, ${spent:.2f} of ${max_usd:.2f} spent")
                    break
                # a retry runs on seed + 1: seeds read together must not share clips, and keep theirs apart on disk
                ctx["seed"] = seed
                where = out_dir / b["key"] / f"seed{seed}" if p.combine and len(seeds) > 1 else out_dir / b["key"]
                r = run_probe(p, b, ctx, clips, where, seed=seed * 100 if p.combine else seed, question=ask, cache_dir=cache_dir, use_api=use_api, log=log)
                spent += sum(float((t.get("review") or {}).get("usd") or 0.0) for t in r["attempts"] if not (t.get("review") or {}).get("cached"))
                mine.append(r)
                if r["accepted"] and not p.combine:
                    for key, o in objs.items():                    # every variant of the model takes the reading
                        if o["base"] == b["base"]:
                            got = apply(o, json.loads(json.dumps(r))) if key != b["key"] else apply(o, r)
                results.append(r)
            if p.combine and mine:
                c = combine_results(p, b, mine, ctx)
                for key, o in objs.items():
                    if o["base"] == b["base"]:
                        got = apply(o, json.loads(json.dumps(c))) if key != b["key"] else apply(o, c)
                combined.append(c)
                log(f"  {b['key']} {name}: {sum(r['accepted'] for r in mine)} of {len(mine)} seeds accepted; applied {c['applied']}")
    doc["probes"] = results
    doc["combined"] = combined
    doc["spent_usd"] = round(spent, 4)
    doc["summary"] = blocks_mod.summary(objs, doc.get("agent"))
    doc["summary"]["probes"] = dict(run=len(results), accepted=sum(r["accepted"] for r in results),
                                    changed=sum(bool(r["applied"]) for r in results) + sum(bool(c.get("applied")) for c in combined), time_scale=time_scale)
    (out_dir / "physics_objects.json").write_text(json.dumps(blocks_mod.strip_tracks(doc), indent=1))
    (out_dir / "probes.json").write_text(json.dumps(blocks_mod.strip_tracks(results), indent=1))
    return doc
