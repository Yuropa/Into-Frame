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
          ("failure", "snap_share"): (0.0, 1.0), ("failure", "snap_at"): (0.1, 0.75), ("failure", "lean_deg"): (3.0, 120.0),
          ("skeleton", "damping_ratio"): (0.005, 0.9), ("buoyancy", "damping_ratio"): (0.02, 0.9), ("skeleton", "freq_hz"): (0.02, 20.0),
          ("skeleton", "bend_exponent"): (0.6, 3.2), ("skeleton", "crown_over_trunk"): (1.05, 4.0)}
# a reading may move a number this far from what the block held, and no further (a factor): a
# clip that says a boat weighs a hundredth of its estimate is a broken clip, not a discovery
RELATIVE = {("mass_kg",): 5.0, ("buoyancy", "draft_m"): 5.0, ("buoyancy", "waterline_area_m2"): 3.0, ("skeleton", "freq_hz"): 3.0, ("buoyancy", "heave_hz"): 3.0}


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
        video = clips.make(plan["shot"]["image"], prompt + library.TAIL, seed=seed + attempt, negative=library.NEGATIVE,
                           **({"seconds": plan["seconds"]} if plan.get("seconds") else {}))
        local = out_dir / f"{probe.name}_{attempt}.mp4"
        shutil.copyfile(video, local)
        try:
            reading = probe.read(block, plan, local, ctx)
        except Exception as exc:  # noqa: BLE001 -- a clip that cannot be read is a rejected clip
            reading = dict(ok=False, why=f"the measurement failed ({type(exc).__name__}: {str(exc)[:120]})")
        updates = probe.updates(block, reading, ctx) if reading.get("ok") else []
        frames = measure.decode(local, plan["shot"]["size"])
        sheet = measure.contact_sheet(frames, ctx["fps"])
        if probe.sheet_extra is not None:
            try:
                extra = probe.sheet_extra(reading, local, sheet.size)
                both = Image.new("RGB", (sheet.width, sheet.height + extra.height), (255, 255, 255))
                both.paste(sheet, (0, 0)); both.paste(extra.resize((sheet.width, extra.height)), (0, sheet.height))
                sheet = both
            except Exception as exc:  # noqa: BLE001
                log(f"  {block['key']} {probe.name}: no extra sheet ({type(exc).__name__}: {exc})")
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
        if d["decision"] == "retry" and attempt < max_retries and (str(d.get("retry_prompt") or "").strip() or not probe.retry_rewords):
            if probe.retry_rewords:
                prompt = str(d["retry_prompt"]).strip()
            continue                                   # else the same words on the next seed
        break
    last = result["attempts"][-1]
    result.update({k: last[k] for k in ("id", "prompt", "clip", "sheet", "reading", "updates", "review")})
    result["accepted"] = last["review"]["reply"]["decision"] == "accept"
    # a reading from the soundtrack alone is not held back by what the picture showed (agent.audio_allowed)
    result["audio_only"] = not result["accepted"] and any(u.get("source") == "audio" and agent_mod.allowed(u, last["review"]["reply"]) for u in last["updates"] or [])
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
        if u.get("per_size") and u.get("ref_size_y") and isinstance(value, (int, float)):
            # read on the head model: a variant of another size takes it scaled (a mass with the volume)
            value = float(value) * (float(block["size_m"][1]) / float(u["ref_size_y"])) ** float(u["per_size"])
        lim = BOUNDS.get(tuple(path))
        if lim and isinstance(value, (int, float)) and not lim[0] <= value <= lim[1]:
            continue
        cur = _get(block, path)
        cur_v = cur.get("v") if isinstance(cur, dict) else None
        rel = RELATIVE.get(tuple(path))
        if rel and isinstance(cur_v, (int, float)) and cur_v > 0 and isinstance(value, (int, float)) and u.get("bound") is None \
                and not 1.0 / rel <= float(value) / float(cur_v) <= rel:
            continue
        cur_conf = float(cur.get("conf", 0.0)) if isinstance(cur, dict) else 0.0
        cur_src = str(cur.get("src", "")) if isinstance(cur, dict) else ""
        if u.get("bound") == "min" and isinstance(cur_v, (int, float)) and cur_v >= value:
            continue
        if u.get("bound") == "max" and isinstance(cur_v, (int, float)) and cur_v <= value:
            continue
        conf = agent_mod.conf_for(u, reply)
        if cur is not None and cur_src.split(":")[0] not in ("prior", "scaling") and conf < cur_conf:
            continue
        note = f"[{u['kind']}] {u.get('note', '')}" + (" (heard; the picture was not accepted)" if conf < float(u.get("conf", 0.0)) else "")
        _set(block, path, blocks_mod.V(value, f"probe:{result['id']}", conf, u.get("unit", ""), note))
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
        if path_touches(applied, "mass_kg"):
            vol = block.get("volume_m3")
            if isinstance(vol, dict) and vol.get("v"):
                block["density_kg_m3"] = blocks_mod.V(float(block["mass_kg"]["v"]) / max(float(vol["v"]), 1e-9), "scaling", 0.4, "kg/m3", "the mass a clip gave over the model's volume")
            for k in ("terminal_ms", "slides_at_ms", "tips_at_ms"):       # what follows from the mass is worked out again
                w = block.get("wind") or {}
                if k in w and not str(w[k].get("src", "")).startswith("probe"):
                    w.pop(k)
        blocks_mod.fill_derived(block)
        sk = block.get("skeleton")
        if sk and any(path_touches(applied, p) for p in ("skeleton.freq_hz", "skeleton.damping_ratio", "skeleton.bend_exponent", "mass_kg")):
            blocks_mod.retune_skeleton(block)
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


def wanted(b: dict, probes=None) -> list[tuple[str, Optional[str]]]:
    """The probes to run on one object: the agent's questions first, then what its kind always
    gets (library.DEFAULT_BY_KIND), each once; `probes` (a list of names) keeps only those."""
    asked = [(q["probe"], q.get("ask")) for q in (b.get("questions") or []) if q.get("probe") in library.PROBES]
    for name in library.DEFAULT_BY_KIND.get(b["kind"], []):
        if name not in [n for n, _ in asked]:
            asked.append((name, None))
    if probes:
        asked = [(n, a) for n, a in asked if n in probes] + [(n, None) for n in probes if n not in [x for x, _ in asked]]
    out = []
    for name, ask in asked:
        p = library.PROBES[name]
        if not p.applies(b):
            continue
        if (name == "gale_failure" or p.plants_only) and not blocks_mod.is_plant(b):
            continue
        out.append((name, ask))
    return out


def probe_run(run_dir: Path, out_dir: Path, cache_dir: Path, clips, only=None, probes=None, max_objects: int = 3, use_api: bool = True,
              seeds=None, time_scale: Optional[float] = None, max_usd: Optional[float] = None, clock: bool = True,
              log: Callable[[str], None] = print) -> dict:
    """Blocks for the run, then probes on the objects that matter most. Writes physics_objects.json
    (blocks with probe values in) and probes.json (every result) to `out_dir`.

    Which objects: those the agent posed questions about first, then by how many copies the scene
    holds, never by name. `seeds`: the seeds for every probe (default: as many as each probe asks,
    library.Probe.seeds). `max_usd`: the reviews' spend cap."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    doc = blocks_mod.build_run(run_dir, out_dir, cache_dir, use_api=use_api, log=log)
    objs = doc["objects"]
    heads: dict[str, dict] = {}
    for key, b in objs.items():
        if not b.get("file") or b.get("scene_kind") in blocks_mod.SKIP_KINDS or b.get("scene_kind") == "card":
            continue
        if b["kind"] != "static" and "mass_kg" not in b:
            continue
        if only and key not in only and b["base"] not in only:
            continue
        if not wanted(b, probes):
            continue
        h = heads.get(b["base"])
        if h is None or len(key) < len(h["key"]):
            heads[b["base"]] = b
    count = {base: sum(o.get("instances", 0) for o in objs.values() if o["base"] == base) for base in heads}
    order = sorted(heads.values(), key=lambda b: (-(1 if b.get("questions") else 0), b["kind"] == "static", -count[b["base"]]))
    results = []
    combined = []
    spent = float((doc.get("agent") or {}).get("usd") or 0.0) if not (doc.get("agent") or {}).get("cached") else 0.0
    fps = float(getattr(clips, "fps", 24.0))
    for b in order[:max_objects]:
        ctx = context_for(b, run_dir, fps, time_scale)
        if ctx is None:
            log(f"  {b['key']}: no model file, skipped")
            continue
        ctx["clock"] = clock
        for name, ask in wanted(b, probes):
            p = library.PROBES[name]
            mine = []
            if p.runner is not None:                 # its own loop (the wind sweep): one result for all its clips
                if max_usd is not None and spent + 0.05 > max_usd:
                    log(f"  {b['key']} {name}: not run, ${spent:.2f} of ${max_usd:.2f} spent")
                    continue
                try:
                    r = p.runner(b, ctx, clips, out_dir / b["key"] / name, seeds=tuple(seeds) if seeds else tuple(range(p.seeds)), cache_dir=cache_dir,
                                 use_api=use_api, max_usd=max_usd, spent=spent, log=log)
                except Exception as exc:  # noqa: BLE001 -- one probe failing leaves the others
                    log(f"  {b['key']} {name}: failed ({type(exc).__name__}: {str(exc)[:200]})")
                    continue
                spent += float(r.get("usd") or 0.0)
                if r["accepted"]:
                    for key, o in objs.items():
                        if o["base"] == b["base"]:
                            apply(o, json.loads(json.dumps(r))) if key != b["key"] else apply(o, r)
                combined.append(r)
                log(f"  {b['key']} {name}: applied {r.get('applied')}")
                continue
            for seed in (seeds if seeds else range(p.seeds)):
                if max_usd is not None and spent + 0.04 > max_usd:       # a clip and its retry
                    log(f"  {b['key']} {name}: stopped at seed {seed}, ${spent:.2f} of ${max_usd:.2f} spent")
                    break
                # a retry runs on seed + 1: seeds read together must not share clips, and keep theirs apart on disk
                ctx["seed"] = seed
                multi = p.combine is not None
                where = out_dir / b["key"] / f"{name}_seed{seed}" if multi else out_dir / b["key"]
                try:
                    r = run_probe(p, b, ctx, clips, where, seed=seed * 100 if multi else seed, question=ask, cache_dir=cache_dir, use_api=use_api, log=log)
                except Exception as exc:  # noqa: BLE001 -- one probe failing leaves the others
                    import traceback
                    log(f"  {b['key']} {name} seed {seed}: failed ({type(exc).__name__}: {str(exc)[:200]})\n" + "".join(traceback.format_exc().splitlines(True)[-8:]))
                    continue
                spent += sum(float((t.get("review") or {}).get("usd") or 0.0) for t in r["attempts"] if not (t.get("review") or {}).get("cached"))
                mine.append(r)
                if (r["accepted"] or r.get("audio_only")) and not multi:
                    for key, o in objs.items():                    # every variant of the model takes the reading
                        if o["base"] == b["base"]:
                            apply(o, json.loads(json.dumps(r))) if key != b["key"] else apply(o, r)
                results.append(r)
            if p.combine and mine:
                c = combine_results(p, b, mine, ctx)
                for key, o in objs.items():
                    if o["base"] == b["base"]:
                        apply(o, json.loads(json.dumps(c))) if key != b["key"] else apply(o, c)
                combined.append(c)
                log(f"  {b['key']} {name}: {sum(r['accepted'] for r in mine)} of {len(mine)} seeds accepted; applied {c['applied']}")
    doc["probes"] = results
    doc["combined"] = combined
    doc["spent_usd"] = round(spent, 4)
    doc["summary"] = blocks_mod.summary(objs, doc.get("agent"))
    doc["summary"]["probes"] = dict(run=len(results), accepted=sum(r["accepted"] for r in results),
                                    changed=sum(bool(r["applied"]) for r in results) + sum(bool(c.get("applied")) for c in combined), time_scale=time_scale,
                                    objects=[b["key"] for b in order[:max_objects]])
    (out_dir / "physics_objects.json").write_text(json.dumps(blocks_mod.strip_tracks(doc), indent=1))
    (out_dir / "probes.json").write_text(json.dumps(blocks_mod.strip_tracks(results + combined), indent=1, default=str))
    return doc
