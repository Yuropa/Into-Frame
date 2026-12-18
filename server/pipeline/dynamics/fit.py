"""Dynamics Fit: per distinct asset of a built scene, ask an agent how it moves, generate
the clips it asks for, measure them, and fit physical parameters to what they show.

    rooted (plants, anything fixed at its base)  -> a mass-spring skeleton (skeleton.py)
    floating                                     -> rigid body + heave and roll response
    rigid                                        -> mass, friction, restitution, collider
    static / declined                            -> recorded, nothing fitted

Reads the saved run (Scene Graph/physical_properties.json names every placed model file,
its class, the scales it is placed at and the class prior). Writes dynamics.json and, per
asset, the render, the clips and a side-by-side of clip and fitted skeleton. A generated
clip is a plausible motion, not a measurement: every number says where it came from
(video, agent, prior) and what bound, if any, clipped it.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from pipeline.dynamics import agent as agent_mod
from pipeline.dynamics import clip as clip_mod
from pipeline.dynamics import skeleton as sk_mod

SCHEMA_VERSION = 2
# What each number in a fit rests on (the scene graph and the judge read these):
#   video-shape      a dimensionless reading of a generated clip that survives a change of
#                    its playback speed and wind strength (where it bends, flutter share,
#                    swings to settle)
#   video-clock      a clip frequency turned into real time by a pendulum kept in frame
#   physics-scaling  size, mass and material: f ~ h^-0.6 by stiffness class; the lean a
#                    steady wind's drag gives that stiffness
#   agent-prior      the agent's number for this object
#   class-prior      the class table (scene_graph/physical.py, skeleton.py), no reading at all
EVIDENCE = ("video-shape", "video-clock", "physics-scaling", "agent-prior", "class-prior")
REALTIME = " Shown in real time at normal speed, not slow motion."
# (A "short strong gust" laid a 3 m fir flat: the clip exaggerates whatever it is told, so ask for little.)
RELEASE = (" One brief light gust from the left leans it slightly for about a second; then the air is completely still "
           "and it swings back gently and comes to rest.")
CLOCK_PROMPT = (" Beside it a small red ball hangs on a thin string from a metal stand and swings freely from side to side "
                "as a pendulum, untouched by the wind.")
SHAPE_EXPONENT_RANGE = (0.6, 3.2)
PROMPT_TAIL = (" The camera is completely static on a locked tripod. Plain empty studio background, constant even "
               "lighting, no other objects, no people, nothing enters the frame.")
NEGATIVE = ("camera movement, panning, zooming, handheld shake, new objects, scenery, landscape, people, animals, text, "
            "watermark, morphing, changing shape, growing, shrinking, flickering light, time-lapse, blurry, low quality")
NEGATIVE_V2 = NEGATIVE + ", slow motion, slowed down, new buds, new flowers, new branches, sliding along the ground"
MOVING_BODIES = ("rooted", "floating", "dynamic")


def assets_of(run_dir: Path) -> list[dict]:
    """Distinct movable assets of a run: one per model its variants share."""
    from pipeline.scene_graph.physical import base_key
    f = Path(run_dir) / "Scene Graph" / "physical_properties.json"
    if not f.is_file():
        return []
    table = json.loads(f.read_text())
    groups: dict[str, dict] = {}
    for key, rec in table.items():
        phys, geom = rec.get("physical") or {}, rec.get("geometry") or {}
        if rec.get("kind") == "card" or not geom.get("file") or phys.get("body") not in MOVING_BODIES:
            continue
        b = base_key(re_hue(key))
        g = groups.setdefault(b, dict(key=b, cls=rec.get("class"), instances=0, members=[]))
        g["instances"] += int(rec.get("instances") or 0)
        g["members"].append(key)
        if key == b or "rec" not in g:
            g["rec"] = rec
    out = []
    for b, g in sorted(groups.items()):
        rec = g.pop("rec")
        geom, phys = rec["geometry"], rec.get("physical") or {}
        path = Path(run_dir) / str(geom.get("stage") or "") / geom["file"]
        if not path.is_file():
            hits = sorted(Path(run_dir).glob(f"*/{geom['file']}"))
            if not hits:
                continue
            path = hits[-1]
        scale = rec.get("scale")
        ref = float(scale[1]) if isinstance(scale, (list, tuple)) and len(scale) >= 2 else float(scale or 1.0)
        g.update(path=str(path), ref_scale=ref, scale_range=scale, size_m=phys.get("size_m") or [float(e) * ref for e in geom.get("extents") or [1, 1, 1]],
                 prior=phys, extents=geom.get("extents"))
        out.append(g)
    return out


def re_hue(key: str) -> str:
    import re
    return re.sub(r"_hue\d+$", "", key)


class ClipMaker:
    """Image-to-video with the Video Generation stage's model, one worker kept open across
    clips, each clip cached by what was asked."""

    def __init__(self, cache_dir: Path, temp_dir: Path, frames: int = 169, fps: float = 24.0, steps: int = 30,
                 device=None, log: Callable[[str], None] = print):
        self.cache_dir, self.temp_dir = Path(cache_dir), Path(temp_dir)
        self.frames, self.fps, self.steps, self.device, self.log = frames, fps, steps, device, log
        self._gen = None
        self.seconds = 0.0
        self.made = 0

    def make(self, image: np.ndarray, prompt: str, seed: int = 0, negative: str = NEGATIVE) -> Path:
        from PIL import Image
        h = hashlib.sha256(json.dumps([prompt, negative, seed, self.frames, self.steps, hashlib.sha256(image.tobytes()).hexdigest(), image.shape], sort_keys=True).encode()).hexdigest()[:20]
        out = self.cache_dir / "clips" / f"{h}.mp4"
        if out.is_file():
            return out
        if self._gen is None:
            from pipeline.video_generation.ltx2_client import LTX2VideoGenerator
            from pipeline.video_generation.video_generation import DEFAULT_QUANTIZATION
            if self.device is None:
                from util.device_utils import DeviceStrategy, preferred_device
                self.device, _ = preferred_device(DeviceStrategy.MEMORY)
            self._gen = LTX2VideoGenerator(self.device, quantization=DEFAULT_QUANTIZATION, camera_lora_strength=1.0)
        t0 = time.time()
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        path = self._gen.generate(image=Image.fromarray(image), prompt=prompt, negative_prompt=negative, temp_path=self.temp_dir,
                                  seed=seed, width=image.shape[1], height=image.shape[0], num_frames=self.frames,
                                  frame_rate=self.fps, num_inference_steps=self.steps)
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out)
        self.seconds += time.time() - t0; self.made += 1
        self.log(f"  clip {h}: {time.time() - t0:.0f} s")
        return out

    def close(self):
        if self._gen is not None:
            self._gen.close()
            self._gen = None


def _bounded(value: float, lo: float, hi: float, what: str, notes: list) -> float:
    if not (lo <= value <= hi):
        notes.append(f"{what} {value:.4g} outside {lo:.4g}-{hi:.4g}; clipped")
        return float(min(max(value, lo), hi))
    return float(value)


def fit_asset(asset: dict, photo, out_dir: Path, clips: Optional[ClipMaker], cache_dir: Path, use_api: bool = True,
              seeds: tuple = (0,), log: Callable[[str], None] = print, compare: bool = True, opts: Optional[dict] = None) -> dict:
    """One asset end to end. Returns its dynamics.json record.

    opts: prompt "v2" (real time, a gust that stops; default) | "v1"; framing "tight"
    (default) | "wide"; clock (a pendulum in frame, default False); check (the agent looks
    at each kept clip, default True); video (False: no clip for this asset); shape_from (a
    sibling's record whose clip shape this asset takes)."""
    from PIL import Image
    o = dict(prompt="v2", framing="tight", clock=False, check=True, video=True, shape_from=None)
    o.update(opts or {})
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rec: dict = dict(asset=asset["key"], cls=asset["cls"], instances=asset.get("instances"), members=asset.get("members"),
                     ref_scale=asset["ref_scale"], size_m=asset.get("size_m"), frame="the GLB's own axes (+Y up), metres at ref_scale, base at y=0",
                     notes=[], clips=[], options={k: v for k, v in o.items() if k != "shape_from"})
    prior = asset.get("prior") or {}
    floating_prior = prior.get("body") == "floating"
    frame_kw = dict(object_share=0.72, base_at=0.10) if (o["framing"] == "tight" and not floating_prior) else {}
    render = clip_mod.render_asset(Path(asset["path"]), floating=floating_prior, **frame_kw)
    Image.fromarray(render["image"]).save(out_dir / "render.png")
    asset = dict(asset, render_sha=hashlib.sha256(render["image"].tobytes()).hexdigest()[:16])
    # 1. the agent
    try:
        if not use_api:
            raise RuntimeError("agent calls are off")
        a = agent_mod.ask(asset, photo, Image.fromarray(render["image"]), cache_dir)
        reply = a["reply"]
        rec["agent"] = dict(model=a["model"], usd=a["usd"], cached=a["cached"], reply=reply)
    except Exception as e:  # noqa: BLE001
        reply = agent_mod.from_prior(asset)
        rec["agent"] = dict(model=None, usd=0.0, cached=False, reply=reply, error=f"{type(e).__name__}: {e}")
        rec["notes"].append(f"no agent reading ({type(e).__name__}): class prior used")
    agent_ev = "agent-prior" if rec["agent"]["model"] else "class-prior"
    body = reply.get("body", "static")
    rec["body"] = body
    floating = body == "floating"
    if floating != floating_prior:
        render = clip_mod.render_asset(Path(asset["path"]), floating=floating, **({} if floating else frame_kw))
        Image.fromarray(render["image"]).save(out_dir / "render.png")
    # rigid parameters (every body): the agent's, bounded by the class prior
    notes = rec["notes"]
    pm = float(prior.get("mass_kg") or 0.0)
    mass = float(reply.get("mass_kg") or pm or 1.0)
    if pm > 0:
        mass = _bounded(mass, pm / 8.0, pm * 8.0, "mass_kg (agent, against the class prior x1/8-x8)", notes)
    rec["rigid"] = dict(mass_kg=float(f"{mass:.4g}"),
                        friction_static=_bounded(float(reply.get("friction_static") or 0.6), 0.02, 1.5, "friction_static", notes),
                        friction_dynamic=_bounded(float(reply.get("friction_dynamic") or 0.45), 0.01, 1.2, "friction_dynamic", notes),
                        restitution=_bounded(float(reply.get("restitution") or 0.1), 0.0, 0.9, "restitution", notes),
                        collider=reply.get("collider") or prior.get("collider"), source="agent" if rec["agent"]["model"] else "prior",
                        evidence=agent_ev,
                        prior=dict(mass_kg=prior.get("mass_kg"), material=prior.get("material"), collider=prior.get("collider")))
    # the body type as physical.py names it, and whether that corrects the class prior
    named = {"rooted": "rooted", "floating": "floating", "static": "static",
             # a loose rigid thing is dynamic whether or not wind moves it (the agent says
             # "static" itself for what never moves): a small rock can be kicked
             "rigid": "dynamic"}.get(body, "static")
    rec["body_type"] = dict(value=named, prior=prior.get("body"), corrected=bool(prior.get("body")) and named != prior.get("body"),
                            source="agent" if rec["agent"]["model"] else "prior", evidence=agent_ev, why=reply.get("why", ""))
    if body == "rigid" or (not reply.get("moves")) or body == "static":
        rec["fit"] = dict(source="agent" if rec["agent"]["model"] else "prior", evidence=agent_ev, note=reply.get("why", ""))
        return rec
    # 2-3. clips and measurements
    v2 = o["prompt"] == "v2"
    negative = NEGATIVE_V2 if v2 else NEGATIVE
    shot = clip_mod.add_clock(render, asset["ref_scale"]) if (o["clock"] and not floating) else render
    if shot is not render:
        Image.fromarray(shot["image"]).save(out_dir / "render_clock.png")
    measures = []
    requests = (reply.get("clips") or [])[:2] if (o["video"] and o["shape_from"] is None) else []
    if o.get("kinds"):
        requests = [c for c in requests if c["kind"] in o["kinds"]]
    if not floating and v2 and requests and not o.get("kinds") and not any(c["kind"] == "gust_release" for c in requests):
        base = requests[0]
        requests = requests[:1] + [dict(kind="gust_release", wind_ms=max(float(base.get("wind_ms") or 5.0), 6.0),
                                        prompt=f"The same single {asset['cls']}, rooted in place and keeping its shape.")]
    for c in requests:
        for seed in seeds:
            entry = dict(kind=c["kind"], prompt=c["prompt"], wind_ms=float(c.get("wind_ms") or 0.0), seed=seed)
            if clips is None:
                entry["reject"] = "video generation is off"
            else:
                try:
                    text = c["prompt"].strip()
                    if v2:
                        text += (RELEASE if c["kind"] == "gust_release" else "") + REALTIME
                    if shot is not render:
                        text += CLOCK_PROMPT
                    entry["prompt_sent"] = text + PROMPT_TAIL
                    path = clips.make(shot["image"], text + PROMPT_TAIL, seed=seed, negative=negative)
                    local = out_dir / f"clip_{c['kind']}_{seed}{'_clock' if shot is not render else ''}.mp4"
                    shutil.copyfile(path, local)
                    m = clip_mod.measure(local, shot, fps=clips.fps, floating=floating)
                    entry.update(video=local.name, measure={k: v for k, v in m.items() if k != "video"}, reject=m.get("reject"))
                    if shot is not render:
                        entry["clock"] = clip_mod.measure_clock(local, shot, fps=clips.fps)
                    if o["check"] and use_api and not entry["reject"]:
                        try:
                            sheet = clip_mod.contact_sheet(local)
                            summ = _summary(m, floating)
                            ck = agent_mod.check_clip(asset, dict(entry, summary=summ), sheet, cache_dir)
                            entry["check"] = dict(ck["reply"], usd=ck["usd"], cached=ck["cached"])
                            if not ck["reply"].get("same_object", True):
                                entry["reject"] = "the agent's check: the object does not stay itself (" + str(ck["reply"].get("note", ""))[:120] + ")"
                        except Exception as e:  # noqa: BLE001
                            entry["check"] = dict(error=f"{type(e).__name__}: {e}")
                except Exception as e:  # noqa: BLE001
                    entry["reject"] = f"clip failed ({type(e).__name__}: {e})"
            rec["clips"].append(entry)
            measures.append(entry)
            log(f"  {asset['key']} {c['kind']} seed {seed}: " + (f"rejected: {entry['reject']}" if entry.get("reject") else _one_line(entry["measure"], floating)))
    good = [e for e in measures if not e.get("reject")]
    h = float(render["height_units"] * asset["ref_scale"])
    if floating:
        rec["fit"] = _fit_floating(asset, reply, good, mass, render, notes)
        rec["fit"]["evidence"] = dict(heave_hz="physics-scaling", roll_hz="physics-scaling" if not str(rec["fit"]["provenance"].get("roll_hz", "")).startswith("video") else "video-unclocked",
                                      damping="video-shape" if any("damping" in k and v == "video" for k, v in rec["fit"]["provenance"].items()) else agent_ev)
        if compare and good and clips is not None:
            try:
                _compare_floating(out_dir / "compare.mp4", out_dir / good[0]["video"], render, rec["fit"], good[0]["measure"], clips.fps)
                rec["compare"] = "compare.mp4"
            except Exception as e:  # noqa: BLE001
                notes.append(f"no side-by-side ({type(e).__name__}: {e})")
        return rec
    # 4. the skeleton. What each number rests on:
    #    frequency   physics scaling (size and stiffness class), unless a clock gave the clip real time
    #    lean        the drag balance of that stiffness in the stated wind
    #    bend shape  the clip (where along the height it bends), else the class taper
    #    damping     the clip's ring-down counted in swings, else the agent's prior
    v, faces, _ = clip_mod.load_asset(Path(asset["path"]))
    v = v * asset["ref_scale"]; v[:, 1] -= v[:, 1].min()
    sk = sk_mod.build(v, faces, mass, asset["cls"], asset=asset["key"])
    stiff = reply.get("stiffness_class", "medium")
    f_rule = sk_mod.frequency_prior(h, stiff)
    f_agent = float(reply.get("sway_freq_hz") or 0.0)
    z_prior = float(reply.get("damping_ratio") or 0.08)
    ev: dict = {}
    lo, hi = sk_mod.frequency_bounds(h)
    if f_agent > 0 and lo <= f_agent <= hi:
        f_t = math.sqrt(f_rule * f_agent); ev["freq_hz"] = "physics-scaling"
        freq_note = f"geometric mean of the size rule ({f_rule:.2f} Hz for {h:.2f} m, {stiff}) and the agent's {f_agent:.2f} Hz"
    else:
        f_t = f_rule; ev["freq_hz"] = "physics-scaling"
        freq_note = f"the size rule for {h:.2f} m, {stiff}" + (f" (the agent's {f_agent:.2f} Hz is outside {lo:.2f}-{hi:.2f})" if f_agent > 0 else "")
    steady = [e for e in good if e["kind"] == "steady"]
    release = [e for e in good if e["kind"] == "gust_release"]
    wind = float(np.mean([e["wind_ms"] for e in steady])) if steady else float(((reply.get("clips") or [{}])[0]).get("wind_ms") or 5.0)
    wind = wind or 5.0
    video: dict = dict(clips_used=[e["video"] for e in good])
    # a clock that stayed a pendulum turns the clip's own frequency into real time
    clocks = [(e, e["clock"]) for e in steady if (e.get("clock") or {}).get("ok")]
    for e, ck in clocks:
        t = e["measure"]["top"]
        if not t.get("freq_unclear") and t["freq_hz"] > 0:
            f_real = t["freq_hz"] * ck["time_scale"]
            video["clock"] = dict(time_scale=ck["time_scale"], clip_freq_hz=t["freq_hz"], real_freq_hz=round(f_real, 3))
            if lo <= f_real <= hi:
                f_t = f_real; ev["freq_hz"] = "video-clock"; freq_note = f"the clip's {t['freq_hz']:.2f} Hz x the pendulum's time scale {ck['time_scale']:.2f}"
            break
    # the shape: from this asset's clips, or a sibling's
    shape_src, shapes = "this asset's clips", [e["measure"].get("shape") or {} for e in good]
    trust = [not (e.get("check") or {}).get("trust_shape") is False for e in good]
    if o["shape_from"] is not None:
        sib = o["shape_from"]
        shapes = [((sib.get("fit") or {}).get("video") or {}).get("shape") or {}]
        trust = [True]
        shape_src = f"the clips of {sib.get('asset')} (same class, nearest size)"
    exps = [sh["mode_exponent"] for sh, ok in zip(shapes, trust)
            if ok and sh.get("mode_exponent") is not None and sh.get("mode_r2", 0) >= 0.8
            and SHAPE_EXPONENT_RANGE[0] <= sh["mode_exponent"] <= SHAPE_EXPONENT_RANGE[1]]
    if exps:
        tp = sk_mod.fit_taper(sk, float(np.median(exps)))
        ev["bend_shape"] = "video-shape"
        video["shape"] = dict(mode_exponent=round(float(np.median(exps)), 3), spread=[round(float(min(exps)), 3), round(float(max(exps)), 3)], clips=len(exps), source=shape_src)
        video["taper"] = tp
    elif _seen_bend(good, o):
        # no band-by-band shape passed, but the agent, looking at the frames, says where it bends
        where, tau = _seen_bend(good, o)
        sk_mod.set_taper(sk, tau)
        ev["bend_shape"] = "video-shape"
        video["shape"] = dict(bends_where=where, source="the agent's look at the clip's frames" if o["shape_from"] is None else f"the clips of {o['shape_from'].get('asset')}")
        video["taper"] = dict(taper=tau, reached=sk_mod.shape_exponent(sk), note="from where the clip shows the bending, not from a measured exponent")
        exps = [None]
    else:
        sk_mod.set_taper(sk, sk_mod.TAPER_DEFAULT)
        ev["bend_shape"] = "class-prior"
        seen = [sh.get("mode_exponent") for sh in shapes if sh.get("mode_exponent") is not None]
        if seen:
            notes.append(f"clip bend shape not used (exponent(s) {[round(float(x), 2) for x in seen]}: outside {SHAPE_EXPONENT_RANGE}, a poor fit, or distrusted by the agent's check); class taper kept")
    for name in ("flutter_ratio", "coherence", "sway_over_lean"):
        vals = [sh[name] for sh in shapes if sh.get(name) is not None]
        if vals:
            video.setdefault("shape", {})[name] = round(float(np.median(vals)), 3)
            ev[name] = "video-shape"
    # damping: swings to settle, a count that does not care how fast the clip plays
    decs = [e["measure"].get("decay") for e in (release or steady)]
    decs = [d["damping_ratio"] for d, e in zip(decs, (release or steady))
            if d and d.get("damping_ratio") and d.get("r2", 0) >= 0.5 and d.get("peaks", 0) >= 3
            and (e.get("check") or {}).get("trust_decay") is not False]
    if o["shape_from"] is not None and ((o["shape_from"].get("fit") or {}).get("evidence") or {}).get("damping_ratio") == "video-shape":
        decs = [float(o["shape_from"]["fit"]["damping_ratio"])]
    z_t = z_prior; ev["damping_ratio"] = agent_ev
    if decs:
        z_t = float(np.median(decs)); ev["damping_ratio"] = "video-shape"
        video["cycles_to_half"] = round(float(math.log(2.0) / (2 * math.pi * z_t)), 2)
    # the fit: stiffness from the frequency, the lean from the drag balance (no amplitude target)
    seconds = (clips.frames / clips.fps) if clips is not None else 7.0
    # what the fit rests on, by its frequency first (the number that sets the stiffness): "video" only
    # when a clock in the clip gave it; a clip's shape or ring-down beside a scaled frequency says so
    target = dict(wind_ms=wind, freq_hz=f_t, amp_rad=None, damping_ratio=z_t,
                  source="video" if ev["freq_hz"] == "video-clock" else ("physics-scaling+video-shape" if (exps or decs) else "physics-scaling"))
    fit = sk_mod.fit(sk, target, seconds=seconds, fps=clips.fps if clips is not None else 24.0)
    ev["amp_rad"] = "physics-scaling"; ev["mass_kg"] = agent_ev; ev["drag_area"] = "class-prior"
    fit["evidence"] = ev
    fit["provenance"] = dict(freq_hz=freq_note, amp_rad="the lean this stiffness takes under the silhouette's drag at wind_ms (no clip amplitude used)",
                             bend_shape=("where the agent saw the clip bend" if exps == [None] else "mode exponent of the clip(s)" if exps else "class taper"), damping_ratio=("ring-down of a clip, counted in swings" if decs else "the agent's prior"))
    fit["amp_per_ms2"] = round(float(fit["amp_rad"]) / max(wind * wind, 1e-9), 7)      # lean (rad) per (m/s)^2: drag goes as u^2
    fit["amp_rad_at_1ms"] = fit["amp_per_ms2"]
    amps = [e["measure"]["top"]["amp_rad"] for e in steady]
    if amps:
        video["clip_amp_rad"] = round(float(np.median(amps)), 4)
        video["clip_amp_over_physics"] = round(float(np.median(amps)) / max(float(fit["amp_rad"]), 1e-9), 2)
        video["clip_freq_hz"] = round(float(np.median([e["measure"]["top"]["freq_hz"] for e in steady])), 3)
        video["clip_freq_over_physics"] = round(video["clip_freq_hz"] / max(float(fit["freq_hz"]), 1e-9), 3)
    checks = [e["check"] for e in good if isinstance(e.get("check"), dict) and "tempo" in e["check"]]
    if checks:
        video["agent_check"] = dict(tempo=[c["tempo"] for c in checks], slowdown=[c["slowdown"] for c in checks], amplitude=[c["amplitude"] for c in checks],
                                    bends_where=[c["bends_where"] for c in checks], plausible=[c["plausible"] for c in checks])
    fit["video"] = video
    # The levels beside the stem's mode (physics/plant.py): boughs and leaves. Their shape is
    # the mesh's, their frequency a scaling of the stem's, their size a class prior that a
    # kept clip may scale between a half and double (how much of its motion was the boughs'
    # own, how hard its leaves fluttered). server/physics/bundle.py derives the same for the
    # bundle; this is the record of it beside the fit.
    try:
        from physics import plant as plant_mod
        prof = plant_mod.crown_profile(np.asarray(v, np.float64))
        seen = {}
        if steady:
            seen = plant_mod.levels_from_clip(steady[0]["measure"].get("bands"), (video.get("shape") or {}).get("flutter_ratio"),
                                              prof.get("crownBase", 0.35))
        height = float(np.ptp(np.asarray(v)[:, 1]))
        fit["levels"] = plant_mod.levels(height, asset["cls"], float(fit["freq_hz"]), prof, seen)
        ev["crown"] = fit["levels"]["levelsEvidence"]["crown_amplitude"]
        ev["flutter"] = fit["levels"]["levelsEvidence"]["flutter"]
    except Exception as e:  # noqa: BLE001
        notes.append(f"no crown levels ({type(e).__name__}: {e})")
    fit["prior"] = dict(freq_hz=round(f_rule, 3), agent_freq_hz=f_agent or None, damping_ratio=z_prior, stiffness_class=stiff)
    fit["instance_scaling"] = "an instance s x the reference size: frequency x s^-0.6, mass x s^3, drag area x s^2, bend k x s^4 (then rescaled to that frequency)"
    rec["skeleton"] = sk_mod.public(sk)
    rec["fit"] = fit
    notes.extend(fit.get("clipped") or [])
    if compare and good and clips is not None:
        try:
            first = (steady or good)[0]
            _compare(out_dir / "compare.mp4", out_dir / first["video"], shot if first["video"].endswith("_clock.mp4") else render, sk, asset["ref_scale"], fit["wind_ms"], clips.fps)
            rec["compare"] = "compare.mp4"
        except Exception as e:  # noqa: BLE001
            notes.append(f"no side-by-side ({type(e).__name__}: {e})")
    return rec


BEND_TAPER = {"at the base (tilts as one piece)": 0.0, "evenly along its length": 0.5, "mostly in the upper part (stiff base, whippy top)": 0.9}


def _seen_bend(good: list, o: dict):
    """(where, taper) from the agent's checks that trust the shape, or from the sibling's; None."""
    if o.get("shape_from") is not None:
        sh = ((o["shape_from"].get("fit") or {}).get("video") or {}).get("shape") or {}
        tp = ((o["shape_from"].get("fit") or {}).get("video") or {}).get("taper") or {}
        if sh.get("bends_where") in BEND_TAPER:
            return sh["bends_where"], float(tp.get("taper", BEND_TAPER[sh["bends_where"]]))
        return None
    seen = [e["check"]["bends_where"] for e in good if isinstance(e.get("check"), dict) and e["check"].get("trust_shape") and e["check"].get("bends_where") in BEND_TAPER]
    if not seen:
        return None
    where = max(set(seen), key=seen.count)
    return where, BEND_TAPER[where]


def _summary(m: dict, floating: bool) -> dict:
    if floating:
        return dict(heave_hz=m["heave"]["freq_hz"], roll_hz=m["roll"]["freq_hz"], roll_rms_rad=round(m["roll"]["rms_rad"], 4))
    t = m.get("top") or {}
    return dict(top_sway_hz_in_clip=t.get("freq_hz"), peak_lean_rad=round(float(t.get("peak_rad") or 0.0), 3),
                rms_lean_rad=round(float(t.get("amp_rad") or 0.0), 3), shape=m.get("shape"))


def _compare_floating(out: Path, clip_path: Path, render: dict, fit: dict, m: dict, fps: float) -> None:
    """Left: the generated clip. Right: the render heaving and rolling as the fitted body
    does after the same first displacement (two damped oscillators at the fitted heave and
    roll frequencies and damping)."""
    import av
    import cv2
    W, H = render["size"]
    frames = clip_mod.decode_rgb(clip_path, (W, H))
    ser = m.get("series") or {}
    hv = np.array(ser.get("heave_units") or [0.0]); rl = np.array(ser.get("roll_rad") or [0.0])
    a_h = float(np.abs(hv).max()) * render["px_per_unit"]; a_r = float(np.abs(rl).max())
    ys, xs = np.nonzero(render["mask"])
    cx, cy = float(xs.mean()), float(ys.max())
    fg = render["image"].copy()
    with av.open(str(out), "w") as oc:
        st = oc.add_stream("libx264", rate=int(round(fps))); st.width = 2 * W; st.height = H; st.pix_fmt = "yuv420p"; st.options = {"crf": "23"}
        for k in range(len(frames)):
            t = k / fps
            dh = a_h * math.exp(-fit["heave_damping_ratio"] * 2 * math.pi * fit["heave_hz"] * t) * math.cos(2 * math.pi * fit["heave_hz"] * t)
            dr = a_r * math.exp(-fit["roll_damping_ratio"] * 2 * math.pi * fit["roll_hz"] * t) * math.cos(2 * math.pi * fit["roll_hz"] * t)
            M = cv2.getRotationMatrix2D((cx, cy), math.degrees(dr), 1.0); M[1, 2] += dh
            moved = cv2.warpAffine(fg, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            mk = cv2.warpAffine(render["mask"].astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST) > 0
            right = render["background"].copy(); right[mk] = moved[mk]
            if render.get("water_row") is not None:
                right[render["water_row"]:] = render["background"][render["water_row"]:]
            cv2.putText(right, f"fitted body: heave {fit['heave_hz']:.2f} Hz, roll {fit['roll_hz']:.2f} Hz", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2, cv2.LINE_AA)
            left = frames[k].copy()
            cv2.putText(left, "generated clip", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (20, 20, 20), 2, cv2.LINE_AA)
            for pkt in st.encode(av.VideoFrame.from_ndarray(np.concatenate([left, right], axis=1), format="rgb24")):
                oc.mux(pkt)
        for pkt in st.encode():
            oc.mux(pkt)


def _one_line(m: dict, floating: bool) -> str:
    if floating:
        return f"heave {m['heave']['freq_hz']:.2f} Hz rms {m['heave']['rms_units']:.3g} u, roll {m['roll']['freq_hz']:.2f} Hz rms {m['roll']['rms_rad']:.3f} rad"
    t = m["top"]
    d = m.get("decay") or {}
    sh = m.get("shape") or {}
    return (f"top {t['freq_hz']:.2f} Hz in the clip, amp {t['amp_rad']:.4f} rad, shape exponent {sh.get('mode_exponent')} (r2 {sh.get('mode_r2')}), "
            f"flutter {sh.get('flutter_ratio')}, coherence {sh.get('coherence')}, zeta {d.get('damping_ratio')}")


def _fit_floating(asset: dict, reply: dict, good: list, mass: float, render: dict, notes: list) -> dict:
    size = asset.get("size_m") or [1, 1, 1]
    length, beam = max(size[0], size[2]), min(size[0], size[2])
    a_wp = 0.7 * length * beam
    f_h = math.sqrt(1000.0 * 9.81 * a_wp / max(mass, 1e-6)) / (2 * math.pi)        # heave of a wall-sided hull
    f_r = 1.0 / max(0.75 * beam, 0.05)                                               # roll period ~ 0.75 s per metre of beam
    out = dict(waterplane_area_m2=round(a_wp, 3), draft_m=round(mass / (1000.0 * max(a_wp, 1e-6)), 4),
               heave_hz=round(f_h, 3), roll_hz=round(f_r, 3), heave_damping_ratio=float(reply.get("damping_ratio") or 0.15),
               roll_damping_ratio=float(reply.get("damping_ratio") or 0.1), source="prior",
               provenance=dict(heave_hz="hydrostatics", roll_hz="rule of thumb", damping="agent"),
               physical=dict(heave_hz=round(f_h, 3), roll_hz=round(f_r, 3)))
    if good:
        m = good[0]["measure"]
        for name, phys in (("heave", f_h), ("roll", f_r)):
            r = m[name]
            if r["freq_hz"] > 0 and r["freq_hz"] * m["frames"] / m["fps"] < 2.5:
                notes.append(f"under 2.5 cycles of the {r['freq_hz']:.2f} Hz {name} fit in the clip: {name} frequency kept from hydrostatics")
            elif r["freq_hz"] > 0 and r["peak_share"] >= 0.25:
                f = r["freq_hz"]
                if not 0.4 * phys <= f <= 2.5 * phys:
                    notes.append(f"{name} {f:.2f} Hz in the clip is outside x0.4-x2.5 of the physical {phys:.2f} Hz; clipped")
                    f = float(min(max(f, 0.4 * phys), 2.5 * phys))
                # in the clip's own seconds, which no clock checked: labelled as such
                out[f"{name}_hz"] = round(f, 3); out["provenance"][f"{name}_hz"] = "video (clip seconds, no clock)"; out["source"] = "video-unclocked"
            d = r.get("decay")
            if d and d.get("damping_ratio") and d.get("r2", 0) >= 0.5:
                out[f"{name}_damping_ratio"] = round(float(min(max(d["damping_ratio"], 0.02), 0.6)), 3)
                out["provenance"][f"{name}_damping"] = "video"
                out["source"] = out.get("source") if out.get("source") == "video-unclocked" else "video-shape"
        out["measured"] = dict(heave_hz=m["heave"]["freq_hz"], roll_hz=m["roll"]["freq_hz"],
                               heave_rms_m=m["heave"]["rms_units"] * asset["ref_scale"], roll_rms_rad=m["roll"]["rms_rad"])
    return out


def _compare(out: Path, clip_path: Path, render: dict, sk: dict, ref_scale: float, wind_ms: float, fps: float) -> None:
    """Left: the generated clip. Right: the fitted skeleton simulated under the stated wind,
    drawn over the asset's render."""
    import av
    import cv2
    W, H = render["size"]
    frames = clip_mod.decode_rgb(clip_path, (W, H))
    wf = sk_mod.gusty_wind(wind_ms, height_m=sk["height_m"], seed=1)
    eng = sk_mod.engine()
    if eng is not None:                                          # the simulator the fit was calibrated in
        body = eng.Skeleton(sk_mod.public(sk))
        clock = [-2.0]
        sim = []
        for k in range(int(2.0 * fps) + len(frames)):
            body.step(1.0 / fps, wind=lambda p: wf(max(clock[0], 0.0), p))
            clock[0] += 1.0 / fps
            if k >= int(2.0 * fps):
                sim.append(body.p.copy())
        sim = np.stack(sim)
    else:
        sim = sk_mod.Sim(sk).run(len(frames) / fps, wf, fps, settle=2.0)
    ppu = render["px_per_unit"] / ref_scale                      # px per metre
    yaw = math.radians(render.get("yaw_deg", 0.0))
    x0 = np.array([n["p"] for n in sk["nodes"]])
    cxm = render["centre_x_units"] * ref_scale

    def px(p):
        xs = p[:, 0] * math.cos(yaw) + p[:, 2] * math.sin(yaw) if yaw else p[:, 0]
        if yaw:
            xs = xs - (x0[1, 0] * math.cos(yaw) + x0[1, 2] * math.sin(yaw)) + 0.0
            return np.c_[W / 2 + xs * ppu, render["base_px"][1] - p[:, 1] * ppu]
        return np.c_[W / 2 + (xs - cxm) * ppu, render["base_px"][1] - p[:, 1] * ppu]
    faded = (0.45 * render["image"] + 0.55 * 255).astype(np.uint8)
    with av.open(str(out), "w") as oc:
        st = oc.add_stream("libx264", rate=int(round(fps))); st.width = 2 * W; st.height = H; st.pix_fmt = "yuv420p"; st.options = {"crf": "23"}
        for k in range(min(len(frames), len(sim))):
            right = faded.copy()
            q = px(sim[k]).astype(int)
            for s in sk["springs"]:
                cv2.line(right, tuple(q[s["a"]]), tuple(q[s["b"]]), (200, 40, 40), 2, cv2.LINE_AA)
            for i, n in enumerate(sk["nodes"]):
                cv2.circle(right, tuple(q[i]), 4 if not n["fixed"] else 6, (30, 60, 200) if not n["fixed"] else (0, 0, 0), -1, cv2.LINE_AA)
            cv2.putText(right, f"fitted skeleton, wind {wind_ms:.1f} m/s", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
            left = frames[k].copy()
            cv2.putText(left, "generated clip", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2, cv2.LINE_AA)
            fr = av.VideoFrame.from_ndarray(np.concatenate([left, right], axis=1), format="rgb24")
            for p in st.encode(fr):
                oc.mux(p)
        for p in st.encode():
            oc.mux(p)


def fit_run(run_dir: Path, out_dir: Path, cache_dir: Path, only: Optional[list[str]] = None, max_assets: int = 8,
            use_api: bool = True, use_video: bool = True, seeds: tuple = (0,), frames: int = 169, steps: int = 30,
            device=None, log: Callable[[str], None] = print, opts: Optional[dict] = None, video_per_class: int = 2) -> dict:
    """Every movable asset of a run. Clips are generated for the video_per_class most
    numerous assets of each class; the rest take the bend shape and damping count of their
    nearest-sized sibling of that class (a clip says how a kind of thing bends, and three
    more firs would say it again), with their own size, mass and drag."""
    from PIL import Image
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = assets_of(run_dir)
    if only:
        assets = [a for a in assets if a["key"] in only]
    # the most numerous first: they carry the scene's motion
    assets = sorted(assets, key=lambda a: -int(a.get("instances") or 0))[:max_assets]
    photo_path = run_dir / "input.png"
    photo = Image.open(photo_path).convert("RGB") if photo_path.is_file() else Image.new("RGB", (64, 64))
    clips = ClipMaker(cache_dir, out_dir / "tmp", frames=frames, steps=steps, device=device, log=log) if use_video else None
    t0 = time.time()
    doc = dict(schema_version=SCHEMA_VERSION, run_id=run_dir.name, created=time.strftime("%Y-%m-%dT%H:%M:%S"), evidence_kinds=list(EVIDENCE), assets={})
    seen: dict[str, int] = {}
    first, later = [], []
    for a in assets:
        n = seen.get(a["cls"], 0); seen[a["cls"]] = n + 1
        (first if n < max(video_per_class, 0) else later).append(a)
    try:
        for a in first + later:
            o = dict(opts or {})
            if a in later:
                sibs = [r for r in doc["assets"].values() if r.get("cls") == a["cls"] and ((r.get("fit") or {}).get("video") or {}).get("shape")]
                h = float((a.get("size_m") or [0, 1, 0])[1] or 1.0)
                if sibs:
                    o["shape_from"] = min(sibs, key=lambda r: abs(math.log(max(float((r.get("size_m") or [0, 1, 0])[1] or 1.0), 1e-6) / max(h, 1e-6))))
                else:
                    o["video"] = False
            log(f"Dynamics Fit: {a['key']} ({a['cls']}, {a.get('instances')} instance(s), {a['size_m'][1]:.2f} m tall)"
                + (f", shape from {o['shape_from']['asset']}" if o.get("shape_from") else ("" if o.get("video", True) else ", no clip")))
            try:
                doc["assets"][a["key"]] = fit_asset(a, photo, out_dir / a["key"], clips, cache_dir, use_api=use_api, seeds=seeds, log=log, opts=o)
            except Exception as e:  # noqa: BLE001
                doc["assets"][a["key"]] = dict(asset=a["key"], cls=a["cls"], error=f"{type(e).__name__}: {e}")
                log(f"  failed: {type(e).__name__}: {e}")
    finally:
        if clips is not None:
            clips.close()
            shutil.rmtree(out_dir / "tmp", ignore_errors=True)
    recs = list(doc["assets"].values())
    all_clips = [c for r in recs for c in r.get("clips") or []]
    by_source: dict[str, int] = {}
    for r in recs:
        ev = (r.get("fit") or {}).get("evidence")
        if isinstance(ev, dict):
            vid = sorted(k for k, v in ev.items() if str(v).startswith("video"))
            key = ("video: " + ", ".join(vid)) if vid else ("agent prior and physics scaling" if "agent-prior" in ev.values() else "class prior and physics scaling")
            if vid and ((r.get("options") or {}).get("video") is False or not r.get("clips")):
                key = "sibling's " + key
        else:
            key = f"{r.get('body', 'unknown')}: {ev or 'not fitted'}"
        by_source[key] = by_source.get(key, 0) + 1
    doc["summary"] = dict(assets=len(recs), skeletons=sum(1 for r in recs if r.get("skeleton")),
                          clips=len(all_clips), clips_rejected=sum(1 for c in all_clips if c.get("reject")),
                          clips_generated=clips.made if clips else 0, video_seconds=round(clips.seconds if clips else 0.0, 1),
                          agent_usd=round(sum((r.get("agent") or {}).get("usd") or 0.0 for r in recs)
                                          + sum(((c.get("check") or {}).get("usd") or 0.0) for c in all_clips), 4),
                          by_source=by_source, body_corrections=sum(1 for r in recs if (r.get("body_type") or {}).get("corrected")),
                          seconds=round(time.time() - t0, 1))
    (out_dir / "dynamics.json").write_text(json.dumps(doc, indent=1))
    # the skeletons alone, where the bundle exporter (physics/bundle.py) looks: one entry per
    # model key that shares the fitted asset (its variants and LODs bend the same way)
    sks = []
    for r in recs:
        if r.get("skeleton"):
            for key in sorted(set([r["asset"]] + list(r.get("members") or []))):
                sks.append(dict(r["skeleton"], asset=key, fitted_for=r["asset"]))
    (out_dir / "skeletons.json").write_text(json.dumps(dict(schema_version=SCHEMA_VERSION, skeletons=sks), indent=1))
    return doc
