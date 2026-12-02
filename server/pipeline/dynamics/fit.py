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

SCHEMA_VERSION = 1
PROMPT_TAIL = (" The camera is completely static on a locked tripod. Plain empty studio background, constant even "
               "lighting, no other objects, no people, nothing enters the frame.")
NEGATIVE = ("camera movement, panning, zooming, handheld shake, new objects, scenery, landscape, people, animals, text, "
            "watermark, morphing, changing shape, growing, shrinking, flickering light, time-lapse, blurry, low quality")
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

    def make(self, image: np.ndarray, prompt: str, seed: int = 0) -> Path:
        from PIL import Image
        h = hashlib.sha256(json.dumps([prompt, NEGATIVE, seed, self.frames, self.steps, hashlib.sha256(image.tobytes()).hexdigest(), image.shape], sort_keys=True).encode()).hexdigest()[:20]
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
        path = self._gen.generate(image=Image.fromarray(image), prompt=prompt, negative_prompt=NEGATIVE, temp_path=self.temp_dir,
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
              seeds: tuple = (0,), log: Callable[[str], None] = print, compare: bool = True) -> dict:
    """One asset end to end. Returns its dynamics.json record."""
    from PIL import Image
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rec: dict = dict(asset=asset["key"], cls=asset["cls"], instances=asset.get("instances"), members=asset.get("members"),
                     ref_scale=asset["ref_scale"], size_m=asset.get("size_m"), frame="the GLB's own axes (+Y up), metres at ref_scale, base at y=0",
                     notes=[], clips=[])
    prior = asset.get("prior") or {}
    floating_prior = prior.get("body") == "floating"
    render = clip_mod.render_asset(Path(asset["path"]), floating=floating_prior)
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
    body = reply.get("body", "static")
    rec["body"] = body
    floating = body == "floating"
    if floating != floating_prior:
        render = clip_mod.render_asset(Path(asset["path"]), floating=floating)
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
                        prior=dict(mass_kg=prior.get("mass_kg"), material=prior.get("material"), collider=prior.get("collider")))
    # the body type as physical.py names it, and whether that corrects the class prior
    named = {"rooted": "rooted", "floating": "floating", "static": "static",
             "rigid": "dynamic" if reply.get("moves") else "static"}.get(body, "static")
    rec["body_type"] = dict(value=named, prior=prior.get("body"), corrected=bool(prior.get("body")) and named != prior.get("body"),
                            source="agent" if rec["agent"]["model"] else "prior", why=reply.get("why", ""))
    if not reply.get("moves") or body in ("static", "rigid"):
        rec["fit"] = dict(source="agent" if rec["agent"]["model"] else "prior", note=reply.get("why", ""))
        return rec
    # 2-3. clips and measurements
    measures = []
    for c in (reply.get("clips") or [])[:2]:
        for seed in seeds:
            entry = dict(kind=c["kind"], prompt=c["prompt"], wind_ms=float(c.get("wind_ms") or 0.0), seed=seed)
            if clips is None:
                entry["reject"] = "video generation is off"
            else:
                try:
                    path = clips.make(render["image"], c["prompt"].strip() + PROMPT_TAIL, seed=seed)
                    local = out_dir / f"clip_{c['kind']}_{seed}.mp4"
                    shutil.copyfile(path, local)
                    m = clip_mod.measure(local, render, fps=clips.fps, floating=floating)
                    entry.update(video=local.name, measure={k: v for k, v in m.items() if k != "video"}, reject=m.get("reject"))
                except Exception as e:  # noqa: BLE001
                    entry["reject"] = f"clip failed ({type(e).__name__}: {e})"
            rec["clips"].append(entry)
            measures.append(entry)
            log(f"  {asset['key']} {c['kind']} seed {seed}: " + (f"rejected: {entry['reject']}" if entry.get("reject") else _one_line(entry["measure"], floating)))
    good = [e for e in measures if not e.get("reject")]
    h = float(render["height_units"] * asset["ref_scale"])
    if floating:
        rec["fit"] = _fit_floating(asset, reply, good, mass, render, notes)
        return rec
    # 4. the skeleton
    v, faces, _ = clip_mod.load_asset(Path(asset["path"]))
    v = v * asset["ref_scale"]; v[:, 1] -= v[:, 1].min()
    sk = sk_mod.build(v, faces, mass, asset["cls"], asset=asset["key"])
    f_prior = float(reply.get("sway_freq_hz") or 0.0) or sk_mod.frequency_prior(h, reply.get("stiffness_class", "medium"))
    z_prior = float(reply.get("damping_ratio") or 0.08)
    steady = [e for e in good if e["kind"] == "steady"] or good
    release = [e for e in good if e["kind"] == "gust_release"]
    target = dict(wind_ms=5.0, freq_hz=f_prior, amp_rad=None, damping_ratio=z_prior, source="prior")
    prov = dict(freq_hz="agent" if rec["agent"]["model"] else "prior", amp_rad="prior", damping_ratio="agent" if rec["agent"]["model"] else "prior")
    if steady:
        tops = [e["measure"]["top"] for e in steady]
        target["wind_ms"] = float(np.mean([e["wind_ms"] for e in steady])) or 5.0
        clear = [t["freq_hz"] for t in tops if not t.get("freq_unclear") and t["freq_hz"] > 0]
        if clear:
            target["freq_hz"] = float(np.median(clear)); prov["freq_hz"] = "video"
        target["amp_rad"] = float(np.median([t["amp_rad"] for t in tops])); prov["amp_rad"] = "video"
        target["source"] = "video"
    decs = [e["measure"].get("decay") for e in (release or steady)]
    decs = [d["damping_ratio"] for d in decs if d and d.get("damping_ratio") and d.get("r2", 0) >= 0.5]
    if decs:
        target["damping_ratio"] = float(np.median(decs)); prov["damping_ratio"] = "video"
    if target["amp_rad"] is None:
        # no clip: the sway a plant of this stiffness shows in a moderate breeze
        target["amp_rad"] = {"very flexible": 0.12, "flexible": 0.07, "medium": 0.04, "stiff": 0.02, "rigid": 0.008}.get(reply.get("stiffness_class", "medium"), 0.04)
    seconds = (clips.frames / clips.fps) if clips is not None else 7.0
    fit = sk_mod.fit(sk, target, seconds=seconds, fps=clips.fps if clips is not None else 24.0)
    fit["provenance"] = prov
    fit["prior"] = dict(freq_hz=round(f_prior, 3), damping_ratio=z_prior, stiffness_class=reply.get("stiffness_class"))
    fit["instance_scaling"] = "an instance s x the reference size: frequency x s^-0.6, mass x s^3, drag area x s^2, bend k x s^4 (then rescaled to that frequency)"
    rec["skeleton"] = sk_mod.public(sk)
    rec["fit"] = fit
    notes.extend(fit.get("clipped") or [])
    if compare and steady and clips is not None:
        try:
            _compare(out_dir / "compare.mp4", out_dir / steady[0]["video"], render, sk, asset["ref_scale"], fit["wind_ms"], clips.fps)
            rec["compare"] = "compare.mp4"
        except Exception as e:  # noqa: BLE001
            notes.append(f"no side-by-side ({type(e).__name__}: {e})")
    return rec


def _one_line(m: dict, floating: bool) -> str:
    if floating:
        return f"heave {m['heave']['freq_hz']:.2f} Hz rms {m['heave']['rms_units']:.3g} u, roll {m['roll']['freq_hz']:.2f} Hz rms {m['roll']['rms_rad']:.3f} rad"
    t = m["top"]
    d = m.get("decay") or {}
    return (f"top {t['freq_hz']:.2f} Hz (peak {t['peak_share']:.0%}), amp {t['amp_rad']:.4f} rad (mean {t['mean_rad']:+.4f}, sway {t['sway_rad']:.4f}), "
            f"zeta {d.get('damping_ratio')}, {m['points']} pts {m['survive']:.0%} held")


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
                out[f"{name}_hz"] = round(f, 3); out["provenance"][f"{name}_hz"] = "video"; out["source"] = "video"
            d = r.get("decay")
            if d and d.get("damping_ratio") and d.get("r2", 0) >= 0.5:
                out[f"{name}_damping_ratio"] = round(float(min(max(d["damping_ratio"], 0.02), 0.6)), 3)
                out["provenance"][f"{name}_damping"] = "video"; out["source"] = "video"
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
            device=None, log: Callable[[str], None] = print) -> dict:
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
    doc = dict(schema_version=SCHEMA_VERSION, run_id=run_dir.name, created=time.strftime("%Y-%m-%dT%H:%M:%S"), assets={})
    try:
        for a in assets:
            log(f"Dynamics Fit: {a['key']} ({a['cls']}, {a.get('instances')} instance(s), {a['size_m'][1]:.2f} m tall)")
            try:
                doc["assets"][a["key"]] = fit_asset(a, photo, out_dir / a["key"], clips, cache_dir, use_api=use_api, seeds=seeds, log=log)
            except Exception as e:  # noqa: BLE001
                doc["assets"][a["key"]] = dict(asset=a["key"], cls=a["cls"], error=f"{type(e).__name__}: {e}")
                log(f"  failed: {type(e).__name__}: {e}")
    finally:
        if clips is not None:
            clips.close()
            shutil.rmtree(out_dir / "tmp", ignore_errors=True)
    recs = list(doc["assets"].values())
    all_clips = [c for r in recs for c in r.get("clips") or []]
    doc["summary"] = dict(assets=len(recs), skeletons=sum(1 for r in recs if r.get("skeleton")),
                          clips=len(all_clips), clips_rejected=sum(1 for c in all_clips if c.get("reject")),
                          clips_generated=clips.made if clips else 0, video_seconds=round(clips.seconds if clips else 0.0, 1),
                          agent_usd=round(sum((r.get("agent") or {}).get("usd") or 0.0 for r in recs), 4),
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
