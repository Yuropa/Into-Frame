"""Does a generated clip keep time? The calibration that decides how far video is trusted.

Reference objects with known physics are put in an empty studio at a known scale, the video
model animates them, and the clip's time scale (clip seconds per real second) is read back:

    drop       a ball released at H metres: y = g t^2 / 2, and each bounce's flight time
    pendulum   a bob on a string of L metres: T = 2 pi sqrt(L / g)

A clock is usable when (a) most clips keep the reference physical (it falls on a parabola,
the string keeps its length), (b) the time scale agrees between seeds, and (c) it agrees
between sizes: a 1.5 m drop and a 3 m drop must give the same scale, i.e. the model's fall
time must go as sqrt(H) and its period as sqrt(L). (c) is the real test: a model that plays
every fall in the same number of frames has no physics, only a habit.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from physics.probes import fits, measure, shots

TAIL = (" The camera is completely static on a locked tripod. Plain empty studio, constant even lighting, "
        "no other objects, no people, nothing enters the frame. Shown in real time at normal speed, not slow motion.")
NEGATIVE = ("camera movement, panning, zooming, handheld shake, new objects, scenery, people, hands, animals, text, watermark, "
            "morphing, changing shape, growing, shrinking, flickering light, time-lapse, slow motion, slowed down, blurry, low quality")

CASES = [
    dict(name="drop_1.5m", kind="drop", height_m=1.5, span_m=2.6, diameter_m=0.24,
         prompt="An orange basketball is let go from rest in mid air, falls straight down under gravity, hits the hard concrete floor, bounces a few times, each bounce lower, and comes to rest."),
    dict(name="drop_3m", kind="drop", height_m=3.0, span_m=4.4, diameter_m=0.24,
         prompt="An orange basketball is let go from rest in mid air, falls straight down under gravity, hits the hard concrete floor, bounces a few times, each bounce lower, and comes to rest."),
    dict(name="pendulum_0.5m", kind="pendulum", length_m=0.5, span_m=1.6,
         prompt="A small red ball hangs on a thin string from a metal stand. It is released and swings freely from side to side as a pendulum, back and forth with a steady rhythm."),
    dict(name="pendulum_1.5m", kind="pendulum", length_m=1.5, span_m=3.0,
         prompt="A small red ball hangs on a thin string from a metal stand. It is released and swings freely from side to side as a pendulum, back and forth with a steady rhythm."),
]


def make_shot(case: dict, size=(640, 768)) -> dict:
    s = shots.studio(size, span_m=case["span_m"])
    shots.add_staff(s)
    if case["kind"] == "drop":
        shots.add_ball(s, case["height_m"], case["diameter_m"], x_share=0.55)
    else:
        shots.add_pendulum(s, case["length_m"], x_share=0.58, bob_m=max(0.08 * case["span_m"] / 1.6, 0.08))
    return s


def read_clip(case: dict, shot: dict, video: Path, fps: float) -> dict:
    frames = measure.decode(video, shot["size"])
    out = dict(case=case["name"], kind=case["kind"], frames=int(len(frames)))
    if case["kind"] == "drop":
        mk = shot["markers"]["ball"]
        tr = measure.follow_colour(frames, mk["colour"], mk["centre_px"], mk["radius_px"])
        out["seen"] = round(tr["seen"], 3); out["area_ratio"] = [round(a, 2) for a in tr.get("area_ratio", [0, 0])]
        if tr["seen"] < 0.85:
            out.update(ok=False, why=f"the ball is lost in {1 - tr['seen']:.0%} of frames")
            return out, frames, tr
        y = measure.fill(tr["y"])
        ff = fits.free_fall(y, fps, shot["px_per_m"], shot["ground_row"], mk["radius_px"])
        bn = fits.bounces(y, fps, shot["px_per_m"], shot["ground_row"], mk["radius_px"])
        out.update(fall=ff, bounces=bn, ok=bool(ff.get("ok")), why=ff.get("why"), time_scale=ff.get("time_scale"),
                   time_scale_if_trusted=ff.get("time_scale_if_trusted"))
        if not (0.6 <= out["area_ratio"][0] and out["area_ratio"][1] <= 1.6):
            out["length_note"] = f"the ball's size changes x{math.sqrt(out['area_ratio'][0]):.2f}-{math.sqrt(out['area_ratio'][1]):.2f}"
    else:
        mk = shot["markers"]["pendulum"]
        L = mk["length_px"]; th = mk["start_rad"]
        start = (mk["pivot_px"][0] + L * math.sin(th), mk["pivot_px"][1] + L * math.cos(th))
        tr = measure.follow_colour(frames, mk["colour"], start, 8.0)
        pd = fits.pendulum(tr["x"], tr["y"], fps, mk["pivot_px"], L, mk["length_m"])
        out.update(pendulum=pd, ok=bool(pd.get("ok")), why=pd.get("why"), time_scale=pd.get("time_scale"),
                   time_scale_if_trusted=pd.get("time_scale_if_trusted"), seen=pd.get("seen"))
    return out, frames, tr


def run(out_dir: Path, clips, seeds=(0, 1, 2, 3), cases=None, log: Callable[[str], None] = print) -> dict:
    """Generate and read every case x seed. `clips` is a pipeline.dynamics.fit.ClipMaker."""
    import shutil
    from PIL import Image
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in (cases or CASES):
        shot = make_shot(case)
        Image.fromarray(shot["image"]).save(out_dir / f"{case['name']}_first.png")
        for seed in seeds:
            video = clips.make(shot["image"], case["prompt"] + TAIL, seed=seed, negative=NEGATIVE)
            local = out_dir / f"{case['name']}_s{seed}.mp4"
            shutil.copyfile(video, local)
            rec, frames, tr = read_clip(case, shot, local, clips.fps)
            rec["seed"] = seed; rec["video"] = local.name

            def overlay(i, bgr, tr=tr):
                import cv2
                if np.isfinite(tr["x"][i]):
                    cv2.circle(bgr, (int(tr["x"][i]), int(tr["y"][i])), 10, (0, 255, 0), 2)
            measure.contact_sheet(frames, clips.fps, overlay=overlay).save(out_dir / f"{case['name']}_s{seed}.jpg", quality=85)
            rows.append(rec)
            log(f"  {case['name']} seed {seed}: ok={rec['ok']} time_scale={rec.get('time_scale')} (if trusted {rec.get('time_scale_if_trusted')}) {rec.get('why') or ''}")
            (out_dir / "calibration.json").write_text(json.dumps(dict(rows=rows, summary=summarise(rows)), indent=1))
    doc = dict(rows=rows, summary=summarise(rows))
    (out_dir / "calibration.json").write_text(json.dumps(doc, indent=1))
    return doc


def summarise(rows: list[dict]) -> dict:
    """Per case and per kind: how many clips kept the reference physical, and the spread of the
    time scale among those; then the verdict."""
    out: dict = dict(cases={}, kinds={})
    for name in sorted({r["case"] for r in rows}):
        rs = [r for r in rows if r["case"] == name]
        ok = [r for r in rs if r["ok"]]
        out["cases"][name] = dict(clips=len(rs), usable=len(ok), failure_rate=round(1 - len(ok) / len(rs), 3),
                                  time_scale=fits.summarise_scales([r["time_scale"] for r in ok]),
                                  time_scale_all=fits.summarise_scales([r.get("time_scale_if_trusted") for r in rs]),
                                  why=[r["why"] for r in rs if not r["ok"]])
    for kind in sorted({r["kind"] for r in rows}):
        rs = [r for r in rows if r["kind"] == kind]
        ok = [r for r in rs if r["ok"]]
        k = dict(clips=len(rs), usable=len(ok), failure_rate=round(1 - len(ok) / len(rs), 3),
                 time_scale=fits.summarise_scales([r["time_scale"] for r in ok]))
        meds = {n: c["time_scale"].get("median") for n, c in out["cases"].items() if n.startswith(kind) and c["time_scale"].get("n")}
        if len(meds) >= 2:
            v = list(meds.values())
            k["size_ratio"] = round(max(v) / min(v), 3)                 # 1.0: the scale does not depend on size, as physics says
            k["by_size"] = meds
        if kind == "drop":
            es = [r["bounces"]["restitution"] for r in rs if (r.get("bounces") or {}).get("ok") and r["bounces"].get("count", 0) >= 1]
            k["restitution"] = fits.summarise_scales(es)
            fl = [s for r in rs for s in ((r.get("bounces") or {}).get("flight_time_scales") or [])]
            k["bounce_flight_time_scale"] = fits.summarise_scales(fl)
        out["kinds"][kind] = k
    out["verdict"] = verdict(out)
    return out


def verdict(summary: dict, max_failure: float = 0.34, max_cv: float = 0.15, max_size_ratio: float = 1.2) -> dict:
    """A reference is a usable clock when it fails in at most a third of clips, its time scale
    varies by at most 15% between usable clips, and two sizes agree within 20%."""
    out = {}
    for kind, k in summary["kinds"].items():
        ts = k["time_scale"]
        reasons = []
        if k["failure_rate"] > max_failure:
            reasons.append(f"{k['failure_rate']:.0%} of clips do not keep it physical")
        if ts.get("n", 0) < 3:
            reasons.append(f"only {ts.get('n', 0)} usable clips")
        elif ts["cv"] > max_cv:
            reasons.append(f"the time scale varies {ts['cv']:.0%} between clips ({ts['min']}-{ts['max']})")
        if k.get("size_ratio") and k["size_ratio"] > max_size_ratio:
            reasons.append(f"two sizes disagree x{k['size_ratio']:.2f}: the fall or swing does not scale as sqrt(size)")
        out[kind] = dict(usable=not reasons, reasons=reasons)
    out["trust_video_time"] = any(v["usable"] for v in out.values())
    return out
