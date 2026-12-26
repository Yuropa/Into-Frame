"""A wind sweep: the same plant at a ladder of wind strengths, read together.

One clip of a plant in "a gale" says little: a video model has no wind speed, and a clip
exaggerates. A ladder of clips that differ only in the wind named (the same first frame, the
same seed, the same words around it) says something a single clip cannot: how the plant's
response grows with the wind. Its shape is the reading; its level is not.

    plan_step(block, ctx, ms)        the first frame (the studio render, or the photo's crop) and the prompt for one step
    read_step(render, video, fps)    what one clip shows: the steady lean (a pose), the sway about it, the ring-down
                                     where there is one, the crown against the trunk, and whether it is still whole
    validity(steps)                  whether the lean rises with the wind along the ladder; if not, the model ignored
                                     the wind and the sweep says nothing
    fit(seeds)                       lean(v) over every seed: an increasing (isotonic) fit, then lean ~ v^n.
                                     n = 2 is a linear spring in drag (lean ~ v^2 / k); a plant that streamlines
                                     (reconfiguration) or stiffens leans less than that at high wind, n < 2.
                                     The curve is stored as the stiffness relative to its value at REF_MS,
                                     k(v) / k(REF) = (v / REF)^(2 - n): the prior or the agent keeps the absolute
                                     level (freq_hz, the slice's ampRad), the video gives only the shape
    updates(block, fitted)           skeleton.wind_curve, and the furthest it leaned while whole as the joints' limit
    anchor_render(render, video)     the ladder's first frame from a calm clip's settled last frame (run(anchor=True)),
                                     so the model has no plain render to redraw differently at every rung
    run(block, ctx, clips, ...)      the whole sweep on one object; one agent review per seed's ladder

Every reading is a pose, a ratio of poses or a count, so the clip's speed does not enter.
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

from physics.probes import measure

LADDER = (2.0, 5.0, 9.0, 14.0, 20.0)       # m/s at the plant: light breeze to gale
REF_MS = 5.0                               # the curve is 1 here (plant.py REF_WIND; the slices' usual windMs)
# Beaufort's names, by the top of each force's band (m/s at 10 m; here read as the wind at the plant)
BEAUFORT = ((0.5, 0, "calm air"), (1.5, 1, "light air"), (3.3, 2, "a light breeze"), (5.4, 3, "a gentle breeze"), (7.9, 4, "a moderate breeze"),
            (10.7, 5, "a fresh breeze"), (13.8, 6, "a strong breeze"), (17.1, 7, "a near gale"), (20.7, 8, "a gale"), (24.4, 9, "a strong gale"),
            (28.4, 10, "a storm"), (99.0, 11, "a violent storm"))
# what the fit may say and still be a plant: lean ~ v^n
EXPONENT = (0.3, 3.5)
STIFF_SCALE = (0.25, 8.0)
# torn-off leaves and pieces: read as the wind's only where there are some (a share of the plant's area), and then
# most of them must be downwind of the foot; a clip that blows them the other way is not showing the wind it was asked for
DEBRIS_READ = 0.01
# a first frame that is the model's own drawing (anchor_render) leaves it nothing to redraw: a rung that still
# changes the plant's size by more than this is not the same plant
ANCHORED_HEIGHT = (0.85, 1.18)
ANCHORED_AREA = (0.7, 1.35)
DEBRIS_LEE = 0.4
SIZE = (1024, 640)                          # room downwind (to the right) for a deep lean


def wind_phrase(ms: float) -> str:
    lim, force, name = next(b for b in BEAUFORT if ms <= b[0])
    return f"{name} (Beaufort force {force}, about {ms:.0f} m/s)"


# The words around the wind, the same at every rung. "plain" names the wind and nothing else. "visible" also says,
# at every rung alike, that the wind is seen acting on the crown, and it leaves out the probes' usual "locked tripod",
# which LTX-2 drew as a tripod in the frame. Either way, the prompt never says how far the plant should lean.
# "words" is "visible" with the wind named by Beaufort's word alone: with "(Beaufort force 2, about 2 m/s)" in the
# prompt Cosmos-Predict2.5 drew the numbers into the frame as a caption, with streak lines and a leaf on a string.
STYLES = ("plain", "visible", "words")
TAIL_VISIBLE = (" The camera does not move at all. Plain empty studio background, constant even lighting, no other objects, no people, "
                "no equipment, nothing enters the frame. Shown in real time at normal speed, not slow motion.")


def plan_step(block: dict, ctx: dict, ms: float) -> dict:
    """One rung: the same first frame at every step (ctx["sweep_render"]), and a prompt that differs only in
    the wind named. The prompt never says how far it should lean: that is what is read."""
    from physics.probes.library import TAIL, plant_name
    r = ctx["sweep_render"]
    nm = plant_name(block)
    tall = float(block["size_m"][1])
    style = ctx.get("sweep_style") or "plain"
    w = wind_phrase(ms).split(" (")[0] if style == "words" else wind_phrase(ms)
    w = w[0].upper() + w[1:]
    if style in ("visible", "words"):
        prompt = (f"A single {nm}, {tall:.1f} metres tall, rooted in plain flat ground, seen from the side. {w} blows from the left the whole time, "
                  f"and its force is plain to see in the crown, the branches and the leaves, exactly as much as that wind would move a real {nm} of its size. "
                  f"It is the same {nm} throughout, with the same leaves, shape and size. Only the wind moves it.")
        tail = TAIL_VISIBLE
    else:
        prompt = (f"A single {nm}, {tall:.1f} metres tall, rooted in plain flat ground, seen from the side. {w} "
                  f"blows steadily from the left the whole time. The {nm} moves exactly as a real {nm} of its size would in that wind. "
                  f"It is the same {nm} throughout, with the same leaves, shape and size. Only the wind moves it.")
        tail = TAIL
    return dict(shot=dict(image=r["image"], background=r["background"], size=r["size"], render=r), prompt=prompt, tail=tail,
                meta=dict(wind_ms=float(ms), style=style))


def sweep_render(ctx: dict) -> dict:
    """The studio render every step starts from (wide: room for it to lean downwind)."""
    if ctx.get("sweep_render") is None:
        from pipeline.dynamics import clip as clip_mod
        ctx["sweep_render"] = clip_mod.render_asset(Path(ctx["path"]), size=SIZE)
    return ctx["sweep_render"]


def save_render(r: dict, path: Path) -> None:
    np.savez_compressed(path, image=r["image"], mask=r["mask"], background=r["background"], base_px=np.asarray(r["base_px"], float),
                        size=np.asarray(r["size"], int), px_per_unit=float(r["px_per_unit"]), height_units=float(r["height_units"]),
                        anchored=bool(r.get("anchored", False)))


def load_render(path: Path) -> dict:
    z = np.load(path)
    return dict(image=z["image"], mask=z["mask"].astype(bool), background=z["background"], base_px=tuple(float(x) for x in z["base_px"]),
                size=tuple(int(x) for x in z["size"]), px_per_unit=float(z["px_per_unit"]), height_units=float(z["height_units"]),
                anchored=bool(z["anchored"]) if "anchored" in z.files else False)


def anchor_render(render: dict, video: Path, fps: float) -> tuple[Optional[dict], str]:
    """The first frame for the ladder taken from a calm clip the model made from the render: its settled last frame,
    the model's own drawing of the plant. A video model given a plain render often opens by cross-fading to a
    picture of its own, and redraws it differently at every rung (a bigger crown here, a darker one there), so
    the rungs no longer show one plant; started from its own drawing it has nothing to redraw. (None, why) where
    the calm clip is no good for it: unread, redrawn at another size, shedding, leaning or broken."""
    rd = read_step(render, video, fps)
    if not rd.get("ok") or rd.get("whole") is False or rd.get("lean_deg") is None:
        return None, f"the calm clip is not read ({rd.get('why') or rd.get('outcome')})"
    if (rd.get("debris") or {}).get("share", 0.0) >= DEBRIS_READ:
        return None, "the calm clip sheds leaves"
    if abs(rd["lean_deg"]) > 5.0 or abs(rd.get("peak_deg") or 0.0) > 10.0:
        return None, f"the plant leans {rd['lean_deg']:+.1f} deg in the calm clip"
    frames = measure.decode(Path(video), render["size"])
    last = frames[-1]
    root, back = measure.rooted_silhouette(last, render["mask"], render["base_px"])
    dy = np.nonzero(render["mask"])[0]; ry = np.nonzero(root)[0]
    if len(ry) < 50:
        return None, "the calm clip's last frame has no plant on its foot"
    hr = (render["base_px"][1] - np.percentile(ry, 1.0)) / max(render["base_px"][1] - np.percentile(dy, 1.0), 1.0)
    if not measure.REDRAWN_HEIGHT[0] <= hr <= measure.REDRAWN_HEIGHT[1]:
        return None, f"the calm clip draws it x{hr:.2f} the height"
    out = dict(render, image=np.ascontiguousarray(last), mask=root, background=back, anchored=True)
    return out, f"the last frame of a calm clip ({Path(video).name}: settled from {rd['settle']['start_s']:.1f} s, lean {rd['lean_deg']:+.1f} deg, height x{hr:.2f} the render)"


def anchor_from_calm(block: dict, ctx: dict, clips, out_dir: Path, seeds=(0,), ladder=LADDER, fps: float = 24.0,
                     log: Callable[[str], None] = print) -> tuple[dict, dict]:
    """(ctx with the anchored first frame where the calm clip gives one, a record of it). The calm clip is the ladder's
    lowest rung from the plain render on the first seed, at the clip maker's own length, so the sweep and the ramp
    share it (and a cached one is found)."""
    from physics.probes import library
    r0 = sweep_render(ctx)
    plan = plan_step(block, ctx, min(ladder))
    try:
        calm = clips.make(plan["shot"]["image"], plan["prompt"] + plan["tail"], seed=int(seeds[0]), negative=library.NEGATIVE)
        shutil.copyfile(calm, Path(out_dir) / "anchor_calm.mp4")
        ra, why = anchor_render(r0, Path(out_dir) / "anchor_calm.mp4", fps)
    except FileNotFoundError as exc:
        ra, why = None, str(exc)
    anchored = dict(used=ra is not None, why=why, calm_prompt=plan["prompt"])
    log(f"  {block['key']} sweep anchor: " + (why if ra is not None else f"not used, the render stays the first frame ({why})"))
    if ra is not None:
        save_render(ra, Path(out_dir) / "anchor.npz")
        from PIL import Image
        Image.fromarray(ra["image"]).save(Path(out_dir) / "anchor.png")
        ctx = dict(ctx, sweep_render=ra)
    return ctx, anchored


# ── one clip ────────────────────────────────────────────────────────────────

def _decay_z(dec: Optional[dict]) -> Optional[float]:
    if not dec or not dec.get("damping_ratio") or dec.get("peaks", 0) < 3 or dec.get("r2", 0) < 0.5:
        return None
    z = float(dec["damping_ratio"])
    return z if 0.005 <= z <= 0.9 else None


def read_step(render: dict, video: Path, fps: float) -> dict:
    """{"ok", "why", "lean_deg" (signed, + downwind: its steady pose over the settled clip's second half),
    "sway_deg" (the sway about that), "peak_deg", "whole": True | False | None, "outcome", "debris"
    (leaves and pieces torn off: their area as a share of the plant's, and how many, over the settled
    clip), "damping_ratio" (a ring-down, rarely in a steady wind), "crown", "settle"}.

    The reading needs no frame of reference from the clip itself, so it holds for any video model:
      - an opening re-draw (a cross-fade from the plain render to the model's own, more detailed plant,
        another plant sliding in, a repainted backdrop) is found from where the silhouette's frame-to-frame
        change settles (measure.settle) and skipped; the plant as the clip settles on it is the reference;
      - only the plant's main connected part, the one on its foot, is read: torn-off leaves blowing
        downwind are counted apart, as debris;
      - the lean is the pose itself, the upper part's angle about the foot (measure._far_lean), less the
        same angle in the drawn first frame (the plant's own asymmetry), never against a first frame
        that may show another drawing.
    ok is False where the clip says nothing about the plant (redrawn at another size, too little left after
    the re-draw, scenery added); a plant that broke or went over is an ok reading with whole False and no lean."""
    from pipeline.dynamics import clip as clip_mod
    from physics.probes.library import crown_over_trunk
    video = Path(video)
    frames = measure.decode(video, render["size"])
    st = measure.standing(frames, render["mask"], render["base_px"], settle_at="auto")
    fl = measure.failure(st, redraw_ok=True)
    se = st["settle"]
    s0, end = int(se["start"]), int(se["end"])
    out: dict = dict(ok=False, why=None, outcome=fl.get("outcome"), failure_why=fl.get("why"),
                     redrawn=[round(float(st["h0_vs_drawn"]), 2), round(float(st["a0_vs_drawn"]), 2)],
                     settle=dict(start=s0, end=end, start_s=round(s0 / fps, 2), why=se["why"], flutter=se["base"]))
    lab = np.asarray(st["lean_abs"], float)[s0:end]
    rel = lab - float(st["lean_drawn"])
    loose, pieces = np.asarray(st["loose"], float)[s0:end], np.asarray(st["pieces"], float)[s0:end]
    lee = np.asarray(st["loose_lee"], float)[s0:end]
    if len(loose):
        out["debris"] = dict(share=round(float(np.median(loose)), 4), peak_share=round(float(np.percentile(loose, 95)), 4),
                             pieces=round(float(np.median(pieces)), 1), downwind=round(float(lee.sum() / max(loose.sum(), 1e-9)), 3))
    if end - s0 < 1.5 * fps:
        out["why"] = f"only {(end - s0) / fps:.1f} s of the clip after its opening re-draw ({se['why']})"
        return out
    hb, ab = (ANCHORED_HEIGHT, ANCHORED_AREA) if render.get("anchored") else (measure.REDRAWN_HEIGHT, measure.REDRAWN_AREA)
    if not hb[0] <= st["h0_vs_drawn"] <= hb[1] or not ab[0] <= st["a0_vs_drawn"] <= ab[1]:
        out["why"] = f"the plant is redrawn at another size (height x{st['h0_vs_drawn']:.2f}, area x{st['a0_vs_drawn']:.2f} the drawn one)"
        return out
    intr = np.asarray(st["intruder"], float)[s0:end]
    if (intr > 0.12).sum() >= 3 or (len(intr) and np.median(intr > 0.05) > 0):
        out["why"] = "something enters the picture after the plant settles"
        return out
    db = out.get("debris") or {}
    if db.get("share", 0.0) >= DEBRIS_READ and db.get("downwind", 1.0) < DEBRIS_LEE:
        out["why"] = f"its torn-off leaves blow into the wind (only {db['downwind']:.0%} of them downwind): the clip's motion is not the wind's"
        return out
    if fl.get("ok") and fl["outcome"] in ("snapped", "over"):
        out.update(ok=True, whole=False)
        return out
    h = rel[len(rel) // 2:]
    good = np.isfinite(h)
    if good.sum() < max(8, 0.6 * len(h)):
        out["why"] = "the plant's foot is lost in the settled clip"
        return out
    hv = h[good]; t = np.arange(len(h))[good]
    trend = np.polyval(np.polyfit(t, hv, 1), t) if len(hv) >= 4 else np.full(len(hv), hv.mean())
    allv = rel[np.isfinite(rel)]
    pk = float(np.percentile(np.abs(allv), 98))
    out.update(ok=True, why=None, whole=True if fl.get("outcome") == "bent" else None, lean_deg=round(float(np.median(hv)), 3),
               lean_abs_deg=round(float(np.nanmedian(lab[len(lab) // 2:])), 3), lean_drawn_deg=round(float(st["lean_drawn"]), 3),
               sway_deg=round(float(np.std(hv - trend)), 3), peak_deg=round(pk if np.median(hv) >= 0 else -pk, 3),
               damping_ratio=None, crown=None)
    # the crown's own frequency and a ring-down need tracked bands against a frame: read only where the clip keeps one
    try:
        m = clip_mod.measure(video, render, fps=fps, floating=False)
        if not m.get("reject"):
            out.update(damping_ratio=_decay_z(m.get("decay")), crown=crown_over_trunk(m.get("bands")), notes=m.get("notes"))
        else:
            out["notes"] = [f"bands not read: {m['reject']}"]
    except Exception as exc:  # noqa: BLE001
        out["notes"] = [f"bands not read ({type(exc).__name__})"]
    return out


# ── the ladder read together ────────────────────────────────────────────────

def spearman(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or np.ptp(y) == 0 or np.ptp(x) == 0:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(float); ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def isotonic(y, w=None) -> np.ndarray:
    """The non-decreasing sequence nearest y in weighted least squares (pool adjacent violators)."""
    y = [float(v) for v in y]; w = [1.0] * len(y) if w is None else [float(v) for v in w]
    blocks = []                                # [value, weight, count]
    for v, ww in zip(y, w):
        blocks.append([v, ww, 1])
        while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
            a, b = blocks.pop(), blocks.pop()
            wt = a[1] + b[1]
            blocks.append([(a[0] * a[1] + b[0] * b[1]) / wt, wt, a[2] + b[2]])
    return np.concatenate([[b[0]] * b[2] for b in blocks]) if blocks else np.zeros(0)


def _wmedian(vals, w) -> float:
    """The weighted median; with equal weights, numpy's median."""
    v, w = np.asarray(vals, float), np.asarray(w, float)
    if np.ptp(w) == 0:
        return float(np.median(v))
    o = np.argsort(v); v, w = v[o], w[o]
    c = np.cumsum(w) - 0.5 * w
    return float(np.interp(0.5 * w.sum(), c, v))


def validity(steps: list[dict], min_steps: int = 4, min_rise_deg: float = 1.0, min_ratio: float = 2.0, min_rho: float = 0.7) -> dict:
    """Whether one ladder (or the pooled ladder) shows a lean that rises with the wind.
    steps: [{"ms", "lean_deg", "whole"}] (ok readings only; a step where it broke carries no lean).
    {"ok", "why", "rho", "rise_deg", "ratio"}. Not ok: the model ignored the wind (flat or falling),
    leaned the wrong way, or too few rungs were readable."""
    s = sorted([x for x in steps if x.get("lean_deg") is not None], key=lambda x: x["ms"])
    out: dict = dict(ok=False, why=None, steps=len(s))
    if len(s) < min_steps:
        out["why"] = f"{len(s)} readable rung(s): too few to see a trend"
        return out
    v = np.array([x["ms"] for x in s]); L = np.array([x["lean_deg"] for x in s])
    lo = float(np.mean(L[:2])); hi = float(np.mean(L[-2:]))
    rho = spearman(v, L)
    out.update(rho=round(rho, 3), rise_deg=round(hi - lo, 3), ratio=round(hi / lo, 3) if lo > 1e-3 else None, span_ms=[float(v[0]), float(v[-1])])
    into = float(L.min())
    if hi <= 0:
        out["why"] = f"it leans into the wind or not at all at the top of the ladder ({hi:.2f} deg)"
    elif into < -max(0.5, 0.25 * hi):
        out["why"] = f"it leans {-into:.2f} deg into the wind at {v[int(np.argmin(L))]:g} m/s: the clip's motion is not the wind's"
    elif rho < min_rho:
        out["why"] = f"the lean does not rise with the wind (rank correlation {rho:.2f})"
    elif hi - lo < min_rise_deg:
        out["why"] = f"the lean rises only {hi - lo:.2f} deg from the bottom of the ladder to the top"
    elif lo > 1e-3 and hi / lo < min_ratio:
        out["why"] = f"the lean at the top is only x{hi / lo:.2f} the lean at the bottom: the wind barely matters"
    elif v[-1] / v[0] < 3.0:
        out["why"] = "the readable rungs span too little wind"
    else:
        out["ok"] = True
    return out


def power_fit(v, L, w=None) -> dict:
    """lean = a v^n in log-log over the rungs that lean at all: {"n", "a", "r2", "space"}.
    Where fewer than three rungs lean measurably (a plant that barely moves in a breeze: lean ~ v^2 is a twentieth of
    a degree at 2 m/s for 5 degrees at 20, under any clip's flutter) but two do and four or more were read, the fit is
    made in degrees instead, over every rung: the rungs that read about zero then hold the curve down at low wind
    rather than being dropped ("space": "linear"; n on a grid over EXPONENT, a in closed form)."""
    v, L = np.asarray(v, float), np.asarray(L, float)
    w = np.ones(len(v)) if w is None else np.asarray(w, float)
    keep = L > 0.1
    if keep.sum() < 3:
        if keep.sum() < 2 or len(v) < 4:
            return dict(n=None, a=None, r2=0.0)
        best = None
        for n in np.arange(EXPONENT[0], EXPONENT[1] + 1e-9, 0.01):
            x = v ** n
            a = float((w * x * L).sum() / max((w * x * x).sum(), 1e-12))
            sse = float((w * (L - a * x) ** 2).sum())
            if a > 0 and (best is None or sse < best[2]):
                best = (float(n), a, sse)
        if best is None:
            return dict(n=None, a=None, r2=0.0)
        ss = float((w * (L - np.average(L, weights=w)) ** 2).sum())
        return dict(n=best[0], a=best[1], r2=1.0 - best[2] / max(ss, 1e-12), space="linear")
    x, y, ww = np.log(v[keep]), np.log(L[keep]), w[keep]
    n, c = np.polyfit(x, y, 1, w=np.sqrt(ww))
    f = np.polyval([n, c], x)
    ss = float((ww * (y - np.average(y, weights=ww)) ** 2).sum())
    r2 = 1.0 - float((ww * (y - f) ** 2).sum()) / max(ss, 1e-12)
    return dict(n=float(n), a=float(math.exp(c)), r2=float(r2), space="log")


def fit(seeds: list[list[dict]], prior_damping: Optional[float] = None, ladder=LADDER) -> dict:
    """Every seed's ladder together. seeds: per seed, its rungs [{"ms", "ok", "lean_deg", "sway_deg", "whole",
    "damping_ratio", "peak_deg", "crown"}]. Returns {"ok", "why", "per_seed": [validity], "pooled": validity,
    "lean_deg" (per rung, the seeds' median), "iso" (its increasing fit), "n", "r2", "n_spread", "conf",
    "curve": {"ref_ms", "ms", "stiffness_scale", "damping_ratio", "damping_src", "exponent", "fail_ms" | "survives_ms"},
    "max_lean_whole_deg"}. Not ok: nothing is changed."""
    out: dict = dict(ok=False, why=None)
    per = [validity([r for r in s if r.get("ok")]) for s in seeds]
    out["per_seed"] = per
    good = [s for s, p in zip(seeds, per) if p["ok"]]
    rungs = sorted({float(r["ms"]) for s in seeds for r in s})
    med, wts = [], []
    for ms in rungs:
        rs = [r for s in seeds for r in s if r.get("ok") and r["ms"] == ms and r.get("lean_deg") is not None]
        vals = [r["lean_deg"] for r in rs]; ww = [float(r.get("weight") or 1.0) for r in rs]     # a rung read on a redrawn crown counts less
        med.append(_wmedian(vals, ww) if vals else None); wts.append(float(sum(ww)))
    out["lean_deg"] = {f"{ms:g}": (round(m, 3) if m is not None else None) for ms, m in zip(rungs, med)}
    pooled = validity([dict(ms=ms, lean_deg=m) for ms, m in zip(rungs, med) if m is not None])
    out["pooled"] = pooled
    sw = {ms: [r["sway_deg"] for s in seeds for r in s if r.get("ok") and r["ms"] == ms and r.get("sway_deg") is not None] for ms in rungs}
    out["sway_deg"] = {f"{ms:g}": round(float(np.median(v)), 3) for ms, v in sw.items() if v}
    if len(out["sway_deg"]) >= 3:                    # recorded only: the sway about the lean, does it grow with the wind
        out["sway_rho"] = round(spearman([float(k) for k in out["sway_deg"]], list(out["sway_deg"].values())), 3)
    # recorded only: leaves and pieces torn off per rung (their area as a share of the plant's), does it grow with the wind
    db = {ms: [r["debris"]["share"] for s in seeds for r in s if r.get("ok") and r["ms"] == ms and r.get("debris")] for ms in rungs}
    out["debris_share"] = {f"{ms:g}": round(float(np.median(v)), 4) for ms, v in db.items() if v}
    if len(out["debris_share"]) >= 3:
        out["debris_rho"] = round(spearman([float(k) for k in out["debris_share"]], list(out["debris_share"].values())), 3)
    need = max(1, math.ceil(len(seeds) / 2))
    if not pooled["ok"]:
        out["why"] = "the seeds together: " + str(pooled["why"])
        return out
    if len(good) < need:
        out["why"] = f"{len(good)} of {len(seeds)} seed(s) show the lean rising with the wind (need {need}): " + "; ".join(str(p["why"]) for p in per if not p["ok"])
        return out
    v = np.array([ms for ms, m in zip(rungs, med) if m is not None]); L = np.array([m for m in med if m is not None])
    w = np.array([c for c, m in zip(wts, med) if m is not None], float)
    iso = isotonic(L, w)
    out["iso"] = {f"{a:g}": round(float(b), 3) for a, b in zip(v, iso)}
    pf = power_fit(v, iso, w)
    ns = []
    for s in good:
        rs = sorted([r for r in s if r.get("ok") and r.get("lean_deg") is not None], key=lambda r: r["ms"])
        q = power_fit([r["ms"] for r in rs], isotonic([r["lean_deg"] for r in rs]))
        if q["n"] is not None:
            ns.append(q["n"])
    out.update(n=None if pf["n"] is None else round(pf["n"], 3), r2=round(pf["r2"], 3), n_seeds=[round(x, 3) for x in ns],
               n_spread=round(float(np.ptp(ns)), 3) if len(ns) > 1 else None)
    if pf["n"] is None or not EXPONENT[0] <= pf["n"] <= EXPONENT[1]:
        out["why"] = f"lean ~ v^{pf['n']}: no plant answers the wind like that"
        return out
    n = pf["n"]
    spread = out["n_spread"] if out["n_spread"] is not None else 0.6          # one seed: as unsure as a wide spread
    used = [r for s in good for r in s if r.get("ok") and r.get("lean_deg") is not None]
    redrawn = sum(float(r.get("weight") or 1.0) < 1.0 for r in used) / max(len(used), 1)
    out["redrawn_share"] = round(redrawn, 3)
    conf = float(np.clip(0.15 + 0.3 * max(pf["r2"], 0.0) - 0.25 * min(spread, 1.0) + 0.05 * (len(good) - 1)
                         - (0.05 if pf.get("space") == "linear" else 0.0)                       # two rungs that lean: less sure
                         - 0.1 * redrawn, 0.1, 0.45))                                           # read on redrawn crowns: less sure
    out["fit_space"] = pf.get("space")
    out["conf"] = round(conf, 3)
    ms = [float(x) for x in ladder]
    k = [float(np.clip((x / REF_MS) ** (2.0 - n), *STIFF_SCALE)) for x in ms]
    # damping: a ring-down at two or more rungs gives its trend with the wind; otherwise the block's own, unchanged
    zs = [(float(r["ms"]), float(r["damping_ratio"])) for s in good for r in s if r.get("ok") and r.get("damping_ratio")]
    if len({a for a, _ in zs}) >= 2:
        za, zb = np.polyfit([a for a, _ in zs], [b for _, b in zs], 1)
        zcol = [float(np.clip(za * x + zb, 0.01, 0.9)) for x in ms]; zsrc = f"ring-downs at {len(zs)} rung(s), a line in wind speed"
    else:
        zcol = [float(prior_damping)] * len(ms) if prior_damping else None
        zsrc = "not read (no ring-down in a steady wind): the block's own damping at every speed"
    curve = dict(ref_ms=REF_MS, ms=ms, stiffness_scale=[round(x, 4) for x in k], exponent=round(n, 3), damping_src=zsrc)
    if zcol:
        curve["damping_ratio"] = [round(x, 4) for x in zcol]
    # failure: the lowest rung at which most seeds that reach it show it down; whole on every rung below
    fails = {}
    for ms_ in rungs:
        wh = [r.get("whole") for s in seeds for r in s if r.get("ok") and r["ms"] == ms_]
        fails[ms_] = (sum(x is False for x in wh), len(wh))
    first = next((m_ for m_ in rungs if fails[m_][1] and fails[m_][0] > fails[m_][1] / 2), None)
    whole_below = first is not None and all(fails[m_][0] == 0 for m_ in rungs if m_ < first) \
        and all(fails[m_][0] > fails[m_][1] / 2 for m_ in rungs if m_ > first and fails[m_][1])     # and down on every rung above
    if first is not None and whole_below and rungs.index(first) > 0:
        prev = rungs[rungs.index(first) - 1]
        curve["fail_ms"] = round(math.sqrt(prev * first), 2)
        curve["fail_note"] = f"whole up to {prev:g} m/s, down at {first:g} m/s in {fails[first][0]} of {fails[first][1]} clip(s)"
    elif first is None:
        top = max((m_ for m_ in rungs if fails[m_][1] and fails[m_][0] == 0), default=None)
        if top is not None:
            curve["survives_ms"] = float(top)
    else:
        curve["fail_note"] = "down at some rungs but not in order: no failure speed"
    out["curve"] = curve
    whole_peaks = [abs(r["peak_deg"]) for s in good for r in s if r.get("ok") and r.get("whole") is not False and r.get("peak_deg") is not None]
    out["max_lean_whole_deg"] = round(float(np.percentile(whole_peaks, 90)), 2) if whole_peaks else None
    crowns = [r["crown"]["ratio"] for s in good for r in s if r.get("ok") and r.get("crown")]
    if len(crowns) >= 3 and np.std(crowns) < 0.25 * np.median(crowns):
        out["crown_over_trunk"] = round(float(np.median(crowns)), 3)
        out["crown_n"] = len(crowns)
    out["ok"] = True
    return out


def updates(block: dict, fitted: dict) -> list[dict]:
    """What a fitted sweep changes, in base.apply's form."""
    if not fitted.get("ok"):
        return []
    c = fitted["curve"]; conf = float(fitted["conf"])
    ups = [dict(path=["skeleton", "wind_curve"], value=c, kind="ratio", conf=conf,
                note=f"lean ~ v^{fitted['n']:.2f} over a {sum(v is not None for v in fitted['lean_deg'].values())}-rung wind ladder (r2 {fitted['r2']:.2f}, seeds' n {fitted.get('n_seeds')}): "
                     f"the stiffness against the wind relative to {REF_MS:g} m/s; the level stays the block's")]
    sk = block.get("skeleton") or {}
    lim = (3.0, 80.0) if sk.get("archetype") == "cantilever" else (5.0, 150.0)
    mx = fitted.get("max_lean_whole_deg")
    if mx is not None and mx >= lim[0]:
        ups.append(dict(path=["skeleton", "max_deflection_deg"], value=float(np.clip(mx, *lim)), kind="angle", conf=min(conf + 0.05, 0.5), unit="deg",
                        note=f"the furthest its top leaned while whole across the ladder ({mx:.1f} deg, 90th percentile): a limit, clips exaggerate"))
    if fitted.get("crown_over_trunk") and sk.get("archetype") == "cantilever" and 1.05 <= fitted["crown_over_trunk"] <= 4.0:
        ups.append(dict(path=["skeleton", "crown_over_trunk"], value=float(fitted["crown_over_trunk"]), kind="ratio", conf=0.4,
                        note=f"the crown's sway frequency over the trunk's, median of {fitted['crown_n']} rungs that agree"))
    return ups


# ── the review: one look at a whole ladder ──────────────────────────────────

TOOL = "record_wind_sweep_review"
SCHEMA = {
    "type": "object",
    "properties": {
        "same_object": {"type": "boolean", "description": "Every row not listed in bad_rows shows the same plant as the first frame, at the same size, with nothing added or swapped."},
        "wind_visible": {"type": "boolean", "description": "The plant visibly moves in the wind in at least the stronger rows."},
        "rises_with_wind": {"type": "boolean", "description": "Going down the rows (weaker to stronger wind) the plant leans and sways more."},
        "bad_rows": {"type": "array", "items": {"type": "number"}, "description": "Wind speeds (m/s) of rows that should not be read: redrawn, cut, props added, camera moved."},
        "trust_angle": {"type": "boolean", "description": "How far it leans in each row can be believed relative to the other rows."},
        "decision": {"type": "string", "enum": ["accept", "reject"]},
        "note": {"type": "string"},
    },
    "required": ["same_object", "wind_visible", "rises_with_wind", "bad_rows", "trust_angle", "decision", "note"],
}
SYSTEM = ("You check generated video clips used to set how a plant in a 3D scene answers the wind. A video model was given the same first frame "
          "and the same seed several times, with only the wind strength in the prompt changed. Judge as a physicist would whether the clips, "
          "read side by side, show a plant that leans and sways more as the wind grows, and whether each row is still the same plant.")


def ladder_sheet(rows: list[tuple[float, np.ndarray, dict]], fps: float, count: int = 6, width: int = 220):
    """One row per rung: `count` frames through its clip, the rung's wind and its readings on the left."""
    import cv2
    from PIL import Image, ImageDraw
    tiles = []
    label_w = 190
    for ms, frames, rd in rows:
        idx = np.linspace(0, len(frames) - 1, count).round().astype(int)
        h = int(round(width * frames.shape[1] / frames.shape[2]))
        row = [cv2.resize(frames[i], (width, h), interpolation=cv2.INTER_AREA) for i in idx]
        for j, i in enumerate(idx):
            cv2.putText(row[j], f"{i / fps:.1f}s", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(row[j], f"{i / fps:.1f}s", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
        lab = Image.new("RGB", (label_w, h), (255, 255, 255))
        d = ImageDraw.Draw(lab)
        lines = [f"{ms:g} m/s", wind_phrase(ms).split(" (")[0]]
        if rd.get("ok") and rd.get("lean_deg") is not None:
            lines += [f"lean {rd['lean_deg']:+.2f} deg", f"sway {rd['sway_deg']:.2f} deg", f"peak {rd['peak_deg']:+.1f} deg"]
            if rd.get("debris"):
                lines.append(f"debris {100 * rd['debris']['share']:.1f}% ({rd['debris']['pieces']:g} bits)")
                if rd["debris"]["share"] >= DEBRIS_READ:
                    lines.append(f"  {100 * rd['debris']['downwind']:.0f}% of it downwind")
            if (rd.get("settle") or {}).get("start"):
                lines.append(f"read from {rd['settle']['start_s']:.1f}s (re-draw)")
        elif rd.get("ok"):
            lines += [f"down: {rd.get('outcome')}"]
        else:
            lines += ["not read:", str(rd.get("why"))[:28], str(rd.get("why"))[28:56]]
        if rd.get("whole") is False:
            lines.append("NOT WHOLE")
        for k, t in enumerate(lines):
            d.text((6, 6 + 16 * k), t, fill=(0, 0, 0))
        tiles.append(np.concatenate([np.asarray(lab)] + row, axis=1))
    return Image.fromarray(np.concatenate(tiles, axis=0))


def review(block: dict, sheet, prompts: dict, readings: dict, cache_dir: Optional[Path], spend_log: Optional[Path] = None,
           model_id: str = "anthropic:claude-sonnet-5-5") -> dict:
    """One agent look at one seed's whole ladder. {"reply" (agent.py's form: decision, same_object,
    answers_question, trust), "usd", "cached", "by"}."""
    user = (f"Each row is one clip, 6 frames through it, time-stamped; rows run from the weakest wind (top) to the strongest (bottom). "
            f"The left column names the wind asked for and what was measured (lean: the crown's steady angle about the trunk's foot, "
            f"less the drawn plant's own, + = to the right, downwind; sway: its motion about that; debris: torn-off leaves as a share of the plant; "
            f"an opening re-draw of the plant, where the clip has one, is skipped and named).\n\nPlant: {block['key']} ({block.get('what_it_is') or block['class']}), "
            f"about {block['size_m'][1]:.1f} m tall.\nPrompt (only the wind phrase changes): \"{next(iter(prompts.values()))}\"\n"
            f"Measured per rung: {json.dumps({f'{k:g}': {x: v.get(x) for x in ('ok', 'why', 'lean_deg', 'sway_deg', 'peak_deg', 'whole', 'debris')} for k, v in readings.items()})[:2400]}\n\n"
            "The first frame is a flat render; a repainted backdrop, a relit plant, or an opening cross-fade to a more detailed drawing of the same "
            "plant at the same size is expected and is not by itself a reason to reject a row. Say whether the rows show the response "
            "growing with the wind, and which rows should not be read. The rows you list in bad_rows are dropped before the fit: decide "
            "accept or reject on the rows that remain.")
    return ask(block, sheet, SYSTEM, user, TOOL, SCHEMA, cache_dir, spend_log=spend_log, model_id=model_id, prefix="sweep_review",
               what="wind_sweep review", purpose="Record whether this wind ladder shows the plant answering the wind.")


def ask(block: dict, sheet, system: str, user: str, tool: str, schema: dict, cache_dir: Optional[Path], spend_log: Optional[Path] = None,
        model_id: str = "anthropic:claude-sonnet-5-5", prefix: str = "sweep_review", what: str = "wind_sweep review", purpose: str = "") -> dict:
    """One cached agent look at a sheet: {"reply" (agent.py's form), "model", "usd", "cached", "by"}. Kept by everything that
    went into it (the sheet's bytes included); a reply cut off before its decision is asked once more, and not kept."""
    import io
    from pipeline.scene_plan.client import PlanModel
    from physics.probes import agent as agent_mod
    buf = io.BytesIO(); sheet.save(buf, format="JPEG", quality=80)
    key = hashlib.sha256(json.dumps([model_id, system, user, schema, hashlib.sha256(buf.getvalue()).hexdigest()], sort_keys=True).encode()).hexdigest()[:20]
    cache = Path(cache_dir) / f"{prefix}_{key}.json" if cache_dir else None
    if cache is not None and cache.is_file():
        rec = json.loads(cache.read_text()); rec["cached"] = True
        return rec
    usd = 0.0
    for _ in range(2):
        reply = PlanModel(model_id).read_photo(sheet, system, user, tool, schema, max_tokens=2400, purpose=purpose)
        usd += float(reply.usd or 0.0)
        if (reply.data or {}).get("decision") in ("accept", "reject"):
            break
    data = dict(reply.data or {})
    valid = data.get("decision") in ("accept", "reject")
    data.setdefault("answers_question", bool(data.get("wind_visible")) and bool(data.get("rises_with_wind")))
    data["trust_ratio"] = bool(data.get("trust_angle"))                # the curve is a ratio of the ladder's own poses
    data["trust_timing"] = False
    rec = dict(reply=agent_mod.tidy(data), model=reply.model, usd=round(usd, 4), cached=False, by="agent")
    if spend_log is not None:
        Path(spend_log).parent.mkdir(parents=True, exist_ok=True)
        with open(spend_log, "a") as fh:
            fh.write(json.dumps(dict(t=time.strftime("%Y-%m-%dT%H:%M:%S"), what=what, key=block["key"], usd=rec["usd"], model=rec["model"])) + "\n")
    if cache is not None and valid:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(rec, indent=1))
    return rec


def by_rule(per_seed_validity: dict) -> dict:
    ok = bool(per_seed_validity.get("ok"))
    return dict(reply=dict(same_object=ok, answers_question=ok, plausible=ok, decision="accept" if ok else "reject", bad_rows=[],
                           trust=dict(ratio=ok, angle=ok, timing=False), note="rule only: " + str(per_seed_validity.get("why") or "the lean rises with the wind")),
                usd=0.0, cached=False, by="rule")


# ── the whole sweep on one object ────────────────────────────────────────────

def run(block: dict, ctx: dict, clips, out_dir: Path, seeds=(0, 1), ladder=LADDER, cache_dir: Optional[Path] = None, use_api: bool = True,
        spend_log: Optional[Path] = None, max_usd: Optional[float] = None, spent: float = 0.0, log: Callable[[str], None] = print,
        anchor: bool = False) -> dict:
    """Every rung of every seed: clips (cached by what was asked), readings, one review per seed's
    ladder, the fit, and the updates. Returns a result base.apply takes:
    {"id", "key", "probe": "wind_sweep", "updates", "review", "accepted", "fit", "seeds": [...], "usd"}."""
    from physics.probes import library
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    r0 = sweep_render(ctx)
    save_render(r0, out_dir / "render.npz")                    # the rungs can be read again without a renderer
    fps = float(ctx["fps"])
    ctx, anchored = (anchor_from_calm(block, ctx, clips, out_dir, seeds, ladder, fps, log) if anchor and clips is not None else (ctx, None))
    per_seed, records, usd = [], [], 0.0
    for seed in seeds:
        rungs, rows, prompts, readings = [], [], {}, {}
        for ms in ladder:
            plan = plan_step(block, ctx, ms)
            prompts[ms] = plan["prompt"]
            if clips is None:
                rd = dict(ok=False, why="no video generated")
                frames = np.repeat(plan["shot"]["image"][None], 2, axis=0)
            else:
                try:
                    video = clips.make(plan["shot"]["image"], plan["prompt"] + plan["tail"], seed=int(seed), negative=library.NEGATIVE)
                except FileNotFoundError as exc:          # a cache-only re-read whose clip is missing
                    rd = dict(ok=False, why=str(exc), ms=float(ms)); readings[ms] = rd; rungs.append(rd)
                    rows.append((ms, np.repeat(plan["shot"]["image"][None], 2, axis=0), rd))
                    log(f"  {block['key']} sweep seed {seed} {ms:g} m/s: {exc}")
                    continue
                local = out_dir / f"seed{seed}_{ms:g}ms.mp4"
                shutil.copyfile(video, local)
                try:
                    rd = read_step(plan["shot"]["render"], local, fps)
                except Exception as exc:  # noqa: BLE001 -- an unreadable clip is an unread rung
                    rd = dict(ok=False, why=f"the measurement failed ({type(exc).__name__}: {str(exc)[:100]})")
                frames = measure.decode(local, plan["shot"]["size"])
            rd["ms"] = float(ms)
            readings[ms] = rd
            rows.append((ms, frames, rd))
            log(f"  {block['key']} sweep seed {seed} {ms:g} m/s: " + (f"lean {rd.get('lean_deg')} sway {rd.get('sway_deg')} whole {rd.get('whole')}" if rd.get("ok") else f"not read ({rd.get('why')})"))
            rungs.append(rd)
        sheet = ladder_sheet(rows, fps)
        sheet.save(out_dir / f"ladder_seed{seed}.jpg", quality=85)
        val = validity([r for r in rungs if r.get("ok")])
        if clips is None:
            rv = by_rule(dict(ok=False, why="no video generated"))
        elif use_api and (max_usd is None or spent + usd + 0.05 <= max_usd):
            try:
                rv = review(block, sheet, prompts, readings, cache_dir, spend_log=spend_log)
            except Exception as exc:  # noqa: BLE001
                rv = by_rule(val); rv["reply"]["note"] += f" (agent unavailable: {type(exc).__name__}: {str(exc)[:80]})"
        else:
            rv = by_rule(val)
        if not rv.get("cached"):
            usd += float(rv.get("usd") or 0.0)
        rep = rv["reply"]
        bad = {float(x) for x in (rep.get("bad_rows") or []) if isinstance(x, (int, float))}
        for r in rungs:
            if r["ms"] in bad and r.get("ok"):
                r.update(ok=False, why="the review would not read this rung")
        # an agent that would not read the ladder sets its rungs aside; a rule's rejection is only the validity check,
        # which the fit makes again over every seed, so the rungs stay for it (and for the record)
        if rv["by"] != "rule" and (rep.get("decision") != "accept" or not rep.get("same_object", True) or not (rep.get("trust") or {}).get("angle")):
            for r in rungs:
                if r.get("ok"):
                    r.update(ok=False, why=(r.get("why") or "") + " (the review rejected this ladder)")
        log(f"  {block['key']} sweep seed {seed}: own check {'ok' if val['ok'] else val['why']}; review {rep.get('decision')} by {rv['by']}: {str(rep.get('note'))[:160]}")
        per_seed.append(rungs)
        records.append(dict(seed=int(seed), prompts={f"{k:g}": v for k, v in prompts.items()}, readings={f"{k:g}": v for k, v in readings.items()},
                            validity=val, review=rv, sheet=f"ladder_seed{seed}.jpg"))
    prior_z = float(((block.get("skeleton") or {}).get("damping_ratio") or {}).get("v") or 0) or None
    fitted = fit(per_seed, prior_damping=prior_z, ladder=ladder)
    ups = updates(block, fitted)
    rid = f"wind_sweep:{hashlib.sha256(json.dumps([block['key'], [r['prompts'] for r in records], list(seeds), getattr(clips, 'video_model', None)]).encode()).hexdigest()[:10]}"
    accepted = bool(fitted.get("ok") and ups)
    res = dict(id=rid, key=block["key"], probe="wind_sweep", question="How does its lean grow with the wind, from a light breeze to a gale?",
               ladder=[float(x) for x in ladder], seeds=records, fit=fitted, updates=ups, accepted=accepted, usd=round(usd, 4),
               video_model=getattr(clips, "video_model", None), anchor=anchored,
               review=dict(by="the ladder's fit and its reviews", reply=dict(decision="accept" if accepted else "reject", same_object=True, answers_question=True,
                                                                             trust=dict(ratio=True, angle=True, timing=False))))
    log(f"  {block['key']} sweep: " + (f"lean ~ v^{fitted['n']:.2f}, conf {fitted['conf']}, curve {fitted['curve']['stiffness_scale']}" if fitted.get("ok") else f"rejected: {fitted.get('why')}"))
    return res
