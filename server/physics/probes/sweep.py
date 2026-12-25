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
                        size=np.asarray(r["size"], int), px_per_unit=float(r["px_per_unit"]), height_units=float(r["height_units"]))


def load_render(path: Path) -> dict:
    z = np.load(path)
    return dict(image=z["image"], mask=z["mask"].astype(bool), background=z["background"], base_px=tuple(float(x) for x in z["base_px"]),
                size=tuple(int(x) for x in z["size"]), px_per_unit=float(z["px_per_unit"]), height_units=float(z["height_units"]))


# ── one clip ────────────────────────────────────────────────────────────────

def _decay_z(dec: Optional[dict]) -> Optional[float]:
    if not dec or not dec.get("damping_ratio") or dec.get("peaks", 0) < 3 or dec.get("r2", 0) < 0.5:
        return None
    z = float(dec["damping_ratio"])
    return z if 0.005 <= z <= 0.9 else None


def read_step(render: dict, video: Path, fps: float) -> dict:
    """{"ok", "why", "lean_deg" (signed, + downwind: its steady pose over the clip's second half),
    "sway_deg" (the sway about that), "peak_deg", "standing_lean_deg", "whole": True | False | None,
    "outcome", "damping_ratio" (a ring-down, rarely in a steady wind), "crown"}.
    ok is False where the clip says nothing about the plant (redrawn, lost, scenery added); a plant
    that broke or went over is an ok reading with whole False and no lean."""
    from pipeline.dynamics import clip as clip_mod
    from physics.probes.library import crown_over_trunk
    video = Path(video)
    m = clip_mod.measure(video, render, fps=fps, floating=False)
    frames = measure.decode(video, render["size"])
    st = measure.standing(frames, render["mask"], render["base_px"])
    fl = measure.failure(st)
    out: dict = dict(ok=False, why=None, outcome=fl.get("outcome"), failure_why=fl.get("why"), identity=m.get("identity"),
                     redrawn=[round(float(st["h0_vs_drawn"]), 2), round(float(st["a0_vs_drawn"]), 2)])
    ln = np.asarray(st["lean"], float)
    half = ln[len(ln) // 2:]
    if np.isfinite(half).any():
        out["standing_lean_deg"] = round(float(np.nanmedian(half)), 2)
    if fl.get("ok") and fl["outcome"] in ("snapped", "over"):
        out.update(ok=True, whole=False)
        return out
    if m.get("reject") or not m.get("series"):
        out["why"] = m.get("reject") or "no lean series"
        return out
    a = np.degrees(np.asarray(m["series"]["top_rad"], float))
    h = a[len(a) // 2:]
    t = np.arange(len(h))
    trend = np.polyval(np.polyfit(t, h, 1), t) if len(h) >= 4 else np.full(len(h), h.mean())
    out.update(ok=True, why=None, whole=True if fl.get("outcome") == "bent" else None,
               lean_deg=round(float(np.median(h)), 3), sway_deg=round(float(np.std(h - trend)), 3), peak_deg=round(float(a[np.argmax(np.abs(a))]), 3),
               damping_ratio=_decay_z(m.get("decay")), crown=crown_over_trunk(m.get("bands")), notes=m.get("notes"))
    if not 0.8 <= st["h0_vs_drawn"] <= 1.25 or not 0.55 <= st["a0_vs_drawn"] <= 1.8:
        out.update(ok=False, why=f"the plant is redrawn at the start (height x{st['h0_vs_drawn']:.2f}, area x{st['a0_vs_drawn']:.2f})")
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
    """lean = a v^n in log-log over the rungs that lean at all: {"n", "a", "r2"}."""
    v, L = np.asarray(v, float), np.asarray(L, float)
    w = np.ones(len(v)) if w is None else np.asarray(w, float)
    keep = L > 0.1
    if keep.sum() < 3:
        return dict(n=None, a=None, r2=0.0)
    x, y, ww = np.log(v[keep]), np.log(L[keep]), w[keep]
    n, c = np.polyfit(x, y, 1, w=np.sqrt(ww))
    f = np.polyval([n, c], x)
    ss = float((ww * (y - np.average(y, weights=ww)) ** 2).sum())
    r2 = 1.0 - float((ww * (y - f) ** 2).sum()) / max(ss, 1e-12)
    return dict(n=float(n), a=float(math.exp(c)), r2=float(r2))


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
        vals = [r["lean_deg"] for s in seeds for r in s if r.get("ok") and r["ms"] == ms and r.get("lean_deg") is not None]
        med.append(float(np.median(vals)) if vals else None); wts.append(len(vals))
    out["lean_deg"] = {f"{ms:g}": (round(m, 3) if m is not None else None) for ms, m in zip(rungs, med)}
    pooled = validity([dict(ms=ms, lean_deg=m) for ms, m in zip(rungs, med) if m is not None])
    out["pooled"] = pooled
    sw = {ms: [r["sway_deg"] for s in seeds for r in s if r.get("ok") and r["ms"] == ms and r.get("sway_deg") is not None] for ms in rungs}
    out["sway_deg"] = {f"{ms:g}": round(float(np.median(v)), 3) for ms, v in sw.items() if v}
    if len(out["sway_deg"]) >= 3:                    # recorded only: the sway about the lean, does it grow with the wind
        out["sway_rho"] = round(spearman([float(k) for k in out["sway_deg"]], list(out["sway_deg"].values())), 3)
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
    conf = float(np.clip(0.15 + 0.3 * max(pf["r2"], 0.0) - 0.25 * min(spread, 1.0) + 0.05 * (len(good) - 1), 0.1, 0.45))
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
                note=f"lean ~ v^{fitted['n']:.2f} over a {len(fitted['lean_deg'])}-rung wind ladder (r2 {fitted['r2']:.2f}, seeds' n {fitted.get('n_seeds')}): "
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
        "same_object": {"type": "boolean", "description": "Every row shows the same plant as the first frame, at the same size, with nothing added or swapped."},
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
    import io
    from pipeline.scene_plan.client import PlanModel
    from physics.probes import agent as agent_mod
    user = (f"Each row is one clip, 6 frames through it, time-stamped; rows run from the weakest wind (top) to the strongest (bottom). "
            f"The left column names the wind asked for and what was measured (lean: the top's steady angle from upright, + = to the right, "
            f"downwind; sway: its motion about that).\n\nPlant: {block['key']} ({block.get('what_it_is') or block['class']}), "
            f"about {block['size_m'][1]:.1f} m tall.\nPrompt (only the wind phrase changes): \"{next(iter(prompts.values()))}\"\n"
            f"Measured per rung: {json.dumps({f'{k:g}': {x: v.get(x) for x in ('ok', 'why', 'lean_deg', 'sway_deg', 'peak_deg', 'whole')} for k, v in readings.items()})[:2400]}\n\n"
            "The first frame is a flat render; a repainted backdrop or relit plant is expected. Say whether the rows show the response "
            "growing with the wind, and which rows should not be read.")
    buf = io.BytesIO(); sheet.save(buf, format="JPEG", quality=80)
    key = hashlib.sha256(json.dumps([model_id, SYSTEM, user, SCHEMA, hashlib.sha256(buf.getvalue()).hexdigest()], sort_keys=True).encode()).hexdigest()[:20]
    cache = Path(cache_dir) / f"sweep_review_{key}.json" if cache_dir else None
    if cache is not None and cache.is_file():
        rec = json.loads(cache.read_text()); rec["cached"] = True
        return rec
    reply = PlanModel(model_id).read_photo(sheet, SYSTEM, user, TOOL, SCHEMA, max_tokens=1200,
                                           purpose="Record whether this wind ladder shows the plant answering the wind.")
    data = dict(reply.data or {})
    data.setdefault("answers_question", bool(data.get("wind_visible")) and bool(data.get("rises_with_wind")))
    data["trust_ratio"] = bool(data.get("trust_angle"))                # the curve is a ratio of the ladder's own poses
    data["trust_timing"] = False
    rec = dict(reply=agent_mod.tidy(data), model=reply.model, usd=round(float(reply.usd or 0.0), 4), cached=False, by="agent")
    if spend_log is not None:
        Path(spend_log).parent.mkdir(parents=True, exist_ok=True)
        with open(spend_log, "a") as fh:
            fh.write(json.dumps(dict(t=time.strftime("%Y-%m-%dT%H:%M:%S"), what="wind_sweep review", key=block["key"], usd=rec["usd"], model=rec["model"])) + "\n")
    if cache is not None:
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
        spend_log: Optional[Path] = None, max_usd: Optional[float] = None, spent: float = 0.0, log: Callable[[str], None] = print) -> dict:
    """Every rung of every seed: clips (cached by what was asked), readings, one review per seed's
    ladder, the fit, and the updates. Returns a result base.apply takes:
    {"id", "key", "probe": "wind_sweep", "updates", "review", "accepted", "fit", "seeds": [...], "usd"}."""
    from physics.probes import library
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    r0 = sweep_render(ctx)
    save_render(r0, out_dir / "render.npz")                    # the rungs can be read again without a renderer
    fps = float(ctx["fps"])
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
               video_model=getattr(clips, "video_model", None),
               review=dict(by="the ladder's fit and its reviews", reply=dict(decision="accept" if accepted else "reject", same_object=True, answers_question=True,
                                                                             trust=dict(ratio=True, angle=True, timing=False))))
    log(f"  {block['key']} sweep: " + (f"lean ~ v^{fitted['n']:.2f}, conf {fitted['conf']}, curve {fitted['curve']['stiffness_scale']}" if fitted.get("ok") else f"rejected: {fitted.get('why')}"))
    return res
