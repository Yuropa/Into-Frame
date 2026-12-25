"""CPU tests for the wind sweep (probes/sweep.py): the ladder's validity check, the increasing fit
and the power law, the curve it writes on a block, the bundle's slice form of it and the sway
response that follows it, and the whole loop on drawn clips of a plant that leans more as the
wind named in the prompt grows (or not at all).
Run the file directly (pytest is not installed): python physics/probes/tests/test_sweep.py"""
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from physics import blocks  # noqa: E402
from physics.bundle import slice_curve  # noqa: E402
from physics.probes import base, library, sweep  # noqa: E402
from physics.wind import curve_at  # noqa: E402

FPS = 24.0


def _rec(cls="tree", body="rooted", ext=(4.0, 10.0, 4.0), mass=2000.0):
    return {"class": cls, "kind": "model", "instances": 4, "scale": [1, 1, 1],
            "geometry": {"extents": list(ext), "bounds": [[-ext[0] / 2, 0, -ext[2] / 2], [ext[0] / 2, ext[1], ext[2] / 2]]},
            "physical": {"body": body, "size_m": list(ext), "mass_kg": mass, "material": "green wood", "density_kg_m3": 700, "volume_m3": 3.0,
                         "collider": "convex", "friction_static": 0.5, "friction_dynamic": 0.4, "restitution": 0.1}}


def _ladder(n=1.4, a=0.25, noise=0.0, seed=0, whole=None, ladder=sweep.LADDER):
    rng = np.random.default_rng(seed)
    out = []
    for i, v in enumerate(ladder):
        lean = a * v ** n * (1.0 + noise * rng.normal()) if n is not None else 2.0 + noise * rng.normal()
        w = True if whole is None else whole[i]
        out.append(dict(ms=float(v), ok=True, lean_deg=float(lean) if w else None, sway_deg=0.1 * lean, peak_deg=1.3 * lean, whole=w,
                        damping_ratio=None, crown=None))
    return out


def test_isotonic_and_spearman():
    assert np.allclose(sweep.isotonic([1, 3, 2, 4]), [1, 2.5, 2.5, 4])
    assert np.allclose(sweep.isotonic([5, 4, 3]), [4, 4, 4])
    assert np.allclose(sweep.isotonic([1, 2, 3]), [1, 2, 3])
    assert np.allclose(sweep.isotonic([3, 1], [3, 1]), [2.5, 2.5])
    assert abs(sweep.spearman([1, 2, 3, 4], [1, 4, 9, 16]) - 1) < 1e-9
    assert sweep.spearman([1, 2, 3, 4], [4, 3, 2, 1]) < -0.99


def test_validity_wants_the_lean_to_rise_with_the_wind():
    assert sweep.validity(_ladder())["ok"]
    flat = sweep.validity(_ladder(n=None, noise=0.05))
    assert not flat["ok"], flat                                         # the model ignored the wind
    falling = [dict(r, lean_deg=10.0 - r["ms"] * 0.3) for r in _ladder()]
    assert not sweep.validity(falling)["ok"]
    wrong_way = [dict(r, lean_deg=-r["lean_deg"]) for r in _ladder()]
    assert not sweep.validity(wrong_way)["ok"]                          # leans into the wind
    assert "too few" in sweep.validity(_ladder()[:3])["why"]
    into = [dict(r, lean_deg=x) for r, x in zip(_ladder(), (-0.84, -0.14, -0.82, 0.41, 0.66))]     # LTX-2, 25 Dec
    assert not sweep.validity(into)["ok"] and "into the wind" in sweep.validity(into)["why"]
    barely = [dict(r, lean_deg=3.0 + 0.02 * r["ms"]) for r in _ladder()]
    assert not sweep.validity(barely)["ok"]                             # rises, but the wind barely matters


def test_fit_reads_the_exponent_and_writes_a_curve():
    f = sweep.fit([_ladder(n=1.4, noise=0.05, seed=1), _ladder(n=1.4, noise=0.05, seed=2)], prior_damping=0.08)
    assert f["ok"], f
    assert abs(f["n"] - 1.4) < 0.15, f["n"]
    c = f["curve"]
    i5 = c["ms"].index(5.0)
    assert abs(c["stiffness_scale"][i5] - 1.0) < 1e-6                   # the level is the block's: 1 at the reference
    assert all(b > a for a, b in zip(c["stiffness_scale"], c["stiffness_scale"][1:]))    # n < 2: stiffer as the wind grows
    assert c["damping_ratio"] == [0.08] * len(c["ms"]) and "not read" in c["damping_src"]
    assert c["survives_ms"] == 20.0 and "fail_ms" not in c
    assert 0.1 <= f["conf"] <= 0.45
    # a linear spring (n = 2) gives a flat curve
    f2 = sweep.fit([_ladder(n=2.0, seed=3), _ladder(n=2.0, seed=4)])
    assert f2["ok"] and np.allclose(f2["curve"]["stiffness_scale"], 1.0, atol=0.02), f2


def test_a_plant_still_in_a_breeze_is_fitted_in_degrees():
    # Gemini Omni, tree 1 seed 0 (25 Dec): nothing measurable at 2 and 5 m/s, then 3.4 and 4.8 deg
    pf = sweep.power_fit([2, 5, 14, 20], [-0.012, -0.012, 3.358, 4.75])
    assert pf["space"] == "linear" and 1.2 < pf["n"] < 1.9 and pf["r2"] > 0.8, pf
    assert sweep.power_fit([14, 20], [3.0, 4.0])["n"] is None                 # two rungs alone say nothing
    assert sweep.power_fit([2, 5, 9, 14], [1, 2, 3, 4])["space"] == "log"


def test_fit_rejects_a_sweep_the_model_ignored():
    f = sweep.fit([_ladder(n=None, noise=0.1, seed=s) for s in range(2)])
    assert not f["ok"] and "curve" not in f, f
    assert sweep.updates(blocks.from_prior("t", _rec()), f) == []
    # one of three seeds rising, two flat: the pooled ladder may rise, but most seeds did not
    f = sweep.fit([_ladder(n=1.5, a=1.0, seed=5), _ladder(n=None, seed=6), _ladder(n=None, seed=7)])
    assert not f["ok"], f
    # an exponent no plant has
    f = sweep.fit([_ladder(n=4.5, a=0.0005, seed=8), _ladder(n=4.5, a=0.0005, seed=9)])
    assert not f["ok"] and "no plant" in f["why"], f


def test_failure_speed_from_the_ladder():
    w = [True, True, True, True, False]
    f = sweep.fit([_ladder(whole=w, seed=1), _ladder(whole=w, seed=2)])
    assert f["ok"], f
    assert abs(f["curve"]["fail_ms"] - math.sqrt(14 * 20)) < 0.01 and "survives_ms" not in f["curve"]
    # down at 9 but whole at 14: out of order, no speed
    w2 = [True, True, False, True, True]
    f = sweep.fit([_ladder(whole=w2, seed=1), _ladder(whole=w2, seed=2)])
    assert "fail_ms" not in f.get("curve", {}) and "survives_ms" not in f.get("curve", {}), f


def test_the_curve_lands_on_the_block_and_survives_a_retune():
    b = blocks.from_prior("t", _rec())
    f = sweep.fit([_ladder(n=1.3, noise=0.03, seed=1), _ladder(n=1.3, noise=0.03, seed=2)], prior_damping=0.08)
    ups = sweep.updates(b, f)
    assert [u["path"][-1] for u in ups][:2] == ["wind_curve", "max_deflection_deg"], ups
    r = dict(id="wind_sweep:test", key="t", updates=ups, review=dict(by="test", reply=dict(decision="accept", same_object=True, answers_question=True,
                                                                                              trust=dict(ratio=True, angle=True, timing=False))))
    got = base.apply(b, r)
    assert {g["path"] for g in got} >= {"skeleton.wind_curve", "skeleton.max_deflection_deg"}, got
    wc = b["skeleton"]["wind_curve"]
    assert wc["src"].startswith("probe:wind_sweep") and wc["v"]["ms"] == list(sweep.LADDER)
    assert blocks.validate(b) == [], blocks.validate(b)
    b["skeleton"]["damping_ratio"] = blocks.V(0.12, "probe:gust_response:x", 0.45)
    blocks.retune_skeleton(b)
    assert b["skeleton"]["wind_curve"] == wc                            # a rebuilt skeleton keeps its curve
    # a bad curve is caught
    bad = json.loads(json.dumps(b)); bad["skeleton"]["wind_curve"]["v"]["ms"] = [5.0, 2.0, 9.0, 14.0, 20.0]
    assert any("wind_curve" in x for x in blocks.validate(bad))


def test_the_bundle_slice_curve_is_one_at_the_slices_own_wind():
    rec = blocks.V(dict(ref_ms=5.0, ms=[2.0, 5.0, 9.0, 14.0, 20.0], stiffness_scale=[0.7, 1.0, 1.3, 1.6, 2.0], damping_ratio=[0.1, 0.1, 0.12, 0.14, 0.2]),
                   "probe:wind_sweep:x", 0.3)
    c = slice_curve(rec, 9.0, 0.1)
    assert abs(np.interp(9.0, c["ms"], c["stiffness"]) - 1.0) < 1e-4 and abs(np.interp(9.0, c["ms"], c["damping"]) - 1.0) < 1e-4
    assert c["stiffness"][-1] > 1.0 > c["stiffness"][0]
    assert slice_curve(dict(rec, src="llm"), 5.0, 0.1) is None          # only a clip's curve is exported
    k, z = curve_at(c, np.array([0.0, 9.0, 50.0]))
    assert abs(k[1] - 1.0) < 1e-4 and abs(k[0] - c["stiffness"][0]) < 1e-6 and abs(k[2] - c["stiffness"][-1]) < 1e-6
    assert curve_at(None, 3.0) == (1.0, 1.0)


def test_the_sway_response_follows_the_curve():
    from physics.wind import SwayResponse, WindField, WindParams
    wf = WindField(WindParams(n=16, size_m=64.0, speed_ms=14.0, gustiness=0.0))
    for _ in range(30):
        wf.step()
    plain = dict(freqHz=0.6, dampingRatio=0.3, ampRad=0.02, windMs=5.0)
    stiff = dict(plain, windCurve=dict(ms=[2.0, 5.0, 9.0, 14.0, 20.0], stiffness=[0.7, 1.0, 1.5, 2.0, 2.5], damping=[1.0] * 5))
    sr = SwayResponse(wf, [plain, stiff])
    for _ in range(300):
        sr.step()
    a = float(np.abs(sr.theta[0, 0]).mean()); b = float(np.abs(sr.theta[1, 0]).mean())
    assert 1.7 < a / b < 2.3, (a, b)                                    # stiffness x2 at 14 m/s: half the lean


def test_the_reference_skeleton_follows_the_curve():
    from physics.skeleton import Skeleton, prior_skeleton
    spec = prior_skeleton("t", 6.0, 0.6, 0.05, wind_ms=5.0)
    leans = []
    for curve in (None, dict(ms=[0.0, 50.0], stiffness=[2.0, 2.0], damping=[1.0, 1.0])):
        sk = Skeleton(dict(spec, windCurve=curve) if curve else spec)
        for _ in range(600):
            sk.step(1 / 60, wind=np.array([8.0, 0.0, 0.0]))
        leans.append(float(np.linalg.norm(sk.tip_deflection())))
    assert 1.6 < leans[0] / leans[1] < 2.4, leans                     # twice as stiff: about half the lean


class _LadderClips:
    """Stands in for the video model: draws the plant with its top leaning `lean(v)` degrees downwind
    for the wind the prompt names (a steady lean reached in the first second, a small sway on top)."""
    fps = FPS
    video_model = "fake"

    def __init__(self, tmp, render, lean, frames=97, redraw=False, leaf_dir=1.0):
        self.tmp, self.r, self.lean, self.frames, self.redraw, self.leaf_dir = Path(tmp), render, lean, frames, redraw, leaf_dir

    def make(self, image, prompt, seed=0, negative=""):
        import cv2
        v = float(re.search(r"about (\d+(?:\.\d+)?) m/s", prompt).group(1))
        out = self.tmp / f"ladder_{v:g}_{seed}.mp4"
        vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, self.r["size"])
        rng = np.random.default_rng(int(v * 10) + seed)
        leaves = []
        for t in range(self.frames):
            ramp = min(t / 24.0, 1.0)
            deg = self.lean(v) * ramp + 0.15 * self.lean(v) * math.sin(2 * math.pi * 0.7 * t / FPS) * ramp
            img = _draw_plant(self.r, deg)
            if self.redraw:
                # as Gemini Omni does: a cross-fade over frames 4-20 from the render to its own, leafier plant (and a second
                # one sliding in from the left on the way), then leaves torn off and blown downwind, more the stronger the wind
                own = _draw_plant(self.r, deg, crown=34, w=self.r["size"][0])
                if t < 20:
                    u = float(np.clip((t - 4) / 16.0, 0.0, 1.0))
                    other = _draw_plant(dict(self.r, base_px=(self.r["base_px"][0] - 260 + 16 * t, self.r["base_px"][1])), 0.0, crown=30)
                    mix = own if u >= 1.0 else np.where((other != self.r["background"]).any(axis=2, keepdims=True) & (u < 0.9), other, own)
                    img = (img.astype(float) * (1 - u) + mix.astype(float) * u).astype(np.uint8)
                else:
                    img = own
                    for _ in range(rng.poisson(0.08 * v)):
                        fx, fy = self.r["base_px"]
                        leaves.append([fx + rng.normal(0, 20), fy - self.r["height_px"] * rng.uniform(0.6, 1.0)])
                    for lf in leaves:
                        lf[0] += 0.9 * v * self.leaf_dir; lf[1] += rng.normal(0.5, 1.0)
                        cv2.circle(img, (int(lf[0]), int(lf[1])), 3, (40, 110, 40), -1)
            vw.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        vw.release()
        return out


def _draw_plant(r, top_deg, crown=26, w=None):
    import cv2
    img = r["background"].copy()
    fx, fy = r["base_px"]; h = r["height_px"]
    th = math.radians(top_deg)
    pts = []
    for s in np.linspace(0, 1, 24):                                    # a cantilever's bend: x ~ s^2
        pts.append((fx + h * math.tan(th) * s * s, fy - h * s))
    pts = np.array(pts)
    cv2.polylines(img, [pts.astype(np.int32)], False, (90, 60, 30), 10)
    for s in (0.55, 0.7, 0.85, 1.0):
        c = pts[int(round(s * 23))]
        cv2.circle(img, (int(c[0]), int(c[1])), crown, (40, 110, 40), -1)
    return img


def _plant_render(W=512, H=320):
    bg = np.empty((H, W, 3), np.uint8); bg[:] = (206, 214, 222)
    base_row = int(H * 0.86); bg[base_row:] = (150, 150, 144)
    r = dict(background=bg, size=(W, H), base_px=(W / 2, float(base_row)), height_px=200.0, px_per_unit=20.0, height_units=10.0)
    img = _draw_plant(r, 0.0)
    r["image"] = img
    r["mask"] = np.abs(img.astype(int) - bg.astype(int)).max(axis=2) > 10
    return r


def test_the_whole_sweep_on_drawn_clips():
    b = blocks.from_prior("t", _rec())
    b["base"] = "t"
    for name, lean, want in (("obeys", lambda v: 0.6 * v ** 1.2, True), ("ignores", lambda v: 6.0, False)):
        r0 = _plant_render()
        with tempfile.TemporaryDirectory() as tmp:
            ctx = dict(render=r0, sweep_render=r0, ref_scale=1.0, fps=FPS)
            res = sweep.run(json.loads(json.dumps(b)), ctx, _LadderClips(tmp, r0, lean), Path(tmp) / "out", seeds=(0, 1), use_api=False, log=lambda *_: None)
            rd = res["seeds"][0]["readings"]
            assert all(rd[k]["ok"] for k in rd), {k: rd[k].get("why") for k in rd}
            assert res["accepted"] is want, (name, res["fit"].get("why"), res["fit"].get("lean_deg"))
            assert (Path(tmp) / "out" / "ladder_seed0.jpg").is_file()
            if want:
                leans = [rd[k]["lean_deg"] for k in sorted(rd, key=float)]
                assert all(y > x for x, y in zip(leans, leans[1:])), leans
                assert 0.7 < res["fit"]["n"] < 1.6, res["fit"]["n"]
                blk = json.loads(json.dumps(b))
                base.apply(blk, res)
                assert blk["skeleton"]["wind_curve"]["v"]["stiffness_scale"][-1] > 1.0
            else:
                assert not res["seeds"][0]["validity"]["ok"] and res["updates"] == [] and "seed" in res["fit"]["why"], res["fit"]
                assert all(v is not None for v in res["fit"]["lean_deg"].values())          # the readings stay on record


def test_settle_skips_an_opening_redraw():
    T, h, w = 96, 40, 64
    m = np.zeros((T, h, w), bool)
    rng = np.random.default_rng(0)
    for t in range(T):
        m[t, 10:38, 28:36] = True                                            # the plant
        if t < 18:
            x = 2 + 2 * t; m[t, 12:38, x: x + 10] = True                     # another slides in and merges
        flick = rng.random((h, w)) < 0.02                                    # the flutter of the rest of the clip
        m[t, 8:38, 24:40] |= flick[8:38, 24:40]
    se = __import__("physics.probes.measure", fromlist=["settle"]).settle(m)
    assert 17 <= se["start"] <= 22 and se["end"] == T, se["why"]
    calm = __import__("physics.probes.measure", fromlist=["settle"]).settle(m[30:])
    assert calm["start"] == 0, calm["why"]                                   # nothing to skip


def test_a_redrawn_plant_with_flying_leaves_still_reads():
    """A clip that opens on a cross-fade to a bigger, leafier plant (with a second one sliding past) and sheds leaves
    downwind: the reader skips the opening, reads only the plant on its foot, and the lean still rises with the wind."""
    b = blocks.from_prior("t", _rec())
    b["base"] = "t"
    r0 = _plant_render()
    with tempfile.TemporaryDirectory() as tmp:
        ctx = dict(render=r0, sweep_render=r0, ref_scale=1.0, fps=FPS)
        res = sweep.run(json.loads(json.dumps(b)), ctx, _LadderClips(tmp, r0, lambda v: 0.6 * v ** 1.2, redraw=True), Path(tmp) / "out",
                        seeds=(0,), use_api=False, log=lambda *_: None)
        rd = res["seeds"][0]["readings"]
        assert all(rd[k]["ok"] for k in rd), {k: rd[k].get("why") for k in rd}
        assert all(rd[k]["settle"]["start"] >= 15 for k in rd), {k: rd[k]["settle"] for k in rd}
        leans = [rd[k]["lean_deg"] for k in sorted(rd, key=float)]
        assert all(y > x for x, y in zip(leans, leans[1:])), leans
        assert res["accepted"], res["fit"].get("why")
        db = [rd[k]["debris"]["share"] for k in sorted(rd, key=float)]
        assert db[-1] > db[0], db                                            # more leaves torn off in a gale, counted apart
        assert res["fit"]["debris_rho"] > 0.5, res["fit"].get("debris_share")
        assert all(rd[k]["debris"]["downwind"] > 0.8 for k in rd if rd[k]["debris"]["share"] >= sweep.DEBRIS_READ)
        # the same clip with its leaves blown into the wind is not read
        up = _LadderClips(tmp, r0, lambda v: 0.6 * v ** 1.2, redraw=True, leaf_dir=-1.0).make(r0["image"], "A gale (about 20 m/s)", seed=0)
        bad = sweep.read_step(r0, up, FPS)
        assert not bad["ok"] and "into the wind" in bad["why"], (bad.get("why"), bad.get("debris"))


def test_the_ladder_can_start_from_a_calm_clips_last_frame():
    b = blocks.from_prior("t", _rec())
    b["base"] = "t"
    r0 = _plant_render()
    with tempfile.TemporaryDirectory() as tmp:
        ctx = dict(render=r0, sweep_render=r0, ref_scale=1.0, fps=FPS)
        res = sweep.run(json.loads(json.dumps(b)), ctx, _LadderClips(tmp, r0, lambda v: 0.6 * v ** 1.2), Path(tmp) / "out", seeds=(0,),
                        use_api=False, log=lambda *_: None, anchor=True)
        assert res["anchor"]["used"], res["anchor"]
        assert (Path(tmp) / "out" / "anchor.npz").is_file() and (Path(tmp) / "out" / "render.npz").is_file()
        ra = sweep.load_render(Path(tmp) / "out" / "anchor.npz")
        assert ra["mask"].sum() > 0.7 * r0["mask"].sum() and not np.array_equal(ra["image"], r0["image"])
        assert res["accepted"], res["fit"].get("why")
        # a calm clip that sheds or leans is not a first frame
        loud = _LadderClips(tmp, r0, lambda v: 30.0).make(r0["image"], "Calm (about 2 m/s)", seed=5)
        assert sweep.anchor_render(r0, loud, FPS)[0] is None


def test_plants_get_the_sweep_by_kind():
    tree = blocks.from_prior("tree", _rec())
    assert "wind_sweep" in [n for n, _ in base.wanted(tree)]
    lamp = blocks.from_prior("lamp", _rec("streetlight", "rooted", (0.4, 4.0, 0.4), 200.0))
    assert "wind_sweep" not in [n for n, _ in base.wanted(lamp)]
    assert library.PROBES["wind_sweep"].runner is not None
    # the prompts differ only in the wind named
    for style in sweep.STYLES:
        ctx = dict(sweep_render=_plant_render(), sweep_style=style)
        ps = [sweep.plan_step(tree, ctx, v)["prompt"] for v in sweep.LADDER]
        names = "|".join(re.escape(n[0].upper() + n[1:]) for _, _, n in sweep.BEAUFORT)
        strip = {re.sub(r"(" + names + r")( \(Beaufort force \d+, about \d+ m/s\))?", "", p) for p in ps}
        if style == "words":
            assert not re.search(r"\d+ ?m/s|Beaufort", " ".join(ps))         # no number for the model to draw
        assert len(strip) == 1, strip
        assert not re.search(r"\b(lean|bend)s?\b.*\d+ ?deg", ps[0])          # never how far


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as exc:  # noqa: BLE001
                fails += 1
                import traceback
                print("FAIL", name); traceback.print_exc()
    sys.exit(1 if fails else 0)
