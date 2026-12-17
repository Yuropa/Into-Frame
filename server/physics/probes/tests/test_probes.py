"""CPU tests for the physics block, the archetypes and the probe measurement and fits.
Run the file directly (pytest is not installed): python physics/probes/tests/test_probes.py"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from physics import archetypes as arch  # noqa: E402
from physics import blocks  # noqa: E402
from physics.probes import agent, base, calibrate, fits, library, measure, shots  # noqa: E402

FPS = 24.0


def _drop_track(H, e, ts, ppm, ground, r, T=97, delay=0, noise=0.5, seed=0):
    y = []; h = H; v = 0.0; dt = 1 / FPS / ts / 20
    for f in range(T):
        y.append(ground - r - h * ppm)
        if f < delay:
            continue
        for _ in range(20):
            v -= 9.81 * dt; h += v * dt
            if h < 0:
                h = -h * e; v = -v * e
    return np.array(y) + np.random.default_rng(seed).normal(0, noise, T)


def _rec(cls="bench", body="dynamic", ext=(1.6, 0.9, 0.6), mass=50.0, kind="urban"):
    return {"class": cls, "kind": kind, "instances": 3, "scale": 1.0,
            "geometry": {"file": "x.glb", "extents": list(ext), "bounds": [[-ext[0] / 2, 0, -ext[2] / 2], [ext[0] / 2, ext[1], ext[2] / 2]], "stage": "S"},
            "physical": {"material": "timber", "body": body, "collider": "box", "friction_static": 0.55, "friction_dynamic": 0.45, "restitution": 0.1,
                         "size_m": list(ext), "volume_m3": 0.07, "volume_from": "0.18 of the convex hull", "density_kg_m3": 700, "mass_kg": mass}}


def test_free_fall_recovers_time_scale():
    for H, e, ts, d in [(3.0, 0.7, 2.5, 0), (1.5, 0.6, 1.0, 5), (3.0, 0.75, 1.0, 0), (1.5, 0.5, 4.0, 10)]:
        y = _drop_track(H, e, ts, 150.0, 690.0, 18.0, delay=d)
        f = fits.free_fall(y, FPS, 150.0, 690.0, 18.0)
        assert f["ok"], f
        assert abs(f["time_scale"] / ts - 1) < 0.05, (ts, f["time_scale"])


def test_bounces_give_restitution_whatever_the_speed():
    for e, ts in [(0.75, 1.0), (0.6, 1.0), (0.6, 1.6)]:
        y = _drop_track(1.5, e, ts, 260.0, 690.0, 30.0, T=121)
        b = fits.bounces(y, FPS, 260.0, 690.0, 30.0)
        assert b["ok"] and b["count"] >= 2, b
        assert abs(b["restitution"] - e) < 0.04, (e, b)
        assert all(abs(s / ts - 1) < 0.12 for s in b["flight_time_scales"][:2]), b


def test_a_drifting_fall_is_refused():
    t = np.arange(97) / FPS
    y = np.minimum(100 + 220.0 * t, 672.0)                       # constant speed, no acceleration: not a fall under gravity
    f = fits.free_fall(y, FPS, 150.0, 690.0, 18.0)
    assert not f["ok"] and "parabola" in f["why"], f


def test_pendulum_period_and_refusals():
    L_m, ppm, ts = 1.0, 200.0, 1.3
    T = 2 * math.pi * math.sqrt(L_m / 9.81) * ts
    t = np.arange(145) / FPS
    th = math.radians(20) * np.cos(2 * math.pi * t / T) * np.exp(-0.03 * t)
    x = 300 + L_m * ppm * np.sin(th); y = 100 + L_m * ppm * np.cos(th)
    p = fits.pendulum(x, y, FPS, (300, 100), L_m * ppm, L_m)
    assert p["ok"] and abs(p["time_scale"] / ts - 1) < 0.05, p
    grow = fits.pendulum(300 + L_m * ppm * np.sin(th[::-1]), 100 + L_m * ppm * np.cos(th[::-1]) * (1 + 0.5 * t / t[-1]), FPS, (300, 100), L_m * ppm, L_m)
    assert not grow["ok"], grow


def test_slide_threshold_and_friction_with_a_clock():
    ang, mu, g = 30.0, 0.35, 9.81
    a = g * (math.sin(math.radians(ang)) - mu * math.cos(math.radians(ang)))
    ts = 2.0; ppm = 200.0
    t = np.arange(73) / FPS
    s = np.minimum(0.5 * (a / ts ** 2) * t ** 2, 2.6) * ppm
    r = fits.slide(s, FPS, ppm, ang, g_clip=g / ts ** 2)
    assert r["ok"] and r["slides"] and abs(r["friction_dynamic"] - mu) < 0.03, r
    r2 = fits.slide(s, FPS, ppm, ang)
    assert r2["ok"] and r2["slides"] and "friction_dynamic" not in r2 and r2["friction_static_max"] == round(math.tan(math.radians(ang)), 3)
    still = fits.slide(np.zeros(73) + np.random.default_rng(0).normal(0, 0.3, 73), FPS, ppm, ang)
    assert still["ok"] and still["slides"] is False and still["friction_static_min"] > 0.5


def test_terminal_speed_reads_drag_without_a_clock():
    # quadratic drag: m/(rho cd A) = L. v' = g (1 - v^2 / vt^2), vt^2 = 2 g L
    L, ts, ppm, size = 0.25, 3.0, 120.0, 0.2
    vt = math.sqrt(2 * 9.81 * L); v = 0.0; d = 0.0; ys = []
    dt = 1 / FPS / ts / 50
    for f in range(121):
        ys.append(d * ppm)
        for _ in range(50):
            v += 9.81 * (1 - (v / vt) ** 2) * dt; d += v * dt
    r = fits.terminal(np.array(ys), FPS, ppm, size)
    assert r["ok"] and r["levels_off"], r
    assert abs(r["m_over_rho_cda_m"] / L - 1) < 0.35, r         # a length, read with the clip three times slow
    free = fits.terminal(0.5 * 9.81 / 9 * (np.arange(40) / FPS) ** 2 * ppm, FPS, ppm, size)
    assert free["ok"] and free["levels_off"] is False


def test_bob_decay_is_speed_free():
    t = np.arange(121) / FPS
    for speed in (1.0, 2.5):
        f = 0.8 / speed; zeta = 0.1
        h = 20 * np.exp(-zeta * 2 * math.pi * f * t) * np.cos(2 * math.pi * f * t)
        b = fits.bob(h, FPS, 100.0)
        assert b["ok"] and abs(b["damping_ratio"] - zeta) < 0.03, b


def test_colour_follow_and_shots():
    s = shots.studio((320, 384), span_m=3.0)
    shots.add_staff(s)
    bg = s["background"].copy()
    frames = []
    for i in range(30):
        f = {"image": bg.copy(), "background": bg, "size": s["size"], "px_per_m": s["px_per_m"], "ground_row": s["ground_row"], "markers": {}}
        shots.add_ball(f, height_m=max(2.0 - 0.5 * 9.81 * (i / FPS) ** 2, 0.0), diameter_m=0.3)
        frames.append((f["image"].astype(np.int16) + np.random.default_rng(i).integers(-12, 12, f["image"].shape)).clip(0, 255).astype(np.uint8))
        mk = f["markers"]["ball"]
    first = shots.add_ball(dict(s, image=bg.copy(), markers={}), 2.0, 0.3)["markers"]["ball"]
    tr = measure.follow_colour(np.array(frames), first["colour"], first["centre_px"], first["radius_px"])
    assert tr["seen"] == 1.0
    ff = fits.free_fall(tr["y"], FPS, s["px_per_m"], s["ground_row"], first["radius_px"])
    assert ff["ok"] and abs(ff["time_scale"] - 1.0) < 0.08, ff
    assert measure.colour_mask(bg, first["colour"]).sum() == 0     # nothing else in the studio has the ball's colour
    for case in calibrate.CASES:
        shot = calibrate.make_shot(case)
        assert shot["image"].shape[:2] == (768, 640)


def test_calibration_verdict():
    rows = []
    for name, kind, scales in [("drop_1.5m", "drop", [2.0, 2.1, 1.9, 2.05]), ("drop_3m", "drop", [2.0, 2.2, 1.95, 2.1]),
                               ("pendulum_0.5m", "pendulum", [1.0, 3.0, None, None]), ("pendulum_1.5m", "pendulum", [2.5, None, 1.2, None])]:
        for i, sc in enumerate(scales):
            rows.append(dict(case=name, kind=kind, seed=i, ok=sc is not None, why=None if sc else "lost", time_scale=sc, time_scale_if_trusted=sc,
                             bounces=dict(ok=True, count=2, restitution=0.7, flight_time_scales=[2.0, 2.1]) if kind == "drop" else None))
    s = calibrate.summarise(rows)
    assert s["verdict"]["drop"]["usable"] and not s["verdict"]["pendulum"]["usable"], s["verdict"]
    assert s["verdict"]["trust_video_time"]
    bad = [dict(r, time_scale=r["time_scale"] * (2.0 if r["case"] == "drop_3m" else 1.0)) if r["kind"] == "drop" else r for r in rows]
    assert not calibrate.summarise(bad)["verdict"]["drop"]["usable"]      # two heights disagree: no physics behind the fall


def test_block_from_prior_is_valid_and_sourced():
    for rec in (_rec(), _rec("tree", "rooted", (6, 14, 6), 5000.0, "model"), _rec("boat", "floating", (12, 3, 4), 9000.0, "model"),
                _rec("wall", "static", (30, 4, 1), 2e5)):
        b = blocks.from_prior("k", rec)
        assert blocks.validate(b) == [], (b["kind"], blocks.validate(b))
        assert all(v["src"] and 0 <= v["conf"] <= 1 for v in blocks.walk_values(b))
    b = blocks.from_prior("k", _rec())
    assert b["kind"] == "rigid" and b["wind"]["terminal_ms"]["v"] > 5 and b["wind"]["slides_at_ms"]["v"] > 0
    t = blocks.from_prior("k", _rec("tree", "rooted", (6, 14, 6), 5000.0, "model"))
    assert t["kind"] == "skeleton" and t["skeleton"]["archetype"] == "cantilever" and len(t["skeleton"]["joints"]) == 3
    f = blocks.from_prior("k", _rec("boat", "floating", (12, 3, 4), 9000.0, "model"))
    assert abs(f["buoyancy"]["displaced_m3"]["v"] - 9.0) < 1e-6 and 0.1 < f["buoyancy"]["heave_hz"]["v"] < 2
    json.dumps(blocks.compact(t))


def test_agent_entry_and_its_inconsistent_mass():
    b = blocks.from_prior("k", _rec("bench", "static"))
    b["kind"] = "static"
    a = dict(key="k", what_it_is="a park bench", kind="rigid", archetype="none", material="oak and cast iron", density_kg_m3=900, solid_fraction=0.07,
             mass_kg=55, friction_static=0.5, friction_dynamic=0.6, restitution=0.2, drag_coefficient=1.1, frontal_fill=0.5, stiffness_class="rigid",
             damping_ratio=0.05, collider="box", questions=[dict(probe="drop_bounce", ask="does it bounce", why="restitution")], confidence=0.6, why="loose furniture")
    notes = blocks.apply_agent(b, a)
    assert b["kind"] == "rigid" and b["mass_kg"]["src"] == "llm" and blocks.validate(b) == [], blocks.validate(b)
    assert b["friction"]["dynamic"]["v"] <= b["friction"]["static"]["v"] and notes
    a2 = dict(a, mass_kg=5000.0)
    b2 = blocks.from_prior("k", _rec("bench", "static")); n2 = blocks.apply_agent(b2, a2)
    assert any("disagrees" in n for n in n2) and b2["mass_kg"]["v"] < 2000 and b2["mass_kg"]["conf"] <= 0.3
    flag = blocks.from_prior("f", _rec("flag", "rooted", (1.5, 1.0, 0.02), 0.4))
    blocks.apply_agent(flag, dict(a, key="f", kind="skeleton", archetype="sheet", held="side", density_kg_m3=300, solid_fraction=0.04, mass_kg=0.4,
                                  stiffness_class="very flexible", damping_ratio=0.2, max_deflection_deg=80, questions=[]))
    assert flag["skeleton"]["archetype"] == "sheet" and flag["skeleton"]["gravity"] and blocks.validate(flag) == []


def test_archetypes_move_as_their_physics_says():
    c = arch.cantilever("t", 10.0, 2000.0, 0.45, 0.0)
    r = arch.simulate(c, seconds=14, kick=[0.5, 0, 0])
    assert r["ok"] and abs(r["freq_hz"] / 0.45 - 1) < 0.05, r["freq_hz"]
    small = arch.cantilever("f", 0.5, 0.05, 2.7, 0.0)
    assert abs(arch.simulate(small, seconds=4, kick=[0.2, 0, 0])["freq_hz"] / 2.7 - 1) < 0.05
    h = arch.hanging("l", 1.2, 5.0)
    r = arch.simulate(h, seconds=10, kick=[0.5, 0, 0])
    assert abs(r["freq_hz"] / (math.sqrt(9.81 / 1.2) / (2 * math.pi)) - 1) < 0.05, r["freq_hz"]
    flag = arch.sheet("f", 1.5, 1.0, 0.4)
    calm = arch.simulate(flag, seconds=3)
    blown = arch.simulate(flag, seconds=3, wind=[8.0, 0.0, 1.0])
    assert calm["ok"] and blown["ok"] and blown["max_disp_m"] > 0.05
    aw = arch.simulate(arch.sheet("a", 3, 1.5, 4, held="top+front"), seconds=3, wind=[0, 0, 10.0])
    assert aw["ok"] and aw["max_disp_m"] < 1.0                      # held at both edges: it billows, it does not fly
    ro = arch.rope("r", [0, 2, 0], [5, 2, 0], 3.0)
    r = arch.simulate(ro, seconds=8, kick=[0, 0, 0.8])
    assert r["ok"] and abs(r["freq_hz"] / ro["freq_hz"]["v"] - 1) < 0.25, (r["freq_hz"], ro["freq_hz"]["v"])
    m = arch.moored("b", 20000, 12, 4)
    assert m["joints"][0]["type"] == "tether" and m["freq_hz"]["v"] < 0.5


def test_apply_respects_review_bounds_and_evidence():
    b = blocks.from_prior("k", _rec())
    res = dict(id="drop_bounce:abc", updates=[dict(path=["restitution"], value=0.42, kind="ratio", conf=0.6, note="x"),
                                              dict(path=["friction", "dynamic"], value=0.2, kind="clock", conf=0.4, note="y"),
                                              dict(path=["probe_time_scale"], value=2.0, kind="clock", conf=0.4, apply=False)],
               review=dict(reply=dict(decision="accept", same_object=True, answers_question=True, trust=dict(ratio=True, angle=True, timing=False))))
    got = base.apply(b, res)
    assert [g["path"] for g in got] == ["restitution"] and b["restitution"]["src"] == "probe:drop_bounce:abc" and b["probes"] == ["drop_bounce:abc"]
    rej = dict(res, review=dict(reply=dict(decision="reject", trust=dict(ratio=True, angle=True, timing=True))))
    b2 = blocks.from_prior("k", _rec())
    assert base.apply(b2, rej) == [] and b2["restitution"]["src"] == "prior"
    # a threshold: it slid at tan = 0.4, the prior said 0.55 -> static friction comes down, dynamic stays under it
    b3 = blocks.from_prior("k", _rec())
    sl = dict(id="slide_slope:x", updates=[dict(path=["friction", "static"], value=0.4, kind="threshold", conf=0.35, bound="max")],
              review=dict(reply=dict(decision="accept", same_object=True, answers_question=True, trust=dict(ratio=True, angle=True, timing=False))))
    base.apply(b3, sl)
    assert b3["friction"]["static"]["v"] == 0.4 and b3["friction"]["dynamic"]["v"] <= 0.4
    hold = dict(sl, updates=[dict(path=["friction", "static"], value=0.3, kind="threshold", conf=0.35, bound="min")])
    assert base.apply(blocks.from_prior("k", _rec()), hold) == []      # it held at tan 0.3 and the prior is already above that
    assert agent.by_rule(dict(reading=dict(ok=True)))["reply"]["trust"]["timing"] is False


def test_probe_plans_draw_a_first_frame():
    b = blocks.from_prior("k", _rec())
    img = np.full((256, 256, 3), 206, np.uint8); mask = np.zeros((256, 256), bool); mask[120:220, 80:180] = True; img[mask] = (120, 80, 40)
    ctx = dict(render=dict(image=img, mask=mask, background=np.full((256, 256, 3), 206, np.uint8), px_per_unit=110.0, height_units=0.9, size=(256, 256), base_px=(128.0, 220.0)),
               ref_scale=1.0, fps=FPS, time_scale=None)
    for name in ("drop_bounce", "slide_slope", "fall_drag"):
        p = library.PROBES[name]
        assert p.applies(b)
        plan = p.plan(b, ctx)
        assert plan["shot"]["image"].shape[2] == 3 and plan["prompt"]
    plan = library.PROBES["drop_bounce"].plan(b, ctx)
    mk = plan["shot"]["markers"]["asset"]
    assert abs(mk["height_m"] - 0.9) < 0.08 and mk["mask"].sum() > 100       # pasted at the shot's own scale
    sk = blocks.from_prior("l", _rec("hanging_lamp", "rooted", (0.3, 1.0, 0.3), 4.0))
    sk["skeleton"] = blocks.default_skeleton(sk)
    assert sk["skeleton"]["archetype"] == "hanging"
    assert library.PROBES["swing"].plan(sk, ctx)["shot"]["markers"]["pendulum"]["length_m"] > 0.3


class _FakeClips:
    """Stands in for the video model: moves the pasted asset down the first frame as a ball of
    restitution `e` would fall, at `ts` clip seconds per real second, and writes an mp4."""
    fps = FPS

    def __init__(self, tmp, shot_of, e=0.5, ts=2.0, frames=97):
        self.tmp, self.shot_of, self.e, self.ts, self.frames = Path(tmp), shot_of, e, ts, frames

    def make(self, image, prompt, seed=0, negative=""):
        import cv2
        s = self.shot_of["shot"]; mk = s["markers"]["asset"]
        ys, xs = np.nonzero(mk["mask"])
        patch = image[ys.min():ys.max() + 1, xs.min():xs.max() + 1].copy(); pm = mk["mask"][ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        H0 = mk["lift_m"]; h = H0; v = 0.0; dt = 1 / FPS / self.ts / 20
        out = self.tmp / f"fake_{seed}.mp4"
        vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (image.shape[1], image.shape[0]))
        for f in range(self.frames):
            frame = s["background"].copy()
            top = int(round(s["ground_row"] - h * s["px_per_m"] - patch.shape[0]))
            region = frame[top: top + patch.shape[0], xs.min(): xs.max() + 1]
            region[pm[: region.shape[0]]] = patch[: region.shape[0]][pm[: region.shape[0]]]
            vw.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            for _ in range(20):
                v -= 9.81 * dt; h += v * dt
                if h < 0:
                    h = -h * self.e; v = -v * self.e
        vw.release()
        return out


def test_probe_loop_on_a_synthetic_clip():
    b = blocks.from_prior("k", _rec())
    img = np.full((256, 256, 3), 206, np.uint8); mask = np.zeros((256, 256), bool); mask[120:220, 80:180] = True; img[mask] = (120, 60, 30)
    ctx = dict(render=dict(image=img, mask=mask, background=np.full((256, 256, 3), 206, np.uint8), px_per_unit=110.0, height_units=0.9, size=(256, 256), base_px=(128.0, 220.0)),
               ref_scale=1.0, fps=FPS, time_scale=None)
    probe = library.PROBES["drop_bounce"]
    holder = {}
    real_plan = probe.plan

    def plan(block, c):
        holder.update(real_plan(block, c)); return holder
    with tempfile.TemporaryDirectory() as tmp:
        fake = _FakeClips(tmp, holder, e=0.5, ts=2.0)
        p2 = library.Probe(probe.name, probe.question, probe.kinds, plan, probe.read, probe.updates)
        r = base.run_probe(p2, b, ctx, fake, Path(tmp) / "out", use_api=False, log=lambda *_: None)
        assert r["reading"]["ok"], r["reading"]
        assert abs(r["reading"]["fall"]["time_scale"] / 2.0 - 1) < 0.12, r["reading"]["fall"]
        assert r["accepted"] and r["review"]["by"] == "rule"
        got = base.apply(b, r)
        assert [g["path"] for g in got] == ["restitution"], got
        assert abs(b["restitution"]["v"] - 0.5) < 0.08 and b["restitution"]["src"].startswith("probe:drop_bounce:")
        assert blocks.validate(b) == []
        assert (Path(tmp) / "out" / "drop_bounce_0.jpg").is_file()


def _agent_flower(**failure):
    return dict(key="k", what_it_is="an iris", kind="skeleton", archetype="cantilever", material="plant tissue", density_kg_m3=700, solid_fraction=0.01, mass_kg=0.04,
                friction_static=0.4, friction_dynamic=0.3, restitution=0.0, drag_coefficient=0.6, frontal_fill=0.25, stiffness_class="flexible", damping_ratio=0.1,
                collider="none", questions=[], confidence=0.6, why="a flower",
                failure=dict(dict(species="bearded iris", manner="the stalk kinks", wind_ms=15.0, spread=0.25, snap_share=0.4, snap_at=0.3, snapped_mass_share=0.5), **failure))


def test_failure_prior_equals_the_engines_defaults():
    # Unity, IFPlantBreak.Register: what it takes when a bundle has no failure section
    t = blocks.from_prior("k", _rec("tree", "rooted", (6, 14, 6), 5000.0, "model"))
    t["material"]["v"] = "green wood"; blocks.fill_derived(t); f = t["failure"]
    assert [f[k]["v"] for k in ("wind_ms", "spread", "snap_share", "snap_at")] == [36.0, 0.18, 0.5, 0.35]
    assert abs(f["piece_mass_kg"]["v"] - 5000 * 0.65 ** 2) < 1
    r = _rec("flower", "rooted", (0.3, 0.7, 0.3), 0.3, "model"); r["physical"]["material"] = "plant tissue"
    b = blocks.from_prior("k", r); f = b["failure"]
    assert abs(f["wind_ms"]["v"] - 8 * (0.7 / 0.5) ** -0.25) < 0.01 and f["snap_share"]["v"] == 0.35 and f["snap_at"]["v"] == 0.5
    assert abs(f["piece_mass_kg"]["v"] - 0.4 * b["wind"]["area_m2"]["v"] * 0.5) < 1e-4
    assert all(f[k]["src"] in ("prior", "scaling") for k in f) and blocks.validate(b) == []
    for other in (_rec(), _rec("flag", "rooted", (1.5, 1, 0.02), 0.4), _rec("boat", "floating", (12, 3, 4), 9000.0)):
        assert "failure" not in blocks.from_prior("k", other)          # only what is rooted and grows


def test_failure_from_the_agent_and_into_a_bundle():
    r = _rec("flower", "rooted", (0.3, 0.7, 0.3), 0.3, "model")
    b = blocks.from_prior("k", r); blocks.apply_agent(b, _agent_flower()); f = b["failure"]
    assert f["wind_ms"]["v"] == 15.0 and f["wind_ms"]["src"] == "llm" and "not read from a clip" in f["wind_ms"]["note"]
    assert f["species"]["v"] == "bearded iris" and abs(f["piece_mass_kg"]["v"] - 0.02) < 1e-6 and blocks.validate(b) == []
    light = blocks.from_prior("k", dict(r, physical=dict(r["physical"]))); blocks.apply_agent(light, dict(_agent_flower(), mass_kg=1.0, density_kg_m3=10))
    assert abs(light["failure"]["piece_mass_kg"]["v"] / (0.5 * min(1.0, light["mass_kg"]["v"])) - 1) < 1e-2      # half of the lighter of the two
    odd = blocks.from_prior("k", r); blocks.apply_agent(odd, _agent_flower(wind_ms=400.0, snap_at=1.5))
    assert odd["failure"]["wind_ms"]["src"] == "prior" and odd["failure"]["snap_at"]["src"] == "prior" and blocks.validate(odd) == []
    bad = json.loads(json.dumps(b)); bad["failure"]["wind_ms"]["src"] = "probe:gale_failure:x"
    assert any("no wind speed" in w for w in blocks.validate(bad))
    old = {"objects": {"k_v1": blocks.compact(blocks.from_prior("k_v1", r)), "other": {"key": "other", "kind": "static"}}, "wind": {"n": 1}}
    old["objects"]["k_v1"].pop("failure")
    new, done = blocks.graft(old, {"k": b})
    assert done == ["k_v1"] and new["objects"]["k_v1"]["failure"]["wind_ms"]["v"] == 15.0
    new["objects"]["k_v1"].pop("failure")
    assert new == old                                                  # nothing else moved


def _plant_frames(ending, T=97, W=512, H=320):
    """A drawn plant (stem and head) in a rising wind, rendered: it snaps at 0.4, goes over, or bends and comes back."""
    import cv2
    foot, h = (256, 275), 190.0
    base_img = np.zeros((H, W, 3), np.uint8); base_img[:] = (206, 214, 222); base_img[foot[1]:] = (150, 150, 144)

    def draw(img, a, b, deg, at=foot, drop=(0.0, 0.0)):
        th = math.radians(deg); d = np.array([math.sin(th), -math.cos(th)]); o = np.array(at, float) + drop
        p0, p1 = o + d * a * h, o + d * b * h
        cv2.line(img, tuple(int(v) for v in p0), tuple(int(v) for v in p1), (40, 90, 40), 14)
        for s in np.arange(0.3, 1.0, 0.14):
            if a <= s <= b:
                c = o + d * s * h
                cv2.circle(img, tuple(int(v) for v in c), 20, (120, 40, 120), -1)
    frames, mask = [], None
    for t in range(T):
        f = base_img.copy(); u = t / (T - 1)
        if ending == "bent":
            draw(f, 0, 1, 30 * math.sin(math.pi * u))
        elif ending == "over":
            draw(f, 0, 1, min(30 * u / 0.5, 30) if u < 0.5 else min(30 + 400 * (u - 0.5), 82))
        elif u < 0.5:
            draw(f, 0, 1, 50 * u)
        else:
            draw(f, 0, 0.4, 4); draw(f, 0.4, 1, 25 + 300 * (u - 0.5), drop=(900 * (u - 0.5), 30 * (u - 0.5)))
        if t == 0:
            mask = np.abs(f.astype(int) - base_img.astype(int)).max(axis=2) > 10
        frames.append((f.astype(np.int16) + np.random.default_rng(t).integers(-6, 6, f.shape)).clip(0, 255).astype(np.uint8))
    return np.array(frames), mask, foot


def test_a_plants_ending_is_read_from_its_silhouette():
    for ending in ("snapped", "over", "bent"):
        fr, mask, foot = _plant_frames(ending)
        r = measure.failure(measure.standing(fr, mask, foot))
        assert r["ok"] and r["outcome"] == ending, (ending, r)
        if ending == "snapped":
            assert abs(r["snap_at"] - 0.4) < 0.1 and 12 < r["lean_deg"] < 35, r
        if ending == "bent":
            assert 20 < r["survived_lean_deg"] < 40, r
    fr, mask, foot = _plant_frames("snapped")
    hand = fr.copy(); hand[12:, 20:40, 0:120] = (190, 140, 110); hand[12:, 20:120, 60:150] = (190, 140, 110)
    assert not measure.failure(measure.standing(hand, mask, foot))["ok"]          # a hand reaches in
    other = fr.copy(); other[2:, 60:120, 200:320] = (60, 30, 30)
    assert not measure.failure(measure.standing(other, mask, foot))["ok"]         # another plant from the first frames on


def test_gale_seeds_vote_together():
    r = _rec("flower", "rooted", (0.3, 0.7, 0.3), 0.3, "model")
    b = blocks.from_prior("k", r); blocks.apply_agent(b, _agent_flower())
    p = library.PROBES["gale_failure"]
    trust = lambda ok=True: dict(reply=dict(decision="accept" if ok else "reject", same_object=True, answers_question=True, trust=dict(ratio=True, angle=True, timing=False)))

    def res(i, o, at=None, ok=True, prompt="it bends until it gives way"):
        reading = dict(ok=True, outcome=o, **(dict(snap_at=at, lean_deg=40.0) if at else {}))
        return dict(id=f"gale_failure:{i}", prompt=prompt, reading=reading, updates=p.updates(b, reading, {}), review=trust(ok), accepted=ok)
    two = base.combine_results(p, b, [res(0, "snapped", 0.5), res(1, "over")], {})
    assert [".".join(u["path"]) for u in two["updates"]] == ["failure.snap_at", "failure.lean_deg"]         # two endings are no share
    none = base.combine_results(p, b, [res(0, "snapped", 0.5, ok=False), res(1, "bent")], {})
    assert none["updates"] == [] and base.apply(json.loads(json.dumps(b)), none) == []
    rs = [res(0, "snapped", 0.5), res(1, "snapped", 0.56), res(2, "snapped", 0.52), res(3, "over"), res(4, "over"), res(5, "snapped", 0.5), res(6, "bent"),
          res(7, "snapped", 0.1, ok=False), res(8, "snapped", 0.5, prompt="the stem snaps in two")]
    c = base.combine_results(p, b, rs, {}); share = next(u for u in c["updates"] if u["path"][-1] == "snap_share")
    assert abs(share["value"] - (4 + 2 * 0.4) / 8) < 1e-6, share                 # 4 of 6; the told one, the bent one and the rejected one have no vote
    before = b["failure"]["piece_mass_kg"]["v"]
    got = {g["path"] for g in base.apply(b, c)}
    assert got == {"failure.snap_share", "failure.snap_at", "failure.lean_deg"} and b["failure"]["wind_ms"]["src"] == "llm"
    assert b["failure"]["piece_mass_kg"]["v"] < before and blocks.validate(b) == []      # a higher break leaves a smaller top
    ctx = dict(render=dict(image=np.zeros((8, 8, 3), np.uint8), background=None, size=(8, 8)))
    first, second = (p.plan(b, dict(ctx, seed=i))["prompt"] for i in (0, 1))
    assert first != second and not library.one_sided(first) and not library.one_sided(second) and library.one_sided("the stem snaps in two")
    few = blocks.from_prior("k", r); blocks.apply_agent(few, dict(_agent_flower(), confidence=0.7))
    base.apply(few, base.combine_results(p, few, rs[:4], {}))
    assert few["failure"]["snap_share"]["src"] == "llm"                           # four seeds do not outweigh a surer agent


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
