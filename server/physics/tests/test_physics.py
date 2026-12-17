"""Run from server/:  python -m pytest physics/tests -q   (or python physics/tests/test_physics.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from physics.wind import WindParams, WindField, log_profile          # noqa: E402
from physics.water import WaterParams, WaterField, FloatingBody, G   # noqa: E402
from physics.skeleton import Skeleton, chain, measure, prior_skeleton, modal_reduce  # noqa: E402
from physics import plant                                           # noqa: E402


def test_wind_stable_60s():
    n = 64
    solid = np.zeros((n, n), np.float32); solid[28:36, 20:26] = 1.0
    drag = np.zeros((n, n), np.float32); drag[10:20, 40:55] = 0.15
    w = WindField(WindParams(n=n, size_m=100.0, origin=(-50, -50), speed_ms=6.0, gustiness=0.6), solid=solid, drag=drag)
    w.run(60.0)
    s = w.speed()
    assert np.isfinite(s).all()
    assert s.max() < 6.0 * 3.0, s.max()
    assert s[solid > 0.5].max() == 0.0


def test_wind_gust_front_speed():
    """A gust travels downwind at the base speed: the speed at a point 30 m downwind is the
    upwind point's, 30 m / U later."""
    U = 5.0
    w = WindField(WindParams(n=64, size_m=128.0, origin=(-64, -64), dir=(1, 0), speed_ms=U, gustiness=0.5, turn_rad=0.0))
    a, b = [], []
    w.run(20.0)
    for _ in range(int(60.0 / w.p.dt)):
        w.step()
        ua, va = w.sample_ref(-15.0, 0.0); ub, vb = w.sample_ref(15.0, 0.0)
        a.append(float(np.hypot(ua, va))); b.append(float(np.hypot(ub, vb)))
    a = np.array(a) - np.mean(a); b = np.array(b) - np.mean(b)
    lags = np.arange(0, int(15.0 / w.p.dt))
    cc = [float(np.dot(a[:len(a) - k], b[k:])) for k in lags]
    lag_s = lags[int(np.argmax(cc))] * w.p.dt
    assert abs(lag_s - 30.0 / U) < 1.0, lag_s
    return lag_s


def test_wind_shadow_behind_solid():
    n = 96
    solid = np.zeros((n, n), np.float32); solid[36:60, 44:50] = 1.0     # a wall across the wind
    w = WindField(WindParams(n=n, size_m=144.0, origin=(-72, -72), dir=(1, 0), speed_ms=5.0, gustiness=0.0), solid=solid)
    w.run(40.0)
    x_wall = -72 + 47 * 1.5
    behind = float(np.hypot(*w.sample_ref(x_wall + 9.0, 0.0)))
    upwind = float(np.hypot(*w.sample_ref(x_wall - 40.0, 0.0)))
    beside = float(np.hypot(*w.sample_ref(x_wall, 40.0)))
    assert behind < 0.5 * upwind, (behind, upwind)
    assert beside > 0.95 * upwind, (beside, upwind)          # the flow goes round
    return behind, upwind, beside


def test_wind_profile():
    assert abs(log_profile(10.0) - 1.0) < 1e-9
    assert log_profile(0.5) < 0.6 * log_profile(10.0)
    assert log_profile(0.0) == 0.0


def _pond(n=96, size=96.0, depth=3.0, **kw):
    bed = np.full((n, n), -depth, np.float32)
    bed[:4] = bed[-4:] = 1.0; bed[:, :4] = bed[:, -4:] = 1.0             # banks
    return WaterField(WaterParams(n=n, size_m=size, origin=(-size / 2, -size / 2), sponge_cells=0, **kw), bed=bed)


def test_water_mass_conserved_and_stable_60s():
    w = _pond()
    w.disturb(5.0, -8.0, 4.0, 0.6)
    v0 = w.volume()
    for _ in range(int(60.0 / w.p.dt)):
        w.step()
    assert np.isfinite(w.h).all()
    assert abs(w.volume() - v0) / v0 < 1e-9, (w.volume(), v0)
    assert np.abs(w.eta()).max() < 0.6
    return abs(w.volume() - v0) / v0


def test_water_runs_up_a_beach_and_back():
    """Waves from the open side flood ground over the water line, and a cliff's cells stay dry."""
    from physics.shore import shore_bed
    n, dx = 96, 1.2
    wet = np.zeros((n, n), bool); wet[40:] = True
    land = np.full((n, n), np.nan)
    land[:40] = 0.05 * (40 - np.arange(40))[:, None] * dx
    land[:40, :20] = 6.0
    bed = shore_bed(wet, land, dx, 8.0, (False, False, False, True))
    assert (bed[~wet] > 0).all() and (bed[wet] < 0).all() and bed[90, 60] < -2.0
    sponge = np.zeros((n, n)); sponge[-10:] = np.linspace(0, 1, 10)[:, None]
    f = WaterField(WaterParams(n=n, size_m=n * dx, kind="sea", swell_amp_m=0.5, swell_period_s=8.0, swell_dir=(0.0, -1.0), swell_tau_s=0.05,
                               damp_per_s=0.005, bed_drag=0.01, soak_m_s=0.01, level_m=0.0), bed, sponge=sponge)
    flooded = []
    for i in range(3000):
        f.step()
        if i > 1500:
            flooded.append(int((f.h[:40, 24:] > 0.03).sum()))
    assert np.isfinite(f.h).all() and max(flooded) > 72 and min(flooded) < 0.7 * max(flooded), (min(flooded), max(flooded))
    assert f.h[:39, :19].max() < 0.01
    return min(flooded), max(flooded)


def test_water_wave_speed():
    """A bump's crest runs at sqrt(g h)."""
    depth = 2.0
    w = _pond(n=128, size=256.0, depth=depth, damp_per_s=0.0)
    w.disturb(0.0, 0.0, 4.0, 0.2)
    T = 12.0
    for _ in range(int(T / w.p.dt)):
        w.step()
    row = w.eta()[64, 64:]
    front = float(np.argmax(row)) * w.p.dx                   # the leading crest
    c = np.sqrt(G * depth)
    assert abs(front - c * T) < 0.12 * c * T, (front, c * T)
    return front / T, c


def test_water_body_floats_and_conserves():
    w = _pond()
    v0 = w.volume()
    b = w.add_body(FloatingBody(x=0.0, z=0.0, length_m=12.0, beam_m=4.0, mass_kg=20000.0, height_m=2.5))
    b.y += 0.5                                              # dropped from half a metre up
    for _ in range(int(40.0 / w.p.dt)):
        w.step()
    assert abs(w.volume() - v0) / v0 < 1e-9
    assert abs(b.y - (w.p.level_m - b.draft)) < 0.08, (b.y, -b.draft)
    assert abs(b.vy) < 0.05 and abs(b.pitch) < 0.02 and abs(b.roll) < 0.02
    return b.y, -b.draft


def test_water_body_wake():
    w = _pond(n=128, size=128.0)
    b = w.add_body(FloatingBody(x=-30.0, z=0.0, yaw=np.pi / 2, length_m=12.0, beam_m=4.0, mass_kg=20000.0))
    for _ in range(int(5.0 / w.p.dt)):
        w.step()
    calm = float(np.abs(w.eta()).max())
    for _ in range(int(12.0 / w.p.dt)):
        b.x += 4.0 * w.p.dt
        w.step()
    e = w.eta()
    wt, _, _ = w._footprint(b)
    wake = float(np.abs(e[wt == 0]).max())
    assert wake > 0.03, wake
    assert np.isfinite(e).all()
    return calm, wake


def test_skeleton_natural_frequency():
    """One free node on a clamped massless rod: f = sqrt(k / (m L^2)) / (2 pi)."""
    L, m, k = 2.0, 3.0, 150.0
    spec = {"asset": "rod", "nodes": [{"p": [0, -1, 0], "m": 1, "fixed": True}, {"p": [0, 0, 0], "m": 1, "fixed": True},
                                      {"p": [0, L, 0], "m": m, "fixed": False}],
            "springs": [{"a": 1, "b": 2, "k": 1e7, "c": 0.0}], "bend": [{"a": 0, "b": 1, "c": 2, "k": k, "d": 0.0}],
            "drag": {"cdA": [0, 0, 0]}}
    s = Skeleton(spec)
    s.p[2] = [0.1, np.sqrt(L * L - 0.01), 0.0]
    dt = 1 / 240
    xs = []
    for _ in range(int(20.0 / dt)):
        s.step(dt)
        xs.append(s.p[2, 0])
    xs = np.array(xs)
    up = np.where((xs[:-1] <= 0) & (xs[1:] > 0))[0]
    f = (len(up) - 1) / ((up[-1] - up[0]) * dt)
    f0 = np.sqrt(k / (m * L * L)) / (2 * np.pi)
    assert abs(f - f0) / f0 < 0.02, (f, f0)
    assert abs(np.linalg.norm(s.p[2]) - L) < 1e-3            # the rod keeps its length
    assert np.abs(xs).max() < 0.11                           # no energy gained
    return f, f0


def test_skeleton_stable_in_gusts_60s():
    spec = prior_skeleton("tree", 12.0, 0.5, 0.05, wind_ms=5.0)
    s = Skeleton(spec)
    dt = 1 / 60
    for i in range(int(60.0 / dt)):
        t = i * dt
        s.step(dt, wind=[6.0 + 5.0 * np.sin(0.7 * t), 0.0, 2.0 * np.sin(1.3 * t)])
    assert np.isfinite(s.p).all()
    assert np.abs(s.tip_deflection()).max() < 0.6


def test_prior_skeleton_matches_its_numbers():
    spec = prior_skeleton("flower", 0.6, 1.4, 0.12, wind_ms=4.0, damping_ratio=0.15)
    m = measure(spec, 4.0)
    assert abs(m["freq_hz"] - 1.4) / 1.4 < 0.08, m
    assert abs(m["amp_rad"] - 0.12) / 0.12 < 0.12, m
    r = modal_reduce(spec)
    assert abs(r["heightM"] - 0.6) < 1e-6 and r["freqHz"] > 0
    return m

def _tree_with_boughs(mass_kg=6000.0, height=15.0):
    """A heavy stem chain with light lateral boughs on stiff bends: the case that blew up."""
    spec = prior_skeleton("tree", height, 0.4, 0.002, wind_ms=5.0, mass_kg=mass_kg, segments=6)
    nodes, bend, cda = spec["nodes"], spec["bend"], spec["drag"]["cdA"]
    stem = [i for i, n in enumerate(nodes) if not n.get("fixed")]
    kmax = max(b["k"] for b in bend)
    for i in stem[2:]:
        for sx in (-1.0, 1.0):
            p = nodes[i]["p"]
            nodes.append({"p": [p[0] + sx * 3.0, p[1] + 0.5, p[2]], "m": 2.0, "fixed": False})
            j = len(nodes) - 1
            spec["springs"].append({"a": i, "b": j, "k": 1e6, "c": 0.0})
            bend.append({"a": i - 1, "b": i, "c": j, "k": kmax, "d": 0.1 * kmax})   # a 2 kg bough held as stiffly as the stem
            cda.append(1.5)
    return spec


def test_bough_nodes_stay_stable_on_a_6t_tree():
    """2 kg boughs held as stiffly as a 6 t stem want 400 substeps a frame; at 20 (a frame's
    budget, as SkeletonSim.cs caps it) the bend bound has to hold them."""
    spec = _tree_with_boughs()
    s = Skeleton(spec)
    assert s.substeps(1 / 60) > 100
    dt = 1 / 60
    rng = np.random.default_rng(0)
    worst = 0.0
    for k in range(int(20 / dt)):
        gust = 5.0 * (1.0 + 0.6 * np.sin(0.7 * k * dt)) + rng.normal(0, 1.0)
        s.step(dt, np.array([gust, 0.0, 0.3 * gust]), substeps=20)
        worst = max(worst, float(np.abs(s.p - s.p0).max()))
    assert np.isfinite(s.p).all()
    assert worst < 3.0, worst                     # boughs move, nothing flies off
    assert s.clamped > 0                          # and it was the bound that kept it so
    return worst


def _paris_tree_slices():
    tr = dict(freqHz=0.45, dampingRatio=0.1, ampRad=0.0007, windMs=5.0, heightM=15.0)
    tr.update(plant.levels(15.0, "tree", 0.45, {"crownBase": 0.35, "crownRadiusFrac": 0.3, "source": "mesh"}))
    fl = dict(freqHz=2.0, dampingRatio=0.12, ampRad=0.047, windMs=2.5, heightM=0.34)
    fl.update(plant.levels(0.34, "flower", 2.0))
    return tr, fl


def test_plant_levels_rules():
    tr, fl = _paris_tree_slices()
    # boughs answer faster than the stem, by sqrt(H / L) (Rodriguez et al. 2008)
    assert abs(tr["crownFreqHz"] - 0.45 * np.sqrt(15.0 / tr["crownLenM"])) < 1e-3
    assert tr["crownFreqHz"] > 1.2 * 0.45 and tr["flutterHz"] > tr["crownFreqHz"]
    assert tr["crownAmpRad"] > 10 * tr["ampRad"]              # the crown moves far more than the trunk leans
    assert fl["crownAmpRad"] == 0.0 and fl["crownLenM"] == 0.0  # a flower is its skeleton's first mode
    # a clip scales the prior between a half and double, never beyond
    bands = [dict(height_frac=h, disp_px_rms=d, points=100) for h, d in ((0.1, 0.0), (0.3, 5.0), (0.5, 5.5), (0.7, 10.4), (0.9, 4.5))]
    c = plant.levels_from_clip(bands, flutter_ratio=7.0)
    assert 0.5 <= c["crown_scale"] <= 2.0 and c["flutter_scale"] == 2.0
    lv = plant.levels(15.0, "tree", 0.45, None, c)
    assert abs(lv["crownAmpRad"] - plant.BOUGH_SWING * c["crown_scale"]) < 1e-4


def test_plant_response_tree_at_5ms():
    """A 15 m tree in 5 m/s with gusts: the trunk's tip moves about a centimetre, a bough's
    end around ten, leaves a couple; all bounded over 60 s."""
    tr, fl = _paris_tree_slices()
    w = WindField(WindParams(n=64, size_m=100.0, origin=(-50, -50), speed_ms=5.0, gustiness=0.5))
    r = plant.PlantResponse(w, [tr, fl])
    pts = np.array([[0, 15, 0], [4.5, 10, 0], [0, 10, 4.5], [0.2, 2.0, 0.0]], float)
    trunk, crown, flut, low = [], [], [], []
    for k in range(int(60.0 / w.p.dt)):
        w.step(); r.step()
        if k * w.p.dt > 20.0:
            o = plant.vertex_offset(r, 0, (0.0, 0.0, 0.0), pts, w.t)
            trunk.append(np.hypot(*o["trunk"][0])); crown.append(np.hypot(*o["crown"][1]))
            flut.append(np.hypot(*o["flutter"][1])); low.append(np.linalg.norm(o["offset"][3]))
    assert np.isfinite(r.crown).all() and np.abs(r.crown).max() < 0.9
    assert 0.003 < np.mean(trunk) < 0.05, np.mean(trunk)
    assert 0.04 < np.mean(crown) < 0.4, np.mean(crown)
    assert np.mean(crown) > 5 * np.mean(trunk)
    assert 0.003 < np.max(flut) < 0.08, np.max(flut)
    assert np.max(low) < 0.01                      # the bare trunk below the crown barely moves
    return (float(np.mean(trunk)), float(np.max(trunk)), float(np.mean(crown)), float(np.max(crown)), float(np.max(flut)))


def test_crown_gust_front_crosses_a_row():
    """Two trees 30 m apart along the wind: the downwind crown answers a gust 30 m / U later."""
    U = 5.0
    tr, _ = _paris_tree_slices()
    w = WindField(WindParams(n=64, size_m=128.0, origin=(-64, -64), dir=(1, 0), speed_ms=U, gustiness=0.6, turn_rad=0.0))
    r = plant.PlantResponse(w, [tr])
    w.run(10.0)
    a, b = [], []
    for _ in range(int(80.0 / w.p.dt)):
        w.step(); r.step()
        ax, az = r.sample_crown(0, -15.0, 0.0); bx, bz = r.sample_crown(0, 15.0, 0.0)
        a.append(float(ax)); b.append(float(bx))
    # the slow part of the swing (the gust), not the boughs' own ringing
    k = int(2.0 / w.p.dt)
    sm = lambda v: np.convolve(np.array(v) - np.mean(v), np.ones(k) / k, mode="valid")
    a, b = sm(a), sm(b)
    lags = np.arange(0, int(15.0 / w.p.dt))
    cc = [float(np.dot(a[:len(a) - j], b[j:])) for j in lags]
    lag_s = lags[int(np.argmax(cc))] * w.p.dt
    assert abs(lag_s - 30.0 / U) < 1.5, lag_s
    return lag_s


def test_crown_profile_from_points():
    rng = np.random.default_rng(1)
    stem = np.stack([rng.normal(0, 0.1, 400), rng.uniform(0, 5, 400), rng.normal(0, 0.1, 400)], 1)
    ang, rad = rng.uniform(0, 6.28, 4000), rng.uniform(0, 4.0, 4000)
    crown = np.stack([rad * np.cos(ang), rng.uniform(5, 14, 4000), rad * np.sin(ang)], 1)
    pr = plant.crown_profile(np.concatenate([stem, crown]))
    assert 0.25 <= pr["crownBase"] <= 0.45, pr
    assert 0.2 < pr["crownRadiusFrac"] < 0.32, pr


if __name__ == "__main__":
    import time
    ok = True
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            t0 = time.time()
            try:
                r = fn()
                print(f"PASS {name} ({time.time() - t0:.1f} s){'' if r is None else '  ' + str(r)}")
            except AssertionError as e:
                ok = False
                print(f"FAIL {name}: {e}")
    sys.exit(0 if ok else 1)
