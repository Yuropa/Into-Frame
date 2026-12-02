"""Run from server/:  python -m pytest physics/tests -q   (or python physics/tests/test_physics.py)."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from physics.wind import WindParams, WindField, log_profile          # noqa: E402
from physics.water import WaterParams, WaterField, FloatingBody, G   # noqa: E402
from physics.skeleton import Skeleton, chain, measure, prior_skeleton, modal_reduce  # noqa: E402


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
