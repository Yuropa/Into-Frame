"""The tilting-plank friction probe (library slide_tilt) on drawn clips: the plank tilts from
almost flat, the block lets go at a known angle (or never). Run as a plain script."""
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from physics.probes import library, shots  # noqa: E402

FPS = 24.0


def _block(mu=0.6, mat="granite"):
    return dict(key="rock", kind="rigid", base="rock", name="rock", material=dict(v=mat), friction=dict(static=dict(v=mu)), mass_kg=dict(v=20.0),
                size_m=[0.3, 0.3, 0.3])


def _ctx():
    return dict(render=dict(height_units=1.0), ref_scale=0.3, fps=FPS)


def _clip(path, slip_deg=None, end_deg=48.0, seconds=10, tumble=False, size_jump=False):
    """The plank rising from 6 deg to `end_deg`; the block fixed on it until `slip_deg`, then sliding to the foot."""
    import cv2
    T = int(seconds * FPS)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (1024, 576))
    along, v = 0.35, 0.0
    for t in range(T):
        a = library.TILT_START_DEG + (end_deg - library.TILT_START_DEG) * t / (T - 1)
        if slip_deg is not None and a >= slip_deg:
            v += 0.012; along = min(along + v, 2.6)
        s = shots.studio((1024, 576), span_m=2.6, ground_share=0.10)
        shots.add_plank(s, a, length_m=3.0, foot_x_share=0.86)
        side = 0.3 * (1.9 if size_jump and t > T // 3 else 1.0)
        shots.add_block(s, on_ramp=True, side_m=side, along_m=along)
        im = s["image"]
        if tumble and slip_deg is not None and a >= slip_deg + 2:
            im = s["background"].copy()
            shots.add_plank(dict(s, image=im), a, length_m=3.0, foot_x_share=0.86)
            cv2.circle(im, (200, 60), 30, shots.BALL, -1)
        vw.write(cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
    vw.release()


def test_slip_angle():
    b = _block(); plan = library._tilt_plan(b, _ctx())
    assert plan["seconds"] == 10 and "granite" in plan["prompt"]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.mp4"; _clip(p, slip_deg=31.0)
        r = library._tilt_read(b, plan, p, _ctx())
    assert r["ok"], r.get("why")
    assert r["slides"] and abs(r["angle_deg"] - 31.0) < 2.5, r["angle_deg"]
    ups = library._tilt_updates(b, r, _ctx())
    assert ups and ups[0]["path"] == ["friction", "static"] and abs(ups[0]["value"] - math.tan(math.radians(31))) < 0.06 and ups[0]["kind"] == "angle"
    print("slip", r["angle_deg"], ups[0]["value"])


def test_never_slips():
    b = _block(); plan = library._tilt_plan(b, _ctx())
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.mp4"; _clip(p, slip_deg=None, end_deg=40.0)
        r = library._tilt_read(b, plan, p, _ctx())
    assert r["ok"] and r["slides"] is False and abs(r["angle_deg"] - 40.0) < 2.5, r
    u = library._tilt_updates(b, r, _ctx())[0]
    assert u["bound"] == "min" and u["kind"] == "threshold"


def test_flat_plank_rejected():
    b = _block(); plan = library._tilt_plan(b, _ctx())
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.mp4"; _clip(p, slip_deg=None, end_deg=10.0)
        r = library._tilt_read(b, plan, p, _ctx())
    assert not r["ok"] and "tilts only" in r["why"], r


def test_slides_at_once_rejected():
    b = _block(); plan = library._tilt_plan(b, _ctx())
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.mp4"; _clip(p, slip_deg=6.5)
        r = library._tilt_read(b, plan, p, _ctx())
    assert not r["ok"] and "at once" in (r["why"] or ""), r


def test_block_redrawn_rejected():
    b = _block(); plan = library._tilt_plan(b, _ctx())
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "c.mp4"; _clip(p, slip_deg=35.0, size_jump=True)
        r = library._tilt_read(b, plan, p, _ctx())
    assert not r["ok"], r


def test_combine():
    rev = dict(reply=dict(decision="accept", same_object=True, answers_question=True, trust=dict(ratio=True, angle=True, timing=False)))
    up = lambda v, bound=None: dict(path=["friction", "static"], value=v, kind="threshold" if bound else "angle", conf=0.45, **({"bound": bound} if bound else {}))
    c = library._tilt_combine(_block(), [dict(review=rev, updates=[up(0.6)]), dict(review=rev, updates=[up(0.66)])], _ctx())
    assert len(c) == 1 and abs(c[0]["value"] - 0.63) < 1e-6 and c[0]["conf"] == 0.55
    assert library._tilt_combine(_block(), [dict(review=rev, updates=[up(0.4)]), dict(review=rev, updates=[up(0.9, "min")])], _ctx()) == []
    no = dict(reply=dict(rev["reply"], trust=dict(ratio=True, angle=False, timing=False)))
    assert library._tilt_combine(_block(), [dict(review=no, updates=[up(0.6)])], _ctx()) == []
    assert "slide_tilt" in library.DEFAULT_BY_KIND["rigid"] and library.PROBES["slide_tilt"].applies(_block())


def test_retry_keeps_the_probes_own_words():
    """A review's retry on a measuring probe runs the same prompt on the next seed, never the review's rewording."""
    from physics.probes import base
    p = library.PROBES["slide_tilt"]
    assert p.retry_rewords is False and library.PROBES["drop_bounce"].retry_rewords is False and library.PROBES["impact_sound"].retry_rewords

    class Fake:
        fps = FPS
        def __init__(self, d): self.d = Path(d); self.calls = []
        def make(self, image, prompt, seed=0, negative="", seconds=None):
            self.calls.append((prompt, seed)); out = self.d / f"c{seed}.mp4"
            _clip(out, slip_deg=30.0); return out
    import physics.probes.agent as ag
    keep = ag.by_rule
    ag.by_rule = lambda rec: dict(by="rule", reply=dict(decision="retry", retry_prompt="It stays completely still until the slope is steep.", note="x",
                                                        trust=dict(ratio=True, angle=True, timing=False)))
    try:
        with tempfile.TemporaryDirectory() as d:
            f = Fake(d)
            base.run_probe(p, _block(), _ctx(), f, Path(d) / "out", seed=0, use_api=False, log=lambda *_: None)
    finally:
        ag.by_rule = keep
    assert len(f.calls) == 2 and f.calls[0][0] == f.calls[1][0] and [s for _, s in f.calls] == [0, 1], f.calls


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
