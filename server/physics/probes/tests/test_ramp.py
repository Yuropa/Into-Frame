"""CPU tests for the rising-wind ramp (probes/ramp.py): clip time binned into wind speeds by the prompted schedule,
the whole ramp on drawn clips of a plant whose lean follows the wind as it rises (or ignores it, or the wind starts
late), and the audio-only gate for a struck object's sound (probes/agent.py).
Run the file directly (pytest is not installed): python physics/probes/tests/test_ramp.py"""
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from physics import blocks  # noqa: E402
from physics.probes import agent, base, library, ramp, sweep  # noqa: E402
from physics.probes.tests.test_sweep import _draw_plant, _plant_render, _rec  # noqa: E402

FPS = 24.0


def test_time_is_binned_into_wind_speeds_by_the_schedule():
    n = int(ramp.SECONDS * FPS)
    t = np.arange(n) / FPS
    v = ramp.wind_at(t, n / FPS)
    assert v[0] == 0.0 and v[int(0.9 * FPS)] == 0.0 and abs(v[-1] - ramp.TOP_MS * (n - 1) / n * 1.0) < 0.3
    assert abs(float(ramp.wind_at(5.5, 10.0)) - 10.0) < 1e-9 and abs(ramp.time_at(10.0, 10.0) - 5.5) < 1e-9
    bins = ramp.bins_for(n, FPS)
    assert [b["ms"] for b in bins] == [ramp.centre(a, b) for a, b in zip(ramp.BIN_EDGES[:-1], ramp.BIN_EDGES[1:])]
    allf = np.concatenate([b["frames"] for b in bins])
    assert len(allf) == len(set(allf.tolist()))                                    # no frame in two bins
    assert bins[-1]["frames"][-1] == n - 1                                         # the gale bin runs to the end
    for b in bins:                                                                 # every frame's wind is inside its bin
        assert np.all((v[b["frames"]] >= b["lo"]) & (v[b["frames"]] <= b["hi"])), b["ms"]
        assert len(b["frames"]) >= 0.4 * FPS, (b["ms"], len(b["frames"]))
        # a linear ramp: a bin's frames span its share of the rising part of the clip
        want = (b["hi"] - b["lo"]) / ramp.TOP_MS * (n / FPS - ramp.CALM_S) * FPS
        assert abs(len(b["frames"]) - want) <= 2, (b["ms"], len(b["frames"]), want)
    # a clip that came back shorter keeps the schedule as a share of its own length
    short = ramp.bins_for(int(8 * FPS), FPS)
    assert short[-1]["frames"][-1] == int(8 * FPS) - 1 and len(short[0]["frames"]) < len(bins[0]["frames"])


def test_prompts_state_the_direction_and_the_schedule_never_the_lean():
    tree = blocks.from_prior("tree", _rec())
    ctx = dict(sweep_render=_plant_render())
    w = ramp.plan_ramp(tree, ctx, "words")
    nb = ramp.plan_ramp(tree, ctx, "numbers")
    for p in (w, nb):
        assert "from the left side of the picture towards the right side" in p["prompt"]
        assert "calm" in p["prompt"] and "gale" in p["prompt"] and "no text" in p["tail"].lower()
        assert not re.search(r"\b(lean|bend)s?\b.*\d+ ?deg", p["prompt"])
    assert not re.search(r"\d+ ?(m/s|metres per second)", w["prompt"])              # nothing for the model to draw as a caption
    assert "20 metres per second" in nb["prompt"] and "10 metres per second after 5.5 seconds" in nb["prompt"]


class _RampClips:
    """Stands in for the video model: one clip of `seconds` in which the wind follows the prompted schedule (or starts
    `delay_s` late); the plant's top leans lean(v) downwind with a sway that grows with v, and sheds leaves downwind in strong wind."""
    fps = FPS
    video_model = "fake"

    def __init__(self, tmp, render, lean, delay_s=0.0, sway=True, shed=True, redraw=False):
        self.tmp, self.r, self.lean, self.delay, self.sway, self.shed, self.redraw = Path(tmp), render, lean, delay_s, sway, shed, redraw
        self.calls = []

    def make(self, image, prompt, seed=0, negative="", seconds=None):
        import cv2
        secs = float(seconds or 5)
        self.calls.append(secs)
        out = self.tmp / f"ramp_{len(self.calls)}_{seed}.mp4"
        n = int(round(secs * FPS))
        vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, self.r["size"])
        rng = np.random.default_rng(seed + 7)
        leaves = []
        calm = "calm (about 2 m/s)" in prompt.lower() or "light breeze (beaufort" in prompt.lower()   # the sweep's calm anchor clip
        for i in range(n):
            t = i / FPS
            v = 1.5 if calm else float(ramp.wind_at(t - self.delay, secs - self.delay))
            deg = self.lean(v) + (0.12 * v * math.sin(2 * math.pi * 0.9 * t + seed) if self.sway else 0.0)
            img = _draw_plant(self.r, deg)
            if self.redraw and i < 16:
                u = i / 16.0
                other = _draw_plant(dict(self.r, base_px=(self.r["base_px"][0] - 200 + 12 * i, self.r["base_px"][1])), 0.0, crown=30)
                img = np.where((other != self.r["background"]).any(axis=2, keepdims=True) & (u < 0.9), other, img)
            if self.shed and not calm and v > 8:
                for _ in range(rng.poisson(0.05 * v)):
                    fx, fy = self.r["base_px"]
                    leaves.append([fx + rng.normal(0, 20), fy - self.r["height_px"] * rng.uniform(0.6, 1.0)])
            for lf in leaves:
                lf[0] += 0.9 * max(v, 4.0); lf[1] += rng.normal(0.5, 1.0)
                cv2.circle(img, (int(lf[0]), int(lf[1])), 3, (40, 110, 40), -1)
            vw.write(cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        vw.release()
        return out


def _block():
    b = blocks.from_prior("t", _rec()); b["base"] = "t"
    return b


def test_the_ramp_on_drawn_clips_reads_the_lean_curve():
    b = _block()
    r0 = _plant_render()
    with tempfile.TemporaryDirectory() as tmp:
        clips = _RampClips(tmp, r0, lambda v: 0.04 * v ** 1.8)
        ctx = dict(render=r0, sweep_render=r0, ref_scale=1.0, fps=FPS)
        res = ramp.run(json.loads(json.dumps(b)), ctx, clips, Path(tmp) / "out", seeds=(0, 1), use_api=False, log=lambda *_: None, anchor=True)
        assert clips.calls[0] == 5.0 and clips.calls[1:] == [10.0, 10.0], clips.calls      # the calm anchor keeps the maker's length
        assert res["anchor"]["used"], res["anchor"]
        assert [s["style"] for s in res["seeds"]] == ["words", "numbers"]
        rd = res["seeds"][0]["reading"]
        assert rd["ok"], rd.get("why")
        assert rd["schedule"]["ok"] and rd["schedule"]["motion_rho"] > 0.8, rd["schedule"]
        assert rd["zero"]["src"] == "the clip's own calm", rd["zero"]
        leans = [x["lean_deg"] for x in rd["bins"] if x["ok"]]
        assert len(leans) >= 5 and all(y > x for x, y in zip(leans, leans[1:])), leans
        # the lean in each bin is the drawn one at the bin's mapped wind
        for x in rd["bins"]:
            if x["ok"] and x["ms"] >= 7:
                assert abs(x["lean_deg"] - 0.04 * x["ms"] ** 1.8) < 0.25 * 0.04 * x["ms"] ** 1.8 + 0.4, (x["ms"], x["lean_deg"])
        assert res["accepted"], res["fit"].get("why")
        assert 1.3 < res["fit"]["n"] < 2.3, res["fit"]["n"]
        assert (Path(tmp) / "out" / "ramp_take0_words.jpg").is_file() and (Path(tmp) / "out" / "ramp_take1_numbers.jpg").is_file()
        blk = json.loads(json.dumps(b))
        base.apply(blk, res)
        assert blk["skeleton"]["wind_curve"]["src"].startswith("probe:wind_ramp:")
        json.dumps(blocks.strip_tracks(res))                                             # it can be written


def test_the_ramp_rejects_a_clip_that_ignores_the_wind_or_starts_it_late():
    b = _block()
    r0 = _plant_render()
    with tempfile.TemporaryDirectory() as tmp:
        ctx = dict(render=r0, sweep_render=r0, ref_scale=1.0, fps=FPS)
        # the same lean all the way and the same flutter: nothing rises
        flat = ramp.run(json.loads(json.dumps(b)), dict(ctx), _RampClips(tmp, r0, lambda v: 4.0, sway=False, shed=False), Path(tmp) / "flat",
                        seeds=(0,), use_api=False, log=lambda *_: None, anchor=False)
        assert not flat["accepted"] and flat["updates"] == []
        assert "not seen to rise" in str(flat["seeds"][0]["reading"]["why"]), flat["seeds"][0]["reading"].get("why")
        # the wind holds off until 6.5 s, then rises: the motion starts where the schedule has nearly a gale
        late = ramp.run(json.loads(json.dumps(b)), dict(ctx), _RampClips(tmp, r0, lambda v: 0.04 * v ** 1.8, delay_s=6.5), Path(tmp) / "late",
                        seeds=(0,), use_api=False, log=lambda *_: None, anchor=False)
        sc = late["seeds"][0]["reading"]["schedule"]
        assert not sc["ok"] and "does not follow the schedule" in sc["why"], sc
        assert not late["accepted"]


def test_the_ramp_skips_an_opening_redraw():
    b = _block()
    r0 = _plant_render()
    with tempfile.TemporaryDirectory() as tmp:
        ctx = dict(render=r0, sweep_render=r0, ref_scale=1.0, fps=FPS)
        res = ramp.run(json.loads(json.dumps(b)), ctx, _RampClips(tmp, r0, lambda v: 0.04 * v ** 1.8, redraw=True), Path(tmp) / "out",
                       seeds=(0,), use_api=False, log=lambda *_: None, anchor=False)
        rd = res["seeds"][0]["reading"]
        assert rd["settle"]["start"] >= 12, rd["settle"]
        assert rd["ok"], rd.get("why")


def test_audio_readings_pass_their_own_gate():
    b = blocks.from_prior("bench", dict(_rec("bench", "dynamic", (1.8, 0.8, 0.5), 60.0)))
    ups = library._sound_updates(b, dict(ok=True, cls="metal", ring_s=1.0, centroid_hz=2000, tonal=0.4), {})
    assert ups and all(u.get("source") == "audio" for u in ups)
    redrawn = dict(decision="reject", same_object=False, answers_question=True, trust=dict(ratio=False, angle=False, timing=False))
    assert all(agent.allowed(u, redrawn) for u in ups)                              # the sound stands on its own
    assert not agent.allowed(dict(path=["mass_kg"], value=1.0, kind="ratio", conf=0.5), redrawn)   # a picture reading does not
    assert not agent.allowed(ups[0], None) and not agent.allowed(ups[0], {})
    accepted = dict(decision="accept", same_object=True, answers_question=True, trust=dict(ratio=True, angle=True, timing=False))
    assert agent.conf_for(ups[0], accepted) == ups[0]["conf"]
    assert agent.conf_for(ups[0], redrawn) == round(ups[0]["conf"] * agent.AUDIO_UNREVIEWED, 3)
    blk = json.loads(json.dumps(b))
    applied = base.apply(blk, dict(id="impact_sound:x", updates=ups, review=dict(by="agent", reply=redrawn)))
    assert blk["acoustic"]["v"] == "metal" and abs(blk["acoustic"]["conf"] - 0.35) < 1e-9, blk["acoustic"]
    assert any(a["path"] == "acoustic" for a in applied)


def test_a_rejected_clip_still_gives_its_sound():
    """run_probe on a struck object whose picture the review rejects: the result is marked audio_only and its sound lands."""
    from physics.probes import measure  # noqa: F401
    b = blocks.from_prior("bench", dict(_rec("bench", "dynamic", (1.8, 0.8, 0.5), 60.0)))
    r0 = _plant_render()
    reject = dict(reply=dict(decision="reject", same_object=False, answers_question=True, trust=dict(ratio=False, angle=False, timing=False),
                             note="the bench is redrawn"), usd=0.0, cached=False, by="test")
    p = library.Probe("impact_sound", "Struck, what is it?", ("rigid",), lambda blk, ctx: dict(shot=dict(image=r0["image"], size=r0["size"]), prompt="struck", meta={}),
                      lambda blk, plan, video, ctx: dict(ok=True, cls="metal", ring_s=1.0, centroid_hz=2000, tonal=0.4), library._sound_updates)
    with tempfile.TemporaryDirectory() as tmp:
        clips = _RampClips(tmp, r0, lambda v: 0.0, sway=False, shed=False)
        was = base.agent_mod.by_rule
        base.agent_mod.by_rule = lambda rec: reject
        try:
            res = base.run_probe(p, b, dict(fps=FPS), clips, Path(tmp) / "o", use_api=False, log=lambda *_: None)
        finally:
            base.agent_mod.by_rule = was
        assert not res["accepted"] and res["audio_only"], res
        blk = json.loads(json.dumps(b))
        base.apply(blk, res)
        assert blk["acoustic"]["v"] == "metal"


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
