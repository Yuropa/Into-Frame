"""CPU tests for the soundscape: classes, cutting, synthesis, the plan and the bundle.
Run directly (no pytest): python pipeline/soundscape/tests/test_soundscape.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pipeline.soundscape import audio, build, bundle, cut, materials as mat, plan, synth  # noqa: E402
from pipeline.soundscape.generator import AudioGenerator, read_audio  # noqa: E402

R = cut.RATE
rng = np.random.default_rng(0)


def hiss(s, lo=300, hi=6000):
    x = signal.sosfilt(signal.butter(2, [lo, hi], "band", fs=R, output="sos"), rng.normal(size=(int(s * R), 2)), axis=0)
    return (0.2 * x / np.abs(x).max()).astype(np.float32)


def knocks(at=(0.5, 1.7, 3.0), struck="stone", s=5.0):
    x = 0.0008 * rng.normal(size=(int(s * R), 2))
    for k, t in enumerate(at):
        h = 0.6 * synth.impact(struck, k, 0.6); i = int(t * R); x[i:i + len(h)] += h[:, None]
    return x.astype(np.float32)


def test_classes():
    for text, want in (("timber and cast iron", "wood"), ("wrought iron", "metal"), ("zinc and slate on timber", "metal"), ("stone masonry", "stone"), ("steel hull with superstructure", "metal"),
                       ("green wood", "wood"), ("plant tissue", "plant"), ("painted image", "none"), ("", "none"), ("Dense subalpine wildflower meadow", "earth")):
        assert mat.acoustic_class(text) == want, (text, mat.acoustic_class(text))


def test_loop():
    z, info = cut.loop(hiss(10)); assert z is not None, info
    assert abs(info["file_rms_db"] + 23) < 0.6 and info["seam_db"] < 3, info
    t = np.arange(10 * R) / R                                       # a tune: refused; the same from something pitched: kept
    tune = sum(np.sin(2 * np.pi * f * t) for f in (440, 554, 659))[:, None] * 0.1 * np.ones((1, 2))
    assert cut.loop(tune)[0] is None and cut.loop(tune, pitched=True)[0] is not None
    assert cut.loop(np.zeros((10 * R, 2)))[0] is None
    swell = hiss(10) * (1.02 + np.sin(2 * np.pi * t / 5))[:, None] ** 2
    assert cut.loop(swell)[0] is None, cut.loop(swell)[1]
    assert cut.loop(swell, sparse=True)[0] is not None
    loud = np.clip(hiss(10) * 30, -1, 1); assert cut.loop(loud)[1]["why"] == "clipped"


def test_shots():
    spec = mat.impact("stone", "stone")
    xs, infos = cut.shots(knocks(), spec); good = [x for x in xs if x is not None]
    assert len(good) == 3, infos
    assert all(abs(np.abs(x).max() - cut.SHOT_PEAK) < 0.01 and abs(x[-1]) < 1e-3 for x in good)
    assert not [x for x in cut.shots(hiss(5), spec)[0] if x is not None]
    xs, infos = cut.shots(knocks(struck="earth"), spec)             # a thud is no clack
    assert not [x for x in xs if x is not None] and "centre" in infos[0]["why"], infos


def test_synth():
    for s in [mat.impact("stone", b) for b in mat._STRUCK] + mat.splashes() + mat.breaks("wood")[:1] + mat.breaks("stem"):
        x = synth.make(s, 1)
        assert np.isfinite(x).all() and abs(np.abs(x).max() - 1) < 1e-5, s["id"]
        lo, hi = s["centroid_hz"]; assert lo <= cut.centroid(x) <= hi, (s["id"], cut.centroid(x))
    assert synth.make(mat.breaks("wood")[1], 1) is None


def test_files():
    with tempfile.TemporaryDirectory() as d:
        x = hiss(1.0)
        for e in ("flac", "ogg"):
            y = read_audio(audio.write(Path(d) / f"a.{e}", x)); assert y.shape == x.shape, (e, y.shape)
            assert np.corrcoef(x[:, 0], y[:, 0])[0, 1] > (0.99 if e == "flac" else 0.6) and 0.8 < y.std() / x.std() < 1.2, e


INV = dict(place="x", place_kind="y", caption="", ground="paved quay", time_of_day=None, water=dict(kind="river", width_m=80, nearest_m=1), grass=False, boats_under_way=1, ground_class="stone", objects=[
    dict(id="bench", keys=["bench"], cls="bench", what="a bench", material="timber", kind="rigid", size_m=[2, 1, 1], instances=2, acoustic="wood"),
    dict(id="boat", keys=["boat"], cls="boat", what="a boat", material="steel hull", kind="floating", size_m=[5, 5, 20], instances=1, acoustic="metal"),
    dict(id="tree", keys=["tree", "tree_v1"], cls="tree", what="a tree", material="green wood", kind="skeleton", size_m=[5, 9, 5], instances=9, acoustic="wood")])


def test_plan():
    d = plan.resolve(INV); ids = {s["id"] for s in d["sounds"]}
    assert {"impact_stone_stone", "impact_stone_metal", "impact_wood_wood", "splash_large", "break_wood_snap"} <= ids and "break_stem_snap" not in ids, ids
    em = [s for s in d["sounds"] if s["role"] == "emitter"]
    assert {s.get("source") for s in em} == {"water", "shore", "trees", "boat"}, em
    assert {s["name"] for s in em if s["source"] == "boat"} == {"hull slap", "engine"}    # a boat is heard moored, and its engine under way
    ok = dict(name="birds", prompt="A bird on a branch. Audio: a bird now and then.", level_db=500, driven_by="constant", pitched=True, why="")
    d = plan.resolve(INV, dict(ambience=[dict(ok, evidence="inferred"), "junk"], emitters=[dict(ok, source="dragon", mode="loop", audible_m=5)], ground_class="lava", materials=[dict(id="boat", acoustic="wood")]))
    assert [s["level_db"] for s in d["sounds"] if s["role"] == "ambience"] == [65.0]
    # the agent's dragon is refused; what the rules require and it left out is added
    assert {s["source"] for s in d["sounds"] if s["role"] == "emitter"} == {"shore", "trees", "boat"}
    assert d["ground"] == "stone" and d["materials"]["boat"] == "wood" and len(d["notes"]) == 4 and any(n.startswith("added by the rules") for n in d["notes"]), d["notes"]
    sea = dict(INV, water=dict(kind="sea", width_m=None, nearest_m=20), boats_under_way=0)
    shore = [s for s in plan.resolve(sea)["sounds"] if s.get("source") == "shore"]
    assert {s["mode"] for s in shore} == {"loop", "occasional"} and all(s["driven_by"] == "water" for s in shore)
    mine = dict(source="shore", name="surf", mode="loop", prompt="Waves on the rocks. Audio: surf.", level_db=70, audible_m=200, driven_by="water", pitched=False, why="")
    d = plan.resolve(sea, dict(ambience=[], emitters=[mine], ground_class="stone"))
    assert [s["name"] for s in d["sounds"] if s.get("source") == "shore"] == ["surf"]             # the agent's own shore is kept, not doubled


class Fake(AudioGenerator):
    name = "fake"

    def take(self, prompt, seconds, seed):
        if "strikes" in prompt or "clack" in prompt:
            return knocks()
        return hiss(seconds) if seconds > 6 else None


def test_run_and_bundle():
    real = plan.plan
    plan.plan = lambda *a, **k: dict(plan.resolve(INV), agent=dict(usd=0.0))
    try:
        with tempfile.TemporaryDirectory() as d:
            d = Path(d); b = d / "bundle"; b.mkdir()
            doc = build.make_run(d, d / "out", d, Fake(d), log=lambda m: None)
            by = {s["id"]: s for s in doc["sounds"]}
            assert by["impact_stone_stone"]["files"][0]["source"] == "fake" and by["splash_small"]["files"][0]["source"] == "synthesis"
            assert by["break_wood_fall"]["missing"] and doc["summary"]["missing"] == ["break_wood_fall"], doc["summary"]
            I = np.eye(4); trees = []
            for k in range(200):
                M = I.copy(); M[:3, 3] = [k * 2.0, 0, 0]; trees.append(M.T.ravel().tolist())
            (b / "instances.json").write_text(json.dumps(dict(static={"tree": dict(matrices=trees)}, movers=[dict(key="boat", motion=dict(path=[[0, 0], [1, 1]])), dict(key="boat", motion={})])))
            (b / "manifest.json").write_text(json.dumps(dict(camera=dict(position=[0, 0, 0]), models={})))
            s = bundle.build(b, d / "out", log=lambda m: None); em = {e["id"]: e for e in s["sounds"] if e["role"] == "emitter"}
            assert "on_water_lapping" not in em                        # this bundle has no water to put it on
            leaves = em["on_trees_leaves"]; assert leaves["place"] == "nearest" and 10 < len(leaves["points"]) <= 48 and max(p[0] for p in leaves["points"]) < 180
            assert em["on_boat_engine"]["movers"] == [0], em["on_boat_engine"]
            assert all((b / f["file"]).is_file() for e in s["sounds"] for f in e["files"]) and json.loads((b / "manifest.json").read_text())["sounds"]["version"] == 1
            assert bundle.build(b, d / "nowhere") is None
    finally:
        plan.plan = real


def _water_glb(path: Path, shore_m):
    import trimesh
    xs = np.linspace(-100, 100, 41)
    X, Z = np.meshgrid(xs, xs)
    V = np.c_[X.ravel(), np.zeros(X.size), Z.ravel()]
    F = []
    for i in range(40):
        for j in range(40):
            a = i * 41 + j; F += [[a, a + 41, a + 1], [a + 1, a + 41, a + 42]]
    m = trimesh.Trimesh(V, np.array(F), process=False)
    m.vertex_attributes["_SHORE"] = shore_m(V).astype(np.float32)
    m.export(path)


def test_shore_points():
    with tempfile.TemporaryDirectory() as d:
        b = Path(d)
        _water_glb(b / "water.glb", lambda V: np.abs(V[:, 0] - 100))      # the shore is the line x = 100
        P = bundle._shore_points(b, dict(water="water.glb"), np.array([0.0, 0, 0]), 250.0)
        assert 3 <= len(P) <= bundle.MAX_SHORE and np.all(P[:, 0] > 98), P
        gaps = [np.linalg.norm(p - q) for i, p in enumerate(P) for q in P[i + 1:]]
        assert min(gaps) >= 250 / 12 - 1e-6
        assert len(bundle._shore_points(b, dict(water="water.glb"), np.array([0.0, 0, 0]), 50.0)) == 0      # out of reach


def test_mix():
    from pipeline.soundscape import mix
    with tempfile.TemporaryDirectory() as d:
        b = Path(d); (b / "sounds").mkdir()
        audio.write(b / "sounds" / "a_0.ogg", cut.mono(hiss(4)) if hasattr(cut, "mono") else hiss(4)[:, :1])
        audio.write(b / "sounds" / "bed_0.ogg", hiss(4) * 0.1)
        snd = dict(version=1, full_scale_db=80, sounds=[
            dict(id="left", role="emitter", level_db=70, driven_by="constant", mode="loop", audible_m=200, place="each", points=[[-10, 0, 0]], files=[dict(file="sounds/a_0.ogg")]),
            dict(id="boat", role="emitter", level_db=70, driven_by="speed", mode="loop", audible_m=200, movers=[0], files=[dict(file="sounds/a_0.ogg")]),
            dict(id="moored", role="emitter", level_db=70, driven_by="speed", mode="loop", audible_m=200, movers=[1], files=[dict(file="sounds/a_0.ogg")])])
        (b / "sounds.json").write_text(json.dumps(snd))
        # camera at the origin looking down -z (GL): right is +x. The boat crosses from right to left in front.
        man = dict(camera=dict(position=[0, 0, 0], forward=[0, 0, -1], up=[0, 1, 0]), sounds=dict(file="sounds.json"), instances="instances.json")
        (b / "manifest.json").write_text(json.dumps(man))
        movers = [dict(key="b", base=dict(position=[0, 0, -20]), motion=dict(type="floating_underway", speedMs=10, path=[[40, -20], [-40, -20]])),
                  dict(key="m", base=dict(position=[5, 0, -5]), motion=dict(type="floating_moored"))]
        (b / "instances.json").write_text(json.dumps(dict(static={}, movers=movers)))
        x = mix.mix(b, 8.0, log=lambda m: None)
        assert x.shape == (8 * R, 2) and np.isfinite(x).all() and np.abs(x).max() <= 0.91
        e = lambda a, b_: float(np.sqrt(np.mean(x[int(a * R):int(b_ * R)] ** 2, 0)).ravel()[0]) if False else np.sqrt(np.mean(x[int(a * R):int(b_ * R)] ** 2, 0))
        early, late = e(0.2, 1.5), e(6.5, 7.8)
        # early the boat is on the right; late it is on the left (and the 'left' point is always left)
        assert early[1] / early[0] > late[1] / late[0] * 1.5, (early, late)
        snd["sounds"] = snd["sounds"][1:2]; (b / "sounds.json").write_text(json.dumps(snd))
        x = mix.mix(b, 10.0, log=lambda m: None)
        assert np.sqrt(np.mean(x[int(9.2 * R):] ** 2)) < 0.02 * np.sqrt(np.mean(x[R:3 * R] ** 2))   # the course ends at 8 s: the engine stops


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
