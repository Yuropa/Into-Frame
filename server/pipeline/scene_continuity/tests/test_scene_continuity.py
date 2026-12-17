"""Scene Continuity without a run, a key or a renderer. Run: python server/pipeline/scene_continuity/tests/test_scene_continuity.py"""
import math
import sys
import tempfile
from logging import getLogger
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.scene_continuity import grade, layout as lay  # noqa: E402
from pipeline.scene_continuity.anchor import Rays, settle  # noqa: E402

RAYS, WATER, STREET = Rays(70.0, 50.0, 0.0, 0.0), -10.0, -2.0


def picture_line(points):
    """World points -> picture coordinates."""
    out = []
    for x, y, z in points:
        u, v = RAYS.picture(x, y, z)
        out.append([float(u), float(v)])
    return out


def banks():
    """A river 80 m wide straight ahead; the photograph has its banks from z = 80 to 200, streets 4 m over the quay."""
    got = []
    for side, x in (("left", -42.0), ("right", 42.0)):
        z = np.arange(-150.0, 200.0, 2.0)
        pts = np.stack([np.full(len(z), x), z], 1)
        deep = x + math.copysign(9.0, x)
        seen = np.arange(70.0, 200.0, 10.0)
        lines = {"side": side, "water_edge": picture_line([(x, WATER, q) for q in seen]), "upper_edge": picture_line([(deep, -4.0, q) for q in seen]),
                 "tree_tops": picture_line([(deep + math.copysign(4, x), 4.0, q) for q in seen])}
        got.append(lay.whole_bank(side, pts, np.full(len(z), -8.0), lines, RAYS, WATER, STREET, lay.Sizes()))
    return got


def test_rays():
    for p in ((20.0, -3.0, 90.0), (-31.0, 6.0, 120.0)):
        u, v = RAYS.picture(*p)
        line = [[float(u) - 0.1, float(v)], [float(u) + 0.1, float(v)]]
        assert abs(float(RAYS.height(line, p[0], p[2])) - p[1]) < 1e-6
    q = RAYS.on_level(RAYS.picture(10.0, WATER, 60.0), WATER)
    assert np.allclose(q, [10.0, 60.0], atol=1e-6)


def test_bank_runs_through_the_edge():
    for b in banks():
        assert b.s[-1] > 300 and b.photo.any() and not b.photo.all()
        x = np.abs(b.P[:, 0])
        assert abs(x - 42).max() < 1.0, x.min()                       # no step where the photograph begins
        assert np.abs(np.diff(b.up)).max() < 0.25 and np.abs(np.diff(b.width)).max() < 0.25
        assert abs(b.up[5] - STREET) < 0.05 and abs(np.median(b.up[-40:]) + 4.0) < 0.6    # as built behind, as photographed ahead
        assert (b.N[:, 0] * np.sign(b.P[:, 0]) > 0.9).all()           # inland


def test_modules_close_and_face_the_river():
    sz = lay.Sizes()
    for b in banks():
        d = lay.dress(b, sz, WATER, np.random.default_rng(1))
        for key, length, top in ((lay.QUAY, sz.quay_len, None), (lay.WALL, sz.wall_len, lay.wall_height(b, sz))):
            rows = [m for m in d.modules if m[0] == key]
            assert len(rows) > 50
            ends = []
            for _, x, y, z, h, roll, sc in rows:
                h, r = math.radians(h), math.radians(roll)
                assert math.sin(h) * np.sign(x) < -0.9                # +z looks at the water
                ax = np.array([math.cos(h) * math.cos(r), math.sin(r), -math.sin(h) * math.cos(r)]) * length / 2 * sc[0]
                up = (top or 1.0) * sc[1] * np.array([0.0, 1.0, 0.0]) if top else np.zeros(3)
                ends.append([np.array([x, y, z]) + up + k * ax for k in (-1, 1)])
            for a, c in zip(ends, ends[1:]):
                gap = min((np.linalg.norm(p - q) for p in a for q in c))
                assert gap < 0.2, (key, gap)
        assert d.trees and d.surfaces and any(m[0].startswith(lay.HOUSE) for m in d.modules)
        leafy = lay.dress(b, sz, WATER, np.random.default_rng(1), leafy=np.where(b.photo, 1.0, 0.0))
        assert len(leafy.trees) > len(d.trees)


def test_ground_and_water():
    left, right = banks()
    g = np.arange(-100.0, 100.0, 2.0)
    X, Z = np.meshgrid(g, g)
    V = np.stack([X.ravel(), np.full(X.size, -6.0), Z.ravel()], 1)
    T = lay.trim(V, left, right, lay.Sizes(), WATER)
    river = np.abs(V[:, 0]) < 40
    assert (T[river, 1] < WATER).all()
    edge = (np.abs(V[:, 0]) > 43) & (np.abs(V[:, 0]) < 45)
    assert (T[edge, 1] < WATER).all()                                # nothing leans through the quay wall
    assert (T[np.abs(V[:, 0]) > 98, 1] == -6.0).all()                # the country behind stays
    have = np.stack([X.ravel(), np.full(X.size, WATER), Z.ravel()], 1)[np.abs(X.ravel()) < 20]
    W, F = lay.add_water(have, left, right, WATER)
    c = W[F].mean(axis=1)
    c = c[np.abs(c[:, 2]) < 90]
    assert len(c) and (np.abs(c[:, 0]) > 14).all() and (np.abs(c[:, 0]) < 48).all()


def test_shell():
    a = np.radians(np.linspace(-60, 60, 121))
    V = np.concatenate([np.stack([300 * np.sin(a), np.full(len(a), y), 300 * np.cos(a)], 1) for y in (-20.0, 30.0)])
    W = lay.sink(V, 35.0, -2.0)
    top = W[121:, 1]
    assert top[60] == 30.0 and abs(top[0] + 2.0) < 1e-9 and np.abs(np.diff(top)).max() < 8.0
    assert (W[:121] == V[:121]).all()


def test_boats():
    assert settle({0: "new_0", 1: "a", 2: "new_0", 3: "new_3"}, 5, 1, "a") == ["new_0", "a", "new_0", "a", "a"]
    b = {"what": "a barge", "box": [0.3, 0.55, 0.45, 0.65], "near_waterline": list(map(float, RAYS.picture(-30, WATER, 90))), "far_waterline": list(map(float, RAYS.picture(-30, WATER, 110)))}
    m = lay.moored(b, RAYS, WATER, 250.0)
    assert abs(m["length"] - 20) < 0.01 and abs(m["x"] + 30) < 0.01 and abs(m["z"] - 100) < 0.01
    assert lay.moored(b, RAYS, WATER, 60.0) is None                  # out of reach


def test_grade():
    h, w = 60, 80
    ids = np.zeros((h, w), int); ids[:, :40] = 1
    photo, built = np.zeros((h, w, 3)), np.zeros((h, w, 3))
    photo[:], built[:] = np.array([0.2, 0.3, 0.06]) ** (1 / 2.2), np.array([0.1, 0.2, 0.1]) ** (1 / 2.2)
    p = dict(built=built, ids=ids, keys=[["mesh", "tree"]])
    got = grade.gains(photo, p, {"trees": (["tree", "unseen"], True, (0.4, 4.0)), "stone": (["tree"], False, (0.4, 4.0))}, {"tree": [1.0, 2.0, 1.0]})
    assert np.allclose(got["trees"]["gain"], [2.0, 3.0, 0.6], atol=0.01) and "stone" not in got


def test_bend():
    """Behind the viewer both banks go round one bend side by side: the river keeps its width and leaves the axis."""
    z = np.arange(-190.0, 60.0, 2.0)
    L, R = ((np.stack([np.full(len(z), x), z], 1), np.full(len(z), -8.0)) for x in (-40.0, 40.0))
    (P, yp), (Q, yq) = lay.bend_behind(L, R)
    assert len(P) == len(yp) and len(Q) == len(yq)
    for A in (P, Q):
        assert np.linalg.norm(np.diff(A, axis=0), axis=1).max() < 3.0 and abs(A[0, 0]) > 100
        assert np.allclose(A[-1], [A[-1, 0], z[-1]], atol=2.0) and abs(abs(A[-1, 0]) - 40) < 1e-6
    far = Q[: len(Q) // 4]
    width = np.array([np.linalg.norm(P - q, axis=1).min() for q in far])
    assert np.abs(width - 80).max() < 3.0, (width.min(), width.max())


def test_finished_parts_are_kept():
    """A part of fixed size answers to its words and the style, not to how many copies stand; leaves alone take a leaf's gain."""
    import json
    import struct
    from pipeline.object_modelling import build, glb
    hint = {"fixed_size": True, "text": "a wall"}
    one, two = {"facts": "stands 10 times"}, {"facts": "stands 12 times"}
    assert build.stamp_of(hint, "s", one, "m", 5, "high") == build.stamp_of(hint, "s", two, "m", 5, "high") != build.stamp_of(dict(hint, text="a low wall"), "s", one, "m", 5, "high")
    assert build.stamp_of(None, "s", one, "m", 5, "high") != build.stamp_of(None, "s", two, "m", 5, "high")
    js = json.dumps({"materials": [{"name": "bark"}, {"name": "leaf", "alphaMode": "MASK", "extras": {"foliage": True}}]}).encode()
    js += b" " * (-len(js) % 4)
    with tempfile.TemporaryDirectory() as d:
        a, b = Path(d) / "a.glb", Path(d) / "b.glb"
        a.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(js)) + struct.pack("<I4s", len(js), b"JSON") + js)
        glb.bundled(a, b, [2.0, 2.0, 0.5], 1.1)
        raw = b.read_bytes()
        got = [m["pbrMetallicRoughness"]["baseColorFactor"][:3] for m in json.loads(raw[20:20 + struct.unpack("<I", raw[12:16])[0]])["materials"]]
    assert got == [[1.1] * 3, [2.0, 2.0, 0.5]]


def test_ripple_has_no_edge():
    import importlib.util
    spec = importlib.util.spec_from_file_location("render_scene", Path(__file__).resolve().parents[4] / "scripts" / "render-scene.py")
    rs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rs)
    rng = np.random.default_rng(0)
    high = rng.normal(0, 1, (400, 720, 3)).astype(np.float32)
    high[:, 480:] *= 0.2                                              # past the photograph's edge the ripple is faint
    out, n = rs.carry_ripple(np.zeros_like(high), high, np.ones((400, 720), bool), 240, 480, 390, 4.0)
    s = out[:300].std(axis=(0, 2))
    assert n and np.abs(s[430:480].mean() - 1) < 0.1 and np.abs(np.diff(np.convolve(s, np.ones(9) / 9, "valid"))[400:600]).max() < 0.06
    assert np.allclose(out[:300, 560:], high[:300, 560:])


def test_other_scenes_stay():
    """A scene without a river between two built banks (a cove, a meadow) leaves the stage as it came."""
    from pipeline.scene_continuity.scene_continuity import RECORD, SceneContinuityStage
    for dressed in (None, {}, {"dressed": False, "bank_lines": []}, {"dressed": True, "bank_lines": [{"side": "left"}]}):
        wrote = {}
        scene = SimpleNamespace(objects=["a", "b"])
        ctx = SimpleNamespace(input_scene=lambda k: scene, input_image=lambda k: SimpleNamespace(image=None), input_object=lambda k: dressed,
                              mesh=lambda k: None, add_object=lambda k, v: wrote.__setitem__(k, v))
        with tempfile.TemporaryDirectory() as d:
            st = SceneContinuityStage.__new__(SceneContinuityStage)
            st.config = SceneContinuityStage.config_class()("Scene Continuity", None, None, getLogger("test"))
            st.output = Path(d)
            st.create_progress = lambda n: 0
            st.update_progress = lambda *a: None
            st.finish_progress = lambda *a: None
            st.log_info = lambda *a: None
            st.log_warning = lambda m, *a: (_ for _ in ()).throw(AssertionError(m))
            st.run(ctx)
            assert not (Path(d) / "spend.jsonl").exists()
        assert list(wrote) == [RECORD] and not wrote[RECORD]["built"] and "river" in wrote[RECORD]["why"] and scene.objects == ["a", "b"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
