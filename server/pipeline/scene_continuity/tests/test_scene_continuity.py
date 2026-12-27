"""Scene Continuity without a run, a key or a renderer. Run: python server/pipeline/scene_continuity/tests/test_scene_continuity.py"""
import math
import sys
import tempfile
from logging import getLogger
from pathlib import Path
from types import SimpleNamespace
from types import SimpleNamespace as NS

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
    photo[:, :25] = 0.5                                                  # most of what is under the trees is grey, not leaves
    assert "trees" not in grade.gains(photo, p, {"trees": (["tree"], True, (0.4, 4.0))}, {})
    # A slab standing where the photograph has sky: red far down, blue far up -- another thing's colour, left alone.
    photo[:], built[:] = np.array([0.2, 0.45, 0.8]) ** (1 / 2.2), np.array([0.6, 0.5, 0.25]) ** (1 / 2.2)
    skipped = {}
    assert "stone" not in grade.gains(photo, p, {"stone": (["tree"], False, (0.4, 2.0))}, {}, skipped=skipped) and "stone" in skipped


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


def test_earlier_parts_and_models():
    """An earlier run's kept part is taken as it is; a remake that loses gives the earlier model back; neighbours vary."""
    import json
    from pipeline.object_modelling import build
    from pipeline.scene_continuity.scene_continuity import SceneContinuityStage, boat_key
    with tempfile.TemporaryDirectory() as d:
        prior, mine = Path(d) / "prior", Path(d) / "mine"
        w = prior / "work" / "module_wall"
        w.mkdir(parents=True)
        for f in ("model.glb", "object.json", "model.py", "verdict.json"):
            (w / f).write_text("{}")
        (prior / "record.json").write_text(json.dumps({"objects": [{"id": "module_wall", "kept": True}, {"id": "module_lost", "kept": False}]}))
        assert build.kept_ids(prior) == {"module_wall"}
        build.adopt(w, mine / "work" / "module_wall", "stamp1")
        assert (mine / "work" / "module_wall" / "spec.sha1").read_text() == "stamp1"
        assert json.loads((mine / "work" / "module_wall" / "verdict.json").read_text())["spec"] == "stamp1"
        k = mine / "work" / "module_wall"
        (k / "model.glb").write_text("kept")
        (k / "verdict.json").write_text(json.dumps({"realism": {"new": 6.0, "old": 3.0}, "likeness": None}))
        build.keep_earlier(k)
        (k / "model.glb").write_text("remake")
        row = {"why": "realism 3 against 3"}
        assert build.restore_earlier(k, row, "stamp2") and (k / "model.glb").read_text() == "kept" and row["kept"] and not (k / "earlier").exists()
    assert boat_key("A  Red barge") == boat_key("a red barge") != boat_key("a blue barge")
    ctx = NS(mesh=lambda k: object() if k in ("boat_a_hue0", "boat_a_hue1") else None)
    assert SceneContinuityStage._neighbours(ctx, ["boat_a", "boat_a", "boat_a", "new_2", "new_2", "boat_b", "boat_b"]) == \
        ["boat_a", "boat_a_hue0", "boat_a_hue1", "new_2", "new_2_v1", "boat_b", "boat_b"]


def test_house_fronts_vary():
    """No two neighbouring buildings are the same house front, and their roof lines step."""
    left, _ = banks()
    d = lay.dress(left, lay.Sizes(house_variants=6), WATER, np.random.default_rng(3))
    houses = [m for m in d.modules if m[0].startswith(lay.HOUSE)]
    keys = {m[0] for m in houses}
    assert len(keys) >= 4
    runs = []
    for m in houses:
        if not runs or runs[-1][0] != m[0]:
            runs.append([m[0], m[6][1]])
    assert len(runs) > 3
    assert d.shrubs and d.moorings                                    # shrubs over the parapet, places to moor along the built bank
    bare = lay.dress(left, lay.Sizes(house_variants=6), WATER, np.random.default_rng(3), clear=lambda x, z, r: True)
    assert len(d.surfaces["flagstones"].f) > len(bare.surfaces["flagstones"].f)          # a flight of stairs down to the low quay




def test_model_groups():
    """With no banks to build, every built model is graded by its base key; shells, cards, terrain and flowers are not."""
    from pipeline.scene_continuity.scene_continuity import SceneContinuityStage
    O = lambda name, mesh, unlit=False: NS(name=name, mesh=mesh, unlit=unlit)  # noqa: E731
    scene = NS(objects=[O("flower", "category_mesh_flower_0"), O("flower", "category_mesh_flower_0_v1"), O("tree", "category_mesh_tree_0"), O("tree", "category_mesh_tree_0_v2"),
                        O("rock", "category_mesh_rock_1"), O("terrain", "terrain"), O("backdrop", "backdrop"), O("flower", "category_mesh_flower_0_card"),
                        O("rock", "structure_rock_2"), O("sign", "category_mesh_sign_0", unlit=True)])
    g = SceneContinuityStage.model_groups(scene)
    assert set(g) == {"category_mesh_tree_0", "category_mesh_rock_1"}, g      # flowers keep their species' colours
    assert g["category_mesh_tree_0"][1] is True and g["category_mesh_rock_1"][1] is False



def test_grade_keeps_hue():
    from pipeline.scene_continuity.grade import keep_hue
    g = keep_hue(np.array([0.64, 0.49, 0.56]), 0.6, 1.6)
    assert abs(g.min() - 0.6) < 1e-9 and g[0] > g[2] > g[1], g         # darker, still red
    assert np.allclose(keep_hue(np.array([0.9, 1.0, 1.1]), 0.6, 1.6), [0.9, 1.0, 1.1])
    assert np.allclose(keep_hue(np.array([3.0, 3.0, 0.1]), 0.35, 2.5), [2.5, 2.5, 0.35])   # both sides: a channel each


def _scene_pair(M, seed=0, n=96):
    """A built view and the photograph it should be: patches of ground, leaves and stone, the photograph's colours
    the built ones through the matrix M (linear RGB); ids: the right half is a placed model."""
    rng = np.random.default_rng(seed)
    cols = rng.uniform(0.08, 0.7, (12, 12, 3))
    cols[:6, :, 1] += 0.15                                    # some greener patches
    built = np.kron(np.clip(cols, 0.02, 0.95), np.ones((8, 8, 1)))[:n, :n]
    lin = built ** 2.2 @ np.asarray(M).T
    photo = np.clip(lin, 0, 1) ** (1 / 2.2)
    ids = np.zeros(built.shape[:2], int)
    ids[:, n // 2:] = 3
    return photo, built, ids


def test_fit_grade_recovers_a_colour_cast():
    """A built view greyer and cooler than the photograph is brought to it: the two colour distributions close up."""
    M = np.array([[1.15, 0.05, -0.05], [0.02, 1.05, -0.02], [-0.05, -0.05, 0.85]])
    photo, built, ids = _scene_pair(M)
    g = grade.fit_grade(photo, built, np.ones(built.shape[:2], bool), ids, min_px=500)
    assert g["used"], g
    assert g["dist_after"] < 0.35 * g["dist_before"], g
    assert {"matrix", "dist_before", "dist_after", "n_px", "model_share", "lum", "chroma"} <= set(g)    # what the stage records


def test_fit_grade_holds_back_and_refuses():
    """A grade that would saturate wildly is held back towards a plain gain; with nothing to gain it is not used;
    unlit pixels (the photograph's own layers) are not fitted on."""
    wild = np.array([[2.4, -0.8, -0.6], [-0.7, 2.3, -0.6], [-0.6, -0.8, 2.4]])
    photo, built, ids = _scene_pair(wild, seed=1)
    g = grade.fit_grade(photo, built, np.ones(built.shape[:2], bool), ids, min_px=500)
    lum, hi, lo = grade._chroma_spread(np.asarray(g["matrix"]))
    assert hi <= 1.7 + 1e-6 and g.get("held_back", 0) > 0, g
    photo, built, ids = _scene_pair(np.eye(3), seed=2)
    g = grade.fit_grade(photo, built, np.ones(built.shape[:2], bool), ids, min_px=500)
    assert not g["used"] and np.allclose(g["matrix"], np.eye(3)), g
    g = grade.fit_grade(photo, built, np.zeros(built.shape[:2], bool), ids, min_px=500)
    assert not g["used"] and g["n_px"] == 0, g



def test_panorama_edge_colour():
    """The outpainting next to the photographed cone takes the photograph's colour there and is left as generated
    far away; the photograph itself does not change; sky and ground are carried apart."""
    from PIL import Image
    from util.captured_cone import CapturedCone, harmonise_to_photo
    W, H = 720, 360
    cone = CapturedCone.from_fov(60.0, W, H, 600, 400)
    (u0, u1), (v0, v1) = cone.u_range, cone.v_range
    a = np.zeros((H, W, 3), np.float32)
    a[: H // 2] = (0.55, 0.65, 0.8)                         # outpainted sky
    a[H // 2:] = (0.3, 0.45, 0.35)                          # outpainted ground
    lin = a ** 2.2
    inside = np.zeros((H, W), bool)
    inside[int(np.ceil(v0)):int(v1), int(np.ceil(u0)):int(u1)] = True
    lin[inside & (np.arange(H)[:, None] < H // 2)] *= np.array([0.8, 0.9, 1.25])     # the photograph's deeper sky
    lin[inside & (np.arange(H)[:, None] >= H // 2)] *= np.array([1.0, 1.3, 1.2])    # and greener water
    img = Image.fromarray((np.clip(lin, 0, 1) ** (1 / 2.2) * 255 + 0.5).astype(np.uint8))
    sky = np.zeros((H, W), bool); sky[: H // 2] = True
    out, info = harmonise_to_photo(img, cone, layer=sky)
    o, i = np.asarray(out, np.float32), np.asarray(img, np.float32)
    assert np.abs(o[inside] - i[inside]).max() <= 1.0                                   # the photograph stays
    c = int(u0) - 4                                                                    # just left of the cone
    rs, rg = int(v0) + 10, int(v1) - 10                                               # a sky row and a ground row in the cone
    near_sky, near_ground, in_sky, in_ground = o[rs, c], o[rg, c], i[rs, int(u0) + 4], i[rg, int(u0) + 4]
    assert np.abs(near_sky - in_sky).max() < 8 and np.abs(near_ground - in_ground).max() < 8, (near_sky, in_sky, near_ground, in_ground)
    assert np.abs(i[rg, c] - in_ground).max() > 2 * np.abs(near_ground - in_ground).max()     # closer than it was
    # A smooth gradient across the edge with no step in it is left alone.
    ramp = np.clip(60 + 120 * (np.arange(W) / W)[None, :, None] + np.zeros((H, 1, 3)), 0, 255).astype(np.uint8)
    o2, info2 = harmonise_to_photo(Image.fromarray(ramp), cone)
    assert np.abs(np.asarray(o2, np.float32) - ramp).max() <= 2.0, (np.abs(np.asarray(o2, np.float32) - ramp).max(), info2)
    far = int(u0) - int(60 * W / 360)
    assert np.abs(o[rs, far] - i[rs, far]).max() <= 1.0                                 # 60 degrees out: as generated
    assert len([l for l in info["layers"] if l]) == 2


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
