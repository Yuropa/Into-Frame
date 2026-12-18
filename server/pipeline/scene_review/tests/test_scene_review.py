"""Scene Review without a renderer or a key. Run: python server/pipeline/scene_review/tests/test_scene_review.py"""
import sys
import tempfile
from logging import getLogger
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.scene_review import review as rv  # noqa: E402

CAM = {"rotation": np.eye(3).tolist(), "position": [0.0, 1.6, 0.0], "fx": 500.0, "fy": 500.0, "cx": 400.0, "cy": 300.0, "width": 800, "height": 600}
BOX = (np.array([-1.0, 0.0, -1.0]), np.array([1.0, 2.0, 1.0]))


def thing(x, y, z, key="boat", yaw=0.0, s=1.0, motion=None):
    return NS(mesh=key, position={"x": x, "y": y, "z": z}, rotation={"x": 0.0, "y": yaw, "z": 0.0}, scale={"x": s, "y": s, "z": s}, motion=motion)


def test_project_and_labels():
    p, z = rv.project(CAM, np.array([[0.0, 1.6, 10.0], [1.0, 2.6, 10.0]]))
    assert np.allclose(p[0], [400, 300]) and np.allclose(p[1], [450, 250]) and np.allclose(z, 10)
    objs = [thing(0, 0, 10), thing(3, 0, 40), thing(0, 0, -5), thing(-2, 0, 12, key="hidden")]
    ids = np.zeros((600, 800), np.uint16)
    for o in objs[:2]:
        (x, y), = rv.project(CAM, np.array([[o.position["x"], 1.0, o.position["z"]]]))[0]
        ids[max(int(y) - 30, 0):int(y) + 30, max(int(x) - 30, 0):int(x) + 30] = 1
    got = rv.labels(objs, lambda k: BOX, CAM, ids, [["mesh", "boat"], ["mesh", "hidden"]])
    assert [g[1] for g in got] == [0, 1] and got[0][0] == 1 and got[0][3] > got[1][3]       # behind the viewer and hidden ones have none


def test_fixes():
    ground = rv.surface(np.array([[-50, 2.0, -50], [50, 2.0, -50], [50, 2.0, 50], [-50, 2.0, 50]], float), np.array([[0, 1, 2], [0, 2, 3]]))
    o = thing(0, 7.0, 10)
    assert rv.fix(o, "set_down", lambda k: BOX, ground, 0.0) and abs(o.position["y"] - 2.0) < 1e-6
    b = thing(0, 3.0, 10, motion={"type": "floating_moored"})
    rv.fix(b, "set_down", lambda k: BOX, ground, 0.0)
    assert abs(b.position["y"] - (0.0 - 0.12 * 2.0)) < 1e-6                       # a hull on the water, a little in it
    s = rv.snapshot(o)
    rv.fix(o, "turn_round", lambda k: BOX, ground, 0.0)
    rv.fix(o, "smaller", lambda k: BOX, ground, 0.0)
    assert o.rotation["y"] == 180.0 and abs(o.scale["x"] - 0.75) < 1e-9 and abs(o.position["y"] - 2.0) < 1e-6       # its foot stays
    rv.restore(o, s)
    assert o.rotation["y"] == 0.0 and o.scale["x"] == 1.0
    assert rv.fix(o, "none", lambda k: BOX, ground, 0.0) is None


def test_no_scene_no_spend():
    from pipeline.scene_review.scene_review import RECORD, SceneReviewStage
    wrote = {}
    ctx = NS(input_scene=lambda k: None, input_image=lambda k: None, add_object=lambda k, v: wrote.__setitem__(k, v))
    with tempfile.TemporaryDirectory() as d:
        st = SceneReviewStage.__new__(SceneReviewStage)
        st.config = SceneReviewStage.config_class()("Scene Review", None, None, getLogger("test"))
        st.output = Path(d)
        st.create_progress = lambda n: 0
        st.finish_progress = lambda *a: None
        st.log_info = lambda *a: None
        st.log_warning = lambda m, *a: (_ for _ in ()).throw(AssertionError(m))
        st.run(ctx)
        assert not (Path(d) / "spend.jsonl").exists() and (Path(d) / "review.json").is_file()
    assert wrote[RECORD]["rounds"] == [] and "no scene" in wrote[RECORD]["why"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
