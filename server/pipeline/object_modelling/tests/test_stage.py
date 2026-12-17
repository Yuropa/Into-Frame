"""Object Modelling on a small made-up scene, the agents faked:
python server/pipeline/object_modelling/tests/test_stage.py"""
import json
import logging
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.object_modelling import build, gate, glb, selection  # noqa: E402
from pipeline.object_modelling.object_modelling import ObjectModellingConfiguration, ObjectModellingStage  # noqa: E402
from scene.mesh import Mesh  # noqa: E402


def box(x, y, z, base=0.0, at=(0, 0)):
    b = trimesh.creation.box((x, y, z))
    b.apply_translation((at[0], base + y / 2, at[1]))
    im = Image.new("RGB", (8, 8), (120, 90, 60))
    b.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(b.vertices), 2)), material=trimesh.visual.material.PBRMaterial(baseColorTexture=im))
    return Mesh(b)


def sheet(L=40.0, h=0.8):
    """A railing as the pipeline draws it: one see-through sheet, double, its picture repeated."""
    a = np.zeros((16, 16, 4), np.uint8); a[:, ::4] = 255
    V = [[-L / 2, 0, 3], [L / 2, 0, 3], [L / 2, h, 3], [-L / 2, h, 3]] * 2
    F = [[0, 1, 2], [0, 2, 3], [6, 5, 4], [7, 6, 4]]
    U = [[0, 0], [L, 0], [L, 1], [0, 1]] * 2
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(a), alphaMode="MASK")
    return Mesh(trimesh.Trimesh(V, F, process=False, visual=trimesh.visual.TextureVisuals(uv=U, material=mat)))


def obj(mesh, pos=(0, 0, 0), yaw=0.0, scale=1.0, **k):
    return dict(mesh=mesh, name=k.pop("name", mesh), position=dict(zip("xyz", pos)), rotation=dict(x=0, y=yaw, z=0), scale=dict(x=scale, y=scale, z=scale), **k)


MESHES = {"category_mesh_boat_0": box(0.2, 0.25, 1.0, -0.05), "category_mesh_tree_0": box(6, 9, 6), "category_mesh_tree_1_v2": box(7, 10, 7), "urban_lamp": box(0.4, 4, 0.4),
          "urban_fence": sheet(), "urban_road": box(200, 0.1, 200), "category_mesh_person_0": box(0.5, 1.7, 0.5), "graph_card_x": box(5, 5, 0.01), "structure_x": box(20, 20, 20),
          "w": box(300, 0.0, 300, -1.0)}
HEAD = 30.0                                  # the boat's course, degrees from +z
OFF = 180.0                                  # its mesh's bow points to local -z


def scene():
    h = math.radians(HEAD)
    return {"objects": [obj("w", name="water"), obj("urban_road", (0, -1, 0)), obj("urban_fence"), obj("urban_lamp", (6, 0, 8)), obj("urban_lamp", (-6, 0, 8)),
                        obj("category_mesh_tree_0", (20, 0, 30)), obj("category_mesh_tree_1_v2", (-20, 0, 30)), obj("category_mesh_person_0", (1, 0, 5)),
                        obj("graph_card_x", (0, 0, 50), unlit=True), obj("structure_x", (0, 0, 80)),
                        obj("category_mesh_boat_0", (0, -1, 40), HEAD + OFF, 20.0, motion=dict(type="floating_underway", yawOffsetDeg=OFF, path=[[0, 40], [10 * math.sin(h), 40 + 10 * math.cos(h)]]))]}


def test_selection():
    c, left = selection.find(scene(), MESHES.get, [0, 1.6, 0], None)
    by, why = {x.id: x for x in c}, {x["key"]: x["why"] for x in left}
    assert set(by) == {"category_mesh_boat_0", "category_mesh_tree_0", "urban_lamp", "urban_fence"} or "category_mesh_tree_1" in by, by.keys()
    assert {"urban_road", "category_mesh_person_0", "graph_card_x", "structure_x"} <= set(why), why
    trees = next(x for x in c if x.plant)
    assert len(trees.keys) == 2 and trees.copies == 2                      # one program for a kind
    f = by["urban_fence"]
    assert f.kind == "run" and len(f.runs) == 17 and abs(sum(r["length"] for r in f.runs) - 40) < 1e-6     # double faces once
    for r in f.runs:                                                       # the agent's -y side (gl +z of a panel) looks at the viewer
        assert (r["pose"][:3, :3] @ [0, 0, 1]) @ (np.array([0, 1.6, 0]) - r["pose"][:3, 3]) > 0
    b = by["category_mesh_boat_0"]
    assert np.allclose(b.size_m, [20, 4, 5], atol=0.01), b.size_m          # length along the course, whatever the mesh's axis
    k = b.keys[0]
    bow = (k.poses[0] @ k.frame)[:3, :3] @ [1, 0, 0]                       # gl world
    h = math.radians(HEAD)
    assert np.allclose(bow, [-math.sin(h), 0, math.cos(h)], atol=1e-6), bow
    assert abs((k.poses[0] @ k.frame)[1, 3] - -1.0) < 0.01                 # its origin at the water


def test_choice():
    c, _ = selection.find(scene(), MESHES.get, [0, 1.6, 0], None)
    take, rest = selection.choose(c, 100)
    assert len(take) == len(c) and all(t.triangles * t.copies <= 420000 for t in take)
    assert next(t for t in take if t.kind == "run").model == selection.OPUS
    take, rest = selection.choose(c, 2.0)
    assert sum(selection.COST[t.model] for t in take) <= 2.0 and len(take) + len(rest) == len(c) and rest
    assert not selection.choose(c, 0.0)[0]


def agent_glb(path, size, tris=None):
    """What the modeller would return: a box in its own axes, two materials, one cut out, a moved node."""
    x, y, z = size[0], size[1] or 0.1, size[2]
    a = np.full((32, 32, 4), 255, np.uint8); a[:16, :, 3] = 0; a[..., :3] = (40, 160, 40)
    s = trimesh.Scene()
    for name, hh, base, mat in (("post", z / 2, 0, trimesh.visual.material.PBRMaterial(baseColorFactor=[200, 0, 0, 255])),
                                ("leaf", z / 2, z / 2, trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(a), alphaMode="MASK", alphaCutoff=0.5))):
        b = trimesh.creation.box((x, hh, y))
        b.visual = trimesh.visual.TextureVisuals(uv=np.random.RandomState(0).rand(len(b.vertices), 2) * 3, material=mat)
        s.add_geometry(b, geom_name=name, transform=trimesh.transformations.translation_matrix([0, base + hh / 2, 0]))
    s.export(str(path))


def test_glb():
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        agent_glb(t / "a.glb", (2, 1, 3))
        assert gate.check(t / "a.glb", [2, 1, 3], 24) == []
        assert len(gate.check(t / "a.glb", [2, 2, 3], 20)) == 2
        (t / "no.glb").write_bytes(b"not a model")
        assert "does not open" in gate.check(t / "no.glb", [1, 1, 1], 9)[0]
        M = selection.roty(math.pi / 2)
        M[:3, 3] = [5, 0, 0]
        facts = glb.place(t / "a.glb", M, t / "b.glb")
        assert np.allclose(facts["min"], [4.5, 0, -1]) and np.allclose(facts["max"], [5.5, 3, 1]), facts
        r = glb.Reader(t / "b.glb")
        assert all(not {"matrix", "translation", "rotation", "scale"} & set(n) for n in r.g["nodes"]) and len(r.g["materials"]) == 2
        for p in r.parts:                                                  # normals still point out
            c = p.P[p.F].mean(1) - (p.P.min(0) + p.P.max(0)) / 2
            tri = p.P[p.F]
            assert (np.einsum("ij,ij->i", np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), c) > 0).all()
            assert (np.einsum("ij,ij->i", p.N[p.F[:, 0]], c) > 0).all()
            assert "COLOR_0" in r.g["meshes"][0]["primitives"][0]["attributes"]
        for name, z in (("in.glb", 0.5), ("out.glb", 3.0)):                # a slab over a cube shades it only when it is near
            q = trimesh.Scene([trimesh.creation.box((1, 1, 1)), trimesh.creation.box((6, 0.1, 6), trimesh.transformations.translation_matrix([0, 0.2 + z, 0]))])
            q.export(str(t / name))
        near, far = (glb.open_sky(glb.Reader(t / f))[0].mean() for f in ("in.glb", "out.glb"))
        assert 0.3 <= near < far - 0.05 and far <= 1, (near, far)
        m = glb.single(t / "b.glb", 256)                                   # server frame: x negated, still outward
        assert np.allclose(m.mesh.bounds, [[-5.5, 0, -1], [-4.5, 3, 1]], atol=1e-5) and m.mesh.volume > 0, (m.mesh.bounds, m.mesh.volume)
        assert "A" in m.mesh.visual.material.baseColorTexture.getbands()
        glb.bundled(t / "b.glb", t / "c.glb", [0.5, 0.5, 0.5])
        a, b = (glb.Reader(t / f).g["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"] for f in ("b.glb", "c.glb"))
        assert np.allclose(np.array(a[:3]) * 0.5, b[:3], atol=1e-4)


def test_near_end():
    c = next(x for x in selection.find(scene(), MESHES.get, [0, 1.6, 0], None)[0] if x.floats)
    k = c.keys[0]
    far = build.near_end(c, k, dict(size_m=[30, 4, 5]), np.array([0, 1.6, 0]))         # 20 m to 30: 5 m on, away from the viewer
    h = math.radians(HEAD)
    assert np.allclose(far, [-5 * math.sin(h), 0, 5 * math.cos(h)], atol=1e-6), far
    assert build.near_end(c, k, dict(size_m=c.size_m), np.array([0, 1.6, 0])) is None


def test_corrected_size():
    c = next(x for x in selection.find(scene(), MESHES.get, [0, 1.6, 0], None)[0] if x.floats)
    k = c.keys[0]
    big = selection.Key("big", k.frame, [32.0, 8.0, 6.0], k.poses, 0.0)
    spec = dict(size_m=[34.0, 4.0, c.size_m[2]])                           # length corrected, the rest as placed
    assert build.wanted(c, k, spec)[0] == 34 and build.wanted(c, big, spec) == [34.0, 8.0, 6.0], build.wanted(c, big, spec)


def test_colours():
    for kind, c in (("leaf", [0.048, 0.134, 0.004]), ("any", [0.005, 0.01, 0.006]), ("any", [0.85, 0.15, 0.006]), ("bark", [0.3, 0.28, 0.17]), ("any", [0.3, 0.3, 0.3])):
        t, f = glb.real_colour(c, kind)
        c = np.array(c)
        out = (c + t * (c @ glb.LUMA - c)) * f
        lo, hi, least = glb.REAL[kind]
        assert lo - 1e-3 <= out @ glb.LUMA <= hi + 1e-3 and out.min() >= least * out.max() - 1e-6 and out.max() < 0.71, (kind, out)
    assert np.allclose(out, 0.3)                                           # a real one is left as it is


def test_better():
    v = lambda n, o, ln=0, lo=0: dict(realism=dict(new=n, old=o), likeness=dict(new=ln, old=lo))  # noqa: E731
    assert gate.better(v(6, 4))[0] and not gate.better(v(4.3, 4))[0] and not gate.better(v(6, 4, 2, 5))[0]


def test_stage():
    """From a scene to a scene: the fakes return boxes of the asked size; the lamp loses its comparison."""
    from pipeline.pipeline_context import ContextKey, PipelineContext
    from rich.progress import Progress
    from scene.object import Object3D
    from scene.scene import Scene
    from util.image_utils import Image as Photo
    calls, warned = [], []

    class FakeModeller:
        def __init__(self, model, budget, *a, **k): self.model = model

        def run(self, spec, out):
            calls.append(spec)
            agent_glb(Path(out) / "model.glb", spec["size_m"])
            rec = dict(best_build=1, builds=1, stopped="done", triangles=24, size_m=spec["size_m"])
            (Path(out) / "object.json").write_text(json.dumps(rec))
            return rec
    import pipeline.object_modelling.describe as describe
    keep = build.Modeller, build.variants, gate.render, gate.compare, describe.describe
    build.Modeller, build.variants = FakeModeller, lambda out, n: None
    gate.render = lambda *a, **k: [Image.new("RGB", (64, 48))] * 3
    gate.compare = lambda spec, strips, budget, **k: dict(realism=dict(new=2 if "lamp" in spec["id"] else 7, old=4), likeness=None, runs=[])
    describe.describe = lambda cands, *a, **k: {c.id: dict(what=c.cls, facts="", photo_box=None, parts=[]) for c in cands}
    try:
        with tempfile.TemporaryDirectory() as t:
            names = ["Generate", "Object Modelling"]
            ctx = PipelineContext()
            ctx.push_stage("Generate")
            for k, m in MESHES.items():
                ctx.add_mesh(k, Mesh(m.mesh.copy()))
            ctx.input_mesh("category_mesh_tree_0").skin_bone_heights = [0.0, 3.0, 6.0]
            ctx.input_mesh("category_mesh_tree_0").skin_bone_names = ["SwayBone_0", "SwayBone_1", "SwayBone_2"]
            s = Scene()
            s.objects = [Object3D.decode(dict(Object3D().encode(), **o)) for o in scene()["objects"]]
            s.extrinsics.translation = np.array([0, 1.6, 0.0])
            ctx.add_scene(ContextKey.SCENE, s)
            ctx.add_image(ContextKey.INPUT, Photo(Image.new("RGB", (64, 48), (90, 90, 90))))
            ctx.pop_stage()
            log = logging.getLogger("test"); log.setLevel(logging.WARNING)
            cfg = ObjectModellingConfiguration("Object Modelling", torch.device("cpu"), None, log, max_usd=50)
            st = ObjectModellingStage(cfg)
            st.log_warning = warned.append
            st.progress = Progress(disable=True); st.main_task = st.progress.add_task("", total=1)
            st.output = Path(t) / "Object Modelling"; st.output.mkdir()
            ctx.push_stage("Object Modelling")
            st.run(ctx)
            ctx.pop_stage()
            assert not warned and st.has_expected_output(ctx), warned
            rec = json.loads((st.output / "record.json").read_text())
            kept = {o["id"]: o["kept"] for o in rec["objects"]}
            assert not kept.pop("urban_lamp") and kept and all(kept.values()), rec["objects"]
            s = ctx.input_scene(ContextKey.SCENE).encode()
            old = {o["mesh"]: o for o in scene()["objects"]}
            for o in s["objects"]:
                if o["mesh"] != "urban_fence":                             # every other placement as it was
                    assert o["position"] == old[o["mesh"]]["position"] or o["mesh"] == "urban_lamp"
            assert sum(o["mesh"] == "urban_fence" for o in s["objects"]) == 17
            panels = [o for o in s["objects"] if o["mesh"] == "urban_fence"]
            assert len({str(o["id"]) for o in panels}) == 17
            P = np.concatenate([(selection.trs(selection._v(o["position"]), selection._v(o["rotation"]), selection._v(o["scale"], True))
                                 @ np.c_[(v := np.asarray(ctx.input_mesh("urban_fence").mesh.vertices)), np.ones(len(v))].T).T[:, :3] for o in panels])
            assert np.allclose(P.min(0)[[0, 1]], [-20, 0], atol=0.02) and np.allclose(P.max(0)[[0, 1]], [20, 0.8], atol=0.02), (P.min(0), P.max(0))
            assert abs(P[:, 2].mean() - 3) < 0.05
            for k in ("category_mesh_boat_0", "category_mesh_tree_0", "category_mesh_tree_1_v2"):      # real size, ground line
                a, b = MESHES[k].mesh.bounds, ctx.input_mesh(k).mesh.bounds
                assert np.allclose(a, b, atol=0.01 if "boat" in k else 1.0) and abs(a[0][1] - b[0][1]) < 0.01, (k, a, b)
            tree = ctx.input_mesh("category_mesh_tree_0")
            assert tree.skin_bone_names == ["SwayBone_0", "SwayBone_1", "SwayBone_2"] and np.allclose(tree.skin_bone_heights, [0, 3, 6], atol=0.05)
            assert np.allclose(ctx.input_mesh("urban_lamp").mesh.bounds, MESHES["urban_lamp"].mesh.bounds)
            assert ctx.wrote("Object Modelling", "urban_fence") and not ctx.wrote("Object Modelling", "urban_lamp")
            n = len(calls)
            ctx.push_stage("Object Modelling"); st.run(ctx); ctx.pop_stage()
            assert all(c["id"] != "urban_lamp" for c in calls[n:])         # same spec: not paid for again
    finally:
        build.Modeller, build.variants, gate.render, gate.compare, describe.describe = keep


def test_by_hand():
    """Results of a stage the config has off count only for a reader that asks, and only when marked."""
    from pipeline.pipeline_context import BY_HAND_FILE, PipelineContext
    with tempfile.TemporaryDirectory() as t:
        ctx = PipelineContext()
        for s, v in (("A", {"v": 1}), ("B", {"v": 2})):
            ctx.push_stage(s); ctx.add_object("thing", v); ctx.pop_stage()
        ctx.save(Path(t))

        def read(**k):
            c = PipelineContext(); c.load(Path(t), ["A"], ["A", "B"], **k)
            return c.input_object("thing")["v"]
        assert read() == 1 and read(by_hand=True) == 1
        (Path(t) / "B" / BY_HAND_FILE).write_text("")
        assert read() == 1 and read(by_hand=True) == 2


if __name__ == "__main__":
    for f in [v for k, v in sorted(globals().items()) if k.startswith("test_")]:
        f()
        print("ok", f.__name__)
