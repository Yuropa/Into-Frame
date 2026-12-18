"""python pipeline/object_modelling/tests/test_object_modelling.py   (from server/; no API calls)"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.object_modelling import sandbox  # noqa: E402
from pipeline.object_modelling.budget import Budget, BudgetError  # noqa: E402
from pipeline.object_modelling.modeller import Modeller, default_views  # noqa: E402


def test_budget():
    with tempfile.TemporaryDirectory() as d:
        b = Budget(Path(d) / "s.jsonl", 1.0)
        r = b.reserve("a", 0.8)
        try:
            b.reserve("b", 0.3)
            raise AssertionError("the cap did not hold")
        except BudgetError:
            pass
        b.settle(r, "a", "claude-opus-5-5", NS(input_tokens=10000, output_tokens=10000))
        assert abs(b.spent() - 0.24) < 1e-9 and abs(b.spent("a") - 0.24) < 1e-9
        b.reserve("b", 0.7)


def test_check():
    spec = {"size_m": [2, 1, 1], "triangles": 100, "require": ["hull"]}
    f = {"min": [0, 0, 0], "max": [3, 1, 1], "triangles": 200, "parts": {"deck": {}}, "meta": {}}
    assert len(Modeller.check(spec, f)) == 4
    assert len(default_views([2, 1, 1])) == 3


def test_sandbox():
    os.environ["ANTHROPIC_API_KEY"] = "not-a-key"
    with tempfile.TemporaryDirectory() as d:
        w = Path(d)
        (w / "model.py").write_text(
            "import os, socket\nfrom kit import *\nassert 'ANTHROPIC_API_KEY' not in os.environ\nassert os.listdir('/home') == [] if os.path.exists('/home') else True\n"
            "try:\n    socket.create_connection(('1.1.1.1', 80), 1); raise SystemExit('network')\nexcept OSError: pass\n"
            "try:\n    open('/kit/x', 'w'); raise SystemExit('wrote')\nexcept OSError: pass\nbox('b', (1, 1, 1))\n")
        rc, out = sandbox.run(w, "build.py", ["0"])
        assert rc == 0, out[-1500:]
        assert (w / "model.glb").is_file() and (w / "collision.glb").is_file()
        (w / "model.py").write_text("while True: pass")
        assert sandbox.run(w, "build.py", ["0"], timeout_s=4)[0] == 124
    del os.environ["ANTHROPIC_API_KEY"]


def test_loop():
    """The whole loop against a stand-in for the API: a failing build, a good one, an edit, finish."""
    import anthropic
    from PIL import Image
    code = "import kit\nm = kit.material('paint', (.5, .1, .1))\nkit.box('hull', (2, 1, 1), (0, 0, .5), m)\nMETA = {'mass_kg': 5}\n"
    calls = [("build", {"code": "1/0"}), ("finish", {"best_build": 1, "remaining_faults": "all"}), ("build", {"code": code}), ("edit", {"changes": [{"old": "nothing", "new": ""}]}),
             ("edit", {"changes": [{"old": ".5, .1", "new": ".1, .5"}]}), ("finish", {"best_build": 3, "remaining_faults": "none"})]
    seen = []

    class Stream:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def get_final_message(self):
            name, inp = calls[len(seen) - 1]
            return NS(content=[NS(type="tool_use", id=f"t{len(seen)}", name=name, input=inp)], stop_reason="tool_use",
                      usage=NS(input_tokens=1000, output_tokens=1000, cache_creation_input_tokens=0, cache_read_input_tokens=0))

    def stream(**kw):
        seen.append([m["content"] for m in kw["messages"]])
        return Stream()
    real, anthropic.Anthropic = anthropic.Anthropic, lambda **kw: NS(messages=NS(stream=stream))
    os.environ["ANTHROPIC_API_KEY"] = "stand-in"
    try:
        with tempfile.TemporaryDirectory() as d:
            Image.new("RGB", (80, 60)).save(Path(d) / "p.png")
            spec = {"id": "x", "class": "box", "photo": str(Path(d) / "p.png"), "size_m": [2, 1, 1], "frame": "any", "triangles": 100,
                    "require": ["hull"], "samples": 2, "seeds": 2, "camera": {"from": [5, -5, 3], "to": [0, 0, 0], "fov_deg": 40}}
            b = Budget(Path(d) / "s.jsonl", 5)
            r = Modeller("claude-sonnet-5-5", b, 2.0, 5, 3, log=lambda s: None).run(spec, Path(d) / "o")
            assert r["best_build"] == 3 and r["builds"] == 3 and r["brief_faults"] == [], r
            assert (Path(d) / "o" / "model.glb").is_file() and "ZeroDivisionError" in str(seen[1][-1]) and "Too early" in str(seen[2][-1])
            assert abs(b.spent() - 6 * 0.012) < 1e-6
    finally:
        anthropic.Anthropic = real
        del os.environ["ANTHROPIC_API_KEY"]



def test_far_versions():
    """Copies seen small draw a far version with fewer triangles: solid parts decimated, cut-out cards thinned."""
    import numpy as np
    import trimesh
    from PIL import Image
    from pipeline.object_modelling import glb, lod
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        trunk = trimesh.creation.cylinder(radius=0.3, height=6.0, sections=64)
        trunk = trimesh.Trimesh(*trimesh.remesh.subdivide(trunk.vertices, trunk.faces))
        trunk.apply_translation([0, 0, 3.0])
        trunk.visual = trimesh.visual.TextureVisuals(uv=np.zeros((len(trunk.vertices), 2)), material=trimesh.visual.material.PBRMaterial(name="bark", baseColorFactor=[90, 70, 50, 255]))
        rng = np.random.default_rng(0)
        cards = []
        for _ in range(300):
            c = trimesh.creation.box([0.6, 0.01, 0.6])
            c.apply_translation(rng.uniform([-2, -2, 5], [2, 2, 9]))
            cards.append(c)
        leaves = trimesh.util.concatenate(cards)
        leaves.visual = trimesh.visual.TextureVisuals(uv=rng.uniform(0, 1, (len(leaves.vertices), 2)), material=trimesh.visual.material.PBRMaterial(
            name="leaf", baseColorTexture=Image.new("RGBA", (64, 64), (60, 120, 40, 255)), alphaMode="MASK", alphaCutoff=0.5))
        src = d / "native" / "tree.glb"
        src.parent.mkdir()
        trimesh.Scene({"trunk": trunk, "leaves": leaves}).export(str(src))
        objs = [NS(mesh="tree", lods=[], position={"x": 0.0, "y": 0.0, "z": z}, scale={"x": 1.0, "y": 1.0, "z": 1.0}) for z in (10.0, 400.0)]
        added = {}
        gains = {"tree": [1.0, 1.2, 0.8]}
        done = lod.far_versions(objs, lambda k: src if k == "tree" else None, d, [0, 1.6, 0], 40.0, added.__setitem__, gains, min_triangles=100, screen=0.05, ratio=0.3)
        assert "tree_far" in added and gains["tree_far"] == gains["tree"] and done["tree"]["far_copies"] == 1
        assert objs[0].lods == [] and objs[1].lods[1]["mesh"] == "tree_far"
        a, b = glb.Reader(src), glb.Reader(d / "native" / "tree_far.glb")
        assert b.triangles < 0.6 * a.triangles and abs(b.bounds()[0][1] - a.bounds()[0][1]) < 0.5      # the trunk still reaches the ground



def test_species_stay_apart():
    """Plants of the same class and shape are one model unless an earlier stage named them different species; the
    scene's triangles for one model count its far copies at the far version's share."""
    from pipeline.object_modelling.selection import Candidate, _group, choose
    def C(i, sp, copies=100, near=10):
        return Candidate(id=i, cls="flower", kind="object", keys=[i], size_m=[0.3, 0.3, 0.5], copies=copies, nearest_m=1.0, px=400.0,
                         weight=1.0, eye=[0, 0, 0], species=sp, near_copies=near)
    assert len(_group([C("a", "lupine"), C("b", "paintbrush")])) == 2
    g = _group([C("a", "lupine"), C("b", "lupine")])
    assert len(g) == 1 and g[0].copies == 200 and g[0].near_copies == 20
    assert len(_group([C("a", ""), C("b", "")])) == 1
    take, _ = choose([C("a", "x", copies=2000, near=20)], 10.0, scene_triangles=400000, far_ratio=0.15)
    assert take[0].triangles == 1300, take[0].triangles     # 400000 / (20 + 0.15 * 1980)

if __name__ == "__main__":
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v(); print("ok", k)
