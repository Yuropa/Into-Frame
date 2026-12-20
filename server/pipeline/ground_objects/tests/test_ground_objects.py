"""Plain-script tests for the Ground Objects stage's pure parts (no GPU, no network).

    python server/pipeline/ground_objects/tests/test_ground_objects.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pipeline.ground_objects import analyse, clean, scatter  # noqa: E402


def thing(kind, x, y, w=4, h=4, width_m=0.1):
    return {"kind": kind, "x": x, "y": y, "mask": np.ones((h, w), bool), "score": 1.0, "width_m": width_m}


def test_places_map_tile_to_world():
    # grid 100 m, tile factor 5 -> 20 m tiles; uv origin at the grid corner (-50, -50)
    found = [thing(0, 98, 48)]                       # centre (100, 50) px of a 200 px tile -> (0.5, 0.25) of a tile
    spots = scatter.places(found, (200, 200), 5.0, 100.0, (0.0, 0.0), 30.0, lambda X, Z: np.ones_like(X))
    xs = sorted({round(s["x"], 2) for s in spots})
    zs = sorted({round(s["z"], 2) for s in spots})
    # x = (i + 0.5) * 20 - 50 -> ..., -20, 0, 20 ...; z = (j + 0.25) * 20 - 50 -> ..., -25, -5, 15 ...
    assert 0.0 in xs and -20.0 in xs and 20.0 in xs, xs
    assert -5.0 in zs and 15.0 in zs and -25.0 in zs, zs
    assert all(np.hypot(s["x"], s["z"]) <= 30.0 for s in spots)


def test_places_follow_share():
    found = [thing(0, 10 * i % 200, 7 * i % 200) for i in range(200)]
    none = scatter.places(found, (200, 200), 5.0, 100.0, (0.0, 0.0), 25.0, lambda X, Z: np.zeros_like(X))
    half = scatter.places(found, (200, 200), 5.0, 100.0, (0.0, 0.0), 25.0, lambda X, Z: np.full_like(X, 0.5))
    full = scatter.places(found, (200, 200), 5.0, 100.0, (0.0, 0.0), 25.0, lambda X, Z: np.ones_like(X))
    assert len(none) == 0
    assert 0.35 * len(full) < len(half) < 0.65 * len(full), (len(half), len(full))
    again = scatter.places(found, (200, 200), 5.0, 100.0, (0.0, 0.0), 25.0, lambda X, Z: np.full_like(X, 0.5))
    assert [s["id"] for s in again] == [s["id"] for s in half]          # the same every run


def test_union_mask_wraps():
    M = analyse.union_mask([thing(0, 198, 199, w=4, h=3)], (200, 200))
    assert M[199, 198] and M[199, 199] and M[199, 0] and M[199, 1] and M[0, 0] and M[1, 1]
    assert M.sum() == 12
    assert not analyse.union_mask([thing(1, 5, 5)], (200, 200), {0}).any()


def test_blend_keeps_unmasked_pixels():
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    new = np.zeros_like(base)
    m = np.zeros((64, 64), bool)
    m[20:30, 20:30] = True
    out = clean._blend(base, new, m)
    assert (out[m] == 0).all()
    far = np.ones((64, 64), bool)
    far[14:36, 14:36] = False
    assert (out[far] == base[far]).all()


def test_ground_y_and_objects():
    height = np.full((50, 50), 2.0, np.float32)
    assert abs(float(scatter.ground_y(height, np.array([3.0]), np.array([-4.0]), 100.0)[0]) - 2.0) < 1e-6
    kinds = [{"name": "pebble", "kind": "rock"}, {"name": "tuft", "kind": "plant"}]
    models = {0: [{"key": "ground_pebble", "size": [0.1, 0.06, 0.1], "physics": "ground_pebble_physics"}],
              1: [{"key": "ground_tuft", "size": [0.2, 0.25, 0.2]}]}
    spots = [{"kind": 0, "x": 1.0, "z": 2.0, "width_m": 0.2, "id": "a"}, {"kind": 1, "x": -1.0, "z": 0.5, "width_m": 0.2, "id": "b"},
             {"kind": 0, "x": 1.0, "z": 2.0, "width_m": 0.04, "id": "c"}]
    objs = scatter.objects(spots, models, kinds, height, 100.0)
    assert [o.mesh for o in objs] == ["ground_pebble", "ground_tuft", "ground_pebble"]
    assert abs(objs[0].scale["x"] - 2.0) < 1e-6 and objs[0].position["y"] <= 2.0
    assert objs[0].physics_mesh == "ground_pebble_physics" and not objs[2].physics_mesh     # a 4 cm pebble has no collider
    assert objs[1].position["y"] == 2.0 and not objs[1].physics_mesh


def test_flip_turns_an_inside_out_shell():
    import tempfile
    import trimesh
    from pipeline.ground_objects.models import flip, outward
    m = trimesh.creation.icosphere(2, 0.2)
    m.faces = m.faces[:, [0, 2, 1]]
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "s.glb"
        m.export(p)
        assert outward(p) < 0.1
        flip(p)
        assert outward(p) > 0.9
        assert len(trimesh.load(p).geometry) == 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
