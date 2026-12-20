"""The ground's materials and its deformation model (physics/ground.py, Unity Physics/IFGround.cs).
Run from server/:  python physics/tests/test_ground.py"""
import json
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from physics import ground as G   # noqa: E402


# The same formulas as IFGround.RestDepth and IFGround.ImpactDepth.
def rest_depth(m, force, R):
    a, b = m["bearing_per_m_kpa"] * 1000 * 2 * math.pi * R, m["bearing_kpa"] * 1000 * 2 * math.pi * R
    z = (-b + math.sqrt(b * b + 4 * a * force)) / (2 * a) if a > 1e-6 else force / max(b, 1e-6)
    return min(z, m["max_depth_m"])


def impact_depth(m, energy, R):
    k = 2 * math.pi * R
    work = lambda z: k * (m["bearing_kpa"] * 1000 * z * z / 2 + m["bearing_per_m_kpa"] * 1000 * z ** 3 / 3)
    lo, hi = 0.0, m["max_depth_m"]
    if work(hi) <= energy:
        return hi
    for _ in range(40):
        z = 0.5 * (lo + hi)
        lo, hi = (z, hi) if work(z) < energy else (lo, z)
    return 0.5 * (lo + hi)


def test_material_of_first_named():
    assert G.material_of("wet and dry sand beach with sandstone shelves") == "sand"
    assert G.material_of("Dense wildflower meadow, then gravelly ground with snow patches") == "turf"
    assert G.material_of("granite cliff") == "rock"
    assert G.material_of("") is None


def test_every_material_has_every_number():
    keys = set(G.MATERIALS["sand"])
    for name, m in G.MATERIALS.items():
        assert set(m) == keys, name
        assert set(G.flat(m)) >= {"bearingKpa", "maxDepthM", "friction"}


def test_depths_are_physical():
    sand, rock, wet = G.MATERIALS["sand"], G.MATERIALS["rock"], G.MATERIALS["wet sand"]
    # a 1 kg stone (R 6 cm) resting on dry sand: millimetres; on rock: nothing
    z = rest_depth(sand, 9.81, 0.06)
    assert 0.001 < z < 0.01, z
    assert rest_depth(rock, 9.81, 0.06) == 0.0
    # the same stone landing at 5 m/s: centimetres, deeper than resting, shallower in wet sand
    e = 0.5 * 1.0 * 25.0 * (1 - sand["restitution"] ** 2)
    zi = impact_depth(sand, e, 0.06)
    assert 0.02 < zi < 0.08 and zi > z, zi
    assert impact_depth(wet, e, 0.06) < zi
    # a person-sized load (700 N over a 12 cm "sphere") on dry sand: about a centimetre or two
    assert 0.005 < rest_depth(sand, 700.0, 0.12) < 0.05


def test_run_grid_mirrors_x_and_wets_the_shore():
    with tempfile.TemporaryDirectory() as d:
        run = Path(d)
        (run / "Panorama Regions (Terrain)").mkdir()
        (run / "Panorama Regions (Terrain)" / "panorama_regions_terrain.json").write_text(json.dumps({"regions": [
            {"region_type": "ground", "label_name": "sand", "area_fraction": 0.4, "mean_confidence": 0.7},
            {"region_type": "terrain", "label_name": "mountain", "area_fraction": 0.1, "mean_confidence": 0.8}]}))
        (run / "Height Map").mkdir()
        (run / "Height Map" / "height_map_params.json").write_text(json.dumps({"grid_size_meters": 100.0}))
        (run / "Region Map").mkdir()
        (run / "Region Map" / "terrain_plan.json").write_text(json.dumps({"kind": "sea"}))
        rm = np.full((200, 200), G.TYPE_INDEX["ground"], np.float32)      # 0.5 m cells, centred on the capture point
        rm[:, 150:] = G.TYPE_INDEX["water"]                                 # the sea at server x > 25 m
        rm[:, :50] = G.TYPE_INDEX["terrain"]                                # rock at server x < -25 m
        np.save(run / "Region Map" / "region_map.npy", rm)
        doc = G.blocks_for(run, log=lambda s: None)
        assert doc["by_region_type"]["ground"]["v"] == "sand"
        assert doc["by_region_type"]["terrain"]["v"] == "rock"
        idx, names, org, dx = G.material_grid(run, doc, (0.0, 0.0), n=128, size_m=64.0)
        at = lambda gx: names[idx[64, int((gx - org[0]) / dx)]]
        # the GL frame mirrors x: server x = 28 m (sea) is GL x = -28; server x = -28 (rock) is GL +28
        assert at(28.0) == "rock", at(28.0)
        assert at(0.0) == "sand"
        assert at(-20.0) == "wet sand", at(-20.0)          # 5 m from the water, inside the sea's 8 m band
        assert G.MATERIALS[at(-28.0)]["max_depth_m"] == 0.0    # under the water: hard (the water grid's)


if __name__ == "__main__":
    ok = True
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except Exception as exc:  # noqa: BLE001
                ok = False
                print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    sys.exit(0 if ok else 1)
