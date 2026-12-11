"""CPU tests for the recreation decision and the treeline-as-trees geometry.
Run: python pipeline/urban/tests/test_recreate.py"""
import math
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.urban import recreate as rc  # noqa: E402
from pipeline.urban import riverbank as rb  # noqa: E402


def curtain(n=20, depth=150.0, bottom=-10.0, top=0.0):
    V, F = [], []
    for b in range(n):
        l0, l1 = math.radians(-20 + 2 * b), math.radians(-20 + 2 * (b + 1))
        base = len(V)
        for lon, y in ((l0, bottom), (l1, bottom), (l1, top), (l0, top)):
            V.append((depth * math.sin(lon), y, depth * math.cos(lon)))
        F += [(base, base + 1, base + 2), (base, base + 2, base + 3), (base + 2, base + 1, base), (base + 3, base + 2, base)]
    uv = np.zeros((len(V), 2))
    return trimesh.Trimesh(vertices=V, faces=F, process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial()))


def test_trees_take_the_curtains_place_and_height():
    tm = curtain()
    bins = rc.treeline_bins(tm)
    assert len(bins) == 20 and abs(bins[0]["height"] - 10.0) < 1e-6 and abs(bins[0]["depth"] - 150.0) < 1.0
    trees, replaced = rc.plant_treeline(bins, lambda x, z: -10.0, -12.0, ["t0", "t1"], np.random.default_rng(1))
    assert len(replaced) == 20 and len(trees) >= 20
    h = np.array([t[5] for t in trees])
    assert 8.0 < np.median(h) < 12.0, h                # as tall as the curtain stands
    d = np.array([math.hypot(t[1], t[3]) for t in trees])
    assert d.min() > 147.0 and d.max() < 160.0, (d.min(), d.max())   # on the line and one row behind it
    assert rc.prune_treeline(tm, replaced) is None
    kept = rc.prune_treeline(tm, replaced[:5])
    assert len(kept.vertices) == 15 * 4 and len(kept.faces) == 15 * 4 and kept.faces.max() < len(kept.vertices)


def test_strips_over_water_keep_their_pixels():
    bins = rc.treeline_bins(curtain(bottom=-12.5))
    trees, replaced = rc.plant_treeline(bins, lambda x, z: (-13.0 if x < 0 else -10.0), -12.0, ["t0"], np.random.default_rng(2))
    assert replaced and all(bins[i]["x"] >= 0 for i in replaced)
    assert all(t[1] >= -1.0 for t in trees)


def test_decision_is_cleaned_and_forced_modes_need_no_call():
    els = [{"id": "treeline", "what": "", "where": "", "near": True}, {"id": "landmark", "what": "", "where": "", "near": False}]
    r = rc.clean_reply({"mode": "full", "elements": [{"element": "treeline", "action": "recreate", "why": "x"},
                                                      {"element": "nonsense", "action": "recreate", "why": "y"}], "summary": "s"}, els)
    assert rc.wants(r, "treeline") and not rc.wants(r, "landmark") and "nonsense" not in r["elements"]
    off = rc.clean_reply({"mode": "off", "elements": [{"element": "treeline", "action": "recreate", "why": "x"}]}, els)
    assert not rc.wants(off, "treeline")
    f = rc.forced("full", els)
    assert rc.wants(f, "treeline") and not rc.wants(f, "landmark")      # no builder for a landmark yet
    assert not rc.wants(rc.forced("off", els), "treeline") and not rc.wants(None, "treeline")


def test_quay_inside_the_frame_is_built_only_when_recreating():
    half, cell = 120.0, 0.5
    ax = np.arange(-half, half + cell, cell)
    X, Z = np.meshgrid(ax, ax)
    H = np.where(np.abs(X) < 30.0, -12.0, -9.0)        # a straight channel 60 m wide along Z
    R = rb.Raster(H, ax)
    cfg = rb.RiverbankConfig()
    banks = rb.track_banks(R, -11.0, (0.0, 0.0), (0.0, 1.0), cfg, log=lambda s: None)
    assert len(banks) == 2
    cone = rb.PhotoCone(60.0, 40.0, 0.0, 0.0, 2.5)
    kinds = {"left": "quay", "right": "quay"}
    plain = rb.build_riverbank(R, banks, cone, cfg, kinds, None, [], np.random.default_rng(0), log=lambda s: None)
    again = rb.build_riverbank(R, banks, cone, cfg, kinds, None, [], np.random.default_rng(0), log=lambda s: None, recreate=True)
    assert not any(k.startswith("recreated_") for k in plain.meshes)
    assert {"recreated_quaywall", "recreated_coping", "recreated_cobbles"} <= set(again.meshes), sorted(again.meshes)
    v = np.asarray(again.meshes["recreated_cobbles"].vertices)
    pts = np.stack([v[:, 0], v[:, 1], v[:, 2]], axis=1)
    assert cone.contains(pts).mean() > 0.5              # it stands where the photograph looks


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
