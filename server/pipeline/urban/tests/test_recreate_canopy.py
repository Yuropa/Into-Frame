"""CPU tests for the recreated line of trees (silhouette-driven crowns, species mix, the curtain's
leftovers) and the recreated boats (one per photographed boat, barges as barges).
Run: python pipeline/urban/tests/test_recreate_canopy.py"""
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.urban import recreate as rc  # noqa: E402

LEAF, SKY, QUAY = (70, 95, 35), (0, 0, 0), (80, 78, 75)


def textured_curtain(n=30, depth=150.0, bottom=-10.0, top=6.0, px=8, rows=64, profile=None, under=QUAY, leafy=None):
    """A curtain of n strips at `depth`, its texture drawn from a canopy-top profile (m above
    `bottom`, per texture column): leaves from the top down to 2/3 of the way, `under` below."""
    W = n * px
    tex = np.zeros((rows, W, 4), dtype=np.uint8)
    for c in range(W):
        h = profile(c / W) if profile else top - bottom
        r_top = int(round((1.0 - h / (top - bottom)) * (rows - 1)))
        r_cb = r_top + int(round(0.65 * (rows - r_top)))
        strip = c // px
        col = LEAF if (leafy is None or leafy(strip)) else QUAY
        if h > 0:
            tex[r_top:r_cb, c, :3] = col
            tex[r_top:r_cb, c, 3] = 255
            if under is not None:
                tex[r_cb:, c, :3] = under
                tex[r_cb:, c, 3] = 255
    V, F, UV = [], [], []
    for b in range(n):
        l0, l1 = math.radians(-20 + 40 * b / n), math.radians(-20 + 40 * (b + 1) / n)
        base = len(V)
        for lon, y in ((l0, bottom), (l1, bottom), (l1, top), (l0, top)):
            V.append((depth * math.sin(lon), y, depth * math.cos(lon)))
        u0, u1 = b * px / W, (b + 1) * px / W
        UV += [(u0, 0.0), (u1, 0.0), (u1, 1.0), (u0, 1.0)]
        F += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(tex, "RGBA"))
    return trimesh.Trimesh(vertices=V, faces=F, process=False, visual=trimesh.visual.TextureVisuals(uv=np.asarray(UV), material=mat))


MIX = {"category_mesh_tree_0": {"weight": 1.0, "keys": ["category_mesh_tree_0", "category_mesh_tree_0_v1", "category_mesh_tree_0_v2"],
                                "form": "broadleaf", "where": "both quays", "understorey": False},
       "category_mesh_tree_1": {"weight": 0.6, "keys": ["category_mesh_tree_1", "category_mesh_tree_1_v1"],
                                "form": "broadleaf", "where": "", "understorey": False},
       "category_mesh_tree_5": {"weight": 0.15, "keys": ["category_mesh_tree_5"], "form": "weeping", "where": "left bank",
                                "understorey": True}}


def _plant(tm, seed=3, **kw):
    bins = rc.treeline_bins(tm)
    rc.strip_profiles(tm, bins)
    return bins, rc.plant_canopy(bins, lambda x, z: -10.0, -12.0, MIX, np.random.default_rng(seed),
                                 side_of=lambda b: "left" if b["x"] < 0 else "right", **kw)


def test_profile_reads_the_silhouette():
    bump = lambda u: 8.0 + 6.0 * max(0.0, 1.0 - abs(u - 0.5) / 0.1)       # one tall crown mid-curtain
    tm = textured_curtain(profile=bump)
    bins = rc.treeline_bins(tm)
    rc.strip_profiles(tm, bins)
    mid = min(bins, key=lambda b: abs(b["lon_deg"]))
    edge = bins[0]
    assert np.nanmax(mid["tops"]) - (-10.0) > 12.5 and np.nanmax(edge["tops"]) - (-10.0) < 9.0, (mid["tops"], edge["tops"])
    assert mid["leaf"] > 0.5 and mid["under"] > 0.9 and mid["px"] is not None
    assert np.allclose(np.median(mid["px"], axis=0), LEAF, atol=2)


def test_crowns_follow_the_silhouette_not_a_metronome():
    rng = np.random.default_rng(0)
    s = np.linspace(0.0, 120.0, 600)
    centres = [8.0, 17.0, 30.0, 52.0, 58.0, 75.0, 101.0]
    heights = [9.0, 12.0, 8.0, 15.0, 14.0, 7.0, 11.0]
    h = np.zeros_like(s)
    for c, hh in zip(centres, heights):
        h = np.maximum(h, hh * np.sqrt(np.clip(1.0 - ((s - c) / (0.35 * hh)) ** 2, 0.0, 1.0)))
    h[(s > 84) & (s < 94)] = 0.0                                          # a gap in the line
    crowns = rc.crowns_along(s, h, rng, min_h=4.0)
    assert 5 <= len(crowns) <= 8, crowns
    ch = np.array([c["h"] for c in crowns])
    assert ch.max() - ch.min() > 4.0                                     # heights as photographed, not one height
    gaps = np.diff([c["s"] for c in crowns])
    assert gaps.std() / gaps.mean() > 0.25                               # irregular spacing
    assert not any(86 < c["s"] < 92 for c in crowns)                     # nothing in the gap
    tall = max(crowns, key=lambda c: c["h"])
    assert abs(tall["s"] - 52.0) < 4.0 or abs(tall["s"] - 58.0) < 4.0
    # Two crowns whose canopy runs on without a dip are wide enough to meet.
    flat = np.full_like(s, 10.0)
    flat += 1.5 * np.cos(2 * math.pi * s / 9.0)
    cf = rc.crowns_along(s, flat, rng, min_h=4.0)
    assert all(c["touch"] for c in cf[1:-1])
    gaps = np.diff([c["s"] for c in cf])
    assert np.median([c["w"] for c in cf[1:-1]]) >= 0.95 * np.median(gaps)


def test_plant_canopy_varies_species_size_and_fills_under_crowns():
    rng = np.random.default_rng(5)
    prof = lambda u: 9.0 + 4.0 * math.sin(u * 37.0) + 2.0 * math.sin(u * 91.0)
    bins, out = _plant(textured_curtain(n=40, profile=prof))
    trees = out["trees"]
    roles = {t[7] for t in trees}
    assert {"crown", "back", "under"} <= roles, roles
    assert len(out["planted"]) == 40 and not out["pushed"]
    keys = {t[0] for t in trees}
    assert len(keys) >= 4, keys                                          # several meshes, variants included
    crown = [t for t in trees if t[7] == "crown"]
    hs = np.array([t[5] for t in crown])
    ws = np.array([t[6] for t in crown])
    assert hs.std() > 0.8 and ws.std() > 0.5, (hs, ws)
    under = [t for t in trees if t[7] == "under"]
    assert all(u[5] <= 0.55 * max(hs) for u in under)
    # the weeping shrub the plan puts on the left bank is not planted on the right
    assert not any(t[0] == "category_mesh_tree_5" and t[1] > 0 for t in trees)
    # trunks against open sky: no shrubs
    _b, open_ = _plant(textured_curtain(n=40, profile=prof, under=None))
    assert not any(t[7] == "under" for t in open_["trees"])


def test_strips_that_are_not_canopy_go_to_the_backdrop():
    tm = textured_curtain(n=20, leafy=lambda i: i not in (8, 9, 10))     # a bridge in the middle
    bins, out = _plant(tm)
    assert set(out["pushed"]) == {8, 9, 10} and len(out["planted"]) == 17
    by = {b["i"]: b for b in bins}
    assert not any(abs(math.atan2(t[1], t[3]) - math.radians(by[9]["lon_deg"])) < math.radians(0.5) for t in out["trees"]
                   if t[7] == "crown")
    kept = rc.reshape_treeline(tm, out["planted"], out["pushed"], 280.0)
    assert len(kept.vertices) == 3 * 4
    V = np.asarray(kept.vertices)
    d = np.hypot(V[:, 0], V[:, 2])
    assert np.allclose(d, 280.0, atol=1.0)
    # pushed along their rays: the same picture from the photograph's viewpoint
    orig = np.asarray(tm.vertices)[4 * 8:4 * 11]
    ang = lambda P: np.stack([np.arctan2(P[:, 0], P[:, 2]), np.arctan2(P[:, 1], np.hypot(P[:, 0], P[:, 2]))], 1)
    assert np.allclose(ang(V), ang(orig), atol=1e-6)


def test_species_mix_from_plan():
    sm = {"category_mesh_tree_0": {"species": "Plane", "form": "broadleaf", "members": 26},
          "category_mesh_tree_5": {"species": "Willow", "form": "weeping", "members": 1},
          "category_mesh_tree_0_v1": {"variant_of": "category_mesh_tree_0"},
          "category_mesh_flower_0": {"species": "Rose", "form": "shrub"}}
    plan = [{"name": "Plane", "density": "dense", "where": "both quays"}, {"name": "Willow", "density": "sparse", "where": "left bank"}]
    have = {"category_mesh_tree_0", "category_mesh_tree_0_v1", "category_mesh_tree_0_v2", "category_mesh_tree_5"}
    mix = rc.species_mix(sm, plan, lambda k: k in have)
    assert set(mix) == {"category_mesh_tree_0", "category_mesh_tree_5"}
    assert mix["category_mesh_tree_0"]["keys"] == ["category_mesh_tree_0", "category_mesh_tree_0_v1", "category_mesh_tree_0_v2"]
    assert mix["category_mesh_tree_0"]["weight"] > 4 * mix["category_mesh_tree_5"]["weight"]
    assert mix["category_mesh_tree_5"]["understorey"] and not mix["category_mesh_tree_0"]["understorey"]


# ── boats ──────────────────────────────────────────────────────────────────────

def test_boat_slots_one_per_photographed_boat_and_no_doubles():
    item = [0.47, 0.59, 1.0, 0.65]                                       # "moored barges right bank", count 5
    placed = [[0.768, 0.603, 0.835, 0.634], [0.843, 0.599, 1.0, 0.645]]   # two already stand
    dets = [[0.768, 0.603, 0.835, 0.634], [0.843, 0.599, 1.0, 0.645],    # the same two
            [0.602, 0.608, 0.658, 0.621],                                # one not built yet
            [0.0, 0.641, 1.0, 0.6485],                                   # a line across the photograph: not a boat
            [0.10, 0.60, 0.15, 0.62]]                                    # outside the item's box
    slots = rc.boat_slots(item, 5, dets, placed)
    src = [s["source"] for s in slots]
    assert src.count("photographed") == 1 and slots[0]["box"] == dets[2]
    assert len(slots) == 3                                               # 5 counted - 2 standing = 3
    for s in slots:                                                      # nobody stands on another
        assert all(rc._iou_xyxy(s["box"], p) < 0.05 for p in placed)
        assert item[0] - 1e-6 <= s["box"][0] and s["box"][2] <= item[2] + 1e-6
    xs = sorted(0.5 * (s["box"][0] + s["box"][2]) for s in slots)
    assert min(np.diff(xs)) > 0.03
    # more photographed boats than the review counted: all of them, still
    many = [[0.5 + 0.06 * k, 0.6, 0.55 + 0.06 * k, 0.63] for k in range(4)]
    assert len(rc.boat_slots(item, 2, many, [])) == 4


def test_barges_are_named_or_long_and_low():
    assert rc.is_barge({"name": "moored barges right bank", "class": "boat"})
    assert rc.is_barge({"name": "left moored houseboat", "class": "boat"})
    assert not rc.is_barge({"name": "mid-river tour boats", "class": "boat"}, 20.0, 6.0)
    assert rc.is_barge({"name": "boat", "class": "boat"}, 38.0, 4.0)
    # seen obliquely, the box is narrower than the barge is long
    L = rc.length_from_box(12.0, 25.0, 5.0, 25.0)
    assert 15.0 < L < 25.0
    assert rc.length_from_box(3.0, 5.0, 5.0, 28.0) == 28.0              # end-on: the review's length


def test_barge_mesh_and_photo_colours():
    crop = np.zeros((20, 60, 3), dtype=np.uint8)
    crop[:11] = (215, 212, 205)                                          # white cabin
    crop[11:16] = (45, 30, 28)                                           # dark red-brown hull
    crop[16:] = (40, 120, 120)                                           # water in the box's foot
    c = rc.photo_colours(crop, water_rgb=np.array([40, 120, 120]))
    assert max(c["hull"]) < 70 and min(c["cabin"]) > 190, c
    assert rc.delit([100, 100, 100], [1.2, 1.0, 0.8]) == [120, 100, 80]
    m = rc.barge_mesh(30.0, 5.0, 3.5, c).mesh
    ext = m.extents
    assert abs(ext[0] - 30.0) < 1e-6 and abs(ext[1] - 3.5) < 1e-6 and abs(ext[2] - 5.0) < 1e-6
    assert ext[0] / ext[1] > 5                                           # long and low, not a cruiser
    assert len(m.faces) < 200
    tex = np.asarray(m.visual.material.baseColorTexture)
    assert tuple(tex[4, 4]) == tuple(c["hull"])
    lit = np.full((50, 50, 3), 100, dtype=np.uint8)
    dl = np.full((50, 50, 3), (120, 110, 90), dtype=np.uint8)
    assert rc.light_ratio(lit, dl, (20, 20, 30, 30)) == [1.2, 1.1, 0.9]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
