"""CPU tests for the Material Director's ladder, its optional elements, and what Urban
Riverbank does with them. Run: python pipeline/material_director/tests/test_ladder.py"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.material_director.director import SCHEMA, clean_omit, clean_reply, user_text  # noqa: E402
from pipeline.material_director.material_director import omitted, resolve  # noqa: E402
from pipeline.urban import materials as mat  # noqa: E402
from pipeline.urban import photo_match as pm  # noqa: E402

W, H = 1200, 800
SOURCES = [{"idx": 3, "class": "wall", "name": "far quay wall", "box": [500, 440, 400, 20]},
           {"idx": 5, "class": "building", "name": "hotel", "box": [100, 100, 400, 300]},
           {"idx": 7, "class": "tree", "name": "bank trees", "box": [600, 300, 500, 140]}]
SURFACES = mat.SURFACES + [{"id": "tree_foliage", "what": "leaves", "tile_m": 1.0}, {"id": "tree_bark", "what": "bark", "tile_m": 1.0}]


def photograph() -> Image.Image:
    a = np.zeros((H, W, 3), np.uint8) + np.array([120, 160, 210], np.uint8)       # sky and water
    rng = np.random.default_rng(1)
    a[100:400, 100:500] = np.clip(rng.normal([205, 190, 160], 9, (300, 400, 3)), 0, 255)       # a hotel's stone, large
    a[440:460, 500:900] = np.clip(rng.normal([110, 108, 104], 6, (20, 400, 3)), 0, 255)        # a far strip of quay wall
    a[300:440, 600:1100] = np.clip(rng.normal([52, 84, 40], 10, (140, 500, 3)), 0, 255)        # dark trees
    a[400:440, 700:712] = (70, 58, 48)                                                          # a trunk
    return Image.fromarray(a, "RGB")


def f(box):
    x, y, w, h = box
    return [x / W, y / H, w / W, h / H]


def reply() -> dict:
    row = lambda sid, dec, src, patch, ref, shaded=False: {"surface": sid, "decision": dec, "source": src, "patch_box": patch,
                                                           "reference_box": ref, "shaded": shaded, "material": "m", "why": "w"}
    return {"summary": "s", "surfaces": [
        row("urban_stone_face", "related", 5, f((150, 150, 300, 200)), None),      # the hotel's wall is large: laid out
        row("urban_ashlar", "colour", 3, None, f((500, 440, 400, 20)), True),      # the far strip: its colour, in shade
        row("urban_coping", "related", 3, f((500, 440, 400, 20)), None),           # asked too high: a 20 px strip is no texture
        row("urban_cobbles", "generate", None, None, None),
        row("urban_flagstones", "colour", None, None, f((0, 795, 30, 5))),         # 5 px: no colour to trust
        row("tree_foliage", "colour", 7, None, f((600, 300, 500, 140))),
        row("tree_bark", "colour", 7, None, f((690, 395, 30, 45))),
    ], "omit": [{"element": "urban_shopfronts", "why": "a quiet embankment"}, {"element": "not_an_element", "why": "x"}]}


def test_ladder_resolves():
    photo = photograph()
    assert SCHEMA["properties"]["surfaces"]["items"]["properties"]["decision"]["enum"] == ["share", "related", "colour", "generate"]
    plan = resolve(clean_reply(reply(), SURFACES, SOURCES), SURFACES, SOURCES, photo, lambda box: 0.01)
    r = lambda sid: (plan[sid]["rung"], plan[sid]["agent_rung"], plan[sid]["decision"])
    assert r("urban_stone_face") == ("related", "related", "share") and plan["urban_stone_face"]["how"] in ("direct", "grown")
    assert r("urban_ashlar") == ("colour", "colour", "transfer") and plan["urban_ashlar"]["shaded"] and plan["urban_ashlar"]["source_name"] == "far quay wall" and plan["urban_ashlar"]["source_box"] == [0.4167, 0.55, 0.3333, 0.025]
    assert r("urban_coping") == ("colour", "related", "transfer") and plan["urban_coping"]["reference_box"], plan["urban_coping"]
    assert r("urban_cobbles") == ("generate", "generate", "transfer")
    assert r("urban_flagstones") == ("generate", "colour", "transfer") and "too small" in plan["urban_flagstones"]["note"]
    assert plan["urban_zinc"]["rung"] == "generate" and plan["urban_zinc"]["agent_rung"] is None       # left out by the agent
    om = clean_omit(reply(), mat.OPTIONAL_ELEMENTS)
    assert om == {"urban_shopfronts": "a quiet embankment"}
    assert omitted({"omit": om}, "urban_shopfronts") and not omitted({"omit": om}, "urban_road_markings") and not omitted(None, "x")
    text = user_text(SURFACES, SOURCES, W, H, "a river", mat.OPTIONAL_ELEMENTS)
    assert "Optional elements (3)" in text and "urban_street_furniture" in text
    print("PASS test_ladder_resolves")
    return plan, photo


def test_surfaces_follow_the_ladder():
    plan, photo = test_ladder_resolves()
    out = mat.build_textures(None, seed=1, materials=plan, photo=photo, log=lambda s: None, omit={"urban_shopfronts": "", "urban_road_markings": ""})
    # related: the invented facade's stone is the photographed hotel's (cream, not sky)
    fac = np.asarray(out["urban_facade_0_5"].convert("RGB"), np.float32).reshape(-1, 3)
    wall = np.median(fac[fac.sum(axis=1) > 420], axis=0)
    assert abs(wall[0] - 205) < 30 and wall[0] > wall[2] + 20, wall
    # omitted: no awning colours on the ground floor, no paint on the road
    shop = np.asarray(out["urban_shopfront_1"].convert("RGB"), np.float32).reshape(-1, 3)
    assert ((shop[:, 0] > 90) & (shop[:, 1] < 50) & (shop[:, 2] < 50)).mean() < 0.01        # awning 1 is dark red
    with_shop = np.asarray(mat.build_textures(None, seed=1, log=lambda s: None)["urban_shopfront_1"].convert("RGB"), np.float32).reshape(-1, 3)
    assert ((with_shop[:, 0] > 90) & (with_shop[:, 1] < 50) & (with_shop[:, 2] < 50)).mean() > 0.02
    road = np.asarray(out["urban_road"].convert("RGB"), np.float32)
    assert (road.min(axis=-1) > 150).mean() < 0.001 < (np.asarray(mat.road_markings(out["urban_asphalt"]), np.float32).min(axis=-1) > 150).mean()
    print("PASS test_surfaces_follow_the_ladder")


def test_trees_take_the_photographed_colour():
    photo = photograph()
    fol = pm.foliage_pixels(photo.crop((600, 300, 1100, 440)))
    brk = pm.bark_pixels(photo.crop((690, 395, 720, 440)))
    assert fol is not None and brk is not None and pm.foliage_pixels(photo.crop((0, 0, 90, 90))) is None       # sky has no leaves
    tex = np.zeros((64, 64, 4), np.uint8)
    tex[:32] = (120, 200, 70, 255)          # bright leaves
    tex[32:, :32] = (150, 120, 90, 255)     # pale bark
    out = np.asarray(pm.retone_tree(Image.fromarray(tex, "RGBA"), fol, brk)).astype(np.float32)
    leaf, bark = out[:32].reshape(-1, 4).mean(axis=0), out[32:, :32].reshape(-1, 4).mean(axis=0)
    assert np.abs(leaf[:3] - np.array([52, 84, 40])).max() < 25, leaf            # the photographed trees' dark green
    assert bark[:3].mean() < 110 and (out[32:, 32:, 3] == 0).all(), bark         # darker bark; transparent stays transparent
    print("PASS test_trees_take_the_photographed_colour")


def test_seam_is_measured():
    beside = np.clip(np.random.default_rng(2).normal([120, 112, 96], 8, (400, 3)), 0, 255).astype(np.float32)
    pale = Image.new("RGB", (64, 64), (205, 205, 200))
    s = pm.seam_tone(pale, beside)
    assert s["delta_e"] > 20 and s["delta_l"] > 0
    from pipeline.material_director.transfer import tone_to
    moved = tone_to(pale, Image.fromarray(beside.astype(np.uint8).reshape(-1, 1, 3), "RGB"), 15.0, 0.7)
    s2 = pm.seam_tone(moved, beside)
    assert s2["delta_e"] < s["delta_e"] - 8 and abs(s["delta_l"] - s2["delta_l"] - 15.0) < 2.5, (s, s2)       # moved, by no more than allowed
    print("PASS test_seam_is_measured")


if __name__ == "__main__":
    test_surfaces_follow_the_ladder()
    test_trees_take_the_photographed_colour()
    test_seam_is_measured()
