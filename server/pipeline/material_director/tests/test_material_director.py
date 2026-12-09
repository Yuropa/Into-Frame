"""The Material Director's plumbing, without a model: a fake agent reply becomes share /
transfer assignments, and the urban textures take the right source for each.

    cd server && CUDA_VISIBLE_DEVICES="" python pipeline/material_director/tests/test_material_director.py
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pipeline.material_director import share  # noqa: E402
from pipeline.material_director.director import clean_reply  # noqa: E402
from pipeline.material_director.material_director import resolve  # noqa: E402
from pipeline.urban import materials as mat  # noqa: E402

W, H = 1200, 800
WALL = (40, 420, 520, 300)        # px: a big, near patch of red brick
FAR = (900, 300, 30, 12)          # px: a far wall of a few pixels


def photograph() -> Image.Image:
    rng = np.random.default_rng(3)
    a = np.full((H, W, 3), (120, 160, 210), np.uint8)                       # sky
    x, y, w, h = WALL
    brick = np.clip(np.array([170, 60, 50]) + rng.normal(0, 14, (h, w, 3)), 0, 255)
    brick[::20] = 215                                                        # mortar courses
    a[y:y + h, x:x + w] = brick.astype(np.uint8)
    x, y, w, h = FAR
    a[y:y + h, x:x + w] = (90, 110, 80)
    return Image.fromarray(a, "RGB")


SOURCES = [{"idx": 4, "class": "wall", "name": "brick embankment wall", "box": list(WALL)},
           {"idx": 9, "class": "building", "name": "far warehouse", "box": list(FAR)}]


def frac(box):
    x, y, w, h = box
    return [x / W, y / H, w / W, h / H]


def fake_reply() -> dict:
    return {"summary": "one brick wall near, one building far", "surfaces": [
        {"surface": "urban_ashlar", "decision": "share", "source": 4, "patch_box": frac((80, 450, 400, 240)),
         "reference_box": None, "material": "red brick in courses", "why": "the embankment continues"},
        {"surface": "urban_plain", "decision": "share", "source": 9, "patch_box": frac(FAR), "reference_box": None,
         "material": "green painted wall", "why": "the warehouse"},
        {"surface": "urban_flagstones", "decision": "transfer", "source": None, "patch_box": None,
         "reference_box": frac((0, 600, 600, 200)), "material": "worn paving", "why": "no paving in the photograph"},
        {"surface": "urban_cobbles", "decision": "transfer", "source": None, "patch_box": None,
         "reference_box": frac((0, 770, 900, 30)), "material": "setts", "why": "a strip along the bottom"},
        {"surface": "urban_zinc", "decision": "share", "source": 77, "patch_box": None, "reference_box": None,
         "material": "zinc", "why": "a share with no patch"},
        {"surface": "not_a_surface", "decision": "share", "source": 4, "patch_box": frac(WALL), "reference_box": None,
         "material": "x", "why": "x"},
        {"surface": "urban_ashlar", "decision": "transfer", "source": None, "patch_box": None, "reference_box": None,
         "material": "twice", "why": "a second answer for one surface"},
    ]}


def test_reply_becomes_assignments():
    photo = photograph()
    decisions = clean_reply(fake_reply(), mat.SURFACES, SOURCES)
    assert [d["surface"] for d in decisions] == ["urban_ashlar", "urban_plain", "urban_flagstones", "urban_cobbles", "urban_zinc"], decisions
    # 2 cm a pixel on the near wall; 60 cm a pixel on the far one
    plan = resolve(decisions, mat.SURFACES, SOURCES, photo, lambda box: 0.02 if box[2] > 0.1 else 0.6)
    assert set(plan) == {s["id"] for s in mat.SURFACES}                      # every surface has an entry
    a = plan["urban_ashlar"]
    assert (a["decision"], a["how"], a["source"], a["source_name"]) == ("share", "direct", 4, "brick embankment wall"), a
    p = plan["urban_plain"]                                                  # shared in name, a few pixels in fact
    assert (p["decision"], p["how"]) == ("transfer", "reference") and p["patch_box"] is None and p["reference_box"], p
    assert p["agent_decision"] == "share" and "too few pixels" in p["note"] and p["tone_box"]      # its colour is still the wall's
    f = plan["urban_flagstones"]
    assert (f["decision"], f["how"]) == ("transfer", "reference") and f["reference_box"], f
    z = plan["urban_zinc"]                                                   # an unknown source, no patch: not a share
    assert (z["decision"], z["how"], z["source"]) == ("transfer", "photo", None), z
    c = plan["urban_cobbles"]                                                # a 900x30 strip is a reference: its look is taken, not its layout
    assert (c["decision"], c["how"]) == ("transfer", "reference") and c["reference_box"], c
    tiny = resolve([{"surface": "urban_cobbles", "decision": "transfer", "source": None, "patch_box": None,
                     "reference_box": frac((0, 790, 200, 8)), "material": "setts", "why": ""}], mat.SURFACES, SOURCES, photo)["urban_cobbles"]
    assert (tiny["how"], tiny["reference_box"]) == ("photo", None) and "too small" in tiny["note"], tiny   # 8 px: no surface
    assert plan["urban_asphalt"]["agent_decision"] is None                   # left out by the agent: listed, untouched
    print("PASS test_reply_becomes_assignments")
    return plan, photo


def test_textures_take_the_right_source():
    plan, photo = test_reply_becomes_assignments()
    calls = []

    def repaint(image, prompt, strength, seed, reference=None, reference_scale=None):
        calls.append((image.size, reference.size if reference is not None else None))
        return image

    styled = []

    def restyle(image, prompt, reference, seed, composed=False, tone=None, max_dl=100.0, whole=False):
        styled.append((reference.size, tone.size if tone is not None else None, whole))
        return Image.new("RGB", image.size, (10, 200, 10)) if reference.size == (600, 200) else None

    class Style:                      # the least of pipeline.urban.style.SourceStyle that apply_style reads
        painted = False

    from pipeline.urban import style as sty
    keep = (sty.condition, sty.restyle, sty.distance, sty.repaint_prompt, sty.edge_keep)
    sty.condition = lambda img, *a, **k: img
    sty.restyle = lambda img, *a, **k: img
    sty.distance = lambda *a, **k: None
    sty.repaint_prompt = lambda style, material: material
    sty.edge_keep = lambda new, base, *a, **k: new
    try:
        out = mat.build_textures(None, seed=1, style=Style(), repaint=repaint, materials=plan, photo=photo, log=lambda s: None,
                                 restyle=restyle)
    finally:
        sty.condition, sty.restyle, sty.distance, sty.repaint_prompt, sty.edge_keep = keep
    # the shared wall is the photograph's brick: red, and never handed to the repaint
    ashlar = np.asarray(out["urban_ashlar"].convert("RGB"), dtype=np.float32).reshape(-1, 3).mean(axis=0)
    assert ashlar[0] > 1.8 * ashlar[2] and ashlar[0] > 130, ashlar
    assert out["urban_bridge_stone"] is out["urban_ashlar"]
    quay = np.asarray(out["urban_quaywall"].convert("RGB"), dtype=np.float32).reshape(-1, 3).mean(axis=0)
    assert quay[0] > 1.8 * quay[2], quay                                      # the same brick, darker
    refs = [c[1] for c in calls]
    paving_px = (600, 200)
    assert paving_px in refs, refs                                            # the paving: restyled toward its reference crop
    assert photo.size not in refs, refs                                       # the whole photograph is never shown as a reference
    # the style reference redraws what has a reference (its result stands), and nothing that has none
    assert (paving_px, None, False) in styled, styled                         # a reference that shows a surface is the look
    assert (photo.size, None, True) in styled, styled                         # a strip is not: the photograph is
    flags = np.asarray(out["urban_flagstones"].convert("RGB"), dtype=np.float32).reshape(-1, 3).mean(axis=0)
    assert flags[1] > 150 and flags[0] < 60, flags
    assert None in refs, refs                                                 # no part of the photograph to refer to: shown nothing
    plain = np.asarray(out["urban_plain"].convert("RGB"), dtype=np.float32).reshape(-1, 3).mean(axis=0)
    assert np.abs(plain - np.array([90, 110, 80])).max() < 25, plain          # the far wall gave its colour (the style pass declined)
    # the wrapped shared texture tiles: its left and right columns agree
    a = np.asarray(out["urban_ashlar"].convert("RGB"), dtype=np.float32)
    assert np.abs(a[:, 0] - a[:, -1]).mean() < 40.0
    print("PASS test_textures_take_the_right_source")


def test_patch_classes():
    big, small, tiny = Image.new("RGB", (400, 300)), Image.new("RGB", (120, 60)), Image.new("RGB", (30, 12))
    assert share.classify(big, 0.01, 3.2)[0] == "direct"
    assert share.classify(big, 0.002, 3.2)[0] == "grown"       # sharp, but under a metre of wall
    assert share.classify(small, 0.02, 3.2)[0] == "grown"
    assert share.classify(tiny, 0.02, 3.2)[0] == "none"
    assert share.classify(big, 0.5, 3.2)[0] == "none"          # half a metre a pixel
    assert share.classify(None, None, 3.2)[0] == "none"
    laid = share.lay_out(small, 512, 0.02, 3.2)
    assert laid.size == (512, 512)
    print("PASS test_patch_classes")


if __name__ == "__main__":
    test_patch_classes()
    test_textures_take_the_right_source()
