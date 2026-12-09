"""CPU tests for pipeline/urban/variation.py and the texture pass's layout rules.
Run: python pipeline/urban/tests/test_variation.py"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.material_director.transfer import tone_to  # noqa: E402
from pipeline.urban import materials as mat  # noqa: E402
from pipeline.urban import variation as var  # noqa: E402


def test_layout_is_measured_and_kept():
    slabs = mat.slabs(None, seed=0, size=512)
    same = Image.fromarray(np.clip(np.asarray(slabs, np.float32) * [0.7, 0.75, 0.9] + 10, 0, 255).astype(np.uint8))   # recoloured
    other = mat.slabs(None, seed=5, size=512, rows=2, len_range=(0.4, 0.6))                                             # two slabs a side
    assert var.structure_agreement(slabs, same) > 0.8
    assert var.structure_agreement(slabs, other) < mat.MIN_STRUCTURE, var.structure_agreement(slabs, other)
    flat = Image.new("RGB", (512, 512), (120, 120, 120))
    assert var.structure_agreement(flat, other) == 1.0                    # a start with no layout agrees with anything
    # a redraw with another layout and another colour: the colour comes across, the layout does not
    blue = Image.fromarray(np.clip(np.asarray(other, np.float32) * [0.5, 0.7, 1.2], 0, 255).astype(np.uint8))
    locked = var.lock_structure(slabs, blue)
    assert var.structure_agreement(slabs, locked) > 0.8, var.structure_agreement(slabs, locked)
    m = np.asarray(locked, np.float32).reshape(-1, 3).mean(axis=0)
    assert m[2] > m[0] + 20, m
    print("PASS test_layout_is_measured_and_kept")


def test_atlas_breaks_the_repeat_and_still_wraps():
    tiles = [mat.slabs(None, seed=s, size=256) for s in (0, 0, 0)]
    # three variants of one layout, each with its own stain
    vs = []
    for k, t in enumerate(tiles):
        a = np.asarray(t, np.float32).copy()
        a[60 + 40 * k:110 + 40 * k, 40 + 50 * k:120 + 50 * k] *= 0.6
        vs.append(Image.fromarray(a.astype(np.uint8)))
    plain = Image.fromarray(np.tile(np.asarray(vs[0]), (4, 4, 1)))
    at = var.atlas(vs, n=4, cell=256, seed=3, tile_m=4.0)
    assert at.size == (1024, 1024)
    assert var.repeat_score(plain, 4) > 0.95 and var.repeat_score(at, 4) < 0.5, (var.repeat_score(plain, 4), var.repeat_score(at, 4))
    a = np.asarray(at, np.float32)
    # the atlas wraps onto itself: its edges differ no more than neighbouring lines inside it do (a joint at most)
    assert np.abs(a[:, 0] - a[:, -1]).mean() <= 1.2 * np.abs(a[:, 1:] - a[:, :-1]).mean(axis=(0, 2)).max()
    assert np.abs(a[0] - a[-1]).mean() <= 1.2 * np.abs(a[1:] - a[:-1]).mean(axis=(1, 2)).max()
    # a texture that runs once across (a road) is laid out along u only
    road = var.atlas([Image.new("RGB", (128, 300), (90, 90, 92))], n=4, cell=128, wrap=(True, False), blocks=False)
    assert road.size == (512, 300), road.size
    one = var.atlas([vs[0]], n=4, cell=256, seed=3)                        # one variant: mirrored cells
    assert var.repeat_score(one, 4) < 0.9
    print("PASS test_atlas_breaks_the_repeat_and_still_wraps")


def test_colour_sources():
    river = Image.new("RGB", (300, 25), (70, 120, 170))                     # a bridge seen over water: mostly water
    px = river.load()
    for x in range(40):
        for y in range(25):
            px[x, y] = (190, 180, 160)
    assert mat.tone_source(river) is None
    wall = Image.new("RGB", (300, 20), (95, 98, 104))                       # a shaded stone strip
    src = mat.tone_source(wall)
    assert src is not None and not mat.shows_surface(wall)
    cream = Image.new("RGB", (64, 64), (225, 215, 190))
    moved = np.asarray(tone_to(cream, src, 25.0, 0.5), np.float32).reshape(-1, 3).mean(axis=0)
    assert 140 < moved.mean() < 215 and moved[0] > moved[2], moved          # darker, not black; still warm, not blue
    print("PASS test_colour_sources")


def test_facade_repeats_differ():
    f = mat.facade_column(0, 5, px_per_m=40, seed=0, repeats=2)
    w = f.width // 2
    a, b = np.asarray(f.crop((0, 0, w, f.height)), np.float32), np.asarray(f.crop((w, 0, 2 * w, f.height)), np.float32)
    assert f.width == 2 * mat.facade_column(0, 5, px_per_m=40, seed=0).width and np.abs(a - b).mean() > 1.0
    print("PASS test_facade_repeats_differ")


if __name__ == "__main__":
    test_layout_is_measured_and_kept()
    test_atlas_breaks_the_repeat_and_still_wraps()
    test_colour_sources()
    test_facade_repeats_differ()
