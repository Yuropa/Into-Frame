"""Plain-script tests: the seam helpers (util.captured_cone repair_sky_lines,
terrain.far_field_backdrop.defringe, terrain.water_photo._object_marks)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np
from PIL import Image
from util.captured_cone import repair_sky_lines


def test_repair_line():
    g = np.tile(np.linspace(80, 160, 400)[:, None, None], (1, 800, 3)).astype(np.float32)
    g[200, 100:700] += 12                             # a thin bright line over most of the width
    img = Image.fromarray(g.clip(0, 255).astype(np.uint8))
    out, rows = repair_sky_lines(img)
    o = np.asarray(out).astype(float)
    assert rows >= 1 and abs(o[200, 400, 0] - 0.5 * (o[198, 400, 0] + o[202, 400, 0])) <= 2
    clean, rows2 = repair_sky_lines(Image.fromarray(np.tile(np.linspace(80, 160, 400)[:, None, None], (1, 800, 3)).astype(np.uint8)))
    assert rows2 == 0, "nothing to repair in a plain gradient"


def test_defringe():
    from pipeline.terrain.far_field_backdrop import defringe
    rgb = np.zeros((40, 40, 3), np.uint8); rgb[:] = 200       # pale sky everywhere
    rgb[10:30, 10:30] = 50                                    # the dark ridge
    alpha = np.zeros((40, 40), np.float32); alpha[8:32, 8:32] = 1.0; alpha[7, :] = 0.5
    out, rim = defringe(rgb, alpha, grow=3, erode=2)
    assert rim[8, 15] and rim[7, 15] and not rim[20, 20]
    assert abs(int(out[8, 15, 0]) - 50) <= 2 and abs(int(out[7, 15, 0]) - 50) <= 2, "the rim takes the ridge's colour, not the sky's"
    assert out[20, 20, 0] == 50 and out[0, 0, 0] == 200


def test_object_marks():
    from pipeline.terrain.water_photo import _object_marks
    H, W = 200, 400
    rgb = np.full((H, W, 3), 100.0, np.float32)
    water = np.ones((H, W), bool)
    gap = np.zeros((H, W), bool); gap[80:100, 150:200] = True          # the object taken out
    rgb[100:130, 150:200] = 40.0                                        # its shadow below it
    rgb[20:30, 20:40] = 40.0                                            # a dark patch nowhere near it
    target = np.full((H, 3), 100.0, np.float32); amp = np.full((H, 3), 4.0, np.float32)
    m = _object_marks(rgb, water, gap, target, amp, W)
    assert m[110, 170] and not m[25, 30] and not m[90, 170]


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("ok", n)
