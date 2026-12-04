"""Graph Build's invariants on synthetic cases. Run: python pipeline/scene_graph/tests/test_photo_invariants.py"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import photo_invariants as pi  # noqa: E402

W, H = 1500, 1000
FX = FY = (W / 2) / math.tan(math.radians(49.3 / 2))
CAM = dict(R=np.eye(3), t=np.array([0.0, 13.5, 0.0]), fx=FX, fy=FY, px=W / 2, py=H / 2, width=W, height=H)


def box(lo, hi, scale, pos):
    return pi.screen_box(pts=pi.corners(lo, hi, [scale] * 3, 0.0, pos), **CAM)


def test_eiffel_card_moved_past_the_far_clip():
    # A 48 x 153 m card 438 m away in a scene whose far clip is 461 m, moved to the reviewer's 1500 m.
    lo, hi = [-24, 0, -1.5], [24, 153, 1.5]
    before = box(lo, hi, 1.0, [27.6, -13.0, 437.0])
    after = box(lo, hi, 1.0, [94.5, -13.0, 1497.0])
    ok, why, nums = pi.verdict(before, after, None, 1500.0, pi.far_limit(460.85))
    assert not ok and "past" in why, (ok, why)
    # and it is a card: never touched in the first place
    assert pi.is_frozen({"mesh": "landmark_card_6", "name": "Eiffel Tower"})
    assert pi.is_frozen({"mesh": "graph_card_boat_barge"}) and pi.is_frozen({"name": "far_field"})
    assert not pi.is_frozen({"mesh": "category_mesh_rock_1", "name": "rock"})
    # even inside a generous far clip the move changes its picture
    ok, why, nums = pi.verdict(before, after, None, 1500.0, 5000.0)
    assert not ok and nums["iou_with_before"] < 0.2, (ok, nums)


def test_sea_stack_doubled_and_pushed_back():
    # 15 m tall at 65 m, scaled x2 and moved to 100 m: it looks 1.3x as tall. Rejected.
    lo, hi = [-12, 0, -8], [12, 15, 8]
    eye = CAM["t"]
    pos = np.array([3.7, -1.9 + 0.0, 65.0])
    before = box(lo, hi, 1.0, pos)
    after = box(lo, hi, 2.0, [5.8, -1.9, 100.0])
    ok, why, nums = pi.verdict(before, after, None, 100.0, 400.0)
    assert not ok and nums["iou_with_before"] < pi.IOU_MIN, (ok, nums)
    # The same reviewer's height taken along the viewing ray: twice as tall, twice as far, same picture.
    p2, s2 = pi.slide(eye, pos, [1, 1, 1], 2.0)
    slid = box(lo, hi, float(s2[0]), p2)
    ok, why, nums = pi.verdict(before, slid, None, float(np.hypot(p2[0], p2[2])), 400.0)
    assert ok and nums["iou_with_before"] > 0.999, (ok, nums)
    assert abs(np.hypot(p2[0], p2[2]) - 2 * np.hypot(pos[0], pos[2])) < 1e-6


def test_outside_the_photograph_is_free_and_detection_gain_counts():
    lo, hi = [-1, 0, -1], [1, 2, 1]
    behind = box(lo, hi, 1.0, [0.0, 0.0, -30.0])
    assert behind is None
    ok, why, _ = pi.verdict(behind, behind, None, 30.0, 400.0)
    assert ok and "outside" in why
    side = box(lo, hi, 1.0, [200.0, 0.0, 20.0])            # in front, far off to the side: not in frame
    assert not pi.in_frame(side)
    # a thing hanging 6 m over the ground at 40 m set down: it moves in the picture, towards its detection
    before = box(lo, hi, 1.0, [0.0, 6.0, 40.0])
    after = box(lo, hi, 1.0, [0.0, 0.0, 40.0])
    ok, why, nums = pi.verdict(before, after, after, 40.0, 400.0)
    assert ok and "detection" in why, (ok, why, nums)
    ok, why, nums = pi.verdict(before, after, before, 40.0, 400.0)
    assert not ok


def test_photo_projected_objects_are_frozen():
    # a skyline wall and a house of a row carry the photograph by projection: never moved
    assert pi.is_frozen({"name": "skyline behind Painted Ladies row", "mesh": "structure_painted_ladies_row_skyline"})
    assert pi.is_frozen({"name": "Painted Ladies row: house 3", "mesh": "structure_painted_ladies_row_3", "unlit": True})
    assert not pi.is_frozen({"name": "bench", "mesh": "category_mesh_bench_0"})
    # a house of a row that is a generated model (lit, not unlit) still belongs to its row
    assert pi.is_frozen({"name": "Painted Ladies row: house 3", "mesh": "structure_painted_ladies_row_3"})
    assert not pi.is_frozen({"name": "Pullman hotel block", "mesh": "structure_pullman_hotel_block"})


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
