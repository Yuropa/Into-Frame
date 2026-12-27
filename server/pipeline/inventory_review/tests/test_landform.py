"""Plain-script test: the review's terrain rule applied to its missing items and to rocks seen only past the photograph.

    python pipeline/inventory_review/tests/test_landform.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from pipeline.inventory_review.inventory_review import InventoryReviewStage, _missing_landform  # noqa: E402

FAILS = 0


def check(name, ok):
    global FAILS
    print(("ok   " if ok else "FAIL ") + name)
    FAILS += 0 if ok else 1


def m(name, box, **kw):
    return {"name": name, "category": "rock", "photo_box": box, **kw}


check("a rock the frame's left edge cuts is ground", bool(_missing_landform(m("big rock", [0.0, 0.36, 0.47, 0.22]), "rock", (0.0, 0.36, 0.47, 0.22))))
check("a rock the right edge cuts is ground", bool(_missing_landform(m("rock", [0.7, 0.4, 0.3, 0.2]), "rock", (0.7, 0.4, 0.3, 0.2))))
check("a rock named as a shelf is ground", bool(_missing_landform(m("rock shelf", [0.05, 0.69, 0.33, 0.15]), "rock", (0.05, 0.69, 0.33, 0.15))))
check("the reviewer's landform flag is ground", bool(_missing_landform(m("stack", [0.4, 0.4, 0.1, 0.1], landform=True), "rock", (0.4, 0.4, 0.1, 0.1))))
check("a small freestanding sea rock is recovered", not _missing_landform(m("small sea rock", [0.385, 0.51, 0.075, 0.075], why="below the cliff"), "rock", (0.385, 0.51, 0.075, 0.075)))
check("a person at the edge is recovered", not _missing_landform({"name": "person"}, "person", (0.0, 0.8, 0.02, 0.05)))


class _Pano:
    height = 2048


class _Ctx:
    def __init__(self, objs):
        self.o = objs

    def input_panorama(self, _k):
        return _Pano()

    def input_object(self, k):
        return self.o.get(k)

    def add_object(self, k, v):
        self.o[k] = v


ctx = _Ctx({"metadata_0": {"class": "rock", "box": [2442, 980, 530, 256], "photo_box": None, "name": "cliff past the frame"},
            "metadata_1": {"class": "rock", "box": [100, 900, 40, 30], "photo_box": None, "name": "pebble"},
            "metadata_2": {"class": "rock", "box": [1938, 1000, 268, 190], "photo_box": [0.4, 0.4, 0.2, 0.2], "name": "sea stack"}})
stage = InventoryReviewStage.__new__(InventoryReviewStage)
out = stage._unseen_landforms(ctx, 3, 8.0)
check("a large rock seen only past the photograph becomes terrain", ctx.o["metadata_0"]["class"] == "indeterminate"
      and ctx.o["metadata_0"]["review"]["decision"] == "terrain" and len(out) == 1)
check("a small unseen rock stays", ctx.o["metadata_1"]["class"] == "rock")
check("a rock in the photograph stays", ctx.o["metadata_2"]["class"] == "rock")
print(f"{FAILS} FAIL")
sys.exit(1 if FAILS else 0)
