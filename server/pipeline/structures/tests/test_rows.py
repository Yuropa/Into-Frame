"""A row's houses as generated models. Run: python pipeline/structures/tests/test_rows.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))


def test_row_house_model_fits_its_slot():
    import numpy as np
    import trimesh
    from pipeline.structures import rows as R
    box = trimesh.creation.box(extents=[2.0, 1.0, 1.0])            # squat: twice as wide as tall
    info = {"centre": [10.0, 100.0], "along": [1.0, 0.0], "width_m": 8.0, "height_m": 12.0, "base_y": -3.0}
    m, fit = R.fit_model(box, np.array([0.0, 0.0, 1.0]), info)
    lo, hi = m.bounds
    assert abs(lo[1] + 3.0) < 1e-6 and abs((hi[1] - lo[1]) - 12.0) < 1e-6      # foot on the base, roof at the roofline
    assert abs(lo[2] - 100.0) < 1e-6                                           # front on the facade line
    assert abs((lo[0] + hi[0]) / 2 - 10.0) < 1e-6 and fit["taller"] == 1.25 and fit["narrower"] == 0.8


def test_review_boxes_become_the_rows_houses():
    import numpy as np
    from types import SimpleNamespace
    from pipeline.structures import rows as R
    read = SimpleNamespace(cols=np.arange(0, 1000), houses=[(0, 300), (300, 650), (650, 1000)])
    got = R.houses_from_boxes(read, [[0.02, 0.4, 0.31, 0.8], [0.30, 0.4, 0.60, 0.8]], 1000)
    assert [(a, b, bool(x)) for a, b, x in got] == [(20, 305, True), (305, 600, True), (650, 1000, False)]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("PASS", name)
