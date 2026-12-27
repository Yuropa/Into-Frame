"""Green ground typed as terrain carries grass; grey terrain does not."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np

from pipeline.grass_cover.grass_area import grass_area_mask
from pipeline.panorama_segmentation.panorama_region_result import RegionType


def _setup():
    n, ph, pw = 128, 64, 128
    tm = np.full((ph, pw), int(RegionType.TERRAIN), np.int16)
    rgb = np.zeros((ph, pw, 3), np.uint8)
    rgb[:, :64] = (140, 140, 50)        # moss
    rgb[:, 64:] = (120, 120, 120)       # bare rock
    ax = (np.arange(n) + 0.5) / n
    U, V = np.meshgrid(ax, np.linspace(0.05, 0.45, n))
    return U, V, tm, rgb, np.ones((n, n), bool)


def test_green_terrain_is_grass():
    U, V, tm, rgb, s = _setup()
    st = {}
    m = grass_area_mask(U, V, tm, s, max_radius_m=100, grid_size_meters=100, panorama_rgb=rgb, stats=st,
                        min_component_cells=1, close_radius_cells=1)
    assert st["green_terrain_cells"] > 0
    assert m[U < 0.45].mean() > 0.99 and m[U > 0.55].mean() < 0.01
    assert st["front"]["grass_typed_m2"] > 0


def test_off():
    U, V, tm, rgb, s = _setup()
    m = grass_area_mask(U, V, tm, s, max_radius_m=100, grid_size_meters=100, panorama_rgb=rgb,
                        min_component_cells=1, close_radius_cells=1, green_terrain_greenness=np.inf)
    assert not m.any()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok", name)
