"""Terrain plan: still water is the photographed body, level with its near shore.

    cd server && CUDA_VISIBLE_DEVICES="" python pipeline/region_map/tests/test_terrain_plan.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pipeline.panorama_segmentation.panorama_region_result import RegionType  # noqa: E402
from pipeline.region_map.terrain_plan import PlanConfig, build_plan  # noqa: E402


def _pond_scene(res=512, grid_m=200.0):
    """A lawn falling 15% from the viewer to a pond 20-44 m ahead, 22 m wide, measured
    0.8 m deeper in its middle than at its shore; flat ground beyond."""
    cell = grid_m / res
    axis = (np.arange(res) + 0.5) * cell - grid_m / 2.0
    X, Z = np.meshgrid(axis, axis)
    region = np.full((res, res), int(RegionType.VEGETATION), np.uint8)
    pond = (np.abs(X - 3.0) <= 11.0) & (Z >= 20.0) & (Z <= 44.0)
    region[pond] = int(RegionType.WATER)
    R = np.hypot(X, Z)
    elev = (-1.6 - 0.15 * np.minimum(R, 20.0)).astype(np.float32)          # -4.6 m at the shore
    elev[pond] = -4.7 - 0.8 * np.sin(np.pi * (Z[pond] - 20.0) / 24.0)
    type_map = np.full((256, 512), int(RegionType.VEGETATION), np.uint8)
    type_map[:128] = int(RegionType.SKY)
    depth = np.full((256, 512), 30.0, np.float32)
    return region, elev, type_map, depth, grid_m, pond


def test_a_pond_is_not_a_channel():
    region, elev, type_map, depth, grid_m, pond = _pond_scene()
    logs = []
    out, new_elev, plan = build_plan(region, elev, type_map, depth, 60.0, 1.6, grid_m,
                                     PlanConfig(water_kind_hint="pond"), logs.append)
    assert plan.kind == "lake" and plan.channel is None, logs
    water = out == int(RegionType.WATER)
    # the photographed body and nothing more: none under or behind the viewer
    assert abs(int(water.sum()) - int(pond.sum())) <= 0.05 * pond.sum(), (int(water.sum()), int(pond.sum()))
    res = out.shape[0]
    assert not water[: res // 2 + 10].any()
    # level with the foot of the near bank (-4.6 m), not the body's own deeper median
    assert -4.85 <= plan.water_y <= -4.55, plan.water_y
    assert np.allclose(new_elev[water], plan.water_y)


def test_without_the_plan_the_fit_stands():
    region, elev, type_map, depth, grid_m, _ = _pond_scene()
    _, _, plan = build_plan(region, elev, type_map, depth, 60.0, 1.6, grid_m, PlanConfig(), lambda m: None)
    assert plan.kind == "river"      # the along-view fit's reading, unchanged when nothing says pond


if __name__ == "__main__":
    test_a_pond_is_not_a_channel()
    test_without_the_plan_the_fit_stands()
    print("ok")
