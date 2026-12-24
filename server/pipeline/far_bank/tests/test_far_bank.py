"""Plain checks of pipeline/far_bank/relief.py (no GPU, no pipeline run).

    ~/miniconda3/envs/frame/bin/python server/pipeline/far_bank/tests/test_far_bank.py
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from pipeline.far_bank import relief as rl  # noqa: E402
from pipeline.scene_continuity.anchor import Rays  # noqa: E402


def camera(w=300, h=200, f=260.0, yaw=0.0, y=1.5):
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])               # columns right, up, forward
    return rl.Camera(R, np.array([0.0, y, 0.0]), f, f, w / 2, h / 2, w, h)


def test_camera_round_trip():
    cam = camera(yaw=20.0)
    i, j = np.mgrid[0:cam.h:17, 0:cam.w:23]
    P = cam.world(i, j, np.full(i.shape, 80.0))
    r, c, z = cam.project(P)
    assert np.allclose(r, i, atol=1e-6) and np.allclose(c, j, atol=1e-6) and np.allclose(z, 80.0)


def test_picture_round_trip():
    rays = Rays(70.0, 48.0, 2.0, 1.5)
    fr = rl.Frame((3.0, 1.5, -2.0), 12.0)
    x, y = np.meshgrid(np.linspace(0.05, 0.95, 7), np.linspace(0.05, 0.95, 5))
    d = rl.photo_dirs(x, y, fr, rays)
    P = fr.cam + d * 120.0
    x2, y2 = rl.picture_of(P, fr, rays)
    assert np.allclose(x, x2, atol=1e-9) and np.allclose(y, y2, atol=1e-9)


def test_column_close():
    m = np.zeros((20, 3), bool)
    m[2, 0] = m[6, 0] = True        # gap of 3
    m[2, 1] = m[12, 1] = True       # gap of 9
    m[5, 2] = True                  # alone
    out = rl.column_close(m, 4)
    assert out[2:7, 0].all() and not out[7:, 0].any()
    assert out[:, 1].sum() == 2
    assert out[:, 2].sum() == 1


def test_is_fill():
    assert rl.is_fill("tree", 40, 15.0)
    assert rl.is_fill("wall", 200, 4.0)
    assert not rl.is_fill("tree", 1, 15.0)                 # a tree that stands apart, modelled after the photograph
    assert not rl.is_fill("boat", 6, 4.0)
    assert not rl.is_fill("landmark card", 9, 300.0)
    assert not rl.is_fill("flower", 500, 3.0)
    assert not rl.is_fill("bollard", 60, 0.9)


def test_band_and_mesh():
    H, W = 200, 300
    depth = np.zeros((H, W), np.float32)
    fill = np.zeros((H, W), bool)
    kept = np.zeros((H, W), bool)
    for c in range(20, 280, 30):                 # lollipop crowns over a wall
        yy, xx = np.ogrid[:H, :W]
        fill |= (yy - 90) ** 2 + (xx - c) ** 2 < 12 ** 2
    fill[100:115, 10:290] = True                 # the wall
    depth[fill] = 120.0
    kept[104:118, 120:170] = True                # a moored boat before the wall
    depth[kept] = 110.0
    kept[20:60, 140:150] = True                  # a far landmark over the band
    depth[20:60, 140:150] = 400.0
    leaf = np.zeros((H, W), bool)
    leaf[70:100, 10:290] = True                  # the photograph's canopy, taller and denser
    sky = np.zeros((H, W), bool)
    sky[:70] = True
    sky[20:60, 140:150] = False
    b = rl.band(fill, kept, depth, leaf, sky, near_m=50.0, min_px=10)
    R = b["region"]
    assert R[75:100, 20:280].mean() > 0.95, "the canopy between and over the built crowns is in the band"
    assert not R[20:60, 140:150].any(), "a far kept model is not"
    assert not R[:65].any(), "nor the sky"
    assert b["front"][105:113, 125:165].all(), "the boat's place is, as painted over"
    assert np.allclose(b["zb"][R].mean(), 120.0, atol=3.0)
    cam = camera(W, H)
    V, F, I, J = rl.grid_mesh(cam, R, np.where(R, 118.0, 118.0), step=4)
    assert len(V) > 100 and len(F) > 100 and F.max() < len(V)
    r, c, z = cam.project(V)
    assert np.allclose(z, 118.0) and np.allclose(r, I) and np.allclose(c, J)


def test_grid_mesh_tears_at_steps():
    cam = camera(60, 40)
    R = np.ones((40, 60), bool)
    z = np.where(np.arange(60)[None] < 30, 100.0, 150.0) * np.ones((40, 1))
    V, F, I, J = rl.grid_mesh(cam, R, z, step=4)
    zf = np.asarray(cam.project(V)[2])[F]
    assert (zf.max(1) <= zf.min(1) * 1.08 + 1e-9).all()


def test_crowns():
    H, W = 80, 200
    leaf = np.zeros((H, W), bool)
    yy, xx = np.ogrid[:H, :W]
    for c in (40, 100, 160):
        leaf |= (yy - 40) ** 2 + (xx - c) ** 2 < 25 ** 2
    lum = np.where(leaf, 0.6, 0.2)
    region = np.ones((H, W), bool)
    zb = np.full((H, W), 100.0)
    fx = 500.0                                   # 0.2 m a pixel at 100 m
    b = rl.crowns(leaf, lum, region, zb, fx, 3.0)
    assert b[40, 100] > 2.5 and b[40, 100] <= 3.0 + 1e-6
    assert b[5, 5] < 0.05
    assert b[40, 100] > b[40, 125]


def test_crown_radius():
    t = 50 + 8 * np.abs(np.sin(np.arange(400) * math.pi / 20))   # a crown every 20 columns
    r = rl.crown_radius_m(t, 100.0, 1000.0)
    assert abs(r - 1.5) < 1e-6 or 0.9 < r / (0.5 * 20 * 100 / 1000) < 1.1


def test_sky_of_photo():
    H, W = 60, 80
    p = np.zeros((H, W, 3), np.float32)
    p[:] = [0.55, 0.7, 0.95]                     # sky
    p[30:] = [0.3, 0.5, 0.15]                    # leaves
    p[27:30, 20:40] = [0.56, 0.71, 0.94]         # sky the coarse mask calls ground
    coarse = np.zeros((H, W), bool)
    coarse[:27] = True
    s = rl.sky_of_photo(p, coarse)
    assert s[:25].all() and s[27:30, 20:40].all() and not s[31:].any()


def test_uv_raster():
    uv = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    att = np.array([[0.0], [10.0], [0.0]])
    out, have = rl.uv_raster(uv, np.array([[0, 1, 2]]), att, (12, 12))
    assert have[2, 2] and not have[11, 11]
    assert abs(out[2, 5, 0] - 5.0) < 1e-4


def test_instance_box():
    cam = camera()
    M = np.eye(4)
    M[:3, 3] = [0.0, 0.0, 100.0]
    box = rl.instance_box(cam, M, np.array([[-5, 0, -5], [5, 10, 5]]))
    ra, rb, ca, cb, zm = box
    assert ca < cam.cx < cb and ra < cam.cy and abs(zm - 100.0) < 1e-6
    M[:3, 3] = [0.0, 0.0, -50.0]
    assert rl.instance_box(cam, M, np.array([[-5, 0, -5], [5, 10, 5]])) is None


def test_behind_front():
    z = np.full((20, 20), 70.0)
    front = np.zeros((20, 20), bool)
    front[8:12, 8:12] = True
    depth = np.where(front, 75.0, 0.0)
    out = rl.behind_front(z, front, depth)
    assert (out[8:12, 8:12] >= 77.0).all() and out[0, 0] == 70.0


def test_under_crowns():
    h, w = 100, 200
    region = np.zeros((h, w), bool); region[20:80, :] = True
    leaf = np.zeros((h, w), bool); leaf[50:80, :100] = True      # trees on the left, a wall on the right
    u = rl.under_crowns(region, leaf, 0.03, 0.0)
    assert not u[30, 20] and u[55, 20]                           # above the crowns: dropped; among them: kept
    assert u[25, 190]                                            # no leaves near: the band stays whole


def test_edge_fade():
    yy, xx = np.mgrid[0:60, 0:400]
    d = rl.edge_fade(xx, 400, 0.1)
    assert not d[:, 60:340].any()
    assert d[:, :3].mean() > 0.8 and d[:, -3:].mean() > 0.8
    assert 0.2 < d[:, 15:25].mean() < 0.8


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("ok  ", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                print("FAIL", name, type(e).__name__, e)
    sys.exit(1 if fails else 0)
