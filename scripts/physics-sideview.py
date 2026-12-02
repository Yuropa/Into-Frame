#!/usr/bin/env python
"""A side view of plants in the simulated wind, without Unity: a gust front crossing a row of
trees (top) and a strip of meadow with flowers and grass (bottom).

    scripts/physics-sideview.py [--wind 5] [--gust 0.6] [--seconds 24] [--gain 1] [--out DIR]

The plants are real models and their fitted sway slices from two bundles (a Paris tree; Mount
Rainier's flowers and grass kind), stood in a row along the wind and moved by
server/physics/plant.py: the trunk mode, the crown (boughs) and the leaves' flutter, the
same three levels PhysicsCommon.hlsl evaluates per vertex in Unity. Drawn at true scale;
--gain multiplies every displacement (the numbers in the json are always the true ones).
Writes <out>/sideview_<wind>ms.mp4 and .json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from physics.wind import WindParams, WindField   # noqa: E402
from physics import plant                        # noqa: E402
from physics import bundle as pb                 # noqa: E402

BUNDLES = ROOT / "scratch/phys/bundles"


def _model(bundle: Path, key: str, height_m: float, n: int = 5000, seed: int = 0):
    """A model's surface points, base at the origin, scaled to height_m, and their colour by level."""
    man = json.loads((bundle / "manifest.json").read_text())
    g = pb.Glb(bundle / man["models"][key])
    lo, hi = g.bounds()
    P = g.surface_points(max(float(hi[1] - lo[1]) / 60.0, 1e-4), cap=60000)
    low = P[P[:, 1] < lo[1] + 0.12 * (hi[1] - lo[1])]
    ax = np.median(low[:, [0, 2]], axis=0) if len(low) > 4 else np.median(P[:, [0, 2]], axis=0)
    P = (P - np.array([ax[0], lo[1], ax[1]])) * (height_m / max(float(hi[1] - lo[1]), 1e-9))
    rng = np.random.default_rng(seed)
    if len(P) > n:
        P = P[rng.choice(len(P), n, replace=False)]
    return P


def _blades(n_tufts: int, span: tuple, height: float, seed: int = 3):
    """Grass as the bundle grows it (FORMAT.md grass.bin): blades leaning out of their tuft."""
    rng = np.random.default_rng(seed)
    pts, root, tall = [], [], []
    for _ in range(n_tufts):
        x0 = rng.uniform(*span)
        for _ in range(4):
            a = rng.uniform(0, 2 * np.pi)
            bh = rng.uniform(0.6, 1.0) * height
            lean = rng.uniform(0.1, 0.45) * height
            for t in np.linspace(0.0, 1.0, 7):
                pts.append([x0 + np.cos(a) * lean * t * t, t * bh, np.sin(a) * lean * t * t])
                root.append([x0, 0.0, 0.0]); tall.append(bh)
    return np.array(pts), np.array(root), np.array(tall)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--wind", type=float, default=5.0, help="base wind speed, m/s at 10 m")
    ap.add_argument("--gust", type=float, default=0.6)
    ap.add_argument("--seconds", type=float, default=24.0)
    ap.add_argument("--gain", type=float, default=1.0, help="draw displacements this many times larger")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--out", default=str(ROOT / "scratch/phys/preview/dyn3"))
    ap.add_argument("--tree", default="paris:category_mesh_tree_1")
    ap.add_argument("--flowers", default="mount-rainier:category_mesh_flower_3,mount-rainier:category_mesh_flower_0,mount-rainier:category_mesh_flower_4")
    ap.add_argument("--grass", default="mount-rainier:grass_field")
    ap.add_argument("--grass-height", type=float, default=0.3)
    a = ap.parse_args()
    import av
    from PIL import Image, ImageDraw

    def slice_of(ref):
        slug, key = ref.split(":")
        phys = json.loads((BUNDLES / slug / "physics.json").read_text())
        s = next(dict(x) for x in phys["sway"]["slices"] if x["key"] == key)
        return BUNDLES / slug, key, s

    tb, tkey, tsl = slice_of(a.tree)
    fl = [slice_of(r) for r in a.flowers.split(",")]
    gb, gkey, gsl = slice_of(a.grass)
    gsl["heightM"] = a.grass_height                  # the kind's entry carries no height: each blade has its own
    gsl["flutterAmpM"] = 0.02 * a.grass_height
    slices = [tsl] + [s for _, _, s in fl] + [gsl]

    wp = WindParams(n=64, size_m=128.0, origin=(-64.0, -64.0), dir=(1.0, 0.0), speed_ms=a.wind, gustiness=a.gust, turn_rad=0.1)
    wind = WindField(wp)
    resp = plant.PlantResponse(wind, slices)

    tree_pts = _model(tb, tkey, tsl["heightM"], 7000)
    tree_x = [-26.0, -13.0, 0.0, 13.0, 26.0]
    c0 = tsl.get("crownBase", 0.35)
    f = tree_pts[:, 1] / tsl["heightM"]
    r = np.hypot(tree_pts[:, 0], tree_pts[:, 2]) / max(tsl.get("crownRadiusM", 1.0), 1e-3)
    in_crown = (f > c0 + 0.05) & (r > 0.12)
    tree_col = np.where(in_crown[:, None], np.array([70, 150, 80]) + (60 * np.clip(r, 0, 1))[:, None] * np.array([0.6, 1.0, 0.3]), np.array([120, 90, 60.0]))
    rng = np.random.default_rng(5)
    flowers = []
    for i, x in enumerate(np.sort(rng.uniform(-5.6, 5.6, 26))):
        b, key, s = fl[i % len(fl)]
        P = _model(b, key, s["heightM"], 500, seed=i)
        hue = [(235, 90, 110), (250, 210, 90), (150, 120, 235)][i % 3]
        col = np.where((P[:, 1] / s["heightM"] > 0.6)[:, None], np.array(hue, float), np.array([90, 160, 80.0]))
        flowers.append((x, 1 + i % len(fl), P, col))
    gP, gR, gT = _blades(260, (-6.0, 6.0), a.grass_height)

    W, H1, H2, TOP = 1280, 400, 250, 46
    Hh = TOP + H1 + 54 + H2 + 8
    s1 = W / 64.0                                     # px per m, trees: 64 m across
    s2 = W / 12.0                                     # px per m, meadow: 12 m across
    y1 = TOP + H1 - 14                                # ground lines
    y2 = TOP + H1 + 54 + H2 - 30
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = f"sideview_{a.wind:g}ms" + (f"_x{a.gain:g}" if a.gain != 1 else "")
    oc = av.open(str(out / f"{name}.mp4"), "w")
    st = oc.add_stream("libx264", rate=a.fps)
    st.width, st.height, st.pix_fmt = W, Hh + Hh % 2, "yuv420p"
    st.options = {"crf": "20", "preset": "medium"}
    wind.run(6.0)
    wsub = max(1, int(round((1.0 / a.fps) / wp.dt)))
    log = {"wind_ms": a.wind, "gustiness": a.gust, "tree": {k: tsl.get(k) for k in ("key", "heightM", "freqHz", "ampRad", "windMs", "crownFreqHz", "crownAmpRad", "crownLenM", "flutterAmpM", "flutterHz")},
           "frames": []}
    mid = len(tree_x) // 2
    tip_i = int(np.argmax(tree_pts[:, 1]))
    end_i = int(np.argmax(np.where(f > c0 + 0.2, np.abs(tree_pts[:, 0]), 0)))

    def splat(buf, px, py, col):
        ok = (px >= 0) & (px < W - 1) & (py >= 0) & (py < buf.shape[0] - 1)
        px, py, col = px[ok].astype(int), py[ok].astype(int), col[ok]
        for dx, dy in ((0, 0), (1, 0), (0, 1)):
            buf[py + dy, px + dx] = col

    for fi in range(int(a.seconds * a.fps)):
        for _ in range(wsub):
            wind.step(); resp.step()
        t = wind.t
        buf = np.zeros((Hh + Hh % 2, W, 3), np.float32)
        buf[:] = (18, 20, 24)
        buf[y1:y1 + 2] = (70, 62, 50); buf[y2:y2 + 2] = (70, 62, 50)
        rec = {}
        for ti, x in enumerate(tree_x):
            P = tree_pts + np.array([x, 0.0, 0.0])
            o = plant.vertex_offset(resp, 0, (x, 0.0, 0.0), P, t)
            Q = P + a.gain * o["offset"]
            splat(buf, (Q[:, 0] + 32.0) * s1, y1 - Q[:, 1] * s1, tree_col)
            if ti == mid:
                rec = {"trunk_tip_m": float(np.hypot(*o["trunk"][tip_i])), "bough_end_m": float(np.hypot(*o["crown"][end_i])),
                       "leaf_flutter_m": float(np.hypot(*o["flutter"][end_i])), "wind_ms": float(np.hypot(*wind.sample_ref(x, 0.0)))}
        ftip = []
        for x, si, P0, col in flowers:
            P = P0 + np.array([x, 0.0, 0.0])
            o = plant.vertex_offset(resp, si, (x, 0.0, 0.0), P, t)
            Q = P + a.gain * o["offset"]
            splat(buf, (Q[:, 0] + 6.0) * s2, y2 - Q[:, 1] * s2, col)
            ftip.append(float(np.abs(o["offset"][np.argmax(P0[:, 1]), 0])))
        # grass: every blade about its own root, with its own height (FORMAT.md)
        gi = len(slices) - 1
        gx = gP.copy()
        lean_x, lean_z = resp.sample(gi, gR[:, 0], gR[:, 2])
        ff = np.clip(gP[:, 1] / gT, 0.0, 1.5)
        own = 0.8 + 0.4 * (np.modf(np.sin(gR[:, 0] * 12.9898) * 43758.5453)[0] % 1.0)
        gx[:, 0] += a.gain * lean_x * own * ff * ff * gT
        gx[:, 1] -= 0.5 * (lean_x * own * ff * ff * gT) ** 2 / np.maximum(gP[:, 1], 0.05)
        splat(buf, (gx[:, 0] + 6.0) * s2, y2 - gx[:, 1] * s2, np.tile(np.array([[110, 170, 70.0]]), (len(gx), 1)) * (0.6 + 0.5 * ff)[:, None])
        rec["flower_tip_m"] = float(np.mean(ftip)); rec["grass_lean_rad"] = float(np.mean(np.abs(lean_x)))
        frame = Image.fromarray(np.clip(buf, 0, 255).astype(np.uint8))
        d = ImageDraw.Draw(frame)
        # the wind along each strip, as a curve over it
        for (x0, x1, sc, yb, hh) in ((-32.0, 32.0, s1, TOP + 40, 36), (-6.0, 6.0, s2, TOP + H1 + 54 + 40, 30)):
            xs = np.linspace(x0, x1, 200)
            u, v = wind.sample_ref(xs, np.zeros_like(xs))
            sp = np.hypot(u, v)
            pts = [((x - x0) * sc, yb - hh * (s / max(2.0 * a.wind, 0.1))) for x, s in zip(xs, sp)]
            d.line([(0, yb), (W, yb)], fill=(60, 64, 70))
            d.line(pts, fill=(120, 200, 255), width=2)
        d.text((8, 4), f"wind {a.wind:g} m/s at 10 m, gustiness {a.gust:g}, blowing left to right    t = {fi / a.fps:5.1f} s    "
                       f"displacements drawn x{a.gain:g}    blue: wind speed along the strip (0..{2 * a.wind:g} m/s)", fill=(235, 235, 235))
        d.text((8, 22), f"trees: '{tkey}' {tsl['heightM']:.1f} m, trunk {tsl['freqHz']:.2f} Hz, boughs {tsl.get('crownFreqHz', 0):.2f} Hz.  middle tree now: "
                        f"trunk tip {100 * rec['trunk_tip_m']:.1f} cm, bough end {100 * rec['bough_end_m']:.1f} cm, leaf {100 * rec['leaf_flutter_m']:.1f} cm, wind {rec['wind_ms']:.1f} m/s",
               fill=(200, 220, 200))
        d.text((8, TOP + H1 + 30), f"12 m of meadow at true scale: Rainier's flowers ({', '.join(k.split('_')[-1] for _, k, _ in fl)}) and {a.grass_height:.2f} m grass.  "
                                   f"flower tips now {100 * rec['flower_tip_m']:.1f} cm, grass lean {rec['grass_lean_rad']:.2f} rad", fill=(200, 220, 200))
        for p in st.encode(av.VideoFrame.from_image(frame)):
            oc.mux(p)
        log["frames"].append({k: round(v, 4) for k, v in rec.items()})
    for p in st.encode():
        oc.mux(p)
    oc.close()
    F = log["frames"][int(4 * a.fps):] or log["frames"]
    log["summary"] = {k: {"mean": round(float(np.mean([r[k] for r in F])), 4), "max": round(float(np.max([r[k] for r in F])), 4)} for k in F[0]}
    (out / f"{name}.json").write_text(json.dumps(log))
    print(out / f"{name}.mp4", json.dumps(log["summary"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
