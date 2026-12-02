#!/usr/bin/env python
"""A top-down preview of a scene's physics, without Unity.

    scripts/physics-preview.py <bundle dir | run id | scene slug> [--seconds 20] [--out DIR] [--wind-scale 1]

Runs the reference in server/physics/ on the bundle's `physics` section (built on a private
copy when the bundle has none): the wind's speed with its obstacles and a few skeleton tips on
the left, the water's height with the floating bodies on the right (the sway response of the
first kind when the scene has no water). Writes <out>/<slug>.mp4 and <slug>.json (numbers).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from physics.wind import WindParams, WindField, SwayResponse      # noqa: E402
from physics.water import WaterParams, WaterField, FloatingBody   # noqa: E402
from physics.skeleton import Skeleton                             # noqa: E402
from physics import plant                                         # noqa: E402
from physics import bundle as pb                                  # noqa: E402

SITES = [ROOT / "scratch/phys/bundles", ROOT / "scratch/r6/final/site/viewer/scenes", ROOT / "docs/viewer/scenes"]


def _ramp(v, stops):
    v = np.clip(v, 0.0, 1.0)[..., None]
    xs = np.linspace(0, 1, len(stops))
    out = np.zeros(v.shape[:-1] + (3,))
    for c in range(3):
        out[..., c] = np.interp(v[..., 0], xs, [s[c] for s in stops])
    return out


SEQ = [(16, 24, 40), (30, 80, 120), (70, 150, 150), (190, 210, 140), (250, 235, 170)]
DIV = [(20, 50, 110), (70, 120, 180), (225, 228, 230), (200, 120, 80), (130, 40, 30)]


def _up(img, size):
    from PIL import Image
    return np.asarray(Image.fromarray(img.astype(np.uint8)).resize((size, size), Image.NEAREST)).copy()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("scene")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--out", default=str(ROOT / "scratch/phys/preview"))
    ap.add_argument("--run", default=None)
    ap.add_argument("--wind-scale", type=float, default=1.0, help="multiply the scene's wind speed")
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    import av
    from PIL import Image, ImageDraw

    src = Path(a.scene)
    if not (src / "manifest.json").exists():
        src = next((s / a.scene for s in SITES if (s / a.scene / "manifest.json").exists()), None)
        if src is None:
            print(f"no bundle for {a.scene}", file=sys.stderr)
            return 2
    slug = json.loads((src / "manifest.json").read_text()).get("slug", src.name)
    if not (src / "physics.json").exists():
        work = ROOT / "scratch/phys/bundles" / slug
        if work.resolve() != src.resolve():
            work.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, work, dirs_exist_ok=True)
        pb.build(work, Path(a.run) if a.run else None)
        src = work
    phys = json.loads((src / "physics.json").read_text())
    inst = json.loads((src / "instances.json").read_text())
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    wj = phys["wind"]
    n = wj["n"]
    g = np.frombuffer((src / wj["file"]).read_bytes(), "<f4").reshape(3, n, n)
    wp = WindParams(n=n, size_m=wj["size_m"], origin=tuple(wj["origin"]), dt=wj["dt"], dir=tuple(wj["dir"]),
                    speed_ms=wj["speed_ms"] * a.wind_scale, gustiness=wj["gustiness"], gust_scale_m=wj["gust_scale_m"],
                    turn_rad=wj["turn_rad"], tau_s=wj["tau_s"], edge_tau_s=wj["edge_tau_s"], edge_cells=wj["edge_cells"],
                    jacobi=wj["jacobi"], z_ref_m=wj["z_ref_m"], z0_m=wj["z0_m"], seed=wj["seed"])
    wind = WindField(wp, solid=g[0], drag=g[1], ground=g[2])
    slices = phys["sway"]["slices"]
    sway = plant.PlantResponse(wind, slices) if slices else None

    water = None
    bodies = []
    movers = inst.get("movers") or []
    if phys.get("water"):
        q = phys["water"]
        m = q["n"]
        wg = np.frombuffer((src / q["file"]).read_bytes(), "<f4").reshape(4, m, m)
        prm = WaterParams(n=m, size_m=q["size_m"], origin=tuple(q["origin"]), dt=q["dt"], level_m=q["level_m"],
                          depth_cap_m=q["depth_cap_m"], damp_per_s=q["damp_per_s"], sponge_cells=q["sponge_cells"],
                          sponge_tau_s=q["sponge_tau_s"], open_edges=tuple(q["open_edges"]), wind_drag=q["wind_drag"],
                          wind_gain=q["wind_gain"], kind=q["kind"], swell_amp_m=q["swell_amp_m"],
                          swell_period_s=q["swell_period_s"], swell_dir=tuple(q["swell_dir"]), swell_tau_s=q["swell_tau_s"])
        water = WaterField(prm, bed=wg[0], current=wg[1:3], wet=wg[0] < q["level_m"], sponge=wg[3])
        for b in q.get("bodies") or []:
            mv = movers[b["mover"]]
            pos = mv["base"]["position"]
            yaw = np.radians(mv["base"]["rotationDeg"][1] - b.get("headingOffsetDeg", 0.0))
            fb = water.add_body(FloatingBody(x=pos[0], z=pos[2], yaw=yaw, length_m=b["lengthM"], beam_m=b["beamM"],
                                             mass_kg=b["massKg"], height_m=b["heightM"], damping_ratio=b["dampingRatio"], name=b["key"]))
            bodies.append((fb, mv))

    # a few skeletons: the swaying instances nearest the capture point
    cam = (wp.origin[0] + wp.size_m / 2, wp.origin[1] + wp.size_m / 2)
    picks = []
    for key, e in (inst.get("static") or {}).items():
        si = phys["sway"]["models"].get(key)
        if si is None:
            continue
        for m16 in (e.get("matrices") or [])[:400]:
            M = np.array(m16).reshape(4, 4).T
            x, z = M[0, 3], M[2, 3]
            if abs(x - cam[0]) < wp.size_m / 2 - 4 and abs(z - cam[1]) < wp.size_m / 2 - 4:
                picks.append((np.hypot(x - cam[0], z - cam[1]), key, si, x, z))
    picks.sort()
    step = max(1, len(picks) // 14)
    skels = []
    crowns = []                                                # (slice, x, z, crown radius): a bough's end downwind of each
    for _, key, si, x, z in picks[::step][:14]:
        spec = phys["skeletons"].get(slices[si]["key"])
        if spec:
            skels.append((Skeleton(spec), si, x, z))
        if (slices[si].get("crownAmpRad") or 0) > 0:
            crowns.append((si, x, z, slices[si]))

    S = 512
    W, H = 2 * S + 12, S + 44
    f_out = out / f"{slug}.mp4"
    oc = av.open(str(f_out), "w")
    st = oc.add_stream("libx264", rate=a.fps)
    st.width, st.height, st.pix_fmt = W, H, "yuv420p"
    st.options = {"crf": "22", "preset": "medium"}
    steps = int(a.seconds * a.fps)
    log = {"slug": slug, "seconds": a.seconds, "wind": {"base_ms": wp.speed_ms}, "frames": []}
    wsub = max(1, int(round((1.0 / a.fps) / wp.dt)))
    dt_frame = 1.0 / a.fps
    wind.run(8.0)                                              # let the wake settle before the film starts
    vmax = max(2.0 * wp.speed_ms, 1.0)
    for fi in range(steps):
        for _ in range(wsub):
            wind.step()
            if sway is not None:
                sway.step()
        if water is not None:
            for fb, mv in bodies:
                mo = mv.get("motion") or {}
                path = mo.get("path")
                if mo.get("type") == "floating_underway" and path and len(path) >= 2:
                    P = np.array(path, float)
                    cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
                    d = min((mo.get("speedMs") or 2.0) * fi * dt_frame, cum[-1])
                    k = int(np.clip(np.searchsorted(cum, d) - 1, 0, len(P) - 2))
                    f = (d - cum[k]) / max(cum[k + 1] - cum[k], 1e-6)
                    fb.x, fb.z = P[k] + f * (P[k + 1] - P[k])
                    t = P[k + 1] - P[k]
                    fb.yaw = float(np.arctan2(t[0], t[1]))
            water.step(dt_frame, wind=water.wind_on_grid(wind))
        tips = []
        for sk, si, x, z in skels:
            u, v = wind.sample_ref(x, z)
            sk.step(dt_frame, wind=[float(u), 0.0, float(v)])
            tips.append((x, z, sk.tip_deflection()))

        # ── draw ──
        sp = wind.speed()
        img = _ramp(sp / vmax, SEQ)
        img = np.where((wind.solid > 0.5)[..., None], np.array([95, 95, 100.0]), img)
        img = np.where(((wind.drag > 0.02) & (wind.solid <= 0.5))[..., None], img * 0.8 + np.array([20, 70, 30.0]) * 0.2, img)
        left = _up(img[::-1], S)                                # +z up the screen
        frame = Image.new("RGB", (W, H), (18, 20, 24))
        frame.paste(Image.fromarray(left), (0, 44))
        d = ImageDraw.Draw(frame)
        px = S / n
        for iz in range(4, n, 8):
            for ix in range(4, n, 8):
                if wind.solid[iz, ix] > 0.5:
                    continue
                cx, cy = (ix + 0.5) * px, 44 + (n - iz - 0.5) * px
                k = 8.0 * px / vmax
                d.line([cx, cy, cx + wind.u[iz, ix] * k, cy - wind.v[iz, ix] * k], fill=(255, 255, 255), width=1)
        for x, z, td in tips:
            cx = (x - wp.origin[0]) / wp.dx * px
            cy = 44 + S - (z - wp.origin[1]) / wp.dx * px
            d.ellipse([cx - 2, cy - 2, cx + 2, cy + 2], fill=(255, 80, 60))
            d.line([cx, cy, cx + td[0] * 400, cy - td[1] * 400], fill=(255, 80, 60), width=2)
        bough = []
        for si, x, z, sl in crowns:
            # a bough's end at the crown's edge, mid-crown: plant.vertex_offset, as the shader moves it
            Ht, R, c0 = sl["heightM"], sl["crownRadiusM"], sl["crownBase"]
            P = np.array([[x + R, (c0 + 0.6 * (1 - c0)) * Ht, z]])
            o = plant.vertex_offset(sway, si, (x, 0.0, z), P, wind.t)
            mv = o["crown"][0] + o["flutter"][0]
            bough.append(float(np.hypot(*o["crown"][0])))
            cx = (x - wp.origin[0]) / wp.dx * px
            cy = 44 + S - (z - wp.origin[1]) / wp.dx * px
            d.line([cx, cy, cx + mv[0] * 60, cy - mv[1] * 60], fill=(255, 215, 80), width=2)
        if water is not None:
            e = water.eta()
            rng = 0.15 if water.p.kind != "sea" else 0.4
            wi = _ramp(0.5 + 0.5 * e / rng, DIV)
            wi = np.where((water.h_rest <= 0)[..., None], np.array([52, 50, 46.0]), wi)
            frame.paste(Image.fromarray(_up(wi[::-1], S)), (S + 12, 44))
            mpx = S / water.p.n
            for fb, _ in bodies:
                fx, fz = np.sin(fb.yaw), np.cos(fb.yaw)
                pts = []
                for sa, sb in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
                    wx = fb.x + sa * 0.5 * fb.length_m * fx + sb * 0.5 * fb.beam_m * fz
                    wz = fb.z + sa * 0.5 * fb.length_m * fz - sb * 0.5 * fb.beam_m * fx
                    pts.append((S + 12 + (wx - water.p.origin[0]) / water.p.dx * mpx, 44 + S - (wz - water.p.origin[1]) / water.p.dx * mpx))
                d.polygon(pts, outline=(255, 220, 60))
            right = f"water height, +/-{rng:.2f} m ({water.p.kind}, {water.p.n}x{water.p.n} at {water.p.dx:.2f} m); yellow: floating bodies"
        elif sway is not None:
            # the crown response of the first kind that has one (the boughs' swing), else the trunk mode
            ci = next((k for k, sl in enumerate(slices) if (sl.get("crownAmpRad") or 0) > 0), None)
            if ci is not None:
                th = np.hypot(sway.crown[ci, 0], sway.crown[ci, 1]) * slices[ci]["crownLenM"]
                top = max(4.0 * slices[ci]["crownAmpRad"] * slices[ci]["crownLenM"] * (wp.speed_ms / slices[ci].get("crownWindMs", 5.0)) ** 2, 1e-3)
                right = f"boughs of '{slices[ci]['key']}' ({slices[ci]['crownFreqHz']:.2f} Hz): their ends' swing, 0..{100 * top:.1f} cm"
            else:
                th = np.hypot(sway.theta[0, 0], sway.theta[0, 1])
                top = max(4.0 * abs(slices[0]["ampRad"]) * (wp.speed_ms / slices[0]["windMs"]) ** 2, 1e-3)
                right = f"sway response of '{slices[0]['key']}' ({slices[0]['freqHz']:.2f} Hz), 0..{top:.3f} rad"
            frame.paste(Image.fromarray(_up(_ramp(th / top, SEQ)[::-1], S)), (S + 12, 44))
        else:
            right = "no water and nothing that sways"
        d.text((6, 4), f"{slug}  t = {fi * dt_frame:5.1f} s   wind speed 0..{vmax:.1f} m/s at 10 m ({n}x{n} at {wp.dx:.2f} m); grey: solid, green: porous", fill=(235, 235, 235))
        d.text((6, 22), "red: trunk lean x400 px/rad   yellow: a bough's end, x60 px/m (crown + flutter)", fill=(255, 150, 100))
        d.text((S + 18, 22), right, fill=(235, 235, 235))
        for p in st.encode(av.VideoFrame.from_image(frame)):
            oc.mux(p)
        if fi % a.fps == 0:
            row = {"t": round(fi * dt_frame, 2), "wind_mean": round(float(sp[wind.solid <= 0.5].mean()), 3), "wind_max": round(float(sp.max()), 3)}
            if water is not None:
                row.update({"eta_max": round(float(np.abs(water.eta()).max()), 4), "volume": round(water.volume(), 1),
                            "bodies": [{"y": round(float(b.y), 3), "pitch": round(float(b.pitch), 4), "roll": round(float(b.roll), 4)} for b, _ in bodies]})
            if tips:
                row["tip_rad_max"] = round(float(max(np.hypot(*t[2]) for t in tips)), 4)
            if bough:
                row["bough_end_m_max"] = round(float(max(bough)), 4)
                row["bough_end_m_mean"] = round(float(np.mean(bough)), 4)
            log["frames"].append(row)
    for p in st.encode():
        oc.mux(p)
    oc.close()
    (out / f"{slug}.json").write_text(json.dumps(log, indent=1))
    last = log["frames"][-1]
    print(f"{f_out}  ({steps} frames)  last second: {last}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
