#!/usr/bin/env python3
"""How well does the built scene, seen from the photograph's own viewpoint, still show the photograph?

    scripts/photo-fidelity.py <run> <slug> <out-dir> [--port 8870] [--shot view.png] [--against before.json]

The scene is drawn in the web viewer from the photograph's viewpoint (no turn, the
photograph's field of view), cropped to the photograph's frame and compared with the
photograph: structural similarity and outline match over the whole frame, and outline match inside
the box of every hero object (the Scene Plan's landmarks that were detected, and the largest detected things).
Writes <out-dir>/fidelity.json. With --against, also says whether this build may replace
the one that file describes: a hero whose box similarity collapses (the Eiffel Tower
moved out of the picture) or a frame that reads clearly worse is a reject. The
photograph is ground truth from its own viewpoint; no judge's opinion outranks it.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FRAME_DROP = 0.03        # whole-frame similarity may not fall by more than this
HERO_SHOWS = 0.25        # a hero whose outline match is at least this is showing
HERO_DROP_ABS = 0.10     # a hero's outline match may not fall by more than the larger of this
HERO_DROP_REL = 0.30     # ... and this share of what it was
MIN_AREA = 0.004         # a detected thing is a hero candidate from this share of the frame
N_LARGEST = 4


def heroes(run: Path) -> list[dict]:
    from PIL import Image
    try:
        graph = json.loads((run / "Scene Graph" / "scene_graph.json").read_text())
    except Exception:  # noqa: BLE001
        return []
    w, h = Image.open(run / "input.png").size
    found = []
    for n in graph.get("nodes", []):
        key = (n.get("geometry") or {}).get("metadata")
        if n.get("type") != "Thing" or not key:
            continue
        meta = next((p for p in sorted(run.glob(f"*/{key}.json"))), None)
        try:
            pb = json.loads(meta.read_text()).get("photo_box") if meta else None
        except Exception:  # noqa: BLE001
            pb = None
        if not pb or len(pb) != 4:
            continue
        box = [max(0.0, pb[0] / w), max(0.0, pb[1] / h), min(1.0, (pb[0] + pb[2]) / w), min(1.0, (pb[1] + pb[3]) / h)]
        area = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
        attrs = n.get("attrs") or {}
        found.append({"node": n.get("id"), "name": str(n.get("name") or n.get("kind")), "box": [round(v, 4) for v in box],
                      "area": round(area, 4), "landmark": "plan_landmark" in attrs})
    marks = [f for f in found if f["landmark"] and f["area"] > 0.0005]
    rest = sorted((f for f in found if not f["landmark"] and f["area"] >= MIN_AREA), key=lambda f: -f["area"])[:N_LARGEST]
    return marks + rest


def shoot(slug: str, png: Path, port: int) -> bool:
    env = dict(os.environ, __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json",
               __GLX_VENDOR_LIBRARY_NAME="mesa", LIBGL_ALWAYS_SOFTWARE="1")
    for _ in range(3):
        prof = Path(tempfile.mkdtemp(prefix="prof.", dir=png.parent))
        try:
            subprocess.run(["firefox", "--headless", "--no-remote", "--profile", str(prof), "--window-size", "1200,700",
                            "--screenshot", str(png.resolve()),
                            f"http://127.0.0.1:{port}/viewer/index.html?shot=1&ui=0&t=0&fov=photo#{slug}"],
                           env=env, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180, check=False)
        except subprocess.TimeoutExpired:
            pass
        finally:
            shutil.rmtree(prof, ignore_errors=True)
        if png.is_file() and png.stat().st_size > 100_000:
            return True
    return False


def _edges(g: np.ndarray, sigma: float) -> np.ndarray:
    from scipy import ndimage as ndi
    g = ndi.gaussian_filter(g, sigma)
    return np.hypot(ndi.sobel(g, axis=0), ndi.sobel(g, axis=1))


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-9 else 0.0


def shape_match(a: np.ndarray, b: np.ndarray, slack: float = 0.08) -> float:
    """Do the two crops show the same outlines? The correlation of their edge maps, the best
    over small shifts (a rebuilt thing may sit a few pixels off). Plain similarity cannot
    answer this: a tower missing from the sky still matches the sky round it, and scored
    HIGHER than the tower standing a little off. An empty crop has no edges and scores 0."""
    ea, eb = _edges(a, 1.5), _edges(b, 1.5)
    if eb.std() < 0.02 * max(ea.std(), 1e-9):
        return 0.0
    my, mx = max(1, int(slack * a.shape[0])), max(1, int(slack * a.shape[1]))
    best = -1.0
    for dy in range(-my, my + 1, max(1, my // 4)):
        for dx in range(-mx, mx + 1, max(1, mx // 4)):
            ya, yb = (dy, 0) if dy >= 0 else (0, -dy)
            xa, xb = (dx, 0) if dx >= 0 else (0, -dx)
            h, w = a.shape[0] - abs(dy), a.shape[1] - abs(dx)
            best = max(best, _ncc(ea[ya:ya + h, xa:xa + w], eb[yb:yb + h, xb:xb + w]))
    return best


def measure(run: Path, shot: Path) -> dict:
    from PIL import Image
    from skimage.metrics import structural_similarity as ssim
    photo = Image.open(run / "input.png").convert("RGB")
    view = Image.open(shot).convert("RGB")
    # The viewer keeps the photograph's vertical field of view: the photograph's frame is the
    # centre of the shot, as wide as the photograph's aspect makes it.
    aspect = photo.width / photo.height
    cw = min(view.width, int(round(view.height * aspect)))
    ch = min(view.height, int(round(cw / aspect)))
    x0, y0 = (view.width - cw) // 2, (view.height - ch) // 2
    view = view.crop((x0, y0, x0 + cw, y0 + ch))
    W = 640
    H = int(round(W / aspect))
    a = np.asarray(photo.resize((W, H), Image.LANCZOS).convert("L"), dtype=np.float64)
    b = np.asarray(view.resize((W, H), Image.LANCZOS).convert("L"), dtype=np.float64)
    out = {"frame": round(float(ssim(a, b, data_range=255.0, gaussian_weights=True, sigma=2.0)), 4),
           "frame_shape": round(shape_match(a, b, 0.02), 4), "heroes": []}
    for hbox in heroes(run):
        u0, v0, u1, v1 = hbox["box"]
        px, py = 0.15 * (u1 - u0), 0.15 * (v1 - v0)
        X0, Y0 = int(max(0, (u0 - px) * W)), int(max(0, (v0 - py) * H))
        X1, Y1 = int(min(W, (u1 + px) * W)), int(min(H, (v1 + py) * H))
        if X1 - X0 < 8 or Y1 - Y0 < 8:
            continue
        ca, cb = Image.fromarray(a[Y0:Y1, X0:X1].astype(np.uint8)), Image.fromarray(b[Y0:Y1, X0:X1].astype(np.uint8))
        s = max(1.0, 96.0 / min(ca.size))
        size = (int(ca.width * s), int(ca.height * s))
        ga, gb = np.asarray(ca.resize(size, Image.BICUBIC), dtype=np.float64), np.asarray(cb.resize(size, Image.BICUBIC), dtype=np.float64)
        out["heroes"].append({**hbox, "shape": round(shape_match(ga, gb), 4),
                              "ssim": round(float(ssim(ga, gb, data_range=255.0, gaussian_weights=True, sigma=1.5)), 4)})
    return out


def compare(before: dict, after: dict) -> dict:
    """May `after` replace `before`? {'ok', 'reasons', 'frame_before', 'frame_after', 'heroes'}"""
    reasons = []
    for k, what in (("frame", "similarity"), ("frame_shape", "outline match")):
        fb, fa = before.get(k), after.get(k)
        if fb is not None and fa is not None and fa < fb - FRAME_DROP:
            reasons.append(f"the photograph's view reads worse: frame {what} {fb:.3f} -> {fa:.3f}")
    was = {h["node"]: h for h in before.get("heroes", [])}
    rows = []
    for h in after.get("heroes", []):
        b = was.get(h["node"])
        if b is None or "shape" not in b:
            continue
        rows.append({"node": h["node"], "name": h["name"], "before": b["shape"], "after": h["shape"]})
        # Only a thing that showed before can be lost: a box that never matched has nothing to collapse.
        if b["shape"] >= HERO_SHOWS and h["shape"] < b["shape"] - max(HERO_DROP_ABS, HERO_DROP_REL * b["shape"]):
            reasons.append(f"{h['name']} ({h['node']}) no longer shows as the photograph has it: outline match {b['shape']:.3f} -> {h['shape']:.3f}")
    return {"ok": not reasons, "reasons": reasons, "frame_before": before.get("frame"), "frame_after": after.get("frame"),
            "frame_shape_before": before.get("frame_shape"), "frame_shape_after": after.get("frame_shape"), "heroes": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("slug")
    ap.add_argument("out", type=Path)
    ap.add_argument("--port", type=int, default=8870)
    ap.add_argument("--shot", type=Path, default=None, help="a photo-view screenshot already taken")
    ap.add_argument("--against", type=Path, default=None, help="fidelity.json of the build this one would replace")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    shot = a.shot or a.out / f"{a.slug}_photo_view.png"
    if a.shot is None and not shoot(a.slug, shot, a.port):
        print("no screenshot of the photograph's view", file=sys.stderr)
        return 2
    res = measure(a.run, shot)
    if a.against and a.against.is_file():
        res["against"] = compare(json.loads(a.against.read_text()), res)
    (a.out / "fidelity.json").write_text(json.dumps(res, indent=1))
    line = (f"{a.slug} frame {res['frame']:.3f} outline {res['frame_shape']:.3f} "
            + " ".join(f"{h['name'].replace(' ', '_')}={h['shape']:.3f}" for h in res["heroes"]))
    if "against" in res:
        line += " | " + ("OK" if res["against"]["ok"] else "REJECT: " + "; ".join(res["against"]["reasons"]))
    print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
