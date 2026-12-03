#!/usr/bin/env python3
"""Ring judge: how lifelike and continuous a scene is all the way round the viewer.

    scripts/ring-judge.py <run-dir> <slug> <out-dir> [--repeats 2] [--port 8870] [--no-shoot]

Takes nine screenshots of the web viewer (the scene must be exported to the site served on
--port under viewer/scenes/<slug>): eight turns of 45 degrees and one looking down, as
<out-dir>/<slug>_{0,...,315,down}.png. Shows them to a vision model beside the photograph
(<run-dir>/input.png), which scores each view 0-10 for lifelike and for continuity with the
photograph and lists concrete defects. Writes <out-dir>/judge.json and prints one line.
Scores from two calls differ by about 0.3; two rebuilds of one scene by about 0.4.

The key comes from the keyring (pipeline.scene_plan.client.resolve_anthropic_key).
Screenshots use headless Firefox with software GL, which works without a display GPU.
"""
import argparse
import base64
import io
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
VIEWS = ["0", "45", "90", "135", "180", "225", "270", "315", "down"]
MODEL = "claude-sonnet-5-5"
SYSTEM = ("You review an interactive 3D reconstruction of a photograph. The viewer stands where the photo "
          "was taken and can look all round. Judge as a demanding game-art director: does each view look like "
          "a real place, continuous with the photograph? Be specific and harsh; 10 = indistinguishable from a "
          "real photo of the same place, 5 = clearly CG but coherent, 0 = broken.")
SCHEMA = {"type": "object", "required": ["views", "overall"], "properties": {
    "views": {"type": "array", "items": {"type": "object", "required": ["view", "lifelike", "continuity", "defects"],
        "properties": {"view": {"type": "string"}, "lifelike": {"type": "number"}, "continuity": {"type": "number"},
                       "defects": {"type": "array", "items": {"type": "string"}}}}},
    "overall": {"type": "number"}, "top_fixes": {"type": "array", "items": {"type": "string"}}}}


def shoot(slug: str, out: Path, port: int, query: str = "") -> None:
    env = dict(os.environ, LIBGL_ALWAYS_SOFTWARE="1", __GLX_VENDOR_LIBRARY_NAME="mesa",
               __EGL_VENDOR_LIBRARY_FILENAMES="/usr/share/glvnd/egl_vendor.d/50_mesa.json")
    out.mkdir(parents=True, exist_ok=True)
    extra = f"&{query}" if query else ""
    for v in VIEWS:
        look = "look=0,-50&t=3" if v == "down" else f"look={v},-8&t=3"
        png = (out / f"{slug}_{v}.png").resolve()
        for attempt in range(4):
            prof = Path(tempfile.mkdtemp(prefix="prof.", dir=out))
            try:
                subprocess.run(["firefox", "--headless", "--no-remote", "--profile", str(prof), "--window-size", "1200,700",
                                "--screenshot", str(png),
                                f"http://127.0.0.1:{port}/viewer/index.html?shot=1&ui=0&{look}{extra}#{slug}"],
                               env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=240, check=False)
            except subprocess.TimeoutExpired:
                pass
            finally:
                shutil.rmtree(prof, ignore_errors=True)
            # A page caught before the scene drew is a flat sheet of a few kilobytes.
            if png.is_file() and png.stat().st_size > 100_000:
                break
            time.sleep(3)


def b64(im, w=768):
    im = im.convert("RGB")
    im = im.resize((w, int(w * im.height / im.width)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=88)
    return base64.b64encode(buf.getvalue()).decode()


def once(run: Path, slug: str, d: Path) -> dict:
    import anthropic
    from PIL import Image
    from pipeline.scene_plan.client import resolve_anthropic_key
    client = anthropic.Anthropic(api_key=resolve_anthropic_key(), timeout=300, max_retries=2)
    content = [{"type": "text", "text": "Input photograph:"},
               {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64(Image.open(run / "input.png"))}}]
    for v in VIEWS:
        lab = "looking straight down" if v == "down" else f"turned {v} degrees right of the photo direction"
        content += [{"type": "text", "text": f"View '{v}' ({lab}):"},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                 "data": b64(Image.open(d / f"{slug}_{v}.png"))}}]
    content.append({"type": "text", "text": "Score every view (lifelike, continuity 0-10, concrete defects naming where in the view), "
                                            "an overall 0-10, and the five fixes that would most improve realism. Call the tool."})
    for _ in range(3):
        msg = client.messages.create(model=MODEL, max_tokens=4000, system=SYSTEM,
                                     tools=[{"name": "ring", "description": "Record the review.", "input_schema": SCHEMA}],
                                     tool_choice={"type": "auto"}, messages=[{"role": "user", "content": content}])
        got = next((b.input for b in msg.content if b.type == "tool_use"), None)
        if isinstance(got, dict) and got.get("views") and "overall" in got:
            return got
    raise RuntimeError("the judge returned no review in three tries")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("slug")
    ap.add_argument("out", type=Path)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--port", type=int, default=8870)
    ap.add_argument("--query", default="", help="extra viewer query, e.g. fov=55 for a telephoto photograph")
    ap.add_argument("--no-shoot", action="store_true", help="judge the screenshots already in <out-dir>")
    a = ap.parse_args()
    if not a.no_shoot:
        shoot(a.slug, a.out, a.port, a.query)
    missing = [v for v in VIEWS if not (a.out / f"{a.slug}_{v}.png").is_file() or (a.out / f"{a.slug}_{v}.png").stat().st_size <= 100_000]
    if missing:
        print(f"{a.slug}: no screenshot for view(s) {missing}", file=sys.stderr)
        return 2
    res = [once(a.run, a.slug, a.out) for _ in range(a.repeats)]
    summ = {"overall": statistics.mean(r["overall"] for r in res),
            "lifelike": statistics.mean(v["lifelike"] for r in res for v in r["views"]),
            "continuity": statistics.mean(v["continuity"] for r in res for v in r["views"]),
            "per_view_lifelike": {v: round(statistics.mean(x["lifelike"] for r in res for x in r["views"] if x["view"] == v), 2)
                                  for v in VIEWS if any(x["view"] == v for r in res for x in r["views"])},
            "runs": res}
    (a.out / "judge.json").write_text(json.dumps(summ, indent=1))
    print(a.slug, "overall", round(summ["overall"], 2), "lifelike", round(summ["lifelike"], 2),
          "continuity", round(summ["continuity"], 2), summ["per_view_lifelike"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
