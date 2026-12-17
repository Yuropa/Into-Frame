"""Is the new model good, and better than the old one? Measured first, then judged blind.

check()    opens as a GLB, real size, triangles
compare()  both models rendered alike from the viewer's place and two others, shown in shuffled order to a
           judge beside the photograph, twice, the order turned round; the new one must win by MARGIN
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path

from PIL import Image

from . import sandbox
from .budget import Budget
from .glb import Reader

JUDGE = "claude-sonnet-5-5"
MARGIN = 0.5
SCHEMA = {"type": "object", "required": ["candidates"], "properties": {"candidates": {"type": "array", "items": {
    "type": "object", "required": ["label", "realism", "likeness", "faults"], "properties": {
        "label": {"type": "string"}, "realism": {"type": "number"}, "likeness": {"type": "number"}, "faults": {"type": "string"}}}}}}


def check(path, size_m, triangles: int, tolerance: float = 0.12) -> list[str]:
    try:
        r = Reader(path)
        lo, hi = r.bounds()
    except Exception as e:  # noqa: BLE001
        return [f"does not open as a GLB ({type(e).__name__}: {e})"]
    e = hi - lo
    got, bad = (e[0], e[2], e[1]), []
    for ax, g, w in zip("xyz", got, size_m):
        if w and abs(g - w) > tolerance * w:
            bad.append(f"size {ax} is {g:.2f} m, wanted {w:.2f}")
    if r.triangles > 1.05 * triangles:
        bad.append(f"{r.triangles} triangles, limit {triangles}")
    return bad


def render(glb, work: Path, spec: dict, samples: int = 48, timeout_s: float = 300, threads: int = 8) -> list[Image.Image]:
    from .modeller import default_views
    work.mkdir(parents=True, exist_ok=True)
    shutil.copy(glb, work / "model.glb")
    views = [dict(spec["camera"], size=[880, 660])] if spec.get("camera") else []
    views += [dict(v, size=[880, 660]) for v in (spec.get("views") or default_views(spec["size_m"]))[:3 - len(views)]]
    for i, v in enumerate(views):
        v["out"] = f"/work/v{i}.png"
    (work / "views.json").write_text(json.dumps(dict(glb="/work/model.glb", sun=spec.get("sun"), ground=spec.get("ground"),
                                                     ground_color=spec.get("ground_color", [0.3, 0.3, 0.3]), samples=samples, views=views)))
    rc, out = sandbox.run(work, "render.py", ["/work/views.json"], timeout_s, threads)
    if rc:
        raise RuntimeError(f"not rendered (exit {rc}): {out[-300:]}")
    return [Image.open(work / f"v{i}.png").convert("RGB") for i in range(len(views))]


def strip(ims) -> Image.Image:
    o = Image.new("RGB", (520 * len(ims), 390))
    for i, im in enumerate(ims):
        o.paste(im.resize((520, 390)), (520 * i, 0))
    return o


def compare(spec: dict, strips: dict, budget: Budget, model: str = JUDGE, repeats: int = 2, seed: int = 0) -> dict:
    """{"realism": {name: mean}, "likeness": {..}, "runs": [..]} for strips {name: image}."""
    import anthropic
    from pipeline.scene_plan.client import resolve_anthropic_key
    from .modeller import _jpeg
    client = anthropic.Anthropic(api_key=resolve_anthropic_key(), timeout=300, max_retries=1)
    names, seen, runs = list(strips), spec.get("in_photo", True), []
    random.Random(f"{spec['id']}{seed}").shuffle(names)
    what = f"judge:{spec['id']}"
    for i in range(repeats):
        order = names if i % 2 == 0 else names[::-1]
        lab = dict(zip("ABCDEF", order))
        con = [{"type": "text", "text": f"Object: {spec['class']}. " + ("The photograph of it (a crop):" if seen else "The photograph shows the place only, NOT the object:")},
               _jpeg(Image.open(spec["photo"]), 800)]
        for k, n in lab.items():
            con += [{"type": "text", "text": f"Candidate {k}, the same three views (the first from where the viewer stands):"}, _jpeg(strips[n], 1560)]
        con.append({"type": "text", "text": "Judge them as 3D models for a realistic walkable scene, harshly. realism 0-10: would it pass for the real thing? "
                    + ("likeness 0-10: is it the object in the photograph? (People were left out on purpose.) " if seen else "The photograph does not show the object: set likeness to 0. ")
                    + "Name the worst faults of each. Call the tool."})
        rid = budget.reserve(what, 0.12)
        m = client.messages.create(model=model, max_tokens=5000, messages=[{"role": "user", "content": con}],
                                   tools=[{"name": "verdict", "description": "Record the verdict.", "input_schema": SCHEMA}])
        budget.settle(rid, what, model, m.usage)
        got = next((b.input for b in m.content if b.type == "tool_use"), None)
        rows = {lab.get(str(x.get("label", " ")).strip()[-1:]): x for x in (got or {}).get("candidates", []) if isinstance(x, dict)}
        if all(n in rows for n in names):
            runs.append({n: {k: rows[n].get(k) for k in ("realism", "likeness", "faults")} for n in names})
    if not runs:
        raise RuntimeError("the judge gave no verdict")
    mean = lambda f: {n: round(sum(float(r[n][f] or 0) for r in runs) / len(runs), 2) for n in names}  # noqa: E731
    return {"judge": model, "realism": mean("realism"), "likeness": mean("likeness") if seen else None, "runs": runs}


def better(v: dict) -> tuple[bool, str]:
    r, l = v["realism"], v.get("likeness")
    if r["new"] < r["old"] + MARGIN:
        return False, f"realism {r['new']} against {r['old']}: not better by {MARGIN}"
    if l and l["new"] < l["old"] - MARGIN:
        return False, f"less like the photograph ({l['new']} against {l['old']})"
    return True, f"realism {r['new']} against {r['old']}"
