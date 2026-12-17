"""The modelling agent: one object from a photograph, as Blender code it writes and reworks.

    spec -> [write code -> build in the sandbox -> render -> look] x N -> model.glb, collision.glb, object.json

The spec (a dict) says what the pipeline already knows; nothing here knows any scene:
    id, class            what it is
    photo                path of the crop of the photograph (or the whole photograph)
    in_photo             False when the photograph shows the place but not this object
    size_m               [x, y, z] the finished bounding box must have, Blender frame, Z up
    tolerance            how far off the size may be, a fraction (default .1)
    frame                what the axes and the origin mean
    facts                what the scene graph says about it (text or a dict)
    require              part names (prefixes) that must exist
    triangles            the most triangles
    seeds                how many variants the code must give through SEED (default 1)
    camera               {"from", "to", "fov_deg"}: where the photograph was taken from, in the object's frame
    views                optional further cameras; default three round the object
    sun, ground, ground_color    for the renders
    current              optional path of a picture of the model it replaces, from the first default view

The agent only ever sees renders of the exported file. Each call's most expensive outcome
is reserved from the Budget before it is made.
"""
from __future__ import annotations

import base64
import io
import json
import math
import shutil
import time
from pathlib import Path
from typing import Callable, Optional

from . import sandbox
from .budget import PRICES, Budget, BudgetError

KIT = Path(__file__).resolve().parent / "blender" / "kit.py"
MAX_OUTPUT = 64000
MIN_OUTPUT = 5000

SYSTEM = """You are a senior 3D artist who models single real-time objects by writing Blender 5.2 Python. The object goes into a \
realistic, walkable reconstruction of a photograph, so it must look like the real thing at the photograph's distance and closer: \
right silhouette and proportions first, then the parts a person would name, then surface (wear, joints, stains, variation).

How you work: call build with the whole program; you get its renders, measurements and errors. Compare them with the photograph \
critically, name the biggest differences, and fix them with edit (exact text replacements, cheap) or build (a full rewrite, expensive). \
The rounds and the money shown after every build are there to be used: the aim is the best object they can buy, not a quick one.

The standard: a hero asset in a current game, which holds up beside the photograph. A few plain boxes in flat colours is a failure. The first \
program is normally 250 to 500 lines, never more than 600: curved forms with their real curvature (sheer, flare, taper, camber), every part a person would name on the \
real thing, real thickness, and painted image textures with normal and roughness maps on every large surface (kit.image, kit.noise, \
kit.normal_from_height). Use most of the triangle allowance where it shows. Then each round fixes the two or three worst differences you see. \
Call finish only when you can no longer name a fault that a round would visibly improve.

Rules for the code:
- Metres, Z up, the axes and origin of the brief. Keep the bounding box and the triangle limit of the brief.
- It runs in an empty scene in a sandbox: standard library, numpy, bpy, bmesh, mathutils and the helper module `kit`; no network, no files but /work/photo.png.
- Only what glTF carries survives: meshes, constant PBR values and image textures (kit.image from numpy arrays). Blender's procedural shader nodes are lost. UVs are needed wherever there is a texture.
- Detail that is thin or repeated (rivets, window bars, planks, leaves) belongs in textures and cut-out cards; what shapes the silhouette or casts shadows belongs in geometry.
- Name the mesh objects for what they are (hull, deck_rail, window_glass). One material per surface kind. Faces must point outward (backfaces are culled).
- Add a few simple convex collision shapes as mesh objects named COL_<part>.
- Set META = {"mass_kg": number, "materials": {"<part>": "<real material>"}, "notes": "..."}.
- Never model people, and do not let people in the photograph reach a texture.
- You may use the photograph's pixels (kit.photo()) for colours, and as a texture only where a clean patch faces the camera.

The helper module kit:
"""

TOOLS = [
    {"name": "build", "description": "Write the whole Blender program, build it and render it.",
     "input_schema": {"type": "object", "required": ["code"], "properties": {"code": {"type": "string"}}}},
    {"name": "edit", "description": "Change the current program by exact replacements, applied in order, then build and render it. Each old text must occur exactly once.",
    
     "input_schema": {"type": "object", "required": ["changes"], "properties": {"changes": {"type": "array", "items": {
         "type": "object", "required": ["old", "new"], "properties": {"old": {"type": "string"}, "new": {"type": "string"}}}}}}},
    {"name": "finish", "description": "Stop. Say which build is the best one.",
     "input_schema": {"type": "object", "required": ["best_build", "remaining_faults"],
                      "properties": {"best_build": {"type": "integer"}, "remaining_faults": {"type": "string"}}}},
]


def kit_help() -> str:
    return KIT.read_text().split('"""')[1]


def brief(spec: dict) -> str:
    L = [f"Object: {spec['class']}",
         f"Bounding box (x, y, z): {spec['size_m']} m, within {100 * spec.get('tolerance', .1):.0f} %",
         f"Axes and origin: {spec['frame']}",
         f"Triangles: at most {spec['triangles']}"]
    if spec.get("require"):
        L.append("Required parts (object names start with): " + ", ".join(spec["require"]))
    if int(spec.get("seeds", 1)) > 1:
        L.append("The global SEED (0, 1, 2 ..) must give a different individual of the same kind each time, same size "
                 f"({spec['seeds_note'] if spec.get('seeds_note') else 'another shape'}); the renders show SEED 0 and, small, SEED 1.")
    L.append("Colours are lit by a bright sky and sun in the scene, so give real reflectances, not what looks striking: white paint about sRGB 215, black paint or "
             "iron 45 to 60, weathered stone 150, bark 90 to 120, sunlit leaves about (85, 105, 55); strong colours are dulled by sun and use. Vary them over the surface. "
             "From the photograph's camera it must first of all match the photograph: the same decks, steps, openings and masses in the same places.")
    f = spec.get("facts")
    if f:
        L.append("What the scene's data says:\n" + (f if isinstance(f, str) else json.dumps(f, indent=1)))
    if spec.get("in_photo", True):
        L.append("The first image is the object in the photograph, cropped; /work/photo.png is the same crop. The render named photo is taken from the photograph's viewpoint.")
    else:
        L.append("The photograph does NOT show this object: it stands beside or behind the photographer. The image gives the place, the light and the style; "
                 "model what really stands at such a spot.")
    return "\n".join(L)


def default_views(size) -> list[dict]:
    x, y, z = size
    w, t = 0.5 * math.hypot(x, y), math.tan(math.radians(17.5))
    d = 1.06 * max(w / t, 0.5 * z / (0.75 * t)) + 0.6 * w    # all of it in: the tiles are 4:3 and the angle is across
    c = [0, 0, z / 2]

    def at(az, el):
        a, e = math.radians(az), math.radians(el)
        return [d * math.cos(e) * math.sin(a), -d * math.cos(e) * math.cos(a), z / 2 + d * math.sin(e)]
    return [{"name": "three-quarter", "from": at(38, 18), "to": c, "fov_deg": 35},
            {"name": "side", "from": at(0, 4), "to": c, "fov_deg": 35},
            {"name": "other three-quarter from above", "from": at(215, 35), "to": c, "fov_deg": 35}]


def _jpeg(im, side) -> dict:
    im = im.convert("RGB")
    s = side / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)))
    b = io.BytesIO()
    im.save(b, "JPEG", quality=88)
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.b64encode(b.getvalue()).decode()}}


class Modeller:
    def __init__(self, model: str, budget: Budget, max_usd: float = 2.0, max_builds: int = 9, min_builds: int = 5, effort: str = "high",
                 timeout_s: float = 240.0, threads: int = 6, log: Optional[Callable[[str], None]] = None):
        self.model = model
        self.budget = budget
        self.max_usd = float(max_usd)
        self.max_builds = int(max_builds)
        self.min_builds = min(int(min_builds), self.max_builds)     # a finish before this many is sent back
        self.effort = effort
        self.timeout_s = timeout_s
        self.threads = threads
        self.log = log or print

    # ── one build ────────────────────────────────────────────────────────────
    def _build(self, work: Path, spec: dict, code: str, n: int):
        """(content blocks for the model, ok)."""
        from PIL import Image, ImageDraw
        (work / "model.py").write_text(code)
        for f in ("model.glb", "collision.glb", "facts.json"):
            (work / f).unlink(missing_ok=True)
        keep = work / f"build_{n:02d}"
        keep.mkdir(exist_ok=True)
        shutil.copy(work / "model.py", keep / "model.py")
        rc, out = sandbox.run(work, "build.py", ["0"], self.timeout_s, self.threads)
        if rc != 0 or not (work / "model.glb").is_file() or not (work / "facts.json").is_file():
            a, b = out.find("MODEL-ERROR-BEGIN"), out.find("MODEL-ERROR-END")
            msg = out[a + 17:b].strip() if a >= 0 and b > a else out[-1800:]
            (keep / "error.txt").write_text(out[-20000:])
            return [{"type": "text", "text": f"Build {n} failed (exit {rc}):\n{msg[:3000]}"}], False
        facts = json.loads((work / "facts.json").read_text())
        for f in ("model.glb", "collision.glb", "facts.json"):
            shutil.copy(work / f, keep / f)
        views = [dict(v) for v in (spec.get("views") or default_views(spec["size_m"]))][:3]
        cam = spec.get("camera")
        big = dict(cam, name="photo", size=cam.get("size", [880, 660])) if cam else dict(views.pop(0), size=[880, 660])
        jobs = [big] + [dict(v, size=[640, 480]) for v in views]
        for i, v in enumerate(jobs):
            v["out"] = f"/work/view_{i}.png"
            (work / f"view_{i}.png").unlink(missing_ok=True)
        base = {"glb": "/work/model.glb", "sun": spec.get("sun"), "ground": spec.get("ground"), "samples": spec.get("samples", 20),
                "ground_color": spec.get("ground_color", [0.3, 0.3, 0.3])}
        (work / "views.json").write_text(json.dumps(dict(base, views=jobs)))
        rc, rout = sandbox.run(work, "render.py", ["/work/views.json"], self.timeout_s, self.threads)
        if rc != 0:
            return [{"type": "text", "text": f"Build {n} exported but could not be rendered (exit {rc}):\n{rout[-800:]}"}], False
        tiles = []
        for i, v in enumerate(jobs[1:], 1):
            tiles.append((v["name"], Image.open(work / f"view_{i}.png").convert("RGB")))
        if int(spec.get("seeds", 1)) > 1:
            t = self._variant(work, spec, base, views[0] if views else big)
            if t is not None:
                tiles.append(("SEED 1", t))
        main = Image.open(work / "view_0.png").convert("RGB")
        main.save(keep / "photo_view.png")
        sheet = Image.new("RGB", (640 * len(tiles), 480)) if tiles else None
        for i, (name, im) in enumerate(tiles):
            sheet.paste(im.resize((640, 480)), (640 * i, 0))
            ImageDraw.Draw(sheet).text((640 * i + 8, 6), name, fill=(255, 255, 0), font_size=22)
        if sheet:
            sheet.save(keep / "views.jpg", quality=90)
        text = self._report(spec, facts, n)
        content = [{"type": "text", "text": text + f"\nRender '{big['name']}':"}, _jpeg(main, 880)]
        if sheet:
            content += [{"type": "text", "text": "Other views:"}, _jpeg(sheet, 1560)]
        return content, True

    def _variant(self, work, spec, base, view):
        """SEED 1, built and rendered beside the main one, which is put back afterwards."""
        from PIL import Image
        for f in ("model.glb", "collision.glb", "facts.json"):
            shutil.move(work / f, work / ("keep_" + f))
        try:
            rc, _ = sandbox.run(work, "build.py", ["1"], self.timeout_s, self.threads)
            if rc != 0:
                return None
            (work / "views.json").write_text(json.dumps(dict(base, views=[dict(view, size=[640, 480], out="/work/view_v.png")])))
            rc, _ = sandbox.run(work, "render.py", ["/work/views.json"], self.timeout_s, self.threads)
            return Image.open(work / "view_v.png").convert("RGB") if rc == 0 else None
        finally:
            for f in ("model.glb", "collision.glb", "facts.json"):
                shutil.move(work / ("keep_" + f), work / f)

    @staticmethod
    def check(spec: dict, facts: dict) -> list[str]:
        bad = []
        got = [facts["max"][k] - facts["min"][k] for k in range(3)]
        for k, ax in enumerate("xyz"):
            w = spec["size_m"][k]
            if w and abs(got[k] - w) > spec.get("tolerance", 0.1) * w:
                bad.append(f"size {ax} is {got[k]:.2f} m, wanted {w:.2f}")
        if facts["triangles"] > spec["triangles"]:
            bad.append(f"{facts['triangles']} triangles, limit {spec['triangles']}")
        for r in spec.get("require") or []:
            if not any(p.lower().startswith(r.lower()) for p in facts["parts"]):
                bad.append(f"no part named {r}*")
        if not facts.get("meta"):
            bad.append("META is missing")
        return bad

    def _report(self, spec, facts, n) -> str:
        bad = self.check(spec, facts)
        parts = ", ".join(f"{k} ({v['triangles']})" for k, v in list(facts["parts"].items())[:40])
        return (f"Build {n}: bounds {facts['min']} to {facts['max']}, {facts['triangles']} triangles; parts: {parts}\n"
                + ("NOT WITHIN THE BRIEF: " + "; ".join(bad) if bad else "Within the brief."))

    # ── the loop ─────────────────────────────────────────────────────────────
    def run(self, spec: dict, out: Path) -> dict:
        import anthropic
        from PIL import Image
        from pipeline.scene_plan.client import resolve_anthropic_key
        out = Path(out).resolve()
        work = out / "work"
        work.mkdir(parents=True, exist_ok=True)
        photo = Image.open(spec["photo"]).convert("RGB")
        photo.save(work / "photo.png")
        what = f"{spec['id']}:{self.model}"
        key = resolve_anthropic_key()
        if not key:
            raise RuntimeError("no Anthropic key: the login keyring is locked or has no entry (`keyring get anthropic 3dcodeverse`)")
        client = anthropic.Anthropic(api_key=key, timeout=900, max_retries=2)
        now = [{"type": "text", "text": "The model it replaces, seen from the -y side, a little to +x and above. It is a poor one: take from it only which way the thing faces."},
               _jpeg(Image.open(spec["current"]), 500)] if spec.get("current") else []
        messages = [{"role": "user", "content": [_jpeg(photo, 1200), {"type": "text", "text": brief(spec)}, *now, {"type": "text", "text": "Start with build."}]}]
        code, n, good, done, stop, spent, broken, t0 = "", 0, {}, None, "", 0.0, 0, time.time()
        system = SYSTEM + kit_help()
        ctx = 6000.0                                 # tokens of input so far, for the reservation
        while done is None:
            p = PRICES[self.model]
            room = self.max_usd - spent
            cost_in = ctx * p[2] / 1e6
            limit = min(MAX_OUTPUT, int((room - cost_in) / p[1] * 1e6))
            if limit < MIN_OUTPUT:
                stop = "object budget"
                break
            try:
                rid = self.budget.reserve(what, cost_in + limit * p[1] / 1e6)
            except BudgetError as e:
                stop = str(e)
                break
            usage = None
            try:
                with client.messages.stream(model=self.model, max_tokens=limit, system=system, tools=TOOLS,
                                            tool_choice={"type": "auto", "disable_parallel_tool_use": True},
                                            cache_control={"type": "ephemeral"}, output_config={"effort": self.effort},
                                            messages=messages) as s:
                    msg = s.get_final_message()
                usage = msg.usage
            except ValueError as e:                  # a tool call that is not JSON: ask again, the reservation stands
                broken += 1
                if broken > 2:
                    stop = f"call failed: {type(e).__name__}: {e}"[:300]
                    break
                spent += cost_in + 0.25 * limit * p[1] / 1e6
                continue
            except anthropic.APIError as e:
                stop = f"call failed: {type(e).__name__}: {e}"[:300]
                # the request may have been billed: the reservation stands
                break
            finally:
                if usage is not None:
                    spent += self.budget.settle(rid, what, self.model, usage)
            ctx = (usage.input_tokens + (usage.cache_creation_input_tokens or 0) + (usage.cache_read_input_tokens or 0)
                   + usage.output_tokens + 6000)
            messages.append({"role": "assistant", "content": msg.content})
            call = next((b for b in msg.content if b.type == "tool_use"), None)
            if msg.stop_reason in ("refusal", "max_tokens"):
                stop = msg.stop_reason
                break
            if call is None:
                if n and good:
                    stop = "stopped without finish"
                    break
                messages.append({"role": "user", "content": "Use the build tool."})
                continue
            inp = call.input if isinstance(call.input, dict) else {}
            content, err = None, False
            if call.name == "finish":
                if n >= self.min_builds:
                    done = inp
                    break
                content, err = [{"type": "text", "text": f"Too early: {self.max_builds - n} builds are left, and you name these faults yourself: "
                                 f"{inp.get('remaining_faults') or 'none given'}. Look again at the photograph beside the renders and fix the worst of them."}], True
            if content is not None:
                pass
            elif call.name == "build" and isinstance(inp.get("code"), str):
                code = inp["code"]
            elif call.name == "edit" and isinstance(inp.get("changes"), list) and code:
                new = code
                for i, c in enumerate(inp["changes"]):
                    k = new.count(c.get("old", "")) if isinstance(c, dict) and c.get("old") else 0
                    if k != 1:
                        content, err = [{"type": "text", "text": f"Change {i + 1}: the old text occurs {k} times; nothing was changed."}], True
                        break
                    new = new.replace(c["old"], str(c.get("new", "")))
                else:
                    code = new
            else:
                content, err = [{"type": "text", "text": "Invalid input for this tool."}], True
            if content is None:
                n += 1
                content, ok = self._build(work, spec, code, n)
                err = not ok
                if ok:
                    facts = json.loads((work / "facts.json").read_text())
                    good[n] = self.check(spec, facts)
                self.log(f"{what} build {n}: {'ok' if ok else 'failed'} {good.get(n, '')} ${spent:.2f}")
            left = self.max_builds - n
            content.append({"type": "text", "text": f"({left} builds and ${max(self.max_usd - spent, 0):.2f} left)"})
            messages.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": call.id, "content": content, "is_error": err}]})
            if left <= 0:
                stop = "build limit"
                break
        best = None
        if good:
            want = (done or {}).get("best_build")
            clean = [k for k, v in good.items() if not v]
            best = want if want in good else (max(clean) if clean else max(good))
        rec = {"id": spec["id"], "class": spec["class"], "model": self.model, "effort": self.effort, "builds": n, "best_build": best,
               "stopped": "finish" if done else stop, "remaining_faults": (done or {}).get("remaining_faults"),
               "usd": round(spent, 4), "seconds": round(time.time() - t0), "brief_faults": good.get(best) if best else None}
        if best:
            src = work / f"build_{best:02d}"
            for f in ("model.glb", "collision.glb", "model.py"):
                shutil.copy(src / f, out / f)
            facts = json.loads((src / "facts.json").read_text())
            rec.update({"size_m": [round(facts["max"][k] - facts["min"][k], 3) for k in range(3)], "min": facts["min"], "max": facts["max"],
                        "triangles": facts["triangles"], "parts": facts["parts"], "collision": facts["collision"],
                        "mass_kg": facts["meta"].get("mass_kg"), "materials": facts["meta"].get("materials"), "notes": facts["meta"].get("notes")})
        (out / "object.json").write_text(json.dumps(rec, indent=1, default=str))
        self.log(f"{what}: {rec['stopped']}, {n} builds, best {best}, ${spent:.2f}, {rec['seconds']} s")
        return rec


def variants(out: Path, seeds: int, timeout_s: float = 240.0) -> list[Path]:
    """The finished program run again for further seeds: model_s1.glb, model_s2.glb .."""
    out = Path(out).resolve()
    work = out / "variants"
    work.mkdir(exist_ok=True)
    shutil.copy(out / "model.py", work / "model.py")
    shutil.copy(out / "work" / "photo.png", work / "photo.png")
    made = [out / "model.glb"]
    for s in range(1, seeds):
        rc, _ = sandbox.run(work, "build.py", [str(s)], timeout_s)
        if rc == 0:
            dst = out / f"model_s{s}.glb"
            shutil.move(work / "model.glb", dst)
            made.append(dst)
    return made
