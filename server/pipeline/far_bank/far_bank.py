"""Far Bank stage: the far band of the photograph rebuilt as relief that wears the photograph.

Far off inside the photographed cone the pipeline stands generic fill where the photograph has a treeline, a quay
and buildings: rows of library trees, lengths of wall, house fronts, lamps. From the photograph's place that band is
where the eye sees the built scene and the photograph disagree (round, evenly spaced trees on a plain grey wall where
the picture has a dense, uneven canopy over a shaded quay). Here that fill gives way, inside the picture and beyond
`near_m`, to one relief (relief.py): the fill's own depth smoothed into a surface, each photographed crown bulging
toward the viewer by its measured width, the photograph's sky cut away, drawn unlit with the photograph's pixels.
Its trees therefore have the photograph's size, crown shape, density and colour; its quay band and building masses
are where the photograph has them.

Where a model stands in for something photographed, the photograph's own copy of that thing is taken off the layers
that wear the photograph: under a model in front of the band (a moored boat, a tree that stands apart) the relief's
texture is painted over; behind a far one (a landmark's card) the backdrop shell's texels are cut away, so that one
step to the side shows the model and the sky, not a second copy of it. Anything Panorama Foreground Inpainting took
out of the panorama (people, boats under way) is painted out of the relief's texture too.

General: decided from the scene's data (which models are repeated dressing, where the render puts them, what the
photograph shows there); a scene with no far fill in the picture is left as it is.

Reads:  SCENE, the photograph and its cone, PANORAMA_SKY_MASK, PANORAMA_FOREGROUND_MASK, the scene's meshes
Writes: SCENE (fill in the band taken away, the relief added), far_bank_relief (mesh), the backdrop's mesh (ghosts
        cut), far_bank (record); build/: the renders, overlays and the texture
Runs a photo-view render (render-scene, GPU) of the scene; costs no money.
"""
from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
from collections import Counter
from logging import Logger
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.far_bank import relief as rl
from pipeline.pipeline_context import ContextKey, PipelineContext
from pipeline.pipeline_stage import PipelineStage, PipelineStageConfiguration

RECORD = "far_bank"
MESH_KEY = "far_bank_relief"
ROOT = Path(__file__).resolve().parents[3]


class FarBankConfiguration(PipelineStageConfiguration):
    def __init__(self, name: str, device, torch_dtype: Any, log: Logger, keys=None, seed: int = 0, near_m: float = 50.0,
                 min_copies: int = 4, min_height_m: float = 1.5, width: int = 1500, step_px: int = 4, pull: float = 0.02,
                 pull_m: float = 0.5, crown_m: float = 0.0, behind_m: float = 40.0, edge_px: int = 6, min_band_px: int = 4000,
                 min_inside: float = 0.5, ghosts: bool = True, ghost_min_m: float = 200.0, timeout_s: float = 1800.0,
                 inpaint: str = "lama", sides: bool = False, edge_fade: float = 0.06,
                 judge: bool = True, judge_model: str = "claude-opus-5-5", judge_usd: float = 0.2, ledger: str = "", ledger_cap_usd: float = 4.0, side_turn: float = 0.85, side_near: float = 0.8):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        self.near_m, self.min_copies, self.min_height_m = float(near_m), int(min_copies), float(min_height_m)
        self.width, self.step_px, self.pull, self.pull_m = int(width), int(step_px), float(pull), float(pull_m)
        self.crown_m, self.behind_m, self.edge_px = float(crown_m), float(behind_m), int(edge_px)
        self.min_band_px, self.min_inside = int(min_band_px), float(min_inside)
        self.ghosts, self.ghost_min_m, self.timeout_s = bool(ghosts), float(ghost_min_m), float(timeout_s)
        self.inpaint = str(inpaint or "lama")             # lama | telea: what paints the photographed copies out
        self.sides, self.side_turn, self.side_near = bool(sides), float(side_turn), float(side_near)   # the band on past the picture's sides, from the panorama
        self.judge, self.judge_model, self.judge_usd = bool(judge), str(judge_model), float(judge_usd)   # the blind check
        self.ledger, self.ledger_cap_usd = str(ledger or ""), float(ledger_cap_usd)   # where its spend goes (default: the stage's spend.jsonl)
        self.edge_fade = float(edge_fade)                  # share of the picture's width over which the relief dissolves at its sides


def _jsonable(scene) -> dict:
    return json.loads(json.dumps(scene.encode(), default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))


def views_render(run_dir: Path, scene: dict, out: Path, width: int, timeout: float, side_yaw: float = 0.0) -> list:
    """The photo view as render-scene draws it (and, side_yaw > 0, a view turned that far to each side from the same
    place, the same lens), with each pixel's model and z-depth. One dict a view."""
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    sc = out / "scene.json"
    sc.write_text(json.dumps(scene))
    views = ["photo"] + ([f"orbit:{side_yaw:.2f}", f"orbit:{-side_yaw:.2f}"] if side_yaw > 0 else [])
    cmd = [sys.executable, str(ROOT / "scripts" / "render-scene.py"), str(run_dir), "--out", str(out), "--views", ",".join(views), "--width", str(width),
           "--ids", "--save-depth", "--no-grass", "--scene", str(sc)]
    res = subprocess.run(cmd, cwd=str(ROOT / "server"), capture_output=True, text=True, timeout=timeout, env=dict({"PYOPENGL_PLATFORM": "egl"}, **os.environ))
    if res.returncode != 0:
        raise RuntimeError("render failed: " + (res.stderr or res.stdout)[-800:])
    got = []
    for vi, v in enumerate(views):
        name = f"orbit_{vi:04d}" if v.startswith("orbit:") else v
        cam = rl.Camera.from_json(json.loads((out / f"{name}_camera.json").read_text()))
        ids = np.load(out / f"{name}_object_ids.npy")
        depth = np.load(out / f"{name}_depth.npy").astype(np.float32)

        def fit(a, cam=cam):
            if a.shape == (cam.h, cam.w):
                return a
            r = (np.arange(cam.h) * a.shape[0] / cam.h).astype(int)
            c = (np.arange(cam.w) * a.shape[1] / cam.w).astype(int)
            return a[r][:, c]
        got.append(dict(view=v, name=name, cam=cam, ids=fit(ids), depth=fit(depth), keys=json.loads((out / f"{name}_object_ids.json").read_text()),
                        image=np.asarray(Image.open(out / f"{name}.png").convert("RGB"))))
    return got


class FarBankStage(PipelineStage):
    @classmethod
    def config_class(cls):
        return FarBankConfiguration

    def run(self, context: PipelineContext) -> PipelineContext:
        task = self.create_progress(1)
        rec = {"version": 1, "built": False}
        try:
            self._run(context, rec)
        except Exception as e:  # noqa: BLE001
            import traceback
            self.log_warning(f"Far Bank: the scene stays as it was ({type(e).__name__}: {e})\n{traceback.format_exc()}")
            rec["why"] = f"{type(e).__name__}: {e}"
        self.finish_progress(task)
        if self.output is not None:
            (self.output / "record.json").write_text(json.dumps(rec, indent=1, default=str))
        context.add_object(RECORD, rec)
        return context

    def has_expected_output(self, context: PipelineContext) -> bool:
        return context.object(RECORD) is not None

    # ── the work ─────────────────────────────────────────────────────────────
    def _run(self, context, rec):
        from pipeline.object_modelling.selection import ENV, base_key, class_of, trs
        from pipeline.scene_continuity.anchor import Rays
        from util.captured_cone import captured_cone_from_context
        cfg: FarBankConfiguration = self.config
        scene, photo = context.input_scene(ContextKey.SCENE), context.input_image(ContextKey.INPUT)
        if scene is None or photo is None or self.output is None:
            rec["why"] = "no scene, no photograph, or files are not saved in this run"
            return
        cc = captured_cone_from_context(context, 4096, 2048)
        if cc is None:
            rec["why"] = "no photographed cone"
            return
        cam_pos = np.asarray(scene.extrinsics.translation, float)
        rays = Rays(cc.hfov_deg, cc.vfov_deg, cc.pitch_deg, float(cam_pos[1]))
        frame = rl.Frame(cam_pos, float(scene.skybox_rotation or 0.0))
        img = photo.image.convert("RGB")
        Wp, Hp = img.size
        run_dir = Path(getattr(context, "loaded_from", None) or self.output.parent)
        build = self.temp if self.temp is not None else self.output / "build"
        # the side views turn by most of the lens's own width, so that they meet the photograph's edge
        width = min(cfg.width, Wp)
        intr = context.input_intrinsics(ContextKey.INTRINSICS)
        fx = float(intr.fx) * width / float(intr.width) if intr is not None else width / (2 * math.tan(math.radians(30)))
        side = 2 * math.degrees(math.atan(0.5 * width / fx)) * cfg.side_turn if cfg.sides else 0.0
        renders = views_render(run_dir, _jsonable(scene), build / "before", width, cfg.timeout_s, side)

        # Which models are fill: repeated, tall dressing; everything else placed is kept.
        copies = Counter(base_key(o.mesh) for o in scene.objects if o.mesh)
        first, tall = {}, {}
        for o in scene.objects:
            if o.mesh and o.mesh not in first:
                first[o.mesh] = o
            if o.mesh:
                tall[o.mesh] = max(tall.get(o.mesh, 0.0), float(abs((o.scale or {}).get("y", 1.0))))
        fill_keys = set()
        for key, o in first.items():
            if o.name in ENV or str(o.name).startswith("formation") or getattr(o, "unlit", False) or key.startswith(MESH_KEY) or key.startswith("structure_"):
                continue
            m = context.mesh(key)
            if m is None:
                continue
            h = float(m.mesh.extents[1]) * tall[key]                    # its largest copy
            cls = class_of(key, o.name, getattr(o, "agent", None))
            if rl.is_fill(cls, copies[base_key(key)], h, cfg.min_copies, cfg.min_height_m):
                fill_keys.add(key)
            elif copies[base_key(key)] >= cfg.min_copies:
                rec.setdefault("not_fill", {})[key] = [cls, copies[base_key(key)], round(h, 2)]
        rec["fill_keys"] = sorted(fill_keys)

        # What each view's pixels show: the photograph (photo view) or the panorama round it (side views).
        photo_src = dict(rgb=np.asarray(img), ang=rl.Angles.of_rays(rays), painted=None, name="photo")
        pano_src = self._pano_source(context, float(cam_pos[1])) if len(renders) > 1 else None
        views = []
        for r in renders:
            src = photo_src if r["view"] == "photo" else pano_src
            if src is None:
                continue
            # Past the picture the panorama is outpainted: only the far band that goes on from the photograph's own
            # is worn from it (nearer, its guesses and the built bank part ways).
            near = cfg.near_m if src is photo_src else max(cfg.near_m, cfg.side_near * views[0]["rec"]["band_depth_m"]) if views else None
            if near is None:
                continue
            v = self._band(context, r, src, fill_keys, first, frame, rays, cfg, build, near)
            if v is not None:
                views.append(v)
        rec["views"] = {v["name"]: v["rec"] for v in views}
        if not views or views[0]["r"]["view"] != "photo":
            rec["why"] = "no far fill in the picture"
            self.log_info(f"Far Bank: left as it is ({rec['why']})")
            return
        as_was = list(scene.objects)
        for i, v in enumerate(views):
            key = MESH_KEY if i == 0 else f"{MESH_KEY}_{i}"
            self._add_relief(context, scene, key, v["V"], v["F"], v["uv"], v["texture"], v["r"]["cam"])
        # The fill the relief stands for gives way.
        gone = self._clear(context, scene, fill_keys, views, trs)
        rec.update(built=True, removed=gone, removed_total=int(sum(gone.values())))
        if cfg.ghosts:
            p = views[0]
            rec["ghosts"] = self._ghosts(context, scene, p["kept_vis"], p["unlit_vis"], p["r"]["depth"], p["s2r"], frame, rays, (Wp, Hp), trs, build)
        if cfg.judge:
            # Where the built bank already passes for the photograph's, its own photograph worn on a relief can read
            # worse (softer, flatter): an agent compares the photo view with and without it, blind, both ways round.
            after = views_render(run_dir, _jsonable(scene), build / "after", width, cfg.timeout_s)[0]
            rec["judge"] = j = self._judge(np.asarray(img), renders[0]["image"], after["image"])
            if j.get("keep") is False:
                ghosted = {o.mesh for o in scene.objects if o.mesh in (rec.get("ghosts") or {})}
                scene.objects = [o for o in as_was]                                   # the bank as it was, ghosts still cut
                rec.update(built=False, removed={}, removed_total=0, why="judged no better than the built bank (" + j.get("why", "")[:300] + ")")
                rec["ghosts_kept"] = sorted(ghosted)
        context.add_scene(ContextKey.SCENE, scene)
        self.log_info(f"Far Bank: relief in {len(views)} view(s) {rec['views']}, {rec['removed_total']} fill model(s) taken away "
                      f"{dict(gone)}; ghosts {rec.get('ghosts')}")

    def _judge(self, photo, before, after) -> dict:
        """Blind A/B of the photo view, twice with the order swapped: keep the relief when it wins on the mean score.
        Spend goes to the ledger with its own cap; without a key or budget the relief stays (and the record says so)."""
        from PIL import Image
        cfg: FarBankConfiguration = self.config
        try:
            import anthropic
            from pipeline.object_modelling.budget import Budget, BudgetError
            from pipeline.object_modelling.modeller import _jpeg
            from pipeline.scene_plan.client import resolve_anthropic_key
        except Exception as e:  # noqa: BLE001
            return dict(keep=None, why=f"no judge ({type(e).__name__})")
        key = resolve_anthropic_key()
        if not key:
            return dict(keep=None, why="no Anthropic key")
        ledger = Path(cfg.ledger) if cfg.ledger else self.output / "spend.jsonl"
        if not ledger.is_absolute():
            ledger = ROOT / ledger
        bud = Budget(ledger, cfg.ledger_cap_usd)
        client = anthropic.Anthropic(api_key=key)
        schema = {"type": "object", "required": ["A", "B", "better", "why"], "properties": {
            "A": {"type": "number"}, "B": {"type": "number"}, "better": {"type": "string", "enum": ["A", "B", "same"]}, "why": {"type": "string"}}}
        ims = {"before": Image.fromarray(before), "after": Image.fromarray(after)}
        rows, spent = [], 0.0
        for order in (("before", "after"), ("after", "before")):
            con = [{"type": "text", "text": "The photograph a 3D scene was rebuilt from:"}, _jpeg(Image.fromarray(photo), 900)]
            for label, n in zip("AB", order):
                con += [{"type": "text", "text": f"Version {label} of the scene, the same view:"}, _jpeg(ims[n], 1200)]
            con.append({"type": "text", "text": "Score each 0-10 for how far it passes for a real photograph of this place (5 = clearly CG but "
                        "coherent): its colours against the photograph's, and whether you can see where the photograph ends and the built "
                        "scene begins. Say which is better and why, naming what you see. Call the tool."})
            try:
                rid = bud.reserve("far_bank:judge", cfg.judge_usd / 2)
            except BudgetError as e:
                return dict(keep=None, why=f"budget: {e}", rows=rows, usd=round(spent, 4))
            try:
                m = client.messages.create(model=cfg.judge_model, max_tokens=2000, messages=[{"role": "user", "content": con}],
                                           tools=[{"name": "verdict", "description": "Record the scores.", "input_schema": schema}])
            except Exception as e:  # noqa: BLE001
                bud.settle(rid, "far_bank:judge", cfg.judge_model, None)
                return dict(keep=None, why=f"judge failed ({type(e).__name__}: {str(e)[:200]})", rows=rows, usd=round(spent, 4))
            spent += bud.settle(rid, "far_bank:judge", cfg.judge_model, m.usage)
            x = next((t.input for t in m.content if t.type == "tool_use"), None)
            if x:
                d = dict(zip("AB", order))
                rows.append(dict(before=float(x["AB"[order.index("before")]]), after=float(x["AB"[order.index("after")]]),
                                 better=d.get(x.get("better"), "same"), why=" ".join(str(x.get("why", "")).split())[:400]))
        if not rows:
            return dict(keep=None, why="the judge gave no verdict", usd=round(spent, 4))
        b = sum(r["before"] for r in rows) / len(rows)
        a = sum(r["after"] for r in rows) / len(rows)
        return dict(keep=bool(a > b), before=round(b, 2), after=round(a, 2), rows=rows, usd=round(spent, 4),
                    why=next((r["why"] for r in rows if r["better"] == ("before" if a <= b else "after")), rows[0]["why"]))

    def _pano_source(self, context, cam_y: float):
        """The panorama the terrain wears (objects taken out), for what the side views show; None without one."""
        pano = context.input_panorama(ContextKey.PANORAMA_TERRAIN)
        if pano is None:
            return None
        rgb = np.asarray(pano.rgb() if hasattr(pano, "rgb") else pano.image.convert("RGB"), np.uint8)
        return dict(rgb=rgb, ang=rl.Angles(-180.0, 180.0, -90.0, 90.0, cam_y), name="panorama")

    def _band(self, context, r, src, fill_keys, first, frame, rays, cfg, build, near_m):
        """One view's relief: the band, its surface, its mesh and its texture (from `src`); None when it has none."""
        from PIL import Image
        from pipeline.scene_continuity.grade import foliage
        cam, ids, depth = r["cam"], r["ids"], r["depth"]
        kinds = r["keys"]
        is_fill_id = np.zeros(len(kinds) + 1, bool)
        is_kept_id = np.zeros(len(kinds) + 1, bool)
        unlit_id = np.zeros(len(kinds) + 1, bool)
        for i, (kind, key) in enumerate(kinds, 1):
            own = key[:-4] if key.endswith("_far") and key not in first else key      # a far version stands for its model
            is_fill_id[i] = own in fill_keys
            is_kept_id[i] = own not in fill_keys and not own.startswith(MESH_KEY)
            unlit_id[i] = kind == "mesh_unlit"
        ids = np.clip(ids.astype(int), 0, len(kinds))
        fill_vis, kept_vis = is_fill_id[ids], is_kept_id[ids]
        ang, full = src["ang"], src["rgb"]
        Hf, Wf = full.shape[:2]
        # the source's pixels under the view, cropped to them (a panorama is large)
        r2s = rl.render_to_photo(cam, frame, ang, (Wf, Hf))
        ok = (r2s[0] >= 0) & (r2s[0] < Hf) & (r2s[1] >= 0) & (r2s[1] < Wf)
        if ok.mean() < 0.2:
            return None
        R0, R1 = int(max(np.floor(r2s[0][ok].min()) - 2, 0)), int(min(np.ceil(r2s[0][ok].max()) + 2, Hf - 1))
        C0, C1 = int(max(np.floor(r2s[1][ok].min()) - 2, 0)), int(min(np.ceil(r2s[1][ok].max()) + 2, Wf - 1))
        lo, up = ang.angles(C0 / Wf, R0 / Hf), ang.angles((C1 + 1) / Wf, (R1 + 1) / Hf)
        ang = rl.Angles(lo[0], up[0], lo[1], up[1], ang.cam_y)
        rgb = full[R0:R1 + 1, C0:C1 + 1]
        Hs, Ws = rgb.shape[:2]
        P = rgb.astype(np.float32) / 255.0
        yy, xx = np.mgrid[0:Hs, 0:Ws]
        lon, dep = ang.angles((xx + 0.5) / Ws, (yy + 0.5) / Hs)
        sky = context.input_sky_mask()
        coarse = rl.sample(np.asarray(sky, bool), (dep / 180.0 + 0.5) * sky.shape[0] - 0.5, (lon / 360.0 + 0.5) * sky.shape[1] - 0.5, False) \
            if sky is not None else np.zeros((Hs, Ws), bool)
        sky_s = rl.sky_of_photo(P, coarse.astype(bool))
        leaf_s = foliage(P)
        r2s = rl.render_to_photo(cam, frame, ang, (Ws, Hs))
        s2r = rl.photo_to_render(cam, frame, ang, (Ws, Hs))
        leaf_r = rl.sample(leaf_s, *r2s, False).astype(bool)
        sky_r = rl.sample(sky_s, *r2s, False).astype(bool)
        lum_r = rl.sample(P.mean(-1), *r2s, 0.0)
        b = rl.band(fill_vis, kept_vis, depth, leaf_r, sky_r, near_m)
        region, front, zb = b["region"], b["front"], b["zb"]
        if src["name"] != "photo":
            # a side view stands only where the photograph does not reach, and only as the photograph's band goes on
            from scipy.ndimage import binary_dilation, binary_propagation
            x, y = rl.picture_of(cam.world(*np.mgrid[0:cam.h, 0:cam.w], np.full((cam.h, cam.w), 100.0)), frame, rays)
            inside = (x >= 0) & (x <= 1) & (y >= 0) & (y <= 1)
            region &= ~inside
            region = binary_propagation(region & binary_dilation(inside, iterations=3), mask=region)
            front &= region
        name = r["name"]
        self._overlay(r["image"], region, front, build / f"band_{name}.png")
        if region.sum() < cfg.min_band_px:
            return None
        zmed = float(np.median(zb[region]))
        top = np.where(region.any(axis=0), np.argmax(region, axis=0).astype(float), np.nan)
        rc = cfg.crown_m if cfg.crown_m > 0 else rl.crown_radius_m(top, zmed, cam.fx)
        bulge = rl.crowns(leaf_r, lum_r, region, zb, cam.fx, rc)
        z = np.nan_to_num(zb * (1.0 - cfg.pull) - cfg.pull_m - bulge, nan=0.0, posinf=0.0, neginf=0.0)
        z = rl.behind_front(z, front, depth)
        V, F, I, J = rl.grid_mesh(cam, region, z, cfg.step_px)
        if not len(F):
            return None
        xf, yf = rl.picture_of(V, frame, ang)
        upx, upy = xf * Ws, yf * Hs
        region_s = rl.sample(region, *s2r, False).astype(bool)
        front_s = rl.sample(front, *s2r, False).astype(bool)
        alpha_s = region_s & ~sky_s & rl.under_crowns(region_s, leaf_s)
        c0, c1 = int(max(math.floor(upx.min()) - 2, 0)), int(min(math.ceil(upx.max()) + 2, Ws - 1))
        r0, r1 = int(max(math.floor(upy.min()) - 2, 0)), int(min(math.ceil(upy.max()) + 2, Hs - 1))
        paint = self._paint_mask(context, front_s, alpha_s, lon, dep)
        tex, painted = self._texture(rgb, alpha_s, paint, (r0, r1, c0, c1), cfg.inpaint, cfg.device, build / f"paint_{name}")
        clear_region = region
        if src["name"] == "photo" and cfg.edge_fade > 0:
            # At the picture's sides the relief dissolves in clumps over the built bank that goes on past it, which
            # stays there (no straight cut where the photograph ends); farther in, the fill gives way as before.
            alpha_s = alpha_s & ~rl.edge_fade(xx, Ws, cfg.edge_fade, cfg.seed)
            xr = rl.picture_of(cam.world(*np.mgrid[0:cam.h, 0:cam.w], np.full((cam.h, cam.w), 100.0)), frame, ang)[0]
            clear_region = region & (xr > 0.5 * cfg.edge_fade) & (xr < 1 - 0.5 * cfg.edge_fade)
        tex_a = alpha_s[r0:r1 + 1, c0:c1 + 1]
        tw, th = c1 - c0 + 1, r1 - r0 + 1
        uv = np.stack([(upx - c0) / tw, 1.0 - (upy - r0) / th], 1).clip(0.0, 1.0)
        texture = Image.fromarray(np.dstack([tex, (tex_a * 255).astype(np.uint8)]), "RGBA")
        texture.save(build / f"far_bank_texture_{name}.png")
        vrec = dict(source=src["name"], region_px=int(region.sum()), crown_radius_m=round(rc, 2), band_depth_m=round(zmed, 1),
                    faces=int(len(F)), texture=[tw, th], painted_px=int(painted), painter=self._painter)
        return dict(name=name, r=r, region=clear_region, zb=zb, V=V, F=F, uv=uv, texture=texture, rec=vrec, kept_vis=kept_vis,
                    unlit_vis=unlit_id[ids], s2r=rl.photo_to_render(cam, frame, rays, (Wf, Hf)) if src["name"] == "photo" else None)

    # ── parts ────────────────────────────────────────────────────────────────
    @staticmethod
    def _overlay(image, region, front, path):
        from PIL import Image
        a = np.asarray(image, np.float32).copy()
        h, w = region.shape
        if a.shape[:2] != (h, w):
            a = np.asarray(Image.fromarray(a.astype(np.uint8)).resize((w, h)), np.float32)
        a[region] = 0.5 * a[region] + 0.5 * np.array([255, 0, 255])
        a[front] = 0.5 * a[front] + 0.5 * np.array([0, 255, 255])
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(a.astype(np.uint8)).save(path)

    def _paint_mask(self, context, front_s, alpha_s, lon, dep):
        """Source pixels to paint over: under the models in front of the band, and whatever the panorama had taken out
        (people, boats under way). lon, dep: each source pixel's direction, degrees."""
        from scipy.ndimage import binary_dilation
        m = binary_dilation(front_s, iterations=3)
        fg = context.input_image(ContextKey.PANORAMA_FOREGROUND_MASK)
        if fg is not None:
            f = np.asarray(fg.image.convert("L")) > 127
            got = rl.sample(f, (dep / 180.0 + 0.5) * f.shape[0] - 0.5, (lon / 360.0 + 0.5) * f.shape[1] - 0.5, False)
            m |= binary_dilation(got.astype(bool), iterations=2)
        return m & binary_dilation(alpha_s, iterations=2)

    _painter = "none"

    def _texture(self, photo_u8, alpha_p, paint, box, method, device, work):
        """The band's crop of the photograph: painted over where asked (LaMa, which continues the bank's own
        texture into the hole; OpenCV's Telea fill when LaMa cannot run), the rim of the cut-out given the colour
        inside it."""
        import cv2
        from pipeline.terrain.far_field_backdrop import defringe
        r0, r1, c0, c1 = box
        rgb = np.ascontiguousarray(photo_u8[r0:r1 + 1, c0:c1 + 1, :3])
        m = paint[r0:r1 + 1, c0:c1 + 1]
        n = int(m.sum())
        if n and method == "lama":
            try:
                from pipeline.ground_objects.clean import _paint
                from pipeline.inpainting.inpainting import InPainting, InPaintingType
                import torch
                work.mkdir(parents=True, exist_ok=True)
                inp = InPainting(device=device, torch_dtype=torch.bfloat16, type=InPaintingType.LAMA)
                try:
                    # LaMa sees some context round the holes: the crop padded by the photograph's own rows
                    pad = 64
                    R0, R1 = max(r0 - pad, 0), min(r1 + pad, photo_u8.shape[0] - 1)
                    big = np.ascontiguousarray(photo_u8[R0:R1 + 1, c0:c1 + 1, :3])
                    bm = np.zeros(big.shape[:2], bool)
                    bm[r0 - R0:r0 - R0 + m.shape[0]] = m
                    got = _paint(inp, big, bm, "", work, 1, 0)
                    rgb = np.where(m[..., None], got[r0 - R0:r0 - R0 + m.shape[0]], rgb).astype(np.uint8)
                    self._painter = "lama"
                finally:
                    inp.close()
            except Exception as e:  # noqa: BLE001
                self.log_warning(f"Far Bank: LaMa could not paint ({type(e).__name__}: {e}); Telea instead")
                method = "telea"
        if n and method != "lama":
            rgb = cv2.inpaint(rgb, m.astype(np.uint8) * 255, 7, cv2.INPAINT_TELEA)
            self._painter = "telea"
        a = alpha_p[r0:r1 + 1, c0:c1 + 1].astype(np.float32)
        rgb, _ = defringe(rgb, a, grow=2, erode=1)
        return rgb, n

    @staticmethod
    def _add_relief(context, scene, key, V, F, uv, texture, cam):
        import trimesh
        from scene.mesh import Mesh
        from scene.object import Object3D
        n = cam.pos - V
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
        material = trimesh.visual.material.PBRMaterial(baseColorTexture=texture, metallicFactor=0.0, roughnessFactor=1.0,
                                                       alphaMode="MASK", alphaCutoff=0.5, doubleSided=True)
        tm = trimesh.Trimesh(vertices=V, faces=F, vertex_normals=n, process=False,
                             visual=trimesh.visual.TextureVisuals(uv=uv, material=material))
        context.add_mesh(key, Mesh(tm))
        scene.objects = [o for o in scene.objects if o.mesh != key]
        o = Object3D.mesh(key, 0.0, 0.0, 0.0)
        o.name, o.unlit = key, True
        scene.add_object(o)

    def _clear(self, context, scene, fill_keys, views, trs) -> dict:
        """Take away each fill model the relief now stands for: beyond near_m, most of its outline (as the views see
        it, one view's relief joining the next) over the band, and not far behind it. A model mostly outside every
        view's relief (across the picture's outer edge) stays."""
        from scipy.ndimage import binary_dilation
        cfg: FarBankConfiguration = self.config
        grown = [binary_dilation(v["region"], iterations=cfg.step_px + 2) for v in views]
        bounds, keep, gone = {}, [], Counter()
        for o in scene.objects:
            k = o.mesh or ""
            if k not in fill_keys:
                keep.append(o)
                continue
            if k not in bounds:
                bounds[k] = np.asarray(context.mesh(k).mesh.bounds, float)
            M = trs(tuple(float(o.position[a]) for a in "xyz"), tuple(float((o.rotation or {}).get(a, 0.0)) for a in "xyz"),
                    tuple(float((o.scale or {}).get(a, 1.0)) for a in "xyz"))
            covered, near_ok = 0.0, False
            for v, g in zip(views, grown):
                cam, zb = v["r"]["cam"], v["zb"]
                box = rl.instance_box(cam, M, bounds[k])
                if box is None:
                    continue
                ra, rb, ca, cb, zm = box
                area = max((rb - ra + 1) * (cb - ca + 1), 1.0)
                rr = np.arange(max(int(ra), 0), min(int(rb), cam.h - 1) + 1)
                cc = np.arange(max(int(ca), 0), min(int(cb), cam.w - 1) + 1)
                if not len(rr) or not len(cc) or zm < cfg.near_m:
                    continue
                part = g[np.ix_(rr, cc)]
                if not part.any():
                    continue
                covered += float(part.sum()) / area          # the views' reliefs do not overlap
                ys, xs = np.nonzero(part)
                mid = zb[rr[int(np.median(ys))], cc[int(np.median(xs))]]
                near_ok |= bool(np.isfinite(mid) and zm <= float(mid) + cfg.behind_m)
            if covered >= cfg.min_inside and near_ok:
                gone[k] += 1
            else:
                keep.append(o)
        scene.objects = keep
        return dict(gone)

    def _ghosts(self, context, scene, kept_vis, unlit_vis, depth, p2r, frame, rays, photo_wh, trs, build) -> dict:
        """The backdrop shells' own copies of far models cut away: texels whose direction a far kept model (or a card
        of the photograph) covers in the photo view become transparent, so the sky shows round the model, not its twin."""
        from PIL import Image
        from scipy.ndimage import binary_dilation
        from scene.mesh import Mesh
        cfg: FarBankConfiguration = self.config
        stand = kept_vis & (depth > 0) & ((depth >= cfg.ghost_min_m) | unlit_vis)
        if not stand.any():
            return {}
        Wp, Hp = photo_wh
        stand_p = binary_dilation(rl.sample(stand, *p2r, False).astype(bool), iterations=4)
        out = {}
        for o in scene.objects:
            if o.name not in ("backdrop",) or not getattr(o, "unlit", False) or not o.mesh:
                continue
            m = context.mesh(o.mesh)
            mat = getattr(getattr(m.mesh, "visual", None), "material", None) if m is not None else None
            tex = getattr(mat, "baseColorTexture", None)
            uv = getattr(m.mesh.visual, "uv", None) if m is not None else None
            if tex is None or uv is None:
                continue
            M = trs(tuple(float(o.position[a]) for a in "xyz"), tuple(float((o.rotation or {}).get(a, 0.0)) for a in "xyz"),
                    tuple(float((o.scale or {}).get(a, 1.0)) for a in "xyz"))
            Vw = np.c_[np.asarray(m.mesh.vertices, float), np.ones(len(m.mesh.vertices))] @ M.T
            xf, yf = rl.picture_of(Vw[:, :3], frame, rays)
            ppx, ppy = xf * Wp, yf * Hp
            inside = (ppx > -50) & (ppx < Wp + 50) & (ppy > -50) & (ppy < Hp + 50)
            Fc = np.asarray(m.mesh.faces)
            Fc = Fc[inside[Fc].all(axis=1)]
            if not len(Fc):
                continue
            t = np.asarray(tex.convert("RGBA")).copy()
            Ht, Wt = t.shape[:2]
            uvp = np.stack([np.asarray(uv)[:, 0] * Wt, (1.0 - np.asarray(uv)[:, 1]) * Ht], 1)
            att, have = rl.uv_raster(uvp, Fc, np.stack([ppx, ppy], 1), (Ht, Wt))
            hit = have & rl.sample(stand_p, att[..., 1] - 0.5, att[..., 0] - 0.5, False).astype(bool) & (t[..., 3] > 0)
            n = int(hit.sum())
            if not n:
                continue
            t[hit, 3] = 0
            m2 = copy.deepcopy(m)
            m2.mesh.visual.material.baseColorTexture = Image.fromarray(t, "RGBA")
            context.add_mesh(o.mesh, Mesh(m2.mesh) if not isinstance(m2, Mesh) else m2)
            Image.fromarray(t).save(build / f"ghosts_{o.mesh}.png")
            out[o.mesh] = n
        return out
