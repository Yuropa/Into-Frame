"""Ground Objects stage: what the walkable ground's texture shows lying on it, made 3D.

After Scene Review, before Scene Graph (the scene is final; the graph, physics blocks, sounds and bundle then
describe the new objects). The ground under and round the viewer is the splat material's near-ground plate, a
seamless tile a few tens of metres across centred on the camera. Generated or photographed, it carries stones,
tufts, sticks painted flat, which look wrong the moment one stands on them. This stage:

  1. analyses the plate (analyse.py): an agent names the kinds of thing in it that should be 3D and the bare
     ground under them; SAM 2.1 outlines everything and CLIP names each outline; the agent checks the outlines;
     each kind is measured (count, widths, colour, coverage) at the plate's own scale;
  2. has each kept kind modelled by Object Modelling's agent (models.py), several individuals per kind;
  3. paints the modelled kinds out of the plate (clean.py, FLUX.1-Fill, seamless), and makes its PBR map again;
  4. puts the things back in 3D (scatter.py) where the plate had them, with the plate's chance of being seen
     there, sized as measured, set on the height map; stones get a convex collider; colours are held to the
     plate's colour under the outlines.

Reads:  TERRAIN_MATERIAL, HEIGHT_MAP, HEIGHT_MAP_PARAMS, SCENE, INPUT (the photograph's ground for the survey)
Writes: TERRAIN_MATERIAL (the cleaned plate), SCENE (+ the copies), ground_<kind>[_vN] and their _physics meshes;
        files: ground_objects.json, native/<key>.glb (the bundle carries them as modelled), the outlines, the plate.
Costs real money (the survey, the check, the models): at most `max_usd`. A failure is a warning, never a failed
run, and leaves the plate and the scene as they were. A kind that cannot be modelled stays in the texture.
"""
from __future__ import annotations

import json
from logging import Logger
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.pipeline_context import ContextKey, PipelineContext
from pipeline.pipeline_stage import PipelineStage, PipelineStageConfiguration

FILE = "ground_objects.json"


class GroundObjectsConfiguration(PipelineStageConfiguration):
    def __init__(self, name: str, device, torch_dtype: Any, log: Logger, keys=None, seed: int = 0, max_usd: float = 2.0,
                 model: str = "claude-sonnet-5-5", per_kind_usd: float = 0.45, max_builds: int = 4, variants: int = 4,
                 max_kinds: int = 3, min_count: int = 8, min_right: float = 0.6, reach_m: float = 25.0,
                 rock_triangles: int = 900, plant_triangles: int = 2500, inpaint_steps: int = 28, ledger: str = "",
                 inpaint: str = "lama", detect_device: str = "", inpaint_device: str = "", sam_points: int = 32,
                 measure_views: str = "down,orbit:90/-35,orbit:270/-35", measure_width: int = 900, measure_rounds: int = 2):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        self.max_usd, self.model, self.per_kind_usd = float(max_usd), str(model), float(per_kind_usd)
        self.max_builds, self.variants, self.max_kinds = int(max_builds), int(variants), int(max_kinds)
        self.min_count, self.min_right, self.reach_m = int(min_count), float(min_right), float(reach_m)
        self.rock_triangles, self.plant_triangles = int(rock_triangles), int(plant_triangles)
        self.inpaint_steps, self.ledger = int(inpaint_steps), str(ledger or "")
        self.inpaint, self.sam_points = str(inpaint), int(sam_points)
        self.detect_device, self.inpaint_device = str(detect_device or ""), str(inpaint_device or "")   # "" -> the stage's device
        # the models' colours measured as the viewer draws them (render-scene) against the ground round them
        self.measure_views, self.measure_width, self.measure_rounds = str(measure_views or ""), int(measure_width), int(measure_rounds)


def near_layer(splat) -> int | None:
    """The near-ground plate: the tiled layer kept out of the macro colour (it carries the photograph's colour)."""
    for i, l in enumerate(splat.layers):
        if not l.equirect and not getattr(l, "macro", True):
            return i
    return None


def gain_for(target_srgb, glb_path, fit: dict | None = None) -> list[float] | None:
    """A first per-channel gain: the model's mean albedo to the colour the plate had under the outlines. The ground
    and the model are lit alike, so this is near; measure_gains() then sets it from a render."""
    from pipeline.object_modelling import glb
    m = glb.mean_colour(glb.Reader(glb_path), leaves=False)
    if m is None:
        return None
    t = glb.to_linear(np.asarray(target_srgb, float) / 255.0)
    return [round(float(v), 3) for v in np.clip(t / np.maximum(m, 1e-3), 0.3, 3.0)]


def _lin(srgb01: np.ndarray) -> np.ndarray:
    c = np.asarray(srgb01, np.float64)
    return np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)


def _render(run_dir: Path, stage: str, scene_doc: dict, out: Path, views: str, width: int, mesh_dir: Path | None, timeout: float) -> list:
    """render-scene of the run as `stage` found it (--before-stage), the scene `scene_doc`, with object ids:
    [(linear rgb H x W x 3, ids H x W, [key per id - 1])] per view."""
    import os
    import subprocess
    import sys
    from PIL import Image
    root = Path(__file__).resolve().parents[3]
    out.mkdir(parents=True, exist_ok=True)
    sc = out / "scene.json"
    sc.write_text(json.dumps(scene_doc, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))
    cmd = [sys.executable, str(root / "scripts" / "render-scene.py"), str(run_dir), "--out", str(out), "--views", views, "--width", str(width),
           "--ids", "--no-grass", "--scene", str(sc), "--before-stage", stage] + (["--mesh-dir", str(mesh_dir)] if mesh_dir else [])
    res = subprocess.run(cmd, cwd=str(root / "server"), capture_output=True, text=True, timeout=timeout,
                         env=dict({"PYOPENGL_PLATFORM": "egl"}, **os.environ))
    if res.returncode != 0:
        raise RuntimeError("render failed: " + (res.stderr or res.stdout)[-600:])
    frames = []
    for ids_f in sorted(out.glob("*_object_ids.npy")):
        stem = ids_f.name[:-len("_object_ids.npy")]
        if not (out / f"{stem}.png").is_file():
            continue
        ids = np.load(ids_f)
        names = json.loads((out / f"{stem}_object_ids.json").read_text())
        # render-scene's ids: pixel value i + 1 is names[i], a [kind, key] pair
        owner = [str(n[-1] if isinstance(n, (list, tuple)) else n) for n in names]
        rgb = _lin(np.asarray(Image.open(out / f"{stem}.png").convert("RGB").resize(ids.shape[::-1]), np.float64) / 255.0)
        frames.append((stem, rgb, ids, owner))
    return frames


def _blob_ratios(rgb: np.ndarray, blob: np.ndarray, ground: np.ndarray, erode: int, ring: int) -> list:
    """Per blob of `blob`: the mean colour inside (eroded by `erode` px) over the median of the `ground` pixels in
    a ring `ring` px wide round it; [(ratio rgb, pixels)]."""
    from scipy.ndimage import binary_dilation, binary_erosion, label
    lab, n = label(blob)
    out = []
    for b in range(1, n + 1):
        m = lab == b
        inner = binary_erosion(m, iterations=erode) if erode else m
        if inner.sum() < 12:
            continue
        band = binary_dilation(m, iterations=ring) & ~m & ground
        if band.sum() < 12:
            continue
        out.append((rgb[inner].mean(0) / np.maximum(np.median(rgb[band], 0), 1e-4), int(inner.sum())))
    return out


def measure_gains(run_dir: Path, stage: str, scene_before: dict, scene, keys: list[str], meshes: dict, out: Path, views: str,
                  width: int, log=print, timeout: float = 1800, ref: dict | None = None, kind_of: dict | None = None) -> tuple[dict, dict]:
    """Each model's colour as the viewer draws it, set to how the viewer drew the thing it replaces.

    render-scene draws the run as this stage found it -- the ground texture with the things still painted in --
    twice from a few views looking down near the viewer: without the new models (the reference), and with them
    (their pixels known from --ids). The models stand where the texture had the things, so a model's pixels in the
    second render, eroded, are the painted thing's in the reference. For each model, per blob: the painted thing
    against the ground round it (reference; pooled over the models of one kind, `kind_of`, which all stand in for
    the same painted things), and the model against the ground round it (now); both renders draw the
    ground with the same light, shade, harmonisation and colour grade, so the model is right when the two ratios
    agree, and its gain is multiplied by reference / now (medians over the blobs). A model too few pixels show takes
    the mean correction. -> ({key: [r, g, b] correction}, the reference ratios to pass back in on the next round)."""
    md = out / "meshes"
    md.mkdir(parents=True, exist_ok=True)
    for k, mesh in meshes.items():
        if not (md / f"{k}.glb").is_file():
            mesh.save(md / f"{k}.glb")
    now = _render(run_dir, stage, scene.encode(), out / "with", views, width, md, timeout)
    before = None
    if ref is None:
        before = {stem: rgb for stem, rgb, _, _ in _render(run_dir, stage, scene_before, out / "reference", views, width, None, timeout)}
    want, have = {k: [] for k in keys}, {k: [] for k in keys}
    for stem, rgb, ids, owner in now:
        ground = ids == 0
        ring = max(4, ids.shape[1] // 80)
        for k in keys:
            ks = [i + 1 for i, n in enumerate(owner) if n == k]
            if not ks:
                continue
            m = np.isin(ids, ks)
            if m.sum() < 30:
                continue
            have[k] += _blob_ratios(rgb, m, ground, 0, ring)
            if before is not None and stem in before:
                want[k] += _blob_ratios(before[stem], m, np.ones_like(ground), 2, ring)
    if ref is None:
        # only where the reference shows a painted thing (it stands out from the ground round it by a tenth or
        # more): a model can stand past the textured ground, or where the outline was a clod; weighted by pixels,
        # so the near, well-seen ones count most
        def pick(rows):
            lum = lambda r: float(np.dot(r, [0.2126, 0.7152, 0.0722]))  # noqa: E731
            seen = [(r, n) for r, n in rows if abs(np.log(max(lum(r), 1e-4))) >= np.log(1.1)]
            rows = seen or rows
            w = np.array([n for _, n in rows], float)
            R = np.array([r for r, _ in rows])
            o = np.argsort(R @ [0.2126, 0.7152, 0.0722])
            c = np.cumsum(w[o]) / w.sum()
            return R[o][int(np.searchsorted(c, 0.5))]           # the pixel-weighted median blob
        kind_of = kind_of or {k: k for k in keys}
        pooled = {}
        for k in keys:
            pooled.setdefault(kind_of.get(k, k), []).extend(want[k])
        ref = {k: pick(pooled[kind_of.get(k, k)]) for k in keys if pooled.get(kind_of.get(k, k))}
        if ref:
            allr = pick([x for k in keys for x in want[k]])
            for k in keys:
                ref.setdefault(k, allr)
    corr, seen = {}, []
    for k in keys:
        if not have[k] or k not in ref:
            continue
        h = np.median(np.array([r for r, _ in have[k]]), 0)
        corr[k] = np.clip(np.asarray(ref[k]) / np.maximum(h, 1e-4), 0.33, 3.0)
        seen.append(k)
        log(f"ground objects: {k} drawn {np.round(h, 2).tolist()} of the ground round it, the painted ones it replaces "
            f"{np.round(ref[k], 2).tolist()} ({len(have[k])} blobs)")
    if seen:
        mean = np.exp(np.mean([np.log(corr[k]) for k in seen], 0))
        for k in keys:
            corr.setdefault(k, mean)
    return {k: [round(float(v), 4) for v in c] for k, c in corr.items()}, ref


class GroundObjectsStage(PipelineStage):
    @classmethod
    def config_class(cls):
        return GroundObjectsConfiguration

    def run(self, context: PipelineContext) -> PipelineContext:
        cfg: GroundObjectsConfiguration = self.config
        task = self.create_progress(1)
        try:
            if self.output is None:
                self.log_info("Ground Objects: files are not saved in this run; nothing done")
                return context
            self._run(context, cfg, lambda f: self.update_progress(task, 0.99 * f))
        except Exception as e:  # noqa: BLE001
            import traceback
            self.log_warning(f"Ground Objects: the ground stays as it was ({type(e).__name__}: {e})\n{traceback.format_exc()[-1500:]}")
        finally:
            self.finish_progress(task)
        return context

    def _run(self, context, cfg, progress):
        from pipeline.ground_objects import analyse, clean, models as modelling, scatter
        from pipeline.object_modelling import glb
        from pipeline.object_modelling.budget import Budget
        from scene.mesh import Mesh
        splat = context.input_splat_material(ContextKey.TERRAIN_MATERIAL)
        hm = context.input_depth(ContextKey.HEIGHT_MAP)
        params = context.input_object(ContextKey.HEIGHT_MAP_PARAMS) or {}
        scene = context.input_scene(ContextKey.SCENE)
        if splat is None or hm is None or scene is None:
            self.log_info("Ground Objects: no terrain material, height map or scene; nothing done")
            return
        li = near_layer(splat)
        if li is None:
            self.log_info("Ground Objects: the terrain has no near-ground plate; nothing done")
            return
        out = self.output
        super().clean_up()
        out.mkdir(parents=True, exist_ok=True)
        layer = splat.layers[li]
        grid = float(params.get("grid_size_meters", 200.0))
        tile = layer.tile.convert("RGBA")
        mpp = grid / float(layer.tile_factor) / tile.width
        eye = np.asarray(scene.encode()["extrinsics"]["translation"], float).ravel()
        budget = Budget(Path(cfg.ledger) if cfg.ledger else out / "spend.jsonl", cfg.max_usd)
        rec = {"layer": layer.name, "tile_px": list(tile.size), "m_per_px": mpp, "tile_m": tile.width * mpp}
        image = context.input_image(ContextKey.INPUT)
        ground_photo = None
        if image is not None:
            p = image.image.convert("RGB")
            ground_photo = p.crop((0, int(p.height * 0.55), p.width, p.height))
        rgb_tile = tile.convert("RGB")
        rgb_tile.save(out / "plate_before.png")

        survey = analyse.survey(rgb_tile, mpp, ground_photo, budget, out / "survey.json", cfg.model, log=self.log_info)
        kinds = survey["kinds"][:4]
        rec["survey"] = survey
        if not kinds:
            self._write(out, rec, "nothing on the plate to make 3D")
            return
        found = analyse.detect_cached(rgb_tile, kinds, mpp, cfg.detect_device or str(cfg.device), out, log=self.log_info,
                                      progress=lambda f: progress(0.25 * f), points=cfg.sam_points)
        analyse.overlay(rgb_tile, found, kinds).save(out / "outlines.jpg", quality=88)
        stats = analyse.stats(rgb_tile, found, kinds, mpp)
        area = (tile.width * mpp) ** 2
        for s in stats:
            s["area_m2"] = area
        rec["stats"] = stats
        checked = analyse.verify(rgb_tile, found, kinds, budget, out / "verify.json", cfg.model, log=self.log_info) if found else {}
        rec["verify"] = {kinds[i]["name"]: v for i, v in checked.items()}
        keep = [i for i in range(len(kinds))
                if stats[i].get("count", 0) >= cfg.min_count and (checked.get(i) or {}).get("keep")
                and float((checked.get(i) or {}).get("right_fraction") or 0) >= cfg.min_right]
        keep = sorted(keep, key=lambda i: -stats[i].get("coverage", 0))[:cfg.max_kinds]
        rec["kept_kinds"] = [kinds[i]["name"] for i in keep]
        progress(0.3)
        if not keep:
            self._write(out, rec, "no kind passed the check")
            return

        made: dict[int, list] = {}
        for n, i in enumerate(keep):
            k = kinds[i]
            tri = cfg.plant_triangles if k["kind"] == "plant" else cfg.rock_triangles
            try:
                ms = modelling.build(k, stats[i], rgb_tile, found, i, out, budget, cfg.model, cfg.per_kind_usd, cfg.max_builds,
                                     cfg.variants, tri, log=self.log_info)
            except Exception as e:  # noqa: BLE001
                self.log_warning(f"Ground Objects: {k['name']} not modelled ({type(e).__name__}: {e})")
                ms = []
            if ms:
                made[i] = ms
            progress(0.3 + 0.35 * (n + 1) / len(keep))
        rec["models"] = {kinds[i]["name"]: [m["key"] for m in ms] for i, ms in made.items()}
        if not made:
            self._write(out, rec, "no kind could be modelled; the plate stays as it was")
            return

        # the modelled kinds out of the plate
        mask = analyse.union_mask(found, (tile.height, tile.width), set(made), grow=2, grow_frac=0.3)
        cleaned = clean.clean(tile, mask, survey.get("bare_ground") or "bare ground", cfg.inpaint_device or cfg.device, out / "inpaint",
                              cfg.inpaint_steps, self.seed, method=cfg.inpaint, log=self.log_info, progress=lambda f: progress(0.65 + 0.25 * f))
        cleaned.convert("RGB").save(out / "plate_after.png")
        layer.tile = cleaned
        if layer.pbr is not None:
            from util.material_maps import terrain_layer_pbr
            layer.pbr = terrain_layer_pbr(cleaned, layer.smoothness, wrap=True)
        context.add_splat_material(ContextKey.TERRAIN_MATERIAL, splat)
        rec["painted_out"] = round(float(mask.mean()), 4)

        # the models into the context, with a convex collider for stones and their colours held to the plate's
        import trimesh
        lighting = scene.lighting
        fit = lighting.fit if lighting is not None else None
        meshes = {}
        for i, ms in made.items():
            for m in ms:
                mesh = glb.single(m["glb"], 1024)
                meshes[m["key"]] = mesh
                context.add_mesh(m["key"], mesh)
                if kinds[i]["kind"] == "rock":
                    hull = trimesh.convex.convex_hull(np.asarray(mesh.mesh.vertices))
                    context.add_mesh(m["key"] + "_physics", Mesh(hull))
                    m["physics"] = m["key"] + "_physics"
                g = gain_for(stats[i]["colour_srgb"], m["glb"], fit)
                if fit is not None and g is not None:
                    fit["object_gains"] = dict(fit.get("object_gains") or {}, **{m["key"]: g})
                m["gain"] = g
        rec["gains"] = {m["key"]: m.get("gain") for ms in made.values() for m in ms}

        share = lambda X, Z: scatter.layer_share(splat, li, X, Z, grid)  # noqa: E731
        spots = scatter.places([f for f in found if f["kind"] in made], tile.size, layer.tile_factor, grid, (eye[0], eye[2]),
                               cfg.reach_m, share, self.seed)
        # the bare ground's material (physics/ground.py), named by the survey: how far a stone's weight sets it in
        from physics import ground as ground_physics
        gmat = ground_physics.material_of(survey.get("bare_ground") or "")
        rec["ground_material"] = gmat
        scene_before = json.loads(json.dumps(scene.encode(), default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))
        objs = scatter.objects(spots, made, kinds, hm.depth.astype(np.float32), grid, self.seed,
                               ground=ground_physics.MATERIALS.get(gmat) if gmat else None)
        scene.objects = list(scene.objects) + objs
        if objs and cfg.measure_views and fit is not None:
            # the colours as the viewer draws them, against how it drew the painted things (measure_gains)
            run_dir = Path(getattr(context, "loaded_from", None) or out.parent)
            rec["measured"], ref = [], None
            for rnd in range(cfg.measure_rounds):
                try:
                    corr, ref = measure_gains(run_dir, self.name, scene_before, scene, [m["key"] for ms in made.values() for m in ms], meshes,
                                              out / "measure" / f"round_{rnd}", cfg.measure_views, cfg.measure_width, log=self.log_info, ref=ref,
                                              kind_of={m["key"]: kinds[i]["name"] for i, ms in made.items() for m in ms})
                except Exception as e:  # noqa: BLE001
                    self.log_warning(f"Ground Objects: colours not measured ({type(e).__name__}: {e})")
                    break
                if not corr:
                    self.log_info("Ground Objects: no model seen in the measuring views; first gains kept")
                    break
                gains = dict(fit.get("object_gains") or {})
                for k, c in corr.items():
                    g0 = np.asarray(gains.get(k) or [1.0, 1.0, 1.0], float)
                    gains[k] = [round(float(v), 3) for v in np.clip(g0 * np.asarray(c), 0.2, 6.0)]
                fit["object_gains"] = gains
                rec["measured"].append(corr)
                if max(abs(np.log(np.asarray(c))).max() for c in corr.values()) < 0.05:
                    break
            for ms in made.values():
                for m in ms:
                    m["gain"] = (fit.get("object_gains") or {}).get(m["key"], m.get("gain"))
            rec["gains"] = {m["key"]: m.get("gain") for ms in made.values() for m in ms}
        context.add_scene(ContextKey.SCENE, scene)
        counts = {}
        for o in objs:
            counts[o.mesh] = counts.get(o.mesh, 0) + 1
        rec["placed"] = {kinds[i]["name"]: sum(counts.get(m["key"], 0) for m in ms) for i, ms in made.items()}
        rec["colliders"] = sum(1 for o in objs if o.physics_mesh)
        self._write(out, rec, f"{len(objs)} object(s) placed")
        self.log_info(f"Ground Objects: {rec['placed']} placed ({rec['colliders']} with colliders), {100 * rec['painted_out']:.1f} % of the plate "
                      f"painted out, ${budget.spent():.2f}")

    def _write(self, out: Path, rec: dict, result: str):
        rec["result"] = result
        (out / FILE).write_text(json.dumps(rec, indent=1, default=str))
        self.log_info(f"Ground Objects: {result}")

    def has_expected_output(self, context: PipelineContext) -> bool:
        return self.output is not None and (self.output / FILE).is_file()

    def contribute_report(self, context: PipelineContext):
        from pipeline.report.report_section import ReportSection
        f = self.output / FILE if self.output is not None else None
        if f is None or not f.is_file():
            return None
        rec = json.loads(f.read_text())
        return ReportSection(stage_name=self.name, title="Ground Objects",
                             body="What the ground texture round the viewer showed lying on it, painted out and made 3D.",
                             stats={"result": rec.get("result"), "kinds": ", ".join(rec.get("kept_kinds") or []) or "none",
                                    "placed": json.dumps(rec.get("placed") or {})})
