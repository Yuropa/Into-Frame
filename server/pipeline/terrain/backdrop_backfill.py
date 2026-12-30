"""Backdrop Backfill stage: what was taken out of the panorama for a model that was never placed, put back.

Panorama Foreground Inpainting takes every tree, building and rock it finds out of the panorama, so that each can
stand as its own model; the Far Field Backdrop leaves their pixels to those models. Scene Generation then places
only some of them: a detection in the outpainted part of the sphere, one measured as sky, one too far for its class
or of no determinate kind is skipped. Where none stands, the eye sees the sky through the backdrop (a tree-shaped
hole in a far hillside) or the eraser's own fill (pale blue blots along the horizon). On a from-scratch build of San
Francisco's Painted Ladies, the eight trees and three tower blocks round the park were holes and blots from every
side but the photograph's own.

Here the scene as built is drawn round the viewer (render-scene, a sweep of square views), without its backdrop and
with it, and two kinds of direction are given back to the backdrop as a patch just in front of it, wearing the
panorama as generated (the thing itself, before removal):
- where the panorama had a removed thing and nothing now stands, neither a model nor the ground;
- out where the backdrop stands, where the panorama shows something and the scene draws only sky: a hole in the
  backdrop itself (a tower's face it typed sky, faces dropped across a depth step).
From the photograph's place the sphere is then the panorama again. A removed thing a model stands in for keeps off
the thin rim between the model's outline and the photograph's, which would be its flat copy one step aside; what the
panorama has as sky there takes the sky the viewer sees.

What the scene does without (people, Inventory Review's erase) and what moves (boats) stay out.

Reads:  SCENE, the backdrop's mesh, PANORAMA, PANORAMA_FOREGROUND_OCCLUDER_MASK, the detections (for what stays out),
        far_field_backdrop_summary
Writes: SCENE (the backdrop object wears far_field_backdrop_backfilled), far_field_backdrop_backfilled (mesh),
        backdrop_backfill (record); build/: the sweep and an overlay of what was put back
Runs one render of the scene (render-scene, GPU); costs no money.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from logging import Logger
from pathlib import Path
from typing import Any

import numpy as np

from pipeline.pipeline_context import ContextKey, PipelineContext
from pipeline.pipeline_stage import PipelineStage, PipelineStageConfiguration

RECORD = "backdrop_backfill"
MESH_KEY = "far_field_backdrop_backfilled"
ROOT = Path(__file__).resolve().parents[3]


class BackdropBackfillConfiguration(PipelineStageConfiguration):
    def __init__(self, name: str, device, torch_dtype: Any, log: Logger, keys=None, seed: int = 0, views: int = 8,
                 fov_deg: float = 90.0, width: int = 768, eq_width: int = 2048, stride_px: int = 4,
                 radius_fraction: float = 0.95, min_region_px: int = 150, erode_px: int = 1, keep_out_px: int = 6,
                 min_lat_deg: float = -25.0, max_lat_deg: float = 75.0, timeout_s: float = 900.0,
                 keep_out_classes: Any = ("person", "boat", "ship"), under_models_px: int = 3, drawn_level: float = 10.0,
                 stand_in_fraction: float = 0.25, rim_px: int = 0, hole_depth_fraction: float = 0.8, sky_level: float = 24.0):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        self.views, self.fov_deg, self.width = int(views), float(fov_deg), int(width)   # the sweep round the viewer
        self.eq_width, self.stride_px = int(eq_width), int(stride_px)                   # where the patch is decided, its grid
        self.radius_fraction = float(radius_fraction)          # the patch stands this share of the backdrop's distance out
        self.min_region_px, self.erode_px = int(min_region_px), int(erode_px)
        self.keep_out_px = int(keep_out_px)                    # round what stays out (people), in panorama pixels
        self.min_lat_deg, self.max_lat_deg = float(min_lat_deg), float(max_lat_deg)
        self.timeout_s = float(timeout_s)
        self.keep_out_classes = tuple(str(c) for c in (keep_out_classes or ()))
        self.stand_in_fraction, self.rim_px = float(stand_in_fraction), int(rim_px)   # a modelled thing: its rim stays off
        self.hole_depth_fraction = float(hole_depth_fraction)  # a hole is filled only this share of the far field's start out
        self.sky_level = float(sky_level)                      # a put-back pixel this close (0-255) to the sky drawn there is sky
        self.drawn_level = float(drawn_level)                  # colour step (0-255) that says the backdrop drew a pixel
        self.under_models_px = int(under_models_px)            # the patch runs on this far behind a model's edge (< stride_px)


def _euler(rot) -> np.ndarray:
    """Unity-style rotation in the server frame: Euler (x, y, z) degrees, applied z, x, y (render-scene.transform)."""
    rx, ry, rz = (math.radians(float(a)) for a in rot)
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def _vec(v) -> tuple:
    if isinstance(v, dict):
        return (float(v.get("x", 0.0)), float(v.get("y", 0.0)), float(v.get("z", 0.0)))
    return tuple(float(a) for a in v)


def covered_map(sweep: list[dict], R_local: np.ndarray, W: int, H: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(seen, covered, sky) on a W x H equirectangular grid in the backdrop's own frame: seen where a view of the
    sweep looked, covered where it drew anything (depth > 0), and the colour of the sky it drew where it drew none."""
    seen = np.zeros((H, W), bool)
    covered = np.zeros((H, W), bool)
    sky = np.zeros((H, W, 3), np.float32)
    for v in sweep:
        d = v["depth"]
        h, w = d.shape
        Rv = np.asarray(v["rotation"], float)
        yy, xx = np.mgrid[0:h, 0:w]
        k = np.stack([(xx + 0.5 - v["cx"]) / v["fx"], -((yy + 0.5) - v["cy"]) / v["fy"], np.ones((h, w))], axis=-1)
        dirs = k @ Rv.T @ R_local
        lon = np.arctan2(dirs[..., 0], dirs[..., 2])
        lat = np.arctan2(dirs[..., 1], np.hypot(dirs[..., 0], dirs[..., 2]))
        col = ((lon / (2 * np.pi) + 0.5) * W).astype(np.int64) % W
        row = np.clip(((0.5 - lat / np.pi) * H).astype(np.int64), 0, H - 1)
        seen[row, col] = True
        hit = d > 0
        covered[row[hit], col[hit]] = True
        if v.get("image") is not None:
            sky[row[~hit], col[~hit]] = v["image"][~hit]
    return seen, covered, sky


def label_ring(lab: np.ndarray, n: int) -> np.ndarray:
    """Each labelled region's one-pixel outer ring, labelled as the region (0 elsewhere; where two rings meet, the
    larger label)."""
    from scipy.ndimage import grey_dilation
    ring = grey_dilation(lab, size=(3, 3), mode="wrap")
    ring[lab > 0] = 0
    return ring


def patch_geometry(restore: np.ndarray, radius: np.ndarray, stride: int):
    """Vertices (server frame, about the viewer), faces and (col, row) of a stride grid over the cells of `restore`
    (H x W) with a pixel in them, one cell of margin. `radius` (H x W) is each direction's distance. The grid has one
    column more than the panorama, at its right edge, so no face crosses the seam."""
    from scipy.ndimage import binary_dilation
    H, W = restore.shape
    nr, nc = H // stride, W // stride
    cells = restore[: nr * stride, : nc * stride].reshape(nr, stride, nc, stride).any(axis=(1, 3))
    cells = binary_dilation(np.pad(cells, ((0, 0), (1, 1)), mode="wrap"), iterations=1)[:, 1:-1]
    corner = np.zeros((nr + 1, nc + 1), bool)
    for di in (0, 1):
        for dj in (0, 1):
            corner[di:nr + di, dj:nc + dj] |= cells
    vid = np.full((nr + 1, nc + 1), -1, np.int64)
    vid[corner] = np.arange(int(corner.sum()))
    ri, ci = np.nonzero(corner)
    rows, cols = ri * stride, ci * stride
    lon = (cols / W - 0.5) * 2.0 * np.pi
    lat = (0.5 - rows / H) * np.pi
    r = radius[np.clip(rows, 0, H - 1), cols % W]
    V = np.stack([r * np.cos(lat) * np.sin(lon), r * np.sin(lat), r * np.cos(lat) * np.cos(lon)], axis=-1)
    ci_, cj_ = np.nonzero(cells)
    a, b = vid[ci_, cj_], vid[ci_, cj_ + 1]
    c, d = vid[ci_ + 1, cj_], vid[ci_ + 1, cj_ + 1]
    F = np.concatenate([np.stack([a, d, c], -1), np.stack([a, b, d], -1)], axis=0)
    return V, F, np.stack([cols, rows], -1).astype(np.float64)


class BackdropBackfillStage(PipelineStage):
    @classmethod
    def config_class(cls):
        return BackdropBackfillConfiguration

    def run(self, context: PipelineContext) -> PipelineContext:
        task = self.create_progress(1)
        rec: dict = {"version": 1, "backfilled": False}
        try:
            self._run(context, rec)
        except Exception as e:  # noqa: BLE001
            import traceback
            self.log_warning(f"Backdrop Backfill: the scene stays as it was ({type(e).__name__}: {e})\n{traceback.format_exc()}")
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
        from PIL import Image as PILImage
        from scipy.ndimage import binary_erosion, binary_dilation, label, minimum_filter
        cfg: BackdropBackfillConfiguration = self.config
        scene = context.input_scene(ContextKey.SCENE)
        if scene is None or self.output is None:
            rec["why"] = "no scene, or files are not saved in this run"
            return
        backdrop = next((o for o in scene.objects if o.name == "backdrop" and o.mesh), None)
        mesh = context.input_mesh(backdrop.mesh) if backdrop is not None else None
        pano = context.input_panorama(ContextKey.PANORAMA)
        occluder = context.input_image(ContextKey.PANORAMA_FOREGROUND_OCCLUDER_MASK)
        if mesh is None or pano is None or occluder is None:
            rec["why"] = "no backdrop, no panorama, or nothing was taken out of it"
            return
        W, H = cfg.eq_width, cfg.eq_width // 2

        # What was taken out (the occluder mask), and each detection's own cut-out on the same grid: what stays out
        # (people, what moves) is never put back, and what a model stands in for is put back only well clear of it.
        occ_full = np.asarray(occluder.image.convert("L")) > 127
        oh, ow = occ_full.shape
        taken = np.asarray(PILImage.fromarray(occ_full.astype(np.uint8) * 255).resize((W, H), PILImage.NEAREST)) > 127
        cutouts = []                                       # (idx, kept out, rows, cols, mask) on the W x H grid
        sx, sy = W / ow, H / oh
        for idx in range(int(context.input_object(ContextKey.OBJECT_COUNT) or 0)):
            m = context.input_object(f"metadata_{idx}") or {}
            crop = context.input_image(f"crop_{idx}") if m.get("box") else None
            if crop is None or crop.image.mode != "RGBA":
                continue
            x, y = (float(v) for v in m["box"][:2])
            cw, ch = crop.image.size
            w_, h_ = max(1, int(round(cw * sx))), max(1, int(round(ch * sy)))
            a = np.asarray(crop.image.getchannel("A").resize((w_, h_), PILImage.BILINEAR)) > 127
            r0 = int(round(y * sy))
            rows = np.arange(r0, r0 + h_)
            ok = (rows >= 0) & (rows < H)
            if not ok.any() or not a.any():
                continue
            cols = (int(round(x * sx)) + np.arange(w_)) % W
            a = a[ok]
            if not (a & taken[np.ix_(rows[ok], cols)]).any():
                continue
            cutouts.append((idx, bool(m.get("erase") or m.get("class") in cfg.keep_out_classes), rows[ok], cols, a))
        keep_out = np.zeros((H, W), bool)
        for _i, out, rows, cols, a in cutouts:
            if out:
                keep_out[np.ix_(rows, cols)] |= a
        if keep_out.any() and cfg.keep_out_px > 0:
            keep_out = binary_dilation(keep_out, iterations=max(1, int(round(cfg.keep_out_px * sx))))
        taken &= ~keep_out

        # The scene as built, round the viewer, without the backdrop.
        # ...and with it: where the panorama shows something (not sky) and the scene draws only sky, the backdrop
        # itself has a hole (a building's face it typed sky, faces dropped across a depth step).
        build = self.temp if self.temp is not None else self.output / "build"
        R_local = _euler(_vec(backdrop.rotation))        # world direction -> the backdrop's own (the panorama's) frame
        bare = self._sweep(context, scene, build, backdrop=False)
        seen, covered, sky_seen = covered_map(bare, R_local, W, H)
        _, modelled, _ = covered_map([dict(v, depth=(v["ids"] > 0).astype(np.float32)) for v in bare], R_local, W, H)
        # A removed thing a model stands in for (its model covers stand_in_fraction of its cut-out from here) keeps
        # off only what lies within rim_px of the model: the thin rim between the model's outline and the
        # photograph's would be the photograph's copy standing behind it, seen again one step aside (Shark Fin's
        # cliff tops). What a far smaller model leaves of a big painted tree is still put back.
        rim = binary_dilation(modelled, iterations=cfg.rim_px) if cfg.rim_px > 0 else modelled
        stood_in = 0
        rim_off = np.zeros((H, W), bool)
        for _i, out, rows, cols, a in cutouts:
            if out:
                continue
            got = modelled[np.ix_(rows, cols)] & a
            if got.sum() >= cfg.stand_in_fraction * a.sum():
                stood_in += 1
                rim_off[np.ix_(rows, cols)] |= a & rim[np.ix_(rows, cols)]
        taken &= ~rim_off
        rec["stood_in"] = stood_in
        # The backdrop's cut-outs are drawn in the depth pass: what it shows is where its colour differs from the
        # bare scene's (the same views).
        full = self._sweep(context, scene, build, backdrop=True)
        for b, f in zip(bare, full):
            f["depth"] = ((b["depth"] > 0) | (np.abs(f["image"] - b["image"]).max(axis=-1) > cfg.drawn_level)).astype(np.float32)
        _, covered_all, _ = covered_map(full, R_local, W, H)
        types = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP)
        sky_types = None
        if types is not None:
            from pipeline.panorama_segmentation.panorama_region_result import RegionType
            sky_types = np.rint(np.asarray(types.depth)).astype(np.int32) == int(RegionType.SKY)
        lat = (0.5 - (np.arange(H) + 0.5) / H) * 180.0
        band = ((lat >= cfg.min_lat_deg) & (lat <= cfg.max_lat_deg))[:, None]
        restore = taken & ~covered
        if sky_types is not None:
            sky_eq = np.asarray(PILImage.fromarray(sky_types.astype(np.uint8) * 255).resize((W, H), PILImage.NEAREST)) > 127
            holes = ~sky_eq & ~covered_all & ~keep_out & ~rim_off
            # ...only out where the backdrop stands: nearer, an undrawn strip is the edge of a built formation
            # short of the photograph's outline (Shark Fin's cliff tops), not a hole in the far field.
            metric = context.input_depth(ContextKey.PANORAMA_DEPTH_METRIC)
            start_m = float((context.input_object("far_field_backdrop_summary") or {}).get("start_m") or 0.0)
            # A hole the backdrop itself rims (a tower's face it judged near, between its far parts) is the
            # backdrop's to fill wherever it lies; one that the built ground and formations rim, only when far.
            far_ok = np.ones((H, W), bool)
            if metric is not None and start_m > 0:
                dm = np.asarray(PILImage.fromarray(np.nan_to_num(np.asarray(metric.depth, np.float32), nan=0.0)).resize((W, H), PILImage.NEAREST))
                far_ok = dm >= cfg.hole_depth_fraction * start_m
            hl, hn = label(holes & seen & band)
            if hn:
                ring_l = label_ring(hl, hn)
                backdrop_only = covered_all & ~covered
                rb_ = np.bincount(ring_l[backdrop_only], minlength=hn + 1)
                rg_ = np.bincount(ring_l[covered], minlength=hn + 1)
                keep = (rb_ >= rg_)
                keep[0] = False
                holes = (holes & far_ok) | keep[hl]
            rec["hole_px"] = int((holes & seen & band & ~restore).sum())
            restore |= holes
        restore &= seen & band
        if self.temp is not None:
            np.savez_compressed(self.temp / "backfill_masks.npz", taken=taken, seen=seen, covered=covered, covered_all=covered_all,
                                restore_raw=restore, sky=sky_eq if sky_types is not None else np.zeros_like(restore))
        if cfg.erode_px > 0:
            restore = binary_erosion(restore, iterations=cfg.erode_px)
        lab, n = label(restore)
        if n:
            sizes = np.bincount(lab.ravel())
            small = sizes < cfg.min_region_px
            small[0] = False
            restore &= ~small[lab]
        rec.update({"taken_px": int(taken.sum()), "kept_out_px": int(keep_out.sum()), "uncovered_px": int(restore.sum()),
                    "regions": int(n - int(np.count_nonzero(np.bincount(lab.ravel())[1:] < cfg.min_region_px))) if n else 0})
        if not restore.any():
            self.log_info("Backdrop Backfill: everything taken out of the panorama is stood in for; the backdrop stays")
            rec["why"] = "nothing uncovered"
            return

        # Each direction's distance: just in front of the backdrop there, never past the far field's own start.
        tm = mesh.mesh
        Vb = np.asarray(tm.vertices, float)
        rb = np.linalg.norm(Vb, axis=1)
        summary = context.input_object("far_field_backdrop_summary") or {}
        r0 = float(summary.get("start_radius_m") or np.percentile(rb, 5))
        coarse = 8
        hc, wc = H // coarse, W // coarse
        bmap = np.full((hc, wc), np.inf)
        bl = np.arctan2(Vb[:, 0], Vb[:, 2])
        bt = np.arctan2(Vb[:, 1], np.hypot(Vb[:, 0], Vb[:, 2]))
        bc = ((bl / (2 * np.pi) + 0.5) * wc).astype(np.int64) % wc
        br = np.clip(((0.5 - bt / np.pi) * hc).astype(np.int64), 0, hc - 1)
        np.minimum.at(bmap, (br, bc), rb)
        bmap = minimum_filter(bmap, size=3, mode=("nearest", "wrap"))
        radius_c = cfg.radius_fraction * np.minimum(bmap, r0)
        radius = np.repeat(np.repeat(radius_c, coarse, axis=0), coarse, axis=1)
        V, F, cr = patch_geometry(restore, radius, cfg.stride_px)

        # The panorama as generated over the patch's rows, its alpha the restored directions, under the backdrop's
        # own texture in one atlas.
        tex = tm.visual.material.baseColorTexture.convert("RGBA")
        tw, th = tex.size
        rmin, rmax = int(cr[:, 1].min()), int(cr[:, 1].max())
        src = pano.rgb().convert("RGB")
        pw, ph = src.size
        k = ph / H
        y0p, y1p = int(math.floor(rmin * k)), int(math.ceil(rmax * k))
        rgb = src.crop((0, y0p, pw, max(y1p, y0p + 1)))
        # The patch's cut-out: the restored directions, and a few pixels on over what is drawn round them (behind a
        # model's edge it is hidden; over the backdrop's own edge it is the same panorama): stopping at their edges
        # left the eraser's blue, or the sky, showing as a rim round each crown and each hole.
        reach = restore | (binary_dilation(restore, iterations=cfg.under_models_px) & (covered | covered_all))
        a = np.asarray(PILImage.fromarray(reach[rmin:max(rmax, rmin + 1)].astype(np.uint8) * 255).resize(rgb.size, PILImage.BILINEAR)) > 127
        # What the panorama has as sky there (between two crowns, round a building's top) takes the sky the viewer
        # sees in that direction: the panorama's own sky is paler than the skybox (a halo), and left out, the
        # eraser's fill on the backdrop behind showed as pale blue blots.
        band_rgb = np.asarray(rgb, np.float32)
        if sky_types is not None:
            sky = np.asarray(PILImage.fromarray(sky_types.astype(np.uint8) * 255).resize((pw, ph), PILImage.NEAREST)) > 127
            sky = sky[y0p:y0p + rgb.height] & a
            sky_rows = np.clip(sky_seen[rmin:max(rmax, rmin + 1)], 0, 255).astype(np.uint8)
            sky_band = np.asarray(PILImage.fromarray(sky_rows, "RGB").resize(rgb.size, PILImage.BILINEAR), np.float32)
            # ...and what is the sky's own colour there, however it was typed (the sky behind Shark Fin's fin,
            # typed with the rock): put back as itself it would be a faint flat block of a slightly other sky.
            sky |= a & (np.abs(band_rgb - sky_band).max(axis=-1) < cfg.sky_level)
            band_rgb[sky] = sky_band[sky]
            rec["sky_px"] = int(sky.sum())
        band_img = PILImage.fromarray(np.dstack([band_rgb.clip(0, 255).astype(np.uint8), a.astype(np.uint8) * 255]), "RGBA")
        hb = max(2, int(round(band_img.height * tw / pw)))
        band_img = band_img.resize((tw, hb), PILImage.LANCZOS)
        gutter = 8
        atlas = PILImage.new("RGBA", (tw, th + gutter + hb), (0, 0, 0, 0))
        atlas.paste(tex, (0, 0))
        atlas.paste(band_img, (0, th + gutter))
        A = atlas.height
        uv_old = np.asarray(tm.visual.uv, float).copy()
        uv_old[:, 1] = 1.0 - ((1.0 - uv_old[:, 1]) * (th - 1)) / (A - 1)
        y_band = th + gutter + (cr[:, 1] - rmin) / max(rmax - rmin, 1) * (hb - 1)
        uv_new = np.stack([cr[:, 0] / W, 1.0 - y_band / (A - 1)], axis=-1)

        import trimesh
        from scene.mesh import Mesh
        n_old = Vb.shape[0]
        inward = -V / np.linalg.norm(V, axis=-1, keepdims=True).clip(1e-6)
        normals_old = np.asarray(tm.vertex_normals, float)
        old_mat = tm.visual.material
        material = trimesh.visual.material.PBRMaterial(
            baseColorTexture=atlas, metallicFactor=getattr(old_mat, "metallicFactor", 0.0),
            roughnessFactor=getattr(old_mat, "roughnessFactor", 1.0), alphaMode="MASK", alphaCutoff=0.5, doubleSided=True)
        out = trimesh.Trimesh(vertices=np.concatenate([Vb, V]), faces=np.concatenate([np.asarray(tm.faces), F + n_old]),
                              vertex_normals=np.concatenate([normals_old, inward]),
                              visual=trimesh.visual.TextureVisuals(uv=np.concatenate([uv_old, uv_new]), material=material),
                              process=False)
        new = Mesh(out)
        if getattr(mesh, "extra_uv", None) is not None:
            new.extra_uv = np.concatenate([np.asarray(mesh.extra_uv), uv_new])
        context.add_mesh(MESH_KEY, new)
        backdrop.mesh = MESH_KEY
        context.add_scene(ContextKey.SCENE, scene)
        rec.update({"backfilled": True, "faces_added": int(F.shape[0]), "radius_m": [round(float(radius_c[np.isfinite(radius_c)].min()), 1), round(float(r0 * cfg.radius_fraction), 1)],
                    "rows": [rmin, rmax], "atlas": [tw, A]})
        self.log_info(f"Backdrop Backfill: {int(restore.sum())} px ({restore.mean():.2%} of the sphere) where the panorama had a "
                      f"removed thing and nothing now stands, in {rec['regions']} region(s), given back to the backdrop: "
                      f"{F.shape[0]} faces at up to {r0 * cfg.radius_fraction:.0f} m wearing the panorama as generated")
        if self.temp is not None:
            prev = np.asarray(src.resize((W, H)), np.uint8).copy()
            prev[restore] = (prev[restore] * 0.4 + np.array([255, 0, 255]) * 0.6).astype(np.uint8)
            PILImage.fromarray(prev).resize((W // 2, H // 2)).save(self.temp / "backfill_overlay.jpg", quality=88)

    def _sweep(self, context, scene, build: Path, backdrop: bool) -> list[dict]:
        """Depth (and colour) of the scene, with or without its backdrop, in `views` square views round the viewer
        (render-scene)."""
        from pipeline.far_bank.far_bank import _jsonable
        cfg: BackdropBackfillConfiguration = self.config
        out = Path(build) / ("sweep_all" if backdrop else "sweep")
        out.mkdir(parents=True, exist_ok=True)
        sc = out / "scene.json"
        sc.write_text(json.dumps(_jsonable(scene)))
        run_dir = Path(getattr(context, "loaded_from", None) or self.output.parent)
        views = [f"orbit:{360.0 * i / cfg.views:.2f}" for i in range(cfg.views)]
        cmd = [sys.executable, str(ROOT / "scripts" / "render-scene.py"), str(run_dir), "--out", str(out), "--views", ",".join(views),
               "--fov", str(cfg.fov_deg), "--width", str(cfg.width), "--ids", "--save-depth", "--no-grass", "--scene", str(sc)]
        if not backdrop:
            cmd += ["--env-exclude", "backdrop"]
        res = subprocess.run(cmd, cwd=str(ROOT / "server"), capture_output=True, text=True, timeout=cfg.timeout_s,
                             env=dict({"PYOPENGL_PLATFORM": "egl"}, **os.environ))
        if res.returncode != 0:
            raise RuntimeError("render failed: " + (res.stderr or res.stdout)[-800:])
        got = []
        for i in range(cfg.views):
            name = f"orbit_{i:04d}"
            cam = json.loads((out / f"{name}_camera.json").read_text())
            from PIL import Image as PILImage
            got.append(dict(depth=np.load(out / f"{name}_depth.npy").astype(np.float32), ids=np.load(out / f"{name}_object_ids.npy"),
                            image=np.asarray(PILImage.open(out / f"{name}.png").convert("RGB"), np.float32), **cam))
        return got
