"""Structure Placeholders: plan-named far structures as geometry.

docs/hybrid-scene-plan.md, "The plan as scene understanding". A bridge or a building
block the plan reads as visible, with a bearing, a distance and a height, usually
reaches Scene Generation as nothing: its detection sits at the depth model's far clamp,
stays in the terrain plate as backdrop, and is absorbed into a neighbouring blob. The
harness got these because its planner wrote them as boxes. This stage does the bounded
version of that: for every visible plan landmark of a placeholder category that Scene
Generation did not place as a mesh near that bearing, it builds simple massing

  bridge    the bridge's own reconstruction when asset generation made one (its
            detection is kept in the far plate, so Scene Generation never places it),
            stretched across the river channel from the terrain plan; without one, a
            deck on piers with parapets. Perpendicular to the channel axis at the plan
            distance either way
  building  a block of the plan height facing the camera

at min(plan distance, far_clip_fraction x far clip), scaled so its angular size is kept,
standing on the reconstructed terrain (water level for piers), coloured from the pixels
of its own detection box in the photograph (median of the box). No default colour: a
structure whose pixels cannot be found is built grey and logged as such.

Input   ContextKey.SCENE, SCENE_PLAN, TERRAIN_MESH, WATER_MESH, HEIGHT_MAP(+PARAMS),
        TERRAIN_PLAN, INPUT, OBJECT_COUNT, metadata_{i}
Output  structure_{slug} (Mesh), objects appended to ContextKey.SCENE,
        ContextKey.STRUCTURE_PLACEHOLDERS (list of records)
"""
from __future__ import annotations

import math
import re
from logging import Logger
from typing import Any, Optional

import numpy as np
import trimesh
from PIL import Image as PILImage

from pipeline.pipeline_context import ContextKey, PipelineContext
from pipeline.pipeline_stage import PipelineStage, PipelineStageConfiguration
from pipeline.scene_generation.projection import height_map_y_at, mesh_y_at, terrain_local_xz
from pipeline.scene_plan import ScenePlan
from scene.mesh import Mesh
from util.image_utils import Image
from scene.object import Object3D, vec3

MARKER = "structure_placeholders_complete"

# Placed meshes of these classes stand for any plan building or bridge at their bearing.
STRUCTURE_CLASSES = {"building", "bridge", "tower", "monument", "landmark", "statue", "skyscraper", "lighthouse",
                     "structure", "church", "cathedral", "castle", "dome", "arch", "house", "palace", "temple"}
# Plan categories that any placed structure satisfies (the plan could not say what kind).
GENERIC_STRUCTURE = {"building", "structure", "landmark", "monument"}
_STOP_WORDS = {"the", "of", "a", "an", "de", "la", "le", "du", "des", "les", "and", "block"}


def _name_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in _STOP_WORDS}


class StructurePlaceholdersConfiguration(PipelineStageConfiguration):
    def __init__(
        self,
        name: str,
        device,
        torch_dtype: Any,
        log: Logger,
        keys=None,
        seed: int = 0,
        categories: list[str] | None = None,
        min_evidence: str = "visible",
        far_clip_fraction: float = 0.95,
        bearing_match_deg: float = 20.0,
        deck_thickness_m: float = 2.5,
        deck_width_m: float = 14.0,
        pier_spacing_m: float = 24.0,
        # A building block inside the frame is textured with the photograph by projection
        # (_photo_block_mesh) when at least this much of its camera-facing surface is in frame.
        project_photo: bool = True,
        project_photo_min_fraction: float = 0.25,
        # A block whose building Inventory Review boxed in the photograph is cut to the
        # building's outline (box-prompted SAM2), so it does not carry the sky round it.
        cut_to_silhouette: bool = True,
        # A plan landmark that names a row of buildings (pipeline/structures/rows.py) is read
        # off the photograph's depth and built house by house, each one its silhouette
        # pushed back and carrying the photograph; what stands behind the row and is not
        # sky goes on one arc in front of the far-field shell.
        rows: bool = True,
        row_depth_m: float = 0.0,          # 0: twice the house's width, between 8 and 22 m
        # A row's houses as real 3D models (the object path's generator, shown each house cut
        # out of the photograph) instead of prisms carrying the photograph: "requested" when
        # the scene graph's review asked for it (needs_model on the row or a house of it, or a
        # building over it listed with `model`), "always", or "never".
        row_models: str = "requested",
        row_skyline: bool = True,
        row_skyline_far_clip_fraction: float = 0.7,
    ):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        # landmark, monument: a built landmark no detection stands for gets a block carrying
        # its photograph too (the Palace of Fine Arts rotunda and its colonnades were filed
        # under these, and the stage built nothing).
        self.categories = [str(c).lower() for c in (categories or ["bridge", "building", "landmark", "monument"])]
        self.min_evidence = str(min_evidence)
        self.far_clip_fraction = float(far_clip_fraction)
        self.bearing_match_deg = float(bearing_match_deg)
        self.deck_thickness_m = float(deck_thickness_m)
        self.deck_width_m = float(deck_width_m)
        self.pier_spacing_m = float(pier_spacing_m)
        self.project_photo = bool(project_photo)
        self.project_photo_min_fraction = float(project_photo_min_fraction)
        self.cut_to_silhouette = bool(cut_to_silhouette)
        self.rows = bool(rows)
        self.row_depth_m = float(row_depth_m)
        self.row_models = str(row_models)
        self.row_skyline = bool(row_skyline)
        self.row_skyline_far_clip_fraction = float(row_skyline_far_clip_fraction)


def _oriented_box(center: np.ndarray, u: np.ndarray, half_u: float, half_y: float, half_w: float) -> tuple[np.ndarray, np.ndarray]:
    """A box in the terrain frame: `u` is a unit XZ direction (long axis), w is the
    horizontal perpendicular, y up. Returns (8 vertices, 12 faces)."""
    w = np.array([-u[2], 0.0, u[0]])
    up = np.array([0.0, 1.0, 0.0])
    verts = []
    for su in (-1, 1):
        for sy in (-1, 1):
            for sw in (-1, 1):
                verts.append(center + su * half_u * u + sy * half_y * up + sw * half_w * w)
    v = np.asarray(verts)
    # index = su*4 + sy*2 + sw with su,sy,sw in {0,1}
    faces = np.array([
        [0, 1, 3], [0, 3, 2],  # -u face
        [4, 6, 7], [4, 7, 5],  # +u face
        [0, 4, 5], [0, 5, 1],  # -y (bottom)
        [2, 3, 7], [2, 7, 6],  # +y (top)
        [0, 2, 6], [0, 6, 4],  # -w
        [1, 5, 7], [1, 7, 3],  # +w
    ])
    return v, faces


def _flat_colour_mesh(parts: list[tuple[np.ndarray, np.ndarray]], rgb: tuple[int, int, int]) -> trimesh.Trimesh:
    verts, faces = [], []
    offset = 0
    for v, f in parts:
        verts.append(v)
        faces.append(f + offset)
        offset += len(v)
    V = np.concatenate(verts, axis=0)
    F = np.concatenate(faces, axis=0)
    tm = trimesh.Trimesh(V, F, process=False)
    tm.fix_normals()
    image = PILImage.new("RGB", (4, 4), tuple(int(c) for c in rgb))
    uv = np.full((len(V), 2), 0.5, dtype=np.float64)
    tm.visual = trimesh.visual.texture.TextureVisuals(uv=uv, image=image)
    return tm


def _photo_block_mesh(centre: np.ndarray, u: np.ndarray, half_u: float, half_y: float, half_w: float,
                      photo: PILImage.Image, hfov_deg: float, vfov_deg: float, pitch_deg: float, cam_y: float,
                      rgb: tuple[int, int, int], n: int = 12,
                      alpha: Optional[np.ndarray] = None) -> tuple[trimesh.Trimesh, float]:
    """A block (as _oriented_box) that carries the photograph: every face turned towards
    the camera is a grid whose UVs are its vertices' projections into the photograph, so
    from the camera the block shows exactly the pixels of the building it stands in for
    (its windows, roofline and paint) and keeps them, with parallax, as the viewer moves.
    Faces turned away, and whatever projects outside the frame, take the flat colour (a
    band under the photograph in the texture). Camera at x = z = 0, y = cam_y, looking
    along +z, pitched down pitch_deg. Returns (mesh, fraction of its vertices in frame).

    alpha (H x W bool, the photograph's pixels that are the building): the block is then cut
    to that outline. The texture carries it as a cut-out, cells that show none of it are
    left open, and so are the faces that would be flat colour: what stands is the
    photographed building against whatever is behind it, not its box with the photograph's
    sky in the corners (a rotunda stood in a blue rectangle)."""
    if alpha is not None:
        n = max(n, 40)
    w = np.array([-u[2], 0.0, u[0]])
    up = np.array([0.0, 1.0, 0.0])
    pad = 0.08
    W, H = photo.size
    band = max(4, int(round(H * pad)))
    tex = PILImage.new("RGB", (W, H + band), tuple(int(c) for c in rgb))
    tex.paste(photo.convert("RGB"), (0, 0))
    if alpha is not None:
        a = np.full((H + band, W), 255, dtype=np.uint8)
        a[:H] = np.where(np.asarray(alpha, dtype=bool), 255, 0)
        tex.putalpha(PILImage.fromarray(a, mode="L"))
    scale_v = H / float(H + band)
    flat_uv = np.array([0.5, 1.0 - (H + band / 2.0) / float(H + band)])
    pr = math.radians(pitch_deg)
    fwd = np.array([0.0, -math.sin(pr), math.cos(pr)])
    cup = np.array([0.0, math.cos(pr), math.sin(pr)])
    th, tv = math.tan(math.radians(hfov_deg) / 2.0), math.tan(math.radians(vfov_deg) / 2.0)
    eye = np.array([0.0, cam_y, 0.0])
    verts, uvs, faces = [], [], []
    seen = total = 0
    for axis, a, b, ha, hb, hn in ((u, w, up, half_w, half_y, half_u), (w, u, up, half_u, half_y, half_w), (up, u, w, half_u, half_w, half_y)):
        for sg in (-1.0, 1.0):
            nrm = sg * axis
            fc = centre + nrm * hn
            g = np.linspace(-1.0, 1.0, n + 1)
            ga, gb = np.meshgrid(g, g, indexing="ij")
            P = fc[None, None, :] + ga[..., None] * ha * a[None, None, :] + gb[..., None] * hb * b[None, None, :]
            rel = P - eye
            zc = rel @ fwd
            xc = rel[..., 0]
            yc = rel @ cup
            facing = float(np.dot(nrm, eye - fc)) > 0.0
            with np.errstate(divide="ignore", invalid="ignore"):
                pu = 0.5 + (xc / zc) / (2.0 * th)
                pv = 0.5 - (yc / zc) / (2.0 * tv)
            inside = facing & (zc > 1.0) & (pu >= 0.0) & (pu <= 1.0) & (pv >= 0.0) & (pv <= 1.0)
            UV = np.empty(P.shape[:2] + (2,))
            UV[..., 0] = np.clip(np.nan_to_num(pu, nan=0.5), 0.0, 1.0)
            UV[..., 1] = 1.0 - np.clip(np.nan_to_num(pv, nan=0.5), 0.0, 1.0) * scale_v
            # A cell with any corner out of frame is flat: clamped UVs would smear the photo's edge.
            base = len(verts)
            cell_ok = inside[:-1, :-1] & inside[1:, :-1] & inside[:-1, 1:] & inside[1:, 1:]
            for i in range(n):
                for j in range(n):
                    # A camera-facing cell outside the frame is left open: flat colour there
                    # stood as a blank slab beside the photographed facade, in front of
                    # the backdrop that already carries the rest of the building.
                    if facing and not cell_ok[i, j]:
                        continue
                    if alpha is not None:
                        if not cell_ok[i, j]:
                            continue
                        cu = np.array([pu[i, j], pu[i + 1, j], pu[i + 1, j + 1], pu[i, j + 1]]) * (W - 1)
                        cv = np.array([pv[i, j], pv[i + 1, j], pv[i + 1, j + 1], pv[i, j + 1]]) * (H - 1)
                        x0, x1 = int(np.floor(cu.min())), int(np.ceil(cu.max()))
                        y0, y1 = int(np.floor(cv.min())), int(np.ceil(cv.max()))
                        if not alpha[max(0, y0):y1 + 1, max(0, x0):x1 + 1].any():
                            continue
                    idx = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                    k0 = len(verts)
                    for (ii, jj) in idx:
                        verts.append(P[ii, jj])
                        uvs.append(UV[ii, jj] if cell_ok[i, j] else flat_uv)
                    faces.append([k0, k0 + 1, k0 + 2])
                    faces.append([k0, k0 + 2, k0 + 3])
            if facing:
                seen += int(cell_ok.sum())
                total += n * n
    if alpha is not None and not faces:
        # the outline does not fall on this block at all: the plain block, not nothing
        return _photo_block_mesh(centre, u, half_u, half_y, half_w, photo, hfov_deg, vfov_deg, pitch_deg, cam_y, rgb)
    tm = trimesh.Trimesh(np.asarray(verts), np.asarray(faces), process=False)
    tm.fix_normals()
    if alpha is not None:
        material = trimesh.visual.material.PBRMaterial(baseColorTexture=tex, metallicFactor=0.0, roughnessFactor=1.0,
                                                       alphaMode="MASK", alphaCutoff=0.5, doubleSided=True)
        tm.visual = trimesh.visual.texture.TextureVisuals(uv=np.asarray(uvs, dtype=np.float64), material=material)
    else:
        tm.visual = trimesh.visual.texture.TextureVisuals(uv=np.asarray(uvs, dtype=np.float64), image=tex)
    return tm, (seen / total if total else 0.0)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")[:40] or "structure"


class StructurePlaceholdersStage(PipelineStage):
    @classmethod
    def config_class(cls):
        return StructurePlaceholdersConfiguration

    # ── helpers ─────────────────────────────────────────────────────────────
    @staticmethod
    def _bearing_of_local(x: float, z: float) -> float:
        return float(np.degrees(np.arctan2(x, z)))

    @staticmethod
    def _dbearing(a: float, b: float) -> float:
        return abs((a - b + 180.0) % 360.0 - 180.0)

    def _detection_box(self, context: PipelineContext, photo: Optional[PILImage.Image], category: str,
                       phrase: str, bearing: float, hfov: float) -> Optional[tuple[int, tuple[float, float, float, float]]]:
        """The detection of this category (or carrying this name) nearest the bearing,
        within 30 degrees: its index and its box in the photograph (x, y, w, h)."""
        if photo is None:
            return None
        count = int(context.input_object(ContextKey.OBJECT_COUNT) or 0)
        W, H = photo.size
        words = {w for w in re.split(r"\W+", phrase.lower()) if len(w) > 2}
        best = None
        for idx in range(count):
            m = context.input_object(f"metadata_{idx}") or {}
            cls = str(m.get("class", "")).lower()
            name = str(m.get("name", "")).lower()
            vetoed = str(m.get("vetoed_class", "")).lower()
            if cls != category and vetoed != category and not (words and words & set(name.split())):
                continue
            pb = m.get("photo_box")
            if not pb:
                continue
            x, y, w, h = (float(v) for v in pb)
            az = ((x + w / 2.0) / W - 0.5) * hfov
            d = self._dbearing(az, bearing)
            if d <= 30.0 and (best is None or d < best[0]):
                best = (d, idx, (x, y, w, h))
        return None if best is None else (best[1], best[2])

    def _detection_colour(self, context: PipelineContext, photo: Optional[PILImage.Image], category: str,
                          phrase: str, bearing: float, hfov: float) -> tuple[Optional[tuple[int, int, int]], str]:
        """Median colour of the photograph inside the best matching detection box."""
        if photo is None:
            return None, "no photograph"
        W, H = photo.size
        best = self._detection_box(context, photo, category, phrase, bearing, hfov)
        if best is None:
            return self._horizon_colour(photo, bearing, hfov)
        idx, (x, y, w, h) = best
        box = (max(0, int(x)), max(0, int(y)), min(W, int(math.ceil(x + w))), min(H, int(math.ceil(y + h))))
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            return None, f"detection {idx} box too small"
        arr = np.asarray(photo.convert("RGB").crop(box), dtype=np.float32).reshape(-1, 3)
        # Drop the sky-blue pixels a thin far structure is seen against.
        r, g, b = arr[:, 0], arr[:, 1], arr[:, 2]
        skyish = (b > r + 25) & (b > g + 10)
        keep = arr[~skyish] if (~skyish).sum() >= max(8, 0.2 * len(arr)) else arr
        med = np.median(keep, axis=0)
        return tuple(int(round(float(c))) for c in med), f"median of detection {idx}'s box ({box[2]-box[0]}x{box[3]-box[1]} px)"

    def _reconstructed_bridge(self, context: PipelineContext, photo: Optional[PILImage.Image], phrase: str, bearing: float,
                              hfov: float, centre: np.ndarray, u: np.ndarray, half_span: float, water_y: float,
                              deck_top: float, deck_width: float) -> Optional[tuple[trimesh.Trimesh, str, str]]:
        """The bridge's reconstruction laid across the channel, in terrain-local
        coordinates: its long axis along `u` over the span, its foot just under the
        water, the face it was photographed from towards the camera. Its height is the
        span times the proportions of its detection box in the photograph (Paris's
        Pont d'Iena: 307 x 25 px, 9 m on a 114 m span), no lower than the placeholder
        deck and no taller than the mesh's own proportions. None when asset generation
        made no bridge mesh."""
        source, src = None, None
        for i in range(8):
            cand = context.input_mesh(f"category_mesh_bridge_{i}")
            if cand is not None and cand.mesh is not None and len(cand.mesh.vertices):
                source, src = f"category_mesh_bridge_{i}", cand
                break
        if src is None:
            return None
        tm = src.mesh.copy()
        lo, hi = np.asarray(tm.bounds[0], dtype=float), np.asarray(tm.bounds[1], dtype=float)
        ext = hi - lo
        long_axis = 0 if ext[0] >= ext[2] else 2
        across = 2 - long_axis
        if ext[long_axis] < 1e-6 or ext[1] < 1e-6 or ext[across] < 1e-6:
            return None
        span = 2.0 * half_span
        own_h = span * ext[1] / ext[long_axis]
        target_h, why = deck_top - water_y, "the plan height"
        best = self._detection_box(context, photo, "bridge", phrase, bearing, hfov)
        if best is not None and best[1][2] > 4 and best[1][3] > 2:
            target_h = span * best[1][3] / best[1][2]
            why = f"the proportions of detection {best[0]}'s box ({best[1][2]:.0f}x{best[1][3]:.0f} px)"
        height = float(min(max(target_h, deck_top - water_y), own_h))
        sink = 0.05 * height
        # Local axes of the mesh onto the scene: long axis -> u, up -> up, the third
        # onto the channel axis with the sign that keeps it a rotation (no mirror).
        n = np.array([-u[2], 0.0, u[0]])
        e_long, e_across = (u, n) if long_axis == 0 else (n, u)
        basis = np.zeros((3, 3))
        basis[:, long_axis], basis[:, 1], basis[:, across] = e_long, (0.0, 1.0, 0.0), e_across
        if np.linalg.det(basis) < 0:
            basis[:, across] = -basis[:, across]
        # The reconstruction's +Z is the side it was photographed from; turn it half
        # round when that side would face away from the camera.
        if float(np.dot(basis[:, 2], -centre)) < 0:
            basis[:, 0], basis[:, 2] = -basis[:, 0], -basis[:, 2]
        scale = np.ones(3)
        scale[long_axis], scale[1], scale[across] = span / ext[long_axis], (height + sink) / ext[1], deck_width / ext[across]
        mid = (lo + hi) / 2.0
        m = np.eye(4)
        m[:3, :3] = basis @ np.diag(scale)
        m[:3, 3] = (np.array([centre[0], water_y - sink, centre[2]])
                    - m[:3, :3] @ np.array([mid[0], lo[1], mid[2]]))
        tm.apply_transform(m)
        note = (f"{source} laid {span:.0f} m across the channel, {height:.1f} m above water from {why} "
                f"(its own proportions would stand {own_h:.1f} m), {deck_width:.0f} m deep")
        return tm, source, note

    @staticmethod
    def _horizon_colour(photo: PILImage.Image, bearing: float, hfov: float) -> tuple[Optional[tuple[int, int, int]], str]:
        """No detection to read: the photograph's own pixels at the plan bearing, just
        under the skyline in that column (a far structure stands on the horizon)."""
        W, H = photo.size
        if hfov <= 0 or abs(bearing) > hfov / 2.0 + 2.0:
            return None, "bearing outside the photograph"
        cx = int(round((bearing / hfov + 0.5) * (W - 1)))
        x0, x1 = max(0, cx - 30), min(W, cx + 30)
        arr = np.asarray(photo.convert("RGB"), dtype=np.float32)
        strip = arr[:, x0:x1, :]
        r, g, b = strip[..., 0], strip[..., 1], strip[..., 2]
        # Sky is blue-dominant or a bright, unsaturated cloud.
        skyish = ((b > r + 15) & (b > g + 5)) | ((strip.min(-1) > 185) & (strip.max(-1) - strip.min(-1) < 45))
        ground_rows = np.flatnonzero((~skyish).mean(1) > 0.6)
        if ground_rows.size == 0:
            return None, "no skyline in the column"
        top = int(ground_rows[0])
        band = strip[top:min(H, top + 40)]
        px = band.reshape(-1, 3)
        sk = ((px[:, 2] > px[:, 0] + 15) & (px[:, 2] > px[:, 1] + 5)) | ((px.min(1) > 185) & (px.max(1) - px.min(1) < 45))
        # Foliage is not masonry: a structure on the skyline is read from the pixels
        # that are neither sky nor green.
        green = (px[:, 1] > px[:, 2] + 15) & (px[:, 1] >= px[:, 0] - 10)  # green and yellow-green foliage
        keep = px[~sk & ~green]
        if keep.shape[0] < 24:
            return None, f"only sky and foliage under the skyline at column {cx}"
        med = np.median(keep, axis=0)
        return tuple(int(round(float(c))) for c in med), f"photograph under the skyline at column {cx} (rows {top}-{top + 40}, {keep.shape[0]} px)"


    # ── rows ────────────────────────────────────────────────────────────────
    def _photo_without_people(self, context: PipelineContext, photo: PILImage.Image) -> PILImage.Image:
        """The photograph with its detected people painted out, for geometry that carries it.

        People are erased from the scene, but a row's facade is the photograph projected,
        and the two figures on San Francisco's steps stood on it. Each person box found in
        the photograph itself (Object Labeling's photo_detections) is filled in from the
        pixels around it."""
        try:
            import cv2
            found = context.input_object("photo_detections") or []
            W, H = photo.size
            mask = np.zeros((H, W), dtype=np.uint8)
            done = 0
            for d in found:
                box = d.get("photo_box") if isinstance(d, dict) else None
                if not box or str(d.get("class") or "").lower() not in ("person", "people", "pedestrian", "man", "woman", "child"):
                    continue
                x, y, w, h = (float(v) for v in box)
                if w * h > 0.02 * W * H:      # a figure that fills the frame is not a fill-in job
                    continue
                x0, y0 = max(0, int(x - 0.15 * w)), max(0, int(y - 0.15 * h))
                x1, y1 = min(W, int(math.ceil(x + 1.15 * w))), min(H, int(math.ceil(y + 1.15 * h)))
                mask[y0:y1, x0:x1] = 255
                done += 1
            if done:
                rgb = cv2.inpaint(np.asarray(photo.convert("RGB")), mask, 5, cv2.INPAINT_TELEA)
                self.log_info(f"Rows: {done} person box(es) in the photograph filled in before it is projected")
                return PILImage.fromarray(rgb)
        except Exception as e:  # the row is still worth building from the photograph as it is
            self.log_info(f"Rows: people not painted out of the photograph ({e})")
        return photo

    def _house_masks(self, photo: PILImage.Image, houses: list) -> dict[int, np.ndarray]:
        """Each boxed house cut out of the photograph (box-prompted SAM2), by house index.
        A cut-out that fills next to none of its box is not the house and is left out."""
        want = [(i, b) for i, (_c0, _c1, b) in enumerate(houses) if b is not None]
        if not want:
            return {}
        W, H = photo.size
        out: dict[int, np.ndarray] = {}
        try:
            from pipeline.segmentation.image_segmentation import ImageSeg
            from util.device_utils import DeviceStrategy, preferred_device
            px = [[int(b[0] * W), int(b[1] * H), max(1, int((b[2] - b[0]) * W)), max(1, int((b[3] - b[1]) * H))] for _i, b in want]
            seg = ImageSeg(preferred_device(DeviceStrategy.MEMORY)[0])
            try:
                got = seg.segment_boxes(Image(photo.convert("RGB")), px, self.temp)
            finally:
                seg.close()
            for (i, _b), bx, m in zip(want, px, got):
                m = np.asarray(m, dtype=bool)
                only = np.zeros((H, W), dtype=bool)
                only[bx[1]:bx[1] + bx[3], bx[0]:bx[0] + bx[2]] = m[bx[1]:bx[1] + bx[3], bx[0]:bx[0] + bx[2]]
                if only.sum() >= 0.25 * bx[2] * bx[3]:
                    out[i] = only
        except Exception as exc:  # noqa: BLE001
            self.log_warning(f"Rows: houses not cut out ({type(exc).__name__}: {exc}); each is shown as its columns")
        return out

    def _skyline_alpha(self, photo: PILImage.Image, box: list) -> Optional[np.ndarray]:
        """The photograph's pixels a building boxed [x, y, w, h] (fractions) is seen over: in
        each column its cut-out (box-prompted SAM2) reaches, everything from its roofline
        down. So the sky above and beside it is cut away, and what stands before its foot
        (trees, a bank) stays on the block as it did. None when it could not be cut out."""
        W, H = photo.size
        x, y, w, h = (float(v) for v in box)
        got = self._house_masks(photo, [(0, 0, (x, y, x + w, y + h))])
        m = got.get(0)
        if m is None:
            return None
        cols = m.any(axis=0)
        top = np.argmax(m, axis=0)
        rows = np.arange(H)[:, None]
        return (rows >= top[None, :]) & cols[None, :]

    def _row_model_request(self, context: PipelineContext, cfg, slug: str, read, W: int) -> tuple[str, list]:
        """(why this row's houses are to be real 3D models, the review's box for each house);
        ("", []) for prisms."""
        why, boxes = self._row_model_request_why(context, cfg, slug, read, W)
        return why, [q.get("photo_box") for q in boxes if isinstance(q, dict) and q.get("photo_box")]

    def _row_model_request_why(self, context: PipelineContext, cfg, slug: str, read, W: int) -> tuple[str, list]:
        mode = str(getattr(cfg, "row_models", "requested")).lower()
        if mode == "never":
            return "", []
        run_dir = getattr(context, "loaded_from", None) or (self.output.parent if self.output is not None else None)
        if run_dir is None:
            return ("the stage is set to model every row" if mode == "always" else ""), []
        try:
            from pathlib import Path
            from pipeline.scene_graph.graph_build import model_requests
            reqs = model_requests(Path(run_dir))
        except Exception as exc:  # noqa: BLE001
            self.log_info(f"Rows: the scene graph's model requests were not read ({type(exc).__name__}: {exc})")
            reqs = []
        x0, x1 = float(read.cols.min()) / W, float(read.cols.max() + 1) / W
        why, singles = "", []
        for r in reqs:
            node = r.get("node") or ""
            if node in (f"landmark_{slug}", f"mass_{slug}") or node.startswith(f"asset_structure_{slug}") or _slug(r.get("name") or "") == slug:
                return f"the scene graph's review asked for it on {node}: {str(r.get('detail') or '')[:100]}", list(r.get("parts") or [])
            b = r.get("photo_box")
            if b and r.get("class") in ("house", "building", "structure", "block", "facade"):
                inside = max(0.0, min(float(b[2]), x1) - max(float(b[0]), x0)) / max(float(b[2]) - float(b[0]), 1e-6)
                if inside > 0.6:
                    why = why or f"the scene graph's review listed '{r.get('name')}' over it as a model"
                    singles.append({"photo_box": b})
        if not why and mode == "always":
            why = "the stage is set to model every row"
        return why, singles

    def _build_rows(self, context: PipelineContext, cfg, scene, plan, landmarks: list[dict], photo: PILImage.Image, cam,
                    yaw: float, camera_xz: tuple[float, float], far_clip: float, far_start: float, height_map, grid_m: float,
                    ground_y, records: list[dict]) -> set[str]:
        """Plan landmarks that name a row of buildings, built house by house from the
        photograph's own depth (pipeline/structures/rows.py), and the skyline behind them.
        Returns the names of the landmarks it built."""
        from pipeline.structures import rows as R
        from pipeline.panorama_depth.calibration import CAMERA_HEIGHT_KEY
        from util.captured_cone import captured_cone_from_context
        done: set[str] = set()
        row_lms = [lm for lm in landmarks if ScenePlan.category_of(lm, "landmarks") == "building" and R.is_row(lm)]
        if not row_lms:
            return done
        cone = captured_cone_from_context(context, 4096, 2048)
        depth = context.input_depth(ContextKey.DEPTH)
        if cone is None or depth is None or getattr(depth, "depth", None) is None:
            self.log_info("Rows: no captured cone or no photograph depth; rows left to the block path")
            return done
        lm = min(row_lms, key=lambda l: abs(float(l["bearing_deg"])))
        if abs(float(lm["bearing_deg"])) > float(cone.hfov_deg) / 2.0 + 3.0:
            self.log_info(f"Rows: '{lm.get('name')}' is outside the photograph (bearing {float(lm['bearing_deg']):.0f}); left to the block path")
            return done
        name = str(lm.get("name") or "row")
        W, H = photo.size
        rcam = R.Camera(float(cone.hfov_deg), float(cone.vfov_deg), float(cone.pitch_deg), float(cam[1]), W, H)
        raw = np.asarray(depth.depth, dtype=np.float32)
        raw = raw.reshape(raw.shape[-2], raw.shape[-1])

        def fast_ground(x: float, z: float) -> Optional[float]:
            if height_map is not None and grid_m > 0 and max(abs(x), abs(z)) < grid_m / 2.0:
                return height_map_y_at(x, z, height_map, grid_m)
            return None

        # Depth-map units -> scene metres. First choice: the factor that stands the row's
        # foot on the scene's own ground (the scene is then consistent with itself: the lawn
        # ends where the houses begin). Then the camera-height calibration's factor.
        read_raw = R.read_row(photo, raw, rcam)
        if read_raw is None:
            self.log_info(f"Rows: no row found in the photograph's depth for '{name}'; left to the block path")
            return done
        scale, scale_note = None, ""
        gs = R.ground_scale(read_raw, rcam, fast_ground, max_m=(grid_m / 2.0 if grid_m > 0 else 300.0))
        if gs is not None:
            scale, scale_note = gs[0], f"the row's foot meets the scene's ground in {gs[1]} column(s)"
        else:
            est = context.input_object(CAMERA_HEIGHT_KEY) or {}
            if isinstance(est, dict) and float(est.get("scale") or 0.0) > 0.0:
                scale, scale_note = float(est["scale"]), "the camera-height calibration"
        if scale is None:
            plan_d = float(lm.get("distance_m") or 0.0)
            scale = plan_d / max(read_raw.line[1], 1e-6) if plan_d > 0 else 1.0
            scale_note = "the plan's distance" if plan_d > 0 else "none (depth-map units taken as metres)"
        read = R.read_row(photo, raw * scale, rcam)
        if read is None:
            return done
        a, b = read.line
        self.log_info(f"Rows: '{name}': facade line z = {a:+.2f} x + {b:.0f} m (depth x{scale:.2f} from {scale_note}; plan "
                      f"{float(lm.get('distance_m') or 0):.0f} m), {len(read.houses)} house(s) across {read.cols.size} of {W} column(s)"
                      + (f", far layer beyond {read.near_far_split:.0f} m" if read.near_far_split else "")
                      + ("; " + "; ".join(read.notes) if read.notes else ""))
        row_far = 0.0
        built = 0
        slug = _slug(name)
        why_models, boxes = self._row_model_request(context, cfg, slug, read, W)
        generator = None
        houses = [(c0, c1, None) for c0, c1 in read.houses]
        masks: dict[int, np.ndarray] = {}
        if why_models:
            if boxes:
                houses = R.houses_from_boxes(read, boxes, W)
                masks = self._house_masks(photo, houses)
            self.log_info(f"Rows: '{name}': its houses are built as 3D models ({why_models}); {sum(1 for h in houses if h[2])} "
                          f"of {len(houses)} boxed by the review, {len(masks)} cut out")
            try:
                from pipeline.model_generation.model_generation import ModelGenerator
                from util.device_utils import DeviceStrategy, preferred_device
                generator = ModelGenerator(preferred_device(DeviceStrategy.MEMORY)[0])
            except Exception as exc:  # noqa: BLE001
                self.log_warning(f"Rows: no model generator ({type(exc).__name__}: {exc}); prisms instead")
        modelled = 0
        for i, (c0, c1, box) in enumerate(houses):
            res = R.house_prism(photo, rcam, read, c0, c1, fast_ground, depth_m=(cfg.row_depth_m or None))
            if res is None:
                continue
            tm, info = res
            key = f"structure_{slug}_{i + 1}"
            model_note = ""
            # Without the review's boxes the reader's own split stands, and it cuts through
            # houses: only a house something saw whole is shown to the generator.
            if generator is not None and (box is not None or not boxes):
                try:
                    crop = R.house_crop(photo, read, c0, c1, mask=masks.get(i))
                    if crop is None:
                        raise ValueError("no cut-out")
                    tmp = self.temp / key
                    tmp.mkdir(parents=True, exist_ok=True)
                    if self.output is not None:
                        crop.save(self.output / f"{key}_crop.png")
                    gen = generator.meshify(Image(crop), tmp, seed=self.seed + i)
                    toward = getattr(gen, "toward_camera", None)
                    if toward is None or float(np.hypot(toward[0], toward[2])) < 0.2:
                        raise ValueError("the generator gave no side that faced the camera")
                    tm, fit = R.fit_model(gen.mesh, np.asarray(toward, dtype=float), info)
                    info["depth_m"] = fit["model_depth_m"]
                    model_note = (f"; a generated 3D model ({len(tm.faces)} triangles) scaled x{fit['scale']:.2f} to that height, drawn "
                                  f"x{fit['taller']:.2f} taller and x{fit['narrower']:.2f} along the row: {fit['model_width_m']:.1f} m wide, "
                                  f"{fit['model_depth_m']:.1f} m deep")
                    modelled += 1
                except Exception as exc:  # noqa: BLE001
                    self.log_warning(f"Rows: house {i + 1} not modelled ({type(exc).__name__}: {exc}); its prism stands")
            context.add_mesh(key, Mesh(tm))
            obj = Object3D.mesh(key, 0.0, 0.0, 0.0)
            obj.name = f"{name}: house {i + 1}"
            obj.rotation = vec3(0.0, yaw, 0.0)
            obj.unlit = not model_note            # a prism carries the photograph's own light; a model is lit by the scene
            scene.add_object(obj)
            built += 1
            row_far = max(row_far, info["distance_m"] + info["depth_m"])
            records.append({"name": obj.name, "category": "building", "status": "placed", "mesh": key, "row": name,
                            "bearing_deg": info["bearing_deg"], "distance_m": info["distance_m"], "height_m": info["height_m"],
                            "width_m": info["width_m"], "depth_m": info["depth_m"], "photo_box": info["photo_box"],
                            "representation": "model" if model_note else "prism",
                            "note": f"house {i + 1} of the row: silhouette of columns {c0}-{c1} pushed back {info['depth_m']:.0f} m, "
                                    f"{info['width_m']:.1f} m wide, {info['height_m']:.1f} m tall, base y {info['base_y']:.1f}" + model_note})
        if generator is not None:
            generator.close()
            self.log_info(f"Rows: '{name}': {modelled} of {built} house(s) are generated models")
        if not built:
            return done
        heights = [r["height_m"] for r in records if r.get("row") == name]
        self.log_info(f"Rows: '{name}': {built} house(s) built, {min(heights):.1f}-{max(heights):.1f} m tall "
                      f"(plan {float(lm.get('height_m') or 0):.0f} m), back wall {row_far:.0f} m out")
        plan.overrides.append({"field": f"structure: {name}", "plan": [float(lm["bearing_deg"]), float(lm["distance_m"]), float(lm.get("height_m") or 0)],
                               "evidence": lm.get("evidence"), "because": lm.get("because", ""), "measured": [0.0, float(b), float(np.median(heights))],
                               "measured_source": f"photograph depth x{scale:.2f} ({scale_note})", "used": [0.0, float(b), float(np.median(heights))],
                               "source": "measured", "note": f"{built} house prism(s) carrying the photograph"})
        done.add(name)
        # What the row stands in for: placed detections of structures over the row or the
        # far layer, and anything whose box sits on the facade and was placed behind it.
        filled_top = np.where(read.top >= 0, read.top, -1)
        row_recs = [r for r in records if r.get("row") == name and r.get("category") == "building"]
        row_back = max(r["depth_m"] for r in row_recs)
        ex = R._facade_point(rcam, read.line, np.array([float(read.cols.min()) + 0.5, float(read.cols.max()) + 0.5]))[0]
        x_lo, x_hi = float(min(ex)), float(max(ex))
        removed = []
        moved: list[str] = []
        keep = []
        for obj in scene.objects:
            idx = obj.source_index
            m = (context.input_object(f"metadata_{idx}") or {}) if idx is not None else {}
            pb = m.get("photo_box")
            if obj.mesh and str(obj.mesh).startswith("structure_"):
                keep.append(obj)
                continue
            if not pb or not m.get("in_captured_fov", True):
                # No box in the photograph (a painted plant, a synthetic instance): it goes
                # only when it stands inside the row's footprint or against its front.
                lx, lz = terrain_local_xz(obj.position["x"], obj.position["z"], yaw, camera_x=camera_xz[0], camera_z=camera_xz[1])
                fz0 = a * lx + b
                if x_lo - 1.0 <= lx <= x_hi + 1.0 and fz0 - 3.0 <= lz <= fz0 + row_back + 1.0 and math.hypot(lx, lz) > 1.0 \
                        and str(obj.mesh or "").startswith("category_mesh_"):
                    removed.append(f"'{obj.mesh}' (standing in the row, {lz:.0f} m out)")
                else:
                    keep.append(obj)
                continue
            cx = int(np.clip(pb[0] + pb[2] / 2.0, 0, W - 1))
            cy = pb[1] + pb[3] / 2.0
            cls = str(m.get("class", "")).lower()
            top_c, foot_c = int(filled_top[cx]), int(read.foot[cx])
            if top_c < 0:
                keep.append(obj)
                continue
            lx, lz = terrain_local_xz(obj.position["x"], obj.position["z"], yaw, camera_x=camera_xz[0], camera_z=camera_xz[1])
            fz = b / max(1e-6, 1.0 - a * (lx / max(lz, 1e-6)))
            on_facade = top_c <= cy <= foot_c
            if cls in STRUCTURE_CLASSES and cy <= foot_c:
                removed.append(f"{cls} '{m.get('name') or obj.mesh}'")
            elif on_facade and (lz > fz - 1.0 or pb[1] + pb[3] <= foot_c + 0.02 * H):
                # Its box lies on the facade and does not reach below the row's foot: the
                # facade already carries its pixels (a shrub against the wall), wherever the
                # object path stood it.
                if modelled and lz > 1.0:
                    # The houses are models now and carry nobody's pixels but their own: the
                    # hedge or the car in front of them stays, brought along its viewing ray
                    # to just before the facade when the object path stood it behind.
                    if lz > fz - 1.5:
                        f = max(fz - 1.5, 1.0) / lz
                        g0, g1 = ground_y(lx, lz), ground_y(lx * f, lz * f)
                        th_ = math.radians(yaw)
                        obj.position["x"] = camera_xz[0] + lx * f * math.cos(th_) + lz * f * math.sin(th_)
                        obj.position["z"] = camera_xz[1] - lx * f * math.sin(th_) + lz * f * math.cos(th_)
                        if g0 is not None and g1 is not None:
                            obj.position["y"] = g1 + (obj.position["y"] - g0) * f
                        obj.scale = vec3(obj.scale["x"] * f, obj.scale["y"] * f, obj.scale["z"] * f)
                        moved.append(f"{cls} '{m.get('name') or obj.mesh}' ({lz:.0f} m -> {lz * f:.0f} m)")
                    keep.append(obj)
                    continue
                removed.append(f"{cls} '{m.get('name') or obj.mesh}' (on the facade; placed {lz:.0f} m out, facade at {fz:.0f} m)")
            else:
                keep.append(obj)
        if moved:
            self.log_info(f"Rows: {len(moved)} object(s) in front of the modelled houses brought before the facade: " + ", ".join(moved[:12]))
        if removed:
            scene.objects[:] = keep
            self.log_info(f"Rows: {len(removed)} placed object(s) the row and its skyline now carry were taken out: " + ", ".join(removed[:12]))
        if cfg.row_skyline:
            caps = [v for v in (cfg.row_skyline_far_clip_fraction * far_clip if far_clip > 0 else 0.0,
                                2.2 * far_start if far_start > 0 else 0.0) if v > 0]
            d_sky = max(row_far + 40.0, min(caps) if caps else 3.0 * row_far)
            sk = R.skyline_wall(photo, rcam, read, d_sky)
            if sk is not None:
                tm, info = sk
                key = f"structure_{slug}_skyline"
                context.add_mesh(key, Mesh(tm))
                obj = Object3D.mesh(key, 0.0, 0.0, 0.0)
                obj.name = f"skyline behind {name}"
                obj.rotation = vec3(0.0, yaw, 0.0)
                obj.unlit = True
                scene.add_object(obj)
                records.append({"name": obj.name, "category": "skyline", "status": "placed", "mesh": key, "row": name,
                                "bearing_deg": 0.0, "distance_m": info["distance_m"], "height_m": info["height_m"],
                                "photo_box": info["photo_box"],
                                "note": f"everything not sky above the roofline ({info['share_of_photo']:.0%} of the photograph) on an arc "
                                        f"{info['distance_m']:.0f} m out, the sky cut out"})
                self.log_info(f"Rows: skyline behind '{name}': {info['share_of_photo']:.0%} of the photograph on an arc {d_sky:.0f} m out "
                              f"(far clip {far_clip:.0f} m, far field from {far_start:.0f} m)")
        context.add_scene(ContextKey.SCENE, scene)
        return done

    @staticmethod
    def _review_box(context: PipelineContext, name_words: set) -> Optional[list]:
        """The box [x, y, w, h] (fractions of the photograph) Inventory Review gave the thing of
        this name when it listed it as missing, or None."""
        rec = context.input_object("inventory_review") or {}
        best = None
        for m in (rec.get("missing") or []) if isinstance(rec, dict) else []:
            box = m.get("photo_box") if isinstance(m, dict) else None
            if not (isinstance(box, list) and len(box) == 4) or int(m.get("count") or 1) > 1:
                continue
            n = len(name_words & _name_words(str(m.get("name") or "")))
            if n and (best is None or n > best[0]):
                best = (n, [float(v) for v in box])
        return best[1] if best else None

    # ── stage ───────────────────────────────────────────────────────────────
    def run(self, context: PipelineContext) -> PipelineContext:
        cfg: StructurePlaceholdersConfiguration = self.config
        records: list[dict] = []
        scene = context.input_scene(ContextKey.SCENE)
        plan = ScenePlan.from_context(context)
        if scene is None or plan is None:
            self.log_info("No scene or no plan; nothing to place")
            context.add_object(ContextKey.STRUCTURE_PLACEHOLDERS, records)
            context.add_object(MARKER, True)
            return context

        landmarks = [lm for lm in plan.items("landmarks", cfg.min_evidence)
                     if ScenePlan.category_of(lm, "landmarks") in cfg.categories
                     and isinstance(lm.get("bearing_deg"), (int, float))
                     and isinstance(lm.get("distance_m"), (int, float)) and lm.get("distance_m") > 0]
        if not landmarks:
            self.log_info("The plan names no visible structure of a placeholder category")
            context.add_object(ContextKey.STRUCTURE_PLACEHOLDERS, records)
            context.add_object(MARKER, True)
            return context

        terrain_mesh = context.input_mesh(ContextKey.TERRAIN_MESH)
        water_mesh = context.input_mesh(ContextKey.WATER_MESH)
        height_map = context.input_depth(ContextKey.HEIGHT_MAP)
        grid_m = float((context.input_object(ContextKey.HEIGHT_MAP_PARAMS) or {}).get("grid_size_meters", 0.0))
        terrain_plan = context.input_object(ContextKey.TERRAIN_PLAN) or {}
        channel = terrain_plan.get("channel") if isinstance(terrain_plan, dict) else None
        hfov = float(terrain_plan.get("hfov_deg", 0.0) or 0.0) if isinstance(terrain_plan, dict) else 0.0
        if hfov <= 0.0:
            intr = context.input_object(ContextKey.INTRINSICS)
            hfov = float(getattr(intr, "fov", 60.0) or 60.0)
        photo_img = context.input_image(ContextKey.INPUT)
        photo = photo_img.image if photo_img is not None else None
        yaw = float(scene.skybox_rotation or 0.0)
        cam = scene.extrinsics.translation if scene.extrinsics is not None else (0.0, 0.0, 0.0)
        camera_xz = (float(cam[0]), float(cam[2]))
        far_clip = float(scene.far_clip_plane or 0.0)
        max_d = cfg.far_clip_fraction * far_clip if far_clip > 0 else None
        # The far-field backdrop shell stands at the depth ceiling (Paris: 531 m, band
        # floor 478 m); anything placed beyond it is painted over. A structure stands
        # in front of the shell, at the far-field start at most.
        far_start = float(context.input_object(ContextKey.FAR_FIELD_START_M) or 0.0)
        if far_start > 0.0:
            max_d = min(max_d, far_start) if max_d else far_start

        def ground_y(local_x: float, local_z: float) -> Optional[float]:
            hits = [y for y in (mesh_y_at(local_x, local_z, m) for m in (terrain_mesh, water_mesh) if m is not None)
                    if y is not None]
            if hits:
                return max(hits)
            if height_map is not None and grid_m > 0:
                return height_map_y_at(local_x, local_z, height_map, grid_m)
            return None

        # What Scene Generation already placed as a mesh, by class, bearing and name.
        placed: list[tuple[str, float, float, float, str, float]] = []
        # ... and what it stood up as a picture that turns to face the viewer (its model was
        # refused): a block built for the same thing takes its place.
        flat: list[tuple] = []
        pano = context.input_panorama(ContextKey.PANORAMA)
        pano_h = float(pano.height) if pano is not None else 2048.0
        for obj in scene.objects:
            if obj.source_index is None:
                continue
            m = context.input_object(f"metadata_{obj.source_index}") or {}
            lx, lz = terrain_local_xz(obj.position["x"], obj.position["z"], yaw, camera_x=camera_xz[0], camera_z=camera_xz[1])
            if not obj.mesh:
                flat.append((obj, str(m.get("class", "")).lower(), self._bearing_of_local(lx, lz),
                             str(m.get("name") or m.get("phrase") or "").lower(),
                             (float(m["box"][3]) * 180.0 / pano_h) if m.get("box") else 0.0))
                continue
            placed.append((str(m.get("class", "")).lower(), self._bearing_of_local(lx, lz), float(math.hypot(lx, lz)),
                           float(m.get("world_height") or 0.0), str(m.get("name") or m.get("phrase") or "").lower(),
                           # its height in the picture, degrees (the detection box on the 2:1 panorama)
                           (float(m["box"][3]) * 180.0 / pano_h) if m.get("box") else 0.0))

        rows_done: set[str] = set()
        if cfg.rows and photo is not None:
            try:
                rows_done = self._build_rows(context, cfg, scene, plan, landmarks, self._photo_without_people(context, photo), cam, yaw, camera_xz, far_clip,
                                             far_start, height_map, grid_m, ground_y, records)
            except Exception as exc:  # noqa: BLE001
                self.log_warning(f"Rows: not built ({type(exc).__name__}: {exc})")
        landmarks = [lm for lm in landmarks if str(lm.get("name") or "") not in rows_done]

        task = self.create_progress(len(landmarks), "Structure placeholders…")
        for lm in landmarks:
            category = ScenePlan.category_of(lm, "landmarks")
            name = str(lm.get("name") or category)
            bearing = float(lm["bearing_deg"])
            distance = float(lm["distance_m"])
            height = float(lm.get("height_m") or 0.0)
            if height <= 0.0:
                height = 10.0 if category == "bridge" else 20.0
            tol = 8.0 if category == "tree" else cfg.bearing_match_deg
            # A tree landmark counts as present only when a placed tree of comparable
            # height stands near its bearing and distance (a 2 m sapling at 15 m is not
            # the 9 m lone fir the plan names).
            # A built structure counts as present when a mesh of its category, of any structure
            # class, or carrying its name stands near its bearing: the plan may file the Eiffel
            # Tower under "building" while its detection is a "tower" landmark card, and a 115 m
            # block in front of that card hid the whole skyline (Paris mac1, 2026-11-23).
            name_words = _name_words(name) | _name_words(str(lm.get("phrase") or ""))
            def _same_thing(p) -> bool:
                # The same class, the same name, or -- only for a generic plan category
                # (building, structure, landmark) -- any placed structure. A specific one
                # (bridge, tower) is not stood in for by another kind: the Pont d'Iéna was
                # skipped on 2026-11-23 because the Eiffel card stood 20 deg away.
                if category == "tree":
                    return p[0] == category
                if p[0] == category or bool(name_words & _name_words(p[4])):
                    return True
                return category in GENERIC_STRUCTURE and p[0] in STRUCTURE_CLASSES
            # ... and of something like its size from the camera: a 3 m statue on the
            # rotunda's frieze, named "statue on rotunda frieze", is not the 49 m rotunda.
            ang = math.degrees(math.atan2(height, distance))

            def _its_size(p) -> bool:
                # of its own class or name: a quarter of its height in the picture; any other
                # structure standing in for it (a generic plan category): half
                own = p[0] == category or bool(name_words & _name_words(p[4]))
                return len(p) < 6 or p[5] <= 0.0 or p[5] >= (0.25 if own else 0.5) * ang
            near = [p for p in placed if _same_thing(p) and self._dbearing(p[1], bearing) <= tol
                    and (_its_size(p) if category != "tree" else (abs(p[2] - distance) <= max(10.0, 0.5 * distance)
                                                                  and p[3] >= 0.5 * height))]
            if near:
                self.log_info(f"  '{name}' ({category}, bearing {bearing:.0f}): a placed {near[0][0] or category} mesh"
                              + (f" '{near[0][4]}'" if near[0][4] else "") + f" already stands within {tol:.0f} deg"
                              + (f" at {near[0][2]:.0f} m, {near[0][3]:.1f} m tall" if category == "tree" else "")
                              + "; skipped")
                records.append({"name": name, "category": category, "status": "already placed"})
                self.advance_progress(task)
                continue
            d = min(distance, max_d) if max_d else distance
            f = d / distance
            h = height * f
            az = math.radians(bearing)
            lx, lz = d * math.sin(az), d * math.cos(az)
            colour, colour_note = self._detection_colour(context, photo, category, str(lm.get("phrase") or name), bearing, hfov)
            if colour is None:
                colour = (150, 148, 140)
                colour_note = "not measured (" + colour_note + "); neutral grey"
            parts: list[tuple[np.ndarray, np.ndarray]] = []
            photo_block = None
            cut_out = False
            if category == "tree":
                # The plan's named tree (Rainier's lone fir at the left edge) as an
                # instance of the species layer's conifer, scaled to the plan height,
                # on the ground at the plan bearing and distance.
                species = context.input_object(ContextKey.SPECIES_MESHES) or {}
                tree_keys = [k for k, v in species.items() if k.startswith("category_mesh_tree_") and "variant_of" not in v]
                if not tree_keys:
                    self.log_info(f"  '{name}' (tree): no species tree mesh to stand in; skipped")
                    records.append({"name": name, "category": category, "status": "no species mesh"})
                    self.advance_progress(task)
                    continue
                gy = ground_y(lx, lz)
                if gy is None:
                    self.log_info(f"  '{name}' (tree): no terrain under bearing {bearing:.0f} at {d:.0f} m; skipped")
                    records.append({"name": name, "category": category, "status": "no ground"})
                    self.advance_progress(task)
                    continue
                tkey = sorted(tree_keys)[0]
                tmesh = context.input_mesh(tkey)
                if tmesh is None:
                    self.advance_progress(task)
                    continue
                mesh_h = float(tmesh.extents[1]) or 1.0
                scale = h / mesh_h
                th = math.radians(yaw)
                wx = camera_xz[0] + lx * math.cos(th) + lz * math.sin(th)
                wz = camera_xz[1] - lx * math.sin(th) + lz * math.cos(th)
                obj = Object3D.mesh(tkey, wx, gy - float(tmesh.mesh.bounds[0][1]) * scale, wz)
                obj.name = name
                obj.scale = vec3(scale, scale, scale)
                obj.rotation = vec3(0.0, float((self.seed * 37 + int(bearing)) % 360), 0.0)
                scene.add_object(obj)
                note = f"{tkey} scaled x{scale:.2f} to {h:.1f} m on ground y {gy:.1f}"
                self.log_info(f"  '{name}' (tree, {lm.get('evidence')}): {note}; bearing {bearing:.0f}, {d:.0f} m")
                records.append({"name": name, "category": category, "status": "placed", "mesh": tkey, "bearing_deg": bearing,
                                "distance_m": d, "height_m": h, "note": note})
                plan.overrides.append({"field": f"structure: {name}", "plan": [bearing, distance, height], "evidence": lm.get("evidence"),
                                       "because": lm.get("because", ""), "measured": None, "measured_source": "none",
                                       "used": [bearing, d, h], "source": "plan", "note": note})
                self.advance_progress(task)
                continue
            if category == "bridge" and isinstance(channel, dict) and channel.get("width"):
                slope = float(channel.get("slope", 0.0))
                offset = float(channel.get("offset", 0.0))
                width = float(channel["width"]) * 1.0
                water_y = float(channel.get("water_y", 0.0))
                bank_y = float(channel.get("bank_y", water_y))
                xc = offset + slope * lz
                if grid_m > 0 and max(abs(xc), abs(lz)) > grid_m / 2.0:
                    # Beyond the terrain there is no river to cross: the bridge stood
                    # over nothing, behind the backdrop that carries its picture, and
                    # showed over the backdrop's canopy as a grey sliver in the sky
                    # (Paris's Pont d'Iena, laid 368 m out past a +-200 m grid).
                    self.log_info(f"  '{name}' (bridge, {lm.get('evidence')}): bearing {bearing:.0f}, {d:.0f} m is beyond the "
                                  f"terrain (+-{grid_m / 2.0:.0f} m), no water under it; left to the backdrop's picture of it")
                    records.append({"name": name, "category": category, "status": "beyond the terrain",
                                    "bearing_deg": bearing, "distance_m": d, "plan_distance_m": distance})
                    self.advance_progress(task)
                    continue
                axis = np.array([slope, 0.0, 1.0]); axis /= np.linalg.norm(axis)
                u = np.array([axis[2], 0.0, -axis[0]])  # across the river
                centre = np.array([xc, 0.0, lz])
                deck_top = max(water_y + h, bank_y + 1.0)
                deck_bot = deck_top - cfg.deck_thickness_m
                half_span = width / 2.0 + 12.0
                built = self._reconstructed_bridge(context, photo, str(lm.get("phrase") or name), bearing, hfov,
                                                   centre, u, half_span, water_y, deck_top, cfg.deck_width_m)
                if built is not None:
                    tm, source, note = built
                    key = f"structure_{_slug(name)}"
                    context.add_mesh(key, Mesh(tm))
                    obj = Object3D.mesh(key, 0.0, 0.0, 0.0)
                    obj.name = name
                    obj.rotation = vec3(0.0, yaw, 0.0)
                    scene.add_object(obj)
                    self.log_info(f"  '{name}' (bridge, {lm.get('evidence')}): {note}; bearing {bearing:.0f}, {d:.0f} m"
                                  + (f" (plan {distance:.0f} m, scaled x{f:.2f})" if f < 0.999 else ""))
                    records.append({"name": name, "category": category, "status": "placed", "mesh": key, "source_mesh": source,
                                    "bearing_deg": bearing, "distance_m": d, "plan_distance_m": distance, "height_m": h,
                                    "note": note})
                    plan.overrides.append({"field": f"structure: {name}", "plan": [bearing, distance, height],
                                           "evidence": lm.get("evidence"), "because": lm.get("because", ""), "measured": None,
                                           "measured_source": "none (absorbed into the backdrop)", "used": [bearing, d, h],
                                           "source": "plan", "note": note})
                    self.advance_progress(task)
                    continue
                parts.append(_oriented_box(centre + np.array([0.0, (deck_top + deck_bot) / 2.0, 0.0]), u, half_span,
                                           cfg.deck_thickness_m / 2.0, cfg.deck_width_m / 2.0))
                for sw in (-1, 1):
                    parts.append(_oriented_box(centre + np.array([0.0, deck_top + 0.6, 0.0]) + sw * (cfg.deck_width_m / 2.0 - 0.4) * np.array([-u[2], 0.0, u[0]]),
                                               u, half_span, 0.6, 0.4))
                n_piers = max(2, int(round(width / cfg.pier_spacing_m)) + 1)
                for k in range(n_piers):
                    t = -width / 2.0 + width * k / (n_piers - 1)
                    pc = centre + t * u
                    parts.append(_oriented_box(np.array([pc[0], (water_y - 2.0 + deck_bot) / 2.0, pc[2]]), u, 1.8,
                                               (deck_bot - water_y + 2.0) / 2.0, cfg.deck_width_m / 2.0 + 0.5))
                base_y = water_y
                note = f"deck {2*half_span:.0f} m across the channel ({width:.0f} m) on {n_piers} piers, top {deck_top - water_y:.1f} m above water"
            else:
                gy = ground_y(lx, lz)
                # The terrain grid may end before the plan distance: walk the ray in
                # until it stands on reconstructed ground, keeping the angular size.
                steps = 0
                while gy is None and d > 40.0 and steps < 24:
                    d *= 0.92
                    steps += 1
                    f = d / distance
                    h = height * f
                    lx, lz = d * math.sin(az), d * math.cos(az)
                    gy = ground_y(lx, lz)
                if gy is None:
                    self.log_info(f"  '{name}' ({category}): no terrain under bearing {bearing:.0f} at {d:.0f} m; skipped")
                    records.append({"name": name, "category": category, "status": "no ground"})
                    self.advance_progress(task)
                    continue
                w = max(h * 1.6, 18.0) * (1.0 if category == "building" else 1.0)
                # Inventory Review boxed it in the photograph when it listed it as missing: the
                # block is then as wide as the thing, not 1.6 times its height (a 78 m block for
                # the 49 m rotunda carried the sky and the trees either side of it).
                rbox = self._review_box(context, name_words)
                if rbox is not None and hfov > 0.0:
                    th = math.tan(math.radians(hfov) / 2.0)
                    a0 = math.atan((2.0 * rbox[0] - 1.0) * th)
                    a1 = math.atan((2.0 * (rbox[0] + rbox[2]) - 1.0) * th)
                    if abs(math.degrees((a0 + a1) / 2.0) - bearing) <= max(6.0, math.degrees(a1 - a0) / 2.0):
                        w = max(6.0, 1.05 * 2.0 * d * math.tan((a1 - a0) / 2.0))
                        az = (a0 + a1) / 2.0
                        bearing = math.degrees(az)
                        lx, lz = d * math.sin(az), d * math.cos(az)
                        gy2 = ground_y(lx, lz)
                        gy = gy2 if gy2 is not None else gy
                silhouette = None
                if cfg.project_photo and cfg.cut_to_silhouette and photo is not None and hfov > 0.0:
                    # The outline it is cut to: the review's box when that is this thing (it set the
                    # block's bearing above), else the box of its own detection, when that lies
                    # within the block as seen from the camera.
                    cut_box = None
                    half_ang = math.degrees(math.atan2(w / 2.0, d))
                    if rbox is not None and abs(math.degrees(az) - (rbox[0] + rbox[2] / 2.0 - 0.5) * hfov) <= half_ang:
                        cut_box = rbox
                    else:
                        det = self._detection_box(context, photo, category, str(lm.get("phrase") or name), bearing, hfov)
                        if det is not None:
                            bx, by, bw, bh = det[1]
                            # ... and is the thing, not a fragment of it: at least half the block's width
                            if (abs(((bx + bw / 2.0) / photo.width - 0.5) * hfov - bearing) <= half_ang
                                    and bw / photo.width * hfov >= half_ang):
                                cut_box = [bx / photo.width, by / photo.height, bw / photo.width, bh / photo.height]
                    if cut_box is not None:
                        silhouette = self._skyline_alpha(photo, cut_box)
                u = np.array([math.cos(az), 0.0, -math.sin(az)])  # facing the camera
                centre = np.array([lx, gy + h / 2.0, lz])
                parts.append(_oriented_box(centre, u, w / 2.0, h / 2.0, max(8.0, w * 0.4)))
                base_y = gy
                note = f"block {w:.0f} x {h:.0f} m on ground y {gy:.1f}"
                if cfg.project_photo and photo is not None:
                    try:
                        from util.captured_cone import captured_cone_from_context
                        cone = captured_cone_from_context(context, 4096, 2048)
                        if cone is not None:
                            photo_tm, in_frame = _photo_block_mesh(centre, u, w / 2.0, h / 2.0, max(8.0, w * 0.4), photo,
                                                                   float(cone.hfov_deg), float(cone.vfov_deg), float(cone.pitch_deg),
                                                                   float(cam[1]), colour, alpha=silhouette)
                            if in_frame >= cfg.project_photo_min_fraction:
                                photo_block = photo_tm
                                note += f", carrying the photograph ({in_frame:.0%} of its camera-facing surface is in frame)"
                                if silhouette is not None and getattr(photo_tm.visual.material, "alphaMode", None) == "MASK":
                                    cut_out = True
                                    note += ", cut to its outline in the photograph"
                    except Exception as exc:
                        self.log_warning(f"  '{name}': photograph not projected ({type(exc).__name__}: {exc})")
            tm = photo_block if photo_block is not None else _flat_colour_mesh(parts, colour)
            key = f"structure_{_slug(name)}"
            context.add_mesh(key, Mesh(tm))
            obj = Object3D.mesh(key, 0.0, 0.0, 0.0)
            obj.name = name
            obj.rotation = vec3(0.0, yaw, 0.0)
            if cut_out:
                obj.unlit = True                  # the photograph's own pixels, lit already
            scene.add_object(obj)
            # The same thing standing as a turning picture is taken down: the block is it now.
            gone = [] if photo_block is None else [fl for fl in flat if (fl[1] == category or bool(name_words & _name_words(fl[3])))
                    and self._dbearing(fl[2], bearing) <= tol and (fl[4] <= 0.0 or fl[4] >= 0.25 * ang)]
            for fl in gone:
                if fl[0] in scene.objects:
                    scene.objects.remove(fl[0])
                    flat.remove(fl)
                    note += f"; billboard of detection {fl[0].source_index} taken down"
            self.log_info(f"  '{name}' ({category}, {lm.get('evidence')}): {note}; bearing {bearing:.0f}, "
                          f"{d:.0f} m" + (f" (plan {distance:.0f} m, scaled x{f:.2f})" if f < 0.999 else "")
                          + f"; colour {colour} from {colour_note}")
            records.append({"name": name, "category": category, "status": "placed", "mesh": key, "bearing_deg": bearing,
                            "distance_m": d, "plan_distance_m": distance, "height_m": h, "colour": list(colour),
                            "colour_source": colour_note, "note": note})
            plan.overrides.append({"field": f"structure: {name}", "plan": [bearing, distance, height], "evidence": lm.get("evidence"),
                                   "because": lm.get("because", ""), "measured": None, "measured_source": "none (absorbed into the backdrop)",
                                   "used": [bearing, d, h], "source": "plan", "note": note})
            self.advance_progress(task)
        self.finish_progress(task)
        placed_n = sum(1 for r in records if r["status"] == "placed")
        self.log_info(f"Structure placeholders: {placed_n} built, {len(records) - placed_n} skipped")
        if placed_n or rows_done:
            context.add_scene(ContextKey.SCENE, scene)
        plan.publish(context, "structures")
        context.add_object(ContextKey.STRUCTURE_PLACEHOLDERS, records)
        context.add_object(MARKER, True)
        return context

    def has_expected_output(self, context: PipelineContext) -> bool:
        return context.object(MARKER) is True
