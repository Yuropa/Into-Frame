"""Urban Riverbank: a city river's quays, upper quays, tree rows and street walls outside
the photograph (server/pipeline/urban/urban_riverbank.py; geometry in riverbank.py,
textures in materials.py).

Runs when the scene plan reads the place as a city (or its banks as quays) and the
terrain plan has a river channel. For each bank the plan calls a quay (water.bank_left
/ bank_right; a city river's unspecified bank counts as one), it sweeps the quay along
the tracked bank everywhere the photograph does not show, and, when the plan puts the
camera on a bridge, builds the deck under it. The upper quay's level is the bridge
deck's when there is one (the street the bridge carries), else the configured rise.

Scene plants (trees, shrubs) standing inside the new upper quay or street wall are
removed -- the dressing's own tree rows replace them; boats and everything else stay.

Input   ContextKey.SCENE, SCENE_PLAN, TERRAIN_MESH, TERRAIN_PLAN, HEIGHT_MAP_PARAMS,
        SPECIES_MESHES, INTRINSICS, INPUT, PANORAMA_REGION_TYPE_MAP_TERRAIN (for the built colour)
Output  urban_* meshes, objects appended to ContextKey.SCENE, "urban_riverbank" record
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from logging import Logger
from pathlib import Path
from typing import Any, Optional

import numpy as np
import trimesh
from PIL import Image as PILImage

from pipeline.pipeline_context import ContextKey, PipelineContext
from pipeline.pipeline_stage import PipelineStage, PipelineStageConfiguration
from pipeline.urban import materials as mat
from pipeline.urban import riverbank as rb
from scene.mesh import Mesh
from scene.object import Object3D, vec3

RECORD = "urban_riverbank"
MARKER = "urban_riverbank_complete"
CITY_WORDS = ("city", "urban", "town", "quay", "embankment", "harbour", "harbor", "canal", "dock", "port", "promenade")
QUAY_WORDS = ("quay", "embankment", "wall", "promenade", "dock", "wharf", "bulkhead", "pier", "masonry", "stone")
NATURAL_WORDS = ("beach", "natural", "grass", "reed", "forest", "wood", "meadow", "sand", "rock", "cliff", "marsh", "field")
CAMERA_BUILDING_WORDS = ("window", "balcony", "upper floor", "upper-floor", "storey", "apartment", "hotel")
PLANT_PREFIXES = ("category_mesh_tree", "category_mesh_shrub", "category_mesh_bush", "category_mesh_hedge",
                  "category_mesh_plant", "category_mesh_flower", "category_mesh_grass")
ROOT = Path(__file__).resolve().parents[3]


class UrbanRiverbankConfiguration(PipelineStageConfiguration):
    def __init__(self, name: str, device, torch_dtype: Any, log: Logger, keys=None, seed: int = 0,
                 generate_textures: bool = True, texture_steps: int = 28, texture_guidance: float = 3.5,
                 lora_scale: float = 0.8, match_source_style: bool = True, repaint_textures: bool = True,
                 repaint_max_px: int = 1536, reference_scale: float = 0.0, style_transfer: bool = True,
                 style_scale: float = 1.5, style_strength: float = 0.7, style_photo_scale: float = 1.0,
                 style_photo_strength: float = 0.6, break_repeats: bool = True,
                 atlas_repeats: int = 4, match_seams: bool = True, seam_delta_e: float = 8.0, seam_max_dl: float = 15.0,
                 retone_trees: bool = False, recreate: str = "off", recreate_model: str = "anthropic:claude-sonnet-5-5",
                 recreate_reach_m: float = 250.0, recreate_rows: int = 2, recreate_spacing: float = 0.5,
                 recreate_max_usd: float = 0.5, recreate_retone: bool = True,
                 **geometry):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        self.generate_textures = bool(generate_textures)
        # The invented surfaces take their look from the picture (pipeline/urban/style.py):
        # colour-matched to its built pixels, and repainted image-to-image from there.
        self.match_source_style = bool(match_source_style)
        self.repaint_textures = bool(repaint_textures)
        self.repaint_max_px = int(repaint_max_px)
        # How strongly the Material Director's reference crop steers a repaint as an image (its
        # Redux tokens' scale beside the text's). 0, the default: not shown -- the tokens carry the
        # reference's contents into the texture (material_director/transfer.py); the reference then
        # gives the repaint its material words and its colour only.
        self.reference_scale = float(reference_scale)
        # The Material Director's `transfer`: a repainted texture is redrawn in the look of the
        # photograph's nearest related surface by a style-only image reference (SDXL with the
        # IP-Adapter on its style block; material_director/transfer.py).
        self.style_transfer = bool(style_transfer)
        self.style_scale = float(style_scale)
        self.style_strength = float(style_strength)
        # with the photograph as a whole for the look (no part of it shows the surface)
        self.style_photo_scale = float(style_photo_scale)
        self.style_photo_strength = float(style_photo_strength)
        # Each plain tile laid out as atlas_repeats x atlas_repeats varied repeats in one image
        # (pipeline/urban/variation.py), so a stain is not seen again every four metres.
        self.break_repeats = bool(break_repeats)
        self.atlas_repeats = int(atlas_repeats)
        # Invented paving is compared in tone with the ground beside it and regraded toward it when
        # they differ by more than seam_delta_e (Lab), by at most seam_max_dl in lightness.
        self.match_seams = bool(match_seams)
        self.seam_delta_e = float(seam_delta_e)
        self.seam_max_dl = float(seam_max_dl)
        # Street trees retoned to the photographed trees' leaf colour (photo_match.tree_copy). Off: the
        # photograph's leaf pixels are lit leaves, and taken as the leaves' own colour and lit again they
        # came out yellower and brighter than the modelled trees (Paris). Needs the light divided out first.
        self.retone_trees = bool(retone_trees)
        # What the photograph shows, rebuilt as geometry and anchored to it (pipeline/urban/recreate.py).
        # off: nothing changes. agent: one call decides the mode (full / near / off) and, per element,
        # recreate or keep the photograph's pixels. near, full: that mode without a call.
        self.recreate = str(recreate or "off").lower()
        self.recreate_model = str(recreate_model)
        self.recreate_reach_m = float(recreate_reach_m)
        self.recreate_rows = int(recreate_rows)
        self.recreate_spacing = float(recreate_spacing)
        self.recreate_max_usd = float(recreate_max_usd)
        # The recreated line of trees in the curtain's own leaf colour (delit, so lit once).
        self.recreate_retone = bool(recreate_retone)
        self.texture_steps = int(texture_steps)
        self.texture_guidance = float(texture_guidance)
        self.lora_scale = float(lora_scale)
        known = {f for f in rb.RiverbankConfig.__dataclass_fields__}
        self.geometry = {k: (tuple(v) if isinstance(v, list) else v) for k, v in geometry.items() if k in known}


def plan_triggers(plan: dict) -> tuple[bool, dict, str]:
    """(dress?, {"left": kind, "right": kind}, why) from the scene plan's dict."""
    place = plan.get("place") or {}
    terrain = plan.get("terrain") or {}
    water = plan.get("water") or {}
    text = " ".join(str(x) for x in (place.get("kind"), place.get("name"), terrain.get("kind"), terrain.get("ground"))).lower()
    kind = str(water.get("kind") or "").lower()
    if kind not in ("river", "canal", "stream"):
        return False, {}, f"water is '{kind or 'none'}', not a river"
    banks = {}
    for side in ("left", "right"):
        b = str(water.get(f"bank_{side}") or "").lower()
        if any(w in b for w in QUAY_WORDS):
            banks[side] = "quay"
        elif any(w in b for w in NATURAL_WORDS):
            banks[side] = b or "natural"
        else:
            banks[side] = "quay" if any(w in text for w in CITY_WORDS) else (b or "unknown")
    if not any(v == "quay" for v in banks.values()):
        return False, banks, "no bank is a quay and the place is not a city"
    return True, banks, f"place '{place.get('kind')}', banks {banks}"


def _tree_keys(context: PipelineContext, scene) -> list[str]:
    """Broadleaf species meshes for street trees: the plan's own trees, weeping forms excluded."""
    species = context.input_object(ContextKey.SPECIES_MESHES) or {}
    keys = []
    for k, v in species.items():
        if not k.startswith("category_mesh_tree_") or "variant_of" in v:
            continue
        form = str(v.get("form") or "").lower()
        if any(w in form for w in ("weep", "conifer", "palm", "column")):
            continue
        keys.append(k)
    placed = {o.mesh for o in scene.objects if o.mesh}
    for k in list(keys):
        for v in range(1, 4):
            if f"{k}_v{v}" in placed:
                keys.append(f"{k}_v{v}")
    return sorted(set(keys))


def _built_colour(context: PipelineContext) -> Optional[tuple]:
    """Median colour of the photograph's built pixels (region type 'built'), for tinting
    the generated stone; None when the photo shows none."""
    try:
        from util.captured_cone import captured_cone_from_context
        tmap = context.input_depth(ContextKey.PANORAMA_REGION_TYPE_MAP_TERRAIN)
        photo = context.input_image(ContextKey.INPUT)
        if tmap is None or photo is None:
            return None
        t = np.asarray(tmap.depth if hasattr(tmap, "depth") else tmap)
        h, w = t.shape[:2]
        cc = captured_cone_from_context(context, w, h)
        if cc is None:
            return None
        (u0, u1), (v0, v1) = cc.u_range, cc.v_range
        sub = t[int(max(0, v0)):int(min(h, v1)), int(max(0, u0)):int(min(w, u1))]
        img = np.asarray(photo.image.convert("RGB").resize((sub.shape[1], sub.shape[0])), dtype=np.float32)
        built = sub.astype(int) == 5
        if built.sum() < 200:
            return None
        return tuple(float(x) for x in np.median(img[built], axis=0))
    except Exception:
        return None


def textured(tm: trimesh.Trimesh, image: PILImage.Image, roughness: float = 0.85, repeats=(1, 1)) -> trimesh.Trimesh:
    """The mesh with one base-colour texture; an RGBA image is a cut-out (glTF MASK).
    `repeats`: how many of the mesh's texture repeats the image holds (u, v): its UVs are
    divided by them (materials.build_textures' atlases)."""
    from trimesh.visual.material import PBRMaterial
    out = trimesh.Trimesh(tm.vertices, tm.faces, process=False)
    cut = image.mode == "RGBA"
    out.visual = trimesh.visual.TextureVisuals(
        uv=np.asarray(tm.visual.uv, dtype=np.float64) / np.asarray(repeats, dtype=np.float64),
        material=PBRMaterial(baseColorTexture=image if cut else image.convert("RGB"), metallicFactor=0.0,
                             roughnessFactor=roughness, doubleSided=True,
                             alphaMode="MASK" if cut else None, alphaCutoff=0.5 if cut else None))
    return out


def scene_edit(scene, dressing: rb.Dressing, env_template, yaw: float, cam_xz: tuple[float, float],
               tree_lods: dict, log=print) -> dict:
    """Append the dressing to a Scene (scene.Scene), removing plants inside its footprints.
    env_template: the terrain's Object3D (the dressing's meshes share its frame)."""
    th = math.radians(yaw)
    c, s = math.cos(th), math.sin(th)

    def to_world(x, z):
        return cam_xz[0] + x * c + z * s, cam_xz[1] - x * s + z * c

    def to_local(wx, wz):
        x, z = wx - cam_xz[0], wz - cam_xz[1]
        return x * c - z * s, x * s + z * c

    # Plants in the dressed bands.
    removed = []
    keep = []
    for o in scene.objects:
        key = o.mesh or ((o.lods or [{}])[0].get("mesh") if o.lods else "") or ""
        if any(str(key).startswith(p) for p in PLANT_PREFIXES):
            lx, lz = to_local(o.position["x"], o.position["z"])
            inside = False
            for fp in dressing.footprints:
                if _in_band(fp, lx, lz, dressing):
                    inside = True
                    break
            if inside:
                removed.append(key)
                continue
        keep.append(o)
    scene.objects = keep
    # Environment meshes: one object each, in the terrain's frame.
    for key in sorted(dressing.meshes):
        if key in ("urban_lamp", "urban_bench", "urban_bollard"):
            continue
        obj = Object3D.mesh(key, float(env_template.position["x"]), float(env_template.position["y"]),
                            float(env_template.position["z"]))
        obj.name = key
        obj.rotation = dict(env_template.rotation)
        obj.scale = vec3(1.0, 1.0, 1.0)
        scene.add_object(obj)
    n_tree = n_prop = 0
    for inst in dressing.instances:
        wx, wz = to_world(inst.x, inst.z)
        obj = Object3D.mesh(inst.key, wx, inst.y, wz)
        obj.name = inst.key
        obj.rotation = vec3(0.0, float(yaw + inst.heading_deg), 0.0)
        if inst.kind == "tree":
            base_h, lods, *rest = tree_lods.get(inst.key, (None, None))
            sc = inst.scale / base_h if base_h else 1.0
            # A crown as wide as the photographed one (recreate.plant_canopy), within a
            # stretch that keeps the species' habit.
            base_w = rest[0] if rest else None
            sw = float(np.clip(inst.width / base_w, 0.6 * sc, 1.7 * sc)) if inst.width and base_w else sc
            obj.scale = vec3(sw, sc, sw)
            if lods:
                obj.lods = json.loads(json.dumps(lods))
            n_tree += 1
        else:
            obj.scale = vec3(inst.scale, inst.scale, inst.scale)
            n_prop += 1
        scene.add_object(obj)
    from collections import Counter
    log(f"urban riverbank: {len(dressing.meshes)} meshes, {n_tree} street trees, {n_prop} props; "
        f"removed {len(removed)} plants inside the new quays ({dict(Counter(removed))})")
    return {"removed": removed, "trees": n_tree, "props": n_prop}


def _in_band(fp, lx, lz, dressing) -> bool:
    side, pa, pb, d0, d1, ia, ib = fp
    for bl in dressing.bank_lines:
        if bl["side"] != side:
            continue
        P = np.asarray(bl["points"], dtype=np.float64)[ia:ib + 1]
        N = np.asarray(bl["normals"], dtype=np.float64)[ia:ib + 1]
        k = int(np.argmin(np.hypot(P[:, 0] - lx, P[:, 1] - lz)))
        rel = np.array([lx, lz]) - P[k]
        d = float(rel @ N[k])
        lat = abs(float(rel @ np.array([N[k, 1], -N[k, 0]])))
        if d0 <= d <= d1 and lat <= 3.0:
            return True
    return False


# (target hue degrees for the painted parts, saturation scale, white paint tint): a tour
# boat's blue, a red, a dark green, a navy -- the liveries river boats wear.
VESSEL_VARIANTS = [(212.0, 0.75, (0.97, 0.98, 1.0)), (150.0, 0.6, (0.98, 1.0, 0.97))]   # two: each is a model in the bundle


def vessel_variant(mesh: Mesh, hue_deg: float, sat_scale: float, white_tint: tuple) -> Mesh:
    """A copy of a vessel whose coloured parts (seats, canopies, hull bands) turn by hue_deg
    and whose white paint takes a slight tint: a fleet of one reconstructed boat's clones
    reads as one boat repeated (the ring judge, Paris r5)."""
    from trimesh.visual.material import PBRMaterial
    tm = mesh.mesh.copy()
    src = tm.visual.material
    img = src.baseColorTexture
    if max(img.size) > 1024:        # a recoloured clone is never the hero: half the texture, a lighter bundle
        img = img.resize((img.width * 1024 // max(img.size), img.height * 1024 // max(img.size)), PILImage.LANCZOS)
    rgba = img.convert("RGBA")
    a = np.asarray(rgba).copy()
    hsv = np.asarray(rgba.convert("RGB").convert("HSV")).astype(np.int32)
    sat, val = hsv[..., 1] / 255.0, hsv[..., 2] / 255.0
    col = (sat > 0.25) & (val > 0.15)
    hsv[..., 0] = np.where(col, int(round(hue_deg / 360.0 * 255)) % 256, hsv[..., 0])
    hsv[..., 1] = np.where(col, (hsv[..., 1] * sat_scale).astype(np.int32), hsv[..., 1])
    rgb = np.asarray(PILImage.fromarray(hsv.astype(np.uint8), "HSV").convert("RGB")).astype(np.float32)
    white = (sat < 0.15) & (val > 0.6)
    rgb[white] *= np.asarray(white_tint, dtype=np.float32)
    a[..., :3] = np.clip(rgb, 0, 255).astype(np.uint8)
    new = PILImage.fromarray(a, "RGBA" if img.mode == "RGBA" else "RGBA")
    if img.mode != "RGBA":
        new = new.convert("RGB")
    tm.visual = trimesh.visual.TextureVisuals(
        uv=tm.visual.uv,
        material=PBRMaterial(baseColorTexture=new, metallicFactor=getattr(src, "metallicFactor", 0.0),
                             roughnessFactor=getattr(src, "roughnessFactor", 0.8), doubleSided=getattr(src, "doubleSided", False),
                             alphaMode=getattr(src, "alphaMode", None), alphaCutoff=getattr(src, "alphaCutoff", None),
                             normalTexture=getattr(src, "normalTexture", None), occlusionTexture=getattr(src, "occlusionTexture", None),
                             metallicRoughnessTexture=getattr(src, "metallicRoughnessTexture", None)))
    return Mesh(tm)


def vary_vessels(context: PipelineContext, scene, cone: rb.PhotoCone, yaw: float, cam_xz, log=print) -> dict:
    """Clone variety for any vessel mesh placed three or more times: the instance that looks
    largest in the photograph keeps its colours, the others take turns through
    VESSEL_VARIANTS (new mesh keys `<key>_hue<k>`)."""
    th = math.radians(yaw)
    c, s_ = math.cos(th), math.sin(th)
    by_key: dict[str, list] = {}
    for o in scene.objects:
        if o.mesh and re.match(r"category_mesh_boat_\d+$", o.mesh):
            by_key.setdefault(o.mesh, []).append(o)
    made = {}
    for key, objs in by_key.items():
        if len(objs) < 3:
            continue
        base = context.input_mesh(key)
        if base is None or getattr(base.mesh.visual, "material", None) is None or base.mesh.visual.material.baseColorTexture is None:
            continue
        def apparent(o):
            x, z = o.position["x"] - cam_xz[0], o.position["z"] - cam_xz[1]
            lx, lz = x * c - z * s_, x * s_ + z * c
            seen = bool(cone.contains(np.array([lx, o.position["y"], lz])))
            return (seen, float(o.scale["y"]) / max(math.hypot(lx, lz), 1.0))
        objs = sorted(objs, key=apparent, reverse=True)
        variants = {}
        for i, o in enumerate(objs[1:]):
            k = i % len(VESSEL_VARIANTS)
            vkey = f"{key}_hue{k}"
            if vkey not in variants:
                variants[vkey] = vessel_variant(base, *VESSEL_VARIANTS[k])
                context.add_mesh(vkey, variants[vkey])
            o.mesh = vkey
            o.name = vkey
        made[key] = {"instances": len(objs), "variants": sorted(variants)}
        log(f"vessels: {key} x{len(objs)} -> kept the largest in the photograph, {len(objs) - 1} recoloured across {len(variants)} variants")
    return made


class UrbanRiverbankStage(PipelineStage):
    @classmethod
    def config_class(cls):
        return UrbanRiverbankConfiguration

    def __init__(self, config):
        super().__init__(config)
        self._gen = None
        self._redux = None
        self._styler = None
        self._repeats: dict = {}
        self._mplan = None
        self._photo = None

    def _generator(self):
        """FLUX.1-dev with the seamless-texture LoRA (the near plate's model), cached by prompt."""
        cfg: UrbanRiverbankConfiguration = self.config
        cache = ROOT / "cache" / "urban-materials"
        cache.mkdir(parents=True, exist_ok=True)

        def generate(prompt: str, size: int, seed: int) -> Optional[PILImage.Image]:
            from pipeline.panorama.panorama_lora import PanoramaLoraType, lora_prompt_prefix, lora_prompt_suffix
            from pipeline.terrain.pattern_texture import make_tileable
            lora = PanoramaLoraType.FLUX_SEAMLESS_TEXTURE
            # a painting's stone is asked for as paint (the source style, pipeline/urban/style.py)
            look = ("painted in oils with loose visible brushstrokes, not a photograph" if getattr(self, "_painted", False)
                    else "evenly lit, photorealistic")
            if getattr(self, "_painted", False):
                prompt = prompt.replace("photograph", "painting")
            full = f"{lora_prompt_prefix(lora)}{prompt}, seamless tileable texture, {look}{lora_prompt_suffix(lora)}"
            h = hashlib.sha1(f"{full}|{size}|{seed}|{cfg.texture_steps}|{cfg.texture_guidance}|{cfg.lora_scale}".encode()).hexdigest()[:16]
            path = cache / f"{h}.png"
            if path.is_file():
                return PILImage.open(path).convert("RGB")
            self._ensure_gen()
            base = PILImage.new("RGB", (size, size), (128, 128, 128))
            mask = PILImage.new("L", (size, size), 255)
            img = self._gen.inpaint(input_image=base, mask_image=mask, temp_path=self.temp, prompt=full,
                                    num_inference_steps=cfg.texture_steps, guidance_scale=cfg.texture_guidance,
                                    strength=1.0, seed=seed)
            img = make_tileable(img.convert("RGB"))
            img.save(path)
            return img
        return generate

    def _ensure_gen(self):
        cfg: UrbanRiverbankConfiguration = self.config
        if self._gen is None:
            from pipeline.inpainting.inpainting import InPainting, InPaintingType
            from pipeline.panorama.panorama_lora import PanoramaLoraType
            from util.device_utils import DeviceStrategy, preferred_device
            device, dtype = preferred_device(DeviceStrategy.MEMORY)
            self._gen = InPainting(device, dtype, InPaintingType.FLUX_DEV, lora_type=PanoramaLoraType.FLUX_SEAMLESS_TEXTURE,
                                   lora_scale=cfg.lora_scale)
        return self._gen

    def _repainter(self):
        """Image-to-image on FLUX.1-dev (the texture LoRA off): a composed, colour-matched texture
        repainted in the picture's manner. Cached by the start image, prompt and strength."""
        cfg: UrbanRiverbankConfiguration = self.config
        cache = ROOT / "cache" / "urban-materials"
        cache.mkdir(parents=True, exist_ok=True)

        def repaint(image: PILImage.Image, prompt: str, strength: float, seed: int,
                    reference: Optional[PILImage.Image] = None, reference_scale: Optional[float] = None) -> Optional[PILImage.Image]:
            """`reference`: a crop of the photograph the result must look like (the Material
            Director's): its FLUX.1-Redux image tokens ride beside the prompt."""
            src = image.convert("RGB")
            scale = float(cfg.reference_scale if reference_scale is None else reference_scale)
            ref_tag = ""
            if reference is not None and scale > 0.0:
                reference = reference.convert("RGB")
                ref_tag = f"|ref:{hashlib.sha1(reference.tobytes()).hexdigest()[:12]}:{reference.size}:{scale:g}"
            h = hashlib.sha1(src.tobytes() + f"|{src.size}|{prompt}|{strength}|{seed}|{cfg.texture_steps}|{cfg.texture_guidance}"
                             f"|{cfg.repaint_max_px}{ref_tag}".encode()).hexdigest()[:16]
            path = cache / f"repaint_{h}.png"
            if path.is_file():
                return PILImage.open(path).convert("RGB")
            k = min(1.0, cfg.repaint_max_px / float(max(src.size)))
            w, hgt = (max(256, int(round(src.width * k / 16)) * 16), max(256, int(round(src.height * k / 16)) * 16))
            gen = self._ensure_gen()
            gen.set_lora_enabled(False)
            try:
                embeds = {}
                if ref_tag:
                    from pipeline.material_director.transfer import ReduxReference
                    if self._redux is None:
                        from util.device_utils import DeviceStrategy, preferred_device
                        self._redux = ReduxReference(*preferred_device(DeviceStrategy.MEMORY))
                    pe, pooled = self._redux.embeds(gen.generator.pipeline, prompt, reference, scale)
                    embeds = {"prompt_embeds": pe, "pooled_prompt_embeds": pooled}
                img = gen.generator.inpaint(input_image=src.resize((w, hgt), PILImage.LANCZOS), mask_image=PILImage.new("L", (w, hgt), 255),
                                            temp_path=self.temp, prompt=prompt, num_inference_steps=cfg.texture_steps,
                                            guidance_scale=cfg.texture_guidance, strength=float(strength), seed=seed, **embeds)
            finally:
                gen.set_lora_enabled(True)
            img = img.convert("RGB").resize(src.size, PILImage.LANCZOS)
            img.save(path)
            return img
        return repaint

    def model_names(self) -> list[str]:
        if self.config.style_transfer and self.config.generate_textures:
            from pipeline.material_director.transfer import STYLE_MODEL_NAMES
            return list(STYLE_MODEL_NAMES)
        return []

    def _restyler(self):
        """The style-only reference pass (material_director/transfer.StyleReference), cached by
        the start image, the reference, the prompt and the settings."""
        cfg: UrbanRiverbankConfiguration = self.config
        cache = ROOT / "cache" / "urban-materials"
        cache.mkdir(parents=True, exist_ok=True)

        def restyle(image: PILImage.Image, prompt: str, reference: PILImage.Image, seed: int, composed: bool = False,
                    tone: Optional[PILImage.Image] = None, max_dl: float = 100.0, whole: bool = False) -> Optional[PILImage.Image]:
            src, ref = image.convert("RGB"), reference.convert("RGB")
            scale = cfg.style_photo_scale if whole else cfg.style_scale
            strength = cfg.style_photo_strength if whole else cfg.style_strength
            strength = min(strength, 0.45) if composed else strength
            tone_tag = f"|tone:{hashlib.sha1(tone.convert('RGB').tobytes()).hexdigest()[:12]}:{max_dl:g}" if tone is not None else ""
            h = hashlib.sha1(src.tobytes() + ref.tobytes() + f"|{src.size}|{ref.size}|{prompt}|{seed}|{scale:g}|{strength:g}{tone_tag}"
                             .encode()).hexdigest()[:16]
            path = cache / f"style_{h}.png"
            if path.is_file():
                return PILImage.open(path).convert("RGB")
            if self._styler is None:
                import torch
                if self._gen is not None:       # FLUX fills the card; every repaint is done by now
                    try:
                        self._gen.close()
                    except Exception:  # noqa: BLE001
                        pass
                    self._gen = None
                    import gc
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                from pipeline.material_director.transfer import StyleReference
                device = self.config.device
                if torch.cuda.is_available():   # the card with the most room: FLUX may still be resident on one
                    device = f"cuda:{max(range(torch.cuda.device_count()), key=lambda i: torch.cuda.mem_get_info(i)[0])}"
                self._styler = StyleReference(device)
            img = self._styler.restyle(src, prompt, ref, scale=scale, strength=strength, seed=seed,
                                       size=min(1024, cfg.repaint_max_px), tone=tone, max_dl=max_dl)
            img.save(path)
            return img
        return restyle

    @staticmethod
    def _place_words(context: PipelineContext) -> str:
        """The Scene Plan's place, short, for the repaint prompts ("in <place>")."""
        try:
            plan_obj = context.input_object(ContextKey.SCENE_PLAN) or {}
            plan = plan_obj.get("plan", plan_obj) if isinstance(plan_obj, dict) else {}
            place = plan.get("place") if isinstance(plan.get("place"), dict) else {}
            name = re.sub(r"\s*\(.*?\)", "", str(place.get("name") or "")).strip()
            sun = plan.get("sun") if isinstance(plan.get("sun"), dict) else {}
            sky, tod = str(sun.get("sky") or "").strip(), str(sun.get("time_of_day") or "").strip()
            # the light the surfaces are painted in is the scene's: soft under cloud, shadowed under sun
            light = (f"{sky} sky, {tod} light".strip(", ") if (sky or tod) else "")
            if sky and any(w in sky.lower() for w in ("overcast", "cloud", "haz", "fog", "mist", "rain")):
                light += ", soft shadowless light"
            return ", ".join(x for x in ((f"in {name[:80]}" if name else ""), light) if x)
        except Exception:  # noqa: BLE001
            return ""

    @staticmethod
    def _lamps_lit(context: PipelineContext) -> bool:
        """Street lamps burn only when the Scene Plan's light is dusk or night."""
        try:
            plan_obj = context.input_object(ContextKey.SCENE_PLAN) or {}
            plan = plan_obj.get("plan", plan_obj) if isinstance(plan_obj, dict) else {}
            sun = plan.get("sun") if isinstance(plan.get("sun"), dict) else {}
            words = f"{sun.get('time_of_day') or ''} {sun.get('sky') or ''}".lower()
            return any(w in words for w in ("night", "dusk", "twilight", "blue hour", "after dark"))
        except Exception:  # noqa: BLE001
            return False

    def _styled_textures(self, context: PipelineContext, record: dict) -> dict:
        """The urban textures, in the source picture's look when match_source_style is on."""
        cfg: UrbanRiverbankConfiguration = self.config
        from pipeline.urban import style as sty
        st = sty.measure(context, log=self.log_info) if cfg.match_source_style else None
        self._painted = bool(st is not None and st.painted)
        report: dict = {}
        # What each invented surface is made of (the Material Director's plan; None: no plan).
        from pipeline.material_director.material_director import plan_for
        mplan = plan_for(context)
        photo = None
        if mplan is not None:
            try:
                ph = context.input_image(ContextKey.INPUT)
                photo = (ph.image if hasattr(ph, "image") else ph).convert("RGB")
            except Exception:  # noqa: BLE001
                photo = None
            record["materials"] = {sid: {k: e.get(k) for k in ("rung", "agent_rung", "decision", "how", "source_name", "shaded", "note")}
                                   for sid, e in mplan["surfaces"].items()}
            record["omitted"] = dict(mplan.get("omit") or {})
        self._mplan, self._photo = mplan, photo
        textures = mat.build_textures(materials=(mplan or {}).get("surfaces") if photo is not None else None, photo=photo,
                                      generate=self._generator() if cfg.generate_textures else None, seed=cfg.seed,
                                      built_rgb=_built_colour(context), log=self.log_info, style=st,
                                      repaint=self._repainter() if (st is not None and cfg.generate_textures and cfg.repaint_textures) else None,
                                      report=report, where=self._place_words(context),
                                      lamps_lit=self._lamps_lit(context),
                                      repeats=self._repeats if cfg.break_repeats else None, atlas_n=cfg.atlas_repeats,
                                      omit=(mplan or {}).get("omit") if photo is not None else None,
                                      restyle=self._restyler() if (st is not None and cfg.generate_textures and cfg.repaint_textures
                                                                   and cfg.style_transfer and not st.painted) else None)
        if self._styler is not None:
            self._styler.close()
            self._styler = None
        if st is not None:
            de = [(v["before"] or {}).get("delta_e") for v in report.values() if v.get("before")]
            da = [(v["after"] or {}).get("delta_e") for v in report.values() if v.get("after")]
            if de and da:
                self.log_info(f"Source style: {len(report)} urban textures moved to the picture's look; tone distance "
                              f"(Lab) median {float(np.median(de)):.1f} -> {float(np.median(da)):.1f}"
                              + (" (a painting: brushwork laid in)" if st.painted else ""))
            record["style"] = {"source": st.summary(), "why": st.why, "textures": report}
            try:   # debug sheet beside the stage's other output
                st_dir = Path(self.output) / "style"
                st_dir.mkdir(parents=True, exist_ok=True)
                for k, im in textures.items():
                    im.convert("RGB").resize((max(1, im.width // 2), max(1, im.height // 2))).save(st_dir / f"{k}.jpg", quality=85)
            except Exception:  # noqa: BLE001
                pass
        return textures

    def clean_up(self):
        if self._gen is not None:
            try:
                self._gen.close()
            except Exception:
                pass
            self._gen = None
        if self._redux is not None:
            self._redux.close()
            self._redux = None
        super().clean_up()

    def run(self, context: PipelineContext) -> PipelineContext:
        try:
            return self._run(context)
        except Exception as exc:     # a dressing failure must not cost the scene
            import traceback
            self.log_warning(f"Urban Riverbank failed, scene left as it was: {type(exc).__name__}: {exc}\n{traceback.format_exc()}")
            context.add_object(RECORD, {"dressed": False, "why": f"error: {type(exc).__name__}: {exc}"})
            context.add_object(MARKER, True)
            return context

    def _run(self, context: PipelineContext) -> PipelineContext:
        cfg: UrbanRiverbankConfiguration = self.config
        record: dict = {"dressed": False}
        scene = context.input_scene(ContextKey.SCENE)
        plan_obj = context.input_object(ContextKey.SCENE_PLAN) or {}
        plan = plan_obj.get("plan", plan_obj) if isinstance(plan_obj, dict) else {}
        tplan = context.input_object(ContextKey.TERRAIN_PLAN) or {}
        terrain = context.input_mesh(ContextKey.TERRAIN_MESH)
        ok, bank_kinds, why = plan_triggers(plan) if plan else (False, {}, "no scene plan")
        if scene is None or terrain is None or not isinstance(tplan, dict) or tplan.get("water_y") is None:
            ok, why = False, "no scene, terrain or river water level" if ok else why
        if not ok and scene is not None and terrain is not None and self._camera_building(context, scene, terrain, plan, record):
            context.add_scene(ContextKey.SCENE, scene)
            context.add_object(RECORD, record)
            context.add_object(MARKER, True)
            return context
        if not ok:
            self.log_info(f"Not dressed: {why}")
            record["why"] = why
            context.add_object(RECORD, record)
            context.add_object(MARKER, True)
            return context
        self.log_info(f"Dressing the riverbank: {why}")
        gcfg = rb.RiverbankConfig(seed=cfg.seed, **cfg.geometry)
        half = float((context.input_object(ContextKey.HEIGHT_MAP_PARAMS) or {}).get("grid_size_meters", 400.0)) / 2.0
        H, g = rb.height_raster(terrain.mesh.vertices, half, gcfg.cell_m)
        R = rb.Raster(H, g)
        water_y = float(tplan["water_y"])
        ch = tplan.get("channel") or {}
        start = (float(ch.get("offset", 0.0)), 0.0)
        banks = rb.track_banks(R, water_y, start, (float(ch.get("slope", 0.0)), 1.0), gcfg, log=self.log_info)
        if len(banks) != 2:
            self.log_info("Not dressed: the river's two banks could not be tracked")
            record["why"] = "banks not tracked"
            context.add_object(RECORD, record)
            context.add_object(MARKER, True)
            return context
        from util.captured_cone import captured_cone_from_context
        cc = captured_cone_from_context(context, 4096, 2048)
        cam_y = float(scene.extrinsics.translation[1]) if scene.extrinsics is not None else 0.0
        cone = rb.PhotoCone(cc.hfov_deg if cc else float(tplan.get("hfov_deg") or 60.0),
                            cc.vfov_deg if cc else 45.0, cc.pitch_deg if cc else 0.0, cam_y, gcfg.cone_margin_deg)
        on = str((plan.get("camera") or {}).get("on_structure") or "").lower()
        deck_y = cam_y - float(scene.eye_height_meters or 1.8) if "bridge" in on else None
        upper_y = deck_y - 0.4 if deck_y is not None else None
        rng = np.random.default_rng(cfg.seed + 17)
        tree_keys = _tree_keys(context, scene)
        rec_plan, rec_bins, treeline = self._recreation(context, scene, plan, banks, cone, R, record)
        from pipeline.urban import recreate as rc
        dressing = rb.build_riverbank(R, banks, cone, gcfg, bank_kinds, upper_y, tree_keys, rng, log=self.log_info,
                                      recreate=rc.wants(rec_plan, "banks"))
        for bl, b in zip(dressing.bank_lines, banks):
            bl["normals"] = b.inland.round(4).tolist()
        # The bank under photographed trees that the terrain has as open water (recreate).
        far_ground = None
        if rc.wants(rec_plan, "banks") and rc.wants(rec_plan, "treeline") and rec_bins:
            def _gy(x, z):
                v = R.at(np.asarray([x]), np.asarray([z]))[0]
                return float(v) if np.isfinite(v) else None
            far = rc.far_bank(rec_bins, _gy, water_y, float(np.median(np.concatenate([b.top_y for b in banks]))), gcfg)
            if far is not None:
                dressing.meshes.update(far["meshes"])
                dressing.notes.append("recreated: " + far["note"])
                far_ground = far["ground_y"]
                record.setdefault("recreated", {})["far_bank"] = {"length_m": far["length_m"]}
        if deck_y is not None:
            uy = upper_y if upper_y is not None else float(np.median(banks[0].top_y)) + gcfg.upper_rise_m
            bm, bi = rb.build_camera_bridge(R, banks, deck_y, gcfg, cone, uy)
            dressing.meshes.update(bm)
            dressing.instances.extend(bi)
            dressing.notes.append(f"the camera's bridge: deck at y {deck_y:.1f}")
        for n in dressing.notes:
            self.log_info("  " + n)
        if not dressing.meshes:
            record.update({"why": "nothing outside the photograph to dress", "notes": dressing.notes})
            context.add_object(RECORD, record)
            context.add_object(MARKER, True)
            return context
        dressing.meshes["urban_lamp"] = rb.lamp_mesh()
        dressing.meshes["urban_bench"] = rb.bench_mesh()
        dressing.meshes["urban_bollard"] = rb.bollard_mesh()
        textures = self._styled_textures(context, record)
        from pipeline.material_director.material_director import entry, omitted
        from pipeline.urban import photo_match as pm
        if omitted(self._mplan, "urban_street_furniture"):
            n0 = len(dressing.instances)
            dressing.instances = [i for i in dressing.instances if i.kind == "tree"]
            for k in ("urban_lamp", "urban_bench", "urban_bollard"):
                dressing.meshes.pop(k, None)
            self.log_info(f"  no street furniture here (the Material Director): {n0 - len(dressing.instances)} lamps, benches and bollards not placed")
        # Seams: the invented paving against the ground beside it, as the terrain's texture has it.
        if cfg.match_seams:
            try:
                foot = np.concatenate([np.asarray(dressing.meshes[k].vertices)[:, [0, 2]] for k in ("urban_cobbles", "urban_flagstones")
                                       if k in dressing.meshes] or [np.zeros((0, 2))])
                beside = pm.ground_beside(terrain.mesh, foot, above_y=water_y + 0.5)
                if beside is not None:
                    from pipeline.material_director.transfer import tone_to
                    src = PILImage.fromarray(beside.astype(np.uint8).reshape(-1, 1, 3), "RGB")
                    seams, moved = {}, {}
                    for k in ("urban_cobbles", "urban_flagstones", "urban_bridge_walk"):
                        if k not in textures or k not in dressing.meshes:
                            continue
                        before = pm.seam_tone(textures[k], beside)
                        seams[k] = {"before": before}
                        if before["delta_e"] > cfg.seam_delta_e:
                            if id(textures[k]) not in moved:
                                moved[id(textures[k])] = tone_to(textures[k], src, cfg.seam_max_dl, 0.0)   # lightness only: the ground's colour is the light's as much as its own
                            textures[k] = moved[id(textures[k])]
                            seams[k]["after"] = pm.seam_tone(textures[k], beside)
                        self.log_info(f"  seam {k}: tone distance to the ground beside it {before['delta_e']} (lightness {before['delta_l']:+})"
                                      + (f" -> {seams[k]['after']['delta_e']} after regrading the invented side" if "after" in seams[k]
                                         else f", within {cfg.seam_delta_e}: left"))
                    record["seams"] = seams
                else:
                    self.log_info("  seams: no photographed ground beside the invented paving to compare with")
            except Exception as exc:  # noqa: BLE001
                self.log_warning(f"seam tone check failed ({type(exc).__name__}: {exc})")
        rough = {"urban_asphalt": 0.95, "urban_road": 0.95, "urban_bridge_road": 0.95, "urban_zinc": 0.6, "urban_mansard": 0.6,
                 "urban_lamp": 0.5, "urban_bollard": 0.5}
        for key, tm in dressing.meshes.items():
            tkey = key.replace("recreated_far_", "urban_", 1).replace("recreated_", "urban_", 1)   # a rebuilt stretch of quay is the same stone as the invented one
            img = textures.get(tkey) or textures["urban_ashlar"]
            context.add_mesh(key, Mesh(textured(tm, img, rough.get(tkey, 0.85), self._repeats.get(tkey if tkey in textures else "urban_ashlar", (1, 1)))))
        # Trees: the species meshes' own height and a placed instance's LODs to copy.
        tree_lods = {}
        for k in tree_keys:
            m = context.input_mesh(k)
            h = float(m.mesh.extents[1]) if m is not None else None
            lods = next((o.lods for o in scene.objects if o.mesh == k and o.lods), None)
            tree_lods[k] = (h, lods)
        # The photographed line of trees as trees (recreate): a canopy read from the curtain itself
        # (recreate.strip_profiles): a crown at each top of its silhouette, as tall and as wide as
        # the silhouette has it, crowns meeting where the canopy is continuous, a looser row behind,
        # low shrubs where no trunk shows under the leaves; species in the plan's mix, each in its
        # variants; leaves in the curtain's own delit colour. Every strip within reach leaves the
        # curtain: planted, or (not canopy, or nowhere to stand) moved out to the far backdrop.
        if rc.wants(rec_plan, "treeline") and treeline is not None and rec_bins:
            try:
                planted_n = self._plant_canopy(context, scene, plan, treeline, R, water_y, far_ground, dressing, cam_y,
                                               tree_lods, record)
            except Exception as exc:  # noqa: BLE001
                import traceback
                self.log_warning(f"treeline not recreated ({type(exc).__name__}: {exc})\n{traceback.format_exc()}")
        # Street trees in the photographed trees' colour (the Material Director's tree_foliage and
        # tree_bark): a retoned copy of each species mesh the dressing plants, under a key of its own.
        try:
            fol_e, bark_e = entry(self._mplan, "tree_foliage"), entry(self._mplan, "tree_bark")
            from pipeline.material_director.share import crop_box
            # the whole photographed thing when the agent named one: its sunlit and shaded leaves together are
            # the colour a crown has (a small sunlit box alone gave yellow-green trees)
            box = lambda e: ((e or {}).get("source_box") or (e or {}).get("patch_box") or (e or {}).get("reference_box")
                             or (e or {}).get("tone_box"))
            fol = pm.foliage_pixels(crop_box(self._photo, box(fol_e))) if self._photo is not None and box(fol_e) else None
            brk = pm.bark_pixels(crop_box(self._photo, box(bark_e))) if self._photo is not None and box(bark_e) else None
            if not cfg.retone_trees:
                fol = brk = None
            if fol is not None or brk is not None:
                used = sorted({i.key for i in dressing.instances if i.kind == "tree"})
                renamed = {}
                for k in used:
                    m = context.input_mesh(k)
                    copy = pm.tree_copy(m, fol, brk) if m is not None else None
                    if copy is not None:
                        renamed[k] = f"{k}_photo"
                        context.add_mesh(renamed[k], copy)
                        tree_lods[renamed[k]] = (tree_lods.get(k, (None, None))[0], None)   # its far LODs are the old colour: none
                for i in dressing.instances:
                    if i.kind == "tree" and i.key in renamed:
                        i.key = renamed[i.key]
                med = lambda px: [int(v) for v in np.median(px, axis=0)] if px is not None else None
                record["trees_from_photo"] = {"meshes": renamed, "foliage_rgb": med(fol), "bark_rgb": med(brk),
                                              "foliage_from": (fol_e or {}).get("source_name"), "bark_from": (bark_e or {}).get("source_name")}
                self.log_info(f"  street trees: {len(renamed)} species meshes retoned to the photographed trees "
                              f"(foliage {med(fol)}, bark {med(brk)})")
            else:
                self.log_info("  street trees: left as modelled" + ("" if cfg.retone_trees else " (retone_trees is off)"))
        except Exception as exc:  # noqa: BLE001
            self.log_warning(f"street trees not retoned ({type(exc).__name__}: {exc})")
        terrain_obj = next((o for o in scene.objects if o.mesh == "terrain_mesh"), None)
        tmpl = terrain_obj if terrain_obj is not None else Object3D.mesh("terrain_mesh", 0.0, 0.0, 0.0)
        cam = scene.extrinsics.translation if scene.extrinsics is not None else (0.0, 0.0, 0.0)
        stats = scene_edit(scene, dressing, tmpl, float(scene.skybox_rotation or 0.0), (float(cam[0]), float(cam[2])),
                           tree_lods, log=self.log_info)
        record["vessels"] = vary_vessels(context, scene, cone, float(scene.skybox_rotation or 0.0), (float(cam[0]), float(cam[2])),
                                         log=self.log_info)
        context.add_scene(ContextKey.SCENE, scene)
        rmesh = sorted(k for k in dressing.meshes if k.startswith("recreated_"))
        if rmesh:
            record.setdefault("recreated", {})["banks"] = {"meshes": rmesh, "stretches": {bl["side"]: bl.get("recreated") for bl in dressing.bank_lines}}
        # Models this stage invented where the photograph shows something else: their pixels in the
        # photo view are not theirs, so Exposure Fit must not fit a colour to them. The recreated ones
        # stand where the photograph has them and are fitted.
        record["invented_meshes"] = sorted(k for k in dressing.meshes if not k.startswith("recreated_"))
        record.update({"dressed": True, "why": why, "notes": dressing.notes, "meshes": sorted(dressing.meshes),
                       "trees": stats["trees"], "props": stats["props"], "removed_plants": len(stats["removed"]),
                       "bank_lines": [{k: v for k, v in bl.items() if k != "normals"} for bl in dressing.bank_lines]})
        context.add_object(RECORD, record)
        context.add_object(MARKER, True)
        return context

    def _plant_canopy(self, context: PipelineContext, scene, plan: dict, treeline, R, water_y: float, far_ground,
                      dressing, cam_y: float, tree_lods: dict, record: dict) -> int:
        """The curtain's canopy as trees (see the call). Adds the instances to `dressing`, their LODs
        to `tree_lods`, the retoned meshes to the context, and the curtain left over in place of
        the treeline; returns the number of trees."""
        cfg: UrbanRiverbankConfiguration = self.config
        from pipeline.urban import recreate as rc
        from pipeline.urban import photo_match as pm

        def ground_y(x, z):
            v = R.at(np.asarray([x]), np.asarray([z]))[0]
            return float(v) if np.isfinite(v) else None
        if far_ground is not None:
            ground_y = far_ground

        def blocked(x, z):
            return any(_in_band(fp, x, z, dressing) for fp in dressing.footprints)
        tm = treeline.mesh
        reach = [b for b in rc.treeline_bins(tm) if b["depth"] <= cfg.recreate_reach_m]
        rc.strip_profiles(tm, reach)
        species = context.input_object(ContextKey.SPECIES_MESHES) or {}
        meshes: dict = {}

        def mesh_ok(k):
            if k not in meshes:
                meshes[k] = context.input_mesh(k)
            return meshes[k] is not None
        mix = rc.species_mix(species, plan.get("species") or [], mesh_ok)
        if not mix:
            self.log_info("  recreated treeline: no species mesh to plant; the curtain stays")
            return 0
        out = rc.plant_canopy(reach, ground_y, water_y, mix, np.random.default_rng(cfg.seed + 29),
                              side_of=lambda b: "left" if b["x"] < 0 else "right", blocked=blocked)
        trees = out["trees"]
        if not trees:
            return 0
        # Leaf colour: the curtain's own canopy pixels (delit: Treeline Backdrop textures it from
        # PANORAMA_TERRAIN_DELIT), those inside the photograph first. A leaf pixel taken from the
        # photograph as it is would be lit twice (yellow-green on Paris).
        from util.captured_cone import captured_cone_from_context
        by = {b["i"]: b for b in reach}
        cc = captured_cone_from_context(context, 4096, 2048)
        half = (cc.hfov_deg / 2.0) if cc is not None else 30.0
        in_frame = [i for i in out["planted"] if abs(by[i]["lon_deg"]) <= half]
        fol = rc.canopy_pixels(reach, in_frame) if in_frame else None
        if fol is None or len(fol) < 50:
            fol = rc.canopy_pixels(reach, out["planted"])
        renamed: dict = {}
        cards: dict = {}
        base_of = {k: base for base, v in mix.items() for k in v["keys"]}
        used = sorted({t[0] for t in trees})
        for k in used:
            m = meshes.get(k) or context.input_mesh(k)
            card = (species.get(base_of[k]) or {}).get("card")
            nk, ncard = k, card
            if cfg.recreate_retone and fol is not None and len(fol) >= 50 and m is not None:
                copy = pm.tree_copy(m, fol, None)
                if copy is not None:
                    nk = f"{k}_canopy"
                    context.add_mesh(nk, copy)
                    if card:
                        if card not in cards:
                            cm = context.input_mesh(card)
                            cc_copy = pm.tree_copy(cm, fol, None) if cm is not None else None
                            if cc_copy is not None:
                                context.add_mesh(f"{card}_canopy", cc_copy)
                                cards[card] = f"{card}_canopy"
                            else:
                                cards[card] = None
                        ncard = cards[card]
            renamed[k] = nk
            h = float(m.mesh.extents[1]) if m is not None else None
            w = float(0.5 * (m.mesh.extents[0] + m.mesh.extents[2])) if m is not None else None
            template = next((o.lods for o in scene.objects if o.mesh == k and o.lods), None)
            tree_lods[nk] = (h, rc.tree_lods(nk, ncard, h, template), w)
        for key, x, y, z, hdg, hgt, wid, role in trees:
            dressing.instances.append(rb.Instance(renamed[key], x, y, z, hdg, hgt, "tree", width=wid))
        # The curtain: planted strips out, the rest within reach out to the far backdrop.
        ff = context.input_object("far_field_backdrop_summary") or {}
        radius = float(ff.get("start_radius_m") or 0.0) * 0.97 or 1.6 * cfg.recreate_reach_m
        radius = max(radius, cfg.recreate_reach_m + 10.0)
        kept = rc.reshape_treeline(tm, out["planted"], out["pushed"], radius, centre=(0.0, cam_y, 0.0))
        tl_obj = next((o for o in scene.objects if o.mesh == ContextKey.TREELINE_BACKDROP), None)
        if tl_obj is not None:
            if kept is None:
                scene.objects = [o for o in scene.objects if o is not tl_obj]
            else:
                context.add_mesh("treeline_backdrop_kept", Mesh(kept))
                tl_obj.mesh = "treeline_backdrop_kept"
        from collections import Counter
        roles = Counter(t[7] for t in trees)
        crown = [t for t in trees if t[7] == "crown"]
        pct = lambda v: [round(float(np.percentile(v, q)), 1) for q in (10, 50, 90)]
        record.setdefault("recreated", {})["treeline"] = {
            "trees": len(trees), "roles": dict(roles), "strips": len(out["planted"]), "of": len(reach), "in_frame": len(in_frame),
            "pushed_to_backdrop": len(out["pushed"]), "backdrop_radius_m": round(radius, 1), "runs": out["runs"],
            "heights_m": pct([t[5] for t in crown]), "widths_m": pct([t[6] for t in crown]),
            "species": dict(Counter(base_of[t[0]] for t in trees)), "meshes": len(used),
            "foliage_rgb": [int(v) for v in np.median(fol, axis=0)] if fol is not None else None,
            "retoned": cfg.recreate_retone and fol is not None}
        self.log_info(f"  recreated: the line of trees as {len(trees)} trees ({dict(roles)}) along {len(out['planted'])} of "
                      f"{len(reach)} strips within {cfg.recreate_reach_m:.0f} m ({len(in_frame)} in the photograph); "
                      f"{len(out['pushed'])} strips that are not canopy or have nowhere to stand moved out to {radius:.0f} m; "
                      f"crowns {pct([t[5] for t in crown])} m tall, {pct([t[6] for t in crown])} m wide; "
                      f"{len(used)} meshes of {len(mix)} species; leaves "
                      f"{record['recreated']['treeline']['foliage_rgb']} (delit curtain)")
        return len(trees)

    def _recreation(self, context: PipelineContext, scene, plan: dict, banks, cone, R, record: dict):
        """(decision or None, the treeline's strips inside the frame and within reach, the treeline
        Mesh or None). The decision is the agent's (recreate: agent) or the configured mode's; it is
        recorded for the stages after this one and for the scene graph."""
        cfg: UrbanRiverbankConfiguration = self.config
        if cfg.recreate not in ("agent", "near", "full"):
            return None, [], None
        from pipeline.urban import recreate as rc
        treeline = None
        try:
            treeline = context.input_mesh(ContextKey.TREELINE_BACKDROP)
        except Exception:  # noqa: BLE001
            treeline = None
        bins = []
        if treeline is not None:
            for b in rc.treeline_bins(treeline.mesh):
                mid = np.array([[b["x"], 0.5 * (b["bottom"] + b["top"]), b["z"]]])
                if bool(cone.contains(mid)[0]) and b["depth"] <= cfg.recreate_reach_m:
                    bins.append(b)
        in_frame = {}
        for bank in banks:
            pts = np.stack([bank.pts[:, 0], bank.top_y, bank.pts[:, 1]], axis=1)
            m = cone.contains(pts) & R.inside(bank.pts[:, 0], bank.pts[:, 1], 3.0)
            if m.sum() >= 6:
                d = np.hypot(bank.pts[m, 0], bank.pts[m, 1])
                in_frame[bank.side] = (int(m.sum()), float(d.min()), float(d.max()))
        builds = []
        try:
            from pipeline.scene_graph.graph_build import merged_ledger
            run_dir = getattr(context, "loaded_from", None) or (self.output.parent if self.output is not None else None)
            led = merged_ledger(Path(run_dir)) if run_dir is not None else {"items": []}
            builds = [i["entry"] for i in led.get("items", []) if i.get("kind") == "build" and isinstance(i.get("entry"), dict)]
        except Exception:  # noqa: BLE001
            builds = []
        elements = rc.inventory(scene.objects, bins, in_frame, builds, cfg.recreate_reach_m)
        if cfg.recreate == "agent":
            photo = context.input_image(ContextKey.INPUT)
            pil = (photo.image if hasattr(photo, "image") else photo).convert("RGB") if photo is not None else None
            decision = None
            if pil is not None:
                from pipeline.scene_plan.scene_plan import photo_sha256
                place = plan.get("place") or {}
                words = str(place.get("name") or place.get("kind") or "")[:160] if isinstance(place, dict) else ""
                director = rc.RecreateDirector(cfg.recreate_model, max_usd_per_run=cfg.recreate_max_usd,
                                               log=self.log_info, warn=self.log_warning)
                decision = director.decide(pil, photo_sha256(pil), elements, words,
                                           built=["quays, promenades, street trees and a street wall along the banks outside the frame",
                                                  "the bridge the camera stands on"], out_dir=self.output)
        else:
            decision = rc.forced(cfg.recreate, elements)
        if decision is None:
            return None, [], treeline
        for e in elements:
            d = decision["elements"].get(e["id"], {})
            if d.get("action") == "recreate" and e["id"] not in rc.BUILDABLE:
                d["built"] = False
                d["kept_because"] = "no builder for this element yet; the photograph's pixels stay"
            self.log_info(f"  recreate {e['id']}: {d.get('action')} -- {d.get('why')}"
                          + (" [not buildable yet: kept]" if d.get("built") is False else ""))
        self.log_info(f"Recreation: mode {decision['mode']} ({decision.get('source', cfg.recreate)}); {decision.get('summary', '')}")
        record["recreate"] = {"mode": decision["mode"], "summary": decision.get("summary"), "source": decision.get("source"),
                              "elements": decision["elements"], "inventory": elements}
        return decision, bins, treeline

    def _camera_building(self, context: PipelineContext, scene, terrain, plan: dict, record: dict) -> bool:
        """No river to dress, but the plan puts the camera at a window or on a balcony of a
        building (camera.on_structure): build that building under and behind the viewer
        (riverbank.build_camera_building). True when it was built."""
        cfg: UrbanRiverbankConfiguration = self.config
        on = str((plan.get("camera") or {}).get("on_structure") or "").lower()
        if not any(w in on for w in CAMERA_BUILDING_WORDS):
            return False
        gcfg = rb.RiverbankConfig(seed=cfg.seed, **cfg.geometry)
        half = float((context.input_object(ContextKey.HEIGHT_MAP_PARAMS) or {}).get("grid_size_meters", 400.0)) / 2.0
        H, g = rb.height_raster(terrain.mesh.vertices, half, gcfg.cell_m)
        cam_y = float(scene.extrinsics.translation[1]) if scene.extrinsics is not None else 0.0
        meshes, notes, info = rb.build_camera_building(rb.Raster(H, g), cam_y, float(scene.eye_height_meters or 1.8), gcfg)
        for n in notes:
            self.log_info("  " + n)
        if not meshes:
            return False
        textures = self._styled_textures(context, record)
        rough = {"urban_zinc": 0.6, "urban_mansard": 0.6}
        terrain_obj = next((o for o in scene.objects if o.mesh == "terrain_mesh"), None)
        tmpl = terrain_obj if terrain_obj is not None else Object3D.mesh("terrain_mesh", 0.0, 0.0, 0.0)
        for key, tm in meshes.items():
            base = key[len("camera_"):]
            img = textures.get(base) or textures["urban_ashlar"]
            context.add_mesh(key, Mesh(textured(tm, img, rough.get(base, 0.85), self._repeats.get(base if base in textures else "urban_ashlar", (1, 1)))))
            obj = Object3D.mesh(key, float(tmpl.position["x"]), float(tmpl.position["y"]), float(tmpl.position["z"]))
            obj.name = key
            obj.rotation = dict(tmpl.rotation)
            obj.scale = vec3(1.0, 1.0, 1.0)
            scene.add_object(obj)
        record.update({"dressed": True, "why": f"camera on {on!r}", "notes": notes, "meshes": sorted(meshes), "camera_building": info})
        self.log_info(f"Camera building: {len(meshes)} meshes for the viewer's {on!r}")
        return True

    def has_expected_output(self, context: PipelineContext) -> bool:
        return context.object(MARKER) is True
