"""Species Assets: procedural 3D plants for the near field, coloured from the photograph.

docs/hybrid-scene-plan.md section 6 (Route A). For every (class, bucket) group of flower
or tree detections that Panorama Asset Generation gave a card, this stage

  1. measures the bucket's palette from its members' masked hires crops,
  2. matches the bucket to one of the Scene Plan's visible species (by the plan's crop
     hint palette when it has one, else its colour words; shape words give the form),
  3. builds a procedural variant of that form in Blender 5.2 headless (CPU, seconds)
     with the BUCKET's measured palette -- never a default colour, never a word --
  4. publishes it as category_mesh_{class}_{bucket}, replacing the reconstruction, and
     records the match in ContextKey.SPECIES_MESHES so Scene Generation keeps the mesh
     within species_mesh_near_distance_m and Category Mesh Rigging gives it sway.

The card stays as the far LOD. Buckets no species matches (bloom palette further than
match_max_delta_e from every candidate) keep their card and are logged.
GLBs are cached across runs by the spec's hash in cache/species/.

Input   ContextKey.SCENE_PLAN, ContextKey.INPUT, ContextKey.OBJECT_COUNT, metadata_{i},
        crop_hires_{i} / crop_{i}, category_mesh_{class}_{bucket}(_card)
Output  category_mesh_{class}_{bucket} (Mesh), ContextKey.SPECIES_MESHES (dict)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from logging import Logger
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image as PILImage
from skimage import color as skcolor

from pipeline.pipeline_context import ContextKey, PipelineContext
from pipeline.pipeline_stage import PipelineStage, PipelineStageConfiguration
from pipeline.scene_plan import ScenePlan
from pipeline.species.palette import (anchors_from_words, measure_palette, palette_distance, chroma_rich_colour,
                                      word_guided_colour, hue_distance, _rgb01_from_images, _lab)
from pipeline.species.card import species_card
from scene.mesh import Mesh

_TREE_FORMS = ("conifer", "broadleaf", "weeping")
_LEAFLESS = re.compile(r"\b(leafless|bare(?:-branched)?|without leaves|no leaves|leaf-?off|defoliated)\b")
ROOT = Path(__file__).resolve().parents[3]
BUILDER = Path(__file__).resolve().parent / "blender_species.py"
MARKER = "species_assets_complete"

_FORM_WORDS = [
    ("conifer", r"\b(fir|spruce|pine|conifer|spire|hemlock|cedar|larch|evergreen)\b"),
    ("broadleaf", r"\b(plane|platanus|oak|maple|beech|birch|poplar|aspen|elm|chestnut|linden|lime|deciduous|broad-?leaf|broad-?leaved)\b"),
    ("raceme", r"\b(lupin|lupine|raceme|foxglove|delphinium|larkspur|pea.flower)\b"),
    ("seedhead", r"\b(seed.?head|anemone|pasque|fuzzy|dandelion|clock)\b"),
    ("tuft", r"\b(grass|sedge|tussock|rush|carex)\b"),
    ("shrub", r"\b(shrub|bush|heather|willow|huckleberry|sagebrush)\b"),
    ("spike", r"\b(spike|paintbrush|lousewort|bistort|castilleja|pedicularis|orchid|lavender|salvia)\b"),
]


def _has_hint(species: dict) -> bool:
    hint = species.get("crop_hint")
    return isinstance(hint, (list, tuple)) and len(hint) == 4


def species_form(species: dict) -> str:
    text = " ".join(str(species.get(k, "")) for k in ("name", "phrase", "form", "class")).lower()
    if str(species.get("class", "")).lower() == "tree":
        # A tree is one of three builds, whatever other words its entry holds ("willow"
        # is a shrub word; Paris's weeping willow is a 12 m tree).
        if re.search(_FORM_WORDS[0][1], text):
            return "conifer"
        return "weeping" if re.search(r"\b(weeping|drooping|pendulous|babylonica)\b", text) else "broadleaf"
    for form, pattern in _FORM_WORDS:
        if re.search(pattern, text):
            return form
    cls = str(species.get("class", "")).lower()
    # A tree without conifer words is broadleaf (the London plane read as a conifer
    # here and would have stood as a fir).
    return {"tree": "broadleaf", "grass": "tuft", "shrub": "shrub", "reed": "tuft", "moss": "tuft"}.get(cls, "spike")


class SpeciesAssetsConfiguration(PipelineStageConfiguration):
    def __init__(
        self,
        name: str,
        device,
        torch_dtype: Any,
        log: Logger,
        keys=None,
        seed: int = 0,
        blender_path: str = "~/.local/bin/blender-5.2",
        cache_dir: str | None = None,
        classes: list[str] | None = None,
        max_members: int = 12,
        match_max_delta_e: float = 40.0,
        variants: int = 3,
        tree_variants: int = 2,
        timeout_s: int = 600,
        min_evidence: str = "visible",
        atlas: bool = True,
        atlas_image_px: int = 768,
        atlas_steps: int = 28,
        atlas_guidance: float = 3.5,
        atlas_reference_scale: float = 0.6,
        plan_only_species: bool = True,
        director_model: str | None = "anthropic:claude-sonnet-5-5",
        director_max_usd: float = 0.5,
        director_no_api: bool = False,
        director_refresh: bool = False,
        leaf_max_over_photo_l: float | None = 10.0,
    ):
        super().__init__(name, device, torch_dtype, log, keys, seed=seed)
        self.blender_path = Path(os.path.expanduser(blender_path))
        self.cache_dir = Path(cache_dir) if cache_dir else ROOT / "cache" / "species"
        self.classes = [str(c).lower() for c in (classes or ["flower", "tree"])]
        self.max_members = int(max_members)
        self.match_max_delta_e = float(match_max_delta_e)
        self.variants = max(1, int(variants))
        self.tree_variants = max(1, int(tree_variants))
        # Painted flower leaves no lighter than the photo's foliage median L* plus this; None: off.
        self.leaf_max_over_photo_l = None if leaf_max_over_photo_l is None else float(leaf_max_over_photo_l)
        self.timeout_s = int(timeout_s)
        self.min_evidence = str(min_evidence)
        # Textured parts (pipeline/species/atlas.py): FLUX paints each species' head,
        # leaf or spray from the plan's words, BiRefNet cuts it out, the cutout takes
        # the bucket's measured colour, and the builder stands the parts up as cards.
        self.atlas = bool(atlas)
        self.atlas_image_px = int(atlas_image_px)
        self.atlas_steps = int(atlas_steps)
        self.atlas_guidance = float(atlas_guidance)
        # How strongly the head the Species Director boxed in the photograph steers
        # the painting of that species' head (atlas.py; 0 paints from words alone).
        self.atlas_reference_scale = float(atlas_reference_scale)
        self.plan_only_species = bool(plan_only_species)
        # The Species Director (species_director.py): a vision model reads each plan
        # species' proportions off the photograph (head width over length, the head's
        # share of the height, the plant's width over height) and the builder draws
        # those. Empty model, no key or the spend cap: the forms' built-in proportions.
        self.director_model = str(director_model) if director_model else None
        self.director_max_usd = float(director_max_usd)
        self.director_no_api = bool(director_no_api)
        self.director_refresh = bool(director_refresh)


class SpeciesAssetsStage(PipelineStage):
    # A tree bucket's foliage needs this many measured pixels to be its own.
    MIN_FOLIAGE_PX = 4000

    @classmethod
    def config_class(cls):
        return SpeciesAssetsConfiguration

    # ── measurement ─────────────────────────────────────────────────────────
    def _bucket_members(self, context: PipelineContext) -> dict[tuple[str, int], list[int]]:
        count = int(context.input_object(ContextKey.OBJECT_COUNT) or 0)
        groups: dict[tuple[str, int], list[int]] = {}
        outside: dict[tuple[str, int], list[int]] = {}
        for idx in range(count):
            m = context.input_object(f"metadata_{idx}") or {}
            cls, bucket = str(m.get("class", "")).lower(), m.get("bucket")
            if cls in self.config.classes and bucket is not None:
                (groups if m.get("in_captured_fov", True) else outside).setdefault((cls, int(bucket)), []).append(idx)
        # A tree bucket with no member inside the photograph (the outpainted
        # continuation's trees) is built from the members it has: left out, each of
        # its trees stood as a crop card beside the species meshes.
        for key, members in outside.items():
            if key[0] == "tree" and key not in groups:
                groups[key] = members
        return groups

    def _bucket_palette(self, context: PipelineContext, members: list[int], cls: str = "flower",
                        bloom_reference: Optional[list[int]] = None) -> dict:
        crops: list[PILImage.Image] = []
        # Photographed detections first: Distribution Synthesis's painted instances
        # carry the class and bucket too, but no crop of their own.
        def photographed(idx: int) -> bool:
            m = context.input_object(f"metadata_{idx}") or {}
            return bool(m.get("photo_box")) or str(m.get("source", "")).startswith(("sam2", "grounding"))
        ordered = [i for i in members if photographed(i)] + [i for i in members if not photographed(i)]
        for idx in ordered[: self.config.max_members]:
            crop = context.input_image(f"crop_hires_{idx}") or context.input_image(f"crop_{idx}")
            if crop is not None:
                crops.append(crop.image)
        # Conifer foliage is dark by nature; the lit-side filter that keeps a bloom
        # from being darkened twice would turn it olive.
        return measure_palette(crops, seed=self.seed, lit_share=0.6 if cls == "flower" else 0.9,
                               bloom_reference=bloom_reference)

    def _species_palette(self, photo: PILImage.Image, species: dict) -> tuple[Optional[dict], str]:
        hint = species.get("crop_hint")
        if isinstance(hint, list) and len(hint) == 4 and photo is not None:
            x, y, w, h = (float(v) for v in hint)
            W, H = photo.size
            box = (int(x * W), int(y * H), int((x + w) * W), int((y + h) * H))
            if box[2] - box[0] >= 4 and box[3] - box[1] >= 4:
                region = photo.convert("RGBA").crop(box)
                pal = measure_palette([region], seed=self.seed)
                # The plan's colour words say which of the hint's pixels are the
                # bloom: the lousewort's hint holds pale-yellow spikes, olive stems
                # and a paintbrush, and its k-means bloom was the olive.
                words = [w for w in (species.get("colours") or []) if isinstance(w, str)]
                px = _rgb01_from_images([region], seed=self.seed)
                named = []
                for word, anchor in zip(words, anchors_from_words(words)):
                    c = word_guided_colour(px, anchor)
                    if c is not None and all(float(np.linalg.norm(_lab([c]) - _lab([o]))) > 6.0 for o in named):
                        named.append(c)
                if named:
                    pal = {**pal, "bloom": named, "bloom_shares": [round(1.0 / len(named), 3)] * len(named)}
                    return pal, "crop_hint+words"
                if pal["bloom"] or pal["foliage"]:
                    return pal, "crop_hint"
        anchors = anchors_from_words(species.get("colours") or [])
        if anchors:
            return {"bloom": anchors, "bloom_shares": [1.0 / len(anchors)] * len(anchors), "foliage": [], "stem": []}, "words"
        return None, "none"

    # ── matching ────────────────────────────────────────────────────────────
    @staticmethod
    def _reference(pal: Optional[dict], src: str) -> Optional[list[int]]:
        """The colour that names a species: its first word-guided photo colour,
        else the most saturated of its palette."""
        bloom = list((pal or {}).get("bloom") or [])
        if not bloom:
            return None
        return list(bloom[0]) if src.endswith("+words") else chroma_rich_colour(bloom)

    def _match_flower(self, context: PipelineContext, members: list[int], pal: dict,
                      candidates: list[tuple[dict, dict, str]]) -> tuple[Optional[dict], Optional[float], str, dict]:
        """(species, dE, how, palette): the species whose photographed colour is
        found in the bucket's own crops. For each candidate the crops are read
        around that colour (guided_bloom); the species whose colour is present in
        at least min_share of the pixels and nearest to what was found wins. The
        palette returned carries the species' photographed colour as the bloom,
        with one of the bucket's own agreeing tones behind it."""
        if pal["bloom_fraction"] < 0.02 or not pal["bloom"]:
            return None, None, "bucket has no bloom pixels", pal
        best = None
        for sp, spal, src in candidates:
            reference = self._reference(spal, src)
            if reference is None:
                continue
            guided = self._bucket_palette(context, members, "flower", bloom_reference=reference)
            lab_ref = _lab([reference])[0]
            grey = float(np.hypot(lab_ref[1], lab_ref[2])) < 15.0
            # Snow and sky qualify for a white or silver species: it needs a bigger share.
            min_share = 0.15 if grey else 0.03
            if guided["guided_fraction"] < min_share or not guided["bloom"]:
                continue
            # Lightness down-weighted: the hint's heads sit in the meadow's shade,
            # the crops' in the sun (the paintbrush was 20 dE away, 17 of it L).
            d = hue_distance(guided["bloom"][0], reference)
            if best is None or d < best[1]:
                best = (sp, d, src, reference, guided)
        if best is None:
            return None, None, "no candidate species' colour is found in the bucket's crops", pal
        sp, d, src, reference, guided = best
        lab_ref = _lab([reference])[0]
        if d > self.config.match_max_delta_e:
            return None, d, f"nearest species '{sp.get('name')}' is dE {d:.0f} away", pal
        # The bloom IS the species' photographed colour. The bucket's own crops
        # (masked, delit, a patch of meadow around each head) add a second tone
        # only where they agree with it within 18 dE; else a darker step of it.
        agreeing = [c for c in guided["bloom"]
                    if 4.0 < float(np.linalg.norm(_lab([c])[0] - lab_ref)) <= 18.0][:1]
        if not agreeing:
            darker = skcolor.lab2rgb(np.array([[lab_ref[0] - 10.0, lab_ref[1], lab_ref[2]]], dtype=np.float32)
                                     .reshape(1, 1, 3)).reshape(3)
            agreeing = [[int(round(float(v) * 255)) for v in np.clip(darker, 0, 1)]]
        bloom = [list(reference)] + agreeing
        how = f"its colour {reference} found in {guided['guided_fraction']:.2f} of the crops' px, dE {d:.0f} ({src})"
        self.log_info(f"  bucket of {len(members)}: the bucket's own {guided['bloom'][:2]} -> bloom {bloom}")
        return sp, d, how, {**guided, "bloom": bloom, "bloom_shares": [0.7, 0.3]}

    def _match(self, cls: str, bucket_pal: dict, candidates: list[tuple[dict, dict, str]]) -> tuple[Optional[dict], Optional[float], str]:
        """(species, dE, how) for the bucket; candidates are (species, palette, source)."""
        best = None
        if cls == "flower":
            if bucket_pal["bloom_fraction"] < 0.02 or not bucket_pal["bloom"]:
                return None, None, "bucket has no bloom pixels"
            for sp, pal, src in candidates:
                if not pal or not pal.get("bloom"):
                    continue
                d = palette_distance(bucket_pal["bloom"], pal["bloom"], bucket_pal.get("bloom_shares"))
                if d is not None and (best is None or d < best[1]):
                    best = (sp, d, src)
            if best is None:
                return None, None, "no candidate species with a bloom palette"
            if best[1] > self.config.match_max_delta_e:
                return None, best[1], f"nearest species '{best[0].get('name')}' is dE {best[1]:.0f} away"
            return best[0], best[1], f"bloom palette dE {best[1]:.0f} ({best[2]})"
        # Trees and shrubs: the class's species, nearest foliage palette when measurable.
        for sp, pal, src in candidates:
            d = palette_distance(bucket_pal["foliage"], (pal or {}).get("foliage") or [], bucket_pal.get("foliage_shares")) if pal else None
            score = d if d is not None else 999.0
            if best is None or score < best[1]:
                best = (sp, score, src)
        if best is None:
            return None, None, "no plan species of this class"
        return best[0], (best[1] if best[1] < 999.0 else None), "class match" + (f", foliage dE {best[1]:.0f}" if best[1] < 999.0 else "")

    def _default_tree_species(self, context: PipelineContext, members: list[int]) -> dict:
        """The species of a scene whose plan names no tree: what the labeller called
        the detections, so a fir is still a conifer."""
        names: dict[str, int] = {}
        for idx in members:
            name = str((context.input_object(f"metadata_{idx}") or {}).get("name") or "").strip().lower()
            if name:
                names[name] = names.get(name, 0) + 1
        name = max(names, key=names.get) if names else "tree"
        sp = {"name": name, "class": "tree", "phrase": name, "colours": ["green"], "density": "patchy",
              "evidence": "inferred"}
        self.log_info(f"  the plan names no tree species; the detections' own name '{name}' ({species_form(sp)}) stands in")
        return sp

    def _split_located_trees(self, context: PipelineContext, groups: dict[tuple[str, int], list[int]],
                             candidates: list[tuple[dict, dict, str]], photo) -> dict[tuple[str, int], list[int]]:
        """Buckets with the trees the plan placed (a species with a crop hint) moved to
        buckets of their own. A bucket is one mesh, and the buckets are cut by how a
        crop looks at 60 px: Paris's one weeping willow shared a bucket with twenty
        quay planes, and a bucket-wide match makes all of them one or the other."""
        self._located: dict[tuple[str, int], dict] = {}
        placed = [sp for sp, _pal, _src in candidates if _has_hint(sp)]
        if photo is None or not placed or len(candidates) < 2:
            return groups
        W, H = photo.size
        out = dict(groups)
        count = int(context.input_object(ContextKey.OBJECT_COUNT) or 0)
        used = set()
        for i in range(count):
            m = context.input_object(f"metadata_{i}") or {}
            if str(m.get("class", "")).lower() == "tree" and m.get("bucket") is not None:
                used.add(int(m["bucket"]))
        next_bucket = (max(used) + 1) if used else 0
        for sp in placed:
            x, y, w, h = (float(v) for v in sp["crop_hint"])
            hx0, hy0, hx1, hy1 = (x - 0.1 * w) * W, (y - 0.1 * h) * H, (x + 1.1 * w) * W, (y + 1.1 * h) * H
            for (cls, bucket), members in sorted(groups.items()):
                if cls != "tree":
                    continue
                inside = []
                for idx in out.get((cls, bucket), []):
                    box = (context.input_object(f"metadata_{idx}") or {}).get("photo_box")
                    if not (isinstance(box, (list, tuple)) and len(box) == 4):
                        continue
                    bx, by, bw, bh = (float(v) for v in box)
                    overlap = max(0.0, min(bx + bw, hx1) - max(bx, hx0)) * max(0.0, min(by + bh, hy1) - max(by, hy0))
                    if bw * bh > 0 and overlap >= 0.5 * bw * bh:
                        inside.append(idx)
                if not inside:
                    continue
                if len(inside) == len(out[(cls, bucket)]):
                    self._located[(cls, bucket)] = sp
                    continue
                for idx in inside:
                    m = context.input_object(f"metadata_{idx}") or {}
                    context.add_object(f"metadata_{idx}", {**m, "bucket": next_bucket, "species_split_from": bucket})
                out[(cls, bucket)] = [i for i in out[(cls, bucket)] if i not in inside]
                out[(cls, next_bucket)] = inside
                self._located[(cls, next_bucket)] = sp
                self.log_info(f"  tree bucket {bucket}: {len(inside)} of its trees stand where the plan saw "
                              f"'{sp.get('name')}'; moved to bucket {next_bucket}")
                next_bucket += 1
        return out

    # ── the director ────────────────────────────────────────────────────────
    def _measure(self, photo, species: list[dict]) -> dict[str, dict]:
        """{species name: proportions read off the photograph}; {} when the director is
        off, has no key, or the photograph is missing."""
        cfg = self.config
        flowers = [sp for sp in species if str(sp.get("class", "")).lower() in ("flower", "shrub")]
        if not cfg.director_model or photo is None or not flowers:
            return {}
        try:
            from pipeline.scene_plan.scene_plan import photo_sha256
            from pipeline.species.species_director import SpeciesDirector
            director = SpeciesDirector(model=cfg.director_model, max_usd_per_run=cfg.director_max_usd,
                                       no_api=cfg.director_no_api, refresh=cfg.director_refresh,
                                       log=self.log_info, warn=self.log_warning, out_dir=self.temp or self.output)
            measured = director.measure(photo, photo_sha256(photo), flowers)
        except Exception as exc:
            self.log_warning(f"Species Director unavailable ({type(exc).__name__}: {exc}); built-in proportions")
            return {}
        for name, m in measured.items():
            self.log_info(f"  Species Director: '{name}': head {m.get('head_aspect')} wide per length, "
                          f"{m.get('head_fraction')} of the height; plant {m.get('plant_aspect')} wide per height, "
                          f"{m.get('height_m')} m ({m.get('seen')}) -- {m.get('why')}")
            if m.get("look"):
                self.log_info(f"    {m.get('stems') or 1} stem(s) a plant; a head boxed at {m.get('head_box')}; "
                              f"looks: {m.get('look')}")
        return measured

    # ── building ────────────────────────────────────────────────────────────
    @staticmethod
    def _spec_entry(key: str, species: dict, bucket_pal: dict, seed: int, variants: int,
                    measured: Optional[dict] = None) -> dict:
        form = species_form(species)
        size = species.get("size_m")
        height = float(size) if isinstance(size, (int, float)) and size > 0 else (12.0 if form in _TREE_FORMS else 0.4)
        # A spike's head is a few centimetres across, not half its height: the
        # lousewort (0.7 m) stood 0.31 m wide and the judge called the yellow
        # spikes oversized.
        width = height * {"conifer": 0.22, "broadleaf": 0.7, "weeping": 0.85, "shrub": 0.6, "raceme": 0.3, "seedhead": 0.2,
                          "spike": 0.15}.get(form, 0.45)
        foliage = bucket_pal["foliage"] or bucket_pal["stem"] or bucket_pal["bloom"][:1]
        stem = bucket_pal["stem"] or foliage
        if form == "broadleaf":
            # The builder's broadleaf is a crown of leaf masses (r6), not the one shell
            # the cached meshes were built with.
            crown = "lobed"
        else:
            crown = None
        if form in ("broadleaf", "weeping") and foliage:
            # A broadleaf tree shows its trunk, and the crop's "stem" pixels are the
            # crown's own shade (a near-black green): bark, as dark as the foliage is.
            lum = float(np.mean([0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2] for c in foliage]))
            k = min(max(lum, 45.0), 110.0) / 80.0
            stem = [[int(round(v * k)) for v in (88, 78, 66)]]
        # A conifer or a tuft has no bloom: its "bloom" pixels are the snow and sky
        # inside the mask, so the foliage palette stands in for every part.
        bloom = (bucket_pal["bloom"] or foliage) if form in ("spike", "raceme", "seedhead", "shrub") else foliage
        entry = {
            "id": key, "form": form, "height_m": round(height, 3), "width_m": round(width, 3),
            "bloom_rgb": bloom, "foliage_rgb": foliage, "stem_rgb": stem,
            "density": str(species.get("density") or "patchy"), "variants": int(variants), "seed": int(seed),
        }
        if crown:
            entry["crown"] = crown
        # The Species Director's reading of the photographed plant replaces the form's
        # ratios (keys present only then, so an undirected entry keeps its cache hash).
        if measured and form in ("spike", "raceme", "seedhead"):
            if measured.get("plant_aspect"):
                entry["width_m"] = round(height * min(max(float(measured["plant_aspect"]), 0.08), 0.8), 3)
            if measured.get("head_aspect") and measured.get("head_fraction"):
                entry["head_aspect"] = float(measured["head_aspect"])
                entry["head_fraction"] = float(measured["head_fraction"])
            if int(measured.get("stems") or 1) > 1:
                # A plant that grows as a bunch of stems is built as one.
                entry["stems"] = int(measured["stems"])
        return entry

    @staticmethod
    def _apply_head_width(entry: dict) -> None:
        """The built plant is squeezed to width_m, so the painted head sets it:
        the paintbrush's bracted head is a quarter of its height across, not the
        spike ratio's seventh (band23: 4.5 cm heads read as magenta slivers)."""
        head = (entry.get("parts") or {}).get("head")
        if head and entry.get("head_aspect"):
            # Measured on the photograph: the head is as wide as it was seen, and the
            # plant no narrower than its head.
            head_w = float(entry["head_aspect"]) * float(entry["head_fraction"]) * entry["height_m"]
            entry["width_m"] = round(max(entry["width_m"], head_w), 3)
            return
        frac = {"spike": 0.38 * 1.12, "raceme": 0.52 * 1.06, "seedhead": 0.3}.get(entry.get("form"))
        if head and frac:
            head_w = frac * float(head.get("aspect") or 0.5) * entry["height_m"]
            entry["width_m"] = round(min(max(entry["width_m"], head_w), 0.35 * entry["height_m"]), 3)

    def _leaf_gains(self, entries: list[dict], photo) -> None:
        """A flower's painted leaves no paler than the photograph's foliage: the atlas
        painter returned Rainier's meadow leaves at L* 55-68 where the photo's greens sit
        at 33, and the meadow read as a pale crop (the ring judge, r5). The gain is
        written to the entry (so the cached mesh is rebuilt) and applied by the builder
        inside the leaf part's rect only."""
        if photo is None or self.config.leaf_max_over_photo_l is None:
            return
        try:
            arr = np.asarray(photo.convert("RGB"), dtype=np.float32) / 255.0
            lab = skcolor.rgb2lab(arr[arr.shape[0] // 2:]).reshape(-1, 3)
            hue = np.degrees(np.arctan2(lab[:, 2], lab[:, 1]))
            green = (hue > 95) & (hue < 150) & (np.hypot(lab[:, 1], lab[:, 2]) > 8)
            if green.sum() < 500:
                return
            target = float(np.median(lab[green, 0])) + float(self.config.leaf_max_over_photo_l)
        except Exception as exc:
            self.log_warning(f"leaf gain: photo foliage not measured ({exc})")
            return
        for entry in entries:
            if entry.get("form") not in ("spike", "raceme", "seedhead") or not entry.get("atlas"):
                continue
            rect = (entry.get("parts") or {}).get("leaf", {}).get("uv")
            if not rect:
                continue
            try:
                im = np.asarray(PILImage.open(entry["atlas"]).convert("RGBA"), dtype=np.float32) / 255.0
                H, W = im.shape[:2]
                u0, v0, u1, v1 = rect
                cut = im[int(v0 * H):int(v1 * H), int(u0 * W):int(u1 * W)]
                m = cut[..., 3] > 0.5
                if m.sum() < 50:
                    continue
                L = float(skcolor.rgb2lab(cut[..., :3][m][None])[0][:, 0].mean())
            except Exception:
                continue
            if L <= target:
                continue
            y = lambda l: ((l + 16.0) / 116.0) ** 3
            gain = float(np.clip(y(target) / y(L), 0.4, 1.0))
            entry["part_gain"] = {"leaf": round(gain, 3)}
            self.log_info(f"  {entry['id']}: painted leaves L* {L:.0f} over the photo's foliage +"
                          f"{self.config.leaf_max_over_photo_l:.0f} ({target:.0f}); leaf gain {gain:.2f}")

    @staticmethod
    def _entry_hash(entry: dict) -> str:
        return hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()[:16]

    def _build(self, entries: list[dict]) -> dict[str, list[Path]]:
        """id -> GLB paths, building what the cache lacks in one Blender run."""
        out: dict[str, list[Path]] = {}
        todo = []
        for e in entries:
            d = self.config.cache_dir / self._entry_hash(e)
            paths = [d / f"{e['id']}_v{k}.glb" for k in range(e["variants"])]
            if all(p.exists() for p in paths):
                out[e["id"]] = paths
            else:
                todo.append((e, d))
        if todo:
            if not self.config.blender_path.exists():
                self.log_warning(f"Blender not found at {self.config.blender_path}; species meshes skipped")
                return out
            if not BUILDER.exists():
                self.log_warning(f"Species builder missing at {BUILDER}; species meshes skipped")
                return out
            work = (self.temp or self.output) / "build"
            work.mkdir(parents=True, exist_ok=True)
            spec = work / "spec.json"
            spec.write_text(json.dumps({"species": [e for e, _ in todo]}, indent=1))
            cmd = [str(self.config.blender_path), "--background", "--factory-startup", "--python", str(BUILDER),
                   "--", str(spec), str(work)]
            self.log_info(f"Blender: building {len(todo)} species mesh(es)")
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.config.timeout_s)
            except subprocess.TimeoutExpired:
                self.log_warning(f"Blender timed out after {self.config.timeout_s}s; species meshes skipped")
                return out
            (work / "blender.log").write_text((proc.stdout or "") + "\n" + (proc.stderr or ""))
            if proc.returncode != 0:
                tail = "\n".join((proc.stderr or proc.stdout or "").strip().splitlines()[-6:])
                self.log_warning(f"Blender failed ({proc.returncode}): {tail}")
                return out
            for e, d in todo:
                d.mkdir(parents=True, exist_ok=True)
                paths = []
                for k in range(e["variants"]):
                    src = work / f"{e['id']}_v{k}.glb"
                    if src.exists():
                        dst = d / src.name
                        dst.write_bytes(src.read_bytes())
                        paths.append(dst)
                if paths:
                    (d / "spec.json").write_text(json.dumps(e, indent=1))
                    out[e["id"]] = paths
                else:
                    self.log_warning(f"Blender produced no GLB for {e['id']}")
        return out

    @staticmethod
    def _cutout_material(mesh: Mesh) -> None:
        """The atlas cards are cutouts: alpha-masked, two-sided, whatever the
        exporter wrote for the clipped material."""
        mat = getattr(getattr(mesh.mesh, "visual", None), "material", None)
        if mat is None:
            return
        for attr, val in (("alphaMode", "MASK"), ("alphaCutoff", 0.5), ("doubleSided", True)):
            try:
                setattr(mat, attr, val)
            except Exception:
                pass

    def model_names(self) -> list[str]:
        if self.config.atlas:
            from pipeline.species.atlas import SpeciesAtlas
            return SpeciesAtlas.model_names()
        return []

    # ── stage ───────────────────────────────────────────────────────────────
    def run(self, context: PipelineContext) -> PipelineContext:
        plan = ScenePlan.from_context(context)
        published: dict[str, dict] = {}
        if plan is None:
            self.log_info("No scene plan; species layer skipped")
            context.add_object(ContextKey.SPECIES_MESHES, published)
            context.add_object(MARKER, True)
            return context
        photo_img = context.input_image(ContextKey.INPUT)
        photo = photo_img.image if photo_img is not None else None
        species = [s for s in plan.items("species", self.config.min_evidence)
                   if str(s.get("class", "")).lower() in ("flower", "tree", "shrub")]
        groups = self._bucket_members(context)
        if any(cls == "tree" for cls, _ in groups):
            # The trees were detected; the plan's guess at what they are is enough to
            # build them (Paris's quay planes are "inferred": only the willow is named
            # from what shows, and every tree would have been a willow or a card).
            named = {str(s.get("name")) for s in species}
            species += [s for s in plan.items("species", "inferred")
                        if str(s.get("class", "")).lower() == "tree" and str(s.get("name")) not in named]
            if not any(str(s.get("class", "")).lower() == "tree" for s in species):
                species.append(self._default_tree_species(context, [i for (c, _), ms in groups.items() if c == "tree" for i in ms]))
        if not species:
            self.log_info("The plan names no visible flower, tree or shrub species; species layer skipped")
            context.add_object(ContextKey.SPECIES_MESHES, published)
            context.add_object(MARKER, True)
            return context
        candidates: dict[str, list[tuple[dict, dict, str]]] = {}
        for sp in species:
            pal, src = self._species_palette(photo, sp)
            cls = {"shrub": "bush"}.get(str(sp.get("class")).lower(), str(sp.get("class")).lower())
            candidates.setdefault(cls, []).append((sp, pal, src))
            self.log_info(f"  plan species '{sp.get('name')}' ({species_form(sp)}, {sp.get('size_m')} m): palette from {src}"
                          + (f", bloom {pal['bloom'][:2]}" if pal and pal.get("bloom") else ""))

        measured = self._measure(photo, species)
        groups = self._split_located_trees(context, groups, candidates.get("tree", []), photo)
        if not groups:
            self.log_info("No bucketed flower/tree detections; species layer skipped")
            context.add_object(ContextKey.SPECIES_MESHES, published)
            context.add_object(MARKER, True)
            return context
        task = self.create_progress(len(groups) + 1, "Species assets…")
        entries: list[dict] = []
        matches: dict[str, tuple[dict, dict, str, Optional[float], list[int]]] = {}
        for (cls, bucket), members in sorted(groups.items()):
            key = f"category_mesh_{cls}_{bucket}"
            pal = self._bucket_palette(context, members, cls)
            if cls == "flower":
                sp, de, how, pal = self._match_flower(context, members, pal, candidates.get(cls, []))
            elif (cls, bucket) in self._located:
                sp, de, how = self._located[(cls, bucket)], None, "standing where the plan saw it"
            else:
                # A species the plan placed (its crop hint) stands there and nowhere
                # else while the class has another species to be.
                pool = candidates.get(cls, [])
                unplaced = [c for c in pool if not _has_hint(c[0])]
                sp, de, how = self._match(cls, pal, unplaced if (cls == "tree" and unplaced and len(pool) > 1) else pool)
            if sp is None:
                self.log_info(f"  {key} ({len(members)} members): keeps its card -- {how}")
                self.advance_progress(task)
                continue
            unmeasured = not (pal.get("foliage") or pal.get("stem") or pal.get("bloom"))
            # A tree bucket's foliage measured on a few hundred pixels is whatever the
            # crops' edges hold, and no foliage at all leaves the atlas's painted spray
            # its painter's own green: Paris r3c's plane-tree bucket 2 (29 trees, the
            # scene's most numerous) was measured on 618 px of pale quay, took no
            # foliage, and rendered lime (albedo chroma 38 against the photograph's
            # foliage at 25).
            thin = cls != "flower" and not unmeasured and (
                not pal.get("foliage") or int(pal.get("pixels") or 0) < self.MIN_FOLIAGE_PX)
            if cls != "flower" and (unmeasured or thin):
                # A bucket with no photographed crop to measure (its trees are all in
                # the outpainted continuation) wears the colours of the class's
                # best-measured bucket, or the plan's words for the species.
                donors = [self._bucket_palette(context, ms, c) for (c, b), ms in sorted(groups.items())
                          if c == cls and b != bucket]
                donors = [d for d in donors if d.get("foliage") and int(d.get("pixels") or 0) >= self.MIN_FOLIAGE_PX]
                spal = next((p for s_, p, _src in candidates.get(cls, []) if s_ is sp and p), None) or {}
                if donors:
                    pal = max(donors, key=lambda d: int(d.get("pixels") or 0))
                elif spal.get("foliage") or spal.get("bloom"):
                    pal = {**pal, "foliage": spal.get("foliage") or spal["bloom"][:1], "stem": spal.get("stem") or []}
                elif thin:
                    pass        # what it measured is all there is
                else:
                    self.log_info(f"  {key} ({len(members)} members): keeps its card -- no colour measured for it")
                    self.advance_progress(task)
                    continue
                self.log_info(f"  {key}: " + (f"foliage measured on {int(pal.get('pixels') or 0) if not donors else 'too few'} px"
                                                if thin else "no crop of its own to measure") + "; colours from "
                              f"{'the best-measured ' + cls + ' bucket' if donors else 'the plan' if not thin else 'its own crops'}")
            self.log_info(f"  {key} ({len(members)} members): '{sp.get('name')}' by {how}; "
                          f"bloom {pal['bloom'][:2]} foliage {pal['foliage'][:1]} ({pal['pixels']} px)")
            entry = self._spec_entry(key, sp, pal, seed=self.seed + bucket * 17 + (0 if cls == "flower" else 101),
                                     variants=self.config.variants if cls == "flower" else self.config.tree_variants,
                                     measured=measured.get(str(sp.get("name"))))
            entries.append(entry)
            matches[key] = (sp, pal, how, de, members)
            self.advance_progress(task)

        if self.config.plan_only_species:
            # A plan species no bucket matched (Rainier: the pasqueflower seed heads,
            # the bistort) still gets a mesh, from the plan's words and crop hint
            # alone, under a bucket of its own, so Scene Generation's re-deal can
            # hand it its share of the painted population.
            matched_names = {m[0].get("name") for m in matches.values()}
            used = [b for (c, b) in groups if c == "flower"]
            next_bucket = (max(used) + 1) if used else 0
            for sp, spal, src in candidates.get("flower", []):
                if sp.get("name") in matched_names or not spal or not spal.get("bloom"):
                    continue
                key = f"category_mesh_flower_{next_bucket}"
                pal = {**spal, "bloom": spal["bloom"], "foliage": spal.get("foliage") or [[72, 96, 46]],
                       "stem": spal.get("stem") or [], "pixels": int(spal.get("pixels") or 0), "bloom_fraction": 1.0}
                entry = self._spec_entry(key, sp, pal, seed=self.seed + next_bucket * 17, variants=self.config.variants,
                                         measured=measured.get(str(sp.get("name"))))
                entries.append(entry)
                matches[key] = (sp, pal, f"the plan alone ({src})", None, [])
                self.log_info(f"  {key}: '{sp.get('name')}' from the plan alone, no bucket of its own; "
                              f"bloom {pal['bloom'][:2]} ({src})")
                next_bucket += 1

        # A tree the plan says the picture shows bare keeps its reconstructed mesh: the builder only makes
        # crowns in leaf, and a leafy plane over a painting's bare winter avenue was the first thing that showed.
        leafless = []
        for entry in entries:
            sp = matches[entry["id"]][0]
            text = " ".join(str(sp.get(k, "")) for k in ("phrase", "look", "because")).lower()   # what was seen, not the species habit ("leafless in winter")
            if entry.get("form") in _TREE_FORMS and _LEAFLESS.search(text):
                leafless.append(entry["id"])
        if leafless:
            self.log_info(f"  {', '.join(leafless)}: the plan's tree is bare; the reconstructed mesh stays")
            entries = [e for e in entries if e["id"] not in leafless]
        if self.config.atlas and entries:
            from pipeline.species.atlas import SpeciesAtlas
            from util.device_utils import DeviceStrategy, preferred_device
            device, dtype = preferred_device(DeviceStrategy.MEMORY)
            gen = SpeciesAtlas(device, dtype, self.config.cache_dir, self.config.log,
                               image_px=self.config.atlas_image_px, steps=self.config.atlas_steps,
                               guidance=self.config.atlas_guidance, seed=self.seed,
                               reference_scale=self.config.atlas_reference_scale)
            from pipeline.panorama.surround import is_painted
            gen.painted = is_painted(context.input_object(ContextKey.SCENE_PLAN),
                                     str(context.input_object(ContextKey.INPUT_CAPTION) or ""))
            if gen.painted:
                self.log_info("The picture is a painting: species parts are asked for in paint")
            work = (self.temp or self.output) / "atlas"
            try:
                for entry in entries:
                    sp, pal, _how, _de, _members = matches[entry["id"]]
                    # The Species Director's words for the head and the head it boxed
                    # go to the painter with the plan's species.
                    seen = measured.get(str(sp.get("name"))) or {}
                    sp_seen = {**sp, **{k: seen[k] for k in ("look", "head_box") if seen.get(k)}}
                    info = gen.build(entry, sp_seen, pal, work, photo=photo)
                    if info and info.get("parts"):
                        entry.update({"atlas": info["atlas"], "parts": info["parts"],
                                      "palette_origin": info.get("palette_origin"), "palette_px": info.get("palette_px")})
                        if "spray" in info["parts"]:
                            # The builder's conifer changed (branches off the whorl's plane,
                            # sprays no shorter than a whorl and a half; 3: the floor on a
                            # spray's length tapers to the tip): not the cached mesh.
                            # 4: a broadleaf crown of many unequal masses and smaller sprays.
                            entry["build"] = 4
                        if "head" in info["parts"]:
                            # The builder's flower head changed (bracts, florets or plumes
                            # of geometry wearing patches of the painting, where three
                            # crossed cards carried it whole): not the cached mesh.
                            entry["head_build"] = 2
                        self._apply_head_width(entry)
                        self.log_info(f"  {entry['id']}: atlas parts {', '.join(info['parts'])} "
                                      f"({Path(info['atlas']).parent.name})")
                    else:
                        self.log_info(f"  {entry['id']}: no atlas; flat palette")
            finally:
                gen.close()
        self._leaf_gains(entries, photo)
        built = self._build(entries)
        for entry in entries:
            key = entry["id"]
            paths = built.get(key)
            if not paths:
                continue
            meshes = []
            for k, path in enumerate(paths):
                try:
                    loaded = Mesh.load(path)
                    if entry.get("atlas"):
                        self._cutout_material(loaded)
                    meshes.append(loaded)
                except Exception as exc:
                    self.log_warning(f"  {key}: could not load {path.name}: {exc}")
            if not meshes:
                continue
            mesh = meshes[0]
            ext = mesh.extents
            sp, pal, how, de, members = matches[key]
            context.add_mesh(key, mesh)
            published[key] = {
                "species": sp.get("name"), "phrase": sp.get("phrase"), "form": entry["form"],
                "height_m": entry["height_m"], "match": how, "delta_e": de, "members": len(members),
                "palette": {"bloom": pal["bloom"], "foliage": pal["foliage"], "stem": pal["stem"]},
                "files": [str(p) for p in paths], "faces": mesh.face_count, "variants": len(meshes),
            }
            if measured.get(str(sp.get("name"))):
                published[key]["measured"] = measured[str(sp.get("name"))]
            # Variants k >= 1 under their own keys; Scene Generation spreads a bucket's
            # instances across them (one plant per mesh, so one shape per meadow is
            # what the judge called "uniform sprite-like blobs").
            for k in range(1, len(meshes)):
                vkey = f"{key}_v{k}"
                context.add_mesh(vkey, meshes[k])
            # The bucket's far card, rasterised from the species mesh so the plant
            # keeps its colours beyond the mesh distance (the photo crop's card was
            # delit meadow with a pale head: see species/card.py).
            try:
                from pipeline.grass_cover.cards import crossed_card_mesh
                picture = species_card(mesh.mesh)
                card = crossed_card_mesh(picture, plane_count=3, aspect=picture.width / max(picture.height, 1))
                context.add_mesh(f"{key}_card", card)
                published[key]["card"] = f"{key}_card"
                self.log_info(f"  {key}_card: {picture.width}x{picture.height} card from the species mesh")
            except Exception as exc:
                self.log_warning(f"  {key}: no species card ({exc}); the crop card stands in")
            self.log_info(f"  {key}: {entry['form']} {ext[0]:.2f}x{ext[1]:.2f}x{ext[2]:.2f} m, {mesh.face_count} faces, "
                          f"{len(meshes)} variant(s)")
        self.finish_progress(task)
        n_base = sum(1 for v in published.values() if "variant_of" not in v)
        self.log_info(f"Species layer: {n_base} bucket mesh(es) replaced ({len(published) - n_base} extra variants), "
                      f"{len(groups) - n_base} keep their cards")
        context.add_object(ContextKey.SPECIES_MESHES, published)
        context.add_object(MARKER, True)
        return context

    def has_expected_output(self, context: PipelineContext) -> bool:
        return context.object(MARKER) is True
