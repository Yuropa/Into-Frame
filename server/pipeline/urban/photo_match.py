"""Invented things brought to what the photograph shows of their kind (pipeline/urban/photo_match.py).

  * trees: the street trees the dressing plants are the plan's species meshes, whose leaves
    are painted from the species' description -- a fresh mid green, where the photographed
    trees of that kind, across the river in the afternoon, are darker and duller. `tree_copy`
    makes a copy of a tree mesh whose leaf pixels take the photographed foliage's colour and
    depth of shade and whose bark takes the photographed trunks' (the Material Director's
    `tree_foliage` and `tree_bark`);

  * seams: where invented paving meets the ground the photograph (or its plate) gave, the
    two are compared in tone along the border (`seam_tone`), and the invented side is
    regraded toward the photographed side when they differ by more than the eye lets pass.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from PIL import Image


def _lab(rgb: np.ndarray) -> np.ndarray:
    from skimage.color import rgb2lab
    return rgb2lab(np.asarray(rgb, dtype=np.float64).reshape(-1, 1, 3) / 255.0).reshape(-1, 3)


def foliage_pixels(crop: Image.Image, min_share: float = 0.15) -> Optional[np.ndarray]:
    """The crop's leaf pixels (green, not sky or water) as an (n, 3) RGB array, or None."""
    a = np.asarray(crop.convert("RGB"), dtype=np.float32).reshape(-1, 3)
    lab = _lab(a)
    keep = (lab[:, 1] < -4.0) & (lab[:, 2] > 2.0) & (lab[:, 0] < 92.0)
    return a[keep] if keep.mean() >= min_share and keep.sum() >= 50 else None


def bark_pixels(crop: Image.Image, min_share: float = 0.1) -> Optional[np.ndarray]:
    """The crop's trunk pixels (neither green nor blue, not bright sky) as (n, 3) RGB, or None."""
    a = np.asarray(crop.convert("RGB"), dtype=np.float32).reshape(-1, 3)
    lab = _lab(a)
    keep = (lab[:, 1] > -3.0) & (lab[:, 2] > -6.0) & (lab[:, 0] < 80.0)
    return a[keep] if keep.mean() >= min_share and keep.sum() >= 50 else None


def _move(lab: np.ndarray, mask: np.ndarray, target: np.ndarray, max_dl: float, spread=(0.7, 1.5)) -> None:
    """lab[mask] moved in place: its median to the target pixels' median (lightness by at most
    max_dl) and its spread toward theirs."""
    if mask.sum() < 16:
        return
    t = _lab(target)
    am, tm = np.median(lab[mask], axis=0), np.median(t, axis=0)
    tm[0] = am[0] + float(np.clip(tm[0] - am[0], -max_dl, max_dl))
    k = np.clip(t.std(axis=0) / np.maximum(lab[mask].std(axis=0), 1e-3), *spread)
    lab[mask] = (lab[mask] - am) * k + tm


def retone_tree(image: Image.Image, foliage: Optional[np.ndarray], bark: Optional[np.ndarray], max_dl: float = 40.0) -> Image.Image:
    """A tree's texture with its leaf pixels (green) in the photographed foliage's colour and
    its other opaque pixels in the photographed bark's. Alpha is kept."""
    from skimage.color import lab2rgb
    rgba = np.asarray(image.convert("RGBA")).copy()
    h, w = rgba.shape[:2]
    lab = _lab(rgba[..., :3].astype(np.float32))
    opaque = rgba[..., 3].reshape(-1) > 8
    leaf = opaque & (lab[:, 1] < -4.0)
    if foliage is not None:
        _move(lab, leaf, foliage, max_dl)
    if bark is not None:
        _move(lab, opaque & ~leaf, bark, 25.0)
    rgb = np.clip(lab2rgb(lab.reshape(h, w, 3)), 0.0, 1.0)
    rgba[..., :3] = (rgb * 255.0 + 0.5).astype(np.uint8)
    out = Image.fromarray(rgba, "RGBA")
    return out if image.mode == "RGBA" else out.convert("RGB")


def tree_copy(mesh, foliage: Optional[np.ndarray], bark: Optional[np.ndarray]):
    """A copy of a tree Mesh with its base-colour texture retoned (retone_tree), or None when
    it has no texture to retone."""
    import trimesh
    from trimesh.visual.material import PBRMaterial
    from scene.mesh import Mesh
    tm = mesh.mesh.copy()
    src = getattr(tm.visual, "material", None)
    img = getattr(src, "baseColorTexture", None)
    if img is None:
        return None
    tm.visual = trimesh.visual.TextureVisuals(
        uv=tm.visual.uv,
        material=PBRMaterial(baseColorTexture=retone_tree(img, foliage, bark), metallicFactor=getattr(src, "metallicFactor", 0.0),
                             roughnessFactor=getattr(src, "roughnessFactor", 0.8), doubleSided=getattr(src, "doubleSided", False),
                             alphaMode=getattr(src, "alphaMode", None), alphaCutoff=getattr(src, "alphaCutoff", None),
                             normalTexture=getattr(src, "normalTexture", None), occlusionTexture=getattr(src, "occlusionTexture", None),
                             metallicRoughnessTexture=getattr(src, "metallicRoughnessTexture", None)))
    return Mesh(tm)


def ground_beside(terrain_tm, footprint_xz: np.ndarray, reach_m: float = 8.0, clear_m: float = 1.0,
                  above_y: Optional[float] = None) -> Optional[np.ndarray]:
    """The terrain texture's colours where the ground lies beside an invented surface: at the
    terrain vertices within `reach_m` of the surface's vertices (plan view) and not under it
    (`clear_m` clear) and above `above_y` (the water's level and a little: a river bed carries
    the water's colour), water-coloured and foliage pixels left out (taken in, a quay beside a
    river was regraded teal). (n, 3) RGB, or None when there are too few."""
    from scipy.spatial import cKDTree
    try:
        tex = terrain_tm.visual.material.baseColorTexture
        uv = np.asarray(terrain_tm.visual.uv, dtype=np.float64)
    except Exception:  # noqa: BLE001
        return None
    if tex is None or len(footprint_xz) < 3:
        return None
    V = np.asarray(terrain_tm.vertices, dtype=np.float64)[:, [0, 2]]
    d, _ = cKDTree(np.asarray(footprint_xz, dtype=np.float64)).query(V, k=1)
    near = (d > clear_m) & (d <= reach_m)
    if above_y is not None:
        near &= np.asarray(terrain_tm.vertices, dtype=np.float64)[:, 1] > above_y
    if near.sum() < 50:
        return None
    img = np.asarray(tex.convert("RGB"), dtype=np.float32)
    h, w = img.shape[:2]
    u = np.clip((uv[near, 0] % 1.0) * (w - 1), 0, w - 1).astype(int)
    v = np.clip((1.0 - uv[near, 1] % 1.0) * (h - 1), 0, h - 1).astype(int)
    px = img[v, u]
    lab = _lab(px)
    keep = ~(lab[:, 2] < -4.0) & ~(lab[:, 1] < -5.0)          # not blue, not teal, not green
    return px[keep] if keep.sum() >= 50 and keep.mean() >= 0.3 else None


def seam_tone(invented: Image.Image, beside: np.ndarray) -> dict:
    """The tone difference across a seam: Lab medians of the invented texture and of the
    ground beside it, and their distance."""
    a = np.median(_lab(np.asarray(invented.convert("RGB").resize((128, 128)), dtype=np.float32).reshape(-1, 3)), axis=0)
    b = np.median(_lab(beside), axis=0)
    return {"invented_lab": [round(float(x), 1) for x in a], "beside_lab": [round(float(x), 1) for x in b],
            "delta_e": round(float(np.linalg.norm(a - b)), 1), "delta_l": round(float(a[0] - b[0]), 1)}
