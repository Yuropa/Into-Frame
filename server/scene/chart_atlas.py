"""
Chart atlases for reconstructed meshes, and the helpers that fill them.

A texture laid out one triangle per cell (the layout Mesh.rebake_texture_from used
to write) is sound at full resolution and wrong at every mip below it: from a few
tens of metres a 32-texel cell is two texels wide and the GPU averages it with
whatever triangle the atlas put next to it. On Paris's riverboats that drew a white
hull with the black of a window cell along its edges; on Shark Fin's rock, pale
faces striped with the near-black of the unseen back. Charts (xatlas) keep
neighbouring triangles neighbours in the texture, so a mip averages the surface
with itself; the texels between charts are filled with the nearest chart's edge
colour, so the averages at a chart's border stay on the surface too.

Everything here works in texel coordinates: x right, y down from the image's top
row, a texel's centre at (i + 0.5, j + 0.5). trimesh's v runs up, so v = 1 - y / size.
"""
from __future__ import annotations

import numpy as np


def chart_layout(vertices: np.ndarray, faces: np.ndarray, size: int, padding: int = 4):
    """xatlas charts for (vertices, faces) packed into a size x size atlas.
    Returns (vmapping, new_faces, uv): new vertex i is at input vertex vmapping[i], faces
    keep their order (new_faces[f] is input face f), uv in [0, 1] with v up."""
    import xatlas

    # Charts follow the mesh's connectivity, so vertices split per triangle (a
    # per-cell atlas) are welded on position first.
    vertices = np.asarray(vertices, dtype=np.float64)
    scale = max(float(np.ptp(vertices, axis=0).max()), 1e-9)
    _, first, inverse = np.unique(np.round(vertices / scale * 1e6).astype(np.int64), axis=0,
                                  return_index=True, return_inverse=True)
    welded_faces = np.asarray(inverse).reshape(-1)[np.asarray(faces)]
    atlas = xatlas.Atlas()
    atlas.add_mesh(vertices[first].astype(np.float32), welded_faces.astype(np.uint32))
    co = xatlas.ChartOptions()
    po = xatlas.PackOptions()
    po.resolution = int(size)
    po.padding = int(padding)
    po.bilinear = True
    po.blockAlign = False
    atlas.generate(co, po)
    vmapping, new_faces, uv = atlas[0]
    vmapping = first[np.asarray(vmapping, dtype=np.int64)]
    if len(new_faces) != len(faces):
        raise ValueError(f"xatlas returned {len(new_faces)} faces for {len(faces)}")
    uv = np.asarray(uv, dtype=np.float64).copy()
    # xatlas's v runs down the image; trimesh's up.
    uv[:, 1] = 1.0 - uv[:, 1]
    return np.asarray(vmapping, dtype=np.int64), np.asarray(new_faces, dtype=np.int64), uv


def raster_faces(corners_px: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For every texel of a size x size image: the face it lies on and its barycentric
    coordinates there. corners_px is (F, 3, 2) texel coordinates (x right, y down).
    Texels no face covers (the padding between charts, the unused corners) take the
    face of the nearest covered texel, with their barycentrics clamped onto that face,
    so they repeat its edge. Returns (face (S, S) int64, bary (S, S, 3) float64,
    covered (S, S) bool)."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import distance_transform_edt

    ids = Image.new("I", (size, size), -1)
    draw = ImageDraw.Draw(ids)
    for f, tri in enumerate(np.asarray(corners_px, dtype=np.float64)):
        draw.polygon([tuple(p) for p in tri], fill=int(f))
    face = np.asarray(ids, dtype=np.int64)
    covered = face >= 0
    if not covered.any():
        raise ValueError("no face covers a texel")
    if not covered.all():
        _, (ri, ci) = distance_transform_edt(~covered, return_indices=True)
        face = face[ri, ci]

    yy, xx = np.mgrid[0:size, 0:size]
    p = np.stack([xx + 0.5, yy + 0.5], axis=-1).astype(np.float64)
    tri = np.asarray(corners_px, dtype=np.float64)[face]           # (S, S, 3, 2)
    a, b, c = tri[..., 0, :], tri[..., 1, :], tri[..., 2, :]
    v0, v1, v2 = b - a, c - a, p - a
    d00 = (v0 * v0).sum(-1); d01 = (v0 * v1).sum(-1); d11 = (v1 * v1).sum(-1)
    d20 = (v2 * v0).sum(-1); d21 = (v2 * v1).sum(-1)
    den = d00 * d11 - d01 * d01
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    bary = np.stack([1.0 - w1 - w2, w1, w2], axis=-1)
    # Onto the face: a texel just past an edge (or in the padding) repeats the edge.
    bary = np.clip(bary, 0.0, None)
    bary /= np.maximum(bary.sum(-1, keepdims=True), 1e-12)
    return face, bary, covered


def sample_bilinear(image: np.ndarray, uv: np.ndarray, wrap: bool = False) -> np.ndarray:
    """image (H, W, C) float at uv (N, 2) with v up; bilinear, clamped (or wrapped)."""
    h, w = image.shape[:2]
    u, v = uv[:, 0], 1.0 - uv[:, 1]
    if wrap:
        u, v = np.mod(u, 1.0), np.mod(v, 1.0)
    fx = np.clip(u * w - 0.5, 0.0, w - 1.0)
    fy = np.clip(v * h - 0.5, 0.0, h - 1.0)
    x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    wx, wy = (fx - x0)[:, None], (fy - y0)[:, None]
    return ((image[y0, x0] * (1 - wx) + image[y0, x1] * wx) * (1 - wy)
            + (image[y1, x0] * (1 - wx) + image[y1, x1] * wx) * wy)


def face_tangent_frames(positions: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Per face (F, 3, 3): unit tangent (along +u), bitangent (along +v) and normal,
    for positions (F, 3, 3) and uv (F, 3, 2) with v up (glTF's tangent space after
    the flip glTF applies to v)."""
    e1, e2 = positions[:, 1] - positions[:, 0], positions[:, 2] - positions[:, 0]
    d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    r = np.where(np.abs(r) < 1e-12, 1e-12, r)
    t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    b = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / r[:, None]
    n = np.cross(e1, e2)
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)  # noqa: E731
    return np.stack([unit(t), unit(b), unit(n)], axis=1)


def dark_tail_curve(texture_luma: np.ndarray, reference_luma: np.ndarray, top_quantile: float = 0.5):
    """A monotone luminance map that lifts (never lowers) the texture's darker half to
    the reference's: the quantiles below top_quantile are matched, the median and up
    kept. Returns (xs, ys) for np.interp, or None when nothing would be lifted."""
    qs = np.linspace(0.0, top_quantile, 26)[1:]
    tq = np.quantile(texture_luma, qs)
    rq = np.quantile(reference_luma, qs)
    target = np.maximum(tq, np.minimum(rq, tq[-1]))
    if float((target - tq).max()) < 2.0:
        return None
    xs = np.concatenate([[0.0], tq, [255.0]])
    ys = np.concatenate([[min(float(target[0]), float(rq[0]))], target, [255.0]])
    ys[0] = max(ys[0], 0.0)
    xs, keep = np.unique(xs, return_index=True)
    ys = np.maximum.accumulate(ys[keep])
    return xs, ys
