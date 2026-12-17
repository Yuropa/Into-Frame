"""GLB files of modelled objects: from the modeller's frame into a model key's own, and to one texture.

place()   the modeller's file (real metres, its own axes) as the file a scene bundle carries: one mesh in
          the model's local GL frame, node transforms baked in, one primitive a material, textures recoded
single()  the same as a Mesh of one texture, which is what the pipeline's stages and render-scene draw
"""
from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np
from PIL import Image

_CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
LUMA = np.array([0.2126, 0.7152, 0.0722])


def to_linear(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def to_srgb(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - 0.055)


class Part:
    """One primitive: arrays in the file's own frame, node transforms applied."""
    def __init__(self, name, P, N, uv, F, material):
        self.name, self.P, self.N, self.uv, self.F, self.material = name, P, N, uv, F, material


class Reader:
    def __init__(self, path):
        b = Path(path).read_bytes()
        if b[:4] != b"glTF":
            raise ValueError(f"{path}: not a GLB")
        n = struct.unpack("<I", b[12:16])[0]
        self.g, self.bin = json.loads(b[20:20 + n]), b[28 + n:]
        self.parts = []
        g = self.g
        roots = g["scenes"][g.get("scene", 0)]["nodes"] if g.get("scenes") else range(len(g.get("nodes", [])))
        for r in roots:
            self._walk(r, np.eye(4))

    def view(self, i):
        v = self.g["bufferViews"][i]
        o = v.get("byteOffset", 0)
        return self.bin[o:o + v["byteLength"]]

    def accessor(self, i):
        a = self.g["accessors"][i]
        v = self.g["bufferViews"][a["bufferView"]]
        dt, nc = np.dtype(_CT[a["componentType"]]).newbyteorder("<"), _NC[a["type"]]
        row = dt.itemsize * nc
        stride = v.get("byteStride") or row
        raw = np.frombuffer(self.view(a["bufferView"]), np.uint8)[a.get("byteOffset", 0):]
        raw = raw[:(a["count"] - 1) * stride + row]
        out = raw.reshape(-1, row) if stride == row else np.stack([raw[k * stride:k * stride + row] for k in range(a["count"])])
        out = np.ascontiguousarray(out).view(dt).reshape(a["count"], nc)
        return out / float(np.iinfo(dt).max) if a.get("normalized") else out

    def _walk(self, i, parent):
        n = self.g["nodes"][i]
        M = np.eye(4)
        if "matrix" in n:
            M = np.array(n["matrix"], float).reshape(4, 4).T
        else:
            x, y, z, w = n.get("rotation", (0, 0, 0, 1))
            R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                          [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                          [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
            M[:3, :3] = R * np.array(n.get("scale", (1, 1, 1)), float)
            M[:3, 3] = n.get("translation", (0, 0, 0))
        M = parent @ M
        if "mesh" in n:
            for p in self.g["meshes"][n["mesh"]]["primitives"]:
                if p.get("mode", 4) != 4:
                    continue
                at = p["attributes"]
                P = self.accessor(at["POSITION"]).astype(float)
                F = self.accessor(p["indices"]).astype(np.int64).reshape(-1, 3) if "indices" in p else np.arange(len(P)).reshape(-1, 3)
                N = self.accessor(at["NORMAL"]).astype(float) if "NORMAL" in at else None
                uv = self.accessor(at["TEXCOORD_0"]).astype(float) if "TEXCOORD_0" in at else None
                part = Part(n.get("name", ""), P, N, uv, F, p.get("material"))
                _move(part, M)
                self.parts.append(part)
        for c in n.get("children", []):
            self._walk(c, M)

    def image(self, texture: int) -> Image.Image:
        i = self.g["images"][self.g["textures"][texture]["source"]]
        return Image.open(io.BytesIO(self.view(i["bufferView"])))

    @property
    def triangles(self):
        return int(sum(len(p.F) for p in self.parts))

    def bounds(self):
        P = np.concatenate([p.P[np.unique(p.F)] for p in self.parts])
        return P.min(0), P.max(0)


def _move(part: Part, M):
    part.P = part.P @ M[:3, :3].T + M[:3, 3]
    if part.N is None:
        n = np.zeros_like(part.P)
        t = part.P[part.F]
        fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        for k in range(3):
            np.add.at(n, part.F[:, k], fn)
        part.N = n
    else:
        part.N = part.N @ np.linalg.inv(M[:3, :3])
    part.N = part.N / np.maximum(np.linalg.norm(part.N, axis=1, keepdims=True), 1e-12)
    if np.linalg.det(M[:3, :3]) < 0:
        part.F = part.F[:, ::-1]


def _cut(m: dict) -> bool:
    return m.get("alphaMode", "OPAQUE") != "OPAQUE"


def is_leaf(m: dict) -> bool:
    return bool((m.get("extras") or {}).get("foliage"))


def mean_colour(r: Reader, leaves: bool = True):
    """Mean linear base colour of the cut-out (leaf) materials, or of all; None without any."""
    cols = []
    for m in r.g.get("materials", []):
        if leaves and not (_cut(m) or is_leaf(m)):
            continue
        pbr = m.get("pbrMetallicRoughness") or {}
        f = np.array(pbr.get("baseColorFactor", [1] * 4)[:3], float)
        if "baseColorTexture" in pbr:
            im = r.image(pbr["baseColorTexture"]["index"]).convert("RGBA")
            im.thumbnail((256, 256))
            a = np.asarray(im, float) / 255
            k = a[..., 3] > 0.5
            if k.any():
                cols.append(to_linear(a[k][:, :3]).mean(0) * f)
        else:
            cols.append(f)
    return np.mean(cols, 0) if cols else None


# Mean linear luminance a real surface can have in daylight, and how little of its strongest colour the weakest
# can be: no iron is blacker than soot, no leaf is pure green. (leaves, the rest of a plant, everything else)
REAL = {"leaf": (0.03, 0.085, 0.28), "bark": (0.04, 0.15, 0.4), "any": (0.035, 0.7, 0.07)}


def real_colour(c, kind: str) -> tuple[float, float]:
    """(share to mix toward grey, factor) that bring a material's mean linear colour within REAL."""
    lo, hi, least = REAL[kind]
    c = np.asarray(c, float)
    y, t = float(c @ LUMA), 0.0
    if c.min() < least * c.max():                         # min + t (y - min) = least (max + t (y - max))
        t = float((least * c.max() - c.min()) / max((y - c.min()) + least * (c.max() - y), 1e-9))
    c = c + t * (y - c)
    k = float(np.clip(y, lo, hi)) / max(y, 1e-6)
    if c.min() < 0.4 * c.max():                           # a strong colour is never a bright one
        k = min(k, 0.5 / max(c.max(), 1e-6))
    return min(max(t, 0.0), 1.0), k


def open_sky(r: Reader, rays: int = 96) -> list[np.ndarray]:
    """Per part, how much of an even sky each vertex sees past the rest of the model (0..1), the ground giving
    back some light: what a viewer whose shade is one flat ambient light cannot show by itself."""
    import open3d as o3d
    scene, leaf = o3d.t.geometry.RaycastingScene(nthreads=8), []
    mats = r.g.get("materials") or [{}]
    for p in r.parts:
        scene.add_triangles(o3d.core.Tensor(p.P.astype(np.float32)), o3d.core.Tensor(p.F.astype(np.uint32)))
        leaf.append(is_leaf(mats[p.material or 0]) or _cut(mats[p.material or 0]))
    leaf = np.array(leaf)
    lo, hi = r.bounds()
    near = 0.002 * float(np.linalg.norm(hi - lo))
    i = np.arange(rays) + 0.5
    z, a = np.sqrt(1 - i / rays), np.pi * (1 + 5 ** 0.5) * i
    local = np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], 1)      # cosine weighted about +z
    out = []
    for p, soft in zip(r.parts, leaf):
        # From each corner of each face, a little inside it (corners are often buried in a neighbour), about the
        # face's own normal; a leaf card's about the crown's. A vertex has the mean of its corners.
        tri = p.P[p.F]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n = np.repeat((n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12))[:, None], 3, 1)
        n = (p.N[p.F] if soft else np.where((n * p.N[p.F]).sum(-1, keepdims=True) < 0, -n, n)).reshape(-1, 3)
        at = (0.65 * tri + 0.35 * tri.mean(1, keepdims=True)).reshape(-1, 3)
        t = np.cross(n, np.where(np.abs(n[:, :1]) > 0.9, [[0, 1.0, 0]], [[1.0, 0, 0]]))
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        d = local[None, :, :1] * t[:, None] + local[None, :, 1:2] * np.cross(n, t)[:, None] + local[None, :, 2:] * n[:, None]
        q = np.concatenate([np.repeat((at + near * n)[:, None], rays, 1), d], -1).astype(np.float32)
        g = scene.cast_rays(o3d.core.Tensor(q))["geometry_ids"].numpy()
        free = g == o3d.t.geometry.RaycastingScene.INVALID_ID
        light = np.where(free, np.where(d[..., 1] > 0, 1.0, 0.55), np.where(leaf[np.where(free, 0, g)], 0.4, 0.2)).mean(1)
        m = np.bincount(p.F.ravel(), minlength=len(p.P))
        out.append(np.clip(np.bincount(p.F.ravel(), light, len(p.P)) / np.maximum(m, 1), 0.3, 1.0))
    return out


def place(src, M, dst, max_texture: int = 1024, leaf_scale: float = 1.0, name: str = "model", plant: bool = False, shade: bool = True) -> dict:
    """`src` moved by M (4x4, GL axes) and written to `dst`, its colours held to REAL and, with `shade`, open_sky() as COLOR_0; {"triangles", "min", "max", "bytes"}."""
    from scipy.ndimage import distance_transform_edt
    r = Reader(src)
    out, data = {"asset": {"version": "2.0", "generator": "Into Frame object modelling"}, "scene": 0, "scenes": [{"nodes": [0]}],
                 "nodes": [{"mesh": 0, "name": name}], "meshes": [{"name": name, "primitives": []}], "materials": [], "textures": [],
                 "images": [], "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 10497, "wrapT": 10497}],
                 "accessors": [], "bufferViews": []}, bytearray()

    def view(b, target=None):
        data.extend(b"\0" * (-len(data) % 4))
        out["bufferViews"].append(dict(buffer=0, byteOffset=len(data), byteLength=len(b), **({"target": target} if target else {})))
        data.extend(b)
        return len(out["bufferViews"]) - 1

    def accessor(a, kind, target, span=False):
        a = np.ascontiguousarray(a)
        rec = {"bufferView": view(a.tobytes(), target), "componentType": {"f": 5126, "I": 5125, "B": 5121}[a.dtype.char], "count": len(a), "type": kind}
        if span:
            rec.update(min=[float(v) for v in a.min(0)], max=[float(v) for v in a.max(0)])
        if a.dtype == np.uint8:
            rec["normalized"] = True
        out["accessors"].append(rec)
        return len(out["accessors"]) - 1
    textures = {}

    def texture(index, cut, colour=None):
        key = (index, cut, str(colour))
        if key not in textures:
            im = r.image(index)
            if max(im.size) > max_texture:
                s = max_texture / max(im.size)
                im = im.convert("RGBA" if cut else "RGB").resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
            if colour is not None:                        # the factor baked in, then toward grey and to a real brightness
                a = np.asarray(im.convert("RGBA")).copy()
                f, t, k = colour
                c = to_linear(a[..., :3] / 255.0) * f
                c = (c + t * ((c @ LUMA)[..., None] - c)) * k
                a[..., :3] = np.round(255 * to_srgb(c))
                im = Image.fromarray(a, "RGBA")
            b = io.BytesIO()
            if cut:
                a = np.asarray(im.convert("RGBA")).copy()
                solid = a[..., 3] > 100
                if solid.any() and not solid.all():       # colour carried out under the cut texels: no dark rims in the mips
                    iy, ix = distance_transform_edt(~solid, return_distances=False, return_indices=True)
                    a[..., :3] = a[iy, ix, :3]
                Image.fromarray(a, "RGBA").save(b, "PNG", optimize=True)
            else:
                im.convert("RGB").save(b, "JPEG", quality=90, subsampling=0)
            out["images"].append({"bufferView": view(b.getvalue()), "mimeType": "image/png" if cut else "image/jpeg"})
            out["textures"].append({"source": len(out["images"]) - 1, "sampler": 0})
            textures[key] = len(out["textures"]) - 1
        return textures[key]
    groups: dict = {}
    for p, v in zip(r.parts, open_sky(r) if shade else [None] * len(r.parts)):
        p.sky = v
        groups.setdefault((p.material, p.uv is not None), []).append(p)
    for (mi, has_uv), ps in groups.items():
        m = r.g["materials"][mi] if mi is not None else {}
        pbr, cut = m.get("pbrMetallicRoughness") or {}, _cut(m)
        f = [float(v) for v in pbr.get("baseColorFactor", [1, 1, 1, 1])]
        textured, colour = has_uv and "baseColorTexture" in pbr, None
        mean = np.array(f[:3])
        if textured:
            im = r.image(pbr["baseColorTexture"]["index"]).convert("RGBA")
            im.thumbnail((256, 256))
            a = np.asarray(im, float) / 255
            solid = a[..., 3] > 0.5 if cut else np.ones(a.shape[:2], bool)
            mean = to_linear(a[solid][:, :3]).mean(0) * mean if solid.any() else mean
        if not any(m.get("emissiveFactor", [0])):
            leaf = plant and (cut or is_leaf(m))
            s = leaf_scale if leaf else 1.0
            t, k = real_colour(mean * s, "leaf" if leaf else "bark" if plant else "any")
            if leaf and shade:                            # matched as a whole crown, its shaded inside counted
                k = k / max(float(np.mean(np.concatenate([p.sky for p in ps]))), 0.6)
            if textured:
                colour, f = (np.array(f[:3]) * s, t, k), [1.0, 1.0, 1.0, f[3]]
            else:
                c = mean * s
                f = [round(float(v), 5) for v in (c + t * (c @ LUMA - c)) * k] + [f[3]]
        mat = {"name": m.get("name", f"m{mi}"), "doubleSided": bool(m.get("doubleSided", False)),
               "pbrMetallicRoughness": {"baseColorFactor": f, "metallicFactor": float(pbr.get("metallicFactor", 1.0)),
                                        "roughnessFactor": float(pbr.get("roughnessFactor", 1.0))}}
        if textured:
            mat["pbrMetallicRoughness"]["baseColorTexture"] = {"index": texture(pbr["baseColorTexture"]["index"], cut, colour)}
        if has_uv and "metallicRoughnessTexture" in pbr:
            mat["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": texture(pbr["metallicRoughnessTexture"]["index"], False)}
        if has_uv and "normalTexture" in m:
            mat["normalTexture"] = {"index": texture(m["normalTexture"]["index"], False), "scale": float(m["normalTexture"].get("scale", 1.0))}
        if any(m.get("emissiveFactor", [0])):
            mat["emissiveFactor"] = m["emissiveFactor"]
        if cut:
            mat.update(alphaMode="MASK", alphaCutoff=float(m.get("alphaCutoff", 0.5)))
        if is_leaf(m):
            mat["extras"] = {"foliage": True}
        out["materials"].append(mat)
        P, N, U, F, at = [], [], [], [], 0
        for p in ps:
            _move(p, M)
            P.append(p.P); N.append(p.N); F.append(p.F + at); at += len(p.P)
            if has_uv:
                U.append(p.uv)
        attr = {"POSITION": accessor(np.concatenate(P).astype(np.float32), "VEC3", 34962, True),
                "NORMAL": accessor(np.concatenate(N).astype(np.float32), "VEC3", 34962)}
        if shade:
            v = np.round(255 * np.concatenate([p.sky for p in ps])).astype(np.uint8)
            attr["COLOR_0"] = accessor(np.stack([v, v, v, np.full_like(v, 255)], 1), "VEC4", 34962)
        if has_uv:
            attr["TEXCOORD_0"] = accessor(np.concatenate(U).astype(np.float32), "VEC2", 34962)
        out["meshes"][0]["primitives"].append({"attributes": attr, "material": len(out["materials"]) - 1, "mode": 4,
                                               "indices": accessor(np.concatenate(F).astype(np.uint32).ravel(), "SCALAR", 34963)})
    data.extend(b"\0" * (-len(data) % 4))
    out["buffers"] = [{"byteLength": len(data)}]
    if not out["textures"]:
        for k in ("textures", "images", "samplers"):
            del out[k]
    js = json.dumps(out, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    Path(dst).write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(data)) + struct.pack("<I4s", len(js), b"JSON") + js
                          + struct.pack("<I4s", len(data), b"BIN\0") + bytes(data))
    lo, hi = r.bounds()
    return {"triangles": r.triangles, "min": lo.round(4).tolist(), "max": hi.round(4).tolist(), "bytes": Path(dst).stat().st_size}


def single(path, size: int = 2048):
    """A placed GLB as a pipeline Mesh (server frame) with all its materials in one texture. A tiled
    material's repeats are laid out as far as its triangles need them, at what resolution is left."""
    import trimesh
    from scene.mesh import Mesh
    r = Reader(path)
    mats = r.g.get("materials") or [{}]
    parts = [p for p in r.parts if len(p.F)]
    tex = [p for p in parts if p.uv is not None and "baseColorTexture" in (mats[p.material or 0].get("pbrMetallicRoughness") or {})]
    k = max(int(np.ceil(np.sqrt(len(tex)))), 1)
    strip = 16 * int(np.ceil(max(len(parts) - len(tex), 1) * 16 / size))
    cell, pad = (size - strip) // k, 4
    sheet = np.zeros((size, size, 4), np.uint8); sheet[..., 3] = 255
    P, N, U, F, at, nt, nc, cut = [], [], [], [], 0, 0, 0, False
    for p in parts:
        m = mats[p.material or 0]
        pbr = m.get("pbrMetallicRoughness") or {}
        f = np.array(pbr.get("baseColorFactor", [1] * 4)[:3], float)
        idx = p.F.ravel()
        V, W = p.P[idx], p.N[idx]
        if any(p is t for t in tex):
            uv = p.uv[idx].reshape(-1, 3, 2)
            uv = uv - np.floor(uv.min(1, keepdims=True) + 1e-6)          # each triangle to the first repeat
            rep = np.clip(np.ceil(uv.max((0, 1)) - 1e-4), 1, 8).astype(int)
            uv = np.clip(uv / rep, 0, 1).reshape(-1, 2)
            im = r.image(pbr["baseColorTexture"]["index"]).convert("RGBA")
            w = cell - 2 * pad
            one = im.resize((max(1, w // rep[0]), max(1, w // rep[1])), Image.LANCZOS)
            a = np.tile(np.asarray(one), (rep[1], rep[0], 1))
            a = np.asarray(Image.fromarray(a).resize((w, w), Image.BILINEAR)).copy()
            a[..., :3] = np.round(255 * to_srgb(to_linear(a[..., :3] / 255.0) * f))
            if _cut(m):
                cut = True
                a[..., 3] = np.where(a[..., 3] >= 255 * float(m.get("alphaCutoff", 0.5)), 255, 0)
            else:
                a[..., 3] = 255
            y, x = (nt // k) * cell, (nt % k) * cell
            sheet[y:y + cell, x:x + cell] = np.pad(a, ((pad, cell - w - pad),) * 2 + ((0, 0),), mode="edge")
            uv = (np.array([x + pad, y + pad]) + uv * w) / size
            nt += 1
        else:
            y, x = size - strip + 16 * (nc // (size // 16)), 16 * (nc % (size // 16))
            sheet[y:y + 16, x:x + 16] = [*np.round(255 * to_srgb(f)).astype(int), 255]
            uv = np.tile([(x + 8) / size, (y + 8) / size], (len(V), 1))
            nc += 1
        P.append(V); N.append(W); U.append(uv)
        F.append(np.arange(len(V)).reshape(-1, 3) + at); at += len(V)
    P, N, U, F = (np.concatenate(x) for x in (P, N, U, F))
    S = np.array([-1.0, 1.0, 1.0])
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.fromarray(sheet if cut else sheet[..., :3]), metallicFactor=0.0,
                                              roughnessFactor=0.8, doubleSided=True, alphaMode="MASK" if cut else "OPAQUE",
                                              **({"alphaCutoff": 0.5} if cut else {}))
    tm = trimesh.Trimesh(P * S, F[:, ::-1], vertex_normals=N * S, process=False,
                         visual=trimesh.visual.TextureVisuals(uv=np.c_[U[:, 0], 1 - U[:, 1]], material=mat))
    return Mesh(tm)


def old_model(mesh, M, dst):
    """A pipeline Mesh (server frame) moved by M (its GL frame to another GL frame) and written to `dst`."""
    import trimesh
    tm = mesh.mesh.copy()
    S = np.diag([-1.0, 1.0, 1.0, 1.0])
    T = np.asarray(M) @ S
    tm.vertices = np.asarray(tm.vertices) @ T[:3, :3].T + T[:3, 3]
    if np.linalg.det(T[:3, :3]) < 0:
        tm.faces = np.asarray(tm.faces)[:, ::-1]
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    trimesh.Scene({"old": tm}).export(str(dst))


def bundled(src, dst, gain, common: float = 1.0) -> None:
    """A placed GLB with the scene's gain on every base colour, as the bundle carries it. A colour gain measured on a
    plant's leaves is theirs alone: where a file has cut-out leaves, its solid parts (the bark) take the `common` one."""
    b = Path(src).read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    g, rest = json.loads(b[20:20 + n]), b[20 + n:]
    k = [float(v) for v in gain] if isinstance(gain, (list, tuple)) else [float(gain)] * 3
    leaves = [bool((m.get("extras") or {}).get("foliage")) for m in g.get("materials", [])]
    tinted, k_leaf = any(leaves) and max(k) > 1.01 * min(k), k
    for leaf, m in zip(leaves, g.get("materials", [])):
        k = k_leaf if leaf or not tinted else [float(common)] * 3
        pbr = m.setdefault("pbrMetallicRoughness", {})
        f = pbr.get("baseColorFactor", [1, 1, 1, 1])
        pbr["baseColorFactor"] = [round(f[i] * k[i], 5) for i in range(3)] + [f[3]]
    js = json.dumps(g, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    Path(dst).write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(js) + len(rest)) + struct.pack("<I4s", len(js), b"JSON") + js + rest)
