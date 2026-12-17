"""Helpers the model's code may use (import kit). Blender frame: metres, Z up.

box(name, size, at, mat, rot=(0,0,0), bevel=0)     a box, size (x,y,z), centred at `at`; rot in radians
cyl(name, r, h, at, mat, r2=None, seg=16, rot=(0,0,0))   a cylinder or cone, centred at `at`, along z
tube(name, points, r, mat, seg=8, closed=False, radii=None)   a round bar along a polyline
lathe(name, profile, at, mat, seg=24)              [(radius, z), ..] turned round z
loft(name, sections, mat, closed=True, caps=True)  quads between rings of 3D points (all the same count)
mesh(name, verts, faces, mat, uvs=None, smooth=False)   uvs: one (u,v) per vertex, or {face: [(u,v), ..]}
quads(name, quads, mat, uv=((0,0),(1,0),(1,1),(0,1)))   many 4-corner cards in one mesh (leaves, panels)
repeat(obj, matrices_or_offsets)                   copies of a mesh joined into one object
join(name, objs)                                   one object out of several (materials kept)
uv_box(obj, metres)                                box-projected UVs, one texture repeat per `metres`
image(name, array, data=False)                     HxWx3 or HxWx4 floats 0..1, row 0 at the top; data=True for normal/roughness
normal_from_height(h, strength=1.0)                a tangent-space normal map array from a height array
photo()                                            the photograph's crop as an HxWx3 array (row 0 at the top)
noise(h, w, cells, seed=0, octaves=4)              tiling fractal noise 0..1
material(name, color=(r,g,b), rough=.6, metal=0, image=None, normal=None, rough_image=None,
         cutout=False, foliage=False, two_sided=False, emit=None)
                                                   color is sRGB 0..1; cutout uses the image's alpha
"""
import math

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector


def _link(o, mat=None):
    bpy.context.scene.collection.objects.link(o)
    if mat is not None:
        o.data.materials.append(mat)
    return o


def mesh(name, verts, faces, mat=None, uvs=None, smooth=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces])
    if uvs is not None:
        lay = me.uv_layers.new(name="UVMap")
        for p in me.polygons:
            for k, li in enumerate(p.loop_indices):
                lay.data[li].uv = uvs[p.index][k] if isinstance(uvs, dict) else uvs[me.loops[li].vertex_index]
    me.validate()
    me.update()
    if smooth:
        me.polygons.foreach_set("use_smooth", [True] * len(me.polygons))
    return _link(bpy.data.objects.new(name, me), mat)


def _place(o, at, rot):
    o.data.transform(Matrix.Translation(Vector(at)) @ Euler(rot).to_matrix().to_4x4())
    return o


def box(name, size, at=(0, 0, 0), mat=None, rot=(0, 0, 0), bevel=0.0):
    x, y, z = (s / 2 for s in size)
    v = [(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z), (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    o = mesh(name, v, f, mat)
    if bevel > 0:
        import bmesh
        bm = bmesh.new(); bm.from_mesh(o.data)
        bmesh.ops.bevel(bm, geom=list(bm.edges), offset=min(bevel, 0.49 * min(size)), segments=1, affect='EDGES')
        bm.to_mesh(o.data); bm.free()
    uv_box(o, 1.0)
    return _place(o, at, rot)


def lathe(name, profile, at=(0, 0, 0), mat=None, seg=24, rot=(0, 0, 0)):
    v, f, uv = [], [], {}
    n = len(profile)
    for r, z in profile:
        for k in range(seg):
            a = 2 * math.pi * k / seg
            v.append((r * math.cos(a), r * math.sin(a), z))
    for i in range(n - 1):
        for k in range(seg):
            q = (k + 1) % seg
            uv[len(f)] = [(k / seg, i / (n - 1)), ((k + 1) / seg, i / (n - 1)), ((k + 1) / seg, (i + 1) / (n - 1)), (k / seg, (i + 1) / (n - 1))]
            f.append((i * seg + k, i * seg + q, (i + 1) * seg + q, (i + 1) * seg + k))
    for i, flip in ((0, True), (n - 1, False)):
        if profile[i][0] > 1e-6:
            ring = [i * seg + k for k in range(seg)]
            uv[len(f)] = [(0.5, 0.5)] * seg
            f.append(tuple(reversed(ring)) if flip else tuple(ring))
    o = mesh(name, v, f, mat, uv, smooth=False)
    o.data.set_sharp_from_angle(angle=math.radians(40))
    o.data.polygons.foreach_set("use_smooth", [True] * len(o.data.polygons))
    return _place(o, at, rot)


def cyl(name, r, h, at=(0, 0, 0), mat=None, r2=None, seg=16, rot=(0, 0, 0)):
    return lathe(name, [(r, -h / 2), (r if r2 is None else r2, h / 2)], at, mat, seg, rot)


def loft(name, sections, mat=None, closed=True, caps=True, smooth=False):
    n = len(sections[0])
    v = [p for s in sections for p in s]
    f, uv = [], {}
    m = len(sections)
    for i in range(m - 1):
        for k in range(n if closed else n - 1):
            q = (k + 1) % n
            uv[len(f)] = [(i / (m - 1), k / n), (i / (m - 1), (k + 1) / n), ((i + 1) / (m - 1), (k + 1) / n), ((i + 1) / (m - 1), k / n)]
            f.append((i * n + k, i * n + q, (i + 1) * n + q, (i + 1) * n + k))
    if caps and closed:
        for ring in (list(range(n)), [(m - 1) * n + k for k in reversed(range(n))]):
            uv[len(f)] = [(0.5, 0.5)] * n
            f.append(tuple(ring))
    o = mesh(name, v, f, mat, uv, smooth)
    import bmesh
    bm = bmesh.new(); bm.from_mesh(o.data)
    bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
    bm.to_mesh(o.data); bm.free()
    if smooth:
        o.data.set_sharp_from_angle(angle=math.radians(40))
    return o


def tube(name, points, r, mat=None, seg=8, closed=False, radii=None):
    P = [Vector(p) for p in points]
    n = len(P)
    secs = []
    up = None
    for i, p in enumerate(P):
        a = P[(i - 1) % n] if closed or i > 0 else p
        b = P[(i + 1) % n] if closed or i < n - 1 else p
        t = (b - a).normalized() if (b - a).length > 1e-9 else Vector((0, 0, 1))
        if up is None:
            up = Vector((0, 0, 1)) if abs(t.z) < 0.9 else Vector((1, 0, 0))
        s = t.cross(up)
        s = s.normalized() if s.length > 1e-6 else t.orthogonal().normalized()
        up = s.cross(t).normalized()
        rr = radii[i] if radii is not None else r
        secs.append([p + (s * math.cos(2 * math.pi * k / seg) + up * math.sin(2 * math.pi * k / seg)) * rr for k in range(seg)])
    if closed:
        secs.append(secs[0])
    return loft(name, secs, mat, closed=True, caps=not closed, smooth=seg > 4)


def quads(name, quads, mat=None, uv=((0, 0), (1, 0), (1, 1), (0, 1))):
    v, f, u = [], [], {}
    for i, q in enumerate(quads):
        v += list(q)
        f.append((4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3))
        u[i] = uv
    return mesh(name, v, f, mat, u)


def join(name, objs):
    objs = [o for o in objs if o is not None]
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    if len(objs) > 1:
        bpy.ops.object.join()
    o = bpy.context.view_layer.objects.active
    o.name = name
    o.data.name = name
    return o


def repeat(obj, places):
    copies = []
    for p in places:
        c = obj.copy(); c.data = obj.data.copy()
        bpy.context.scene.collection.objects.link(c)
        c.data.transform(p if isinstance(p, Matrix) else Matrix.Translation(Vector(p)))
        copies.append(c)
    name = obj.name
    bpy.data.objects.remove(obj)
    return join(name, copies)


def uv_box(obj, metres=1.0):
    me = obj.data
    lay = me.uv_layers.active or me.uv_layers.new(name="UVMap")
    for p in me.polygons:
        n = p.normal
        ax = max(range(3), key=lambda k: abs(n[k]))
        a, b = ((1, 2), (0, 2), (0, 1))[ax]
        for li in p.loop_indices:
            c = me.vertices[me.loops[li].vertex_index].co
            lay.data[li].uv = (c[a] / metres, c[b] / metres)
    return obj


def image(name, array, data=False):
    a = np.clip(np.asarray(array, np.float32), 0, 1)
    if a.ndim == 2:
        a = np.repeat(a[..., None], 3, 2)
    h, w = a.shape[:2]
    if max(h, w) > 2048:
        raise ValueError("textures are at most 2048 pixels a side")
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :a.shape[2]] = a
    im = bpy.data.images.new(name, w, h, alpha=True, is_data=data)
    if data:
        im.colorspace_settings.name = "Non-Color"
    im.pixels.foreach_set(rgba[::-1].ravel())
    im.update()
    im.pack()
    return im


def photo():
    im = bpy.data.images.load("/work/photo.png", check_existing=True)
    w, h = im.size
    a = np.empty(w * h * im.channels, np.float32)
    im.pixels.foreach_get(a)
    return a.reshape(h, w, im.channels)[::-1, :, :3].copy()


def normal_from_height(h, strength=1.0):
    h = np.asarray(h, np.float32)
    dx = (np.roll(h, -1, 1) - np.roll(h, 1, 1)) * 0.5 * strength * h.shape[1] / 64
    dy = (np.roll(h, 1, 0) - np.roll(h, -1, 0)) * 0.5 * strength * h.shape[0] / 64
    n = np.stack([-dx, -dy, np.ones_like(h)], -1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True) * 0.5 + 0.5


def noise(h, w, cells=8, seed=0, octaves=4):
    r = np.random.default_rng(seed)
    out, amp, tot = np.zeros((h, w), np.float32), 1.0, 0.0
    for o in range(octaves):
        c = int(cells * 2 ** o)
        if c > min(h, w):
            break
        g = r.random((c, c)).astype(np.float32)
        y, x = np.arange(h) * c / h, np.arange(w) * c / w
        y0, x0 = y.astype(int), x.astype(int)
        ty, tx = (y - y0)[:, None], (x - x0)[None]
        ty, tx = ty * ty * (3 - 2 * ty), tx * tx * (3 - 2 * tx)
        a, b = g[np.ix_(y0 % c, x0 % c)], g[np.ix_(y0 % c, (x0 + 1) % c)]
        d, e = g[np.ix_((y0 + 1) % c, x0 % c)], g[np.ix_((y0 + 1) % c, (x0 + 1) % c)]
        out += amp * ((a * (1 - tx) + b * tx) * (1 - ty) + (d * (1 - tx) + e * tx) * ty)
        tot += amp
        amp *= 0.5
    return out / tot


def _lin(c):
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c[:3])


def material(name, color=(0.8, 0.8, 0.8), rough=0.6, metal=0.0, image=None, normal=None, rough_image=None,
             cutout=False, foliage=False, two_sided=False, emit=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    b = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs["Base Color"].default_value = (*_lin(color), 1)
    b.inputs["Roughness"].default_value = float(rough)
    b.inputs["Metallic"].default_value = float(metal)
    if emit:
        b.inputs["Emission Color"].default_value = (*_lin(emit), 1)
        b.inputs["Emission Strength"].default_value = 1.0

    def tex(im):
        t = nt.nodes.new("ShaderNodeTexImage"); t.image = im
        return t
    if image is not None:
        t = tex(image)
        nt.links.new(t.outputs["Color"], b.inputs["Base Color"])
        if cutout:
            g = nt.nodes.new("ShaderNodeMath"); g.operation = 'GREATER_THAN'; g.inputs[1].default_value = 0.4
            nt.links.new(t.outputs["Alpha"], g.inputs[0])
            nt.links.new(g.outputs[0], b.inputs["Alpha"])
    if normal is not None:
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nt.links.new(tex(normal).outputs["Color"], nm.inputs["Color"])
        nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    if rough_image is not None:
        s = nt.nodes.new("ShaderNodeSeparateColor")
        nt.links.new(tex(rough_image).outputs["Color"], s.inputs["Color"])
        nt.links.new(s.outputs["Green"], b.inputs["Roughness"])
    m.use_backface_culling = not (cutout or foliage or two_sided)
    if foliage:
        m["foliage"] = True
    return m
