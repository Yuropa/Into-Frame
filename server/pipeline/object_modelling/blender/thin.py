"""Inside the sandbox: a far version of a model, for copies seen small.

    blender --python thin.py -- in.glb out.glb ratio cut.json
cut.json: the names of the materials that are cut out (alpha-masked).
Solid parts are decimated to `ratio` of their faces (collapse, UVs kept). Cut-out cards (alpha-masked materials:
leaves, railings' openwork) are thinned instead: a share of the islands is dropped and the rest grown about their own
middle, so that the outline and the cover stay. Textures at half their size."""
import json
import random
import sys

import bmesh
import bpy
from mathutils import Vector

src, dst, ratio, names = sys.argv[sys.argv.index("--") + 1:][:4]
ratio, names = float(ratio), set(json.load(open(names)))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=src)
rng = random.Random(7)
for ob in [o for o in bpy.context.scene.objects if o.type == 'MESH']:
    me = ob.data
    cut = {i for i, m in enumerate(me.materials) if m is not None and m.name in names}
    bm = bmesh.new()
    bm.from_mesh(me)
    bm.faces.ensure_lookup_table()
    seen, islands = set(), []
    for f in bm.faces:                                       # islands of cut-out faces: one card or one twig each
        if f.index in seen or f.material_index not in cut:
            continue
        stack, isl = [f], []
        seen.add(f.index)
        while stack:
            g = stack.pop()
            isl.append(g)
            for e in g.edges:
                for h in e.link_faces:
                    if h.index not in seen and h.material_index in cut:
                        seen.add(h.index)
                        stack.append(h)
        islands.append(isl)
    keep = max(ratio, 0.2)
    drop = []
    for isl in islands:
        if rng.random() > keep:
            drop += isl
        else:
            vs = list({v for g in isl for v in g.verts})
            mid = sum((v.co for v in vs), Vector()) / len(vs)
            k = (1.0 / keep) ** 0.5
            for v in vs:
                v.co = mid + (v.co - mid) * k
    bmesh.ops.delete(bm, geom=drop, context='FACES')
    bm.to_mesh(me)
    bm.free()
    solid = [p for p in me.polygons if p.material_index not in cut]
    if len(solid) > 200 and ratio < 1:
        vg = ob.vertex_groups.new(name="solid")
        vg.add(sorted({v for p in solid for v in p.vertices}), 1.0, 'REPLACE')
        mod = ob.modifiers.new("far", 'DECIMATE')
        mod.decimate_type = 'COLLAPSE'
        n, m = len(me.polygons), len(solid)
        want = max(ratio * m, 200.0)                          # of the solid faces; the cut ones are held by the group
        mod.ratio = min(1.0, (n - m + want) / n)
        mod.vertex_group = "solid"
        mod.use_collapse_triangulate = True
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.modifier_apply(modifier=mod.name)
for im in bpy.data.images:                                   # seen small: half its texture is enough
    w, h = im.size
    if min(w, h) > 256:
        im.scale(w // 2, h // 2)
bpy.ops.export_scene.gltf(filepath=dst, export_format='GLB', export_yup=True, export_extras=True, export_vertex_color='ACTIVE')
