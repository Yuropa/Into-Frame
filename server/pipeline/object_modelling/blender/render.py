"""Inside the sandbox: render a GLB (not the .blend: what is seen is what was exported).

    blender --python render.py -- /work/views.json
views.json: {"glb", "views": [{"name", "out", "from", "to", "fov_deg", "size"}], "sun": [x, y, z]
toward the sun, "ground": z or null, "ground_color", "samples"} in Blender's frame. CPU Cycles."""
import json
import math
import sys

import bpy
from mathutils import Vector

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=spec["glb"])
sc = bpy.context.scene
sc.render.engine = 'CYCLES'
sc.cycles.device = 'CPU'
sc.cycles.samples = int(spec.get("samples", 24))
sc.cycles.use_denoising = True
sc.cycles.max_bounces = 4
sc.cycles.transparent_max_bounces = 24
sc.view_settings.view_transform = 'Standard'
w = bpy.data.worlds.new("w"); sc.world = w
w.use_nodes = True
bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND')
bg.inputs[0].default_value = (0.50, 0.66, 0.90, 1)
bg.inputs[1].default_value = 0.75
sun = bpy.data.lights.new("sun", 'SUN'); sun.energy = 3.4; sun.angle = 0.01; sun.color = (1, 0.95, 0.87)
so = bpy.data.objects.new("sun", sun); sc.collection.objects.link(so)
so.rotation_euler = Vector(spec.get("sun") or (0.5, -0.5, 0.8)).to_track_quat('Z', 'Y').to_euler()
if spec.get("ground") is not None:
    z = float(spec["ground"])
    me = bpy.data.meshes.new("ground")
    me.from_pydata([(-400, -400, z), (400, -400, z), (400, 400, z), (-400, 400, z)], [], [(0, 1, 2, 3)])
    m = bpy.data.materials.new("ground"); m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    b.inputs["Base Color"].default_value = (*spec.get("ground_color", (0.3, 0.3, 0.3)), 1)
    b.inputs["Roughness"].default_value = 0.5
    me.materials.append(m)
    sc.collection.objects.link(bpy.data.objects.new("ground", me))
cam = bpy.data.cameras.new("cam"); co = bpy.data.objects.new("cam", cam); sc.collection.objects.link(co); sc.camera = co
cam.clip_end = 2000
for v in spec["views"]:
    a, b = Vector(v["from"]), Vector(v["to"])
    co.location = a
    co.rotation_euler = (b - a).to_track_quat('-Z', 'Y').to_euler()
    cam.sensor_fit = 'HORIZONTAL'
    cam.angle = math.radians(v["fov_deg"])
    sc.render.resolution_x, sc.render.resolution_y = v["size"]
    sc.render.filepath = v["out"]
    bpy.ops.render.render(write_still=True)
print("RENDER-OK")
