"""Inside the sandbox: run /work/model.py, then export what it made.

Objects named COL_* go to collision.glb, the rest to model.glb; facts.json says what they are.
    blender --python build.py -- [seed]
"""
import json
import sys
import traceback

import bpy

sys.path.insert(0, "/kit")
import kit  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
seed = int(args[0]) if args else 0
bpy.ops.wm.read_factory_settings(use_empty=True)
src = open("/work/model.py").read()
env = {"__name__": "__main__", "__file__": "/work/model.py", "kit": kit, "bpy": bpy, "SEED": seed}
try:
    exec(compile(src, "model.py", "exec"), env)
except BaseException:
    tb = traceback.format_exc().splitlines()
    print("MODEL-ERROR-BEGIN"); print("\n".join(tb[-14:])); print("MODEL-ERROR-END")
    sys.exit(4)

bpy.context.view_layer.update()
dep = bpy.context.evaluated_depsgraph_get()
vis = [o for o in bpy.data.objects if o.type == 'MESH' and not o.name.startswith("COL_") and o.name in bpy.context.scene.objects]
col = [o for o in bpy.data.objects if o.type == 'MESH' and o.name.startswith("COL_") and o.name in bpy.context.scene.objects]


def bounds(objs):
    lo, hi = [1e9] * 3, [-1e9] * 3
    for o in objs:
        for v in o.evaluated_get(dep).data.vertices:
            w = o.matrix_world @ v.co
            for k in range(3):
                lo[k] = min(lo[k], w[k]); hi[k] = max(hi[k], w[k])
    return [round(x, 3) for x in lo], [round(x, 3) for x in hi]


def tris(o):
    me = o.evaluated_get(dep).data
    me.calc_loop_triangles()
    return len(me.loop_triangles)


facts = {"parts": {}, "images": [[i.name, *i.size] for i in bpy.data.images if i.users],
         "meta": env.get("META") if isinstance(env.get("META"), dict) else {}}
if not vis:
    print("MODEL-ERROR-BEGIN\nthe code made no mesh objects\nMODEL-ERROR-END")
    sys.exit(4)
for o in vis:
    lo, hi = bounds([o])
    facts["parts"][o.name] = {"min": lo, "max": hi, "triangles": tris(o),
                              "materials": [m.name for m in o.data.materials if m]}
facts["min"], facts["max"] = bounds(vis)
facts["triangles"] = sum(p["triangles"] for p in facts["parts"].values())
if not col:                       # no collision shapes given: a box round each part
    for o in vis:
        lo, hi = facts["parts"][o.name]["min"], facts["parts"][o.name]["max"]
        col.append(kit.box("COL_" + o.name, [max(hi[k] - lo[k], 0.02) for k in range(3)], [(hi[k] + lo[k]) / 2 for k in range(3)]))
    facts["collision_from_boxes"] = True
facts["collision"] = [o.name for o in col]


def export(objs, path):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.hide_set(False)
        o.select_set(True)
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', use_selection=True, export_apply=True, export_yup=True,
                              export_extras=True, export_animations=False, export_image_format='AUTO')


export(vis, "/work/model.glb")
export(col, "/work/collision.glb")
json.dump(facts, open("/work/facts.json", "w"), indent=1, default=str)
print("BUILD-OK")
