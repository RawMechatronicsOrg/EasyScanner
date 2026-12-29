"""Run inside Blender: the model at its real size on z = 0, textures packed, neutral light, a turntable; .blend and .glb.

  blender --background --factory-startup --python scene.py -- FOLDER
"""

import math
import sys

import bpy
import numpy as np
from mathutils import Vector

out = sys.argv[sys.argv.index("--") + 1]
m = np.load(out + "/work/final.npz")
V, F, uv = m["V"] / 1000, m["F"], np.load(out + "/work/uv.npz")["uv"]
for o in list(bpy.data.objects):
    bpy.data.objects.remove(o)
sc = bpy.context.scene
sc.unit_settings.system, sc.unit_settings.length_unit = "METRIC", "MILLIMETERS"
model, studio = (bpy.data.collections.new(n) for n in ("Model", "Studio"))
for c in (model, studio):
    sc.collection.children.link(c)


def add(name, data, where=studio, at=(0, 0, 0), to=None):
    o = bpy.data.objects.new(name, data)
    where.objects.link(o)
    o.location = at
    if to is not None:
        o.rotation_euler = (Vector(to) - o.location).to_track_quat("-Z", "Y").to_euler()
    return o


def material(name):
    a = bpy.data.materials.new(name)
    a.use_nodes = True
    return a, a.node_tree, a.node_tree.nodes["Principled BSDF"]


def picture(tree, path, space, at):
    n = tree.nodes.new("ShaderNodeTexImage")
    n.image = bpy.data.images.load(path)
    n.image.colorspace_settings.name = space
    n.image.pack()
    n.location = at
    return n


me = bpy.data.meshes.new("Scan")
me.from_pydata(V.tolist(), [], F.tolist())
me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
me.uv_layers.new(name="UVMap").data.foreach_set("uv", uv.reshape(-1))
scan = add("Scan", me, model)
mat, tree, body = material("Scan")
colour = picture(tree, out + "/colour.png", "sRGB", (-900, 300))
body.inputs["Roughness"].default_value = 0.8
body.inputs["Specular IOR Level"].default_value = 0.3
tree.links.new(colour.outputs["Color"], body.inputs["Base Color"])
me.materials.append(mat)

L = float(np.ptp(V, axis=0).max())
top = float(V[:, 2].max())
grey, _, g = material("Studio grey")
g.inputs["Base Color"].default_value, g.inputs["Roughness"].default_value = (0.42, 0.42, 0.42, 1), 0.75
w = 8 * L
line = [(y, 0) for y in np.linspace(-6 * L, 2.8 * L, 12)] + [(2.8 * L + 1.8 * L * math.sin(a), 1.8 * L * (1 - math.cos(a))) for a in np.linspace(0.13, math.pi / 2, 12)] + [(4.6 * L, 7 * L)]
floor = bpy.data.meshes.new("Backdrop")
floor.from_pydata([(x, y, z) for x in (-w, w) for y, z in line], [], [(i, i + len(line), i + len(line) + 1, i + 1) for i in range(len(line) - 1)])
floor.polygons.foreach_set("use_smooth", np.ones(len(floor.polygons), bool))
floor.materials.append(grey)
add("Backdrop", floor, at=(0, 0, -0.0001))
for name, at, size, power in (("Key", (-2.2, -2.3, 3.1), 1.8, 125), ("Fill", (3.1, -1.8, 2.0), 2.6, 46), ("Rim", (0.8, 3.1, 2.8), 1.8, 87)):
    lamp = bpy.data.lights.new(name, "AREA")
    lamp.size, lamp.energy = size * L, power * L * L
    add(name, lamp, at=[v * L for v in at], to=(0, 0, top / 2))
sc.world = bpy.data.worlds.new("World")
sc.world.use_nodes = True
sky = sc.world.node_tree.nodes["Background"].inputs
sky[0].default_value, sky[1].default_value = (0.8, 0.82, 0.85, 1), 0.22
for name, d in (("Camera", (-0.45, -0.87, 0.56)), ("Camera back", (0.5, 0.8, 0.45)), ("Camera end", (-0.9, -0.42, 0.42))):
    cam = bpy.data.cameras.new(name)
    cam.lens, cam.clip_start, cam.clip_end = 60, 0.005, 100
    o = add(name, cam, at=Vector(d).normalized() * 2.3 * max(L, 2 * top) + Vector((0, 0, top / 2)), to=(0, 0, top / 2))
    if name == "Camera":
        sc.camera = o

turn = add("Turntable", None, model)
turn.empty_display_size = L / 6
scan.parent = turn
sc.frame_start, sc.frame_end, sc.render.fps = 1, 144, 24
bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
for frame, angle in ((1, 0), (145, 2 * math.pi)):
    turn.rotation_euler = (0, 0, angle)
    turn.keyframe_insert("rotation_euler", index=2, frame=frame)
sc.frame_set(1)
sc.render.engine = "CYCLES"
sc.cycles.samples, sc.cycles.use_denoising = 128, True
sc.render.resolution_x, sc.render.resolution_y = 1920, 1280
sc.view_settings.view_transform = "Standard"
bpy.ops.object.select_all(action="DESELECT")
scan.select_set(True)
bpy.context.view_layer.objects.active = scan
bpy.ops.export_scene.gltf(filepath=out + "/model.glb", export_format="GLB", use_selection=True, export_animations=False, export_image_format="JPEG",
                          export_jpeg_quality=94)

# "Show guessed" at 1 paints what no frame or no line saw
mark = picture(tree, out + "/guessed.png", "Non-Color", (-900, -50))
show = tree.nodes.new("ShaderNodeValue")
show.label = show.name = "Show guessed"
show.outputs[0].default_value = 0
show.location = (-900, -350)
both = tree.nodes.new("ShaderNodeMath")
both.operation, both.location = "MULTIPLY", (-550, -150)
mix = tree.nodes.new("ShaderNodeMix")
mix.data_type, mix.location = "RGBA", (-300, 250)
tree.links.new(mark.outputs["Color"], both.inputs[0])
tree.links.new(show.outputs[0], both.inputs[1])
tree.links.new(both.outputs[0], [s for s in mix.inputs if s.type == "VALUE"][0])
rgba = [s for s in mix.inputs if s.type == "RGBA"]
rgba[1].default_value = (0.8, 0.08, 0.04, 1)
tree.links.new(colour.outputs["Color"], rgba[0])
tree.links.new([s for s in mix.outputs if s.type == "RGBA"][0], body.inputs["Base Color"])
bpy.ops.wm.save_as_mainfile(filepath=out + "/model.blend", compress=True)
print("scene ready")
