"""Generates the neutral Blender-authored model fixture used by the engine tests and example.

    blender -b --python tools/blender/make_column.py -- examples/assets/blender_column.glb

A two-bone armature (`base`, `tip`) deforms a subdivided cylinder whose weights blend with
height; the material samples a generated, packed 64x64 checker image; a `sway` action bends
the tip bone (its `duration` custom property becomes the glTF animation's `extras.duration`);
the mesh carries a `plate` custom property that travels as extras. Everything is original and
redistributable; the file proves that a DCC-exported GLB imports through `shagr::gltf`.
"""

import math
import sys

import bpy


def output_path():
    argv = sys.argv
    tail = argv[argv.index("--") + 1 :] if "--" in argv else []
    if not tail:
        raise SystemExit("usage: blender -b --python make_column.py -- out.glb")
    return tail[0]


def main():
    out = output_path()
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.fps = 60
    scene.render.fps_base = 1.0

    # Armature: base (0..1 m) and tip (1..2 m), Z-up in Blender, +Y up after export.
    armature = bpy.data.armatures.new("ColumnRig")
    rig = bpy.data.objects.new("Column", armature)
    scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    base = armature.edit_bones.new("base")
    base.head, base.tail = (0.0, 0.0, 0.0), (0.0, 0.0, 1.0)
    tip = armature.edit_bones.new("tip")
    tip.head, tip.tail = (0.0, 0.0, 1.0), (0.0, 0.0, 2.0)
    tip.parent = base
    tip.use_connect = True
    bpy.ops.object.mode_set(mode="OBJECT")

    # Mesh: a cylinder with extra rings so the bend is visible, weighted by height.
    bpy.ops.mesh.primitive_cylinder_add(vertices=16, radius=0.3, depth=2.0, location=(0.0, 0.0, 1.0))
    body = bpy.context.active_object
    body.name = "ColumnBody"
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.subdivide(number_cuts=7)
    bpy.ops.object.mode_set(mode="OBJECT")
    mesh = body.data
    mesh["plate"] = [0.1, 0.2, 0.3, 0.4]
    group_base = body.vertex_groups.new(name="base")
    group_tip = body.vertex_groups.new(name="tip")
    for v in mesh.vertices:
        w = min(max(v.co.z / 2.0, 0.0), 1.0)
        group_base.add([v.index], 1.0 - w, "REPLACE")
        group_tip.add([v.index], w, "REPLACE")
    body.modifiers.new("Armature", "ARMATURE").object = rig
    body.parent = rig

    # Material with a generated, packed checker image.
    image = bpy.data.images.new("ColumnChecker", 64, 64)
    pixels = []
    for y in range(64):
        for x in range(64):
            check = (x // 16 + y // 16) % 2 == 0
            stripe = (x + y) % 32 < 3
            if stripe:
                pixels.extend((0.98, 0.94, 0.47, 1.0))
            elif check:
                pixels.extend((0.24, 0.55, 0.82, 1.0))
            else:
                pixels.extend((0.9, 0.92, 0.94, 1.0))
    image.pixels = pixels
    image.pack()
    material = bpy.data.materials.new("ColumnKit")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    bsdf = nodes["Principled BSDF"]
    texture = nodes.new("ShaderNodeTexImage")
    texture.image = image
    material.node_tree.links.new(texture.outputs["Color"], bsdf.inputs["Base Color"])
    mesh.materials.append(material)

    # Action: the tip bone sways over one second.
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="POSE")
    pose_tip = rig.pose.bones["tip"]
    pose_tip.rotation_mode = "QUATERNION"
    for frame, angle in ((0, 0.0), (30, 0.6), (60, 0.0)):
        pose_tip.rotation_quaternion = (math.cos(angle / 2.0), math.sin(angle / 2.0), 0.0, 0.0)
        pose_tip.keyframe_insert("rotation_quaternion", frame=frame)
    bpy.ops.object.mode_set(mode="OBJECT")
    action = rig.animation_data.action
    action.name = "sway"
    action["duration"] = 1.0
    scene.frame_start, scene.frame_end = 0, 60

    bpy.ops.export_scene.gltf(
        filepath=out,
        export_format="GLB",
        export_animations=True,
        export_animation_mode="ACTIONS",
        export_force_sampling=True,
        export_frame_range=False,
        export_skins=True,
        export_def_bones=False,
        export_extras=True,
        export_yup=True,
        export_apply=True,
        export_image_format="AUTO",
        export_materials="EXPORT",
    )
    print("COLUMN_EXPORTED", out)


main()
