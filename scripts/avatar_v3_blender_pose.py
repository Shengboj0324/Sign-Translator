"""Avatar v3 instrument check (runs INSIDE Blender): Blender's own armature deformation of a package mesh in a given pose.

    Blender --background --factory-startup --python scripts/avatar_v3_blender_pose.py -- SOURCE POSE.json OUT.npz [--fbx]

POSE.json: ``{"rotations": {bone: [w, x, y, z]}, "shapes": {name: weight}}``. Rotations are pose-bone
``rotation_quaternion`` values, i.e. local rotations in the bone's own rest frame after its parent-relative rest
transform: the convention of ``V3Rig.pose``. Writes ``vertices`` (V, 3): the evaluated mesh (armature modifier and
shape keys applied) in Blender world space, metres, in the object's own vertex order; ``preserve_volume`` (whether the
armature modifier uses dual quaternions) and ``meta`` (with the rotated bones this armature lacks, which are skipped). The source file is opened read-only and never saved.
"""
from __future__ import annotations

import json
import sys


def main(source: str, pose_path: str, out: str, fbx: bool) -> None:
    import bpy
    import numpy as np
    if fbx:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=source)
    else:
        bpy.ops.wm.open_mainfile(filepath=source, load_ui=False)
    pose = json.loads(open(pose_path).read())
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    rest_position = arm.data.pose_position             # the body blend is saved in REST position
    arm.data.pose_position = "POSE"
    for bone in arm.pose.bones:
        bone.rotation_mode = "QUATERNION"
        bone.rotation_quaternion = (1., 0., 0., 0.)
        bone.location = (0., 0., 0.)
        bone.scale = (1., 1., 1.)
    skipped = []
    for name, q in pose.get("rotations", {}).items():
        if name in arm.pose.bones:
            arm.pose.bones[name].rotation_quaternion = q
        else:                                          # a helper this armature lacks (the body has no hand helpers)
            skipped.append(name)
    mesh_obj = next(o for o in bpy.data.objects if o.type == "MESH" and o.find_armature() == arm)
    if mesh_obj.data.shape_keys:
        for key in mesh_obj.data.shape_keys.key_blocks:
            key.value = 0.
        for name, w in pose.get("shapes", {}).items():
            key = mesh_obj.data.shape_keys.key_blocks[name]
            key.slider_min = min(key.slider_min, w)
            key.slider_max = max(key.slider_max, w)
            key.value = w
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = mesh_obj.evaluated_get(depsgraph)
    data = evaluated.to_mesh()
    co = np.empty(len(data.vertices) * 3)
    data.vertices.foreach_get("co", co)
    m = np.array(mesh_obj.matrix_world)
    world = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    modifier = next(x for x in mesh_obj.modifiers if x.type == "ARMATURE")
    evaluated.to_mesh_clear()
    np.savez(out, vertices=world, preserve_volume=np.array(bool(modifier.use_deform_preserve_volume)),
             meta=np.array(json.dumps(dict(mesh=mesh_obj.name, armature=arm.name, blender=bpy.app.version_string,
                                           skipped_bones=skipped, saved_pose_position=rest_position))))


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    main(argv[0], argv[1], argv[2], "--fbx" in argv[3:])
