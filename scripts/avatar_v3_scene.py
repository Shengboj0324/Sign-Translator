"""Avatar v3 render scene (runs INSIDE Blender): meshes and materials only, built once from the owner's package.

    Blender --background --factory-startup --python scripts/avatar_v3_scene.py -- SPEC.json

SPEC (written by ``scripts/avatar_v3_build.py``): package folder, the three source files, the polygon indices each
part keeps (``V3Rig.source_faces``), the plain cloth colour, the hand tint and the hair colour, and the output paths.
The package files are opened read-only; the result is saved to a NEW file outside the package.

- **body**: Civilian_F's mesh with its armature modifier, parent and shape keys removed (the project Python poses and
  skins every frame), and every polygon not kept deleted, then loose vertices (Blender keeps the remaining vertices'
  order). Images are relinked from the Windows paths to the package by file name. Skin: the missing pore detail
  (``T_SkinPores_D``, not in the package) is bypassed at its mix ("Pore colour" factor 0), so Blender's magenta
  missing-texture colour cannot tint the skin. Eyes: the iris colour goes straight to the surface (the lid-shadow term
  reads object coordinates of an empty that does not follow the posed eyes). Scalp roots take the cast's grey hair
  colour instead of the package's brown pigment, and the brows silver partly (``brow_grey_fraction``). Cloth_Top (jacket and inner shirt),
  Cloth_Bottom and Boots: one plain dark matte cloth (interpreter norm).
- **hands**: the B156 female arms' kept Skin polygons, with a skin material: the B148 hand pigment ``T_B148_Field_D``
  on the Detail UV set (TexCoord1, as the B156 binding notes say) times a tint that brings its mean to the face
  texture's, and ``T_B156_Open_N`` (OpenGL, Blender's own convention) as the normal map.
- **hair**: the Civilian_F locks, transform applied, with a two-sided alpha-clipped strand material from
  ``T_B192_Fibre`` (linear RGBA: strand value, relief, variation, coverage) and the cast's hair colour.
Writes the .blend and an .npz of each object's rest vertex coordinates (package world, metres) for the build's check.
"""
from __future__ import annotations

import json
import os
import sys


def _index_images(package: str) -> dict:
    out = {}
    for folder, _, files in os.walk(package):
        for name in sorted(files):
            if name.lower().endswith(".png"):
                out.setdefault(name, os.path.join(folder, name))
    return out


def _keep_polygons(obj, keep) -> None:
    import bmesh
    keep = set(int(i) for i in keep)
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    doomed = [f for f in bm.faces if f.index not in keep]
    bmesh.ops.delete(bm, geom=doomed, context="FACES_ONLY")
    loose = [v for v in bm.verts if not v.link_faces]
    bmesh.ops.delete(bm, geom=loose, context="VERTS")
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def _strip(obj) -> None:
    """No armature, no parent (world transform applied to the mesh), no shape keys."""
    import bpy
    for m in list(obj.modifiers):
        obj.modifiers.remove(m)
    world = obj.matrix_world.copy()
    obj.parent = None
    obj.matrix_world = world
    if obj.data.shape_keys:
        obj.shape_key_clear()
    obj.data.transform(obj.matrix_world)
    obj.matrix_world.identity()
    bpy.context.view_layer.update()


def _plain(material, colour, roughness):
    nodes, links = material.node_tree.nodes, material.node_tree.links
    nodes.clear()
    shader = nodes.new("ShaderNodeBsdfPrincipled")
    out = nodes.new("ShaderNodeOutputMaterial")
    shader.inputs["Base Color"].default_value = (*colour, 1.)
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Specular IOR Level"].default_value = .25
    links.new(shader.outputs[0], out.inputs[0])


def main(spec_path: str) -> None:
    import bpy
    import numpy as np
    spec = json.loads(open(spec_path).read())
    package = spec["package"]
    images = _index_images(package)
    bpy.ops.wm.open_mainfile(filepath=os.path.join(package, spec["body"]), load_ui=False)
    relinked, missing = [], []
    for im in bpy.data.images:
        base = os.path.basename(im.filepath.replace("\\", "/"))
        if base in images:
            im.filepath = images[base]
            relinked.append(base)
        else:
            missing.append(base)
    body = bpy.data.objects[spec["body_object"]]
    _strip(body)
    _keep_polygons(body, spec["body_faces"])
    skin = bpy.data.materials["Skin_Face"]
    pore = skin.node_tree.nodes["Pore colour"]
    for link in list(pore.inputs[2].links):
        skin.node_tree.links.remove(link)
    pore.inputs[0].default_value = 0.
    eyes = bpy.data.materials["Eyes"]
    iris = eyes.node_tree.nodes["Image Texture"]
    eyes.node_tree.links.new(iris.outputs["Color"], eyes.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    # scalp roots and brows: the package's pigment is a brown for dark-haired fits; Civilian_F's hair is grey (cast
    # hairLinear), so the roots take that colour, and the brows silver partly with age
    scalp = bpy.data.materials["Hair_Face"].node_tree.nodes
    scalp["Pigment"].inputs["Color2"].default_value = (*spec["hair_linear"], 1.)
    scalp["Grey fraction"].inputs[0].default_value = spec["brow_grey_fraction"]
    for name in ("Cloth_Top", "Cloth_Bottom", "Boots"):
        _plain(bpy.data.materials[name], spec["cloth_linear"], spec["cloth_roughness"])

    # hands
    with bpy.data.libraries.load(os.path.join(package, spec["arms"]), link=False) as (src, dst):
        dst.objects = [spec["arms_object"]]
    hands = dst.objects[0]
    bpy.context.scene.collection.objects.link(hands)
    hands.name = "hands"
    hands.parent = None
    _strip(hands)
    _keep_polygons(hands, spec["hands_faces"])
    mat = bpy.data.materials.new("V3_Hand_Skin")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    shader = nodes["Principled BSDF"]
    uv = nodes.new("ShaderNodeUVMap")
    uv.uv_map = "Detail"
    pigment = nodes.new("ShaderNodeTexImage")
    pigment.image = bpy.data.images.load(images["T_B148_Field_D.png"])
    tint = nodes.new("ShaderNodeMix")
    tint.data_type = "RGBA"
    tint.blend_type = "MULTIPLY"
    tint.inputs[0].default_value = 1.
    tint.inputs[7].default_value = (*spec["hand_tint_linear"], 1.)
    normal_image = nodes.new("ShaderNodeTexImage")
    normal_image.image = bpy.data.images.load(images["T_B156_Open_N.png"])
    normal_image.image.colorspace_settings.name = "Non-Color"
    normal = nodes.new("ShaderNodeNormalMap")
    normal.uv_map = "Detail"
    normal.inputs["Strength"].default_value = spec["hand_normal_strength"]
    for socket in (pigment.inputs["Vector"], normal_image.inputs["Vector"]):
        links.new(uv.outputs["UV"], socket)
    links.new(pigment.outputs["Color"], tint.inputs[6])
    links.new(tint.outputs[2], shader.inputs["Base Color"])
    links.new(normal_image.outputs["Color"], normal.inputs["Color"])
    links.new(normal.outputs["Normal"], shader.inputs["Normal"])
    shader.inputs["Roughness"].default_value = .55
    shader.inputs["Subsurface Weight"].default_value = .12
    shader.inputs["Subsurface Radius"].default_value = (.010, .004, .002)
    hands.data.materials.clear()
    hands.data.materials.append(mat)
    for p in hands.data.polygons:
        p.material_index = 0

    # hair
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=os.path.join(package, spec["hair"]))
    imported = [o for o in bpy.data.objects if o not in before]
    hair = next(o for o in imported if o.type == "MESH")
    hair.name = "hair"
    _strip(hair)
    hm = bpy.data.materials.new("V3_Hair")
    hm.use_nodes = True
    nodes, links = hm.node_tree.nodes, hm.node_tree.links
    shader = nodes["Principled BSDF"]
    fibre = nodes.new("ShaderNodeTexImage")
    fibre.image = bpy.data.images.load(images["T_B192_Fibre.png"])
    fibre.image.colorspace_settings.name = "Non-Color"
    fibre.interpolation = "Cubic"
    split = nodes.new("ShaderNodeSeparateColor")
    links.new(fibre.outputs["Color"], split.inputs[0])
    value = nodes.new("ShaderNodeMath")
    value.operation = "MULTIPLY_ADD"                              # strand value around the cast colour
    value.inputs[1].default_value = spec["hair_value_gain"]
    value.inputs[2].default_value = 1. - .5 * spec["hair_value_gain"]
    links.new(split.outputs[0], value.inputs[0])
    colour = nodes.new("ShaderNodeMix")
    colour.data_type = "RGBA"
    colour.blend_type = "MULTIPLY"
    colour.inputs[0].default_value = 1.
    colour.inputs[7].default_value = (*spec["hair_linear"], 1.)
    links.new(value.outputs[0], colour.inputs[6])
    links.new(colour.outputs[2], shader.inputs["Base Color"])
    cut = nodes.new("ShaderNodeMath")
    cut.operation = "GREATER_THAN"
    cut.inputs[1].default_value = spec["hair_alpha_threshold"]
    links.new(fibre.outputs["Alpha"], cut.inputs[0])
    links.new(cut.outputs[0], shader.inputs["Alpha"])
    shader.inputs["Roughness"].default_value = .55
    shader.inputs["Specular IOR Level"].default_value = .3
    hm.use_backface_culling = False
    hair.data.materials.clear()
    hair.data.materials.append(hm)
    for o in imported:
        if o is not hair:
            bpy.data.objects.remove(o, do_unlink=True)
    for o in list(bpy.data.objects):
        if o.name not in (body.name, "hands", "hair"):
            bpy.data.objects.remove(o, do_unlink=True)
    body.name = "body"
    for o in (body, hands, hair):
        for p in o.data.polygons:
            p.use_smooth = True
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    rest = {}
    for o in (body, hands, hair):
        co = np.empty(len(o.data.vertices) * 3)
        o.data.vertices.foreach_get("co", co)
        rest[o.name] = co.reshape(-1, 3)
    np.savez(spec["out_rest"], **rest, relinked=np.array(sorted(set(relinked))), missing=np.array(sorted(set(missing))))
    bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"], compress=True, copy=False)


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1])
