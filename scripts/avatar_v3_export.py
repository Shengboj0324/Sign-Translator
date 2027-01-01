"""Avatar v3: read a rigged character from the owner's avatar package into a plain numpy archive (runs INSIDE Blender).

    Blender --background --factory-startup --python scripts/avatar_v3_export.py -- SOURCE OUT.npz [--fbx]

SOURCE is a ``.blend`` (opened read-only; nothing is saved) or, with ``--fbx``, an ``.fbx`` imported into an empty
scene with Blender's stock importer at its defaults. For every MESH object the archive holds, in Blender WORLD space
(metres, Z up, the character facing -Y, the signer's left at +X):

- ``<mesh>.rest_vertices`` (V, 3) float64: the base mesh (no modifiers, no shape keys applied);
- ``<mesh>.polygon_offsets`` / ``<mesh>.polygon_vertices``: the polygons (CSR), ``<mesh>.polygon_material`` (P,) the slot;
- ``<mesh>.loop_uv.<layer>`` (L, 2) per loop (corner) UVs, in polygon-loop order;
- ``<mesh>.colour.<attribute>`` per corner or per point colour attributes (RGBA float);
- ``<mesh>.weights`` (V, G) float64 and ``<mesh>.groups`` (G,) vertex-group names (raw, not normalised);
- ``<mesh>.shape.<name>`` (V, 3) float64 deltas from the basis for every non-basis shape key whose
  relative key is the basis (others are refused), ``<mesh>.shape_names``;
and for the ARMATURE: ``armature.bone_names`` (topological order), ``armature.parents`` (-1 = root),
``armature.matrix`` (B, 4, 4) rest matrices in world space (Blender bone frames: y = head->tail), ``armature.head`` /
``armature.tail`` (B, 3). ``meta`` is a JSON string: object names, material names per mesh, image paths per material,
the source path and its SHA-256, Blender's version.

This file is read by the project Python only through :mod:`signtranslator.avatar_v3.assets`; it never writes into
the package folder.
"""
from __future__ import annotations

import hashlib
import json
import sys


def _export(source: str, out: str, fbx: bool) -> None:
    import bpy
    import numpy as np

    if fbx:
        bpy.ops.wm.read_factory_settings(use_empty=True)
        bpy.ops.import_scene.fbx(filepath=source)
    else:
        bpy.ops.wm.open_mainfile(filepath=source, load_ui=False)
    arrays, meta = {}, dict(source=source, source_sha256=hashlib.sha256(open(source, "rb").read()).hexdigest(),
                             blender=bpy.app.version_string, meshes={}, armatures=[])
    armatures = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if len(armatures) != 1:
        raise SystemExit(f"expected exactly one armature, found {[o.name for o in armatures]}")
    arm = armatures[0]
    meta["armatures"].append(arm.name)
    bones = list(arm.data.bones)
    order, placed = [], set()
    while len(order) < len(bones):                                   # topological, ties by name
        ready = sorted((b for b in bones if b.name not in placed and (b.parent is None or b.parent.name in placed)),
                       key=lambda b: b.name)
        if not ready:
            raise SystemExit("cyclic bone hierarchy")
        for b in ready:
            order.append(b)
            placed.add(b.name)
    names = [b.name for b in order]
    index = {n: i for i, n in enumerate(names)}
    world = np.array(arm.matrix_world)
    arrays["armature.bone_names"] = np.array(names)
    arrays["armature.parents"] = np.array([-1 if b.parent is None else index[b.parent.name] for b in order])
    arrays["armature.matrix"] = np.stack([world @ np.array(b.matrix_local) for b in order])
    arrays["armature.head"] = np.stack([(world @ np.array([*b.head_local, 1.]))[:3] for b in order])
    arrays["armature.tail"] = np.stack([(world @ np.array([*b.tail_local, 1.]))[:3] for b in order])
    arrays["armature.world"] = world

    for obj in bpy.data.objects:
        if obj.type != "MESH":
            continue
        mesh, name = obj.data, obj.name
        m = np.array(obj.matrix_world)
        co = np.array([v.co for v in mesh.vertices], dtype=np.float64)
        arrays[f"{name}.rest_vertices"] = co @ m[:3, :3].T + m[:3, 3]
        counts = np.array([p.loop_total for p in mesh.polygons])
        arrays[f"{name}.polygon_offsets"] = np.concatenate([[0], np.cumsum(counts)])
        arrays[f"{name}.polygon_vertices"] = np.array([mesh.loops[i].vertex_index for p in mesh.polygons
                                                       for i in range(p.loop_start, p.loop_start + p.loop_total)])
        arrays[f"{name}.polygon_material"] = np.array([p.material_index for p in mesh.polygons])
        loop_order = np.array([i for p in mesh.polygons for i in range(p.loop_start, p.loop_start + p.loop_total)])
        for layer in mesh.uv_layers:
            uv = np.empty(len(mesh.loops) * 2)
            layer.data.foreach_get("uv", uv)
            arrays[f"{name}.loop_uv.{layer.name}"] = uv.reshape(-1, 2)[loop_order]
        for attribute in mesh.color_attributes:
            values = np.empty(len(attribute.data) * 4)
            attribute.data.foreach_get("color", values)
            values = values.reshape(-1, 4)
            arrays[f"{name}.colour.{attribute.name}"] = values[loop_order] if attribute.domain == "CORNER" else values
        groups = [g.name for g in obj.vertex_groups]
        weights = np.zeros((len(mesh.vertices), len(groups)))
        for v in mesh.vertices:
            for g in v.groups:
                weights[v.index, g.group] = g.weight
        arrays[f"{name}.weights"], arrays[f"{name}.groups"] = weights, np.array(groups)
        shapes = []
        if mesh.shape_keys:
            basis = mesh.shape_keys.reference_key
            for key in mesh.shape_keys.key_blocks:
                if key == basis:
                    continue
                if key.relative_key != basis:
                    raise SystemExit(f"{name}: shape {key.name} is relative to {key.relative_key.name}, not the basis")
                delta = np.array([d.co for d in key.data]) - np.array([d.co for d in basis.data])
                arrays[f"{name}.shape.{key.name}"] = delta @ m[:3, :3].T
                shapes.append(key.name)
        arrays[f"{name}.shape_names"] = np.array(shapes, dtype="U128")
        images = {}
        for slot in obj.material_slots:
            if slot.material and slot.material.use_nodes:
                images[slot.material.name] = sorted({n.image.filepath for n in slot.material.node_tree.nodes
                                                     if n.type == "TEX_IMAGE" and n.image})
        meta["meshes"][name] = dict(materials=[s.material.name if s.material else None for s in obj.material_slots],
                                    images=images, parent=obj.parent.name if obj.parent else None,
                                    parent_bone=obj.parent_bone or None, vertices=len(mesh.vertices),
                                    polygons=len(mesh.polygons), uv_layers=[u.name for u in mesh.uv_layers],
                                    colour_attributes=[[a.name, a.domain] for a in mesh.color_attributes],
                                    modifiers=[x.type for x in obj.modifiers])
    arrays["meta"] = np.array(json.dumps(meta, sort_keys=True))
    with open(out, "xb") as stream:
        np.savez_compressed(stream, **arrays)


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:]
    _export(argv[0], argv[1], "--fbx" in argv[2:])
