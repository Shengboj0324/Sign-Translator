"""Avatar v3 source assets: the numpy archives ``scripts/avatar_v3_export.py`` writes from the owner's package.

The package stays outside git (``~/.sign-translator-ops/avatar-pkg/Avatar_Package_2026-12-31``). Each archive records
the SHA-256 of the package file it was read from; :func:`load_export` refuses an archive whose source is not the
pinned file below. Nothing here reads the package's Blender files or textures itself.

**Frames.** The archives are in Blender world space: metres, Z up, the character facing -Y, the signer's left at +X.
:func:`to_project` converts to the project frame the renderer and every check use: x = signer's left, y = up,
z = the signer's facing direction (towards the camera), in DECIMETRES (the MakeHuman source unit, so the collision
and motion-quality constants keep their meaning). The rotation ``C`` is proper (det +1): no reflection.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

PACKAGE_ZIP_SHA256 = "738671820544b4d8bbecde344d52f3f309228e0a63c22f681888625525f9f97b"
PACKAGE_DIR = Path.home() / ".sign-translator-ops" / "avatar-pkg" / "Avatar_Package_2026-12-31"
EXPORT_DIR = Path.home() / ".sign-translator-ops" / "avatar-v3" / "export"
#: archive name -> (package path, SHA-256 from the package's MANIFEST.csv, object in the archive, importer)
SOURCES = {
    "body": ("04_blender_sources/faces_B192_M3_final/Civilian_F/SK_Human_Civilian_F_B192.blend",
             "264822c4d624607b20e68602522b9bc880e6b2535e28d799893b0e92788e2555", "SK_Human_Civilian_F_B192", "blend"),
    "arms": ("04_blender_sources/hands_B156_M3_final/SK_B156_F_FPArms.blend",
             "8e0fb1d83c9f8fe88a9e2e195975a84380c22d2f040d142ff740d6fa17b7a0bd", "SK_B156_F_FPArms", "blend"),
    "hair": ("01_faces/B192_final/hair/M4_locks/SK_Gear_B192_Civilian_F_Locks.fbx",
             "e71ebeb96cdc3d3cd789672d8a8126c105703007dccdf5b421f2b64965f29d81", "SK_Gear_B192_Civilian_F_Locks", "fbx"),
    "body_fbx": ("01_faces/B192_final/bodies_M3/export/SK_Human_Civilian_F_B192.fbx",
                 "185bc57117be91407f66b670edb12902ec9b122b136d3b54f19dba69d07dd5a7", "SK_Human_Civilian_F_B192", "fbx"),
}
METRES_TO_UNITS = 10.                       # project source units are decimetres
#: Blender world -> project frame: (x, y, z) -> (x, z, -y). Proper rotation.
C = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])


def to_project_points(points: np.ndarray) -> np.ndarray:
    return np.asarray(points, dtype=np.float64) @ C.T * METRES_TO_UNITS


def to_project_frames(matrices: np.ndarray) -> np.ndarray:
    """(B, 4, 4) Blender world bone matrices -> project frame (rotation C R, translation C t, decimetres)."""
    m = np.asarray(matrices, dtype=np.float64)
    out = np.tile(np.eye(4), (len(m), 1, 1))
    out[:, :3, :3] = C @ m[:, :3, :3]
    out[:, :3, 3] = to_project_points(m[:, :3, 3])
    return out


@dataclass(frozen=True)
class MeshExport:
    """One mesh object of an archive, in the project frame."""
    name: str
    rest_vertices: np.ndarray            # (V, 3) decimetres
    polygon_offsets: np.ndarray          # (P + 1,)
    polygon_vertices: np.ndarray         # (L,)
    polygon_material: np.ndarray         # (P,)
    materials: tuple
    weights: np.ndarray                  # (V, G) raw vertex-group weights
    groups: tuple
    shapes: dict                         # name -> (V, 3) deltas, decimetres, project frame

    def polygons(self) -> list[tuple[int, ...]]:
        o, v = self.polygon_offsets, self.polygon_vertices
        return [tuple(int(x) for x in v[o[i]:o[i + 1]]) for i in range(len(o) - 1)]

    def vertex_material(self) -> np.ndarray:
        """(V,) the material slot of the last polygon using each vertex (-1 if none)."""
        out = np.full(len(self.rest_vertices), -1)
        counts = np.diff(self.polygon_offsets)
        out[self.polygon_vertices] = np.repeat(self.polygon_material, counts)
        return out


@dataclass(frozen=True)
class SkeletonExport:
    names: tuple
    parents: np.ndarray                  # (B,) -1 for a root
    rest: np.ndarray                     # (B, 4, 4) project frame
    tails: np.ndarray                    # (B, 3) project frame


@dataclass(frozen=True)
class Export:
    key: str
    source_sha256: str
    archive_sha256: str
    skeleton: SkeletonExport
    mesh: MeshExport
    meta: dict


def load_export(key: str, export_dir: Path = EXPORT_DIR) -> Export:
    """Read ``<export_dir>/<key>.npz`` and check it was read from the pinned package file."""
    rel, digest, obj, _ = SOURCES[key]
    path = Path(export_dir) / f"{key}.npz"
    payload = path.read_bytes()
    with np.load(path, allow_pickle=False) as a:
        meta = json.loads(str(a["meta"]))
        if meta["source_sha256"] != digest:
            raise ValueError(f"{path}: read from {meta['source_sha256'][:12]}, not the pinned {rel} ({digest[:12]})")
        if obj not in meta["meshes"]:
            raise ValueError(f"{path}: no mesh object {obj}")
        skeleton = SkeletonExport(tuple(str(n) for n in a["armature.bone_names"]), a["armature.parents"].astype(int),
                                  to_project_frames(a["armature.matrix"]), to_project_points(a["armature.tail"]))
        # shape deltas are vectors: rotated and scaled; to_project_points adds no translation
        shapes = {str(n): to_project_points(a[f"{obj}.shape.{n}"]) for n in a[f"{obj}.shape_names"]}
        mesh = MeshExport(obj, to_project_points(a[f"{obj}.rest_vertices"]), a[f"{obj}.polygon_offsets"].astype(int),
                          a[f"{obj}.polygon_vertices"].astype(int), a[f"{obj}.polygon_material"].astype(int),
                          tuple(meta["meshes"][obj]["materials"]), a[f"{obj}.weights"].astype(np.float64),
                          tuple(str(g) for g in a[f"{obj}.groups"]), shapes)
    return Export(key, digest, hashlib.sha256(payload).hexdigest(), skeleton, mesh, meta)


__all__ = ["PACKAGE_ZIP_SHA256", "PACKAGE_DIR", "EXPORT_DIR", "SOURCES", "C", "METRES_TO_UNITS", "Export",
           "MeshExport", "SkeletonExport", "load_export", "to_project_points", "to_project_frames"]
