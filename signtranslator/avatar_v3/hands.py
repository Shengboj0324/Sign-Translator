"""The 42 hand landmarks of a posed v3 rig (21 per hand, MediaPipe order): wrist, each finger's three joint heads and
its fingertip, where the fingertip is the MESH tip (the hand vertex dominated by the last bone furthest along its
rest y axis), carried rigidly by that bone. Used by the rig oracle of the letter check and by the hands-in-frame check.
"""
from __future__ import annotations

import numpy as np

FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def mesh_tip_offsets(bone_names, rest: np.ndarray, vertices: np.ndarray, weights: np.ndarray, last_bones: dict) -> dict:
    """key -> the mesh fingertip of a finger in its last bone's rest frame: among the vertices whose dominant skin
    weight is the last bone, the one furthest along that bone's rest ``y`` (the finger's direction). ``last_bones``:
    key -> the last bone's name. Rig-agnostic: the same definition for avatar v3 and for RC0's MakeHuman rig, so both
    rigs' oracle fingertips sit at the same place relative to their own meshes (the oracle-tip parity of the draft rule)."""
    index = {n: i for i, n in enumerate(bone_names)}
    dominant = np.asarray(weights).argmax(1)
    out = {}
    for key, bone in last_bones.items():
        i = index[bone]
        pts = vertices[dominant == i]
        if not len(pts):
            raise ValueError(f"no vertex dominated by {bone}")
        tip = pts[np.argmax((pts - rest[i, :3, 3]) @ rest[i, :3, 1])]
        out[key] = rest[i, :3, :3].T @ (tip - rest[i, :3, 3])
    return out


def tip_offsets(rig) -> dict:
    """(side, finger index) -> the mesh fingertip in the last bone's rest frame (hand-part vertices only)."""
    a, b = rig.parts["hands"]
    return mesh_tip_offsets(rig.bone_names, rig.rest_globals.numpy(), rig.rest_vertices.numpy()[a:b],
                            rig.weights.numpy()[a:b], {(s, k): f"{f}_03_{s}" for s in "lr" for k, f in enumerate(FINGERS)})


def hand_points(rig, tips: dict, globals_: np.ndarray, side: str) -> np.ndarray:
    """(T, 21, 3) landmarks of one hand ("Left"/"Right", the signer's) from (T, B, 4, 4) globals."""
    index = rig.index()
    s = side[0].lower()
    out = np.zeros((globals_.shape[0], 21, 3))
    out[:, 0] = globals_[:, index[f"hand_{s}"], :3, 3]
    for k, f in enumerate(FINGERS):
        for j in range(3):
            out[:, 1 + 4 * k + j] = globals_[:, index[f"{f}_0{j + 1}_{s}"], :3, 3]
        g = globals_[:, index[f"{f}_03_{s}"]]
        out[:, 4 + 4 * k] = g[:, :3, 3] + np.einsum("tij,j->ti", g[:, :3, :3], tips[(s, k)])
    return out


def in_frame(points: np.ndarray, project, resolution_xy) -> np.ndarray:
    """(T,) True where every point of (T, N, 3) projects inside the picture (``project``: points -> (..., 2) px)."""
    px = project(points)
    w, h = resolution_xy
    return ((px[..., 0] >= 0) & (px[..., 0] <= w) & (px[..., 1] >= 0) & (px[..., 1] <= h)).all(-1)


__all__ = ["mesh_tip_offsets", "tip_offsets", "hand_points", "in_frame", "FINGERS"]
