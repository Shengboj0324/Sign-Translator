"""Palm-offset compensation for the avatar's hand transfer (DEVELOPMENT option; off by default; no pinned file changes).

**The defect** (reports/hand_transfer_diagnosis.md): the retarget carries each finger bone's *direction* exactly
(Δ = W Wrefᵀ applied to the rig's rest), but hangs the bones on the rig's RIGID palm. MediaPipe's palm points move
with the handshape: the thumb base (point 1) shifts as the thumb opposes, and the knuckles (5, 13, 17) arch and
spread. With the directions right but the bases in the rig's fixed places, the thumb lands beside instead of across
the fingers (S -> A, E -> N, T -> A, E -> O) and the knuckle line is wrong (D -> L, R -> U). Diagnostic, rt-v1/rt-v2
development crops: rig oracle 0.781 letter accuracy; with only the source's thumb base 0.824; with the source's palm
offsets 0.868 (source 0.935).

**The state carries no palm offsets** (only rotations), so generated signs cannot pass them through. This module
predicts them from what the state does carry: a ridge regression, fitted on development landmarks, from the
palm-frame directions of the thumb's three bones and each finger's first bone to the palm-frame offsets of points 1,
5, 13 and 17 (units of the wrist -> middle-MCP length). On the rig it then
- rotates each finger metacarpal (metacarpal1/3/4 for index/ring/pinky) so its finger's knuckle reaches the predicted
  offset (the finger bones keep their world rotations, so their directions are unchanged), and
- rotates the thumb metacarpal (finger1-1, from the rig's anatomical CMC) so the thumb MCP reaches the predicted base
  plus the rig's metacarpal length along the observed 1 -> 2 direction (the distal thumb bones keep their rotations).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json

import numpy as np

from ..data_engineering.landmark_kinematics import frame_from_axes

#: (bone start, bone end) whose palm-frame directions are the features.
FEATURE_BONES = ((1, 2), (2, 3), (3, 4), (5, 6), (9, 10), (13, 14), (17, 18))
#: Palm points whose palm-frame offsets are predicted.
TARGET_POINTS = (1, 5, 13, 17)
#: Canonical joints whose world rotation x rest direction is each feature bone's direction.
FEATURE_JOINTS = ("Thumb1", "Thumb2", "Thumb3", "Index1", "Middle1", "Ring1", "Pinky1")
#: Rig bones moved per target point (thumb: the metacarpal finger1-1 aims its child's head, the thumb MCP).
RIG_BONES = {1: ("finger1-1", "finger1-2"), 5: ("metacarpal1", "finger2-1"), 13: ("metacarpal3", "finger4-1"),
             17: ("metacarpal4", "finger5-1")}
VERSION = "palm-offset-ridge-v1"


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1.)


def palm_frame(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The swing IK's palm frame (columns x, y, z) from (T, 21, 3) points: x along 17 -> 5, y towards 9."""
    return frame_from_axes(points[:, 5] - points[:, 17], points[:, 9] - points[:, 0])


def features_from_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(T, 21) palm-frame bone directions and validity from landmarks."""
    frame, ok = palm_frame(points)
    dirs = np.stack([_unit(points[:, b] - points[:, a]) for a, b in FEATURE_BONES], axis=1)       # (T, 7, 3)
    local = np.einsum("tji,tkj->tki", frame, dirs)
    return local.reshape(len(points), -1), ok & np.isfinite(points).all(axis=(1, 2))


def targets_from_points(points: np.ndarray) -> np.ndarray:
    """(T, 12) palm-frame offsets of TARGET_POINTS from the wrist, in wrist -> middle-MCP units."""
    frame, _ = palm_frame(points)
    unit = np.linalg.norm(points[:, 9] - points[:, 0], axis=-1)[:, None, None]
    rel = (points[:, list(TARGET_POINTS)] - points[:, :1]) / np.where(unit > 0, unit, 1.)
    return np.einsum("tji,tkj->tki", frame, rel).reshape(len(points), -1)


@dataclass(frozen=True)
class PalmModel:
    weights: np.ndarray        # (22, 12): features + bias -> offsets
    mean_target: np.ndarray    # (12,)
    frames: int
    alpha: float
    version: str = VERSION

    def predict(self, features: np.ndarray) -> np.ndarray:
        x = np.concatenate([features, np.ones((len(features), 1))], axis=1)
        return x @ self.weights

    def to_json(self) -> dict:
        return dict(version=self.version, weights=self.weights.tolist(), mean_target=self.mean_target.tolist(),
                    frames=self.frames, alpha=self.alpha)

    @classmethod
    def from_json(cls, d: dict) -> "PalmModel":
        return cls(np.asarray(d["weights"]), np.asarray(d["mean_target"]), int(d["frames"]), float(d["alpha"]),
                   d.get("version", VERSION))

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()


def fit_palm_model(hands: list[np.ndarray], alpha: float = 1.0) -> PalmModel:
    """Ridge fit over every valid frame of the given (T, 21, 3) right-hand landmark arrays (any consistent units)."""
    xs, ys = [], []
    for h in hands:
        f, ok = features_from_points(np.asarray(h, dtype=np.float64))
        y = targets_from_points(np.asarray(h, dtype=np.float64))
        ok &= np.isfinite(f).all(1) & np.isfinite(y).all(1)
        xs.append(f[ok])
        ys.append(y[ok])
    x, y = np.concatenate(xs), np.concatenate(ys)
    xb = np.concatenate([x, np.ones((len(x), 1))], axis=1)
    reg = alpha * np.eye(xb.shape[1])
    reg[-1, -1] = 0.
    w = np.linalg.solve(xb.T @ xb + reg, xb.T @ y)
    return PalmModel(w, y.mean(0), len(x), alpha)


def features_from_canonical(canonical, side: str = "Right") -> np.ndarray:
    """(T, 21) the same features from a retargeted motion's canonical worlds (what a state carries)."""
    from .retarget import CANONICAL_REST
    frame = canonical.world[f"{side}Hand"]
    dirs = np.stack([canonical.world[f"{side}Hand{j}"] @ CANONICAL_REST[f"{side}Hand{j}"] for j in FEATURE_JOINTS], 1)
    return np.einsum("tji,tkj->tki", frame, dirs).reshape(len(frame), -1)


def compensate_palm(rig, retargeted, model: PalmModel, side: str = "Right", offsets: np.ndarray | None = None,
                    points: tuple = TARGET_POINTS):
    """The retargeted motion with the hand's palm offsets placed as ``model`` predicts (or as ``offsets`` (T, 12)
    gives). Only the moved bones' and their direct children's local rotations change; every finger bone keeps its
    world rotation."""
    from ..data_engineering.landmark_kinematics import swing
    from .motion_quality import forward_kinematics
    from .retarget import CANONICAL_REST
    s = side[0]
    names = list(rig.bone_names)
    index = {n: i for i, n in enumerate(names)}
    parents = rig.parents
    rest = rig.rest_globals.detach().cpu().numpy()
    canonical = retargeted.canonical
    frame = canonical.world[f"{side}Hand"]                                   # (T, 3, 3) palm frame, world
    if offsets is None:
        offsets = model.predict(features_from_canonical(canonical, side))
    offsets = offsets.reshape(len(frame), len(TARGET_POINTS), 3)
    local = retargeted.local_rotations.copy()
    g = forward_kinematics(rig, local)                                       # (T, B, 4, 4)
    wrist = g[:, index[f"wrist.{s}"], :3, 3]
    l09 = np.linalg.norm(rest[index[f"finger3-1.{s}"], :3, 3] - rest[index[f"wrist.{s}"], :3, 3])
    thumb_dir = _unit(canonical.world[f"{side}HandThumb1"] @ CANONICAL_REST[f"{side}HandThumb1"])
    target_globals = retargeted.target_globals.copy()
    for k, point in enumerate(TARGET_POINTS):
        if point not in points:
            continue
        bone, child = (f"{b}.{s}" for b in RIG_BONES[point])
        i, c = index[bone], index[child]
        head = g[:, i, :3, 3]
        target = wrist + np.einsum("tij,tj->ti", frame, offsets[:, k]) * l09
        if point == 1:                                                       # thumb: MCP = base + metacarpal x 1->2
            length = np.linalg.norm(rest[c, :3, 3] - rest[i, :3, 3])
            target = target + thumb_dir * length
        t_rest = rest[i, :3, :3].T @ (rest[c, :3, 3] - rest[i, :3, 3])      # child head in the bone's rest frame
        current = _unit(np.einsum("tij,j->ti", g[:, i, :3, :3], t_rest))
        wanted = _unit(target - head)
        rot, ok = swing(current, wanted)
        new_g = np.where(ok[:, None, None], rot @ g[:, i, :3, :3], g[:, i, :3, :3])
        p = parents[i]
        rel_i = rest[p, :3, :3].T @ rest[i, :3, :3]
        local[:, i] = np.swapaxes(g[:, p, :3, :3] @ rel_i, -1, -2) @ new_g
        rel_c = rest[i, :3, :3].T @ rest[c, :3, :3]
        local[:, c] = np.swapaxes(new_g @ rel_c, -1, -2) @ g[:, c, :3, :3]
        target_globals[:, i] = new_g
    options = dict(retargeted.options, palm_compensation=dict(version=model.version if model else "given",
                                                              model_sha256=model.sha256() if model else None,
                                                              points=list(points)))
    return replace(retargeted, local_rotations=local, target_globals=target_globals, options=options)


__all__ = ["PalmModel", "fit_palm_model", "compensate_palm", "features_from_points", "features_from_canonical",
           "targets_from_points", "palm_frame", "VERSION"]
