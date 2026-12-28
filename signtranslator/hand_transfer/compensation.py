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


#: A LEFT hand is the mirror image of a right hand: its palm frame (x along 17 -> 5, y towards 9, z = x × y) is the
#: mirrored right frame with z reversed, so every palm-frame vector of a left hand equals the right hand's with its z
#: component negated. The right-hand model serves both hands through this flip.
_MIRROR_Z = np.array([1., 1., -1.])


def _side_flip(side: str):
    return _MIRROR_Z if side == "Left" else np.ones(3)


def features_from_points(points: np.ndarray, side: str = "Right") -> tuple[np.ndarray, np.ndarray]:
    """(T, 21) palm-frame bone directions (right-hand convention) and validity from landmarks."""
    frame, ok = palm_frame(points)
    dirs = np.stack([_unit(points[:, b] - points[:, a]) for a, b in FEATURE_BONES], axis=1)       # (T, 7, 3)
    local = np.einsum("tji,tkj->tki", frame, dirs) * _side_flip(side)
    return local.reshape(len(points), -1), ok & np.isfinite(points).all(axis=(1, 2))


def targets_from_points(points: np.ndarray, side: str = "Right") -> np.ndarray:
    """(T, 12) palm-frame offsets of TARGET_POINTS from the wrist (right-hand convention), wrist -> middle-MCP units."""
    frame, _ = palm_frame(points)
    unit = np.linalg.norm(points[:, 9] - points[:, 0], axis=-1)[:, None, None]
    rel = (points[:, list(TARGET_POINTS)] - points[:, :1]) / np.where(unit > 0, unit, 1.)
    return (np.einsum("tji,tkj->tki", frame, rel) * _side_flip(side)).reshape(len(points), -1)


def palm_targets_world(model: PalmModel, frame: np.ndarray, features: np.ndarray, side: str = "Right") -> np.ndarray:
    """(T, 4, 3) predicted offsets of points 1, 5, 13, 17 in WORLD axes (wrist-relative, wrist -> middle-MCP units)
    for either hand: the model predicts in the right-hand convention, mirrored back for a left hand."""
    o = model.predict(features).reshape(len(frame), len(TARGET_POINTS), 3) * _side_flip(side)
    return np.einsum("tij,tkj->tki", frame, o)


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
    from ..avatar_render.retarget import CANONICAL_REST
    frame = canonical.world[f"{side}Hand"]
    dirs = np.stack([canonical.world[f"{side}Hand{j}"] @ CANONICAL_REST[f"{side}Hand{j}"] for j in FEATURE_JOINTS], 1)
    return (np.einsum("tji,tkj->tki", frame, dirs) * _side_flip(side)).reshape(len(frame), -1)


def compensate_palm(rig, retargeted, model: PalmModel, side: str = "Right", offsets: np.ndarray | None = None,
                    points: tuple = TARGET_POINTS):
    """The retargeted motion with the hand's palm offsets placed as ``model`` predicts (or as ``offsets`` (T, 12)
    gives). Only the moved bones' and their direct children's local rotations change; every finger bone keeps its
    world rotation."""
    from ..data_engineering.landmark_kinematics import swing
    from ..avatar_render.motion_quality import forward_kinematics
    from ..avatar_render.retarget import CANONICAL_REST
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


# ---- whole-hand variant: thumb chain, positional fingers, spacing-preserving knuckle arch --------------------------

#: The 20 hand bones (MediaPipe point pairs), in chain order.
BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20))
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
CHAIN_POINTS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
METACARPAL = {"Index": "metacarpal1", "Middle": "metacarpal2", "Ring": "metacarpal3", "Pinky": "metacarpal4"}


def bone_ratios(hands: list[np.ndarray]) -> np.ndarray:
    """(20,) median bone length / wrist -> middle-MCP length over every valid frame (MediaPipe's proportions)."""
    rows = []
    for h in hands:
        h = np.asarray(h, dtype=np.float64)
        ok = np.isfinite(h).all(axis=(1, 2))
        h = h[ok]
        unit = np.linalg.norm(h[:, 9] - h[:, 0], axis=-1)
        rows.append(np.stack([np.linalg.norm(h[:, b] - h[:, a], axis=-1) / unit for a, b in BONES], 1))
    return np.median(np.concatenate(rows), axis=0)


def compensate_hand(rig, retargeted, model: PalmModel, ratios: np.ndarray | None = None, *, side: str = "Right",
                    thumb: str | None = "chain", fingers: str | None = None, knuckles: str | None = None,
                    blend: float = 1.0, thumb_lengths: str = "mediapipe", contact: float | None = None):
    """Place the hand's joints where the state's bone directions put them on a MediaPipe-like hand.

    - ``thumb="chain"``: the thumb base at the model's predicted palm offset, then MCP, IP and tip along the state's
      thumb directions with MediaPipe's proportions (``ratios``); the rig's thumb metacarpal, proximal and distal bones
      are aimed at those points in turn (the rig's CMC stays anatomical). ``"base"``: only the metacarpal (as
      :func:`compensate_palm` with points=(1,)).
    - ``fingers="position"``: each finger's PIP, DIP and tip targets follow the state's directions from the knuckle
      with MediaPipe's proportions, and the finger bones are aimed at them in turn.
    - ``knuckles="yz"``: index, ring and pinky knuckles move to the model's predicted arch (palm-frame y and z) while
      keeping the rig's own spread (x), so the spacing between fingers is unchanged; ``"xyz"``: all three axes.
    - ``blend``: the share of the predicted palm offsets used (1 = all; 0.5 halfway between the rig's own palm and
      the prediction).
    - ``thumb_lengths``: ``"mediapipe"`` (``ratios``) or ``"rig"`` (the rig's own thumb bone lengths) for the chain.
    - ``contact`` (a distance in wrist -> middle-MCP units, e.g. 0.12): on the MediaPipe-like hand the state describes,
      a fingertip within this distance of the thumb (segments MCP -> IP -> tip) is in CONTACT at a position along the
      thumb (E: tips resting on the thumb; O: tips meeting its tip; D: middle, ring and pinky on the thumb). On the
      rig, that finger's middle and distal bones are aimed (a few cyclic-coordinate passes) so its tip reaches the
      same place along the rig's thumb, plus the same small offset. Other frames and fingers are unchanged.
    - ``side``: "Right" or "Left" (the right-hand model mirrored).
    """
    from ..data_engineering.landmark_kinematics import swing
    from ..avatar_render.motion_quality import forward_kinematics
    from ..avatar_render.retarget import CANONICAL_REST
    if (thumb == "chain" or fingers == "position") and ratios is None:
        raise ValueError("the chain and position variants need MediaPipe bone ratios")
    s = side[0]
    names = list(rig.bone_names)
    index = {n: i for i, n in enumerate(names)}
    parents = rig.parents
    rest = rig.rest_globals.detach().cpu().numpy()
    canonical = retargeted.canonical
    w = canonical.world
    frame = w[f"{side}Hand"]
    T = len(frame)
    g = forward_kinematics(rig, retargeted.local_rotations)
    R = {i: g[:, i, :3, :3].copy() for i in range(len(names))}
    P = {i: g[:, i, :3, 3].copy() for i in range(len(names))}
    wrist = P[index[f"wrist.{s}"]]
    l09 = np.linalg.norm(rest[index[f"finger3-1.{s}"], :3, 3] - rest[index[f"wrist.{s}"], :3, 3])
    offsets = (model.predict(features_from_canonical(canonical, side)).reshape(T, len(TARGET_POINTS), 3)
               * _side_flip(side))                                     # palm-frame offsets of THIS hand
    if blend != 1.0:
        rig_pts = [index[f"finger1-1.{s}"], index[f"finger2-1.{s}"], index[f"finger4-1.{s}"], index[f"finger5-1.{s}"]]
        own = np.stack([np.einsum("tji,tj->ti", frame, P[i] - P[index[f"wrist.{s}"]]) for i in rig_pts], 1) / l09
        offsets = own + blend * (offsets - own)
    direction = {f: [_unit(w[f"{side}Hand{f}{k}"] @ CANONICAL_REST[f"{side}Hand{f}{k}"]) for k in (1, 2, 3)]
                 for f in FINGERS}
    changed = set()

    def child_offset(i, c):
        return rest[i, :3, :3].T @ (rest[c, :3, 3] - rest[i, :3, 3])

    def aim(i, vec_local, target):
        cur = _unit(np.einsum("tij,j->ti", R[i], vec_local))
        rot, ok = swing(cur, _unit(target - P[i]))
        R[i] = np.where(ok[:, None, None], rot @ R[i], R[i])
        changed.add(i)

    def place_children(i, chain):
        """Positions of the chain bones after bone i changed (their own rotations unchanged unless aimed later)."""
        for a, b in zip(chain[:-1], chain[1:]):
            P[b] = P[a] + np.einsum("tij,j->ti", R[a], child_offset(a, b))

    def to_palm(v):
        return wrist + np.einsum("tij,tj->ti", frame, v) * l09

    # knuckles (finger metacarpals), before the finger chains hang from them
    if knuckles:
        for k, point in enumerate(TARGET_POINTS):
            if point == 1:
                continue
            finger = {5: "Index", 13: "Ring", 17: "Pinky"}[point]
            mc, f1 = index[f"{METACARPAL[finger]}.{s}"], index[f"finger{FINGERS.index(finger) + 1}-1.{s}"]
            want = offsets[:, k].copy()
            if knuckles == "yz":
                # keep the knuckle's spread exactly: of the points the metacarpal can reach (a sphere about its head)
                # with the knuckle's current palm-frame x, take the one nearest the predicted arch (y, z)
                cur = np.einsum("tji,tj->ti", frame, P[f1] - wrist) / l09
                centre = np.einsum("tji,tj->ti", frame, P[mc] - wrist) / l09
                radius = np.linalg.norm(child_offset(mc, f1)) / l09
                ring = radius ** 2 - (cur[:, 0] - centre[:, 0]) ** 2
                yz = want[:, 1:] - centre[:, 1:]
                yz = yz / np.maximum(np.linalg.norm(yz, axis=-1, keepdims=True), 1e-12)
                reach = np.concatenate([cur[:, :1], centre[:, 1:] + np.sqrt(np.maximum(ring, 0.))[:, None] * yz], 1)
                want = np.where((ring > 0)[:, None], reach, cur)
            aim(mc, child_offset(mc, f1), to_palm(want))
            P[f1] = P[mc] + np.einsum("tij,j->ti", R[mc], child_offset(mc, f1))
            chain = [index[f"finger{FINGERS.index(finger) + 1}-{q}.{s}"] for q in (1, 2, 3)]
            place_children(chain[0], chain)
    # finger chains
    ratio = dict(zip(BONES, ratios)) if ratios is not None else {}
    for f_i, finger in enumerate(FINGERS):
        chain = [index[f"finger{f_i + 1}-{q}.{s}"] for q in (1, 2, 3)]
        pts = CHAIN_POINTS[f_i]
        if finger == "Thumb":
            if thumb is None:
                continue
            base = to_palm(offsets[:, 0])
            if thumb == "base":
                length = np.linalg.norm(rest[chain[1], :3, 3] - rest[chain[0], :3, 3])
                aim(chain[0], child_offset(chain[0], chain[1]), base + direction["Thumb"][0] * length)
                place_children(chain[0], chain)
                continue
            targets = [base]
            for k in range(3):
                if thumb_lengths == "rig":
                    a = chain[k]
                    length = (np.linalg.norm(rest[chain[k + 1], :3, 3] - rest[a, :3, 3]) if k < 2 else
                              np.linalg.norm(rest[a, :3, 1]) * 0.2)
                else:
                    length = ratio[(pts[k], pts[k + 1])] * l09
                targets.append(targets[-1] + direction["Thumb"][k] * length)
        else:
            if fingers != "position":
                continue
            targets = [P[chain[0]]]
            for k in range(3):
                targets.append(targets[-1] + direction[finger][k] * ratio[(pts[k], pts[k + 1])] * l09)
        for k in range(3):
            i = chain[k]
            vec = child_offset(i, chain[k + 1]) if k < 2 else np.array([0., 1., 0.])
            aim(i, vec, targets[k + 1])
            if k < 2:
                P[chain[k + 1]] = P[i] + np.einsum("tij,j->ti", R[i], child_offset(i, chain[k + 1]))
    if contact is not None:
        if ratios is None:
            raise ValueError("contact needs MediaPipe bone ratios")
        ratio = dict(zip(BONES, ratios))
        # the MediaPipe-like hand the state describes (predicted palm, state directions, MediaPipe proportions)
        hand = np.zeros((T, 21, 3))
        hand[:, 0] = wrist
        hand[:, 9] = wrist + frame[:, :, 1] * l09
        for k, point in enumerate(TARGET_POINTS):
            hand[:, point] = to_palm(offsets[:, k])
        for f_i, finger in enumerate(FINGERS):
            pts = CHAIN_POINTS[f_i]
            for k in range(3):
                hand[:, pts[k + 1]] = hand[:, pts[k]] + direction[finger][k] * ratio[(pts[k], pts[k + 1])] * l09

        def closest_on_thumb(tip, q2, q3, q4):
            """Closest point to ``tip`` on the polyline q2 -> q3 -> q4: (point, parameter in [0, 2])."""
            best_d, best_p, best_u = None, None, None
            for k, (a, b) in enumerate(((q2, q3), (q3, q4))):
                ab = b - a
                u = np.clip(((tip - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12), 0., 1.)
                pnt = a + u[:, None] * ab
                d = np.linalg.norm(tip - pnt, axis=-1)
                if best_d is None:
                    best_d, best_p, best_u = d, pnt, u + k
                else:
                    take = d < best_d
                    best_d = np.where(take, d, best_d)
                    best_p = np.where(take[:, None], pnt, best_p)
                    best_u = np.where(take, u + k, best_u)
            return best_p, best_u, best_d

        def along(u, q2, q3, q4):
            first = u <= 1.
            a = np.where(first[:, None], q2, q3)
            b = np.where(first[:, None], q3, q4)
            t = np.where(first, u, u - 1.)[:, None]
            return a + t * (b - a)
        t_chain = [index[f"finger1-{q}.{s}"] for q in (1, 2, 3)]
        r2, r3 = P[t_chain[1]], P[t_chain[2]]
        r4 = r3 + 0.2 * R[t_chain[2]][:, :, 1]
        for f_i, finger in enumerate(FINGERS[1:], 1):
            tip_i = hand[:, CHAIN_POINTS[f_i][3]]
            c_int, u, dist = closest_on_thumb(tip_i, hand[:, 2], hand[:, 3], hand[:, 4])
            mask = dist / l09 < contact
            if not mask.any():
                continue
            target = along(u, r2, r3, r4) + (tip_i - c_int)
            chain = [index[f"finger{f_i + 1}-{q}.{s}"] for q in (1, 2, 3)]
            for _ in range(4):                                   # cyclic coordinate descent on the distal two bones
                for bone in (chain[2], chain[1]):
                    tip_now = P[chain[2]] + 0.2 * R[chain[2]][:, :, 1]
                    rot, ok = swing(_unit(tip_now - P[bone]), _unit(target - P[bone]))
                    use = (ok & mask)[:, None, None]
                    R[bone] = np.where(use, rot @ R[bone], R[bone])
                    if bone == chain[1]:
                        R[chain[2]] = np.where(use, rot @ R[chain[2]], R[chain[2]])   # the distal bone rides along
                    P[chain[2]] = P[chain[1]] + np.einsum("tij,j->ti", R[chain[1]], child_offset(chain[1], chain[2]))
                    changed.update((chain[1], chain[2]))
    # locals for every bone whose world rotation or whose parent's rotation changed
    local = retargeted.local_rotations.copy()
    target_globals = retargeted.target_globals.copy()
    affected = set(changed) | {c for c, p in enumerate(parents) if p in changed}
    for i in sorted(affected):
        p = parents[i]
        rel = rest[p, :3, :3].T @ rest[i, :3, :3]
        local[:, i] = np.swapaxes(R[p] @ rel, -1, -2) @ R[i]
        if i in changed:
            target_globals[:, i] = R[i]
    options = dict(retargeted.options, hand_compensation=dict(version="hand-v2", model_sha256=model.sha256(),
                                                              thumb=thumb, fingers=fingers, knuckles=knuckles,
                                                              blend=blend, thumb_lengths=thumb_lengths,
                                                              contact=contact, side=side,
                                                              ratios=None if ratios is None else [round(float(r), 6) for r in ratios]))
    return replace(retargeted, local_rotations=local, target_globals=target_globals, options=options)
