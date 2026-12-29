"""Anatomical hand fitting for the avatar (DEVELOPMENT prototype; opt-in; off by default; no pinned file changes).

Design D1 of ``docs/research/hand_redesign.md``: instead of copying each finger bone's *direction* onto a rigid palm
(the production retarget) and then patching the palm (V4, :mod:`.compensation`), solve the hand's joint angles so the
rig's hand reproduces the *positions and relations* the state describes, under anatomical joint limits. Also a PREVIEW
of design D2 (a rebuilt hand rig) for the landmark reader.

**Degrees of freedom** (rotations of the rig's existing hand bones; every bone ``L = Rx(a) Rz(b)`` in its own rest
frame, a 2-DoF swing that can point the bone anywhere, so the production direction copy is exactly representable and
is the starting point; ``+a`` is flexion towards the palm for every bone below, checked on the rig):
- thumb CMC (``finger1-1``), thumb MCP (``finger1-2``), thumb IP (``finger1-3``);
- ring and little metacarpals (``metacarpal3``/``metacarpal4``): flexion only, 0-20 deg and 0-27 deg (the palm's
  distal arch, "cupping"; El-Shennawy et al. 2001); index and middle metacarpals stay rigid;
- each finger's MCP, PIP and DIP.
Anatomical limits are soft penalties (``JOINTS``, ``w_limit``): flexion ranges, little sideways bend at the PIP/DIP
and thumb IP (hinges), limited MCP abduction. **They are off by default**: on the rig's bone axes the transferred
real PIP flexion carries a steady sideways component (median about -0.3 rad; outside a +-0.2 rad hinge on 57-72% of
frames of a development clip), i.e. real fingers flex about oblique axes (flexed fingers converge towards the
thenar) that the rig's axes do not follow. Limits must wait for joint axes calibrated from data (design D2).
The axial roll of the thumb (pronation with opposition) does not move any landmark,
so the landmark objective cannot set it; it is left as the direction copy gives it (D2 must add it on the mesh).

**Skeleton** (``HandSkeleton.from_rig``):
- defaults: the rig's own bone heads and lengths. Output is local rotations of existing bones, so the current renderer
  draws it unchanged (``renderable``; the fingertip is the oracle's fixed 0.2 dm along the last bone);
- ``cmc``: the thumb CMC moved to a given palm position (MediaPipe's median point 1); ``proportions="mediapipe"``:
  thumb and finger joints at MediaPipe's median bone proportions (``ratios``); ``"redistributed"``: each finger keeps
  the rig mesh's own length (MCP or CMC to the mesh fingertip) with its joints spaced in MediaPipe's proportions, i.e.
  joints moved inside today's mesh. Any of these is a D2 PREVIEW for the landmark reader only: nothing renders it until
  the mesh is re-rigged.

**Objective** (least squares, per frame, Levenberg-Marquardt with a numeric Jacobian, batched over frames), in each
hand's own palm frame (x along 17 -> 5, y towards 9; wrist -> middle-MCP units). Every term is optional (weights in
``FitOptions``):
- ``w_abs``: palm-frame positions of every finger chain point (where the hand's points are, as the reader sees them);
- ``w_shape``: chain points relative to their finger's base, the target's offsets scaled by the ratio of chain lengths;
- ``w_thumb``: the thumb's MCP, IP and tip palm-frame positions (across the palm for S/E/M/N, beside it for A, between
  index and middle for T);
- ``w_relation``: thumb tip -> each fingertip and PIP vectors (DexPilot-style task-space vectors, Handa et al. 2020).
  With ``contact``, a pair closer than ``contact`` in the target is pulled to a ``contact_gap`` on the rig (E, O, D,
  F: fingertips on the thumb) and a pair beyond ``2 contact`` is weighted down;
- ``w_arch``: knuckles 13 and 17 (only the ring and little metacarpals move; with ``arch_index`` also knuckle 5 and
  the index metacarpal, as V4's arch moves it);
- ``w_prior_*``: a pull towards the direction copy (thumb and fingers separately), and the limit penalties.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..data_engineering.landmark_kinematics import frame_from_axes

VERSION = "anatomical-hand-v1"
FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
CHAIN_POINTS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))
BONES = ((0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20))
TIP_LENGTH = 0.2                      # the oracle's fixed fingertip offset along the last bone (rest_landmarks)

#: bone (side suffix added) -> (number of angles: 2 = (a, b), 1 = a only; lower (a, b); upper (a, b)), radians from the
#: rig's rest. Soft limits; generous where MediaPipe and the rig disagree about axes.
JOINTS = {
    "finger1-1": (2, (-0.80, -0.90), (1.10, 0.90)),         # thumb CMC: flexion/opposition, abduction
    "finger1-2": (2, (-0.40, -0.30), (1.20, 0.30)),         # thumb MCP
    "finger1-3": (2, (-0.40, -0.20), (1.40, 0.20)),         # thumb IP (a hinge: little sideways bend)
    "metacarpal3": (1, (0.0, 0.0), (0.35, 0.0)),            # ring CMC flexion (arch)
    "metacarpal4": (1, (0.0, 0.0), (0.47, 0.0)),            # little CMC flexion (arch)
    **{f"finger{k}-1": (2, (-0.55, -0.45), (1.75, 0.45)) for k in (2, 3, 4, 5)},     # MCP
    **{f"finger{k}-2": (2, (-0.15, -0.20), (1.95, 0.20)) for k in (2, 3, 4, 5)},     # PIP (hinge)
    **{f"finger{k}-3": (2, (-0.30, -0.20), (1.50, 0.20)) for k in (2, 3, 4, 5)},     # DIP (hinge)
}
THUMB_BONES = ("finger1-1", "finger1-2", "finger1-3")
#: hand bones in parent-before-child order (wrist first; its global pose is taken from the posed rig).
HAND_BONES = ("wrist", "finger1-1", "finger1-2", "finger1-3", "metacarpal1", "finger2-1", "finger2-2", "finger2-3",
              "metacarpal2", "finger3-1", "finger3-2", "finger3-3", "metacarpal3", "finger4-1", "finger4-2",
              "finger4-3", "metacarpal4", "finger5-1", "finger5-2", "finger5-3")
#: 21 MediaPipe points -> (bone whose head it is, or (bone, "tip")).
POINT_BONES = ("wrist", "finger1-1", "finger1-2", "finger1-3", ("finger1-3", "tip"),
               *[b for k in (2, 3, 4, 5)
                 for b in (f"finger{k}-1", f"finger{k}-2", f"finger{k}-3", (f"finger{k}-3", "tip"))])


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 0, n, 1.)


def palm_frame(points: np.ndarray) -> np.ndarray:
    """(..., 3, 3) palm frames (columns x, y, z) of (..., 21, 3) hands: x along 17 -> 5, y towards 9 (swing IK)."""
    return frame_from_axes(points[..., 5, :] - points[..., 17, :], points[..., 9, :] - points[..., 0, :])[0]


def to_palm(points: np.ndarray) -> np.ndarray:
    """(T, 21, 3) wrist-relative palm-frame coordinates in wrist -> middle-MCP units."""
    f = palm_frame(points)
    rel = points - points[:, :1]
    unit = np.linalg.norm(rel[:, 9], axis=-1)[:, None, None]
    return np.einsum("tji,tkj->tki", f, rel) / np.where(unit > 0, unit, 1.)


@dataclass
class HandSkeleton:
    """A right or left hand of the rig (hand bones only), possibly with relocated pivots (see module doc)."""
    side: str
    names: tuple
    parents: np.ndarray            # index into names (-1 for the wrist)
    rel: np.ndarray                # (B, 3, 3) Rest_parentᵀ Rest_bone
    offset: np.ndarray             # (B, 3) head offset in the parent's rest frame
    tip: np.ndarray                # (5,) fingertip length along the last bone, per finger
    palm_rest: np.ndarray          # (3, 3) the rest palm frame in the wrist's rest frame
    l09: float
    renderable: bool = True        # False once a pivot or length differs from the rig's
    rig_index: dict = field(default_factory=dict)
    description: dict = field(default_factory=dict)

    @classmethod
    def from_rig(cls, rig, side: str = "Right", *, cmc: np.ndarray | None = None, proportions: str = "rig",
                 ratios: np.ndarray | None = None, mesh_tips: np.ndarray | None = None,
                 tip: str = "oracle") -> "HandSkeleton":
        """``cmc``: (3,) the thumb CMC (point 1) in palm-frame units, right-hand convention (mirrored for a left
        hand), e.g. MediaPipe's median; ``proportions``: "rig", "mediapipe" (``ratios``: (20,) MediaPipe bone length /
        wrist -> middle-MCP, ``reports/hand_transfer_bone_ratios.json``), "mediapipe-fingers" (the four fingers only;
        the rig's own thumb) or "redistributed" (``ratios`` and
        ``mesh_tips``: (5,) :func:`mesh_finger_lengths`); ``tip``: "oracle" (0.2 dm along the last bone, as the rig
        oracle and ``retarget.rest_landmarks``) or "mesh" (to the mesh fingertip; with ``proportions="rig"`` only)."""
        s = side[0]
        names = tuple(f"{b}.{s}" for b in HAND_BONES)
        index = {n: i for i, n in enumerate(rig.bone_names)}
        rest_all = rig.rest_globals.detach().cpu().numpy()
        rid = [index[n] for n in names]
        rest = rest_all[rid]
        parents = np.array([-1] + [names.index(rig.bone_names[rig.parents[i]]) for i in rid[1:]])
        rel = np.stack([np.eye(3) if p < 0 else rest[p, :3, :3].T @ rest[b, :3, :3] for b, p in enumerate(parents)])
        offset = np.stack([np.zeros(3) if p < 0 else rest[p, :3, :3].T @ (rest[b, :3, 3] - rest[p, :3, 3])
                           for b, p in enumerate(parents)])
        pts = np.zeros((21, 3))
        for k, pb in enumerate(POINT_BONES):
            b = names.index(f"{pb[0] if isinstance(pb, tuple) else pb}.{s}")
            pts[k] = rest[b, :3, 3] + (TIP_LENGTH * rest[b, :3, 1] if isinstance(pb, tuple) else 0.)
        l09 = float(np.linalg.norm(pts[9] - pts[0]))
        palm_rest = rest[0, :3, :3].T @ palm_frame(pts[None])[0]
        skel = cls(side, names, parents, rel, offset, np.full(5, TIP_LENGTH), palm_rest, l09, True,
                   {n: index[n] for n in names}, dict(cmc=None if cmc is None else [float(v) for v in cmc],
                                                      proportions=proportions))
        flip = np.array([1., 1., -1.]) if side == "Left" else np.ones(3)
        if cmc is not None:                          # the thumb base where MediaPipe puts point 1 (wrist frame)
            skel.offset[names.index(f"finger1-1.{s}")] = palm_rest @ (np.asarray(cmc, dtype=np.float64) * flip) * l09
            skel.renderable = False
        if proportions == "rig":
            if tip == "mesh":                         # today's joints, fingertips where the mesh ends
                skel.tip = mesh_tip_lengths(rig, side) * l09
                skel.renderable = False
            skel.description["tip"] = tip
            return skel
        if ratios is None:
            raise ValueError("relocated joints need MediaPipe bone ratios")
        ratio = dict(zip(BONES, np.asarray(ratios, dtype=np.float64)))
        for f_i, chain in enumerate(CHAIN_POINTS):
            if proportions == "mediapipe-fingers" and f_i == 0:
                continue                              # the rig's own thumb
            bones = [names.index(f"finger{f_i + 1}-{q}.{s}") for q in (1, 2, 3)]
            want = np.array([ratio[(a, b)] for a, b in zip(chain[:-1], chain[1:])]) * l09
            if proportions == "redistributed":
                if mesh_tips is None:
                    raise ValueError("redistributed joints need the mesh finger lengths")
                want = want / want.sum() * mesh_tips[f_i] * l09
            elif proportions not in ("mediapipe", "mediapipe-fingers"):
                raise ValueError(f"unknown proportions {proportions!r}")
            for k in (1, 2):                          # child heads along the parent bone's own rest direction
                c = bones[k]
                skel.offset[c] = skel.offset[c] / np.linalg.norm(skel.offset[c]) * want[k - 1]
            skel.tip[f_i] = want[2]
        skel.renderable = False
        return skel

    def fk(self, wrist_rot: np.ndarray, wrist_pos: np.ndarray, local: np.ndarray):
        """(T, B, 3, 3) world rotations and (T, B, 3) heads from the wrist's world pose and (T, B, 3, 3) locals
        (``R_b = R_p Rel_b L_b``; ``P_b = P_p + R_p offset_b``, as MakeHumanRig.pose)."""
        T, B = local.shape[:2]
        R = np.empty((T, B, 3, 3))
        P = np.empty((T, B, 3))
        R[:, 0], P[:, 0] = wrist_rot, wrist_pos
        for b in range(1, B):
            p = self.parents[b]
            R[:, b] = R[:, p] @ self.rel[b] @ local[:, b]
            P[:, b] = P[:, p] + np.einsum("tij,j->ti", R[:, p], self.offset[b])
        return R, P

    def points(self, R: np.ndarray, P: np.ndarray) -> np.ndarray:
        """(T, 21, 3) MediaPipe-indexed points (fingertips at ``tip`` along the last bone)."""
        s = self.side[0]
        out = np.empty((len(R), 21, 3))
        for k, pb in enumerate(POINT_BONES):
            if isinstance(pb, tuple):
                b = self.names.index(f"{pb[0]}.{s}")
                out[:, k] = P[:, b] + self.tip[(k - 4) // 4] * R[:, b, :, 1]
            else:
                out[:, k] = P[:, self.names.index(f"{pb}.{s}")]
        return out


def swing_matrices(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(..., 3, 3) ``Rx(a) Rz(b)``: the bone's y axis goes to (-sin b, cos b cos a, cos b sin a)."""
    ca, sa, cb, sb = np.cos(a), np.sin(a), np.cos(b), np.sin(b)
    m = np.zeros(a.shape + (3, 3))
    m[..., 0, 0], m[..., 0, 1] = cb, -sb
    m[..., 1, 0], m[..., 1, 1], m[..., 1, 2] = ca * sb, ca * cb, -sa
    m[..., 2, 0], m[..., 2, 1], m[..., 2, 2] = sa * sb, sa * cb, ca
    return m


def swing_angles(direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(a, b) with ``Rx(a) Rz(b) y`` = the unit ``direction`` (bone-rest coordinates)."""
    d = _unit(direction)
    return np.arctan2(d[..., 2], d[..., 1]), -np.arcsin(np.clip(d[..., 0], -1., 1.))


@dataclass(frozen=True)
class FitOptions:
    w_abs: float = 0.0                        # palm-frame positions of the finger chain points
    w_shape: float = 0.0                      # chain points relative to the finger base, scaled by chain length
    w_thumb: float = 1.0                      # thumb MCP, IP, tip palm-frame positions
    w_relation: float = 0.0                   # thumb tip -> fingertip and PIP vectors
    w_arch: float = 0.5                       # knuckles 13, 17 palm-frame positions
    w_prior_thumb: float = 0.02               # per radian from the direction copy
    w_prior_fingers: float = 0.3
    w_limit: float = 0.0                      # per radian beyond a soft limit (off: see the module doc, Limits)
    contact: float | None = None              # contact distance (palm units) for the DexPilot-style switch
    contact_gap: float = 0.08                 # the rig gap a contact pair is pulled to (palm units)
    w_contact: float = 1.5
    arch_index: bool = False                  # also flex the index metacarpal (+-0.2 rad) and fit knuckle 5
    # D3 relational thumb targets: rig (a - b) towards a given per-frame palm offset, for each (a, b) pair
    w_thumb_rel: float = 0.0
    thumb_rel_pairs: tuple = ((4, 6), (4, 10), (4, 5), (3, 6))
    # True: the relations' finger points are held where the start (direction copy) puts them, so only the thumb
    # moves to meet them (otherwise the solver may move the fingers towards the thumb)
    thumb_rel_fixed_fingers: bool = True
    # a soft cap on how far any angle may move from the direction copy (radians; None: no cap)
    max_dev: float | None = None
    w_max_dev: float = 3.0
    # skin floor (palm units): rig joints of each pair kept at least this far apart, the summed skin thickness at the
    # thumb and fingertip pads (the relations are learned on landmarks that sit ON the skin; the rig's joints sit
    # inside the mesh, so a landmark contact asks the joints to interpenetrate and closes the O aperture on the mesh)
    skin_floor: float | None = None
    floor_pairs: tuple = ((4, 8), (4, 12), (4, 16), (4, 20), (3, 8), (3, 12), (4, 7), (4, 11))
    w_floor: float = 3.0
    # anatomical soft limits on the fitted POINTS: ((joint, axis (3,), a_lo, a_hi, b_lo, b_hi), ...) radians, axes and
    # joints as signtranslator.avatar_v2.axes (calibrated from data, so independent of the rig's own bone axes)
    limits: tuple = ()
    w_limit_anat: float = 0.0
    iterations: int = 20


class HandFitter:
    """Batched Levenberg-Marquardt over frames on the JOINTS angles of a :class:`HandSkeleton`."""

    def __init__(self, skel: HandSkeleton, options: FitOptions = FitOptions()):
        self.skel, self.opt = skel, options
        s = skel.side[0]
        table = dict(JOINTS, **({"metacarpal1": (1, (-0.2, 0.0), (0.2, 0.0))} if options.arch_index else {}))
        self.joints = [(skel.names.index(f"{j}.{s}"), *table[j]) for j in table]
        self.arch_points = [5, 13, 17] if options.arch_index else [13, 17]
        self.slices, n = [], 0
        for _, k, _, _ in self.joints:
            self.slices.append(slice(n, n + k))
            n += k
        self.n = n
        self.lo = np.concatenate([np.asarray(lo[:k]) for _, k, lo, _ in self.joints])
        self.hi = np.concatenate([np.asarray(hi[:k]) for _, k, _, hi in self.joints])
        self.prior = np.concatenate([np.full(k, options.w_prior_thumb if skel.names[b].split(".")[0] in THUMB_BONES
                                             else options.w_prior_fingers) for b, k, _, _ in self.joints])

    def init_params(self, base_local: np.ndarray, wrist_rot: np.ndarray) -> np.ndarray:
        """Angles that reproduce every bone DIRECTION of the given locals exactly (bones placed parent first, each
        aimed at its world direction under the parent's new frame); 1-angle joints keep only their flexion."""
        R_dir, _ = self.skel.fk(wrist_rot, np.zeros((len(wrist_rot), 3)), base_local)
        theta = np.zeros((len(base_local), self.n))
        local = base_local.copy()
        by_bone = {b: (k, sl) for (b, k, _, _), sl in zip(self.joints, self.slices)}
        R = np.empty_like(R_dir)
        R[:, 0] = wrist_rot
        for b in range(1, len(self.skel.names)):
            p = self.skel.parents[b]
            if b in by_bone:
                k, sl = by_bone[b]
                frame = R[:, p] @ self.skel.rel[b]
                a, bb = swing_angles(np.einsum("tji,tj->ti", frame, R_dir[:, b, :, 1]))
                theta[:, sl] = np.stack([a, bb], 1)[:, :k]
                local[:, b] = swing_matrices(a, bb if k == 2 else np.zeros_like(a))
            R[:, b] = R[:, p] @ self.skel.rel[b] @ local[:, b]
        return theta

    def locals(self, base_local: np.ndarray, theta: np.ndarray) -> np.ndarray:
        local = base_local.copy()
        for (b, k, _, _), sl in zip(self.joints, self.slices):
            a = theta[:, sl.start]
            local[:, b] = swing_matrices(a, theta[:, sl.start + 1] if k == 2 else np.zeros_like(a))
        return local

    def palm_points(self, wrist_rot, wrist_pos, local):
        """(T, 21, 3) the skeleton's points in its wrist-carried rest palm frame (wrist -> middle-MCP units)."""
        R, P = self.skel.fk(wrist_rot, wrist_pos, local)
        pts = self.skel.points(R, P)
        frame = wrist_rot @ self.skel.palm_rest
        return np.einsum("tji,tkj->tki", frame, pts - pts[:, :1]) / self.skel.l09

    def residuals(self, theta, base_local, wrist_rot, wrist_pos, target, theta0, plan):
        o = self.opt
        rig = self.palm_points(wrist_rot, wrist_pos, self.locals(base_local, theta))
        T = len(theta)
        res = []
        fingers = [j for ch in CHAIN_POINTS[1:] for j in ch[1:]]
        if o.w_abs:
            res.append(o.w_abs * (rig[:, fingers] - target[:, fingers]).reshape(T, -1))
        if o.w_shape:
            for f_i, chain in enumerate(CHAIN_POINTS):
                base = chain[0]
                want = rig[:, base, None] + plan["scale"][:, f_i, None, None] * (target[:, chain[1:]]
                                                                                 - target[:, base, None])
                res.append(o.w_shape * (rig[:, chain[1:]] - want).reshape(T, -1))
        if o.w_thumb:
            res.append(o.w_thumb * (rig[:, 2:5] - target[:, 2:5]).reshape(T, -1))
        if o.w_relation or o.contact is not None:
            rel_rig = rig[:, plan["rel_points"]] - rig[:, 4:5]
            res.append((plan["rel_weight"][..., None] * (rel_rig - plan["rel_want"])).reshape(T, -1))
        if o.w_arch:
            res.append(o.w_arch * (rig[:, self.arch_points] - target[:, self.arch_points]).reshape(T, -1))
        if o.w_thumb_rel:
            ref = plan["rig0"] if o.thumb_rel_fixed_fingers else rig
            for k, (a, b) in enumerate(o.thumb_rel_pairs):
                res.append(o.w_thumb_rel * (rig[:, a] - ref[:, b] - plan["relations"][:, k]))
        if o.max_dev is not None:
            res.append(o.w_max_dev * np.maximum(np.abs(theta - theta0) - o.max_dev, 0.))
        if o.skin_floor is not None:
            a_idx, b_idx = zip(*o.floor_pairs)
            gap = np.linalg.norm(rig[:, list(a_idx)] - rig[:, list(b_idx)], axis=-1)
            res.append(o.w_floor * np.maximum(o.skin_floor - gap, 0.))
        if o.w_limit_anat and o.limits:
            from ..avatar_v2.axes import joint_angles
            from .compensation import _side_flip
            right = rig * _side_flip(self.skel.side)              # the calibration's right-hand convention
            for joint, axis, a_lo, a_hi, b_lo, b_hi in o.limits:
                a, b = joint_angles(right, joint, np.asarray(axis))
                res.append(o.w_limit_anat * np.stack([np.maximum(a - a_hi, 0.) + np.maximum(a_lo - a, 0.),
                                                      np.maximum(b - b_hi, 0.) + np.maximum(b_lo - b, 0.)], 1))
        res.append(self.prior * (theta - theta0))
        res.append(o.w_limit * (np.maximum(theta - self.hi, 0.) + np.maximum(self.lo - theta, 0.)))
        return np.concatenate(res, axis=1)

    def plan(self, target: np.ndarray, rig0: np.ndarray) -> dict:
        """Per-frame constants: chain-length scales and the thumb-relation targets and weights (contact switch)."""
        o = self.opt

        def chain_len(h, ch):
            return sum(np.linalg.norm(h[:, b] - h[:, a], axis=-1) for a, b in zip(ch[:-1], ch[1:]))
        scale = np.stack([chain_len(rig0, ch) / np.maximum(chain_len(target, ch), 1e-6) for ch in CHAIN_POINTS], 1)
        rel_points = [8, 12, 16, 20, 6, 10, 14, 18]
        vec = target[:, rel_points] - target[:, 4:5]
        dist = np.linalg.norm(vec, axis=-1)
        want = vec * scale[:, 1:].mean(1)[:, None, None]
        weight = np.full(dist.shape, o.w_relation)
        if o.contact is not None:
            near = dist < o.contact
            want = np.where(near[..., None], _unit(vec) * o.contact_gap, want)
            weight = np.where(near, o.w_contact, np.where(dist > 2 * o.contact, 0.3 * o.w_relation, weight))
        return dict(scale=scale, rel_points=rel_points, rel_want=want, rel_weight=weight)

    def fit(self, base_local, wrist_rot, wrist_pos, target, relations=None):
        """Solve; returns (theta, locals, info). ``target``: (T, 21, 3) palm-frame hand (wrist -> middle-MCP units);
        ``relations``: (T, K, 3) palm-frame offsets for ``thumb_rel_pairs`` (needed when ``w_thumb_rel``)."""
        T = len(base_local)
        theta0 = self.init_params(base_local, wrist_rot)
        theta = theta0.copy()
        rig0 = self.palm_points(wrist_rot, wrist_pos, self.locals(base_local, theta))
        plan = self.plan(target, rig0)
        plan["rig0"] = rig0
        if self.opt.w_thumb_rel:
            if relations is None or relations.shape != (T, len(self.opt.thumb_rel_pairs), 3):
                raise ValueError("w_thumb_rel needs (T, K, 3) relations for thumb_rel_pairs")
            plan["relations"] = relations
        args = (base_local, wrist_rot, wrist_pos, target, theta0, plan)
        r = self.residuals(theta, *args)
        cost = (r ** 2).sum(1)
        cost_start = cost.copy()
        mu = np.full(T, 1e-2)
        eps = 1e-6
        for _ in range(self.opt.iterations):
            J = np.empty((T, r.shape[1], self.n))
            for k in range(self.n):
                d = np.zeros(self.n)
                d[k] = eps
                J[:, :, k] = (self.residuals(theta + d, *args) - r) / eps
            JtJ = np.einsum("tmi,tmj->tij", J, J)
            g = np.einsum("tmi,tm->ti", J, r)
            A = JtJ + mu[:, None, None] * np.eye(self.n) * (1e-6 + np.einsum("tii->ti", JtJ))[:, :, None]
            step = -np.linalg.solve(A, g[..., None])[..., 0]
            cand = theta + step
            r_c = self.residuals(cand, *args)
            c_c = (r_c ** 2).sum(1)
            better = c_c < cost
            theta = np.where(better[:, None], cand, theta)
            r = np.where(better[:, None], r_c, r)
            cost = np.where(better, c_c, cost)
            mu = np.where(better, mu * 0.3, mu * 10.)
            if np.all(np.abs(step).max(1) < 1e-7):
                break
        return theta, self.locals(base_local, theta), dict(cost_start=cost_start, cost=cost, theta0=theta0)


# ---- targets ----------------------------------------------------------------------------------------------------

def state_target_hand(canonical, model, ratios: np.ndarray, side: str = "Right",
                      offsets: np.ndarray | None = None) -> np.ndarray:
    """(T, 21, 3) the hand a state describes on a MediaPipe-like palm, in its palm frame (wrist -> middle-MCP units):
    points 1, 5, 13, 17 from the palm-offset model, 9 at (0, 1, 0) of the swing frame, each chain along the state's bone
    directions with MediaPipe's median proportions. Generated states carry only rotations; this is what they mean.
    The frame is the swing IK's (x exactly along 17 -> 5), the one the palm model was fitted in. ``model`` is the V4
    palm model or a :mod:`.palm_model_v2` model (``feature_set="all"``); ``offsets`` (T, 12), right-hand convention,
    replaces the model (e.g. a source's true palm offsets, an upper bound)."""
    from ..avatar_render.retarget import CANONICAL_REST
    from .compensation import TARGET_POINTS, _side_flip, features_from_canonical
    w = canonical.world
    frame = w[f"{side}Hand"]
    T = len(frame)
    flip = _side_flip(side)
    if offsets is None:
        if getattr(model, "kind", "") == "thumb-relations":
            raise ValueError("a thumb-relations model is not a palm-offset model")
        if getattr(model, "feature_set", "v1") == "all":
            from .palm_model_v2 import features_all_from_canonical as features
        else:
            features = features_from_canonical
        offsets = model.predict(features(canonical, side))
    offsets = np.asarray(offsets).reshape(T, len(TARGET_POINTS), 3)                    # right-hand convention
    ratio = dict(zip(BONES, np.asarray(ratios, dtype=np.float64)))
    hand = np.zeros((T, 21, 3))
    for k, point in enumerate(TARGET_POINTS):
        hand[:, point] = offsets[:, k]
    # The frame is x-primary (x exactly along 17 -> 5, z = x × (9 - 0)), so point 9 lies in the x-y plane at unit
    # distance but not on y; the model does not predict it: take its x halfway between the index and ring knuckles.
    x9 = np.clip(0.5 * (hand[:, 5, 0] + hand[:, 13, 0]), -0.9, 0.9)
    hand[:, 9] = np.stack([x9, np.sqrt(1. - x9 ** 2), np.zeros(T)], 1)
    for f_i, finger in enumerate(FINGERS):
        pts = CHAIN_POINTS[f_i]
        for k in range(3):
            j = f"{side}Hand{finger}{k + 1}"
            d = np.einsum("tji,tj->ti", frame, w[j] @ CANONICAL_REST[j]) * flip    # palm-frame direction (right-hand)
            hand[:, pts[k + 1]] = hand[:, pts[k]] + d * ratio[(pts[k], pts[k + 1])]
    return hand * flip                                                           # this hand's own palm frame


def fit_motion(rig, retargeted, target_palm: np.ndarray, *, side: str = "Right", skel: HandSkeleton | None = None,
               options: FitOptions = FitOptions(), relations: np.ndarray | None = None):
    """Fit the rig hand (``skel``, default: the rig's own pivots) to ``target_palm`` (T, 21, 3).

    ``target_palm`` all-NaN (or a frame of NaN) leaves those frames at the direction copy (on ``skel``).
    Returns (motion, points, info): for a renderable skeleton the retargeted motion with the fitted hand-bone local
    rotations (the current renderer draws it as is); otherwise the motion unchanged and only ``points`` (T, 21, 3,
    rig world) carry the fit (a D2 preview for the landmark reader)."""
    from ..avatar_render.motion_quality import forward_kinematics
    skel = skel or HandSkeleton.from_rig(rig, side)
    ids = [skel.rig_index[n] for n in skel.names]
    g = forward_kinematics(rig, retargeted.local_rotations)
    wrist_rot, wrist_pos = g[:, ids[0], :3, :3], g[:, ids[0], :3, 3]
    base_local = retargeted.local_rotations[:, ids].copy()
    fitter = HandFitter(skel, options)
    ok = np.isfinite(target_palm).all(axis=(1, 2))
    if relations is not None:
        ok &= np.isfinite(relations).all(axis=(1, 2))
    local = base_local.copy()
    info = dict(frames=int(ok.sum()))
    if ok.any():
        _, loc, inf = fitter.fit(base_local[ok], wrist_rot[ok], wrist_pos[ok], target_palm[ok],
                                 None if relations is None else relations[ok])
        local[ok] = loc
        info.update(cost_start=float(np.median(inf["cost_start"])), cost=float(np.median(inf["cost"])))
    R, P = skel.fk(wrist_rot, wrist_pos, local)
    points = skel.points(R, P)
    if not skel.renderable:
        return retargeted, points, info
    out = retargeted.local_rotations.copy()
    out[:, ids[1:]] = local[:, 1:]
    target_globals = retargeted.target_globals.copy()
    target_globals[:, ids] = R
    record = dict(retargeted.options.get("anatomical_hand", {}))        # one entry per hand fitted
    record[side] = dict(version=VERSION, **{k: getattr(options, k) for k in FitOptions.__dataclass_fields__})
    options_rec = dict(retargeted.options, anatomical_hand=record)
    return replace(retargeted, local_rotations=out, target_globals=target_globals, options=options_rec), points, info


def mesh_tip_lengths(rig, side: str = "Right") -> np.ndarray:
    """(5,) per finger: the last bone's head to the furthest mesh vertex it dominates, along the bone, in wrist ->
    middle-MCP units of the rig (the oracle uses a fixed 0.2 dm instead)."""
    s = side[0]
    index = {n: i for i, n in enumerate(rig.bone_names)}
    rest = rig.rest_globals.detach().cpu().numpy()
    v = rig.rest_vertices.detach().cpu().numpy()
    dom = rig.weights.detach().cpu().numpy().argmax(1)
    l09 = np.linalg.norm(rest[index[f"finger3-1.{s}"], :3, 3] - rest[index[f"wrist.{s}"], :3, 3])
    out = []
    for k in range(1, 6):
        last = index[f"finger{k}-3.{s}"]
        out.append(float(((v[dom == last] - rest[last, :3, 3]) @ _unit(rest[last, :3, 1])).max()) / l09)
    return np.asarray(out)


def mesh_finger_lengths(rig, side: str = "Right") -> np.ndarray:
    """(5,) per finger: MCP (thumb: CMC) to the furthest mesh vertex dominated by the last bone, along the chain, in
    wrist -> middle-MCP units of the rig (the mesh's own finger length)."""
    s = side[0]
    index = {n: i for i, n in enumerate(rig.bone_names)}
    rest = rig.rest_globals.detach().cpu().numpy()
    v = rig.rest_vertices.detach().cpu().numpy()
    w = rig.weights.detach().cpu().numpy()
    dom = w.argmax(1)
    l09 = np.linalg.norm(rest[index[f"finger3-1.{s}"], :3, 3] - rest[index[f"wrist.{s}"], :3, 3])
    out = []
    for k in range(1, 6):
        heads = [rest[index[f"finger{k}-{q}.{s}"], :3, 3] for q in (1, 2, 3)]
        last = index[f"finger{k}-3.{s}"]
        ax = _unit(rest[last, :3, 1])
        reach = float(((v[dom == last] - heads[2]) @ ax).max())
        out.append((np.linalg.norm(heads[1] - heads[0]) + np.linalg.norm(heads[2] - heads[1]) + reach) / l09)
    return np.asarray(out)


__all__ = ["HandSkeleton", "HandFitter", "FitOptions", "JOINTS", "state_target_hand", "fit_motion", "to_palm",
           "palm_frame", "mesh_finger_lengths", "mesh_tip_lengths", "swing_matrices", "swing_angles", "VERSION"]
