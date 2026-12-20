"""Third hand path: SignAvatars' SMPL-X hands on the monocular How2Sign state.

SignAvatars (Yu et al., arXiv:2310.20436; CC BY-NC-SA 4.0, research only, never redistributed) holds per-frame SMPL-X
fits of How2Sign's train-partition front clips. This module reads them without executing them
(:mod:`safe_pickle`), recovers each hand's 21 points by SMPL-X forward kinematics, and turns them into the canonical
``left_hand``/``right_hand`` channels by **the same swing IK as the monocular and two-view paths**
(:func:`finger_rotations` repeats ``video_landmarks.solve_rotations``' hand step and is tested bit-identical to it). So
the three paths differ only in where the hand points come from. Every other channel, including the wrist (``body``'s
``LeftHand``/``RightHand``), is the monocular state's, untouched, unless ``wrist=True`` asks for SignAvatars' wrist.

**Conventions, verified on the data (reports/w3_signavatars_path.md), not assumed.**

- ``smplx`` is (T, 182): global orient 0-2, body 3-65 (21 joints), **left hand 66-110, right hand 111-155** (15 joints
  each, axis-angle, full 45 values, not PCA), jaw 156-158, betas 159-168, expression 169-178, translation 179-181.
  ``unsmooth_smplx`` (T, 169) shares columns 0-158 (pose); its columns 159-168 are not betas and are never read, so
  the unsmoothed stream is posed with the smoothed fit's betas, expression and translation. Checked against SignAvatars' own projected keypoints
  (``pred_2d``): with this layout, the hand mean added and SMPL-X v1.1's standard fingertip vertices, the unsmoothed
  fit reprojects to them at 0.66 px (left) and 0.69 px (right), median of clip medians over D20's 500 clips; swapped
  hands give 6.0-6.6 px (fingertips 23-24 px) and a dropped mean 10.2-10.6 px (fingertips 34 px), worse on 1000 of 1000
  clip-hands; PCA coefficients give 4.5-5.8 px on the clip checked.
- **Hand pose is relative to the SMPL-X hand mean** (``flat_hand_mean=False``): the joint rotation is the stored
  value plus ``hands_mean{l,r}``.
- Joint order within a hand is SMPL-X's: index, middle, pinky, ring, thumb, three joints each, MCP to DIP (thumb: CMC,
  MCP, IP). Fingertips are vertices (``FINGERTIP_VERTICES``, the ``smplx`` package's ids, rechecked against
  ``pred_2d``).
- The camera is OpenCV's (x right, y down, z forward): a joint projects to ``focal * (X, Y) / Z + princpt`` in image
  pixels. Points enter the swing IK in the monocular path's y-up axes, ``(x, y, z) -> (x, -y, -z)`` (``Y_UP``).
- **Time.** Row ``i`` of a clip is video frame ``total_valid_index[i]``, at the clip's native rate. The monocular
  state's frame ``k`` is video frame ``k`` (its clock is the video's presentation timestamps), so the hands join the
  body by frame index; nothing is shifted or interpolated. MediaPipe's front pose landmarks trail the video by about
  half a frame (W1 review); on D20 the monocular forearm trails SignAvatars by about a third of a frame, while finger
  flexion peaks at lag 0 (reports/w3_signavatars_path.md). That offset is kept, not corrected.
- **Validity.** A hand's finger joints are valid on a frame only where SignAvatars' own flag for that hand is true, the
  frame has a SignAvatars row, and the swing IK is defined. Frames without a row are invalid with zero values, never
  guessed. A clip whose last row is not the video's last frame refuses (``video_frames``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
from pathlib import Path

import numpy as np
import torch

from ..pose.multichannel import MotionChannel, MultichannelMotion
from ..pose.rotations import matrix_to_rotation_6d, rotation_6d_to_matrix
from . import safe_pickle
from .landmark_kinematics import frame_from_axes, solve_chain
from .video_landmarks import BODY_LABELS, Y_UP, finger_joints

SMPLX_COLUMNS = dict(global_orient=(0, 3), body_pose=(3, 66), left_hand_pose=(66, 111), right_hand_pose=(111, 156),
                     jaw_pose=(156, 159), betas=(159, 169), expression=(169, 179), transl=(179, 182))
STREAM_WIDTH = {"smplx": 182, "unsmooth_smplx": 169}
REQUIRED_FIELDS = frozenset({"left_valid", "right_valid", "total_valid_index", "smplx", "unsmooth_smplx", "focal",
                             "princpt", "height", "width"})
OPTIONAL_FIELDS = frozenset({"2d", "pred_2d", "bb2img_trans"})
JOINTS = 55
PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 15, 15, 15, 20, 25, 26, 20, 28, 29,
           20, 31, 32, 20, 34, 35, 20, 37, 38, 21, 40, 41, 21, 43, 44, 21, 46, 47, 21, 49, 50, 21, 52, 53)
WRIST = {"Left": 20, "Right": 21}
HAND_BASE = {"Left": 25, "Right": 40}
SMPLX_FINGER = {"Index": 0, "Middle": 1, "Pinky": 2, "Ring": 3, "Thumb": 4}         # SMPL-X's order within a hand
MEDIAPIPE_FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")                   # MediaPipe's 21-point order
FINGERTIP_VERTICES = {"Left": dict(Thumb=5361, Index=4933, Middle=5058, Ring=5169, Pinky=5286),
                      "Right": dict(Thumb=8079, Index=7669, Middle=7794, Ring=7905, Pinky=8022)}
TIP_ORDER = tuple((side, f) for side in ("Left", "Right") for f in MEDIAPIPE_FINGERS)
SHAPE_DIRS, EXPRESSION_DIRS = 10, 10
CONVENTION = "signavatars-smplx-fk-swing-ik-y-up-v1"
FRAME = "signavatars-smplx-camera-y-up"
SOURCE_ID = "signavatars_how2sign_smplx"


@dataclass(frozen=True)
class SignAvatarsClip:
    """One SignAvatars How2Sign clip, as arrays. Row ``i`` is video frame ``frame_index[i]``."""

    smplx: np.ndarray            # (T, 182) float64, the smoothed fit
    unsmooth_smplx: np.ndarray   # (T, 169) float64, the per-frame fit
    left_valid: np.ndarray       # (T,) bool
    right_valid: np.ndarray      # (T,) bool
    frame_index: np.ndarray      # (T,) int64, strictly increasing, >= 0
    focal: np.ndarray            # (T, 2) pixels
    princpt: np.ndarray          # (T, 2) pixels
    image_size: tuple[int, int]  # (width, height)
    pred_2d: np.ndarray | None = None   # (T, 106, 2) SignAvatars' projection of its unsmoothed fit
    sha256: str | None = None

    def stream(self, name: str) -> np.ndarray:
        if name not in STREAM_WIDTH:
            raise ValueError(f"stream {name!r}")
        return self.smplx if name == "smplx" else self.unsmooth_smplx

    def hand_valid(self, side: str) -> np.ndarray:
        return {"Left": self.left_valid, "Right": self.right_valid}[side]


def read_clip(raw: bytes, *, expected_sha256: str | None = None) -> SignAvatarsClip:
    """A clip from its pickle bytes, by :func:`safe_pickle.load` (nothing executes), with every shape checked."""
    sha = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise ValueError("SignAvatars pickle hash mismatch")
    obj = safe_pickle.load(raw)
    if not isinstance(obj, dict) or not REQUIRED_FIELDS <= set(obj) <= REQUIRED_FIELDS | OPTIONAL_FIELDS:
        found = sorted(obj) if isinstance(obj, dict) else type(obj).__name__
        raise ValueError(f"unexpected SignAvatars fields: {found}")
    smplx, unsmooth = obj["smplx"], obj["unsmooth_smplx"]
    if not (isinstance(smplx, np.ndarray) and smplx.ndim == 2 and smplx.shape[1] == STREAM_WIDTH["smplx"]):
        raise ValueError("smplx must be (T, 182)")
    frames = smplx.shape[0]
    if not (isinstance(unsmooth, np.ndarray) and unsmooth.shape == (frames, STREAM_WIDTH["unsmooth_smplx"])):
        raise ValueError("unsmooth_smplx must be (T, 169)")
    flags = {}
    for side in ("left_valid", "right_valid"):
        v = obj[side]
        if not (isinstance(v, np.ndarray) and v.dtype == np.bool_ and v.shape == (frames,)):
            raise ValueError(f"{side} must be (T,) bool")
        flags[side] = v
    index = obj["total_valid_index"]
    if not (isinstance(index, np.ndarray) and index.dtype.kind == "i" and index.shape == (frames,)
            and (frames == 0 or (index[0] >= 0 and np.all(np.diff(index) > 0)))):
        raise ValueError("total_valid_index must be (T,) strictly increasing non-negative integers")
    for name in ("focal", "princpt"):
        if not (isinstance(obj[name], np.ndarray) and obj[name].shape == (frames, 2)):
            raise ValueError(f"{name} must be (T, 2)")
    width, height = obj["width"], obj["height"]
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise ValueError("width and height must be positive integers")
    values = [np.asarray(a, dtype=np.float64) for a in (smplx, unsmooth, obj["focal"], obj["princpt"])]
    if not all(np.isfinite(a).all() for a in values):
        raise ValueError("non-finite SignAvatars values")
    pred = obj.get("pred_2d")
    if pred is not None and not (isinstance(pred, np.ndarray) and pred.shape[0] == frames and pred.shape[2:] == (2,)):
        raise ValueError("pred_2d must be (T, K, 2)")
    return SignAvatarsClip(*values[:2], flags["left_valid"].copy(), flags["right_valid"].copy(),
                           index.astype(np.int64), *values[2:], (width, height),
                           None if pred is None else np.asarray(pred, dtype=np.float64), sha)


@dataclass(frozen=True)
class SmplxHandModel:
    """What SMPL-X forward kinematics of the joints and the ten fingertip vertices needs, from a v1.1 NPZ.

    Only arrays derived from the licensed model are held (rest joints and their shape/expression directions, and the
    fingertip vertices' template, directions, pose correctives and skinning weights); the model is read locally and
    never redistributed."""

    joints: np.ndarray           # (55, 3) rest joints of the template
    joint_dirs: np.ndarray       # (55, 3, 20) joint shift per beta (10) and expression (10) coefficient
    tips: np.ndarray             # (10, 3) fingertip vertices of the template, TIP_ORDER
    tip_dirs: np.ndarray         # (10, 3, 20)
    tip_posedirs: np.ndarray     # (10, 3, 486) pose correctives
    tip_weights: np.ndarray      # (10, 55) skinning weights
    hands_mean: dict             # side -> (45,)
    sha256: str

    @classmethod
    def from_npz(cls, path: Path, *, expected_sha256: str | None = None) -> "SmplxHandModel":
        payload = Path(path).read_bytes()
        sha = hashlib.sha256(payload).hexdigest()
        if expected_sha256 is not None and sha != expected_sha256:
            raise ValueError("SMPL-X model hash mismatch")
        import io
        with np.load(io.BytesIO(payload), allow_pickle=False) as z:
            parents = z["kintree_table"][0].astype(np.int64)
            parents[0] = -1
            if tuple(parents.tolist()) != PARENTS:
                raise ValueError("not the SMPL-X 55-joint tree")
            template = z["v_template"].astype(np.float64)
            regressor = z["J_regressor"].astype(np.float64)
            dirs = z["shapedirs"].astype(np.float64)
            if dirs.shape[2] < 300 + EXPRESSION_DIRS:
                raise ValueError("shapedirs without expression directions")
            dirs = np.concatenate((dirs[..., :SHAPE_DIRS], dirs[..., 300:300 + EXPRESSION_DIRS]), axis=2)
            tips = [FINGERTIP_VERTICES[s][f] for s, f in TIP_ORDER]
            return cls(joints=regressor @ template, joint_dirs=np.einsum("jv,vcd->jcd", regressor, dirs),
                       tips=template[tips], tip_dirs=dirs[tips], tip_posedirs=z["posedirs"].astype(np.float64)[tips],
                       tip_weights=z["weights"].astype(np.float64)[tips],
                       hands_mean={"Left": z["hands_meanl"].astype(np.float64),
                                   "Right": z["hands_meanr"].astype(np.float64)}, sha256=sha)


def rodrigues(axis_angle: np.ndarray) -> np.ndarray:
    """(..., 3) axis-angle to (..., 3, 3) rotation matrices; exact at zero."""
    theta = np.linalg.norm(axis_angle, axis=-1, keepdims=True)
    small = theta < 1e-8
    k = axis_angle / np.where(small, 1., theta)
    K = np.zeros(axis_angle.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 0] = -k[..., 2], k[..., 1], k[..., 2]
    K[..., 1, 2], K[..., 2, 0], K[..., 2, 1] = -k[..., 0], -k[..., 1], k[..., 0]
    s, c = np.sin(theta)[..., None], np.cos(theta)[..., None]
    out = np.eye(3) + s * K + (1. - c) * (K @ K)
    return np.where(small[..., None], np.eye(3), out)


def full_pose(vector: np.ndarray, model: SmplxHandModel) -> np.ndarray:
    """(T, 55, 3) SMPL-X axis-angle from a SignAvatars row block (either stream), hand mean added; eyes at rest."""
    vector = np.asarray(vector, dtype=np.float64)
    T = len(vector)
    out = np.zeros((T, JOINTS, 3))
    c = SMPLX_COLUMNS
    out[:, 0] = vector[:, slice(*c["global_orient"])]
    out[:, 1:22] = vector[:, slice(*c["body_pose"])].reshape(T, 21, 3)
    out[:, 22] = vector[:, slice(*c["jaw_pose"])]
    for side, key in (("Left", "left_hand_pose"), ("Right", "right_hand_pose")):
        base = HAND_BASE[side]
        out[:, base:base + 15] = (vector[:, slice(*c[key])] + model.hands_mean[side]).reshape(T, 15, 3)
    return out


def forward(model: SmplxHandModel, pose: np.ndarray, coefficients: np.ndarray | None = None):
    """Posed joints (T, 55, 3), joint world rotations (T, 55, 3, 3) and fingertips (T, 10, 3), model frame (no
    translation). ``coefficients`` (T, 20) are betas then expression; ``None`` is zeros."""
    T = len(pose)
    coefficients = np.zeros((T, SHAPE_DIRS + EXPRESSION_DIRS)) if coefficients is None else coefficients
    J = model.joints[None] + np.einsum("jcd,td->tjc", model.joint_dirs, coefficients)
    R = rodrigues(pose)
    world = np.zeros((T, JOINTS, 3, 3))
    position = np.zeros((T, JOINTS, 3))
    for j, p in enumerate(PARENTS):
        if p < 0:
            world[:, j], position[:, j] = R[:, j], J[:, j]
        else:
            world[:, j] = world[:, p] @ R[:, j]
            position[:, j] = position[:, p] + np.einsum("tab,tb->ta", world[:, p], J[:, j] - J[:, p])
    features = (R[:, 1:] - np.eye(3)).reshape(T, -1)
    rest = model.tips[None] + np.einsum("vcd,td->tvc", model.tip_dirs, coefficients) \
        + np.einsum("vcp,tp->tvc", model.tip_posedirs, features)
    offset = position - np.einsum("tjab,tjb->tja", world, J)          # G'_j translation
    rot = np.einsum("vj,tjab->tvab", model.tip_weights, world)
    trans = np.einsum("vj,tja->tva", model.tip_weights, offset)
    tips = np.einsum("tvab,tvb->tva", rot, rest) + trans
    return position, world, tips


def hand_points(position: np.ndarray, tips: np.ndarray, side: str) -> np.ndarray:
    """(T, 21, 3) one hand in MediaPipe's landmark order (wrist; thumb CMC, MCP, IP, tip; then index, middle, ring and
    pinky MCP, PIP, DIP, tip), in the frame ``position`` is in."""
    points = [position[:, WRIST[side]]]
    for finger in MEDIAPIPE_FINGERS:
        base = HAND_BASE[side] + 3 * SMPLX_FINGER[finger]
        points += [position[:, base], position[:, base + 1], position[:, base + 2],
                   tips[:, TIP_ORDER.index((side, finger))]]
    return np.stack(points, axis=1)


def palm_frame(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The hand frame of ``video_landmarks.solve_rotations``: x from the little to the index knuckle, y towards the
    middle knuckle."""
    return frame_from_axes(points[:, 5] - points[:, 17], points[:, 9] - points[:, 0])


def finger_rotations(points: np.ndarray, found: np.ndarray, side: str):
    """``{joint: (local (T,3,3), valid (T,))}`` for one hand's 15 finger joints, and its palm frame and validity, by
    exactly the hand step of ``video_landmarks.solve_rotations`` (y-up points, base-to-tip order)."""
    frame, ok = palm_frame(points)
    ok = ok & found
    solved = solve_chain(points, {"Hand": (frame, ok)}, finger_joints(side))
    return {j.name: (solved[j.name][0], solved[j.name][2]) for j in finger_joints(side)}, frame, ok


def video_frames(clip: SignAvatarsClip, frames: int) -> np.ndarray:
    """(frames,) the SignAvatars row of each video frame, -1 where it has none.

    One rule, whether the index has gaps or not: SignAvatars' last row must be the video's last frame. Rows that end
    early (contiguous or with gaps), that name a frame past the video, or that are absent refuse, since a clip cut or
    re-timed differently cannot be told from one with missing frames. Gaps inside the span are frames without a row."""
    index = clip.frame_index
    if not len(index):
        raise ValueError("SignAvatars has no rows")
    if index[-1] != frames - 1:
        raise ValueError(f"SignAvatars ends at frame {int(index[-1])} of a {frames}-frame clip")
    rows = np.full(frames, -1, dtype=np.int64)
    rows[index] = np.arange(len(index))
    return rows


def hands_from_clip(clip: SignAvatarsClip, model: SmplxHandModel, frames: int, *, stream: str = "smplx") -> dict:
    """Per side, on the video's frames: (y-up hand points (frames, 21, 3), the SignAvatars flag (frames,), False where
    there is no row). Points are SMPL-X camera coordinates mapped by ``Y_UP``; the wrist option's palm frame is built
    from them. Both streams are posed with the smoothed fit's betas and expression."""
    rows = video_frames(clip, frames)
    have = rows >= 0
    vector = clip.stream(stream)
    coefficients = np.concatenate((clip.smplx[:, slice(*SMPLX_COLUMNS["betas"])],
                                   clip.smplx[:, slice(*SMPLX_COLUMNS["expression"])]), axis=1)
    position, _, tips = forward(model, full_pose(vector, model), coefficients)
    out = {}
    for side in ("Left", "Right"):
        points = np.zeros((frames, 21, 3))
        points[have] = hand_points(position, tips, side)[rows[have]] @ Y_UP.T
        found = np.zeros(frames, dtype=bool)
        found[have] = clip.hand_valid(side)[rows[have]]
        out[side] = (points, found)
    return out


def _rotation_values(names, table):
    mats = np.stack([table[n][0] for n in names], axis=1)
    valid = np.stack([table[n][1] for n in names], axis=1)
    values = matrix_to_rotation_6d(torch.from_numpy(np.ascontiguousarray(mats))).numpy()
    return np.where(valid[..., None], values, 0.), valid


def _body_world(body: MotionChannel, name: str) -> tuple[np.ndarray, np.ndarray]:
    """A body joint's world frame and validity from the stored local rotations (Pelvis world, Chest relative to the
    pelvis, arms down the chain), as ``solve_rotations`` composed them."""
    chain = {"LeftForearm": ("Pelvis", "Chest", "LeftUpperArm", "LeftForearm"),
             "RightForearm": ("Pelvis", "Chest", "RightUpperArm", "RightForearm")}[name]
    labels = {label: k for k, label in enumerate(body.labels)}
    values = np.where(body.valid[..., None], body.values, np.array([1., 0., 0., 0., 1., 0.]))  # zeros mark invalid
    mats = rotation_6d_to_matrix(torch.from_numpy(np.ascontiguousarray(values, dtype=np.float64))).numpy()
    world = np.tile(np.eye(3), (len(mats), 1, 1))
    valid = np.ones(len(mats), dtype=bool)
    for joint in chain:
        world = world @ mats[:, labels[joint]]
        valid &= body.valid[:, labels[joint]]
    return world, valid


def signavatars_state(monocular: MultichannelMotion, clip: SignAvatarsClip, model: SmplxHandModel, *,
                      stream: str = "smplx", wrist: bool = False, thumb: str = "signavatars",
                      inference_method: str | None = None) -> tuple[MultichannelMotion, dict]:
    """The monocular state with its finger channels from SignAvatars, and a report.

    ``thumb="monocular"`` keeps the monocular state's three thumb joints (values and validity) and takes only the four
    fingers from SignAvatars: SignAvatars' fit holds the thumb almost still (about 1.5 degrees of motion against 13-22
    for the fingers, on D20), so this separates the fingers' contribution from the thumb's absence.

    ``wrist=True`` also replaces ``body``'s ``LeftHand``/``RightHand`` with SignAvatars' palm frame relative to the
    monocular forearm's world frame (valid where both are), assuming, as the monocular path does, that both are
    camera-aligned. Every other channel and element is the monocular state's, bit for bit."""
    frames = len(monocular.timestamps)
    if thumb not in ("signavatars", "monocular"):
        raise ValueError(f"thumb {thumb!r}")
    if monocular.channels["body"].labels != BODY_LABELS:
        raise ValueError("the monocular body channel is not the swing-IK layout")
    hands = hands_from_clip(clip, model, frames, stream=stream)
    method = inference_method or (f"SignAvatars How2Sign SMPL-X fit ({stream}, sha256 {clip.sha256}); SMPL-X v1.1 "
                                  f"forward kinematics (model sha256 {model.sha256}); swing IK as the monocular path")
    channels = dict(monocular.channels)
    report = dict(frames=frames, rows=int((video_frames(clip, frames) >= 0).sum()), stream=stream, wrist=wrist,
                  thumb=thumb)
    palms = {}
    for side, name in (("Left", "left_hand"), ("Right", "right_hand")):
        points, found = hands[side]
        table, palm, palm_ok = finger_rotations(points, found, side)
        palms[side] = (palm, palm_ok)
        labels = tuple(j.name for j in finger_joints(side))
        values, valid = _rotation_values(labels, table)
        if thumb == "monocular":
            source = monocular.channels[name]
            if source.labels != labels:
                raise ValueError(f"the monocular {name} channel is not the swing-IK layout")
            k = [i for i, label in enumerate(labels) if label.startswith(f"{side}HandThumb")]
            values[:, k], valid[:, k] = source.values[:, k], source.valid[:, k]
        channels[name] = MotionChannel(
            values=values, valid=valid, observed=np.zeros_like(valid), confidence=np.where(valid, 1., 0.),
            labels=labels, coordinate_frame=FRAME, units="unitless", source_id=SOURCE_ID,
            source_sha256=clip.sha256 or "0" * 64, convention=CONVENTION,
            inference_method=method if valid.any() else None)
        report[f"{side.lower()}_flag_frames"] = int(found.sum())
        report[f"{side.lower()}_hand_frames"] = int(valid.all(axis=1).sum())
        report[f"{side.lower()}_monocular_hand_frames"] = int(monocular.channels[name].valid.all(axis=1).sum())
    if wrist:
        body = monocular.channels["body"]
        values, valid = np.array(body.values, copy=True), np.array(body.valid, copy=True)
        for side in ("Left", "Right"):
            forearm, forearm_ok = _body_world(body, f"{side}Forearm")
            palm, palm_ok = palms[side]
            k = body.labels.index(f"{side}Hand")
            local = np.einsum("tji,tjk->tik", forearm, palm)
            ok = forearm_ok & palm_ok
            values[:, k] = np.where(ok[:, None], matrix_to_rotation_6d(torch.from_numpy(local)).numpy(), 0.)
            valid[:, k] = ok
            report[f"{side.lower()}_wrist_frames"] = int(ok.sum())
        channels["body"] = replace(body, values=values, valid=valid,
                                   confidence=np.where(valid, 1., 0.).astype(body.confidence.dtype))
    tag = (":signavatars" + ("-wrist" if wrist else "") + ("" if stream == "smplx" else "-unsmoothed")
           + ("-monocular-thumb" if thumb == "monocular" else ""))
    state = MultichannelMotion(monocular.timestamps, monocular.clock_id, monocular.sample_id + tag, channels)
    state.validate()
    return state, report


__all__ = ["SignAvatarsClip", "SmplxHandModel", "read_clip", "full_pose", "forward", "hand_points", "palm_frame",
           "finger_rotations", "hands_from_clip", "video_frames", "signavatars_state", "rodrigues", "SMPLX_COLUMNS",
           "FINGERTIP_VERTICES", "PARENTS", "CONVENTION", "FRAME", "SOURCE_ID"]
