"""Third hand path: SignAvatars' format, SMPL-X conventions, the swing IK shared with the monocular path, and the state.

The licensed SMPL-X model and SignAvatars' data are never part of the suite: a toy model with SMPL-X's tree stands in,
and the one test on the real files runs only where ``W3_SMPLX_NPZ`` and ``W3_SIGNAVATARS_PKL`` name local copies."""
from dataclasses import replace
import hashlib
import os
import pickle

import numpy as np
import pytest
import torch

from signtranslator.data_engineering import signavatars as SA
from signtranslator.data_engineering.video_landmarks import (
    Y_UP, ClipLandmarks, canonical_from_landmarks, finger_joints, solve_rotations,
)
from signtranslator.pose.body_model import BodyModelTensors, SMPLXBodyModel, make_toy_model
from signtranslator.pose.multichannel import MultichannelMotion
from signtranslator.pose.rotations import matrix_to_rotation_6d, rotation_6d_to_matrix
from signtranslator.pose.state import MotionSequence, SMPLXLayout

T = 9
TIP_IDS = tuple(range(10))


def toy_tensors(seed=0) -> BodyModelTensors:
    t = make_toy_model(num_vertices=40, seed=seed)
    g = torch.Generator().manual_seed(seed + 1)
    template = torch.randn(40, 3, generator=g, dtype=torch.float64)
    return replace(t, parents=torch.tensor(SA.PARENTS), template=template)


def toy_model(t: BodyModelTensors, hands_mean=None) -> SA.SmplxHandModel:
    """The hand model the converter uses, cut from toy tensors (fingertips = vertices 0-9, in TIP_ORDER)."""
    regressor = t.joint_regressor.numpy()
    dirs = np.concatenate((t.shape_dirs.numpy(), t.expr_dirs.numpy()), axis=2)
    tips = list(TIP_IDS)
    rng = np.random.default_rng(5)
    return SA.SmplxHandModel(joints=regressor @ t.template.numpy(), joint_dirs=np.einsum("jv,vcd->jcd", regressor, dirs),
                             tips=t.template.numpy()[tips], tip_dirs=dirs[tips], tip_posedirs=t.pose_dirs.numpy()[tips],
                             tip_weights=t.weights.numpy()[tips],
                             hands_mean=hands_mean or {s: rng.normal(scale=.2, size=45) for s in ("Left", "Right")},
                             sha256="b" * 64)


def vectors(seed=1, frames=T):
    rng = np.random.default_rng(seed)
    v = rng.normal(scale=.3, size=(frames, 182))
    v[:, 159:169] = 0.                                   # default-shape file: betas zero
    v[:, 179:182] = [0., .5, 20.]
    return v


# ---- format --------------------------------------------------------------------------------------------------------------

def sa_payload(frames=T, *, seed=1, **override):
    v = vectors(seed, frames)
    payload = {"left_valid": torch.tensor([True] * (frames - 2) + [False, True]), "right_valid": torch.ones(frames, dtype=torch.bool),
               "total_valid_index": np.arange(frames, dtype=np.int64), "2d": np.zeros((frames, 106, 3), np.float32),
               "pred_2d": np.zeros((frames, 106, 2), np.float32), "smplx": v.astype(np.float32),
               "unsmooth_smplx": v[:, :169].astype(np.float32), "bb2img_trans": np.zeros((frames, 2, 3), np.float32),
               "focal": np.full((frames, 2), 15000.), "princpt": np.full((frames, 2), 640.), "height": 720, "width": 1280}
    payload.update(override)
    return pickle.dumps({k: v for k, v in payload.items() if v is not None}, protocol=4)


def test_read_clip_reads_the_format_without_running_it():
    raw = sa_payload()
    clip = SA.read_clip(raw, expected_sha256=hashlib.sha256(raw).hexdigest())
    assert clip.smplx.shape == (T, 182) and clip.unsmooth_smplx.shape == (T, 169) and clip.smplx.dtype == np.float64
    assert clip.left_valid.tolist() == [True] * (T - 2) + [False, True] and clip.right_valid.all()
    np.testing.assert_array_equal(clip.frame_index, np.arange(T))
    assert clip.image_size == (1280, 720) and clip.pred_2d.shape == (T, 106, 2) and clip.sha256 == hashlib.sha256(raw).hexdigest()
    np.testing.assert_allclose(clip.smplx, vectors().astype(np.float32))


@pytest.mark.parametrize("change, message", [
    (dict(smplx=np.zeros((T, 181), np.float32)), "182"),
    (dict(unsmooth_smplx=np.zeros((T - 1, 169), np.float32)), "169"),
    (dict(left_valid=np.ones(T, np.uint8)), "bool"),
    (dict(total_valid_index=np.array([0, 2, 1, 3, 4, 5, 6, 7, 8])), "increasing"),
    (dict(focal=np.zeros((T, 3))), "focal"),
    (dict(width=1280.), "width"),
    (dict(extra=np.zeros(1)), "fields"),
    (dict(princpt=None), "fields"),
    (dict(smplx=np.full((T, 182), np.nan, np.float32)), "non-finite"),
])
def test_read_clip_refuses_another_layout(change, message):
    with pytest.raises(ValueError, match=message):
        SA.read_clip(sa_payload(**change))


def test_read_clip_refuses_a_wrong_hash():
    with pytest.raises(ValueError, match="hash"):
        SA.read_clip(sa_payload(), expected_sha256="0" * 64)


# ---- SMPL-X conventions ----------------------------------------------------------------------------------------------------

def test_full_pose_places_each_block_and_adds_the_hand_mean():
    model = toy_model(toy_tensors())
    v = vectors()
    pose = SA.full_pose(v, model)
    np.testing.assert_array_equal(pose[:, 0], v[:, 0:3])
    np.testing.assert_array_equal(pose[:, 1:22], v[:, 3:66].reshape(T, 21, 3))
    np.testing.assert_array_equal(pose[:, 22], v[:, 156:159])
    np.testing.assert_array_equal(pose[:, 23:25], 0.)                       # eyes: not in SignAvatars, at rest
    np.testing.assert_allclose(pose[:, 25:40], (v[:, 66:111] + model.hands_mean["Left"]).reshape(T, 15, 3))
    np.testing.assert_allclose(pose[:, 40:55], (v[:, 111:156] + model.hands_mean["Right"]).reshape(T, 15, 3))
    np.testing.assert_array_equal(SA.full_pose(v[:, :169], model)[:, 25:40], pose[:, 25:40])   # unsmoothed shares 0-158


def test_rodrigues_matches_torch_matrix_exp_and_is_exact_at_zero():
    rng = np.random.default_rng(0)
    aa = rng.normal(size=(50, 3))
    aa[0] = 0.
    K = np.zeros((50, 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -aa[:, 2], aa[:, 1], aa[:, 2], -aa[:, 0], -aa[:, 1], aa[:, 0]
    np.testing.assert_allclose(SA.rodrigues(aa), torch.linalg.matrix_exp(torch.from_numpy(K)).numpy(), atol=1e-12)
    np.testing.assert_array_equal(SA.rodrigues(aa)[0], np.eye(3))


def test_forward_matches_the_independent_body_model():
    """Joints and the fingertip vertices of :func:`signavatars.forward` against ``pose.body_model`` (written for doc 04,
    independently), with shape coefficients, on SMPL-X's tree. Expression is zero: that model regresses joints without
    it, while SMPL-X's reference code (and ``forward``) includes it."""
    t = toy_tensors()
    model = toy_model(t)
    rng = np.random.default_rng(2)
    pose = rng.normal(scale=.5, size=(T, 55, 3))
    beta = rng.normal(size=10)
    coefficients = np.concatenate((np.tile(beta, (T, 1)), np.zeros((T, 10))), axis=1)
    position, world, tips = SA.forward(model, pose, coefficients)
    seq = MotionSequence(gamma=torch.zeros(T, 3, dtype=torch.float64),
                         rot6d=matrix_to_rotation_6d(torch.from_numpy(SA.rodrigues(pose))),
                         expr=torch.zeros(T, 10, dtype=torch.float64), beta=torch.from_numpy(beta), layout=SMPLXLayout())
    out = SMPLXBodyModel(t)(seq)
    np.testing.assert_allclose(position, out.joints.numpy(), atol=1e-10)
    np.testing.assert_allclose(tips, out.vertices.numpy()[:, list(TIP_IDS)], atol=1e-10)
    np.testing.assert_allclose(world[:, 0], SA.rodrigues(pose[:, 0]), atol=1e-12)


def test_hand_points_follow_mediapipe_order():
    position = np.arange(55 * 3, dtype=float).reshape(1, 55, 3)
    tips = 1000. + np.arange(30, dtype=float).reshape(1, 10, 3)
    for side, wrist, base, tip0 in (("Left", 20, 25, 0), ("Right", 21, 40, 5)):
        p = SA.hand_points(position, tips, side)[0]
        assert p.shape == (21, 3)
        np.testing.assert_array_equal(p[0], position[0, wrist])
        # thumb is SMPL-X's fifth finger (joints base+12..14); MediaPipe's first
        np.testing.assert_array_equal(p[1:4], position[0, base + 12:base + 15])
        np.testing.assert_array_equal(p[4], tips[0, tip0 + 0])
        # index is SMPL-X's first, middle second, ring fourth, pinky third
        for k, (finger, smplx_finger) in enumerate((("Index", 0), ("Middle", 1), ("Ring", 3), ("Pinky", 2))):
            np.testing.assert_array_equal(p[5 + 4 * k:8 + 4 * k], position[0, base + 3 * smplx_finger:base + 3 * smplx_finger + 3])
            np.testing.assert_array_equal(p[8 + 4 * k], tips[0, tip0 + 1 + k])


def test_finger_rotations_are_exactly_the_monocular_hand_step():
    rng = np.random.default_rng(4)
    world = rng.normal(scale=.3, size=(T, 33, 3))
    found = np.ones(T, bool)
    found[3] = False
    hands = {side: (rng.normal(scale=.05, size=(T, 21, 3)), found) for side in ("Left", "Right")}
    rotations, hand_rotations = solve_rotations(world, np.ones((T, 33), bool), hands)
    for side in ("Left", "Right"):
        table, palm, ok = SA.finger_rotations(*hands[side], side)
        assert set(table) == {j.name for j in finger_joints(side)}
        for name, (local, valid) in hand_rotations[side].items():
            assert np.array_equal(table[name][0], local) and np.array_equal(table[name][1], valid)
        assert ok.any() and not ok.all()


# ---- the state ---------------------------------------------------------------------------------------------------------------

def monocular(frames=T, seed=3):
    state, _ = canonical_from_landmarks(landmarks(frames, seed), sample_id="s", source_id="how2sign_video_estimate",
                                        source_sha256="a" * 64, clock_id="c", inference_method="test")
    return state


def landmarks(frames=T, seed=3):
    rng = np.random.default_rng(seed)
    pose = rng.normal(scale=.05, size=(frames, 33, 3))
    anchors = {11: [.2, .5, 0], 12: [-.2, .5, 0], 13: [.45, .4, .05], 14: [-.45, .35, .1], 15: [.6, .25, .2],
               16: [-.55, .2, .25], 23: [.1, 0, 0], 24: [-.1, 0, 0], 25: [.12, -.45, .02], 26: [-.12, -.45, 0],
               27: [.12, -.9, 0], 28: [-.12, -.9, .01]}
    for k, v in anchors.items():
        pose[:, k] = np.asarray(v) + .01 * rng.normal(size=(frames, 3))
    image = np.zeros((frames, 33, 2))
    image[:, 15], image[:, 16] = [.7, .6], [.3, .6]
    hands_world = rng.normal(scale=.03, size=(frames, 2, 21, 3))
    hands_world[:, :, 9] += [0., -.08, 0.]
    hands_image = np.zeros((frames, 2, 21, 2))
    hands_image[:, 0, 0], hands_image[:, 1, 0] = [.31, .61], [.69, .59]
    found = np.ones((frames, 2), bool)
    found[2, 0] = False                                       # the right hand is missed on frame 2
    names = ("_neutral", "eyeBlinkLeft", "eyeBlinkRight", *(f"bs{i}" for i in range(49)))
    return ClipLandmarks(np.arange(frames) / 24., pose @ Y_UP, np.ones((frames, 33)), image, np.ones(frames, bool),
                         hands_world, hands_image, found, rng.random((frames, 52)), names,
                         np.tile(np.eye(4), (frames, 1, 1)), np.ones(frames, bool))


def clip_of(frames=T, index=None, **kw):
    clip = SA.read_clip(sa_payload(frames))
    return replace(clip, frame_index=np.arange(frames) if index is None else np.asarray(index), **kw)


def test_the_state_replaces_only_the_finger_channels():
    mono, model = monocular(), toy_model(toy_tensors())
    state, report = SA.signavatars_state(mono, clip_of(), model)
    for name, channel in mono.channels.items():
        if name in ("left_hand", "right_hand"):
            continue
        out = state.channels[name]
        for key in ("values", "valid", "observed", "confidence"):
            assert np.array_equal(getattr(out, key), getattr(channel, key)), (name, key)
        assert (out.labels, out.coordinate_frame, out.convention, out.source_id) == (channel.labels, channel.coordinate_frame, channel.convention, channel.source_id)
    for name in ("left_hand", "right_hand"):
        out = state.channels[name]
        assert out.labels == mono.channels[name].labels and out.units == "unitless"
        assert (out.coordinate_frame, out.convention, out.source_id) == (SA.FRAME, SA.CONVENTION, SA.SOURCE_ID)
        assert not out.observed.any()
        assert not np.array_equal(out.values, mono.channels[name].values)
    np.testing.assert_array_equal(state.timestamps, mono.timestamps)
    assert state.sample_id == "s:signavatars" and state.clock_id == mono.clock_id
    # SignAvatars' left flag is False on frame T-2: every left finger joint invalid there, with zero values
    left = state.channels["left_hand"]
    assert not left.valid[T - 2].any() and np.all(left.values[T - 2] == 0.) and left.valid[np.arange(T) != T - 2].all()
    assert report["left_flag_frames"] == T - 1 and report["right_hand_frames"] == T and report["rows"] == T


def test_the_finger_channel_is_the_swing_ik_of_the_forward_kinematics():
    t = toy_tensors()
    model = toy_model(t)
    mono, clip = monocular(), clip_of()
    state, _ = SA.signavatars_state(mono, clip, model)
    coefficients = np.concatenate((clip.smplx[:, 159:169], clip.smplx[:, 169:179]), axis=1)
    position, _, tips = SA.forward(model, SA.full_pose(clip.smplx, model), coefficients)
    for side, name in (("Left", "left_hand"), ("Right", "right_hand")):
        points = SA.hand_points(position, tips, side) @ Y_UP.T
        _, hand_rotations = solve_rotations(np.zeros((T, 33, 3)), np.zeros((T, 33), bool),
                                            {side: (points, clip.hand_valid(side))})
        channel = state.channels[name]
        R = rotation_6d_to_matrix(torch.from_numpy(np.where(channel.valid[..., None], channel.values, [1., 0, 0, 0, 1., 0]))).numpy()
        for k, label in enumerate(channel.labels):
            local, valid = hand_rotations[side][label]
            np.testing.assert_array_equal(channel.valid[:, k], valid)
            np.testing.assert_allclose(R[valid, k], local[valid], atol=1e-6)


def test_the_unsmoothed_stream_differs_only_in_the_fingers():
    mono, model = monocular(), toy_model(toy_tensors())
    clip = clip_of()
    clip = replace(clip, unsmooth_smplx=clip.unsmooth_smplx + .1)
    a, _ = SA.signavatars_state(mono, clip, model)
    b, _ = SA.signavatars_state(mono, clip, model, stream="unsmooth_smplx")
    assert b.sample_id == "s:signavatars-unsmoothed"
    assert not np.allclose(a.channels["right_hand"].values, b.channels["right_hand"].values)
    assert np.array_equal(a.channels["body"].values, b.channels["body"].values)


def test_frames_without_a_signavatars_row_are_invalid_never_guessed():
    mono, model = monocular(), toy_model(toy_tensors())
    rows = np.array([0, 1, 3, 4, 5, 7, 8])                   # frames 2 and 6 have no row
    full = SA.read_clip(sa_payload(len(rows)))
    clip = replace(full, frame_index=rows)
    state, report = SA.signavatars_state(mono, clip, model)
    for name in ("left_hand", "right_hand"):
        c = state.channels[name]
        assert not c.valid[[2, 6]].any() and np.all(c.values[[2, 6]] == 0.) and np.all(c.confidence[[2, 6]] == 0.)
    assert report["rows"] == len(rows)
    # the frames that have rows carry their own row's hand, not a neighbour's
    on_rows, _ = SA.signavatars_state(monocular(len(rows)), full, model)
    rv = state.channels["right_hand"].values[rows]
    np.testing.assert_allclose(rv, on_rows.channels["right_hand"].values, atol=1e-12)


def test_a_clip_that_cannot_be_matched_to_the_video_refuses():
    """One alignment rule: the last row must be the video's last frame, whether or not the index has gaps."""
    mono, model = monocular(), toy_model(toy_tensors())
    with pytest.raises(ValueError, match="ends at frame"):        # short and contiguous
        SA.signavatars_state(mono, SA.read_clip(sa_payload(T - 1)), model)
    short_gapped = replace(SA.read_clip(sa_payload(4)), frame_index=np.array([0, 2, 4, T - 2]))
    with pytest.raises(ValueError, match="ends at frame"):        # short with gaps
        SA.signavatars_state(mono, short_gapped, model)
    with pytest.raises(ValueError, match="ends at frame"):        # more rows than video frames
        SA.signavatars_state(monocular(T - 1), SA.read_clip(sa_payload(T)), model)
    past = replace(SA.read_clip(sa_payload(3)), frame_index=np.array([0, 4, T]))
    with pytest.raises(ValueError, match="ends at frame"):
        SA.signavatars_state(mono, past, model)
    spanning = replace(SA.read_clip(sa_payload(3)), frame_index=np.array([2, 5, T - 1]))
    rows = SA.video_frames(spanning, T)                           # gaps at the start and inside: frames without a row
    assert rows.tolist() == [-1, -1, 0, -1, -1, 1, -1, -1, 2]
    with pytest.raises(ValueError, match="stream"):
        SA.signavatars_state(mono, clip_of(), model, stream="other")
    with pytest.raises(ValueError, match="thumb"):
        SA.signavatars_state(mono, clip_of(), model, thumb="other")


def test_fingertip_vertices_are_pinned():
    """The ids checked against SignAvatars' projection: the right thumb is 8079, not 8095 (derived from the skinning
    weights, 4.4 mm away, 1.9-2.4 px off where 8079 is 0.4-0.9 px)."""
    assert SA.FINGERTIP_VERTICES == {"Left": dict(Thumb=5361, Index=4933, Middle=5058, Ring=5169, Pinky=5286),
                                     "Right": dict(Thumb=8079, Index=7669, Middle=7794, Ring=7905, Pinky=8022)}
    assert SA.TIP_ORDER == tuple((s, f) for s in ("Left", "Right") for f in ("Thumb", "Index", "Middle", "Ring", "Pinky"))


def test_hand_points_enter_in_y_up_axes():
    """``hands_from_clip`` maps SMPL-X camera axes (y down, z forward) by (x, y, z) -> (x, -y, -z). Finger rotations
    cannot see this (it is a proper rotation), so the points and the wrist option's palm are checked directly."""
    t = toy_tensors()
    model = toy_model(t)
    clip = clip_of()
    coefficients = np.concatenate((clip.smplx[:, 159:169], clip.smplx[:, 169:179]), axis=1)
    position, _, tips = SA.forward(model, SA.full_pose(clip.smplx, model), coefficients)
    hands = SA.hands_from_clip(clip, model, T)
    for side in ("Left", "Right"):
        camera = SA.hand_points(position, tips, side)
        expected = camera * np.array([1., -1., -1.])
        np.testing.assert_allclose(hands[side][0], expected, atol=1e-12)
        assert not np.allclose(hands[side][0], camera)
    # the wrist option sees the axes: with the monocular forearm frames, the stored wrist times the forearm is the
    # palm built from y-up points, and differs from the palm built from camera-axis points
    mono = monocular()
    state, _ = SA.signavatars_state(mono, clip, model, wrist=True)
    body = state.channels["body"]
    k = body.labels.index("RightHand")
    forearm, ok = SA._body_world(mono.channels["body"], "RightForearm")
    R = rotation_6d_to_matrix(torch.from_numpy(np.where(body.valid[:, k, None], body.values[:, k], [1., 0, 0, 0, 1., 0]))).numpy()
    palm_up, _ = SA.palm_frame(SA.hand_points(position, tips, "Right") * np.array([1., -1., -1.]))
    palm_cam, _ = SA.palm_frame(SA.hand_points(position, tips, "Right"))
    v = body.valid[:, k]
    assert v.any()
    np.testing.assert_allclose(forearm[v] @ R[v], palm_up[v], atol=1e-6)
    assert not np.allclose(forearm[v] @ R[v], palm_cam[v], atol=1e-3)


def test_the_wrist_is_invalid_where_the_monocular_forearm_is():
    """A frame whose monocular elbow is not seen has no forearm frame: the SignAvatars wrist must be invalid there even
    though its palm is valid."""
    clip = landmarks()
    visibility = np.array(clip.pose_visibility, copy=True)
    visibility[4, 13] = 0.                                        # left elbow unseen on frame 4
    clip = replace(clip, pose_visibility=visibility)
    mono, _ = canonical_from_landmarks(clip, sample_id="s", source_id="how2sign_video_estimate", source_sha256="a" * 64,
                                       clock_id="c", inference_method="test")
    model = toy_model(toy_tensors())
    state, report = SA.signavatars_state(mono, clip_of(), model, wrist=True)
    body = state.channels["body"]
    _, forearm_ok = SA._body_world(mono.channels["body"], "LeftForearm")
    assert not forearm_ok[4] and forearm_ok[[0, 1, 2, 3, 5]].all()
    hands = SA.hands_from_clip(clip_of(), model, T)
    _, palm_ok = SA.palm_frame(hands["Left"][0])
    assert palm_ok[4] and hands["Left"][1][4]                     # SignAvatars' palm is fine on frame 4
    k = body.labels.index("LeftHand")
    assert not body.valid[4, k] and np.all(body.values[4, k] == 0.) and body.confidence[4, k] == 0.
    assert body.valid[[0, 1, 2, 3, 5], k].all()
    assert report["left_wrist_frames"] == int((forearm_ok & palm_ok & hands["Left"][1]).sum())


def test_the_monocular_thumb_option_keeps_the_monocular_thumb_only():
    mono, model = monocular(), toy_model(toy_tensors())
    a, _ = SA.signavatars_state(mono, clip_of(), model)
    b, report = SA.signavatars_state(mono, clip_of(), model, thumb="monocular")
    assert report["thumb"] == "monocular" and b.sample_id == "s:signavatars-monocular-thumb"
    for side, name in (("Left", "left_hand"), ("Right", "right_hand")):
        thumb = [k for k, label in enumerate(b.channels[name].labels) if "Thumb" in label]
        rest = [k for k in range(15) if k not in thumb]
        assert len(thumb) == 3
        assert np.array_equal(b.channels[name].values[:, thumb], mono.channels[name].values[:, thumb])
        assert np.array_equal(b.channels[name].valid[:, thumb], mono.channels[name].valid[:, thumb])
        assert np.array_equal(b.channels[name].values[:, rest], a.channels[name].values[:, rest])


def test_the_wrist_option_is_the_palm_against_the_monocular_forearm():
    mono, model = monocular(), toy_model(toy_tensors())
    clip = clip_of()
    state, report = SA.signavatars_state(mono, clip, model, wrist=True)
    body, before = state.channels["body"], mono.channels["body"]
    hands = SA.hands_from_clip(clip, model, T)
    for side in ("Left", "Right"):
        k = body.labels.index(f"{side}Hand")
        others = [j for j in range(len(body.labels)) if body.labels[j] not in ("LeftHand", "RightHand")]
        assert np.array_equal(body.values[:, others], before.values[:, others])
        forearm, forearm_ok = SA._body_world(before, f"{side}Forearm")
        palm, palm_ok = SA.palm_frame(hands[side][0])
        ok = forearm_ok & palm_ok & hands[side][1]
        np.testing.assert_array_equal(body.valid[:, k], ok)
        R = rotation_6d_to_matrix(torch.from_numpy(np.where(ok[:, None], body.values[:, k], [1., 0, 0, 0, 1., 0]))).numpy()
        np.testing.assert_allclose(forearm[ok] @ R[ok], palm[ok], atol=1e-6)
        assert report[f"{side.lower()}_wrist_frames"] == int(ok.sum())


def test_the_state_round_trips_through_the_archive(tmp_path):
    mono, model = monocular(), toy_model(toy_tensors())
    state, _ = SA.signavatars_state(mono, clip_of(), model, wrist=True)
    sha = state.save(tmp_path / "s.npz")
    back = MultichannelMotion.load(tmp_path / "s.npz", expected_sha256=sha)
    for name, channel in state.channels.items():
        for key in ("values", "valid", "observed", "confidence"):
            np.testing.assert_array_equal(getattr(back.channels[name], key), getattr(channel, key))
        assert back.channels[name].convention == channel.convention
    assert back.sample_id == state.sample_id


def test_from_npz_reads_only_the_hand_subset_and_checks_the_tree(tmp_path):
    rng = np.random.default_rng(0)
    nv = 8100
    arrays = dict(v_template=rng.normal(size=(nv, 3)).astype(np.float32),
                  J_regressor=np.zeros((55, nv), np.float32), weights=np.zeros((nv, 55), np.float32),
                  shapedirs=np.zeros((nv, 3, 400), np.float32), posedirs=np.zeros((nv, 3, 486), np.float32),
                  kintree_table=np.stack((np.array((2 ** 32 - 1,) + SA.PARENTS[1:]), np.arange(55))).astype(np.int64),
                  hands_meanl=np.full(45, .1, np.float32), hands_meanr=np.full(45, -.1, np.float32))
    arrays["J_regressor"][np.arange(55), np.arange(55)] = 1.
    arrays["weights"][:, 0] = 1.
    arrays["shapedirs"][SA.FINGERTIP_VERTICES["Left"]["Thumb"], 0, 300] = 2.
    path = tmp_path / "m.npz"
    np.savez(path, **arrays)
    model = SA.SmplxHandModel.from_npz(path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    np.testing.assert_allclose(model.joints, arrays["v_template"][:55])
    assert model.tips.shape == (10, 3) and model.tip_dirs.shape == (10, 3, 20) and model.tip_posedirs.shape == (10, 3, 486)
    np.testing.assert_allclose(model.tips[0], arrays["v_template"][SA.FINGERTIP_VERTICES["Left"]["Thumb"]])
    assert model.tip_dirs[0, 0, 10] == 2.                        # the first expression direction follows the 10 betas
    np.testing.assert_allclose(model.hands_mean["Left"], .1)
    with pytest.raises(ValueError, match="hash"):
        SA.SmplxHandModel.from_npz(path, expected_sha256="0" * 64)
    arrays["kintree_table"][0, 30] = 3
    np.savez(tmp_path / "bad.npz", **arrays)
    with pytest.raises(ValueError, match="tree"):
        SA.SmplxHandModel.from_npz(tmp_path / "bad.npz")


@pytest.mark.skipif(not (os.environ.get("W3_SMPLX_NPZ") and os.environ.get("W3_SIGNAVATARS_PKL")),
                    reason="needs local copies of the licensed SMPL-X model and one SignAvatars clip")
def test_real_files_reproject_onto_signavatars_own_keypoints():
    """The conventions on real data: the unsmoothed fit, hands as declared and the hand mean added, reprojects onto
    SignAvatars' own projected hand keypoints within 2 px; swapping the hand blocks or dropping the mean does not."""
    from pathlib import Path
    model = SA.SmplxHandModel.from_npz(Path(os.environ["W3_SMPLX_NPZ"]))
    clip = SA.read_clip(Path(os.environ["W3_SIGNAVATARS_PKL"]).read_bytes())

    def error(c, m):
        co = np.concatenate((c.smplx[:, 159:169], c.smplx[:, 169:179]), 1)
        pos, _, tips = SA.forward(m, SA.full_pose(c.unsmooth_smplx, m), co)
        out = []
        for side, k0 in (("Left", 64), ("Right", 85)):
            P = SA.hand_points(pos, tips, side) + c.smplx[:, None, 179:182]
            uv = c.focal[:, None] * P[..., :2] / P[..., 2:3] + c.princpt[:, None]
            out.append(float(np.median(np.linalg.norm(uv - c.pred_2d[:, k0:k0 + 21], axis=-1))))
        return max(out)

    swapped = clip.unsmooth_smplx.copy()
    swapped[:, 66:111], swapped[:, 111:156] = clip.unsmooth_smplx[:, 111:156], clip.unsmooth_smplx[:, 66:111]
    assert error(clip, model) < 2.
    assert error(replace(clip, unsmooth_smplx=swapped), model) > 4.
    assert error(clip, replace(model, hands_mean={k: np.zeros(45) for k in model.hands_mean})) > 4.


def test_the_forearm_world_frame_is_recomposed_as_the_solver_composed_it():
    """``_body_world`` composes the stored Pelvis, Chest, upper arm and forearm. The solver stored each wrist as that
    forearm frame against the MediaPipe palm, so the composition times the stored wrist is the assigned hand's palm."""
    from signtranslator.data_engineering.video_landmarks import assign_hands
    clip = landmarks()
    body = monocular().channels["body"]
    assigned = assign_hands(clip)
    for side in ("Left", "Right"):
        forearm, ok = SA._body_world(body, f"{side}Forearm")
        k = body.labels.index(f"{side}Hand")
        valid = ok & body.valid[:, k]
        assert valid.sum() >= T - 1
        wrist = rotation_6d_to_matrix(torch.from_numpy(np.where(body.valid[:, k, None], body.values[:, k], [1., 0, 0, 0, 1., 0]))).numpy()
        palm, palm_ok = SA.palm_frame(assigned[side][0] @ Y_UP.T)
        assert np.array_equal(valid, palm_ok & assigned[side][1] & ok)
        np.testing.assert_allclose(forearm[valid] @ wrist[valid], palm[valid], atol=1e-6)
