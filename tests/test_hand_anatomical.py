"""Anatomical hand fitting prototype (design D1, D2 preview; development option, off by default)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from signtranslator.hand_transfer import anatomical as A

ROOT = Path(__file__).resolve().parents[1]


def test_swing_parametrisation_matches_rx_rz_and_inverts():
    rng = np.random.default_rng(0)
    a, b = rng.uniform(-1.4, 1.4, 50), rng.uniform(-1.2, 1.2, 50)
    m = A.swing_matrices(a, b)
    ref = Rotation.from_euler("XZ", np.stack([a, b], 1)).as_matrix()
    assert np.allclose(m, ref, atol=1e-12)
    a2, b2 = A.swing_angles(m[:, :, 1])
    assert np.allclose(A.swing_matrices(a2, b2)[:, :, 1], m[:, :, 1], atol=1e-12)


def test_to_palm_is_invariant_to_rotation_translation_and_scale():
    rng = np.random.default_rng(1)
    h = rng.normal(0, .5, (7, 21, 3))
    h[:, 9] = h[:, 0] + np.array([0., 1., 0.])
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    h2 = 2.5 * h @ q.T + np.array([3., -1., 2.])
    assert np.allclose(A.to_palm(h), A.to_palm(h2), atol=1e-9)
    p = A.to_palm(h)
    assert np.allclose(np.linalg.norm(p[:, 9], axis=-1), 1.) and np.allclose(p[:, 9, 2], 0., atol=1e-12)


@pytest.fixture(scope="module")
def avatar():
    T = pytest.importorskip("scripts.fingerspelling_render_transfer")
    try:
        return T.Avatar()
    except Exception as error:                                       # rig assets absent on this machine
        pytest.skip(f"rig unavailable: {error!r}")


def _ratios():
    return np.asarray(json.loads((ROOT / "reports" / "hand_transfer_bone_ratios.json").read_text())["ratios"])


def _motion(avatar, word="SEAT"):
    from signtranslator.avatar_render.retarget import retarget_state
    from signtranslator.generation import fingerspelling as fs
    return retarget_state(avatar.rig, avatar.binding, fs.spell(word).state, allow_inferred=True,
                          face_units=avatar.face_units)


@pytest.mark.parametrize("side", ["Right", "Left"])
def test_skeleton_fk_is_the_rigs_fk(avatar, side):
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    skel = A.HandSkeleton.from_rig(avatar.rig, side)
    ids = [skel.rig_index[n] for n in skel.names]
    rng = np.random.default_rng(2)
    local = np.tile(np.eye(3), (3, len(avatar.rig.bone_names), 1, 1))
    local[:, ids[1:]] = Rotation.from_rotvec(rng.normal(0, .4, (3 * (len(ids) - 1), 3))).as_matrix().reshape(
        3, len(ids) - 1, 3, 3)
    g = forward_kinematics(avatar.rig, local)
    R, P = skel.fk(g[:, ids[0], :3, :3], g[:, ids[0], :3, 3], local[:, ids])
    assert np.allclose(skel.points(R, P), avatar.hand_points(g, side), atol=1e-12)
    assert skel.renderable


def test_initial_angles_reproduce_the_direction_copy_and_empty_fit_is_identity(avatar):
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    m = _motion(avatar)
    skel = A.HandSkeleton.from_rig(avatar.rig, "Right")
    ids = [skel.rig_index[n] for n in skel.names]
    g = forward_kinematics(avatar.rig, m.local_rotations)
    fitter = A.HandFitter(skel)
    base = m.local_rotations[:, ids]
    theta0 = fitter.init_params(base, g[:, ids[0], :3, :3])
    R0, P0 = skel.fk(g[:, ids[0], :3, :3], g[:, ids[0], :3, 3], base)
    R1, P1 = skel.fk(g[:, ids[0], :3, :3], g[:, ids[0], :3, 3], fitter.locals(base, theta0))
    assert np.allclose(skel.points(R0, P0), skel.points(R1, P1), atol=1e-9)
    # NaN target: the motion comes back with byte-identical rotations
    m2, pts, info = A.fit_motion(avatar.rig, m, np.full((len(base), 21, 3), np.nan), skel=skel)
    assert np.array_equal(m2.local_rotations, m.local_rotations) and info["frames"] == 0
    # every term off: the same points
    tgt = A.to_palm(avatar.hand_points(g, "Right"))
    off = A.FitOptions(w_thumb=0., w_arch=0., w_limit=0.)
    _, pts2, _ = A.fit_motion(avatar.rig, m, tgt, skel=skel, options=off)
    assert np.allclose(pts2, avatar.hand_points(g, "Right"), atol=1e-9)


def test_thumb_term_reaches_a_reachable_thumb(avatar):
    """Target = the rig's own hand with the thumb chain bent: the fit moves the thumb there; the fingers stay."""
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    m = _motion(avatar, "AB")
    skel = A.HandSkeleton.from_rig(avatar.rig, "Right")
    ids = [skel.rig_index[n] for n in skel.names]
    g = forward_kinematics(avatar.rig, m.local_rotations)
    fitter = A.HandFitter(skel, A.FitOptions(w_arch=0.))
    base = m.local_rotations[:, ids]
    theta = fitter.init_params(base, g[:, ids[0], :3, :3])
    bent = theta.copy()
    bent[:, :6] += np.array([.35, -.25, .3, .1, .25, 0.])                 # thumb CMC, MCP, IP
    target = fitter.palm_points(g[:, ids[0], :3, :3], g[:, ids[0], :3, 3], fitter.locals(base, bent))
    _, pts, info = A.fit_motion(avatar.rig, m, target, skel=skel, options=A.FitOptions(w_arch=0.))
    got = fitter.palm_points(g[:, ids[0], :3, :3], g[:, ids[0], :3, 3],
                             fitter.locals(base, fitter.init_params(base, g[:, ids[0], :3, :3])))
    start = np.linalg.norm(got[:, 4] - target[:, 4], axis=-1).mean()
    wrist = g[:, ids[0], :3, :3]
    frame = wrist @ skel.palm_rest
    fitted = np.einsum("tji,tkj->tki", frame, pts - pts[:, :1]) / skel.l09
    assert np.linalg.norm(fitted[:, 4] - target[:, 4], axis=-1).mean() < 0.1 * start
    assert np.allclose(fitted[:, 5:], got[:, 5:], atol=1e-6)               # fingers: nothing pulls them


def test_rebuilt_skeleton_has_mediapipe_proportions_and_the_given_cmc(avatar):
    ratios = _ratios()
    cmc = np.array([.304, .111, .189])
    skel = A.HandSkeleton.from_rig(avatar.rig, "Right", cmc=cmc, proportions="mediapipe", ratios=ratios)
    assert not skel.renderable
    ids = [skel.rig_index[n] for n in skel.names]
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    g = forward_kinematics(avatar.rig, np.tile(np.eye(3), (1, len(avatar.rig.bone_names), 1, 1)))
    R, P = skel.fk(g[:, ids[0], :3, :3], g[:, ids[0], :3, 3], np.tile(np.eye(3), (1, len(ids), 1, 1)))
    rest_frame = g[0, ids[0], :3, :3] @ skel.palm_rest
    pts = np.einsum("ji,kj->ki", rest_frame, skel.points(R, P)[0] - P[0, 0]) / skel.l09
    assert np.allclose(pts[1], cmc, atol=1e-9)
    for k, (a, b) in enumerate(A.BONES):
        if a != 0:                                                       # chain bones (not the palm)
            assert np.isclose(np.linalg.norm(pts[b] - pts[a]), ratios[k], atol=1e-9)
    mesh = A.mesh_finger_lengths(avatar.rig)
    red = A.HandSkeleton.from_rig(avatar.rig, "Right", proportions="redistributed", ratios=ratios, mesh_tips=mesh)
    R2, P2 = red.fk(g[:, ids[0], :3, :3], g[:, ids[0], :3, 3], np.tile(np.eye(3), (1, len(ids), 1, 1)))
    p2 = red.points(R2, P2)[0] / red.l09
    for f, chain in enumerate(A.CHAIN_POINTS):
        assert np.isclose(sum(np.linalg.norm(p2[b] - p2[a]) for a, b in zip(chain[:-1], chain[1:])), mesh[f])
    # a non-renderable skeleton never changes the motion
    m = _motion(avatar)
    tgt = np.zeros((len(m.local_rotations), 21, 3))
    tgt[:, 9] = [0., 1., 0.]
    m2, _, _ = A.fit_motion(avatar.rig, m, tgt, skel=skel)
    assert m2 is m


def test_state_target_hand_proportions_and_frame(avatar):
    from signtranslator.hand_transfer.compensation import PalmModel
    m = _motion(avatar, "EON")
    model = PalmModel.from_json(json.loads((ROOT / "reports" / "hand_transfer_palm_model.json").read_text())["model"])
    ratios = _ratios()
    for side in ("Right", "Left"):
        h = A.state_target_hand(m.canonical, model, ratios, side)
        assert h.shape == (len(m.local_rotations), 21, 3) and np.isfinite(h).all()
        assert np.allclose(np.linalg.norm(h[:, 9], axis=-1), 1.) and np.allclose(h[:, 9, 2], 0.)
        for k, (a, b) in enumerate(A.BONES):
            if a != 0:
                assert np.allclose(np.linalg.norm(h[:, b] - h[:, a], axis=-1), ratios[k])
    r = A.state_target_hand(m.canonical, model, ratios, "Right")
    assert r[:, 4, 0].mean() > r[:, 20, 0].mean()                          # right convention: thumb at +x


def test_contact_switch_pulls_close_pairs_to_the_gap():
    f = A.HandFitter.__new__(A.HandFitter)                              # plan() reads only the options
    f.opt = A.FitOptions(w_relation=0.5, contact=0.15, contact_gap=0.05)
    tgt = np.zeros((1, 21, 3))
    tgt[0, 4] = [0., 1., 0.]
    tgt[0, 8] = [0.05, 1.05, 0.]                                         # index tip touching the thumb tip
    tgt[0, 12] = [0., 1.5, 0.]                                           # middle tip far
    for chain in A.CHAIN_POINTS:
        for j in chain:
            if not tgt[0, j].any():
                tgt[0, j] = [0., 0.5, 0.]
    plan = f.plan(tgt, tgt.copy())
    i8, i12 = plan["rel_points"].index(8), plan["rel_points"].index(12)
    assert np.isclose(np.linalg.norm(plan["rel_want"][0, i8]), 0.05) and plan["rel_weight"][0, i8] == 1.5
    far = (tgt[0, 12] - tgt[0, 4]) * plan["scale"][0, 1:].mean()          # a far pair keeps its (scaled) vector
    assert np.allclose(plan["rel_want"][0, i12], far) and plan["rel_weight"][0, i12] == 0.15


def test_render_wrapper_off_is_byte_identical_and_d1_changes_both_hands(avatar, tmp_path):
    """scripts/render_avatar_hand.py: off leaves the retarget untouched (same object, byte-identical rig bundle);
    d1 changes both hands' rotations and records its options."""
    import hashlib
    from scripts import render_avatar as ra
    from scripts import render_avatar_hand as RH
    from signtranslator.avatar_render import retarget
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.generation import fingerspelling as fs
    assert "hand_redesign" not in Path(ra.__file__).read_text()
    original = retarget.retarget_state
    assert RH.install("off") is original and retarget.retarget_state is original
    state = fs.spell("SO").state
    m = original(avatar.rig, avatar.binding, state, allow_inferred=True, face_units=avatar.face_units)
    assert RH.redesign(avatar.rig, m, "off") is m
    with pytest.raises(ValueError):
        RH.redesign(avatar.rig, m, "d9")

    def bundle(motion, name):
        path = tmp_path / name
        ra.pose_and_bundle(avatar.rig, motion, avatar.attachments, path,
                           deleted_vertices=avatar.wardrobe.body_deleted_vertices, skin_uvs=avatar.uvs,
                           skin_texture=avatar.wardrobe.skin_texture, extra=dict(source="test"))
        return hashlib.sha256(path.read_bytes()).hexdigest()
    plain = bundle(m, "plain.npz")
    assert bundle(RH.redesign(avatar.rig, m, "off"), "off.npz") == plain
    try:
        RH.install("d1")
        d1 = retarget.retarget_state(avatar.rig, avatar.binding, state, allow_inferred=True,
                                     face_units=avatar.face_units)
    finally:
        retarget.retarget_state = original
    assert set(d1.options["anatomical_hand"]) == {"Right", "Left"} and bundle(d1, "d1.npz") != plain
    names = list(avatar.rig.bone_names)
    g0, g1 = (forward_kinematics(avatar.rig, x.local_rotations) for x in (m, d1))
    for bone in ("finger1-1.R", "finger1-1.L"):
        i = names.index(bone)
        assert not np.allclose(g0[:, i, :3, :3], g1[:, i, :3, :3], atol=1e-6), bone
    rec = RH.record("d1")
    assert rec["sides"] == ["Right", "Left"] and len(rec["code"]) == 64 and rec["options"]["w_limit"] == 0.0


# ---- palm model on all bone directions (palm_model_v2) ------------------------------------------------------------

def _hands(rng, n=4, t=120):
    base = np.array([[0, 0, 0], [.3, .1, .15], [.45, .3, .2], [.55, .45, .25], [.6, .6, .25],
                     [.55, .9, 0], [.6, 1.3, 0], [.62, 1.55, 0], [.63, 1.75, 0],
                     [.1, 1., 0], [.1, 1.45, 0], [.1, 1.7, 0], [.1, 1.9, 0],
                     [-.15, .95, 0], [-.17, 1.35, 0], [-.18, 1.6, 0], [-.19, 1.8, 0],
                     [-.35, .85, 0], [-.4, 1.15, 0], [-.42, 1.35, 0], [-.44, 1.5, 0]], dtype=float)
    return [base[None] + rng.normal(0, .04, (t, 21, 3)) for _ in range(n)]


def test_v2_features_are_invariant_and_models_round_trip():
    from signtranslator.hand_transfer import palm_model_v2 as P2
    rng = np.random.default_rng(3)
    hands = _hands(rng)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    f1, ok1 = P2.features_all_from_points(hands[0])
    f2, ok2 = P2.features_all_from_points(1.7 * hands[0] @ q.T + 3.)
    assert f1.shape == (120, 45) and ok1.all() and np.allclose(f1, f2, atol=1e-9)
    m = P2.fit_quad_ridge(hands, alpha=10.)
    again = P2.QuadRidgeModel.from_json(m.to_json())
    x = np.concatenate([P2.features_all_from_points(h)[0] for h in hands])
    assert again.sha256() == m.sha256() and np.allclose(again.predict(x), m.predict(x))
    fit = P2.r2(m, hands)
    assert fit["r2_mean"] > 0 and len(fit["r2_per_target"]) == 12               # in-sample: better than the mean
    knn = P2.fit_knn(hands, k=1)
    y = np.concatenate([HT_targets(h) for h in hands])
    assert np.allclose(knn.predict(x), y)                                       # k=1 returns the frame's own target


def HT_targets(h):
    from signtranslator.hand_transfer.compensation import targets_from_points
    return targets_from_points(h)


def test_v2_canonical_features_contain_the_v1_features(avatar):
    from signtranslator.hand_transfer import palm_model_v2 as P2
    from signtranslator.hand_transfer.compensation import FEATURE_JOINTS, features_from_canonical
    m = _motion(avatar, "EON")
    for side in ("Right", "Left"):
        f1 = features_from_canonical(m.canonical, side).reshape(-1, 7, 3)
        f2 = P2.features_all_from_canonical(m.canonical, side).reshape(-1, 15, 3)
        cols = [P2.ALL_JOINTS.index(j) for j in FEATURE_JOINTS]
        assert np.allclose(f2[:, cols], f1, atol=1e-12)


def test_state_target_hand_takes_explicit_offsets_and_v2_models(avatar):
    from signtranslator.hand_transfer import palm_model_v2 as P2
    m = _motion(avatar, "EON")
    ratios = _ratios()
    T = len(m.local_rotations)
    off = np.tile(np.array([.30, .11, .19, .58, .86, .04, .12, .92, .01, -.13, .86, .04]), (T, 1))
    h = A.state_target_hand(m.canonical, None, ratios, "Right", offsets=off)
    assert np.allclose(h[:, [1, 5, 13, 17]].reshape(T, -1), off)
    hl = A.state_target_hand(m.canonical, None, ratios, "Left", offsets=off)
    assert np.allclose(hl[:, 1], off[:, :3] * [1., 1., -1.])                    # mirrored for a left hand
    rng = np.random.default_rng(4)
    model = P2.fit_quad_ridge(_hands(rng), alpha=10.)
    h2 = A.state_target_hand(m.canonical, model, ratios, "Right")
    want = model.predict(P2.features_all_from_canonical(m.canonical, "Right")).reshape(T, 4, 3)
    assert np.allclose(h2[:, [1, 5, 13, 17]], want)
