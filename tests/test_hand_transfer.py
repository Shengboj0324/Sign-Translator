"""Palm-offset compensation (development option): features, fit, model round trip, and the rig-level placement."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from signtranslator.hand_transfer import compensation as HT


def _hand(rng, t=50):
    base = np.array([[0, 0, 0], [.3, .1, .15], [.45, .3, .2], [.55, .45, .25], [.6, .6, .25],
                     [.55, .9, 0], [.6, 1.3, 0], [.62, 1.55, 0], [.63, 1.75, 0],
                     [.1, 1., 0], [.1, 1.45, 0], [.1, 1.7, 0], [.1, 1.9, 0],
                     [-.15, .95, 0], [-.17, 1.35, 0], [-.18, 1.6, 0], [-.19, 1.8, 0],
                     [-.35, .85, 0], [-.4, 1.15, 0], [-.42, 1.35, 0], [-.44, 1.5, 0]], dtype=float)
    return base[None] + rng.normal(0, .03, (t, 21, 3))


def _rotation(rng):
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_features_and_targets_are_rotation_and_scale_invariant():
    rng = np.random.default_rng(0)
    h = _hand(rng)
    r = _rotation(rng)
    h2 = 3.7 * h @ r.T + np.array([1., -2., .5])
    f1, ok1 = HT.features_from_points(h)
    f2, ok2 = HT.features_from_points(h2)
    assert ok1.all() and ok2.all() and np.allclose(f1, f2, atol=1e-9)
    assert np.allclose(HT.targets_from_points(h), HT.targets_from_points(h2), atol=1e-9)
    assert f1.shape == (50, 21) and HT.targets_from_points(h).shape == (50, 12)


def test_fit_recovers_a_linear_relation_and_round_trips():
    rng = np.random.default_rng(1)
    hands = [_hand(rng, 200) for _ in range(3)]
    model = HT.fit_palm_model(hands, alpha=1e-6)
    x = np.concatenate([HT.features_from_points(h)[0] for h in hands])
    y = np.concatenate([HT.targets_from_points(h) for h in hands])
    res = ((model.predict(x) - y) ** 2).mean()
    assert res <= ((y - y.mean(0)) ** 2).mean() + 1e-12               # never worse than the mean
    again = HT.PalmModel.from_json(model.to_json())
    assert again.sha256() == model.sha256() and np.allclose(again.predict(x), model.predict(x))


@pytest.fixture(scope="module")
def avatar():
    T = pytest.importorskip("scripts.fingerspelling_render_transfer")
    try:
        return T.Avatar()
    except Exception as error:                                       # rig assets absent on this machine
        pytest.skip(f"rig unavailable: {error!r}")


def test_compensation_places_given_offsets_and_keeps_finger_directions(avatar):
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.avatar_render.retarget import retarget_state
    from signtranslator.generation import fingerspelling as fs
    state = fs.spell("SEAT").state
    m = retarget_state(avatar.rig, avatar.binding, state, allow_inferred=True, face_units=avatar.face_units)
    g0 = forward_kinematics(avatar.rig, m.local_rotations)
    h0 = avatar.hand_points(g0, "Right")
    frame = m.canonical.world["RightHand"]
    l09 = np.linalg.norm(h0[:, 9] - h0[:, 0], axis=-1)
    current = np.einsum("tji,tkj->tki", frame, (h0[:, [1, 5, 13, 17]] - h0[:, :1]) / l09[:, None, None])
    wanted = current.copy()
    wanted[:, 1:, 0] += np.array([.08, .05, .08])                     # knuckles spread a little
    m2 = HT.compensate_palm(avatar.rig, m, None, offsets=wanted.reshape(len(frame), -1), points=(5, 13, 17))
    g2 = forward_kinematics(avatar.rig, m2.local_rotations)
    h2 = avatar.hand_points(g2, "Right")
    got = np.einsum("tji,tkj->tki", frame, (h2[:, [1, 5, 13, 17]] - h2[:, :1]) / l09[:, None, None])
    before = np.linalg.norm(current[:, 1:] - wanted[:, 1:], axis=-1).mean()
    after = np.linalg.norm(got[:, 1:] - wanted[:, 1:], axis=-1).mean()
    assert after < 0.35 * before
    names = list(avatar.rig.bone_names)
    for bone in ("finger2-1.R", "finger4-2.R", "finger5-3.R", "finger1-2.R"):   # finger directions unchanged
        i = names.index(bone)
        assert np.allclose(g0[:, i, :3, :3], g2[:, i, :3, :3], atol=1e-9)
    assert np.allclose(h2[:, 1], h0[:, 1]) and np.allclose(h2[:, 9], h0[:, 9])   # thumb base, middle knuckle fixed
    assert m2.options["palm_compensation"]["points"] == [5, 13, 17]


def test_bone_ratios_on_a_scaled_hand():
    rng = np.random.default_rng(4)
    h = _hand(rng, 30)
    r1 = HT.bone_ratios([h])
    r2 = HT.bone_ratios([5. * h])
    assert r1.shape == (20,) and np.allclose(r1, r2) and abs(r1[8] - 1.) < 1e-9          # bone 0->9 is the unit


def test_compensate_hand_variants(avatar):
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.avatar_render.retarget import retarget_state
    from signtranslator.generation import fingerspelling as fs
    rng = np.random.default_rng(5)
    model = HT.fit_palm_model([_hand(rng, 300)], alpha=1.)
    ratios = HT.bone_ratios([_hand(rng, 50)])
    state = fs.spell("SEAT").state
    m = retarget_state(avatar.rig, avatar.binding, state, allow_inferred=True, face_units=avatar.face_units)
    names = list(avatar.rig.bone_names)
    g0 = forward_kinematics(avatar.rig, m.local_rotations)
    with pytest.raises(ValueError):
        HT.compensate_hand(avatar.rig, m, model, None, thumb="chain")
    m1 = HT.compensate_hand(avatar.rig, m, model, ratios, thumb="chain", knuckles="yz")
    g1 = forward_kinematics(avatar.rig, m1.local_rotations)
    for bone in ("finger2-2.R", "finger3-1.R", "finger5-3.R"):                    # finger directions kept
        i = names.index(bone)
        assert np.allclose(g0[:, i, :3, :3], g1[:, i, :3, :3], atol=1e-9)
    assert not np.allclose(g0[:, names.index("finger1-1.R"), :3, :3], g1[:, names.index("finger1-1.R"), :3, :3])
    frame = m.canonical.world["RightHand"]
    wrist = g0[:, names.index("wrist.R"), :3, 3]
    x0 = np.einsum("tji,tj->ti", frame, g0[:, names.index("finger2-1.R"), :3, 3] - wrist)[:, 0]
    x1 = np.einsum("tji,tj->ti", frame, g1[:, names.index("finger2-1.R"), :3, 3] - wrist)[:, 0]
    y0 = np.einsum("tji,tj->ti", frame, g0[:, names.index("finger2-1.R"), :3, 3] - wrist)[:, 1]
    y1 = np.einsum("tji,tj->ti", frame, g1[:, names.index("finger2-1.R"), :3, 3] - wrist)[:, 1]
    assert np.abs(y1 - y0).max() > 1e-4                                         # the knuckle moved ...
    assert np.abs(x1 - x0).max() < 1e-6                                         # ... but not sideways (spread kept)
    m2 = HT.compensate_hand(avatar.rig, m, model, ratios, thumb=None, fingers=None, knuckles=None)
    assert np.allclose(m2.local_rotations, m.local_rotations)                  # nothing requested: unchanged
    assert m1.options["hand_compensation"]["knuckles"] == "yz"


def test_left_hand_is_the_mirrored_right_hand():
    rng = np.random.default_rng(6)
    right = _hand(rng, 40) @ _rotation(rng).T
    left = right * np.array([-1., 1., 1.])                                    # the mirror image is a left hand
    fr, _ = HT.features_from_points(right)
    fl, _ = HT.features_from_points(left, side="Left")
    assert np.allclose(fr, fl, atol=1e-12)
    assert np.allclose(HT.targets_from_points(right), HT.targets_from_points(left, side="Left"), atol=1e-12)
    model = HT.fit_palm_model([_hand(rng, 200)], alpha=1.)
    w_r = HT.palm_targets_world(model, HT.palm_frame(right)[0], fr)
    w_l = HT.palm_targets_world(model, HT.palm_frame(left)[0], fl, side="Left")
    assert np.allclose(w_l, w_r * np.array([-1., 1., 1.]), atol=1e-12)        # mirrored inputs, mirrored outputs


def test_contact_and_left_hand_on_the_rig(avatar):
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.avatar_render.retarget import retarget_state
    from signtranslator.generation import fingerspelling as fs
    rng = np.random.default_rng(7)
    model = HT.fit_palm_model([_hand(rng, 300)], alpha=1.)
    ratios = HT.bone_ratios([_hand(rng, 50)])
    state = fs.spell("EON").state
    m = retarget_state(avatar.rig, avatar.binding, state, allow_inferred=True, face_units=avatar.face_units)
    base = HT.compensate_hand(avatar.rig, m, model, ratios, thumb="chain", knuckles="yz")
    touch = HT.compensate_hand(avatar.rig, m, model, ratios, thumb="chain", knuckles="yz", contact=10.)  # every frame
    names = list(avatar.rig.bone_names)
    g0 = forward_kinematics(avatar.rig, base.local_rotations)
    g1 = forward_kinematics(avatar.rig, touch.local_rotations)
    for bone in ("finger1-1.R", "finger1-2.R", "finger2-1.R", "metacarpal1.R"):  # thumb and knuckles untouched
        i = names.index(bone)
        assert np.allclose(g0[:, i, :3, :3], g1[:, i, :3, :3], atol=1e-9)
    assert not np.allclose(g0[:, names.index("finger3-3.R"), :3, :3], g1[:, names.index("finger3-3.R"), :3, :3])
    left = HT.compensate_hand(avatar.rig, m, model, ratios, side="Left", thumb="chain", knuckles="yz")
    gl = forward_kinematics(avatar.rig, left.local_rotations)
    assert not np.allclose(gl[:, names.index("finger1-1.L"), :3, :3], forward_kinematics(avatar.rig, m.local_rotations)[:, names.index("finger1-1.L"), :3, :3])
    assert np.allclose(gl[:, names.index("finger1-1.R"), :3, :3], forward_kinematics(avatar.rig, m.local_rotations)[:, names.index("finger1-1.R"), :3, :3])


def test_adoption_forecast_rules():
    from scripts import hand_transfer_diag as D
    rows = []
    for p in range(12):
        for k in range(20):                                      # 'e': 240 crops, the fix fixes most of them
            rows.append(dict(person=f"p{p}", letter="e", read=dict(S0="e", S3="n" if k < 10 else "e", V4="e")))
        for k in range(5):                                       # 'k': 60 crops, unchanged
            rows.append(dict(person=f"p{p}", letter="k", read=dict(S0="k", S3="k", V4="k" if k else "v")))
    r = D.forecast(rows, "V4")
    assert r["T1"]["passed"] and r["T1"]["gain"] > 0.3
    assert r["T2"]["today"] == 120 and r["T2"]["fix"] == 0 and r["T2"]["passed"]
    assert r["T3"]["letters"]["E"]["rule"] == "lower bound" and r["T3"]["letters"]["E"]["passed"]
    k = r["T3"]["letters"]["K"]
    assert k["rule"] == "confident harm only" and k["diff"] == pytest.approx(-0.2) and not k["passed"]
    assert "T4_report_only" in r and "T4" not in r


def test_render_option_off_is_byte_identical(avatar, tmp_path):
    """The v4 render path is scripts/render_avatar_ht.py; render_avatar.py has no hand-transfer code. Off: the
    retarget is untouched (same function, same object) and the rig input bundle is byte-identical."""
    import hashlib
    from scripts import render_avatar as ra
    from scripts import render_avatar_ht as RH
    from signtranslator.avatar_render import retarget
    from signtranslator.generation import fingerspelling as fs
    assert "hand_transfer" not in (Path(ra.__file__)).read_text()
    original = retarget.retarget_state
    assert RH.install("off") is original and retarget.retarget_state is original
    m = original(avatar.rig, avatar.binding, fs.spell("SO").state, allow_inferred=True, face_units=avatar.face_units)
    assert RH.compensate(avatar.rig, m, "off") is m
    with pytest.raises(ValueError):
        RH.compensate(avatar.rig, m, "v9")

    def bundle(motion, name):
        path = tmp_path / name
        ra.pose_and_bundle(avatar.rig, motion, avatar.attachments, path, deleted_vertices=avatar.wardrobe.body_deleted_vertices,
                           skin_uvs=avatar.uvs, skin_texture=avatar.wardrobe.skin_texture, extra=dict(source="test"))
        return hashlib.sha256(path.read_bytes()).hexdigest()
    plain = bundle(m, "plain.npz")
    assert bundle(RH.compensate(avatar.rig, m, "off"), "off.npz") == plain
    try:                                                     # v4 wraps retarget_state for the process, and differs
        RH.install("v4")
        m4 = retarget.retarget_state(avatar.rig, avatar.binding, fs.spell("SO").state, allow_inferred=True,
                                     face_units=avatar.face_units)
        assert m4.options["hand_compensation"]["side"] == "Left"
        assert bundle(m4, "v4.npz") != plain
    finally:
        retarget.retarget_state = original
    assert RH.record("v4")["mode"] == "v4" and len(RH.record("v4")["code"]) == 64

def test_fit_leaves_the_intercept_unpenalised():
    rng = np.random.default_rng(8)
    hands = [_hand(rng, 300)]
    model = HT.fit_palm_model(hands, alpha=1e6)                      # heavy ridge: slopes ~ 0, intercept = mean
    x = HT.features_from_points(hands[0])[0]
    y = HT.targets_from_points(hands[0])
    assert np.allclose(model.predict(x).mean(0), y.mean(0), atol=1e-3)


def test_thumb_chain_moves_the_thumb_tip_towards_the_described_hand(avatar):
    from scripts import hand_transfer_diag as D
    from signtranslator.generation import fingerspelling as fs
    import scripts.hand_transfer_diag as DD
    DD._AV = avatar
    r = D.intended_vs_rig(avatar, fs.spell("SEAT").state, "V1")
    assert r["compensated"]["thumb"] < 0.5 * r["production"]["thumb"]


def test_today_arm_is_the_production_motion_and_fix_covers_both_hands(avatar):
    from scripts import hand_transfer_test as HTT
    from signtranslator.generation import fingerspelling as fs
    import scripts.hand_transfer_diag as DD
    state = fs.spell("SO").state
    today, _ = HTT.arm_motion(avatar, state, "today")
    production, _ = avatar.motion(state)
    assert np.array_equal(today.local_rotations, production.local_rotations)
    fix, _ = HTT.arm_motion(avatar, state, "fix")
    assert fix.options["hand_compensation"]["side"] == "Left"            # the last pass: the left hand
    assert not np.array_equal(fix.local_rotations, production.local_rotations)
    del DD


def test_blend_zero_leaves_the_knuckles_where_they_are(avatar):
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.avatar_render.retarget import retarget_state
    from signtranslator.generation import fingerspelling as fs
    rng = np.random.default_rng(9)
    model = HT.fit_palm_model([_hand(rng, 300)], alpha=1.)
    m = retarget_state(avatar.rig, avatar.binding, fs.spell("SO").state, allow_inferred=True, face_units=avatar.face_units)
    m0 = HT.compensate_hand(avatar.rig, m, model, None, thumb=None, knuckles="xyz", blend=0.)
    m1 = HT.compensate_hand(avatar.rig, m, model, None, thumb=None, knuckles="xyz", blend=1.)
    names = list(avatar.rig.bone_names)
    g, g0, g1 = (forward_kinematics(avatar.rig, x.local_rotations) for x in (m, m0, m1))
    i = names.index("finger2-1.R")
    assert np.allclose(g0[:, i, :3, 3], g[:, i, :3, 3], atol=1e-6)
    assert not np.allclose(g1[:, i, :3, 3], g[:, i, :3, 3], atol=1e-4)


def test_thumb_chain_lengths_follow_the_bone_ratios(avatar):
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.avatar_render.retarget import retarget_state
    from signtranslator.generation import fingerspelling as fs
    rng = np.random.default_rng(10)
    model = HT.fit_palm_model([_hand(rng, 300)], alpha=1.)
    ratios = HT.bone_ratios([_hand(rng, 50)])
    longer = ratios.copy()
    longer[1:4] *= 1.5                                        # the thumb's three bones
    m = retarget_state(avatar.rig, avatar.binding, fs.spell("SO").state, allow_inferred=True, face_units=avatar.face_units)
    a = HT.compensate_hand(avatar.rig, m, model, ratios, thumb="chain")
    b = HT.compensate_hand(avatar.rig, m, model, longer, thumb="chain")
    i = list(avatar.rig.bone_names).index("finger1-1.R")
    ga, gb = (forward_kinematics(avatar.rig, x.local_rotations) for x in (a, b))
    assert not np.allclose(ga[:, i, :3, :3], gb[:, i, :3, :3], atol=1e-6)
    assert b.options["hand_compensation"]["ratios"][1] == pytest.approx(round(float(longer[1]), 6))


def test_wrapper_v4_changes_both_hands(avatar):
    from scripts import render_avatar_ht as RH
    from signtranslator.avatar_render import retarget
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.generation import fingerspelling as fs
    original = retarget.retarget_state
    state = fs.spell("SO").state
    base = original(avatar.rig, avatar.binding, state, allow_inferred=True, face_units=avatar.face_units)
    try:
        RH.install("v4")
        v4 = retarget.retarget_state(avatar.rig, avatar.binding, state, allow_inferred=True, face_units=avatar.face_units)
    finally:
        retarget.retarget_state = original
    names = list(avatar.rig.bone_names)
    g0, g1 = (forward_kinematics(avatar.rig, x.local_rotations) for x in (base, v4))
    for bone in ("finger1-1.R", "finger1-1.L"):
        i = names.index(bone)
        assert not np.allclose(g0[:, i, :3, :3], g1[:, i, :3, :3], atol=1e-6), bone
    assert RH.record("v4")["sides"] == ["Right", "Left"]
