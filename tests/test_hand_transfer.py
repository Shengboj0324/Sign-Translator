"""Palm-offset compensation (development option): features, fit, model round trip, and the rig-level placement."""
from __future__ import annotations

import numpy as np
import pytest

from signtranslator.avatar_render import hand_transfer as HT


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
