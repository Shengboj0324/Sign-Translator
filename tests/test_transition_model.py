"""Learned transitions (signtranslator.generation.transition_model) and the scripts around them: the torch arm chain
equals canonical_skeleton's, an untrained model is exactly the composition's linear join, features round-trip, the
loss is zero on the truth and penalises slow or jerky gaps, the windows builder keeps How2Sign train outside c00 and
splits by video, and the headroom script's join placement keeps every real frame outside the gaps."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from signtranslator.generation import compositional as comp
from signtranslator.generation import transition_model as tm
from signtranslator.generation.canonical_skeleton import skeleton_positions
from tests.test_generation_canonical_skeleton import rest_state


def random_state(frames=12, seed=0, smooth=True):
    """rest_state with random, smoothly varying rotations on every body and finger joint."""
    rng = np.random.default_rng(seed)
    s = rest_state(frames)
    channels = dict(s.channels)
    for name in ("body", "left_hand", "right_hand", "head_rotation"):
        c = channels[name]
        J = c.values.shape[1]
        base = np.tile(np.array([1., 0., 0., 0., 1., 0.]), (J, 1)) + .3 * rng.normal(size=(J, 6))
        drift = .05 * rng.normal(size=(J, 6))
        t = np.arange(frames)[:, None, None]
        v = base[None] + drift[None] * (t if smooth else rng.normal(size=(frames, 1, 1)) * 3)
        v, _ = comp._gram_schmidt(v)
        channels[name] = replace(c, values=v, valid=np.ones((frames, J), bool),
                                 confidence=np.ones((frames, J)), observed=np.ones((frames, J), bool))
    return replace(s, channels=channels)


# ---- kinematics and features -------------------------------------------------------------------------------------------

def test_torch_arm_chain_equals_canonical_skeleton():
    s = random_state(5, seed=3)
    joints, pos, _ = skeleton_positions(s)
    idx = [joints.index(j) for j in ("LeftShoulder", "RightShoulder", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand")]
    values, ok = tm.state_features(s)
    assert ok.all() and values.shape == (5, tm.JOINTS, 6)
    got = tm.arm_points(torch.from_numpy(values).double()).numpy()
    np.testing.assert_allclose(got, pos[:, idx], atol=1e-6)


def test_features_round_trip_and_other_channels_untouched():
    s = random_state(6, seed=1)
    values, ok = tm.state_features(s)
    back = tm.with_features(s, values * 2.)          # scaled 6D columns project back to the same rotations
    v2, ok2 = tm.state_features(back)
    np.testing.assert_allclose(v2, values, atol=1e-5)
    assert ok2.all()
    for name in ("head_rotation", "face", "root_translation"):
        np.testing.assert_array_equal(back.channels[name].values, s.channels[name].values)
    body = back.channels["body"]
    other = [k for k, label in enumerate(body.labels) if label not in tm.MODEL_BODY]
    np.testing.assert_array_equal(body.values[:, other], s.channels["body"].values[:, other])
    assert not body.observed[:, [body.labels.index(j) for j in tm.MODEL_BODY]].any()


def test_features_refuse_a_wrong_layout():
    s = random_state(3)
    with pytest.raises(ValueError):
        tm.with_features(s, np.zeros((2, tm.JOINTS, 6)))


# ---- the network is the linear join until trained -----------------------------------------------------------------------

def test_untrained_model_returns_the_linear_join():
    torch.manual_seed(0)
    model = tm.build_model(tm.TransitionConfig(context=4, max_gap=10, width=32, layers=1, heads=2)).eval()
    a, b = random_state(9, seed=2), random_state(7, seed=5)
    for n in (1, 3, 10):
        gap = tm.predict_gap(model, a, b, n)
        va, _ = tm.state_features(a)
        vb, _ = tm.state_features(b)
        np.testing.assert_allclose(gap, tm.linear_features(va[-1], vb[0], n), atol=1e-6)
        learned = tm.learned_bridge(model, a, b, n)
        linear = comp.bridge(a, b, n)
        for name in ("body", "left_hand", "right_hand", "face", "head_rotation"):
            np.testing.assert_allclose(learned.channels[name].values, linear.channels[name].values, atol=1e-5)
            np.testing.assert_array_equal(learned.channels[name].valid, linear.channels[name].valid)


def test_render_learned_untrained_equals_render():
    torch.manual_seed(0)
    model = tm.build_model(tm.TransitionConfig(context=4, max_gap=12, width=32, layers=1, heads=2)).eval()
    cores = [random_state(f, seed=k) for k, f in enumerate((9, 6, 11))]
    parts = dict(cores=cores, transitions=[None, None], lead=(cores[0], 0), trail=(cores[-1], 10))
    plan = dict(cores=[5, 4, 7], gaps=[6, 3], lead=0, trail=0, frames=25)
    a = comp.render(parts, plan)
    b = tm.render_learned(parts, plan, model)
    assert len(b.timestamps) == 25
    for name in a.channels:
        np.testing.assert_allclose(b.channels[name].values, a.channels[name].values, atol=1e-5)


def test_gap_longer_than_the_model_keeps_the_linear_bridge():
    model = tm.build_model(tm.TransitionConfig(context=4, max_gap=4, width=32, layers=1, heads=2)).eval()
    a, b = random_state(6, seed=1), random_state(6, seed=2)
    out = tm.learned_bridge(model, a, b, 9)
    np.testing.assert_array_equal(out.channels["body"].values, comp.bridge(a, b, 9).channels["body"].values)


def test_context_block_pads_short_clips():
    v = np.arange(3, dtype=np.float32)[:, None, None] * np.ones((3, 2, 6), np.float32)
    ok = np.ones((3, 2), bool)
    tail, _ = tm.context_block(v, ok, 5, tail=True)
    head, _ = tm.context_block(v, ok, 5, tail=False)
    assert tail[:, 0, 0].tolist() == [0, 0, 0, 1, 2] and head[:, 0, 0].tolist() == [0, 1, 2, 2, 2]


def test_save_and_load_round_trip(tmp_path):
    torch.manual_seed(1)
    model = tm.build_model(tm.TransitionConfig(context=4, max_gap=6, width=32, layers=1, heads=2))
    with torch.no_grad():
        model.out.bias.add_(.01)
    sha = tm.save_model(model, tmp_path / "m.pt")
    back = tm.load_model(tmp_path / "m.pt", sha)
    for k, v in model.state_dict().items():
        assert torch.equal(v, back.state_dict()[k])
    with pytest.raises(ValueError):
        tm.load_model(tmp_path / "m.pt", "0" * 64)


# ---- the loss ---------------------------------------------------------------------------------------------------------

def _batch(n=6, G=8, C=4, seed=0):
    s = random_state(C + n + C, seed=seed)
    v, ok = tm.state_features(s)
    t = np.zeros((G, tm.JOINTS, 6), np.float32)
    t[:n] = v[C:C + n]
    okt = np.zeros((G, tm.JOINTS), bool)
    okt[:n] = True
    to = lambda x: torch.from_numpy(np.ascontiguousarray(x))[None]  # noqa: E731
    return to(v[:C]), to(ok[:C]), to(t), to(okt), to(v[C + n:]), to(ok[C + n:]), torch.tensor([n])


def test_loss_is_zero_on_the_truth_and_positive_off_it():
    ca, oa, t, okt, cb, ob, n = _batch()
    terms = tm.transition_loss(t.clone(), t, okt, ca, oa, cb, ob, n)
    assert float(terms["total"]) < 1e-6
    # the frozen gap (first context frame held): slow, so the speed term and velocity terms rise
    frozen = ca[:, -1:].expand_as(t).clone()
    off = tm.transition_loss(frozen, t, okt, ca, oa, cb, ob, n)
    assert float(off["speed"]) > 0 and float(off["vel"]) > 0 and float(off["pos"]) > 0


def test_loss_ignores_padding_frames_and_has_gradients():
    ca, oa, t, okt, cb, ob, n = _batch(n=5, G=8)
    pred = t.clone()
    pred[:, 5:] = 9.                                         # garbage past n
    assert float(tm.transition_loss(pred, t, okt, ca, oa, cb, ob, n)["total"]) < 1e-6
    model = tm.build_model(tm.TransitionConfig(context=4, max_gap=8, width=32, layers=1, heads=2))
    out = model(ca, oa, cb, ob, n)
    loss = tm.transition_loss(out, t, okt, ca, oa, cb, ob, n)["total"]
    loss.backward()
    assert model.out.weight.grad is not None and model.out.weight.grad.abs().sum() > 0


def test_jerk_term_penalises_only_jerk_above_real():
    ca, oa, t, okt, cb, ob, n = _batch(n=6, G=8)
    noisy = t.clone()
    noisy[:, :6] += .2 * torch.randn_like(noisy[:, :6])
    assert float(tm.transition_loss(noisy, t, okt, ca, oa, cb, ob, n)["jerk"]) > 0


# ---- the windows builder ------------------------------------------------------------------------------------------------

def test_windows_split_by_video_and_never_c00():
    import scripts.transitions.build_windows as bw
    recs = [dict(corpus=bw.H2S, partition="train", signer_component=c, sign=f"{v}_{k}-1-rgb_front",
                 continuous=dict(state_key="k", state_sha256="s"))
            for v in ("vidA", "vidB", "vidC", "vidD", "vidE") for k in range(3) for c in ("c02",)]
    recs += [dict(corpus=bw.H2S, partition="train", signer_component="c00", sign="vidZ_0-1-rgb_front",
                  continuous=dict(state_key="k", state_sha256="s")),
             dict(corpus=bw.H2S, partition="val", signer_component="c02", sign="vidY_0-1-rgb_front",
                  continuous=dict(state_key="k", state_sha256="s")),
             dict(corpus=bw.H2S, partition="test", signer_component="c03", sign="vidX_0-1-rgb_front",
                  continuous=dict(state_key="k", state_sha256="s"))]
    out = bw.how2sign_records(dict(records=recs), .4)
    signs = {r["sign"] for v in out.values() for r in v}
    assert not any(s.startswith(("vidZ", "vidY", "vidX")) for s in signs)
    vt = {bw.video_of(r["sign"]) for r in out["train"]}
    vh = {bw.video_of(r["sign"]) for r in out["heldout"]}
    assert not vt & vh and len(signs) == 15


def test_window_ok_needs_the_arm_chain_at_both_boundaries():
    import scripts.transitions.build_windows as bw
    ok = np.ones((30, tm.JOINTS), bool)
    assert bw.window_ok(ok, 10, 5, 4, .8)
    ok2 = ok.copy()
    ok2[9, 2] = False                                       # LeftUpperArm at the frame before the gap
    assert not bw.window_ok(ok2, 10, 5, 4, .8)
    assert not bw.window_ok(ok, 2, 5, 4, .8)                # context would leave the clip
    rng = np.random.default_rng(0)
    wins = bw.random_windows(np.zeros((200, tm.JOINTS, 6), np.float32), ok.repeat(7, 0)[:200], rng, 6, context=4,
                             min_gap=2, max_gap=10, min_valid=.8)
    spans = sorted((s - 4, s + n + 4) for s, n in wins)
    assert all(b <= c for (_, b), (c, _) in zip(spans, spans[1:]))   # windows never overlap


# ---- the headroom script's join placement -----------------------------------------------------------------------------

def test_headroom_plan_windows_and_join_keep_real_frames():
    import scripts.transitions.headroom_joins as hj
    windows = hj.plan_windows([4, 5, 3], [2, 3])
    assert windows == [(4, 6), (11, 14)]
    plan = hj.windows_plan(windows, 17)
    assert plan["cores"] == [4, 5, 3] and plan["gaps"] == [2, 3]
    s = random_state(17, seed=4)
    j = hj.joined(s, plan)
    body = j.channels["body"].values
    keep = [k for k in range(17) if not any(a <= k < b for a, b in windows)]
    np.testing.assert_array_equal(body[keep], s.channels["body"].values[keep])
    gap = comp.bridge(comp.take_frames(s, np.arange(0, 4)), comp.take_frames(s, np.arange(6, 11)), 2)
    np.testing.assert_allclose(body[4:6], gap.channels["body"].values, atol=1e-12)


def test_headroom_aligned_windows_stay_apart_and_inside():
    import scripts.transitions.headroom_joins as hj
    rng = np.random.default_rng(0)
    T = 60
    pts = np.cumsum(rng.normal(size=(T, 48, 2)), axis=0).astype(np.float32)
    ok = np.ones((T, 48), bool)
    windows = [(5, 12), (14, 20), (40, 48), (50, 59)]
    out = hj.aligned_windows(windows, T, pts, ok, 6)
    assert [b - a for a, b in out] == [b - a for a, b in windows]
    assert out[0][0] >= 1 and out[-1][1] <= T - 1
    assert all(b < c for (_, b), (c, _) in zip(out, out[1:]))
    for (a, b), (c, d) in zip(windows, out):
        assert abs(c - a) <= 6
    # a straight-line segment is where the join moves to
    line = np.zeros((T, 48, 2), np.float32)
    line[:, :, 0] = np.where(np.arange(T) < 30, 0., np.arange(T) - 30.)[:, None]
    line[:30, :, 1] = rng.normal(size=(30, 48))
    got = hj.aligned_windows([(26, 30)], T, line, ok, 6)
    assert got[0][0] >= 30


def test_untrained_minimum_jerk_baseline_equals_the_minimum_jerk_bridge():
    from signtranslator.generation.composition_space import minimum_jerk_bridge
    torch.manual_seed(0)
    model = tm.build_model(tm.TransitionConfig(context=4, max_gap=10, width=32, layers=1, heads=2,
                                               baseline="minimum_jerk")).eval()
    a, b = random_state(9, seed=2), random_state(7, seed=5)
    for n in (2, 7):
        learned = tm.learned_bridge(model, a, b, n)
        mj = minimum_jerk_bridge(a, b, n)
        np.testing.assert_allclose(tm.state_features(learned)[0], tm.state_features(mj)[0], atol=1e-5)
        # joints the model does not write keep the linear bridge (here: the legs)
        legs = [learned.channels["body"].labels.index(j) for j in ("LeftThigh", "RightShin")]
        np.testing.assert_allclose(learned.channels["body"].values[:, legs],
                                   comp.bridge(a, b, n).channels["body"].values[:, legs], atol=1e-12)
    with pytest.raises(ValueError):
        tm.build_model(tm.TransitionConfig(baseline="spline"))
