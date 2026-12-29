"""Adversarial tests from the independent review of the wrist composition research (``reports/wrist_composition_review.md``).

Each test pins a behaviour of ``signtranslator.generation.wrist_composition`` that ``tests/test_wrist_composition.py`` leaves free: in
the review's mutation run, 15 of 24 source mutants survived that suite; every test here kills at least one of them. One test is a
strict xfail: it records a defect of the weak-hand hold (a held pose copied from an invalid frame), which no declared read uses."""
from dataclasses import replace

import numpy as np
import pytest

from signtranslator.generation import compositional as comp
from signtranslator.generation import wrist_composition as wc
from tests.test_transition_model import random_state


def _wrists(T):
    return np.zeros((T, 2, 2)), np.ones((T, 2), bool)


# ---- travel trim --------------------------------------------------------------------------------------------------------------------

def test_trim_measures_distance_to_the_sign_pose_not_step_size():
    """Steps of 0.1 are each below tau = 0.25, but the trim must stop once the wrist is more than 0.25 from the sign's own pose."""
    w, ok = _wrists(12)
    w[:6, :, 1] = np.array([-.5, -.4, -.3, -.2, -.1, 0.])[:, None]      # lead: approach in 0.1 steps to the sign start (frame 5)
    w[6:, :, 1] = np.array([0., .1, .2, .3, .4, .5])[:, None]           # trail: leave in 0.1 steps from the sign end (frame 6)
    assert wc.travel_trim_window(w, ok, 0, 11, 5, 6, tau=.25) == (3, 8)


def test_trim_threshold_is_inclusive():
    w, ok = _wrists(5)
    w[:3, :, 1] = np.array([-.5, -.25, 0.])[:, None]                     # binary-exact: frame 1 is exactly tau from frame 2
    w[3:, :, 1] = np.array([.25, .5])[:, None]
    assert wc.travel_trim_window(w, ok, 0, 4, 2, 2, tau=.25) == (1, 3)


def test_trim_needs_every_valid_wrist_near():
    """Only the left wrist approaches from rest; the right is still. The left's travel alone must cut the margin."""
    w, ok = _wrists(8)
    w[:3, 0, 1] = [-1., -.8, -.6]
    assert wc.travel_trim_window(w, ok, 0, 7, 3, 4, tau=.2) == (3, 7)
    w2 = w.copy()
    w2[:, [0, 1]] = w[:, [1, 0]]                                         # mirrored: the right wrist alone approaches
    assert wc.travel_trim_window(w2, ok, 0, 7, 3, 4, tau=.2) == (3, 7)


def test_trim_keeps_the_margin_when_the_reference_frame_is_untracked():
    w, ok = _wrists(8)
    w[:3, :, 1] = -1.
    ok[3] = False                                                        # the sign's first frame has no valid wrist
    assert wc.travel_trim_window(w, ok, 0, 7, 3, 4, tau=.1)[0] == 0


def test_trim_ignores_a_wrist_untracked_at_the_reference():
    """The left wrist is untracked at the sign's first frame (its stored point is garbage); only the right wrist is compared."""
    w, ok = _wrists(8)
    w[3, 0] = [9., 9.]
    ok[3, 0] = False
    assert wc.travel_trim_window(w, ok, 0, 7, 3, 4, tau=.1) == (0, 7)


def test_trim_cuts_at_the_first_far_frame_even_if_earlier_frames_return_near():
    w, ok = _wrists(6)
    w[:4, :, 1] = np.array([0., 0., 1., 0.])[:, None]                   # frame 2 far, frames 0-1 near again
    assert wc.travel_trim_window(w, ok, 0, 5, 4, 5, tau=.1) == (3, 5)


def test_trim_single_frame_clip():
    w, ok = _wrists(1)
    assert wc.travel_trim_window(w, ok, 0, 0, 0, 0, tau=.2) == (0, 0)


def test_trimmed_render_keeps_the_plan_length_and_the_trimmed_endpoints():
    """The plan is unchanged, so the length is; each core starts and ends on its trimmed window's native frames."""
    clips = [random_state(14, seed=10 + k) for k in range(3)]
    windows = [(1, 12), (2, 11), (0, 13)]
    plan = dict(cores=[7, 5, 9], gaps=[3, 2], lead=0, trail=0, frames=26)
    state = comp.render(comp.parts_from_pieces([dict(state=c, lo=a, hi=b) for c, (a, b) in zip(clips, windows)]), plan)
    assert len(state.timestamps) == plan["frames"]
    body = state.channels["body"].values
    for (s, e), c, (a, b) in zip(wc.core_spans(plan), clips, windows):
        np.testing.assert_allclose(body[s], c.channels["body"].values[a], atol=1e-6)
        np.testing.assert_allclose(body[e], c.channels["body"].values[b], atol=1e-6)


def test_clip_wrists_is_the_metric_normalisation():
    """``clip_wrists`` claims ``keypoint_statistics``' view: ``keypoints2d.normalise`` (clip-median midpoint and width) at the wrists."""
    from signtranslator.data.keypoints2d import from_state, normalise
    s = random_state(20, seed=7)
    p, ok = from_state(s)
    ref = normalise(p, ok, y_down=False)[:, list(wc.WRISTS)]
    w, v = wc.clip_wrists(s)
    np.testing.assert_array_equal(v, ok[:, list(wc.WRISTS)])
    np.testing.assert_allclose(w[v], ref[v], atol=1e-5)


# ---- phrase-final lengthening and plan helpers ------------------------------------------------------------------------------------

def test_final_lengthening_skips_truncated_empty_cores():
    plan = dict(cores=[1, 1, 0, 0], gaps=[0, 0, 0], lead=0, trail=0, frames=2)
    out = wc.final_lengthening(plan, 2.)
    assert out["cores"] == [1, 2, 0, 0] and out["frames"] == 3


def test_final_lengthening_rounds_to_nearest():
    out = wc.final_lengthening(dict(cores=[7], gaps=[], lead=0, trail=0, frames=7), 1.67)   # 11.69
    assert out["cores"] == [12] and out["frames"] == 12


def test_core_spans_counts_the_lead():
    assert wc.core_spans(dict(cores=[3, 4], gaps=[2], lead=2, trail=0)) == [(2, 4), (7, 10)]


# ---- weak-hand hold (research only; no declared read uses it) ---------------------------------------------------------------------

def _sentence(n_words, core=6, gap=3, seed=0):
    clips = [random_state(core + 4, seed=seed + k) for k in range(n_words)]
    parts = comp.parts_from_pieces([dict(state=c, lo=2, hi=core + 1) for c in clips])
    plan = dict(cores=[core] * n_words, gaps=[gap] * (n_words - 1), lead=0, trail=0, frames=core * n_words + gap * (n_words - 1))
    return comp.render(parts, plan), plan


def _cols(state):
    labels = list(state.channels["body"].labels)
    return [labels.index(j) for j in wc.LEFT_ARM]


def test_hold_anticipates_the_following_two_handed_sign_first_frame():
    s, plan = _sentence(3, seed=3)
    h = wc.weak_hand_hold(s, plan, [True, False, False])
    spans, cols = wc.core_spans(plan), _cols(s)
    np.testing.assert_allclose(h.channels["body"].values[spans[0][0]][cols], s.channels["body"].values[spans[1][0]][cols])


def test_hold_medoid_is_the_least_total_squared_distance_frame():
    s, plan = _sentence(3, seed=5)
    h = wc.weak_hand_hold(s, plan, [True, True, True], source="medoid")
    cols = _cols(s)
    x = s.channels["body"].values[:, cols].reshape(len(s.timestamps), -1)
    spans = wc.core_spans(plan)
    frames = np.concatenate([np.arange(a, b + 1) for a, b in spans])
    d = ((x[frames][:, None] - x[frames][None]) ** 2).sum(-1).sum(1)
    np.testing.assert_allclose(h.channels["body"].values[spans[0][0]][cols], s.channels["body"].values[frames[np.argmin(d)]][cols])


def test_hold_rebridges_the_join_out_of_a_run():
    """The join out of a held run is a fresh bridge from the held pose to the next sign's first frame, interior weights only. (The join
    into the run is constant under perseveration: its two ends are the same pose.)"""
    from signtranslator.pose.multichannel import CHANNELS
    s, plan = _sentence(4, seed=8)
    h = wc.weak_hand_hold(s, plan, [False, True, False, False])
    spans, cols = wc.core_spans(plan), _cols(s)
    g0, g1 = spans[1][1] + 1, spans[2][0] - 1
    v = h.channels["body"].values
    n = g1 - g0 + 1
    alpha = (np.arange(n) + 1.) / (n + 1)
    want = comp.blend_values(CHANNELS["body"][0], np.repeat(v[g0 - 1][cols][None], n, 0), np.repeat(v[g1 + 1][cols][None], n, 0), alpha)
    np.testing.assert_allclose(v[g0:g1 + 1][:, cols], want, atol=1e-6)
    assert not np.allclose(v[g0:g1 + 1][:, cols], s.channels["body"].values[g0:g1 + 1][:, cols])


def _untrack(state, t, cols):
    """``state`` with the body joints ``cols`` untracked at frame ``t`` (valid, observed and confidence off, values zero: the canonical
    absent payload)."""
    body = state.channels["body"]
    valid, observed, conf, values = body.valid.copy(), body.observed.copy(), body.confidence.copy(), body.values.copy()
    valid[t, cols] = observed[t, cols] = False
    conf[t, cols] = 0.
    values[t, cols] = 0.
    body = replace(body, valid=valid, observed=observed, confidence=conf, values=values)
    return replace(state, channels=dict(state.channels, body=body))


def test_hold_zeroes_invalid_frames():
    s, plan = _sentence(3, seed=9)
    cols = _cols(s)
    t = wc.core_spans(plan)[1][0] + 1
    s = _untrack(s, t, cols)
    h = wc.weak_hand_hold(s, plan, [False, True, False])
    assert np.all(h.channels["body"].values[t][cols] == 0.)


@pytest.mark.xfail(strict=True, raises=ValueError,
                   reason="review finding N5: the held pose is copied from the source frame even where that frame's left arm is "
                          "untracked (zero payload), so tracked frames receive a zero rotation and the state fails validation")
def test_hold_never_takes_its_pose_from_an_untracked_frame():
    s, plan = _sentence(3, seed=11)
    cols = _cols(s)
    src = wc.core_spans(plan)[0][1]                                      # perseveration source: sign 0's last frame
    s = _untrack(s, src, cols)
    h = wc.weak_hand_hold(s, plan, [False, True, False])
    a, b = wc.core_spans(plan)[1]
    held = h.channels["body"].values[a:b + 1][:, cols]
    assert not np.any(np.all(held == 0., axis=-1))
