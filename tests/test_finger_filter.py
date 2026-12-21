"""W2(b) finger filter (composition_v2.finger_filter_state; reports/w2b_finger_filter.md): zero phase, the clock and the marks
kept, held poses not moved, no overshoot inside a run at order 1, only the finger channels touched, invalid frames and gaps respected, and
the documented frequency response."""
from dataclasses import replace

import numpy as np
import pytest
import torch

from signtranslator.generation import composition_v2 as cv2
from signtranslator.pose.rotations import axis_angle_to_matrix, matrix_to_rotation_6d
from tests.test_generation_signing_space import signer_state

W, ORDER = cv2.FINGER_FILTER_W2B


def to6d(axis_angle):
    return matrix_to_rotation_6d(axis_angle_to_matrix(torch.from_numpy(np.asarray(axis_angle, float)))).numpy()


def angle_about(values6d, axis):
    """signed rotation angle about ``axis`` of (..., 6) values that rotate only about it"""
    from signtranslator.generation.motion_metrics import _matrices
    R = _matrices(np.asarray(values6d, float))
    from scipy.spatial.transform import Rotation
    v = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_rotvec().reshape(R.shape[:-2] + (3,))
    return v @ np.asarray(axis, float)


def with_hands(state, left_angles, right_angles=None, axis=(1., 0., 0.), valid=None):
    """``state`` whose two hand channels rotate every finger joint by the given (T,) angles about ``axis``."""
    out = dict(state.channels)
    for name, ang in (("left_hand", left_angles), ("right_hand", left_angles if right_angles is None else right_angles)):
        c = state.channels[name]
        T, J = c.values.shape[:2]
        aa = np.asarray(ang, float)[:, None, None] * np.asarray(axis, float)[None, None] * np.ones((1, J, 1))
        v = valid if valid is not None else np.ones((T, J), bool)
        out[name] = replace(c, values=np.where(v[..., None], to6d(aa), 0.), valid=v.copy(), observed=v.copy(),
                            confidence=v.astype(float))
    return replace(state, channels=out)


def base(frames=120, seed=3):
    return signer_state(seed, frames=frames, amplitude=.4)


def test_only_the_finger_channels_change_and_the_clock_and_marks_are_kept():
    s = base()
    rng = np.random.default_rng(0)
    s = with_hands(s, np.cumsum(rng.normal(0, .05, 120)))
    out = cv2.finger_filter_state(s, W, order=ORDER)
    assert out.timestamps is s.timestamps and out.clock_id == s.clock_id and out.sample_id == s.sample_id
    for name, c in s.channels.items():
        o = out.channels[name]
        if name in cv2.FINGER_CHANNELS:
            assert not np.array_equal(o.values, c.values)
            for field in ("valid", "observed", "confidence"):
                assert getattr(o, field) is getattr(c, field)          # the marks are the input's own objects
            assert (o.labels, o.coordinate_frame, o.units, o.convention, o.source_sha256) == (
                c.labels, c.coordinate_frame, c.units, c.convention, c.source_sha256)
            assert o.values.dtype == c.values.dtype and o.values.shape == c.values.shape
        else:
            assert o is c                                              # body (wrist rotation included), face, root: untouched
    a, b = out.channels["left_hand"].values[..., :3], out.channels["left_hand"].values[..., 3:]
    assert np.allclose(np.linalg.norm(a, axis=-1), 1.) and np.allclose(np.linalg.norm(b, axis=-1), 1.)
    assert np.allclose((a * b).sum(-1), 0., atol=1e-9)


def test_zero_phase_time_reversal_and_no_lag():
    s = base(frames=144)
    t = np.arange(144) / 24.
    rng = np.random.default_rng(1)
    ang = .6 * np.exp(-((t - 3.) / .35) ** 2) + .02 * rng.normal(size=144)     # a symmetric pulse plus jitter
    s = with_hands(s, ang)
    out = cv2.finger_filter_state(s, W, order=ORDER)
    y = angle_about(out.channels["right_hand"].values[:, 4], (1., 0., 0.))
    clean = .6 * np.exp(-((t - 3.) / .35) ** 2)
    assert int(np.argmax(y)) == int(np.argmax(clean))                       # the peak stays on its frame
    lags = range(-6, 7)
    xc = [np.dot(np.roll(y, k)[10:-10], clean[10:-10]) for k in lags]
    assert list(lags)[int(np.argmax(xc))] == 0                              # no delay, unlike a causal filter
    rev = replace(s, channels={n: replace(c, values=c.values[::-1].copy(), valid=c.valid[::-1].copy())
                               for n, c in s.channels.items()})
    back = cv2.finger_filter_state(rev, W, order=ORDER)
    # forward-backward is symmetric in time: the reversed clip gives the reversed result (away from the padded ends)
    np.testing.assert_allclose(back.channels["right_hand"].values[::-1][24:-24], out.channels["right_hand"].values[24:-24],
                               atol=1e-6)


@pytest.mark.parametrize("hz,order", [cv2.FINGER_FILTER_W2B, cv2.FINGER_FILTER_EDGE, (3., 4)])
def test_a_held_handshape_does_not_move(hz, order):
    s = base()
    held = with_hands(s, np.full(120, .7))                                  # every joint held at 0.7 rad for the whole run
    out = cv2.finger_filter_state(held, hz, order=order)
    np.testing.assert_allclose(out.channels["left_hand"].values, held.channels["left_hand"].values, atol=1e-12)
    # a hold inside motion: far from the moves it returns to the held pose
    ang = np.r_[np.linspace(0., .7, 10), np.full(80, .7), np.linspace(.7, 0., 10), np.zeros(20)]
    moved = cv2.finger_filter_state(with_hands(s, ang), hz, order=order)
    y = angle_about(moved.channels["left_hand"].values[:, 7], (1., 0., 0.))
    assert np.abs(y[35:65] - .7).max() < 1e-3


def test_order_one_never_overshoots_a_handshape_change():
    s = base()
    ang = np.r_[np.zeros(50), np.full(70, .9)]                               # a sudden handshape change
    out = cv2.finger_filter_state(with_hands(s, ang), W, order=1)
    y = angle_about(out.channels["left_hand"].values[:, 2], (1., 0., 0.))
    assert y.min() >= -1e-9 and y.max() <= .9 + 1e-9                       # stays between the two handshapes
    assert np.all(np.diff(y) >= -1e-9)                                       # and moves one way
    assert y[49] < .45 < y[50] and y[49] + y[50] == pytest.approx(.9, abs=.01)   # symmetric about the change: no lag
    assert abs(y[30]) < .01 and abs(y[70] - .9) < .01                       # both handshapes reached within 20 frames
    four = cv2.finger_filter_state(with_hands(s, ang), 2., order=4)          # a 4th order rings: the reason for order 1
    y4 = angle_about(four.channels["left_hand"].values[:, 2], (1., 0., 0.))
    assert y4.max() > .9 + 1e-3


def test_jitter_is_removed_and_the_response_is_as_documented():
    s = base(frames=192)
    jitter = .1 * (-1.) ** np.arange(192)                                     # 12 Hz frame-to-frame wobble
    out = cv2.finger_filter_state(with_hands(s, jitter), W, order=ORDER)
    y = angle_about(out.channels["left_hand"].values[:, 5], (1., 0., 0.))
    assert np.abs(y[20:-20]).max() < .001
    t = np.arange(192) / 24.
    for f, gain in ((.5, .937), (1.9, .5), (4., .162)):                    # |H|^2 of the 1st-order Butterworth
        x = .2 * np.sin(2 * np.pi * f * t)
        o = cv2.finger_filter_state(with_hands(s, x), W, order=ORDER)
        y = angle_about(o.channels["left_hand"].values[:, 5], (1., 0., 0.))
        mid = slice(48, 144)
        assert np.dot(y[mid], x[mid]) / np.dot(x[mid], x[mid]) == pytest.approx(gain, abs=.03)


def test_invalid_frames_are_untouched_and_gaps_are_not_crossed():
    s = base()
    valid = np.ones((120, 15), bool)
    valid[50:56] = False
    ang = np.r_[np.zeros(53), np.full(67, .8)]
    s = with_hands(s, ang, valid=valid)
    raw = s.channels["left_hand"].values.copy()
    out = cv2.finger_filter_state(s, W, order=ORDER)
    o = out.channels["left_hand"].values
    np.testing.assert_array_equal(o[50:56], raw[50:56])
    np.testing.assert_allclose(o[:50], raw[:50], atol=1e-12)                 # each run filtered alone: the step at 53 is in
    np.testing.assert_allclose(o[56:], raw[56:], atol=1e-12)                 # the gap, so neither run sees it
    c = s.channels["left_hand"]
    none = np.zeros((120, 15), bool)
    no_hands = replace(s, channels={**s.channels, "left_hand": replace(c, values=np.zeros_like(c.values), valid=none,
                                                                       observed=none, confidence=none.astype(float))})
    assert cv2.finger_filter_state(no_hands, W).channels["left_hand"] is no_hands.channels["left_hand"]


def test_refusals_and_parsing():
    s = base()
    with pytest.raises(ValueError, match="24 fps"):
        cv2.finger_filter_state(replace(s, timestamps=np.arange(120) / 30.), W)
    assert cv2.parse_finger_filter("1.9") == (1.9, 1) and cv2.parse_finger_filter("5,4") == (5., 4)
    for bad in ("0", "12", "-1", "x", "2,0", "2,9", "2,x", "nan"):
        with pytest.raises(ValueError):
            cv2.parse_finger_filter(bad)


def test_the_interior_of_a_run_never_overshoots_and_only_its_ends_may():
    """Order 1: every frame but a run's ends (first and last; in runs of 5 frames or fewer also the second and second-to-last) stays within
    the range of its run's angles; the ends overshoot by at most about 10% of the range (odd padding, kept: the evidence used it)."""
    rng = np.random.default_rng(7)
    axis = (1., 0., 0.)
    worst_end = 0.
    for trial in range(120):
        T = int(rng.integers(3, 160))
        kind = trial % 3
        ang = (rng.normal(0, .3, T) if kind == 0 else np.cumsum(rng.normal(0, .05, T)) if kind == 1 else .4 * np.sign(rng.normal(size=T)))
        valid = np.ones((T, 15), bool)
        y = angle_about(cv2.finger_filter_values(to6d(ang[:, None, None] * np.asarray(axis) * np.ones((1, 15, 1))), valid, W, order=1)[:, 3], axis)
        lo, hi = ang.min(), ang.max()
        span = max(hi - lo, 1e-9)
        edge = 2 if T <= 5 else 1
        inner = y[edge:T - edge]
        assert not inner.size or (inner.min() >= lo - 1e-9 and inner.max() <= hi + 1e-9), (trial, T)
        worst_end = max(worst_end, float(max(y.max() - hi, lo - y.min(), 0.) / span))
    assert worst_end <= .11


def test_invalid_frames_come_back_exactly_even_when_not_zero():
    """The invalid-frame restore (D24b): an invalid frame's value is returned as given, even a non-zero, non-orthonormal one."""
    T = 60
    rng = np.random.default_rng(3)
    values = to6d(np.cumsum(rng.normal(0, .05, (T, 15, 3)), axis=0))
    valid = np.ones((T, 15), bool)
    valid[20:26, 4] = False
    values[20:26, 4] = (2., .5, 0., 0., 3., 1.)                    # not a rotation: Gram-Schmidt would change it
    out = cv2.finger_filter_values(values, valid, W, order=1)
    np.testing.assert_array_equal(out[20:26, 4], values[20:26, 4])
    assert not np.allclose(out[valid], values[valid])                # the valid frames were filtered


def test_a_degenerate_filtered_value_keeps_its_input():
    """The Gram-Schmidt fallback (D40): rotations alternating with their 180-degree turn about y average to a first column of about zero;
    those frames keep their input instead of an arbitrary direction."""
    T = 200
    turn = to6d(np.array([0., np.pi, 0.]))
    values = np.tile([1., 0., 0., 0., 1., 0.], (T, 15, 1))
    values[1::2] = turn
    valid = np.ones((T, 15), bool)
    from signtranslator.generation.composition_v2 import lowpass_values
    raw = lowpass_values(values, valid, W, order=1)
    degenerate = np.linalg.norm(raw[..., :3], axis=-1) < 1e-6
    assert degenerate.sum() > 100                                    # the interior of the run
    out = cv2.finger_filter_values(values, valid, W, order=1)
    np.testing.assert_array_equal(out[degenerate], values[degenerate])
    a, b = out[..., :3], out[..., 3:]
    assert np.allclose(np.linalg.norm(a, axis=-1), 1.) and np.allclose((a * b).sum(-1), 0., atol=1e-9)
