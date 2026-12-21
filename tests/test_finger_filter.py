"""W2(b) finger filter (composition_v2.finger_filter_state; reports/w2b_finger_filter.md): zero phase, the clock and the marks
kept, held poses not moved, no overshoot at order 1, only the finger channels touched, invalid frames and gaps respected, and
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
