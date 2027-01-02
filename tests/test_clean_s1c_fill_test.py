"""The stage-1c unobserved-frame test's helpers: interpolation over unobserved cells, the neutral detector, gap closure."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("clean_s1c_fill_test", ROOT / "scripts/clean_s1c_fill_test.py")
T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)


def test_interpolate_fills_gaps_linearly_and_holds_ends():
    x = np.array([[0., 5.], [9., 5.], [9., 5.], [3., 5.], [9., 5.]])
    ok = np.array([[True, False], [False, False], [False, False], [True, False], [False, False]])
    y = T.interpolate(x, ok)
    assert y[:, 0].tolist() == [0., 1., 2., 3., 3.]                 # interior linear, end held
    assert y[:, 1].tolist() == [5.] * 5                               # a column with nothing observed is left alone
    assert x[1, 0] == 9.                                              # the input is not modified


def test_detector_drops_only_near_neutral_hand_frames():
    parts = {"left_hand": [0, 1], "right_hand": [2, 3]}
    neutral = np.zeros(4)
    unit = np.array([[0., 0., 1., 1.], [1., 1., 0., .01], [1., 1., 1., 1.]])
    ok = T.detector_mask(unit, neutral, parts, {"left_hand": .1, "right_hand": .1})
    assert ok.tolist() == [[False, False, True, True], [True, True, False, False], [True, True, True, True]]


def test_gap_closed():
    assert T.gap_closed(.9167) == pytest.approx(1.) and T.gap_closed(.6333) == 0.
    assert T.gap_closed(.6333 + .75 * (.9167 - .6333)) == pytest.approx(.75)
