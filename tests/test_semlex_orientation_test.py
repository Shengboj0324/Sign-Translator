"""The re-declared Sem-Lex orientation test's pure measures: the pixel-space active half, the per-group majority, the
Holistic normalisation and the declared decision rule."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import semlex_orientation_test as ot  # noqa: E402


def hand(x, y, wiggle=0.):
    points = np.zeros((21, 2))
    points[:, 0], points[:, 1] = x, y
    points[1:, 0] += wiggle
    return points


def frames(n=8):
    """A moving hand on the image left, a still one on the image right."""
    return [[hand(.3 + .02 * (t % 2), .4, .01 * t), hand(.7, .8)] for t in range(n)]


def test_active_half_follows_motion_and_mirrors_with_the_image():
    motion = ot.half_motion(frames())
    assert motion["image_left"]["pairs"] == motion["image_right"]["pairs"] == 7
    assert motion["image_left"]["motion"] > 0. and motion["image_right"]["motion"] == 0.
    assert ot.active_half(motion) == "image_left"
    mirrored = [[np.c_[1. - h[:, 0], h[:, 1]] for h in f] for f in frames()]
    assert ot.active_half(ot.half_motion(mirrored)) == "image_right"


def test_too_few_pairs_or_a_tie_is_undecided():
    assert ot.active_half(ot.half_motion(frames(3))) is None                  # 2 + 2 pairs < MIN_PAIRS
    still = [[hand(.3, .4), hand(.7, .4)] for _ in range(8)]
    assert ot.active_half(ot.half_motion(still)) is None
    gaps = [[hand(.3 + .05 * t, .4)] if t % 2 else [] for t in range(12)]   # never two frames in a row
    assert ot.half_motion(gaps)["image_left"]["pairs"] == 0


def test_holistic_points_are_normalised_by_width_and_height():
    clip = dict(size=[480, 854], keypoints=[dict(left_hand_landmarks=[[427., 240., 0.]] * 21, right_hand_landmarks=None)])
    (points,), = ot.holistic_hands(clip)
    assert points.shape == (21, 2) and points[0] == pytest.approx([.5, .5])


def test_group_majority_and_the_declared_rule():
    rows = [dict(group=g, side=s) for g, s in (("a", "image_right"), ("a", "image_right"), ("a", "image_left"),
                                                ("b", "image_left"), ("b", "image_right"), ("c", None))]
    sides = ot.group_sides(rows)
    assert sides["a"]["side"] == "image_right" and sides["b"]["side"] is None and sides["c"]["undecided"] == 1
    semlex = {str(k): dict(side="image_right") for k in range(8)} | {"8": dict(side="image_left"),
                                                                       "9": dict(side=None)}
    up, down, flat = dict(lo=.1, hi=.3), dict(lo=-.3, hi=-.1), dict(lo=-.1, hi=.1)
    assert ot.decide(up, semlex, "image_left")["decision"] == "flipped"      # 8/9 opposite to the baseline
    assert ot.decide(down, semlex, "image_right")["decision"] == "original"  # 8/9 the same side
    assert ot.decide(down, semlex, "image_left")["decision"] == "unresolved"
    assert ot.decide(flat, semlex, "image_left")["decision"] == "unresolved"
    assert ot.decide(up, semlex, None)["decision"] == "unresolved"
    assert ot.decide(up, semlex, "image_left")["opposite_share"] == pytest.approx(8 / 9)
