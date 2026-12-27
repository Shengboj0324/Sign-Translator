"""The extractor-variant runner's pure helpers: rotating landmarks back to the portrait frame, and Hands' slots."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import fingerspelling_extractor_variants as XV  # noqa: E402


def test_unrotate_matches_rot90():
    """A landmark at pixel (r, c) of the landscape frame lands where np.rot90 moves that pixel."""
    h, w = 6, 10
    for turns in (1, 2, 3):
        img = np.zeros((h, w))
        img[1, 7] = 1
        rot = np.rot90(img, turns)
        r2, c2 = np.argwhere(rot == 1)[0]
        pt = np.array([[(7 + 0.5) / w, (1 + 0.5) / h]])
        got = XV.unrotate(pt, turns)[0]
        hh, ww = rot.shape
        assert np.allclose(got, [(c2 + 0.5) / ww, (r2 + 0.5) / hh])


def test_hands_slots_solutions_label_is_mirrored():
    lm = SimpleNamespace(landmark=[SimpleNamespace(x=.1, y=.2, z=0.)] * 21)
    hd = SimpleNamespace(classification=[SimpleNamespace(label="Left", score=.9)])
    left, right = XV.hands_slots(SimpleNamespace(multi_hand_landmarks=[lm], multi_handedness=[hd]))
    assert left is None and right.shape == (21, 3)


def test_hands_slots_tasks_label_is_the_persons():
    lm = [SimpleNamespace(x=.1, y=.2, z=0.)] * 21
    hd = [SimpleNamespace(category_name="Right", score=.9)]
    left, right = XV.hands_slots(SimpleNamespace(hand_landmarks=[lm], handedness=[hd]))
    assert left is None and right.shape == (21, 3)
