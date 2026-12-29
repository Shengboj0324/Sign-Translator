"""signtranslator.data.dailymoth: only train clips from episodes (and days) outside val/test may be trained on."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from signtranslator.data import dailymoth as D  # noqa: E402

TRAIN = ("video_name\tduration\tcaption\n"
         "0000001-2021.1.4_political.mp4\t3.0\tA\n"
         "0000002-2021.1.4_top.mp4\t2.0\tB\n"
         "0000003-2022.6.14.mp4\t4.0\tC\n"          # an evaluation episode
         "0000004-2023.4.24.mp4\t5.0\tD\n"          # same day as the evaluation episode 2023.4.24_d
         "0000005-2022.7.1.mp4\t6.0\tE\n")
VAL = "0000006-2022.6.14.mp4\t1.0\tF\n"
TEST = "0000007-2023.4.24_d.mp4\t1.5\tG\n"


def test_episode_parsing():
    assert D.episode_of("0000001-2021.1.4_political.mp4") == "2021.1.4_political"
    assert D.episode_of("unblurred_clips/test/0000007-2023.4.24_d.mp4") == "2023.4.24_d"
    assert D.day_of("2023.4.24_d") == "2023.4.24"
    with pytest.raises(ValueError):
        D.episode_of("clip.mp4")
    with pytest.raises(ValueError):
        D.episode_of("0000001-latest.mp4")


def test_training_clips_drop_eval_episodes_and_days():
    kept, s = D.training_clips(D.parse_split(TRAIN), D.parse_split(VAL), D.parse_split(TEST.encode()))
    assert [c.name for c in kept] == ["0000001-2021.1.4_political.mp4", "0000002-2021.1.4_top.mp4", "0000005-2022.7.1.mp4"]
    assert s["eval_episodes"] == 2 and s["train_clips_kept"] == 3 and s["train_hours_kept"] == round(11 / 3600, 2)


def test_assert_training_safe():
    eps = D.eval_episodes(D.parse_split(VAL), D.parse_split(TEST))
    D.assert_training_safe(["0000001-2021.1.4_political.mp4"], eps)
    for bad in ("0000003-2022.6.14.mp4", "0000004-2023.4.24.mp4"):
        with pytest.raises(ValueError):
            D.assert_training_safe([bad], eps)


def test_expected_facts_guard():
    with pytest.raises(ValueError):
        D.check_expected(dict(eval_episodes=278, train_clips_kept=1, train_hours_kept=35.59))
    D.check_expected(dict(D.EXPECTED))


def test_stored_manifests_if_present():
    """The real split TSVs (from R2 ``dailymoth-70h-v1/manifests/``), when DM70_MANIFESTS points at them."""
    import os
    d = os.environ.get("DM70_MANIFESTS")
    if not d:
        pytest.skip("DM70_MANIFESTS not set")
    rows = {s: D.parse_split((Path(d) / f"{s}.tsv").read_bytes()) for s in ("train", "val", "test")}
    _, s = D.training_clips(rows["train"], rows["val"], rows["test"])
    D.check_expected(s)
