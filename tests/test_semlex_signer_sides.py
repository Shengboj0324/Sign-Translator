"""The declared per-signer rule of the Sem-Lex signer-side measurement."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import semlex_signer_sides as ss  # noqa: E402


def rows(signer, left, right, undecided=0, split="train"):
    sides = ["image_left"] * left + ["image_right"] * right + [None] * undecided
    return [dict(signer=signer, side=s, split=split, row_index=k) for k, s in enumerate(sides)]


def test_a_signer_needs_twenty_decided_clips_and_three_quarters_on_one_side():
    assert ss.side_of(["image_left"] * 15 + ["image_right"] * 5)["side"] == "image_left"     # 20 decided, 0.75
    assert ss.side_of(["image_left"] * 14 + ["image_right"] * 6)["side"] is None             # 0.70
    assert ss.side_of(["image_right"] * 19 + [None] * 30)["side"] is None                    # 19 decided
    v = ss.side_of(["image_right"] * 18 + ["image_left"] * 2 + [None] * 5)
    assert (v["clips"], v["decided"], v["side"]) == (25, 20, "image_right") and v["frac_left"] == pytest.approx(.1)


def test_normalisation_needs_eighty_percent_of_signers_and_of_their_clips():
    ok = rows("1", 30, 0) + rows("2", 0, 30) + rows("3", 28, 2) + rows("4", 2, 28) + rows("5", 10, 10)
    s = ss.summarise(ok)
    assert s["decided_signers"] == 4 and s["signer_share"] == .8 and s["clip_share"] == pytest.approx(120 / 140)
    assert s["decision"] == "normalise" and s["excluded_undecided"] == ["5"]
    assert s["image_right_signers_to_reextract"] == {"2": 30, "4": 30} and s["image_left_signers"] == ["1", "3"]
    heavy = rows("1", 30, 0) + rows("2", 0, 30) + rows("3", 28, 2) + rows("4", 2, 28) + rows("5", 100, 100)
    assert ss.summarise(heavy)["decision"] == "unresolved"                                   # clips held 120/520
    few = rows("1", 30, 0) + rows("2", 15, 15) + rows("3", 15, 15)
    assert ss.summarise(few)["decision"] == "unresolved"


def test_stability_proxies():
    mixed = rows("7", 20, 0, split="val") + rows("7", 0, 20, split="train")
    st = ss.summarise(mixed)["signers"]["7"]["stability"]
    assert (st["val"], st["train"]) == ("image_left", "image_right")
