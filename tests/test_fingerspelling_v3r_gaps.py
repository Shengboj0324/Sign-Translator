"""L1 v3-R gaps: GI-R2's grading rule and the frozen-hold construction (no Blender, no reader)."""
from __future__ import annotations

import json

import numpy as np

from scripts import fingerspelling_v3r_gaps as GP


def test_targeted_letters_are_the_kept_ones_under_8_crops():
    kept = json.loads(GP.GI_R_KEPT.read_text())
    t = GP.targeted_letters()
    assert t == sorted(c for c, v in kept.items() if v["crops"] < 8)
    assert "Q" in t and "X" in t and "A" not in t and not set(t) & set("DEOR")


def test_graded_rule():
    gi_r = {"A": dict(crops=15, render_correct=15), "X": dict(crops=2, render_correct=0),
            "Q": dict(crops=0, render_correct=0), "K": dict(crops=3, render_correct=2)}
    gi_r2 = {"X": dict(crops=6, render_correct=6), "K": dict(crops=5, render_correct=3),
             "Q": dict(crops=0, render_correct=0)}
    g = GP.graded_letters(gi_r, gi_r2)
    assert g["A"]["graded"] and not g["D"]["graded"] and g["D"]["reason"] == "NO GRADE (render path, GI-R)"
    assert g["X"]["crops"] == 8 and g["X"]["accuracy"] == 0.75 and g["X"]["graded"]      # pooled 6/8 = 0.75
    assert g["K"]["crops"] == 8 and g["K"]["accuracy"] == 0.625 and not g["K"]["graded"]
    assert not g["Q"]["graded"] and g["Q"]["accuracy"] is None


def test_graded_rule_thresholds():
    g = GP.graded_letters({}, {"K": dict(crops=7, render_correct=7)})
    assert not g["K"]["graded"] and g["K"]["reason"] == "NO GRADE (render-path evidence insufficient)"
    g = GP.graded_letters({}, {"K": dict(crops=10, render_correct=6)})
    assert not g["K"]["graded"]
    g = GP.graded_letters({}, {"K": dict(crops=10, render_correct=7)})
    assert g["K"]["graded"]


def test_freeze_holds():
    local = np.arange(30, dtype=float)[:, None, None] * np.ones((1, 21, 3))
    move = np.arange(30, dtype=float)[:, None] * np.ones((1, 3))
    l2, m2 = GP.freeze_holds(local, move, [(5, 9, .1), (20, 24, .2)])
    assert len(l2) == 5 + 3 + 10 + 6 + 5                                 # transitions kept, holds 3 and 6 frames
    assert (l2[5:8, 0, 0] == 7).all() and (l2[18:24, 0, 0] == 22).all()
    assert (l2[8:18, 0, 0] == np.arange(10, 20)).all() and (m2[:, 0] == l2[:, 0, 0]).all()


def test_word_positions():
    text = "ab cd"
    pos = GP.word_positions(text, [0, 1, 3, 4])
    assert pos == {0: (True, False), 1: (False, True), 3: (True, False), 4: (False, True)}
    assert GP.authored_hold_seconds(False, False) == 0.09
    assert abs(GP.authored_hold_seconds(True, False) - .19) < 1e-9 and abs(GP.authored_hold_seconds(False, True) - .29) < 1e-9


def test_wilson_and_confirm_rule():
    assert abs(GP.wilson_lower(8, 8) - 0.6756) < 1e-3
    assert abs(GP.wilson_lower(7, 10) - 0.3968) < 1e-3
    assert GP.wilson_lower(0, 0) is None
    rows = ([dict(person=f"p{i % 3}", letter="a", render="a") for i in range(20)]
            + [dict(person="p9", letter="m", render="n") for _ in range(4)]
            + [dict(person="p8", letter="n", render="n") for _ in range(12)])
    t = GP.letter_table(rows, "amn")
    assert t["A"]["precision"] == 1 and t["N"]["labelled"] == 16 and t["N"]["precision"] == 0.75
    assert t["M"]["confused_as"] == {"n": 4} and t["N"]["emitted_for"] == {"m": 4}
    d = GP.confirm_rule(t, "AN")
    assert d["A"]["graded"] and not d["N"]["graded"]                 # N: precision 0.75 < 0.80
    t["A"]["crops"] = 7
    assert not GP.confirm_rule(t, "A")["A"]["graded"]
