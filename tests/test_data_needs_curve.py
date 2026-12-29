"""scripts/data_needs_curve.py helpers on synthetic tokens: curves, targets, inventories, Wilson interval and the logistic fit."""
from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import data_needs_curve as D  # noqa: E402


def tok(key, forms=None, name=False):
    return dict(key=key, forms=tuple(forms or (key,)), name=name, cls="name" if name else "noun")


TOKS = [tok("go")] * 5 + [tok("eat")] * 3 + [tok("run", ("running", "run"))] * 2 + [tok("Boston", name=True)] * 4


def test_ideal_curve_counts_non_name_tokens_only():
    cv = D.curve(TOKS, ["go", "eat", "run"])
    assert cv["tokens"] == 10 and cv["keys"] == 3 and cv["ceiling"] == 100.0
    assert cv["signs_needed"] == {"50%": 1, "60%": 2, "70%": 2, "80%": 2, "90%": 3}


def test_inventory_curve_reaches_by_any_lemma_form():
    cv = D.curve(TOKS, ["go", "eat", "run"], D.reach_fn(frozenset({"go", "running"})))
    assert cv["ceiling"] == 70.0 and cv["keys"] == 2 and cv["signs_needed"]["70%"] == 2 and cv["signs_needed"]["80%"] is None


def test_keys_outside_the_ranking_come_last():
    cv = D.curve(TOKS, ["eat"])
    assert cv["at_n"] == {} and cv["signs_needed"]["50%"] == 2      # eat (3), then go (5): 8 of 10


def test_galt_forms_keep_title_case_names_and_skip_superseded():
    csv_bytes = ("id,collection,group,name,status\n"
                 "1,Dictionary,Alaska,Alaska,current\n2,Dictionary,Alcoholic Anonymous,x,current\n"
                 "3,Dictionary,Old,Old,superseded\n4,Fingerspelling,A,A,current\n").encode()
    assert D.galt_forms(csv_bytes) == frozenset({"alaska", "alcoholic anonymous"})


def test_popsign_forms_normalise_underscores():
    assert D.popsign_forms(b"TV\nice_cream\n\n") == frozenset({"tv", "ice cream"})


def test_wilson_interval():
    lo, hi = D.wilson(5, 10)
    assert 0.2 < lo < 0.25 and 0.75 < hi < 0.8 and D.wilson(0, 0) == [0., 1.]


def test_logistic_recovers_a_slope():
    xs = [i / 10 for i in range(-50, 51)]
    ys = [1 if 1 / (1 + math.exp(-(2 * x - 1))) > ((i * 7919) % 100) / 100 else 0 for i, x in enumerate(xs)]
    fit = D.logistic([[x] for x in xs], ys)
    assert 1.0 < fit["coef"][1] < 4.0 and fit["ci95"][1][0] < fit["coef"][1] < fit["ci95"][1][1]
    assert 0 < D.predict(fit, [0.0]) < 1
