"""Stage 2b's G2 development read (reports/clean_retrain_s2b_devread_bars.md): the analysis and decision rule on
synthetic draws."""
from __future__ import annotations

import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "scripts" / "wrist_comp", ROOT / "scripts", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import clean_s2b_devread as DR  # noqa: E402


def synthetic(draw_sd_c=.0, draw_sd_w=.0, next_level=.1, shift=0., seed=0, n=120, draws=DR.DRAWS, shared=0.):
    rng = np.random.default_rng(seed)
    cap = rng.uniform(.2, .8, n)
    out = []
    for d in draws:
        gc, gw, gs = rng.normal(0, draw_sd_c), rng.normal(0, draw_sd_w), rng.normal(0, shared)
        rows = []
        for i in range(n):
            own_c = float(np.clip(cap[i] + shift + gc + gs + rng.normal(0, .1), 0, 1))
            own_w = float(np.clip(cap[i] + gw + gs + rng.normal(0, .1), 0, 1))
            rows.append(dict(i=i, video=f"v{i // 2}", words=3, C=dict(own=own_c, next=float(np.clip(next_level + gc + gs, 0, 1)), frames=50),
                             W=dict(own=own_w, next=float(np.clip(next_level + gw + gs, 0, 1)), frames=50)))
        out.append(dict(draw=d, rows=rows, leg_rule="v2-leg-rule-v1", c_key="k", c_sha256="s", code_digest="x"))
    for d in out:
        if d["draw"] in DR.PTL2_W_RULE:                           # make the control hold
            m = np.mean([r["W"]["own"] for r in d["rows"]])
            for r in d["rows"]:
                r["W"]["own"] += DR.PTL2_W_RULE[d["draw"]] - m
    return out


def test_upper_sd_factor_matches_the_bar():
    assert abs(DR.upper_sd(1., 16) - 1.2064) < 5e-4 and abs(DR.upper_sd(1., 4) - 1.728) < 5e-3


def test_f_other_is_conservative_past_32():
    assert DR.f_other(24) == .979 and DR.f_other(40) == DR.f_other(64) == .985


def test_quiet_draws_proceed_at_24_and_noisy_draws_need_more_or_stop():
    quiet = DR.analyse(synthetic(), sims=400)
    assert quiet["checks"]["passes"] and quiet["decision"]["outcome"] == "PROCEED" and quiet["decision"]["k"] == 24
    noisy = DR.analyse(synthetic(draw_sd_c=.05, draw_sd_w=.05, seed=1), sims=400)
    assert noisy["decision"]["outcome"] in ("PROCEED", "STOP")
    assert noisy["decision"].get("k") is None or noisy["decision"]["k"] > 24


def test_m2_chosen_only_when_valid_and_more_powerful():
    # draw noise shared by own and next (as a draw's word quality): M2 cancels it, M1 does not
    r = DR.analyse(synthetic(draw_sd_c=.04, draw_sd_w=.04, next_level=.1, seed=2), sims=400)
    assert r["metrics"]["M2"]["per_draw_sd"] < r["metrics"]["M1"]["per_draw_sd"]
    assert r["m2_validity"]["valid"] and r["decision"]["metric"] == "M2"
    # non-specific spotting (next recall as high as own): M2 not eligible
    bad = DR.analyse(synthetic(draw_sd_c=.04, draw_sd_w=.04, next_level=.6, seed=2), sims=400)
    assert not bad["m2_validity"]["valid"] and bad["decision"].get("metric", "M1") == "M1"


def test_controls_void_the_read():
    d = synthetic()
    for r in d[0]["rows"]:
        r["W"]["own"] += .05                                      # draw 911 off the PT-L2 control
    assert DR.analyse(d, sims=200)["decision"]["outcome"] == "VOID"
    d = synthetic()
    d[3]["rows"][0]["C"]["frames"] = 51
    assert DR.analyse(d, sims=200)["decision"]["outcome"] == "VOID"
    assert DR.analyse(synthetic()[:-1], sims=200)["decision"]["outcome"] == "VOID"


def test_next_index_is_cyclic():
    assert DR.next_index(4) == [1, 2, 3, 0]
