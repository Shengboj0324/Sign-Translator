"""The v7 read's power simulation (scripts/dm_v7_power.py): its episode-aggregate estimator equals modality_read.twoway on sentence-level
data (whole set and changed subset), the model keeps sigma as the draw-averaged spread, and the minimum-count rule."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
import dm_v7_power as P  # noqa: E402
import modality_read as MR  # noqa: E402


def test_aggregate_estimator_equals_modality_read_twoway():
    rng = np.random.default_rng(3)
    K, E = 5, 12
    n = rng.integers(2, 6, E)
    eps = np.repeat(np.arange(E), n)
    S = len(eps)
    changed = rng.random(S) < .4
    D = np.where(changed[None, :], rng.normal(.01, .2, (K, S)), 0.)
    for mask in (np.ones(S, bool), changed):
        Dm = np.where(mask[None, :], D, np.nan)
        want = MR.twoway(Dm, MR.resamples(K, list(eps), 500, seed=11), level=P.ALPHA)
        sums = np.zeros((E, K))
        np.add.at(sums, eps[mask], D[:, mask].T)
        point, lower = P.twoway_agg(sums, np.bincount(eps[mask], minlength=E).astype(float), MR.resamples(K, list(range(E)), 500, seed=11))
        assert abs(point - want["difference"]) < 1e-6 and abs(lower - want["lower_adjusted"]) < 1e-6


def test_sigma_is_the_draw_averaged_spread_whatever_the_draws():
    rng = np.random.default_rng(0)
    nc = np.full(400, 5.)
    for K in (8, 15):
        m, _ = P.simulate_sums(nc, K, 0., .2, .24, rng)
        per_sentence_mean = m.sum(1) / 5 / K               # episode means of draw-averaged differences: variance rho*s^2 + rest/5
        expect = .2 * .24 ** 2 + .8 * .24 ** 2 / 5 + P.WITHIN_RATIO * .24 ** 2 / (5 * K) + (P.DRAW_EFFECT * .24) ** 2 / K
        assert abs(per_sentence_mean.var() / expect - 1) < .2


def test_model_reproduces_the_stored_l_confirm_se():
    import json
    cal = json.loads((ROOT / "reports" / "dm_v7_power_calibration.json").read_text())
    sim = P.model_check(reps=60, boot=500)["simulated_changed_se"]
    assert abs(sim / cal["margin"]["twoway_se"] - 1) < .1
    assert abs(P.WITHIN_RATIO - cal["margin"]["within_var"] / cal["margin"]["sigma"] ** 2) < .02
    assert abs(P.SPECIFIC_RATIO - cal["specific"]["sigma"] / cal["margin"]["sigma"]) < .01


def test_the_bars_are_the_rules():
    import dm_v7_read as R
    assert P.CHANGED == -R.CHANGED_MARGIN == -.05 and P.PRIMARY == -R.NI_MARGIN and P.SPECIFIC == -R.SPECIFIC_MARGIN


def test_minimum_count_picks_the_smallest_powered_count():
    rows = [dict(changed=c, rho=.2, sigma=.24, joint=j) for c, j in ((100, .5), (200, .79), (300, .81), (400, .9))]
    assert P.minimum_count(rows)["rho=0.2,sigma=0.24"] == 300
    assert P.minimum_count(rows)["rho=0.5,sigma=0.36"] is None


def test_scenario_runs_and_the_level_is_near_nominal_at_the_bar():
    r = P.scenario(("B", 400, 60, 150, 6, -.04, 0., .24, 60, 300, 1))
    assert 0 <= r["pass_probability"]["changed_margin"] <= .2
    r0 = P.scenario(("B", 400, 60, 150, 6, .11, 0., .24, 30, 300, 2))
    assert r0["joint"] > .9
