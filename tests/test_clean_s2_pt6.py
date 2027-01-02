"""PT6 (clean retrain stage 2 prep): the simulation of the stage-2 read's bounds, the size choice and the cost, with
adversarial cases (both bounds required, the two-way bound against the real two-way bootstrap, the nominal 2.5% at a
true margin of 0, cost order and the $130 bound)."""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("clean_s2_pt6", ROOT / "scripts/clean_s2_pt6.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def comp(mu=0., c=.3, icc=.03, g=.015, e=.2):
    return dict(mu=mu, sigma_c=c, icc=icc, sigma_g=g, sigma_e=e)


# ---- cost ---------------------------------------------------------------------------------------------------------

def test_cost_reproduces_plan_section_4_1():
    up = M.stage2_cost(1600, 16, 1400, "upper")
    lo = M.stage2_cost(1600, 16, 1100, "lower")
    assert abs(up["hours"] - 80.8) < .2 and abs(lo["hours"] - 55.1) < .2        # plan: about 55-81 L40S-hours
    assert abs(up["s2_5_hours"] - 54.5) < .2 and abs(lo["s2_5_hours"] - 38.8) < .2   # plan S2-5: 39-55
    up24 = M.stage2_cost(1600, 24, 1400, "upper")
    assert abs(up24["hours"] - 107) < .5 and up24["usd"] <= M.BOUND_USD          # plan: 74-106 h, ~$80-116 (+ CPU)
    assert M.stage2_cost(1600, 32)["usd"] > M.BOUND_USD
    assert M.stage2_cost(1600, 16)["usd"] == pytest.approx(up["hours"] * 1.09 + 2, abs=.02)
    with pytest.raises(ValueError):
        M.stage2_cost(0, 16)
    with pytest.raises(ValueError):
        M.stage2_cost(1600, 16, end="middle")


def test_sizes_are_the_bars_list_and_only_the_first_two_fit_the_bound():
    assert M.SIZES == ((1600, 16), (1600, 24), (2400, 24), (1600, 32), (2400, 32), (3200, 32))
    fits = [M.stage2_cost(n, k)["usd"] <= M.BOUND_USD for n, k in M.SIZES]
    assert fits == [True, True, False, False, False, False]
    costs = [M.stage2_cost(n, k)["usd"] for n, k in M.SIZES]
    # the bar's order is cost order except 2400 x 24 ($148.9) before 1600 x 32 ($147.2), both over $130
    assert costs[:3] == sorted(costs[:3]) and costs[3] < costs[2]


# ---- bounds -------------------------------------------------------------------------------------------------------

def test_t_bound_matches_scipy():
    from scipy import stats
    rng = np.random.default_rng(1)
    Y = rng.normal(0, 1, (50, 8))                          # 50 videos x 8 draws, 2 sentences per video
    b = M.bounds_of(Y, 2)
    m = Y.sum(0) / 100
    lo = m.mean() - stats.t.ppf(.975, 7) * m.std(ddof=1) / math.sqrt(8)
    assert b["t_lo"] == pytest.approx(lo)
    assert b["mean"] == pytest.approx(Y.sum() / (100 * 8))


def test_two_way_normal_bound_tracks_the_real_two_way_bootstrap():
    rng = np.random.default_rng(2)
    for c in (comp(c=.3, g=.015, e=.2), comp(c=.05, g=.04, e=.15)):
        sim = M.simulate_reads(c, 400, 16, 1, rng)
        # rebuild the same kind of matrix explicitly and compare the normal half-width to the bootstrap's
        V, K = 200, 16
        g = rng.normal(0, c["sigma_g"], K)
        C = 2 * rng.normal(0, math.sqrt(c["icc"]) * c["sigma_c"], V) + rng.normal(0, math.sqrt(1 - c["icc"]) * c["sigma_c"], (V, 2)).sum(1)
        Y = 2 * (c["mu"] + g)[None] + C[:, None] + rng.normal(0, c["sigma_e"] * math.sqrt(2), (V, K))
        b = M.bounds_of(Y, 2)
        lo, hi = M.two_way_bootstrap(Y, 2, 4000, np.random.default_rng(3))
        half_boot = (hi - lo) / 2
        half_norm = float(b["tw_hi"] - b["tw_lo"]) / 2
        assert half_norm == pytest.approx(half_boot, rel=.15)
        assert sim["tw_lo"].shape == (1, 1)


def test_a_at_a_true_margin_of_zero_passes_about_two_and_a_half_percent():
    rng = np.random.default_rng(4)
    sim = M.simulate_reads(comp(mu=0.), 1600, 16, 4000, rng)
    p_both = M.p_both_lower_above(sim, 0.)
    p_t = float((sim["t_lo"][:, 0] > 0).mean())
    p_tw = M.p_two_way_lower_above(sim, 0.)
    assert .005 <= p_both <= .04
    assert p_both <= min(p_t, p_tw)                           # both bounds required: never more than either alone
    # far above 0 it passes; far below never
    assert M.p_both_lower_above(M.simulate_reads(comp(mu=.1), 1600, 16, 200, rng), 0.) > .99
    assert M.p_both_lower_above(M.simulate_reads(comp(mu=-.05), 1600, 16, 200, rng), 0.) == 0.


def test_both_bounds_are_required_mutant():
    sim = dict(t_lo=np.array([[.01], [.01], [-.01]]), tw_lo=np.array([[.01], [-.01], [.01]]))
    assert M.p_both_lower_above(sim, 0.) == pytest.approx(1 / 3)
    assert M.p_two_way_lower_above(sim, 0.) == pytest.approx(2 / 3)


def test_two_way_bound_sees_the_caption_part_the_t_bound_misses():
    """A large fixed caption part (no draw noise) makes the t interval over draws narrow but the two-way bound wide."""
    rng = np.random.default_rng(5)
    sim = M.simulate_reads(comp(mu=0., c=1., g=0., e=1e-6), 400, 16, 500, rng)
    t_pass = float((sim["t_lo"][:, 0] > 0).mean())
    assert t_pass > .3                                       # the t interval ignores the shared caption draw
    assert M.p_both_lower_above(sim, 0.) < .05


def test_simulation_recovers_its_mean_and_the_draw_component_does_not_shrink_with_captions():
    rng = np.random.default_rng(6)
    a = M.simulate_reads(comp(mu=.2, g=.03, c=.01, e=.01), 400, 16, 300, rng)
    b = M.simulate_reads(comp(mu=.2, g=.03, c=.01, e=.01), 3200, 16, 300, rng)
    assert a["mean"][:, 0].mean() == pytest.approx(.2, abs=.005)
    sa, sb = a["se_two_way"][:, 0].mean(), b["se_two_way"][:, 0].mean()
    assert sb == pytest.approx(sa, rel=.15)                  # g dominates: more captions barely help


# ---- components ---------------------------------------------------------------------------------------------------

def test_components_recover_known_parameters():
    rng = np.random.default_rng(7)
    K, V = 24, 600
    videos = np.repeat(np.arange(V), 2)
    b = rng.normal(0, math.sqrt(.3) * .4, V)[videos]
    w = rng.normal(0, math.sqrt(.7) * .4, 2 * V)
    X = .1 + (b + w)[None] + rng.normal(0, .02, K)[:, None] + rng.normal(0, .2, (K, 2 * V))
    X[3, 5] = np.nan                                         # a missing reading drops its sentence
    c = M.components(X, videos)
    assert c["N"] == 2 * V - 1 and c["K"] == K
    assert c["sigma_e"] == pytest.approx(.2, rel=.03)
    assert c["sigma_c"] == pytest.approx(.4, rel=.1)
    assert c["sigma_g"] == pytest.approx(.02, rel=.5)
    assert c["icc"] == pytest.approx(.3, abs=.1)
    with pytest.raises(ValueError):
        M.components(X[:1], videos)


def test_interaction_removes_two_arms_draw_noise_and_clips_at_zero():
    rng = np.random.default_rng(8)
    d = rng.normal(0, math.sqrt(.1 ** 2 + 2 * .2 ** 2), 20000)
    assert M.interaction_sd(d, .2) == pytest.approx(.1, rel=.15)
    assert M.interaction_sd(rng.normal(0, .1, 1000), .2) == 0.


def test_paired_doubles_the_draw_variances():
    p = M.paired(dict(sigma_g=.01, sigma_e=.2), .05, .03)
    assert p["mu"] == 0. and p["sigma_c"] == .05
    assert p["sigma_g"] == pytest.approx(.01 * math.sqrt(2)) and p["sigma_e"] == pytest.approx(.2 * math.sqrt(2))


# ---- guards -------------------------------------------------------------------------------------------------------

def test_side_rule_cases():
    span, d = M.SPAN["pooled"], M.DELTA["pooled"]
    assert d == pytest.approx(.01716, abs=1e-5)
    above = span[1] + .05
    assert M.side_rule(above, -1., d, span, d) and not M.side_rule(above, -1., d + 1e-6, span, d)
    below = span[0] - .05
    assert M.side_rule(below, -d, 1., span, d) and not M.side_rule(below, -d - 1e-6, 1., span, d)
    inside = 1.2
    assert M.side_rule(inside, -.1, span[1] - inside + d, span, d)
    assert not M.side_rule(inside, -.1, span[1] - inside + d + 1e-6, span, d)
    assert not M.side_rule(inside, span[0] - inside - d - 1e-6, 0., span, d)


def test_w1_and_bleu_probabilities():
    assert M.p_w1(1e-4, 600) == pytest.approx(1.)
    assert M.p_w1(.03, 600) < M.p_w1(.01, 600)
    rng = np.random.default_rng(9)
    assert M.p_bleu(.175, .18, 1600, 16, 4000, rng) > .9
    assert M.p_bleu(2., .18, 1600, 16, 2000, rng) < .5


def test_joint_flags_placeholders_and_multiplies():
    f = dict(A=.9, G1=1., G2=1., G3_own=1., G4=.9, W1=1.)
    j = M.joint(f, None, None)
    assert j["p"] == pytest.approx(.81) and j["placeholders"] == ["W2", "N"]
    j2 = M.joint(f, .5, 1.)
    assert j2["p"] == pytest.approx(.405) and j2["placeholders"] == []


def test_choose_size_takes_the_first_size_meeting_the_bar_in_cost_order():
    ones = dict(G1=1., G2=1., G3_own=1., G4=1., W1=1.)
    per = {s: dict(ones, A=a) for s, a in zip(M.SIZES, (.5, .85, .9, .99, .99, .99))}
    r = M.choose_size(per)
    assert r["passes"] and (r["chosen"]["captions"], r["chosen"]["draws"]) == (1600, 24)
    # two sizes meet it: the cheaper first one is chosen
    per3 = {s: dict(ones, A=a) for s, a in zip(M.SIZES, (.85, .9, .99, .99, .99, .99))}
    assert (M.choose_size(per3)["chosen"]["captions"], M.choose_size(per3)["chosen"]["draws"]) == (1600, 16)
    # W2 from PT2 can push it below the bar
    assert not M.choose_size(per, w2=.9)["passes"] or M.choose_size(per, w2=.9)["chosen"]["draws"] >= 24
    # a size meeting the bar but over $130 is never chosen
    per2 = {s: dict(ones, A=a) for s, a in zip(M.SIZES, (.5, .6, .99, .99, .99, .99))}
    r2 = M.choose_size(per2)
    assert not r2["passes"] and r2["chosen"] is None
    assert all(not row["within_bound"] for row in r2["rows"] if (row["captions"], row["draws"]) != (1600, 16)
               and (row["captions"], row["draws"]) != (1600, 24))
    # a larger entry count raises the cost
    assert M.stage2_cost(1600, 24, 2000)["usd"] > M.stage2_cost(1600, 24, 1400)["usd"]


def test_video_ids():
    assert M.openasl_video("openasl-E2NO47RYFe0-00:00:59.079-00:01:17.879") == "E2NO47RYFe0"
    assert M.openasl_video("openasl-a-b-c-00:00:01.000-00:00:02.500") == "a-b-c"
    with pytest.raises(ValueError):
        M.openasl_video("youtube-x")
    assert M.how2sign_video("--7E2sU6zP4_10-5-rgb_front") == "--7E2sU6zP4"
    assert M.how2sign_video("a_b-c_3-11-rgb_front") == "a_b-c"
    with pytest.raises(ValueError):
        M.how2sign_video("x-rgb_front")


# ---- round 2: the per-arm wrist condition WA and the joint ----------------------------------------------------------------

def _pt6_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("clean_s2_pt6_r2", Path(__file__).resolve().parents[1] / "scripts/clean_s2_pt6.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_wa_requires_every_side_inside_the_span_at_both_ends():
    import numpy as np
    m = _pt6_module()
    lo = np.array([[m.SPAN[s][0] for s in m.WA_SIDES]])
    hi = np.array([[m.SPAN[s][1] for s in m.WA_SIDES]])
    assert m.wa_holds(dict(tw_lo=lo, tw_hi=hi), m.SPAN).tolist() == [True]                  # exactly on the span: inside
    for i in range(3):
        above = hi.copy(); above[0, i] += 1e-6
        below = lo.copy(); below[0, i] -= 1e-6
        assert m.wa_holds(dict(tw_lo=lo, tw_hi=above), m.SPAN).tolist() == [False]
        assert m.wa_holds(dict(tw_lo=below, tw_hi=hi), m.SPAN).tolist() == [False]


def test_wa_3hz_uses_its_own_span_after_scaling():
    import numpy as np
    m = _pt6_module()
    mid = np.array([[(m.SPAN[s][0] + m.SPAN[s][1]) / 2 for s in m.WA_SIDES]])
    sim = dict(tw_lo=mid - .01, tw_hi=mid + .01)
    inside = m.p_wa(sim, {s: (m.SPAN_3HZ[s][0] + m.SPAN_3HZ[s][1]) / 2 / mid[0, i] for i, s in enumerate(m.WA_SIDES)})
    assert inside == dict(raw=1., hz3=1., all=1.)
    out = m.p_wa(sim, {s: 2. for s in m.WA_SIDES})                                           # scaled far above the 3 Hz top
    assert out["raw"] == 1. and out["hz3"] == 0. and out["all"] == 0.


def test_joint2_multiplies_every_factor_including_w2_and_n():
    m = _pt6_module()
    f = dict(A=.9, G1=1., G2=1., G3_own=1., WA=.5, W1=1.)
    assert m.joint2(f, .75, 1.) == pytest.approx(.9 * .5 * .75)
    assert m.joint2(dict(f, WA=1.), 1., .5) == pytest.approx(.45)


def _round3():
    import importlib.util
    spec = importlib.util.spec_from_file_location("clean_s2_pt6_round3", Path(__file__).resolve().parents[1] / "scripts/clean_s2_pt6_round3.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_w2_paired_removes_shared_entry_variance_and_is_centred():
    m = _round3()
    w = {f"e{i}": (i % 10) / 10 for i in range(100)}                  # large between-entry spread
    x = {k: v + .3 for k, v in w.items()}                             # a constant offset: C = W after centring
    out = m.p_w2_paired(x, w)
    assert out["sd_difference"] == 0. and out["p"] == 1.
    noisy = {k: v + (.2 if i % 2 else -.2) for i, (k, v) in enumerate(w.items())}
    assert m.p_w2_paired(noisy, w)["p"] == pytest.approx(__import__("scipy").stats.norm.cdf(.05 / (.201 / 600 ** .5) - 1.959964), abs=2e-3)
    assert m.p_w2_independent(.327) == pytest.approx(__import__("scipy").stats.norm.cdf(.05 / (2 ** .5 * .327 / 600 ** .5) - 1.959964))


def test_rejoint_replaces_w2_and_picks_the_first_k_within_bound():
    m = _round3()
    rows = [dict(draws=16, A=1., G1=.9, G2=.9, G3_own=1., WA=1., W1=1., N=1., usd_upper=70.),
            dict(draws=24, A=1., G1=1., G2=1., G3_own=1., WA=1., W1=1., N=1., usd_upper=140.)]
    assert m.rejoint(rows, 1.)["chosen"]["draws"] == 16
    assert m.rejoint(rows, .9)["chosen"] is None                      # 0.729 at 16; 24 is over the $130 bound
