"""W5: the core squeeze cap (``--core-squeeze-cap``, ``compositional_grammar.cap_core_squeeze``). Off by default and then
byte-identical; on, no core is squeezed by steps beyond the cap, the sentence grows by exactly what the cores gain and
the joins keep their frames. Unit tests, the render path, then the real run on the round-15 synthetic store."""
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

import scripts.round15_compose_eval as ce
import scripts.round15_stage2 as r2
import signtranslator.generation.compositional as comp
from signtranslator.generation import compositional_grammar as cg
from tests.test_compositional_baseline import full_state
from tests.test_round15_stage2 import TIMING, stage2_store, generator_store  # noqa: F401  (fixtures)
from tests.test_round15_compositional import stubbed  # noqa: F401
from tests.test_round20_eval import likelihood_stub, put_gains, put_set  # noqa: F401
from tests.test_round20_phase_b import FORM, d20_cache, d20_report

PREDICTED = f"{FORM}{ce.PREDICTED}"


def w5_floor(N, cap):
    """The W5 report's own formula (scripts/w5/w5_split.py, w5_m0.py)."""
    return int(np.ceil((N - 1) / cap)) + 1


def steps_squeeze(N, n):
    return Fraction(N - 1, n - 1)


def plan(cores, gaps, **kw):
    return {**dict(cores=list(cores), gaps=list(gaps), lead=0, trail=0, fit="fitted", frames=sum(cores) + sum(gaps),
                   overlong=False, truncated_signs=0), **kw}


def state_sha(state, tmp_path, name):
    """The saved state's SHA-256 (``MotionState.save``), in a fresh directory (a save never overwrites)."""
    import tempfile
    with tempfile.TemporaryDirectory(dir=tmp_path) as t:
        return state.save(Path(t) / f"{name}.npz")


# ---- the floor and the plan ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cap", [1., 1.25, 1.5, 2.])
def test_the_floor_is_the_w5_reports_formula_on_its_caps(cap):
    for N in range(1, 2001):
        assert cg.squeeze_floor(N, cap) == w5_floor(N, cap), N


@pytest.mark.parametrize("cap", [1., 1.1, 1.2, 1.25, 1.3, 1.5, 1.7, 2., 3.3])
def test_the_floor_is_the_fewest_frames_within_the_cap_exactly(cap):
    c = Fraction(str(cap))                                # the cap's decimal value, as the code reads it
    for N in range(2, 801):
        n = cg.squeeze_floor(N, cap)
        assert n >= 2 and steps_squeeze(N, n) <= c       # within the cap
        assert n == 2 or steps_squeeze(N, n - 1) > c     # and one frame fewer is not
    assert cg.squeeze_floor(0, cap) == cg.squeeze_floor(1, cap) == 1
    with pytest.raises(ValueError):
        cg.squeeze_floor(-1, cap)


def test_the_cap_is_read_as_its_decimal_value():
    """1.65 as a binary float is just below 1.65; read as that float, N = 34 would need 22 frames (33/21 = 1.571 < 1.65 < 33/20)."""
    assert cg.squeeze_floor(34, 1.65) == 21 and Fraction(33, 20) == Fraction(str(1.65))
    assert math.ceil(Fraction(33) / Fraction(1.65)) + 1 == 22                       # the float's own value adds a frame
    assert cg.cap_core_squeeze(plan([10], []), [34], 1.65)["cores"] == [21]
    for cap in (1.1, 1.3, 1.65, 1.7, 2.2, 3.3):
        for N in range(2, 400):
            n = cg.squeeze_floor(N, cap)
            assert steps_squeeze(N, n) <= Fraction(str(cap)) and (n == 2 or steps_squeeze(N, n - 1) > Fraction(str(cap)))


def test_cap_one_means_no_core_is_squeezed():
    for N in range(1, 300):
        assert cg.squeeze_floor(N, 1.) == N


@pytest.mark.parametrize("bad", [.99, 0., -1., float("nan"), float("inf"), "x", None])
def test_caps_below_one_or_not_finite_are_refused(bad):
    with pytest.raises(ValueError, match="core squeeze cap"):
        cg.check_squeeze_cap(bad)
    with pytest.raises(ValueError):
        cg.cap_core_squeeze(plan([5], []), [10], bad)


def test_the_plan_caps_squeezed_cores_and_keeps_everything_else():
    p = plan([4, 10, 3, 8], [2, 0, 5], body_planned=40., scale=.9)
    native = [13, 9, 30, 8]          # squeezes by steps 4.0, 0.89 (stretched), 14.5, 1.0
    out = cg.cap_core_squeeze(p, native, 1.5)
    assert out["cores"] == [w5_floor(13, 1.5), 10, w5_floor(30, 1.5), 8] == [9, 10, 21, 8]
    assert out["gaps"] == p["gaps"] and out["lead"] == p["lead"] == 0 and out["trail"] == 0
    assert out["frames"] == sum(out["cores"]) + sum(out["gaps"]) == p["frames"] + 5 + 18
    assert out["squeeze_cap"] == dict(cap=1.5, frames_before=p["frames"], frames_added=23, cores_raised=2)
    assert out["fit"] == "fitted" and out["body_planned"] == 40. and out["scale"] == .9     # the plan's record kept
    for n, N in zip(out["cores"], native):
        assert steps_squeeze(N, n) <= Fraction(1.5)
    # the input is not changed
    assert p["cores"] == [4, 10, 3, 8] and p["frames"] == 32 and "squeeze_cap" not in p


def test_words_already_within_the_cap_are_unchanged_and_nothing_is_added():
    p = plan([10, 12, 20], [3, 4])
    out = cg.cap_core_squeeze(p, [10, 15, 11], 1.5)        # 1.0, 14/11 = 1.27, 0.53 (stretched)
    assert out["cores"] == p["cores"] and out["frames"] == p["frames"]
    assert out["squeeze_cap"] == dict(cap=1.5, frames_before=p["frames"], frames_added=0, cores_raised=0)
    # exactly at the cap is within it: 16 native frames on 11 planned is 15/10 = 1.5
    assert cg.cap_core_squeeze(plan([11], []), [16], 1.5)["cores"] == [11]
    assert cg.cap_core_squeeze(plan([10], []), [16], 1.5)["cores"] == [11]


def test_a_single_word_and_cap_one():
    out = cg.cap_core_squeeze(plan([7], []), [25], 1.)
    assert out["cores"] == [25] and out["gaps"] == [] and out["frames"] == 25
    out = cg.cap_core_squeeze(plan([7], []), [25], 1.25)
    assert out["cores"] == [w5_floor(25, 1.25)] == [21] and out["frames"] == 21
    many = cg.cap_core_squeeze(plan([3, 4, 5], [1, 1]), [20, 4, 30], 1.)
    assert many["cores"] == [20, 4, 30] and many["gaps"] == [1, 1]                    # cap 1: every core at least native


def test_truncated_signs_stay_truncated_and_one_frame_clips_need_one_frame():
    p = plan([1, 1, 0, 0], [0, 0, 0], fit="truncated", overlong=True, truncated_signs=2)
    out = cg.cap_core_squeeze(p, [20, 1, 20, 20], 1.5)
    assert out["cores"] == [w5_floor(20, 1.5), 1, 0, 0] and out["truncated_signs"] == 2
    assert out["frames"] == sum(out["cores"])


def test_the_plan_and_native_counts_must_match():
    with pytest.raises(ValueError, match="differ in number"):
        cg.cap_core_squeeze(plan([4, 5], [1]), [10], 1.5)


def test_random_plans_hold_every_invariant():
    rng = np.random.default_rng(7)
    for _ in range(500):
        k = int(rng.integers(1, 12))
        weights = list(rng.uniform(.05, 1., k))
        p = cg.fitted_plan(weights, float(rng.uniform(0, 1.5)), float(rng.uniform(.2, 8.)))
        native = list(rng.integers(1, 60, k))
        cap = float(rng.choice([1., 1.25, 1.5, 2., rng.uniform(1, 3)]))
        out = cg.cap_core_squeeze(p, native, cap)
        assert out["gaps"] == p["gaps"]
        assert out["frames"] - p["frames"] == sum(out["cores"]) - sum(p["cores"]) == out["squeeze_cap"]["frames_added"] >= 0
        for n, n0, N in zip(out["cores"], p["cores"], native):
            if n0 == 0:
                assert n == 0
                continue
            assert n >= n0 and (N <= 1 or steps_squeeze(N, n) <= Fraction(str(cap)))
            if N <= 1 or (n0 > 1 and steps_squeeze(N, n0) <= Fraction(str(cap))):
                assert n == n0
            else:
                assert n == cg.squeeze_floor(N, cap) > n0


# ---- the render path ------------------------------------------------------------------------------------------------------

def material_of(frames=(40, 22, 31)):
    clips = [full_state(k, frames=f, offset=float(k)) for k, f in enumerate(frames)]
    fractions = dict(entries={"cut": (.25, .75)}, all=(.3, .6))
    pieces = [dict(state=c, **r2.sign_core(w, c, fractions=fractions, margin=0.)) for w, c in zip(["cut", "go", "cut"], clips)]
    return dict(pieces=pieces, parts=comp.parts_from_pieces(pieces), segments=[])


JOB = dict(words=["cut", "go", "cut"], weights=[.5, .3, .5], targets=[.2, .2, .2], durations=[None] * 3)


@pytest.mark.parametrize("order,keep", [(None, False), ([2, 0, 1], False), ([2, 0, 1], True)])
def test_render_form_off_is_the_old_path_byte_for_byte(tmp_path, order, keep):
    m = material_of()
    state, p = r2.render_form(m, JOB, 1.4, {"timing": TIMING}, timing="sign-fitted", order=order, keep_frames=keep)
    explicit, q = r2.render_form(m, JOB, 1.4, {"timing": TIMING}, timing="sign-fitted", order=order, keep_frames=keep,
                                 squeeze_cap=None)
    # the old code: the fitted plan (reordered as it was), rendered
    idx = order or [0, 1, 2]
    parts = m["parts"] if order is None else comp.parts_from_pieces(m["pieces"], idx)
    planned = range(3) if keep else idx
    old = cg.fitted_plan([JOB["weights"][k] for k in planned], cg.gap_ratio(TIMING), 1.4)
    if keep:
        old = dict(old, cores=[old["cores"][k] for k in idx])
    reference = comp.render(parts, old, sample_id="round15-stage2")
    assert p == q == old and "squeeze_cap" not in p
    assert state_sha(state, tmp_path, "a") == state_sha(explicit, tmp_path, "b") == state_sha(reference, tmp_path, "c")


@pytest.mark.parametrize("cap", [1., 1.25, 1.5])
@pytest.mark.parametrize("order", [None, [2, 0, 1]])
def test_render_form_caps_the_resampled_cores_and_keeps_the_joins(tmp_path, cap, order):
    m = material_of()
    base, p0 = r2.render_form(m, JOB, 1.4, {"timing": TIMING}, timing="sign-fitted", order=order)
    state, p = r2.render_form(m, JOB, 1.4, {"timing": TIMING}, timing="sign-fitted", order=order, squeeze_cap=cap)
    idx = order or [0, 1, 2]
    native = [len(m["parts"]["cores"][k].timestamps) for k in idx]
    assert p["gaps"] == p0["gaps"] and len(state.timestamps) == p["frames"] == p0["frames"] + p["squeeze_cap"]["frames_added"]
    assert p["squeeze_cap"]["frames_added"] > 0                    # 1.4 s squeezes these clips
    for n, N in zip(p["cores"], native):
        assert steps_squeeze(N, n) <= Fraction(str(cap))
    # the joins are the same frames: each gap's rendered frames equal the uncapped render's
    a = b = 0
    for k in range(3):
        a += p["cores"][k]
        b += p0["cores"][k]
        if k < 2:
            g = p["gaps"][k]
            for name in state.channels:
                np.testing.assert_array_equal(state.channels[name].values[a:a + g], base.channels[name].values[b:b + g])
            a += g
            b += g
    # each core's first and last frames are the native core's (time_scale keeps them)
    start = 0
    for k, (n, N) in enumerate(zip(p["cores"], native)):
        core = (m["parts"]["cores"] if order is None else comp.parts_from_pieces(m["pieces"], idx)["cores"])[k]
        np.testing.assert_allclose(state.channels["body"].values[start], core.channels["body"].values[0])
        np.testing.assert_allclose(state.channels["body"].values[start + n - 1], core.channels["body"].values[N - 1])
        start += n + (p["gaps"][k] if k < 2 else 0)


def test_render_form_cap_with_slow_words_adds_nothing(tmp_path):
    m = material_of((12, 12, 12))
    base, p0 = r2.render_form(m, JOB, 4., {"timing": TIMING}, timing="sign-fitted")     # long sentence: cores stretched
    state, p = r2.render_form(m, JOB, 4., {"timing": TIMING}, timing="sign-fitted", squeeze_cap=1.25)
    assert p["squeeze_cap"]["frames_added"] == 0 and p["cores"] == p0["cores"]
    assert state_sha(state, tmp_path, "a") == state_sha(base, tmp_path, "b")


@pytest.mark.parametrize("cap", [None, 1.25])
def test_the_minimum_jerk_path_takes_the_cap_too(tmp_path, cap):
    m = material_of()
    state, p = r2.render_form(m, JOB, 1.4, {"timing": TIMING}, timing="sign-fitted", bridge="minimum-jerk", squeeze_cap=cap)
    old = cg.fitted_plan(JOB["weights"], cg.gap_ratio(TIMING), 1.4)
    native = [len(c.timestamps) for c in m["parts"]["cores"]]
    if cap is None:
        assert "squeeze_cap" not in p and p["cores"] == old["cores"]
        reference = comp.render(m["parts"], old, sample_id="round15-stage2", bridge_mode="minimum-jerk")
        assert state_sha(state, tmp_path, "a") == state_sha(reference, tmp_path, "b")
    else:
        assert p["squeeze_cap"]["frames_added"] > 0 and p["gaps"] == old["gaps"] and len(state.timestamps) == p["frames"]
        assert all(steps_squeeze(N, n) <= Fraction(str(cap)) for n, N in zip(p["cores"], native))


def test_render_form_refuses_the_cap_outside_the_sign_fitted_timing():
    m = material_of()
    for timing in ("asllrp", "stage1"):
        with pytest.raises(ValueError, match="sign-fitted timing only"):
            r2.render_form(m, JOB, 1.4, {"timing": TIMING}, timing=timing, squeeze_cap=1.5)
    with pytest.raises(ValueError, match="at least 1"):
        r2.render_form(m, JOB, 1.4, {"timing": TIMING}, timing="sign-fitted", squeeze_cap=.5)


# ---- the run's option ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("extra,message", [
    (["--core-squeeze-cap", ".9"], "at least 1"),
    (["--core-squeeze-cap", "nan"], "at least 1"),
    (["--core-squeeze-cap", "1.5", "--timing", "asllrp"], "applies to the sign-fitted timing"),
    (["--core-squeeze-cap", "1.5", "--retime", "continuous"], "--retime continuous has its own plan"),
    (["--core-squeeze-cap", "1.5", "--export-prefix", "x/"], "not exported"),
])
def test_the_options_refusals(tmp_path, stage2_store, capsys, extra, message):  # noqa: F811
    _, sha, *_ = stage2_store
    from tests.test_round15_compose_eval import run_args
    with pytest.raises(SystemExit):
        ce.main(run_args(tmp_path, sha, *extra, "--output-file", str(tmp_path / "x.json")))
    assert message in capsys.readouterr().err


def test_the_option_is_a_round20_option_and_off_by_default():
    assert ce.ROUND20_DEFAULTS["core_squeeze_cap"] is None
    from argparse import Namespace
    on = Namespace(**{k: d for k, d in ce.ROUND20_DEFAULTS.items()})
    assert not ce.round20_on(on)
    on.core_squeeze_cap = 1.5
    assert ce.round20_on(on)              # so the run renders through render_round20, which passes the cap


@pytest.fixture
def capped(tmp_path, stage2_store, likelihood_stub, monkeypatch):  # noqa: F811
    """One word cache read four ways on the synthetic store, at the a10 options: margin 0.1 (official), margin 0, margin 0
    with caps 1.5 and 1.0; plus margin 0 with a cap no core reaches. A spy keeps every render's material and plan."""
    import torch
    import validate_sign_recognizer as vsr
    from signtranslator.generation import composition_v2 as cv2
    store, sha, *_ = stage2_store
    put_gains(store)
    ssha, texts = put_set(store, sha)
    labels = ["CUT", "ONION", "SALT", "HEAT", "KNIFE", "HALF", "NOW", "STIR"]
    monkeypatch.setattr(vsr, "load_model", lambda store, run, device: (None, labels, {"checkpoint_key": "r.pt"}))
    monkeypatch.setattr(vsr, "logits_of", lambda model, states, device, batch=64: torch.zeros(len(states), len(labels)))
    monkeypatch.setattr(cv2, "fit_duration_model", lambda manifest: dict(
        corpus=cv2.H2S, partition="train", records=18, intercept=.1, slope=.1, median_abs_error=1.))   # short: cores squeezed
    cache = d20_cache(tmp_path, store, sha, ssha, "cache/w14b")
    renders = {}
    real_render = ce.render_round20

    def spy(args, material, job, seconds, *rest, **kw):
        state, p = real_render(args, material, job, seconds, *rest, **kw)
        renders.setdefault(args.output_key, {})[kw["sample_id"]] = dict(material=material, plan=p, state=state)
        return state, p
    monkeypatch.setattr(ce, "render_round20", spy)
    timed = ["--predicted-duration", "--expect-duration-model", ".1,.1,18", "--wrist-span-read"]
    out = {}
    for name, extra in (("official", ["--core-margin", ".1"]), ("m0", ["--core-margin", "0"]),
                        ("cap1.5", ["--core-margin", "0", "--core-squeeze-cap", "1.5"]),
                        ("cap1.25", ["--core-margin", "0", "--core-squeeze-cap", "1.25"]),
                        ("cap1", ["--core-margin", "0", "--core-squeeze-cap", "1"]),
                        ("capbig", ["--core-margin", "0", "--core-squeeze-cap", "1000"])):
        out[name] = d20_report(tmp_path, store, sha, ssha, f"w5/{name}", *cache, *timed, *extra)
    return dict(store=store, out=out, renders=renders, tmp=tmp_path)


def renders_of(capped, name):
    return capped["renders"][f"w5/{name}-shard0.json"]


def test_the_run_with_a_cap_no_core_reaches_is_the_uncapped_run(capped):
    """Every state and every read equal the margin-0 run's; only the setting and the plan records say a cap was given."""
    a, b = (capped["out"][n][1][0] for n in ("m0", "capbig"))
    ra, rb = renders_of(capped, "m0"), renders_of(capped, "capbig")
    assert sorted(ra) == sorted(rb) and ra
    for k in ra:
        assert state_sha(ra[k]["state"], capped["tmp"], "a") == state_sha(rb[k]["state"], capped["tmp"], "b"), k
        assert rb[k]["plan"]["squeeze_cap"]["frames_added"] == 0
    capped_blank = ce.BLANK_CAPPED
    for x, y in zip(a["clips"], b["clips"]):
        # the capped run's own-length blank is, with nothing added, the blank at predicted length
        assert y["hypotheses"].pop(capped_blank) == y["hypotheses"][ce.BLANK_PREDICTED]
        assert y["likelihood"].pop(capped_blank) == y["likelihood"][ce.BLANK_PREDICTED]
        assert y.pop("frames_blank_capped") == y["frames_blank_predicted"]
        assert x["hypotheses"] == y["hypotheses"] and x["motion"] == y["motion"] and x["likelihood"] == y["likelihood"]
        assert capped_blank not in x["hypotheses"] and "frames_blank_capped" not in x
    assert "core_squeeze_cap" not in a["settings"]["round20"] and b["settings"]["round20"]["core_squeeze_cap"] == 1000.


def test_off_the_settings_and_plans_carry_no_cap(capped):
    for name in ("official", "m0"):
        merged, (shard,) = capped["out"][name]
        assert "core_squeeze_cap" not in shard["settings"]["round20"] and "core_squeeze_cap" not in merged["settings"]["round20"]
        for row in shard["clips"]:
            for p in row["plans"].values():
                assert "squeeze_cap" not in p and "squeeze_cap" not in (p.get("predicted") or {})


@pytest.mark.parametrize("name,cap", [("cap1.5", 1.5), ("cap1", 1.)])
def test_every_form_of_the_capped_run_is_capped_and_grows_by_its_cores_only(capped, name, cap):
    merged, (shard,) = capped["out"][name]
    assert shard["settings"]["round20"]["core_squeeze_cap"] == cap == merged["settings"]["round20"]["core_squeeze_cap"]
    capped_r, base_r = renders_of(capped, name), renders_of(capped, "m0")
    assert sorted(capped_r) == sorted(base_r)
    grew = 0
    for k, r in capped_r.items():
        b = base_r[k]
        p, p0 = r["plan"], b["plan"]
        assert p["gaps"] == p0["gaps"] and len(r["state"].timestamps) == p["frames"]
        assert p["frames"] == p0["frames"] + p["squeeze_cap"]["frames_added"]
        if "/shuffled" not in k:            # /shuffled reorders the pieces: its cores are checked in the render tests
            native = [len(c.timestamps) for c in r["material"]["parts"]["cores"]]
            for n, N in zip(p["cores"], native):
                assert n == 0 or N <= 1 or steps_squeeze(N, n) <= Fraction(str(cap)), (k, N, n)
        grew += p["squeeze_cap"]["frames_added"]
    assert grew > 0
    # the per-clip plan records: the main form and @predicted, each with its own frames
    for row in shard["clips"]:
        if not row["entries"]:
            continue
        main, pred = row["plans"][FORM], row["plans"][FORM]["predicted"]
        assert main["squeeze_cap"]["cap"] == pred["squeeze_cap"]["cap"] == cap
        assert main["frames"] == main["squeeze_cap"]["frames_before"] + main["squeeze_cap"]["frames_added"]
        assert pred["frames"] == pred["squeeze_cap"]["frames_before"] + pred["squeeze_cap"]["frames_added"]
        assert row["motion"][PREDICTED]["seconds"] == pytest.approx(pred["frames"] / 24)


@pytest.mark.parametrize("name", ["cap1.5", "cap1"])
def test_the_capped_form_is_read_against_the_blank_at_its_own_length(capped, name):
    merged, (shard,) = capped["out"][name]
    longer = 0
    for row in shard["clips"]:
        own = row["motion"][PREDICTED]["seconds"] * 24
        assert row["frames_blank_capped"] == pytest.approx(own)                # the blank at each clip's capped length
        longer += row["frames_blank_capped"] > row["frames_blank_predicted"]
        if not row["entries"]:                                                  # a word-less clip: that blank itself
            assert row["frames_blank_capped"] == row["frames_blank_predicted"]
            assert row["hypotheses"][PREDICTED] == row["hypotheses"][ce.BLANK_CAPPED]
    assert longer > 0
    assert ce.BLANK_CAPPED not in merged["motion"]
    ll = merged["likelihood"]["forms"][PREDICTED]
    assert {"minus_blank_at_own_length", "minus_blank_at_predicted_length"} <= set(ll)
    assert "minus_blank_at_own_length" in merged["forms"][PREDICTED]
    assert ce.BLANK_CAPPED in merged["predicted_timing"]["forms"][PREDICTED]["hypothesis_length_ratio"]
    # uncapped runs keep their forms exactly
    for other in ("official", "m0"):
        m = capped["out"][other][0]
        assert ce.BLANK_CAPPED not in m["forms"] and "minus_blank_at_own_length" not in m["likelihood"]["forms"][PREDICTED]


def test_compare_reads_a_capped_form_against_its_own_length_blank(capped):
    from scripts.round20_compare import blank_of, compare_forms
    c15, off = capped["out"]["cap1.5"][0], capped["out"]["official"][0]
    assert blank_of(PREDICTED, c15["likelihood"]["per_form"]) == ce.BLANK_CAPPED
    assert blank_of(PREDICTED, off["likelihood"]["per_form"]) == ce.BLANK_PREDICTED
    assert blank_of(FORM, c15["likelihood"]["per_form"]) == "blank"
    out = compare_forms(c15, PREDICTED, off, PREDICTED, boot=20, declared=("core_margin", "core_squeeze_cap"))
    assert out["likelihood_minus_blank"]["blanks"] == [ce.BLANK_CAPPED, ce.BLANK_PREDICTED]
    pa, pb = c15["likelihood"]["per_form"], off["likelihood"]["per_form"]
    want = np.mean([(x - y) - (u - w) for x, y, u, w in zip(pa[PREDICTED], pa[ce.BLANK_CAPPED], pb[PREDICTED], pb[ce.BLANK_PREDICTED])])
    assert out["likelihood_minus_blank"]["difference"]["difference"] == pytest.approx(want, abs=1e-4)


def test_cap_with_predicted_timing_reads_one_variant(tmp_path, stage2_store, capsys):  # noqa: F811
    _, sha, *_ = stage2_store
    from tests.test_round15_compose_eval import run_args
    with pytest.raises(SystemExit):
        ce.main(run_args(tmp_path, sha, "--core-squeeze-cap", "1.5", "--predicted-duration", "--output-file", str(tmp_path / "x.json")))
    assert "reads one variant" in capsys.readouterr().err


def test_cap_one_leaves_no_core_squeezed_at_all(capped):
    for k, r in renders_of(capped, "cap1").items():
        if "/shuffled" in k:
            continue
        native = [len(c.timestamps) for c in r["material"]["parts"]["cores"]]
        assert all(n == 0 or n >= N for n, N in zip(r["plan"]["cores"], native)), k


def test_margin_zero_keeps_the_official_plan(capped):
    off, m0 = renders_of(capped, "official"), renders_of(capped, "m0")
    for k in off:
        assert off[k]["plan"]["cores"] == m0[k]["plan"]["cores"] and off[k]["plan"]["gaps"] == m0[k]["plan"]["gaps"]


def test_compare_needs_the_cap_declared_and_same_codes_refuses_it(capped):
    from scripts.round20_compare import check_pairable, compare_forms, same_codes_check
    m0, c15 = capped["out"]["m0"][0], capped["out"]["cap1.5"][0]
    off = capped["out"]["official"][0]
    with pytest.raises(SystemExit, match="core_squeeze_cap"):
        check_pairable(c15, m0)
    check_pairable(c15, m0, ("core_squeeze_cap",))
    with pytest.raises(SystemExit, match="undeclared"):
        check_pairable(c15, off, ("core_squeeze_cap",))
    check_pairable(c15, off, ("core_margin", "core_squeeze_cap"))
    with pytest.raises(SystemExit, match="declared but absent"):
        check_pairable(m0, off, ("core_margin", "core_squeeze_cap"))
    out = compare_forms(c15, PREDICTED, off, PREDICTED, boot=20, declared=("core_margin", "core_squeeze_cap"))
    assert out["report_only"] is True and "likelihood_minus_blank" in out
    with pytest.raises(SystemExit, match="core_squeeze_cap"):
        same_codes_check(capped["out"]["cap1.5"][1][0], capped["out"]["m0"][1][0], first=2)


# ---- the pod job (multi-draw, four pods) --------------------------------------------------------------------------------------

JOB_FILE = Path(__file__).resolve().parents[1] / "runpod/fleet/w5_variants.sh"
W5_OUT = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/w5-variants"
STORED_A10 = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/phase-a/a10-predicted-gains-r10-shard0.json"
STORED_CACHE = "acquisition/2026-10-17-v1/youtube-asl-v1/round20/phase-a/cache-w14b-r10/index.json"


TIMEOUT_STUB = ('#!/bin/bash\n[ "$1" = --kill-after=60 ] && shift\necho "TIMEOUT $1 ${3##*/} $4" >> "$STUB_LOG"\n'
                'shift\nexec "$@"\n')


def job(tmp_path, *, declared="d3c1a7e", smoke=False, gpu=True, stored=(), phase="draws", pod="0", text=None, **env):
    from tests.test_round20_phase_b import on_stubs
    (tmp_path / "stubs").mkdir(exist_ok=True)
    (tmp_path / "stubs" / "timeout").write_text(TIMEOUT_STUB)              # macOS has none; on_stubs makes it executable
    text = text or JOB_FILE.read_text()
    if declared:
        text = text.replace('W5_DECLARED=""', f'W5_DECLARED="{declared}"')
    e = dict(STUB_EXISTS=" ".join(stored), W5_LOGS=str(tmp_path), **env)
    if phase is not None:
        e["W5_PHASE"] = phase
    if pod is not None:
        e["W5_POD"] = pod
    return on_stubs(tmp_path, text, e, smoke=smoke, gpu=gpu)


def runs(commands):
    return [c for c in commands if c.startswith("scripts/")]


def kind(c):
    for w in ("same-codes", "w5_variant_verdict", "round20_word_cache.py merge", "round20_word_cache.py run",
              "round15_compose_eval.py merge", "round15_compose_eval.py run"):
        if w in c:
            return w.split(".py ")[-1] if "word_cache" not in w else "cache " + w.split()[-1]
    return c


def pod_draws(p):
    return [p + 9 + 4 * i for i in range(6)]


def test_the_job_parses_and_refuses_a_full_run_until_declared(tmp_path):
    import subprocess
    subprocess.run(["bash", "-n", str(JOB_FILE)], check=True)
    assert 'W5_DECLARED=""' in JOB_FILE.read_text()                     # the committed file declares nothing
    for phase in ("draws", "verdict"):
        code, out, commands = job(tmp_path, declared=None, phase=phase, pod="0" if phase == "draws" else None)
        assert code == 1 and "rule is a draft" in out and "W5-VARIANTS-DONE 1" in out and not runs(commands)
    code, out, commands = job(tmp_path, declared=None, smoke=True)    # a smoke needs no declaration
    assert code == 0 and "W5-VARIANTS-DONE 0" in out


@pytest.mark.parametrize("pod", [0, 1, 2, 3])
def test_each_pod_checks_a10_then_runs_its_six_draws_cache_then_four_arms(tmp_path, pod):
    code, out, commands = job(tmp_path, pod=str(pod))
    assert code == 0 and "W5-VARIANTS-DONE 0" in out and "ALERT" not in out
    done = runs(commands)
    clips = 500 if pod == 0 else 32
    # the check: the official arm on the stored cache, against the stored a10 shard, on the pod's first clips
    assert kind(done[0]) == "run" and f"--clips {clips} --word-cache-key {STORED_CACHE} " in done[0]
    assert "--word-cache-n 16 --core-margin 0.1" in done[0] and done[0].endswith(f"{W5_OUT}/pod{pod}-a10-official-shard0.json")
    assert done[1].endswith(f"same-codes --whole-read --a {W5_OUT}/pod{pod}-a10-official-shard0.json --b {STORED_A10} "
                            f"--form core_crossfade --first {clips} --output-key {W5_OUT}/pod{pod}-a10-reproduces.json")
    rest = done[2:]
    per_draw = ["cache run"] * 4 + ["cache merge"] + ["run", "merge"] * 4
    assert [kind(c) for c in rest] == per_draw * 6
    for i, k in enumerate(pod_draws(pod)):
        block = rest[i * len(per_draw):(i + 1) * len(per_draw)]
        assert all(c.endswith(" #OMP=2") for c in block[:5] if kind(c) == "cache run")   # 8 threads over 4 shard processes
        block = [c.split(" #OMP=")[0] for c in block]
        shards = sorted(block[:4], key=lambda c: int(c.split("--shard ")[1].split()[0]))   # run in parallel: any order
        for s, c in enumerate(shards):
            assert f"--prefix {W5_OUT}/draw{k}-cache " in c and f"--shards 4 --shard {s} --draw {k} " in c
            assert "--samples 16 --choose 4,8,16 --recognizer-run sign-recognizer-v3d" in c and "--no-decoder-gains" not in c
            assert "--clips 500" in c
        assert block[4].endswith(f"merge --prefix {W5_OUT}/draw{k}-cache --shards 4")
        lines = [c for c in block[5:] if kind(c) == "run"]
        for line, (name, opts) in zip(lines, (("official", "--core-margin 0.1"), ("v1", "--core-margin 0"),
                                             ("v2", "--core-margin 0 --core-squeeze-cap 1.5"),
                                             ("v3", "--core-margin 0 --core-squeeze-cap 1.25"))):
            assert f"--word-cache-key {W5_OUT}/draw{k}-cache/index.json --word-cache-sha256 stubsha --word-cache-n 16 {opts} " in line
            assert line.endswith(f"--output-key {W5_OUT}/draw{k}-{name}-r10-shard0.json")
            assert line.count("--core-margin") == 1 and "--clips 500" in line and "--predicted-duration" in line
            assert "--wrist-span-read" in line
            assert "--likelihood" in line and "--checkpoint-key" not in line and "c20" not in line
        assert all("--report-only" in c for c in block if kind(c) == "merge")
    # the four pods together run draws 9 to 32, each once
    assert sorted(k for p in range(4) for k in pod_draws(p)) == list(range(9, 33))


def test_the_arms_parse_with_the_scripts_own_parser(tmp_path, monkeypatch):
    from tests.test_round20_phase_b import parsed_run
    _, _, commands = job(tmp_path, pod="1")
    lines = [c for c in runs(commands) if kind(c) == "run"][1:5]
    seen = [parsed_run(tmp_path, monkeypatch, line, f"p{k}") for k, line in enumerate(lines)]
    assert [(x["core_margin"], x["core_squeeze_cap"], x["word_cache_n"]) for x in seen] == [
        (.1, None, 16), (0., None, 16), (0., 1.5, 16), (0., 1.25, 16)]
    import scripts.round20_word_cache as cw
    cache_line = next(c for c in runs(commands) if kind(c) == "cache run")
    assert cw.main  # the cache script's own parser accepts the line's options (run is not executed here)
    assert "--draw 10" in cache_line


def test_resuming_reuses_every_stored_key_and_never_rewrites_one(tmp_path):
    k = 9
    stored = [f"{W5_OUT}/pod0-a10-reproduces.json", f"{W5_OUT}/draw{k}-cache/shard-1-of-4.json",
              f"{W5_OUT}/draw{k}-cache/shard-3-of-4.json"]
    code, out, commands = job(tmp_path, stored=stored)
    done = runs(commands)
    assert code == 0 and not any("same-codes" in c or "pod0-a10-official" in c for c in done)
    shards = [c for c in done if kind(c) == "cache run" and f"draw{k}-cache " in c]
    assert sorted(c.split("--shard ")[1].split()[0] for c in shards) == ["0", "2"]
    # a stored index: no cache work; a stored shard of an arm: only its merge; a stored merged arm: nothing
    stored = [f"{W5_OUT}/pod0-a10-reproduces.json", f"{W5_OUT}/draw{k}-cache/index.json",
              f"{W5_OUT}/draw{k}-official-r10-shard0.json", f"{W5_OUT}/draw{k}-v1-r10.json"]
    _, _, commands = job(tmp_path, stored=stored)
    first = [c for c in runs(commands) if f"draw{k}-" in c]
    assert [kind(c) for c in first] == ["merge", "run", "merge", "run", "merge"]
    assert f"--shard-keys {W5_OUT}/draw{k}-official-r10-shard0.json" in first[0]
    assert not any(f"draw{k}-v1-r10" in c for c in first)


def test_a_failed_reproduction_stops_the_pod_and_other_hypotheses_only_alert(tmp_path):
    code, out, commands = job(tmp_path, pod="2", STUB_SAME="1")
    assert code == 1 and "does not reproduce the stored a10" in out and len(runs(commands)) == 2
    code, out, commands = job(tmp_path, pod="2", STUB_SAME="3")
    assert code == 0 and "ALERT w5 pod 2: official main-form hypotheses differ" in out
    assert any("draw11-cache" in c for c in runs(commands))


def test_a_failed_cache_shard_stops_before_the_draws_arms(tmp_path):
    code, out, commands = job(tmp_path, pod="3", STUB_FAIL_MATCH="--shard 2 --draw 12")
    assert code == 1 and "draw 12: a cache shard failed" in out
    assert not any(kind(c) in ("run", "merge") and "draw12-" in c for c in runs(commands))
    assert not any("cache merge" in kind(c) for c in runs(commands))


def test_the_smoke_is_pod_0_draw_9_on_five_clips_and_no_verdict(tmp_path):
    code, out, commands = job(tmp_path, smoke=True, gpu=False)
    assert code == 0
    done = runs(commands)
    assert all("--clips 5 " in c for c in done if kind(c) in ("run", "cache run"))
    assert all(f"{W5_OUT}/smoke/" in c for c in done if "--output-key" in c or "--prefix" in c)
    assert {c.split("--draw ")[1].split()[0] for c in done if kind(c) == "cache run"} == {"9"}
    assert all("--samples 4 --choose 1,4" in c for c in done if kind(c) == "cache run")
    assert all("--word-cache-n 4 " in c for c in done if kind(c) == "run" and "draw9-cache" in c)
    assert "--first 5 " in next(c for c in done if "same-codes" in c) and not any("verdict" in c for c in done)
    code, out, _ = job(tmp_path, smoke=True, gpu=False, pod="1")
    assert code == 1 and "a smoke runs on pod 0 only" in out


def test_the_verdict_phase_reads_draws_9_to_32_once(tmp_path):
    code, out, commands = job(tmp_path, phase="verdict", pod=None, gpu=False)
    assert code == 0 and runs(commands) == [f"scripts/w5_variant_verdict.py --prefix {W5_OUT} --draws 9-32 --declared d3c1a7e "
                                            f"--output-key {W5_OUT}/w5-verdict.json"]
    code, out, commands = job(tmp_path, phase="verdict", pod=None, stored=[f"{W5_OUT}/w5-verdict.json"])
    assert code == 0 and not runs(commands)


@pytest.mark.parametrize("env,message", [
    (dict(SET="c20"), "D20 only"), (dict(SMOKE="2"), "SMOKE must be 0 or 1"), (dict(pod="4"), "W5_POD must be"),
    (dict(pod=""), "W5_POD must be"), (dict(phase="read"), "W5_PHASE must be"), (dict(phase=None), "W5_PHASE must be"),
    (dict(phase="verdict", pod="1"), "no W5_POD")])
def test_job_refusals(tmp_path, env, message):
    code, out, commands = job(tmp_path, **env)
    assert code == 1 and message in out and not runs(commands)


def test_a_full_run_needs_a_gpu_and_pins_stop_it(tmp_path):
    code, out, _ = job(tmp_path, gpu=False)
    assert code == 1 and "needs a GPU" in out
    for key in (STORED_A10, STORED_CACHE, "training-runs/tokens-rvq-d0b-prior-r14b-w14b/checkpoints/step-00030000.pt",
                "training-runs/sign-recognizer-v3d/checkpoints/step-00012000.pt"):
        code, out, commands = job(tmp_path, STUB_PIN_FAIL=key)
        assert code == 1 and "differs from its pin" in out and not runs(commands)


# ---- the multi-draw verdict -----------------------------------------------------------------------------------------------------

DRAWS_T = (9, 10, 11)


@pytest.fixture
def draws_inputs(capped, monkeypatch):
    """Three draws built from the synthetic store's four arms: each draw its own cache (draw number and hash), the variants'
    likelihoods and hypotheses shifted per draw so draws differ; real and blank untouched (one environment)."""
    import copy
    import scripts.w5_variant_verdict as vv
    out = capped["out"]
    base = dict(official=out["official"], v1=out["m0"], v2=out["cap1.5"], v3=out["cap1.25"])
    reports, shards = {}, {}
    for j, k in enumerate(DRAWS_T):
        for arm, (rep, sh) in base.items():
            r, s_ = copy.deepcopy(rep), copy.deepcopy(sh)
            for x in [r] + s_:
                x["settings"]["round20"]["word_cache"].update(draw=k, sha256=f"cache{k}", key=f"x/draw{k}-cache/index.json")
            if arm != "official":
                pf = r["likelihood"]["per_form"]
                pf[vv.FORM] = [v + .002 * (j - 1) for v in pf[vv.FORM]]
            reports.setdefault(k, {})[arm] = r
            shards.setdefault(k, {})[arm] = s_
    n = len(reports[9]["official"]["references"])
    monkeypatch.setattr(vv, "DRAWS", DRAWS_T)
    monkeypatch.setattr(vv, "CACHE_N", base["official"][0]["settings"]["round20"]["word_cache"]["n"])
    monkeypatch.setattr(vv, "D20_SHA", base["official"][0]["settings"]["round20"]["sentences"]["sha256"])
    monkeypatch.setattr(vv, "CLIPS", n)
    monkeypatch.setattr(vv, "PODS", {0: n, 1: 2})
    checks = {0: dict(same=True, clips=n, form="core_crossfade"), 1: dict(same=True, clips=2, form="core_crossfade")}
    return vv, reports, shards, checks


def test_the_multi_draw_verdict_reads_the_mean_over_draws(draws_inputs, monkeypatch):
    vv, reports, shards, checks = draws_inputs
    out = vv.verdict(reports, shards, checks, boot=200, declared="x")
    assert out["void"] is False and out["draws"] == list(DRAWS_T)
    for name in vv.VARIANTS:
        a = out["arms"][name]
        D = np.stack([vv.margins(reports[k][name]) - vv.margins(reports[k]["official"]) for k in DRAWS_T])
        assert a["likelihood_margin_vs_official"]["difference"] == pytest.approx(np.nanmean(D, 1).mean(), abs=1e-6)
        assert a["likelihood_margin_vs_official"]["draws"] == 3 and len(a["bleu_vs_official"]["per_draw"]) == 3
        assert a["likelihood_margin_vs_official"]["lower_adjusted"] <= a["likelihood_margin_vs_official"]["ci95"][0]
        assert a["passes"] == all(a["checks"].values())
        for rate in ("raw", "3hz"):
            for side in ("pooled", "left", "right"):
                assert a["wrist_six"][rate][side] == pytest.approx(
                    np.mean([reports[k][name]["wrist_six"][vv.FORM][rate][side] for k in DRAWS_T]), abs=1e-5)
        assert a["bleu_over_own_length_blank"]["report_only"] is True
    # forced passes: least frames first; none passing keeps the official form
    force_all(vv, monkeypatch)
    forced = vv.verdict(reports, shards, checks, boot=50)
    assert forced["passed"] == ["v1", "v2", "v3"] and forced["adopted"] == "v1"
    monkeypatch.setattr(vv, "SPAN", span_of(1e8, 1e9))
    none = vv.verdict(reports, shards, checks, boot=50)
    assert none["adopted"] is None and "official form stays" in none["outcome"]


def span_of(lo, hi, **over):
    out = {rate: {side: (lo, hi) for side in ("pooled", "left", "right")} for rate in ("raw", "3hz")}
    for key, v in over.items():
        rate, side = key.split("_")
        out[rate][side] = v
    return out


def force_all(vv, monkeypatch):
    for k_, v_ in (("SPAN", span_of(0., 1e9)), ("LIK_MARGIN", 1e9), ("BLEU_MARGIN", 1e9), ("SPOT_FLOOR", -1e9)):
        monkeypatch.setattr(vv, k_, v_)


def test_the_span_constants_are_the_stored_span_exactly():
    import hashlib as h
    import scripts.w5_variant_verdict as vv
    raw = (Path(__file__).resolve().parents[1] / "reports/wrist_by_signer.json").read_bytes()
    assert h.sha256(raw).hexdigest() == vv.SPAN_SHA
    stored = json.loads(raw)["real_signer_span"]["span"]
    assert {r: {s_: tuple(v) for s_, v in sides.items()} for r, sides in stored.items()} == vv.SPAN
    assert vv.SPAN["raw"]["pooled"] == (.85933, 1.54568)


@pytest.mark.parametrize("reading", ["raw_pooled", "raw_left", "raw_right", "3hz_pooled", "3hz_left", "3hz_right"])
def test_each_of_the_six_readings_gates_the_wrist(draws_inputs, monkeypatch, reading):
    vv, reports, shards, checks = draws_inputs
    force_all(vv, monkeypatch)
    monkeypatch.setattr(vv, "SPAN", span_of(0., 1e9, **{reading: (1e8, 1e9)}))
    out = vv.verdict(reports, shards, checks, boot=30)
    rate, side = reading.split("_")
    for name in vv.VARIANTS:
        assert out["arms"][name]["checks"]["wrist_inside_span"] is False and out["arms"][name]["wrist_inside"][rate][side] is False
    assert out["adopted"] is None


def with_hypotheses(reports, arm, make):
    """Every draw's ``arm`` gets hypotheses ``make(reference, draw index)``."""
    import scripts.w5_variant_verdict as vv
    for j, k in enumerate(sorted(reports)):
        refs = reports[k][arm]["references"]
        reports[k][arm]["forms"][vv.FORM]["hypotheses"] = [make(r, j) for r in refs]


def test_bleu_is_read_with_its_sign_and_gates_adoption(draws_inputs, monkeypatch):
    """A non-degenerate BLEU: the official form reads each reference plus two words, v1 exactly it, v2 and v3 nothing of it."""
    import copy
    vv, reports, shards, checks = draws_inputs
    reports = copy.deepcopy(reports)
    with_hypotheses(reports, "official", lambda r, j: r + " zz yy")      # every n-gram of the reference, and two more words
    with_hypotheses(reports, "v1", lambda r, j: r)
    with_hypotheses(reports, "v2", lambda r, j: "zz qq")
    with_hypotheses(reports, "v3", lambda r, j: "zz qq")
    force_all(vv, monkeypatch)
    monkeypatch.setattr(vv, "BLEU_MARGIN", .5)
    out = vv.verdict(reports, shards, checks, boot=60)
    b1, b2 = out["arms"]["v1"]["bleu_vs_official"], out["arms"]["v2"]["bleu_vs_official"]
    assert b1["difference"] > 1 and all(x > 0 for x in b1["per_draw"])          # v1 better: a positive difference
    assert b2["difference"] < -5 and b2["lower_adjusted"] < -.5
    assert out["arms"]["v1"]["checks"]["bleu_non_inferior"] is True and out["arms"]["v2"]["checks"]["bleu_non_inferior"] is False
    assert out["arms"]["v2"]["passes"] is False and out["passed"] == ["v1"] and out["adopted"] == "v1"
    # v1 worse instead: it fails on BLEU alone, everything else forced to pass, and v1 is not adopted
    with_hypotheses(reports, "v1", lambda r, j: "zz qq")
    with_hypotheses(reports, "v2", lambda r, j: r)
    out = vv.verdict(reports, shards, checks, boot=60)
    assert out["arms"]["v1"]["checks"] == dict(wrist_inside_span=True, likelihood_non_inferior=True, bleu_non_inferior=False,
                                               spotting_guard=True)
    assert out["arms"]["v1"]["passes"] is False and out["adopted"] == "v2"


def test_swapping_the_official_and_v1_reports_voids_on_the_margin(draws_inputs):
    vv, reports, shards, checks = draws_inputs
    swapped = {k: dict(arms, official=arms["v1"], v1=arms["official"]) for k, arms in reports.items()}
    v = vv.verdict(swapped, shards, checks, boot=20)
    assert v["void"] is True and v["adopted"] is None
    assert any("official: core_margin 0.0 (declared 0.1)" in r for r in v["void_reasons"])
    assert any("v1: core_margin 0.1 (declared 0.0)" in r for r in v["void_reasons"])


def test_a_report_of_other_length_voids(draws_inputs, monkeypatch):
    vv, reports, shards, checks = draws_inputs
    monkeypatch.setattr(vv, "CLIPS", vv.CLIPS + 1)
    monkeypatch.setattr(vv, "PODS", {p: c for p, c in vv.PODS.items()})
    v = vv.verdict(reports, shards, checks, boot=20)
    assert v["void"] is True and any("clips, not" in r for r in v["void_reasons"])


def test_a_missing_span_read_voids(draws_inputs):
    import copy
    vv, reports, shards, checks = draws_inputs
    no = copy.deepcopy(reports)
    del no[10]["v2"]["wrist_six"]
    v = vv.verdict(no, shards, checks, boot=20)
    assert v["void"] is True and any("draw 10 v2: no span read" in r for r in v["void_reasons"])


def test_an_unavailable_spotting_guard_never_passes(draws_inputs, monkeypatch):
    vv, reports, shards, checks = draws_inputs
    force_all(vv, monkeypatch)
    none = {k: dict(v, v3=None) for k, v in shards.items()}
    out = vv.verdict(reports, none, checks, boot=30)
    assert out["arms"]["v3"]["spotting_vs_official"] is None and out["arms"]["v3"]["spotting_guard_lower_bound"] is None
    assert out["arms"]["v3"]["checks"]["spotting_guard"] is False and out["arms"]["v3"]["passes"] is False
    assert out["passed"] == ["v1", "v2"]


def test_the_identity_likelihood_check_voids_alone(draws_inputs):
    """Only a likelihood of an identical form differs (hypotheses equal): still another environment."""
    import copy
    vv, reports, shards, checks = draws_inputs
    for f in vv.IDENTICAL_FORMS:
        env = copy.deepcopy(reports)
        env[11]["v1"]["likelihood"]["per_form"][f][1] += 1e-4
        v = vv.verdict(env, shards, checks, boot=20)
        assert v["void"] is True and v["void_reasons"] == [f"draw 11 v1: {f} likelihoods differ (another environment)"]


def test_a_missing_or_duplicate_draw_is_refused(draws_inputs):
    import copy
    vv, reports, shards, checks = draws_inputs
    gone = {k: v for k, v in reports.items() if k != 10}
    with pytest.raises(SystemExit, match="draw 10: no report"):
        vv.verdict(gone, shards, checks, boot=20)
    partial = copy.deepcopy(reports)
    del partial[11]["v2"]
    with pytest.raises(SystemExit, match=r"draw 11: no report of \['v2'\]"):
        vv.verdict(partial, shards, checks, boot=20)
    twice = copy.deepcopy(reports)
    for arm in twice[11]:
        twice[11][arm]["settings"]["round20"]["word_cache"]["sha256"] = "cache10"     # two draws on one cache
    with pytest.raises(SystemExit, match="draws on one cache"):
        vv.verdict(twice, shards, checks, boot=20)
    wrong = copy.deepcopy(reports)
    wrong[10]["v1"]["settings"]["round20"]["word_cache"]["draw"] = 9
    with pytest.raises(SystemExit, match="its word cache is draw 9"):
        vv.verdict(wrong, shards, checks, boot=20)
    with pytest.raises(SystemExit, match="named twice"):
        vv.check_draws([9, 10, 10])
    with pytest.raises(SystemExit, match="not the declared"):
        vv.check_draws([9, 10])


def test_unequal_clip_sets_and_missing_checks_are_refused(draws_inputs):
    import copy
    vv, reports, shards, checks = draws_inputs
    other = copy.deepcopy(reports)
    other[10]["v3"]["signs"] = list(reversed(other[10]["v3"]["signs"]))
    with pytest.raises(SystemExit, match="another clip set"):
        vv.verdict(other, shards, checks, boot=20)
    other = copy.deepcopy(reports)
    other[11]["official"]["references"] = other[11]["official"]["references"][:-1] + ["x"]
    with pytest.raises(SystemExit, match="another clip set"):
        vv.verdict(other, shards, checks, boot=20)
    for bad in ({0: checks[0]}, {**checks, 1: dict(checks[1], same=False)}, {**checks, 0: dict(checks[0], clips=2)}):
        with pytest.raises(SystemExit, match="reproduction check"):
            vv.verdict(reports, shards, bad, boot=20)


def test_another_environment_or_setting_voids(draws_inputs):
    import copy
    vv, reports, shards, checks = draws_inputs
    env = copy.deepcopy(reports)
    env[11]["v2"]["forms"]["blank"]["hypotheses"][0] += " x"
    v = vv.verdict(env, shards, checks, boot=20)
    assert v["void"] is True and any("draw 11 v2: blank hypotheses" in r for r in v["void_reasons"])
    env = copy.deepcopy(reports)
    env[10]["official"]["likelihood"]["per_form"]["real"][0] += 1e-3
    assert vv.verdict(env, shards, checks, boot=20)["void"] is True
    cap = copy.deepcopy(reports)
    cap[9]["v3"]["settings"]["round20"]["core_squeeze_cap"] = 1.5
    v = vv.verdict(cap, shards, checks, boot=20)
    assert v["void"] is True and any("core_squeeze_cap" in r for r in v["void_reasons"])


def test_the_two_way_bootstrap_reproduces_the_power_table_method():
    """On random-effects data with known components, the two-way bootstrap's SE matches the planning formula
    SE_K = sqrt(sa2 / S + sb2 / K + se2 / (S K)) (reports/w5_variant_rule_DRAFT.md section 8), and its adjusted lower bound
    sits about z(0.025/3) = 2.394 standard errors below the mean."""
    import scripts.w5_variant_verdict as vv
    rng = np.random.default_rng(3)
    K, S, sa, sb, se = 24, 500, .11, .02, .18
    ses, lows = [], []
    for rep in range(6):
        D = rng.normal(0, sa, S)[None, :] + rng.normal(0, sb, K)[:, None] + rng.normal(0, se, (K, S))
        out = vv.twoway_mean(D, boot=3000, level=.025 / 3, seed=rep)
        ses.append(out["se"])
        lows.append((out["difference"] - out["lower_adjusted"]) / out["se"])
    want = np.sqrt(sa ** 2 / S + sb ** 2 / K + se ** 2 / (S * K))
    assert np.mean(ses) == pytest.approx(want, rel=.15)
    assert np.mean(lows) == pytest.approx(2.394, abs=.25)
    # the same components the table used: SE_1 * sqrt(rho + (1 - rho) / K + r^2 / K)
    se1 = np.sqrt((sa ** 2 + se ** 2) / S)
    rho, r = sa ** 2 / (sa ** 2 + se ** 2), sb / se1
    assert se1 * np.sqrt(rho + (1 - rho) / K + r ** 2 / K) == pytest.approx(want, rel=1e-9)


def test_the_two_way_bleu_uses_the_same_resamples_and_draw_means():
    import scripts.w5_variant_verdict as vv
    from sentence_exposure_diagnostic import bleu_from_stats, bleu_stats
    rng = np.random.default_rng(0)
    words = "a b c d e f g h i j".split()
    refs = [" ".join(rng.choice(words, 8)) for _ in range(40)]
    ha = [[" ".join(rng.choice(words, 8)) for _ in refs] for _ in range(3)]
    hb = [[" ".join(rng.choice(words, 8)) for _ in refs] for _ in range(3)]
    out = vv.twoway_bleu(ha, hb, refs, boot=30, level=.025 / 3)
    per = [bleu_from_stats(bleu_stats(a, refs).sum(0)) - bleu_from_stats(bleu_stats(b, refs).sum(0)) for a, b in zip(ha, hb)]
    assert out["per_draw"] == [round(x, 4) for x in per] and out["difference"] == round(float(np.mean(per)), 4)
    draws, w = vv.resamples(3, 40, 30, 0)
    A = [bleu_stats(a, refs) for a in ha]
    B = [bleu_stats(b, refs) for b in hb]
    means = [np.mean([bleu_from_stats(w[b] @ A[k]) - bleu_from_stats(w[b] @ B[k]) for k in draws[b]]) for b in range(30)]
    assert out["lower_adjusted"] == round(float(np.percentile(means, 100 * .025 / 3)), 4)
    assert out["se"] == round(float(np.std(means, ddof=1)), 4)
    # draws that differ a lot: resampling draws must widen the interval against sentences alone
    hc = [list(refs), ha[1], ha[2]]                                     # draw 0 reads the references themselves
    wide = vv.twoway_bleu(hc, hb, refs, boot=200, level=.025 / 3)
    d2, w2 = vv.resamples(3, 40, 200, 0)
    C = [bleu_stats(a, refs) for a in hc]
    fixed = [np.mean([bleu_from_stats(w2[b] @ C[k]) - bleu_from_stats(w2[b] @ B[k]) for k in range(3)]) for b in range(200)]
    assert wide["se"] > 3 * np.std(fixed, ddof=1)


def test_the_verdict_passes_the_adjusted_level_to_both_tests(draws_inputs, monkeypatch):
    vv, reports, shards, checks = draws_inputs
    levels = []
    real_mean, real_bleu = vv.twoway_mean, vv.twoway_bleu
    monkeypatch.setattr(vv, "twoway_mean", lambda *a, **k: levels.append(("mean", k["level"])) or real_mean(*a, **k))
    monkeypatch.setattr(vv, "twoway_bleu", lambda *a, **k: levels.append(("bleu", k["level"])) or real_bleu(*a, **k))
    vv.verdict(reports, shards, checks, boot=30)
    # each variant: likelihood and BLEU at 0.025/3, the guard at 0.025, and two report-only BLEU reads at 0.025/3
    assert sorted(levels) == sorted([("mean", .025 / 3)] * 3 + [("mean", .025)] * 3 + [("bleu", .025 / 3)] * 9)


def test_the_verdict_main_reads_the_store_and_is_write_once(draws_inputs, tmp_path, capped):
    vv, reports, shards, checks = draws_inputs
    store = capped["store"]
    for k in DRAWS_T:
        for arm, rep in reports[k].items():
            store.put(vv.report_key(k, arm, "w"), json.dumps(rep).encode())
            for s_, sh in enumerate(shards[k][arm]):
                store.put(f"w/draw{k}-{arm}-r10-shard{s_}.json", json.dumps(sh).encode())
    for pod, c in checks.items():
        store.put(vv.check_key(pod, "w"), json.dumps(c).encode())
    argv = ["--prefix", "w", "--draws", "9-11", "--declared", "abc", "--bootstrap", "40",
            "--store", f"dir:{capped['tmp'] / 'store'}", "--output-key", "w/verdict.json"]
    assert vv.main(argv) == 0
    v = json.loads(store.get("w/verdict.json"))
    assert v["declared"] == "abc" and v["void"] is False and set(v["arms"]) == {"official", "v1", "v2", "v3"}
    assert v["arms"]["v1"]["spotting_vs_official"] is not None                 # read from the stored shards
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        vv.main(argv)
    with pytest.raises(SystemExit, match="named twice"):
        vv.main(argv[:2] + ["--draws", "9,10,10"] + argv[4:-1] + ["w/other.json"])



def test_every_step_runs_under_its_timeout(tmp_path):
    code, out, commands = job(tmp_path, pod="1")
    assert code == 0
    limits = [c.split()[1:3] for c in commands if c.startswith("TIMEOUT ")]
    steps = runs(commands)
    assert len(limits) == len(steps)                                        # every scripts/ step went through timeout
    by = {}
    for (limit, script), c in zip(limits, steps):
        assert script in c
        by.setdefault((script, kind(c)), set()).add(limit)
    assert by[("round20_word_cache.py", "cache run")] == {"8h"} and by[("round20_word_cache.py", "cache merge")] == {"30m"}
    assert by[("round15_compose_eval.py", "run")] == {"2h"} and by[("round15_compose_eval.py", "merge")] == {"30m"}
    assert by[("round20_compare.py", "same-codes")] == {"30m"}
    code, out, commands = job(tmp_path, phase="verdict", pod=None, gpu=False)
    assert [c.split()[1:3] for c in commands if c.startswith("TIMEOUT ")] == [["2h", "w5_variant_verdict.py"]]


def test_a_step_past_its_timeout_fails_the_job(tmp_path):
    code, out, commands = job(tmp_path, pod="2", STUB_FAIL_MATCH="--output-key acquisition/2026-10-17-v1/youtube-asl-v1/round20/w5-variants/draw11-v1")
    assert code == 1 and "ALERT run draw 11 v1" in out                       # timeout exits non-zero, as any failure


def test_a_pod_without_timeout_refuses(tmp_path):
    from tests.test_round20_phase_b import on_stubs
    text = JOB_FILE.read_text().replace('W5_DECLARED=""', 'W5_DECLARED="x"').replace("command -v timeout", "command -v no-such-timeout")
    code, out, commands = on_stubs(tmp_path, text, dict(STUB_EXISTS="", W5_PHASE="draws", W5_POD="0", W5_LOGS=str(tmp_path)), smoke=False, gpu=True)
    assert code == 1 and "no timeout command" in out and not runs(commands)


def test_each_draw_and_the_check_need_free_disk(tmp_path):
    code, out, commands = job(tmp_path, W5_MIN_FREE_GB="999999")
    assert code == 1 and "pod 0 check:" in out and "GB free, under 999999 GB" in out and not runs(commands)
    code, out, commands = job(tmp_path, stored=[f"{W5_OUT}/pod0-a10-reproduces.json"], W5_MIN_FREE_GB="999999")
    assert code == 1 and "draw 9:" in out and not runs(commands)


def test_a_void_or_failed_verdict_fails_the_job(tmp_path):
    import subprocess
    code, out, _ = job(tmp_path, phase="verdict", pod=None, gpu=False, STUB_FAIL_MATCH="w5_variant_verdict")
    assert code == 1 and "ALERT verdict: void or failed" in out and "W5-VARIANTS-DONE 1" in out
    lines = JOB_FILE.read_text().splitlines()
    start = next(k for k, x in enumerate(lines) if x.startswith("void_stop() "))
    fn = "\n".join(lines[start:start + 4])
    die = next(x for x in lines if x.startswith("die() "))
    for code_, want in (("3", 1), ("0", 0)):
        r = subprocess.run(["bash", "-c", f'done_line() {{ echo "DONE $1"; }}\n{die}\npython() {{ return {code_}; }}\n{fn}\nvoid_stop k\necho after'],
                           capture_output=True, text=True)
        assert r.returncode == want and (("ALERT w5 verdict VOID" in r.stdout) == (want == 1)) and (("after" in r.stdout) == (want == 0))


def test_the_verdict_script_alerts_and_exits_2_on_void(draws_inputs, tmp_path, capped, monkeypatch, capsys):
    vv, reports, shards, checks = draws_inputs
    store = capped["store"]
    for k in DRAWS_T:
        for arm, rep_ in reports[k].items():
            r = json.loads(json.dumps(rep_))
            if (k, arm) == (10, "v2"):
                r["forms"]["blank"]["hypotheses"][0] += " other"           # another environment
            store.put(vv.report_key(k, arm, "z"), json.dumps(r).encode())
            for s_, sh in enumerate(shards[k][arm]):
                store.put(f"z/draw{k}-{arm}-r10-shard{s_}.json", json.dumps(sh).encode())
    for pod, c in checks.items():
        store.put(vv.check_key(pod, "z"), json.dumps(c).encode())
    argv = ["--prefix", "z", "--draws", "9-11", "--declared", "abc", "--bootstrap", "20",
            "--store", f"dir:{capped['tmp'] / 'store'}", "--output-key", "z/verdict.json"]
    assert vv.main(argv) == 2
    assert "ALERT w5 verdict VOID" in capsys.readouterr().out
    assert json.loads(store.get("z/verdict.json"))["void"] is True


# ---- the span read in the run ----------------------------------------------------------------------------------------------------

def test_the_span_read_is_the_span_scripts_own_clip_read(capped):
    import wrist_by_signer as wbs
    merged, (shard,) = capped["out"]["cap1.5"]
    renders = renders_of(capped, "cap1.5")
    for row in shard["clips"]:
        six = row["wrist_six"]
        assert set(six) == {"real", PREDICTED}
        key = f"round15-eval-{PREDICTED}:{row['clip']}"
        if key in renders:
            want = wbs.clip_row(renders[key]["state"])
            assert six[PREDICTED] == {rate: {side: want[rate][k] for side, k in ce.SPAN_SIDES.items()} for rate in ("raw", "3hz")}
    assert shard["settings"]["round20"]["wrist_span_read"] is True
    m = merged["wrist_six"][PREDICTED]
    vals = [r["wrist_six"][PREDICTED]["3hz"]["left"] for r in shard["clips"] if r["wrist_six"][PREDICTED]["3hz"]["left"] is not None]
    assert m["3hz"]["left"] == round(float(np.mean(vals)), 5) and m["3hz"]["left_clips"] == len(vals)


def test_the_span_read_is_off_by_default_and_needs_predicted_timing(tmp_path, stage2_store, capsys):  # noqa: F811
    _, sha, *_ = stage2_store
    from tests.test_round15_compose_eval import run_args
    assert ce.ROUND20_DEFAULTS["wrist_span_read"] is False
    with pytest.raises(SystemExit):
        ce.main(run_args(tmp_path, sha, "--wrist-span-read", "--output-file", str(tmp_path / "x.json")))
    assert "give --predicted-duration" in capsys.readouterr().err
