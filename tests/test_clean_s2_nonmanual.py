"""Guard N's measures (signtranslator/eval/nonmanual_activity.py): face velocity RMS, blink events, entry means and
the C/W ratio interval, with adversarial edge cases (reports/clean_retrain_s2_prep_bars.md PT8)."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]

from signtranslator.eval import nonmanual_activity as N  # noqa: E402


def eyes(x, valid=None):
    x = np.asarray(x, float)
    v = np.stack([x, x], 1)[..., None]
    return v, (np.ones((len(x), 2), bool) if valid is None else valid)


@pytest.mark.parametrize("x,events", [
    ([0., .6, 0., .6], 2),
    ([.5, .5, .5], 0),                  # starting at the threshold is not a crossing
    ([.49, .5], 1),                     # reaching exactly 0.5 from below is one
    ([.6, .4, .6, .4, .6], 2),
    ([.9, .9, .9], 0),                  # already closed at the start: no upward crossing
    ([.1], 0), ([], 0),
    ([.4, .5, .4, .5], 2),
])
def test_blink_up_crossings(x, events):
    v, ok = eyes(x)
    assert N.blink_events(v, ok) == events


def test_blink_uses_the_two_eye_mean_and_both_valid_frames():
    v = np.array([[0., 0.], [1., 0.], [1., 1.]])[..., None]           # mean 0, .5, 1: one crossing at t=1
    assert N.blink_events(v, np.ones((3, 2), bool)) == 1
    one_eye = np.array([[0., 0.], [.9, .0]])[..., None]                 # a wink to .45 mean: no event
    assert N.blink_events(one_eye, np.ones((2, 2), bool)) == 0
    v, ok = eyes([0., .6, 0., .6])
    ok[1, 0] = False                                                    # an eye missing at t=1 breaks both pairs around it
    assert N.blink_events(v, ok) == 1
    ok[:] = False
    assert N.blink_events(v, ok) == 0 and N.blink_rate(v, ok, 24.) == 0.
    with pytest.raises(ValueError):
        N.blink_events(np.zeros((4, 3, 1)), np.ones((4, 3), bool))       # not two eyes


def test_blink_rate_per_second_of_clip():
    v, ok = eyes([0., .6] * 24)                                          # 48 frames = 2 s, 24 events
    assert N.blink_rate(v, ok, 24.) == pytest.approx(12.)
    assert N.blink_rate(np.zeros((0, 2, 1)), np.zeros((0, 2), bool), 24.) is None


def test_face_velocity_rms_known_value_and_validity():
    T, D = 5, 52
    v = np.zeros((T, D, 1)); v[:, 0, 0] = np.arange(T) * .1            # one blendshape moving .1 per frame
    ok = np.ones((T, D), bool)
    expected = np.sqrt((2.4 ** 2) / D)                                  # 2.4 units/s on 1 of 52 elements
    assert N.face_velocity_rms(v, ok, 24.) == pytest.approx(expected)
    ok2 = ok.copy(); ok2[2, 0] = False                                  # drops steps 1->2 and 2->3 of that element only
    assert N.face_velocity_rms(v, ok2, 24.) == pytest.approx(np.sqrt(2 * 2.4 ** 2 / (4 * D - 2)))
    v_bad = v.copy(); v_bad[2, 0, 0] = 1e9                               # a wild value on an invalid frame is never read
    assert N.face_velocity_rms(v_bad, ok2, 24.) == pytest.approx(N.face_velocity_rms(v, ok2, 24.))
    assert N.face_velocity_rms(v[:1], ok[:1], 24.) is None
    assert N.face_velocity_rms(v, np.zeros_like(ok), 24.) is None
    v_nan = v.copy(); v_nan[1, 3, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        N.face_velocity_rms(v_nan, ok, 24.)
    with pytest.raises(ValueError, match="does not match"):
        N.face_velocity_rms(v, ok[:, :10], 24.)


def test_entry_means_skip_none_and_refuse_non_finite():
    m = N.entry_means([("a", 1.), ("a", 3.), ("b", None), ("c", 2.)])
    assert m == {"a": 2., "c": 2.}
    with pytest.raises(ValueError):
        N.entry_means([("a", float("inf"))])


def test_ratio_interval_identity_and_shift():
    rng = np.random.default_rng(0)
    w = {f"e{k}": float(v) for k, v in enumerate(rng.gamma(2., 1., size=400))}
    same = N.ratio_interval(w, w)
    assert same["ratio"] == pytest.approx(1.) and same["lo"] == pytest.approx(1.) and same["hi"] == pytest.approx(1.)
    c = {e: 1.3 * v for e, v in w.items()}
    up = N.ratio_interval(c, w)
    assert up["ratio"] == pytest.approx(1.3) and N.deviation(up) == pytest.approx(1.3)
    assert not N.inside(up, 1.25) and N.inside(up, 1.31)
    down = N.ratio_interval({e: v / 1.3 for e, v in w.items()}, w)
    assert N.deviation(down) == pytest.approx(1.3) and not N.inside(down, 1.25)


def test_ratio_interval_is_paired_and_uses_shared_entries_only():
    w = {"a": 1., "b": 10., "c": 100.}
    c = {"a": 1., "b": 10., "c": 100., "zzz": 1e6}                      # an entry only C has is ignored
    r = N.ratio_interval(c, w)
    assert r["entries"] == 3 and r["lo"] == pytest.approx(1.) and r["hi"] == pytest.approx(1.)   # paired: no spread
    with pytest.raises(ValueError):
        N.ratio_interval({"a": 1.}, {"a": 1.})


def test_zero_rates_do_not_pass_silently():
    zero = N.ratio_interval({"a": 0., "b": 0.}, {"a": 0., "b": 0.})
    assert zero["ratio"] is None and N.deviation(zero) == float("inf") and not N.inside(zero, 1.4)
    some = N.ratio_interval({"a": 1., "b": 0., "c": 0.}, {"a": 0., "b": 1., "c": 0.}, resamples=2000)
    assert some["zero_denominator_resamples"] > 0 and N.deviation(some) == float("inf")


def test_state_activity_override_masks():
    from signtranslator.data.multichannel import MultichannelMotion  # noqa: F401  (the real type is used by the scripts)

    class Ch:
        def __init__(self, values, valid):
            self.values, self.valid = values, valid

    class St:
        pass
    s = St()
    v, ok = eyes([0., .6, 0., .6])
    face = np.zeros((4, 52, 1)); face[:, 0, 0] = [0, 1, 0, 1]
    s.channels = dict(face=Ch(face, np.ones((4, 52), bool)), blink=Ch(v, ok))
    full = N.state_activity(s, 24.)
    assert full["blink_rate"] == pytest.approx(2 / (4 / 24))
    none = N.state_activity(s, 24., face_valid=np.zeros((4, 52), bool), blink_valid=np.zeros((4, 2), bool))
    assert none["face_rms"] is None and none["blink_rate"] == 0.


# ---- PT8's limit and power (scripts/clean_s2_pt8.py) ------------------------------------------------------------------

def _pt8():
    import importlib.util
    spec = importlib.util.spec_from_file_location("clean_s2_pt8", ROOT / "scripts/clean_s2_pt8.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_limit_is_the_largest_outer_bound_capped_at_1_4():
    P = _pt8()
    iv = {"i": {"face_rms": dict(lo=.9, hi=1.1), "blink_rate": dict(lo=.8, hi=1.05)},
          "ii": {"face_rms": dict(lo=1.0, hi=1.2), "blink_rate": dict(lo=.95, hi=1.0)}}
    lim = P.limit_from(iv)
    assert lim["largest"] == pytest.approx(1.25) and lim["L0"] == pytest.approx(1.25)   # 1/0.8 beats 1.2
    iv["ii"]["face_rms"]["hi"] = 3.
    assert P.limit_from(iv)["L0"] == 1.4
    iv["ii"]["blink_rate"] = dict(lo=None, hi=None)
    assert P.limit_from(iv)["largest"] == float("inf") and P.limit_from(iv)["L0"] == 1.4


def test_decide_limit_raises_to_the_smallest_passing_value_and_fails_above_the_cap():
    P = _pt8()
    worst = np.linspace(1.0, 1.2, 1001)                     # P(worst <= L) = (L - 1) / 0.2
    d = P.decide_limit(worst, 1.19)
    assert d["passes"] and not d["raised"] and d["power"] >= .9
    d = P.decide_limit(worst, 1.05)
    assert d["passes"] and d["raised"] and d["L"] == pytest.approx(1.18, abs=.0011) and d["power"] >= .9
    d = P.decide_limit(np.full(100, 1.5), 1.05)
    assert not d["passes"] and d["L"] is None and d["power_at_cap"] == 0.


def test_power_simulation_under_c_equals_w_is_tight_for_low_noise_and_loose_for_rare_blinks():
    P = _pt8()
    rng = np.random.default_rng(1)
    calm = {f"e{k}": np.column_stack([rng.normal(1., .05, 16), rng.normal(.5, .05, 16)]) for k in range(100)}
    w = P.simulate_power(calm, sims=40, inner=400)
    assert np.all(w < 1.05)
    rare = {f"e{k}": np.column_stack([rng.normal(1., .05, 16), (rng.random(16) < .02) * 1.]) for k in range(100)}
    assert np.median(P.simulate_power(rare, sims=40, inner=400)) > np.median(w)


def test_w14b_sample_loader_reads_pt2s_format_and_drops_missing(tmp_path):
    import json
    P = _pt8()
    f = tmp_path / "nm.json"
    f.write_text(json.dumps({"tutor": [{"face_velocity_rms": .7, "blink_events_per_s": .5, "seconds": 2.},
                                       {"face_velocity_rms": None, "blink_events_per_s": 1., "seconds": 2.}],
                             "belt": [{"face_velocity_rms": .8, "blink_events_per_s": 0., "seconds": 1.}]}))
    got = P.load_w14b_samples(str(f))
    assert list(got) == ["belt", "tutor"] and got["tutor"].tolist() == [[.7, .5]] and got["belt"].shape == (1, 2)


def test_guard_n_has_one_blink_definition_the_two_eye_mean():
    """Guard N is implemented once (nonmanual_activity); the per-eye variant is gone from copy_share and PT8, and PT2's
    writer delegates here. A wink (one eye crosses, the mean .45 does not) is not a blink; both eyes closing is one."""
    from signtranslator.eval import copy_share as CS
    P = _pt8()
    assert not hasattr(CS, "nonmanual") and not hasattr(P, "per_eye_blink_rate")
    wink = np.array([[0., 0.], [.9, 0.]])[..., None]
    ok = np.ones((2, 2), bool)
    assert N.blink_rate(wink, ok, 24.) == 0.
    both = np.array([[0., 0.], [.9, .9]])[..., None]
    assert N.blink_events(both, ok) == 1
    src = (ROOT / "scripts/clean_s2_pt2.py").read_text()
    assert "N.state_activity" in src and "CS.nonmanual" not in src
