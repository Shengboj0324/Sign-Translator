"""Guard W2's copy measure (signtranslator/eval/copy_share.py; reports/clean_retrain_s2_prep_bars.md PT2): adversarial
cases for the copy flag, per-corpus thresholds, one-clip entries, the exposure slope and the schedule rule."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.eval import copy_share as CS  # noqa: E402


def seq(seed, T=12, D=4, scale=1.):
    return np.random.default_rng(seed).normal(0, scale, (T, D))


def test_dtw_zero_for_identical_and_positive_otherwise():
    a = seq(1)
    d = CS.distances([a, a], [a, seq(2)])
    assert d[0] == 0. and d[1] > 0


def test_identical_sample_is_a_copy_and_a_far_one_is_not():
    clip = seq(3)
    thr = {"asllvd-text-v1": .05, "rit-text-r6": .05, "pooled": .05}
    refs = [("asllvd-text-v1", clip), ("asllvd-text-v1", seq(4))]
    flags, one = CS.copy_flags([clip.copy(), seq(99, scale=10.)], refs, thr)
    assert flags == [True, False] and one is False
    # nearly identical (tiny noise) still a copy; at exactly the threshold distance it is not (strictly nearer)
    near = clip + 1e-6
    assert CS.copy_flags([near], refs, thr)[0] == [True]
    d = float(CS.distances([near], [clip])[0])
    assert CS.copy_flags([near], refs, {**thr, "asllvd-text-v1": d})[0] == [False]


def test_each_clip_is_judged_by_its_own_corpus_threshold():
    a, b = seq(5), seq(6)
    sample = a + .3                       # moderately near a
    d = float(CS.distances([sample], [a])[0])
    refs = [("rit-text-r6", a), ("asllvd-text-v1", b)]
    # RIT threshold above d: copy; the same distance under a permissive ASLLVD threshold must not count for the RIT clip
    assert CS.copy_flags([sample], refs, {"rit-text-r6": d * 1.01, "asllvd-text-v1": 0., "pooled": 0.})[0] == [True]
    # the RIT clip just outside its own threshold is not rescued by a large ASLLVD threshold (b is far from the sample)
    db = float(CS.distances([sample], [b])[0])
    assert db > d
    assert CS.copy_flags([sample], refs, {"rit-text-r6": d * .99, "asllvd-text-v1": (d + db) / 2, "pooled": 9.})[0] == [False]
    assert CS.copy_flags([sample], refs, {"rit-text-r6": 0., "asllvd-text-v1": 0., "pooled": 1e9})[0] == [False]


def test_one_clip_entry_uses_the_pooled_threshold():
    a = seq(7)
    sample = a + .2
    d = float(CS.distances([sample], [a])[0])
    flags, one = CS.copy_flags([sample], [("asllvd-text-v1", a)], {"asllvd-text-v1": 0., "rit-text-r6": 0.,
                                                                     "pooled": d * 1.01})
    assert one is True and flags == [True]
    with pytest.raises(ValueError):
        CS.copy_flags([sample], [], {"pooled": 1.})


def test_thresholds_are_per_corpus_fifth_percentiles_and_pooled():
    loo = {"asllvd-text-v1": list(np.arange(100.)), "rit-text-r6": list(np.arange(100., 200.))}
    thr = CS.thresholds(loo)
    assert thr["asllvd-text-v1"] == pytest.approx(np.percentile(np.arange(100.), 5))
    assert thr["rit-text-r6"] == pytest.approx(np.percentile(np.arange(100., 200.), 5))
    assert thr["pooled"] == pytest.approx(np.percentile(np.arange(200.), 5))
    with pytest.raises(ValueError):
        CS.thresholds({"asllvd-text-v1": []})


def test_loo_distances_use_the_round_trip_against_other_clips_only():
    a, b, c = seq(10), seq(11), seq(12)
    rows = {"asllvd-text-v1": [("x", a, a), ("x", b, b), ("y", c, c)]}          # round trip = real
    loo = CS.loo_distances(rows)
    # single-clip entry y gives no distance; x's clips each find the other (never themselves: that would be 0)
    assert len(loo["asllvd-text-v1"]) == 2 and min(loo["asllvd-text-v1"]) > 0
    # a clip of another corpus is not a same-entry neighbour
    rows2 = {"asllvd-text-v1": [("x", a, a)], "rit-text-r6": [("x", a, a)]}
    assert CS.loo_distances(rows2) == {"asllvd-text-v1": [], "rit-text-r6": []}


def read_of(slope_per_view, noise=0., entries=60, views=(94.9, 169.5, 197.2), seed=0):
    rng = np.random.default_rng(seed)
    return {v: {f"e{k}": float(.1 + slope_per_view * v + rng.normal(0, noise)) for k in range(entries)} for v in views}


def test_slope_is_per_100_views_and_exact_without_noise():
    r = CS.slope_read(read_of(.0001), n=200)
    assert r["slope_per_100_views"] == pytest.approx(.01)
    assert all(v == pytest.approx(.01) for v in r["leave_one_checkpoint_out"].values())
    assert CS.schedule(r) == "recipe-matched"


def test_schedule_boundary_at_exactly_plus_0_02():
    exact = dict(bound_97_5=.02, leave_one_checkpoint_out={"a": .02, "b": .02, "c": .02})
    assert CS.schedule(exact) == "recipe-matched"
    above = dict(exact, bound_97_5=.02 + 1e-9)
    assert CS.schedule(above) == "epoch-matched"
    loo_above = dict(exact, leave_one_checkpoint_out={"a": .02, "b": .0200001, "c": -1.})
    assert CS.schedule(loo_above) == "epoch-matched"


def test_unstable_fit_goes_epoch_matched_even_with_a_small_bound():
    # a negative overall slope, but the first two checkpoints alone rise steeply: 0.20, 0.30, 0.10
    views = (94.9, 169.5, 197.2)
    shares = {v: {f"e{k}": s for k in range(50)} for v, s in zip(views, (.20, .30, .10))}
    r = CS.slope_read(shares, n=200)
    assert r["slope_per_100_views"] < .02
    assert max(r["leave_one_checkpoint_out"].values()) > .02
    assert CS.schedule(r) == "epoch-matched"


def test_growing_copying_goes_epoch_matched():
    r = CS.slope_read(read_of(.0005, noise=.01), n=500)       # +0.05 per 100 views
    assert r["bound_97_5"] > .02 and CS.schedule(r) == "epoch-matched"


def test_slope_read_uses_entries_every_checkpoint_has_and_needs_three():
    shares = read_of(0.)
    shares[94.9]["extra"] = 1.
    assert CS.slope_read(shares, n=50)["entries"] == 60
    with pytest.raises(ValueError):
        CS.slope_read({1.: {"a": 0.}, 2.: {"a": 0.}}, n=10)


def test_bootstrap_mean_interval_contains_the_mean():
    b = CS.bootstrap_mean([0., 1., 0., 1., .5], n=500)
    assert b["lo"] <= b["mean"] <= b["hi"] and b["entries"] == 5


class _C:
    def __init__(self, values, valid):
        self.values, self.valid = np.asarray(values, float), np.asarray(valid, bool)


class _S:
    def __init__(self, T, face=None, blink=None):
        self.timestamps = np.arange(T) / 24.
        self.channels = {}
        if face is not None:
            self.channels["face"] = face
        if blink is not None:
            self.channels["blink"] = blink


def test_nonmanual_face_velocity_and_blink_events():
    T = 48
    face = np.zeros((T, 2)); face[:, 0] = np.arange(T) / 24.          # 1 unit per second on one of two dims
    blink = np.zeros((T, 1)); blink[10:12] = 1.; blink[30:31] = .6    # two upward crossings of 0.5
    s = _S(T, _C(face, np.ones(T)), _C(blink, np.ones((T, 1))))
    out = CS.nonmanual(s)
    assert out["face_velocity_rms"] == pytest.approx(np.sqrt(.5))
    assert out["blink_events_per_s"] == pytest.approx(2 / 2.)
    # a crossing over an invalid frame does not count
    valid = np.ones((T, 1)); valid[10] = 0
    assert CS.nonmanual(_S(T, None, _C(blink, valid)))["blink_events_per_s"] == pytest.approx(1 / 2.)
    assert CS.nonmanual(_S(T))["face_velocity_rms"] is None


def test_nonmanual_resamples_a_30_fps_state_before_measuring(monkeypatch):
    T = 60                                           # 2 s at 30 fps
    face = np.zeros((T, 2)); face[:, 0] = np.arange(T) / 30.
    s = _S(T, _C(face, np.ones(T)))
    s.timestamps = np.arange(T) / 30.
    seen = []
    monkeypatch.setattr(CS, "at_24", lambda state: seen.append(state) or _S(48, _C(np.zeros((48, 2)), np.ones(48))))
    out = CS.nonmanual(s)
    assert seen == [s] and out["seconds"] == pytest.approx(2.) and out["face_velocity_rms"] == 0.
