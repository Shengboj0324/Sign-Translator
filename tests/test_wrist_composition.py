"""Wrist composition research changes (signtranslator.generation.wrist_composition, opt-in): the weak-hand hold changes only the
left arm and fingers, only on one-handed runs and the joins that touch them, holds them still, and leaves a sentence with no
one-handed sign unchanged; the travel trim nests its windows and keeps margin frames near the sign; phrase-final lengthening adds
frames to the last sign only."""
from dataclasses import replace

import numpy as np
import pytest

from signtranslator.generation import compositional as comp
from signtranslator.generation import wrist_composition as wc
from tests.test_transition_model import random_state


def _still_torso(state, ref):
    """``state`` with ``ref``'s first-frame Pelvis and Chest on every frame (the wrist then moves only with the arm)."""
    body = state.channels["body"]
    labels = list(body.labels)
    v = body.values.copy()
    for j in ("Pelvis", "Chest"):
        v[:, labels.index(j)] = ref.channels["body"].values[0, labels.index(j)]
    return replace(state, channels=dict(state.channels, body=replace(body, values=v)))


def _sentence(n_words=4, core=6, gap=3, seed=0, still_torso=False):
    clips = [random_state(core + 4, seed=seed + k) for k in range(n_words)]
    if still_torso:
        clips = [_still_torso(c, clips[0]) for c in clips]
    pieces = [dict(state=c, lo=2, hi=core + 1) for c in clips]
    parts = comp.parts_from_pieces(pieces)
    plan = dict(cores=[core] * n_words, gaps=[gap] * (n_words - 1), lead=0, trail=0,
                frames=core * n_words + gap * (n_words - 1))
    return comp.render(parts, plan), plan


def _left_cols(state):
    labels = list(state.channels["body"].labels)
    return [labels.index(j) for j in wc.LEFT_ARM]


def test_no_one_handed_sign_is_identity():
    s, plan = _sentence()
    assert wc.weak_hand_hold(s, plan, [False] * 4) is s


def test_hold_changes_only_left_arm_and_fingers_on_runs_and_their_joins():
    s, plan = _sentence(n_words=5)
    flags = [False, True, True, False, False]
    h = wc.weak_hand_hold(s, plan, flags)
    spans = wc.core_spans(plan)
    cols = _left_cols(s)
    other = [k for k in range(s.channels["body"].values.shape[1]) if k not in cols]
    for name, c in s.channels.items():
        if name not in ("body", "left_hand"):
            assert h.channels[name] is c
    np.testing.assert_array_equal(h.channels["body"].values[:, other], s.channels["body"].values[:, other])
    run = slice(spans[1][0], spans[2][1] + 1)
    held = h.channels["body"].values[run][:, cols]
    assert np.allclose(held, held[0][None])                                 # still over the run, joins inside included
    np.testing.assert_allclose(held[0], s.channels["body"].values[spans[0][1]][cols])     # perseveration of sign 0's last pose
    fingers = h.channels["left_hand"].values[run]
    assert np.allclose(fingers, fingers[0][None])
    # untouched: sign 0, the join between signs 3 and 4, and sign 4
    for k in (0, 3, 4):
        a, b = spans[k]
        np.testing.assert_array_equal(h.channels["body"].values[a:b + 1], s.channels["body"].values[a:b + 1])
    g = slice(spans[3][1] + 1, spans[4][0])
    np.testing.assert_array_equal(h.channels["body"].values[g], s.channels["body"].values[g])


def test_hold_lowers_left_wrist_path_and_keeps_right():
    s, plan = _sentence(n_words=5, seed=4, still_torso=True)
    h = wc.weak_hand_hold(s, plan, [False, True, True, True, False])
    spans = wc.core_spans(plan)
    w1, _ = wc.clip_wrists(h)
    run = w1[spans[1][0]:spans[3][1] + 1, 0]
    assert np.allclose(run, run[0][None])                                    # the left wrist stands still over the run
    w0, ok0 = wc.clip_wrists(s)
    w1, ok1 = wc.clip_wrists(h)
    path = lambda w: np.linalg.norm(np.diff(w, axis=0), axis=-1).sum(0)   # noqa: E731
    p0, p1 = path(w0), path(w1)
    assert p1[0] < p0[0]
    np.testing.assert_allclose(p1[1], p0[1], atol=1e-9)


def test_all_one_handed_uses_a_frame_of_the_run():
    s, plan = _sentence(n_words=3)
    h = wc.weak_hand_hold(s, plan, [True, True, True])
    cols = _left_cols(s)
    held = h.channels["body"].values[:, cols]
    assert np.allclose(held, held[0][None])
    assert any(np.allclose(held[0], s.channels["body"].values[t][cols]) for t in range(len(s.timestamps)))


def test_travel_trim_nests_and_keeps_near_frames():
    T = 20
    w = np.zeros((T, 2, 2))
    w[:5, :, 1] = -np.linspace(1., .2, 5)[:, None]          # approach from below, ending .2 below the sign start
    w[5:8, :, 1] = -np.array([.04, .02, 0.])[:, None]          # close to the sign start
    w[8:15, :, 0] = np.linspace(0, .5, 7)[:, None]            # the sign
    w[15:, :, 0] = .5
    w[15:, :, 1] = -np.linspace(.03, .9, 5)[:, None]          # return to rest
    ok = np.ones((T, 2), bool)
    lo, hi = wc.travel_trim_window(w, ok, 2, 18, 7, 14, tau=.1)
    assert (lo, hi) == (5, 15)
    assert wc.travel_trim_window(w, ok, 2, 18, 7, 14, tau=10.) == (2, 18)
    assert wc.travel_trim_window(w, ok, 2, 18, 7, 14, tau=0.) == (7, 14)
    with pytest.raises(ValueError):
        wc.travel_trim_window(w, ok, 8, 18, 7, 14, tau=.1)


def test_final_lengthening_adds_to_the_last_sign_only():
    plan = dict(cores=[6, 9, 12], gaps=[3, 4], lead=0, trail=0, frames=34)
    out = wc.final_lengthening(plan, 1.5)
    assert out["cores"] == [6, 9, 18] and out["gaps"] == [3, 4] and out["frames"] == 40
    assert wc.final_lengthening(plan, 1.0)["cores"] == plan["cores"]
    with pytest.raises(ValueError):
        wc.final_lengthening(plan, .9)
    s, p = _sentence(n_words=3)
    parts = comp.parts_from_pieces([dict(state=random_state(10, seed=k), lo=2, hi=7) for k in range(3)])
    st = comp.render(parts, wc.final_lengthening(p, 1.67))
    assert len(st.timestamps) == wc.final_lengthening(p, 1.67)["frames"]


def test_one_handed_runs():
    assert wc.one_handed_runs([True, True, False, True, False, False, True]) == [(0, 1), (3, 3), (6, 6)]
    assert wc.one_handed_runs([]) == []


def test_medoid_source_and_partial_strength():
    s, plan = _sentence(n_words=5, seed=2, still_torso=True)
    flags = [False, True, True, False, False]
    spans = wc.core_spans(plan)
    cols = _left_cols(s)
    run = slice(spans[1][0], spans[2][1] + 1)
    m = wc.weak_hand_hold(s, plan, flags, source="medoid")
    held = m.channels["body"].values[run][:, cols]
    assert np.allclose(held, held[0][None])
    assert any(np.allclose(held[0], s.channels["body"].values[t][cols]) for t in range(run.start, run.stop))
    half = wc.weak_hand_hold(s, plan, flags, strength=.5)
    w0, _ = wc.clip_wrists(s)
    wf, _ = wc.clip_wrists(wc.weak_hand_hold(s, plan, flags))
    wh, _ = wc.clip_wrists(half)
    path = lambda w: np.linalg.norm(np.diff(w[run, 0], axis=0), axis=-1).sum()   # noqa: E731
    assert path(wf) < path(wh) < path(w0)
    with pytest.raises(ValueError):
        wc.weak_hand_hold(s, plan, flags, strength=0.)
    with pytest.raises(ValueError):
        wc.weak_hand_hold(s, plan, flags, source="rest")


def test_final_hold_appends_still_frames():
    s, plan = _sentence(n_words=3)
    h = wc.final_hold(s, 5)
    T = len(s.timestamps)
    assert len(h.timestamps) == T + 5
    for name, c in s.channels.items():
        np.testing.assert_array_equal(h.channels[name].values[:T], c.values)
        assert np.allclose(h.channels[name].values[T:], c.values[-1][None])
    assert wc.final_hold(s, 0) is s


# ---- review fixes: nesting clamp (N1), one trim helper (N9), per-hand freeze, distance joins, variant key (B2) ------------------

def test_nested_windows_clamps_a_window_that_does_not_nest():
    assert wc.nested_windows(5, 20, 3, 22) == (5, 20)
    assert wc.nested_windows(5, 20, 8, 12) == (8, 12)
    assert wc.nested_windows(5, 20, 25, 30) == (20, 20)
    assert wc.nested_windows(5, 20, 9, 7) == (9, 9)
    with pytest.raises(ValueError):
        wc.nested_windows(5, 4, 5, 5)


def test_trim_pieces_equals_the_window_walk_and_never_raises_on_floored_windows():
    clips = {f"w{k}": random_state(20, seed=30 + k) for k in range(3)}
    words = list(clips)
    segs = [dict(lo=2, hi=17), dict(lo=1, hi=18), dict(lo=3, hi=16)]
    cores0 = lambda w, c: dict(lo=5, hi=13)                                       # noqa: E731
    pieces, cut = wc.trim_pieces(words, clips, segs, cores0, .2)
    for w, s, p in zip(words, segs, pieces):
        cw, cok = wc.clip_wrists(clips[w])
        assert (p["lo"], p["hi"]) == wc.travel_trim_window(cw, cok, s["lo"], s["hi"], 5, 13, .2)
        assert p["state"] is clips[w]
    assert cut == sum((p["lo"] - s["lo"]) + (s["hi"] - p["hi"]) for s, p in zip(segs, pieces))
    floored = lambda w, c: dict(lo=0, hi=19)                                      # noqa: E731  (wider than the 0.1 window: N1)
    pieces, cut = wc.trim_pieces(words, clips, segs, floored, .2)
    assert cut == 0 and all((p["lo"], p["hi"]) == (s["lo"], s["hi"]) for s, p in zip(segs, pieces))
    asym, _ = wc.trim_pieces(words, clips, segs, cores0, .1, tau_trail=.3)
    for w, s, p in zip(words, segs, asym):
        a, _ = wc.trim_window(clips[w], s["lo"], s["hi"], 5, 13, .1)
        _, b = wc.trim_window(clips[w], s["lo"], s["hi"], 5, 13, .3)
        assert (p["lo"], p["hi"]) == (a, b)


def test_freeze_margin_holds_one_arm_only_and_keeps_frames():
    clip = random_state(20, seed=41)
    labels = list(clip.channels["body"].labels)
    left = [labels.index(j) for j in wc.SIDE_ARM["left"]]
    right = [labels.index(j) for j in wc.SIDE_ARM["right"]]
    out = wc.freeze_margin_clip(clip, 2, 17, 6, 12, {"left": 0.})
    assert len(out.timestamps) == len(clip.timestamps)
    v0, v1 = clip.channels["body"].values, out.channels["body"].values
    np.testing.assert_array_equal(v1[:, right], v0[:, right])                    # the other arm untouched
    np.testing.assert_array_equal(v1[6:13], v0[6:13])                            # the sign untouched
    assert np.allclose(v1[2:6][:, left], v0[6][left][None])                      # lead margin held at the sign's first pose
    assert np.allclose(v1[13:18][:, left], v0[12][left][None])                   # trail margin held at its last pose
    np.testing.assert_array_equal(v1[:2], v0[:2])                                # outside the window untouched
    assert np.allclose(out.channels["left_hand"].values[2:6], clip.channels["left_hand"].values[6][None])
    assert out.channels["right_hand"] is clip.channels["right_hand"]
    assert wc.freeze_margin_clip(clip, 2, 17, 6, 12, {}) is clip


def test_distance_joins_cap_join_speed_and_keep_cores():
    s, plan = _sentence(n_words=4, seed=5)
    out = wc.distance_joins(plan, s, v=.5)
    assert out["cores"] == plan["cores"] and all(g1 >= g0 for g0, g1 in zip(plan["gaps"], out["gaps"]))
    assert out["frames"] == sum(out["cores"]) + sum(out["gaps"])
    w, ok = wc.clip_wrists(s)
    spans = wc.core_spans(plan)
    for k, g in enumerate(out["gaps"]):
        d = np.max(np.linalg.norm(w[spans[k + 1][0]] - w[spans[k][1]], axis=-1))
        assert d * 24 / (g + 1) <= .5 + 1e-9 or g == plan["gaps"][k]
        if g > plan["gaps"][k]:
            assert d * 24 / g > .5                                                # the fewest frames that keep the join at v
    assert wc.distance_joins(plan, s, v=1e6)["gaps"] == plan["gaps"]
    with pytest.raises(ValueError):
        wc.distance_joins(plan, s, v=0)


def test_variant_key_separates_a_trimmed_arm_from_the_base():
    base = wc.variant_key(["a", "b"], [None, None], 40, None)
    assert base == wc.variant_key(["a", "b"], [None, None], 40, {})
    trim = wc.variant_key(["a", "b"], [None, None], 40, {"trim": .2})
    assert trim != base and trim != wc.variant_key(["a", "b"], [None, None], 40, {"trim": .15})
    s, plan = _sentence(n_words=3, seed=6)
    assert wc.state_digest(s) == wc.state_digest(s)
    assert wc.state_digest(wc.final_hold(s, 1)) != wc.state_digest(s)


def test_final_lengthening_updates_scale():
    plan = dict(cores=[6, 9, 12], gaps=[3, 4], lead=0, trail=0, frames=34, body_planned=40., scale=.85)
    out = wc.final_lengthening(plan, 1.5)
    assert out["scale"] == round(40 / 40., 4)


def test_freeze_judges_each_side_on_its_own_wrist():
    """A still left arm (torso still too) beside a moving right arm: the left freeze must find every left margin frame near and
    change nothing; judged on both wrists, the moving right hand would make it freeze."""
    clip = random_state(20, seed=43)
    clip = _still_torso(clip, clip)
    labels = list(clip.channels["body"].labels)
    body = clip.channels["body"].values.copy()
    for j in wc.SIDE_ARM["left"]:
        body[:, labels.index(j)] = body[0, labels.index(j)]
    clip = replace(clip, channels=dict(clip.channels, body=replace(clip.channels["body"], values=body)))
    w, ok = wc.clip_wrists(clip)
    assert np.allclose(w[:, 0], w[0, 0]) and not np.allclose(w[:, 1], w[0, 1])
    assert wc.freeze_margin_clip(clip, 2, 17, 6, 12, {"left": 1e-6}) is clip


def test_frozen_margin_frames_counts_what_the_freeze_holds():
    clip = random_state(20, seed=44)
    assert wc.frozen_margin_frames(clip, 2, 17, 6, 12, {"left": 0.}) == (6 - 2) + (17 - 12)
    assert wc.frozen_margin_frames(clip, 2, 17, 6, 12, {"left": 1e6}) == 0
    assert wc.frozen_margin_frames(clip, 2, 17, 6, 12, {}) == 0
    n = wc.frozen_margin_frames(clip, 2, 17, 6, 12, {"left": .1})
    out = wc.freeze_margin_clip(clip, 2, 17, 6, 12, {"left": .1})
    assert (n == 0) == (out is clip)
