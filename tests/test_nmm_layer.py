"""The non-manual marker layer (signtranslator/grammar/nmm_layer.py, reports/nmm_layer.md): English triggers and scope,
scope to plan words and frames, the drawn kinematics against the How2Sign train measurement (reports/nmm_kinematics.json),
the clock, marks and manual channels untouched, no jitter added, the renderer's fixed face baseline, v1's input unchanged,
and source mutants of the triggers and scope that the golden tables must kill."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest
import torch

from signtranslator.generation.compositional import normalise, selection_details
from signtranslator.grammar import nmm_layer as nl
from signtranslator.pose.multichannel import CHANNELS, MotionChannel, MultichannelMotion

ROOT = Path(__file__).resolve().parents[1]
MEASURED = json.loads((ROOT / "reports" / "nmm_kinematics.json").read_text())

# ---- golden tables (fixed by hand from the rules in the module docstring) ---------------------------------------------

GOLDEN = [
    ("I don't like coffee.", [("negation", 1, 3)]),
    ("I don't like coffee, but I love tea.", [("negation", 1, 3)]),
    ("I don't smoke and I don't drink.", [("negation", 1, 2), ("negation", 5, 6)]),
    ("I don't like cats and dogs.", [("negation", 1, 5)]),
    ("Nobody came to the party.", [("negation", 0, 4)]),
    ("She never eats meat because she is vegan.", [("negation", 1, 3)]),
    ("We can't go there today.", [("negation", 1, 4)]),
    ("It won't work.", [("negation", 1, 2)]),
    ("There is no milk left.", [("negation", 2, 4)]),
    ("None of them came.", [("negation", 0, 3)]),
    ("He has nothing to say.", [("negation", 2, 4)]),
    ("He is not here.", [("negation", 2, 3)]),
    ("I cannot swim.", [("negation", 1, 2)]),
    ("No, I like coffee.", [("negation", 0, 0)]),
    ("Where can I buy a train ticket?", [("wh", 0, 6)]),
    ("What's your name?", [("wh", 0, 2)]),
    ("So what are the things that plants really needs?", [("wh", 0, 8)]),
    ("You did what?", [("wh", 0, 2)]),
    ("Do you know where it is?", [("yes_no", 0, 5)]),
    ("So do you know where it is?", [("yes_no", 0, 6)]),
    ("Can you help me?", [("yes_no", 0, 3)]),
    ("Okay?", [("yes_no", 0, 0)]),
    ("I like tea. Do you?", [("yes_no", 3, 4)]),
    ("Don't you like it?", [("yes_no", 0, 3)]),                # a negative polar question: brows, no headshake
    ("Isn't it nice?", [("yes_no", 0, 2)]),
    ("Doesn't that feel refreshing?", [("yes_no", 0, 3)]),
    ("You like it, don't you?", [("yes_no", 3, 4)]),           # a tag question: the tag alone, no headshake
    ("Don't you know where it is?", [("yes_no", 0, 5)]),       # an n't auxiliary opens a yes/no question
    ("What isn't working?", [("negation", 1, 2), ("wh", 0, 2)]),
    ("Why don't you come?", []),                               # suggestions: no marker
    ("Why don't you sit down?", []),
    ("So why don't we go?", []),
    ("Not only is it cheap, but…", []),                        # idioms
    ("Not only is it cheap, but it is good.", []),
    ("No problem.", []),
    ("No worries, it's fine.", []),
    ("Never mind.", []),
    ("I can't wait!", []),
    ("I can't wait to see you.", []),
    ("I can't wait for the bus any longer.", [("negation", 1, 7)]),
    ("Is it OK?!", [("yes_no", 0, 2)]),                         # a question whatever else ends it
    ("Is it OK!?", [("yes_no", 0, 2)]),
    ("Really?. Fine.", [("yes_no", 0, 0)]),
    ("Nobody's perfect.", [("negation", 0, 1)]),
    ("Nothing's left.", [("negation", 0, 1)]),
    ("I'm not sure, are you?", [("negation", 1, 2), ("yes_no", 3, 4)]),
    ("I don't have nothing.", [("negation", 1, 3)]),            # a second trigger at the scope's end joins it
    ("It?s a nice knot.", []),                      # How2Sign's encoding of an apostrophe: no question
    ("Use 3,000 grams of flour.", []),
    ("I know nothingness is a word.", []),          # "nothingness", "know": not triggers
    ("Thank you for helping me today.", []),
]


def scopes_of(module, text):
    return [(s.marker, s.lo, s.hi) for s in module.english_scopes(text)]


def golden_misses(module) -> int:
    return sum(sorted(scopes_of(module, t)) != sorted(want) for t, want in GOLDEN)


@pytest.mark.parametrize("text,want", GOLDEN)
def test_trigger_parsing_and_scope(text, want):
    assert sorted(scopes_of(nl, text)) == sorted(want)


@pytest.mark.parametrize("trigger", ["not", "never", "no", "none", "nothing", "nobody", "can't", "won't", "don't",
                                     "isn't", "doesn't", "cannot", "can’t"])
def test_every_trigger_starts_a_negation(trigger):
    s = nl.english_scopes(f"They {trigger} walk home.")
    assert [x.marker for x in s] == ["negation"] and (s[0].lo, s[0].hi) == (1, 3)


def test_tokens_are_the_selections_tokens():
    texts = [t for t, _ in GOLDEN] + ["It’s a 3-way split—really!", "Make believe you have a jump rope.\"", "  ", ""]
    for t in texts:
        assert [x.text for x in nl.tokenize(t)] == normalise(t)


# ---- plan words -------------------------------------------------------------------------------------------------------

VOCAB = {w: .5 for w in ("like", "coffee", "love", "tea", "where", "can", "buy", "train", "ticket", "help", "you",
                         "not", "never", "eat", "meat", "go", "today", "okay", "milk")}


def plan_of(text, words=None):
    rows = selection_details(text, VOCAB)
    words = [r["entry"] for r in rows if r["kind"] in nl.KEPT] if words is None else words
    return rows, words


def test_scope_maps_to_plan_words():
    rows, words = plan_of("I don't like coffee, but I love tea.")
    assert words == ["like", "coffee", "love", "tea"]
    placed, unplaced = nl.plan_scopes("I don't like coffee, but I love tea.", rows, words)
    assert [(p.marker, p.words, p.placement) for p in placed] == [("negation", (0, 1), "scope")] and not unplaced
    rows, words = plan_of("She never eats meat.")                     # the trigger is a plan word: covered
    placed, _ = nl.plan_scopes("She never eats meat.", rows, words)
    assert words == ["never", "eat", "meat"] and placed[0].words == (0, 1, 2)
    rows, words = plan_of("Where can I buy a train ticket?")
    placed, _ = nl.plan_scopes("Where can I buy a train ticket?", rows, words)
    assert [(p.marker, p.words) for p in placed] == [("wh", (0, 1, 2, 3, 4))]


def test_negation_without_a_kept_word_takes_the_nearest_and_questions_without_one_are_not_drawn():
    rows, words = plan_of("No, I like coffee.")
    placed, _ = nl.plan_scopes("No, I like coffee.", rows, words)
    assert [(p.marker, p.words, p.placement) for p in placed] == [("negation", (0,), "nearest_after")]
    rows, words = plan_of("I like coffee, not.")
    placed, _ = nl.plan_scopes("I like coffee, not.", rows, words)
    assert words == ["like", "coffee", "not"] and placed[0].placement == "scope"
    rows, words = plan_of("I like milk, no?")
    placed, _ = nl.plan_scopes("I like milk, no?", rows, words)
    assert ("negation", (1,), "nearest_before") in [(p.marker, p.words, p.placement) for p in placed]
    rows, words = plan_of("Is it? I like tea.")
    placed, unplaced = nl.plan_scopes("Is it? I like tea.", rows, words)
    assert not placed and unplaced[0]["marker"] == "yes_no"


def test_words_must_be_the_sentences_kept_words_in_order():
    rows, _ = plan_of("I don't like coffee.")
    with pytest.raises(ValueError, match="not a kept word"):
        nl.plan_scopes("I don't like coffee.", rows, ["coffee", "like"])
    with pytest.raises(ValueError, match="not a kept word"):
        nl.plan_scopes("I don't like coffee.", rows, ["tea"])
    with pytest.raises(ValueError, match="tokens"):
        nl.plan_scopes("I don't like coffee today.", rows, ["like"])
    placed, _ = nl.plan_scopes("I don't like coffee.", rows, ["coffee"])     # a subset (another selection) in order
    assert placed[0].words == (0,)


# ---- frames -----------------------------------------------------------------------------------------------------------

PLAN = dict(lead=2, cores=[5, 6, 4], gaps=[2, 2], trail=3)             # 24 frames: lead 0-1, cores 2-6, 9-14, 17-20


def scope(marker, words):
    return nl.PlanScope(marker, tuple(words), nl.Scope(marker, 0, 0, 0), "scope")


def test_frame_spans_follow_the_plan_and_its_order():
    m = nl.frame_markers([scope("negation", [1, 2])], PLAN, 24)
    assert (m[0].start, m[0].stop) == (9, 21)
    m = nl.frame_markers([scope("wh", [0, 1, 2])], PLAN, 24)
    assert (m[0].start, m[0].stop) == (2, 21)
    m = nl.frame_markers([scope("negation", [0])], PLAN, 24, order=[2, 1, 0])    # word 0 shown last
    assert (m[0].start, m[0].stop) == (17, 21)
    with pytest.raises(ValueError, match="describes 24 frames"):
        nl.frame_markers([scope("wh", [0])], PLAN, 25)
    with pytest.raises(ValueError, match="one word per planned core"):
        nl.frame_markers([scope("wh", [0])], PLAN, 24, order=[0, 1])


# ---- states -----------------------------------------------------------------------------------------------------------

FACE = ("_neutral", "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight", "cheekPuff",
        "jawOpen", "eyeBlinkLeft", "eyeBlinkRight")


def make_state(frames=96, seed=0, jitter_deg=0., head_valid=None):
    """A composed-like state: still body and hands, a face near MediaPipe's neutral offsets, a head looking ahead."""
    from signtranslator.pose.rotations import axis_angle_to_matrix, matrix_to_rotation_6d
    from tests.test_generation_signing_space import signer_state
    rng = np.random.default_rng(seed)
    base = signer_state(seed, frames=frames, amplitude=.3)
    channels = dict(base.channels)
    face_vals = np.clip(np.array([.0, .5, .5, .2, .2, .2, .02, .1, .1, .1])[None, :, None]
                        + rng.normal(0, .02, (frames, len(FACE), 1)), 0, 1)
    v = np.ones((frames, len(FACE)), bool)
    channels["face"] = MotionChannel(face_vals, v, v.copy(), v.astype(float), FACE, "mediapipe-face-blendshape-basis",
                                     CHANNELS["face"][2], "gen", "b" * 64, "c")
    yaw = np.radians(rng.normal(0, jitter_deg, frames)) if jitter_deg else np.zeros(frames)
    aa = np.stack([np.radians(-4.) * np.ones(frames), yaw, np.zeros(frames)], -1)[:, None]
    hv = np.ones((frames, 1), bool) if head_valid is None else head_valid[:, None]
    hvals = np.where(hv[..., None], matrix_to_rotation_6d(axis_angle_to_matrix(torch.from_numpy(aa))).numpy(), 0.)
    channels["head_rotation"] = MotionChannel(hvals, hv, hv.copy(), hv.astype(float), ("Head",),
                                              "mediapipe-face-geometry-roi-camera-v1", "unitless", "gen", "b" * 64, "c")
    return MultichannelMotion(np.arange(frames) / 24., "clock", "s", channels)


def yaw_pitch(state):
    from signtranslator.grammar_motion.nmm import head_angles_deg
    y, p, _ = head_angles_deg(state.channels["head_rotation"])
    return y, p


def drawn_state(text="I don't like coffee.", frames=96, **kw):
    rows, words = plan_of(text)
    core = (frames - 16 - 4 * (len(words) - 1)) // len(words)
    cores = [core] * len(words)
    gaps = [4] * (len(words) - 1)
    plan = dict(lead=8, cores=cores, gaps=gaps, trail=frames - 8 - sum(cores) - sum(gaps))
    s = make_state(frames, **kw)
    out, rec = nl.apply_nmm(s, plan, text, rows, words)
    return s, out, rec, plan


def test_a_text_without_markers_returns_the_state_itself():
    s = make_state()
    rows, words = plan_of("I like coffee.")
    out, rec = nl.apply_nmm(s, dict(lead=8, cores=[30, 30], gaps=[4], trail=24), "I like coffee.", rows, words)
    assert out is s and rec["markers"] == []


def test_clock_marks_and_manual_channels_are_untouched():
    for text in ("I don't like coffee.", "Where can I buy a train ticket?", "Can you help me?", "Don't you like tea?"):
        s, out, rec, _ = drawn_state(text)
        assert rec["markers"]
        assert out.timestamps is s.timestamps and out.clock_id == s.clock_id and out.sample_id == s.sample_id
        for name, c in s.channels.items():
            o = out.channels[name]
            if name not in ("face", "head_rotation"):
                assert o is c                                  # body, hands, gaze, blink, translations: the same objects
                continue
            for f in ("valid", "observed", "confidence"):
                assert getattr(o, f) is getattr(c, f)
            assert (o.labels, o.coordinate_frame, o.units, o.convention, o.source_sha256, o.values.dtype) == (
                c.labels, c.coordinate_frame, c.units, c.convention, c.source_sha256, c.values.dtype)
        face, before = out.channels["face"].values, s.channels["face"].values
        moved = [FACE[j] for j in range(len(FACE)) if not np.array_equal(face[:, j], before[:, j])]
        assert set(moved) <= set(nl.BROW_COEFFICIENTS)        # only brows; mouth, cheeks, eyes kept


def test_values_outside_the_markers_are_bit_exact():
    s, out, rec, plan = drawn_state("I like tea, but I don't like coffee.", frames=160)
    start, stop = rec["markers"][0]["frames"]
    k, t = nl.KINEMATICS, s.timestamps
    ramp = nl.BROW_RAMP_SECONDS
    a, b = t[start], t[stop - 1] + 1 / 24
    s0, e0 = nl.shake_window(a, b, k["shake_onset_seconds"], k["shake_min_seconds"] + .5 / k["shake_frequency_hz"],
                             (t[0], t[-1]))
    inside = ((t > a - ramp) & (t < b + ramp)) | ((t > s0) & (t < e0))
    assert 0 < inside.sum() < len(t) - 10
    for name in ("face", "head_rotation"):
        x, y = s.channels[name].values, out.channels[name].values
        assert np.array_equal(x[~inside], y[~inside])
        assert not np.array_equal(x[inside], y[inside])


def test_invalid_head_frames_stay_invalid_and_zero():
    hv = np.ones(96, bool)
    hv[40:46] = False
    s, out, rec, _ = drawn_state(head_valid=hv)
    h = out.channels["head_rotation"]
    assert not h.valid[40:46].any() and not h.values[40:46].any()
    out.validate()


# ---- kinematics against the measurement -------------------------------------------------------------------------------

def test_the_parameters_are_the_committed_measurements():
    assert nl.kinematics_from_measurement(MEASURED) == nl.KINEMATICS
    assert MEASURED["partition"] == "train" and MEASURED["measured_components"] == ["c02", "c04"]
    assert MEASURED["forbidden_components"] == ["c00", "c01", "c03", "c05"] and set(MEASURED["by_component"]) == {"c02", "c04"}


def test_the_headshake_is_detected_and_inside_the_measured_real_range():
    from signtranslator.grammar_motion.nmm import oscillation_spans
    s, out, rec, _ = drawn_state("I don't like coffee.", frames=120)
    y0, _ = yaw_pitch(s)
    y1, _ = yaw_pitch(out)
    added = y1 - y0
    real = MEASURED["headshake"]["negation"]
    spans = oscillation_spans(added, np.ones(len(added), bool), 24.)
    assert len(spans) == 1                                      # the project's own detector finds one headshake
    lo, hi = real["peak_to_peak_deg"]["p5_25_50_75_95"][1], real["peak_to_peak_deg"]["p5_25_50_75_95"][3]
    sl = slice(*spans[0])
    assert lo <= added[sl].max() - added[sl].min() <= hi + 1e-6
    from scripts.measure_nmm_kinematics import shake_details
    d = shake_details(added, np.ones(len(added), bool), 24., spans)[0]
    q = real["frequency_hz"]["p5_25_50_75_95"]
    assert q[1] <= d["frequency_hz"] <= q[3]
    assert q[1] <= nl.KINEMATICS["shake_frequency_hz"] <= q[3]


def test_brows_and_tilt_take_the_measured_displacement():
    for text, marker in (("I don't like coffee.", "negation"), ("Where can I buy a train ticket?", "wh"),
                         ("Can you help me?", "yes_no")):
        s, out, rec, _ = drawn_state(text)
        m = [x for x in rec["markers"] if x["marker"] == marker][0]
        mid = (m["frames"][0] + m["frames"][1]) // 2
        labels = list(FACE)
        for name in nl.BROW_COEFFICIENTS:
            want = nl.KINEMATICS["brow"][marker].get(name, 0.) if name in nl.MARKER_BROWS[marker] else 0.
            got = out.channels["face"].values[mid, labels.index(name), 0] - s.channels["face"].values[mid, labels.index(name), 0]
            assert got == pytest.approx(want, abs=1e-6)
        _, p0 = yaw_pitch(s)
        _, p1 = yaw_pitch(out)
        want = nl.KINEMATICS["tilt_pitch_deg"]["yes_no"] if marker == "yes_no" else 0.
        assert p1[mid] - p0[mid] == pytest.approx(want, abs=.05)


def test_head_offsets_add_yaw_and_pitch_as_the_detector_reads_them():
    from signtranslator.grammar_motion.nmm import head_angles_deg
    R = nl.head_offsets(np.array([7., 0., -3.]), np.array([0., 5., 2.]))
    six = np.concatenate((R[..., 0], R[..., 1]), -1)[:, None]
    ch = types.SimpleNamespace(values=six, valid=np.ones((3, 1), bool))
    y, p, _ = head_angles_deg(ch)
    np.testing.assert_allclose(y, [7., 0., -3.], atol=.05)
    np.testing.assert_allclose(p, [0., 5., 2.], atol=.05)


# ---- no jitter --------------------------------------------------------------------------------------------------------

def head_matrices(state):
    from signtranslator.generation.motion_metrics import _matrices
    return _matrices(state.channels["head_rotation"].values[:, 0].astype(float))


def test_no_jitter_is_added():
    from scipy.signal import savgol_filter
    from signtranslator.avatar_render.motion_quality import rotation_jitter_degrees, rotation_hf_share
    fixes = json.loads((ROOT / "reports" / "avatar_render_fixes.json").read_text())
    real_after = fixes["summary"]["table"]["real"]["head.jitter_deg"]["after"]       # real heads as the avatar draws them
    for jitter in (0., .3):
        s, out, _, _ = drawn_state("I don't like coffee.", frames=120, jitter_deg=jitter, seed=4)
        before, after = rotation_jitter_degrees(head_matrices(s), 24.), rotation_jitter_degrees(head_matrices(out), 24.)
        # the renderer's 6 Hz shake measure: the envelope's edges leak under 0.03 deg, under half of real heads' 0.07
        assert after - before <= .03 and after - before <= .5 * real_after
        if jitter == 0.:
            assert rotation_hf_share(head_matrices(out), 24.) < .01
    s, out, _, _ = drawn_state("I don't like coffee.", frames=120)
    added = yaw_pitch(out)[0] - yaw_pitch(s)[0]
    acc = np.abs(np.diff(savgol_filter(added, 5, 2, mode="interp"), 2))
    real = MEASURED["jitter_reference"]["yaw_acc_max_in_shake"]["p5_25_50_75_95"]
    assert acc.max() <= real[2]                                 # below the median real headshake's peak acceleration
    kept = savgol_filter(added, 5, 2, mode="interp")            # FILTER_V1's head setting keeps the shake
    assert np.ptp(kept) >= .95 * np.ptp(added)


# ---- the renderer's fixed baseline and v1's input ---------------------------------------------------------------------

def test_the_fixed_face_baseline_keeps_unmarked_frames_and_shows_the_marker():
    from signtranslator.avatar_render.retarget import face_weights
    s, out, rec, _ = drawn_state("Can you help me?", frames=120)
    a, _ = face_weights(s)
    b, r = face_weights(out, fixed_medians=rec["brow_baseline"])
    c, _ = face_weights(out)
    start, stop = rec["markers"][0]["frames"]
    ramp = int(np.ceil(nl.BROW_RAMP_SECONDS * 24)) + 1
    assert r["baseline_fixed"] == sorted(rec["brow_baseline"])
    for unit in a:
        np.testing.assert_allclose(a[unit][:start - ramp], b[unit][:start - ramp], atol=1e-12)
    med = rec["brow_baseline"]["browOuterUpLeft"]
    expected = nl.KINEMATICS["brow"]["yes_no"]["browOuterUpLeft"] / (1 - med)
    gain = (b["LeftOuterBrowUp"] - a["LeftOuterBrowUp"])[start:stop].mean()
    assert .5 * expected < gain <= expected + 1e-9                       # frames below the median stay clipped at 0
    assert b["LeftOuterBrowUp"][start:stop].mean() > c["LeftOuterBrowUp"][start:stop].mean()   # the clip median hides it
    w, _ = face_weights(s, fixed_medians={})
    assert all(np.array_equal(w[u], a[u]) for u in a)                  # off: identical
    with pytest.raises(ValueError, match="clip_median baseline only"):
        face_weights(s, baseline="none", fixed_medians={"browDownLeft": .4})
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        face_weights(s, fixed_medians={"browDownLeft": 1.})


def test_v1_input_is_unchanged():
    from signtranslator.data.keypoints2d import from_state
    for text in ("I don't like coffee.", "Can you help me?"):
        s, out, _, _ = drawn_state(text)
        p0, v0 = from_state(s)
        p1, v1 = from_state(out)
        assert np.array_equal(p0, p1) and np.array_equal(v0, v1)


def test_the_composition_option_is_off_by_default_and_recorded_when_on():
    import scripts.round15_compose_eval as ce
    assert ce.ROUND20_DEFAULTS["nmm"] is False
    off = types.SimpleNamespace(nmm=False)
    assert ce.nmm_settings(off) == {}
    on = ce.nmm_settings(types.SimpleNamespace(nmm=True))["nmm"]
    assert on["version"] == nl.KINEMATICS["version"] and on["brow"] == nl.KINEMATICS["brow"]


def test_render_round20_draws_only_with_text_and_the_option(monkeypatch):
    import scripts.round15_compose_eval as ce
    import round15_stage2 as r2
    s = make_state(96)
    plan = dict(lead=8, cores=[20, 20], gaps=[4], trail=44, fit="pad", frames=96, overlong=False)
    monkeypatch.setattr(r2, "render_form", lambda *a, **k: (s, plan))
    args = types.SimpleNamespace(retime="reference", timing="sign-fitted", total_fit="pad", bridge="linear", lowpass_hz=None,
                                 nmm=False, nmm_vocab=VOCAB)
    job = dict(words=["like", "coffee"])
    call = lambda **kw: ce.render_round20(args, {}, job, 4., {}, VOCAB, order=None, sample_id="x", space=None, **kw)
    assert call(text="I don't like coffee.")[0] is s and "nmm" not in call(text="I don't like coffee.")[1]
    args.nmm = True
    assert call()[0] is s                                                      # no text: no markers
    out, p = call(text="I don't like coffee.")
    assert out is not s and p["nmm"]["markers"][0]["words"] == ["like", "coffee"]


# ---- mutants ----------------------------------------------------------------------------------------------------------

SOURCE = (ROOT / "signtranslator" / "grammar" / "nmm_layer.py").read_text()

MUTANTS = {
    "no n't rule": ('or token.split("\'")[0] in NEGATION_WORDS or token.endswith("n\'t")', 'or token.split("\'")[0] in NEGATION_WORDS'),
    "no contracted negation": ('return token in NEGATION_WORDS or token.split("\'")[0] in NEGATION_WORDS or', "return token in NEGATION_WORDS or"),
    "L1 n't not an auxiliary": ('return token in AUXILIARIES or (token.endswith("n\'t") and token != "n\'t")', "return token in AUXILIARIES"),
    "L2 a trigger at the scope's end not joined": ("if negations and t.index <= negations[-1][1]:", "if negations and t.index < negations[-1][1]:"),
    "L16 first mark ends the sentence": ('ends[sentence] = "?" if "?" in marks else marks[-1] if marks else ""', 'ends[sentence] = marks[0] if marks else ""'),
    "L16b last mark ends the sentence": ('ends[sentence] = "?" if "?" in marks else marks[-1] if marks else ""', 'ends[sentence] = marks[-1] if marks else ""'),
    "no idioms": ("                out.update(t.index for t in window)", "                pass"),
    "idioms ignore what follows": ("if follow is None or (nxt is None and END in follow) or (nxt is not None and nxt.text in follow):", "if True:"),
    "no suggestions": ('            continue                                  # "Why don\'t you sit down?": a suggestion', "            pass"),
    "negative questions negate": ("            out.add(clause[0].index)", "            pass"),
    "no tag scope": ("                lo = min(t.index for t in mine if t.clause == mine[-1].clause)", "                pass"),
    "drop not": ('"not", "never"', '"never"'),
    "drop never": ('"not", "never", "no"', '"not", "no"'),
    "drop no": ('"never", "no", "none"', '"never", "none"'),
    "drop none": ('"no", "none", "nothing"', '"no", "nothing"'),
    "drop nothing": ('"none", "nothing", "nobody"', '"none", "nobody"'),
    "drop nobody": ('"nothing", "nobody", "cannot"', '"nothing", "cannot"'),
    "drop cannot": ('"nobody", "cannot"}', '"nobody"}'),
    "scope from sentence start": ("negations.append((t.index, end, t.index))", "negations.append((lo, end, t.index))"),
    "scope only the trigger": ("end = max(u.index for u in mine if u.clause == t.clause)", "end = t.index"),
    "scope to sentence end": ("end = max(u.index for u in mine if u.clause == t.clause)", "end = hi"),
    "no punctuation clauses": ("            elif marks:\n                clause += 1\n", ""),
    "no break words": ("            elif m.group() in CLAUSE_BREAK_WORDS:\n                clause += 1\n", ""),
    "no coordinator clauses": ("                  and matches[i + 1].group() in SUBJECT_PRONOUNS):", "                  and False):"),
    "marks need no space": ("and any(x.isspace() for x in gap[k + 1:])", ""),
    "wh ignores the auxiliary": ("wh = any(wh_word(t.text) for t in mine) and not aux_first", "wh = any(wh_word(t.text) for t in mine)"),
    "wh only first word": ("wh = any(wh_word(t.text) for t in mine) and not aux_first", "wh = bool(content) and wh_word(content[0].text)"),
    "no contracted wh": ('return token.split("\'")[0] in WH_WORDS', "return token in WH_WORDS"),
    "yes/no needs an auxiliary": ('out.append(Scope("wh" if wh else "yes_no", lo, hi, s))',
                                  'out += [Scope("wh", lo, hi, s)] if wh else [Scope("yes_no", lo, hi, s)] if aux_first else []'),
    "openers kept": ("        content = _content(mine)\n", "        content = list(mine)\n"),
    "no nearest fallback": ('                placed.append(PlanScope(sc.marker, (after[0],), sc, "nearest_after"))\n                continue\n',
                            "                pass\n"),
    "frames end one early": ("out.append(FrameMarker(sc.marker, int(hit[0]), int(hit[-1]) + 1,", "out.append(FrameMarker(sc.marker, int(hit[0]), int(hit[-1]),"),
    "order ignored": ("positions = [p for p, w in enumerate(order) if w in sc.words]", "positions = list(sc.words)"),
}


def mutant(old, new):
    assert SOURCE.count(old) == 1, old
    module = types.ModuleType("signtranslator.grammar._nmm_mutant")
    module.__package__ = "signtranslator.grammar"
    sys.modules[module.__name__] = module
    try:
        exec(compile(SOURCE.replace(old, new), "nmm_mutant.py", "exec"), module.__dict__)
    finally:
        sys.modules.pop(module.__name__, None)
    return module


def plan_misses(module) -> int:
    misses = 0
    for text, want in [("No, I like coffee.", [("negation", (0,))]), ("I like milk, no?", [("negation", (1,)), ("yes_no", (0, 1))])]:
        rows, words = plan_of(text)
        got = sorted((p.marker, p.words) for p in module.plan_scopes(text, rows, words)[0])
        misses += got != sorted(want)
    for words, order, want in (([1, 2], None, (9, 21)), ([0], [2, 1, 0], (17, 21)), ([0, 1, 2], None, (2, 21))):
        m = module.frame_markers([module.PlanScope("wh", tuple(words), module.Scope("wh", 0, 0, 0), "scope")], PLAN, 24, order)
        misses += (m[0].start, m[0].stop) != want
    return misses


# drawing mutants (the independent review's L3, L4, L5, L8, L9, L12, L13, L18), killed by draw_misses
DRAW_MUTANTS = {
    "L3 headshake windows never merge": ("if merged and s <= merged[-1][1]:", "if False:"),
    "L4 brow priority reversed": ("for marker in BROW_PRIORITY:                  #", "for marker in BROW_PRIORITY[::-1]:            #"),
    "L5 brow ramp starts at the span": ("return np.minimum(raised_cosine((t - (a - ramp)) / ramp), raised_cosine(((b + ramp) - t) / ramp))",
                                        "return np.minimum(raised_cosine((t - a) / ramp), raised_cosine(((b + ramp) - t) / ramp))"),
    "L8 brows written on invalid frames": ("            ok = face.valid[:, j]\n", "            ok = np.ones(len(face.valid), bool)\n"),
    "L9 brows not clipped to [0, 1]": ("values[ok, j, 0] = np.clip(values[ok, j, 0] + delta[ok], 0., 1.).astype(values.dtype)",
                                       "values[ok, j, 0] = (values[ok, j, 0] + delta[ok]).astype(values.dtype)"),
    "L12 span end without the last frame's length": ("a, b = float(t[m.start]), float(t[m.stop - 1]) + dt", "a, b = float(t[m.start]), float(t[m.stop - 1])"),
    "L13 baseline median not clipped": ("out[name] = float(np.median(np.clip(face.values[face.valid[:, k], k, 0].astype(np.float64), 0., 1.)))",
                                        "out[name] = float(np.median(face.values[face.valid[:, k], k, 0].astype(np.float64)))"),
    "L18 head moved on invalid frames": ("moved = ok & ((drawn.yaw_deg != 0) | (drawn.pitch_deg != 0))",
                                         "moved = ((drawn.yaw_deg != 0) | (drawn.pitch_deg != 0))"),
}


def with_face_values(state, values, valid=None):
    face = state.channels["face"]
    v = np.ones(face.valid.shape, bool) if valid is None else valid
    vals = np.where(v[..., None], values, 0.)
    return replace(state, channels=dict(state.channels, face=replace(face, values=vals, valid=v, observed=v.copy(),
                                                                       confidence=v.astype(float))))


def draw_checks(module) -> dict:
    """{check: passed} of the drawing rules on ``module`` (the layer or a mutant of it)."""
    k = module.KINEMATICS
    t = np.arange(60) / 24.
    out = {}
    # L3: two negations whose shakes overlap and start one whole cycle (0.833 s = 20 frames) apart add, never cancel
    two = module.draw([module.FrameMarker("negation", 4, 12, (0,), "scope"), module.FrameMarker("negation", 24, 32, (1,), "scope")], t)
    out["merged shakes keep the amplitude"] = np.abs(two.yaw_deg).max() <= k["shake_peak_to_peak_deg"] / 2 + 1e-9
    # L4: negation under a yes/no question: the question's brows win
    both = module.draw([module.FrameMarker("negation", 10, 40, (0,), "scope"), module.FrameMarker("yes_no", 10, 40, (0,), "scope")], t)
    out["question brows win"] = all(abs(both.brows.get(b, np.zeros(60))[25] - k["brow"]["yes_no"][b]) < 1e-12
                                    for b in module.BROW_COEFFICIENTS)
    # L5 / L12: brows ramp in before the span's first frame and stay full through its last frame's length
    one = module.draw([module.FrameMarker("yes_no", 20, 30, (0,), "scope")], t).brows["browOuterUpRight"]
    full = k["brow"]["yes_no"]["browOuterUpRight"]
    out["ramp before the span"] = abs(one[19]) > 0 and abs(one[20] - full) < 1e-12
    out["full through the last frame"] = abs(one[30] - full) < 1e-12 and abs(one[31]) < abs(full)
    # L8 / L9 / L13 / L18 on a state
    s = make_state(60, seed=11)
    labels = list(FACE)
    vals = s.channels["face"].values.copy()
    vals[:, labels.index("browOuterUpRight"), 0] = .99                      # near the top: the raise must clip at 1
    fv = np.ones(vals.shape[:2], bool)
    fv[24:27] = False                                                         # invalid face frames inside the marker
    s = with_face_values(s, vals, fv)
    hv = s.channels["head_rotation"]
    hvalid = np.ones((60, 1), bool)
    hvalid[25:28] = False
    s = replace(s, channels=dict(s.channels, head_rotation=replace(hv, values=np.where(hvalid[..., None], hv.values, 0.),
                                                                   valid=hvalid, observed=hvalid.copy(), confidence=hvalid.astype(float))))
    marks = [module.FrameMarker("yes_no", 10, 50, (0,), "scope"), module.FrameMarker("negation", 10, 50, (0,), "scope")]
    drawn = module.draw(marks, t)
    try:
        o, counts = module.apply_drawn(s, drawn)
    except ValueError:                                                        # a payload on an invalid frame: refused
        out["brows only on valid frames"] = out["head only on valid frames"] = out["brows clipped"] = False
    else:
        f = o.channels["face"].values
        out["brows only on valid frames"] = not f[24:27].any() and counts["brow_values"] == int(
            sum((fv[:, labels.index(b)] & (drawn.brows[b] != 0)).sum() for b in drawn.brows))
        out["brows clipped"] = float(f[:, labels.index("browOuterUpRight"), 0].max()) <= 1.
        out["head only on valid frames"] = counts["head_frames"] == int(
            (hvalid[:, 0] & ((drawn.yaw_deg != 0) | (drawn.pitch_deg != 0))).sum())
    vals2 = vals.copy()
    vals2[:, labels.index("browDownLeft"), 0] = 1.3                           # out of range: the renderer clips first
    s2 = with_face_values(make_state(60, seed=12), vals2)
    from signtranslator.avatar_render.retarget import face_weights
    out["baseline as the renderer's"] = module.brow_baseline(s2)["browDownLeft"] == face_weights(s2)[1]["baseline_medians"]["browDownLeft"]
    return out


def draw_misses(module) -> int:
    return sum(not v for v in draw_checks(module).values())


def test_the_drawing_rules_hold():
    checks = draw_checks(nl)
    assert all(checks.values()), [k for k, v in checks.items() if not v]


def test_the_unmutated_module_passes_the_tables():
    assert golden_misses(nl) == 0 and plan_misses(nl) == 0 and draw_misses(nl) == 0
    assert golden_misses(mutant("MARKERS = (", "MARKERS = (")) == 0       # the loader itself changes nothing


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_every_mutant_is_killed(name):
    m = mutant(*MUTANTS[name])
    assert golden_misses(m) + plan_misses(m) > 0, f"mutant survived: {name}"


@pytest.mark.parametrize("name", sorted(DRAW_MUTANTS))
def test_every_drawing_mutant_is_killed(name):
    m = mutant(*DRAW_MUTANTS[name])
    assert draw_misses(m) > 0, f"mutant survived: {name}"


def test_the_parameter_rule_drops_what_the_measurement_does_not_support():
    import copy
    m = copy.deepcopy(MEASURED)
    m["onset_proxy"]["control"]["ci95"] = [-.1, .1]                      # overlapping the negated proxy: onset 0
    m["brow_displacement"]["wh"]["browDownLeft"]["ci95"] = [-.001, .01]  # holds 0: not moved
    m["pitch_displacement"]["yes_no"]["ci95"] = [-2., .1]
    k = nl.kinematics_from_measurement(m)
    assert k["shake_onset_seconds"] == 0. and k["brow"]["wh"]["browDownLeft"] == 0. and k["tilt_pitch_deg"]["yes_no"] == 0.
    assert k["brow"]["wh"]["browDownRight"] == nl.KINEMATICS["brow"]["wh"]["browDownRight"] != 0.


def test_short_spans_get_a_full_headshake_inside_the_clip():
    k = nl.KINEMATICS
    minimum = k["shake_min_seconds"] + .5 / k["shake_frequency_hz"]
    s, e = nl.shake_window(1.0, 1.2, k["shake_onset_seconds"], minimum, (0., 1.375))
    assert e == pytest.approx(1.375) and e - s == pytest.approx(minimum)          # lengthened forward, then backward
    s, e = nl.shake_window(.2, 1.3, 0., minimum, (0., 5.))
    assert (s, e) == (pytest.approx(.2), pytest.approx(.2 + minimum))
    t = np.arange(34) / 24.
    y = nl.shake_yaw(t, 0., 33 / 24., k["shake_peak_to_peak_deg"], k["shake_frequency_hz"])
    assert y[0] == 0. and abs(y[-1]) < 1. and np.ptp(y) > .9 * k["shake_peak_to_peak_deg"]


def test_overlapping_headshakes_merge_and_never_double_the_amplitude():
    marks = [nl.FrameMarker("negation", 2, 10, (0,), "scope"), nl.FrameMarker("negation", 12, 20, (1,), "scope")]
    t = np.arange(40) / 24.
    d = nl.draw(marks, t)
    assert np.abs(d.yaw_deg).max() <= nl.KINEMATICS["shake_peak_to_peak_deg"] / 2 + 1e-9
    single = nl.draw([nl.FrameMarker("negation", 2, 20, (0, 1), "scope")], t)
    assert np.abs(single.yaw_deg).max() == pytest.approx(np.abs(d.yaw_deg).max(), rel=.05)


def test_a_report_with_the_layer_never_pairs_silently():
    from scripts.round20_compare import GENERATION_ROUND20, PAIRING_ROUND20, setting_differences
    assert "nmm" in PAIRING_ROUND20 and "nmm" in GENERATION_ROUND20
    a = dict(settings=dict(round20=dict(retime="reference")))
    b = dict(settings=dict(round20=dict(retime="reference", nmm=dict(version="nmm-layer-v2"))))
    assert setting_differences(a, b) == ["nmm"] and setting_differences(a, a) == []


def test_a_state_rendered_with_its_own_baseline_file_draws_exactly_the_default():
    from signtranslator.avatar_render.retarget import face_weights
    s = make_state(80, seed=7)
    a, _ = face_weights(s)
    b, _ = face_weights(s, fixed_medians=nl.brow_baseline(s))
    assert all(np.array_equal(a[u], b[u]) for u in a)          # the fair way to render a layer-off arm beside a layer-on one


# ---- false alarms and misses --------------------------------------------------------------------------------------

#: The independent review's probe sentences (2026-12-21), labelled here by marker type before reading the layer's output
#: on the corrected rules. Not a tuning target: the layer is not changed to fit it, and its errors are reported.
CHECK_SET = [
    ("I don't have nothing.", {"negation"}), ("No, I like it.", {"negation"}), ("No problem.", set()),
    ("Not only is it cheap, but it is good.", set()), ("I can't wait!", set()), ("Isn't it nice?", {"yes_no"}),
    ("Why not?", {"wh", "negation"}), ("Can you not do that?", {"yes_no", "negation"}), ("Don't you like it?", {"yes_no"}),
    ("You know what I mean?", {"yes_no"}), ("I wonder where he went.", set()), ("What a great day!", set()),
    ("Nothing is impossible.", {"negation"}), ("I have no idea what you mean.", {"negation"}),
    ("I never said that, but she did.", {"negation"}), ("I don't smoke and I don't drink.", {"negation"}),
    ("I don't smoke or drink.", {"negation"}), ("It's not bad, it's good.", {"negation"}),
    ("He doesn't know whether it's raining?", {"yes_no", "negation"}), ("So what?", {"wh"}), ("Okay?", {"yes_no"}),
    ("Right?", {"yes_no"}), ("How are you doing today?", {"wh"}), ("is it ok", {"yes_no"}), ("Is it OK?!", {"yes_no"}),
    ("Who's there?", {"wh"}), ("I didn't go because I was sick.", {"negation"}), ("Never mind.", set()),
    ("You can't not go.", {"negation"}), ("It won\u2019t work.", {"negation"}), ("Do you know where it is?", {"yes_no"}),
    ("Where do you know it from?", {"wh"}), ("Not now.", {"negation"}), ("I cannot go.", {"negation"}),
    ("I can not go.", {"negation"}), ("It is knotted.", set()), ("He said no.", {"negation"}), ("No one came.", {"negation"}),
    ("Nobody's perfect.", {"negation"}), ("I'm not sure, are you?", {"negation", "yes_no"}), ("Hmm... not really.", {"negation"}),
    ("\"Don't touch,\" she said.", {"negation"}), ("Why don't you sit down?", set()), ("What isn't working?", {"wh", "negation"}),
]


def marker_rates(table) -> dict:
    """{marker: dict(false_alarms, negatives, misses, positives)} of sentence-level marker presence."""
    out = {m: dict(false_alarms=0, negatives=0, misses=0, positives=0) for m in nl.MARKERS}
    for text, want in table:
        got = {s.marker for s in nl.english_scopes(text)}
        for m in nl.MARKERS:
            r = out[m]
            if m in want:
                r["positives"] += 1
                r["misses"] += m not in got
            else:
                r["negatives"] += 1
                r["false_alarms"] += m in got
    return out


#: what reports/nmm_layer.md states for the check set
CHECK_SET_RATES = dict(negation=dict(false_alarms=0, negatives=20, misses=0, positives=24),
                       wh=dict(false_alarms=1, negatives=38, misses=0, positives=6),
                       yes_no=dict(false_alarms=0, negatives=33, misses=2, positives=11))


def test_false_alarms_and_misses():
    golden = marker_rates([(t, {m for m, _, _ in want}) for t, want in GOLDEN])
    assert all(r["false_alarms"] == 0 and r["misses"] == 0 for r in golden.values())     # by construction: the table is enforced
    assert marker_rates(CHECK_SET) == CHECK_SET_RATES
