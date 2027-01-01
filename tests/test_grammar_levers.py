"""WF3 (wh-final for where/when/why), N1 (the negation headshake alone) and the grammar read's decision code."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from signtranslator.generation.compositional import selection_details
from signtranslator.grammar import negation_nmm as N1
from signtranslator.grammar import nmm_layer as nl
from signtranslator.planning import asl_order as AO
from signtranslator.planning import wh_final as WF

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "scripts" / "wrist_comp")]

import grammar_read as GR  # noqa: E402

VOCAB = {w: .5 for w in ("where", "when", "why", "who", "what", "how", "how many", "live", "teacher", "leave", "store", "open",
                         "brother", "bathroom", "go", "school", "after", "know", "library", "sit", "down", "not", "like",
                         "coffee", "tea", "love", "never", "eat", "meat", "he", "it", "is")}


def plan_of(text):
    rows = selection_details(text, VOCAB)
    return rows, [r["entry"] for r in rows if r["kind"] in nl.KEPT]


def wf3(text):
    rows, words = plan_of(text)
    order, rec = WF.wf3_plan(text, rows, words)
    return [words[k] for k in order], rec


# ---- WF3 ------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text, want", [
    ("Where do you live?", ["live", "where"]),
    ("When does the store open?", ["store", "open", "when"]),
    ("Why did you leave?", ["leave", "why"]),
    ("Where did he go after school?", ["he", "go", "after", "school", "where"]),
    ("So where do you live?", ["live", "where"]),
])
def test_wf3_moves_where_when_why_to_the_question_end(text, want):
    words, rec = wf3(text)
    assert words == want and rec["moved"] and rec["version"] == WF.VERSION


def test_wf3_reads_a_contracted_wh_word():
    units = [AO.Unit("where", 0, 0), AO.Unit("bathroom", 2, 2)]          # "where's" "the" "bathroom"
    order, rec = WF.wf3_order("Where's the bathroom?", units)
    assert order == (1, 0) and rec["sentences"][0]["wh"] == ["where"]


@pytest.mark.parametrize("text", [
    "Who is your teacher?",                 # who: contested, left in English order
    "How many brothers do you have?",       # how: left
    "What do you like?",                    # what: left
    "Do you know where the library is?",    # a yes/no question: no wh scope
    "I know where he lives.",               # a statement
    "Why don't you sit down?",              # a suggestion: no marker at all
    "You live where?",                      # already last
    "Where and how do you live?",           # a kept word mixed with another: left
    "",
])
def test_wf3_leaves_everything_else_in_english_order(text):
    rows, words = plan_of(text)
    order, rec = WF.wf3_plan(text, rows, words)
    assert order == list(range(len(words))) and not rec["moved"]


def test_wf3_never_crosses_sentences_and_judges_each_question_alone():
    text = "Who is your teacher? Where do you live? I like tea."
    words, rec = wf3(text)
    assert words == ["who", "teacher", "live", "where", "like", "tea"]
    assert [s["wh"] for s in rec["sentences"]] == [["where"]] and len(rec["rejected"]) == 1
    assert rec["rejected"][0]["wh"] == ["who"]


def test_wf3_is_rule_3_of_the_planner_restricted_by_word():
    """Wherever WF3 moves, its order is the planner's wh_final order; where the planner moves who/how/what, WF3 does not."""
    for text in ("Where do you live?", "Why did you leave?", "When does the store open?", "Who is your teacher?",
                 "How many brothers do you have?"):
        rows, words = plan_of(text)
        units = AO.units_from_rows(rows, words)
        full = AO.plan(text, units, AO.Rules.only("wh_final"))
        order, rec = WF.wf3_order(text, units)
        if rec["moved"]:
            assert list(order) == list(full.order)
        else:
            assert list(order) == list(range(len(units)))


def test_wf3_rules_are_only_wh_final():
    r = WF.RULES
    assert r.wh_final and r.wh_mode == "final"
    assert not (r.conditional_first or r.time_first or r.negation_final or r.topic_cues or r.because_rhq or r.nmm_spans)
    assert WF.WF3_WORDS == {"where", "when", "why"}


def test_wf3_refuses_words_out_of_english_order():
    rows, words = plan_of("Where do you live?")
    with pytest.raises(ValueError):
        WF.wf3_plan("Where do you live?", rows, list(reversed(words)))


# ---- N1 -------------------------------------------------------------------------------------------------------------------

def n1_state(text, frames=96):
    from tests.test_nmm_layer import make_state
    rows, words = plan_of(text)
    core = (frames - 16 - 4 * (len(words) - 1)) // max(len(words), 1)
    plan = dict(lead=8, cores=[core] * len(words), gaps=[4] * (len(words) - 1),
                trail=frames - 8 - core * len(words) - 4 * (len(words) - 1))
    s = make_state(frames)
    out, rec = N1.apply_negation(s, plan, text, rows, words)
    return s, out, rec, plan, rows, words


def test_n1_draws_the_negation_marker_only():
    s, out, rec, plan, rows, words = n1_state("I don't like coffee.")
    assert [m["marker"] for m in rec["markers"]] == ["negation"] and rec["peak_yaw_deg"] > 0
    full, frec = nl.apply_nmm(s, plan, "I don't like coffee.", rows, words)
    # the same drawing as the full layer where the full layer draws negation alone
    assert np.array_equal(out.channels["head_rotation"].values, full.channels["head_rotation"].values)
    assert np.array_equal(out.channels["face"].values, full.channels["face"].values)


@pytest.mark.parametrize("text", ["Where do you live?", "Is it open?", "I like tea.", "Don't you like tea?"])
def test_n1_leaves_questions_and_unnegated_text_untouched(text):
    s, out, rec, *_ = n1_state(text)
    assert out is s and rec["markers"] == []


def test_n1_on_a_negated_question_draws_no_question_face():
    text = "Why don't you like tea?"           # a suggestion in form? no: "why don't you" + like -> suggestion -> no marker
    s, out, rec, *_ = n1_state(text)
    assert rec["markers"] == [] and out is s
    text = "What isn't working?"
    rows = selection_details(text, {"what": .5, "work": .5, "not": .5})
    words = [r["entry"] for r in rows if r["kind"] in nl.KEPT]
    from tests.test_nmm_layer import make_state
    st = make_state(96)
    plan = dict(lead=8, cores=[26] * len(words), gaps=[4] * (len(words) - 1), trail=96 - 8 - 26 * len(words) - 4 * (len(words) - 1))
    out, rec = N1.apply_negation(st, plan, text, rows, words)
    assert [m["marker"] for m in rec["markers"]] == ["negation"]
    full, frec = nl.apply_nmm(st, plan, text, rows, words)
    assert {m["marker"] for m in frec["markers"]} == {"negation", "wh"}
    # no pitch was drawn (the yes/no tilt is never part of N1) and the wh brows are not N1's
    assert not np.array_equal(out.channels["face"].values, full.channels["face"].values)


def test_n1_manual_identity_catches_any_other_channel():
    s, out, *_ = n1_state("I don't like coffee.")
    assert N1.manual_identity(s, out) == []
    from dataclasses import replace
    body = s.channels["body"]
    vals = body.values.copy()
    vals[3, 0, 0] += 1e-6
    bad = replace(out, channels=dict(out.channels, body=replace(body, values=vals)))
    assert N1.manual_identity(s, bad) == ["body.values"]
    bad = replace(out, sample_id="other")
    assert N1.manual_identity(s, bad) == ["clock id, sample id or schema"]


def test_n1_keeps_instrument_v1s_input():
    from signtranslator.data.keypoints2d import from_state
    for text in ("I don't like coffee.", "He never eats meat."):
        s, out, rec, *_ = n1_state(text)
        assert rec["markers"]
        p0, v0 = from_state(s)
        p1, v1 = from_state(out)
        assert np.array_equal(p0, p1) and np.array_equal(v0, v1)


# ---- the read's decision code ---------------------------------------------------------------------------------------------

def test_wilson_matches_known_values():
    lo, hi = GR.wilson(8, 10)
    assert abs(lo - .4902) < 1e-3 and abs(hi - .9433) < 1e-3
    assert GR.wilson(0, 0) is None


def test_binomial_upper_is_the_exact_sign_test():
    assert GR.binomial_upper(10, 10) == 1 / 1024
    assert abs(GR.binomial_upper(9, 10) - 11 / 1024) < 1e-15
    assert GR.binomial_upper(0, 5) == 1.


def wf3_summary(up, down, lower):
    return dict(up=up, down=down, changed=up + down, changed_lower=lower, changed_mean_delta=.5)


def test_wf3_primary_needs_the_count_the_sign_test_and_the_lower_bound():
    assert GR.wf3_primary(wf3_summary(12, 1, .3))["passed"]
    assert not GR.wf3_primary(wf3_summary(5, 2, .3))["resolved"]                 # 7 < 8
    assert not GR.wf3_primary(wf3_summary(8, 4, .3))["passed"]                   # p = 0.19
    assert not GR.wf3_primary(wf3_summary(12, 1, 0.))["passed"]                  # lower bound not above 0
    assert not GR.wf3_primary(wf3_summary(12, 1, None))["passed"]
    # the boundary: 8 of 8 up gives p = 1/256 < 0.025; 7 of 8 gives 9/256 > 0.025
    assert GR.wf3_primary(wf3_summary(8, 0, .1))["passed"]
    assert not GR.wf3_primary(wf3_summary(7, 1, .1))["passed"]


def n1_summary(ck, cn, sk, sn):
    return dict(coverage=dict(k=ck, n=cn, wilson95=list(GR.wilson(ck, cn))), support=dict(k=sk, n=sn, wilson95=list(GR.wilson(sk, sn))))


def test_n1_primary_floors_and_counts():
    assert GR.n1_primary(n1_summary(90, 100, 90, 100))["passed"]
    assert not GR.n1_primary(n1_summary(19, 19, 90, 100))["resolved"]            # too few marked
    assert not GR.n1_primary(n1_summary(90, 100, 19, 19))["resolved"]            # too few triggered
    p = GR.n1_primary(n1_summary(75, 100, 90, 100))                              # coverage lower 0.657 < 0.70
    assert not p["passed"] and not p["coverage_passed"] and p["support_passed"]
    p = GR.n1_primary(n1_summary(90, 100, 75, 100))
    assert not p["passed"] and p["coverage_passed"] and not p["support_passed"]


def test_n1_guard_whole_and_changed_spotting_and_problems():
    base = dict(captions=927, problem_count=0)
    assert GR.n1_guard(dict(base, spot_changed=[-.01] * 56))["passed"]
    assert not GR.n1_guard(dict(base, spot_changed=[-.06] * 56))["passed"]       # changed subset below -0.05
    assert not GR.n1_guard(dict(base, problem_count=1, spot_changed=[0.] * 56))["passed"]
    g = GR.n1_guard(dict(base, spot_changed=[-.04] * 56))
    assert g["passed"] and abs(g["spot_whole"] - (-.04 * 56 / 927)) < 1e-5


def test_wrist_deltas_are_the_projects_margins():
    import wrist_guard_history as WGH
    assert GR.WRIST_DELTA == {s: WGH.margin("raw", s) for s in ("pooled", "left", "right")}


def nh(diffs, levels=1.4, spots=0.):
    return dict(counts={}, questions=[dict(level={s: levels for s in GR.WRIST_DELTA}, diff={s: d for s in GR.WRIST_DELTA}, spot=spots,
                                           cores_min=1.) for d in diffs])


def test_wf3_guard_side_rule_and_spotting():
    ok = GR.wf3_guard(nh([0., .001, -.001, 0., .002, -.002]))
    assert ok["passed"] and ok["resolved"]
    assert not GR.wf3_guard(nh([0.] * 4))["resolved"]                            # fewer than 5 questions
    assert not GR.wf3_guard(nh([.5, .6, .4, .5, .5, .45]))["passed"]            # a large rise from above the span
    assert not GR.wf3_guard(nh([0.] * 6, spots=-.03))["passed"]                  # spotting below -0.02


def test_check_declared_refuses_undeclared_and_drafts(tmp_path, monkeypatch):
    rule = tmp_path / "rule.md"
    rule.write_text("# rule\n\nno declaration line here\n")
    monkeypatch.setattr(GR, "RULE_FILE", rule)
    sha = hashlib.sha256(rule.read_bytes()).hexdigest()
    with pytest.raises(SystemExit):
        GR.check_declared(sha)
    rule.write_text("# rule\n\n**Declared 2027-01-01 12:00 UTC**\n")
    sha = hashlib.sha256(rule.read_bytes()).hexdigest()
    assert GR.check_declared(sha) == sha
    with pytest.raises(SystemExit):
        GR.check_declared("0" * 64)
    rule.write_text("# rule (draft)\n\n**Declared 2027-01-01 12:00 UTC**\n")
    with pytest.raises(SystemExit):
        GR.check_declared(hashlib.sha256(rule.read_bytes()).hexdigest())


def test_dev_reads_no_test_record(tmp_path):
    pairs = [dict(id="a", source="s", utterance="u1", partition="train", english="Where do you live?", glosses=["WHERE"]),
             dict(id="b", source="s", utterance="u2", partition="test", english="Where is it?", glosses=["WHERE"])]
    utts = [dict(source="s", utterance="u1", collection="asllrp-continuous", frames=[0, 30],
                 signs=[dict(gloss="WHERE", frames=[0, 10])]),
            dict(source="s", utterance="u2", collection="asllrp-continuous", frames=[0, 30],
                 signs=[dict(gloss="WHERE", frames=[0, 10])])]
    with GR.partitions(("train", "val")) as agc:
        recs, counts = agc.build_corpus(utts, pairs)
    assert [r["partition"] for r in recs] == ["train"] and counts["pairs_test"] == 1
    import asllrp_gloss_corpus as agc2
    assert agc2.READ_PARTITIONS == ("train", "val")               # restored


def test_guarded_store_refuses_test_sets_and_other_reads():
    class Inner:
        def exists(self, k):
            return True

        def get(self, k):
            return b"{}"
    import wrist_freeze_read as WFR
    g = GR.Guarded.__new__(GR.Guarded)
    g._s, g._w, g._allowed = Inner(), Inner(), WFR.allowed
    WFR.configure("A", None)
    for key in (f"{GR.R20}/dm70-fresh-v1/inputs/dm70-fresh-v1-test.json", f"{GR.R20}/wrist-freeze-read/stage-b/verdict.json",
                f"{GR.R20}/fresh-baseline-read/inputs/plan.json", f"{GR.R20}/dm-v7-read/stage-a/verdict.json"):
        with pytest.raises(SystemExit):
            g.get(key)
    with pytest.raises(SystemExit):
        g.put(f"{GR.R20}/elsewhere.json", b"x")
