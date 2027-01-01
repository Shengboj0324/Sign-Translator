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
                         "brother", "bathroom", "eat", "has", "go", "school", "after", "know", "library", "sit", "down", "not", "like",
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
    ("Where do you eat?", ["eat", "where"]),
    ("When does the store open?", ["store", "open", "when"]),
    ("Why did you leave?", ["leave", "why"]),
    ("Where did he go after school?", ["he", "go", "after", "school", "where"]),
    ("So where do you eat?", ["eat", "where"]),
])
def test_wf3_moves_where_when_why_to_the_question_end(text, want):
    words, rec = wf3(text)
    assert words == want and rec["moved"] and rec["version"] == WF.VERSION


def test_wf3_rejects_two_distinct_wh_words_with_a_reason():
    rows, words = plan_of("Why did you leave when he left?")
    order, rec = WF.wf3_plan("Why did you leave when he left?", rows, words)
    assert not rec["moved"] and rec["rejected"][0]["reason"] == "more than one distinct wh-word"
    rows, words = plan_of("Who is your teacher?")
    assert WF.wf3_plan("Who is your teacher?", rows, words)[1]["rejected"][0]["reason"] == "a wh-word outside where/when/why"


def test_wf3_reads_a_contracted_wh_word():
    units = [AO.Unit("where", 0, 0), AO.Unit("bathroom", 2, 2)]          # "where's" "the" "bathroom"
    order, rec = WF.wf3_order("Where's the bathroom?", units)
    assert order == (1, 0) and rec["sentences"][0]["wh"] == ["where"]


@pytest.mark.parametrize("text", [
    "Who is your teacher?",                 # who: contested, left in English order
    "How many brothers has he?",             # how: left
    "What do you like?",                    # what: left
    "Do you know where the store is?",      # a yes/no question: no wh scope
    "I know where he lives.",               # a statement
    "Why don't you sit down?",              # a suggestion: no marker at all
    "You live where?",                      # already last
    "Where and how do you live?",           # a kept word mixed with another: left
    "Why did you leave when he left?",      # two kept words (a subordinate when): left
    "Where did you go when you were young?",
    "",
])
def test_wf3_leaves_everything_else_in_english_order(text):
    rows, words = plan_of(text)
    order, rec = WF.wf3_plan(text, rows, words)
    assert order == list(range(len(words))) and not rec["moved"]


def test_wf3_never_crosses_sentences_and_judges_each_question_alone():
    text = "Who is your teacher? Where do you eat? I like tea."
    words, rec = wf3(text)
    assert words == ["who", "teacher", "eat", "where", "like", "tea"]
    assert [s["wh"] for s in rec["sentences"]] == [["where"]] and len(rec["rejected"]) == 1
    assert rec["rejected"][0]["wh"] == ["who"]


def test_wf3_is_rule_3_of_the_planner_restricted_by_word():
    """Wherever WF3 moves, its order is the planner's wh_final order; where the planner moves who/how/what, WF3 does not."""
    for text in ("Where do you eat?", "Why did you leave?", "When does the store open?", "Who is your teacher?",
                 "How many brothers has he?"):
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
    rows, words = plan_of("Where do you eat?")
    with pytest.raises(ValueError):
        WF.wf3_plan("Where do you eat?", rows, list(reversed(words)))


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


@pytest.mark.parametrize("text", ["Where do you eat?", "Is it open?", "I like tea.", "Don't you like tea?"])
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


def test_check_declared_refuses_undeclared_drafts_and_other_code(tmp_path, monkeypatch):
    rule = tmp_path / "rule.md"
    monkeypatch.setattr(GR, "RULE_FILE", rule)
    digest = GR.code_digest()

    def sha_of(text):
        rule.write_text(text)
        return hashlib.sha256(rule.read_bytes()).hexdigest()
    good = f"# rule\n\n**Declared 2027-01-01 12:00 UTC.** Code digest: `{digest}`.\n"
    assert GR.check_declared(sha_of(good)) == hashlib.sha256(good.encode()).hexdigest()
    with pytest.raises(SystemExit):
        GR.check_declared("0" * 64)                                              # another file
    for bad in ("# rule\n\nno declaration line here. Code digest: `%s`\n" % digest,
                good.replace("# rule", "# rule (draft)"),
                good.replace("# rule", "# rule NOT YET DECLARED"),
                good.replace(digest, "0" * 64),
                good.replace("Code digest", "Code")):
        with pytest.raises(SystemExit):
            GR.check_declared(sha_of(bad))
    # only the first 4,000 bytes count
    late = "# rule\n\n" + "x" * 4000 + good
    with pytest.raises(SystemExit):
        GR.check_declared(sha_of(late))


def test_dev_reads_no_test_record(tmp_path):
    pairs = [dict(id="a", source="s", utterance="u1", partition="train", english="Where do you eat?", glosses=["WHERE"]),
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


# ---- mutation-killing tests (the review's surviving mutants) ---------------------------------------------------------------

def test_boot_lower_is_the_lower_percentile_of_the_resampled_mean():
    import math
    import random
    import statistics
    v = [.9, 1.1, -.5, 1.0, .8, 1.2, .95, -.3, 1.05, .7]
    rng = random.Random(GR.SEED)
    means = sorted(statistics.fmean(rng.choices(v, k=len(v))) for _ in range(2000))
    assert GR.boot_lower(v, boot=2000) == means[int(math.floor(GR.ALPHA * 2000))]
    assert GR.boot_lower(v, boot=2000) < statistics.fmean(v)
    assert GR.boot_lower([.4] * 5, boot=500) == pytest.approx(.4)
    lo, hi = GR.boot_one_sided(v, boot=2000)
    assert lo == GR.boot_lower(v, boot=2000) and lo < statistics.fmean(v) < hi


def test_the_sign_test_is_strict_and_ignores_ties(monkeypatch):
    s = dict(up=8, down=0, changed=10, changed_lower=.2)                     # two ties: n = 8, p = 1/256
    assert GR.wf3_primary(s)["passed"]
    monkeypatch.setattr(GR, "ALPHA", GR.binomial_upper(8, 8))
    assert not GR.wf3_primary(s)["passed"]                                    # p < ALPHA, strictly


def test_n1_floors_are_inclusive_and_counts_at_their_minimum(monkeypatch):
    s = n1_summary(18, 20, 19, 20)
    lo_c, lo_s = s["coverage"]["wilson95"][0], s["support"]["wilson95"][0]
    monkeypatch.setattr(GR, "N1_COVERAGE_FLOOR", lo_c)
    monkeypatch.setattr(GR, "N1_SUPPORT_FLOOR", lo_s)
    p = GR.n1_primary(s)
    assert p["resolved"] and p["passed"]                                      # exactly 20 of each, at the floors


def test_n1_summary_counts_coverage_support_and_marker_precision():
    rows = ([dict(triggered=True, negative_marker=True, manual_negation=True)] * 6
            + [dict(triggered=True, negative_marker=False, manual_negation=True)] * 3
            + [dict(triggered=True, negative_marker=False, manual_negation=False)] * 1
            + [dict(triggered=False, negative_marker=True, manual_negation=False)] * 2
            + [dict(triggered=False, negative_marker=False, manual_negation=False)] * 8)
    s = GR.n1_summary(rows)
    assert (s["coverage"]["k"], s["coverage"]["n"]) == (6, 8)
    assert (s["support"]["k"], s["support"]["n"]) == (9, 10)
    assert (s["marker_precision_report_only"]["k"], s["marker_precision_report_only"]["n"]) == (6, 10)
    assert s["false_trigger_rate_on_unnegated"] == dict(k=1, n=9)


def nh_sides(pooled, left, right, level=3.0, spots=0.):
    q = []
    for p, l, r in zip(pooled, left, right):
        q.append(dict(level={"pooled": level, "left": level, "right": level}, diff={"pooled": p, "left": l, "right": r}, spot=spots,
                      cores_min=1.))
    return dict(counts={}, questions=q)


def test_wf3_guard_checks_every_side_with_its_own_delta_and_the_upper_bound():
    z = [0.] * 6
    assert GR.wf3_guard(nh_sides(z, z, z))["passed"]
    assert not GR.wf3_guard(nh_sides(z, [.03] * 6, z))["passed"]            # left alone fails (above the span: upper > delta)
    assert not GR.wf3_guard(nh_sides(z, [.025] * 6, z))["passed"]           # inside 2 x delta, above delta
    g = GR.wf3_guard(nh_sides(z, [-.05, .05, .02, 0., .01, .03], z))         # mean .01 < delta, upper > delta: fails
    assert g["left"]["upper"] > GR.WRIST_DELTA["left"] > g["left"]["mean"] and not g["passed"]
    assert GR.wf3_guard(nh_sides([0.] * 5, [0.] * 5, [0.] * 5))["resolved"]  # exactly the minimum count


def test_wf3_and_n1_spotting_floors_are_inclusive(monkeypatch):
    g = GR.wf3_guard(nh_sides([0.] * 6, [0.] * 6, [0.] * 6, spots=-.03))
    monkeypatch.setattr(GR, "SPOT_FLOOR", g["spotting"]["mean"])
    assert GR.wf3_guard(nh_sides([0.] * 6, [0.] * 6, [0.] * 6, spots=-.03))["passed"]
    monkeypatch.undo()
    d = [-.06] * 10
    monkeypatch.setattr(GR, "N1_SPOT_CHANGED_FLOOR", -.06)
    assert GR.n1_guard(dict(captions=927, problem_count=0, spot_changed=d))["passed"]


def test_n1_guard_holds_the_whole_set_condition():
    g = GR.n1_guard(dict(captions=100, problem_count=0, spot_changed=[-.045] * 50))   # changed passes, whole -0.0225 fails
    assert g["spot_changed"] >= GR.N1_SPOT_CHANGED_FLOOR and g["spot_whole"] < GR.SPOT_FLOOR and not g["passed"]


def test_check_parts_refuses_other_rules_codes_phases_and_missing_parts():
    assert GR.PHASES == ("corpus", "n1", "decide")
    ok = {ph: dict(rule_sha256="r", code_digest="c", phase=ph) for ph in GR.PHASES[:-1]}
    GR.check_parts(ok, "r", "c")
    for ph in GR.PHASES[:-1]:
        for field, value in (("rule_sha256", "x"), ("code_digest", "x"), ("phase", "decide")):
            bad = {k: dict(v) for k, v in ok.items()}
            bad[ph][field] = value
            with pytest.raises(SystemExit):
                GR.check_parts(bad, "r", "c")
        with pytest.raises(SystemExit):
            GR.check_parts({k: v for k, v in ok.items() if k != ph}, "r", "c")


def test_guarded_writes_only_its_prefix_and_once():
    class Inner:
        def __init__(self, present):
            self.present, self.puts = present, []

        def exists(self, k):
            return self.present

        def get(self, k):
            return b"{}"

        def put(self, k, v):
            self.puts.append(k)
            return "sha"
    import wrist_freeze_read as WFR
    WFR.configure("A", None)
    g = GR.Guarded.__new__(GR.Guarded)
    g._s, g._w, g._allowed = Inner(False), Inner(False), WFR.allowed
    with pytest.raises(SystemExit):
        g.put(f"{GR.R20}/elsewhere.json", b"x")                                 # nothing stored there: refused by prefix alone
    g.put(f"{GR.OUT_PREFIX}/parts/corpus.json", b"x")
    assert g._w.puts == [f"{GR.OUT_PREFIX}/parts/corpus.json"]
    g._w = Inner(True)
    with pytest.raises(SystemExit):
        g.put(f"{GR.OUT_PREFIX}/parts/corpus.json", b"x")                       # write-once
    for prefix in (f"{GR.R20}/", f"{GR.R20}/wrist-freeze-read/", f"{GR.R20}/wrist-freeze-read/stage-b"):
        with pytest.raises(SystemExit):
            g.list(prefix)
    with pytest.raises(SystemExit):
        g.get(f"{GR.R20}/wrist-freeze-read/stage-bx.json")


def test_partitions_restores_and_corpus_items_refuses_other_partitions(monkeypatch):
    import asllrp_gloss_corpus as agc
    with GR.partitions(("test",)):
        assert agc.READ_PARTITIONS == ("test",)
    assert agc.READ_PARTITIONS == ("train", "val")
    monkeypatch.setattr(agc, "build_corpus", lambda u, p: ([dict(partition="val")], {}))
    with pytest.raises(SystemExit):
        GR.corpus_items([], [], ("train",))


def test_load_inputs_checks_the_pinned_files(tmp_path):
    a, b = tmp_path / "p.json", tmp_path / "u.json"
    a.write_text('{"pairs": []}')
    b.write_text('{"items": []}')
    with pytest.raises(SystemExit):
        GR.load_inputs(a, b)


def test_decide_adopts_n1_only_on_both_conditions_and_never_wf3():
    good_c = dict(n1=n1_summary(90, 100, 95, 100))
    good_n = dict(dm70=dict(captions=927, problem_count=0, spot_changed=[0.] * 56))
    v = GR.decide(dict(corpus=good_c, n1=good_n), dict(rule_sha256="r", declared="d", code_digest="c"))
    assert v["n1"]["adopted"] and not v["wf3"]["adopted"]
    v = GR.decide(dict(corpus=dict(n1=n1_summary(60, 100, 95, 100)), n1=good_n), dict(rule_sha256="r", declared="d", code_digest="c"))
    assert not v["n1"]["adopted"]
    bad_n = dict(dm70=dict(captions=927, problem_count=1, spot_changed=[0.] * 56))
    v = GR.decide(dict(corpus=good_c, n1=bad_n), dict(rule_sha256="r", declared="d", code_digest="c"))
    assert not v["n1"]["adopted"]


def test_partner_is_the_next_caption_cyclic():
    assert [GR.partner_index(i, 4) for i in range(4)] == [1, 2, 3, 0]


def test_n1_caption_problems_catch_each_check():
    s, out, *_ = n1_state("I don't like coffee.")
    stored = dict(recall=.5, recall_mismatched=.25)
    assert GR.n1_caption_problems(s, out, stored, True, (.5, .25)) == []
    assert GR.n1_caption_problems(s, out, stored, False, (.5, .25)) == ["RC0 v6's digest is not the stored one"]
    assert GR.n1_caption_problems(s, out, stored, True, (.5, .3)) == ["recogniser v2 does not reproduce the stored reading of RC0 v6"]
    from dataclasses import replace
    body = out.channels["body"]
    vals = body.values.copy()
    vals[:, :, :] += .05
    bad = replace(out, channels=dict(out.channels, body=replace(body, values=vals)))
    probs = GR.n1_caption_problems(s, bad, stored, True, (.5, .25))
    assert probs[0].startswith("channels differ") and "instrument v1's input differs" in probs
    assert "a wrist reading differs" in probs


def test_english_negation_word_is_independent_of_the_trigger():
    assert GR.english_negation_word("I don't like it.") and GR.english_negation_word("Nobody came.")
    assert not GR.english_negation_word("I like it.") and not GR.english_negation_word("Is it nice?")


# ---- run_verdict end to end on a fake store (review 2, B2) ----------------------------------------------------------------

class FakeStore:
    def __init__(self):
        self.objects = {}

    def stored(self, key):
        assert key.startswith(GR.OUT_PREFIX + "/")
        return self.objects.get(key)

    def put(self, key, data):
        assert key.startswith(GR.OUT_PREFIX + "/") and key not in self.objects
        self.objects[key] = data


def verdict_args(phase, work, **kw):
    import types
    return types.SimpleNamespace(phase=phase, declared="sha", work_dir=str(work), store="r2", pairs_file="p", utterances_file="u",
                                 part_sha256=kw.get("part_sha256"))


@pytest.fixture
def verdict_env(monkeypatch, tmp_path):
    calls = dict(partitions=[], declared=0)

    def declared(sha):
        calls["declared"] += 1
        assert sha == "sha"
        return sha
    monkeypatch.setattr(GR, "check_declared", declared)
    monkeypatch.setattr(GR, "declared_time", lambda: "2027-01-01 12:00")
    monkeypatch.setattr(GR, "code_digest", lambda: "digest")
    monkeypatch.setattr(GR, "environment", lambda: dict(python="x"))
    monkeypatch.setattr(GR, "load_inputs", lambda p, u: ([], []))

    def items(pairs, utts, names):
        calls["partitions"].append(names)
        return []
    monkeypatch.setattr(GR, "corpus_items", items)
    monkeypatch.setattr(GR, "n1_rows", lambda items: [dict(triggered=True, negative_marker=True, manual_negation=True)] * 30)
    monkeypatch.setattr(GR, "n1_dm70", lambda store: dict(captions=927, problem_count=0, spot_changed=[0.] * 56))
    return calls, FakeStore(), tmp_path


def test_run_verdict_reads_test_once_and_decides_from_printed_hashes(verdict_env, capsys):
    calls, store, work = verdict_env
    assert GR.run_verdict(verdict_args("corpus", work), store=store) == 0
    assert calls["partitions"] == [("test",)] and calls["declared"] == 1
    corpus_sha = capsys.readouterr().out.split()[-1]
    assert any(k.startswith(f"{GR.OUT_PREFIX}/started/corpus-") for k in store.objects)
    fresh = FakeStore()
    with pytest.raises(SystemExit):                                 # the local part exists: no second read, nothing put
        GR.run_verdict(verdict_args("corpus", work), store=fresh)
    assert fresh.objects == {} and calls["partitions"] == [("test",)]
    (work / "corpus.json").unlink()
    with pytest.raises(SystemExit):                                 # the stored part exists: no second read
        GR.run_verdict(verdict_args("corpus", work), store=store)
    assert calls["partitions"] == [("test",)]
    GR.run_verdict(verdict_args("n1", work), store=store)
    n1_sha = capsys.readouterr().out.split()[-1]
    with pytest.raises(SystemExit):
        GR.run_verdict(verdict_args("decide", work, part_sha256=f"corpus={corpus_sha}"), store=store)   # a hash missing
    with pytest.raises(SystemExit):
        GR.run_verdict(verdict_args("decide", work, part_sha256=f"corpus={corpus_sha},n1={'0' * 64}"), store=store)
    GR.run_verdict(verdict_args("decide", work, part_sha256=f"corpus={corpus_sha},n1={n1_sha}"), store=store)
    v = json.loads(store.objects[GR.VERDICT_KEY])
    assert v["n1"]["adopted"] and not v["wf3"]["adopted"] and v["rule_sha256"] == "sha" and v["code_digest"] == "digest"
    assert json.loads(store.objects[GR.part_key("corpus")])["environment"] == dict(python="x")


def test_run_verdict_decide_checks_the_parts(verdict_env, monkeypatch, capsys):
    calls, store, work = verdict_env
    GR.run_verdict(verdict_args("corpus", work), store=store)
    c = capsys.readouterr().out.split()[-1]
    GR.run_verdict(verdict_args("n1", work), store=store)
    n = capsys.readouterr().out.split()[-1]
    monkeypatch.setattr(GR, "code_digest", lambda: "other")
    with pytest.raises(SystemExit):
        GR.run_verdict(verdict_args("decide", work, part_sha256=f"corpus={c},n1={n}"), store=store)


def test_run_verdict_refuses_another_store_and_an_undeclared_rule(verdict_env, monkeypatch, tmp_path):
    import types
    args = types.SimpleNamespace(phase="corpus", declared="sha", work_dir=str(tmp_path / "w"), store="dir:/tmp/x", pairs_file="p",
                                 utterances_file="u", part_sha256=None)
    with pytest.raises(SystemExit):
        GR.run_verdict(args)
    monkeypatch.setattr(GR, "check_declared", lambda sha: (_ for _ in ()).throw(SystemExit("undeclared")))
    calls, store, work = verdict_env
    with pytest.raises(SystemExit):
        GR.run_verdict(verdict_args("corpus", work), store=store)
    assert calls["partitions"] == [] and not store.objects


def test_declared_constants():
    assert (GR.ALPHA, GR.N1_COVERAGE_FLOOR, GR.N1_SUPPORT_FLOOR, GR.N1_MIN_GOLD, GR.N1_MIN_TRIGGERED) == (.025, .70, .70, 20, 20)
    assert (GR.SPOT_FLOOR, GR.N1_SPOT_CHANGED_FLOOR, GR.MOTION_DRAWS) == (-.02, -.05, tuple(range(221, 229)))
    assert GR.PAIRS_SHA256.startswith("91c9f83f") and GR.UTTERANCES_SHA256.startswith("e703e6d1")


def test_n1_guard_with_no_marked_caption_passes():
    assert GR.n1_guard(dict(captions=927, problem_count=0, spot_changed=[]))["passed"]


def test_n1_rows_read_the_raw_tiers_and_the_sign_classes():
    its = [dict(rec=dict(english="I don't like it.", markers=[dict(tier="negative")]), markers=[], classes=["other"]),
           dict(rec=dict(english="I like it.", markers=[dict(tier="topic/focus")]), markers=[], classes=["negation"]),
           dict(rec=dict(english="Nobody came.", markers=[]), markers=[dict(tier="negative")], classes=["other"]),
           dict(rec=dict(english="Where did you eat?", markers=[dict(tier="wh question")]), markers=[], classes=["wh"])]
    rows = GR.n1_rows(its)
    assert [(r["triggered"], r["negative_marker"], r["manual_negation"]) for r in rows] == [
        (True, True, False), (False, False, True), (True, False, False), (False, False, False)]


def test_coverage_and_support_are_not_interchangeable():
    rows = ([dict(triggered=True, negative_marker=True, manual_negation=False)] * 5
            + [dict(triggered=False, negative_marker=True, manual_negation=False)] * 5
            + [dict(triggered=True, negative_marker=False, manual_negation=False)] * 1)
    s = GR.n1_summary(rows)
    assert (s["coverage"]["k"], s["coverage"]["n"], s["support"]["k"], s["support"]["n"]) == (5, 10, 5, 6)


def test_english_negation_word_reads_nt_contractions():
    assert GR.english_negation_word("They weren't here.") and GR.english_negation_word("It ain't so.")
    assert GR.english_negation_word("You oughtn't go.")                 # an n't contraction outside the fixed list


def test_pinned_refuses_other_bytes():
    class S:
        def get(self, k):
            return b"abc"
    assert GR.pinned(S(), "k", hashlib.sha256(b"abc").hexdigest()) == b"abc"
    with pytest.raises(SystemExit):
        GR.pinned(S(), "k", "0" * 64)


def test_guarded_stored_reads_only_its_own_keys_from_the_raw_store():
    class Inner:
        def __init__(self, v):
            self.v = v

        def exists(self, k):
            return True

        def get(self, k):
            return self.v
    g = GR.Guarded.__new__(GR.Guarded)
    g._s, g._w = Inner(b"cache"), Inner(b"raw")
    assert g.stored(f"{GR.OUT_PREFIX}/parts/n1.json") == b"raw"
    with pytest.raises(SystemExit):
        g.stored(f"{GR.R20}/other.json")


def test_manual_identity_compares_validity_too():
    s, out, *_ = n1_state("I don't like coffee.")
    from dataclasses import replace
    body = s.channels["body"]
    valid, conf, obs, vals = body.valid.copy(), body.confidence.copy(), body.observed.copy(), body.values.copy()
    valid[0, 0], conf[0, 0], obs[0, 0] = False, 0., False
    vals[0, 0] = 0.
    bad = replace(out, channels=dict(out.channels, body=replace(body, valid=valid, confidence=conf, observed=obs, values=vals)))
    assert "body.valid" in N1.manual_identity(s, bad)


def test_wf3_never_accepts_a_non_moving_firing():
    rows, words = plan_of("You live where?")
    assert not WF.wf3_plan("You live where?", rows, words)[1]["sentences"]
