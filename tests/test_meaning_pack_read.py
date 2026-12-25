"""The meaning pack (signtranslator/generation/meaning_pack.py) and its read (scripts/meaning_pack_read.py, runpod/fleet/meaning_pack_read.sh,
reports/meaning_pack_rule.md, unfinished until declared): the clock mapping, the inability fallback and the name spelling (adversarial cases
included), the forms' selections and frames under either base timing, the meaning precondition, the store's hygiene, the base's switch, the
four strata, copies, the per-draw control, the primary and every guard, void and refusals, the rule file's declarability, mutants of the
decision, timing and hygiene code, and the job. No R2, no GPU, no instrument."""
import hashlib
import json
import re
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import modality_read as M  # noqa: E402
import stacked_read as S  # noqa: E402
import timed_vocab_read as TVR  # noqa: E402
import timing_floor_cap_read as TFC  # noqa: E402
import meaning_pack_read as X  # noqa: E402
import vocab_gate as G  # noqa: E402
from signtranslator.generation import compositional_grammar as cg  # noqa: E402
from signtranslator.generation import meaning_pack as MP  # noqa: E402
from signtranslator.generation import timed_vocabulary as TVL  # noqa: E402
from signtranslator.generation import timing_floor_cap as TFL  # noqa: E402
from signtranslator.generation import vocabulary_expansion as VE  # noqa: E402
from signtranslator.generation.compositional import selection_details  # noqa: E402
from signtranslator.planning import meaning_trace as mt  # noqa: E402

JOB = ROOT / "runpod/fleet/meaning_pack_read.sh"
SOURCE = (ROOT / "scripts/meaning_pack_read.py").read_text()
LIBRARY = (ROOT / "signtranslator/generation/meaning_pack.py").read_text()
DECLARED = "a" * 64
R20 = X.R20
WORDS = dict(future=1., must=1., maybe=1., go=1.2, home=1.5, house=1., not_=1.1, should=1., cook=1.3, rice=1., eat=1.4, big=1., dog=1.6,
             three=2.2, one=2.1, time=1.1, morning=1.2, afternoon=1.3, night=1., seven=1.4, nine=1.2, five=1.3, thirty=1.5, cannot=1.2,
             can=1., bus=1.2, leave=1.1, come=1.2, party=1.3, wait=1.1, hour=1., my=.9, brother=1.2, live=1., office=1.1, america=1.4,
             new=1., school=1.2, golf=1.1, noon=1.)
VOCAB = {("not" if w == "not_" else w): s for w, s in WORDS.items()} | {c: 1.5 for c in "abcdefghijklmnopqrstuvwxyz"}
V1 = dict(fix_targets=["future", "maybe", "not", "should", "three", "one", "time", "morning", "afternoon", "seven", "nine", "cannot"], admitted={})
UNION = dict(fix_targets=V1["fix_targets"] + ["must"])
OPTIONS = M.arm_options(V1, UNION)
TIMING = dict(sentence_seconds={"go": .3}, annotated={"not": .15, "three": .1, "one": .1, "home": .9, "time": .3, "seven": .25}, ratio=.39,
              trimmed_over_annotated=2.9375, floor=.1668, ceiling=.4671, gap=.1668, default_seconds=.2336)
FRACTIONS = dict(entries={"go": (.3, .6), "three": (.2, .8), "one": (.25, .75)}, all=(.275, .65))
BUNDLE = dict(model=dict(timing=TIMING), plan_model=dict(timing=TIMING), duration=dict(intercept=-.083, slope=.3691), fractions=FRACTIONS)
RES = dict(r10=VOCAB, vocab=VOCAB, options=OPTIONS,
           pack_options={"v1": dict(OPTIONS["A"]), "union": dict(OPTIONS["A"], fix_targets=frozenset(UNION["fix_targets"]))})
GR = cg.gap_ratio(TIMING)
A, U = RES["pack_options"]["v1"], RES["pack_options"]["union"]


def words(text, opts=None, **kw):
    return VE.words_and_groups(MP.pack_selection(text, VOCAB, U if opts is None else opts, **kw))[0]


def trace(text, opts=None, **kw):
    return mt.meaning_trace(text, MP.pack_selection(text, VOCAB, U if opts is None else opts, **kw), version="v2")


# ---- the planner: nothing changes with every component off -----------------------------------------------------------------------

TEXTS = ["The bus leaves at 7 o'clock.", "Meet me at 7:30 p.m. tomorrow.", "Class at 9 am.", "We will have to wait for an hour.",
         "She can't come to the party tonight.", "My brother lives in Chicago.", "DAVID: I met Sarah Jones in Chicago.", "Dr. Smith's office.",
         "Run 3:45 minutes.", "This is Julio Nutt at the Jim McLean Golf School.", "I don't eat rice.", "Can't you see?", "", "at 10am", "!!!",
         "I couldn't swim.", "It couldn't be easier.", "We go home at 9:00 am", "$7:30 dinner", "The score was 1:30:15.", "Here is one dog."]


@pytest.mark.parametrize("text", TEXTS)
def test_with_every_component_off_the_selection_is_the_free_fixes_or_the_official_one(text):
    assert MP.pack_selection(text, VOCAB, A) == VE.expanded_selection(text, VOCAB, **A)
    assert MP.pack_selection(text, VOCAB, None) == selection_details(text, VOCAB)
    rows, w, g = X.selection(text, RES, X.BASE)
    assert rows == M.selection(text, VOCAB, OPTIONS["A"])[0] == MP.pack_selection(text, VOCAB, A)
    for comps in ((), ("modality",), ("clock",), ("names",), ("modality", "clock", "names")):
        rows = MP.pack_selection(text, VOCAB, U, **{c: True for c in comps})
        assert [t for r in rows for t in (r.get("tokens") or ())] == [t["text"] for t in mt.tokens_of(text)] if text.strip("!") else True


def test_the_pack_refuses_its_options_twice():
    with pytest.raises(ValueError):
        MP.pack_selection("x", VOCAB, dict(A, modality=True))
    with pytest.raises(ValueError):
        MP.pack_selection("x", VOCAB, dict(A, spelling={"lexicon": {}}))


# ---- C: clock times ------------------------------------------------------------------------------------------------------------

def spans(text):
    return [(s["hour"], s["minute"], s["period"], s["kind"]) for s in MP.clock_spans(mt.tokens_of(text))]


@pytest.mark.parametrize("text,want", [
    ("The bus leaves at 7 o'clock.", [(7, 0, None, "o'clock")]), ("seven o'clock", [(7, 0, None, "o'clock")]),
    ("Meet at 7:30 p.m.", [(7, 30, "pm", "hh:mm")]), ("at 9 am", [(9, 0, "am", "h period")]), ("at 5pm", [(5, 0, "pm", "h period")]),
    ("at 10:15am", [(10, 15, "am", "hh:mm")]), ("at 19:30", [(19, 30, None, "hh:mm")]), ("at 3 p.m. and 4 a.m.", [(3, 0, "pm", "h period"),
                                                                                                                 (4, 0, "am", "h period")]),
    ("7 o'clock p.m.", [(7, 0, "pm", "o'clock")]), ("0:05", [(0, 5, None, "hh:mm")]),
])
def test_clock_spans_find_unambiguous_times(text, want):
    assert spans(text) == want


@pytest.mark.parametrize("text", [
    "Run 3:45 minutes.", "The record is 1:30:15.", "$7:30 dinner", "13 o'clock", "0 o'clock", "at 7", "ratio 2:1", "I am here", "a.m. news",
    "five p", "at 07 o'clock", "at 25:00", "at 7:60", "at 13 pm", "at 19:30 pm", "Ages 5 am", "2.7:30", "at 00pm", "4:30 laps", "3/4 cup",
    "the 1:15 pace", "at 12:3",
])
def test_clock_spans_refuse_ambiguous_or_malformed_ones(text):
    got = spans(text)
    assert got == [] or text == "Ages 5 am", (text, got)       # "5 am" after a number is read as a time: the trace reads "am" as its unit too


def test_period_labels():
    assert [MP.period_label(p, h) for p, h in (("am", 9), ("am", 12), ("pm", 12), ("pm", 3), ("pm", 7), ("pm", 13), (None, 7), ("am", 0))] == \
        ["morning", "midnight", "noon", "afternoon", "night", None, None, None]


def test_the_clock_maps_a_time_whole_with_time_before_the_number():
    assert words("The bus leaves at 7 o'clock.", clock=True) == ["bus", "leave", "time", "seven"]
    tr = trace("The bus leaves at 7 o'clock.", clock=True)
    assert tr["guard"]["status"] == "complete" and trace("The bus leaves at 7 o'clock.")["guard"]["status"] == "incomplete"
    assert words("Class at 9 am.", clock=True) == ["class" if "class" in VOCAB else "time", "nine", "morning"][-3:]
    assert words("at 3 p.m.", clock=True) == ["time", "three", "afternoon"]
    assert words("at 7 pm", clock=True) == ["time", "seven"]                       # NIGHT is no target: the period's rows are kept, unsigned
    assert "unit" in mt.describe(trace("at 7 pm", clock=True))
    assert words("at 7:00 p.m.", clock=True) == ["time", "seven"]


def test_the_clock_maps_nothing_it_cannot_sign_whole():
    assert words("at 7:30", clock=True) == words("at 7:30")                         # THIRTY is no target: TIME SEVEN would state another time
    assert words("at 5 o'clock", clock=True) == words("at 5 o'clock")               # FIVE is no target
    assert words("at 10am", clock=True) == words("at 10am")
    no_time = dict(U, fix_targets=frozenset(U["fix_targets"]) - {"time"})
    assert words("at 7 o'clock", no_time, clock=True) == words("at 7 o'clock", no_time)
    assert words("Run 3:45 minutes.", clock=True) == words("Run 3:45 minutes.")


def test_minutes_under_ten_need_zero_whole_or_nothing():
    assert words("at 7:01", clock=True) == words("at 7:01")                         # ZERO is no target: the time stays unmapped
    zero = dict(U, fix_targets=frozenset(U["fix_targets"]) | {"zero"})
    vocab_zero = dict(VOCAB, zero=1.)
    got = VE.words_and_groups(MP.pack_selection("at 7:01", vocab_zero, zero, clock=True))[0]
    assert got == ["time", "seven", "zero", "one"]
    assert VE.words_and_groups(MP.pack_selection("at 7:00", vocab_zero, zero, clock=True))[0] == ["time", "seven"]
    assert VE.words_and_groups(MP.pack_selection("at 7:05", vocab_zero, zero, clock=True))[0] == \
        VE.words_and_groups(MP.pack_selection("at 7:05", vocab_zero, zero))[0]           # FIVE is no target


def test_an_hour_the_official_selection_kept_needs_no_target():
    vocab_targets = dict(U, fix_targets=frozenset(U["fix_targets"]) - {"seven"})
    assert words("seven o'clock", vocab_targets, clock=True) == ["time", "seven"]  # SEVEN is the official selection's own sign
    assert words("at 7 o'clock", vocab_targets, clock=True) == words("at 7 o'clock", vocab_targets)


def test_clock_rows_hold_the_spans_tokens_once():
    rows = MP.pack_selection("We go home at 9:00 am", VOCAB, U, clock=True)
    clock = [r for r in rows if r.get("via") == MP.CLOCK_VIA]
    assert [(r["entry"], r["rule"], r["tokens"]) for r in clock] == [("time", "time", ["9", "00"]), ("nine", "hour", []), ("morning", "period", ["am"])]
    assert MP.pack_statistics(rows) == dict(modality=0, clock_spans=1, clock_rows=3, spelled_words=0, letters=0)


# ---- M: the inability fallback --------------------------------------------------------------------------------------------------

def test_cant_is_one_cannot_sign_when_can_fails_the_gate():
    assert words("She can't come to the party.") == ["she", "not", "come", "party"][-3:] or "not" in words("She can't come to the party.")
    assert words("She can't come to the party.", modality=True) == ["cannot", "come", "party"]
    tr = trace("She can't come to the party.", modality=True)
    assert tr["guard"]["status"] == "complete"
    row = next(r for r in MP.pack_selection("I couldn't swim.", VOCAB, U, modality=True) if r.get("fallback") == "inability")
    assert row["entry"] == "cannot" and row["mapped"] and row["rule"] == "inability_past"
    row = next(r for r in MP.pack_selection("She can't come.", VOCAB, U, modality=True) if r.get("fallback") == "inability")
    assert not row["mapped"] and row["rule"] == "inability"


@pytest.mark.parametrize("text", ["Can't you see?", "It couldn't be easier.", "The sauce couldn't burn.", "I can't help but laugh.",
                                  "It can't be true.", "That can't be right.", "There can't be two.", "You can't have seen it.",
                                  "She couldn't have known.", "I can't help laughing.", "I can't help it.", "We can't help but smile.",
                                  "I can't really help it.", "It just can't be true.", "It just can't happen.", "You can't possibly have seen it.", "You can't be serious."])
def test_the_fallback_never_signs_an_asking_or_unsure_nt(text):
    assert not any(r.get("fallback") == "inability" for r in MP.pack_selection(text, VOCAB, U, modality=True)), text


def test_the_fallback_still_signs_an_inability_with_an_adverb():
    assert words("She just can't come.", modality=True) == ["cannot", "come"]
    assert words("She can't really swim.", modality=True)[:1] == ["cannot"]


def test_inputs_refuse_on_any_base_refusal_but_a_missing_verdict(monkeypatch):
    import parent_controls as PC
    monkeypatch.setattr(PC, "check_gpu", lambda gpu: None)
    monkeypatch.setattr(TFC, "rc0_config", lambda: {})
    monkeypatch.setattr(X, "open_store", lambda spec: DictStore({X.TSTAR_VERDICT_KEY: b"{}"}))
    monkeypatch.setattr(X, "base_timing", lambda store: (_ for _ in ()).throw(SystemExit("not before")))
    with pytest.raises(SystemExit, match="not before"):
        X.run_inputs(types.SimpleNamespace(expect_gpu="x", store="x", set_file="unused", upload_set=False))


def test_the_fallback_also_signs_cant_without_the_contraction_fix():
    no_fix = dict(U, contractions=False)
    assert words("She can't come.", no_fix, modality=True) == ["cannot", "come"]


def test_the_fallback_needs_cannot_allowed_and_leaves_a_signed_can_alone():
    no = dict(U, fix_targets=frozenset(U["fix_targets"]) - {"cannot"})
    assert words("She can't come.", no, modality=True) == words("She can't come.", no)
    can = dict(U, fix_targets=frozenset(U["fix_targets"]) | {"can"})
    rows = MP.pack_selection("She can't come.", VOCAB, can, modality=True)
    assert not any(r.get("fallback") for r in rows) and "can" in VE.words_and_groups(rows)[0]


# ---- S: names --------------------------------------------------------------------------------------------------------------------

def spelled(text, **kw):
    return [r["entry"] for r in MP.pack_selection(text, VOCAB, U, names=True, **kw) if r["kind"] == "spelled"]


def test_names_are_spelled_from_high_precision_evidence_only():
    assert spelled("My brother lives in Chicago.") == ["chicago"]
    assert spelled("DAVID: I met Sarah Jones.") == ["david", "sarah"]               # 5 + 5 letters; JONES would pass the 12-letter budget
    assert spelled("This is Julio Nutt at the Jim McLean Golf School.") == ["jim"]  # capitalised-only words never: GOLF, SCHOOL, MCLEAN
    assert spelled("Dr. Smith's office.") == ["smith"]                               # a gazetteer surname: the title's own rule is not reached
    assert spelled("We met Dr. Nutt today.") == ["nutt"]                             # a title's name, not the title
    assert spelled("We met Mr. Brown today.") == ["brown"]
    assert spelled("I love Bob.") == [] and spelled("We met Quick Mask.") == []      # a homograph or a capitalised label: never
    assert spelled("I live in America.") == []                                       # the vocabulary signs it: never replaced
    assert spelled("I moved to New York.") == ["york"]                               # NEW is kept as the official selection signed it


def test_spelling_respects_letters_length_and_rows():
    assert spelled("My brother lives in Chicago.", letters="chicgo") == []           # A not allowed
    assert spelled("My brother lives in Chicago.", letters="chicago") == ["chicago"]
    assert spelled("We visited Massachusetts.") == []                                # 13 letters
    rows = MP.pack_selection("We visited Ohio and Utah and Iowa and Texas.", VOCAB, U, names=True)
    assert [r["entry"] for r in rows if r["kind"] == "spelled"] == ["ohio", "utah", "iowa"]       # 12 letters: TEXAS skipped
    w, g = VE.words_and_groups(MP.pack_selection("My brother lives in Chicago.", VOCAB, U, names=True))
    assert w[-7:] == list("chicago") and g[-7:] == [0] * 7 and all(x is None for x in g[:-7])
    assert trace("My brother lives in Chicago.", names=True)["guard"]["status"] == "complete"
    assert trace("My brother lives in Chicago.")["guard"]["status"] == "incomplete"
    assert MP.name_tokens(mt.tokens_of("José Smith")) == {2: "gazetteer"} if len(mt.tokens_of("José Smith")) == 3 else True


def test_name_tokens_follow_the_detector_not_capitals():
    toks = mt.tokens_of("This is Julio Nutt at the Jim McLean Golf School in New York.")
    names = MP.name_tokens(toks)
    assert sorted(toks[j]["text"] for j in names) == ["jim", "new", "york"]
    assert set(names.values()) == {"gazetteer"}


# ---- the read: selections, frames ----------------------------------------------------------------------------------------------

READ_TEXTS = ["I don't eat rice.", "The big dog.", "We will go home.", "I have 3 dogs at home.", "one", "The bus leaves at 7 o'clock.",
              "She can't come to the party.", "My brother lives in Chicago.", "We have to cook rice at 9 am.", "Sarah and Bob go home.", "Here is one dog."]


@pytest.mark.parametrize("timing", X.BASE_TIMINGS)
@pytest.mark.parametrize("text", READ_TEXTS)
def test_each_sentences_record_holds_the_rule_and_the_base_is_rc0(text, timing):
    rec = X.timing_record(text, RES, BUNDLE, timing)
    assert X.check_timing(rec) == []
    tv = TVR.timing_record(text, RES, BUNDLE)
    base = rec["forms"][X.BASE]
    assert base["words"] == tv["forms"]["B+F+Vt"]["words"] and rec["official"]["frames"] == tv["official"]["frames"]
    if timing == "vt":
        assert base["frames"] == tv["forms"]["B+F+Vt"]["frames"]
    else:
        assert base["frames"] == TFC.timing_record(text, RES, BUNDLE)["frames"]["B+F+Vt*"]
    for f in X.FORMS:
        x = rec["forms"][f]
        assert x["frames"] >= rec["official"]["frames"] and x["n"] == X.lexical_units(x["words"], x["groups"])
        if x["n"] and rec["official"]["n"] and timing == "vt":            # V_t: density in lexical units never above the official
            assert x["n"] * rec["official"]["frames"] <= rec["official"]["n"] * x["frames"] or x["words"] == rec["official"]["words"]


def test_the_spelled_body_is_the_spelled_plans():
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(1, 10))
        w = [float(x) for x in rng.uniform(.1, 1., n)]
        groups, g, k = [None] * n, 0, 0
        while k < n:
            if rng.random() < .4:
                L = int(rng.integers(2, 5))
                for j in range(k, min(n, k + L)):
                    groups[j] = g
                g += 1
                k += L
            else:
                k += 1
        body = X.spelled_body(w, groups, GR)
        plan = VE.spelled_fitted_plan(w, groups, GR, 10.)
        assert body * 24 == pytest.approx(plan["body_planned"], abs=.01)
        if all(x is None for x in groups):
            assert body == pytest.approx(TVL.body_weight(w, GR))
    assert X.lexical_units(["go", "c", "a", "t", "dog"], [None, 0, 0, 0, None]) == 3 and X.lexical_units([], []) == 0
    assert X.lexical_units(list("abcd"), [0, 0, 1, 1]) == 2


def test_the_floor_holds_letters_at_the_fraction_of_their_slot_and_is_the_smallest():
    assert X.letter_cores([None, 0, 0, 0, None, 1, 1]) == [None, 12, 12, 13, None, 12, 13]   # 0.54 s slots, less the 1-frame bridge but the last
    assert X.letter_cores([0] * 5) == [9, 9, 9, 9, 10] and X.letter_cores([0] * 4) == [11, 11, 11, 12]
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = int(rng.integers(3, 9))
        w = [float(x) for x in rng.uniform(.1, 1., n)]
        groups = [None] + [0] * (n - 2) + [None]
        cores = [int(rng.integers(3, 40))] + X.letter_cores(groups)[1:-1] + [int(rng.integers(3, 40))]
        base = int(rng.integers(1, 120))
        F = X.floored(w, groups, GR, cores, base)
        need = [TFL.floor_need(c) for c in cores]
        assert F >= base and all(c >= k for c, k in zip(X.plan_cores(w, groups, GR, F), need))
        if F > base:
            assert any(c < k for c, k in zip(X.plan_cores(w, groups, GR, F - 1), need))
    assert X.floored([.8], [None], GR, [25], 12) == TFL.floored_frames([.8], GR, [25], 12) == 25
    assert X.floor_list([25], [None]) == [25] and X.floor_list([25, 13], [0, 0]) == [10, 5]


def test_form_frames_follow_v_t_then_t_star():
    off = dict(frames=60, n=2, w=1.2, words=["go", "home"])
    vt = X.form_frames(off, ["go", "home", "future"], [None] * 3, [.3, .9, .4], GR, [10, 20, 12], timing="vt")
    assert vt["frames"] == TVL.timed_frames(60, 2, 1.2, 3, vt["w"]) and vt["frames"] == vt["vt_frames"]
    ts = X.form_frames(off, ["go", "home", "future"], [None] * 3, [.3, .9, .4], GR, [10, 20, 12], timing="tstar")
    assert ts["frames"] == TFL.star_frames(60, vt["frames"], [.3, .9, .4], GR, [10, 20, 12])
    same = X.form_frames(off, ["go", "home"], [None, None], [.3, .9], GR, [10, 20], timing="vt")
    assert same["frames"] == 60
    sp = X.form_frames(off, ["go", "home", "c", "a", "t"], [None, None, 0, 0, 0], [.3, .9, .5, .5, .5], GR, [10, 20, 13, 13, 13], timing="vt")
    assert sp["n"] == 3 and sp["w"] == round(X.spelled_body([.3, .9, .5, .5, .5], [None, None, 0, 0, 0], GR), 6)
    with pytest.raises(ValueError):
        X.form_frames(off, ["go"], [None], [.3], GR, [10], timing="other")


def test_the_timing_check_names_every_breach():
    rec = X.timing_record("We have to cook rice at 9 am.", RES, BUNDLE, "vt")
    assert X.check_timing(rec) == []
    for change, needle in ((lambda r: r["forms"][X.BASE].__setitem__("frames", r["forms"][X.BASE]["frames"] + 1), f"{X.BASE}: not the rule's"),
                           (lambda r: r["forms"][X.ARM].__setitem__("frames", r["forms"][X.ARM]["frames"] + 1), f"{X.ARM}: not the rule's"),
                           (lambda r: r["forms"][X.ARM]["cores"].pop(), "differ in number"),
                           (lambda r: r["forms"][X.SPELLED].__setitem__("frames", 1), "shorter than the official"),
                           (lambda r: r["forms"][X.BASE].__setitem__("words", ["eat"]), "kept in order"),
                           (lambda r: r["official"].__setitem__("n", 9), "official count")):
        bad = json.loads(json.dumps(rec))
        change(bad)
        assert any(needle in m for m in X.check_timing(bad)), needle


def test_the_floor_check_catches_an_unfloored_record_even_when_the_rule_is_patched(monkeypatch):
    text = "We will go home."
    good = X.timing_record(text, RES, BUNDLE, "tstar")
    assert X.check_timing(good) == []
    monkeypatch.setattr(TFL, "floored_frames", lambda w, g, c, base, *a, **k: base)
    bad = X.timing_record(text, RES, BUNDLE, "tstar")
    if bad["forms"][X.BASE]["frames"] != good["forms"][X.BASE]["frames"]:
        assert any("below its floor" in m for m in X.check_timing(bad))


# ---- the meaning precondition ---------------------------------------------------------------------------------------------------

def mrec(base_missing, arm_missing, conflicts=(0, 0), crit=4, stratum="natural", changes=True):
    def m(missing, c):
        return dict(critical=crit, missing=len(missing), uncertain=0, conflicts=c, status="incomplete" if missing or c else "complete",
                    missing_items=list(missing), by_type={"modality": dict(critical=crit, missing=len(missing), uncertain=0)})
    forms = {f: dict(words=["go"], groups=[None], frames=100, meaning=m(base_missing, conflicts[0])) for f in X.FORMS}
    forms[X.ARM] = dict(words=["go", "must"] if changes else ["go"], groups=[None, None] if changes else [None], frames=110,
                        meaning=m(arm_missing, conflicts[1]))
    return dict(official=dict(frames=100), forms=forms, stratum=stratum)


def test_the_meaning_precondition_needs_completeness_to_rise_and_no_sentence_to_regress():
    nat = [mrec(["modality:1:1"], []), mrec([], [], changes=False)]
    ch = [mrec(["modality:1:1", "number:3:3"], ["number:3:3"], stratum="changed")]
    pre = X.meaning_precondition(nat, ch)
    assert pre["passes"] and pre["changed_subset"]["arm"]["complete_share"] > pre["changed_subset"]["base"]["complete_share"]
    assert not X.meaning_precondition(nat, [mrec(["a"], ["a"], stratum="changed")])["passes"]                # no gain on the changed subset
    assert not X.meaning_precondition(nat + [mrec([], ["number:3:3"])], ch)["passes"]                       # a new missing item
    assert not X.meaning_precondition(nat + [mrec([], [], conflicts=(0, 1))], ch)["passes"]                 # an added conflict
    assert not X.meaning_precondition([mrec(["a"], ["a"])], ch)["passes"]                                   # no gain on the natural set
    with pytest.raises(SystemExit, match="meaning precondition"):
        X.check_preconditions([mrec(["a"], ["a"])], ch)
    c = X.completeness([mrec(["a", "b"], ["a"]), dict(mrec([], []), forms={f: dict(words=[], groups=[], frames=1, meaning=None) for f in X.FORMS})],
                       X.ARM)
    assert c["untraced"] == 1 and c["critical"] == 4 and c["missing"] == 1 and c["complete_share"] == .75


def test_the_length_precondition_allows_one_point_over_the_base():
    def rec(fb, fa):
        return dict(official=dict(frames=100), forms={X.BASE: dict(frames=fb), X.ARM: dict(frames=fa)})
    ok = [rec(100, 210)] + [rec(100, 100)] * 199
    assert X.length_precondition(ok)["passes"]                                       # 0.5% over a base 0%: within one point
    bad = [rec(100, 210)] * 3 + [rec(100, 100)] * 197
    assert not X.length_precondition(bad)["passes"]                                  # 1.5%


def test_meaning_records_count_critical_items_per_type():
    rows = MP.pack_selection("We have to cook rice at 7 o'clock.", VOCAB, U)
    m = X.meaning_record("We have to cook rice at 7 o'clock.", rows)
    assert m["critical"] == 3 and m["missing"] == 2 and m["by_type"]["modality"]["missing"] == 1 and m["by_type"]["unit"]["missing"] == 1
    rows = MP.pack_selection("We have to cook rice at 7 o'clock.", VOCAB, U, modality=True, clock=True)
    m2 = X.meaning_record("We have to cook rice at 7 o'clock.", rows)
    assert m2["missing"] == 0 and m2["uncertain"] == 1 and m2["status"] == "uncertain"


# ---- the base's switch ------------------------------------------------------------------------------------------------------------

class DictStore:
    def __init__(self, d):
        self.d = d

    def exists(self, k):
        return k in self.d

    def get(self, k):
        return self.d[k]


def test_the_base_is_the_t_star_verdicts_and_waits_for_it(monkeypatch):
    monkeypatch.setattr(X, "stored_time", lambda store, key: "2026-12-26T01:00:00Z")
    early = "2026-12-25 22:00 UTC"
    with pytest.raises(SystemExit, match="waits"):
        X.base_timing(DictStore({}), declared=early)
    kind, rule = f"{TFC.PROBE}-verdict", X.TSTAR_RULE_SHA256
    for body, want in ((dict(kind=kind, void=False, adopted=True), "tstar"), (dict(kind=kind, void=False, adopted=False), "vt"),
                       (dict(kind=kind, void=True, adopted=False), "vt"), (dict(kind=kind, void=True, adopted=True), "vt"),
                       (dict(kind=kind, adopted=True), "vt")):
        raw = json.dumps(dict(body, declared_rule_sha256=rule)).encode()
        got = X.base_timing(DictStore({X.TSTAR_VERDICT_KEY: raw}), declared=early)
        assert got["timing"] == want and got["verdict_sha256"] == hashlib.sha256(raw).hexdigest(), body
        assert got["rule_declared"] == early and got["verdict_stored"] == "2026-12-26T01:00:00Z" and got["void"] == bool(body.get("void"))
    good = json.dumps(dict(kind=kind, void=False, adopted=True, declared_rule_sha256=rule)).encode()
    with pytest.raises(SystemExit, match="not the timing floor"):
        X.base_timing(DictStore({X.TSTAR_VERDICT_KEY: json.dumps(dict(kind="other", void=False, adopted=True, declared_rule_sha256=rule)).encode()}),
                      declared=early)
    with pytest.raises(SystemExit, match="not the declared T"):
        X.base_timing(DictStore({X.TSTAR_VERDICT_KEY: json.dumps(dict(kind=kind, void=False, adopted=True, declared_rule_sha256="b" * 64)).encode()}),
                      declared=early)
    for late in ("2026-12-26 01:00 UTC", "2026-12-26 02:00 UTC"):
        with pytest.raises(SystemExit, match="not before"):
            X.base_timing(DictStore({X.TSTAR_VERDICT_KEY: good}), declared=late)
    monkeypatch.setattr(X, "declared_time", lambda rule=None: None)
    with pytest.raises(SystemExit, match="unknown"):
        X.base_timing(DictStore({X.TSTAR_VERDICT_KEY: good}))
    monkeypatch.setattr(X, "stored_time", lambda store, key: None)
    with pytest.raises(SystemExit, match="unknown"):
        X.base_timing(DictStore({X.TSTAR_VERDICT_KEY: good}), declared=early)
    assert X.utc("2026-12-26 00:30 UTC") < X.utc("2026-12-26T00:31:00Z")
    with pytest.raises(ValueError):
        X.utc("yesterday")


def test_stored_time_reads_a_directory_store(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    st = X.Store(DirectoryStore(tmp_path / "s"))
    st.put(f"{X.PREFIX}/x.json", b"1")
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", X.stored_time(st, f"{X.PREFIX}/x.json"))
    assert X.stored_time(DictStore({}), "k") is None


# ---- hygiene ------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("key", [
    f"{R20}/timing-floor-cap-read/draws/draw201/run-draw201.json", f"{R20}/timing-floor-cap-read/inputs/plan.json",
    f"{R20}/timing-floor-cap-read/inputs/entries.json", f"{R20}/timing-floor-cap-read/logs/x.log", f"{R20}/timing-floor-cap-read/caches/draw201/index.json",
    f"{R20}/timed-vocab-read/verdict.json", f"{R20}/timed-vocab-read/draws/draw201/run-draw201.json", f"{R20}/timed-vocab-read/inputs/plan.json",
    f"{R20}/timed-vocab-read/caches/draw233/index.json", f"{R20}/stacked-read/verdict.json", f"{R20}/modality-read/verdict.json",
    f"{R20}/reserve.json", "acquisition/x/reserve/y.json", f"{R20}/w5-variants/w5-verdict.json",
    "acquisition/2026-10-30-v1/2m-flores-asl/files/data/devtest/devtest_1000_0.MOV",
])
def test_the_store_refuses_every_outcome_and_held_back_key(key):
    assert not X.allowed(key)


@pytest.mark.parametrize("key", [
    f"{R20}/stacked-read/caches/draw201/index.json", f"{R20}/timed-vocab-read/caches/draw232/states/ab-s3.npz", TVR.SET_KEY, TVR.CHANGED_KEY,
    X.TIMED_EXTRA[0], M.SET_KEY, M.GATE_V1[0], M.GATE_V2[0], G.D20[0], M.C20[0], TFC.SET_KEY, TFC.CHANGED_KEY, TFC.CAPPED_KEY,
    X.TSTAR_VERDICT_KEY, f"{X.PREFIX}/draws/draw201/control.json", G.R10[0], X.OPENASL[0], S.A10_SHARD[0], S.A10_CACHE[0],
])
def test_the_store_allows_the_reads_inputs(key):
    assert X.allowed(key)


def test_the_guarded_store_refuses_reads_and_writes_outside(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    inner = DirectoryStore(tmp_path / "s")
    inner.put(f"{TFC.PREFIX}/inputs/plan.json", b"{}")
    store = X.Store(inner)
    for fn in (lambda: store.get(f"{TFC.PREFIX}/inputs/plan.json"), lambda: store.list(f"{TFC.PREFIX}/draws/"),
               lambda: store.put(f"{TFC.PREFIX}/verdict.json", b"{}"), lambda: store.put(f"{R20}/x.json", b"{}")):
        with pytest.raises(SystemExit):
            fn()
    store.put(f"{X.PREFIX}/inputs/x.json", b"1")
    assert store.get(f"{X.PREFIX}/inputs/x.json") == b"1"


# ---- the sets ------------------------------------------------------------------------------------------------------------------

def oasl(vid, yid, text, split="train"):
    return {"vid": vid, "yid": yid, "raw-text": text, "split": split}


def test_the_exclusions_add_the_t_star_sets(monkeypatch):
    monkeypatch.setattr(TFC, "exclusions", lambda store: ({"d20": {"x"}}, {"Y"}))
    bodies = {TFC.SET_SHA: dict(records=[dict(text=f"n {i}") for i in range(800)]), TFC.CHANGED_SHA: dict(records=[dict(text=f"c {i}") for i in range(300)]),
              TFC.CAPPED_SHA: dict(records=[dict(text=f"k {i}") for i in range(100)])}
    monkeypatch.setattr(G, "pinned", lambda store, pin: json.dumps(bodies[pin[1]]).encode())
    texts, videos = X.exclusions(None)
    assert (len(texts["tstar-natural"]), len(texts["tstar-changed"]), len(texts["tstar-capped"])) == (800, 300, 100) and videos == {"Y"}
    bodies[TFC.CAPPED_SHA]["records"].pop()
    with pytest.raises(SystemExit, match="not 100"):
        X.exclusions(None)


def test_the_four_strata_are_disjoint_hashed_and_selected_by_text_only():
    base = ["I don't eat rice.", "The big dog.", "We have to go home.", "My brother lives in Chicago.", "The bus leaves at 7 o'clock.", "We eat rice."]
    rows = [oasl(f"v{i}", f"y{i % 60}", t) for i, t in enumerate(base * 300)]
    memo = X.timing_memo(RES, BUNDLE)
    with pytest.MonkeyPatch.context() as mp:
        for name, n in (("SET_SENTENCES", 30), ("CHANGED_SENTENCES", 12), ("NAMES_SENTENCES", 6), ("CLOCK_SENTENCES", 4)):
            mp.setattr(X, name, n)
        got, counts = X.draw_strata(rows, memo)
    assert [len(got[s]) for s in X.STRATA] == [30, 12, 6, 4]
    ids = [r["vid"] for s in X.STRATA for r in got[s]]
    assert len(ids) == len(set(ids))
    assert all(X.p_changes(memo(r["raw-text"])) for r in got["changed"]) and all(X.s_changes(memo(r["raw-text"])) for r in got["names"])
    assert all(X.c_changes(memo(r["raw-text"])) for r in got["clock"])
    keys = [hashlib.sha256(f"{X.SET_SALT}|{r['vid']}".encode()).hexdigest() for r in got["natural"]]
    assert keys == sorted(keys)


# ---- copies, composition ----------------------------------------------------------------------------------------------------------

def sent(**frames):
    forms = {f: dict(words=["go"], groups=[None], frames=100) for f in X.FORMS}
    for f, v in frames.items():
        forms[{"B": X.BASE, "P": X.ARM, "C": X.CLOCKED, "S": X.SPELLED}[f]] = v
    return dict(forms=forms)


def test_copies_follow_the_state():
    p = dict(words=["go", "must"], groups=[None, None], frames=110)
    s_ = dict(words=["go", "must", "a", "b"], groups=[None, None, 0, 0], frames=130)
    ss = [sent(), sent(P=p, C=p), sent(P=p, C=p, S=s_), sent(P=p, C=dict(words=["go", "must", "time"], groups=[None] * 3, frames=115), S=p)]
    todo = X.read_plan(ss)
    assert todo[X.BASE] == [0, 1, 2, 3] and todo[X.ARM] == [1, 2, 3] and todo[X.CLOCKED] == [3] and todo[X.SPELLED] == [2]
    assert [X.copy_source(s, X.CLOCKED) for s in ss] == [X.BASE, X.ARM, X.ARM, None]
    assert [X.copy_source(s, X.SPELLED) for s in ss] == [X.BASE, X.BASE, None, X.ARM]
    same_frames_other_groups = sent(P=dict(words=["a", "b"], groups=[None, None], frames=100), S=dict(words=["a", "b"], groups=[0, 0], frames=100))
    assert X.copy_source(same_frames_other_groups, X.SPELLED) is None
    reads = {f: [dict(own=float(i), f=f) if i in todo[f] else None for i in range(4)] for f in X.FORMS}
    full = X.fill_copies(reads, ss)
    assert full[X.CLOCKED][1] == dict(own=1., f=X.ARM, copied_from=X.ARM) and all("copied_from" not in x for x in full[X.BASE])


class FakeState:
    def __init__(self, words, frames, filtered=False):
        self.words, self.timestamps, self.filtered = list(words), list(range(frames)), filtered


def test_compose_forms_filters_every_form_and_shares_equal_states(monkeypatch):
    import signtranslator.generation.composition_v2 as CV2
    calls = []

    def compose_at(b, res, states, words, groups, frames, *, margin, sample_id):
        calls.append((tuple(words), tuple(groups), frames))
        return FakeState(words, frames), dict(frames=frames, fit="fitted", cores=[frames], windows=[7])
    monkeypatch.setattr(X, "compose_at", compose_at)
    monkeypatch.setattr(CV2, "finger_filter_state", lambda st, hz, order: FakeState(st.words, len(st.timestamps), True))
    monkeypatch.setattr(S, "blank_of", lambda template, frames: FakeState([], frames))
    p = dict(words=["go", "must"], groups=[None, None], frames=110)
    ss = [sent(P=p, C=p, S=dict(words=["go", "a"], groups=[None, 0], frames=120)), dict(forms={f: dict(words=[], groups=[], frames=50) for f in X.FORMS})]
    out, rec = X.compose_forms(BUNDLE, RES, {}, ss, dict(base_options=["--core-margin", "0.1"], finger=[5., 4]), None)
    assert calls == [(("go",), (None,), 100), (("go", "must"), (None, None), 110), (("go", "a"), (None, 0), 120)]
    assert all(out[f][0].filtered for f in X.FORMS) and not out[X.BASE][1].filtered and rec[X.SPELLED][0]["groups"] == [None, 0]


def test_the_reads_compose_at_puts_groups_on_the_job_only_when_spelled(monkeypatch):
    import round15_stage2 as r2
    import round20_lib
    jobs = []
    monkeypatch.setattr(round20_lib, "cached_material", lambda job, states, cores, rule: dict(parts=dict(cores=[FakeState([], 9)] * len(job["words"]))))

    def render(material, job, seconds, model, **kw):
        jobs.append(job)
        n = int(round(seconds * 24))
        return FakeState([], n), dict(frames=n, fit="fitted", cores=[3] * len(job["words"]))
    monkeypatch.setattr(r2, "render_form", render)
    X.compose_at(BUNDLE, RES, {}, ["go", "a", "b"], [None, 0, 0], 48, margin=.1, sample_id="s")
    X.compose_at(BUNDLE, RES, {}, ["go"], [None], 24, margin=.1, sample_id="s")
    assert jobs[0]["groups"] == [None, 0, 0] and "groups" not in jobs[1]
    monkeypatch.setattr(r2, "render_form", lambda *a, **k: (FakeState([], 5), dict(frames=5, fit="f", cores=[5])))
    with pytest.raises(SystemExit, match="not the planned"):
        X.compose_at(BUNDLE, RES, {}, ["go"], [None], 24, margin=.1, sample_id="s")


# ---- entries, the control ----------------------------------------------------------------------------------------------------------

RECORDS = [dict(id=f"r{i}", text=t, stratum="natural") for i, t in enumerate(READ_TEXTS)]


def entries_for(records, cached=None, timing="vt"):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(X, "pin_of", lambda s: (f"k/{s}", f"{s}-sha", 1))
        payload, extra = X.entries_payload(records, RES, BUNDLE, cached or {"stacked": {"go": 1.2}, "timed": {"home": 1.5}}, timing, smoke=False)
    return dict(payload, _sha256="E"), extra


def test_entries_list_every_word_of_every_form_letters_included():
    payload, extra = entries_for(RECORDS)
    assert {"go", "home", "time", "cannot", "c", "h"} <= set(payload["entries"]) and not {"go", "home"} & set(extra["entries"])
    assert set(extra["entries"]) == set(payload["entries"]) - {"go", "home"} and all(X.check_timing(s) == [] for s in payload["sentences"])
    assert payload["timing"] == "vt" and payload["rule"] == X.rule_constants()
    with pytest.raises(SystemExit, match="other seconds"):
        entries_for(RECORDS, {"stacked": {"go": 2.}, "timed": {}})


def cache(entries, draw=201, samples=16, **kw):
    settings = dict(mix_key=G.R10[0], mix_sha256=G.R10[1], checkpoint_key=G.W14B[0], generator_mix_sha256=G.R14B[1],
                    recognizer_run="sign-recognizer-v3d", guidance=1.5, part_temperature=dict(body=1.1), draw=draw, samples=samples)
    settings.update(kw)
    return dict(settings=settings, entries=[dict(entry=e) for e in entries])


def plan_for(timing="vt", pre=True, meaning=None):
    return dict(kind="meaning-pack-read-plan", smoke=False, base="official", base_options=["--core-margin", "0.1"], finger=[5.0, 4],
                base_timing=dict(timing=timing), forms=list(X.FORMS), rule_constants=X.rule_constants(),
                caches={str(k): dict(stacked=f"{k:064d}"[-64:], timed=X.TIMED_CACHES[k]) for k in X.DRAWS}, draws=list(X.DRAWS),
                sets={s: X.pin_of(s)[1] for s in X.STRATA},
                preconditions=dict(length=dict(passes=pre), meaning=dict(passes=pre if meaning is None else meaning)), _sha256="P")


def shard_for(k, entries, plan, **kw):
    rows = []
    for s in entries["sentences"]:
        t = dict(own=.3, deranged=.2, blank_own=.2, tokens=10, hypothesis="h", recall=.5, recall_mismatched=.1, wrist={})
        forms = {}
        for f in X.FORMS:
            w = s["forms"][f]
            x = dict(t, frames=w["frames"], words=w["words"], groups=w["groups"], fit="fitted", windows=list(w["cores"]),
                     cores=X.plan_cores(w["weights"], w["groups"], s["gap_ratio"], w["frames"]) if w["words"] else [])
            src = X.copy_source(s, f)
            if src:
                x["copied_from"] = src
            forms[f] = x
        rows.append(dict(id=s["id"], stratum=s["stratum"], official_frames=s["official"]["frames"], forms=forms))
    c = cache([], draw=k)["settings"]
    caches = dict(stacked=dict(draw=k, samples=16, recipe=c, sha256=plan["caches"][str(k)]["stacked"]),
                  timed=dict(draw=k, samples=16, recipe=c, sha256=plan["caches"][str(k)]["timed"], entries_file=X.TIMED_EXTRA[1]),
                  extra=dict(draw=k, samples=16, recipe=c, sha256="x", key=f"{X.PREFIX}/caches/draw{k}/index.json",
                             entries_listed=G.canonical_sha256(sorted(entries["extra"]))))
    out = dict(plan_sha256="P", entries_sha256="E", forms=list(X.FORMS), draw=k, sets={s: X.pin_of(s)[1] for s in X.STRATA}, rows=rows,
               caches=caches)
    out.update(kw)
    return out


def entries_pinned(records=RECORDS, timing="vt"):
    entries, _ = entries_for(records, timing=timing)
    return dict(entries, sets={s: X.pin_of(s)[1] for s in X.STRATA})


def test_the_control_checks_structure_only():
    plan, entries = plan_for(), entries_pinned()
    changed = next(i for i, s in enumerate(entries["sentences"]) if X.p_changes(s))
    spelled = next(i for i, s in enumerate(entries["sentences"]) if X.s_changes(s))
    good = shard_for(201, entries, plan)
    assert X.control_rows(good, plan, entries, draw=201) == []
    for change, needle in (
            (lambda b: b["rows"][0]["forms"][X.ARM].__setitem__("words", ["eat"]), "other words or groups"),
            (lambda b: b["rows"][spelled]["forms"][X.SPELLED].__setitem__("groups", [None] * len(b["rows"][spelled]["forms"][X.SPELLED]["groups"])),
             "other words or groups"),
            (lambda b: b["rows"][changed]["forms"][X.ARM].__setitem__("frames", 3), "entries list's frames"),
            (lambda b: b["rows"][changed]["forms"][X.ARM].__setitem__("cores", [1]), "rendered cores"),
            (lambda b: b["rows"][changed]["forms"][X.ARM].__setitem__("windows", [1] * len(b["rows"][changed]["forms"][X.ARM]["windows"])), "core windows"),
            (lambda b: b["rows"][0]["forms"][X.BASE].__setitem__("blank_own", None), "likelihood"),
            (lambda b: b["rows"][0].__setitem__("official_frames", 1), "official frames"),
            (lambda b: b["caches"]["timed"].__setitem__("sha256", "0" * 64), "timed cache is not the plan's"),
            (lambda b: b["caches"]["extra"].__setitem__("entries_listed", "0" * 64), "exactly the entries list's extra"),
            (lambda b: b["caches"]["stacked"].__setitem__("samples", 4), "stacked cache"),
            (lambda b: b.__setitem__("rows", b["rows"][::-1]), "in order"),
            (lambda b: b["rows"][0]["forms"][X.ARM].pop("copied_from"), "copied where"),
            (lambda b: b["rows"][changed]["forms"][X.ARM].__setitem__("copied_from", X.BASE), "copied where"),
            (lambda b: b["rows"][0]["forms"][X.ARM].__setitem__("own", .9), "copied reads"),
            (lambda b: b["rows"][0]["forms"].pop(X.CLOCKED), "a form missing")):
        bad = json.loads(json.dumps(good))
        change(bad)
        assert any(needle in m for m in X.control_rows(bad, plan, entries, draw=201)), needle
    assert X.control_rows(good, plan, dict(entries, rule=dict(entries["rule"], max_letters=20)), draw=201)
    assert X.control_rows(good, plan, dict(entries, timing="tstar"), draw=201)
    assert X.control_rows(good, dict(plan, rule_constants={}), entries, draw=201)
    assert X.control_rows(good, plan, entries, draw=233)


def test_the_tstar_entries_hold_their_own_rule():
    plan, entries = plan_for("tstar"), entries_pinned(timing="tstar")
    assert X.control_rows(shard_for(201, entries, plan), plan, entries, draw=201) == []
    vt = entries_pinned(timing="vt")
    assert any(a["forms"][f]["frames"] != b["forms"][f]["frames"] for a, b in zip(entries["sentences"], vt["sentences"]) for f in X.FORMS)


# ---- the verdict -----------------------------------------------------------------------------------------------------------------

WRIST = {"raw": {"pooled": 1.66, "left": 1.72, "right": 1.59}, "3hz": {"pooled": 1.26, "left": 1.34, "right": 1.18}}
N_NAT, N_CH, N_NM, N_CL = 40, 24, 8, 4
ALL = ([dict(id=f"n{i}", text=f"we go home now {i}", video=f"y{i // 2}", stratum="natural") for i in range(N_NAT)]
       + [dict(id=f"c{i}", text=f"they cook rice {i}", video=f"z{i // 2}", stratum="changed") for i in range(N_CH)]
       + [dict(id=f"s{i}", text=f"sarah eats rice {i}", video=f"w{i // 2}", stratum="names") for i in range(N_NM)]
       + [dict(id=f"k{i}", text=f"at 7 o'clock {i}", video=f"v{i // 2}", stratum="clock") for i in range(N_CL)])


def changed_row(i, r):
    return r["stratum"] != "natural" or i % 5 == 0


def draws(delta=0., changed_delta=0., spot=0., spec=0., bleu_bad=False, wrist=0., seed=0, words_at=None, blank_drift=0., sentence_sd=0., s_delta=0.,
          blank_shift=0., changed_spec=0.):
    """{draw: shard}: R+P (and R+P+C, R+P+S) shifted by ``delta`` (``changed_delta`` more on the changed stratum) over R on the sentences P changes
    (every fifth natural one and every other stratum's); its wrist readings by ``wrist`` there; R+P+S another ``s_delta`` on the names
    stratum; ``sentence_sd``: a fixed per-sentence effect."""
    rng = np.random.default_rng(seed)
    fixed = np.random.default_rng(seed + 99).normal(0, sentence_sd, len(ALL))
    out = {}
    for k in X.DRAWS:
        rows = []
        dk = rng.normal() * .004
        for i, r in enumerate(ALL):
            ch = changed_row(i, r)
            own0 = .3 + .05 * np.sin(i) + dk + rng.normal() * .01
            fr = {}
            for f in X.FORMS:
                t = ch and f in (X.ARM, X.CLOCKED, X.SPELLED)
                extra = s_delta if (r["stratum"] == "names" and f == X.SPELLED) else 0.
                own = own0 + ((delta + fixed[i] + (changed_delta if r["stratum"] == "changed" else 0.) + rng.normal() * .002) if t else 0.) + extra
                words_ = ["go", "must"] if t else ["go"]
                groups = [None] * len(words_)
                if f == X.SPELLED and r["stratum"] == "names":
                    words_, groups = words_ + ["a", "b"], groups + [0, 0]
                fr[f] = dict(own=own, deranged=own - .1 - ((spec + (changed_spec if r["stratum"] == "changed" else 0.)) if t else 0.), blank_own=.2 + ((blank_shift - .01) if t else 0.) + blank_drift * k, tokens=10,
                             frames=100 + i + (12 if t else 0) + (5 if f == X.SPELLED and r["stratum"] == "names" else 0),
                             recall=.5 + (spot if t else 0.) + rng.normal() * .01, recall_mismatched=.1,
                             wrist={rate: {side: v + ((wrist - .01) if t else 0.) for side, v in sides.items()} for rate, sides in WRIST.items()},
                             hypothesis="zzz qqq" if (t and bleu_bad) else " ".join(r["text"].split()[:4]), words=words_, groups=groups)
            rows.append(dict(id=r["id"], stratum=r["stratum"], official_frames=100, forms=fr))
        if words_at == k:
            rows[2]["forms"][X.ARM]["words"] = ["eat"]
        out[k] = dict(kind="meaning-pack-read-draw", draw=k, smoke=False, rows=rows, plan_sha256="P", entries_sha256="E",
                      caches=dict(extra=dict(entries_file="X")))
    return out


def controls(shards, **kw):
    return {k: dict(dict(reproduced=True, smoke=False, code_digest=X.code_digest(), rule_sha256=DECLARED, plan_sha256="P"), **kw) for k in shards}


def stored_entries(pre=True):
    """An entry list whose natural and changed records pass (or fail) both preconditions."""
    sents = []
    for i, r in enumerate(ALL):
        if r["stratum"] in ("natural", "changed"):
            ch = changed_row(i, r)
            sents.append(dict(mrec(["modality:1:1"] if ch else [], [] if (ch and pre) else (["modality:1:1"] if ch else [])), id=r["id"],
                              stratum=r["stratum"]))
    return dict(sentences=sents)


def decide(mod=None, boot=200, shards=None, ctl=None, entries=None, plan=None, **kw):
    mod = mod or X
    shards = shards or draws(**kw)
    ctl = ctl if ctl is not None else controls(shards)
    with pytest.MonkeyPatch.context() as mp:
        for name, n in (("SET_SENTENCES", N_NAT), ("CHANGED_SENTENCES", N_CH), ("NAMES_SENTENCES", N_NM), ("CLOCK_SENTENCES", N_CL)):
            mp.setattr(mod, name, n)
        return mod.verdict(plan or plan_for(), shards, ctl, ALL, {}, declared=DECLARED, entries=entries or stored_entries(), boot=boot,
                           entries_sha256="E", extra_sha256="X")


def test_non_inferiority_adopts_and_superiority_is_reported():
    o = decide(delta=-.015)                                             # its blank 0.01 lower: margin -0.005
    assert not o["void"] and o["adopted"] and not o["primary"]["superior"] and o["primary"]["likelihood_margin"]["draws"] == 32
    assert o["primary"]["arm"] == X.ARM and o["primary"]["base"] == X.BASE and o["primary"]["sentences"] == N_NAT
    o = decide(delta=.05)
    assert o["adopted"] and o["primary"]["superior"] and "superior" in o["outcome"]
    o = decide(delta=-.2)
    assert not o["adopted"] and not o["primary"]["checks"]["non_inferior"] and "fails" in o["outcome"]


@pytest.mark.parametrize("kw,check", [
    (dict(spot=-.3), "spotting_guard"), (dict(spec=-.2), "sentence_specific"), (dict(bleu_bad=True), "bleu_guard"), (dict(wrist=.5), "wrist_floor"),
    (dict(changed_delta=-.2), "changed_subset"), (dict(changed_spec=-.2), "changed_subset_specific"),
])
def test_each_guard_alone_blocks_adoption_and_superiority(kw, check):
    o = decide(delta=.05, **kw)
    assert o["primary"]["checks"][check] is False and not o["adopted"] and o["primary"]["superior"] is False
    also = {"sentence_specific": {"changed_subset_specific"}}.get(check, set())          # a shift on every changed sentence fails both
    assert all(v for c, v in o["primary"]["checks"].items() if c != check and c not in also), o["primary"]["checks"]


def test_the_changed_subset_reads_both_strata_and_the_report_strata_decide_nothing():
    o = decide(delta=0., changed_delta=-.1)
    sub = o["primary"]["changed_subset"]
    assert sub["sentences"] == N_CH + N_NAT // 5 == o["subsets"]["changed"] and o["subsets"]["names"] == N_NM and o["subsets"]["clock"] == N_CL
    assert sub["likelihood_margin"]["difference"] == pytest.approx(-.1 * N_CH / (N_CH + N_NAT // 5) + .01, abs=.005)
    o = decide(delta=.02, s_delta=-.5)                                   # spelling much worse: report only
    assert o["adopted"] and o["report_only"]["S changes, every stratum: R+P+S against R+P (spelling's increment)"]["sentences"] == N_NM
    assert o["report_only"]["S changes, every stratum: R+P+S against R+P (spelling's increment)"]["likelihood_margin"]["difference"] < -.4
    assert o["report_only"]["C changes, every stratum: R+P+C against R+P (the clock's increment)"]["sentences"] == 0


def test_a_failed_precondition_on_the_stored_records_refuses():
    with pytest.raises(SystemExit, match="precondition"):
        decide(delta=.01, entries=stored_entries(pre=False))
    with pytest.raises(SystemExit, match="precondition"):
        decide(delta=.01, plan=plan_for(pre=False))
    o = decide(delta=.01)
    assert o["preconditions_met_before_reading"]["on_the_read"]["meaning"]["passes"]


def test_the_wrist_floor_reads_the_pack_against_the_base():
    w = decide(delta=.01)["primary"]["wrist"]
    assert not w["base_inside"] and w["passes"]
    assert not decide(delta=.01, wrist=.3)["primary"]["wrist"]["passes"]


def test_void_reasons_and_refusals():
    sh = draws()
    o = decide(shards=sh, ctl={**controls(sh), 201: dict(controls(sh)[201], reproduced=False)})
    assert o["void"] and not o["adopted"] and "control did not hold" in o["void_reasons"][0]
    assert decide(shards=draws(words_at=205))["void"]
    sh = draws()
    sh[203]["rows"][0]["forms"][X.BASE]["blank_own"] += .01
    assert any("another environment" in r for r in decide(shards=sh)["void_reasons"])
    sh = draws()
    sh[203]["rows"][0]["stratum"] = "changed"
    assert decide(shards=sh)["void"]
    sh = draws()
    assert decide(shards=sh, ctl=controls(sh, smoke=True))["void"]
    with pytest.raises(SystemExit, match="not the declared"):
        decide(shards=sh, ctl=controls(sh, rule_sha256="b" * 64))
    with pytest.raises(SystemExit, match="not this code"):
        decide(shards=sh, ctl=controls(sh, code_digest="c" * 64))
    del sh[232]
    with pytest.raises(SystemExit, match="not final"):
        decide(shards=sh, ctl=controls(sh))


def test_the_verdict_refuses_another_bootstrap_and_writes_once(tmp_path, monkeypatch):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    monkeypatch.setattr(X, "check_declared", lambda sha: DECLARED)
    st = X.Store(DirectoryStore(tmp_path / "s"))
    monkeypatch.setattr(X, "open_store", lambda spec: st)
    args = types.SimpleNamespace(declared_sha=DECLARED, bootstrap=200, store="x", prefix=X.PREFIX, output_file=str(tmp_path / "v.json"))
    with pytest.raises(SystemExit, match="10000"):
        X.run_verdict(args)
    args.bootstrap = X.BOOT
    st.put(f"{X.PREFIX}/verdict.json", b"{}")
    with pytest.raises(SystemExit, match="write-once"):
        X.run_verdict(args)


# ---- preflight, uploads (the timing floor and cap read's functions on this read's prefix) -------------------------------------------

def test_preflight_keeps_first_reads_and_a_void_stops_every_pod(tmp_path):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    st = X.Store(DirectoryStore(tmp_path / "s"))
    place = dict(gpu="NVIDIA L40S")
    base = X.PREFIX
    assert X.check_rerun(st, base, 0, "d", place, None, tmp_path) == list(X.PODS[0])
    st.put(f"{base}/partial/20261226T000000Zp0/draw201/run-draw201.json", b"{}")
    with pytest.raises(SystemExit, match="first read stands"):
        X.check_rerun(st, base, 0, "d", place, "cause", tmp_path)
    assert 201 not in X.check_rerun(st, base, 0, "d", place, "cause", tmp_path, recover=("partial/20261226T000000Zp0/draw201",))
    assert TFC.PREFIX.endswith("timing-floor-cap-read") and TFC.PROBE == "timing-floor-cap-read"      # restored after use
    st.put(f"{base}/verdict.json", b"{}")
    with pytest.raises(SystemExit, match="outside"):
        X.check_rerun(st, base, 0, "d", place, "cause", tmp_path)


def test_start_markers_name_this_read(tmp_path, monkeypatch):
    from signtranslator.data.text_motion_dataset import DirectoryStore
    st = X.Store(DirectoryStore(tmp_path / "s"))
    monkeypatch.setattr(X, "open_store", lambda spec: st)
    (tmp_path / "o").mkdir()
    X.run_start(types.SimpleNamespace(store="x", prefix=X.PREFIX, run="20261226T000000Zp1", out_dir=str(tmp_path / "o")))
    keys = st.list(f"{X.PREFIX}/started/")
    assert len(keys) == 1 and json.loads(st.get(keys[0]))["kind"] == f"{X.PROBE}-started" and X.code_digest() in keys[0]
    with pytest.raises(SystemExit, match="another start"):
        X.run_start(types.SimpleNamespace(store="x", prefix=X.PREFIX, run="20261226T010000Zp1", out_dir=str(tmp_path / "o")))
    voided = DirectoryStore(tmp_path / "v")
    voided.put(f"{X.PREFIX}/void/draw201-x.json", b"{}")
    monkeypatch.setattr(X, "open_store", lambda spec: X.Store(voided))
    with pytest.raises(SystemExit, match="void"):
        X.run_others(types.SimpleNamespace(store="x", prefix=X.PREFIX, run="r"))


# ---- the rule file, the constants, the pins ---------------------------------------------------------------------------------------

def declare(text: str, when: str = "2026-12-26 12:00") -> str:
    head, sep, rest = text.partition("\n**Status:")
    assert sep, "the rule has one status line"
    return head + f"\n**Declared {when} UTC**" + rest[rest.index("\n"):]


def test_the_rule_is_unfinished_and_becomes_declarable_by_its_status_line_alone(tmp_path):
    text = X.RULE.read_text()
    head = text[:4000]
    if X.declared_time() is not None:                      # the declared rule passes its own check; then test the mechanism on a copy
        sha = hashlib.sha256(X.RULE.read_bytes()).hexdigest()
        assert X.check_declared(sha) == sha and X.declared_time() == "2026-12-25 15:18 UTC"
        assert "draft" not in head.lower() and "not yet declared" not in head.lower()
        text = text.replace(text.split("\n")[2], "**Status: DRAFT, not yet declared.** (test copy)", 1)
        head = text[:4000]
    assert "not yet declared" in head and "DRAFT" in head
    with pytest.raises(SystemExit):
        X.check_declared(hashlib.sha256(text.encode()).hexdigest())
    declared = declare(text)
    assert "draft" not in declared[:4000].lower() and "not yet declared" not in declared[:4000].lower()
    rule = tmp_path / "rule.md"
    rule.write_text(declared)
    sha = hashlib.sha256(rule.read_bytes()).hexdigest()
    assert X.check_declared(sha, rule=rule) == sha and X.declared_time(rule) == "2026-12-26 12:00 UTC"
    with pytest.raises(SystemExit, match="MP_DECLARED"):
        X.check_declared(None)


def test_the_rule_names_its_figures_and_pins():
    text = X.RULE.read_text()
    for figure in (TFC.SET_SHA, TFC.CHANGED_SHA, TFC.CAPPED_SHA, TVR.SET_SHA, TVR.CHANGED_SHA, M.SET_SHA, "−0.015 nats", "−0.03 nats", "−0.50",
                   "−0.02", "10,000", "201–232", "1.236", "09c0d858", "b142e5a4", "3ccce1e3", "20,963", "900", "$1.09", "duration-matched",
                   "+0.0011", "−0.0015", "6 of 26", "raw own", "raw blank", "fcf1b18b2676d41db23f03d919ed7fe78fdc03d189b0c3d2130924cbd19b7b6a", "0.806", "MP_CACHE_ONLY=1", "GPU nondeterminism aside", "13ea125", "0.68"):
        assert figure in text, figure
    assert (X.NI_MARGIN, X.SPECIFIC_MARGIN, X.BLEU_MARGIN, X.SPOT_FLOOR, X.ALPHA, X.BOOT, X.CHANGED_MARGIN) == (.015, .015, .5, -.02, .025, 10000, .03)
    assert (X.LONG_RATIO, X.LONG_EXTRA_MAX, X.CHANGED_SPECIFIC_MARGIN) == (2., .01, .03) and X.DECISION == ("R+P", "R")
    assert X.P_COMPONENTS == ("modality",) and X.FORMS == ("R", "R+P", "R+P+C", "R+P+S")
    assert (X.SET_SENTENCES, X.CHANGED_SENTENCES, X.NAMES_SENTENCES, X.CLOCK_SENTENCES, X.PER_VIDEO) == (800, 831, 150, 22, 2)


def test_the_pins_are_rc0_and_the_earlier_reads():
    assert X.RC0_SHA256 == TFC.RC0_SHA256 and X.TIMED_CACHES is TFC.TIMED_CACHES and X.CACHE_PARTS == ("stacked", "timed", "extra")
    assert X.DRAWS == TVR.DRAWS and [len(d) for d in X.PODS.values()] == [7, 7, 6, 6, 6] and X.PREFIX.endswith("round20/meaning-pack-read")
    assert len({X.SET_SALT, X.CHANGED_SALT, X.NAMES_SALT, X.CLOCK_SALT, TFC.SET_SALT, TFC.CHANGED_SALT, TFC.CAPPED_SALT, TVR.SET_SALT,
                TVR.CHANGED_SALT, M.SET_SALT}) == 10
    assert X.SELECTION[X.BASE] == ("v1", ()) and X.SELECTION[X.SPELLED][1] == ("modality", "names") and X.MEANING_VERSION == "v2"
    assert X.SELECTION[X.CLOCKED][1] == ("modality", "clock") and X.TSTAR_RULE_SHA256.startswith("fcf1b18b")


def test_the_power_planning_figures():
    fig = X.planning_sd()
    assert fig["sentence_sd"] == pytest.approx(.1226, abs=.001) and fig["v_sentence_sd"] == pytest.approx(.195, abs=.001)
    assert fig["draw_sd"] == TVR.CHANGED_PLANNING["per_draw_sd"] and fig["specific_sd"] == pytest.approx(.222, abs=.001)


# ---- mutants ---------------------------------------------------------------------------------------------------------------------

def refuses(fn, match: str = "") -> bool:
    try:
        fn()
    except SystemExit as error:
        return match in str(error)
    except Exception:
        return False
    return False


MUTANTS = [
    ('    if body.get("declared_rule_sha256") != TSTAR_RULE_SHA256:', '    if False:'),
    ('    if not utc(declared) < utc(stored):', '    if not utc(declared) <= utc(stored):'),
    ('    if not utc(declared) < utc(stored):', '    if False:'),
    ('    sub["specific_passes"] = bool(sub["sentence_specific"]["lower_adjusted"] > -CHANGED_SPECIFIC_MARGIN)', '    sub["specific_passes"] = True'),
    ('non_inferior=bool(lik["lower_adjusted"] > -NI_MARGIN)', 'non_inferior=bool(lik["difference"] > -NI_MARGIN)'),
    ('bleu_guard=bool(bleu["lower_adjusted"] > -BLEU_MARGIN)', 'bleu_guard=True'),
    ('spotting_guard=bool(spot["ci95"][0] > SPOT_FLOOR)', 'spotting_guard=True'),
    ('sentence_specific=bool(spec["lower_adjusted"] > -SPECIFIC_MARGIN)', 'sentence_specific=True'),
    ('                  wrist_floor=wrist["passes"])', '                  wrist_floor=True)'),
    ('    lik = diff("margin")', '    lik = diff("own")'),
    ('DECISION = (ARM, BASE)', 'DECISION = (SPELLED, BASE)'),
    ('    sub["passes"] = bool(sub["likelihood_margin"]["lower_adjusted"] > -CHANGED_MARGIN)', '    sub["passes"] = True'),
    ('    sub = margin_only(shards, records, *DECISION, idx["changed"], boot=boot)', '    sub = margin_only(shards, records, *DECISION, idx["natural"], boot=boot)'),
    ('    adopted = primary["passes"]', '    adopted = primary["checks"]["non_inferior"]'),
    ('                changed=[i for i, r in enumerate(rows) if r["stratum"] == "changed" or (r["stratum"] == "natural" and words(r, ARM) != words(r, BASE))],',
     '                changed=[i for i, r in enumerate(rows) if r["stratum"] != "natural" or words(r, ARM) != words(r, BASE)],'),
    ('    out["passes"] = bool(all(out[k]["improves"] and out[k]["regressed"] == 0 for k in ("changed_subset", "natural")))',
     '    out["passes"] = bool(all(out[k]["improves"] for k in ("changed_subset", "natural")))'),
    ('    out["passes"] = bool(all(out[k]["improves"] and out[k]["regressed"] == 0 for k in ("changed_subset", "natural")))',
     '    out["passes"] = bool(out["changed_subset"]["improves"] and out["changed_subset"]["regressed"] == 0)'),
    ('        if set(a["missing_items"]) - set(b["missing_items"]) or a["conflicts"] > b["conflicts"]:', '        if set(a["missing_items"]) - set(b["missing_items"]):'),
    ('                passes=bool(arm <= base + LONG_EXTRA_MAX + 1e-12))', '                passes=True)'),
    ('    if not (pre["length"]["passes"] and pre["meaning"]["passes"] and (plan.get("preconditions") or {}).get("meaning", {}).get("passes")',
     '    if not (pre["length"]["passes"] and True and (plan.get("preconditions") or {}).get("meaning", {}).get("passes")'),
    ('    if not (pre["length"]["passes"] and pre["meaning"]["passes"] and (plan.get("preconditions") or {}).get("meaning", {}).get("passes")',
     '    if not (pre["length"]["passes"] and pre["meaning"]["passes"] and True'),
    ('                superior=bool(all(checks.values()) and lik["lower_adjusted"] > 0.), likelihood_margin=lik, sentence_specific=spec,',
     '                superior=bool(True and lik["lower_adjusted"] > 0.), likelihood_margin=lik, sentence_specific=spec,'),
    ('    adopted = body.get("void") is False and body.get("adopted") is True', '    adopted = body.get("adopted") is True'),
    ('    return dict(timing="tstar" if adopted else "vt",', '    return dict(timing="vt",'),
    ('    if "reserve" in key.lower():\n        return False\n', ''),
    ('            return int(m.group(1)) in DRAWS', '            return True'),
    ('    return key in exact or key.startswith(prefixes)', '    return True'),
    ('            if x.get("frames") != w["frames"]:', '            if False:'),
    ('            if x.get("words") != w["words"] or x.get("groups") != w["groups"]:', '            if x.get("words") != w["words"]:'),
    ('            if (forms[f].get("copied_from") or None) != src:', '            if False:'),
    ('            elif src is not None and any(forms[f].get(k) != forms[src].get(k) for k in READ_KEYS):', '            elif False:'),
    ('        for m in check_timing(want):', '        for m in []:'),
    ('    if entries.get("timing") != (plan.get("base_timing") or {}).get("timing"):', '    if False:'),
    ('    return tuple(x["words"]), tuple(x["groups"]), int(x["frames"])', '    return tuple(x["words"]), int(x["frames"])'),
    ('        if any(x[k] != want[k] for k in ("n", "w", "frames", "vt_frames")):', '        if any(x[k] != want[k] for k in ("n", "w")):'),
    ('        if timing == "tstar" and x["words"] and not floor_holds(x, rec["gap_ratio"]):', '        if False:'),
    ('    n = lexical_units(words, groups)', '    n = len(words)'),
    ('    same = list(words) == list(official["words"]) and all(g is None for g in groups)', '    same = True'),
    ('    return dict(n=n, w=w, frames=floored(weights, groups, gap_ratio, cores, capped) if words else capped, vt_frames=fv)',
     '    return dict(n=n, w=w, frames=capped, vt_frames=fv)'),
    ('        w[k:j] = VE.letter_weights(j - k)', '        pass'),
    ('    return M.selection(text, res["r10"], res["options"]["A"])', '    return M.selection(text, res["r10"], res["options"]["A+M"])'),
    ('        if c.get("reproduced") is not True:', '        if False:'),
    ('    if present and digests != {code_digest()}:', '    if False:'),
    ('            if shape != first[2]:', '            if False:'),
    ('        out[k:j] = [max(1, int(round(w * TFL.FPS))) for w in VE.letter_weights(j - k)]', '        out[k:j] = [1] * (j - k)'),
    ('if [k for k, g in zip(x.get("windows") or [], w["groups"]) if g is None] != [c for c, g in zip(w["cores"], w["groups"]) if g is None]', 'if False'),
    ('    return [TFL.floor_need(c, TFL.FLOOR_FRACTION) for c in cores]', '    return [1 for c in cores]'),
    ('            if any(abs(a - b) > LIKELIHOOD_TOLERANCE for x, y in zip(blank, first[1]) for a, b in zip(x, y)):', '            if False:'),
]
LIBRARY_MUTANTS = [
    ('rule not in VE._NEGATED_RULE or _not_inability(toks, it["lo"]):', 'rule not in VE._NEGATED_RULE:'),
    ('    before = k - 2 if word(k - 1) in INTERVENING_ADVERBS else k - 1', '    before = k - 1'),
    ('    first = k + 2 if word(k + 1) in INTERVENING_ADVERBS else k + 1', '    first = k + 1'),
    ('    if word(before) in VE._EPISTEMIC_SUBJECTS or nxt == "be":', '    if word(before) in VE._EPISTEMIC_SUBJECTS:'),
    ('    if nxt == "have" and after is not None and (after in VE._PARTICIPLES or (after.endswith("ed") and len(after) > 3)):\n        return True\n', ''),
    ('    return nxt == "help" and after is not None and (after.endswith("ing") or after in ("it", "but"))', '    return False'),
    ('(["zero"] if c["minute"] < 10 else []) + ', ''),
    (' if stems[j] not in pn.TITLES})', '})'),
    ('        if not allowed(CLOCK_LABEL) or not all(ok(w) for w in hour_words + minute_words):', '        if not allowed(CLOCK_LABEL):'),
    ('            if m and hour <= 23 and int(m.group(1)) <= 59 and not joined_on:', '            if m and hour <= 23 and int(m.group(1)) <= 59:'),
    ('                if not (unit_at < n and toks[unit_at]["text"] in DURATION_UNITS) and not (period and not 1 <= hour <= 12):',
     '                if not (period and not 1 <= hour <= 12):'),
    ('        if money or (k and before in (".", ",", ":", "/") and toks[k - 1]["text"][-1:].isdigit()):', '        if money:'),
    ('        elif hour is not None and 1 <= hour <= 12 and k + 1 < n and toks[k + 1]["text"] == "o\'clock":',
     '        elif hour is not None and k + 1 < n and toks[k + 1]["text"] == "o\'clock":'),
    ('    if _DIGITS.match(token) and (len(token) == 1 or token[0] != "0"):', '    if _DIGITS.match(token):'),
    ('        new = [dict(tokens=[], entry=CLOCK_LABEL, kind="exact", via=CLOCK_VIA, rule="time", source=source)]\n        new += [dict(tokens=[], entry=w, kind="exact", via=CLOCK_VIA, rule="hour", source=source) for w in hour_words]',
     '        new = [dict(tokens=[], entry=w, kind="exact", via=CLOCK_VIA, rule="hour", source=source) for w in hour_words]\n        new += [dict(tokens=[], entry=CLOCK_LABEL, kind="exact", via=CLOCK_VIA, rule="time", source=source)]'),
    ('        if e["source"] not in NAME_SOURCES:', '        if False:'),
    ('            if stems[j] in pn.GAZETTEER or (stems[j] == "may" and j == e["lo"] == e["hi"]):', '            if True:'),
    ('        if r["kind"] != "unmatched" or len(r.get("tokens") or ()) != 1:', '        if len(r.get("tokens") or ()) != 1:'),
    ('        if len(word) > budget:', '        if False:'),
    ('        if not word.isalpha() or not word.isascii() or not 2 <= len(word) <= VE.SPELL_MAX_LETTERS or not set(word) <= allowed_letters:',
     '        if not word.isalpha() or not 2 <= len(word) <= VE.SPELL_MAX_LETTERS:'),
    ('    if not allowed("cannot"):', '    if False:'),
    ('        if it["type"] != "modality" or it["concept"] != "ability" or it["lo"] != it["hi"] or it["lo"] in asking:',
     '        if it["type"] != "modality" or it["concept"] != "ability" or it["lo"] != it["hi"]:'),
    ('        if token not in ("can\'t", "couldn\'t") or rule not in VE._NEGATED_RULE or _not_inability(toks, it["lo"]):',
     '        if token not in ("can\'t", "couldn\'t") or _not_inability(toks, it["lo"]):'),
    ('    if modality:\n        rows = map_inability(', '    if False:\n        rows = map_inability('),
    ('        if _matchable(label, vocab) and (targets is None or label in targets):', '        if _matchable(label, vocab):'),
    ('    return next((label for label, hours in PERIOD_LABELS.get(period, {}).items() if hour in hours), None)', '    return "morning" if period else None'),
]


def battery(mod) -> bool:
    """The decision, the guards, the preconditions, hygiene, the base's switch, the timing and the control, on a module built from source."""
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(mod, "code_digest", X.code_digest)
            mp.setattr(mod, "rule_sha256", X.rule_sha256)
            o = decide(mod, delta=.01)
            assert o["adopted"] and o["primary"]["arm"] == "R+P"
            for kw, check in ((dict(spot=-.3), "spotting_guard"), (dict(spec=-.2), "sentence_specific"), (dict(bleu_bad=True), "bleu_guard"),
                              (dict(wrist=.5), "wrist_floor"), (dict(changed_delta=-.2), "changed_subset"),
                              (dict(changed_spec=-.2), "changed_subset_specific")):
                o = decide(mod, delta=.05, **kw)
                assert not o["adopted"] and not o["primary"]["checks"][check] and o["primary"]["superior"] is False, check
            o = decide(mod, delta=.01, changed_delta=-.1)
            assert o["primary"]["changed_subset"]["sentences"] == N_CH + N_NAT // 5
            assert not decide(mod, delta=-.2)["adopted"]
            o = decide(mod, shards=draws(delta=-.09, sentence_sd=.2))
            assert o["primary"]["likelihood_margin"]["difference"] > -.015 and not o["primary"]["checks"]["non_inferior"]
            assert decide(mod, delta=.02, s_delta=-.5)["adopted"]
            assert refuses(lambda: decide(mod, delta=.01, entries=stored_entries(pre=False)), "precondition")
            assert refuses(lambda: decide(mod, delta=.01, plan=plan_for(pre=False)), "precondition")
            assert refuses(lambda: decide(mod, delta=.01, plan=plan_for(meaning=False)), "precondition")
            assert not decide(mod, delta=0., blank_shift=.2)["primary"]["checks"]["non_inferior"]     # the margin, not the raw own, decides
            o = decide(mod, delta=.05, spot=-.3)
            assert o["report_only"]["changed: R+P against R, every guard"]["superior"] is False
            texts = [t for t in READ_TEXTS if (lambda r: r["forms"][X.BASE]["frames"] != TFL.capped_frames(r["official"]["frames"], r["forms"][X.BASE]["vt_frames"]))(
                X.timing_record(t, RES, BUNDLE, "tstar"))]
            assert texts
            with pytest.MonkeyPatch.context() as mq:
                mq.setattr(TFL, "floored_frames", lambda w, g, c, base, *a, **k: base)
                assert any("below its floor" in m for m in mod.check_timing(mod.timing_record(texts[0], RES, BUNDLE, "tstar")))
            nat = [mrec(["modality:1:1"], []), mrec([], [], changes=False)]
            ch = [mrec(["modality:1:1"], [], stratum="changed")]
            assert mod.meaning_precondition(nat, ch)["passes"]
            assert not mod.meaning_precondition(nat + [mrec([], ["number:3:3"])], ch)["passes"]
            assert not mod.meaning_precondition(nat + [mrec([], [], conflicts=(0, 1))], ch)["passes"]
            assert not mod.meaning_precondition([mrec(["a"], ["a"])], ch)["passes"]
            def lrec(fb, fa):
                return dict(official=dict(frames=100), forms={X.BASE: dict(frames=fb), X.ARM: dict(frames=fa)})
            assert not mod.length_precondition([lrec(100, 210)] * 3 + [lrec(100, 100)] * 197)["passes"]
            sh = draws()
            assert decide(mod, shards=sh, ctl={**controls(sh), 201: dict(controls(sh)[201], reproduced=False)})["void"]
            assert decide(mod, shards=draws(words_at=205))["void"]
            sh = draws()
            sh[203]["rows"][0]["forms"][X.BASE]["blank_own"] += .01
            assert decide(mod, shards=sh)["void"]
            assert refuses(lambda: decide(mod, shards=draws(), ctl=controls(draws(), code_digest="c" * 64)), "not this code")
            kind, rule, early = f"{TFC.PROBE}-verdict", X.TSTAR_RULE_SHA256, "2026-12-25 22:00 UTC"
            mp.setattr(mod, "stored_time", lambda store, key: "2026-12-26T01:00:00Z")
            v = lambda **kw: DictStore({X.TSTAR_VERDICT_KEY: json.dumps(dict(dict(kind=kind, declared_rule_sha256=rule), **kw)).encode()})  # noqa: E731
            assert mod.base_timing(v(void=False, adopted=True), declared=early)["timing"] == "tstar"
            assert mod.base_timing(v(void=True, adopted=True), declared=early)["timing"] == "vt"
            assert refuses(lambda: mod.base_timing(v(void=False, adopted=True, declared_rule_sha256="b" * 64), declared=early), "not the declared")
            assert refuses(lambda: mod.base_timing(v(void=False, adopted=True), declared="2026-12-26 01:00 UTC"), "not before")
            assert refuses(lambda: mod.base_timing(v(void=False, adopted=True), declared="2026-12-26 03:00 UTC"), "not before")
            for key in (f"{R20}/reserve.json", "acquisition/x/reserve/y.json", f"{TFC.PREFIX}/inputs/plan.json", f"{TVR.PREFIX}/caches/draw233/index.json",
                        f"{S.PREFIX}/caches/draw233/index.json", f"{R20}/w5-variants/w5-verdict.json"):
                assert not mod.allowed(key), key
            plan, entries = plan_for(), entries_pinned()
            good = shard_for(201, entries, plan)
            assert mod.control_rows(good, plan, entries, draw=201) == []
            changed = next(i for i, s in enumerate(entries["sentences"]) if X.p_changes(s))
            spelled = next(i for i, s in enumerate(entries["sentences"]) if X.s_changes(s))
            w = entries["sentences"][changed]["forms"][X.ARM]
            for change in (lambda b: b["rows"][changed]["forms"][X.ARM].update(frames=w["frames"] + 7,
                                                                                cores=X.plan_cores(w["weights"], w["groups"], GR, w["frames"] + 7)),
                           lambda b: b["rows"][0]["forms"][X.ARM].__setitem__("words", ["eat"]),
                           lambda b: b["rows"][spelled]["forms"][X.SPELLED].__setitem__("groups", [None] * len(b["rows"][spelled]["forms"][X.SPELLED]["groups"])),
                           lambda b: b["rows"][0]["forms"][X.ARM].pop("copied_from"),
                           lambda b: b["rows"][changed]["forms"][X.ARM].__setitem__("windows", [1] * len(b["rows"][changed]["forms"][X.ARM]["windows"])),
                           lambda b: b["rows"][0]["forms"][X.ARM].__setitem__("own", .9)):
                bad = json.loads(json.dumps(good))
                change(bad)
                assert mod.control_rows(bad, plan, entries, draw=201)
            assert mod.control_rows(good, plan, dict(entries, timing="tstar"), draw=201)
            flat = next(i for i, s in enumerate(entries["sentences"]) if len({X.state_key(s["forms"][f]) for f in X.FORMS}) == 1 and s["forms"][X.BASE]["words"])
            e2, sh = json.loads(json.dumps(entries)), json.loads(json.dumps(good))     # every form 3 frames longer, copies consistent: only the
            for f in X.FORMS:                                                          # timing check sees it
                y = e2["sentences"][flat]["forms"][f]
                y["frames"] += 3
                sh["rows"][flat]["forms"][f].update(frames=y["frames"], cores=X.plan_cores(y["weights"], y["groups"], GR, y["frames"]))
            assert X.control_rows(sh, plan, dict(e2, _sha256="E"), draw=201) and all(
                "rule's frames" in m for m in X.control_rows(sh, plan, dict(e2, _sha256="E"), draw=201))
            assert mod.control_rows(sh, plan, dict(e2, _sha256="E"), draw=201)
            for text in READ_TEXTS:
                for timing in X.BASE_TIMINGS:
                    rec = mod.timing_record(text, RES, BUNDLE, timing)
                    assert mod.check_timing(rec) == [] and X.check_timing(rec) == [], (text, timing)
                    assert rec["forms"][X.BASE]["words"] == TVR.timing_record(text, RES, BUNDLE)["forms"]["B+F+Vt"]["words"]
            rec = mod.timing_record("My brother lives in Chicago.", RES, BUNDLE, "vt")
            bad = json.loads(json.dumps(rec))
            bad["forms"][X.SPELLED]["frames"] += 1
            assert mod.check_timing(bad)
            rec = mod.timing_record("We will go home.", RES, BUNDLE, "tstar")
            bad = json.loads(json.dumps(rec))
            bad["forms"][X.BASE]["frames"] = bad["forms"][X.BASE]["vt_frames"] = bad["official"]["frames"]
            if TFL.star_frames(rec["official"]["frames"], rec["forms"][X.BASE]["vt_frames"], rec["forms"][X.BASE]["weights"], GR,
                               rec["forms"][X.BASE]["cores"]) != rec["official"]["frames"]:
                assert mod.check_timing(bad)
            for text in ("My brother lives in Chicago.", "DAVID: I met Sarah Jones."):           # letters floored at their slot under T*
                x = mod.timing_record(text, RES, BUNDLE, "tstar")["forms"][X.SPELLED]
                assert any(g is not None for g in x["groups"])
                want = [c if g is None else lc for c, g, lc in zip(X.sign_cores(x["words"], BUNDLE, RES), x["groups"], X.letter_cores(x["groups"]))]
                assert x["cores"] == want
                assert all(c >= TFL.floor_need(k) for c, k in zip(X.plan_cores(x["weights"], x["groups"], GR, x["frames"]), want)), text
            p = dict(words=["go", "must"], groups=[None, None], frames=110)
            ss = [sent(P=p, C=p), sent(P=dict(words=["a", "b"], groups=[None, None], frames=100), S=dict(words=["a", "b"], groups=[0, 0], frames=100))]
            assert mod.copy_source(ss[0], X.CLOCKED) == X.ARM and mod.copy_source(ss[1], X.SPELLED) is None
        return True
    except (AssertionError, SystemExit, KeyError, IndexError, TypeError, ValueError, StopIteration):
        if DEBUG:
            raise
        return False


def library_battery(lib) -> bool:
    try:
        sel = lambda t, **kw: VE.words_and_groups(lib.pack_selection(t, VOCAB, U, **kw))[0]   # noqa: E731
        assert sel("The bus leaves at 7 o'clock.", clock=True) == ["bus", "leave", "time", "seven"]
        assert sel("at 7:30", clock=True) == sel("at 7:30") and sel("at 5 o'clock", clock=True) == sel("at 5 o'clock")
        assert sel("Run 3:45 minutes.", clock=True) == sel("Run 3:45 minutes.")
        for text in ("The record is 1:30:15.", "13 o'clock", "at 07 o'clock", "at 13 pm", "2.7:30", "4:30 laps"):
            assert lib.clock_spans(mt.tokens_of(text)) == [], text
        assert sel("at 3 p.m.", clock=True) == ["time", "three", "afternoon"] and sel("at 7 pm", clock=True) == ["time", "seven"]
        no_time = dict(U, fix_targets=frozenset(U["fix_targets"]) - {"time"})
        assert VE.words_and_groups(lib.pack_selection("at 7 o'clock", VOCAB, no_time, clock=True))[0] == \
            VE.words_and_groups(lib.pack_selection("at 7 o'clock", VOCAB, no_time))[0]
        assert sel("She can't come to the party.", modality=True) == ["cannot", "come", "party"]
        for text in ("Can't you see?", "It couldn't be easier.", "The sauce couldn't burn.", "It can't be true.", "It just can't be true.", "It just can't happen.",
                     "You can't possibly have seen it.", "I can't really help it.", "You can't be serious.", "You can't have seen it.", "I can't help laughing.",
                     "I can't help it."):
            assert not any(r.get("fallback") for r in lib.pack_selection(text, VOCAB, U, modality=True)), text
        assert sel("at 7:01", clock=True) == sel("at 7:01")
        assert VE.words_and_groups(lib.pack_selection("at 7:01", dict(VOCAB, zero=1.), dict(U, fix_targets=frozenset(U["fix_targets"]) | {"zero"}),
                                                      clock=True))[0] == ["time", "seven", "zero", "one"]
        no = dict(U, fix_targets=frozenset(U["fix_targets"]) - {"cannot"})
        assert VE.words_and_groups(lib.pack_selection("She can't come.", VOCAB, no, modality=True))[0] == \
            VE.words_and_groups(lib.pack_selection("She can't come.", VOCAB, no))[0]
        assert not any(r.get("fallback") for r in lib.pack_selection("She can't come.", VOCAB, dict(U, fix_targets=frozenset(U["fix_targets"]) | {"can"}),
                                                                      modality=True))
        sp = lambda t, **kw: [r["entry"] for r in lib.pack_selection(t, VOCAB, U, names=True, **kw) if r["kind"] == "spelled"]   # noqa: E731
        assert sp("This is Julio Nutt at the Jim McLean Golf School.") == ["jim"] and sp("We met Quick Mask.") == []
        assert sp("I live in America.") == [] and sp("My brother lives in Chicago.", letters="chicgo") == []
        assert sp("We visited Ohio and Utah and Iowa and Texas.") == ["ohio", "utah", "iowa"]
        assert sp("José Smith") in (["smith"], []) and sp("We saw May and Bob.") == [] and sp("We met Dr. Nutt today.") == ["nutt"] and sp("We met Mr. Brown.") == ["brown"]
        assert [lib.period_label(p, h) for p, h in (("am", 9), ("pm", 3), ("pm", 7))] == ["morning", "afternoon", "night"]
        return True
    except (AssertionError, ValueError, KeyError, TypeError):
        if DEBUG:
            raise
        return False


DEBUG = False


def module_from(source: str):
    mod = types.ModuleType("meaning_pack_read_mutant")
    mod.__file__ = str(ROOT / "scripts/meaning_pack_read.py")
    exec(compile(source, "meaning_pack_read_mutant", "exec"), mod.__dict__)
    return mod


def library_from(source: str):
    mod = types.ModuleType("meaning_pack_mutant")
    mod.__package__ = "signtranslator.generation"
    exec(compile(source, "meaning_pack_mutant", "exec"), mod.__dict__)
    return mod


def test_the_battery_holds_on_the_code():
    assert battery(module_from(SOURCE)) and library_battery(library_from(LIBRARY))


@pytest.mark.parametrize("old,new", MUTANTS)
def test_every_mutant_is_killed(old, new):
    assert SOURCE.count(old) == 1, old
    assert not battery(module_from(SOURCE.replace(old, new)))


@pytest.mark.parametrize("old,new", LIBRARY_MUTANTS)
def test_every_library_mutant_is_killed(old, new):
    assert LIBRARY.count(old) == 1, old
    assert not library_battery(library_from(LIBRARY.replace(old, new)))


# ---- the job -----------------------------------------------------------------------------------------------------------------------

def test_the_job_parses_and_keeps_its_order():
    assert subprocess.run(["bash", "-n", str(JOB)]).returncode == 0
    job = JOB.read_text()
    for needle in ('EXPECT_GPU=${EXPECT_GPU:-NVIDIA L40S}', "smoke-check --output-file", 'cache 201 "$D/smoke/cache-$RUN"', '--void-prefix "$D/void"',
                   'MP_CACHE_ONLY', '--store-key "$D/inputs/plan.json"', 'run start --prefix "$D" --run "$RUN"', 'run others --prefix "$D"',
                   '"$D/partial/$RUN"', 'RUN_TIMEOUT=${RUN_TIMEOUT:-14400}', '--store-key "$D/inputs/entries.json"', 'MEANING-PACK-READ-DONE',
                   '> "$W/quiet/$name.log" 2>&1', 'BUDGET_SECONDS=${BUDGET_SECONDS:-108000}', 'case "$POD" in 0|1|2|3|4)', '--extra-cache-key',
                   'D=$O/round20/meaning-pack-read', 'T=scripts/meaning_pack_read.py', '--comp-a-job-file runpod/fleet/meaning_pack_read.sh'):
        assert needle in job, needle
    assert "TFC_" not in job and "TIMING-FLOOR-CAP-READ-DONE" not in job and "timing-floor-cap-read" not in job and "timing_floor_cap" not in job
    smoke = job.index("smoke-check --output-file")
    declared = job.index('[ -n "${MP_DECLARED:-}" ] || { alert "MP_DECLARED is not set: no declared read')
    assert smoke < declared < job.index("run preflight") < job.index('--store-key "$D/inputs/plan.json"') < job.index("run start")
    assert job.index("MP_CACHE_ONLY:-0") < job.index('--store-key "$D/inputs/plan.json"')
    assert job.index('upload --out-dir "$OUT/draw$k" --prefix "$D/draws/draw$k"') > job.index('read_draw "$k"')
