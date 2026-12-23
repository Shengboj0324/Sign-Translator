"""The modality mapping option (``vocabulary_expansion.expanded_selection(..., modality=True)``, ``map_modality``) and
its trace state reason "mapped" (``meaning_trace``): off by default and row-for-row the selection without it; never a
label outside the vocabulary or the gate's admitted entries; the documented rules; negated modals keep their negation
and stay distinct; spans that must not be mapped (would, may not, an asking n't) are left alone."""
import itertools
import json
import random

import pytest

import scripts.meaning_trace_report as report
import signtranslator.generation.compositional as comp
import signtranslator.generation.vocabulary_expansion as vx
from signtranslator.planning import meaning_trace as mt

VOCAB = {w: 1. for w in ("go", "try", "must", "maybe", "can", "cannot", "not", "future", "should", "show", "store",
                         "help", "see", "nice", "come", "leave", "stir", "cut", "enter", "love", "better")}
TEXTS = ["I have to go", "I might go", "you could try", "I can't go", "I won't go", "You mustn't go",
         "You don't have to go", "I'll show you", "I'm going to show you", "I'm going to the store", "You may not enter",
         "May I help you?", "You should go", "You ought to go", "I had to leave", "You need to stir", "I'm gonna cut it",
         "You will be able to see it", "I couldn't go", "It would be nice", "You'd better go", "He needn't come",
         "I will not go", "you'll love it", "Can't you see?", "Won't you come?", "Why don't you try?", "a can of soup",
         "It has to do with love", "I can't help but go", "We've got to go", "you gotta go", "Shall we go?",
         "Why won't you like it?", "I cannot go", "might not go", "", "go go go"]


def words(text, vocab=VOCAB, **kw):
    return vx.words_and_groups(vx.expanded_selection(text, vocab, **kw))[0]


def trace(text, vocab=VOCAB, **kw):
    return mt.meaning_trace(text, vx.expanded_selection(text, vocab, **kw))


def items(tr, kind):
    return [it for it in tr["items"] if it["type"] == kind]


def modal_rows(text, vocab=VOCAB, **kw):
    return [r for r in vx.expanded_selection(text, vocab, **kw) if r.get("via") == "modality"]


# ---- off by default ------------------------------------------------------------------------------------------------

def test_off_is_the_selection_without_it_byte_for_byte():
    extra = {"curly hair": 1.6, "shoes": 1.1}
    for t in TEXTS:
        assert json.dumps(vx.expanded_selection(t, VOCAB)) == json.dumps(comp.selection_details(t, VOCAB))
        assert vx.expanded_selection(t, VOCAB, modality=False) == comp.selection_details(t, VOCAB)
        for c, d, e in itertools.product((False, True), (False, True), (None, extra)):
            for targets in (None, frozenset({"not", "go"})):
                kw = dict(contractions=c, digits=d, extra_vocab=e, fix_targets=targets)
                assert json.dumps(vx.expanded_selection(t, VOCAB, modality=False, **kw)) == \
                    json.dumps(vx.expanded_selection(t, VOCAB, **kw))


def test_official_trace_unchanged_and_carries_no_state_reason():
    for t in TEXTS:
        tr = mt.meaning_trace(t, comp.selection_details(t, VOCAB))
        assert not any("state_reason" in it for it in tr["items"])
        assert all("rule" not in e and "mapped" not in e for e in tr["plan"])


# ---- never a label outside the vocabulary or the gate ----------------------------------------------------------------

def test_no_label_outside_the_vocabulary_or_the_admitted_entries():
    rng = random.Random(7)
    pool = sorted(VOCAB) + ["will", "need", "have to", "need to", "perhaps", "you", "i"]
    for trial in range(60):
        vocab = {w: 1. for w in rng.sample(pool, rng.randint(0, len(pool)))}
        extra = {w: 1. for w in rng.sample(["will", "need", "maybe", "should", "can"], rng.randint(0, 2))} or None
        targets = None if trial % 3 else frozenset(rng.sample(sorted(vocab) or ["go"], max(1, len(vocab) // 2)))
        for t in TEXTS:
            for c in (False, True):
                rows = vx.expanded_selection(t, vocab, contractions=c, modality=True, extra_vocab=extra, fix_targets=targets)
                assert [w for r in rows for w in r["tokens"]] == comp.normalise(t)
                for r in rows:
                    if r.get("via") != "modality":
                        continue
                    e = r["entry"]
                    from_vocab = e in vocab and (targets is None or e in targets)
                    assert len(e) > 1 and e not in comp.STOP_WORDS
                    assert from_vocab or (extra and e in extra), (t, r)
                    assert r.get("gated", False) == (not from_vocab)
                    assert r["kind"] == "exact"


def test_nothing_mapped_without_a_label():
    for t in TEXTS:
        assert vx.expanded_selection(t, {"go": 1.}, modality=True) == comp.selection_details(t, {"go": 1.})


# ---- the rules -----------------------------------------------------------------------------------------------------

def test_have_to_is_must_only_if_must_exists():
    assert words("I have to go", modality=True) == ["must", "go"]
    no_must = {k: v for k, v in VOCAB.items() if k != "must"}
    assert words("I have to go", no_must, modality=True) == ["go"] == words("I have to go", no_must)
    assert words("I have to go", dict(VOCAB, **{"have to": 1.}), modality=True) == ["have to", "go"]
    assert words("I have to go", modality=True, fix_targets=frozenset({"go", "not"})) == ["go"]   # MUST not a target
    (r,) = modal_rows("I have to go", modality=True)
    assert r["tokens"] == ["have", "to"] and r["rule"] == "obligation" and r["mapped"] and r["source"] == "have to"
    assert words("I had to leave", modality=True) == ["must", "leave"]
    assert modal_rows("I had to leave", modality=True)[0]["rule"] == "obligation_past"
    assert words("We've got to go", modality=True, contractions=True) == ["must", "go"]
    assert words("you gotta go", modality=True) == ["must", "go"]
    assert words("You need to stir", modality=True) == ["must", "stir"]
    assert words("You need to stir", dict(VOCAB, need=1.), modality=True) == ["need", "stir"]
    assert words("It has to do with love", modality=True) == ["love"]                 # not a modal


def test_might_and_may_are_maybe_and_may_i_is_can():
    assert words("I might go", modality=True) == ["maybe", "go"]
    assert words("I might go", {k: v for k, v in VOCAB.items() if k != "maybe"}, modality=True) == ["go"]
    assert words("I might go", dict(VOCAB, perhaps=1.), modality=True) == ["maybe", "go"]  # preference order
    assert words("might not go", modality=True) == ["maybe", "not", "go"]
    assert words("May I help you?", modality=True) == ["can", "help"]
    assert modal_rows("May I help you?", modality=True)[0]["rule"] == "permission"


def test_could_is_can_with_its_note_and_traced_as_mapped():
    assert words("you could try", modality=True) == ["can", "try"]
    (r,) = modal_rows("you could try", modality=True)
    assert r["rule"] == "ability_past" and r["mapped"] and "past, conditional" in r["note"]
    (m,) = items(trace("you could try", modality=True), "modality")
    assert m["state"] == "uncertain" and m["state_reason"] == "mapped"
    assert any(e.get("reason") == "mapped" and e["rules"] == ["ability_past"] for e in m["evidence"])
    (m,) = items(trace("you could try"), "modality")
    assert m["state"] == "missing" and "state_reason" not in m


def test_future_will_going_to_gonna():
    assert words("I'll show you", modality=True) == ["future", "show"]
    assert words("I will not go", modality=True) == ["future", "not", "go"]
    assert words("I'm going to show you", modality=True) == ["future", "show"]
    assert words("I'm going to show you") == ["go", "show"]                            # the official GO
    assert words("I'm going to the store", modality=True) == ["go", "store"]          # motion: kept
    assert words("I'm gonna cut it", modality=True) == ["future", "cut"]
    assert words("I'll show you", dict(VOCAB, will=1.), modality=True) == ["will", "show"]
    assert words("You will be able to see it", modality=True) == ["future", "can", "see"]
    assert modal_rows("You will be able to see it", modality=True)[1]["rule"] == "able"


def test_never_mapped_would_may_not_had_better():
    assert words("It would be nice", modality=True) == ["nice"]
    assert words("You may not enter", modality=True) == ["not", "enter"]
    assert words("You'd better go", modality=True) == ["better", "go"]
    assert vx.MODALITY_UNMAPPED.keys() == {"conditional", "may_not", "had_better", "negated_obligation",
                                           "unsigned_no_obligation", "month_may", "unsure_could", "past_intention",
                                           "suggestion_shall"}


# ---- negation --------------------------------------------------------------------------------------------------------

def test_negated_modals_keep_negation_and_stay_distinct():
    plans = {}
    for t in ("I can't go", "I won't go", "You mustn't go", "You don't have to go"):
        for c in (False, True):
            tr = trace(t, modality=True, contractions=c)
            plans[(t, c)] = [e["entry"] for e in tr["plan"]]
            (neg,) = items(tr, "negation")
            if t != "You don't have to go":
                assert neg["state"] == "realized", (t, c, neg)
                assert any(mt.is_negation_entry(e) for e in plans[(t, c)])
    assert plans[("I can't go", False)] == ["cannot", "go"] and plans[("I can't go", True)] == ["can", "not", "go"]
    assert plans[("I won't go", False)] == plans[("I won't go", True)] == ["future", "not", "go"]
    assert plans[("You mustn't go", False)] == plans[("You mustn't go", True)] == ["must", "not", "go"]
    # no obligation is never MUST: NOT MUST would read as a prohibition
    assert plans[("You don't have to go", False)] == ["go"]
    assert plans[("You don't have to go", True)] == ["not", "go"]
    assert words("You don't have to go", dict(VOCAB, need=1.), contractions=True, modality=True) == ["not", "need", "go"]
    assert words("He needn't come", dict(VOCAB, need=1.), modality=True) == ["need", "not", "come"]
    assert words("He needn't come", modality=True) == ["come"]
    finals = {tuple(plans[(t, True)]) for t in ("I can't go", "I won't go", "You mustn't go", "You don't have to go")}
    assert len(finals) == 4
    # can't -> CANNOT is the modal's own sign: realised, not mapped; won't -> FUTURE is mapped
    assert items(trace("I can't go", modality=True), "modality")[0]["state"] == "realized"
    m = items(trace("I won't go", modality=True), "modality")[0]
    assert m["state"] == "uncertain" and m["state_reason"] == "mapped" and m["reading"] == "negative_future"
    # couldn't -> CANNOT is mapped (its past is lost); its negation, scoped over the modal, still counts as signed
    tr = trace("I couldn't go", modality=True)
    assert [e["entry"] for e in tr["plan"]] == ["cannot", "go"]
    assert items(tr, "modality")[0]["state_reason"] == "mapped" and items(tr, "negation")[0]["scope"] == "modal"
    assert items(tr, "negation")[0]["state"] == "realized"
    tr = trace("I don't have to go", modality=True, contractions=True)
    assert items(tr, "modality")[0]["state"] == "missing" and items(tr, "negation")[0]["state"] == "uncertain"


def test_a_modal_whose_negation_cannot_be_signed_is_not_mapped():
    no_not = {k: v for k, v in VOCAB.items() if k not in ("not", "cannot")}
    assert words("I won't go", no_not, modality=True) == ["go"]                  # never FUTURE alone
    assert words("I can't go", no_not, modality=True) == ["go"]
    assert words("I couldn't go", modality=True) == ["cannot", "go"]
    assert words("I couldn't go", {k: v for k, v in VOCAB.items() if k != "cannot"}, modality=True) == ["can", "not", "go"]
    assert words("I won't go", modality=True, fix_targets=frozenset({"future", "go"})) == ["go"]   # NOT not a target


def test_an_asking_or_suggesting_nt_gets_no_negation():
    for t in ("Can't you see?", "Won't you come?", "Why don't you try?", "I can't help but go"):
        for c in (False, True):
            off = vx.expanded_selection(t, VOCAB, contractions=c)
            on = vx.expanded_selection(t, VOCAB, contractions=c, modality=True)
            assert mt.meaning_trace(t, on)["conflicts"] == mt.meaning_trace(t, off)["conflicts"]
            assert sum(r["entry"] == "not" for r in on) == sum(r["entry"] == "not" for r in off)


def test_contraction_parts_only_as_the_contraction_fix_left_them():
    v = dict(VOCAB, you=1.)
    assert words("you'll love it", v, modality=True) == ["future", "love"]
    assert words("you'll love it", v, modality=True, contractions=True) == ["you", "future", "love"]
    rows = vx.expanded_selection("you'll love it", v, modality=True, contractions=True)
    assert rows[0]["tokens"] == ["you'll"] and rows[1]["tokens"] == [] and rows[1]["via"] == "modality"


def test_gated_labels_and_gated_words():
    v = {k: x for k, x in VOCAB.items() if k != "maybe"}
    (r,) = modal_rows("I might go", v, modality=True, extra_vocab={"maybe": .5})
    assert r["entry"] == "maybe" and r["gated"]
    rows = vx.expanded_selection("I will go", VOCAB, modality=True, extra_vocab={"will": .5})
    assert [r["entry"] for r in rows if r["kind"] == "exact"] == ["will", "go"] and rows[1]["via"] == "gated"
    assert not [r for r in rows if r.get("via") == "modality"]


# ---- the report ----------------------------------------------------------------------------------------------------

def test_report_counts_mapped_reasons_and_leaves_default_selectors_alone():
    texts = ["I have to go", "I won't go", "It would be nice", "I might go"]
    out = report.summarise(texts, VOCAB, report.SELECTORS)
    assert set(out) == set(report.SELECTORS)
    assert "state_reasons" not in out["official"] and "modality_rows" not in out["contractions+digits"]
    assert out["official"]["items"]["modality"]["missing"] == 4
    assert out["modality"]["items"]["modality"] == dict(licensed_omission=0, missing=1, realized=0, uncertain=3)
    assert out["modality"]["state_reasons"] == {"modality:uncertain:mapped": 3}
    assert out["contractions+modality"]["modality_rows"] == {"future:future": 1, "obligation:must": 1,
                                                            "possibility:maybe": 1}
    assert report.summarise(texts, VOCAB) == {k: out[k] for k in report.DEFAULT_SELECTORS}
    with pytest.raises(SystemExit):
        report.parse_args(["--texts", "x", "--vocab", "y", "--output", "z", "--selectors", "modality,bogus"])


# ---- review fixes (2026-12-23) -------------------------------------------------------------------------------------

REVIEW = dict(VOCAB, **{w: 1. for w in ("rain", "die", "swim", "young", "room", "clean", "no", "nobody", "nothing",
                                        "without", "when", "me", "every", "pay", "change", "burn", "sauce", "easy")})


def test_an_obligation_after_a_negation_word_is_never_must():
    for t in ("No need to go", "Nobody has to go", "Nothing has to change", "Not every room has to be clean",
              "You won't have to go", "We can go without having to pay", "You might not have to go",
              "Few people have to go", "He hardly needs to go", "the need to go", "Every need to go"):
        for c in (False, True):
            rows = vx.expanded_selection(t, REVIEW, contractions=c, modality=True)
            assert "must" not in [r["entry"] for r in rows], (t, c)
            ob = [it for it in items(mt.meaning_trace(t, rows), "modality") if it["concept"] == "obligation"]
            assert ob and all(it.get("state_reason") != "mapped" for it in ob), (t, c)
    assert words("You won't have to go", REVIEW, modality=True) == ["future", "not", "go"]   # won't still mapped
    assert words("You might not have to go", REVIEW, modality=True) == ["maybe", "not", "go"]
    assert words("You have to go", REVIEW, modality=True) == ["must", "go"]
    assert vx.modality_why_not(dict(concept="obligation", modal="has to", reading="obligation", lo=1, hi=2),
                               mt.extract_items("Nobody has to go")[2], {0}) == "negated_obligation"


def test_no_obligation_maps_to_need_only_when_its_negation_is_signed():
    v = dict(REVIEW, need=1.)
    assert words("You didn't have to go", v, modality=True) == ["go"]                  # n't unsigned: no NEED
    assert words("You didn't have to go", v, modality=True, contractions=True) == ["not", "need", "go"]
    assert words("You don't have to go", v, modality=True, fix_targets=frozenset({"need", "go"}),
                 contractions=True) == ["go"]                                          # NOT not a target: unsigned
    tr = trace("You didn't have to go", v, modality=True)
    assert items(tr, "modality")[0]["state"] == "missing"


def test_the_month_may_is_never_mapped():
    for t in ("We met in May", "I was born on May 5", "Last May I left", "until May we rest", "Then May came"):
        assert not modal_rows(t, REVIEW, modality=True), t
    for t in ("we met in may", "May 5 is my birthday", "since may we rest"):               # no capital to go by
        assert not modal_rows(t, REVIEW, modality=True), t
    assert words("In May, it might rain", REVIEW, modality=True) == ["maybe", "rain"]
    assert words("I may go", REVIEW, modality=True) == ["maybe", "go"]


def test_could_epistemic_ability_request_and_unsure():
    assert words("It could rain", REVIEW, modality=True) == ["maybe", "rain"]
    assert words("You could have died", REVIEW, modality=True) == ["maybe", "die"]
    assert modal_rows("You could have died", REVIEW, modality=True)[0]["rule"] == "epistemic_could"
    assert words("Could you help me?", REVIEW, modality=True) == ["can", "help", "me"]
    assert words("I could swim when I was young", REVIEW, modality=True) == ["can", "swim", "when", "young"]
    assert modal_rows("I could swim when I was young", REVIEW, modality=True)[0]["rule"] == "ability_past"
    assert words("The sauce could burn", REVIEW, modality=True) == ["sauce", "burn"]      # unsure: unmapped
    assert not modal_rows("It couldn't be easier", REVIEW, modality=True)                # never MAYBE NOT
    assert words("It could rain", {k: x for k, x in REVIEW.items() if k != "maybe"}, modality=True) == ["rain"]


def test_a_multi_word_entry_straddling_have_to_blocks_the_mapping():
    v = dict(VOCAB, **{"to go": 1.})
    rows = vx.expanded_selection("I have to go", v, modality=True)
    assert rows == comp.selection_details("I have to go", v) and [r["entry"] for r in rows][-1] == "to go"
    v = dict(VOCAB, **{"i have": 1.})
    assert vx.expanded_selection("I have to go", v, modality=True) == comp.selection_details("I have to go", v)


def test_past_intention_and_shall_we_are_not_future():
    assert words("I was going to show you", modality=True) == ["go", "show"]
    assert words("They were going to show you", modality=True) == ["go", "show"]
    assert words("Shall we go?", modality=True) == ["go"]
    assert words("We shall see", modality=True) == ["future", "see"]
    assert "strengthening" in vx.MODALITY_RULES["necessity"][1]
