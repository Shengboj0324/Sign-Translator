"""Phase 3 vocabulary expansion (``signtranslator/generation/vocabulary_expansion.py``, reports/vocab_expansion.md):
contractions and digits, gated entries, spelling, the spelled frame plan, the quality gate, draw agreement and the
letter check; the default path is the official selection row for row, and the hooks in the evaluation scripts leave a
job or a plan without the new keys unchanged."""
import json

import numpy as np
import pytest

import scripts.round15_compose_eval as ce
import scripts.round15_stage2 as r2
import signtranslator.generation.compositional as comp
import signtranslator.generation.compositional_grammar as cg
import signtranslator.generation.vocabulary_expansion as vx

VOCAB = {"not": 1., "can": 1., "we": 1., "that": 1., "there": 1., "mother": 1., "two": 1., "five": 1., "twenty": 1.,
         "hundred": 1., "nineteen": 1., "ninety": 1., "first": 1., "third": 1., "dog": 1., "run": 1., "thank you": 1.,
         "a lot": 1., "don't know": 1., "can't": 1., "go": 1., "cut": 1., **{c: 1.5 for c in "abcdefghijklmnopqrstuvwxyz"}}
TEXTS = ["We're sure that's the dog, mother's dog.", "I don't know, it's 25 or 1990.", "You can't go; they won't run.",
         "Thank you a lot, Brad! 3rd place, 007, 3d.", "Let's cut it. There's nothing here, isn't it?", "", "dogs running"]


# ---- free fixes ---------------------------------------------------------------------------------------------------

def test_contractions_expand_with_not_kept_and_possessives_dropped():
    assert vx.expand_contraction("don't") == ["do", "not"]
    assert vx.expand_contraction("can't") == ["can", "not"] and vx.expand_contraction("won't") == ["will", "not"]
    assert vx.expand_contraction("isn't") == ["is", "not"] and vx.expand_contraction("couldn't") == ["could", "not"]
    assert vx.expand_contraction("it's") == ["it", "is"] and vx.expand_contraction("that's") == ["that", "is"]
    assert vx.expand_contraction("mother's") == ["mother"]                      # possessive
    assert vx.expand_contraction("we're") == ["we", "are"] and vx.expand_contraction("i'm") == ["i", "am"]
    assert vx.expand_contraction("you'll") == ["you", "will"] and vx.expand_contraction("we've") == ["we", "have"]
    assert vx.expand_contraction("he'd") == ["he", "would"] and vx.expand_contraction("let's") == ["let", "us"]
    for t in ("dog", "o'clock", "rock'n'roll", "'s", "3's"):
        assert vx.expand_contraction(t) is None


def test_number_words_cardinals_years_and_ordinals():
    nw = vx.number_words
    assert nw("0") == ["zero"] and nw("7") == ["seven"] and nw("13") == ["thirteen"] and nw("40") == ["forty"]
    assert nw("25") == ["twenty", "five"] and nw("100") == ["one", "hundred"] and nw("105") == ["one", "hundred", "five"]
    assert nw("2500") == ["two", "thousand", "five", "hundred"]
    assert nw("1990") == ["nineteen", "ninety"] and nw("1900") == ["nineteen", "hundred"]
    assert nw("1905") == ["nineteen", "oh", "five"] and nw("2015") == ["twenty", "fifteen"]
    assert nw("2005") == ["two", "thousand", "five"]                           # 2000-2009: cardinal
    assert nw("1000000") == ["one", "million"] and nw("999999999")[:3] == ["nine", "hundred", "ninety"]
    assert nw("1st") == ["first"] and nw("22nd") == ["twenty", "second"] and nw("3rd") == ["third"]
    assert nw("100th") == ["one", "hundredth"] and nw("12th") == ["twelfth"]
    for t in ("007", "3d", "0th", "1000000000", "dog", "01st"):
        assert nw(t) is None
    with pytest.raises(ValueError):
        vx.cardinal_words(-1)


def test_default_is_the_official_selection_row_for_row():
    for t in TEXTS:
        assert vx.expanded_selection(t, VOCAB) == comp.selection_details(t, VOCAB)
        assert vx.expanded_selection(t, VOCAB, extra_vocab={}, spelling=None) == comp.selection_details(t, VOCAB)
    details, words = ce.stage1_selection(TEXTS, VOCAB)
    assert details == [comp.selection_details(t, VOCAB) for t in TEXTS]
    assert words == [comp.select_words(t, VOCAB) for t in TEXTS]


def official_rows(t):
    return [r for r in comp.selection_details(t, VOCAB) if r["kind"] != "unmatched"]


@pytest.mark.parametrize("text", TEXTS)
def test_free_fixes_never_change_an_official_row_and_keep_the_token_count(text):
    rows = vx.expanded_selection(text, VOCAB, contractions=True, digits=True)
    kept = [r for r in rows if "via" not in r and r["kind"] != "unmatched"]
    assert kept == official_rows(text)                                    # official matches untouched, in order
    assert sum(len(r["tokens"]) for r in rows) == len(comp.normalise(text))   # each token counted once
    st = vx.expansion_statistics([rows])
    assert st["tokens"] == len(comp.normalise(text))


def test_free_fixes_sign_the_parts_the_vocabulary_has():
    w = lambda t, **o: vx.words_and_groups(vx.expanded_selection(t, VOCAB, **o))[0]   # noqa: E731
    assert w("We're sure that's the dog.") == ["dog"]                    # official: contractions unmatched
    assert w("We're sure that's the dog.", contractions=True) == ["we", "that", "dog"]
    assert w("mother's dog", contractions=True) == ["mother", "dog"]
    assert w("it isn't", contractions=True) == ["not"]                   # is: stop word; not: kept
    assert w("they won't", contractions=True) == ["not"]                 # will: not in the vocabulary
    assert w("I don't know", contractions=True) == ["don't know"]        # an entry with the apostrophe wins
    assert w("you can't", contractions=True) == ["can't"]                # the vocabulary's own contraction entry
    assert w("it's 25 in 1990, 3rd", digits=True) == ["twenty", "five", "nineteen", "ninety", "third"]
    assert w("it's 25", contractions=True) == []                         # digits off: 25 stays unmatched
    rows = vx.expanded_selection("we're 25", VOCAB, contractions=True, digits=True)
    assert [(r["tokens"], r["entry"], r.get("via")) for r in rows] == [
        (["we're"], "we", "contraction"), (["25"], "twenty", "number"), ([], "five", "number")]
    st = vx.expansion_statistics([rows])
    assert st["shares"] == {"contraction": .5, "number": .5} and st["content_coverage"] == 1.


def test_a_contraction_with_no_kept_part_keeps_one_row():
    rows = vx.expanded_selection("it's", VOCAB, contractions=True)           # "it" is lost: still unmatched
    assert rows == [dict(tokens=["it's"], entry=None, kind="unmatched", via="contraction", parts=["it", "is"])]
    rows = vx.expanded_selection("i'm", {"dog": 1.}, contractions=True, stop_words=comp.STOP_WORDS | {"i"})
    assert rows[0]["kind"] == "stop"                                          # every part a stop word
    rows = vx.expanded_selection("you'll", VOCAB, contractions=True)
    assert rows[0]["kind"] == "unmatched" and rows[0]["tokens"] == ["you'll"]


R10_NUMBERS = {w: 1. for w in ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
                                "fifteen sixteen seventeen eighteen nineteen twenty thirty forty hundred thousand "
                                "million first second third").split()}       # r10's number words: no fifty..ninety, no oh


@pytest.mark.parametrize("text, words", [
    ("285", []),                          # two hundred eighty five: eighty is missing, so nothing (not "two hundred five")
    ("1990", []),                         # nineteen ninety: not "nineteen"
    ("75", []),                           # seventy five: not "five"
    ("1905", []),                         # nineteen oh five: "oh" is missing
    ("1,000", []), ("$3.50", []), ("2.5", []), ("$ 3", []), ("3:30", []), ("1/2", []), ("12.5%", []),
    ("1000", ["one", "thousand"]), ("240", ["two", "hundred", "forty"]), ("1900", ["nineteen", "hundred"]),
    ("we have 3 dogs", ["three"]), ("3rd", ["third"]), ("10%", ["ten"]), ("it is 25.", ["twenty", "five"]),
    ("3, 4 and 5", ["three", "four", "five"]),                         # a comma and a space: three numbers
])
def test_a_number_is_signed_whole_or_not_at_all(text, words):
    rows = vx.expanded_selection(text, R10_NUMBERS, digits=True)
    assert vx.words_and_groups(rows)[0] == words
    assert sum(len(r["tokens"]) for r in rows) == len(comp.normalise(text))


def test_compound_digit_tokens():
    assert vx.compound_digit_tokens("1,000 and 2.5 or $3 at 3:30, 7") == [True, True, False, True, True, False, True,
                                                                         False, True, True, False]
    assert vx.compound_digit_tokens("it's 25") == [False, False] and vx.compound_digit_tokens("") == []


def test_years_1000_to_1099_and_2000_to_2009_are_cardinals():
    nw = vx.number_words
    assert nw("1066") == ["one", "thousand", "sixty", "six"] and nw("1099") == ["one", "thousand", "ninety", "nine"]
    assert nw("1000") == ["one", "thousand"] and nw("1100") == ["eleven", "hundred"]
    assert nw("2009") == ["two", "thousand", "nine"] and nw("2010") == ["twenty", "ten"]
    assert nw("2100") == ["two", "thousand", "one", "hundred"]


def test_free_fix_targets_must_pass_g1():
    rows = vx.expanded_selection("we're sure that's it", VOCAB, contractions=True, fix_targets={"that"})
    assert vx.words_and_groups(rows)[0] == ["that"]                    # "we" fails G1 (R5 0.133 on stored draws)
    assert rows[0]["kind"] == "unmatched" and rows[0]["tokens"] == ["we're"]
    assert vx.words_and_groups(vx.expanded_selection("we're", VOCAB, contractions=True, fix_targets={"we"}))[0] == ["we"]
    rows = vx.expanded_selection("25", VOCAB, digits=True, fix_targets={"twenty"})   # "five" not a target: no number
    assert vx.words_and_groups(rows)[0] == [] and rows[0]["kind"] == "unmatched"
    # an official match is never subject to the targets
    assert vx.words_and_groups(vx.expanded_selection("dog", VOCAB, contractions=True, fix_targets=set()))[0] == ["dog"]


# ---- gated entries ------------------------------------------------------------------------------------------------

def test_gated_entries_fill_only_unmatched_runs():
    extra = {"you": .6, "your": .6, "make sure": 1., "sure": .5, "dog": .9, "and": .4, "is": .3, "car": .5,
             "you are": .7}
    t = "Make sure your dog is fine and you are near the car"
    rows = vx.expanded_selection(t, VOCAB, extra_vocab=extra)
    assert [r for r in rows if "via" not in r and r["kind"] != "unmatched"] == official_rows(t)
    gated = [(r["tokens"], r["entry"]) for r in rows if r.get("via") == "gated"]
    # "are" is an official stop row, so "you are" cannot form: runs never cross an official row
    assert gated == [(["make", "sure"], "make sure"), (["your"], "your"), (["and"], "and"), (["you"], "you"),
                     (["car"], "car")]
    assert all(r["entry"] != "is" for r in rows if r.get("via") == "gated")
    # stop words are never added: "doing" is unmatched officially, and its fallback "do" (a stop word) is gated
    rows = vx.expanded_selection("doing", {"dog": 1.}, extra_vocab={"do": .4, "doings": .5})
    assert rows == [dict(tokens=["doing"], entry=None, kind="unmatched")]
    rows = vx.expanded_selection("of the", {"dog": 1.}, extra_vocab={"of the": .4})
    assert all(r.get("via") != "gated" for r in rows)                  # official stop rows are never runs
    # an official match is never split or replaced: "dog" stays official, "thank you" stays one entry
    rows = vx.expanded_selection("thank you dog", VOCAB, extra_vocab={"you": 1., "you dog": 1.})
    assert [r.get("via") for r in rows] == [None, None] and rows[0]["entry"] == "thank you"
    # inflection fallback inside the gated vocabulary
    rows = vx.expanded_selection("cars", VOCAB, extra_vocab={"car": .5})
    assert rows == [dict(tokens=["cars"], entry="car", kind="fallback", via="gated")]


def test_contraction_parts_may_be_gated_entries():
    rows = vx.expanded_selection("you're here", VOCAB, contractions=True, extra_vocab={"you": .6})
    assert rows[0] == dict(tokens=["you're"], entry="you", kind="exact", via="gated", source="you're", part="you",
                           fix="contraction")
    assert vx.expansion_statistics([rows])["sentences_touched"]["gated"] == 1


# ---- spelling -----------------------------------------------------------------------------------------------------

LEX = vx.spelling_lexicon(["I met Brad in Oregon. Brad likes parsley.", "Oregon is big. we cut onions", "the resin"])


def test_spelling_lexicon_counts_and_mid_sentence_capitals():
    assert LEX["counts"]["brad"] == 2 and LEX["counts"]["oregon"] == 2
    assert LEX["capitalised"]["brad"] == [1, 1]                        # the second Brad starts a sentence
    assert LEX["capitalised"]["oregon"] == [1, 1]                      # so does the second Oregon
    assert LEX["capitalised"]["met"] == [0, 1] and "i" not in LEX["capitalised"] and "we" not in LEX["capitalised"]


def test_spelling_candidates_are_names_or_rare_never_function_words():
    sc = lambda t, text="x": vx.spelling_candidate(t, text, LEX, VOCAB)   # noqa: E731
    assert sc("brad") == "name" and sc("oregon") == "name"
    assert sc("zork", "we saw Zork today") == "name"                  # capitalised mid-sentence in its own text
    assert sc("resin") == "rare" and sc("zork") == "rare"
    assert sc("just") is None and sc("you") is None                   # function words
    assert sc("x") is None and sc("abcdefghijklm") is None             # one letter; over 12 letters
    assert sc("it's") is None and sc("r2d2") is None
    assert vx.spelling_candidate("brad", "x", LEX, {"b": 1., "r": 1., "a": 1.}) is None   # a letter missing


def test_spelling_marks_names_by_default_and_rare_words_on_request_within_the_budget():
    text = "Brad got resin and borax in Oregon"
    rows = vx.expanded_selection(text, VOCAB, spelling=dict(lexicon=LEX))
    spelled = [r["entry"] for r in rows if r["kind"] == "spelled"]
    assert spelled == ["brad", "oregon"]                              # names only by default
    rows = vx.expanded_selection(text, VOCAB, spelling=dict(lexicon=LEX, rare=True, max_letters=15))
    # names first (10 letters), then the rarest word that fits the 15-letter budget: borax (0 uses), not resin (1)
    assert [r["entry"] for r in rows if r["kind"] == "spelled"] == ["brad", "borax", "oregon"]
    rows = vx.expanded_selection(text, VOCAB, spelling=dict(lexicon=LEX, rare=True, max_letters=30, no_sign={"borax"}))
    assert [r["entry"] for r in rows if r["kind"] == "spelled"] == ["brad", "resin", "oregon"]
    rows = vx.expanded_selection("resins", VOCAB, spelling=dict(lexicon=LEX, rare=True, no_sign={"resin"}))
    assert rows[0]["kind"] == "unmatched"                              # an inflection of a known gloss
    rows = vx.expanded_selection(text, VOCAB, spelling=dict(lexicon=LEX, letters=set("bradoegn")))
    assert [r["entry"] for r in rows if r["kind"] == "spelled"] == ["brad", "oregon"]
    rows = vx.expanded_selection(text, VOCAB, spelling=dict(lexicon=LEX, letters=set("brad")))
    assert [r["entry"] for r in rows if r["kind"] == "spelled"] == ["brad"]          # a failed letter: not spelled
    words, groups = vx.words_and_groups(vx.expanded_selection("Brad cut Oregon dog", VOCAB, spelling=dict(lexicon=LEX)))
    assert words == ["b", "r", "a", "d", "cut", "o", "r", "e", "g", "o", "n", "dog"]
    assert groups == [0, 0, 0, 0, None, 1, 1, 1, 1, 1, 1, None]
    st = vx.expansion_statistics([vx.expanded_selection("Brad cut Oregon dog", VOCAB, spelling=dict(lexicon=LEX))])
    assert st["shares"]["spelling"] == .5 and st["sentences_touched"]["spelling"] == 1


def test_names_skip_signed_words_and_known_glosses_and_spell_possessives():
    lex = vx.spelling_lexicon(["we met John there.", "then John's dog", "the cinema was there", "we saw Gibson"])
    sp = lambda t, **o: [r["entry"] for r in vx.expanded_selection(t, VOCAB, spelling=dict(lexicon=lex, **o))   # noqa: E731
                         if r["kind"] == "spelled"]
    assert sp("so John's dog") == ["john"]                             # possessive: the noun is spelled
    rows = vx.expanded_selection("so John's dog", VOCAB, contractions=True, spelling=dict(lexicon=lex))
    assert [r["entry"] for r in rows if r["kind"] == "spelled"] == ["john"] and rows[1]["tokens"] == ["john's"]
    assert sp("in February with Hello") == []                         # SIGNED_NAMES: months and greetings have signs
    assert sp("we went to the Cinema") == []                          # seen in lower case in train: a title, not a name
    assert sp("so Gibson came", no_sign={"gibson"}) == []             # a known gloss is never spelled, even as a name
    assert vx.spelling_candidate("john's", "x", lex, VOCAB) == "name"


def test_the_letter_budget_goes_to_the_strongest_names_first():
    lex = vx.spelling_lexicon(["we met Brad there", "and Brad left", "the Austin trip", "near Austin"])
    text = "so Zorkon met Brad in Austin"                               # Zorkon: unseen in train, capitalised here
    rows = vx.expanded_selection(text, VOCAB, spelling=dict(lexicon=lex, max_letters=10))
    spelled = [(r["entry"], r["evidence"]) for r in rows if r["kind"] == "spelled"]
    # Brad and Austin are capitalised here and in train (tier 0) and fit 10 letters; Zorkon (tier 2) comes first in the
    # sentence but would only fit with one of them, so it is left out
    assert spelled == [("brad", 0), ("austin", 0)]
    rows = vx.expanded_selection(text, VOCAB, spelling=dict(lexicon=lex, max_letters=16))
    assert [r["entry"] for r in rows if r["kind"] == "spelled"] == ["zorkon", "brad", "austin"]   # sentence order kept


def test_stage1_selection_with_expansion_returns_letters_and_groups():
    details, words = ce.stage1_selection(["Brad cut", "dog"], VOCAB, dict(spelling=dict(lexicon=LEX)))
    assert words == [["b", "r", "a", "d", "cut"], ["dog"]]
    assert ce.spelling_groups(details) == [[0, 0, 0, 0, None], [None]]


# ---- the spelled frame plan ---------------------------------------------------------------------------------------

def test_letter_timing_is_wheatland_table_1():
    # normal column: 0.54 / 0.48 / 0.41 s per letter for 3 / 4 / 5+ letters; shorter words take the 3-letter value
    assert vx.letter_seconds(1) == vx.letter_seconds(3) == .54 and vx.letter_seconds(4) == .48
    assert vx.letter_seconds(5) == vx.letter_seconds(9) == .41
    assert vx.letter_seconds(4, dict(style="careful")) == .71 and vx.letter_seconds(7, dict(style="careful")) == .63
    b = 1 / 24
    assert vx.letter_weights(1) == [.54] and vx.letter_weights(2) == [.54 - b, .54]
    assert vx.letter_weights(5) == [.41 - b] * 4 + [.41]                 # slot = core + bridge; the last has no bridge
    assert sum(vx.letter_weights(5)) + 4 * b == pytest.approx(5 * .41)    # five slots of 0.41 s: 2.44 letters/s
    with pytest.raises(ValueError):
        vx.letter_weights(0)


def test_spelled_plan_is_fitted_plan_without_groups_and_fills_the_sentence_with_them():
    w = [.5, .4, .6, .3]
    assert vx.spelled_fitted_plan(w, [None] * 4, .7, 3.) == cg.fitted_plan(w, .7, 3.)
    groups = [None, 0, 0, 0, None]
    plan = vx.spelled_fitted_plan([.5, 9., 9., 9., .4], groups, .7, 3.)   # letters' given weights are ignored
    R = round(3. * 24)
    assert plan["frames"] == R and sum(plan["cores"]) + sum(plan["gaps"]) == R
    assert len(plan["cores"]) == 5 and len(plan["gaps"]) == 4
    b = 1 / 24
    letters = [.54 - b, .54 - b, .54]
    body = .5 + .4 + sum(letters) + 2 * b + .7 * (.5 + letters[0]) / 2 + .7 * (letters[-1] + .4) / 2
    assert plan["body_planned"] == round(body * 24, 2)
    assert plan["gaps"][1] <= 2 and plan["gaps"][2] <= 2                # between letters: one bridging frame, scaled
    assert plan["spelled"]["letters"] == 3 and plan["spelled"]["words"] == 1
    lps = plan["spelled"]["letters_per_second"]
    assert lps == pytest.approx(3 * 24 / (sum(plan["cores"][1:4]) + plan["gaps"][1] + plan["gaps"][2]))
    with pytest.raises(ValueError):
        vx.spelled_fitted_plan([.5], [None, None], .7, 3.)


def test_stage2_jobs_and_plans_carry_groups_only_when_given():
    plans = [dict(entries=["cut", "b", "e"], generate=[1., 1., 1.], targets=[.2, .2, .2], weights=[.4, .3, .3]),
             dict(entries=["go"], generate=[1.1], targets=[.25], weights=[.5])]
    jobs = r2.plan_jobs(["core_crossfade"], plans, [1, 0], [[0, 1, 2], [0]])
    assert "groups" not in jobs[("core_crossfade", "", 0)]
    model = dict(timing=dict(gap=.1668, default_seconds=.2336, floor=.1))
    j = jobs[("core_crossfade", "", 0)]
    assert r2._fitted(j, range(3), model, 2.) == cg.fitted_plan([.4, .3, .3], cg.gap_ratio(model["timing"]), 2.)
    plans[0]["groups"] = [None, 0, 0]
    jobs = r2.plan_jobs(["core_crossfade"], plans, [1, 0], [[0, 1, 2], [0]])
    j = jobs[("core_crossfade", "", 0)]
    assert j["groups"] == [None, 0, 0] and "groups" not in jobs[("core_crossfade", "", 1)]
    assert r2._fitted(j, range(3), model, 2.) == vx.spelled_fitted_plan([.4, .3, .3], [None, 0, 0],
                                                                         cg.gap_ratio(model["timing"]), 2.)


def test_shuffled_chained_jobs_permute_groups_with_words_and_attach_groups():
    plans = [dict(entries=["cut", "b", "e"], generate=[1., 1., 1.], targets=[.2, .2, .2], weights=[.4, .3, .3]),
             dict(entries=["go"], generate=[1.1], targets=[.25], weights=[.5])]
    plans = r2.attach_groups(plans, [[None, 0, 0], [None]])
    assert plans[0]["groups"] == [None, 0, 0] and "groups" not in plans[1]
    jobs = r2.plan_jobs(["core_chained"], plans, [1, 0], [[2, 0, 1], [0]])
    j = jobs[("core_chained", "/shuffled", 0)]
    assert j["words"] == ["e", "cut", "b"] and j["groups"] == [0, None, 0]
    assert "groups" not in jobs[("core_chained", "/shuffled", 1)]
    with pytest.raises(ValueError):
        r2.attach_groups(plans[:1], [[None]])
    with pytest.raises(ValueError):
        r2.attach_groups(plans, [[None, 0, 0]])                         # one group list per plan


def test_letters_are_exempt_from_the_core_squeeze_cap():
    from types import SimpleNamespace
    cores = [SimpleNamespace(timestamps=np.zeros(n)) for n in (40, 40, 40)]
    plan = dict(cores=[5, 6, 7], gaps=[1, 1], frames=20, lead=0, trail=0)
    job = dict(words=["cut", "b", "e"])
    assert r2._squeeze_natives(job, [0, 1, 2], dict(cores=cores), plan) == [40, 40, 40]
    job["groups"] = [None, 0, 0]
    natives = r2._squeeze_natives(job, [0, 1, 2], dict(cores=cores), plan)
    assert natives == [40, 6, 7]
    capped = cg.cap_core_squeeze(plan, natives, 1.5)
    assert capped["cores"][1:] == [6, 7] and capped["cores"][0] > 5      # only the word is raised
    assert r2._squeeze_natives(job, [2, 0, 1], dict(cores=cores), plan) == [5, 40, 7]   # order: idx maps positions


# ---- the quality gate ---------------------------------------------------------------------------------------------

ANCHORS = dict(v2_r5=.25, agreement=1.)


def good(**kw):
    r = dict(label="CAR", ranks=[1] * 12 + [9] * 4, chosen=0, v2_ranks=[3] * 8 + [50] * 8, agreement=.6)
    r.update(kw)
    return r


def test_gate_admits_a_reliable_entry_and_refuses_each_failure():
    v = vx.gate_entry(good(), ANCHORS)
    assert v["admitted"] and v["failed"] == [] and v["v3d_r5"] == .75 and v["v2_r5"] == .5
    cases = {"G0_label_and_samples": [good(label=None), good(ranks=[1] * 15)],
             "G1_v3d_reliability": [good(ranks=[1] * 7 + [9] * 9)],
             "G2_chosen_recognised": [good(chosen=15), good(chosen=None), good(chosen=16)],
             "G3_v2_reliability": [good(v2_ranks=[3] * 3 + [50] * 13), good(v2_ranks=None), good(v2_ranks=[1] * 8)],
             "G4_draw_agreement": [good(agreement=1.5), good(agreement=None), good(agreement=float("nan"))]}
    for check, records in cases.items():
        for rec in records:
            out = vx.gate_entry(rec, ANCHORS)
            assert not out["admitted"] and check in out["failed"], (check, rec)
    assert vx.gate_entry(good(ranks=[1] * 8 + [9] * 8), ANCHORS)["admitted"]     # R5 exactly 0.5 passes


def test_gate_anchors_and_vocabulary():
    inc = [dict(label="A", v2_ranks=[1] * k + [99] * (16 - k), agreement=a) for k, a in zip(range(1, 17), np.linspace(.1, 1.6, 16))]
    inc.append(dict(label=None, v2_ranks=[1] * 16, agreement=None))
    a = vx.gate_anchors(inc)
    v2 = sorted(k / 16 for k in range(1, 17))
    assert a["v2_r5"] == pytest.approx(np.quantile(v2, .1)) and a["incumbents"] == 16
    assert a["agreement"] == pytest.approx(np.quantile(np.linspace(.1, 1.6, 16), .9))
    with pytest.raises(ValueError):
        vx.gate_anchors([dict(label=None)])
    admitted, verdicts = vx.gate_vocabulary({"car": .5, "bus": .6, "you": .4},
                                            {"car": good(), "you": good(ranks=[50] * 16)}, ANCHORS)
    assert admitted == {"car": .5} and verdicts["bus"]["failed"] == ["no_record"] and not verdicts["you"]["admitted"]


def test_r5_and_resample_track():
    assert vx.r5([1, 5, 6, 100]) == .5 and vx.r5([]) is None and vx.r5(None) is None
    x = np.arange(10.)[:, None] * np.ones((1, 2))
    y = vx.resample_track(x, 4)
    assert y.shape == (4, 2) and y[0, 0] == 0 and y[-1, 0] == 9 and y[1, 0] == pytest.approx(3.)
    assert vx.resample_track(np.ones((1, 3)), 5).shape == (5, 3)
    with pytest.raises(ValueError):
        vx.resample_track(np.ones(3))


def test_draw_agreement_is_zero_for_identical_samples_and_grows_with_spread():
    rng = np.random.default_rng(0)
    base = np.cumsum(rng.normal(size=(30, 4)), 0)
    same = [base.copy() for _ in range(4)]
    assert vx.draw_agreement(same) == pytest.approx(0.)
    tight = [base + rng.normal(scale=.1, size=base.shape) for _ in range(6)]
    loose = [base + rng.normal(scale=3., size=base.shape) for _ in range(6)]
    assert vx.draw_agreement(tight) < vx.draw_agreement(loose)
    with pytest.raises(ValueError):
        vx.draw_agreement([base])
    # each feature is standardised: rescaling or shifting one feature leaves the agreement unchanged
    scaled = [t * np.array([1000., 1., 1., 1.]) + np.array([0., 50., 0., 0.]) for t in loose]
    assert vx.draw_agreement(scaled) == pytest.approx(vx.draw_agreement(loose))
    mixed = [np.c_[t[:, :1] * 1e4, t[:, 1:]] for t in tight[:3]] + [np.c_[t[:, :1] * 1e4, t[:, 1:]] for t in loose[:3]]
    assert vx.draw_agreement(mixed) < 10.                               # no single feature dominates by its units


# ---- the letter check ---------------------------------------------------------------------------------------------

def letter_data(seed=1):
    rng = np.random.default_rng(seed)
    centres = {c: rng.normal(size=8) * 5 for c in "abcdefghijklmnopqrstuvwxyz"}
    near = lambda c, n, sd=.3: [centres[c] + rng.normal(scale=sd, size=8) for _ in range(n)]   # noqa: E731
    return rng, centres, near


def test_letter_check_needs_a_valid_classifier_and_enough_letters():
    rng, centres, near = letter_data()
    train = {c: near(c, 2) for c in centres}
    held = {c: near(c, 1) for c in "abcdefghi"}
    samples = {c: near(c, 16, .6) for c in centres}                    # generated: around the letter, not on a clip
    out = vx.letter_check(train, held, samples)
    assert out["valid"] and out["real_accuracy"] == 1. and out["spelling_allowed"] and len(out["passing"]) == 26
    assert out["heldout_letters"] == list("abcdefghi") and not out["validated"]
    assert ["i", "j"] in out["handshape_ambiguous"] and ["x", "z"] in out["handshape_ambiguous"]
    bad = dict(samples, **{c: near("a", 16, .6) for c in "bcdefgh"})   # seven letters generated as "a"
    out = vx.letter_check(train, held, bad)
    assert "b" not in out["passing"] and len(out["passing"]) == 19 and not out["spelling_allowed"]   # 20 needed
    assert vx.letter_check(train, held, bad, dict(letters_needed=19))["spelling_allowed"]
    shuffled = {c: near(d, 1) for c, d in zip("abcdefghi", "bcdefghia")}   # the classifier fails on real clips
    out = vx.letter_check(train, shuffled, samples)
    assert not out["valid"] and out["passing"] == [] and not out["spelling_allowed"]
    assert vx.classify_handshapes([centres["q"]], vx.letter_centroids(train)) == ["q"]


def test_letter_check_refuses_copies_of_a_training_clip():
    rng, centres, near = letter_data(2)
    train = {c: near(c, 2) for c in centres}
    held = {c: near(c, 1) for c in "abc"}
    copied = {c: [train[c][0] + rng.normal(scale=1e-4, size=8) for _ in range(16)] for c in centres}
    out = vx.letter_check(train, held, copied)
    assert all(v == 1. for v in out["per_letter"].values())             # every copy classifies as its letter...
    assert all(v == 1. for v in out["copy_share"].values()) and out["passing"] == []   # ...and none passes
    t = vx.copy_threshold(train)
    pairs = [np.linalg.norm(a - b) for vs in train.values() for a, b in [vs]]
    assert t == pytest.approx(np.quantile(pairs, .1))
    assert vx.copy_share([train["a"][0]], train, t) == 1. and vx.copy_share([], train, t) is None
    with pytest.raises(ValueError):
        vx.copy_threshold({c: vs[:1] for c, vs in train.items()})


def test_heldout_clips_never_enter_the_centroids():
    rng, centres, near = letter_data(3)
    train = {c: near(c, 2) for c in centres}
    # held-out "a" clips sit at "b"'s centre: had they entered the centroids, the "a" centroid would move toward "b"
    held = {"a": [centres["b"] for _ in range(50)]}
    samples = {"a": near("a", 16, .6)}
    out = vx.letter_check(train, held, samples)
    assert out["real_accuracy"] == 0. and not out["valid"]              # held-out clips only test the classifier
    assert vx.letter_check(train, {"a": near("a", 1)}, samples)["per_letter"]["a"] == out["per_letter"]["a"] == 1.


# ---- the stored-read scripts refuse unpinned inputs ---------------------------------------------------------------

def test_scripts_refuse_inputs_that_differ_from_their_pins(tmp_path):
    import scripts.vocab.coverage_after as ca
    import scripts.vocab.stored_reads as sr
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"a": 1}))
    for mod in (sr, ca):
        with pytest.raises(SystemExit):
            mod.load(p, "0" * 64)
    import hashlib
    assert sr.load(p, hashlib.sha256(p.read_bytes()).hexdigest()) == {"a": 1}
    assert sr.label_of("thank you", {"THANKYOU"}) == "THANKYOU" and sr.label_of("dog", {"CAT"}) is None
