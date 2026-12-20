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
    assert all(r["entry"] != "is" for r in rows if r.get("via") == "gated")   # stop words never added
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


def test_stage1_selection_with_expansion_returns_letters_and_groups():
    details, words = ce.stage1_selection(["Brad cut", "dog"], VOCAB, dict(spelling=dict(lexicon=LEX)))
    assert words == [["b", "r", "a", "d", "cut"], ["dog"]]
    assert ce.spelling_groups(details) == [[0, 0, 0, 0, None], [None]]


# ---- the spelled frame plan ---------------------------------------------------------------------------------------

def test_letter_weights():
    assert vx.letter_weights(1) == [.30] and vx.letter_weights(2) == [.22, .30]
    assert vx.letter_weights(5) == [.22, .16, .16, .16, .30]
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
    body = .5 + .4 + .22 + .16 + .30 + 2 * .05 + .7 * (.5 + .22) / 2 + .7 * (.30 + .4) / 2
    assert plan["body_planned"] == round(body * 24, 2)
    assert plan["gaps"][1] <= 2 and plan["gaps"][2] <= 2                # between letters: a short join
    assert plan["cores"][3] > plan["cores"][2]                            # the last letter is held longest
    assert plan["spelled"]["letters"] == 3 and plan["spelled"]["words"] == 1
    assert plan["spelled"]["letters_per_second"] > 0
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


# ---- the letter check ---------------------------------------------------------------------------------------------

def test_letter_check_needs_a_valid_classifier_and_enough_letters():
    rng = np.random.default_rng(1)
    centres = {c: rng.normal(size=8) * 5 for c in "abcdefghijklmnopqrstuvwxyz"}
    near = lambda c, n, s=.3: [centres[c] + rng.normal(scale=s, size=8) for _ in range(n)]   # noqa: E731
    train = {c: near(c, 2) for c in centres}
    held = {c: near(c, 1) for c in "abcdefghi"}
    samples = {c: near(c, 16) for c in centres}
    out = vx.letter_check(train, held, samples)
    assert out["valid"] and out["real_accuracy"] == 1. and out["spelling_allowed"] and len(out["passing"]) == 26
    bad = dict(samples, **{c: near("a", 16) for c in "bcdefgh"})        # seven letters generated as "a"
    out = vx.letter_check(train, held, bad)
    assert "b" not in out["passing"] and len(out["passing"]) == 19 and not out["spelling_allowed"]   # 20 needed
    assert vx.letter_check(train, held, bad, dict(letters_needed=19))["spelling_allowed"]
    shuffled = {c: near(d, 1) for c, d in zip("abcdefghi", "bcdefghia")}   # the classifier fails on real clips
    out = vx.letter_check(train, shuffled, samples)
    assert not out["valid"] and out["passing"] == [] and not out["spelling_allowed"]
    assert vx.classify_handshapes([centres["q"]], vx.letter_centroids(train)) == ["q"]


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
