"""The meaning trace (signtranslator/planning/meaning_trace.py): the audit's lexical collisions (section 5.5), suggestions
versus negation, obligation versus prohibition, numbers with units, names, pronouns, licensed omissions, NMM evidence,
conflicts, the guard's verdicts, determinism, a mutation that drops n't handling, and the report script's counts."""
import copy
import json

import pytest

from signtranslator.generation.compositional import KEPT, selection_details
from signtranslator.generation.vocabulary_expansion import expanded_selection
from signtranslator.planning import meaning_trace as mt

#: the audit's synthetic vocabulary (section 5.5), plus a few words for the other cases
AUDIT = {w: 1. for w in ("have", "money", "not", "go", "can", "will", "i")}
VOCAB = dict(AUDIT, **{w: 1. for w in ("must", "you", "why", "cup", "flour", "two", "thirty", "minute", "dollar",
                                       "five", "first", "step", "john", "nice", "need", "twenty", "bake", "add")})


def official(text, vocab=AUDIT):
    rows = selection_details(text, vocab)
    return mt.meaning_trace(text, rows, selector="official")


def contractions(text, vocab=AUDIT, **kw):
    rows = expanded_selection(text, vocab, contractions=True, **kw)
    return mt.meaning_trace(text, rows, selector="contractions")


def entries(trace):
    return [e["entry"] for e in trace["plan"]]


def of_type(trace, kind, subtype=None):
    return [it for it in trace["items"] if it["type"] == kind and (subtype is None or it["subtype"] == subtype)]


def one(trace, kind, subtype=None):
    found = of_type(trace, kind, subtype)
    assert len(found) == 1, found
    return found[0]


# ---- the audit's examples (section 5.5) ---------------------------------------------------------------------------

def audit_examples():
    """Every assertion on the audit's collisions; a separate function so the mutation test can run it."""
    plain, negated = official("I have money"), official("I don't have money")
    assert entries(plain) == entries(negated) == ["money"]                 # the collision the audit found
    assert not of_type(plain, "negation") and plain["guard"]["status"] == "complete"
    neg = one(negated, "negation")
    assert neg["text"] == "don't" and neg["subtype"] == "contraction" and neg["state"] == "missing" and neg["critical"]
    assert negated["guard"]["status"] == "incomplete"
    assert [x["id"] for x in mt.critical_missing(negated)] == [neg["id"]]
    fixed = contractions("I don't have money")
    assert entries(fixed) == ["not", "money"] and one(fixed, "negation")["state"] == "realized"
    assert fixed["guard"]["status"] == "complete"

    cant, wont = official("I can't go"), official("I won't go")
    assert entries(cant) == entries(wont) == entries(official("go")) == ["go"]
    assert one(cant, "negation")["state"] == "missing" and one(cant, "modality")["state"] == "missing"
    assert {(x["type"], x["state"]) for x in mt.critical_missing(cant)} == {("negation", "missing"), ("modality", "missing")}
    assert one(wont, "negation")["state"] == "missing" and wont["guard"]["status"] == "incomplete"

    cant2, wont2 = contractions("I can't go"), contractions("I won't go")
    assert entries(cant2) == ["can", "not", "go"] and entries(wont2) == ["will", "not", "go"]
    m, g = one(cant2, "modality"), one(cant2, "negation")
    assert (m["concept"], m["reading"], m["state"], m["negated"]) == ("ability", "inability", "realized", g["id"])
    assert (g["scope"], g["modal_item"], g["state"]) == ("modal", m["id"], "realized")
    m = one(wont2, "modality")
    assert (m["concept"], m["reading"], m["state"]) == ("future", "negative_future", "realized")
    assert cant2["guard"]["status"] == wont2["guard"]["status"] == "complete"


def test_the_audit_collisions_are_traced():
    audit_examples()


def test_a_mutation_dropping_nt_handling_fails(monkeypatch):
    """Drop n't from the trigger (as a regression would): the audit's assertions must fail."""
    real = mt.is_negation_word
    monkeypatch.setattr(mt, "is_negation_word", lambda t: not t.endswith("n't") and real(t))
    with pytest.raises(AssertionError):
        audit_examples()


def test_a_mutation_dropping_the_trace_of_contraction_parts_fails(monkeypatch):
    """A plan that gave a contraction's later part no source span (the NOT of can't) must not pass the audit."""
    real = mt.plan_from_rows

    def broken(rows):
        plan, n = real(rows)
        return [e for e in plan if not (e["via"] == "contraction" and e["entry"] == "not")], n
    monkeypatch.setattr(mt, "plan_from_rows", broken)
    with pytest.raises(AssertionError):
        audit_examples()


def test_cannot_and_can_not():
    for text in ("I cannot go", "I can not go"):
        t = official(text)
        m, g = one(t, "modality"), one(t, "negation")
        assert m["reading"] == "inability" and g["scope"] == "modal" and g["modal_item"] == m["id"]
    assert entries(official("I can not go")) == ["can", "not", "go"]
    assert official("I can not go")["guard"]["status"] == "complete"
    t = official("I cannot go")                     # "cannot" is no vocabulary entry: both lost
    assert entries(t) == ["go"] and t["guard"]["status"] == "incomplete"


# ---- suggestions, questions -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["Why don't you go", "Why don't you go?", "So why don't we go.", "Okay, why don't you go?"])
def test_why_dont_you_is_a_suggestion_not_a_negation(text):
    t = official(text, VOCAB)
    assert not of_type(t, "negation")
    s = one(t, "question", "suggestion")
    assert s["state"] == "uncertain" and not s["critical"]
    assert [n["reason"] for n in t["not_items"]] == ["suggestion"]
    assert t["guard"]["status"] != "incomplete" and not t["conflicts"]
    c = contractions(text, VOCAB)                   # the expansion signs NOT: a suggestion turned into a negation
    assert "not" in entries(c)
    assert [x["reason"] for x in c["conflicts"]] == ["suggestion"] and c["guard"]["status"] == "incomplete"
    assert "negation added" in mt.describe(c)


def test_a_plain_negation_after_why_is_still_a_negation():
    t = official("I don't know why", VOCAB)
    assert one(t, "negation")["state"] == "missing" and not of_type(t, "question", "suggestion")


def test_negative_polar_and_tag_questions_negate_nothing():
    t = contractions("Isn't it nice?", VOCAB)
    assert not of_type(t, "negation") and one(t, "question", "negative_polar")
    assert [c["reason"] for c in t["conflicts"]] == ["question_auxiliary"]
    t = official("You like it, don't you?", VOCAB)
    assert not of_type(t, "negation") and one(t, "question", "tag")["text"] == "don't you"


def test_wh_and_yes_no_questions():
    t = official("Why do you go?", VOCAB)
    q = one(t, "question", "wh")
    assert q["wh_word"] == "why" and q["state"] == "realized" and q["channels"] == ["manual"]
    t = official("Do you have money?", VOCAB)
    assert one(t, "question", "yes_no")["state"] == "missing"          # no manual sign; no NMM given
    assert not of_type(official("You have money.", VOCAB), "question")


def test_idioms_are_not_negations():
    t = official("No problem, I go.", VOCAB)
    assert not of_type(t, "negation") and t["not_items"][0]["reason"] == "idiom"


@pytest.mark.parametrize("text, subtype", [("I never go", "never"), ("Nobody goes", "quantifier"),
                                           ("I have no money", "determiner"), ("Go without money", "without"),
                                           ("Neither you nor I go", "coordination"), ("Nothing's wrong", "quantifier"),
                                           ("No one goes", "determiner")])
def test_negation_forms(text, subtype):
    negs = of_type(official(text, VOCAB), "negation")
    assert negs and negs[0]["subtype"] == subtype and all(n["critical"] for n in negs)
    if text.startswith("No one"):
        assert negs[0]["text"] == "no one" and not of_type(official(text, VOCAB), "number")


# ---- modality: obligation versus prohibition ------------------------------------------------------------------------

def test_dont_have_to_is_no_obligation_and_must_not_is_prohibition():
    none_ = official("I don't have to go.", VOCAB)
    must = official("I must not go.", VOCAB)
    m1, g1 = one(none_, "modality"), one(none_, "negation")
    m2, g2 = one(must, "modality"), one(must, "negation")
    assert (m1["concept"], m1["modal"], m1["reading"], g1["scope"]) == ("obligation", "have to", "no_obligation", "modal")
    assert (m2["concept"], m2["modal"], m2["reading"], g2["scope"]) == ("obligation", "must", "prohibition", "predicate")
    assert m1["negated"] == g1["id"] and m2["negated"] == g2["id"]
    assert entries(must) == ["must", "not", "go"] and must["guard"]["status"] == "complete"
    assert entries(none_) == ["go"] and none_["guard"]["status"] == "incomplete"
    # the expansion signs NOT GO: it reads "don't go", so the negation is uncertain and the modal missing
    c = contractions("I don't have to go.", VOCAB)
    assert entries(c) == ["not", "go"]
    assert one(c, "negation")["state"] == "uncertain" and one(c, "modality")["state"] == "missing"
    assert c["guard"]["status"] == "incomplete" and "have to" in mt.describe(c)


@pytest.mark.parametrize("text, reading, scope", [
    ("You mustn't go", "prohibition", "predicate"), ("You needn't go", "no_obligation", "modal"),
    ("You don't need to go", "no_obligation", "modal"), ("You do not have to go", "no_obligation", "modal"),
    ("You don't really have to go", "no_obligation", "modal"), ("You shouldn't go", "advice_against", "predicate"),
    ("You may not go", "ambiguous_not_permitted_or_possibly_not", "ambiguous"),
    ("You might not go", "possibility_not", "predicate"), ("I couldn't go", "inability", "modal")])
def test_modal_readings(text, reading, scope):
    t = official(text, VOCAB)
    m, g = one(t, "modality"), one(t, "negation")
    assert (m["reading"], g["scope"], g["modal_item"]) == (reading, scope, m["id"])


def test_affirmative_modals_and_nouns():
    t = official("You have to go and you should go, I'll go, I've got to go.", VOCAB)
    got = [(m["modal"], m["reading"], m["critical"]) for m in of_type(t, "modality")]
    assert got == [("have to", "obligation", True), ("should", "advice", True), ("i'll", "future", False),
                   ("got to", "obligation", True)]
    assert not of_type(official("I bought a can of soup and his will", VOCAB), "modality")
    # future and conditional are not critical: their loss alone does not make the output incomplete
    assert official("I will go", {"go": 1.})["guard"]["status"] == "complete"


# ---- numbers and units ----------------------------------------------------------------------------------------------

def test_numbers_with_units():
    text = "Add 2 cups of flour and bake for 30 minutes."
    t = official(text, VOCAB)
    nums = of_type(t, "number")
    assert [(n["subtype"], n["text"], n["state"]) for n in nums] == [
        ("cardinal", "2", "missing"), ("unit", "cups", "realized"), ("cardinal", "30", "missing"),
        ("unit", "minutes", "realized")]
    assert nums[1]["of"] == nums[0]["id"] and nums[3]["of"] == nums[2]["id"] and all(n["critical"] for n in nums)
    assert t["guard"]["status"] == "incomplete"
    d = contractions(text, VOCAB, digits=True)
    assert entries(d) == ["add", "two", "cup", "flour", "bake", "thirty", "minute"]
    assert all(n["state"] == "realized" for n in of_type(d, "number")) and d["guard"]["status"] == "complete"


def test_money_percent_compound_time_ordinal_and_words():
    t = official("It costs $5 or 50% of 2.5 cups at 3:30 pm.", VOCAB)
    got = [(n["subtype"], n["text"], n.get("unit")) for n in of_type(t, "number")]
    assert got == [("cardinal", "5", None), ("unit", "$", "dollar"), ("cardinal", "50", None), ("unit", "%", "percent"),
                   ("compound", "2.5", None), ("unit", "cups", "cups"), ("time", "3:30", None), ("unit", "pm", "pm")]
    t = official("Bake twenty five minutes, the first step, this one.", VOCAB)
    got = [(n["subtype"], n["text"], n["state"]) for n in of_type(t, "number")]
    assert got == [("cardinal", "twenty five", "realized"), ("unit", "minutes", "realized"),
                   ("ordinal", "first", "realized")]
    # a compound signed without its separator is uncertain, never realised
    rows = expanded_selection("Add 2.5 cups", dict(VOCAB, five=1., two=1.), digits=True)
    assert one(mt.meaning_trace("Add 2.5 cups", rows), "number", "compound")["state"] == "missing"
    plan = [dict(index=0, entry="two", lo=1, hi=1, kind="exact", via="x", part=None, channel="manual"),
            dict(index=1, entry="five", lo=2, hi=2, kind="exact", via="x", part=None, channel="manual")]
    tr = mt.meaning_trace("Add 2.5 cups", plan=plan)
    assert one(tr, "number", "compound")["state"] == "uncertain" and tr["guard"]["status"] == "incomplete"  # cups unsigned
    # a symbol unit matched only by a sign elsewhere is uncertain
    plan = [dict(index=0, entry="five", lo=1, hi=1, kind="exact", via="x", part=None, channel="manual"),
            dict(index=1, entry="dollar", lo=0, hi=0, kind="exact", via="x", part=None, channel="manual")]
    assert one(mt.meaning_trace("costs $5", plan=plan), "number", "unit")["state"] == "uncertain"


def test_a_partly_signed_number_is_uncertain():
    t = official("Bake twenty five minutes", {"twenty": 1., "minute": 1., "bake": 1.})
    n = one(t, "number", "cardinal")
    assert n["state"] == "uncertain" and t["guard"]["status"] == "uncertain"


# ---- names, pronouns, licensed omissions ----------------------------------------------------------------------------

def test_named_entities():
    t = official("Hi, I met John Smith in Boston. Boston is big.", VOCAB)
    got = [(n["text"], n["state"]) for n in of_type(t, "named_entity")]
    assert got == [("john smith", "uncertain"), ("boston", "missing")]          # the second Boston opens its sentence
    rows = selection_details("I met John", VOCAB)
    rows = [dict(r, kind="spelled", letters=list("john")) if r["tokens"] == ["john"] else r for r in rows]
    assert one(mt.meaning_trace("I met John", rows), "named_entity")["state"] == "realized"


def test_pronoun_roles_and_the_expletive_it():
    t = official("I told you that she likes her dog and he gave it to them.", VOCAB)
    got = [(p["pronoun"], p["subtype"]) for p in of_type(t, "pronoun")]
    assert got == [("i", "subject"), ("you", "object"), ("she", "subject"), ("her", "possessive"), ("he", "subject"),
                   ("it", "object"), ("them", "object")]
    assert [p["subtype"] for p in of_type(official("Can you go? You go.", VOCAB), "pronoun")] == ["subject", "subject"]
    for text in ("It's important to stir it.", "It is raining.", "It's getting cold."):
        p = of_type(official(text, VOCAB), "pronoun")[0]
        assert p["state"] == "licensed_omission" and p["evidence"][0]["rule"] == "expletive_it", text
    p = of_type(official("It is my dog.", VOCAB), "pronoun")[0]
    assert p["state"] == "missing"
    assert {r for _, r, _ in mt.LICENSED_OMISSIONS} == {"expletive_it"}
    assert not any(it["state"] == "licensed_omission" and not it.get("licensed")
                   for text in ("The dog is a cat.", "I go to the store.") for it in official(text, VOCAB)["items"])


# ---- NMM evidence and conflicts -------------------------------------------------------------------------------------

def with_nmm(text, vocab=VOCAB):
    rows = selection_details(text, vocab)
    words = [r["entry"] for r in rows if r["kind"] in KEPT]
    return mt.meaning_trace(text, rows, scopes=mt.nmm_scopes(text, rows, words))


def test_the_headshake_realises_a_negation_on_a_kept_sign():
    t = with_nmm("I don't have money")
    g = one(t, "negation")
    assert g["state"] == "realized" and g["channels"] == ["nmm"] and t["guard"]["status"] == "complete"
    assert one(with_nmm("Do you have money?"), "question", "yes_no")["channels"] == ["nmm"]


def test_a_headshake_on_a_suggestion_is_a_conflict():
    t = with_nmm("Why don't you go")                       # no question mark: the layer draws a headshake
    assert [(c["channel"], c["reason"]) for c in t["conflicts"]] == [("nmm", "suggestion")]
    assert t["guard"]["status"] == "incomplete"
    assert not with_nmm("Why don't you go?")["conflicts"]   # the layer knows this suggestion


def test_nmm_scopes_need_one_plan_entry_per_word():
    rows = selection_details("I go", VOCAB)
    with pytest.raises(ValueError, match="one for one"):
        mt.nmm_scopes("I go", rows, ["go", "go"])


# ---- the trace itself -----------------------------------------------------------------------------------------------

def test_plan_spans_follow_the_source_tokens():
    rows = expanded_selection("Well I can't go", AUDIT, contractions=True)
    plan, n = mt.plan_from_rows(rows)
    assert n == 4 and [(e["entry"], e["lo"], e["hi"], e["via"]) for e in plan] == [
        ("can", 2, 2, "contraction"), ("not", 2, 2, "contraction"), ("go", 3, 3, "official")]


def test_the_trace_is_deterministic_and_serialisable():
    text = "Why don't you add 2 cups? I can't, John won't and we don't have to."
    a = contractions(text, VOCAB, digits=True)
    b = contractions(text, VOCAB, digits=True)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert json.loads(json.dumps(a)) == a
    assert sorted({it["id"] for it in a["items"]}) == sorted(f"m{k}" for k in range(len(a["items"])))
    assert all(it["state"] in mt.STATES and it["type"] in mt.TYPES and it["evidence"] for it in a["items"])
    assert a["summary"] == {k: {s: sum(1 for it in a["items"] if it["type"] == k and it["state"] == s) for s in mt.STATES}
                            for k in {it["type"] for it in a["items"]}}


def test_a_selection_of_another_text_is_refused():
    rows = selection_details("I go", VOCAB)
    with pytest.raises(ValueError, match="not this text"):
        mt.meaning_trace("I went", rows)
    with pytest.raises(ValueError, match="not this text"):
        mt.meaning_trace("I go now", rows)


def test_text_whose_case_cannot_be_recovered_still_traces():
    t = official("I don’t have money")                   # a curly apostrophe
    assert one(t, "negation")["text"] == "don't"
    assert mt.meaning_trace("", []) ["items"] == []


def test_the_guard_does_not_change_the_selection():
    text = "I don't have money"
    rows = selection_details(text, AUDIT)
    before = copy.deepcopy(rows)
    mt.meaning_trace(text, rows)
    assert rows == before


# ---- the report script --------------------------------------------------------------------------------------------

def test_the_report_counts(tmp_path):
    import scripts.meaning_trace_report as rep
    texts = tmp_path / "t.txt"
    texts.write_text("I don't have money\nI can't go\nWhy don't you go\nI have money\nI don't have money\n")
    vocab = tmp_path / "v.json"
    vocab.write_text(json.dumps(sorted(VOCAB)))
    out = tmp_path / "r.json"
    assert rep.main(["--texts", str(texts), "--vocab", str(vocab), "--output", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["texts"]["rows"] == 5 and r["texts"]["distinct_traced"] == 4
    o, c = r["selectors"]["official"], r["selectors"]["contractions"]
    assert o["items"]["negation"] == {"licensed_omission": 0, "missing": 2, "realized": 0, "uncertain": 0}
    assert c["items"]["negation"]["realized"] == 2
    assert o["nt_sentences"] == {"all_realized": 0, "any_missing": 2, "any_uncertain": 0, "sentences": 2}
    assert c["nt_sentences"]["all_realized"] == 2
    assert c["conflicts"] == {"spurious_negation:manual:suggestion": 1} and not o["conflicts"]
    # the headshake carries "don't have money"; on "can't go" it lands on GO with CAN lost: uncertain
    assert r["selectors"]["official+nmm"]["items"]["negation"] == {"licensed_omission": 0, "missing": 0, "realized": 1,
                                                                    "uncertain": 1}
    assert o["guard"] == {"complete": 2, "incomplete": 2}
    with pytest.raises(SystemExit, match="overwrite"):
        rep.main(["--texts", str(texts), "--vocab", str(vocab), "--output", str(out)])


def test_the_report_reads_only_c02_and_c04(monkeypatch):
    import scripts.meaning_trace_report as rep
    import measure_nmm_kinematics as mnk
    header = "VIDEO_ID\tVIDEO_NAME\tSENTENCE_ID\tSENTENCE_NAME\tSTART_REALIGNED\tEND_REALIGNED\tSENTENCE\n"
    lines = [f"v\tv\t{k}\ts{k}\t0\t1\ttext {k}\n" for k in range(6)]

    class Store:
        def get(self, key):
            assert key == mnk.CSV_KEY
            return (header + "".join(lines)).encode()
    comps = {"s0": "c02", "s1": "c04", "s2": "c01", "s3": "c03", "s4": "c05", "s5": "c00"}
    monkeypatch.setattr(mnk, "PLAN", type("P", (), {"read_text": lambda self: json.dumps({"sample_components": comps})})())
    texts, source = rep.how2sign_train_texts(Store())
    assert texts == ["text 0", "text 1"] and source["by_component"] == {"c02": 1, "c04": 1}


def test_why_not_is_a_suggestion_whose_not_is_lexical():
    t = official("So why not make your own?", dict(VOCAB, make=1.))
    assert entries(t)[:2] == ["why", "not"] and not of_type(t, "negation") and not t["conflicts"]
    assert one(t, "question", "suggestion")["text"] == "why not" and t["not_items"][0]["reason"] == "why_not"
    assert one(official("Why not?", VOCAB), "question", "wh")       # a question, not a suggestion
    assert not of_type(official("Why not?", VOCAB), "question", "suggestion")


def test_a_contracted_pronoun_does_not_sign_its_modal():
    t = contractions("We'll go", {"we": 1., "go": 1.})
    assert entries(t) == ["we", "go"]
    assert one(t, "modality")["state"] == "missing" and one(t, "pronoun")["state"] == "realized"


# ---- review fixes (independent review, 2026-12-22) ------------------------------------------------------------------

REVIEW = dict(VOCAB, **{w: 1. for w in ("say", "know", "here", "said", "stop", "like", "care", "help", "laugh",
                                        "better", "people", "flour", "smile")})


@pytest.mark.parametrize("text, lost", [("I didn't say he doesn't go.", "doesn't"),
                                        ("He doesn't know she isn't here", "isn't"),
                                        ("I never said he didn't go", "didn't")])
def test_a_headshake_realises_only_the_negation_that_started_it(text, lost):
    t = with_nmm(text, REVIEW)
    negs = {g["text"]: g for g in of_type(t, "negation")}
    assert len(negs) == 2 and negs[lost]["state"] == "missing"
    assert "another negation's headshake" in negs[lost]["evidence"][0]["note"]
    first = next(g for g in negs.values() if g["text"] != lost)
    assert first["state"] == "realized" and first["channels"] == ["nmm"]
    assert t["guard"]["status"] == "incomplete"


def test_a_moved_headshake_is_uncertain():
    t = with_nmm("Don't stop, don't go.", {"go": 1.})          # the first clause keeps no sign: its shake moves onto GO
    first, second = of_type(t, "negation")
    assert first["state"] == "uncertain" and first["evidence"][0]["placement"] == "nearest_after"
    assert second["state"] == "realized"


def test_a_headshake_needs_a_kept_sign_and_its_own_trigger():
    plan = [dict(index=0, entry="go", lo=2, hi=2, kind="exact", via="x", part=None, channel="manual")]
    trig = dict(marker="negation", lo=1, hi=2, sentence=0, trigger=1, placement="scope")
    text = "I don't go"
    assert one(mt.meaning_trace(text, plan=plan, scopes=[dict(trig, words=[0])]), "negation")["state"] == "realized"
    assert one(mt.meaning_trace(text, plan=plan, scopes=[dict(trig, words=[])]), "negation")["state"] == "missing"
    assert one(mt.meaning_trace(text, plan=plan, scopes=[dict(trig, words=[0], trigger=0)]), "negation")["state"] == \
        "missing"
    yes_no = dict(trig, marker="yes_no", trigger=None, words=[0])
    assert one(mt.meaning_trace(text, plan=plan, scopes=[yes_no]), "negation")["state"] == "missing"


def test_an_unrelated_not_elsewhere_does_not_realise_a_negation():
    text = "I don't go, not now"
    plan = [dict(index=0, entry="go", lo=2, hi=2, kind="exact", via="x", part=None, channel="manual"),
            dict(index=1, entry="not", lo=3, hi=3, kind="exact", via="x", part=None, channel="manual")]
    t = mt.meaning_trace(text, plan=plan)
    states = {g["text"]: g["state"] for g in of_type(t, "negation")}
    assert states == {"don't": "missing", "not": "realized"} and t["guard"]["status"] == "incomplete"


def test_tag_questions_are_excluded_from_negation():
    t = contractions("You like it, don't you?", REVIEW)
    assert not of_type(t, "negation") and one(t, "question", "tag")
    assert not of_type(t, "question", "negative_polar")             # the tag's auxiliary is the tag, not a second item
    assert [c["reason"] for c in t["conflicts"]] == ["question_auxiliary"] and t["guard"]["status"] == "incomplete"


def test_why_dont_you_with_another_verb_is_an_uncertain_negation():
    t = official("Why don't you like it?", REVIEW)
    g = one(t, "negation")
    assert g["ambiguous"] == "suggestion_or_negative_question" and g["state"] == "missing"
    assert not of_type(t, "question", "suggestion") and one(t, "question", "wh")
    assert t["guard"]["status"] == "incomplete"
    c = contractions("Why don't you like it?", REVIEW)
    assert one(c, "negation")["state"] == "uncertain" and not c["conflicts"]
    s = official("Why don't you just try it?", dict(REVIEW, try_=1.))
    assert one(s, "question", "suggestion") and not of_type(s, "negation")
    assert official("Why don't we", REVIEW)["items"][0]["type"] == "negation"   # no verb: not a known suggestion


def test_a_suggestion_signed_as_negation_is_critical_and_missing():
    c = contractions("Why don't you go", VOCAB)
    s = one(c, "question", "suggestion")
    assert s["critical"] and s["state"] == "missing" and s in mt.critical_missing(c)
    assert not one(official("Why don't you go", VOCAB), "question", "suggestion")["critical"]


@pytest.mark.parametrize("text, modal", [("You'd better go", "you'd better"), ("You had better go", "had better")])
def test_had_better_is_critical_advice(text, modal):
    m = one(official(text, REVIEW), "modality")
    assert (m["modal"], m["concept"], m["critical"]) == (modal, "advice", True)
    assert m["state"] == "uncertain"                  # BETTER is signed, but it is not a sign of advice
    assert one(official(text, VOCAB), "modality")["state"] == "missing"


@pytest.mark.parametrize("text", ["Why don't you have a car?", "Why don't you help me?", "Why don't you do it?"])
def test_have_help_and_do_are_not_suggestion_verbs(text):
    t = official(text, REVIEW)
    g = one(t, "negation")
    assert g["ambiguous"] == "suggestion_or_negative_question" and not of_type(t, "question", "suggestion")
    c = contractions(text, REVIEW)
    assert one(c, "negation")["state"] == "uncertain" and not c["conflicts"]


@pytest.mark.parametrize("text", ["I had better results", "We had better luck", "I had better ones", "You'd better the car"])
def test_had_better_before_a_noun_is_no_modal(text):
    assert not of_type(official(text, REVIEW), "modality", "advice")


@pytest.mark.parametrize("text", ["You had better not go", "You'd better.", "I'd better hurry", "You had better be quick"])
def test_had_better_before_a_verb_or_the_end_is_advice(text):
    assert one(official(text, REVIEW), "modality")["concept"] == "advice"


def test_quantities():
    got = [(n["subtype"], n["text"]) for n in of_type(official(
        "Add a couple eggs, a couple of cups, dozens of them, hundreds or thousands of people, millions.", REVIEW),
        "number") if n["subtype"] != "unit"]
    assert got == [("quantity", "couple"), ("quantity", "couple"), ("quantity", "dozens"), ("quantity", "hundreds"),
                   ("quantity", "thousands"), ("quantity", "millions")]
    assert not of_type(official("The couple went home.", REVIEW), "number")


def test_idioms_and_generic_one():
    for text in ("I can't help but laugh", "I couldn't care less"):
        t = official(text, REVIEW)
        assert not of_type(t, "negation") and not of_type(t, "modality") and t["guard"]["status"] == "complete", text
        assert t["not_items"][0]["reason"] == "idiom"
    t = official("It has to do with people", REVIEW)
    assert not of_type(t, "modality")
    assert one(official("It has to go", REVIEW), "modality")["concept"] == "obligation"
    for text in ("One should go.", "So one must go.", "When one has money, go.", "If one can go, go."):
        assert not of_type(official(text, REVIEW), "number"), text
    for text in ("One will be enough.", "One can be enough.", "So one is enough.", "I need one."):
        assert one(official(text, REVIEW), "number", "cardinal")["text"] == "one", text
    assert one(official("Take one cup.", REVIEW), "number", "cardinal")["text"] == "one"


def test_negative_polarity_words_are_uncertain_and_not_critical():
    t = official("I hardly go and few people go, very little money, a few cups, a little flour", REVIEW)
    neg = of_type(t, "negation", "negative_polarity")
    assert [g["text"] for g in neg] == ["hardly", "few", "little"]
    assert all(not g["critical"] and g["state"] == "uncertain" for g in neg)
    assert t["guard"]["status"] == "complete"
    plan = [dict(index=0, entry="hardly", lo=1, hi=1, kind="exact", via="x", part=None, channel="manual")]
    assert one(mt.meaning_trace("I hardly go", plan=plan), "negation")["state"] == "realized"
