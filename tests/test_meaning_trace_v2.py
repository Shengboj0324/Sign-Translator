"""The meaning trace's version 2 (signtranslator/planning/meaning_trace.py, proper_nouns.py): questions, suggestions
and names as critical items; v1 unchanged; adversarial cases (questions without '?', rhetorical questions, "Let's"
versus "lets", sentence-initial capitals, all caps, names that are common words); mutations; rc_translate's
``--meaning-guard v2``; the report's v2 counts."""
import json

import pytest

from signtranslator.generation.compositional import selection_details
from signtranslator.generation.vocabulary_expansion import expanded_selection
from signtranslator.planning import meaning_trace as mt
from signtranslator.planning import proper_nouns as pn

#: the RC0 demo's words (docs/RC0_DEMO.md) and a few more
VOCAB = {w: 1. for w in (
    "any", "money", "please", "touch", "she", "come", "party", "tonight", "where", "can", "buy", "train", "ticket",
    "store", "open", "on", "sunday", "apple", "bus", "leave", "we", "wait", "for", "hour", "why", "sit", "down", "my",
    "brother", "live", "in", "not", "go", "try", "how", "about", "pizza", "what", "take", "cup", "hard", "no",
    "question", "suggest", "mind", "close", "door", "bill", "pay", "like", "nice", "new", "boston", "it", "this",
    "cut", "know", "is", "denver")}
DEMO = {"v1-04": "Where can I buy a train ticket?", "v1-05": "Is the store open on Sunday?",
        "v1-09": "Why don't you sit down?", "v1-10": "My brother lives in Chicago."}


def trace(text, version="v2", vocab=VOCAB, nmm=False, **kw):
    rows = selection_details(text, vocab) if not kw.get("rows") else kw.pop("rows")
    scopes = None
    if nmm:
        words = [r["entry"] for r in rows if r["kind"] in mt.KEPT]
        scopes = mt.nmm_scopes(text, rows, words)
    return mt.meaning_trace(text, rows, scopes=scopes, version=version)


def of_type(tr, kind, subtype=None):
    return [it for it in tr["items"] if it["type"] == kind and (subtype is None or it["subtype"] == subtype)]


def one(tr, kind, subtype=None):
    found = of_type(tr, kind, subtype)
    assert len(found) == 1, found
    return found[0]


def entries(tr):
    return [e["entry"] for e in tr["plan"]]


# ---- the RC0 demo's three unflagged losses (I049) -----------------------------------------------------------------

def demo_examples():
    """v1-05, v1-09 and v1-10 become incomplete under v2, each for its own item; v1-04 stays complete."""
    for key in ("v1-05", "v1-09", "v1-10"):
        assert trace(DEMO[key], "v1")["guard"]["status"] == "complete"           # the v1 miss
    t5 = trace(DEMO["v1-05"])
    assert entries(t5) == ["store", "open", "on", "sunday"] and t5["guard"]["status"] == "incomplete"
    q = one(t5, "question")
    assert (q["subtype"], q["state"], q["critical"], q["detected"]) == ("yes_no", "missing", True, "question_mark")
    assert one(t5, "named_entity")["state"] == "realized"                       # SUNDAY is the day's own sign
    assert [x["type"] for x in mt.critical_missing(t5)] == ["question"]
    t9 = trace(DEMO["v1-09"])
    assert entries(t9) == ["why", "sit", "down"] and t9["guard"]["status"] == "incomplete"
    s = one(t9, "suggestion")
    assert (s["subtype"], s["text"], s["state"], s["critical"]) == ("why_dont", "why don't you", "missing", True)
    assert "WHY" in s["evidence"][-1]["note"] and not of_type(t9, "question")
    t10 = trace(DEMO["v1-10"])
    assert entries(t10) == ["my", "brother", "live", "in"] and t10["guard"]["status"] == "incomplete"
    n = one(t10, "named_entity")
    assert (n["text"], n["state"], n["critical"]) == ("chicago", "missing", True)
    t4 = trace(DEMO["v1-04"])
    assert t4["guard"]["status"] == "complete" and one(t4, "question", "wh")["state"] == "realized"
    assert mt.describe(t5) == "INCOMPLETE: yes/no question 'is the store open on sunday' missing"
    assert mt.describe(t9) == "INCOMPLETE: suggestion 'why don't you' missing"
    assert mt.describe(t10) == "INCOMPLETE: name 'chicago' missing"


def test_the_demo_losses_become_incomplete():
    demo_examples()


def test_with_the_nmm_layer_the_yes_no_raise_carries_the_question():
    t = trace(DEMO["v1-05"], nmm=True)
    q = one(t, "question")
    assert q["state"] == "realized" and q["channels"] == ["nmm"] and t["guard"]["status"] == "complete"
    assert trace(DEMO["v1-09"], nmm=True)["guard"]["status"] == "incomplete"   # the layer draws nothing for it


# ---- v1 unchanged ---------------------------------------------------------------------------------------------------

V1_TEXTS = ("I don't have any money.", "Why don't you sit down?", "Is the store open on Sunday?", "I need 3 apples.",
            "Why not go?", "It's nice, isn't it?", "Let's go to Boston.", "Hi, I'm John Smith from New York.",
            "Would you mind not smoking?", "Shall we go? You can't stay.", "Why don't you like it?", "How about pizza?")


@pytest.mark.parametrize("text", V1_TEXTS)
def test_v1_is_the_default_and_unchanged_by_v2(text):
    rows = selection_details(text, VOCAB)
    a, b = mt.meaning_trace(text, rows), mt.meaning_trace(text, rows, version="v1")
    assert a == b and a["version"] == mt.VERSION == "meaning-trace-v1"
    assert not of_type(a, "suggestion") and all(not it["critical"] for it in of_type(a, "question")
                                                if not a["conflicts"])
    c = mt.meaning_trace(text, rows, version="v2")
    assert c["version"] == "meaning-trace-v2"

    def kept(tr):
        ids = {it["id"]: (it["type"], it["lo"], it["hi"]) for it in tr["items"]}
        return [{k: (ids[v] if k in ("modal_item", "negated", "of") and v else v) for k, v in it.items() if k != "id"}
                for it in tr["items"] if it["type"] in ("negation", "modality", "number", "pronoun")]
    assert kept(a) == kept(c) and a["conflicts"] == c["conflicts"] and a["not_items"] == c["not_items"]


def test_an_unknown_version_is_refused():
    with pytest.raises(ValueError, match="version"):
        mt.extract_items("Hello.", "v3")
    assert mt.VERSIONS == {"v1": "meaning-trace-v1", "v2": "meaning-trace-v2"}


# ---- questions ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,subtype", [
    ("Is the store open on Sunday", "yes_no"), ("Do you want children", "yes_no"), ("Can you see it", "yes_no"),
    ("Have you ever been there", "yes_no"), ("So, are we done", "yes_no"), ("Hello, have you ever wondered", "yes_no"),
    ("Why do I want to stay on top of a ball if it's already down.", "wh"), ("Where is the store.", "wh"),
    ("How do you do that", "wh"), ("Should you call him", "yes_no"), ("Were they there", "yes_no"),
    ("Had you seen it before", "yes_no")])
def test_questions_without_a_question_mark_by_inversion(text, subtype):
    t = trace(text)
    q = one(t, "question")
    assert (q["subtype"], q["detected"], q["critical"]) == (subtype, "inversion", True)
    if subtype == "yes_no":
        assert q["state"] == "missing" and "question mark" in q["evidence"][0]["note"]


@pytest.mark.parametrize("text", [
    "Do this again.", "Do it now.", "Do the same thing.", "Have a look.", "Have it ready.", "Can definitely see smoke.",
    "What I do is put it there.", "Where there is smoke there is fire.", "When you do this, stop.",
    "Don't you worry.", "Is isopropyl alcohol.", "What is important is the base.", "I wonder if it is open.",
    "It lets you cut it.", "Should you need help, call me.", "Had I known, I would have come.",
    "Were it not for you, I would be lost.", "So, should you need more, just add it."])
def test_statements_and_imperatives_are_no_questions(text):
    assert not of_type(trace(text), "question") and not of_type(trace(text), "suggestion")


def test_a_question_followed_by_a_statement_is_uncertain_when_unmarked_and_stays_critical():
    t = trace("So what do you do? You take a cup.")             # rhetorical, wh-sign kept
    q = one(t, "question")
    assert q["followed_by_statement"] and q["critical"] and q["state"] == "realized"
    for text in ("Is it hard? No.", "Do you have a car? I need a ride."):   # rhetorical, or a real question
        t = trace(text)
        q = one(t, "question", "yes_no")
        assert q["followed_by_statement"] and q["critical"] and q["state"] == "uncertain"
        assert q["evidence"][-1]["reason"] == "followed_by_statement" and t["guard"]["status"] == "uncertain"
    t = trace("Is it hard? No.", nmm=True)                       # the yes/no raise over HARD
    assert one(t, "question", "yes_no")["state"] == "realized"
    t = trace("Is it hard? Is it open?")                         # two questions, no statement after the first
    qs = of_type(t, "question")
    assert len(qs) == 2 and all(it["critical"] and it["state"] == "missing" and not it.get("followed_by_statement")
                                for it in qs)
    assert t["guard"]["status"] == "incomplete"


def test_wh_tag_and_negative_polar_questions():
    t = trace("What is it?")
    assert one(t, "question", "wh")["state"] == "realized" and t["guard"]["status"] == "complete"
    t = trace("Where is it?", vocab={"it": 1.})                  # WHERE dropped: no wh-sign, no brows
    assert one(t, "question", "wh")["state"] == "missing" and t["guard"]["status"] == "incomplete"
    t = trace("It's nice, isn't it?")
    tag = one(t, "question", "tag")
    assert tag["text"] == "isn't it" and tag["state"] == "missing" and tag["critical"]
    assert trace("It's nice, isn't it?", nmm=True)["guard"]["status"] == "complete"
    t = trace("Isn't it nice?")
    assert one(t, "question", "negative_polar")["state"] == "missing"
    assert not of_type(t, "negation")                            # the asking n't negates nothing (v1's rule)


def test_only_a_planned_question_marker_counts_not_the_word_question():
    t = trace("Is this question hard?")
    assert "question" in entries(t) and one(t, "question", "yes_no")["state"] == "missing"
    plan = [dict(index=0, entry="store", lo=2, hi=2, kind="exact", via="official", part=None, channel="manual"),
            dict(index=1, entry="question", lo=5, hi=5, kind="exact", via=mt.QUESTION_MARKER_VIA, part=None,
                 channel="manual")]
    t = mt.meaning_trace("Is the store open on Sunday?", plan=plan, version="v2")
    q = one(t, "question", "yes_no")
    assert q["state"] == "realized" and q["evidence"][0]["entry"] == "question"


# ---- suggestions ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,subtype,trigger", [
    ("Let's go.", "lets", "let's"), ("Now let's go.", "lets", "let's"), ("lets go to the store", "lets", "lets"),
    ("Let us go.", "lets", "let us"), ("How about pizza?", "how_about", "how about"),
    ("Shall we go?", "shall_we", "shall we"), ("Shall I close the door?", "shall_we", "shall i"),
    ("Would you mind closing the door?", "would_you_mind", "would you mind"),
    ("Why don't we try it?", "why_dont", "why don't we"), ("Why not try it?", "why_not", "why not"),
    ("Why don't you sit down", "why_dont", "why don't you")])
def test_suggestions_are_found_and_critical(text, subtype, trigger):
    t = trace(text)
    s = one(t, "suggestion")
    assert (s["subtype"], s["text"], s["critical"]) == (subtype, trigger, True)
    assert not of_type(t, "question")                            # one item for the speech act, not a question too


@pytest.mark.parametrize("text", ["It lets you cut it.", "She lets them go.", "Let us know.", "Let me see.",
                                  "And how about you?", "I know why you don't go."])
def test_not_suggestions(text):
    assert not of_type(trace(text), "suggestion")


def test_how_about_you_is_a_wh_question():
    assert one(trace("And how about you?"), "question", "wh")["wh_word"] == "how"


def test_suggestion_states():
    s = one(trace("Let's go."), "suggestion")                   # dropped "let's": uncertain, still critical
    assert s["state"] == "uncertain" and s["critical"] and s["evidence"][-1]["reason"] == "lets_dropped"
    assert trace("Let's go.")["guard"]["status"] == "uncertain"
    assert one(trace("lets go to the store"), "suggestion")["state"] == "uncertain"
    t = trace("How about pizza?")
    s = one(t, "suggestion")
    assert entries(t) == ["how", "about", "pizza"] and s["state"] == "missing" and "HOW" in s["evidence"][-1]["note"]
    assert one(trace("Let's go, I suggest."), "suggestion")["state"] == "realized"
    t = trace("Why not try it?")
    assert entries(t)[:2] == ["why", "not"] and one(t, "suggestion")["state"] == "uncertain"
    assert t["guard"]["status"] == "uncertain"
    assert one(trace("Why not try it?", vocab=dict(VOCAB, **{"why not": 1.})), "suggestion")["state"] == "realized"
    assert one(trace("Why don't you sit down? I suggest it."), "suggestion")["state"] == "missing"   # WHY: literal
    assert one(trace("Shall we go?"), "suggestion")["state"] == "missing"
    assert one(trace("Shall we go?", nmm=True), "suggestion")["state"] == "realized"     # GO with raised brows
    assert one(trace("Would you mind, please, closing the door?"), "suggestion")["state"] == "realized"
    assert one(trace("Would you mind closing the door?"), "suggestion")["state"] == "missing"


def test_a_suggestion_signed_as_a_negation_is_a_conflict():
    text = "Why don't you go"
    tr = mt.meaning_trace(text, expanded_selection(text, VOCAB, contractions=True), version="v2")
    assert "not" in entries(tr) and tr["conflicts"]
    s = one(tr, "suggestion")
    assert s["state"] == "missing" and s["critical"] and tr["guard"]["status"] == "incomplete"


def test_why_dont_you_with_another_verb_stays_v1s_ambiguous_negation():
    t = trace("Why don't you like it?")
    assert not of_type(t, "suggestion") and one(t, "negation")["ambiguous"]
    assert one(t, "question", "wh")["state"] == "realized"


# ---- names ------------------------------------------------------------------------------------------------------------

def names(text):
    return [(it["text"], it["subtype"]) for it in of_type(trace(text), "named_entity")]


@pytest.mark.parametrize("text,expected", [
    ("My brother lives in Chicago.", [("chicago", "gazetteer")]),
    ("MY BROTHER LIVES IN CHICAGO.", [("chicago", "gazetteer")]),              # all caps: the list only
    ("Japan has different date lines.", [("japan", "gazetteer")]),              # sentence-initial
    ("The store is open.", []), ("Open the door.", []),                         # sentence-initial capitals
    ("Hi, I'm Amy Erinberger.", [("amy erinberger", "gazetteer")]),
    ("I'm with Option Model Management.", [("option model management", "capitalised")]),
    ("I paid Bill.", [("bill", "capitalised")]), ("Bill paid the bill.", []),  # a homograph at the start: missed
    ("I LIKE BILL.", []), ("Pay the bill.", []),
    ("We open in May.", [("may", "gazetteer")]), ("May I come in?", []), ("It may rain.", []),
    ("I bought a new SUV and a TV.", []), ("Play the C chord.", []),
    ("He yells at the dog, \"Go to the kitchen!\"", []), ("(demo) My target is here.", []),
    ("David: They can be.", [("david", "speaker")]), ("GINA KENNEDY: Another pose.", [("gina kennedy", "speaker")]),
    ("Note: Stir it well.", []),
    ("I met Dr. Smith today.", [("dr", "capitalised"), ("smith", "gazetteer")]),
    ("It's like the Bank of America.", [("bank of america", "gazetteer")]),
    ("I live in New York.", [("new york", "gazetteer")]), ("We watch the NBA.", [("nba", "capitalised")]),
    ("I'm going to Kalama, Washington.", [("kalama", "capitalised"), ("washington", "gazetteer")]),
    ("I speak ASL.", [("asl", "gazetteer")]), ("I said OK to Mom.", [("mom", "capitalised")])])
def test_name_detection(text, expected):
    assert names(text) == expected


def test_name_states():
    assert one(trace("My brother lives in Chicago."), "named_entity")["state"] == "missing"         # gazetteer
    n = one(trace("I met Kalama today."), "named_entity")                     # capitalisation only: uncertain
    assert (n["subtype"], n["state"], n["critical"]) == ("capitalised", "uncertain", True)
    assert n["evidence"][-1]["reason"] == "capitalised_only"
    assert one(trace("DAVID: Hello there."), "named_entity")["state"] == "missing"              # speaker label
    assert one(trace("I met Dr. Kalama today."), "named_entity")["state"] == "missing"          # title
    assert one(trace("Is the store open on Sunday?"), "named_entity")["state"] == "realized"
    t = trace("I paid Bill.")                                    # BILL: maybe the noun
    assert one(t, "named_entity")["state"] == "uncertain" and t["guard"]["status"] == "uncertain"
    assert one(trace("I live in New York."), "named_entity")["state"] == "uncertain"   # NEW only
    assert one(trace("I like Boston."), "named_entity")["state"] == "realized"        # BOSTON: a curated sign
    assert one(trace("I like Denver."), "named_entity")["state"] == "uncertain"       # DENVER: not curated
    letters = {c: 1. for c in "abcdefghijklmnopqrstuvwxyz"}
    text = "I met Kalama today."
    rows = expanded_selection(text, dict(VOCAB, **letters), spelling={"lexicon": {}})
    t = mt.meaning_trace(text, rows, version="v2")
    n = one(t, "named_entity")
    assert n["state"] == "realized" and n["channels"] == ["fingerspelling"]


def test_names_without_recoverable_case_use_the_list_only():
    toks = mt.tokens_of("I live in Chicago")
    for t in toks:
        t["surface"] = t["before"] = t["after"] = None
    assert [(e["lo"], e["source"]) for e in pn.detect(toks)] == [(3, "gazetteer")]


def test_the_lists_are_consistent():
    assert not pn.GAZETTEER & pn.HOMOGRAPHS
    assert all(w == w.lower() for w in pn.GAZETTEER | pn.HOMOGRAPHS | pn.SIGNED_PROPER | pn.COMMON_ACRONYMS)
    assert "chicago" in pn.SIGNED_PROPER and "chicago" in pn.GAZETTEER


# ---- determinism and serialisation ------------------------------------------------------------------------------------

def test_v2_is_deterministic_and_json_serialisable():
    for text in V1_TEXTS + tuple(DEMO.values()):
        a, b = trace(text), trace(text)
        assert a == b and json.loads(json.dumps(a)) == a


# ---- mutations ----------------------------------------------------------------------------------------------------------

def test_a_mutation_dropping_inversion_fails(monkeypatch):
    monkeypatch.setattr(mt, "_inverted", lambda lead: None)
    with pytest.raises(AssertionError):
        test_questions_without_a_question_mark_by_inversion("Is the store open on Sunday", "yes_no")


def test_a_mutation_ignoring_the_literal_why_fails(monkeypatch):
    monkeypatch.setattr(mt, "SUGGESTION_SIGNS", mt.SUGGESTION_SIGNS | {"why"})
    real = mt._state_v2

    def lenient(item, plan, scopes, toks):              # a literal WHY no longer counts against the suggestion
        if item["type"] == "suggestion":
            item = dict(item, subtype="lets")
        return real(item, plan, scopes, toks)
    monkeypatch.setattr(mt, "_state_v2", lenient)
    with pytest.raises(AssertionError):
        demo_examples()


def test_a_mutation_without_the_gazetteer_fails(monkeypatch):
    monkeypatch.setattr(pn, "GAZETTEER", frozenset())
    with pytest.raises(AssertionError):
        test_name_detection("MY BROTHER LIVES IN CHICAGO.", [("chicago", "gazetteer")])


def test_a_mutation_making_questions_non_critical_fails(monkeypatch):
    monkeypatch.setattr(mt, "V2_CRITICAL_TYPES", ("suggestion", "named_entity"))
    with pytest.raises(AssertionError):
        demo_examples()


def test_a_mutation_counting_the_word_question_as_a_marker_fails(monkeypatch):
    monkeypatch.setattr(mt, "QUESTION_MARKER_VIA", "official")
    with pytest.raises(AssertionError):
        test_only_a_planned_question_marker_counts_not_the_word_question()


# ---- rc_translate and the report --------------------------------------------------------------------------------------

def test_rc_translate_parses_the_guard_version(capsys):
    import scripts.rc_translate as rc
    a = rc.parse_args(["Thank you.", "--out", "v.mp4", "--meaning-guard"])
    assert a.meaning_guard is True and a.meaning_guard_version == "v1"
    a = rc.parse_args(["Thank you.", "--out", "v.mp4", "--meaning-guard", "v2"])
    assert a.meaning_guard is True and a.meaning_guard_version == "v2" and a.text == "Thank you."
    a = rc.parse_args(["--meaning-guard=v2", "Thank you.", "--out", "v.mp4"])
    assert a.meaning_guard_version == "v2" and a.text == "Thank you."
    a = rc.parse_args(["translate", "--meaning-guard", "Thank you.", "--out", "v.mp4"])
    assert a.meaning_guard is True and a.meaning_guard_version == "v1" and a.text == "Thank you."
    a = rc.parse_args(["Thank you.", "--out", "v.mp4"])
    assert a.meaning_guard is False and a.meaning_guard_version == "v1"
    for bad in (["Thank you.", "--out", "v.mp4", "--meaning-guard=v3"],
                ["Thank you.", "--out", "v.mp4", "--meaning-guard-version", "v2"]):
        with pytest.raises(SystemExit):
            rc.parse_args(bad)
    capsys.readouterr()


def test_the_report_counts_v2(tmp_path):
    import scripts.meaning_trace_report as rep
    texts = tmp_path / "t.txt"
    texts.write_text("Is the store open on Sunday?\nWhy don't you sit down?\nMy brother lives in Chicago.\n"
                     "Let's go.\nSo what do you do? You take a cup.\n")
    vocab = tmp_path / "v.json"
    vocab.write_text(json.dumps(sorted(VOCAB)))
    out = tmp_path / "r.json"
    assert rep.main(["--texts", str(texts), "--vocab", str(vocab), "--selectors", "official",
                     "--trace-version", "v2", "--output", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["meaning_trace_version"] == "meaning-trace-v2"
    o = r["selectors"]["official"]
    assert o["guard"] == {"complete": 1, "incomplete": 3, "uncertain": 1}
    assert o["critical_missing"] == {"named_entity": 1, "question": 1, "suggestion": 1, "sentences_with:named_entity": 1,
                                     "sentences_with:question": 1, "sentences_with:suggestion": 1}
    assert o["subtypes"]["suggestion:why_dont"]["missing"] == 1 and o["subtypes"]["suggestion:lets"]["uncertain"] == 1
    assert o["v2_questions"] == {
        "wh:question_mark:followed": {"licensed_omission": 0, "missing": 0, "realized": 1, "uncertain": 0},
        "yes_no:question_mark:alone": {"licensed_omission": 0, "missing": 1, "realized": 0, "uncertain": 0}}
    out1 = tmp_path / "r1.json"
    assert rep.main(["--texts", str(texts), "--vocab", str(vocab), "--selectors", "official", "--output", str(out1)]) == 0
    r1 = json.loads(out1.read_text())
    assert r1["meaning_trace_version"] == "meaning-trace-v1" and "v2_questions" not in r1["selectors"]["official"]
    assert "suggestion" not in r1["selectors"]["official"]["items"]


def test_the_demo_retrace_reads_a_records_plan():
    import scripts.meaning_trace_rc0_demo as demo
    text = DEMO["v1-09"]
    rows = selection_details(text, VOCAB)
    v1 = mt.meaning_trace(text, rows, selector="official")
    rec = dict(text=text, selection=dict(rows=rows, entries=[r["entry"] for r in rows if r["kind"] in mt.KEPT]),
               meaning_guard=dict(status=v1["guard"]["status"], summary=mt.describe(v1), selector="official"))
    a, b = demo.retrace(rec, "v2")
    assert a["guard"]["status"] == "complete" and b["guard"]["status"] == "incomplete" and b["version"] == mt.VERSION_V2


def test_the_name_scores():
    import scripts.meaning_trace_name_eval as ev
    s = ev.score([("I met Amy Erinberger in Chicago.", [[2, 3], [5, 5]]), ("The Oaks are tall.", []),
                  ("Tar is old.", [[0, 0]])])
    assert s["v2"]["token"] == dict(tp=3, fp=1, fn=1, precision=.75, recall=.75)      # "Oaks": a false alarm
    assert s["v2"]["entity"]["tp"] == 2 and s["v2"]["sentence"] == dict(with_names=2, flagged=2, false_alarms=1,
                                                                         missed_all=1, sentences=3)
