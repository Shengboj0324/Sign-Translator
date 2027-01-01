"""The opt-in ASL-order planner (signtranslator/planning/asl_order.py), its corpus statistics script and its demo."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from signtranslator.grammar import nmm_layer
from signtranslator.planning import asl_order as A

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]


def gloss(text, rules=None):
    units = A.demo_units(text)
    p = A.plan(text, units, rules)
    return p.entries(units), p


# ---- default rules -------------------------------------------------------------------------------------------------------

def test_default_rules_are_the_corpus_supported_ones():
    r = A.Rules()
    assert (r.wh_final, r.because_rhq, r.topic_cues, r.nmm_spans) == (True, True, True, True)
    assert (r.conditional_first, r.time_first, r.negation_final) == (False, False, False)
    assert r.wh_mode == "final"


def test_wh_question_moves_the_wh_sign_to_the_end():
    entries, p = gloss("Where do you live?")
    assert entries == ["IX-2", "LIVE", "where"] or entries[-1].lower() == "where"
    assert [f.rule for f in p.fired if f.moved] == ["wh_final"]
    wh = [s for s in p.spans if s.marker == "wh"]
    assert len(wh) == 1 and wh[0].positions == (0, 1, 2)


def test_how_many_travels_together():
    entries, _ = gloss("How many brothers do you have?")
    assert [e.upper() for e in entries[-2:]] == ["HOW", "MANY"]


def test_embedded_wh_in_a_yes_no_question_does_not_move():
    entries, p = gloss("Do you know where the library is?")
    assert [e.upper() for e in entries] == ["IX-2", "KNOW", "WHERE", "LIBRARY"]
    assert not any(f.moved for f in p.fired)
    assert [s.marker for s in p.spans] == ["yes_no"]


def test_wh_double_mode_copies_the_sign():
    entries, p = gloss("Where do you live?", A.Rules(wh_mode="double"))
    assert [e.upper() for e in entries] == ["WHERE", "IX-2", "LIVE", "WHERE"]
    assert len(p.order) == 4 and p.order[0] == p.order[-1]


def test_no_rules_is_the_identity_and_order_is_a_permutation():
    for text in ("I will call you if the bus is late.", "Where do you live? I live in Ohio.",
                 "As for my sister, she works at a hospital."):
        units = A.demo_units(text)
        assert A.plan(text, units, A.Rules.none()).order == tuple(range(len(units)))
        p = A.plan(text, units, A.Rules.all_on())
        assert sorted(p.order + p.dropped) == list(range(len(units)))


def test_sentences_never_exchange_units():
    text = "Where do you live? I moved here last year."
    units = A.demo_units(text)
    p = A.plan(text, units, A.Rules.all_on())
    tokens = nmm_layer.tokenize(text)
    sentences = [tokens[units[k].lo].sentence for k in p.order]
    assert sentences == sorted(sentences)


# ---- rules off by default -------------------------------------------------------------------------------------------------

def test_conditional_first_is_off_by_default_but_its_span_is_planned():
    entries, p = gloss("I will call you if the bus is late.")
    assert [e.upper() for e in entries] == ["IX-1", "CALL", "IX-2", "IF", "BUS", "LATE"]
    cond = [s for s in p.spans if s.marker == "conditional"]
    assert len(cond) == 1 and [entries[i].upper() for i in cond[0].positions] == ["IF", "BUS", "LATE"]
    entries, p = gloss("I will call you if the bus is late.", A.Rules.only("conditional_first"))
    assert [e.upper() for e in entries] == ["IF", "BUS", "LATE", "IX-1", "CALL", "IX-2"]


def test_sentence_initial_condition_without_a_break_is_skipped():
    _, p = gloss("If it rains we stay home.", A.Rules.only("conditional_first"))
    assert any(s["rule"] == "conditional_first" and "unknown" in s["reason"] for s in p.skipped)
    assert not [s for s in p.spans if s.marker == "conditional"]


def test_embedded_when_is_not_a_condition():
    tokens = nmm_layer.tokenize("I don't know when he left.")
    assert A.conditional_clauses(tokens, "I don't know when he left.") == []


@pytest.mark.parametrize("text,phrase", [
    ("My friend moved to Chicago last year.", "last year"),
    ("We met two years ago.", "two years ago"),
    ("The store opens on Monday.", "on monday"),
    ("I saw her yesterday.", "yesterday"),
    ("She studies in the morning.", "in the morning"),
])
def test_time_phrases(text, phrase):
    tokens = nmm_layer.tokenize(text)
    spans = A.time_phrases(tokens)
    assert [" ".join(t.text for t in tokens[a:b + 1]) for a, b in spans] == [phrase]


def test_time_first_moves_the_phrase_to_its_clause_front_when_on():
    entries, p = gloss("My friend moved to Chicago last year.", A.Rules.only("time_first"))
    assert [e.upper() for e in entries[:2]] == ["LAST", "YEAR"]
    entries, _ = gloss("My friend moved to Chicago last year.")
    assert [e.upper() for e in entries[-2:]] == ["LAST", "YEAR"]


def test_negation_final_stops_before_an_embedded_clause():
    entries, _ = gloss("I don't know when he left.", A.Rules.only("negation_final"))
    assert [e.upper() for e in entries] == ["IX-1", "KNOW", "NOT", "WHEN", "IX-3", "LEFT"]


def test_negation_span_starts_at_the_negation_sign_in_english_order():
    entries, p = gloss("I don't like cold weather.")
    neg = [s for s in p.spans if s.marker == "negation"]
    assert len(neg) == 1 and [entries[i].upper() for i in neg[0].positions] == ["NOT", "LIKE", "COLD", "WEATHER"]


# ---- because -> WHY, topic cues ---------------------------------------------------------------------------------------

def test_because_is_signed_why_under_rhq():
    entries, p = gloss("We stayed inside because it was raining.")
    assert "why" in entries and "BECAUSE" not in [e.upper() for e in entries]
    rhq = [s for s in p.spans if s.marker == "rhq"]
    assert len(rhq) == 1 and entries[rhq[0].positions[0]] == "why"


def test_because_of_is_left_alone():
    entries, p = gloss("We stayed inside because of the rain.")
    assert "BECAUSE" in [e.upper() for e in entries] and not p.substitutions


def test_topic_cue_drops_the_cue_and_spans_the_topic():
    entries, p = gloss("As for my sister, she works at a hospital.")
    assert [e.upper() for e in entries[:2]] == ["POSS-1", "SISTER"] and "AS" not in [e.upper() for e in entries]
    topic = [s for s in p.spans if s.marker == "topic"]
    assert len(topic) == 1 and topic[0].positions == (0, 1)


def test_about_is_not_a_topic_cue():
    _, p = gloss("About two hours later, we left.")
    assert not [s for s in p.spans if s.marker == "topic"] and not p.dropped


# ---- interfaces ----------------------------------------------------------------------------------------------------------

def test_units_outside_the_text_are_refused():
    with pytest.raises(ValueError):
        A.plan("Where do you live?", [A.Unit("x", 0, 9)])


def test_units_from_a_real_selection():
    from signtranslator.generation.compositional import selection_details
    text = "Where do you live?"
    rows = selection_details(text, {"where", "you", "live"})
    words = [r["entry"] for r in rows if r["kind"] in nmm_layer.KEPT]
    units = A.units_from_rows(rows, words)
    p = A.plan(text, units)
    assert p.entries(units) == ["you", "live", "where"]


def test_order_drives_the_existing_nmm_layer_frame_markers():
    """``order`` is ``nmm_layer.frame_markers``' convention: a scope on the moved word follows it."""
    from signtranslator.generation.compositional import selection_details
    text = "Where do you live?"
    rows = selection_details(text, {"where", "you", "live"})
    words = [r["entry"] for r in rows if r["kind"] in nmm_layer.KEPT]
    p = A.plan(text, A.units_from_rows(rows, words))
    scopes, _ = nmm_layer.plan_scopes(text, rows, words)
    plan = dict(lead=2, cores=[3, 3, 3], gaps=[1, 1], trail=2)
    frames = 2 + 9 + 2 + 2
    marks = nmm_layer.frame_markers(scopes, plan, frames, order=list(p.order))
    assert [(m.marker, m.start, m.stop) for m in marks] == [("wh", 2, 13)]


def test_plan_serialises():
    units = A.demo_units("Where do you live?")
    d = A.plan("Where do you live?", units).as_dict(units)
    assert json.loads(json.dumps(d))["entries"][-1].lower() == "where" and d["version"] == A.VERSION


def test_the_pinned_rc0_v4_files_this_work_reads_are_untouched():
    pins = json.loads((ROOT / "configs/rc0/candidate_v4_code_pins.json").read_text())["files"]
    for f in ("signtranslator/grammar/nmm_layer.py", "signtranslator/generation/compositional_grammar.py",
              "signtranslator/planning/__init__.py", "signtranslator/generation/compositional.py"):
        assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == pins[f], f
    assert "signtranslator/planning/asl_order.py" not in pins


def test_nothing_in_the_release_path_imports_the_planner():
    hits = []
    for p in list((ROOT / "signtranslator").rglob("*.py")) + list((ROOT / "scripts").glob("*.py")):
        if p.name in ("asl_order.py", "asl_order_stats.py", "asl_order_demo.py", "asl_order_rater_power.py",
                      "wh_final.py", "grammar_read.py"):      # WF3 (opt-in, withdrawn) and its development read: not the release path
            continue
        if "asl_order" in p.read_text(errors="ignore"):
            hits.append(str(p.relative_to(ROOT)))
    assert hits == []


# ---- demo ----------------------------------------------------------------------------------------------------------------

def test_demo_sentences_are_twelve_and_appear_in_no_other_file():
    import asl_order_demo as demo
    assert len(demo.DEMO_SENTENCES) == 12
    mine = {"asl_order_demo.py", "asl_order_demo.md", "test_asl_order.py", "grammar_redesign.md"}
    out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    texts = {}
    for f in out:
        p = ROOT / f
        if p.name in mine or p.suffix not in (".py", ".md", ".json", ".txt", ".csv", ".jsonl") or not p.is_file():
            continue
        if p.stat().st_size > 5_000_000:
            continue
        texts[f] = p.read_text(errors="ignore").lower()
    for s in demo.DEMO_SENTENCES:
        probe = s.lower().rstrip("?.")
        assert not [f for f, t in texts.items() if probe in t], s


def test_demo_rows_are_stable():
    import asl_order_demo as demo
    rows = demo.rows()
    assert rows[0]["default"] == "[wh: IX-2 LIVE WHERE]"
    assert rows[9]["default"] == "IX-1 CALL IX-2 [conditional: IF BUS LATE]"
    assert rows[9]["all_rules"] == "[conditional: IF BUS LATE] IX-1 CALL IX-2"


# ---- the statistics script -------------------------------------------------------------------------------------------

def test_stats_helpers():
    import asl_order_stats as S
    assert S.source_index("I don't know") == [0, 1, 1, 2]
    signs = [dict(gloss="IX-1p", occurrence="IX-1p"), dict(gloss="LIKE", occurrence="LIKE")]
    assert S.surface_to_signs(["IX-1p_", "LIKE__", "(1h)part:indef"], signs) == [0, 1, None]
    assert S.sign_class(dict(gloss="WHERE")) == "wh"
    assert S.sign_class(dict(gloss="NOT")) == "negation"
    assert S.sign_class(dict(gloss="TOMORROW")) == "time"


def _write_corpus(tmp_path):
    pairs = [
        dict(id="asllrp-continuous:A-U-1", collection="asllrp-continuous", source="Cory_x", utterance=1, partition="train",
             english="Where do you live?", glosses=["IX-2p", "LIVE", "WHERE"], surface=["IX-2p", "LIVE", "WHERE"],
             markers=[dict(tier="wh question", label="q/wh", token_start=0, token_end=3)]),
        dict(id="asllrp-continuous:B-U-1", collection="asllrp-continuous", source="Ben_x", utterance=1, partition="test",
             english="SECRET TEST SENTENCE", glosses=["SECRET"], surface=["SECRET"], markers=[]),
    ]
    sign = lambda g, a, b: dict(gloss=g, occurrence=g, variant=g, sign_type="Lexical Signs", frames=[a, b])  # noqa: E731
    utterances = [
        dict(collection="asllrp-continuous", source="Cory_x", utterance=1, frames=[0, 90],
             signs=[sign("IX-2p", 5, 10), sign("LIVE", 20, 30), sign("WHERE", 40, 50)]),
        dict(collection="asllrp-continuous", source="Ben_x", utterance=1, frames=[0, 30], signs=[sign("SECRET", 1, 9)]),
    ]
    (tmp_path / "pairs.json").write_text(json.dumps(dict(pairs=pairs)))
    (tmp_path / "utterances.json").write_text(json.dumps(dict(items=utterances)))


def test_stats_script_reads_train_and_val_only_and_stores_no_text(tmp_path):
    import asl_order_stats as S
    _write_corpus(tmp_path)
    out = tmp_path / "out.json"
    assert S.main(["--pairs-file", str(tmp_path / "pairs.json"), "--utterances-file", str(tmp_path / "utterances.json"),
                   "--output-file", str(out)]) == 0
    text = out.read_text()
    assert "SECRET" not in text and "Where do you live" not in text and "Cory" not in text
    r = json.loads(text)
    assert r["join_counts"]["pairs_test"] == 1 and r["train"]["utterances"] == 1 and r["val"]["utterances"] == 0
    assert r["train"]["planner_default"]["planner_mean_tau"] == 1.0
    assert r["train"]["planner_default"]["english_order_mean_tau"] == pytest.approx(-1 / 3, abs=1e-3)
    with pytest.raises(SystemExit):
        S.main(["--pairs-file", str(tmp_path / "pairs.json"), "--utterances-file", str(tmp_path / "utterances.json"),
                "--output-file", str(out)])
