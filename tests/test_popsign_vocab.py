"""PopSign vocabulary fill (PS) and the DailyMoth bank coverage helpers: guards, curation and the training-safe caption check."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts")]

from signtranslator.generation import lexical_miss as L  # noqa: E402
from signtranslator.generation import popsign_vocab as PV  # noqa: E402
from signtranslator.generation.compositional import STOP_WORDS, selection_details  # noqa: E402

VOCAB = {"want": 1.0, "go": 1.0, "say": 1.0}


def fill(text, tab=None, vocab=VOCAB, **kw):
    return PV.fill_popsign(selection_details(text, vocab), text, PV.table() if tab is None else tab, **kw)


def entries(rows):
    return [r["entry"] for r in rows]


def test_curation_covers_every_popsign_gloss_once():
    c = PV.curation()
    assert c["kind"] == "popsign-curation" and len(c["entries"]) == 562
    v21 = {l.strip() for l in (ROOT / "data/lexical_lists/popsign_v2_1_glosses.txt").read_text().splitlines() if l.strip()}
    assert {g.lower() for g in c["entries"]} == v21
    rel = [e["release"] for e in c["entries"].values()]
    assert rel.count("v1.0") == 250 and rel.count("v2.1") == 312


def test_table_never_holds_modal_negation_function_or_stop_forms():
    for borderline in (False, True):
        tab = PV.table(borderline=borderline)
        for f, g in tab.items():
            assert f not in STOP_WORDS and not L.forbidden_target(f)
            assert PV.curation()["entries"][g]["cls"] == "lexical"
    tab = PV.table()
    for f in ("need", "must", "can", "not", "he", "my", "the", "have"):
        assert f not in tab
    assert "pretty" not in tab and PV.table(borderline=True)["pretty"] == "pretty"     # homograph: borderline only
    assert tab["television"] == "TV" and tab["juice"] == "juice"


def test_fill_only_unmatched_rows_and_keeps_signed_rows():
    rows = fill("I want cereal and juice")
    assert entries(rows) == [None, "want", "popsign:cereal", None, "popsign:juice"]
    assert rows[2]["via"] == "popsign" and rows[2]["kind"] == "exact"


def test_fill_reaches_inflections_and_irregular_lemmas():
    rows = fill("We shared the snacks")
    assert "popsign:share" in entries(rows) and "popsign:snack" in entries(rows)
    rows = fill("They sang")
    assert entries(rows)[-1] == "popsign:sing" and rows[-1]["kind"] == "fallback"


def test_fill_guards_names_phrases_and_modals():
    assert "popsign:juice" not in entries(fill("I met Juice yesterday"))           # a capitalised name mid-sentence
    rows = fill("make sure you share")
    assert entries(rows)[:2] == [None, None]                                        # fixed phrase "make sure"
    rows = fill("I need help")
    assert rows[1]["tokens"] == ["need"] and rows[1].get("via") is None             # modal: NEED is the modality mapping's
    assert rows[2]["entry"] == "popsign:help"
    rows = fill("He left early")
    assert rows[1]["tokens"] == ["left"] and rows[1].get("via") is None             # ambiguous form


def test_fill_never_unsigns_and_respects_existing_via_rows():
    base = selection_details("I want juice", VOCAB)
    base[2] = dict(base[2], via="concept", entry=None)          # a row another pass owns is never touched
    out = PV.fill_popsign(base, "I want juice", PV.table())
    assert out[2] is base[2]


def test_fill_refuses_rows_that_do_not_cover_the_text():
    with pytest.raises(ValueError):
        PV.fill_popsign(selection_details("I want juice", VOCAB), "I want juice now", PV.table())


def test_fill_with_another_bank_prefix():
    rows = fill("The officer spoke", tab={"officer": "officer"}, via="dm-bank", prefix="dm:")
    assert entries(rows)[1] == "dm:officer" and rows[1]["via"] == "dm-bank"


def test_dm_never_bankable_and_table():
    import dm_bank_coverage as DB
    for f in ("need", "the", "not", "he", "2020", "a", "will"):
        assert DB.never_bankable(f)
    from collections import Counter
    tab = DB.bank_table(Counter({"officer": 7, "police": 4, "need": 50}), {"officers": "officer", "officer": "officer", "police": "police"}, 5)
    assert tab == {"officer": "officer", "officers": "officer"}


def test_dm_training_captions_refuse_evaluation_episodes_and_wrong_counts():
    import dm_bank_coverage as DB
    from signtranslator.data import dailymoth as DM
    ev = sorted(DM.eval_set())[0]
    with pytest.raises(SystemExit):
        DB.training_captions(f"0000001-{ev}.mp4\t3.0\tsome caption\n")
    with pytest.raises(SystemExit):
        DB.training_captions("0000001-2021.1.4.mp4\t3.0\tsome caption\n")            # safe clip, but not the 20,491


def test_committed_reports_match_the_curation():
    p = json.loads((ROOT / "reports/popsign_vocab_inventory.json").read_text())
    import hashlib
    assert p["curation_sha256"] == hashlib.sha256(PV.CURATION_FILE.read_bytes()).hexdigest()
    assert len(p["glosses"]) == 562
