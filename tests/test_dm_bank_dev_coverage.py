"""The bank's dev coverage report (scripts/dm_bank_dev_coverage.py): classes, the v7 fill on a planned sentence, its guards (stored
words, planned signs never changed), the pinned inputs, the gate check of the profile, and no instrument in its imports. No R2."""
import ast
import collections
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)
import dm_bank_dev_coverage as C  # noqa: E402
import failure_taxonomy_dev as FT  # noqa: E402

TEXT = "The officer said Biden left."
LEX = None


def lex():
    global LEX
    if LEX is None:
        from signtranslator.eval import content_words as CW
        LEX = CW.load_lexicon()
    return LEX


def fake_selection(text, res, form):
    from signtranslator.generation.compositional import normalise
    rows = [dict(tokens=["said"], kind="fallback", entry="say") if t == "said" else dict(tokens=[t], kind="unmatched", entry=None)
            for t in normalise(text)]
    return rows, [r["entry"] for r in rows if r["entry"]], [None] * sum(bool(r["entry"]) for r in rows)


@pytest.fixture
def planned(monkeypatch):
    import lexical_miss_read as X
    monkeypatch.setattr(X, "selection", fake_selection)


def test_unit_class():
    assert C.unit_class(dict(cls="name", signed=True)) == "name"
    assert C.unit_class(dict(cls="number", signed=False)) == "number"
    assert C.unit_class(dict(cls="noun", signed=False)) == "vocab_miss"
    assert C.unit_class(dict(cls="verb", signed=True)) == "signed_v6"


def test_fill_signs_unmatched_words_and_keeps_names_guarded(planned):
    out = C.sentence(TEXT, {}, lex(), {"officer": "officer", "biden": "biden"}, stored_words=["say"])
    added = [u for u in out["units"] if u["added"]]
    assert [u["lemma"] for u in added] == ["officer"]                       # "Biden" is a protected name: never filled
    assert out["words6"] == ["say"] and out["words7"] == ["dm:officer", "say"]
    assert all(u["signed7"] for u in out["units"] if u["signed6"])


def test_stored_words_must_be_v6s(planned):
    with pytest.raises(SystemExit, match="stored"):
        C.sentence(TEXT, {}, lex(), {"officer": "officer"}, stored_words=["go"])


def test_fill_that_changes_a_planned_sign_is_refused(planned, monkeypatch):
    from signtranslator.generation import popsign_vocab as PV

    def bad(rows, text, tab, **kw):
        return [dict(r, entry="dm:x") if r["entry"] == "say" else r for r in rows]
    monkeypatch.setattr(PV, "fill_popsign", bad)
    with pytest.raises(SystemExit, match="changed a planned sign"):
        C.sentence(TEXT, {}, lex(), {"officer": "officer"}, stored_words=["say"])


def test_newly_signed_word_must_be_a_bank_entry(planned, monkeypatch):
    from signtranslator.generation import popsign_vocab as PV

    def other(rows, text, tab, **kw):
        return [dict(r, kind="exact", entry="officer", via="dm-bank") if r["tokens"] == ["officer"] else r for r in rows]
    monkeypatch.setattr(PV, "fill_popsign", other)
    with pytest.raises(SystemExit, match="not a bank entry"):
        C.sentence(TEXT, {}, lex(), {"officer": "officer"}, stored_words=["say"])


class Store:
    def __init__(self, files):
        self.files, self.opened = files, []

    def get(self, key):
        self.opened.append(key)
        return self.files[key]


def test_fetch_refuses_an_unpinned_dev_set(tmp_path, monkeypatch):
    files = {FT.DEV_SET[0]: b"{}", f"{FT.STAGE_A}/inputs/entries.json": b"{}", f"{FT.STAGE_A}/verdict.json": b"{}"}
    monkeypatch.setattr(FT, "open_store", lambda spec: Store(files))
    with pytest.raises(SystemExit, match="dev.json: not the pinned file"):
        C.fetch(tmp_path / "c")


def test_fetch_keys_pass_the_taxonomy_guard_and_test_keys_do_not():
    for key in (FT.DEV_SET[0], f"{FT.STAGE_A}/inputs/entries.json", f"{FT.STAGE_A}/verdict.json"):
        FT.GuardedStore.check(key)
    for key in (f"{FT.R20}/dm70-fresh-v1/inputs/dm70-fresh-v1-test.json", f"{FT.R20}/wrist-freeze-read/stage-b/inputs/entries.json"):
        with pytest.raises(SystemExit, match="refused"):
            FT.GuardedStore.check(key)
    src = (ROOT / "scripts" / "dm_bank_dev_coverage.py").read_text()
    assert "fresh-v1-test" not in src and "stage-b" not in src


def gate_of(words, fails=()):
    return {w: dict(fails=["support"] if w in fails else [], instances=[dict(episode=f"e{i}") for i in range(3)]) for w in words}


def index_of(words):
    return dict(entries={f"dm:{w}": dict(lemma=w, instances=[{}] * 5) for w in words})


def test_profile_counts_and_refuses_a_failed_word_in_the_index():
    words = ["officer", "troops", "ballot"]
    lemmas = dict(bankable={"bank-train": dict(officer=40, troops=12, ballot=6)})
    p = C.profile(index_of(words), gate_of(words), lemmas, collections.Counter(officer=3, ballot=1), dict(officer=2, ballot=1))
    assert p["words"] == 3 and p["used_in_dev"] == 2 and p["dev_uses"] == 4
    assert p["by_caption_count"]["20-49"] == dict(words=1, used_in_dev=1, dev_uses=3)
    assert [t["lemma"] for t in p["top"]] == ["officer", "ballot"] and p["top"][0]["episodes"] == 3
    with pytest.raises(SystemExit, match="failed the gate"):
        C.profile(index_of(words), gate_of(words, fails=("troops",)), lemmas, collections.Counter(), {})


def test_summarise_on_synthetic_rows():
    def u(cls, s6, s7, lemma=None):
        return dict(cls=cls, signed6=s6, signed7=s7, added=s7 and not s6, lemma=lemma, keys=[lemma or "x"])
    rows = [dict(units=[u("vocab_miss", False, True, "officer"), u("signed_v6", True, True)], words6=["a"], words7=["a", "b"], filled=1),
            dict(units=[u("name", False, False), u("vocab_miss", False, False)], words6=[], words7=[], filled=0)]
    lemmas = dict(bankable={"bank-train": dict(officer=40)})
    out = C.summarise(rows, ["e1", "e2"], index_of(["officer"]), gate_of(["officer"]), lemmas, frozenset({"officer"}), boot=200)
    assert out["signed"]["v6"]["n"] == 1 and out["signed"]["v7"]["n"] == 2 and out["signed"]["added"]["n"] == 1
    assert out["by_class"]["vocab_miss"]["added"] == 1 and out["by_class"]["name"]["added"] == 0
    assert out["added_v1_writable"]["n"] == 1 and out["sentences_changed"]["n"] == 1
    assert np.isclose(out["added_v1_writable"]["projected_content_recall_points"], round(100 * C.READ_BACK / 4, 2))


FORBIDDEN = ("state_to_text", "back_translator", "sign_recognizer", "recognizer_corpora", "text_motion_retrieval", "rerank",
             "bt_corpora", "evaluate_text_to_motion", "sentence_word_spotting", "score_back_translation", "score_generated_retrieval",
             "word_retrieval", "train_state_to_text", "train_sign_recognizer", "transformers", "fingerspelling_grader", "fs_grader")


def test_no_instrument_in_the_import_closure():
    names = set()
    for node in ast.walk(ast.parse((ROOT / "scripts" / "dm_bank_dev_coverage.py").read_text())):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    code = ("import sys, json, importlib; sys.path[:0] = ['scripts', '.']\n"
            f"for m in {sorted(n for n in names if n != '__future__')!r}:\n    importlib.import_module(m)\n"
            "import dm_bank_dev_coverage\nprint(json.dumps(sorted(sys.modules)))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    assert sorted(m for m in json.loads(out) if any(f in m for f in FORBIDDEN)) == []


# ---- the bank's fixed-phrase exclusion (dm_bank.bank_fill) ----------------------------------------------------------------------------

def unmatched_rows(text):
    from signtranslator.generation.compositional import normalise
    return [dict(tokens=[t], kind="unmatched", entry=None) for t in normalise(text)]


@pytest.mark.parametrize("text, table, want", [
    ("Officers killed at least nine people.", {"least": "least", "officers": "officer"}, ["officer"]),
    ("The man was pronounced dead at the scene.", {"pronounced": "pronounce", "scene": "scene"}, ["scene"]),
    ("The teens will be tried as adults.", {"tried": "try", "adults": "adult", "teens": "teen"}, ["teen", "adult"]),
    ("This means that prices rise.", {"means": "mean", "prices": "price"}, ["mean", "price"]),        # verb sense: filled
    ("They did it by means of force.", {"means": "mean", "force": "force"}, ["force"]),
    ("The bank raised interest rates.", {"bank": "bank"}, ["bank"]),                                    # homograph: filled, flagged
])
def test_bank_fill_leaves_fixed_phrases_unfilled(text, table, want):
    from signtranslator.generation import dm_bank as B
    rows = unmatched_rows(text)
    out = B.bank_fill(rows, text, table)
    assert [r["gloss"] for r in out if r.get("via") == B.VIA] == want
    assert len(out) == len(rows) and all(r.get("via") == B.VIA or r == q for r, q in zip(out, rows))


def test_homograph_flags_and_phrases_are_fixed():
    from signtranslator.generation import dm_bank as B
    assert {"bank", "lie", "guard"} <= B.FILL_HOMOGRAPHS
    assert ("at", "least") in B.FILL_PHRASES and ("pronounced", "dead") in B.FILL_PHRASES
    assert B.phrase_blocked("killed at least nine".split()) == {1, 2}


def test_rc_dm_bank_uses_the_bank_fill():
    src = (ROOT / "scripts" / "rc_dm_bank.py").read_text()
    assert "B.bank_fill(plan[\"selection\"], text, index[\"table\"])" in src and "PV.fill_popsign(" not in src
