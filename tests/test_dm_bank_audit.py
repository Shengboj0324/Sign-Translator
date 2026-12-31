"""The bank audit package (scripts/dm_bank_audit.py): codes, flags, the audited index the v7 read pins (no / unsure removed, unaudited
names removed, refused above 20%), the render store's prefix and write-once rule, the exemplar proof, the answer sheet, and no reader
in the import closure. No R2, no Blender."""
import ast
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
import dm_bank_audit as A  # noqa: E402


def index_of(words):
    return dict(entries={f"dm:{w}": dict(lemma=w, instances=[{}] * 3) for w in words}, table={w: w for w in words} | {"officers": "officer"},
                counts=dict(words=len(words), exemplars=3 * len(words)))


NAMES = {"axios", "cbs"}


def test_codes_follow_a_keyed_hash_not_the_frequency_order():
    words = ["officer", "troops", "ballot", "bank", "oil"]
    order = A.code_order(words)
    assert sorted(order) == sorted(words) and order == A.code_order(list(reversed(words)))


def test_audited_index_removes_no_unsure_and_unaudited_names():
    idx = index_of(["officer", "troops", "ballot", "bank", "oil", "axios", "cbs"])
    answers = {w: "yes" for w in ["officer", "troops", "ballot", "bank", "oil"]} | {"axios": "yes"}
    out, s = A.audited_index(idx, answers, NAMES)
    assert "dm:axios" in out["entries"] and "dm:cbs" not in out["entries"]          # an unaudited name is not filled
    assert s["names_removed"] == 1 and s["removed"] == 0
    answers["troops"] = "unsure"
    out, s = A.audited_index(idx, answers, NAMES)
    assert "dm:troops" not in out["entries"] and "troops" not in out["table"].values() and s["removed"] == 1
    assert out["counts"]["words"] == len(out["entries"])


def test_audit_over_twenty_percent_refuses_the_read():
    idx = index_of(["officer", "troops", "ballot", "bank", "oil"])
    answers = {"officer": "no", "troops": "unsure", "ballot": "yes", "bank": "yes", "oil": "yes"}
    with pytest.raises(SystemExit, match="does not run"):
        A.audited_index(idx, answers, NAMES)
    answers = {"officer": "no", "troops": "yes", "ballot": "yes", "bank": "yes", "oil": "yes"}
    A.audited_index(idx, answers, NAMES)                                                # exactly 20%: runs


def test_answers_must_be_yes_no_or_unsure():
    with pytest.raises(ValueError):
        A.audited_index(index_of(["oil"]), {"oil": "maybe"}, NAMES)


class Mem:
    def __init__(self):
        self.d = {}

    def put(self, k, b):
        self.d[k] = b
        return A.sha256(b)

    def exists(self, k):
        return k in self.d

    def get(self, k):
        return self.d[k]


def test_render_store_writes_under_its_prefix_once():
    s = A.RenderStore(Mem())
    s.put(f"{A.RENDER_PREFIX}/W001/x.mp4", b"a")
    s.put(f"{A.RENDER_PREFIX}/W001/x.mp4", b"a")
    with pytest.raises(PermissionError):
        s.put(f"{A.RENDER_PREFIX}/W001/x.mp4", b"b")
    for bad in ("acquisition/2026-12-29-v1/dailymoth-train-filtered/x", f"{A.RENDER_PREFIX}/../x", "renders/other/x"):
        with pytest.raises(PermissionError):
            s.put(bad, b"a")
    with pytest.raises(PermissionError):
        s.get("acquisition/x")


def test_same_state_compares_values_not_only_the_clock():
    from signtranslator.generation.compositional import take_frames
    from tests.test_generation_signing_space import signer_state
    st = signer_state(7, frames=30, amplitude=.6)
    a = take_frames(st, np.arange(5, 15))
    assert A.same_state(a, take_frames(st, np.arange(5, 15)))
    assert not A.same_state(a, take_frames(st, np.arange(6, 16)))     # same clock (restarted), other frames


def test_load_inputs_refuses_another_index(tmp_path):
    (tmp_path / "index.json").write_bytes(b"{}")
    (tmp_path / "gate.json").write_bytes(b"{}")
    with pytest.raises(SystemExit, match="pinned bank index"):
        A.load_inputs(tmp_path)


def test_audit_list_flags_names_and_homographs(monkeypatch):
    inputs = dict(index=index_of(["officer", "bank", "axios"]), top=["officer", "bank", "axios"])
    rows = {r["lemma"]: r for r in A.audit_list(inputs, NAMES)}
    assert rows["bank"]["flags"] == ["homograph"] and rows["bank"]["sense"] == "a bank (money)"
    assert rows["axios"]["flags"] == ["name"] and rows["officer"]["flags"] == []
    assert sorted(r["code"] for r in rows.values()) == ["W001", "W002", "W003"]
    with pytest.raises(SystemExit):
        A.audit_list(dict(inputs, top=["officer", "officer"]), NAMES)


def test_names_are_words_mostly_capitalised_mid_caption():
    caps = ["Axios reported that the officer left.", "Officials said Axios was right.", "The Lockdown ended; the lockdown began; a lockdown again.",
            "Troops left. troops came back.", "He told CBS news.", "CBS said so."]
    names, counts = A.name_lemmas(caps, ["axios", "lockdown", "troops", "cbs", "officer"], {"officers": "officer"})
    assert names == {"axios", "cbs"}                      # a caption's first word never counts; lockdown 1 of 3
    assert counts["axios"] == [1, 1] and counts["lockdown"] == [1, 3]


def test_sheet_pages_hold_25_rows_each_and_no_scores():
    rows = [dict(code=f"W{k:03d}", lemma=f"w{k}", sense="", flags=[]) for k in range(1, 101)]
    text = A.sheet_pages(rows)
    assert text.count("| W") == 100 and "page 4 of 4" in text and "score" not in text.lower()


def test_templates_state_the_decision_and_the_pay():
    readme = (ROOT / "reviewer_package" / "bank_audit" / "README.md").read_text()
    assert "20%" in readme and "unsure" in readme and "$35 per hour" in readme
    guide = (ROOT / "reviewer_package" / "bank_audit" / "AUDIT_GUIDE.md").read_text()
    assert "45 minutes" in guide and "$35 per hour" in guide


FORBIDDEN = ("state_to_text", "back_translator", "sign_recognizer", "recognizer_corpora", "text_motion_retrieval", "rerank",
             "bt_corpora", "evaluate_text_to_motion", "sentence_word_spotting", "score_back_translation", "score_generated_retrieval",
             "word_retrieval", "train_state_to_text", "train_sign_recognizer", "transformers", "fingerspelling_grader", "fs_grader")


def test_no_reader_in_the_import_closure():
    names = set()
    for node in ast.walk(ast.parse((ROOT / "scripts" / "dm_bank_audit.py").read_text())):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    code = ("import sys, json, importlib; sys.path[:0] = ['scripts', '.']\n"
            f"for m in {sorted(n for n in names if n != '__future__')!r}:\n    importlib.import_module(m)\n"
            "import dm_bank_audit, rc_translate, dm_bank_build\nprint(json.dumps(sorted(sys.modules)))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    assert sorted(m for m in json.loads(out) if any(f in m for f in FORBIDDEN)) == []


SEL = dict(words=[dict(code="W001", lemma="officer"), dict(code="W002", lemma="troops"), dict(code="W003", lemma="oil")])


def sheet(tmp_path, name, auditor, answers, words=None):
    cols = ",".join(A.SHEET_COLUMNS)
    words = words or dict(W001="officer", W002="troops", W003="oil")
    body = "".join(f"{auditor},{c},{words[c]},,,{a},,,\n" for c, a in answers.items())
    (tmp_path / name).write_text(cols + "\n" + body)
    return tmp_path / name


def test_answers_are_keyed_by_code_and_need_every_engaged_auditor_yes(tmp_path):
    a = sheet(tmp_path, "a.csv", "x", dict(W001="yes", W002="no", W003=""))
    b = sheet(tmp_path, "b.csv", "y", dict(W001="unsure", W002="yes", W003="yes"))
    assert A.read_answers([a], ["x"], SEL) == dict(W001="yes", W002="no", W003="unsure")
    assert A.read_answers([a, b], ["x", "y"], SEL) == dict(W001="unsure", W002="no", W003="unsure")
    with pytest.raises(SystemExit, match="engaged auditors"):
        A.read_answers([a], ["x", "y"], SEL)                                     # a listed auditor's sheet missing
    with pytest.raises(SystemExit, match="engaged auditors"):
        A.read_answers([a, b], ["x"], SEL)                                       # a sheet from an auditor not listed
    with pytest.raises(SystemExit, match="exactly"):
        A.read_answers([sheet(tmp_path, "c.csv", "x", dict(W001="yes", W002="yes"))], ["x"], SEL)
    with pytest.raises(SystemExit, match="is not"):
        A.read_answers([sheet(tmp_path, "d.csv", "x", dict(W001="yes", W002="yes", W003="yes"),
                              words=dict(W001="troops", W002="officer", W003="oil"))], ["x"], SEL)


def test_answers_must_cover_exactly_the_audit_list():
    assert A.check_answers(dict(W001="yes", W002="no", W003="yes"), SEL) == dict(officer="yes", troops="no", oil="yes")
    with pytest.raises(SystemExit, match="exactly"):                             # U5
        A.check_answers(dict(W001="yes", W002="no"), SEL)
    with pytest.raises(SystemExit, match="exactly"):
        A.check_answers(dict(W001="yes", W002="no", W003="yes", W004="yes"), SEL)


def test_name_share_is_one_half():
    caps = ["The Guard came. the guard left. A Guard again. our guard here. the Guard."]       # 3 of 5 mid-caption uses capitalised
    names, counts = A.name_lemmas(caps, ["guard"], {})
    assert counts["guard"] == [3, 5] and names == {"guard"} and A.NAME_SHARE == .5               # U6: 0.6 >= 0.5, not >= 0.9


def test_selection_and_names_are_pinned():
    assert A.SELECTION_SHA256 and len(A.SELECTION_SHA256) == 64 and len(A.NAMES_SHA256) == 64
    src = (ROOT / "scripts" / "dm_bank_audit.py").read_text()
    apply_src = src[src.index("def apply_main"):src.index("def main(")]
    assert "NAMES_SHA256" in apply_src and "SELECTION_SHA256" in apply_src and "audit_selection.json" not in apply_src


def test_avatar_failures_are_noted_on_the_sheet():
    rows = [dict(code="W035", lemma="x", sense="", flags=[A.AVATAR_FLAG]), dict(code="W036", lemma="y", sense="", flags=[])]
    text = A.sheet_pages(rows)
    assert text.count("recording only") == 1 and "W035" in text.split("recording only")[0]


def test_one_auditor_code_per_sheet(tmp_path):
    cols = ",".join(A.SHEET_COLUMNS)
    (tmp_path / "m.csv").write_text(cols + "\nx,W001,officer,,,yes,,,\ny,W002,troops,,,yes,,,\nx,W003,oil,,,yes,,,\n")
    with pytest.raises(SystemExit, match="one auditor per sheet"):                # U9
        A.read_answers([tmp_path / "m.csv"], ["x", "y"], SEL)


def test_the_engaged_auditors_are_committed():
    assert A.ENGAGED_AUDITORS == ("R01",)
    A.check_auditors(["R01"])
    for bad in (["R01", "R02"], ["R02"], [], ["R01", "R01"]):
        with pytest.raises(SystemExit, match="committed"):
            A.check_auditors(bad)
    src = (ROOT / "scripts" / "dm_bank_audit.py").read_text()
    apply_src = src[src.index("def apply_main"):src.index("def main(")]
    assert apply_src.index("check_auditors(a.auditors)") < apply_src.index("read_answers(")
