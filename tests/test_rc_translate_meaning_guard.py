"""``rc_translate.py --meaning-guard``: off by default with every state, record field and file as before (byte-identical
state, the official export's hash); when on, the trace is written next to the record, the state is unchanged, and a
sentence that loses a negation is marked incomplete and printed. Uses tests/test_rc_translate.py's synthetic world."""
import hashlib
import json

import pytest

import scripts.rc_translate as rc
from tests.test_rc_translate import world  # noqa: F401  (fixture)
from tests.test_rc_translate_nmm import faced, run, texts  # noqa: F401  (fixture)
from tests.test_round15_stage2 import stage2_store, generator_store  # noqa: F401  (fixtures)
from tests.test_round15_compositional import stubbed  # noqa: F401

VOLATILE = ("created_utc", "timing_seconds", "provenance", "state", "meaning_guard", "incomplete", "warnings")


def test_the_option_is_off_by_default_and_refused_with_from_state(capsys):
    assert rc.parse_args(["Thank you.", "--out", "v.mp4"]).meaning_guard is False
    assert rc.parse_args(["Thank you.", "--out", "v.mp4", "--meaning-guard"]).meaning_guard is True
    with pytest.raises(SystemExit):
        rc.parse_args(["translate", "--from-state", "s.npz", "--out", "v.mp4", "--meaning-guard"])
    assert "not with --from-state" in capsys.readouterr().err


def test_off_is_byte_identical_and_on_changes_only_the_record(world, capsys):  # noqa: F811
    row = next(r for r in world["exported"]["states"] if not r["empty"])
    off, rec_off = run(world, row["text"], "off", "--sample-id", row["sample_id"])
    assert rec_off["state"]["sha256"] == row["state_sha256"]          # the official export, bit for bit
    assert not {"meaning_guard", "incomplete", "warnings"} & set(rec_off)
    assert sorted(p.name for p in off.parent.iterdir()) == ["s.state.json", "s.state.npz"]
    on, rec_on = run(world, row["text"], "on", "--sample-id", row["sample_id"], "--meaning-guard")
    assert on.read_bytes() == off.read_bytes()                         # the guard reads the plan only
    assert sorted(p.name for p in on.parent.iterdir()) == ["s.state.json", "s.state.meaning_trace.json", "s.state.npz"]
    assert {k: v for k, v in rec_on.items() if k not in VOLATILE} == {k: v for k, v in rec_off.items() if k not in VOLATILE}
    assert set(rec_on) - set(rec_off) <= {"meaning_guard", "incomplete", "warnings"}
    g = rec_on["meaning_guard"]
    trace_file = rc.trace_path(rc.parse_args(["x", "--no-render", "--state-out", str(on)]))
    assert trace_file == on.parent / "s.state.meaning_trace.json"
    assert g["trace_file"]["path"] == str(trace_file)
    assert g["trace_file"]["sha256"] == hashlib.sha256(trace_file.read_bytes()).hexdigest()
    trace = json.loads(trace_file.read_text())
    assert trace["text"] == row["text"] and [e["entry"] for e in trace["plan"]] == rec_on["selection"]["entries"]
    assert g["status"] == trace["guard"]["status"] and g["nmm_scopes"] is False


def test_a_lost_negation_marks_the_result_incomplete(world, capsys):  # noqa: F811
    plain, negated, _ = texts(world)
    out, rec = run(world, negated, "neg", "--meaning-guard")
    g = rec["meaning_guard"]
    assert rec["incomplete"] is True and g["status"] == "incomplete" and not g["complete"]
    assert [m["type"] for m in g["critical_missing"]] == ["negation"] and g["critical_missing"][0]["text"] == "don't"
    assert any("INCOMPLETE" in w for w in rec["warnings"])
    assert "meaning guard: INCOMPLETE: negation 'don't' missing" in capsys.readouterr().err
    _, rec_plain = run(world, plain, "plain", "--meaning-guard")
    assert "incomplete" not in rec_plain and rec_plain["meaning_guard"]["status"] != "incomplete"
    # the trace is never overwritten: a fresh state and record, but an existing trace file, refuses before writing
    fresh = world["tmp"] / "neg3"
    fresh.mkdir()
    (fresh / "r.meaning_trace.json").write_text("{}")
    with pytest.raises(SystemExit, match="r.meaning_trace.json exists"):
        rc.main(["translate", negated, "--no-render", "--state-out", str(fresh / "s.state.npz"),
                 "--record", str(fresh / "r.json"), "--missing", "fail", "--meaning-guard", *world["common"]])
    assert sorted(p.name for p in fresh.iterdir()) == ["r.meaning_trace.json"]
    assert (fresh / "r.meaning_trace.json").read_text() == "{}"


def test_with_the_nmm_layer_the_headshake_counts(world, faced, capsys):  # noqa: F811
    _, negated, _ = texts(world)
    _, rec = run(world, negated, "nmm", "--meaning-guard", "--nmm")
    g = rec["meaning_guard"]
    assert g["nmm_scopes"] is True and "incomplete" not in rec and not g["critical_missing"]
    trace = json.loads((world["tmp"] / "nmm" / "s.state.meaning_trace.json").read_text())
    neg = next(it for it in trace["items"] if it["type"] == "negation")
    assert neg["state"] == "realized" and neg["channels"] == ["nmm"]


def test_an_empty_plan_still_writes_its_trace(world):  # noqa: F811
    out = world["tmp"] / "empty" / "s.state.npz"
    with pytest.raises(SystemExit, match="nothing to sign"):
        rc.main(["translate", "I don't zzzz.", "--no-render", "--state-out", str(out), "--meaning-guard",
                 *world["common"]])
    rec = json.loads(out.with_suffix(".json").read_text())
    assert rec["incomplete"] is True and rec["empty"] is True
    assert (world["tmp"] / "empty" / "s.state.meaning_trace.json").exists()


def test_guard_v2_is_opt_in_and_flags_an_unmarked_question(world, faced, capsys):  # noqa: F811
    """``--meaning-guard v2``: the record and trace say v2; the question that v1 passes is incomplete without the NMM
    layer and complete with its yes/no raise; ``--meaning-guard`` alone stays v1."""
    _, _, question = texts(world)
    _, rec1 = run(world, question, "q1", "--meaning-guard")
    assert rec1["meaning_guard"]["version"] == "meaning-trace-v1" and "incomplete" not in rec1
    _, rec2 = run(world, question, "q2", "--meaning-guard", "v2")
    g = rec2["meaning_guard"]
    trace = json.loads((world["tmp"] / "q2" / "s.state.meaning_trace.json").read_text())
    assert g["version"] == trace["version"] == "meaning-trace-v2"
    q = next(it for it in trace["items"] if it["type"] == "question")
    assert q["subtype"] == "yes_no" and q["state"] == "missing" and q["critical"]
    assert rec2["incomplete"] is True and g["status"] == "incomplete"
    assert [m["type"] for m in g["critical_missing"]] == ["question"]
    assert any("question, suggestion or name" in w for w in rec2["warnings"])
    assert "meaning guard: INCOMPLETE: yes/no question" in capsys.readouterr().err
    _, rec3 = run(world, question, "q3", "--meaning-guard=v2", "--nmm")
    assert rec3["meaning_guard"]["version"] == "meaning-trace-v2" and "incomplete" not in rec3
    assert rec3["meaning_guard"]["status"] == "complete"
