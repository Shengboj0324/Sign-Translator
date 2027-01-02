"""The declared-read ledger (reports/declared_reads.json, scripts/build_declared_reads.py): every rule SHA-256 in it
matches the file on disk, every declared time is the rule's own line, and the adopted reads agree with the verdicts and
rules pinned in RC0's code. Offline: no store is read."""
import copy
import hashlib
import json

import pytest

import scripts.build_declared_reads as L
import scripts.rc_translate as rc

LEDGER = json.loads(L.OUT.read_text())
ROWS = {r["name"]: r for r in LEDGER["reads"]}


def sha(path):
    return hashlib.sha256((L.ROOT / path).read_bytes()).hexdigest()


def test_the_stored_ledger_checks_clean():
    assert L.check() == []


@pytest.mark.parametrize("row", LEDGER["reads"] + LEDGER["declared_set_rules"], ids=lambda r: r["name"])
def test_every_rule_sha_matches_the_file_on_disk(row):
    assert row["rule_sha256"] == sha(row["rule"])
    head = (L.ROOT / row["rule"]).read_bytes()[: L.DECLARED_BYTES].decode()
    assert f"{row['declared_utc']} UTC" in head


@pytest.mark.parametrize("row", LEDGER["reads"], ids=lambda r: r["name"])
def test_the_verdict_names_the_same_rule_where_it_records_one(row):
    assert row["verdict_rule_sha256"] in (None, row["rule_sha256"])
    assert row["outcome"] in L.OUTCOMES
    assert (row["verdict_key"] is None) == (row["outcome"] in ("stopped", "running"))   # running: declared, no verdict yet


def test_adopted_reads_agree_with_rc0_pins():
    pins = {
        "Timed vocabulary read (RC0 candidate v2)": (rc.TIMED_RULE_SHA256, rc.TIMED_VERDICT_SHA256, rc.TIMED_VERDICT_KEY),
        "Timing floor and cap read (RC0 candidate v3)": (rc.TSTAR_RULE_SHA256, rc.TSTAR_VERDICT_SHA256, rc.TSTAR_VERDICT_KEY),
        "Meaning pack read (RC0 candidate v4)": (rc.MP_RULE_SHA256, rc.MP_VERDICT_SHA256, rc.MP_VERDICT_KEY),
        "Lexical-miss confirmation read (RC0 candidate v5)": (rc.LC_RULE_SHA256, rc.LC_VERDICT_SHA256, rc.LC_VERDICT_KEY),
        "Lexical-miss read (lever L)": (rc.LC_FIRST_RULE_SHA256, rc.LC_FIRST_VERDICT_SHA256, rc.LC_FIRST_VERDICT_KEY),
        "Wrist freeze read, stage B (RC0 candidate v6)": (rc.WF_RULE_SHA256, rc.WF_VERDICT_SHA256, rc.WF_VERDICT_KEY),
        "Stacked read (F + V on official)": (rc.STACKED_RULE_SHA256, rc.STACKED_VERDICT_SHA256, rc.STACKED_VERDICT_KEY),
        "RC0 forearm roll no-harm read (RC0 candidate v7)": (rc.V7_RULE_SHA256, rc.V7_VERDICT_SHA256, rc.V7_VERDICT_KEY),
    }
    for name, (rule, verdict, key) in pins.items():
        row = ROWS[name]
        assert (row["rule_sha256"], row["verdict_sha256"], row["verdict_key"]) == (rule, verdict, key), name
    adopted = {n for n, r in ROWS.items() if r["outcome"] == "adopted"}
    # RC0 v7's chain: W2(b)'s finger filter, then the six reads its switch cites
    assert adopted == {"W2(b) finger filter read", "Timed vocabulary read (RC0 candidate v2)",
                       "Timing floor and cap read (RC0 candidate v3)", "Meaning pack read (RC0 candidate v4)",
                       "Lexical-miss confirmation read (RC0 candidate v5)", "Wrist freeze read, stage B (RC0 candidate v6)",
                       "RC0 forearm roll no-harm read (RC0 candidate v7)"}
    assert ROWS["Stacked read (F + V on official)"]["outcome"] == "failed"
    assert ROWS["Lexical-miss read (lever L)"]["outcome"] == "failed"


@pytest.mark.parametrize("field,value", [("rule_sha256", "0" * 64), ("declared_utc", "2026-12-20 15:50"),
                                         ("rule", "reports/tok_rt_rule.md"), ("outcome", "passed-ish"),
                                         ("verdict_rule_sha256", "f" * 64), ("rule_last_commit", "0" * 40)])
def test_check_catches_a_tampered_row(tmp_path, field, value):
    bad = copy.deepcopy(LEDGER)
    bad["reads"][1][field] = value
    p = tmp_path / "ledger.json"
    p.write_text(json.dumps(bad))
    assert L.check(p)


def test_check_catches_a_dropped_or_reordered_read(tmp_path):
    for mutate in (lambda rs: rs.pop(), lambda rs: rs.reverse()):
        bad = copy.deepcopy(LEDGER)
        mutate(bad["reads"])
        p = tmp_path / "ledger.json"
        p.write_text(json.dumps(bad))
        assert L.check(p)


def test_declared_line_parser():
    assert L.declared_utc(b"# R\n\n**Declared 2026-12-21 05:02 UTC** by x (first declared 2026-12-21 04:00 UTC)") == "2026-12-21 05:02"
    assert L.declared_utc(b"**Status: DECLARED 2026-12-26 08:17 UTC**") == "2026-12-26 08:17"
    with pytest.raises(ValueError):
        L.declared_utc(b"Status: DRAFT: not yet declared.")
    with pytest.raises(ValueError):                       # past the 4,000-byte window the declaration check reads
        L.declared_utc(b"x" * 4000 + b"**Declared 2026-12-21 05:02 UTC**")


@pytest.mark.parametrize("how,verdict,want", [
    ("adopted", dict(adopted=True, void=False), "adopted"),
    ("adopted", dict(adopted="E", void=False), "adopted"),
    ("adopted", dict(adopted=None, void=False), "failed"),
    ("adopted", dict(adopted=False, void=False), "failed"),
    ("adopted", dict(adopted=True, void=["reader x"]), "void"),
    ("adopted", dict(adopted=True, void=True), "void"),
    ("gates", dict(gates=dict(all_passed=False, passed=dict(G1=True, G5=False))), "failed"),
    ("gates", dict(gates=dict(g1_to_g5_passed=True, passed=dict(G1=True))), "passed"),
    ("stage_a", dict(go=True, void=False), "passed"),
    ("stage_a", dict(go=False, void=False), "failed"),
    ("hand_transfer", dict(decision=dict(T1=dict(passed=False), T2=dict(passed=True))), "failed"),
    ("tok_rt", dict(outcome=dict(decision="unresolved"), void=[]), "unresolved"),
    ("gate_v2", dict(targets=dict(must=dict(passes=False)), void=False), "failed"),
])
def test_outcome_rules(how, verdict, want):
    assert L.outcome_of(dict(outcome_from=how), verdict)[0] == want
