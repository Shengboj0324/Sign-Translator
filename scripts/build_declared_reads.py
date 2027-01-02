"""Build ``reports/declared_reads.json``: a machine-readable ledger of the project's declared reads whose rule is a
standalone file in ``reports/`` (issue I067).

For each read it records the rule's path, its SHA-256 on disk, the ``Declared YYYY-MM-DD HH:MM UTC`` line in the rule's
first 4,000 bytes, the commit that last changed the rule, the stored verdict's key and SHA-256, the rule SHA-256 the
verdict itself records (where it records one), the outcome and, where the repository records it, the read's cost.

Usage::

    python scripts/build_declared_reads.py build --store r2     # reads each verdict from R2, writes the ledger
    python scripts/build_declared_reads.py check                # offline: the rule columns still match the files

Report only: it reads rule files and stored verdicts, decides nothing and trains nothing. Outcomes are derived from the
verdict's own fields (``adopted``, ``void``, gates); the few reads whose verdict has no adoption field carry a stated
outcome with the verdict field it comes from. Reads whose rule is a section of ``docs/NEXT_PHASE_PLAN.md`` (October to
early December, and the lever 2/3 read of 2026-12-20) have no standalone file to hash and are listed in ``NOT_LISTED``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "declared_reads.json"
R20 = "acquisition/2026-10-17-v1/youtube-asl-v1/round20"
DECLARED_BYTES = 4000
DECLARED_RE = re.compile(r"declared\**:?\**\s+(\d{4}-\d{2}-\d{2} \d{2}:\d{2}) UTC", re.IGNORECASE)
OUTCOMES = {
    "adopted": "the verdict adopts the candidate form",
    "failed": "the declared read ran to its verdict and the candidate failed a declared check",
    "void": "the verdict is void",
    "passed": "a stage or gate measurement passed (it adopts nothing by itself)",
    "decided": "a report-only read that chose a declared route",
    "unresolved": "the declared read ended in its 'unresolved' category",
    "stopped": "stopped before any verdict was stored",
    "running": "declared; the read has not stored its verdict yet",
}

#: In order of declaration: name, rule, verdict key (None: no verdict stored), how the outcome is read, cost (USD) and
#: its source.
READS = (
    dict(name="W5 variant read", rule="reports/w5_variant_rule.md", verdict=f"{R20}/w5-variants/w5-verdict.json",
         outcome_from="adopted"),
    dict(name="W3 read (SignAvatars hands on v1)", rule="reports/w3_read_rule.md", verdict=f"{R20}/w3-read/verdict.json",
         outcome_from="w3", cost_usd=1.3,
         cost_source="docs/NEXT_PHASE_PLAN.md, 'W3 read: result (2026-12-20, 17:56 UTC)': one L40S, 3,786 s, about $1.3"),
    dict(name="Tokenizer round-trip read", rule="reports/tok_rt_rule.md", verdict=f"{R20}/tok-rt-read/verdict.json",
         outcome_from="tok_rt"),
    dict(name="W2(b) finger filter read", rule="reports/w2b_finger_rule.md", verdict=f"{R20}/w2b-fingers/verdict.json",
         outcome_from="adopted"),
    dict(name="Stacked read (F + V on official)", rule="reports/stacked_read_rule.md",
         verdict=f"{R20}/stacked-read/verdict.json", outcome_from="adopted"),
    dict(name="Vocabulary gate v2 (G1 on MUST)", rule="reports/vocab_gate_v2_rule.md",
         verdict=f"{R20}/vocab-gate-v2/gate.json", outcome_from="gate_v2"),
    dict(name="Modality read", rule="reports/modality_read_rule.md", verdict=None, outcome="stopped",
         outcome_note=("stopped 2026-12-23 19:48 UTC when its premise failed (the stacked verdict kept RC0 official); no "
                       "verdict stored (reports/timed_vocab_rule.md, sections on the modality read's 600)")),
    dict(name="Timed vocabulary read (RC0 candidate v2)", rule="reports/timed_vocab_rule.md",
         verdict=f"{R20}/timed-vocab-read/verdict.json", outcome_from="adopted"),
    dict(name="Timing floor and cap read (RC0 candidate v3)", rule="reports/timing_floor_cap_rule.md",
         verdict=f"{R20}/timing-floor-cap-read/verdict.json", outcome_from="adopted"),
    dict(name="Meaning pack read (RC0 candidate v4)", rule="reports/meaning_pack_rule.md",
         verdict=f"{R20}/meaning-pack-read/verdict.json", outcome_from="adopted"),
    dict(name="Fingerspelling grader L1 v1", rule="reports/fingerspelling_instrument_rule.md",
         verdict="training-runs/fingerspelling-l1-v1/runs/l1-v1/validation/validation.json", outcome_from="gates"),
    dict(name="Fingerspelling grader L1 v2", rule="reports/fingerspelling_instrument_rule_v2.md",
         verdict="training-runs/fingerspelling-l1-v2/runs/l1v2-a/validation/validation.json", outcome_from="gates"),
    dict(name="Lexical-miss read (lever L)", rule="reports/lexical_miss_rule.md",
         verdict=f"{R20}/lexical-miss-read/verdict.json", outcome_from="adopted"),
    dict(name="Fingerspelling grader L1 v3", rule="reports/fingerspelling_instrument_rule_v3.md",
         verdict="training-runs/fingerspelling-l1-v3/runs/l1v3-a/validation/validation.json", outcome_from="gates"),
    dict(name="Lexical-miss confirmation read (RC0 candidate v5)", rule="reports/lexical_miss_confirm_rule.md",
         verdict=f"{R20}/lexical-miss-confirm/verdict.json", outcome_from="adopted"),
    dict(name="Hand transfer adoption test", rule="reports/hand_transfer_declared_test_draft.md",
         verdict="training-runs/hand-transfer/adoption-v1/result.json", outcome_from="hand_transfer"),
    dict(name="Wrist freeze read, stage A", rule="reports/wrist_freeze_rule.md",
         verdict=f"{R20}/wrist-freeze-read/stage-a/verdict.json", outcome_from="stage_a"),
    dict(name="Wrist freeze read, stage B (RC0 candidate v6)", rule="reports/wrist_freeze_rule.md",
         verdict=f"{R20}/wrist-freeze-read/stage-b/verdict.json", outcome_from="adopted"),
    dict(name="Grammar read: negation headshake N1 (RC0 candidate v7b)", rule="reports/grammar_read_rule.md",
         verdict=f"{R20}/grammar-read/verdict.json", outcome_from="n1"),
    dict(name="Clean retrain stage 1: clean tokenizer stop/go check", rule="reports/clean_retrain_stage1_rule.md",
         verdict="acquisition/2026-10-17-v1/derived/clean-retrain-s1/check/verdict.json", outcome_from="go_stop"),
    dict(name="Clean retrain stage 1b: stable second stage, stop/go check", rule="reports/clean_retrain_stage1b_rule.md",
         verdict="acquisition/2026-10-17-v1/derived/clean-retrain-s1b/check/verdict.json", outcome_from="go_stop"),
    dict(name="RC0 forearm roll no-harm read (RC0 candidate v7)", rule="reports/rc0_forearm_v7_rule.md",
         verdict="training-runs/rc0-forearm-v7-read/verdict.json", outcome_from="adopt_flag"),
    dict(name="Clean retrain stage 2: clean prior P0 stop/go read", rule="reports/clean_retrain_stage2_rule.md",
         verdict="acquisition/2026-10-17-v1/youtube-asl-v1/round20/clean-prior-s2/verdict.json", outcome_from="clean_s2"),
    dict(name="Clean retrain stage 2b: fresh clean prior P0 (seed 1) under recogniser v2's leg rule, stop/go read",
         rule="reports/clean_retrain_stage2b_rule.md", verdict=None, outcome="running",
         outcome_note="declared 2027-01-02 15:00 UTC at 0f5332a; pods not yet run; verdict at round20/clean-prior-s2b/verdict.json"),
)

#: Declared rules that define a set, not a read (no verdict).
SET_RULES = (
    dict(name="DailyMoth fresh held-out sets (dm70-fresh-v1)", rule="reports/dm70_fresh_set_rule.md"),
)

NOT_LISTED = (
    "Reads declared inside docs/NEXT_PHASE_PLAN.md sections (October to early December 2026: round 20 A-series, C20, "
    "the path, parts, word-format and V0/V1 reads, and 'Levers 2 and 3 on W5's draws', declared 2026-12-20 19:24 UTC, "
    "verdict round20/levers23-w5/verdict.json): their rule is a plan section, not a standalone file, so there is no "
    "rule file to hash.",
    "The one-slot substitution read (verdict round20/slot-substitution/verdict.json): its rule "
    "reports/slot_substitution_rule.md is on a branch, not on main.",
    "Rule-like files that are not a read's rule: reports/fingerspelling_instrument_rule_erratum.md (an erratum to the L1 v1 "
    "rule, which stays as declared and is listed above) and reports/wrist_composition/arm_choice_rule.txt (the "
    "development rule, written 2026-12-29 20:52 UTC, that chose the arm the wrist freeze read then declared).",
    "Rules not declared: reports/fresh_baseline_rule.md, reports/transitions_rule_draft.md, "
    "reports/hand_redesign_declared_test_draft.md (drafts) and reports/fingerspelling_instrument_rule_v3r.md (not "
    "declared under its stop rule).",
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def declared_utc(text: bytes) -> str:
    """The first ``Declared YYYY-MM-DD HH:MM UTC`` in the first 4,000 bytes (the declaration check's window)."""
    head = text[:DECLARED_BYTES].decode("utf-8", errors="replace")
    m = DECLARED_RE.search(head)
    if not m:
        raise ValueError("no 'Declared YYYY-MM-DD HH:MM UTC' line in the first 4,000 bytes")
    return m.group(1)


def last_commit(rel: str) -> str:
    out = subprocess.run(["git", "log", "-1", "--format=%H", "--", rel], cwd=ROOT, capture_output=True, text=True,
                         check=True).stdout.strip()
    return out


def rule_columns(rel: str) -> dict:
    raw = (ROOT / rel).read_bytes()
    return dict(rule=rel, rule_sha256=sha256(raw), declared_utc=declared_utc(raw), rule_last_commit=last_commit(rel))


def outcome_of(spec: dict, v: dict) -> tuple[str, str]:
    """(outcome, the verdict field it comes from)."""
    how = spec["outcome_from"]
    void = v.get("void")
    if void not in (None, False, [], {}):
        return "void", f"void = {json.dumps(void)}"
    if how == "adopted":
        a = v.get("adopted")
        return ("adopted" if a not in (None, False) else "failed"), f"adopted = {json.dumps(a)}; outcome = {v.get('outcome')!r}"
    if how == "adopt_flag":
        a = v.get("adopt")
        return ("adopted" if a is True else "failed"), f"adopt = {json.dumps(a)}; verdict = {v.get('verdict')!r}"
    if how == "w3":
        lead = v["leads"]
        return "decided", f"leads.decision = {lead['decision']!r} (report only; failed = {lead['failed']})"
    if how == "tok_rt":
        d = v["outcome"]["decision"]
        return ("unresolved" if d == "unresolved" else "decided"), f"outcome.decision = {d!r}"
    if how == "gate_v2":
        passes = {k: t["passes"] for k, t in v["targets"].items()}
        return ("passed" if all(passes.values()) else "failed"), f"targets passes = {passes}"
    if how == "gates":
        g = v["gates"]
        ok = g.get("all_passed", g.get("g1_to_g5_passed"))
        failed = sorted(k for k, p in g["passed"].items() if not p)
        return ("passed" if ok else "failed"), f"gates failed: {failed}"
    if how == "hand_transfer":
        d = v["decision"]
        failed = sorted(k for k, t in d.items() if isinstance(t, dict) and t.get("passed") is False)
        return ("failed" if failed else "adopted"), f"decision tests failed: {failed}"
    if how == "n1":
        a = v["n1"].get("adopted")
        return ("adopted" if a is True else "failed"), f"n1.adopted = {json.dumps(a)}"
    if how == "go_stop":
        o = v.get("outcome")
        failed = sorted(k for k, c in v.get("conditions", {}).items() if c.get("passed") is False)
        return ("passed" if o == "GO" else "failed"), f"outcome = {o!r}; conditions failed: {failed}"
    if how == "clean_s2":
        o = (v.get("verdict") or {}).get("outcome")
        kind = {"GO-PARITY": "passed", "GO-ADEQUATE": "passed", "STOP": "failed", "VOID": "void"}[o]
        return kind, f"verdict.outcome = {o!r}; failed: {(v.get('verdict') or {}).get('failed')}"
    if how == "stage_a":
        return ("passed" if v.get("go") is True else "failed"), f"go = {v.get('go')}; outcome = {v.get('outcome')!r}"
    raise ValueError(how)


def verdict_rule_sha(v: dict) -> str | None:
    for k in ("declared_rule_sha256", "rule_sha256"):
        if isinstance(v.get(k), str):
            return v[k]
    return None


def build(store) -> dict:
    rows = []
    for spec in READS:
        row = dict(name=spec["name"], **rule_columns(spec["rule"]))
        if spec["verdict"] is None:
            row.update(verdict_key=None, verdict_sha256=None, verdict_rule_sha256=None, outcome=spec["outcome"],
                       outcome_basis=spec["outcome_note"])
        else:
            raw = store.get(spec["verdict"])
            v = json.loads(raw)
            outcome, basis = outcome_of(spec, v)
            row.update(verdict_store="r2", verdict_key=spec["verdict"], verdict_sha256=sha256(raw),
                       verdict_rule_sha256=verdict_rule_sha(v), declared_commit_in_verdict=v.get("declared"),
                       outcome=outcome, outcome_basis=basis)
        row.update(cost_usd=spec.get("cost_usd"),
                   cost_source=spec.get("cost_source", "not recorded in the repository"))
        rows.append(row)
    sets = [dict(name=s["name"], **rule_columns(s["rule"])) for s in SET_RULES]
    return dict(kind="declared-reads-ledger", schema_version=1,
                note=("report only: lists declared reads whose rule is a standalone file; rule SHA-256 values are the "
                      "files on disk (tests/test_declared_reads.py checks them); verdicts read from R2 when built"),
                generator="scripts/build_declared_reads.py", outcomes=OUTCOMES, reads=rows, declared_set_rules=sets,
                not_listed=list(NOT_LISTED))


def check(path: Path = OUT) -> list[str]:
    """Offline: every rule column in the stored ledger still matches the file and the specs (empty list: all good)."""
    ledger = json.loads(path.read_text())
    problems = []
    specs = list(READS)
    if [r["name"] for r in ledger["reads"]] != [s["name"] for s in specs]:
        problems.append("read names differ from READS")
    for row, spec in zip(ledger["reads"], specs):
        want = rule_columns(spec["rule"])
        for k, val in want.items():
            if row.get(k) != val:
                problems.append(f"{row['name']}: {k} {row.get(k)!r} != {val!r}")
        if row.get("verdict_rule_sha256") not in (None, row["rule_sha256"]):
            problems.append(f"{row['name']}: the verdict records rule {row['verdict_rule_sha256']}, the file is {row['rule_sha256']}")
        if row["outcome"] not in OUTCOMES:
            problems.append(f"{row['name']}: outcome {row['outcome']!r}")
    for row, spec in zip(ledger["declared_set_rules"], SET_RULES):
        for k, val in rule_columns(spec["rule"]).items():
            if row.get(k) != val:
                problems.append(f"{row['name']}: {k} differs")
    return problems


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--store", choices=["r2"], required=True)
    b.add_argument("--out", type=Path, default=OUT)
    sub.add_parser("check")
    a = p.parse_args(argv)
    if a.cmd == "check":
        problems = check()
        print("\n".join(problems) or "ok")
        return 1 if problems else 0
    sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
    from train_text_to_motion import make_store
    ledger = build(make_store(a.store))
    a.out.write_text(json.dumps(ledger, indent=1, ensure_ascii=False) + "\n")
    print(f"{a.out}: {len(ledger['reads'])} reads, {len(ledger['declared_set_rules'])} set rules")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
