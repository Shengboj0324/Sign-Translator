"""Mutants of the stage-2 read's decision code (scripts/clean_prior_s2_read.py): each mutant is one textual change to a
condition, a limit or a void check; the read's tests (tests/test_clean_prior_s2_read.py) must fail on every one.
Writes a JSON summary (killed / survived per mutant)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "scripts" / "clean_prior_s2_read.py"
MUTANTS = {
    "P: drop the t bound": ('c["P"] = cond["P"]["two_way_lower"] > NI_MARGIN and cond["P"]["t_lower"] > NI_MARGIN',
                           'c["P"] = cond["P"]["two_way_lower"] > NI_MARGIN'),
    "P: >= at the margin": ('c["P"] = cond["P"]["two_way_lower"] > NI_MARGIN', 'c["P"] = cond["P"]["two_way_lower"] >= NI_MARGIN'),
    "A: drop the t bound": ('c["A"] = cond["A"]["two_way_lower"] > 0 and cond["A"]["t_lower"] > 0', 'c["A"] = cond["A"]["two_way_lower"] > 0'),
    "A: >= 0": ('c["A"] = cond["A"]["two_way_lower"] > 0', 'c["A"] = cond["A"]["two_way_lower"] >= 0'),
    "G1: > instead of >=": ('c["G1"] = cond["G1"]["lower_adjusted"] >= BLEU_FLOOR', 'c["G1"] = cond["G1"]["lower_adjusted"] > BLEU_FLOOR'),
    "G2: >=": ('c["G2"] = cond["G2"]["two_way_lower"] > SPOT_FLOOR', 'c["G2"] = cond["G2"]["two_way_lower"] >= SPOT_FLOOR'),
    "G3 own: drop t": ('c["G3_own"] = cond["G3_own"]["two_way_lower"] > 0 and cond["G3_own"]["t_lower"] > 0',
                       'c["G3_own"] = cond["G3_own"]["two_way_lower"] > 0'),
    "WA: W's sides decide": ('if k.startswith("C/"))', 'if k.startswith("W/"))'),
    "W1: >=": ('c["W1"] = cond["W1"]["lo"] > W1_FLOOR', 'c["W1"] = cond["W1"]["lo"] >= W1_FLOOR'),
    "W2: <": ('c["W2"] = cond["W2"]["hi"] <= W2_LIMIT', 'c["W2"] = cond["W2"]["hi"] < W2_LIMIT'),
    "N: upper only": ('v["lo"] >= 1 / N_LIMIT and v["hi"] <= N_LIMIT', 'v["hi"] <= N_LIMIT'),
    "ADEQUATE: without G2": ('adequate = ("A", "G1", "G2", "G3_own", "WA", "W1", "W2", "N")',
                             'adequate = ("A", "G1", "G3_own", "WA", "W1", "W2", "N")'),
    "PARITY: without G3 paired": ('and c["P"] and c["G3_paired"]:', 'and c["P"]:'),
    "void: canary ignored": ('if not cond.get("canaries_pass", False):', 'if False:'),
    "void: missing all >=": ('miss["overall"] > MISSING_ALL', 'miss["overall"] >= MISSING_ALL'),
    "void: draws": ('if cond.get("draws", 0) < len(S_DRAWS):', 'if cond.get("draws", 0) < len(S_DRAWS) - 1:'),
    "empty captions kept": ('idx = [r["i"] for r in rows0 if not r["empty"]]', 'idx = [r["i"] for r in rows0]'),
    "margin unpaired": ('P=both_bounds(mC - mW, rs)', 'P=both_bounds(mC - np.nanmean(mW), rs)'),
    "W2 unpaired": ('d2 = np.array([shares["C"][e] - shares["W"][e] for e in copy_entries])',
                    'd2 = np.array([shares["C"][e] for e in copy_entries]) - np.mean([shares["W"][e] for e in copy_entries]) * 0'),
    "missing averaged over arms": ('return dict(overall=max(v["overall"] for v in per.values())', 'return dict(overall=float(np.mean([v["overall"] for v in per.values()]))'),
    "frames differ ignored": ('    if cond.get("frames_differ", 0):', '    if False:'),
    "word read completeness ignored": ('    if not cond.get("words_complete", True):', '    if False:'),
    "C key not pinned": ("one_c=len(c_keys) == 1 and (smoke or next(iter(c_keys))[0] == C_KEY)", "one_c=len(c_keys) == 1"),
    "missing not dropped for both arms": ("mask = lambda M_: np.where(ok, M_, np.nan)", "mask = lambda M_: M_"),
    "code digest not compared": ("one_code_digest=len({o.get(\"code_digest\") for o in outputs}) == 1", "one_code_digest=True"),
}


def main() -> int:
    src = SRC.read_text()
    out = {}
    for name, (old, new) in MUTANTS.items():
        if src.count(old) != 1:
            out[name] = "not applicable (pattern missing)"
            continue
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "clean_prior_s2_read.py"
            path.write_text(src.replace(old, new))
            env = dict(os.environ, CLEAN_PRIOR_S2_READ_UNDER_TEST=str(path))
            r = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "-W", "error",
                                str(ROOT / "tests" / "test_clean_prior_s2_read.py")], env=env, capture_output=True, text=True)
            out[name] = "killed" if r.returncode != 0 else "SURVIVED"
        print(name, out[name], flush=True)
    summary = dict(kind="clean-prior-s2-read-mutants", mutants=len(MUTANTS), killed=sum(v == "killed" for v in out.values()),
                   survived=[k for k, v in out.items() if v == "SURVIVED"], not_applicable=[k for k, v in out.items() if v.startswith("not")],
                   results=out)
    (ROOT / "reports" / "clean_prior_s2_read_mutants.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: summary[k] for k in ("mutants", "killed", "survived", "not_applicable")}))
    return 0 if not summary["survived"] and not summary["not_applicable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
