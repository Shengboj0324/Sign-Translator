"""Mutants of stage 2b's leg-rule code (PT-L1 item 4, reports/clean_retrain_s2b_pretest_bars.md): each is one textual
change to the leg-rule module, the stage-2b read, the exposure wrapper or the checks; tests/test_clean_s2b_leg_rule.py
must fail on every one under -W error. Writes reports/clean_retrain_s2b_mutants.json."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "tests" / "test_clean_s2b_leg_rule.py"
FILES = {"rule": ("signtranslator/eval/v2_leg_rule.py", "V2_LEG_RULE_UNDER_TEST"),
         "read": ("scripts/clean_prior_s2b_read.py", "CLEAN_PRIOR_S2B_READ_UNDER_TEST"),
         "exposure": ("scripts/clean_prior_s2b_exposure.py", "CLEAN_PRIOR_S2B_EXPOSURE_UNDER_TEST"),
         "checks": ("scripts/clean_prior_s2b_checks.py", "CLEAN_PRIOR_S2B_CHECKS_UNDER_TEST")}
MUTANTS = {
    "wrong leg element": ("rule", 'LEG_ELEMENTS = ("LeftThigh", "LeftShin", "RightThigh", "RightShin")',
                          'LEG_ELEMENTS = ("LeftThigh", "LeftForearm", "RightThigh", "RightShin")'),
    "missing leg element": ("rule", 'LEG_ELEMENTS = ("LeftThigh", "LeftShin", "RightThigh", "RightShin")',
                            'LEG_ELEMENTS = ("LeftThigh", "LeftShin", "RightThigh")'),
    "rule on a non-body channel": ("rule", 'CHANNEL = "body"', 'CHANNEL = "left_hand"'),
    "caller's batch mutated": ("rule", "valid = body.valid.clone()", "valid = body.valid"),
    "frame_valid changed": ("rule", "return replace(motion, channels=channels)",
                            "return replace(motion, channels=channels, frame_valid=torch.ones_like(motion.frame_valid))"),
    "non-v2 recogniser wrapped": ("rule", "if run == RECOGNISER_RUN:", "if True:"),
    "loader not restored": ("rule", "        vsr.load_model = original\n", "        pass\n"),
    "state rule keeps leg values": ("rule", "    values[:, idx] = 0.\n", ""),
    "sentences phase without the rule": ("read", "    with L.leg_rule_v2():\n        nxt = contextlib.nullcontext()",
                                         "    if argv and argv[0] == 'sentences':\n        return R.main(argv)\n    with L.leg_rule_v2():\n        nxt = contextlib.nullcontext()"),
    "arm W without the rule": ("read", "    with L.leg_rule_v2():\n        nxt = contextlib.nullcontext()",
                               "    if argv and '--arm' in argv and argv[argv.index('--arm') + 1] == 'W':\n        return R.main(argv)\n    with L.leg_rule_v2():\n        nxt = contextlib.nullcontext()"),
    "provenance always claims the rule": ("read", "leg_rule=L.RULE_ID if L.active() else None", "leg_rule=L.RULE_ID"),
    "pins ignore the word outputs": ("read", "v2_outputs = list(shards) + [m for a in R.ARMS for m in word_meta[a]]",
                                     "v2_outputs = list(shards)"),
    "seeds not checked": ("read", "out = dict(s2_checks(store, key), **seeds_ok(store))", "out = dict(s2_checks(store, key))"),
    "stage 2's S draws": ("read", "S_DRAWS=tuple(range(341, 365))", "S_DRAWS=tuple(range(301, 325))"),
    "stage 2's C run": ("read", 'C_RUN = "tokens-rvq-clean-s2b-p0-f12"', 'C_RUN = "tokens-rvq-clean-s2-p0-f12"'),
    "G2 back to own recall": ("read", "        out = s2_sentence_conditions(own_minus_next(shards))", "        out = s2_sentence_conditions(shards)"),
    "G2 own plus next": ("read", "own - other", "own + other"),
    "next map not patched": ("read", "            nxt = next_captions(*sentence_next_map(prefix))", "            pass"),
    "map recomputation ignored": ("read", "            out[\"g2_map_recomputed\"] = maps == {_expected_map[0]}", "            out[\"g2_map_recomputed\"] = True"),
    "silent next loss accepted": ("read", 'or r[a].get("recall_mismatched") is not None', 'or True'),
    "two maps accepted": ("read", 'out["g2_one_map"] = len(maps) == 1 and None not in next(iter(maps)) if maps else False', 'out["g2_one_map"] = True'),
    "v1 derangement replaced": ("read", "            return perm, list(nxt)", "            return list(nxt), list(nxt)"),
    "pins ignore the next map": ("read", 'out["g2_next"] = bool(shards) and all(o.get("g2_next") == G2_NEXT for o in shards)', 'out["g2_next"] = True'),
    "next map skips the last caption": ("read", "out[i] = eligible[(j + 1) % len(eligible)]", "out[i] = eligible[min(j + 1, len(eligible) - 1)]"),
    "exposure without the rule": ("exposure", "    with L.leg_rule_v2():\n        status = X2.main(argv)", "    status = X2.main(argv)"),
    "checks accept any module": ("checks", 'and sidecar.get("module_sha256") == module and reference == {module}', 'and reference == reference'),
    "checks ignore the reference module": ("checks", "and reference == {module}", ""),
    "checks accept another exposure": ("checks", 'and sidecar.get("exposure_key") == exposure_key \\\n', "\\\n"),
    "checks accept a rerun payload": ("checks", 'and sidecar.get("exposure_sha256") == hashlib.sha256(payload).hexdigest() \\\n', "\\\n"),
}


def run_with(rel: str, env_name: str, text: str) -> int:
    """The tests with ``text`` in place of ``rel``, written beside the original (so paths relative to the repository root
    resolve as for the original) under a temporary name, removed afterwards."""
    path = ROOT / rel
    path = path.with_name(f"_mutant_{path.name}")
    path.write_text(text)
    try:
        r = subprocess.run([sys.executable, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", "-W", "error", str(TEST)],
                           env=dict(os.environ, **{env_name: str(path)}), capture_output=True, text=True, cwd=ROOT)
    finally:
        path.unlink()
    return r.returncode


def main() -> int:
    identity = {t: run_with(rel, env, (ROOT / rel).read_text()) for t, (rel, env) in FILES.items()}
    if any(identity.values()):
        raise SystemExit(f"the unmutated copies fail the tests: {identity}")
    out = {}
    for name, (target, old, new) in MUTANTS.items():
        rel, env_name = FILES[target]
        src = (ROOT / rel).read_text()
        if src.count(old) != 1:
            out[name] = "not applicable (pattern missing)"
            print(name, out[name], flush=True)
            continue
        out[name] = "killed" if run_with(rel, env_name, src.replace(old, new)) != 0 else "SURVIVED"
        print(name, out[name], flush=True)
    summary = dict(kind="clean-s2b-leg-rule-mutants", mutants=len(MUTANTS), killed=sum(v == "killed" for v in out.values()),
                   survived=[k for k, v in out.items() if v == "SURVIVED"],
                   not_applicable=[k for k, v in out.items() if v.startswith("not")], results=out)
    (ROOT / "reports" / "clean_retrain_s2b_mutants.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: summary[k] for k in ("mutants", "killed", "survived", "not_applicable")}))
    return 0 if not summary["survived"] and not summary["not_applicable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
