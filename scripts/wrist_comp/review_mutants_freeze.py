"""Review mutation run (run it in an isolated worktree: ``python scripts/wrist_comp/review_mutants_freeze.py <worktree> [name filter]``): each mutant applied to one source file, the killer tests run, the file restored.
Killed = pytest exit != 0. Prints one line per mutant and the survivors."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir() else Path(__file__).resolve().parents[2]   # an isolated worktree
PY = str(Path.home() / ".venvs/sign-translator/bin/python")
WFR = "scripts/wrist_freeze_read.py"
WC = "signtranslator/generation/wrist_composition.py"
SG = "scripts/wrist_comp/stage_guard.py"
ENG = "scripts/wrist_comp/engine.py"
RC = "scripts/rc_translate.py"
READ_TESTS = ["tests/test_wrist_freeze_read.py", "tests/test_wrist_freeze_review.py", "-k", "not every_mutant and not battery_holds"]
WC_TESTS = ["tests/test_wrist_composition.py", "tests/test_wrist_composition_review.py", "tests/test_wrist_comp_engine.py", "tests/test_wrist_freeze_review.py"]
SG_TESTS = ["tests/test_wrist_stage_guard.py", "tests/test_wrist_freeze_read.py", "tests/test_wrist_freeze_review.py", "-k",
            "not every_mutant and not battery_holds"]
RC_TESTS = ["tests/test_rc_translate_candidate_v6.py", "tests/test_rc_translate_candidate_v6_review.py"]

MUTANTS = [
    # ---- the stage-B decision ----
    (WFR, "B: BLEU bar ignored", 'bleu=fig["bleu"]["lower_adjusted"] > -BLEU_MARGIN,', "bleu=True,", READ_TESTS),
    (WFR, "B: wrist guard ignored", 'wrist_guard=bool(fig["wrist_guard"]["holds"]),', "wrist_guard=True,", READ_TESTS),
    (WFR, "B: specific bar ignored", 'specific=fig["specific"]["lower_adjusted"] > -SPECIFIC_MARGIN,', "specific=True,", READ_TESTS),
    (WFR, "B: clustering by caption, not episode", 'rs = M.resamples(len(draws), [records[i]["video"] for i in idx], boot)',
     'rs = M.resamples(len(draws), [records[i]["id"] for i in idx], boot)', READ_TESTS),
    (WFR, "B: decision on every stratum (FLEURS in)", 'idx = [i for i, r in enumerate(records) if r["stratum"] == "natural"]',
     "idx = list(range(len(records)))", READ_TESTS),
    (WFR, "B: primary inclusive (>=)", 'checks = dict(primary_non_inferior=fig["margin"]["lower_adjusted"] > -NI_MARGIN,',
     'checks = dict(primary_non_inferior=fig["margin"]["lower_adjusted"] >= -NI_MARGIN,', READ_TESTS),
    (WFR, "B: wrist aim inclusive (<=)", '**{f"wrist_aim_{s}": raw[s]["upper"] < -WRIST_DELTA[s] for s in AIM_SIDES})',
     '**{f"wrist_aim_{s}": raw[s]["upper"] <= -WRIST_DELTA[s] for s in AIM_SIDES})', READ_TESTS),
    (WFR, "B: spotting on the upper percentile", 'spotting=fig["spotting"]["ci95"][0] > SPOT_FLOOR,', 'spotting=fig["spotting"]["ci95"][1] > SPOT_FLOOR,',
     READ_TESTS),
    (WFR, "B: wrist upper taken as the lower bound", "up = -M.twoway(-(A - B), rs, level=ALPHA)[\"lower_adjusted\"]", "up = d[\"lower_adjusted\"]",
     READ_TESTS),
    (WFR, "B: verdict ignores stage A's code", "ok, why = stage_a_verdict_go(stage_a_raw, declared=declared, digest=code_digest())",
     "ok, why = stage_a_verdict_go(stage_a_raw, declared=declared, digest=None)", READ_TESTS),
    (WFR, "B: verdict ignores stage A's rule", "ok, why = stage_a_verdict_go(stage_a_raw, declared=declared, digest=code_digest())",
     "ok, why = stage_a_verdict_go(stage_a_raw, declared=None, digest=code_digest())", READ_TESTS),
    (WFR, "B: set-size refusal dropped", "    if sizes != {s: SETS_OF[STAGE][s][2] for s in STRATA_OF[STAGE]}:", "    if False:", READ_TESTS),
    (WFR, "B: comparator is R+P, not R+P+L", "return M.twoway(FB.matrix(shards, None, f, field, idx) - FB.matrix(shards, None, V5, field, idx), rs, level=ALPHA)",
     "return M.twoway(FB.matrix(shards, None, f, field, idx) - FB.matrix(shards, None, V4, field, idx), rs, level=ALPHA)", READ_TESTS),
    (WFR, "B: superior at the NI margin", 'superior = adopted and fig["margin"]["lower_adjusted"] > 0', 'superior = adopted and fig["margin"]["lower_adjusted"] > -NI_MARGIN',
     READ_TESTS),
    # ---- stage A ----
    (WFR, "A: margin strict (>)", 'checks = dict(margin=fig["margin"]["difference"] >= -NI_MARGIN,', 'checks = dict(margin=fig["margin"]["difference"] > -NI_MARGIN,',
     READ_TESTS),
    (WFR, "A: wrist strict (<)", '**{f"wrist_{s}": raw[s]["difference"] <= -WRIST_DELTA[s] for s in AIM_SIDES})',
     '**{f"wrist_{s}": raw[s]["difference"] < -WRIST_DELTA[s] for s in AIM_SIDES})', READ_TESTS),
    (WFR, "A: spotting ignored", 'spotting=fig["spotting"]["difference"] >= SPOT_FLOOR,', "spotting=True,", READ_TESTS),
    (WFR, "A: specific ignored", 'specific=fig["specific"]["difference"] >= -SPECIFIC_MARGIN,', "specific=True,", READ_TESTS),
    (WFR, "A: go on any check", "        go = all(checks.values())", "        go = any(checks.values())", READ_TESTS),
    (WFR, "A: wrist on 3 Hz", '    raw = fig["wrist"]["raw"]', '    raw = fig["wrist"]["3hz"]', READ_TESTS),
    # ---- refusals, control, plan, store ----
    (WFR, "code digest of the draws not checked", '    if present and {controls[k].get("code_digest") for k in present} != {code_digest()}:', "    if False:",
     READ_TESTS),
    (WFR, "control: change without a frozen frame accepted", '        if not same and not held and x.get("words"):', "        if False:", READ_TESTS),
    (WFR, "control: variant not checked", "        if x.get(\"variant\") != VARIANT:", "        if False:", READ_TESTS),
    (WFR, "control: copy not checked", '        if x.get("copied_from") is not None:', "        if False:", READ_TESTS),
    (WFR, "stage A opens the fresh prefix as the baseline does", '            return SG.allowed(key, "A", names=names)',
     "            return _FB_ALLOWED(key, names, mode)", READ_TESTS),
    (WFR, "stage B inputs without stage A", '            raise SystemExit(f"stage B refuses: {why}")', "            pass", READ_TESTS),
    (WFR, "stage-a-go ignores the declared rule", "                                 declared=args.declared_sha, digest=code_digest() if args.declared_sha else None)",
     "                                 declared=None, digest=None)", READ_TESTS),
    (WFR, "FL0.1 not finger-filtered", "            filtered = f != OFFICIAL", "            filtered = f not in (OFFICIAL, FREEZE)", READ_TESTS),
    (WFR, "FL0.1 composed without the variant", "            variant = VARIANT if f == FREEZE else None", "            variant = None", READ_TESTS),
    (WFR, "check_declared without the declaration line", "    if declared_time(rule) is None:\n        raise SystemExit(f\"{rule or RULE} has no",
     "    if False:\n        raise SystemExit(f\"{rule or RULE} has no", READ_TESTS),
    (WFR, "verdict without the declaration line", "    if declared_time() is None:\n        raise SystemExit(\"the rule carries no declaration line",
     "    if False:\n        raise SystemExit(\"the rule carries no declaration line", READ_TESTS),
    (WFR, "the listed c00 exemption dropped (erratum 2026-12-30)", "    if key in _LISTED_EXEMPT:", "    if False:", READ_TESTS),
    (WFR, "any c00 key exempted (erratum 2026-12-30)",
     'return hits == ["/c00"] and low.count("/c00") == 1 and name.startswith("c00") and "/states/" in low', 'return "/c00" in low', READ_TESTS),
    (WFR, "listed index taken off its pin (erratum 2026-12-30)", "        if sha is not None and hashlib.sha256(raw).hexdigest() != sha:",
     "        if False:", READ_TESTS),
    (WFR, "configure opens on a go of any rule or code", "stage_a_verdict_go(raw, declared=rule_sha256(), digest=code_digest())[0]",
     "stage_a_verdict_go(raw)[0]", READ_TESTS),
    (SG, "stage B reads 16 draws", "STAGE_B_DRAWS = tuple(range(201, 216))", "STAGE_B_DRAWS = tuple(range(201, 217))", SG_TESTS),
    (RC, "v6 pins accept any fields", '    if set(body) != {"kind", "files"} or body.get("kind") != "rc0-candidate-v6-code-pins" or',
     '    if body.get("kind") != "rc0-candidate-v6-code-pins" or', RC_TESTS),
    (WFR, "verdict accepts other bootstrap counts", "    if args.bootstrap != BOOT:", "    if False:", READ_TESTS),
    # ---- stage guard ----
    (SG, "stage A opens any clip's state (names ignored)", "                        and (m.group(2), m.group(3)) in names)", ")", SG_TESTS),
    (SG, "stage A opens the test set", "        if key in (test_key, fleurs_key):\n            return False", "        if key in (test_key, fleurs_key):\n            return True",
     SG_TESTS),
    # ---- the freeze ----
    (WC, "frozen_margin_frames: other side not masked", "        only[:, 1 - j] = False\n        a, b = travel_trim_window(w, only, lo, hi, lo0, hi0, t)\n        n +=",
     "        pass\n        a, b = travel_trim_window(w, only, lo, hi, lo0, hi0, t)\n        n +=", WC_TESTS),
    (WC, "freeze: lead held at the window's start", "(range(lo, a), a)", "(range(lo, a), lo)", WC_TESTS),
    (WC, "freeze: fingers not held", "                    fv[f] = fv[src]", "                    pass", WC_TESTS),
    (WC, "freeze: arm chain not held", "                body[f][cols] = body[src][cols]", "                pass", WC_TESTS),
    (WC, "freeze: validity mask dropped on the body", 'out["body"] = replace(c, values=np.where(c.valid[..., None], body, 0.).astype(c.values.dtype))',
     'out["body"] = replace(c, values=body.astype(c.values.dtype))', WC_TESTS),
    (ENG, "engine: freeze windows from margin 0.1 cores", "        parts = parts_from_pieces(WC.freeze_pieces(words, states, material[\"segments\"], cores0, v[\"freeze\"]))",
     "        parts = parts_from_pieces(WC.freeze_pieces(words, states, material[\"segments\"], cores, v[\"freeze\"]))", WC_TESTS),
    # ---- candidate v6 ----
    (RC, "v6: off-switch ignores the code pins", "    if changed:\n        return dict(out, reason=f\"the freeze's code", "    if False:\n        return dict(out, reason=f\"the freeze's code",
     RC_TESTS),
    (RC, "v6: void marker ignored", '    if store.list(f"{prefix}/void/"):\n        return dict(out, reason=f"a void marker stands under {prefix}/void/: the read is void")\n    if not store.exists(key):\n        return dict(out, reason="no stage-B verdict is stored")',
     '    if False:\n        return dict(out, reason=f"a void marker stands under {prefix}/void/: the read is void")\n    if not store.exists(key):\n        return dict(out, reason="no stage-B verdict is stored")', RC_TESTS),
    (RC, "v6: adopted not required", '    if verdict.get("adopted") is not True:\n        return dict(out, reason="the stage-B verdict did not adopt FL0.1', '    if False:\n        return dict(out, reason="the stage-B verdict did not adopt FL0.1', RC_TESTS),
    (RC, "v6: compose check of frozen frames dropped",
     '    if (WC.state_digest(frozen) == WC.state_digest(state)) != (int(rec.get("frozen_frames") or 0) == 0):', "    if False:", RC_TESTS),
    (RC, "v6: base check dropped", '    if WC.state_digest(base) != WC.state_digest(state):', "    if False:", RC_TESTS),
    (RC, "v6: rule SHA not checked on the verdict",
     '            or verdict.get("declared_rule_sha256") != WF_RULE_SHA256:', "            or False:", RC_TESTS),
]


def main() -> int:
    only = [a for a in sys.argv[1:] if not Path(a).is_dir()]
    survivors, skipped = [], []
    for path, name, old, new, tests in MUTANTS:
        if only and not any(o in name for o in only):
            continue
        f = ROOT / path
        src = f.read_text()
        if src.count(old) != 1:
            print(f"SKIPPED   {name}: pattern found {src.count(old)} times", flush=True)
            skipped.append(name)
            continue
        try:
            f.write_text(src.replace(old, new))
            rc = subprocess.run([PY, "-m", "pytest", "-q", "-x", "-W", "error", "-p", "no:cacheprovider", *tests], cwd=ROOT,
                                env=dict(os.environ, OMP_NUM_THREADS="1"), capture_output=True, text=True).returncode
        finally:
            f.write_text(src)
        print(f"{'killed' if rc else 'SURVIVED':9s} {name}", flush=True)
        if not rc:
            survivors.append(name)
    print(f"survivors {len(survivors)}: {survivors}; skipped {skipped}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
