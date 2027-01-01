"""Mutation check for clean retrain stage 1b: every mutant of the decision, selection, health, canary and guard code must
make a test of ``tests/test_clean_tok_s1b_rule.py`` or ``tests/test_clean_tok_s1b_guards.py`` fail.

    python scripts/clean_tok_s1b_mutants.py [--only PREFIX] [--out FILE]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECK = "scripts/clean_tok_s1b_check.py"
HEALTH = "scripts/clean_tok_health.py"
RVQ = "signtranslator/generation/motion_rvq.py"
TRAIN = "scripts/train_motion_tokens.py"
RULE_TESTS = ["tests/test_clean_tok_s1b_rule.py"]
GUARD_TESTS = ["tests/test_clean_tok_s1b_guards.py"]
MUTANTS = {
    # the rule
    "R1 primary margin sign": (CHECK, "primary_likelihood=dict(value=primary, margin=MARGIN_NATS, passed=K.primary_passed(primary))",
                               "primary_likelihood=dict(value=primary, margin=MARGIN_NATS, passed=True)"),
    "R2 BLEU guard off": (CHECK, 'passed=bool(bleu["difference"] >= BLEU_MARGIN)', "passed=True"),
    "R3 words on all only": (CHECK, 'passed=bool(word_all["mean"] >= WORD_MARGIN and word_asllvd["mean"] >= WORD_MARGIN)',
                             'passed=bool(word_all["mean"] >= WORD_MARGIN)'),
    "R4 words on ASLLVD only": (CHECK, 'passed=bool(word_all["mean"] >= WORD_MARGIN and word_asllvd["mean"] >= WORD_MARGIN)',
                                'passed=bool(word_asllvd["mean"] >= WORD_MARGIN)'),
    "R5 channel limit strict": (CHECK, "all(v <= CHANNEL_RATIO for v in r.values())", "all(v < CHANNEL_RATIO for v in r.values())"),
    "R6 channel b16 only": (CHECK, 'for batching in ("b16", "b1"):', 'for batching in ("b16",):'),
    "R7 channel b1 only": (CHECK, 'for batching in ("b16", "b1"):', 'for batching in ("b1",):'),
    "R8 G4p dropped": (CHECK, 'GUARDED = {"d20": "G3", "asllvd-text-v1": "G4", PLAN_CORPUS: "G4p"}',
                       'GUARDED = {"d20": "G3", "asllvd-text-v1": "G4"}'),
    "R9 G3 dropped": (CHECK, 'GUARDED = {"d20": "G3", "asllvd-text-v1": "G4", PLAN_CORPUS: "G4p"}',
                      'GUARDED = {"asllvd-text-v1": "G4", PLAN_CORPUS: "G4p"}'),
    "R10 padding condition off": (CHECK, 'and h["batch_ratio"] <= BATCH_LIMIT for h in health.values())))',
                                  'and h["batch_ratio"] <= BATCH_LIMIT for h in health.values())) or True)'),
    "R11 padding ratio unchecked": (CHECK, 'passed=bool(finite and all(h["padding_ratio"] <= PADDING_LIMIT\n',
                                    'passed=bool(finite and all(True\n'),
    "R12 non-finite padding passes": (CHECK, "passed=bool(finite and all(", "passed=bool(all("),
    "R13 RIT decides": (CHECK, 'PADDING_SETS = ("d20", "asllvd-text-v1", PLAN_CORPUS)',
                        'PADDING_SETS = ("d20", "asllvd-text-v1", PLAN_CORPUS, "rit-text-r6")'),
    "R14 GO ignores void": (CHECK, 'outcome = "VOID" if void else ("GO" if passed else "STOP")',
                            'outcome = "GO" if passed else "STOP"'),
    "R15 pins unchecked": (CHECK, 'void += [f"pin {name} failed" for name in PINS if pins.get(name) is not True]', "pass"),
    "R16 canary unchecked": (CHECK, '        if not c.get("reproduced"):\n            void.append(f"canary {form} not reproduced ({c})")\n',
                             '        pass\n'),
    "R17 d2 canary unchecked": (CHECK, 'if declared and not (d2c.get("channels_reproduced") is True and d2c.get("top5_reproduced") is True):',
                                "if False:"),
    "R18 plans count unchecked": (CHECK, 'if declared and read.get("plans_clips") != PLANS_VAL:', "if False:"),
    "R19 selection identity unchecked": (CHECK, 'if read.get("selection_sha256") != selection.get("_sha256"):', "if False:"),
    "R20 stored selection trusted": (CHECK, "    if problems or (chosen is None) != (stored is None) or (chosen is not None and (\n",
                                     "    if problems or False and (chosen is None) != (stored is None) or (chosen is not None and (\n"),
    "R21 instrument sanity off": (CHECK, 'if declared and not real_over_blank["bootstrap"][0] > 0:', "if False:"),
    "R22 no healthy is GO": (CHECK, 'return _verdict("STOP", [], reason="no healthy checkpoint (rule 3)"',
                             'return _verdict("GO", [], reason="no healthy checkpoint (rule 3)"'),
    "R23 smoke is a verdict": (CHECK, 'if not smoke and (not selection.get("declared") or (read is not None and not read.get("declared_read"))):',
                               "if False:"),
    "R24 word counts unchecked": (CHECK, "if declared and dict(counts) != K.WORD_COUNTS:", "if False:"),
    "R25 missing channel ignored": (CHECK, "        void += problems\n", "        pass\n"),
    "R26 no checkpoint is STOP": (CHECK, "    if not rows:\n", "    if False:\n"),
    "R32 stored checkpoint bytes trusted": (CHECK, 'chosen["key"] != stored.get("key") or chosen["sha256"] != stored.get("sha256"))):',
                                            'chosen["key"] != stored.get("key"))):'),
    "R27 stored health trusted": (CHECK, 'if H.healthy(r["measures"])["healthy"] != bool(r["health"]["healthy"])]', "if False]"),
    "R28 non-finite candidate passes": (CHECK, 'ratios[k] = a / b if math.isfinite(a) else float("inf")',
                                        "ratios[k] = a / b if math.isfinite(a) else 0."),
    "R29 d2 padding calibration unchecked": (CHECK, "        if not all(isinstance(d2h[k], (int, float)) and math.isfinite(d2h[k]) and d2h[k] <= lim",
                                             "        if False and all(isinstance(d2h[k], (int, float)) and math.isfinite(d2h[k]) and d2h[k] <= lim"),
    "R30 candidate bytes unchecked": (CHECK, 'selection["selected"].get("sha256") != (read.get("candidate") or {}).get("sha256")', "False"),
    "R31 bad d2 error passes": (CHECK, '        if not (math.isfinite(b) and b > 0):\n            problems.append(f"channel {k}: d2 error {b}")\n',
                                '        if False:\n            pass\n'),
    # selection
    "S1 selection ignores health": (CHECK, '        if r["health"]["healthy"]:\n            return r\n', "        return r\n"),
    "S2 selection by step": (CHECK, 'sorted(ok, key=lambda r: (r["val_loss"], r["step"]))', 'sorted(ok, key=lambda r: (r["step"], r["val_loss"]))'),
    "S3 selection keeps nan": (CHECK, 'and math.isfinite(r["val_loss"])]', "]"),
    "S4 selection latest tie": (CHECK, 'sorted(ok, key=lambda r: (r["val_loss"], r["step"]))', 'sorted(ok, key=lambda r: (r["val_loss"], -r["step"]))'),
    # canary
    "C1 canary tolerance 1e-2": (CHECK, "D2_CANARY_RELATIVE = 1e-3", "D2_CANARY_RELATIVE = 1e-2"),
    "C2 canary order ignored": (CHECK, 'top5_reproduced=bool(same_order and identical >= D2_CANARY_TOP5)',
                                'top5_reproduced=bool(identical >= D2_CANARY_TOP5)'),
    "C3 canary top5 ignored": (CHECK, 'top5_reproduced=bool(same_order and identical >= D2_CANARY_TOP5)', "top5_reproduced=True"),
    # health
    "H1 padding limit 1.2": (HEALTH, "PADDING_RATIO_LIMIT = 1.10", "PADDING_RATIO_LIMIT = 1.20"),
    "H2 health strict": (HEALTH, "math.isfinite(v) and v <= limits[k]", "math.isfinite(v) and v < limits[k]"),
    "H3 health nan passes": (HEALTH, "math.isfinite(v) and v <= limits[k]", "not v > limits[k]"),
    "H4 health sample includes val words": (HEALTH, '("asllvd-text-v1", "train", 16)', '("asllvd-text-v1", "val", 16)'),
    "H6 NaN hides behind a maximum": (HEALTH, '    return float("inf") if not all(math.isfinite(v) for v in values) else max(values)',
                                      "    return max(values)"),
    "H7 NaN ratio passes": (HEALTH, "    return a / b if math.isfinite(a) and math.isfinite(b) and b > 0 else float(\"inf\")",
                            "    return a / b if b else float(\"inf\")"),
    "H5 health sample unseeded order": (HEALTH, "out += [rows[i] for i in sorted(rng.choice(len(rows), n, replace=False))]",
                                        "out += rows[-n:]"),
    # the guards
    "G1 forward applies the update anyway": (RVQ, "            if self.defer_codebook_update:\n", "            if False:\n"),
    "G2 discard applies": (RVQ, '        """Drop the update a deferred training forward kept (a skipped step writes nothing into the codebooks)."""\n        self.pending_codebook_update = None\n',
                           '        """Drop the update a deferred training forward kept (a skipped step writes nothing into the codebooks)."""\n        self.apply_pending_codebook_update()\n'),
    "G3 cap ignored": (RVQ, "            keep = torch.isfinite(norms) & (norms <= cap.to(norms.dtype)[:, None])",
                       "            keep = torch.isfinite(norms) | (norms <= cap.to(norms.dtype)[:, None])"),
    "G4 cap allows non-finite": (RVQ, "            keep = torch.isfinite(norms) & (norms <= cap.to(norms.dtype)[:, None])",
                                 "            keep = norms <= cap.to(norms.dtype)[:, None]"),
    "G5 refused values still summed": (RVQ, "                x = torch.where(keep[..., None], x, torch.zeros_like(x))\n", "                pass\n"),
    "G6 reseed from refused": (RVQ, "                    pool = x[k][keep[k]]\n", "                    pool = inputs[q][k][rows]\n"),
    "G7 commitment guard off": (TRAIN, "                        skip = True\n                        skipped_commitment += 1\n",
                                "                        skipped_commitment += 1\n"),
    "G8 commitment pooled over stages": (TRAIN, "                    history = commitments[used]\n", "                    history = commitments[0]\n"),
    "G9 skipped step applies the update": (TRAIN, "                elif args.defer_codebook_updates:\n                    model.discard_pending_codebook_update()\n",
                                           "                elif args.defer_codebook_updates:\n                    model.apply_pending_codebook_update()\n"),
    "G10 skipped step steps the optimizer": (TRAIN, "                if not skip:\n                    optimizer.step()\n",
                                             "                optimizer.step()\n                if not skip:\n"),
    "G11 cap never applied": (TRAIN, "                        if args.codebook_write_cap > 0:        # per part", "                        if False:"),
    "G14 skipped non-finite step crashes": (TRAIN, 'if not math.isfinite(entry["loss"]) and not entry.get("skipped"):',
                                            'if not math.isfinite(entry["loss"]):'),
    "G15 lock-in monitor off": (TRAIN, "                    if len(outcomes[used]) >= 100 and sum(outcomes[used]) > len(outcomes[used]) / 2:",
                                "                    if False:"),
    "G16 grad guard keeps the update": (TRAIN, "                elif args.defer_codebook_updates:\n                    model.discard_pending_codebook_update()\n                    skipped_entry = True\n",
                                        "                elif args.defer_codebook_updates:\n                    model.apply_pending_codebook_update()\n                    skipped_entry = True\n"),
    "G12 guards without deferral allowed": (TRAIN, "    if guards and not args.defer_codebook_updates:", "    if False:"),
    "G13 defer flag not set on the model": (TRAIN, "        model.defer_codebook_update = True\n", "        pass\n"),
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only")
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    results = {}
    for name, (path, old, new) in MUTANTS.items():
        if args.only and not name.startswith(args.only):
            continue
        f = ROOT / path
        original = f.read_text()
        if original.count(old) != 1:
            results[name] = f"NOT APPLIED ({original.count(old)} matches)"
            print(name, results[name], flush=True)
            continue
        tests = GUARD_TESTS if path in (RVQ, TRAIN) or name.startswith("G") else RULE_TESTS
        try:
            f.write_text(original.replace(old, new))
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-W", "error", "-p", "no:cacheprovider", *tests],
                               cwd=ROOT, capture_output=True, text=True)
            results[name] = "killed" if r.returncode != 0 else "SURVIVED"
        finally:
            f.write_text(original)
        print(name, results[name], flush=True)
    survived = [k for k, v in results.items() if v != "killed"]
    summary = dict(mutants=len(results), killed=sum(v == "killed" for v in results.values()), survived=survived, results=results)
    print(json.dumps(summary, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    return 1 if survived else 0


if __name__ == "__main__":
    raise SystemExit(main())
