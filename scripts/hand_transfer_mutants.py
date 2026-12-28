"""Mutation check for the hand-transfer fix and the adoption decision: every mutant must make a test fail.

    hand_transfer_mutants.py        (runs tests/test_hand_transfer.py and tests/test_hand_transfer_test.py per mutant)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIX = "signtranslator/hand_transfer/compensation.py"
TEST = "scripts/hand_transfer_test.py"
MUTANTS = {
    "M1 left mirror removed": (FIX, '_MIRROR_Z = np.array([1., 1., -1.])', '_MIRROR_Z = np.array([1., 1., 1.])'),
    "M2 intercept penalised": (FIX, "    reg[-1, -1] = 0.\n", ""),
    "M3 arch never moves": (FIX, "want = np.where((ring > 0)[:, None], reach, cur)", "want = cur"),
    "M4 contact test inverted": (FIX, "mask = dist / l09 < contact", "mask = dist / l09 > contact"),
    "M5 thumb aims at the wrong point": (FIX, "aim(i, vec, targets[k + 1])", "aim(i, vec, targets[k])"),
    "M6 locals of changed children skipped": (FIX, "affected = set(changed) | {c for c, p in enumerate(parents) if p in changed}",
                                              "affected = set(changed)"),
    "M7 T1 uses the mean": (TEST, 't1["passed"] = t1["lower"] is not None and t1["lower"] >= b["t1_lower"]',
                            't1["passed"] = t1["mean"] is not None and t1["mean"] >= b["t1_lower"]'),
    "M8 T2 bound sign": (TEST, 't2["bound"] = -b["t2_fraction"] * t2["mean_rate_today"]',
                         't2["bound"] = b["t2_fraction"] * t2["mean_rate_today"]'),
    "M9 Holm without step-down": (TEST, "if going and p <= alpha / (m - i):", "if going and p <= alpha:"),
    "M10 V2 condition inverted": (TEST, 'v2["passed"] = v2["upper"] is None or v2["upper"] >= b["v2_harm"]',
                                  'v2["passed"] = v2["upper"] is None or v2["upper"] < b["v2_harm"]'),
    "M11 adoption ignores V2": (TEST, 'and out["V2"]["passed"] is not False)', ')'),
    "M12 ratios outside the digest": (TEST, '"reports/hand_transfer_palm_model.json", "reports/hand_transfer_bone_ratios.json",',
                                      '"reports/hand_transfer_palm_model.json",'),
    "M13 harm threshold sign": (TEST, "t3_harm=-0.05", "t3_harm=0.05"),
    "H4 thumb chain ignores the bone ratios": (FIX, "length = ratio[(pts[k], pts[k + 1])] * l09", "length = 0.3 * l09"),
    "N5 T2 on the mean": (TEST, 't2["passed"] = t2["upper"] is not None and t2["upper"] <= t2["bound"]',
                         't2["passed"] = t2["mean"] is not None and t2["mean"] <= t2["bound"]'),
    "N12 wrapper v4 on one hand only": ("scripts/render_avatar_ht.py", '    for side in ("Right", "Left"):', '    for side in ("Right",):'),
    "N15 manifest count unchecked": (TEST, 'if manifest.get("videos") != len(rows) or set(manifest.get("files", {})) != {r["name"] for r in rows}:',
                                     'if False:'),
    "N16 presence threshold 0.80": (TEST, "min_presence=0.85)", "min_presence=0.80)"),
    "N17 Holm at alpha 0.05": (TEST, 'rejected = holm(pvals, b["alpha"])', 'rejected = holm(pvals, 0.05)'),
    "M15 avatar digest unchecked": (TEST, "    if rc_translate.avatar_code_digest() != AVATAR_CODE_DIGEST:", "    if False:"),
    "M14 off is not identity": (None, None, None),
}


def main() -> int:
    results = {}
    for name, (path, old, new) in MUTANTS.items():
        if path is None:
            path, old, new = "scripts/render_avatar_ht.py", '    if mode == "off":\n        return retargeted\n', '    if mode == "off":\n        from copy import copy\n        return copy(retargeted)\n'
        f = ROOT / path
        original = f.read_text()
        if original.count(old) != 1:
            results[name] = "NOT APPLIED"
            continue
        f.write_text(original.replace(old, new))
        try:
            r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-W", "error", "tests/test_hand_transfer.py",
                                "tests/test_hand_transfer_test.py"], cwd=ROOT, capture_output=True, text=True)
            results[name] = "killed" if r.returncode != 0 else "SURVIVED"
        finally:
            f.write_text(original)
        print(name, results[name], flush=True)
    print(sum(v == "killed" for v in results.values()), "of", len(results), "killed")
    return 0 if all(v == "killed" for v in results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
