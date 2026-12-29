"""RC0 candidate v6 (``configs/rc0/candidate_v6.json``: candidate v5 with FL0.1, the left-margin freeze): its configuration and code pins.

    python scripts/rc0_candidate_v6_check.py config                 write configs/rc0/candidate_v6.json from candidate v5 (+ FL0.1)
    python scripts/rc0_candidate_v6_check.py pins --commit C        write configs/rc0/candidate_v6_code_pins.json (each file's SHA-256 here)
    python scripts/rc0_candidate_v6_check.py shas                   the canonical SHA-256 of the configuration and the pins file's SHA-256

At the wrist freeze read's declaring commit the pins are rewritten with that commit and both SHA-256s pinned in ``rc_translate``
(``CANDIDATE_V6_CONFIG_SHA256``, ``WF_CODE_PINS_SHA256``); the verdict's and the rule's SHA-256s are pinned only once each exists.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

#: the files FL0.1's composition runs beyond what candidate v5's plan path pins: the freeze, the engine, and what they call
WF_CODE_FILES = ("signtranslator/generation/wrist_composition.py", "scripts/wrist_comp/engine.py", "signtranslator/data/keypoints2d.py",
                 "signtranslator/generation/canonical_skeleton.py", "signtranslator/generation/compositional.py", "scripts/round15_stage2.py",
                 "scripts/round20_lib.py", "signtranslator/generation/composition_v2.py")


def v6_config() -> dict:
    import scripts.rc_translate as rc
    v5 = json.loads(Path(rc.CANDIDATE_V5).read_text())
    c = dict(v5)
    c["name"] = rc.CANDIDATE_V6_NAME
    c["description"] = ("RC0 candidate v6: RC0 candidate v5 (configs/rc0/candidate_v5.json, every field unchanged) with FL0.1, the left-margin "
                        "freeze, in the composition: in each word clip's margin-0.1 window the left (non-dominant) arm chain and fingers are held "
                        "at the pose of the outermost margin frame within 0.1 shoulder widths of the sign's own first/last left-wrist position "
                        "(signtranslator/generation/wrist_composition.freeze_margin_clip, scripts/wrist_comp/engine.compose_variant with "
                        "{'freeze': {'left': 0.1}}), on exactly R+P+L's words, plan and frames. Switched on only when the wrist freeze read's "
                        "stage-B verdict (its SHA-256 pinned in code as WF_VERDICT_SHA256) adopts it and candidate v5's four verdicts stand; "
                        "--config rc0-candidate-v6 otherwise runs candidate v5 (then its chain), visibly. Opt-in: rc0 names candidate v5.")
    c["sources"] = list(v5["sources"]) + [
        "reports/wrist_freeze_rule.md: the wrist freeze read (two stages) decides whether FL0.1 joins candidate v5",
        "reports/wrist_composition_research.md: the decomposition, the second development set and the choice of FL0.1"]
    c["wrist_freeze"] = dict(rule=rc.WF_RULE_NAME, module=rc.WF_MODULE, engine=rc.WF_ENGINE, variant=rc.WF_VARIANT,
                             base_candidate=dict(name=rc.CANDIDATE_V5_NAME, sha256=rc.CANDIDATE_V5_CONFIG_SHA256),
                             verdict=dict(key=rc.WF_VERDICT_KEY, kind=rc.WF_VERDICT_KIND, decision=list(rc.WF_DECISION)))
    return c


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("config")
    pins = sub.add_parser("pins")
    pins.add_argument("--commit", required=True)
    sub.add_parser("shas")
    args = p.parse_args(argv)
    import scripts.rc_translate as rc
    if args.command == "config":
        Path(rc.CANDIDATE_V6).write_text(json.dumps(v6_config(), indent=1) + "\n")
    elif args.command == "pins":
        body = dict(kind="rc0-candidate-v6-code-pins", commit=args.commit,
                    files={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in WF_CODE_FILES})
        Path(rc.WF_CODE_PINS).write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
    print(json.dumps(dict(config_sha256=rc.canonical_sha256(json.loads(Path(rc.CANDIDATE_V6).read_text())) if Path(rc.CANDIDATE_V6).exists() else None,
                          pins_sha256=hashlib.sha256(Path(rc.WF_CODE_PINS).read_bytes()).hexdigest() if Path(rc.WF_CODE_PINS).exists() else None)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
