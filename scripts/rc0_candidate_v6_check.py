"""RC0 candidate v6 (``configs/rc0/candidate_v6.json``: candidate v5 with FL0.1, the left-margin freeze): its configuration and code pins.

    python scripts/rc0_candidate_v6_check.py config                 write configs/rc0/candidate_v6.json from candidate v5 (+ FL0.1)
    python scripts/rc0_candidate_v6_check.py pins                   write configs/rc0/candidate_v6_code_pins.json (each file's SHA-256 here)
    python scripts/rc0_candidate_v6_check.py shas                   the canonical SHA-256 of the configuration and the pins file's SHA-256
    python scripts/rc0_candidate_v6_check.py switch                 candidate v6's switch read from R2 as rc_translate reads it (no score)
    python scripts/rc0_candidate_v6_check.py ledger                 the wrist-drift ledger with FL0.1's row (reports/wrist_drift_ledger_v6.json)

The pins carry no commit (a commit cannot name its own hash, review N6): they are the files' bytes, and ``WF_CODE_PINS_SHA256`` pins the
list; they are rewritten only if a pinned file changes. The verdict's and the rule's SHA-256s are pinned only once each exists.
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


DECLARING_COMMIT = "876d6f2"                     # the read's redeclaring commit: its bundle composed every stage-B draw
LEDGER_V5 = ("reports/wrist_drift_ledger_v5.json", None)
FL_LEVER = "FL0.1 (left-margin freeze, tau 0.1)"


def ledger_with_fl(v5_ledger: dict, verdict_raw: bytes) -> dict:
    """The wrist-drift ledger of candidate v5 with FL0.1's row: its change per raw reading is the stage-B verdict's FL0.1 - R+P+L wrist
    difference on dm70-fresh-v1-test (that read's own 2,000 captions, 15 draws), as every other row is its own read's arm - base; the
    latest level is FL0.1's DM70-test level (the ledger takes the adopted arm's level on its own read's set). ``verdict_raw`` must be
    ``WF_VERDICT_SHA256``'s bytes."""
    import copy
    import scripts.rc_translate as rc
    if not rc.WF_VERDICT_SHA256 or hashlib.sha256(verdict_raw).hexdigest() != rc.WF_VERDICT_SHA256:
        raise SystemExit("the stage-B verdict is not pinned (WF_VERDICT_SHA256) or these are not its bytes")
    v = json.loads(verdict_raw)
    if v.get("adopted") is not True or v.get("void") is not False:
        raise SystemExit("the stage-B verdict did not adopt FL0.1")
    raw = v["figures"]["wrist"]["raw"]
    sides = ("pooled", "left", "right")
    out = copy.deepcopy(v5_ledger)
    change = {s: round(raw[s]["difference"], 6) for s in sides}
    cumulative = {s: round(out["cumulative"][s] + change[s], 6) for s in sides}
    level = {s: round(raw[s]["arm_level"], 6) for s in sides}
    out["rows"].append(dict(lever=FL_LEVER, verdict=rc.WF_VERDICT_SHA256, decision=list(rc.WF_DECISION), change=change, cumulative=cumulative,
                            arm_level=level, base_level={s: round(raw[s]["base_level"], 6) for s in sides}, set="dm70-fresh-v1-test",
                            guard_passed=bool(v["checks"]["wrist_guard"]), aim_passed=bool(v["checks"]["wrist_aim_left"] and v["checks"]["wrist_aim_pooled"]),
                            note="the stage-B verdict's FL0.1 - R+P+L on dm70-fresh-v1-test (2,000 captions, 230 episodes, 15 draws); the "
                                 "wrist aim (upper bounds below -delta on pooled and left) and the project-wide guard decided"))
    import wrist_guard_history as H
    sp = out["span"]
    sp3 = {s: list(H.span()["3hz"][s]) for s in sides}

    def outside_of(lv, bounds):
        return {s: round(max(0., lv[s] - bounds[s][1], bounds[s][0] - lv[s]), 6) for s in sides}

    outside = outside_of(level, sp)
    hz3 = v["figures"]["wrist"]["3hz"]
    level3 = {s: round(hz3[s]["arm_level"], 6) for s in sides}
    outside3 = outside_of(level3, sp3)
    v5_same = {s: round(raw[s]["base_level"], 6) for s in sides}
    v5_prev = dict(v5_ledger["latest_level"])
    projected = {s: round(v5_prev[s] + change[s], 6) for s in sides}
    out.update(cumulative=cumulative, latest_level=level, outside_span=outside,
               latest_level_3hz=level3, span_3hz=sp3, outside_span_3hz=outside3,
               v5_on_same_set=dict(set="dm70-fresh-v1-test", level=v5_same, outside_span=outside_of(v5_same, sp),
                                   note="RC0 v5 was already inside the real-signer span on this set, before FL0.1"),
               projected_on_v5_set=dict(set="v5's own read's sentences (OpenASL, the L-confirm read)", v5_level=v5_prev, level=projected,
                                        outside_span=outside_of(projected, sp),
                                        note="v5's level there plus FL0.1's change on dm70-fresh-v1-test: an extrapolation, not a reading"),
               release_bar=dict(out["release_bar"], met=all(x == 0 for x in list(outside.values()) + list(outside3.values())),
                                readings="raw and 3 Hz, pooled, left and right",
                                set="dm70-fresh-v1-test (DailyMoth news; a SEEN host: the release bar is defined on unseen signers)",
                                caution="met reflects the change of measurement set (OpenASL to DailyMoth news), not FL0.1 alone: v5 was "
                                        "already inside on this set; on v5's OpenASL levels the same change leaves pooled about 1.557, "
                                        "above the span's top 1.546"),
               caveat=out["caveat"] + "; the latest level is FL0.1's on dm70-fresh-v1-test, the earlier levels were each read's own set "
                                      "(OpenASL for v5's); on dm70-fresh-v1-test RC0 v5 itself read 1.486 / 1.532 / 1.440, already inside")
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("config")
    sub.add_parser("pins")
    sub.add_parser("shas")
    sw = sub.add_parser("switch")
    sw.add_argument("--output", type=Path, default=ROOT / "reports" / "rc0_candidate_v6_switch.json")
    sw.add_argument("--work-dir", type=Path, default=Path.home() / ".cache/sign-translator/rc")
    lg = sub.add_parser("ledger")
    lg.add_argument("--output", type=Path, default=ROOT / "reports" / "wrist_drift_ledger_v6.json")
    args = p.parse_args(argv)
    import scripts.rc_translate as rc
    if args.command == "switch":
        if args.output.exists():
            raise SystemExit(f"{args.output} exists (write-once)")
        config, _ = rc.load_config(rc.CANDIDATE_V6, allow_candidate=True)
        sw_ = rc.wfreeze_switch(rc.open_store("r2", args.work_dir), config, "r2")
        report = dict(kind="rc0-candidate-v6-switch", on=sw_["on"], reason=sw_["reason"], config_sha256=rc.canonical_sha256(config),
                      rc0=str(Path(rc.CONFIG_ALIASES[rc.RC0_ALIAS]).relative_to(ROOT)), wf_verdict_sha256_pinned=rc.WF_VERDICT_SHA256,
                      wf_rule_sha256_pinned=rc.WF_RULE_SHA256, code_pins_sha256=rc.WF_CODE_PINS_SHA256, code_misses=rc.wfreeze_code_misses(),
                      chain=[dict(key=x["key"], sha256=x["sha256"], on=x["on"]) for x in rc.switch_chain(sw_)])
        from tok_probes import write_report_once
        write_report_once(args.output, report)
        print(json.dumps(dict(on=report["on"], rc0=report["rc0"], chain=[(x["key"].split("/")[-2], x["on"]) for x in report["chain"]])))
        return 0 if report["on"] else 1
    if args.command == "ledger":
        if args.output.exists():
            raise SystemExit(f"{args.output} exists (write-once)")
        import asllrp_gloss_corpus as agc
        out = ledger_with_fl(json.loads((ROOT / LEDGER_V5[0]).read_text()), agc._store("r2").get(rc.WF_VERDICT_KEY))
        args.output.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        print(json.dumps(dict(latest=out["latest_level"], outside=out["outside_span"], met=out["release_bar"]["met"])))
        return 0
    if args.command == "config":
        Path(rc.CANDIDATE_V6).write_text(json.dumps(v6_config(), indent=1) + "\n")
    elif args.command == "pins":
        body = dict(kind="rc0-candidate-v6-code-pins",
                    files={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in WF_CODE_FILES})
        Path(rc.WF_CODE_PINS).write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
    print(json.dumps(dict(config_sha256=rc.canonical_sha256(json.loads(Path(rc.CANDIDATE_V6).read_text())) if Path(rc.CANDIDATE_V6).exists() else None,
                          pins_sha256=hashlib.sha256(Path(rc.WF_CODE_PINS).read_bytes()).hexdigest() if Path(rc.WF_CODE_PINS).exists() else None)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
