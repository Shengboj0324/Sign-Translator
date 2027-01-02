"""Clean retrain stage 2b, checkpoints C1 and C2 (reports/clean_retrain_stage2b_rule.md): stage 2's checks
(``clean_prior_s2_checks.py``: the pinned 60 words, free-run top-5 against a threshold; leg 1's training health) with
stage 2b's pinned file (``reports/clean_retrain_s2b_c1c2_words.json``: the same 60 words, thresholds from stage 2's
formula read under the leg rule) and one more requirement on a word check: the exposure read carries the leg-rule
sidecar (``clean_prior_s2b_exposure.py``) with the rule id ``v2-leg-rule-v1``, the exposure payload's SHA-256, recogniser
v2, and the module's SHA-256 of this code, equal to the one the pinned thresholds were read with (without it the check
exits 1: a setup error, never a stop). Exit 0 on a pass, 3 on a stop."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
WORDS = ROOT / "reports" / "clean_retrain_s2b_c1c2_words.json"
S2_WORDS = ROOT / "reports" / "clean_retrain_s2_c1c2_words.json"
MODULE = ROOT / "signtranslator" / "eval" / "v2_leg_rule.py"


def pinned() -> dict:
    """Stage 2b's pinned file; its word list must be stage 2's, word for word."""
    p = json.loads(WORDS.read_text())
    if [w["label"] for w in p["words"]] != [w["label"] for w in json.loads(S2_WORDS.read_text())["words"]]:
        raise SystemExit("stage 2b's word list is not stage 2's")
    return p


def leg_rule_ok(sidecar: dict | None, exposure_key: str, payload: bytes, pinned_file: dict) -> bool:
    """The sidecar names this exposure read (key and payload SHA-256), recogniser v2, the rule id, and the module SHA-256
    of this code, which must also be the module the pinned thresholds' L11c reads were made with."""
    from signtranslator.eval import v2_leg_rule as L
    module = hashlib.sha256(MODULE.read_bytes()).hexdigest()
    reference = {s["leg_rule"]["module_sha256"] for s in pinned_file["source"].values()}
    report = json.loads(payload)
    return bool(sidecar) and sidecar.get("rule_id") == L.RULE_ID and sidecar.get("exposure_key") == exposure_key \
        and sidecar.get("exposure_sha256") == hashlib.sha256(payload).hexdigest() \
        and report.get("recognizer_run") == L.RECOGNISER_RUN == sidecar.get("exposure_recognizer_run") \
        and sidecar.get("module_sha256") == module and reference == {module}


def main(argv=None) -> int:
    import clean_prior_s2_checks as C
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("words"); w.add_argument("--exposure", required=True); w.add_argument("--check", choices=("c1", "c2"), required=True)
    h = sub.add_parser("health"); h.add_argument("--run", required=True); h.add_argument("--upto", type=int, default=20000)
    for p in (w, h):
        p.add_argument("--output-key", required=True)
    a = ap.parse_args(argv)
    from signtranslator.data.text_motion_dataset import R2Store
    import clean_prior_s2b_exposure as X
    store = R2Store(os.environ)
    if store.exists(a.output_key):
        raise SystemExit(f"{a.output_key} exists (write-once)")
    if a.cmd == "words":
        side = json.loads(store.get(X.sidecar_key(a.exposure))) if store.exists(X.sidecar_key(a.exposure)) else None
        payload, pin = store.get(a.exposure), pinned()
        if not leg_rule_ok(side, a.exposure, payload, pin):
            raise SystemExit(f"{a.exposure} was not read under the leg rule (no valid sidecar): a setup error, not a stop")
        out = dict(C.word_check(json.loads(payload), a.check, pin), leg_rule=side)
    else:
        key = f"training-runs/{a.run}/log/step-{a.upto:08d}.json"
        entries = [e for e in json.loads(store.get(key)) if e["step"] <= a.upto]
        out = dict(C.health(entries), log_key=key)
    store.put(a.output_key, json.dumps(out, indent=1, sort_keys=True).encode())
    print(json.dumps(out), flush=True)
    return 0 if out["passes"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
