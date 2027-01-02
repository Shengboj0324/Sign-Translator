"""Clean retrain stage 2b's C1/C2 exposure read (reports/clean_retrain_stage2b_rule.md): stage 2's wrapper
(``clean_prior_s2_exposure.py``: ``exposure_diagnostic.py`` unchanged, decoder gains given explicitly) run under
recogniser v2's leg rule (``signtranslator/eval/v2_leg_rule.py``, ``v2-leg-rule-v1``): every form the exposure read
scores, the real clips included, is read by v2 with the four leg elements at their neutral value.

After the read, a sidecar ``<output-key>.leg-rule.json`` records the rule id, the module's SHA-256, the exposure
payload's SHA-256 and its recogniser run; the stage-2b checks refuse an exposure read without a matching sidecar."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

MODULE = ROOT / "signtranslator" / "eval" / "v2_leg_rule.py"


def sidecar_key(output_key: str) -> str:
    return f"{output_key}.leg-rule.json"


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--output-key" not in argv:
        raise SystemExit("--output-key is required")
    out_key = argv[argv.index("--output-key") + 1]
    import clean_prior_s2_exposure as X2
    from signtranslator.eval import v2_leg_rule as L
    with L.leg_rule_v2():
        status = X2.main(argv)
    if status == 0:
        from signtranslator.data.text_motion_dataset import R2Store
        store = R2Store(os.environ)
        payload = store.get(out_key)
        record = dict(rule_id=L.RULE_ID, elements=list(L.LEG_ELEMENTS), recogniser=L.RECOGNISER_RUN,
                      module_sha256=hashlib.sha256(MODULE.read_bytes()).hexdigest(), exposure_key=out_key,
                      exposure_sha256=hashlib.sha256(payload).hexdigest(),
                      exposure_recognizer_run=json.loads(payload).get("recognizer_run"))
        store.put(sidecar_key(out_key), json.dumps(record, indent=1, sort_keys=True).encode())
    return status


if __name__ == "__main__":
    raise SystemExit(main())
