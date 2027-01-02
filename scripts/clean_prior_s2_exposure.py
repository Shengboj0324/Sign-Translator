"""Clean retrain stage 2's C1/C2 exposure read (reports/clean_retrain_stage2_rule.md section 7): ``exposure_diagnostic.py``
unchanged, with decoder gains given explicitly (``--gains CHANNEL=G,...``: T-c′'s refitted gains,
configs/clean_s2/refits_v1.json) instead of the tokenizer's accepted gains (T-c′ has no accepted-gains file by design).
``exposure_diagnostic.py`` itself is not edited: other reads pin it as sampling code."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def parse_gains(text: str) -> dict:
    out = {k: float(v) for k, v in (x.split("=", 1) for x in text.split(","))}
    if set(out) - {"body", "left_hand", "right_hand"}:
        raise SystemExit("gains name body, left_hand and right_hand only")
    return out


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--gains" not in argv:
        raise SystemExit("--gains CHANNEL=G,... is required")
    k = argv.index("--gains")
    gains = parse_gains(argv[k + 1])
    rest = argv[:k] + argv[k + 2:]
    import evaluate_text_to_motion as E
    E.accepted_decoder_gains = lambda store, key: dict(gains)        # noqa: E731 (exposure_diagnostic imports it at call time)
    import exposure_diagnostic as X
    return X.main(rest)


if __name__ == "__main__":
    raise SystemExit(main())
