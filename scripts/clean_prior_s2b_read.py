"""Clean retrain stage 2b's read of the fresh P0 (seed 1) against W14b (reports/clean_retrain_stage2b_rule.md).

Stage 2's read (``clean_prior_s2_read.py``, declared 2027-01-02 05:25 UTC, not edited) with stage 2b's values, and
every phase run under recogniser v2's leg rule (``signtranslator/eval/v2_leg_rule.py``, ``v2-leg-rule-v1``). The rule
changes what v2 reads and nothing else: G2 (sentence spotting, in ``timed_vocab_read.read_subsets``) and W1 (word
top-5, in the words phase) for **both** arms, C and W. Back-translator v1 (P, A, G1, G3), the wrists (WA), the copy
features (W2) and the face/blink activity (N) read the unmodified states, as in stage 2.

Stage 2b's values (``configure``): the rule file, the R2 prefix ``round20/clean-prior-s2b``, C = leg 2 of
``tokens-rvq-clean-s2b-p0-f12`` at step 21000 initialised from ``tokens-rvq-clean-s2b-p0-l11c`` step 20000, both legs
trained with seed 1 (checked in their run.json), fresh draws (S 341-364, W read 365-380), and the code files of the
digest (stage 2's plus this script, the leg-rule module and stage 2b's rule). Every output records ``leg_rule``; the
verdict's pins require it on every words and sentences output.

Phases and arguments are stage 2's: ``entries``, ``references --arm``, ``words --arm``, ``sentences --draw``,
``verdict``."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "scripts" / "transitions"), str(ROOT / "scripts" / "wrist_comp")]

SEED = 1
L1_RUN = "tokens-rvq-clean-s2b-p0-l11c"
C_RUN = "tokens-rvq-clean-s2b-p0-f12"
VALUES = dict(
    PROBE="clean-prior-s2b-read",
    RULE=ROOT / "reports" / "clean_retrain_stage2b_rule.md",
    PREFIX="acquisition/2026-10-17-v1/youtube-asl-v1/round20/clean-prior-s2b",
    S_DRAWS=tuple(range(341, 365)),
    W_DRAWS=tuple(range(365, 381)),
    C_RUN=C_RUN,
    C_KEY=f"training-runs/{C_RUN}/checkpoints/step-00021000.pt",
    L1_INIT=f"training-runs/{L1_RUN}/checkpoints/step-00020000.pt",
)
EXTRA_CODE = ("scripts/clean_prior_s2b_read.py", "signtranslator/eval/v2_leg_rule.py", "reports/clean_retrain_stage2b_rule.md")
_saved: dict = {}


def seeds_ok(store) -> dict:
    """Both legs of C ran with seed 1 (stage 2b's fresh leg 1 and the leg 2 from it)."""
    import json
    out = {}
    for name, run in (("leg1_seed_1", L1_RUN), ("leg2_seed_1", C_RUN)):
        args = (json.loads(store.get(f"training-runs/{run}/run.json")).get("args") or {})
        out[name] = args.get("seed") == SEED
    return out


PATCHED = ("c_run_checks", "provenance", "pin_checks", "CODE_FILES")


def configure():
    """Point stage 2's read module at stage 2b's values (idempotent) and return it; ``unconfigure`` restores stage 2's."""
    import clean_prior_s2_read as R
    from signtranslator.eval import v2_leg_rule as L
    if _saved:
        return R
    for name in tuple(VALUES) + PATCHED:
        if not hasattr(R, name):
            raise AttributeError(f"clean_prior_s2_read has no {name}: stage 2b's overrides are stale")
    _saved.update({name: getattr(R, name) for name in tuple(VALUES) + PATCHED})
    for name, value in VALUES.items():
        setattr(R, name, value)
    R.CODE_FILES = tuple(R.CODE_FILES) + EXTRA_CODE
    s2_checks, s2_provenance, s2_pins = R.c_run_checks, R.provenance, R.pin_checks

    def c_run_checks(store, key):
        out = dict(s2_checks(store, key), **seeds_ok(store))
        out["passes"] = all(v for k, v in out.items() if k != "passes")
        return out

    def provenance(args):
        return dict(s2_provenance(args), leg_rule=L.RULE_ID if L.active() else None)

    def pin_checks(ent, shards, refs, word_meta, *, smoke):
        out = s2_pins(ent, shards, refs, word_meta, smoke=smoke)
        v2_outputs = list(shards) + [m for a in R.ARMS for m in word_meta[a]]
        out["leg_rule"] = bool(v2_outputs) and all(o.get("leg_rule") == L.RULE_ID for o in v2_outputs)
        return out
    R.c_run_checks, R.provenance, R.pin_checks = c_run_checks, provenance, pin_checks
    return R


def unconfigure():
    """Restore stage 2's values in the read module (tests)."""
    import clean_prior_s2_read as R
    for name, value in _saved.items():
        setattr(R, name, value)
    _saved.clear()


def main(argv=None) -> int:
    from signtranslator.eval import v2_leg_rule as L
    R = configure()
    with L.leg_rule_v2():
        return R.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
