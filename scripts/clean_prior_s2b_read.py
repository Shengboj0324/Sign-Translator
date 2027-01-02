"""Clean retrain stage 2b's read of the fresh P0 (seed 1) against W14b (reports/clean_retrain_stage2b_rule.md).

Stage 2's read (``clean_prior_s2_read.py``, declared 2027-01-02 05:25 UTC, not edited) with stage 2b's values, and
every phase run under recogniser v2's leg rule (``signtranslator/eval/v2_leg_rule.py``, ``v2-leg-rule-v1``). The rule
changes what v2 reads and nothing else: G2 (sentence spotting, in ``timed_vocab_read.read_subsets``) and W1 (word
top-5, in the words phase) for **both** arms, C and W. Back-translator v1 (P, A, G1, G3), the wrists (WA), the copy
features (W2) and the face/blink activity (N) read the unmodified states, as in stage 2.

Stage 2b's values (``configure``): the rule file, the R2 prefix ``round20/clean-prior-s2b``, C = leg 2 of
``tokens-rvq-clean-s2b-p0-f12`` at step 21000 initialised from ``tokens-rvq-clean-s2b-p0-l11c`` step 20000, both legs
trained with seed 1 (checked in their run.json), fresh draws (K = 32: S 341-372, W read 373-388), and the code files of the
digest (stage 2's plus this script, the leg-rule module and stage 2b's rule). Every output records ``leg_rule``; the
verdict's pins require it on every words and sentences output.

**G2's metric (the development read, reports/clean_retrain_s2b_devread.json):** own-word recall minus next-caption
recall, C − W. The next caption of caption i is the next one, cyclically in S's order, among the **G2 captions** (non-empty
selection and at least one v2 label), as the development read defined it. The sentences phase patches
``timed_vocab_read.stratum_maps`` to return that map for the recogniser (its derangement for v1 is stage 2's, unchanged)
and records ``g2_next`` in its output; the verdict replaces each arm's ``recall`` with own − next before stage 2's
``sentence_conditions`` (so G2's bounds, masks and limits are stage 2's), and its pins require ``g2_next`` on every
sentences output.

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
    S_DRAWS=tuple(range(341, 373)),          # K = 32 (the rule, section 8b: the coordinator chose 32)
    W_DRAWS=tuple(range(373, 389)),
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


PATCHED = ("c_run_checks", "provenance", "pin_checks", "CODE_FILES", "sentence_conditions")
G2_NEXT = "g2-captions-cyclic-v1"
_next_active: list = []          # while the sentences phase runs: [(map SHA-256, G2 caption count)]
_expected_map: list = []         # the verdict phase's recomputed (map SHA-256, G2 caption count)


def map_record(nxt: list[int], eligible_count: int) -> tuple[str, int]:
    import hashlib
    import json
    return hashlib.sha256(json.dumps(list(nxt)).encode()).hexdigest(), int(eligible_count)


def g2_captions(sentences: list[dict], labels) -> list[int]:
    """Indices of the G2 captions: a non-empty selection and at least one recogniser-v2 label in the text."""
    import sentence_word_spotting as sws
    labels = set(labels)
    return [i for i, x in enumerate(sentences) if not x["empty"] and sws.sentence_labels(x["text"], labels)]


def next_map(n: int, eligible: list[int]) -> list[int]:
    """Each G2 caption's next G2 caption (cyclic, in order); any other index maps to itself (its own recall is None)."""
    out = list(range(n))
    for j, i in enumerate(eligible):
        out[i] = eligible[(j + 1) % len(eligible)]
    return out


def own_minus_next(shards: list[dict]) -> list[dict]:
    """A copy of the sentences shards whose arms' ``recall`` is own − next-caption recall (None if either is None)."""
    import copy
    out = copy.deepcopy(shards)
    for sh in out:
        for r in sh["rows"]:
            for a in ("C", "W"):
                x = r.get(a)
                if x is not None:
                    own, other = x.get("recall"), x.get("recall_mismatched")
                    x["recall_own"] = own
                    x["recall"] = None if own is None or other is None else own - other
    return out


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
        rec = _next_active[0] if _next_active else (None, None)
        return dict(s2_provenance(args), leg_rule=L.RULE_ID if L.active() else None,
                    g2_next=G2_NEXT if _next_active else None, g2_map_sha256=rec[0], g2_captions=rec[1])

    def pin_checks(ent, shards, refs, word_meta, *, smoke):
        out = s2_pins(ent, shards, refs, word_meta, smoke=smoke)
        v2_outputs = list(shards) + [m for a in R.ARMS for m in word_meta[a]]
        out["leg_rule"] = bool(v2_outputs) and all(o.get("leg_rule") == L.RULE_ID for o in v2_outputs)
        out["g2_next"] = bool(shards) and all(o.get("g2_next") == G2_NEXT for o in shards)
        maps = {(o.get("g2_map_sha256"), o.get("g2_captions")) for o in shards}
        out["g2_one_map"] = len(maps) == 1 and None not in next(iter(maps)) if maps else False
        if _expected_map:                                    # the verdict phase recomputed the map from the entries
            out["g2_map_recomputed"] = maps == {_expected_map[0]}
        # no G2 caption may lose its next-caption recall silently (own recall present, next missing)
        out["g2_next_complete"] = all(r.get(a) is None or r[a].get("recall") is None or r[a].get("recall_mismatched") is not None
                                      for sh in shards for r in sh.get("rows", []) for a in R.ARMS)
        return out
    s2_sentence_conditions = _saved["sentence_conditions"]

    def sentence_conditions(shards):
        out = s2_sentence_conditions(own_minus_next(shards))
        out["G2_metric"] = "own recall minus next-caption recall (G2 captions, cyclic)"
        out["G2_own_recall_report_only"] = s2_sentence_conditions(shards)["G2"]     # the declared-in-stage-2 form, report only
        return out
    R.c_run_checks, R.provenance, R.pin_checks = c_run_checks, provenance, pin_checks
    R.sentence_conditions = sentence_conditions
    return R


def unconfigure():
    """Restore stage 2's values in the read module (tests)."""
    import clean_prior_s2_read as R
    for name, value in _saved.items():
        setattr(R, name, value)
    _saved.clear()


class next_captions:
    """Context: ``timed_vocab_read.stratum_maps`` returns stage 2's derangement and the G2-caption next map."""

    def __init__(self, nxt: list[int], eligible_count: int):
        self.nxt, self.record = nxt, map_record(nxt, eligible_count)

    def __enter__(self):
        import timed_vocab_read as TV
        self.original = TV.stratum_maps
        nxt = self.nxt

        def stratum_maps(kinds, seed=0):
            perm, _ = self.original(kinds, seed)
            if len(kinds) != len(nxt):
                raise ValueError("the G2 next map does not match the sentence list")
            return perm, list(nxt)
        TV.stratum_maps = stratum_maps
        _next_active.append(self.record)
        return self

    def __exit__(self, *exc):
        import timed_vocab_read as TV
        TV.stratum_maps = self.original
        _next_active.clear()
        return False


def sentence_next_map(prefix: str) -> tuple[list[int], int]:
    """(the G2-caption next map of the stored entries, S's sentences in order, from recogniser v2's labels; the number
    of G2 captions)."""
    import os
    import validate_sign_recognizer as vsr
    import clean_prior_s2_read as R
    from signtranslator.data.text_motion_dataset import R2Store
    store = R2Store(os.environ)
    ent = R.load_entries(store, prefix)
    _, labels, _ = vsr.load_model(store, "sign-recognizer-v2", "cpu")
    eligible = g2_captions(ent["sentences"], labels)
    return next_map(len(ent["sentences"]), eligible), len(eligible)


def main(argv=None) -> int:
    import contextlib
    from signtranslator.eval import v2_leg_rule as L
    R = configure()
    argv = list(sys.argv[1:] if argv is None else argv)
    with L.leg_rule_v2():
        nxt = contextlib.nullcontext()
        phase = argv[0] if argv else None
        if any(a.startswith("--prefix=") for a in argv):
            raise SystemExit("give --prefix as two arguments")
        prefix = argv[argv.index("--prefix") + 1] if "--prefix" in argv else R.PREFIX
        if phase == "sentences":
            nxt = next_captions(*sentence_next_map(prefix))
        elif phase == "verdict":
            m, count = sentence_next_map(prefix)
            _expected_map[:] = [map_record(m, count)]
        with nxt:
            return R.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
