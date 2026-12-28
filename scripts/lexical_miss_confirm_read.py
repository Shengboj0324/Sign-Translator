"""Lexical-miss CONFIRMATION read, "L-confirm" (rule: ``reports/lexical_miss_confirm_rule.md``, a DRAFT until declared).

**Why it exists (disclosed).** The declared lexical-miss read (rule ``reports/lexical_miss_rule.md``, verdict ``ae79cc64…``) did not adopt
lever L: every guard passed except W5's wrist floor, a zero-tolerance comparison of six point means (no interval) that a base already
outside the real-signer span fails on any increase, however small. That verdict stands: RC0 candidate v4 stays. This read asks the same
question once more on fresh captions, with the wrist floor replaced by a non-inferiority guard whose margin is derived from the earlier
declared reads' stored wrist readings only (``scripts/wrist_guard_history.py``, ``reports/wrist_guard_history.json``). The redesign was
motivated by L's failure; the margin's derivation does not use that read's numbers.

**Everything else is the lexical-miss read's.** This module rebinds ``scripts/lexical_miss_read.py`` (which rebinds the pinned meaning pack
read): the same lever L (``lexical_miss.py`` and concept map v2.1, frozen at 7558cbb and pinned here by SHA-256), the same base (RC0
candidate v4 at T*), forms (R+P, R+P+L, R+P+Lf), preconditions, primary, guards and thresholds, report-only analyses, engine, controls,
preflight, recovery and write-once uploads. ``bound()`` swaps the lexical-miss read's names for this read's for the length of a command and
restores them (tested).

**What differs:**
- the prefix (``round20/lexical-miss-confirm``), rule, job, probe and salt;
- **the sentences:** 2,216 fresh OpenASL captions (at most 3 per video: all the pool remainder supplies at that cap) outside every text and clip the lexical-miss read excluded **and
  outside the lexical-miss read's own 2,400** (texts and clips);
- **the wrist guard** (``wrist_guard``): for each raw wrist reading (pooled, left, right), D = R+P+L − R+P per draw and natural sentence;
  with the two-way bootstrap (10,000 resamples, draws and videos), the one-sided 97.5% bound of D on the side that moves away from the
  real-signer span must stay within the margin delta (``WRIST_MARGIN``): if R+P's mean lies above the span, the upper bound of D must be at
  most +delta; below it, the lower bound at least −delta; inside it, the arm must stay within delta of the span (upper bound <= (hi − base)
  + delta, lower bound >= (lo − base) − delta). The side comes from R+P's mean, never the arm's. delta is ``MARGIN_FRACTION`` (2.5%) of the
  span's width. The 3 Hz readings and W5's floor are reported, deciding nothing. This guard replaces W5's floor for every future declared
  read (rule section 5); the verdict reports the cumulative wrist-drift ledger (``reports/wrist_drift_ledger.json``).

    python scripts/lexical_miss_confirm_read.py <command> ...        every command of scripts/lexical_miss_read.py, on this read
"""
from __future__ import annotations

import contextlib
import functools
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import evaluator_diagnostics as ED  # noqa: E402,F401   (imported before any rebinding, as in lexical_miss_read)
import lexical_miss_read as X  # noqa: E402
import meaning_pack_read as MPR  # noqa: E402
import modality_read as M  # noqa: E402
import vocab_gate as G  # noqa: E402
import w5_variant_verdict as W5  # noqa: E402
import wrist_guard_history as H  # noqa: E402

PROBE = "lexical-miss-confirm"
JOB_FILE = "runpod/fleet/lexical_miss_confirm.sh"
RULE = ROOT / "reports" / "lexical_miss_confirm_rule.md"
HISTORY_FILE = "reports/wrist_guard_history.json"
EXTRA_FILES = X.EXTRA_FILES[2:] + (JOB_FILE, "reports/lexical_miss_confirm_rule.md", HISTORY_FILE, "reports/wrist_drift_ledger.json")
PREFIX = f"{X.R20}/lexical-miss-confirm"
# ---- the lexical-miss read: its set (texts and clips excluded here) and its verdict (the reason for this read) --------------------
LM_PREFIX = X.PREFIX
LM_SET = (X.SET_KEY, X.SET_SHA, X.SET_SENTENCES)
LM_ALLOWED = frozenset({LM_SET[0], f"{LM_PREFIX}/verdict.json"})
#: lever L frozen at 7558cbb (the lexical-miss read's declaring commit): a changed file refuses every command
FROZEN = {"signtranslator/generation/lexical_miss.py": "5c05d8ec2f16d7076575e997f608b35c824e28cb775b7a769273a699bdad360c",
          "signtranslator/generation/concept_map_v2.json": "15e91012809eb3cb283424a09c89d414a66170a49ea1c1fccf858a5bf3bc823d",
          # L's imports (and R+P's selection) as at 7558cbb
          "signtranslator/generation/compositional.py": "d72bf32423810ceec41893a9de19c2662ce330b70e5aa5be4489b7043613ea7b",
          "signtranslator/generation/vocabulary_expansion.py": "80151c32b32cb3a67c739e70d9bcde599959870765fc64f269fae8dd0203684d",
          "signtranslator/planning/meaning_trace.py": "6ac1a7e187b743740754fde02e02ece1101775932e4cfd36a571e070f54437bd",
          "signtranslator/planning/proper_nouns.py": "7b78b57fbe7b629352d0aea0c4a316811a9ce061daf1dc8d88de1414ac342a57",
          "signtranslator/generation/meaning_pack.py": "7a2e0db4b7d0182a2bca4b782b07d0ed33d778f897d8079dfdd007ef3cad1162"}
#: the cumulative wrist-drift ledger of the adopted levers (reports/wrist_drift_ledger.json), reported in the verdict
LEDGER_FILE = "reports/wrist_drift_ledger.json"
# ---- the sentences -------------------------------------------------------------------------------------------------------------
SET_NAME = "openasl-unread-pool-5"
SET_SALT = "lexical-miss-confirm"
SET_SENTENCES = 2216                  # every caption the pool remainder supplies at 3 per video (rule section 4); 2,400 needs 4 per video
PER_VIDEO = 3
SET_KEY = f"{PREFIX}/inputs/fresh-set.json"
SET_SHA = "f0b43dabe8a27073a27c80e55d7082d12752011c66e7806266e892efb5300d31"   # `sentence-set` dry run, 2026-12-27
# ---- the wrist guard -----------------------------------------------------------------------------------------------------------
WRIST_RATE = "raw"
WRIST_SIDES = ("pooled", "left", "right")
MARGIN_FRACTION = .025                 # of the real-signer span's width (reports/wrist_guard_history.json, rule section 5)
WRIST_MARGIN = {s: round(MARGIN_FRACTION * (W5.SPAN[WRIST_RATE][s][1] - W5.SPAN[WRIST_RATE][s][0]), 5) for s in WRIST_SIDES}


# ---- frozen lever, code, rule, store ---------------------------------------------------------------------------------------------

def check_frozen() -> None:
    for f, pin in FROZEN.items():
        got = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
        if got != pin:
            raise SystemExit(f"{f} is {got}, not lever L as frozen at 7558cbb ({pin})")


@functools.lru_cache(maxsize=1)
def code_digest() -> str:
    from signtranslator.eval import provenance
    try:
        return provenance.code_digest(extra_files=EXTRA_FILES)
    except OSError as error:
        raise SystemExit(f"no code digest ({error}): a read that cannot name its code is void")


def check_declared(sha: str | None, *, rule: Path | None = None) -> str:
    import tok_rt_read as T
    if not sha:
        raise SystemExit("no declared rule: set LC_DECLARED to the SHA-256 of reports/lexical_miss_confirm_rule.md")
    return T.check_declared(sha, rule=rule or RULE)


_X_ALLOWED = X.allowed


def allowed(key: str) -> bool:
    """The lexical-miss read's store rule, with its own prefix replaced: under ``round20/lexical-miss-read/`` only its set (texts and clips,
    for exclusion) and its verdict; never its draws, caches, plan, entry lists or logs. This read's prefix."""
    if key.startswith(f"{LM_PREFIX}/"):
        return key in LM_ALLOWED
    if key.startswith(f"{PREFIX}/"):
        return True
    return _X_ALLOWED(key)


# ---- the fresh sentences -------------------------------------------------------------------------------------------------------

_X_EXCLUSIONS, _X_READ_CLIPS, _X_SETS = X.exclusions, X.read_clips, X.set_texts_and_clips


def lm_set(store) -> dict:
    return json.loads(G.pinned(store, LM_SET[:2]))


def exclusions(store) -> tuple[dict, set]:
    """The lexical-miss read's exclusions plus the texts of its 2,400 sentences (pinned)."""
    from round20_lib import text_key
    texts, videos = _X_EXCLUSIONS(store)
    texts["lexical-miss"] = {text_key(r["text"]) for r in lm_set(store)["records"]} - {""}
    if len(texts["lexical-miss"]) != LM_SET[2]:
        raise SystemExit(f"the lexical-miss set holds {len(texts['lexical-miss'])} texts, not {LM_SET[2]}")
    return texts, videos


def read_clips(store) -> set:
    return _X_READ_CLIPS(store) | {r["id"][len("openasl-"):] for r in lm_set(store)["records"]}


def set_texts_and_clips(store) -> dict:
    from round20_lib import text_key
    out = _X_SETS(store)
    recs = lm_set(store)["records"]
    out["lexical-miss"] = ({text_key(r["text"]) for r in recs}, {r["id"][len("openasl-"):] for r in recs}, {r["video"] for r in recs})
    return out


def stratum_payload(stratum: str, chosen: list[dict], counts: dict) -> dict:
    out = _X_PAYLOAD(stratum, chosen, counts)
    out["rule"] = out["rule"].replace("of the meaning pack read's four strata", "of the meaning pack read's four strata and the lexical-miss "
                                      f"read's set ({LM_SET[1][:8]})")
    out["pins"] = dict(out["pins"], lexical_miss_set=LM_SET[1])
    return out


_X_PAYLOAD = X.stratum_payload


# ---- the wrist guard -------------------------------------------------------------------------------------------------------------

def wrist_matrix(shards: dict, form: str, rate: str, side: str, idx) -> np.ndarray:
    return np.array([[np.nan if (shards[k]["rows"][i]["forms"][form]["wrist"].get(rate) or {}).get(side) is None
                      else shards[k]["rows"][i]["forms"][form]["wrist"][rate][side] for i in idx] for k in X.DRAWS], float)


def wrist_guard(shards: dict, records: list[dict], arm: str, base: str, idx, *, boot: int) -> dict:
    """Per reading: the base's mean, its side of the real-signer span (from the base, never the arm), D = arm − base (the mean over draws of
    the mean over sentences; a missing reading is left out, never counted as 0) with its two-way bootstrap one-sided 97.5% bounds, and
    whether the reading holds under ``wrist_guard_history.side_rule``: above the span, upper <= delta; below, lower >= −delta; inside, the arm
    stays within delta of the span (upper <= (hi − base) + delta, lower >= (lo − base) − delta). The raw readings decide; 3 Hz is reported."""
    rs = MPR.resamples_of(records, idx, boot)
    out = {}
    for rate in ("raw", "3hz"):
        out[rate] = {}
        for side in WRIST_SIDES:
            Db = wrist_matrix(shards, base, rate, side, idx)
            D = wrist_matrix(shards, arm, rate, side, idx) - Db
            lo = M.twoway(D, rs, level=X.ALPHA)["lower_adjusted"]
            up = -M.twoway(-D, rs, level=X.ALPHA)["lower_adjusted"]
            base_mean = float(np.nanmean(np.nanmean(Db, 1)))
            span = W5.SPAN[rate][side]
            delta = round(MARGIN_FRACTION * (span[1] - span[0]), 5)
            where, holds = H.side_rule(base_mean, lo, up, span, delta)
            out[rate][side] = dict(base=round(base_mean, 5), span=list(span), base_side=where, difference=round(float(np.nanmean(np.nanmean(D, 1))), 6),
                                   lower=round(float(lo), 6), upper=round(float(up), 6), margin=delta, holds=bool(holds),
                                   decides=rate == WRIST_RATE)
    return dict(passes=all(out[WRIST_RATE][s]["holds"] for s in WRIST_SIDES), margin_fraction=MARGIN_FRACTION, readings=out,
                rule="for each raw reading (pooled, left, right), the one-sided 97.5% two-way bootstrap bounds of arm − base: above the span, "
                     "upper <= delta; below, lower >= −delta; inside, the arm within delta of the span; delta = 2.5% of the span's width; "
                     "3 Hz readings report only")


def ledger_with(guard: dict) -> dict:
    """The committed wrist-drift ledger and the row this lever would add if adopted (its point changes on this read's sentences)."""
    led = json.loads((ROOT / LEDGER_FILE).read_text())
    change = {s: guard["readings"][WRIST_RATE][s]["difference"] for s in WRIST_SIDES}
    cumulative = {s: round(led["cumulative"][s] + change[s], 6) for s in WRIST_SIDES}
    return dict(ledger=led, this_lever=dict(lever="L (lexical misses)", change=change, cumulative_if_adopted=cumulative,
                                            base_level={s: guard["readings"][WRIST_RATE][s]["base"] for s in WRIST_SIDES}))


_X_VERDICT = X.verdict


def verdict(plan: dict, shards: dict, controls: dict, records: list[dict], set_counts: dict, *, declared: str, entries: dict, boot: int = X.BOOT,
            entries_sha256: str | None = None, extra_sha256: str | None = None, extra_keys: dict | None = None, units: dict | None = None) -> dict:
    """The lexical-miss read's verdict with W5's wrist floor replaced by ``wrist_guard`` in the primary's checks (the floor reported)."""
    out = _X_VERDICT(plan, shards, controls, records, set_counts, declared=declared, entries=entries, boot=boot, entries_sha256=entries_sha256,
                     extra_sha256=extra_sha256, extra_keys=extra_keys, units=units)
    out["rule"] = dict(out["rule"], wrist_margin=WRIST_MARGIN, wrist_margin_fraction=MARGIN_FRACTION, wrist_rate=WRIST_RATE)
    if out.get("void"):
        return dict(out, outcome="void: L is not adopted; not retried")
    idx = X.strata(shards)["natural"]
    guard = wrist_guard(shards, records, X.ARM, X.BASE, idx, boot=boot)
    p = out["primary"]
    checks = {k: v for k, v in p["checks"].items() if k != "wrist_floor"}
    checks["wrist_noninferior"] = guard["passes"]
    passes = all(checks.values())
    superior = bool(passes and p["likelihood_margin"]["lower_adjusted"] > 0.)
    primary = dict(p, checks=checks, passes=passes, superior=superior, wrist_guard=guard, wrist_floor_report_only=p.get("wrist"))
    return dict(out, primary=primary, adopted=passes, headline=dict(out["headline"], superiority_claimed=superior),
                wrist_drift=ledger_with(guard),
                estimand=("the effect on fresh OpenASL captions from the same video population as the first read (the lexical-miss read): "
                          "793 of this set's 806 videos also hold that read's captions; fresh captions only. The changed-subset guards: "
                          "the natural captions L changes"),
                outcome=("R+P+L passes the confirmation: L (irregular table and concept map v2.1, any official entry) may join RC0 candidate v4 "
                         "(non-inferior" + (", superior on the duration-matched margin" if primary["superior"] else "")
                         + "); a configuration that switches it on must cite this verdict and the lexical-miss read's"
                         if passes else "R+P+L fails the confirmation: the base stays RC0 candidate v4"))


_X_RULE_CONSTANTS = X.rule_constants


def rule_constants() -> dict:
    return dict(_X_RULE_CONSTANTS(), wrist_margin=WRIST_MARGIN, wrist_margin_fraction=MARGIN_FRACTION, wrist_rate=WRIST_RATE,
                frozen=dict(FROZEN), lexical_miss_set=LM_SET[1],
                wrist_drift_ledger_sha256=hashlib.sha256((ROOT / LEDGER_FILE).read_bytes()).hexdigest())


# ---- the rebinding -------------------------------------------------------------------------------------------------------------

NAMES = dict(PROBE=PROBE, JOB_FILE=JOB_FILE, RULE=RULE, EXTRA_FILES=EXTRA_FILES, PREFIX=PREFIX, SET_NAME=SET_NAME, SET_SALT=SET_SALT,
             SET_SENTENCES=SET_SENTENCES, PER_VIDEO=PER_VIDEO, SET_KEY=SET_KEY, SET_SHA=SET_SHA)
FUNCTIONS = ("code_digest", "check_declared", "allowed", "exclusions", "read_clips", "set_texts_and_clips", "stratum_payload", "verdict",
             "rule_constants")


@contextlib.contextmanager
def bound():
    """``lexical_miss_read`` with this read's names (module attributes and its ``NAMES`` entries), restored on exit."""
    import sys as _sys
    me = _sys.modules[__name__]
    attrs = dict(NAMES, **{f: getattr(me, f) for f in FUNCTIONS})
    saved = {k: getattr(X, k) for k in attrs}
    saved_names = {k: X.NAMES[k] for k in NAMES if k in X.NAMES}
    try:
        for k, v in attrs.items():
            setattr(X, k, v)
        for k in saved_names:
            X.NAMES[k] = NAMES[k]
        yield X
    finally:
        for k, v in saved.items():
            setattr(X, k, v)
        X.NAMES.update(saved_names)


def main(argv=None) -> int:
    check_frozen()
    with bound():
        return X.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
