"""Meaning pack read (rule: ``reports/meaning_pack_rule.md``): may the meaning pack P (``signtranslator.generation.meaning_pack``: the
modality mapping M with its inability fallback) join RC0? The clock mapping C and fingerspelled names S are read beside it, report only
(C changes too few captions to be powered; the declared letter check refuses the prior's letters). Eval only: nothing trains; the only generation is the word cache of the entries
the stacked and timed reads' stored caches lack (the official recipe, the same draws and seeds).

**The rule is ``reports/meaning_pack_rule.md``.** A declared read refuses to start unless that file exists, does not read as unfinished in
its first 4,000 bytes (``tok_rt_read.check_declared``), and its SHA-256 is the one the job is given (``MP_DECLARED``). This code computes
the rule's conditions and changes none.

**The base** is RC0 (configs/rc0/candidate_v2.json: official + finger filter F + candidate_v1's vocabulary fixes timed by V_t), or RC0 at
T* if the timing floor and cap read's verdict (R2 ``round20/timing-floor-cap-read/verdict.json``) stands, is not void and adopted T* (a void
verdict: RC0 at V_t). The plan reads that verdict's ``kind``, ``void``, ``adopted`` and ``declared_rule_sha256`` only (refused unless the
last is the declared T* rule's), records its SHA-256, its stored time, this rule's declaration time and the base timing, and refuses while no
verdict stands or if this rule was not declared before the verdict was stored (``base_timing``). Every form is timed by the base's rule (``form_frames``).

**Forms** (``FORMS``; finger filter E on every form; composed by the stacked read's engine at the form's frame count):
- ``R``: RC0's words (candidate_v1's options), the base timing: the base;
- ``R+P``: P = M on the union of gate v1's and v2's fix targets (as the timed read's B+F+Vt+M): the decision arm;
- ``R+P+C``: P plus the clock mapping (report only);
- ``R+P+S``: P plus fingerspelled names, every letter of the vocabulary, letters timed at the declared letter rate (report only).

**Sentences** (``sentence-set``): fresh OpenASL v1.0 captions outside every text and video the timing floor and cap read excluded and
outside its three sets (6c94f800, ce33751d, 3344a1fb), 3-40 tokens, one per normalised text. Four pinned strata: the natural set (the
pool-wide estimand), the changed stratum (captions P changes: power for the changed-subset guard), the names stratum (captions S changes:
report only) and the clock stratum (captions C changes beyond P: report only).

**Verdict**: R+P against R, paired per draw and sentence; every bound the two-way bootstrap over the 32 draws and the videos. Primary
(natural set): likelihood margin over each form's own blank, non-inferiority at -0.015 nats; guards: the same margin on every sentence P
changes (natural and changed strata) at -0.03 nats, the sentence-specific margin on the natural set (-0.015) and on the changed subset
(-0.03), recogniser v2 spotting, BLEU, the wrist floor.
Preconditions, text only, met before reading: the meaning precondition (the meaning guard v2's critical-item completeness of R+P above R's on
the changed subset and the natural set, no sentence with a critical item missing that R carries, no added conflict) and the length
precondition.

    python scripts/meaning_pack_read.py derive --output-file F              How2Sign c02/c04 train text: meaning, density, length; letter timing
    python scripts/meaning_pack_read.py sentence-set --output-file F
    python scripts/meaning_pack_read.py dry-run                             real R2, read-only: counts only
    python scripts/meaning_pack_read.py inputs --expect-gpu NVIDIA_L40S --set-file W/set.json [--upload-set]
    python scripts/meaning_pack_read.py entries --output-file W/entries.json --extra-file W/extra.json [--smoke] [--store-key K --extra-key K2]
    python scripts/meaning_pack_read.py plan --output-file W/plan.json [--smoke] [--store-key K]
    python scripts/meaning_pack_read.py preflight --declared-sha SHA --prefix D --pod 0 --out-dir W/out --todo-file W/todo.txt
    python scripts/meaning_pack_read.py start --prefix D --run <UTC>p0 --out-dir W/out
    python scripts/meaning_pack_read.py run-draw --draw K --plan P --entries E --extra-cache-key K --extra-cache-sha256 S --output-dir W/out/draw<K>
    python scripts/meaning_pack_read.py control --draw K --plan P --entries E --dir W/out/draw<K> --output-file W/out/draw<K>/control.json
    python scripts/meaning_pack_read.py verdict --declared-sha SHA --prefix D --output-file W/verdict/verdict.json
    python scripts/meaning_pack_read.py power --output-file F               the planning model's simulated level and power
"""
from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import modality_read as M  # noqa: E402
import stacked_read as S  # noqa: E402
import timed_vocab_read as TV  # noqa: E402
import timing_floor_cap_read as TFC  # noqa: E402
import vocab_gate as G  # noqa: E402
import vocab_gate_v2 as G2  # noqa: E402
from signtranslator.generation import meaning_pack as MP  # noqa: E402
from signtranslator.generation import timed_vocabulary as TVL  # noqa: E402
from signtranslator.generation import timing_floor_cap as TFL  # noqa: E402
from signtranslator.generation import vocabulary_expansion as VE  # noqa: E402

PROBE = "meaning-pack-read"
JOB_FILE = "runpod/fleet/meaning_pack_read.sh"
RULE = ROOT / "reports" / "meaning_pack_rule.md"
RC0_FILE = TFC.RC0_FILE
EXTRA_FILES = (JOB_FILE, "reports/meaning_pack_rule.md", M.CANDIDATE_FILE, RC0_FILE)
O = G.O
R20 = f"{O}/round20"
PREFIX = f"{R20}/meaning-pack-read"
# ---- the base: RC0, or RC0 at T* if the timing floor and cap read adopted it ----------------------------------------------------
RC0_SHA256 = TFC.RC0_SHA256
TSTAR_VERDICT_KEY = f"{TFC.PREFIX}/verdict.json"
TSTAR_RULE_SHA256 = "fcf1b18b2676d41db23f03d919ed7fe78fdc03d189b0c3d2130924cbd19b7b6a"   # the declared T* rule (reports/timing_floor_cap_rule.md)
BASE_TIMINGS = ("vt", "tstar")
TSTAR_SETS = {"tstar-natural": (TFC.SET_KEY, TFC.SET_SHA, TFC.SET_SENTENCES), "tstar-changed": (TFC.CHANGED_KEY, TFC.CHANGED_SHA, TFC.CHANGED_SENTENCES),
              "tstar-capped": (TFC.CAPPED_KEY, TFC.CAPPED_SHA, TFC.CAPPED_SENTENCES)}
TIMED_EXTRA, TIMED_EXTRA_COUNT, TIMED_CACHES = TFC.TIMED_EXTRA, TFC.TIMED_EXTRA_COUNT, TFC.TIMED_CACHES
STACKED_ENTRIES = M.STACKED_ENTRIES
OPENASL = M.OPENASL
# ---- the sentences -------------------------------------------------------------------------------------------------------------
SET_NAME = "openasl-unread-pool-3"
SET_SALT = "meaning-pack-read"
SET_SENTENCES = 800
PER_VIDEO = 2
MIN_TOKENS, MAX_TOKENS = M.MIN_TOKENS, M.MAX_TOKENS
SET_KEY = f"{PREFIX}/inputs/fresh-set.json"
SET_SHA = "abbb551103caff91192c743759bea9251662bc0c705267f1f9f94eadc5931703"   # `sentence-set`, built 2026-12-25 from the pinned inputs (dry run)
CHANGED_NAME = "openasl-p-changed"
CHANGED_SALT = "meaning-pack-read|changed"
CHANGED_SENTENCES = 831
CHANGED_KEY = f"{PREFIX}/inputs/changed-set.json"
CHANGED_SHA = "600f175be4bda8e3fec203d1aa8eb1107a005dcb2128ed579f27167c5e89c1ee"   # `sentence-set`, built 2026-12-25 from the pinned inputs (dry run)
NAMES_NAME = "openasl-s-changed"
NAMES_SALT = "meaning-pack-read|names"
NAMES_SENTENCES = 150
NAMES_KEY = f"{PREFIX}/inputs/names-set.json"
NAMES_SHA = "11fa2a4f1f7cf55a9eeb46576bea6cf3b8ff40004d95570c7e125338a768ad5b"   # `sentence-set`, built 2026-12-25 from the pinned inputs (dry run)
CLOCK_NAME = "openasl-c-changed"
CLOCK_SALT = "meaning-pack-read|clock"
CLOCK_SENTENCES = 22
CLOCK_KEY = f"{PREFIX}/inputs/clock-set.json"
CLOCK_SHA = "56db9a10c40c0de04a477be9655b3f9864f9df533044add10aea01deab51c2e9"   # `sentence-set`, built 2026-12-25 from the pinned inputs (dry run)
STRATA = ("natural", "changed", "names", "clock")
# ---- forms ---------------------------------------------------------------------------------------------------------------------
BASE, ARM, CLOCKED, SPELLED = "R", "R+P", "R+P+C", "R+P+S"
FORMS = (BASE, ARM, CLOCKED, SPELLED)
DECISION = (ARM, BASE)                               # the arm, against the base
#: form -> (fix targets: "v1" candidate_v1's, "union" gate v1's and v2's; the pack's components)
SELECTION = {BASE: ("v1", ()), ARM: ("union", ("modality",)), CLOCKED: ("union", ("modality", "clock")),
             SPELLED: ("union", ("modality", "names"))}
P_COMPONENTS = SELECTION[ARM][1]
DRAWS = TV.DRAWS
PODS = {p: DRAWS[p::5] for p in range(5)}            # 7, 7, 6, 6, 6 draws: five L40S at $5.45/h
SMOKE_DRAW = 201
SMOKE_SENTENCES = 5
SMOKE_TIMING = "tstar"                               # the smoke composes at T*'s frames: cap, floor and the letter floor run on a pod
CACHE_N = 16
CACHE_PARTS = TFC.CACHE_PARTS                        # stacked, timed, extra
RECIPE_KEYS = M.RECIPE_KEYS
# ---- the rule's constants (reports/meaning_pack_rule.md); changed only before the declaration ----------------------------------
NI_MARGIN = .015
SPECIFIC_MARGIN = .015
BLEU_MARGIN = .50
SPOT_FLOOR = -.02
CHANGED_MARGIN = .03                                 # the changed-subset guard: the margin on every sentence P changes (natural + changed)
CHANGED_SPECIFIC_MARGIN = .03                        # ... and the sentence-specific margin (own minus deranged) on the same sentences
LONG_RATIO = 2.                                      # the length precondition: frames over 2 x the official frames ...
LONG_EXTRA_MAX = .01                                 # ... in at most 1 point more of the natural set than the base
MEANING_VERSION = "v2"                               # the meaning guard's version for the meaning precondition
ALPHA = .025
BOOT = 10000
LIKELIHOOD_TOLERANCE = 1e-3
READ_KEYS = TFC.READ_KEYS
KEPT_FOLDERS = TFC.KEPT_FOLDERS
DECLARED_LINE = S.DECLARED_LINE
NOT_DECIDED = "eval only: the declared rule's outcome, computed here; nothing trains"
STACKED_CACHE = TFC.STACKED_CACHE
TIMED_CACHE = TFC.TIMED_CACHE


@functools.lru_cache(maxsize=1)
def code_digest() -> str:
    from signtranslator.eval import provenance
    try:
        return provenance.code_digest(extra_files=EXTRA_FILES)
    except OSError as error:
        raise SystemExit(f"no code digest ({error}): a read that cannot name its code is void")


def rule_sha256() -> str:
    try:
        return hashlib.sha256(RULE.read_bytes()).hexdigest()
    except OSError as error:
        raise SystemExit(f"no rule file ({error})")


def declared_time(rule: Path = RULE) -> str | None:
    m = DECLARED_LINE.search(rule.read_text()[:4000])
    return f"{m.group(1)} UTC" if m else None


def check_declared(sha: str | None, *, rule: Path = RULE) -> str:
    import tok_rt_read as T
    if not sha:
        raise SystemExit("no declared rule: set MP_DECLARED to the SHA-256 of reports/meaning_pack_rule.md")
    return T.check_declared(sha, rule=rule)


# ---- the store: what this read may open ----------------------------------------------------------------------------------------

def allowed(key: str) -> bool:
    """Under round20/: this read's prefix; D20, C20 and the rater draw (texts only, for exclusion); the stacked read's set, entry list and
    stored word caches of draws 201-232; the modality read's set; the timed read's two sets (texts, for exclusion), its extra entry list and
    its extra caches of draws 201-232; the timing floor and cap read's three sets (texts, for exclusion) and its verdict (the base's switch:
    ``adopted`` and ``void`` only); both gates and their void folders; a10's stored D20 cache and shard (the engine's reproduction check).
    Nothing else under round20/: no draw, consensus, log, plan or other verdict of another read; no reserve. FLORES devtest: its metadata
    only."""
    if "reserve" in key.lower():
        return False
    if key.startswith("acquisition/2026-10-30-v1/2m-flores-asl/files/data/devtest/"):
        return key == M.FLORES_DEVTEST[0]
    if not key.startswith(f"{R20}/"):
        return True
    for pattern in (STACKED_CACHE, TIMED_CACHE):
        m = pattern.match(key)
        if m:
            return int(m.group(1)) in DRAWS
    exact = {G.D20[0], M.C20[0], G.RATER_EXPORT[0], S.SET_KEY, STACKED_ENTRIES[0], M.SET_KEY, M.GATE_V1[0], M.GATE_V2[0], S.A10_SHARD[0],
             TV.SET_KEY, TV.CHANGED_KEY, TIMED_EXTRA[0], TSTAR_VERDICT_KEY} | {k for k, _, _ in TSTAR_SETS.values()}
    prefixes = (f"{PREFIX}/", f"{G.PREFIX}/void/", f"{G2.PREFIX}/void/", S.A10_CACHE[0].rsplit("/", 1)[0] + "/")
    return key in exact or key.startswith(prefixes)


class Store(M.Store):
    """The read's store: every read checked by ``allowed``; writes only under ``PREFIX``."""

    def _check(self, key: str) -> None:
        if not allowed(key):
            raise SystemExit(f"{key}: outside what the meaning pack read may open")

    def list(self, prefix: str) -> list[str]:
        self._check(prefix)
        return [k for k in self._store.list(prefix) if allowed(k)]

    def put(self, key: str, payload: bytes):
        if not key.startswith(f"{PREFIX}/"):
            raise SystemExit(f"{key}: the meaning pack read writes only under {PREFIX}/")
        return self._store.put(key, payload)


def open_store(spec: str) -> Store:
    from train_text_to_motion import make_store
    return Store(make_store(spec))


def stored_time(store, key: str) -> str | None:
    """The stored object's LastModified (UTC, ``YYYY-MM-DDTHH:MM:SSZ``): R2's head, a directory store's file time; None if unknown."""
    from datetime import datetime, timezone
    s3, bucket = getattr(store, "s3", None), getattr(store, "bucket", None)
    if s3 is not None and bucket is not None:
        return s3.head_object(Bucket=bucket, Key=key)["LastModified"].astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    root = getattr(getattr(store, "_store", store), "root", None)
    if root is not None:
        return datetime.fromtimestamp((Path(root) / key).stat().st_mtime, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return None


def utc(stamp: str):
    """A datetime of "YYYY-MM-DD HH:MM UTC" (a declaration) or "YYYY-MM-DDTHH:MM:SSZ" (a stored time)."""
    from datetime import datetime, timezone
    for fmt in ("%Y-%m-%d %H:%M UTC", "%Y-%m-%dT%H:%M:%SZ"):
        try:
            return datetime.strptime(stamp, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    raise ValueError(f"not a UTC time: {stamp!r}")


def base_timing(store, *, declared: str | None = None) -> dict:
    """The base's timing from the timing floor and cap read's stored verdict: ``tstar`` if it is not void and adopted T*, else ``vt`` (a void
    verdict: the base is RC0 at V_t, recorded). Refused: no verdict stored (the base waits for it); a verdict of another kind or of another
    rule than ``TSTAR_RULE_SHA256``; this rule not declared, or declared at or after the verdict was stored (``declared``: this rule's
    declaration time, default ``declared_time()``). Only ``kind``, ``void``, ``adopted`` and ``declared_rule_sha256`` are read; no figure."""
    if not store.exists(TSTAR_VERDICT_KEY):
        raise SystemExit(f"{TSTAR_VERDICT_KEY} is not stored: the base waits for the timing floor and cap verdict")
    raw = store.get(TSTAR_VERDICT_KEY)
    body = json.loads(raw)
    if body.get("kind") != f"{TFC.PROBE}-verdict":
        raise SystemExit(f"{TSTAR_VERDICT_KEY} is not the timing floor and cap read's verdict")
    if body.get("declared_rule_sha256") != TSTAR_RULE_SHA256:
        raise SystemExit(f"{TSTAR_VERDICT_KEY} names rule {body.get('declared_rule_sha256')}, not the declared T* rule {TSTAR_RULE_SHA256}")
    declared = declared if declared is not None else declared_time()
    stored = stored_time(store, TSTAR_VERDICT_KEY)
    if declared is None or stored is None:
        raise SystemExit("this rule's declaration time or the T* verdict's stored time is unknown: the base cannot be fixed")
    if not utc(declared) < utc(stored):
        raise SystemExit(f"this rule was declared {declared}, not before the T* verdict was stored ({stored}): refused")
    adopted = body.get("void") is False and body.get("adopted") is True
    return dict(timing="tstar" if adopted else "vt", verdict_key=TSTAR_VERDICT_KEY, verdict_sha256=hashlib.sha256(raw).hexdigest(),
                adopted=bool(adopted), void=bool(body.get("void")), declared_rule_sha256=body.get("declared_rule_sha256"),
                rule_declared=declared, verdict_stored=stored)


# ---- selections and timing --------------------------------------------------------------------------------------------------

def resources(store) -> dict:
    res = M.resources(store)
    return dict(res, pack_options={"v1": dict(res["options"]["A"]), "union": dict(res["options"]["A"], fix_targets=frozenset(res["union"]["fix_targets"]))})


def selection(text: str, res: dict, form: str) -> tuple[list, list, list]:
    """(rows, words, groups) of one sentence under ``form``'s selection (``SELECTION``): the base by RC0's own path
    (``modality_read.selection`` with candidate_v1's options), the pack forms by ``meaning_pack.pack_selection``."""
    if form == BASE:
        return M.selection(text, res["r10"], res["options"]["A"])
    targets, comps = SELECTION[form]
    rows = MP.pack_selection(text, res["r10"], res["pack_options"][targets], modality="modality" in comps, clock="clock" in comps,
                             names="names" in comps)
    words, groups = VE.words_and_groups(rows)
    return rows, words, groups


def lexical_units(words, groups) -> int:
    """Lexical units of a form: each sign one, each spelled word one (its letters are one unit; W5's density counts entries)."""
    return sum(g is None for g in groups) + len({g for g in groups if g is not None})


def spelled_body(weights, groups, gap_ratio: float) -> float:
    """The body weight of ``vocabulary_expansion.spelled_fitted_plan``: each letter its ``letter_weights`` value, a join inside a spelled
    word ``LETTER_TIMING['between']``, any other join gap_ratio x (A_k + A_k+1) / 2; with no spelled word ``timed_vocabulary.body_weight``."""
    weights, groups = [float(x) for x in weights], list(groups)
    if all(g is None for g in groups):
        return TVL.body_weight(weights, gap_ratio)
    w, k = list(weights), 0
    while k < len(groups):
        if groups[k] is None:
            k += 1
            continue
        j = k
        while j < len(groups) and groups[j] == groups[k]:
            j += 1
        w[k:j] = VE.letter_weights(j - k)
        k = j
    between = VE.LETTER_TIMING["between"]
    gaps = [between if groups[i] is not None and groups[i] == groups[i + 1] else gap_ratio * (w[i] + w[i + 1]) / 2 for i in range(len(w) - 1)]
    return sum(w) + sum(gaps)


def plan_cores(weights, groups, gap_ratio: float, frames: int) -> list[int]:
    """The core frames the rendered plan gives each sign at ``frames`` frames: ``fitted_plan``, or ``spelled_fitted_plan`` with letters."""
    if all(g is None for g in groups):
        return TFL.plan_cores(weights, gap_ratio, frames)
    return list(VE.spelled_fitted_plan(list(weights), list(groups), gap_ratio, frames / TFL.FPS)["cores"])


def letter_cores(groups) -> list[int | None]:
    """Each letter's own length in frames: its planned core at the declared letter timing (``vocabulary_expansion.letter_weights``: the
    normal column of Wheatland et al.'s Table 1, less the one-frame bridge to the next letter, x 24, rounded); None for a sign that is not
    a letter."""
    out, k = [None] * len(groups), 0
    while k < len(groups):
        if groups[k] is None:
            k += 1
            continue
        j = k
        while j < len(groups) and groups[j] == groups[k]:
            j += 1
        out[k:j] = [max(1, int(round(w * TFL.FPS))) for w in VE.letter_weights(j - k)]
        k = j
    return out


def floor_list(cores, groups) -> list[int]:
    """T*'s floor of each sign of a form: with no letter ``timing_floor_cap.floor_needs`` (a single sign its whole core); with letters every
    sign, letters included, at ``FLOOR_FRACTION`` of its own length (a letter's own length: ``letter_cores``)."""
    if all(g is None for g in groups):
        return TFL.floor_needs(cores)
    return [TFL.floor_need(c, TFL.FLOOR_FRACTION) for c in cores]


def floored(weights, groups, gap_ratio: float, cores, base: int) -> int:
    """T*'s floor on a form: the smallest F >= ``base`` whose plan gives every sign at least its floor (``floor_list``); with no letter
    ``timing_floor_cap.floored_frames`` itself."""
    if all(g is None for g in groups):
        return TFL.floored_frames(weights, gap_ratio, cores, base)
    need = floor_list(cores, groups)
    for F in range(int(base), int(base) + TFL.MAX_SEARCH):
        if all(c >= n for c, n in zip(plan_cores(weights, groups, gap_ratio, F), need)):
            return F
    raise ValueError("no frame count meets the floor")


def floor_holds(x: dict, gap_ratio: float) -> bool:
    """Under T*: the form's plan at its frames gives every sign at least its floor (``floor_list``)."""
    return all(c >= n for c, n in zip(plan_cores(x["weights"], x["groups"], gap_ratio, x["frames"]), floor_list(x["cores"], x["groups"])))


def form_frames(official: dict, words, groups, weights, gap_ratio: float, cores, *, timing: str) -> dict:
    """A form's frames by the base's rule (rule section 1): V_t (``timed_vocabulary.timed_frames``) on its lexical units and body weight
    against the official selection's, then, for ``timing`` "tstar", T*'s cap and floor (``timing_floor_cap``; with letters every sign,
    letters included, floored at the continuous fraction of its own length: ``floor_list``). Returns ``{"n", "w", "frames", "vt_frames"}``."""
    if timing not in BASE_TIMINGS:
        raise ValueError(f"timing {timing!r}: one of {BASE_TIMINGS}")
    n = lexical_units(words, groups)
    w = round(spelled_body(weights, groups, gap_ratio), 6) if words else 0.
    same = list(words) == list(official["words"]) and all(g is None for g in groups)
    fv = TVL.timed_frames(official["frames"], official["n"], official["w"], n, w, same=same)
    if timing == "vt":
        return dict(n=n, w=w, frames=fv, vt_frames=fv)
    capped = TFL.capped_frames(official["frames"], fv)
    return dict(n=n, w=w, frames=floored(weights, groups, gap_ratio, cores, capped) if words else capped, vt_frames=fv)


def sign_cores(words, b: dict, res: dict) -> list[int]:
    return TFC.sign_cores(words, b, res)


def meaning_record(text: str, rows) -> dict | None:
    """The meaning guard v2's counts on one form's rows (``meaning_trace``): critical items, critical missing and uncertain (in total and
    per type), conflicts, the guard's status. None when the trace cannot read the text (the same for every form of the sentence)."""
    from signtranslator.planning import meaning_trace as mt
    try:
        tr = mt.meaning_trace(text, rows, version=MEANING_VERSION)
    except ValueError:
        return None
    crit = [it for it in tr["items"] if it.get("critical")]
    kind = lambda it: "unit" if it["subtype"] == "unit" else it["type"]   # noqa: E731
    by = collections.defaultdict(lambda: dict(critical=0, missing=0, uncertain=0))
    for it in crit:
        by[kind(it)]["critical"] += 1
        if it["state"] in ("missing", "uncertain"):
            by[kind(it)][it["state"]] += 1
    return dict(critical=len(crit), missing=sum(it["state"] == "missing" for it in crit), uncertain=sum(it["state"] == "uncertain" for it in crit),
                conflicts=len(tr["conflicts"]), status=tr["guard"]["status"],
                missing_items=sorted(f"{kind(it)}:{it['lo']}:{it['hi']}" for it in crit if it["state"] == "missing"),
                by_type={k: {x: v[x] for x in ("critical", "missing", "uncertain")} for k, v in sorted(by.items())})


def timing_record(text: str, res: dict, b: dict, timing: str) -> dict:
    """One sentence's words and frames for every form (text only): the official selection's frames, count and body weight; each form's
    words, groups, plan weights, sign cores, lexical units, body weight and frames (``form_frames``) and its meaning record."""
    import round15_stage2 as r2
    from signtranslator.generation import compositional_grammar as cg
    gr = float(cg.gap_ratio(b["model"]["timing"]))
    _, off_words, _ = M.selection(text, res["r10"], res["options"]["O"])
    official = dict(frames=TV.official_frames(b, text), n=len(off_words), w=round(TV.plan_weight(off_words, b, res), 6), words=list(off_words))
    forms = {}
    for f in FORMS:
        rows, words, groups = selection(text, res, f)
        weights = [float(x) for x in r2.plan_words(list(words), b["plan_model"], res["vocab"])["weights"]] if words else []
        cores = [c if g is None else lc for c, g, lc in zip(sign_cores(words, b, res), groups, letter_cores(groups))] if words else []
        fr = form_frames(official, words, groups, weights, gr, cores, timing=timing)
        forms[f] = dict(words=list(words), groups=list(groups), weights=weights, cores=cores, meaning=meaning_record(text, rows), **fr)
    return dict(timing=timing, gap_ratio=gr, official=official, forms=forms)


def check_timing(rec: dict) -> list[str]:
    """What must hold of one sentence's timing record (recomputed from its own counts, weights and cores): every form at ``form_frames``;
    no form shorter than the official form; the base's words those of RC0 (the official words kept in order); a form whose words and groups
    are the base's at the base's frames; under T*, every non-letter core of every form at least its floor."""
    out = []
    off, forms, timing = rec["official"], rec["forms"], rec["timing"]
    if len(off["words"]) != off["n"]:
        out.append("the official count is not its words'")
    if off["words"] and not S.is_subsequence(off["words"], forms[BASE]["words"]):
        out.append("the official words are not kept in order in the base")
    for f in FORMS:
        x = forms[f]
        if not (len(x["weights"]) == len(x["cores"]) == len(x["groups"]) == len(x["words"])):
            out.append(f"{f}: weights, cores, groups and words differ in number")
            continue
        try:
            want = form_frames(off, x["words"], x["groups"], x["weights"], rec["gap_ratio"], x["cores"], timing=timing)
        except ValueError as error:
            out.append(f"{f}: the rule refuses the record: {error}")
            continue
        if any(x[k] != want[k] for k in ("n", "w", "frames", "vt_frames")):
            out.append(f"{f}: not the rule's frames")
        if x["frames"] < off["frames"]:
            out.append(f"{f}: shorter than the official form")
        if timing == "tstar" and x["words"] and not floor_holds(x, rec["gap_ratio"]):
            out.append(f"{f}: a core below its floor")
        if f != BASE and x["words"] == forms[BASE]["words"] and x["groups"] == forms[BASE]["groups"] and x["frames"] != forms[BASE]["frames"]:
            out.append(f"{f}: the base's words at other frames")
    return out


def p_changes(rec: dict) -> bool:
    """P changes the sentence's words (text only)."""
    return rec["forms"][ARM]["words"] != rec["forms"][BASE]["words"]


def s_changes(rec: dict) -> bool:
    """S spells a name P leaves unsigned (text only)."""
    return rec["forms"][SPELLED]["groups"] != rec["forms"][ARM]["groups"]


def c_changes(rec: dict) -> bool:
    """C maps a clock time P leaves as it was (text only)."""
    return rec["forms"][CLOCKED]["words"] != rec["forms"][ARM]["words"]


def rule_constants() -> dict:
    return dict(components=list(P_COMPONENTS), selection={f: [t, list(c)] for f, (t, c) in SELECTION.items()}, empty_density=TVL.EMPTY_DENSITY,
                cap_ratio=TFL.CAP_RATIO, floor_fraction=TFL.FLOOR_FRACTION, single_fraction=TFL.SINGLE_FRACTION, core_margin=TFL.CORE_MARGIN,
                letter_timing=json.loads(json.dumps(VE.LETTER_TIMING)), max_letters=VE.SPELL_MAX_LETTERS, name_sources=list(MP.NAME_SOURCES),
                meaning_version=MEANING_VERSION)


# ---- the preconditions (text only, met before reading) -------------------------------------------------------------------------

def long_share(recs: list[dict], form: str) -> float:
    return float(np.mean([r["forms"][form]["frames"] > LONG_RATIO * r["official"]["frames"] for r in recs])) if recs else 0.


def length_precondition(natural: list[dict]) -> dict:
    """On the natural set (text only): R+P's share of sentences over ``LONG_RATIO`` x the official frames at most the base's plus
    ``LONG_EXTRA_MAX``."""
    arm, base = long_share(natural, ARM), long_share(natural, BASE)
    return dict(arm=round(arm, 4), base=round(base, 4), extra_max=LONG_EXTRA_MAX, sentences=len(natural),
                passes=bool(arm <= base + LONG_EXTRA_MAX + 1e-12))


def completeness(recs: list[dict], form: str) -> dict:
    """The meaning guard v2's pooled critical-item completeness of ``form`` on ``recs``: critical items, missing, uncertain, the share not
    missing, sentences incomplete, per type. Sentences the trace cannot read are counted apart (they are the same for every form)."""
    ok = [r["forms"][form]["meaning"] for r in recs if r["forms"][form]["meaning"] is not None]
    crit = sum(m["critical"] for m in ok)
    miss = sum(m["missing"] for m in ok)
    types = collections.defaultdict(lambda: dict(critical=0, missing=0, uncertain=0))
    for m in ok:
        for t, v in m["by_type"].items():
            for k in ("critical", "missing", "uncertain"):
                types[t][k] += v[k]
    return dict(sentences=len(ok), untraced=len(recs) - len(ok), critical=crit, missing=miss, uncertain=sum(m["uncertain"] for m in ok),
                complete_share=round(1 - miss / crit, 6) if crit else None, incomplete_sentences=sum(m["status"] == "incomplete" for m in ok),
                conflicts=sum(m["conflicts"] for m in ok), by_type={t: dict(v) for t, v in sorted(types.items())})


def meaning_regressions(recs: list[dict], form: str = ARM, base: str = BASE) -> list[str]:
    """Sentences where ``form`` has a critical item missing that ``base`` does not have missing, or more conflicts."""
    out = []
    for i, r in enumerate(recs):
        a, b = r["forms"][form]["meaning"], r["forms"][base]["meaning"]
        if a is None or b is None:
            continue
        if set(a["missing_items"]) - set(b["missing_items"]) or a["conflicts"] > b["conflicts"]:
            out.append(r.get("id", str(i)))
    return out


def meaning_precondition(natural: list[dict], changed: list[dict]) -> dict:
    """The meaning precondition (rule section 5), text only: on the changed subset and on the natural set R+P's completeness above the base's;
    on both, no sentence where R+P loses a critical item the base carries or adds a conflict."""
    out = {}
    for name, recs in (("changed_subset", changed), ("natural", natural)):
        a, b = completeness(recs, ARM), completeness(recs, BASE)
        out[name] = dict(arm=a, base=b, regressions=meaning_regressions(recs)[:20], regressed=len(meaning_regressions(recs)),
                         improves=bool(a["complete_share"] is not None and b["complete_share"] is not None and a["complete_share"] > b["complete_share"]))
    out["passes"] = bool(all(out[k]["improves"] and out[k]["regressed"] == 0 for k in ("changed_subset", "natural")))
    return out


def preconditions(natural: list[dict], changed: list[dict]) -> dict:
    return dict(length=length_precondition(natural), meaning=meaning_precondition(natural, changed))


def check_preconditions(natural: list[dict], changed: list[dict]) -> dict:
    out = preconditions(natural, changed)
    if not out["length"]["passes"]:
        raise SystemExit("the length precondition fails: the read does not start")
    if not out["meaning"]["passes"]:
        raise SystemExit("the meaning precondition fails (R+P does not improve the meaning guard's completeness, or regresses a sentence): "
                         "the read does not start")
    return out


# ---- the fresh sentences: four strata ----------------------------------------------------------------------------------------

def exclusions(store) -> tuple[dict, set]:
    """The timing floor and cap read's exclusions (``timing_floor_cap_read.exclusions``: every source the timed read excluded and the timed
    read's two sets) plus the texts of its three sets (pinned)."""
    from round20_lib import text_key
    texts, videos = TFC.exclusions(store)
    for name, (key, sha, n) in TSTAR_SETS.items():
        body = json.loads(G.pinned(store, (key, sha)))
        texts[name] = {text_key(r["text"]) for r in body["records"]} - {""}
        if len(texts[name]) != n:
            raise SystemExit(f"the {name} set holds {len(texts[name])} texts, not {n}")
    return texts, videos


def pool(store) -> tuple[list[dict], dict]:
    texts, videos = exclusions(store)
    return TV.eligible(M.openasl_rows(G.pinned(store, OPENASL)), texts, videos)


def draw_strata(rows: list[dict], timing) -> tuple[dict, dict]:
    """({stratum: rows}, counts). Natural: the first ``SET_SENTENCES`` in the order of SHA-256(salt | clip id), at most 2 per video. Changed:
    outside the natural clips, captions P changes (``timing(text)``), videos the natural set does not use first. Names: outside both,
    captions S changes. Clock: outside the three, captions C changes. Each later stratum puts videos no earlier stratum uses first."""
    natural = TV.draw_set(rows, n=SET_SENTENCES, per_video=PER_VIDEO, salt=SET_SALT)
    changed, c1 = TV.draw_changed(rows, natural, lambda t: p_changes(timing(t)), n=CHANGED_SENTENCES, per_video=PER_VIDEO, salt=CHANGED_SALT)
    names, c2 = TV.draw_changed(rows, natural + changed, lambda t: s_changes(timing(t)), n=NAMES_SENTENCES, per_video=PER_VIDEO, salt=NAMES_SALT)
    clock, c3 = TV.draw_changed(rows, natural + changed + names, lambda t: c_changes(timing(t)), n=CLOCK_SENTENCES, per_video=PER_VIDEO,
                                salt=CLOCK_SALT)
    return dict(natural=natural, changed=changed, names=names, clock=clock), dict(changed=c1, names=c2, clock=c3)


def stratum_payload(stratum: str, chosen: list[dict], counts: dict) -> dict:
    rules = {"natural": (f"OpenASL captions outside YouTube-ASL's videos and every video of r10, r14b and r19; one row per normalised text; no text of "
                         f"{', '.join(M.EXCLUDED)}, of the modality read's set ({M.SET_SHA[:8]}), of the timed read's sets ({TV.SET_SHA[:8]}, "
                         f"{TV.CHANGED_SHA[:8]}) or of the timing floor and cap read's sets ({TFC.SET_SHA[:8]}, {TFC.CHANGED_SHA[:8]}, "
                         f"{TFC.CAPPED_SHA[:8]}); {MIN_TOKENS}-{MAX_TOKENS} tokens; ordered by SHA-256('{SET_SALT}|' + clip id), at most "
                         f"{PER_VIDEO} per video, the first {SET_SENTENCES}"),
             "changed": (f"the natural set's pool outside its clips, captions whose R+P words are not R's, at most {PER_VIDEO} per video, videos "
                         f"the natural set does not use first, each tier ordered by SHA-256('{CHANGED_SALT}|' + clip id), the first {CHANGED_SENTENCES}"),
             "names": (f"the pool outside the natural and changed clips, captions where S spells a name, at most {PER_VIDEO} per video, videos "
                       f"neither uses first, each tier ordered by SHA-256('{NAMES_SALT}|' + clip id), the first {NAMES_SENTENCES}; report only"),
             "clock": (f"the pool outside the natural, changed and names clips, captions where C maps a clock time, at most {PER_VIDEO} per video, "
                       f"videos none of them uses first, each tier ordered by SHA-256('{CLOCK_SALT}|' + clip id), the first {CLOCK_SENTENCES}; "
                       "report only")}
    names = {"natural": SET_NAME, "changed": CHANGED_NAME, "names": NAMES_NAME, "clock": CLOCK_NAME}
    return dict(kind=f"{PROBE}-{stratum}-set", set=names[stratum], source="OpenASL v1.0 English captions (CC BY-NC-ND 4.0, research use)",
                rule=rules[stratum], pins=dict(openasl=OPENASL[1], youtube_asl_ids=M.YOUTUBE_ASL_IDS[1], modality_set=M.SET_SHA,
                                               timed_sets=[TV.SET_SHA, TV.CHANGED_SHA], tstar_sets=[TFC.SET_SHA, TFC.CHANGED_SHA, TFC.CAPPED_SHA],
                                               gate_v1=M.GATE_V1[1], gate_v2=M.GATE_V2[1],
                                               excluded={k: p[1] for k, (p, _) in M.EXCLUDED.items()},
                                               selection={f: [t, list(c)] for f, (t, c) in SELECTION.items()}),
                counts=counts, sentences=len(chosen), videos=len({r["yid"] for r in chosen}),
                records=[dict(id=f"openasl-{r['vid']}", text=r["raw-text"], video=r["yid"], split=r["split"]) for r in chosen])


def set_bytes(payload: dict) -> bytes:
    return json.dumps(payload, indent=1, sort_keys=True).encode()


def timing_memo(res: dict, b: dict, timing: str = "vt"):
    """Memoised ``timing_record``. The strata depend on words only (``p_changes``, ``s_changes``, ``c_changes``), never on the timing."""
    @functools.lru_cache(maxsize=None)
    def rec(text: str) -> dict:
        return timing_record(text, res, b, timing)
    return rec


def build_sets(store, res: dict | None = None, b: dict | None = None) -> dict:
    """{stratum: set bytes}, rebuilt from the pinned inputs."""
    rows, counts = pool(store)
    res = res or resources(store)
    b = b or S.bundle(store, res)
    TFC.check_bundle(b)
    strata, more = draw_strata(rows, timing_memo(res, b))
    return {s: set_bytes(stratum_payload(s, strata[s], counts if s == "natural" else more[s])) for s in STRATA}


SET_PINS = {"natural": ("SET_KEY", "SET_SHA", "SET_SENTENCES"), "changed": ("CHANGED_KEY", "CHANGED_SHA", "CHANGED_SENTENCES"),
            "names": ("NAMES_KEY", "NAMES_SHA", "NAMES_SENTENCES"), "clock": ("CLOCK_KEY", "CLOCK_SHA", "CLOCK_SENTENCES")}


def pin_of(stratum: str) -> tuple[str, str, int]:
    k, s, n = SET_PINS[stratum]
    return globals()[k], globals()[s], globals()[n]


def load_records(store) -> list[dict]:
    """The read's sentences, stratum by stratum in ``STRATA`` order, each with its ``stratum``."""
    out = []
    for stratum in STRATA:
        key, sha, _ = pin_of(stratum)
        if sha == "PENDING":
            raise SystemExit(f"the {stratum} set is not pinned: run sentence-set and commit its SHA-256 before any job")
        out += [dict(r, stratum=stratum) for r in json.loads(G.pinned(store, (key, sha)))["records"]]
    return out


def run_sentence_set(args) -> int:
    store = open_store(args.store)
    sets = build_sets(store)
    out = {}
    for stratum, data in sets.items():
        path = args.output_file if stratum == "natural" else f"{args.output_file}.{stratum}.json"
        with open(path, "xb") as f:
            f.write(data)
        out[stratum] = hashlib.sha256(data).hexdigest()
    print(json.dumps(dict(sets=out)), flush=True)
    return 0


def subset_records(recs: list[dict]) -> tuple[list[dict], list[dict]]:
    """(the natural set's records, the changed subset's: every changed-stratum record and every natural record P changes)."""
    natural = [r for r in recs if r.get("stratum", "natural") == "natural"]
    return natural, [r for r in recs if r.get("stratum") == "changed" or (r.get("stratum", "natural") == "natural" and p_changes(r))]


def run_inputs(args) -> int:
    """Before any spend: the GPU type, RC0's pin, every set rebuilt to its pin (stored write-once, or the stored one byte-identical), both
    preconditions under the base's timing (under both timings while the T* verdict is not stored: the smoke may run before it), the code
    digest."""
    import parent_controls as PC
    PC.check_gpu(args.expect_gpu)
    TFC.rc0_config()
    store = open_store(args.store)
    if store.exists(TSTAR_VERDICT_KEY):                  # any refusal of the base (another rule, declared too late) stops the job
        base = base_timing(store)
        timings = (base["timing"],)
    else:                                                # no T* verdict yet (a smoke may run): both bases must meet the preconditions
        base, timings = dict(timing="pending"), BASE_TIMINGS
    res = resources(store)
    b = S.bundle(store, res)
    sets = build_sets(store, res, b)
    for stratum, body in sets.items():
        key, pin, _ = pin_of(stratum)
        if hashlib.sha256(body).hexdigest() != pin:
            raise SystemExit(f"{key} rebuilt has SHA-256 {hashlib.sha256(body).hexdigest()}, not the pinned {pin}")
        if store.exists(key):
            if store.get(key) != body:
                raise SystemExit(f"{key} stands with other bytes")
        elif args.upload_set:
            store.put(key, body)
    for timing in timings:
        recs = [dict(timing_record(r["text"], res, b, timing), stratum=s) for s in ("natural", "changed") for r in json.loads(sets[s])["records"]]
        check_preconditions(*subset_records(recs))
    Path(args.set_file).write_bytes(sets["natural"])
    print(json.dumps(dict(inputs="clear", base=base["timing"], code_digest=code_digest(), sets={s: pin_of(s)[1][:8] for s in STRATA})), flush=True)
    return 0


# ---- composition and reads ---------------------------------------------------------------------------------------------------

def compose_at(b: dict, res: dict, states: dict, words, groups, frames: int, *, margin: float, sample_id: str):
    """``timing_floor_cap_read.compose_at`` (the stacked read's engine at exactly ``frames`` frames) with spelled-word ``groups`` on the job
    when a word is spelled (``round15_stage2._fitted`` then plans the letters by ``spelled_fitted_plan``)."""
    from functools import partial
    import round15_stage2 as r2
    from round20_lib import cached_material
    from signtranslator.generation.compositional import CORE_RULE
    planned = r2.plan_words(list(words), b["plan_model"], res["vocab"])
    job = dict(mode="core_crossfade", words=list(words), generate=planned["generate"], targets=planned["targets"],
               weights=planned["weights"], block="matched")
    if any(g is not None for g in groups):
        job["groups"] = list(groups)
    cores = partial(r2.sign_core, fractions=b["fractions"], margin=margin, tighten=False)
    material = cached_material(job, states, cores=cores, rule=dict(CORE_RULE, margin=margin))
    state, fp = r2.render_form(material, job, frames / TVL.FPS, b["model"], timing="sign-fitted", total_fit="pad", sample_id=sample_id)
    if fp["frames"] != frames or len(state.timestamps) != frames:
        raise SystemExit(f"composed {fp['frames']} frames, not the planned {frames}")
    return state, dict(frames=fp["frames"], fit=fp["fit"], cores=[int(x) for x in fp["cores"]],
                       windows=[len(c.timestamps) for c in material["parts"]["cores"]])


def state_key(x: dict) -> tuple:
    """Forms with equal words, groups and frames compose the same state (same draw cache, filter and plan)."""
    return tuple(x["words"]), tuple(x["groups"]), int(x["frames"])


def compose_forms(b: dict, res: dict, states: dict, sentences: list[dict], plan: dict, template) -> tuple[dict, dict]:
    """({form: [state per sentence]}, {form: [record per sentence]}): each form's words at its recorded frames (``compose_at``), the finger
    filter on every form; equal (words, groups, frames) share one state; a form with no word is the blank at its frames."""
    from signtranslator.generation.composition_v2 import finger_filter_state
    margin = float(plan["base_options"][plan["base_options"].index("--core-margin") + 1])
    hz, order = plan["finger"]
    out, rec = {f: [] for f in FORMS}, {f: [] for f in FORMS}
    for i, s in enumerate(sentences):
        done = {}
        for f in FORMS:
            x = s["forms"][f]
            key = state_key(x)
            if key not in done:
                if x["words"]:
                    st, fp = compose_at(b, res, states, x["words"], x["groups"], x["frames"], margin=margin,
                                        sample_id=f"round15-eval-{S.VARIANT}@predicted:{i}")
                    st = finger_filter_state(st, hz, order=order)
                else:
                    st, fp = S.blank_of(template, x["frames"]), dict(frames=x["frames"], fit="empty", cores=[], windows=[])
                done[key] = (st, fp)
            st, fp = done[key]
            out[f].append(st)
            rec[f].append(dict(fp, words=list(x["words"]), groups=list(x["groups"]), empty=not x["words"]))
    return out, rec


def copy_source(s: dict, form: str) -> str | None:
    """The earlier form in ``FORMS`` order whose state ``form``'s is on this sentence (equal words, groups and frames) and which is read
    itself, or None (read). The base and the decision arm come first."""
    if form == BASE:
        return None
    k = FORMS.index(form)
    for f in FORMS[:k]:
        if state_key(s["forms"][f]) == state_key(s["forms"][form]) and copy_source(s, f) is None:
            return f
    return None


def read_plan(sentences: list[dict]) -> dict:
    """{form: [sentence indices it is read on]}: the base on every sentence; every other form only where its state is no earlier form's."""
    return {f: [i for i, s in enumerate(sentences) if copy_source(s, f) is None] for f in FORMS}


def fill_copies(reads: dict, sentences: list[dict]) -> dict:
    out = {f: [None] * len(sentences) for f in FORMS}
    for f in FORMS:
        for i, s in enumerate(sentences):
            src = copy_source(s, f)
            out[f][i] = dict(reads[f][i]) if src is None else dict(reads[src][i], copied_from=src)
    return out


# ---- entries, caches, plan ---------------------------------------------------------------------------------------------------

def smoke_texts(res: dict, b: dict) -> list[dict]:
    """The smoke's sentences, How2Sign c02 train records in manifest order (no evaluation set): the first ``SMOKE_SENTENCES`` P changes,
    then the first S changes and the first C changes (each once)."""
    first, spelled, clock = [], None, None
    for r in res["manifest"]["records"]:
        if r.get("corpus") == G.H2S and r.get("partition") == "train" and r.get("signer_component") == "c02" and r.get("text"):
            rec = timing_record(r["text"], res, b, "vt")
            item = dict(id=f"smoke-{r['sign']}", text=r["text"])
            if p_changes(rec) and len(first) < SMOKE_SENTENCES:
                first.append(item)
            if spelled is None and s_changes(rec):
                spelled = item
            if clock is None and c_changes(rec):
                clock = item
            if len(first) == SMOKE_SENTENCES and spelled and clock:
                break
    out = []
    for item in first + [spelled, clock]:
        if item is not None and item not in out:
            out.append(item)
    return out


def cached_lists(store) -> dict:
    return TFC.cached_lists(store)


def entries_payload(records: list[dict], res: dict, b: dict, cached: dict, timing: str, *, smoke: bool) -> tuple[dict, dict]:
    """(entries.json, extra.json): every entry the sentences sign in any form (letters included, with its seconds) and each sentence's
    timing record; the extra list is the entries neither stored part holds, built by this read."""
    TFC.check_bundle(b)
    per, entries = [], {}
    for r in records:
        rec = timing_record(r["text"], res, b, timing)
        misses = check_timing(rec)
        if misses:
            raise SystemExit(f"{r['id']}: {misses[0]}")
        per.append(dict(id=r["id"], stratum=r.get("stratum", "natural"), **rec))
        for f in FORMS:
            for w in rec["forms"][f]["words"]:
                entries[w] = float(res["vocab"][w])
    held = {}
    for part in cached.values():
        held.update(part)
    clash = sorted(w for w in set(entries) & set(held) if float(held[w]) != entries[w])
    if clash:
        raise SystemExit(f"{clash[0]}: other seconds than the stored caches' entry lists")
    extra = {w: s for w, s in sorted(entries.items()) if w not in held}
    if not extra:
        raise SystemExit("every entry is in the stored caches: no extra cache (the job assumes one)")
    payload = dict(kind=f"{PROBE}-entries", smoke=smoke, timing=timing, entries=dict(sorted(entries.items())), extra=sorted(extra), sentences=per,
                   stacked_entries_sha256=STACKED_ENTRIES[1], timed_extra_sha256=TIMED_EXTRA[1],
                   sets=None if smoke else {s: pin_of(s)[1] for s in STRATA}, rule=rule_constants())
    return payload, dict(entries=extra)


def run_entries(args) -> int:
    store = open_store(args.store)
    res = resources(store)
    b = S.bundle(store, res)
    timing = SMOKE_TIMING if args.smoke else base_timing(store)["timing"]
    records = smoke_texts(res, b) if args.smoke else load_records(store)
    payload, extra = entries_payload(records, res, b, cached_lists(store), timing, smoke=args.smoke)
    for path, body, key in ((args.output_file, payload, args.store_key), (args.extra_file, extra, args.extra_key)):
        data = json.dumps(body, indent=1, sort_keys=True).encode()
        with open(path, "xb") as f:
            f.write(data)
        if not args.smoke:
            M.store_once(store, key, data)
    print(json.dumps(dict(entries=len(payload["entries"]), extra=len(extra["entries"]), timing=timing)), flush=True)
    return 0


def stored_caches(store, draws) -> dict:
    return TFC.stored_caches(store, draws)


def make_plan(store, *, smoke: bool = False) -> dict:
    import w2b_finger_read as W2B
    changed = TV.sampling_path_misses()
    if changed:
        raise SystemExit(f"{changed[0]} is not the sampling code the stored caches were made with: the reuse does not hold")
    c = TFC.rc0_config()
    base = dict(timing=SMOKE_TIMING, smoke=True) if smoke else base_timing(store)
    pre = None
    if not smoke:
        res = resources(store)
        b = S.bundle(store, res)
        TFC.check_bundle(b)
        recs = [dict(timing_record(r["text"], res, b, base["timing"]), stratum=r["stratum"]) for r in load_records(store)
                if r["stratum"] in ("natural", "changed")]
        pre = check_preconditions(*subset_records(recs))
    _, _, union = M.gates(store)
    draws = [SMOKE_DRAW] if smoke else list(DRAWS)
    return dict(kind=f"{PROBE}-plan", smoke=smoke, base="official", base_options=W2B.ARMS["official"], base_timing=base,
                finger=[float(c["finger_filter"]["hz"]), int(c["finger_filter"]["order"])], forms=list(FORMS), decision=list(DECISION),
                rc0_sha256=G.canonical_sha256(c), candidate_sha256=M.CANDIDATE_SHA256, rc0_switch=list(TFC.TIMED_VERDICT),
                gates=dict(v1=dict(key=M.GATE_V1[0], sha256=M.GATE_V1[1]), v2=dict(key=M.GATE_V2[0], sha256=M.GATE_V2[1]),
                           union_fix_targets_sha256=union["fix_targets_sha256"]),
                rule_constants=rule_constants(), duration=list(S.DURATION_PIN), stage2_model=S.MODEL_SHA,
                stacked_entries_sha256=STACKED_ENTRIES[1], timed_extra_sha256=TIMED_EXTRA[1], caches=stored_caches(store, draws),
                sampling_path=dict(TV.SAMPLING_SHA), draws=draws, sets=None if smoke else {s: pin_of(s)[1] for s in STRATA},
                changed_margin=CHANGED_MARGIN, long_ratio=LONG_RATIO, long_extra_max=LONG_EXTRA_MAX, preconditions=pre, nmm=False,
                meaning_guard=False)


def run_plan(args) -> int:
    from tok_probes import write_report_once
    store = open_store(args.store)
    plan = make_plan(store, smoke=args.smoke)
    write_report_once(Path(args.output_file), plan)
    if not args.smoke:
        M.store_once(store, args.store_key, Path(args.output_file).read_bytes())
    print(json.dumps(dict(plan="written", draws=len(plan["draws"]), base=plan["base_timing"]["timing"])), flush=True)
    return 0


def run_extra_prefix(args) -> int:
    folder, _ = TV.extra_folder(open_store(args.store), args.draw, PREFIX)
    print(folder, flush=True)
    return 0


def cache_misses(parts: dict, draw: int, needed, *, smoke: bool = False) -> list[str]:
    return TFC.cache_misses(parts, draw, needed, smoke=smoke)


def draw_rows(records: list[dict], sentences: list[dict], recs: dict, reads: dict) -> list[dict]:
    return [dict(id=r["id"], stratum=r.get("stratum", "natural"), official_frames=s["official"]["frames"],
                 forms={f: dict(recs[f][i], **reads[f][i]) for f in FORMS}) for i, (r, s) in enumerate(zip(records, sentences))]


def run_draw(args) -> int:
    from tok_probes import environment, write_report_once
    store = open_store(args.store)
    plan_raw, entries_raw = Path(args.plan).read_bytes(), Path(args.entries).read_bytes()
    plan, entries = json.loads(plan_raw), json.loads(entries_raw)
    if args.draw not in plan["draws"]:
        raise SystemExit(f"draw {args.draw} is not this plan's")
    if entries.get("timing") != plan["base_timing"]["timing"]:
        raise SystemExit("the entries list is not timed by the plan's base")
    res = resources(store)
    b = S.bundle(store, res)
    TFC.check_bundle(b)
    records = smoke_texts(res, b) if args.smoke else load_records(store)
    if [r["id"] for r in records] != [s["id"] for s in entries["sentences"]]:
        raise SystemExit("the entries list is not this set's")
    if [r.get("stratum", "natural") for r in records] != [s.get("stratum", "natural") for s in entries["sentences"]]:
        raise SystemExit("the entries list's strata are not this set's")
    keys = dict(stacked=(f"{S.PREFIX}/caches/draw{args.draw}/index.json", plan["caches"][str(args.draw)]["stacked"]),
                timed=(TFC.timed_key(args.draw), plan["caches"][str(args.draw)]["timed"]),
                extra=(args.extra_cache_key, args.extra_cache_sha256))
    states, indexes = {}, {}
    for part, (key, sha) in keys.items():
        st, indexes[part] = S.load_cache_states(store, key, sha)
        states.update(st)
    misses = cache_misses(indexes, args.draw, entries["entries"], smoke=args.smoke)
    if misses:
        raise SystemExit(f"draw {args.draw}: {misses[0]}")
    template = S.blank_template(store, res["manifest"])
    forms, recs = compose_forms(b, res, states, entries["sentences"], plan, template)
    texts = [r["text"] for r in records]
    todo = read_plan(entries["sentences"])
    reads = fill_copies(read_subsets(store, forms, todo, texts, args.device, template, [s.get("stratum", "natural") for s in entries["sentences"]]),
                        entries["sentences"])
    rows = draw_rows(records, entries["sentences"], recs, reads)

    def about(key, sha, index):
        st = index["settings"]
        return dict(key=key, sha256=sha, draw=st.get("draw"), samples=st.get("samples"), recipe={k: st.get(k) for k in RECIPE_KEYS},
                    entries_file=st.get("entries_file"), entries_listed=G.canonical_sha256(sorted(r["entry"] for r in index["entries"])))
    shard = dict(kind=f"{PROBE}-draw", draw=args.draw, smoke=args.smoke, plan_sha256=hashlib.sha256(plan_raw).hexdigest(),
                 entries_sha256=hashlib.sha256(entries_raw).hexdigest(), forms=list(FORMS),
                 caches={p: about(*keys[p], indexes[p]) for p in CACHE_PARTS}, sets=None if args.smoke else {s: pin_of(s)[1] for s in STRATA},
                 rows=rows, code_digest=code_digest(), rule_sha256=rule_sha256(), environment=environment())
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_report_once(out / f"run-draw{args.draw}.json", shard)
    print(json.dumps(dict(draw=args.draw, sentences=len(rows), forms=len(FORMS))), flush=True)       # counts only
    return 0


def read_subsets(store, forms: dict, todo: dict, texts: list[str], device: str, template, kinds: list[str]) -> dict:
    """``timed_vocab_read.read_subsets`` (v1's hypothesis, own and deranged likelihoods, the blank at the form's length, recogniser v2's
    recalls, the six span readings), the derangement within each stratum."""
    return TV.read_subsets(store, forms, todo, texts, device, template, kinds)


# ---- per-draw control (structure; nothing here compares with an instrument figure) ----------------------------------------------

def control_rows(shard: dict, plan: dict, entries: dict, *, draw: int, smoke: bool = False, extra_key: str | None = None) -> list[str]:
    """What must hold of one draw's read: its plan, entries, sets and order; every cache part this draw's official cache (the stored ones
    the plan's); every form on every sentence with the entries list's words and groups at the entries list's frames; each sentence's timing
    record holding the rule (``check_timing``); copies only where a form's state is its source's, with the source's reads; finite
    likelihoods."""
    misses = []
    if shard.get("plan_sha256") != plan.get("_sha256"):
        misses.append("another plan")
    if shard.get("entries_sha256") != entries.get("_sha256"):
        misses.append("another entries list")
    if shard.get("forms") != list(FORMS) or shard.get("draw") != draw or draw not in plan["draws"]:
        misses.append("another draw or other forms")
    if entries.get("timing") != (plan.get("base_timing") or {}).get("timing"):
        misses.append("the entries list is not timed by the plan's base")
    sets = {s: pin_of(s)[1] for s in STRATA}
    if not smoke and (shard.get("sets") != sets or entries.get("sets") != sets or plan.get("sets") != sets):
        misses.append("another sentence set")
    if entries.get("rule") != rule_constants() or plan.get("rule_constants") != rule_constants():
        misses.append("another rule constant")
    caches = shard.get("caches") or {}
    for part in CACHE_PARTS:
        c = caches.get(part) or {}
        want = 4 if smoke and part == "extra" else CACHE_N
        if c.get("draw") != draw or not M.official_recipe(c.get("recipe") or {}) or c.get("samples") != want:
            misses.append(f"the {part} cache is not this draw's official cache")
    for part in ("stacked", "timed"):
        if (caches.get(part) or {}).get("sha256") != (plan["caches"].get(str(draw)) or {}).get(part):
            misses.append(f"the {part} cache is not the plan's")
    if (caches.get("timed") or {}).get("entries_file") != TIMED_EXTRA[1]:
        misses.append("the timed cache is not built from the timed read's extra list")
    extra = caches.get("extra") or {}
    if not smoke and extra.get("key") != (extra_key or f"{PREFIX}/caches/draw{draw}/index.json"):
        misses.append("the extra cache is not this read's accepted cache of this draw (the lowest-n complete caches/draw<K>[-r<n>]/)")
    if extra.get("entries_listed") != G.canonical_sha256(sorted(entries.get("extra") or [])):
        misses.append("the extra cache does not hold exactly the entries list's extra entries")
    expected = {s["id"]: s for s in entries["sentences"]}
    rows = shard.get("rows") or []
    if [r.get("id") for r in rows] != [s["id"] for s in entries["sentences"]]:
        misses.append("not the set's sentences in order")
    for row in rows:
        forms, want = row.get("forms") or {}, expected.get(row.get("id"))
        if want is None or row.get("stratum") != want.get("stratum", "natural") or sorted(forms) != sorted(FORMS):
            misses.append(f"{row.get('id')}: a form missing, or not its stratum")
            continue
        if row.get("official_frames") != want["official"]["frames"]:
            misses.append(f"{row['id']}: not the entries list's official frames")
        for m in check_timing(want):
            misses.append(f"{row['id']}: {m}")
        for f, x in forms.items():
            w = want["forms"][f]
            if not all(np.isfinite(float(x.get(k) if x.get(k) is not None else np.nan)) for k in ("own", "deranged", "blank_own")):
                misses.append(f"{row['id']} {f}: a likelihood is missing")
            if x.get("words") != w["words"] or x.get("groups") != w["groups"]:
                misses.append(f"{row['id']} {f}: other words or groups than the entries list's")
            if x.get("frames") != w["frames"]:
                misses.append(f"{row['id']} {f}: not at the entries list's frames")
            elif x.get("cores") != (plan_cores(w["weights"], w["groups"], want["gap_ratio"], x["frames"]) if w["words"] else []):
                misses.append(f"{row['id']} {f}: the rendered cores are not the plan's")
            if [k for k, g in zip(x.get("windows") or [], w["groups"]) if g is None] != [c for c, g in zip(w["cores"], w["groups"]) if g is None] \
                    or len(x.get("windows") or []) != len(w["words"]):
                misses.append(f"{row['id']} {f}: the resampled core windows are not the recorded cores")
        for f in FORMS:
            src = copy_source(want, f)
            if (forms[f].get("copied_from") or None) != src:
                misses.append(f"{row['id']} {f}: copied where its state is not its source's, or read where it is")
            elif src is not None and any(forms[f].get(k) != forms[src].get(k) for k in READ_KEYS):
                misses.append(f"{row['id']} {f}: its copied reads are not {src}'s")
    if not rows:
        misses.append("no sentence")
    return misses


def run_control(args) -> int:
    from tok_probes import environment, write_report_once
    plan = json.loads(Path(args.plan).read_bytes())
    plan["_sha256"] = hashlib.sha256(Path(args.plan).read_bytes()).hexdigest()
    entries = json.loads(Path(args.entries).read_bytes())
    entries["_sha256"] = hashlib.sha256(Path(args.entries).read_bytes()).hexdigest()
    shard = json.loads((Path(args.dir) / f"run-draw{args.draw}.json").read_bytes())
    extra_key = None if args.smoke else TV.complete_extra(open_store(args.store), args.draw, PREFIX)
    misses = control_rows(shard, plan, entries, draw=args.draw, smoke=args.smoke, extra_key=extra_key)
    if not args.smoke and extra_key is None:
        misses.append("no complete extra cache of this draw")
    out = dict(kind=f"{PROBE}-control", draw=args.draw, smoke=args.smoke, reproduced=not misses, misses=misses[:50], missed=len(misses),
               code_digest=code_digest(), rule_sha256=rule_sha256(), environment=environment(), plan_sha256=plan["_sha256"],
               extra_cache=extra_key)
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(control=args.draw, reproduced=out["reproduced"], missed=len(misses))), flush=True)
    if misses and getattr(args, "void_prefix", None) and not args.smoke:
        store = open_store(args.store)
        key = f"{args.void_prefix.rstrip('/')}/draw{args.draw}-{code_digest()}.json"
        if not store.exists(key):
            store.put(key, json.dumps(out, indent=1, sort_keys=True).encode())
    return 0 if not misses else 3


def run_smoke_check(args) -> int:
    """Per pod, before anything else: a10's stored D20 composition reproduced by the engine (``timing_floor_cap_read.run_smoke_check``)
    with this read's store."""
    import types
    real = TFC.open_store
    try:
        TFC.open_store = open_store
        return TFC.run_smoke_check(types.SimpleNamespace(store=args.store, output_file=args.output_file, device=args.device))
    finally:
        TFC.open_store = real


# ---- the verdict -----------------------------------------------------------------------------------------------------------------

def values(shards: dict, form: str, field: str, idx) -> np.ndarray:
    return TFC.values(shards, form, field, idx)


def wrist_means(shards: dict, form: str, idx) -> dict:
    return TFC.wrist_means(shards, form, idx)


def resamples_of(records: list[dict], idx, boot: int):
    return M.resamples(len(DRAWS), [records[i]["video"] for i in idx], boot)


def compare(shards: dict, records: list[dict], arm: str, base: str, idx, *, boot: int, report_only: bool) -> dict:
    """One arm against one base on the sentences ``idx``, paired per draw and sentence; every bound the two-way bootstrap over the draws and
    those sentences' videos; the checks the primary's (``NI_MARGIN`` on the margin)."""
    rs = resamples_of(records, idx, boot)

    def diff(field, level=ALPHA):
        return M.twoway(values(shards, arm, field, idx) - values(shards, base, field, idx), rs, level=level)
    lik = diff("margin")
    spec = diff("specific")
    spot = diff("spotting")
    hyps = {f: [[shards[k]["rows"][i]["forms"][f]["hypothesis"] for i in idx] for k in DRAWS] for f in (arm, base)}
    bleu = M.twoway_bleu(hyps[arm], hyps[base], [records[i]["text"] for i in idx], rs, level=ALPHA)
    wrist = S.wrist_floor(wrist_means(shards, base, idx), wrist_means(shards, arm, idx))
    checks = dict(non_inferior=bool(lik["lower_adjusted"] > -NI_MARGIN), bleu_guard=bool(bleu["lower_adjusted"] > -BLEU_MARGIN),
                  spotting_guard=bool(spot["ci95"][0] > SPOT_FLOOR), sentence_specific=bool(spec["lower_adjusted"] > -SPECIFIC_MARGIN),
                  wrist_floor=wrist["passes"])
    return dict(arm=arm, base=base, units="draws and videos", sentences=len(idx), checks=checks, passes=all(checks.values()),
                superior=bool(all(checks.values()) and lik["lower_adjusted"] > 0.), likelihood_margin=lik, sentence_specific=spec,
                spotting=spot, bleu=bleu, wrist=wrist, raw_own=diff("own"), raw_blank=diff("blank_own"), report_only=report_only)


def margin_only(shards: dict, records: list[dict], arm: str, base: str, idx, *, boot: int) -> dict:
    if not idx:
        return dict(arm=arm, base=base, sentences=0)
    rs = resamples_of(records, idx, boot)

    def diff(field):
        return M.twoway(values(shards, arm, field, idx) - values(shards, base, field, idx), rs, level=ALPHA)
    return dict(arm=arm, base=base, sentences=len(idx), likelihood_margin=diff("margin"), sentence_specific=diff("specific"), raw_own=diff("own"),
                raw_blank=diff("blank_own"))


def differs(row: dict, a: str, b: str) -> bool:
    x, y = row["forms"][a], row["forms"][b]
    return (x["words"], x["groups"], x["frames"]) != (y["words"], y["groups"], y["frames"])


def strata(shards: dict) -> dict:
    """{name: sentence indices}: natural; changed subset (every changed-stratum sentence and every natural sentence whose R+P words are not
    R's); names and clock strata; and, over every stratum, the sentences each report form changes against its reference."""
    rows = shards[DRAWS[0]]["rows"]
    words = lambda r, f: r["forms"][f]["words"]   # noqa: E731
    return dict(natural=[i for i, r in enumerate(rows) if r["stratum"] == "natural"],
                changed=[i for i, r in enumerate(rows) if r["stratum"] == "changed" or (r["stratum"] == "natural" and words(r, ARM) != words(r, BASE))],
                names=[i for i, r in enumerate(rows) if r["stratum"] == "names"],
                clock=[i for i, r in enumerate(rows) if r["stratum"] == "clock"],
                c_changes=[i for i, r in enumerate(rows) if differs(r, CLOCKED, ARM)],
                s_changes=[i for i, r in enumerate(rows) if differs(r, SPELLED, ARM)])


def length_read(shards: dict, idx) -> dict:
    """Text only, on the sentences ``idx``: each form's mean frames, its density counting letters as entries and counting a spelled word
    once, its frames over the official frames (median, p95, p99, max) and its share over ``LONG_RATIO`` x the official frames."""
    rows = [shards[DRAWS[0]]["rows"][i] for i in idx]
    out = {}
    for f in FORMS:
        fr = np.array([r["forms"][f]["frames"] for r in rows], float)
        ratio = fr / np.array([r["official_frames"] for r in rows], float)
        d = np.array([TVL.density(len(r["forms"][f]["words"]), r["forms"][f]["frames"]) for r in rows])
        du = np.array([TVL.density(lexical_units(r["forms"][f]["words"], r["forms"][f]["groups"]), r["forms"][f]["frames"]) for r in rows])
        out[f] = dict(frames_mean=round(float(fr.mean()), 2), density_mean=round(float(d.mean()), 4), unit_density_mean=round(float(du.mean()), 4),
                      ratio=dict(median=round(float(np.median(ratio)), 4), p95=round(float(np.percentile(ratio, 95)), 4),
                                 p99=round(float(np.percentile(ratio, 99)), 4), max=round(float(ratio.max()), 4)),
                      long_share=round(float(np.mean(ratio > LONG_RATIO)), 4))
    return out


def void_reasons(plan: dict, shards: dict, controls: dict, records: list[dict], *, entries_sha256: str | None = None,
                 extra_sha256: str | None = None, extra_keys: dict | None = None) -> list[str]:
    """Why the stored draws cannot be read together (``timing_floor_cap_read.void_reasons`` with this read's forms): a control that did not
    hold; a smoke; another plan; not the sets' sentences in order or strata; another entries list than the stored one; an extra cache built
    from another list than the stored one or not the draw's accepted one; any form's words, groups, frames or blank likelihoods differing
    between draws (another environment)."""
    signs, kinds = [r["id"] for r in records], [r["stratum"] for r in records]
    wrong, first = [], None
    for k in sorted(shards):
        c, sh = controls.get(k) or {}, shards[k]
        if c.get("reproduced") is not True:
            wrong.append(f"draw {k}: its control did not hold")
        if c.get("smoke") or sh.get("smoke"):
            wrong.append(f"draw {k}: a smoke's read")
        if c.get("plan_sha256") != plan.get("_sha256") or sh.get("plan_sha256") != plan.get("_sha256"):
            wrong.append(f"draw {k}: read under another plan")
        if [r["id"] for r in sh["rows"]] != signs or [r.get("stratum") for r in sh["rows"]] != kinds:
            wrong.append(f"draw {k}: not the fresh sets in their order")
            continue
        if entries_sha256 is not None and sh.get("entries_sha256") != entries_sha256:
            wrong.append(f"draw {k}: read from another entries list than the stored inputs/entries.json")
        if extra_sha256 is not None and ((sh.get("caches") or {}).get("extra") or {}).get("entries_file") != extra_sha256:
            wrong.append(f"draw {k}: its extra cache was built from another list than the stored inputs/extra.json")
        if extra_keys is not None and (((sh.get("caches") or {}).get("extra") or {}).get("key") != extra_keys.get(k)
                                       or c.get("extra_cache") != extra_keys.get(k)):
            wrong.append(f"draw {k}: its extra cache is not the draw's accepted (lowest-n complete) one")
        shape = [[(r["forms"][f]["words"], r["forms"][f].get("groups"), r["forms"][f]["frames"]) for f in FORMS] + [r.get("official_frames")]
                 for r in sh["rows"]]
        blank = [[r["forms"][f]["blank_own"] for f in FORMS] for r in sh["rows"]]
        if first is None:
            first = (k, blank, shape)
        else:
            if shape != first[2]:
                wrong.append(f"draw {k}: the forms' words or lengths differ from draw {first[0]}'s")
            if any(abs(a - b) > LIKELIHOOD_TOLERANCE for x, y in zip(blank, first[1]) for a, b in zip(x, y)):
                wrong.append(f"draw {k}: the blank's likelihoods differ from draw {first[0]}'s (another environment)")
    return wrong


def verdict(plan: dict, shards: dict, controls: dict, records: list[dict], set_counts: dict, *, declared: str, entries: dict, boot: int = BOOT,
            entries_sha256: str | None = None, extra_sha256: str | None = None, extra_keys: dict | None = None) -> dict:
    """The rule's verdict (section 5 of reports/meaning_pack_rule.md). ``records``: the four strata in order, each with its ``stratum``;
    ``entries``: the stored entry list (its timing records carry the meaning records). Refused: controls under another rule, draws read by
    more than one code or by other code than this, a draw missing, the strata not their declared sizes, a precondition failing on the stored
    records. Void (written, nothing adopted): as ``void_reasons``. The primary and its guards read the natural set; the changed-subset guard
    every sentence P changes in the natural set and the changed stratum; the names and clock strata are report only."""
    present = [k for k in DRAWS if k in shards and k in controls]
    other_rule = [k for k in present if controls[k].get("rule_sha256") != declared]
    if other_rule:
        raise SystemExit(f"draw {other_rule[0]}: its control names rule {controls[other_rule[0]].get('rule_sha256')}, not the declared {declared}")
    digests = {controls[k].get("code_digest") for k in present}
    if present and digests != {code_digest()}:
        raise SystemExit(f"the draws were read by code {sorted(map(str, digests))}, not this code {code_digest()}")
    out = dict(kind=f"{PROBE}-verdict", forms=list(FORMS), decision=list(DECISION), components=list(P_COMPONENTS),
               candidate="RC0's words with the meaning pack P (the modality mapping with its inability fallback) at the base's timing",
               base_timing=plan.get("base_timing"), draws=list(DRAWS), draws_read=present, sentences=len(records), code_digest=code_digest(),
               note=NOT_DECIDED, set_counts=set_counts, plan_sha256=plan.get("_sha256"),
               rule=dict(sha256=rule_sha256(), declared_sha256=declared, declared_utc=declared_time(), ni_margin=NI_MARGIN,
                         changed_margin=CHANGED_MARGIN, changed_specific_margin=CHANGED_SPECIFIC_MARGIN, specific_margin=SPECIFIC_MARGIN, bleu_margin=BLEU_MARGIN, spotting_floor=SPOT_FLOOR,
                         long_ratio=LONG_RATIO, long_extra_max=LONG_EXTRA_MAX, alpha_one_sided=ALPHA, bootstrap=boot, **rule_constants()))
    void = void_reasons(plan, {k: shards[k] for k in present}, controls, records, entries_sha256=entries_sha256, extra_sha256=extra_sha256,
                        extra_keys=extra_keys)
    missing = [k for k in DRAWS if k not in present]
    if void:
        return dict(out, void=True, void_reasons=void, missing_draws=missing, adopted=False, outcome="void: P is not adopted; not retried")
    if missing:
        raise SystemExit(f"draws {missing[:5]} are not final: no verdict")
    sizes = {s: sum(r["stratum"] == s for r in records) for s in STRATA}
    if sizes != {s: pin_of(s)[2] for s in STRATA}:
        raise SystemExit(f"strata of {sizes}, not the declared {({s: pin_of(s)[2] for s in STRATA})}")
    pre = preconditions(*subset_records([s for s in entries["sentences"] if s["stratum"] in ("natural", "changed")]))
    if not (pre["length"]["passes"] and pre["meaning"]["passes"] and (plan.get("preconditions") or {}).get("meaning", {}).get("passes")
            and (plan.get("preconditions") or {}).get("length", {}).get("passes")):
        raise SystemExit("a precondition does not hold on the plan or on the stored records: the read should not have started")
    idx = strata(shards)
    primary = compare(shards, records, *DECISION, idx["natural"], boot=boot, report_only=False)
    sub = margin_only(shards, records, *DECISION, idx["changed"], boot=boot)
    sub["passes"] = bool(sub["likelihood_margin"]["lower_adjusted"] > -CHANGED_MARGIN)
    sub["specific_passes"] = bool(sub["sentence_specific"]["lower_adjusted"] > -CHANGED_SPECIFIC_MARGIN)
    checks = dict(primary["checks"], changed_subset=sub["passes"], changed_subset_specific=sub["specific_passes"])
    primary = dict(primary, checks=checks, passes=all(checks.values()),
                   superior=bool(all(checks.values()) and primary["likelihood_margin"]["lower_adjusted"] > 0.), changed_subset=sub)
    report = {"changed: R+P against R, every guard": compare(shards, records, ARM, BASE, idx["changed"], boot=boot, report_only=True),
              "C changes, every stratum: R+P+C against R+P (the clock's increment)": margin_only(shards, records, CLOCKED, ARM, idx["c_changes"],
                                                                                                    boot=boot),
              "clock stratum: R+P+C against R+P": margin_only(shards, records, CLOCKED, ARM, idx["clock"], boot=boot),
              "natural: R+P+C against R": compare(shards, records, CLOCKED, BASE, idx["natural"], boot=boot, report_only=True),
              "S changes, every stratum: R+P+S against R+P (spelling's increment)": margin_only(shards, records, SPELLED, ARM, idx["s_changes"],
                                                                                                 boot=boot),
              "names stratum: R+P+S against R+P, every guard": compare(shards, records, SPELLED, ARM, idx["names"], boot=boot, report_only=True)
              if idx["names"] else None,
              "natural: R+P+S against R": compare(shards, records, SPELLED, BASE, idx["natural"], boot=boot, report_only=True)}
    rs = resamples_of(records, idx["natural"], boot)
    levels = {f: M.twoway(values(shards, f, "margin", idx["natural"]), rs, level=ALPHA) for f in FORMS}
    adopted = primary["passes"]
    return dict(out, void=False, primary=primary, report_only=report, preconditions_met_before_reading=dict(plan["preconditions"], on_the_read=pre),
                lengths={s: length_read(shards, i) for s, i in idx.items() if i}, subsets={s: len(i) for s, i in idx.items()},
                headline=dict(difference=primary["likelihood_margin"], forms=levels, superiority_claimed=primary["superior"]), adopted=adopted,
                estimand=("the pool-wide effect on fresh OpenASL captions (natural set); the changed-subset guard: the effect on captions P "
                          "changes (natural and changed strata); the names and clock strata: report only"),
                outcome=("R+P passes: P, the modality mapping with its inability fallback, may join the base (non-inferior" + (", superior on the duration-matched margin"
                                                                                                     if primary["superior"] else "")
                         + "); a configuration that switches it on must cite this verdict" if adopted else "R+P fails: the base stays without P"))


def run_verdict(args) -> int:
    from tok_probes import write_report_once
    declared = check_declared(args.declared_sha)
    if args.bootstrap != BOOT:
        raise SystemExit(f"--bootstrap {args.bootstrap}: a declared verdict reads the rule's {BOOT} resamples")
    store = open_store(args.store)
    base = args.prefix.rstrip("/") + "/"
    if store.exists(f"{base}verdict.json"):
        raise SystemExit("the verdict stands (write-once)")
    plan_raw = store.get(f"{base}inputs/plan.json")
    if plan_raw != json.dumps(make_plan(store), indent=1, sort_keys=True, default=float).encode():
        raise SystemExit("the stored plan is not the plan this code makes now")
    plan = dict(json.loads(plan_raw), _sha256=hashlib.sha256(plan_raw).hexdigest())
    records = load_records(store)
    counts = {s: json.loads(G.pinned(store, pin_of(s)[:2]))["counts"] for s in STRATA}
    entries_raw = store.get(f"{base}inputs/entries.json")
    entries_sha = hashlib.sha256(entries_raw).hexdigest()
    extra_sha = hashlib.sha256(store.get(f"{base}inputs/extra.json")).hexdigest()
    shards, controls = {}, {}
    for k in DRAWS:
        folder = f"{base}draws/draw{k}/"
        if not store.exists(folder + "control.json"):
            continue
        shards[k] = json.loads(store.get(f"{folder}run-draw{k}.json"))
        controls[k] = json.loads(store.get(folder + "control.json"))
    extra_keys = {k: TV.complete_extra(store, k, PREFIX) for k in DRAWS}
    out = dict(verdict(plan, shards, controls, records, counts, declared=declared, entries=json.loads(entries_raw), boot=args.bootstrap,
                       entries_sha256=entries_sha, extra_sha256=extra_sha, extra_keys=extra_keys), declared_rule_sha256=declared)
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(verdict="written", void=out["void"])), flush=True)          # no figure, no adoption
    return 2 if out["void"] else 0


# ---- power: the planning model from the timed read's stored verdict -----------------------------------------------------------

#: The timed read's report-only "B+F+Vt+M against B+F+Vt" (its verdict 09c0d858, as recorded in docs/MODEL_CARD.md section 9): the modality
#: mapping alone on the natural set, +0.0011 with one-sided 97.5% lower bound -0.0015, i.e. a two-way SE of 0.00133 over 800 sentences of
#: which 75 changed (an unchanged sentence's difference is exactly 0). All of the variance sits on the 75: SE 0.0142 on them, a sentence SD
#: of 0.123 (draw share not separable: conservatively all of it on sentences; it then shrinks with more sentences only through the
#: simulation's draw term). Beside it, the timed read's changed subset "B+F+Vt against B" (451 sentences, +0.111, lower bound +0.093: SE
#: 0.0092, a sentence SD of 0.195): word changes of the free fixes, the ``x1.6`` stress.
M_PLANNING = dict(natural=800, changed=75, difference=.0011, lower=-.0015)
V_PLANNING = dict(changed=451, difference=.111, lower=.093)
#: The timed read's sentence-specific margin, B+F+Vt against B on its natural set (+0.0089, lower bound +0.0040; docs/MODEL_CARD.md
#: section 9): 81 of its 800 sentences changed (10.1%), all of the variance on them.
SPEC_PLANNING = dict(natural=800, changed=81, difference=.0089, lower=.0040)
#: Sentence-level correlation of the margin and sentence-specific effects (``modality_read.PLANNING``'s planning value).
SPEC_CORRELATION = M.PLANNING["specific_correlation"]
#: The draw component: the stacked read's changed-sentence planning figure (``timed_vocab_read.CHANGED_PLANNING``: the SD of the 32
#: per-draw means over its 36 changed sentences), not shrunk for more sentences (conservative).
DRAW_SD = TV.CHANGED_PLANNING["per_draw_sd"]


def planning_sd() -> dict:
    """The sentence SDs: M's margin (the timed read's M arm, without the CANNOT fallback: its natural-set SE scaled to the 75 changed
    sentences, times sqrt(75)); V's margin (the timed read's changed subset: SE times sqrt(451)); V's sentence-specific margin (its natural SE
    scaled to the 81 changed, times sqrt(81)); the draw SD (``DRAW_SD``)."""
    se_nat = (M_PLANNING["difference"] - M_PLANNING["lower"]) / 1.96
    se_m = se_nat * M_PLANNING["natural"] / M_PLANNING["changed"]
    se_v = (V_PLANNING["difference"] - V_PLANNING["lower"]) / 1.96
    se_s = (SPEC_PLANNING["difference"] - SPEC_PLANNING["lower"]) / 1.96 * SPEC_PLANNING["natural"] / SPEC_PLANNING["changed"]
    return dict(sentence_sd=round(se_m * math.sqrt(M_PLANNING["changed"]), 5), v_sentence_sd=round(se_v * math.sqrt(V_PLANNING["changed"]), 5),
                specific_sd=round(se_s * math.sqrt(SPEC_PLANNING["changed"]), 5), draw_sd=DRAW_SD, se_natural_m=round(se_nat, 6),
                se_changed_m=round(se_m, 6), se_changed_v=round(se_v, 6), se_changed_specific=round(se_s, 6))


def simulate(*, sentences: int, changed_share: float, changed: int, draws: int = len(DRAWS), truth: float = 0., sd: float, draw_sd: float,
             spec_sd: float | None = None, rho: float = SPEC_CORRELATION, reps: int = 1000, boot: int = 1000, seed: int = 0) -> dict:
    """Simulated reads decided as the verdict decides (``timing_floor_cap_read.simulate``'s model): the natural set (``sentences``, a
    ``changed_share`` of them changed; an unchanged sentence's difference is exactly 0) and the changed subset (``changed`` sentences). Per
    changed sentence and draw D = truth + s_i + d_u: s_i with SD ``sd``, 20% shared by a video's sentences; d_u with SD ``draw_sd``. With
    ``spec_sd``, the sentence-specific margin on the changed subset as well (truth 0; its sentence effects correlated ``rho`` with the
    margin's), and the joint pass of P1 and both changed-subset guards."""
    rng = np.random.default_rng(seed)
    nat_clusters = M.planned_clusters(sentences, int(round(sentences * .67)))
    ch_clusters = M.planned_clusters(changed, int(round(changed * .67)))
    n_ch = int(round(sentences * changed_share))
    hits = dict(p1=0, changed_guard=0, level=0, specific_guard=0, joint=0)
    ses = []
    for k in range(reps):
        rs_n, rs_c = M.resamples(draws, nat_clusters, boot, seed=k), M.resamples(draws, ch_clusters, boot, seed=10 ** 6 + k)

        def effects(clusters):
            of = np.asarray(clusters)
            return rng.normal(0, np.sqrt(.2), of.max() + 1)[of] + rng.normal(0, np.sqrt(.8), len(of))

        def matrix(z, sd_, mask, t):
            return (t + sd_ * z[None, :] + rng.normal(0, draw_sd, draws)[:, None]) * mask[None, :]
        nat = matrix(effects(nat_clusters), sd, (np.arange(sentences) < n_ch).astype(float), truth)
        z = effects(ch_clusters)
        ch = matrix(z, sd, np.ones(changed), truth)
        p1 = M.twoway(nat, rs_n, level=ALPHA)["lower_adjusted"] > -NI_MARGIN
        r = M.twoway(ch, rs_c, level=ALPHA)
        guard = r["lower_adjusted"] > -CHANGED_MARGIN
        spec_ok = True
        if spec_sd is not None:
            zs = rho * z + np.sqrt(1 - rho ** 2) * effects(ch_clusters)
            spec_ok = M.twoway(matrix(zs, spec_sd, np.ones(changed), 0.), rs_c, level=ALPHA)["lower_adjusted"] > -CHANGED_SPECIFIC_MARGIN
        hits["p1"] += p1
        hits["changed_guard"] += guard
        hits["level"] += r["lower_adjusted"] > truth
        hits["specific_guard"] += spec_ok
        hits["joint"] += p1 and guard and spec_ok
        ses.append(r["se"])
    return dict({k: round(v / reps, 4) for k, v in hits.items()}, se=round(float(np.mean(ses)), 5), sentences=sentences,
                changed_share=changed_share, changed=changed, truth=truth, sd=sd, spec_sd=spec_sd, draw_sd=draw_sd, reps=reps, boot=boot)


def run_power(args) -> int:
    from tok_probes import write_report_once
    fig = planning_sd()
    scale = fig["specific_sd"] / fig["v_sentence_sd"]                    # the sentence-specific spread per unit of the margin's
    out = {}
    for n in [int(x) for x in args.changed.split(",")]:
        for name, sd in (("m", fig["sentence_sd"]), ("v", fig["v_sentence_sd"]), ("m_x2", 2 * fig["sentence_sd"])):
            for truth in (0., -.02, -.03):
                key = f"changed{n}-{name}-truth{truth:g}"
                out[key] = simulate(sentences=SET_SENTENCES, changed_share=args.share, changed=n, truth=truth, sd=sd, draw_sd=fig["draw_sd"],
                                    spec_sd=sd * scale, reps=args.reps, boot=args.boot)
                print(key, {x: out[key][x] for x in ("p1", "changed_guard", "specific_guard", "joint", "level", "se")}, flush=True)
    write_report_once(Path(args.output_file), dict(kind=f"{PROBE}-power", level=ALPHA, margin=NI_MARGIN, changed_margin=CHANGED_MARGIN,
                                                   changed_specific_margin=CHANGED_SPECIFIC_MARGIN, specific_correlation=SPEC_CORRELATION,
                                                   planning=dict(M_PLANNING, v=V_PLANNING, specific=SPEC_PLANNING, figures=fig), results=out))
    return 0


# ---- the derivation: How2Sign c02/c04 train text and ASLLRP train timings, no instrument ---------------------------------------

#: W5's density-speed fit (reports/timed_vocab_rule.md section 1): raw pooled wrist speed, shoulder widths per second, per entry per second.
W5_SLOPE = TFC.W5_SLOPE


def asllrp_letters(store) -> dict:
    """ASLLRP train (never val or test) fingerspelled signs (gloss ``fs-``, two letters or more, timed): seconds per letter by word length,
    beside the lexical signs' seconds; their ratio is the data's letter-to-sign time."""
    import asllrp_gloss_corpus as agc
    import round15_stage2_fit as fit
    parsed, _ = fit.load_inputs(store, G.R10[0], G.R10[1])
    records, _ = agc.build_corpus(parsed["utterances"], parsed["pairs"])
    per, lexical = collections.defaultdict(list), []
    for r in records:
        if r["partition"] != "train":
            continue
        for s in r["signs"]:
            if s["start"] is None or s["end"] is None:
                continue
            if s["gloss"].startswith("fs-"):
                letters = re.sub(r"[^A-Za-z]", "", s["gloss"][3:])
                if len(letters) >= 2:
                    per[str(min(len(letters), 5))].append((s["end"] - s["start"]) / len(letters))
                    per["all"].append((s["end"] - s["start"]) / len(letters))
            elif s["sign_type"] == "Lexical Signs":
                lexical.append(s["end"] - s["start"])
    q = lambda v: dict(n=len(v), **{f"p{p}": round(float(np.percentile(v, p)), 4) for p in (10, 25, 50, 75, 90)}) if v else dict(n=0)  # noqa: E731
    return dict(seconds_per_letter={k: q(v) for k, v in sorted(per.items())}, lexical_seconds=q(lexical),
                letter_over_sign=round(float(np.median(per["all"]) / np.median(lexical)), 4) if per["all"] and lexical else None)


def derivation(texts: list[str], res: dict, b: dict) -> dict:
    """Text-only figures on How2Sign c02/c04 train text: per form the meaning guard v2's completeness per type, the sentences changed, the
    pack's rows, density (letters as entries and a spelled word once) and W5's predicted wrist effect against the base, frames over the
    official frames; letter timing as planned against the base's lexical plan weights."""
    recs = []
    pack = {f: collections.Counter() for f in FORMS}
    for t in texts:
        rec = timing_record(t, res, b, "vt")
        recs.append(rec)
        for f in FORMS:
            rows, _, _ = selection(t, res, f)
            pack[f].update(MP.pack_statistics(rows))
    out = dict(sentences=len(recs), forms={})
    base_d = np.array([TVL.density(len(r["forms"][BASE]["words"]), r["forms"][BASE]["frames"]) for r in recs])
    for f in FORMS:
        fr = np.array([r["forms"][f]["frames"] for r in recs], float)
        f0 = np.array([r["official"]["frames"] for r in recs], float)
        d = np.array([TVL.density(len(r["forms"][f]["words"]), r["forms"][f]["frames"]) for r in recs])
        du = np.array([TVL.density(lexical_units(r["forms"][f]["words"], r["forms"][f]["groups"]), r["forms"][f]["frames"]) for r in recs])
        ch = np.array([(r["forms"][f]["words"], r["forms"][f]["groups"]) != (r["forms"][BASE]["words"], r["forms"][BASE]["groups"]) for r in recs])
        out["forms"][f] = dict(changed=int(ch.sum()), changed_share=round(float(ch.mean()), 4), pack_rows=dict(pack[f]),
                               meaning=completeness(recs, f), meaning_changed=completeness([r for r, c in zip(recs, ch) if c], f),
                               regressions=len(meaning_regressions(recs, f)),
                               density_mean=round(float(d.mean()), 4), unit_density_mean=round(float(du.mean()), 4),
                               density_vs_base=round(float((d - base_d).mean()), 4), unit_density_vs_base=round(float((du - base_d).mean()), 4),
                               rising_share=round(float(np.mean(d > base_d + 1e-9)), 4), unit_rising_share=round(float(np.mean(du > base_d + 1e-9)), 4),
                               predicted_wrist_raw_pooled=round(W5_SLOPE * float((d - base_d).mean()), 4),
                               predicted_wrist_raw_pooled_units=round(W5_SLOPE * float((du - base_d).mean()), 4),
                               predicted_wrist_changed=round(W5_SLOPE * float((d - base_d)[ch].mean()), 4) if ch.any() else 0.,
                               predicted_wrist_changed_units=round(W5_SLOPE * float((du - base_d)[ch].mean()), 4) if ch.any() else 0.,
                               seconds_added_where_changed=round(float((fr - np.array([r["forms"][BASE]["frames"] for r in recs]))[ch].mean() / 24), 4)
                               if ch.any() else 0.,
                               ratio_p95=round(float(np.percentile(fr / f0, 95)), 4), ratio_max=round(float((fr / f0).max()), 4),
                               long_share=round(float(np.mean(fr > LONG_RATIO * f0)), 4))
    lex = [w for r in recs for w, g in zip(r["forms"][BASE]["weights"], r["forms"][BASE]["groups"]) if g is None]
    spelled = [r for r in recs if any(g is not None for g in r["forms"][SPELLED]["groups"])]
    rates = []
    for r in spelled:
        x = r["forms"][SPELLED]
        plan = VE.spelled_fitted_plan(x["weights"], x["groups"], r["gap_ratio"], x["frames"] / 24)
        rates.append(plan["spelled"]["letters_per_second"])
    out["letters"] = dict(base_lexical_plan_weight_median=round(float(np.median(lex)), 4) if lex else None,
                          letter_weight=dict({str(n): round(VE.letter_seconds(n), 4) for n in (3, 4, 5)}, between=round(VE.LETTER_TIMING["between"], 5)),
                          planned_letter_over_sign={str(n): round(VE.letter_seconds(n) / float(np.median(lex)), 4) for n in (3, 4, 5)} if lex else None,
                          realised_letters_per_second={f"p{p}": round(float(np.percentile(rates, p)), 3) for p in (10, 50, 90)} if rates else None,
                          spelled_sentences=len(spelled))
    return out


def run_derive(args) -> int:
    import meaning_trace_report as MTR
    from tok_probes import write_report_once
    store = open_store(args.store)
    res = resources(store)
    b = S.bundle(store, res)
    TFC.check_bundle(b)
    texts, source = MTR.how2sign_train_texts(store)
    texts = list(dict.fromkeys(texts))
    if args.limit:
        texts = texts[:args.limit]
    out = dict(kind=f"{PROBE}-derivation", source=dict(source, distinct_traced=len(texts), note="How2Sign realigned train CSV, signers c02 and c04 "
                                                       "(text only; no instrument)"),
               asllrp_letters=asllrp_letters(store), **derivation(texts, res, b), code_digest=code_digest())
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(derived=args.output_file, sentences=out["sentences"])), flush=True)
    return 0


# ---- the dry run: real R2, read-only, counts only -----------------------------------------------------------------------------

def run_dry_run(args) -> int:
    """The pool, the four strata, the entries and the plan's inputs from the real store, read-only: counts and text-only figures only (no
    text, no instrument). The base timing is the T* verdict's if it stands, else both are counted."""
    store = open_store(args.store)
    rows, counts = pool(store)
    res = resources(store)
    b = S.bundle(store, res)
    TFC.check_bundle(b)
    timing = timing_memo(res, b)
    chosen, more = draw_strata(rows, timing)
    sets = {s: stratum_payload(s, chosen[s], counts if s == "natural" else more[s]) for s in STRATA}
    try:
        base = base_timing(store)
    except SystemExit as error:
        base = dict(timing=None, note=str(error))
    out = dict(sets={s: dict(sha256=hashlib.sha256(set_bytes(p)).hexdigest(), sentences=p["sentences"], videos=p["videos"], counts=p["counts"])
                     for s, p in sets.items()}, pool=counts, base=base, timings={})
    cached = cached_lists(store)
    held = set(cached["stacked"]) | set(cached["timed"])
    for t in BASE_TIMINGS:
        tm = timing_memo(res, b, t)
        recs = [dict(tm(r["raw-text"]), stratum=s) for s in STRATA for r in chosen[s]]
        nat, ch = subset_records(recs)
        words = {w for r in recs for f in FORMS for w in r["forms"][f]["words"]}
        todo = read_plan(recs)
        dn = lambda f: float(np.mean([TVL.density(len(r["forms"][f]["words"]), r["forms"][f]["frames"]) for r in nat]))   # noqa: E731
        out["timings"][t] = dict(natural_changed=sum(p_changes(r) for r in nat), changed_subset=len(ch),

                                 natural_c=sum(c_changes(r) for r in nat), natural_s=sum(s_changes(r) for r in nat),
                                 natural_long_share={f: round(long_share(nat, f), 4) for f in FORMS}, preconditions=preconditions(nat, ch),
                                 natural_density={f: round(dn(f), 4) for f in FORMS},
                                 predicted_wrist_raw_pooled=round(W5_SLOPE * (dn(ARM) - dn(BASE)), 4),
                                 entries=len(words), extra=len(words - held), letters_needed=sorted(w for w in words - held if len(w) == 1),
                                 reads_per_draw={f: len(v) for f, v in todo.items()}, reads_total=sum(len(v) for v in todo.values()),
                                 timing_misses=sum(len(check_timing(r)) for r in recs))
    out["stacked_caches_complete"] = sum(store.exists(f"{S.PREFIX}/caches/draw{k}/index.json")
                                         and not TV.stacked_complete(json.loads(store.get(f"{S.PREFIX}/caches/draw{k}/index.json")), k)
                                         for k in DRAWS)
    out["timed_caches_pinned"] = sum(hashlib.sha256(store.get(TFC.timed_key(k))).hexdigest() == TIMED_CACHES[k] for k in DRAWS)
    out["rc0_sha256"] = G.canonical_sha256(TFC.rc0_config())
    for t in out["timings"].values():
        for side in ("changed_subset", "natural"):
            t["preconditions"]["meaning"][side]["regressions"] = len(t["preconditions"]["meaning"][side]["regressions"])   # ids only as a count
    print(json.dumps(out, indent=1, default=str), flush=True)
    return 0


# ---- preflight, start markers, first read stands, uploads (the timing floor and cap read's, on this prefix) ---------------------

def _with_this_read(fn, *a, **kw):
    """Run one of ``timing_floor_cap_read``'s operational functions with this read's prefix, pods, probe, code digest, rule and kept folders."""
    saved = {k: getattr(TFC, k) for k in ("PREFIX", "PODS", "PROBE", "KEPT_FOLDERS", "DRAWS", "code_digest", "rule_sha256", "check_declared",
                                          "open_store", "run_control", "run_upload")}
    try:
        TFC.PREFIX, TFC.PODS, TFC.PROBE, TFC.KEPT_FOLDERS, TFC.DRAWS = PREFIX, PODS, PROBE, KEPT_FOLDERS, DRAWS
        TFC.code_digest, TFC.rule_sha256, TFC.check_declared, TFC.open_store = code_digest, rule_sha256, check_declared, open_store
        TFC.run_control, TFC.run_upload = run_control, run_upload
        return fn(*a, **kw)
    finally:
        for k, v in saved.items():
            setattr(TFC, k, v)


def check_rerun(store, prefix: str, pod: int, digest: str, place: dict, cause: str | None, out: Path, abandoned=(), recover=()) -> list[int]:
    return _with_this_read(TFC.check_rerun, store, prefix, pod, digest, place, cause, out, abandoned, recover)


def run_preflight(args) -> int:
    return _with_this_read(TFC.run_preflight, args)


def run_start(args) -> int:
    return _with_this_read(TFC.run_start, args)


def run_others(args) -> int:
    return _with_this_read(TFC.run_others, args)


def run_upload(args) -> int:
    store = open_store(args.store)
    keys = TV.ordered_uploads(Path(args.out_dir), args.prefix)
    if not keys:
        if args.partial:
            print(json.dumps(dict(uploaded=0)), flush=True)
            return 0
        raise SystemExit(f"{args.out_dir}: nothing to upload")
    taken = {k for _, k in keys if store.exists(k)}
    if args.resume:
        differ = [k for q, k in keys if k in taken and store.get(k) != q.read_bytes()]
        if differ:
            raise SystemExit(f"{differ[0]} stands with other bytes: nothing uploaded")
    elif taken and not args.partial:
        raise SystemExit(f"{sorted(taken)[0]} exists (write-once); nothing uploaded")
    for q, k in keys:
        if k not in taken:
            store.put(k, q.read_bytes())
    print(json.dumps(dict(uploaded=len(keys) - len(taken), kept=len(taken))), flush=True)
    return 0


def run_recover_draw(args) -> int:
    return _with_this_read(TFC.run_recover_draw, args)


def run_upload_log(args) -> int:
    store = open_store(args.store)
    if store.exists(args.key):
        raise SystemExit(f"{args.key} exists (write-once)")
    store.put(args.key, Path(args.file).read_bytes())
    print(json.dumps(dict(log=args.key)), flush=True)
    return 0


def run_exists(args) -> int:
    return 0 if open_store(args.store).exists(args.key) else 1


def run_index_sha(args) -> int:
    print(hashlib.sha256(open_store(args.store).get(args.key)).hexdigest(), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = TFC.build_parser()
    p.description = __doc__.split("\n\n")[0]
    sub = next(a for a in p._actions if isinstance(a, argparse._SubParsersAction))
    sub.choices["derive"].add_argument("--limit", type=int, default=0, help="the first N distinct texts only (a local check)")
    sub.choices["power"].set_defaults(changed="300,600,900", share=69 / 800)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return {"derive": run_derive, "sentence-set": run_sentence_set, "dry-run": run_dry_run, "inputs": run_inputs, "entries": run_entries,
            "plan": run_plan, "preflight": run_preflight, "start": run_start, "run-draw": run_draw, "control": run_control,
            "smoke-check": run_smoke_check, "upload": run_upload, "recover-draw": run_recover_draw, "verdict": run_verdict, "power": run_power,
            "others": run_others, "upload-log": run_upload_log, "exists": run_exists, "index-sha": run_index_sha,
            "extra-prefix": run_extra_prefix}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
