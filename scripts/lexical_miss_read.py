"""Lexical-miss read (rule: ``reports/lexical_miss_rule.md``, a DRAFT until declared): may lever L (``signtranslator.generation.lexical_miss``:
the irregular table and the concept map, mapping words RC0 leaves unsigned into entries the vocabulary already holds) join RC0 candidate v4?
Eval only: nothing trains; the only generation is the word cache of the entries the stored caches lack (the official recipe, the same
draws and seeds).

**This read is the meaning pack read's machinery, rebound.** ``scripts/meaning_pack_read.py`` (pinned by RC0 candidate v4; never edited)
holds the engine: timing records, the forms' frames, composition, copies, reads, the per-draw control, preflight, start markers,
recovery, write-once uploads and the bootstrap comparisons. Every entry point here runs it inside ``bound()``, which rebinds its module
names to this read's (prefix, rule, sets, forms, selection, base, preconditions, strata, verdict) and restores them on exit, so the
meaning pack read itself is unchanged in every other use (``tests/test_lexical_miss_read.py`` checks both).

**The base** is RC0 candidate v4: R+P (the meaning pack's modality mapping on gate v1 ∪ v2's fix targets) at T*. ``base_timing`` reads the
timing floor and cap read's verdict and the meaning pack read's verdict, each pinned by SHA-256 (``rc_translate``'s pins), and refuses
unless both are not void and adopted; ``configs/rc0/candidate_v4.json`` must hold its pinned canonical SHA-256. The base timing is T*.

**Forms** (finger filter E on every form; the stacked read's engine at each form's T* frames):
- ``R+P``: RC0 v4, the base;
- ``R+P+L``: L on R+P's rows, any official entry or admitted entry as a target: the decision arm;
- ``R+P+Lf``: L limited to the fix targets (gate v1 ∪ v2) and the admitted entries: report only.

**Sentences** (``sentence-set``): one natural stratum of fresh OpenASL v1.0 captions, outside every text and video the meaning pack read
excluded and outside the texts and clips of its four strata; 3-40 tokens; one per normalised text; ordered by SHA-256("lexical-miss-read|" +
clip id), at most ``PER_VIDEO`` per video, the first ``SET_SENTENCES``. The changed subset is the natural sentences L changes.

**Verdict**: R+P+L against R+P, paired per draw and sentence; every bound the two-way bootstrap over the 32 draws and the videos. Primary:
the likelihood margin over each form's own blank, non-inferiority at -0.015 nats; guards: the same margin on the changed subset (-0.03), the
sentence-specific margin on the natural set (-0.015) and on the changed subset (-0.03), recogniser v2 spotting (-0.02), BLEU (-0.50), the
wrist floor. Preconditions, text only, met before reading: coverage (R+P+L signs a larger share of reference content tokens than R+P on the
natural set and the changed subset, and never unsigns one), meaning (the meaning guard v2: no sentence loses a critical item or gains a
conflict, completeness not lower), length (as the meaning pack read). Report only: superiority, raw own and blank, R+P+Lf, the irregular-only
and concept-only subsets, content-word recall by plan status (with synonym credit for mapped words), the miss categories' recall.

    python scripts/lexical_miss_read.py sentence-set --output-file F
    python scripts/lexical_miss_read.py dry-run                               real R2, read-only: counts only (disjointness included)
    python scripts/lexical_miss_read.py inputs | entries | plan | preflight | start | run-draw | control | smoke-check | upload |
        recover-draw | verdict | others | upload-log | exists | index-sha | extra-prefix        as scripts/meaning_pack_read.py
    python scripts/lexical_miss_read.py power --structure-file reports/lexical_miss_dry_run.json --output-file F [--reps 1000 --boot 1000]
    python scripts/lexical_miss_read.py power --output-file F [--changed 1600,2000,2400 --share S]    the size curve, planned clustering
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import functools
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import evaluator_diagnostics as ED  # noqa: E402   (imported before any rebinding: it reads the meaning pack read's names at import)
import meaning_pack_read as MPR  # noqa: E402
import modality_read as M  # noqa: E402
import stacked_read as S  # noqa: E402
import timed_vocab_read as TV  # noqa: E402
import timing_floor_cap_read as TFC  # noqa: E402
import vocab_gate as G  # noqa: E402
from signtranslator.generation import lexical_miss as L  # noqa: E402
from signtranslator.generation import meaning_pack as MP  # noqa: E402
from signtranslator.generation import timed_vocabulary as TVL  # noqa: E402
from signtranslator.generation import vocabulary_expansion as VE  # noqa: E402

PROBE = "lexical-miss-read"
JOB_FILE = "runpod/fleet/lexical_miss_read.sh"
RULE = ROOT / "reports" / "lexical_miss_rule.md"
CANDIDATE_V4_FILE = "configs/rc0/candidate_v4.json"
CONCEPT_FILE = "signtranslator/generation/concept_map_v2.json"   # lexical_miss.CONCEPT_FILE (checked by a test)
EXTRA_FILES = (JOB_FILE, "reports/lexical_miss_rule.md", M.CANDIDATE_FILE, TFC.RC0_FILE, CANDIDATE_V4_FILE, CONCEPT_FILE)
R20 = MPR.R20
PREFIX = f"{R20}/lexical-miss-read"
# ---- the base: RC0 candidate v4 (both verdicts pinned as rc_translate pins them) -------------------------------------------------
CANDIDATE_V4_SHA256 = "26539f4c7313dd884a51cdfa1827fa1a6d3466a38b7894e5cc3f20df31346b6b"   # rc_translate.CANDIDATE_V4_CONFIG_SHA256
TSTAR_VERDICT = (MPR.TSTAR_VERDICT_KEY, "2a86ab5669fe62e800573e7e5f936937a478f7bc496bfe5403c338b05a80ecfe")    # rc_translate.TSTAR_VERDICT_SHA256
TSTAR_RULE_SHA256 = MPR.TSTAR_RULE_SHA256
MP_PREFIX = MPR.PREFIX
MP_VERDICT = (f"{MP_PREFIX}/verdict.json", "47a4347e0e225da94cdea6094e7b0da397f82574b9f4034ca6d532b0b8b6c1bf")      # rc_translate.MP_VERDICT_SHA256
MP_RULE_SHA256 = "2d75c63009ca7e2050cb8cffe70e0e8dee8d4af023face6f51b2b380dc759c0e"                              # rc_translate.MP_RULE_SHA256
BASE_TIMING = "tstar"
#: the meaning pack read's four strata (texts and clips excluded here): taken from its module before any rebinding
MP_SETS = {"mp-natural": (MPR.SET_KEY, MPR.SET_SHA, MPR.SET_SENTENCES), "mp-changed": (MPR.CHANGED_KEY, MPR.CHANGED_SHA, MPR.CHANGED_SENTENCES),
           "mp-names": (MPR.NAMES_KEY, MPR.NAMES_SHA, MPR.NAMES_SENTENCES), "mp-clock": (MPR.CLOCK_KEY, MPR.CLOCK_SHA, MPR.CLOCK_SENTENCES)}
MP_ALLOWED = frozenset({MP_VERDICT[0]} | {k for k, _, _ in MP_SETS.values()})
# ---- the sentences -------------------------------------------------------------------------------------------------------------
SET_NAME = "openasl-unread-pool-4"
SET_SALT = "lexical-miss-read"
SET_SENTENCES = 2400                 # reports/lexical_miss_rule.md section 6 (coordinator 2026-12-27: power 0.831 at 2 x M)
PER_VIDEO = 3                        # at most 2 per video yields 1,715 (dry run 2026-12-27); 3 supplies 2,400 (870 videos)
SET_KEY = f"{PREFIX}/inputs/fresh-set.json"
SET_SHA = "91267fa2d743ecf56fc61734c7f94efe21484bd489230163ec0471d1244ec3f3"   # `sentence-set`, 2,400 at most 3 per video, built 2026-12-27 (dry run)
STRATA = ("natural",)
# ---- forms ---------------------------------------------------------------------------------------------------------------------
BASE, ARM, FIXED = "R+P", "R+P+L", "R+P+Lf"
FORMS = (BASE, ARM, FIXED)
DECISION = (ARM, BASE)
#: form -> (fix targets, the pack's components, L's targets: None off, "any" every official entry, "fix" the union's fix targets)
SELECTION = {BASE: ("union", ("modality",), None), ARM: ("union", ("modality",), "any"), FIXED: ("union", ("modality",), "fix")}
SMOKE_SENTENCES = 5
NOT_DECIDED = MPR.NOT_DECIDED
# ---- the rule's constants (reports/lexical_miss_rule.md): the meaning pack read's, changed only before the declaration ----------
NI_MARGIN, SPECIFIC_MARGIN, BLEU_MARGIN, SPOT_FLOOR = MPR.NI_MARGIN, MPR.SPECIFIC_MARGIN, MPR.BLEU_MARGIN, MPR.SPOT_FLOOR
CHANGED_MARGIN, CHANGED_SPECIFIC_MARGIN = MPR.CHANGED_MARGIN, MPR.CHANGED_SPECIFIC_MARGIN
LONG_RATIO, LONG_EXTRA_MAX, ALPHA, BOOT = MPR.LONG_RATIO, MPR.LONG_EXTRA_MAX, MPR.ALPHA, MPR.BOOT
DRAWS = MPR.DRAWS
PODS = MPR.PODS
#: power (section 6): natural sizes simulated, the share L changes (the dry run's natural set), the spreads
POWER_NATURAL = (1600, 2000, 2400)
POWER_SHARE = .45875                 # the dry run (2026-12-27): L changes 1,101 of the 2,400 natural sentences (size curve only)


# ---- code, rule, store -----------------------------------------------------------------------------------------------------------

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


def declared_time(rule: Path | None = None) -> str | None:
    m = MPR.DECLARED_LINE.search((rule or RULE).read_text()[:4000])
    return f"{m.group(1)} UTC" if m else None


def check_declared(sha: str | None, *, rule: Path | None = None) -> str:
    import tok_rt_read as T
    if not sha:
        raise SystemExit("no declared rule: set LM_DECLARED to the SHA-256 of reports/lexical_miss_rule.md")
    return T.check_declared(sha, rule=rule or RULE)


_MPR_ALLOWED = MPR.allowed


def allowed(key: str) -> bool:
    """What the meaning pack read may open (its exclusion sources, the stored caches it reuses, the T* verdict and sets, both gates), with
    its own prefix replaced: under ``round20/meaning-pack-read/`` only its four sets (texts and clips, for exclusion) and its verdict (the
    base's switch); never its draws, caches, plan, entry lists or logs. This read's prefix."""
    if key.startswith(f"{MP_PREFIX}/"):
        return key in MP_ALLOWED
    if key.startswith(f"{PREFIX}/"):
        return True
    return _MPR_ALLOWED(key)


class Store(M.Store):
    """Every read checked by ``allowed``; writes only under ``PREFIX``."""

    def _check(self, key: str) -> None:
        if not allowed(key):
            raise SystemExit(f"{key}: outside what the lexical-miss read may open")

    def list(self, prefix: str) -> list[str]:
        self._check(prefix)
        return [k for k in self._store.list(prefix) if allowed(k)]

    def put(self, key: str, payload: bytes):
        if not key.startswith(f"{PREFIX}/"):
            raise SystemExit(f"{key}: the lexical-miss read writes only under {PREFIX}/")
        return self._store.put(key, payload)


def open_store(spec: str) -> Store:
    from train_text_to_motion import make_store
    return Store(make_store(spec))


def candidate_v4_sha256(path: Path | None = None) -> str:
    return G.canonical_sha256(json.loads((path or ROOT / CANDIDATE_V4_FILE).read_text()))


def base_timing(store, *, declared: str | None = None) -> dict:
    """The base, RC0 candidate v4 at T*: both verdicts stored with their pinned bytes, of their kind, under their declared rules, not void
    and adopted; candidate v4's file at its pinned canonical SHA-256. Refused otherwise (the read has no base). ``declared`` is unused (the
    meaning pack read's time-order rule does not apply: both verdicts stood before this rule was written)."""
    del declared
    if candidate_v4_sha256() != CANDIDATE_V4_SHA256:
        raise SystemExit(f"{CANDIDATE_V4_FILE} is not the pinned candidate v4")
    out = dict(timing=BASE_TIMING, rc0="rc0-candidate-v4", candidate_v4_sha256=CANDIDATE_V4_SHA256)
    for name, (key, sha), kind, rule in (("tstar", TSTAR_VERDICT, f"{TFC.PROBE}-verdict", TSTAR_RULE_SHA256),
                                         ("meaning_pack", MP_VERDICT, "meaning-pack-read-verdict", MP_RULE_SHA256)):
        if not store.exists(key):
            raise SystemExit(f"{key} is not stored: RC0 candidate v4 has no switch")
        body = json.loads(G.pinned(store, (key, sha)))
        if body.get("kind") != kind or body.get("declared_rule_sha256") != rule:
            raise SystemExit(f"{key}: not the {name} verdict under its declared rule")
        if body.get("void") is not False or body.get("adopted") is not True:
            raise SystemExit(f"{key}: void or not adopted: RC0 candidate v4 is not on")
        out[f"{name}_verdict"] = dict(key=key, sha256=sha)
    return out


# ---- selections, timing records with coverage --------------------------------------------------------------------------------

def selection(text: str, res: dict, form: str) -> tuple[list, list, list]:
    """(rows, words, groups) of ``form`` (``SELECTION``): RC0 v4's R+P (``meaning_pack.pack_selection`` on the union's fix targets with the
    modality mapping), then L (``lexical_miss.map_misses``) with any official entry or only the union's fix targets; admitted entries are
    gate-passing and always allowed."""
    targets, comps, lever = SELECTION[form]
    rows = MP.pack_selection(text, res["r10"], res["pack_options"][targets], modality="modality" in comps, clock="clock" in comps,
                             names="names" in comps)
    if lever is not None:
        fix = None if lever == "any" else frozenset(res["pack_options"]["union"]["fix_targets"])
        rows = L.map_misses(rows, text, res["r10"], extra_vocab=res.get("admitted") or res["pack_options"]["union"].get("extra_vocab"),
                            targets=fix)
    words, groups = VE.words_and_groups(rows)
    return rows, words, groups


@functools.lru_cache(maxsize=1)
def lexicon() -> dict:
    from signtranslator.eval import content_words as CW
    return CW.load_lexicon()


def units_of(text: str, rows) -> list[dict]:
    """The reference's content tokens with their plan status (``evaluator_diagnostics.sentence_units``), content classes only."""
    from signtranslator.eval import content_words as CW
    return [u for u in ED.sentence_units(text, rows, lexicon()) if u["cls"] in CW.CONTENT_CLASSES]


def coverage_of(text: str, res: dict) -> tuple[dict, dict]:
    """({form: {content, signed, signed_positions}}, {form: L's vias on its rows}): content tokens and the ones each form's plan signs,
    and which of L's mappings each form uses (text only)."""
    cov, vias = {}, {}
    for f in FORMS:
        rows = selection(text, res, f)[0]
        us = units_of(text, rows)
        cov[f] = dict(content=len(us), signed=sum(u["signed"] for u in us), signed_positions=[u["i"] for u in us if u["signed"]])
        vias[f] = sorted({r["via"] for r in rows if r.get("via") in L.VIAS})
    return cov, vias


_MPR_TIMING_RECORD = MPR.timing_record


def timing_record(text: str, res: dict, b: dict, timing: str) -> dict:
    """The meaning pack read's timing record (every form's words, groups, weights, cores, frames, meaning record) plus ``coverage`` and
    ``l_vias`` (``coverage_of``)."""
    cov, vias = coverage_of(text, res)
    return dict(_MPR_TIMING_RECORD(text, res, b, timing), coverage=cov, l_vias=vias)


_MPR_CHECK_TIMING = MPR.check_timing
OFFICIAL_ORDER_MISS = "the official words are not kept in order in the base"


def check_timing(rec: dict) -> list[str]:
    """The meaning pack read's timing check with one condition dropped: the base here is R+P, whose modality mapping replaces official words
    inside a modal span ("going to": FUTURE), so the official words need not be a subsequence of the base's (the meaning pack read's base,
    R, kept them; its R+P never had this check). Every other condition holds as there: each form at its rule's frames, none shorter than
    the official form, the T* floor, a form with the base's words at the base's frames."""
    return [m for m in _MPR_CHECK_TIMING(rec) if m != OFFICIAL_ORDER_MISS]


def l_changes(rec: dict) -> bool:
    """L changes the sentence's words (text only)."""
    return rec["forms"][ARM]["words"] != rec["forms"][BASE]["words"]


def lf_changes(rec: dict) -> bool:
    return rec["forms"][FIXED]["words"] != rec["forms"][BASE]["words"]


def rule_constants() -> dict:
    cm = (ROOT / CONCEPT_FILE).read_bytes()
    return dict(selection={f: [t, list(c), lv] for f, (t, c, lv) in SELECTION.items()}, concept_map_sha256=hashlib.sha256(cm).hexdigest(),
                concept_words=len(L.concept_table()), irregular_sha256=G.canonical_sha256(L.IRREGULAR), ambiguous=sorted(L.AMBIGUOUS),
                candidate_v4_sha256=CANDIDATE_V4_SHA256, empty_density=TVL.EMPTY_DENSITY, cap_ratio=MPR.TFL.CAP_RATIO,
                floor_fraction=MPR.TFL.FLOOR_FRACTION, single_fraction=MPR.TFL.SINGLE_FRACTION, core_margin=MPR.TFL.CORE_MARGIN,
                meaning_version=MPR.MEANING_VERSION)


# ---- the preconditions (text only, met before reading) -------------------------------------------------------------------------

def coverage_precondition(natural: list[dict], changed: list[dict]) -> dict:
    """On the natural set and the changed subset: R+P+L signs a larger share of the reference content tokens than R+P; on every sentence it
    signs every token R+P signs (L never unsigns)."""
    out = {}
    for name, recs in (("natural", natural), ("changed_subset", changed)):
        content = sum(r["coverage"][BASE]["content"] for r in recs)
        base = sum(r["coverage"][BASE]["signed"] for r in recs)
        arm = sum(r["coverage"][ARM]["signed"] for r in recs)
        fixed = sum(r["coverage"][FIXED]["signed"] for r in recs)
        unsigned = sum(bool(set(r["coverage"][BASE]["signed_positions"]) - set(r["coverage"][ARM]["signed_positions"])) for r in recs)
        out[name] = dict(content=content, base_share=round(base / content, 6) if content else None,
                         arm_share=round(arm / content, 6) if content else None, fixed_share=round(fixed / content, 6) if content else None,
                         sentences_unsigning=unsigned, improves=bool(content and arm > base and unsigned == 0))
    out["passes"] = bool(out["natural"]["improves"] and out["changed_subset"]["improves"])
    return out


def meaning_precondition(natural: list[dict], changed: list[dict]) -> dict:
    """The meaning guard v2 on R+P+L against R+P: completeness not lower and no sentence that loses a critical item R+P carries or adds a
    conflict, on the natural set and on the changed subset. (L maps no modal, negation, number or name, so completeness is not expected to
    rise: unlike the meaning pack read, no rise is required.)"""
    out = {}
    for name, recs in (("changed_subset", changed), ("natural", natural)):
        a, b = MPR.completeness(recs, ARM), MPR.completeness(recs, BASE)
        reg = MPR.meaning_regressions(recs, form=ARM, base=BASE)
        out[name] = dict(arm=a, base=b, regressions=reg[:20], regressed=len(reg),
                         not_lower=bool(a["complete_share"] is None or b["complete_share"] is None or a["complete_share"] >= b["complete_share"]))
    out["passes"] = bool(all(out[k]["not_lower"] and out[k]["regressed"] == 0 for k in ("changed_subset", "natural")))
    return out


def preconditions(natural: list[dict], changed: list[dict]) -> dict:
    return dict(length=MPR.length_precondition(natural), meaning=meaning_precondition(natural, changed),
                coverage=coverage_precondition(natural, changed))


def check_preconditions(natural: list[dict], changed: list[dict]) -> dict:
    out = preconditions(natural, changed)
    for k in ("length", "meaning", "coverage"):
        if not out[k]["passes"]:
            raise SystemExit(f"the {k} precondition fails: the read does not start")
    return out


# ---- the fresh sentences -------------------------------------------------------------------------------------------------------

_MPR_EXCLUSIONS = MPR.exclusions


def exclusions(store) -> tuple[dict, set]:
    """The meaning pack read's exclusions (every source the T* read excluded and the T* read's three sets) plus the texts of its four
    strata (pinned)."""
    from round20_lib import text_key
    texts, videos = _MPR_EXCLUSIONS(store)
    for name, (key, sha, n) in MP_SETS.items():
        body = json.loads(G.pinned(store, (key, sha)))
        texts[name] = {text_key(r["text"]) for r in body["records"]} - {""}
        if len(texts[name]) != n:
            raise SystemExit(f"the {name} set holds {len(texts[name])} texts, not {n}")
    return texts, videos


def read_clips(store) -> set:
    """Every OpenASL clip id any read's stored set holds (the modality, timed, T* and meaning pack reads' sets): none may be drawn."""
    out = set()
    pins = [(M.SET_KEY, M.SET_SHA), (TV.SET_KEY, TV.SET_SHA), (TV.CHANGED_KEY, TV.CHANGED_SHA)]
    pins += [(k, s) for k, s, _ in MPR.TSTAR_SETS.values()] + [(k, s) for k, s, _ in MP_SETS.values()]
    for key, sha in pins:
        for r in json.loads(G.pinned(store, (key, sha)))["records"]:
            if str(r.get("id", "")).startswith("openasl-"):
                out.add(r["id"][len("openasl-"):])
    return out


def pool(store) -> tuple[list[dict], dict]:
    texts, videos = exclusions(store)
    rows, counts = TV.eligible(M.openasl_rows(G.pinned(store, MPR.OPENASL)), texts, videos)
    clips = read_clips(store)
    kept = [r for r in rows if r["vid"] not in clips]
    counts = dict(counts, read_clip=len(rows) - len(kept), pool=len(kept))
    return kept, counts


def draw_strata(rows: list[dict], timing=None) -> tuple[dict, dict]:
    """({"natural": rows}, {}): the first ``SET_SENTENCES`` in the order of SHA-256(salt | clip id), at most ``PER_VIDEO`` per video. No
    other stratum: the changed subset is the natural sentences L changes."""
    return dict(natural=TV.draw_set(rows, n=SET_SENTENCES, per_video=PER_VIDEO, salt=SET_SALT)), {}


def stratum_payload(stratum: str, chosen: list[dict], counts: dict) -> dict:
    if stratum != "natural":
        raise ValueError(f"no {stratum} stratum")
    rule = (f"OpenASL captions outside YouTube-ASL's videos and every video of r10, r14b and r19; one row per normalised text; no text of "
            f"{', '.join(M.EXCLUDED)}, of the modality read's set, of the timed read's sets, of the timing floor and cap read's three sets or "
            f"of the meaning pack read's four strata ({', '.join(s[:8] for _, s, _ in MP_SETS.values())}), and no clip of any of those sets; "
            f"{MPR.MIN_TOKENS}-{MPR.MAX_TOKENS} tokens; ordered by SHA-256('{SET_SALT}|' + clip id), at most {PER_VIDEO} per video, the first "
            f"{SET_SENTENCES}")
    return dict(kind=f"{PROBE}-{stratum}-set", set=SET_NAME, source="OpenASL v1.0 English captions (CC BY-NC-ND 4.0, research use)", rule=rule,
                pins=dict(openasl=MPR.OPENASL[1], youtube_asl_ids=M.YOUTUBE_ASL_IDS[1], modality_set=M.SET_SHA, timed_sets=[TV.SET_SHA, TV.CHANGED_SHA],
                          tstar_sets=[s for _, s, _ in MPR.TSTAR_SETS.values()], meaning_pack_sets=[s for _, s, _ in MP_SETS.values()],
                          gate_v1=M.GATE_V1[1], gate_v2=M.GATE_V2[1], excluded={k: p[1] for k, (p, _) in M.EXCLUDED.items()},
                          selection={f: [t, list(c), lv] for f, (t, c, lv) in SELECTION.items()}),
                counts=counts, sentences=len(chosen), videos=len({r["yid"] for r in chosen}),
                records=[dict(id=f"openasl-{r['vid']}", text=r["raw-text"], video=r["yid"], split=r["split"]) for r in chosen])


def build_sets(store, res: dict | None = None, b: dict | None = None) -> dict:
    """{"natural": set bytes}, rebuilt from the pinned inputs (text only: no timing is needed to draw the set)."""
    del res, b
    rows, counts = pool(store)
    chosen, _ = draw_strata(rows)
    return {"natural": MPR.set_bytes(stratum_payload("natural", chosen["natural"], counts))}


def smoke_texts(res: dict, b: dict) -> list[dict]:
    """The smoke's sentences: the first ``SMOKE_SENTENCES`` How2Sign c02 train records (manifest order; no evaluation set) whose words L
    changes, then the first whose R+P+Lf differs from both (if any)."""
    del b
    first, mixed = [], None
    for r in res["manifest"]["records"]:
        if r.get("corpus") == G.H2S and r.get("partition") == "train" and r.get("signer_component") == "c02" and r.get("text"):
            w = {f: selection(r["text"], res, f)[1] for f in FORMS}
            item = dict(id=f"smoke-{r['sign']}", text=r["text"])
            if w[ARM] != w[BASE] and len(first) < SMOKE_SENTENCES:
                first.append(item)
            if mixed is None and w[FIXED] != w[BASE] and w[FIXED] != w[ARM]:
                mixed = item
            if len(first) == SMOKE_SENTENCES and mixed:
                break
    return first + ([mixed] if mixed and mixed not in first else [])


def run_inputs(args) -> int:
    """Before any spend: the GPU type, RC0's pins and the base (both verdicts), the natural set rebuilt to its pin (stored write-once, or the
    stored one byte-identical), the three preconditions at T*, the code digest."""
    import parent_controls as PC
    PC.check_gpu(args.expect_gpu)
    TFC.rc0_config()
    store = open_store(args.store)
    base = base_timing(store)
    res = MPR.resources(store)
    b = S.bundle(store, res)
    TFC.check_bundle(b)
    body = build_sets(store)["natural"]
    key, pin, _ = MPR.pin_of("natural")
    if hashlib.sha256(body).hexdigest() != pin:
        raise SystemExit(f"{key} rebuilt has SHA-256 {hashlib.sha256(body).hexdigest()}, not the pinned {pin}")
    if store.exists(key):
        if store.get(key) != body:
            raise SystemExit(f"{key} stands with other bytes")
    elif args.upload_set:
        store.put(key, body)
    recs = [dict(timing_record(r["text"], res, b, base["timing"]), stratum="natural") for r in json.loads(body)["records"]]
    check_preconditions(*MPR.subset_records(recs))
    Path(args.set_file).write_bytes(body)
    print(json.dumps(dict(inputs="clear", base=base["timing"], code_digest=code_digest(), sets={"natural": pin[:8]})), flush=True)
    return 0


# ---- the verdict -----------------------------------------------------------------------------------------------------------------

def strata(shards: dict, vias: dict | None = None) -> dict:
    """{name: sentence indices}: natural; changed (L changes the words); irregular-only and concept-only changes (report only; ``vias``:
    {sentence id: L's vias under R+P+L}, from the stored entry list); Lf's changes against R+P and the sentences where Lf differs from L
    (report only)."""
    rows = shards[DRAWS[0]]["rows"]
    w = lambda r, f: r["forms"][f]["words"]     # noqa: E731
    nat = [i for i, r in enumerate(rows) if r["stratum"] == "natural"]
    kinds = {i: set((vias or {}).get(rows[i]["id"]) or ()) for i in nat}
    changed = [i for i in nat if w(rows[i], ARM) != w(rows[i], BASE)]
    return dict(natural=nat, changed=changed, irregular_only=[i for i in changed if kinds[i] == {"irregular"}],
                concept_only=[i for i in changed if kinds[i] == {"concept"}],
                fixed_changes=[i for i in nat if w(rows[i], FIXED) != w(rows[i], BASE)],
                fixed_differs=[i for i in nat if MPR.differs(rows[i], FIXED, ARM)])


def recall_report(shards: dict, records: list[dict], idx: list[int], units: dict, *, boot: int) -> dict:
    """Content-word recall of v1's stored outputs on ``idx`` (report only; ``evaluator_diagnostics``' units and two-way bootstrap): per form
    and plan status; L's mapped tokens under R+P+L against the same tokens under R+P, scored on the reference word and, with synonym credit,
    also on the mapped entry's words."""
    from signtranslator.eval import content_words as CW
    if not idx:
        return dict(sentences=0)
    rs = ED.resamples([records[i]["video"] for i in idx], boot)
    keys = {f: {k: [CW.hypothesis_keys(shards[k]["rows"][i]["forms"][f]["hypothesis"], lexicon()) for i in idx] for k in DRAWS} for f in FORMS}

    def matrices(form, keep, credit=None, score_form=None):
        sf = score_form or form
        K, n = len(DRAWS), len(idx)
        num, den = np.zeros((K, n)), np.zeros((K, n))
        for c, i in enumerate(idx):
            for u, ua in zip(units[form][i], units[ARM][i]):
                if not keep(u, ua):
                    continue
                uk = CW.unit_keys(u) | (frozenset(ua["entry"].split()) if credit and ua.get("entry") else frozenset())
                den[:, c] += 1
                num[:, c] += [bool(uk & keys[sf][k][c]) for k in DRAWS]
        return num, den

    out = {}
    for f in FORMS:
        out[f] = {}
        for status in ("signed_exact", "signed_fallback", "signed_mapped", "dropped_unmatched"):
            n, d = matrices(f, lambda u, ua, s=status: u["status"] == s)
            if d.sum():
                out[f][status] = ED.ratio(n, d, rs)
        n, d = matrices(f, lambda u, ua: True)
        out[f]["content"] = ED.ratio(n, d, rs)
    mapped = lambda u, ua: ua["status"] == "signed_mapped" and ua.get("via") in L.VIAS      # noqa: E731
    na, da = matrices(ARM, mapped)
    nb, db = matrices(BASE, mapped)
    nc, dc = matrices(ARM, mapped, credit=True)
    nd, dd = matrices(BASE, mapped, credit=True)
    out["L_mapped"] = dict(arm=ED.ratio(na, da, rs) if da.sum() else None, base=ED.ratio(nb, db, rs) if db.sum() else None,
                           arm_minus_base=ED.ratio_difference(na, da, nb, db, rs) if da.sum() else None,
                           arm_synonym_credit=ED.ratio(nc, dc, rs) if dc.sum() else None,
                           arm_minus_base_synonym_credit=ED.ratio_difference(nc, dc, nd, dd, rs) if dc.sum() else None)
    return out


def sentence_units(records: list[dict], res: dict) -> dict:
    """{form: [units per sentence]} with each unit's ``via`` (text only)."""
    out = {f: [] for f in FORMS}
    for r in records:
        for f in FORMS:
            rows = selection(r["text"], res, f)[0]
            pos = ED.signed_positions(rows)
            us = units_of(r["text"], rows)
            out[f].append([dict(u, via=pos[u["i"]].get("via")) for u in us])
    return out


def verdict(plan: dict, shards: dict, controls: dict, records: list[dict], set_counts: dict, *, declared: str, entries: dict, boot: int = BOOT,
            entries_sha256: str | None = None, extra_sha256: str | None = None, extra_keys: dict | None = None, units: dict | None = None) -> dict:
    """The rule's verdict (reports/lexical_miss_rule.md section 5): refusals and void as the meaning pack read's (``void_reasons``); the
    primary and its guards on the natural set, both changed-subset guards on the natural sentences L changes; everything else report only.
    ``units``: ``sentence_units`` of the records (content-word recall, report only; skipped when None)."""
    present = [k for k in DRAWS if k in shards and k in controls]
    other_rule = [k for k in present if controls[k].get("rule_sha256") != declared]
    if other_rule:
        raise SystemExit(f"draw {other_rule[0]}: its control names rule {controls[other_rule[0]].get('rule_sha256')}, not the declared {declared}")
    digests = {controls[k].get("code_digest") for k in present}
    if present and digests != {code_digest()}:
        raise SystemExit(f"the draws were read by code {sorted(map(str, digests))}, not this code {code_digest()}")
    out = dict(kind=f"{PROBE}-verdict", forms=list(FORMS), decision=list(DECISION),
               candidate="RC0 candidate v4's words with lever L (irregular table and concept map v2, any official entry) at T*",
               base_timing=plan.get("base_timing"), draws=list(DRAWS), draws_read=present, sentences=len(records), code_digest=code_digest(),
               note=NOT_DECIDED, set_counts=set_counts, plan_sha256=plan.get("_sha256"),
               rule=dict(sha256=rule_sha256(), declared_sha256=declared, declared_utc=declared_time(), ni_margin=NI_MARGIN,
                         changed_margin=CHANGED_MARGIN, changed_specific_margin=CHANGED_SPECIFIC_MARGIN, specific_margin=SPECIFIC_MARGIN,
                         bleu_margin=BLEU_MARGIN, spotting_floor=SPOT_FLOOR, long_ratio=LONG_RATIO, long_extra_max=LONG_EXTRA_MAX,
                         alpha_one_sided=ALPHA, bootstrap=boot, **rule_constants()))
    void = MPR.void_reasons(plan, {k: shards[k] for k in present}, controls, records, entries_sha256=entries_sha256, extra_sha256=extra_sha256,
                            extra_keys=extra_keys)
    missing = [k for k in DRAWS if k not in present]
    if void:
        return dict(out, void=True, void_reasons=void, missing_draws=missing, adopted=False, outcome="void: L is not adopted; not retried")
    if missing:
        raise SystemExit(f"draws {missing[:5]} are not final: no verdict")
    if sum(r["stratum"] == "natural" for r in records) != SET_SENTENCES or any(r["stratum"] != "natural" for r in records):
        raise SystemExit(f"not the declared {SET_SENTENCES} natural sentences")
    stored = [s for s in entries["sentences"] if s["stratum"] == "natural"]
    pre = preconditions(stored, [s for s in stored if l_changes(s)])
    planned = plan.get("preconditions") or {}
    if not (all(pre[k]["passes"] for k in ("length", "meaning", "coverage")) and all((planned.get(k) or {}).get("passes")
                                                                                       for k in ("length", "meaning", "coverage"))):
        raise SystemExit("a precondition does not hold on the plan or on the stored records: the read should not have started")
    idx = strata(shards, {s["id"]: s.get("l_vias", {}).get(ARM, []) for s in entries["sentences"]})
    primary = MPR.compare(shards, records, *DECISION, idx["natural"], boot=boot, report_only=False)
    sub = MPR.margin_only(shards, records, *DECISION, idx["changed"], boot=boot)
    sub["passes"] = bool(sub["sentences"] and sub["likelihood_margin"]["lower_adjusted"] > -CHANGED_MARGIN)
    sub["specific_passes"] = bool(sub["sentences"] and sub["sentence_specific"]["lower_adjusted"] > -CHANGED_SPECIFIC_MARGIN)
    checks = dict(primary["checks"], changed_subset=sub["passes"], changed_subset_specific=sub["specific_passes"])
    primary = dict(primary, checks=checks, passes=all(checks.values()),
                   superior=bool(all(checks.values()) and primary["likelihood_margin"]["lower_adjusted"] > 0.), changed_subset=sub)
    report = {"changed: R+P+L against R+P, every guard": MPR.compare(shards, records, ARM, BASE, idx["changed"], boot=boot, report_only=True)
              if idx["changed"] else None,
              "irregular-only changes: R+P+L against R+P": MPR.margin_only(shards, records, ARM, BASE, idx["irregular_only"], boot=boot),
              "concept-only changes: R+P+L against R+P": MPR.margin_only(shards, records, ARM, BASE, idx["concept_only"], boot=boot),
              "natural: R+P+Lf against R+P, every guard": MPR.compare(shards, records, FIXED, BASE, idx["natural"], boot=boot, report_only=True),
              "Lf changes: R+P+Lf against R+P": MPR.margin_only(shards, records, FIXED, BASE, idx["fixed_changes"], boot=boot),
              "Lf differs from L: R+P+L against R+P+Lf": MPR.margin_only(shards, records, ARM, FIXED, idx["fixed_differs"], boot=boot)}
    if units is not None:
        report["content-word recall, natural (report only)"] = recall_report(shards, records, idx["natural"], units, boot=boot)
        report["content-word recall, changed subset (report only)"] = recall_report(shards, records, idx["changed"], units, boot=boot)
    rs = MPR.resamples_of(records, idx["natural"], boot)
    levels = {f: M.twoway(MPR.values(shards, f, "margin", idx["natural"]), rs, level=ALPHA) for f in FORMS}
    adopted = primary["passes"]
    return dict(out, void=False, primary=primary, report_only=report, preconditions_met_before_reading=dict(planned, on_the_read=pre),
                lengths={s: MPR.length_read(shards, i) for s, i in idx.items() if i}, subsets={s: len(i) for s, i in idx.items()},
                headline=dict(difference=primary["likelihood_margin"], forms=levels, superiority_claimed=primary["superior"]), adopted=adopted,
                estimand=("the pool-wide effect on fresh OpenASL captions (natural set); the changed-subset guards: the effect on the natural "
                          "captions L changes"),
                outcome=("R+P+L passes: L (irregular table and concept map v2, any official entry) may join RC0 candidate v4 (non-inferior"
                         + (", superior on the duration-matched margin" if primary["superior"] else "")
                         + "); a configuration that switches it on must cite this verdict" if adopted else "R+P+L fails: the base stays RC0 candidate v4"))


# ---- the dry run: real R2, read-only, counts only -----------------------------------------------------------------------------

def near_keys(key: str) -> set:
    """A normalised text's deletion neighbourhood: the text and the text without each one token. Two texts one token apart (a token
    substituted, inserted or deleted) share a key."""
    toks = key.split()
    return {key} | {" ".join(toks[:i] + toks[i + 1:]) for i in range(len(toks))}


def near_duplicates(keys: set, others: set, min_tokens: int = 4) -> int:
    """How many of ``keys`` are one token from (not equal to) a text of ``others``: near-duplicates (texts of at least ``min_tokens``)."""
    index = collections.defaultdict(set)
    for o in others:
        if len(o.split()) >= min_tokens:
            for k in near_keys(o):
                index[k].add(o)
    return sum(1 for t in keys if len(t.split()) >= min_tokens and any(o != t for k in near_keys(t) for o in index.get(k, ())))


def set_texts_and_clips(store) -> dict:
    """{name: (normalised texts, OpenASL clip ids, videos)} of every set any read has read and of the rater draw (for the disjointness
    proof)."""
    from round20_lib import text_key
    out = {}
    named = {"d20": G.D20, "c20": M.C20, "rater-draw": G.RATER_EXPORT, "stacked-set": M.STACKED_SET, "modality-set": (M.SET_KEY, M.SET_SHA),
             "timed-natural": (TV.SET_KEY, TV.SET_SHA), "timed-changed": (TV.CHANGED_KEY, TV.CHANGED_SHA)}
    named.update({k: (key, sha) for k, (key, sha, _) in MPR.TSTAR_SETS.items()})
    named.update({k: (key, sha) for k, (key, sha, _) in MP_SETS.items()})
    for name, pin in named.items():
        raw = G.pinned(store, pin)
        body = json.loads(raw)
        recs = body.get("records") or body.get("states") or body.get("sentences") or []
        texts = M.json_texts(raw)
        clips = {str(r.get("id", ""))[len("openasl-"):] for r in recs if str(r.get("id", "")).startswith("openasl-")}
        out[name] = ({t for t in texts if t} | {text_key(r["text"]) for r in recs if r.get("text")}, clips,
                     {r["video"] for r in recs if str(r.get("id", "")).startswith("openasl-") and r.get("video")})
    return out


def run_dry_run(args) -> int:
    """The pool, the natural set, its text-only figures and the disjointness proof from the real store, read-only: counts only."""
    from round20_lib import text_key
    store = open_store(args.store)
    rows, counts = pool(store)
    chosen, _ = draw_strata(rows)
    nat_rows = chosen["natural"]
    payload = stratum_payload("natural", nat_rows, counts)
    res = MPR.resources(store)
    b = S.bundle(store, res)
    TFC.check_bundle(b)
    recs = [dict(timing_record(r["raw-text"], res, b, BASE_TIMING), stratum="natural") for r in nat_rows]
    nat, ch = MPR.subset_records(recs)
    held = set().union(*MPR.cached_lists(store).values())
    words = {w for r in recs for f in FORMS for w in r["forms"][f]["words"]}
    todo = MPR.read_plan(recs)
    dn = lambda f: float(np.mean([TVL.density(len(r["forms"][f]["words"]), r["forms"][f]["frames"]) for r in nat]))   # noqa: E731
    sets = set_texts_and_clips(store)
    keys, clips, videos = {text_key(r["raw-text"]) for r in nat_rows}, {r["vid"] for r in nat_rows}, {r["yid"] for r in nat_rows}
    pre = preconditions(nat, ch)
    for side in ("changed_subset", "natural"):
        pre["meaning"][side]["regressions"] = len(pre["meaning"][side]["regressions"])
    out = dict(set=dict(sha256=hashlib.sha256(MPR.set_bytes(payload)).hexdigest(), sentences=payload["sentences"], videos=payload["videos"],
                        per_video=PER_VIDEO), pool=counts, base=base_timing(store),
               disjoint={n: dict(texts=len(keys & t), clips=len(clips & c), set_texts=len(t), set_clips=len(c), videos=len(videos & v),
                                 near_duplicates=near_duplicates(keys, t)) for n, (t, c, v) in sets.items()},
               videos_shared_with_read_sets=len(videos & set().union(*(v for _, _, v in sets.values()))),
               near_duplicates_any=near_duplicates(keys, set().union(*(t for t, _, _ in sets.values()))),
               natural_changed=sum(l_changes(r) for r in nat), natural_fixed_changed=sum(lf_changes(r) for r in nat), changed_subset=len(ch),
               preconditions=pre, natural_long_share={f: round(MPR.long_share(nat, f), 4) for f in FORMS},
               natural_density={f: round(dn(f), 4) for f in FORMS}, predicted_wrist_raw_pooled=round(MPR.W5_SLOPE * (dn(ARM) - dn(BASE)), 4),
               signs_per_sentence={f: round(float(np.mean([len(r["forms"][f]["words"]) for r in nat])), 3) for f in FORMS},
               frames_mean={f: round(float(np.mean([r["forms"][f]["frames"] for r in nat])), 2) for f in FORMS},
               entries=len(words), extra=len(words - held), letters_needed=sorted(w for w in words - held if len(w) == 1),
               reads_per_draw={f: len(v) for f, v in todo.items()}, reads_total=sum(len(v) for v in todo.values()),
               timing_misses=sum(len(check_timing(r)) for r in recs), official_order_dropped=sum(OFFICIAL_ORDER_MISS in _MPR_CHECK_TIMING(r)
                                                                                                    for r in recs))
    vid = {}
    out["structure"] = dict(clusters=[vid.setdefault(r["yid"], len(vid)) for r in nat_rows], changed=[int(l_changes(r)) for r in nat],
                            note="anonymised video index per natural sentence (set order) and whether L changes it: the power model's clusters")
    sizes = collections.Counter(collections.Counter(out["structure"]["clusters"]).values())
    ch_vids = {c for c, x in zip(out["structure"]["clusters"], out["structure"]["changed"]) if x}
    out["videos"] = dict(natural=len(vid), sentences_per_video={str(k): v for k, v in sorted(sizes.items())}, changed_subset=len(ch_vids))
    out["disjoint_all_zero"] = all(v["texts"] == 0 and v["clips"] == 0 for v in out["disjoint"].values())
    out["stacked_caches_complete"] = sum(store.exists(f"{S.PREFIX}/caches/draw{k}/index.json")
                                         and not TV.stacked_complete(json.loads(store.get(f"{S.PREFIX}/caches/draw{k}/index.json")), k)
                                         for k in DRAWS)
    out["timed_caches_pinned"] = sum(hashlib.sha256(store.get(TFC.timed_key(k))).hexdigest() == MPR.TIMED_CACHES[k] for k in DRAWS)
    out["rc0_sha256"] = G.canonical_sha256(TFC.rc0_config())
    print(json.dumps(out, indent=1, default=str), flush=True)
    return 0


# ---- power -------------------------------------------------------------------------------------------------------------------

def simulate_structure(*, clusters: list[int], changed: list[int], truth: float, sd: float, draw_sd: float, spec_sd: float,
                       rho: float = MPR.SPEC_CORRELATION, draws: int = len(DRAWS), reps: int = 1000, boot: int = 1000, seed: int = 0) -> dict:
    """``meaning_pack_read.simulate``'s planning model on the set's own structure: ``clusters`` (a video index per natural sentence, up to
    ``PER_VIDEO`` per video) and ``changed`` (1 where L changes the sentence). Per changed sentence and draw D = truth + s_i + d_u: s_i with
    SD ``sd``, 20% shared by a video's sentences; d_u with SD ``draw_sd``; an unchanged sentence's difference is exactly 0. The changed subset
    is the natural set's changed sentences with the same effects (not a separate draw, as in the meaning pack read, whose changed stratum
    was apart); the sentence-specific margin on it is correlated ``rho`` with the margin. Decided as the verdict decides."""
    rng = np.random.default_rng(seed)
    of, mask = np.asarray(clusters), np.asarray(changed, float)
    idx = np.flatnonzero(mask)
    ch_clusters = of[idx]
    hits = dict(p1=0, changed_guard=0, level=0, specific_guard=0, joint=0)
    ses = []
    for k in range(reps):
        rs_n, rs_c = M.resamples(draws, list(of), boot, seed=k), M.resamples(draws, list(ch_clusters), boot, seed=10 ** 6 + k)

        def effects(c):
            return rng.normal(0, np.sqrt(.2), c.max() + 1)[c] + rng.normal(0, np.sqrt(.8), len(c))
        z = effects(of)
        nat = (truth + sd * z[None, :] + rng.normal(0, draw_sd, draws)[:, None]) * mask[None, :]
        ch = nat[:, idx]
        p1 = M.twoway(nat, rs_n, level=ALPHA)["lower_adjusted"] > -NI_MARGIN
        r = M.twoway(ch, rs_c, level=ALPHA)
        guard = r["lower_adjusted"] > -CHANGED_MARGIN
        zs = rho * z[idx] + np.sqrt(1 - rho ** 2) * effects(ch_clusters)
        spec = spec_sd * zs[None, :] + rng.normal(0, draw_sd, draws)[:, None]
        spec_ok = M.twoway(spec, rs_c, level=ALPHA)["lower_adjusted"] > -CHANGED_SPECIFIC_MARGIN
        hits["p1"] += p1
        hits["changed_guard"] += guard
        hits["level"] += r["lower_adjusted"] > truth
        hits["specific_guard"] += spec_ok
        hits["joint"] += p1 and guard and spec_ok
        ses.append(r["se"])
    return dict({k: round(v / reps, 4) for k, v in hits.items()}, se=round(float(np.mean(ses)), 5), sentences=len(of), changed=len(idx),
                videos=int(of.max() + 1), truth=truth, sd=sd, spec_sd=spec_sd, draw_sd=draw_sd, reps=reps, boot=boot)


def run_power(args) -> int:
    """``meaning_pack_read.simulate`` (the meaning pack read's planning model, decided as the verdict decides) for natural sets of the given
    sizes of which ``--share`` change (the changed subset being those sentences): V's spread, 1.5 x V's and twice M's; truth 0 and -0.01."""
    from tok_probes import write_report_once
    fig = MPR.planning_sd()
    scale = fig["specific_sd"] / fig["v_sentence_sd"]
    out = {}
    structure = getattr(args, "structure_file", None)
    if structure:
        st = json.loads(Path(structure).read_text())["structure"]
        if len(st["clusters"]) != SET_SENTENCES:
            raise SystemExit(f"the structure holds {len(st['clusters'])} sentences, not the set's {SET_SENTENCES}")
        for name, sd in (("v", fig["v_sentence_sd"]), ("v_x1.5", 1.5 * fig["v_sentence_sd"]), ("m_x2", 2 * fig["sentence_sd"])):
            for truth in (0., -.01, -.03):
                key = f"set{SET_SENTENCES}-{name}-truth{truth:g}"
                r = simulate_structure(clusters=st["clusters"], changed=st["changed"], truth=truth, sd=sd, draw_sd=fig["draw_sd"],
                                       spec_sd=sd * scale, reps=args.reps, boot=args.boot)
                out[key] = {x: r[x] for x in ("p1", "changed_guard", "specific_guard", "joint", "level", "se", "changed", "videos")}
                print(key, out[key], flush=True)
        write_report_once(Path(args.output_file), dict(kind=f"{PROBE}-power", model="the set's own structure (dry run): clusters and changed "
                                                       "sentences", set_sha256=SET_SHA, sentences=SET_SENTENCES, per_video=PER_VIDEO,
                                                       level=ALPHA, margin=NI_MARGIN, changed_margin=CHANGED_MARGIN,
                                                       changed_specific_margin=CHANGED_SPECIFIC_MARGIN, reps=args.reps, boot=args.boot,
                                                       figures=fig, results=out))
        return 0
    for n in [int(x) for x in args.changed.split(",")]:
        for name, sd in (("v", fig["v_sentence_sd"]), ("v_x1.5", 1.5 * fig["v_sentence_sd"]), ("m_x2", 2 * fig["sentence_sd"])):
            for truth in (0., -.01):
                key = f"natural{n}-{name}-truth{truth:g}"
                r = MPR.simulate(sentences=n, changed_share=args.share, changed=int(round(args.share * n)), truth=truth, sd=sd,
                                 draw_sd=fig["draw_sd"], spec_sd=sd * scale, reps=args.reps, boot=args.boot)
                out[key] = {x: r[x] for x in ("p1", "changed_guard", "specific_guard", "joint", "level", "se")}
                print(key, out[key], flush=True)
    write_report_once(Path(args.output_file), dict(kind=f"{PROBE}-power", level=ALPHA, margin=NI_MARGIN, changed_margin=CHANGED_MARGIN,
                                                   changed_specific_margin=CHANGED_SPECIFIC_MARGIN, share=args.share, reps=args.reps,
                                                   boot=args.boot, figures=fig, results=out))
    return 0


# ---- the rebinding -------------------------------------------------------------------------------------------------------------

def _run_verdict_with_units(args) -> int:
    """The meaning pack read's ``run_verdict`` with the content-word units computed from the store's resources (report only)."""
    store = open_store(args.store)
    res = MPR.resources(store)
    records = MPR.load_records(store)
    units = sentence_units(records, res)
    with _bound_names(verdict=functools.partial(verdict, units=units)):
        return MPR.run_verdict(args)


NAMES = dict(PROBE=PROBE, JOB_FILE=JOB_FILE, RULE=RULE, EXTRA_FILES=EXTRA_FILES, PREFIX=PREFIX, SET_NAME=SET_NAME, SET_SALT=SET_SALT,
             SET_SENTENCES=SET_SENTENCES, PER_VIDEO=PER_VIDEO, SET_KEY=SET_KEY, SET_SHA=SET_SHA, STRATA=STRATA, BASE=BASE, ARM=ARM, FORMS=FORMS,
             DECISION=DECISION, SELECTION=SELECTION, P_COMPONENTS=("modality",), SMOKE_SENTENCES=SMOKE_SENTENCES)
FUNCTIONS = ("code_digest", "rule_sha256", "declared_time", "check_declared", "allowed", "open_store", "base_timing", "selection", "timing_record",
             "rule_constants", "check_timing", "preconditions", "check_preconditions", "exclusions", "pool", "draw_strata", "stratum_payload", "build_sets",
             "smoke_texts", "strata", "verdict")


@contextlib.contextmanager
def _bound_names(**extra):
    import sys as _sys
    me = _sys.modules[__name__]
    names = dict(NAMES)                                   # ordered updates: an ``extra`` name (a partial verdict) replaces its default
    names.update({f: getattr(me, f) for f in FUNCTIONS})
    names["p_changes"] = l_changes
    names.update(extra)
    saved = {k: getattr(MPR, k) for k in names}
    try:
        for k, v in names.items():
            setattr(MPR, k, v)
        yield MPR
    finally:
        for k, v in saved.items():
            setattr(MPR, k, v)


def bound():
    """The meaning pack read's module with this read's names (``NAMES``, ``FUNCTIONS``, ``p_changes`` = ``l_changes``), restored on exit."""
    return _bound_names()


def build_parser() -> argparse.ArgumentParser:
    p = MPR.build_parser()
    p.description = __doc__.split("\n\n")[0]
    sub = next(a for a in p._actions if isinstance(a, argparse._SubParsersAction))
    sub.choices["power"].set_defaults(changed=",".join(map(str, POWER_NATURAL)), share=POWER_SHARE)
    sub.choices["power"].add_argument("--structure-file", help="the dry run's output: simulate on the set's own clusters and changes")
    return p


COMMANDS = ("sentence-set", "inputs", "entries", "plan", "preflight", "start", "run-draw", "control", "smoke-check", "upload", "recover-draw",
            "others", "upload-log", "exists", "index-sha", "extra-prefix")


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    with bound():
        if args.command == "dry-run":
            return run_dry_run(args)
        if args.command == "power":
            return run_power(args)
        if args.command == "verdict":
            return _run_verdict_with_units(args)
        if args.command == "derive":
            raise SystemExit("no derive: the text-only figures are reports/vocab_miss_inventory.md (scripts/vocab_miss_inventory.py)")
        fn = {"sentence-set": MPR.run_sentence_set, "inputs": run_inputs, "entries": MPR.run_entries, "plan": MPR.run_plan,
              "preflight": MPR.run_preflight, "start": MPR.run_start, "run-draw": MPR.run_draw, "control": MPR.run_control,
              "smoke-check": MPR.run_smoke_check, "upload": MPR.run_upload, "recover-draw": MPR.run_recover_draw, "others": MPR.run_others,
              "upload-log": MPR.run_upload_log, "exists": MPR.run_exists, "index-sha": MPR.run_index_sha, "extra-prefix": MPR.run_extra_prefix}
        return fn[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
