"""Fresh baseline read (rule: ``reports/fresh_baseline_rule.md``, a DRAFT until declared): a REPORT-ONLY baseline of RC0 on the declared
fresh held-out sets. It adopts nothing, rejects nothing and changes no configuration.

**What it reads.** ``dm70-fresh-v1-test`` (2,000 DailyMoth-70h captions, ``e637ff87…``; stratum ``natural``, with the report-only
``complete_sentence`` flag) and the report-only unseen-signer stratum ``fleurs-devtest-fresh-v1`` (450 FLEURS-ASL devtest clips,
``95f3e82b…``; stratum ``fleurs``), both pinned by ``reports/dm70_fresh_set_rule.md`` (declared 2026-12-29 12:38 UTC). The dev set is
never opened.

**Forms** (the same sentences, paired):
- ``R+P+L``: RC0 candidate v5 as it ships (lever L frozen at 7558cbb; the lexical-miss read's selection) at T*, finger filter E;
- ``R+P``: RC0 candidate v4 at T*, finger filter E;
- ``official``: RC0 official: the official words (options ``O``) at the official predicted frames, no finger filter;
- ``real``: the signer's own clip, the state the fresh-set extraction stored (224 x 224 DailyMoth clips; FLEURS cut and re-encoded at
  720p), pinned by ``REFERENCE_STATES_SHA``;
- ``blank``: the blank at the real clip's length (duration-matched to real).

The three composed forms are read per draw by the meaning pack read's engine (``scripts/meaning_pack_read.py``, rebound here as the
L-confirm read rebinds it; ``bound()`` restores every name). Real and blank are deterministic and are read once (``run-reference``), with
the same derangement and next-sentence maps, and an environment check (the blank at the official frames on the first ``ENV_CHECK``
sentences must equal the draws' readings).

**Measures** (instrument v1 ``back-translator-kp2d-uwb-ft-v1``, recogniser v2, the span readings): the likelihood margin over each form's
own duration-matched blank, BLEU, the sentence-specific margin, word spotting, content-word recall, the six wrist readings; every form's
level and the paired differences; gap shares against real and blank; the project-wide wrist non-inferiority guard (report only).
Every bound: the two-way percentile bootstrap over the draws and the clusters (DailyMoth episodes; FLEURS documents), 10,000 resamples.

    python scripts/fresh_baseline_read.py dry-run                     real R2, read-only, counts only: no instrument
    python scripts/fresh_baseline_read.py power --structure-file reports/fresh_baseline_dry_run.json --output-file F
    python scripts/fresh_baseline_read.py inputs | entries | plan | preflight | start | run-draw | control | smoke-check | upload |
        recover-draw | others | upload-log | exists | index-sha | extra-prefix          as scripts/meaning_pack_read.py, on this read
    python scripts/fresh_baseline_read.py reference-start --run <UTC> [--rerun-cause C]
    python scripts/fresh_baseline_read.py run-reference --declared-sha SHA --output-dir W/reference [--smoke]
    python scripts/fresh_baseline_read.py report --declared-sha SHA --prefix D --output-file W/verdict/verdict.json
"""
from __future__ import annotations

import argparse
import collections
import contextlib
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

import evaluator_diagnostics as ED  # noqa: E402,F401   (imported before any rebinding, as in lexical_miss_read)
import dm70_fresh_set as F  # noqa: E402
import lexical_miss_confirm_read as LC  # noqa: E402
import lexical_miss_read as X  # noqa: E402
import meaning_pack_read as MPR  # noqa: E402
import modality_read as M  # noqa: E402
import stacked_read as S  # noqa: E402
import timed_vocab_read as TV  # noqa: E402
import timing_floor_cap_read as TFC  # noqa: E402
import vocab_gate as G  # noqa: E402
import w5_variant_verdict as W5  # noqa: E402
import wrist_guard_history as H  # noqa: E402
from signtranslator.generation import timed_vocabulary as TVL  # noqa: E402

PROBE = "fresh-baseline-read"
JOB_FILE = "runpod/fleet/fresh_baseline.sh"
RULE = ROOT / "reports" / "fresh_baseline_rule.md"
LEDGER_FILE = "reports/wrist_drift_ledger_v5.json"
EXTRA_FILES = (JOB_FILE, "reports/fresh_baseline_rule.md", "configs/rc0/candidate_v4.json", "configs/rc0/candidate_v5.json",
               "configs/rc0/official.json", X.CONCEPT_FILE, LEDGER_FILE, "scripts/dm70_fresh_set.py")
R20 = X.R20
PREFIX = f"{R20}/fresh-baseline-read"
NOT_DECIDED = "report only: this read adopts nothing, rejects nothing and changes no configuration"
# ---- the configuration as it ships: RC0 candidate v5 (pins equal rc_translate's: tests/test_fresh_baseline_read.py) -------------
CANDIDATE_V5_FILE = "configs/rc0/candidate_v5.json"
CANDIDATE_V5_SHA256 = "36b4009632ec1388dbc82d9d774515cdfb0f56caf0af589a21d5322e254578de"     # rc_translate.CANDIDATE_V5_CONFIG_SHA256
LC_VERDICT = (f"{R20}/lexical-miss-confirm/verdict.json", "70e997e42cda66151604de4ebf27a499003f69f3d2bec88ef96a1475227081a9")
LC_VERDICT_KIND = "lexical-miss-confirm-verdict"
LC_RULE_SHA256 = "02ea51edd0a466cc857e69e76bd3ffe4b44f446478e8fcac23b8eaae7b019d4c"
LM_VERDICT = (f"{R20}/lexical-miss-read/verdict.json", "ae79cc64573e9df9ad6f349d8d61b9eccfd0f1739c5077851795061dcae8f4ce")
# ---- forms -------------------------------------------------------------------------------------------------------------------
V4, V5, OFFICIAL = "R+P", "R+P+L", "official"
REAL, BLANK = "real", "blank"
FORMS = (V4, V5, OFFICIAL)                # composed per draw: R+P read on every sentence; R+P+L copies it where its state is the same
TIMED = (V4, V5)                          # timed by T* (the read's form_frames); official at the official frames
REFERENCE_FORMS = (REAL, BLANK)
REPORT_FORMS = (OFFICIAL, V4, V5, REAL, BLANK)
LABELS = {OFFICIAL: "RC0 official", V4: "RC0 candidate v4", V5: "RC0 candidate v5 (live)", REAL: "real signing (stored extraction)",
          BLANK: "blank, duration-matched to real"}
BASE, ARM = V4, V5
DECISION = (V5, V4)                        # the headline comparison (report only)
#: the paired differences reported on every stratum (a minus b, paired per draw and sentence)
PAIRS = ((V5, V4), (V5, OFFICIAL), (V4, OFFICIAL), (REAL, V5), (REAL, OFFICIAL), (V5, BLANK), (OFFICIAL, BLANK), (REAL, BLANK))
GAP_FORMS = (OFFICIAL, V4, V5)
# ---- sets ------------------------------------------------------------------------------------------------------------------------
STRATA = ("natural", "fleurs")
SETS = {"natural": (F.FINAL_SETS["dm70-fresh-v1-test"][0], F.FINAL_SETS["dm70-fresh-v1-test"][1], F.N_TEST),
        "fleurs": (F.FINAL_SETS["fleurs-devtest-fresh-v1"][0], F.FINAL_SETS["fleurs-devtest-fresh-v1"][1], F.FLEURS_EXPECTED["clips"])}
DEV_SET_KEY = F.FINAL_SETS["dm70-fresh-v1-dev"][0]
GROUP = {"natural": "dm70", "fleurs": "fleurs"}
EXT = f"{F.OUT_PREFIX}/extraction"
EXTRACTION_DONE = (f"{EXT}/DONE.json", "b0204c81a95e506197d6bf924f97f81f6929605953cad99d1b190b5d2e2add86")   # the dry run, 2026-12-29
#: the real states (record order: [id, state key, state SHA-256, frames]) as the dry run lists them from the extraction's reports
REFERENCE_STATES_SHA = "026ce0d8f81cf7618ad17e0cfcdacb455b458b25e38ca3c430b7c02ebb7bd459"   # the dry run, 2026-12-29: 2,450 states
MIRROR_PREFIX = "acquisition/2026-12-29-v1/dailymoth-70h-full/"
DM70_CANONICAL = F.DM70 + "/"
#: the dry run's SRT check (why the real reference is not re-extracted from the mirror): canonical TSVs, never the mirror
DRY_RUN_KEYS = frozenset({F.DM70_MANIFEST[0], F.DM70_TRAIN_TSV["manifest"], F.DM70_TRAIN_TSV["srt_data"]})
# ---- draws, pods, bootstrap ----------------------------------------------------------------------------------------------------
DRAWS = tuple(range(201, 217))            # 16 draws (rule section 6): the stored stacked and timed caches of draws 201-216
PODS = {p: DRAWS[p::5] for p in range(5)}  # 4, 3, 3, 3, 3 draws: five L40S at $5.45/h
ENV_CHECK = 64                            # sentences on which the reference pod re-reads the blank at the official frames
BOOT = 10000
ALPHA = .025
LIKELIHOOD_TOLERANCE = MPR.LIKELIHOOD_TOLERANCE
KEPT_FOLDERS = TFC.KEPT_FOLDERS + ("reference",)
READ_FIELDS = ("hypothesis", "own", "deranged", "tokens", "blank_own", "recall", "recall_mismatched", "wrist", "frames")
SMOKE_REFERENCE = 3                        # How2Sign c02 train clips read by the reference smoke (no evaluation set)
# ---- the wrist guard (project-wide since the L-confirm rule; report only here) -----------------------------------------------
WRIST_RATE, WRIST_SIDES, MARGIN_FRACTION, WRIST_MARGIN = LC.WRIST_RATE, LC.WRIST_SIDES, LC.MARGIN_FRACTION, LC.WRIST_MARGIN
GUARD_PAIRS = ((V5, V4), (V5, OFFICIAL))
# ---- power (rule section 6) --------------------------------------------------------------------------------------------------
POWER_DRAWS = (8, 16, 32)
POWER_RHO = (.2, .5)                       # the share of sentence variance shared by a cluster's sentences
LC_STRUCTURE_FILE = "reports/lexical_miss_confirm_dry_run.json"


# ---- small helpers ------------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def swapped(module, **names):
    """``module``'s attributes set to ``names`` for the block, restored on exit (even on error)."""
    saved = {k: getattr(module, k) for k in names}
    try:
        for k, v in names.items():
            setattr(module, k, v)
        yield module
    finally:
        for k, v in saved.items():
            setattr(module, k, v)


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
        raise SystemExit("no declared rule: set FB_DECLARED to the SHA-256 of reports/fresh_baseline_rule.md")
    return T.check_declared(sha, rule=rule or RULE)


# ---- the store ---------------------------------------------------------------------------------------------------------------

_STATE_KEY = re.compile(rf"^{re.escape(EXT)}/(states|reports)/(dm70|fleurs)/([^/]+)\.(npz|json)$")


def allowed(key: str, names: frozenset | None = None, mode: str = "read") -> bool:
    """What this read may open. Refused: the DailyMoth-70h full mirror (any key); the dev set and anything of the fresh-set prefix but the
    test and FLEURS sets, the extraction's DONE.json and the states and reports of the clips those two sets hold (``names``: {(group,
    name)}; without it every state is refused); the extraction's landmarks, plan, log and refusals; the protected copies; C20 and the
    rater draw; the canonical DailyMoth store (its clips and TSVs; the dry run alone reads the manifest and SRT TSVs and MANIFEST.json); any
    reserve, How2Sign test or c00 key; another read's draws, caches, plan, entries or logs: of the lexical-miss and L-confirm reads only
    their verdicts (the switch RC0 v5 cites). This read's prefix. Everything else as the lexical-miss read allows (the meaning pack
    read's engine inputs: stored caches, gates, the T* and meaning pack verdicts, a10's D20 reproduction check)."""
    low = key.lower()
    if key.startswith(MIRROR_PREFIX) or any(w in low for w in F._REFUSED_WORDS):
        return False
    if key.startswith(f"{PREFIX}/"):
        return True
    if key.startswith(f"{F.OUT_PREFIX}/"):
        if key in {k for k, _, _ in SETS.values()} or key == EXTRACTION_DONE[0]:
            return True
        m = _STATE_KEY.match(key)
        if m and names is not None and (m.group(1), m.group(4)) in (("states", "npz"), ("reports", "json")):
            return (m.group(2), m.group(3)) in names
        return False
    if key.startswith(DM70_CANONICAL):
        return mode == "dry-run" and key in DRY_RUN_KEYS
    if key in (M.C20[0], G.RATER_EXPORT[0]) or key.startswith(f"{R20}/rater-read-1/"):
        return False
    if key.startswith(f"{R20}/lexical-miss-confirm/"):
        return key == LC_VERDICT[0]
    if key.startswith(f"{R20}/lexical-miss-read/"):
        return key == LM_VERDICT[0]
    if key.startswith(f"{X.MP_PREFIX}/"):
        return key == X.MP_VERDICT[0]
    return X.allowed(key)


class Store:
    """Every read checked by ``allowed`` (the names of the two sets' clips loaded once, from the pinned sets); writes only under
    ``PREFIX``."""

    def __init__(self, store, mode: str = "read") -> None:
        self._store, self.mode = store, mode
        self.s3, self.bucket = getattr(store, "s3", None), getattr(store, "bucket", None)
        self._names = None

    @property
    def names(self) -> frozenset:
        if self._names is None:
            out = set()
            for stratum, (key, sha, _) in SETS.items():
                for r in json.loads(G.pinned(self._store, (key, sha)))["records"]:
                    out.add((GROUP[stratum], state_name(stratum, r)))
            self._names = frozenset(out)
        return self._names

    def _check(self, key: str) -> None:
        names = self.names if _STATE_KEY.match(key) else None
        if not allowed(key, names, self.mode):
            raise SystemExit(f"{key}: outside what the fresh baseline read may open")

    def get(self, key: str) -> bytes:
        self._check(key)
        return self._store.get(key)

    def exists(self, key: str) -> bool:
        self._check(key)
        return self._store.exists(key)

    def list(self, prefix: str) -> list[str]:
        self._check(prefix)
        return [k for k in self._store.list(prefix) if allowed(k, self.names if _STATE_KEY.match(k) else None, self.mode)]

    def put(self, key: str, payload: bytes):
        if not key.startswith(f"{PREFIX}/"):
            raise SystemExit(f"{key}: the fresh baseline read writes only under {PREFIX}/")
        return self._store.put(key, payload)


def open_store(spec: str, mode: str = "read") -> Store:
    from train_text_to_motion import make_store
    return Store(make_store(spec), mode)


# ---- the configuration as it ships ------------------------------------------------------------------------------------------

def candidate_v5_sha256(path: Path | None = None) -> str:
    return G.canonical_sha256(json.loads((path or ROOT / CANDIDATE_V5_FILE).read_text()))


def base_timing(store, *, declared: str | None = None) -> dict:
    """RC0 as it ships: candidate v4 at T* (the lexical-miss read's ``base_timing``: both verdicts pinned, adopted, not void; candidate
    v4's file pinned) AND candidate v5's switch: its file at the pinned canonical SHA-256, the L-confirm verdict stored with its pinned bytes,
    of its kind and declared rule, not void, adopted and superior, the first lexical-miss verdict it cites stored with its pinned bytes, no
    void marker under the L-confirm read. Refused otherwise (this read reports the configuration that ships, or nothing)."""
    del declared
    out = X.base_timing(store)
    if candidate_v5_sha256() != CANDIDATE_V5_SHA256:
        raise SystemExit(f"{CANDIDATE_V5_FILE} is not the pinned candidate v5")
    body = json.loads(G.pinned(store, LC_VERDICT))
    if body.get("kind") != LC_VERDICT_KIND or body.get("declared_rule_sha256") != LC_RULE_SHA256:
        raise SystemExit(f"{LC_VERDICT[0]}: not the declared L-confirm read's verdict")
    if body.get("void") is not False or body.get("adopted") is not True or (body.get("primary") or {}).get("superior") is not True:
        raise SystemExit(f"{LC_VERDICT[0]}: void, not adopted or not superior: RC0 candidate v5 is not on")
    G.pinned(store, LM_VERDICT)
    return dict(out, rc0="rc0-candidate-v5", candidate_v5_sha256=CANDIDATE_V5_SHA256, lc_verdict=dict(key=LC_VERDICT[0], sha256=LC_VERDICT[1]),
                lm_verdict=dict(key=LM_VERDICT[0], sha256=LM_VERDICT[1]))


# ---- the sentences ------------------------------------------------------------------------------------------------------------

def state_name(stratum: str, record: dict) -> str:
    """The extraction's name of a record's clip: a DailyMoth clip name without ``.mp4``; a FLEURS example id."""
    return record["clip"].rsplit(".", 1)[0] if stratum == "natural" else record["id"]


def pin_of(stratum: str) -> tuple[str, str, int]:
    return SETS[stratum]


def load_records(store) -> list[dict]:
    """Both sets in ``STRATA`` order, each record with its ``stratum``, its cluster as ``video`` (a DailyMoth episode; a FLEURS document)
    and the extraction's ``group`` and ``name`` of its real clip. Refused unless each set holds its pinned count."""
    out = []
    for stratum in STRATA:
        key, sha, n = pin_of(stratum)
        recs = json.loads(G.pinned(store, (key, sha)))["records"]
        if len(recs) != n:
            raise SystemExit(f"{key} holds {len(recs)} records, not {n}")
        for r in recs:
            name = state_name(stratum, r)
            if stratum == "natural":
                out.append(dict(id=f"dm70-{name}", text=r["text"], video=r["video"], stratum=stratum, group="dm70", name=name,
                                complete_sentence=bool(r["complete_sentence"])))
            else:
                out.append(dict(id=f"fleurs-{name}", text=r["text"], video=r["document"], stratum=stratum, group="fleurs", name=name,
                                signer=r["signer"], fs_terms=int(r.get("fs_terms") or 0)))
    if len({r["id"] for r in out}) != len(out):
        raise SystemExit("two records with one id")
    return out


def extraction_reports(store, records: list[dict]) -> dict:
    """{id: the extraction's report of the record's clip} (metadata: status, state key and SHA-256, frames, hand presence)."""
    return {r["id"]: json.loads(store.get(f"{EXT}/reports/{r['group']}/{r['name']}.json")) for r in records}


def reference_manifest(store, records: list[dict], reports: dict | None = None) -> list[list]:
    """[[id, state key, state SHA-256, frames]] in record order, from each clip's extraction report (converted, with a state). Refused if a
    report is missing or not converted (the sets were built from converted clips only)."""
    reports = reports if reports is not None else extraction_reports(store, records)
    out = []
    for r in records:
        rep = reports[r["id"]]
        if rep.get("status") != "converted" or not rep.get("state_key") or not rep.get("state_sha256"):
            raise SystemExit(f"{r['id']}: its extraction report is not a converted state")
        if rep["state_key"] != f"{EXT}/states/{r['group']}/{r['name']}.npz":
            raise SystemExit(f"{r['id']}: its report names another state")
        out.append([r["id"], rep["state_key"], rep["state_sha256"], int(rep["frames"])])
    return out


def manifest_sha256(manifest: list[list]) -> str:
    return hashlib.sha256(json.dumps(manifest, separators=(",", ":")).encode()).hexdigest()


def check_reference_manifest(manifest: list[list]) -> None:
    if REFERENCE_STATES_SHA == "PENDING":
        raise SystemExit("REFERENCE_STATES_SHA is not pinned: run the dry run and commit its reference_states_sha256 before any job")
    if manifest_sha256(manifest) != REFERENCE_STATES_SHA:
        raise SystemExit(f"the real states listed are {manifest_sha256(manifest)}, not the pinned {REFERENCE_STATES_SHA}")


# ---- forms: selection, timing record, timing check -------------------------------------------------------------------------

def selection(text: str, res: dict, form: str) -> tuple[list, list, list]:
    """(rows, words, groups): the official words by the official options; R+P and R+P+L by the lexical-miss read's own selection (lever L
    frozen at 7558cbb, as RC0 candidate v5 imports it)."""
    if form == OFFICIAL:
        return M.selection(text, res["r10"], res["options"]["O"])
    if form not in TIMED:
        raise ValueError(f"no selection for {form!r}")
    return X.selection(text, res, form)


_MPR_TIMING_RECORD = MPR.timing_record


def units_or_none(text: str, rows) -> list | None:
    """The reference's content units under a plan (``lexical_miss_read.units_of``), or None when the content-word tokeniser cannot line the
    text up (e.g. a dotted capital I, whose lower case is two characters): such a sentence has no content-word measure in any form, and is
    counted (``untraced``), never dropped from any other measure."""
    try:
        return X.units_of(text, rows)
    except ValueError:
        return None


def coverage_of(text: str, res: dict) -> dict | None:
    """{form: {content, signed, signed_positions}}: the reference's content tokens and the ones each composed form's plan signs; None when
    the text has no content units (``units_or_none``)."""
    out = {}
    for f in FORMS:
        us = units_or_none(text, selection(text, res, f)[0])
        if us is None:
            return None
        out[f] = dict(content=len(us), signed=sum(u["signed"] for u in us), signed_positions=[u["i"] for u in us if u["signed"]])
    return out


def timing_record(text: str, res: dict, b: dict, timing: str) -> dict:
    """The meaning pack read's timing record of R+P and R+P+L (at ``timing``, T*), plus the official form: the official words at the
    official frames (``n``, ``w`` and ``vt_frames`` the official selection's own), its plan weights, cores and meaning record; and
    ``coverage`` of the three forms (text only)."""
    import round15_stage2 as r2
    with swapped(MPR, FORMS=TIMED, BASE=V4, selection=selection):
        rec = _MPR_TIMING_RECORD(text, res, b, timing)
    off = rec["official"]
    rows, words, groups = selection(text, res, OFFICIAL)
    if list(words) != list(off["words"]) or any(g is not None for g in groups):
        raise SystemExit("the official selection is not the official words")
    weights = [float(x) for x in r2.plan_words(list(words), b["plan_model"], res["vocab"])["weights"]] if words else []
    cores = MPR.sign_cores(words, b, res) if words else []
    forms = dict(rec["forms"])
    forms[OFFICIAL] = dict(words=list(words), groups=list(groups), weights=weights, cores=list(cores), meaning=MPR.meaning_record(text, rows),
                           n=off["n"], w=off["w"], frames=off["frames"], vt_frames=off["frames"])
    return dict(rec, forms={f: forms[f] for f in FORMS}, coverage=coverage_of(text, res))


def check_timing(rec: dict) -> list[str]:
    """R+P and R+P+L: the lexical-miss read's timing check (the meaning pack read's, with its one dropped condition) on those two forms;
    the official form: exactly the official words, no letter, at the official frames, its weights, cores and groups one per word."""
    out = []
    off, forms = rec["official"], rec["forms"]
    if sorted(forms) != sorted(FORMS):
        return ["not the read's forms"]
    o = forms[OFFICIAL]
    if o["words"] != off["words"] or o["n"] != off["n"] or o["w"] != off["w"]:
        out.append("official: not the official words")
    if any(g is not None for g in o["groups"]):
        out.append("official: a spelled word")
    if o["frames"] != off["frames"] or o["vt_frames"] != off["frames"]:
        out.append("official: not at the official frames")
    if not (len(o["weights"]) == len(o["cores"]) == len(o["groups"]) == len(o["words"])):
        out.append("official: weights, cores, groups and words differ in number")
    with swapped(MPR, FORMS=TIMED, BASE=V4):
        out += X.check_timing(dict(rec, forms={f: forms[f] for f in TIMED}))
    return out


def p_changes(rec: dict) -> bool:
    """L changes the sentence's words (text only): RC0 v5's words are not RC0 v4's."""
    return rec["forms"][V5]["words"] != rec["forms"][V4]["words"]


def rule_constants() -> dict:
    return dict(X.rule_constants(), forms=list(FORMS), report_forms=list(REPORT_FORMS), timed=list(TIMED), official_frames="predicted",
                official_filter=False, frozen=dict(LC.FROZEN), candidate_v5_sha256=CANDIDATE_V5_SHA256, lc_verdict_sha256=LC_VERDICT[1],
                draws=list(DRAWS), sets={s: pin_of(s)[1] for s in STRATA}, reference_states_sha256=REFERENCE_STATES_SHA,
                extraction_done_sha256=EXTRACTION_DONE[1], env_check=ENV_CHECK, bootstrap=BOOT, alpha=ALPHA, wrist_margin=WRIST_MARGIN,
                pairs=[list(p) for p in PAIRS])


def text_report(natural: list[dict], changed: list[dict]) -> dict:
    """In place of the preconditions (this read has none: it refuses nothing on text): the text-only figures of the three forms on the
    natural set and on the sentences L changes. Recorded in the plan; never refuses."""
    out = dict(report_only=True)
    for name, recs in (("natural", natural), ("changed_subset", changed)):
        traced = [r for r in recs if r["coverage"] is not None]
        content = sum(r["coverage"][V4]["content"] for r in traced)
        out[name] = dict(sentences=len(recs), untraced=len(recs) - len(traced),
                         coverage={f: round(sum(r["coverage"][f]["signed"] for r in traced) / content, 6) if content else None for f in FORMS},
                         completeness={f: MPR.completeness(recs, f)["complete_share"] for f in FORMS},
                         long_share={f: round(MPR.long_share(recs, f), 4) for f in FORMS})
    return out


# ---- composition and reads -------------------------------------------------------------------------------------------------

_MPR_COMPOSE_AT = MPR.compose_at
_TV_STRATUM_MAPS = TV.stratum_maps


def compose_forms(b: dict, res: dict, states: dict, sentences: list[dict], plan: dict, template) -> tuple[dict, dict]:
    """The meaning pack read's ``compose_forms`` with the official form unfiltered (RC0 official has no finger filter): each form's words
    at its recorded frames; the finger filter on R+P and R+P+L; equal (words, groups, frames, filter) share one state; a form with no word
    is the blank at its frames."""
    from signtranslator.generation.composition_v2 import finger_filter_state
    margin = float(plan["base_options"][plan["base_options"].index("--core-margin") + 1])
    hz, order = plan["finger"]
    out, rec = {f: [] for f in FORMS}, {f: [] for f in FORMS}
    for i, s in enumerate(sentences):
        done = {}
        for f in FORMS:
            x = s["forms"][f]
            filtered = f != OFFICIAL
            key = (MPR.state_key(x), filtered)
            if key not in done:
                if x["words"]:
                    st, fp = _MPR_COMPOSE_AT(b, res, states, x["words"], x["groups"], x["frames"], margin=margin,
                                             sample_id=f"round15-eval-{S.VARIANT}@predicted:{i}")
                    if filtered:
                        st = finger_filter_state(st, hz, order=order)
                else:
                    st, fp = S.blank_of(template, x["frames"]), dict(frames=x["frames"], fit="empty", cores=[], windows=[])
                done[key] = (st, fp)
            st, fp = done[key]
            out[f].append(st)
            rec[f].append(dict(fp, words=list(x["words"]), groups=list(x["groups"]), empty=not x["words"], filtered=filtered))
    return out, rec


def copy_source(s: dict, form: str) -> str | None:
    """The earlier filtered form whose state ``form``'s is (equal words, groups and frames), or None (read). R+P and the official form
    are always read: the official form is unfiltered, so it is never another form's state."""
    if form in (V4, OFFICIAL):
        return None
    for f in FORMS[:FORMS.index(form)]:
        if f != OFFICIAL and MPR.state_key(s["forms"][f]) == MPR.state_key(s["forms"][form]) and copy_source(s, f) is None:
            return f
    return None


def text_maps(kinds: list[str], seed: int = 0, *, texts: list[str]) -> tuple[list[int], list[int]]:
    """The timed read's maps (a derangement within each stratum, seed ``seed``; the next sentence of the stratum), repaired so no sentence
    is paired with a sentence of the same normalised text (FLEURS holds one text signed by several interpreters): a derangement pair with
    equal texts swaps targets with the first later sentence of its stratum (cyclically) where both swaps hold; the next sentence skips
    sentences of the same text. With no repeated text, exactly the timed read's maps."""
    from round20_lib import text_key
    perm, nxt = (list(x) for x in _TV_STRATUM_MAPS(kinds, seed))
    keys = [text_key(t) for t in texts]
    for kind in dict.fromkeys(kinds):
        idx = [i for i, k in enumerate(kinds) if k == kind]
        if len({keys[i] for i in idx}) < 2:
            continue
        for j, i in enumerate(idx):
            if keys[perm[i]] == keys[i]:
                for a in idx[j + 1:] + idx[:j]:
                    pi, pa = perm[i], perm[a]
                    if keys[pa] != keys[i] and pa != i and keys[pi] != keys[a] and pi != a:
                        perm[i], perm[a] = pa, pi
                        break
                else:
                    raise SystemExit(f"stratum {kind}: no derangement keeps every pair's texts apart")
            nxt[i] = next(idx[(j + d) % len(idx)] for d in range(1, len(idx) + 1) if keys[idx[(j + d) % len(idx)]] != keys[i])
    return perm, nxt


def read_subsets(store, forms: dict, todo: dict, texts: list[str], device: str, template, kinds: list[str]) -> dict:
    """``timed_vocab_read.read_subsets`` (v1's hypothesis, own and deranged likelihoods, the blank at the form's length, recogniser v2's
    recalls, the six span readings) with ``text_maps`` in place of its maps."""
    with swapped(TV, stratum_maps=functools.partial(text_maps, texts=list(texts))):
        return TV.read_subsets(store, forms, todo, texts, device, template, kinds)


# ---- run commands bound to this read ------------------------------------------------------------------------------------------

def run_inputs(args) -> int:
    """Before any spend: the GPU, the frozen lever, RC0 v5's switch, both sets at their pins, the real states listed at their pin (each
    stored with its SHA-256), the stored stacked and timed caches of every draw, the code digest. Counts only."""
    import parent_controls as PC
    PC.check_gpu(args.expect_gpu)
    LC.check_frozen()
    store = open_store(args.store)
    base = base_timing(store)
    G.pinned(store, EXTRACTION_DONE)
    records = load_records(store)
    manifest = reference_manifest(store, records)
    check_reference_manifest(manifest)
    missing = [i for i, key, _, _ in manifest if not store.exists(key)]
    if missing:
        raise SystemExit(f"{missing[0]}: its real state is not stored")
    check_state_loader(store, records, manifest)
    MPR.stored_caches(store, list(DRAWS))
    Path(args.set_file).write_text(json.dumps(dict(sets={s: pin_of(s)[1] for s in STRATA}, reference=REFERENCE_STATES_SHA)))
    print(json.dumps(dict(inputs="clear", base=base["timing"], rc0=base["rc0"], records=len(records), code_digest=code_digest())), flush=True)
    return 0


# ---- the reference: real and blank, read once -------------------------------------------------------------------------------

def check_state_loader(store, records: list[dict], manifest: list[list]) -> None:
    """The reference's loader on this pod, with no instrument: the first real state of each stratum loaded through its SHA-256 at 24 fps,
    at the frames its extraction report records."""
    from evaluate_text_to_motion import at_rate, load_state
    import round15_compose_eval as CE
    for stratum in STRATA:
        i = next(j for j, r in enumerate(records) if r["stratum"] == stratum)
        _, key, sha, frames = manifest[i]
        if len(at_rate(load_state(store, key, sha), CE.FPS).timestamps) != frames:
            raise SystemExit(f"{records[i]['id']}: its real state does not load at its recorded frames")


def reference_forms(store, records: list[dict], manifest: list[list] | None, template, *, smoke: bool) -> tuple[dict, dict]:
    """({"real": states, "blank": states, "env": states}, todo): each record's real state (SHA-checked; at 24 fps), the blank at its
    length, and the blank at the official frames on the first ``ENV_CHECK`` records (the environment check)."""
    from evaluate_text_to_motion import at_rate, load_state
    import round15_compose_eval as CE
    if smoke:
        states = [at_rate(load_state(store, r["state_key"], r["state_sha256"]), CE.FPS) for r in records]
    else:
        states = [at_rate(load_state(store, key, sha), CE.FPS) for _, key, sha, _ in manifest]
        bad = [m[0] for m, st in zip(manifest, states) if len(st.timestamps) != m[3]]
        if bad:
            raise SystemExit(f"{bad[0]}: not the frames its extraction report records")
    n = len(records)
    env_n = min(ENV_CHECK, n)
    env = [S.blank_of(template, r["official_frames"]) for r in records[:env_n]]
    forms = {REAL: states, BLANK: [S.blank_of(template, len(st.timestamps)) for st in states], "env": env + [None] * (n - env_n)}
    todo = {REAL: list(range(n)), BLANK: list(range(n)), "env": list(range(env_n))}
    return forms, todo


def reference_control(body: dict, records: list[dict], manifest: list[list] | None, *, smoke: bool) -> list[str]:
    """What must hold of the reference read: its sentences in order; real and blank read on every one with finite likelihoods; real at
    its recorded frames; the blank's own reading equal to the blank at the real length (the same state) within the tolerance; the
    environment rows on the first ``ENV_CHECK`` sentences."""
    misses = []
    rows = body.get("rows") or []
    if [r.get("id") for r in rows] != [r["id"] for r in records]:
        return ["not the sentences in order"]
    for i, row in enumerate(rows):
        broken = [f for f in REFERENCE_FORMS if not all(np.isfinite(float((row.get(f) or {}).get(k) if (row.get(f) or {}).get(k) is not None
                                                                                else np.nan)) for k in ("own", "deranged", "blank_own"))]
        if broken:
            misses += [f"{row['id']} {f}: a likelihood is missing" for f in broken]
            continue
        if not smoke and row[REAL].get("frames") != manifest[i][3]:
            misses.append(f"{row['id']}: real not at its recorded frames")
        if row[BLANK].get("frames") != row[REAL].get("frames"):
            misses.append(f"{row['id']}: the blank is not at the real length")
        if abs(row[BLANK]["own"] - row[REAL]["blank_own"]) > LIKELIHOOD_TOLERANCE or abs(row[BLANK]["blank_own"] - row[REAL]["blank_own"]) > LIKELIHOOD_TOLERANCE:
            misses.append(f"{row['id']}: the blank's reading is not the real length's blank")
        if i < min(ENV_CHECK, len(rows)) and not np.isfinite(float((row.get("env") or {}).get("own", np.nan))):
            misses.append(f"{row['id']}: no environment reading")
    if not rows:
        misses.append("no sentence")
    return misses


def smoke_reference_records(res: dict) -> list[dict]:
    """The reference smoke's clips: the first ``SMOKE_REFERENCE`` How2Sign c02 train records with a text and a continuous state (manifest
    order; no evaluation set)."""
    out = []
    for r in res["manifest"]["records"]:
        if r.get("corpus") == G.H2S and r.get("partition") == "train" and r.get("signer_component") == "c02" and r.get("text") \
                and (r.get("continuous") or {}).get("state_key"):
            out.append(dict(id=f"smoke-{r['sign']}", text=r["text"], stratum="natural", state_key=r["continuous"]["state_key"],
                            state_sha256=r["continuous"]["state_sha256"]))
            if len(out) == SMOKE_REFERENCE:
                break
    return out


def run_reference_start(args) -> int:
    """The reference's start marker (``reference/started-<run>.json``), before it reads: refused when the reference stands, or when an earlier
    start stands and no ``--rerun-cause`` names why (the earlier read was lost: real and blank are deterministic, so a reread reads the same
    states; the cause is recorded)."""
    from datetime import datetime, timezone
    from tok_probes import environment
    store = open_store(args.store)
    base = f"{PREFIX}/reference/"
    if store.exists(f"{base}control.json"):
        raise SystemExit("the reference stands (write-once)")
    earlier = [k for k in store.list(base) if k[len(base):].startswith("started-")]
    if earlier and not (args.rerun_cause or "").strip():
        raise SystemExit(f"{earlier[0]}: an earlier reference start stands; a rerun needs --rerun-cause")
    key = f"{base}started-{args.run}.json"
    if store.exists(key):
        raise SystemExit(f"{key} exists")
    store.put(key, json.dumps(dict(kind=f"{PROBE}-reference-started", run=args.run, earlier=earlier, cause=args.rerun_cause,
                                   code_digest=code_digest(), rule_sha256=rule_sha256(), environment=environment(),
                                   started_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")), indent=1, sort_keys=True).encode())
    print(json.dumps(dict(started=key)), flush=True)
    return 0


def run_reference(args) -> int:
    """Real and blank (duration-matched to real) on every sentence, once, by the draws' instruments and maps; the environment rows; the
    reference control. Writes ``reference.json`` then ``control.json`` to ``--output-dir`` (the job uploads them to ``reference/``)."""
    from tok_probes import environment, write_report_once
    store = open_store(args.store)
    if args.smoke:
        rule = None
    else:
        rule = check_declared(args.declared_sha)
        if store.exists(f"{PREFIX}/reference/control.json"):
            raise SystemExit("the reference stands (write-once)")
        if not [k for k in store.list(f"{PREFIX}/reference/") if k.rsplit("/", 1)[1].startswith("started-")]:
            raise SystemExit("no reference start marker: run reference-start first")
    res = MPR.resources(store)
    b = S.bundle(store, res)
    template = S.blank_template(store, res["manifest"])
    if args.smoke:
        records, manifest = smoke_reference_records(res), None
    else:
        records = load_records(store)
        manifest = reference_manifest(store, records)
        check_reference_manifest(manifest)
    for r in records:
        r["official_frames"] = TV.official_frames(b, r["text"])
    forms, todo = reference_forms(store, records, manifest, template, smoke=args.smoke)
    texts, kinds = [r["text"] for r in records], [r["stratum"] for r in records]
    reads = read_subsets(store, forms, todo, texts, args.device, template, kinds)
    rows = []
    for i, r in enumerate(records):
        row = dict(id=r["id"], stratum=r["stratum"], official_frames=r["official_frames"],
                   **{f: {k: reads[f][i].get(k) for k in READ_FIELDS} for f in REFERENCE_FORMS})
        if i < min(ENV_CHECK, len(records)):
            row["env"] = dict(frames=r["official_frames"], own=reads["env"][i]["own"])
        rows.append(row)
    body = dict(kind=f"{PROBE}-reference", smoke=args.smoke, rows=rows, reference_states_sha256=None if args.smoke else REFERENCE_STATES_SHA,
                sets=None if args.smoke else {s: pin_of(s)[1] for s in STRATA}, code_digest=code_digest(), rule_sha256=rule_sha256(),
                declared_rule_sha256=rule, environment=environment(), env_check=ENV_CHECK)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_report_once(out / "reference.json", body)
    misses = reference_control(body, records, manifest, smoke=args.smoke)
    write_report_once(out / "control.json", dict(kind=f"{PROBE}-reference-control", smoke=args.smoke, reproduced=not misses, misses=misses[:50],
                                                 missed=len(misses), code_digest=code_digest(), rule_sha256=rule_sha256(),
                                                 environment=environment(), reference_sha256=hashlib.sha256((out / "reference.json").read_bytes()).hexdigest()))
    print(json.dumps(dict(reference=len(rows), reproduced=not misses, missed=len(misses))), flush=True)       # counts only
    return 0 if not misses else 3


# ---- the report (report only) -------------------------------------------------------------------------------------------------

def form_rows(shards: dict, reference: dict, form: str, i: int, k: int) -> dict:
    """One sentence's reads of ``form`` on draw ``k`` (a reference form: the same every draw)."""
    if form in REFERENCE_FORMS:
        return reference["rows"][i][form]
    return shards[k]["rows"][i]["forms"][form]


def field_of(x: dict, field: str):
    if field == "margin":
        return None if x.get("own") is None or x.get("blank_own") is None else x["own"] - x["blank_own"]
    if field == "specific":
        return None if x.get("own") is None or x.get("deranged") is None else x["own"] - x["deranged"]
    if field == "spotting":
        return None if x.get("recall") is None or x.get("recall_mismatched") is None else x["recall"] - x["recall_mismatched"]
    return x.get(field)


def matrix(shards: dict, reference: dict, form: str, field: str, idx) -> np.ndarray:
    """(draws, sentences of ``idx``) of one field of a form; a reference form repeats its one reading on every draw."""
    rows = []
    for k in DRAWS:
        vals = [field_of(form_rows(shards, reference, form, i, k), field) for i in idx]
        rows.append([np.nan if v is None else float(v) for v in vals])
    return np.asarray(rows, float)


def wrist_matrix(shards: dict, reference: dict, form: str, rate: str, side: str, idx) -> np.ndarray:
    return np.array([[np.nan if ((form_rows(shards, reference, form, i, k).get("wrist") or {}).get(rate) or {}).get(side) is None
                      else form_rows(shards, reference, form, i, k)["wrist"][rate][side] for i in idx] for k in DRAWS], float)


def hypotheses(shards: dict, reference: dict, form: str, idx) -> list[list[str]]:
    return [[form_rows(shards, reference, form, i, k)["hypothesis"] for i in idx] for k in DRAWS]


def boot_means(D: np.ndarray, rs) -> np.ndarray:
    """Each resample's mean (``modality_read.twoway``'s arithmetic): the resampled draws' mean of the cluster-weighted sentence means."""
    D = np.asarray(D, float)
    ok = np.isfinite(D)
    vals = np.where(ok, D, 0.)
    draws, w = rs
    with np.errstate(invalid="ignore", divide="ignore"):         # a resample with no reading (a blank's wrist) has no mean
        per = (vals @ w.T) / (ok.astype(float) @ w.T)
        return np.take_along_axis(per, draws.T, axis=0).mean(0)


def bleu_means(hyps: list[list[str]], refs: list[str], rs) -> tuple[float, np.ndarray]:
    """(the mean over draws of each draw's corpus BLEU, each resample's mean): the resample's cluster weights on every draw's statistics,
    its draws averaging them (``modality_read.twoway_bleu``'s arithmetic for one form)."""
    from sentence_exposure_diagnostic import bleu_from_stats, bleu_stats
    A = np.stack([bleu_stats(h, refs) for h in hyps])
    per_draw = np.array([bleu_from_stats(A[k].sum(0)) for k in range(A.shape[0])])
    draws, w = rs
    means = np.empty(len(w))
    for b in range(len(w)):
        sa = np.einsum("s,ksd->kd", w[b], A)
        means[b] = np.array([bleu_from_stats(sa[k]) for k in range(A.shape[0])])[draws[b]].mean()
    return float(per_draw.mean()), means


def summary(point: float, means: np.ndarray, digits: int = 6) -> dict:
    """The point and the resamples' 95% interval, one-sided 97.5% lower bound and SE; None where there is no finite value."""
    means = np.asarray(means, float)
    means = means[np.isfinite(means)]
    value = round(float(point), digits) if np.isfinite(point) else None
    if len(means) < 2:
        return dict(value=value, ci95=None, lower_adjusted=None, se=None)
    return dict(value=value, ci95=[round(float(np.percentile(means, 2.5)), digits), round(float(np.percentile(means, 97.5)), digits)],
                lower_adjusted=round(float(np.percentile(means, 100 * ALPHA)), digits), se=round(float(means.std(ddof=1)), digits))


def mean_point(D: np.ndarray) -> float:
    """The mean over draws of each draw's mean over the sentences with a value."""
    with np.errstate(all="ignore"):
        per = np.array([np.nanmean(row) if np.isfinite(row).any() else np.nan for row in D])
    return float(np.nanmean(per)) if np.isfinite(per).any() else float("nan")


def recall_matrices(shards: dict, reference: dict, form: str, idx, units: dict, *, status: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(hits, units), each (draws, sentences): the reference's content units (``units``: {form: [units per sentence]}; a reference form uses
    R+P's units, whose words are the reference's whatever the plan) found in the form's hypothesis (``content_words``), optionally only the
    units of one plan ``status`` under that form."""
    from signtranslator.eval import content_words as CW
    lex = X.lexicon()
    us = units[form if form in FORMS else V4]
    num, den = np.zeros((len(DRAWS), len(idx))), np.zeros((len(DRAWS), len(idx)))
    for c, i in enumerate(idx):
        keep = [u for u in us[i] if status is None or u["status"] == status]
        if not keep:
            continue
        for d, k in enumerate(DRAWS):
            hk = CW.hypothesis_keys(form_rows(shards, reference, form, i, k)["hypothesis"], lex)
            den[d, c] = len(keep)
            num[d, c] = sum(bool(CW.unit_keys(u) & hk) for u in keep)
    return num, den


def sentence_units(records: list[dict], res: dict) -> dict:
    """{form: [content units per sentence]} of the three composed forms, each unit with its plan status under that form (text only); a
    sentence the content-word tokeniser cannot read has no unit in any form (``units_or_none``)."""
    out = {f: [] for f in FORMS}
    for r in records:
        us = {f: units_or_none(r["text"], selection(r["text"], res, f)[0]) for f in FORMS}
        for f in FORMS:
            out[f].append([] if any(u is None for u in us.values()) else us[f])
    return out


def span_side(value: float, rate: str, side: str) -> str:
    lo, hi = W5.SPAN[rate][side]
    return "above" if value > hi else "below" if value < lo else "inside"


def wrist_guard(shards: dict, reference: dict, records: list[dict], arm: str, base: str, idx, rs) -> dict:
    """The project-wide wrist non-inferiority guard (the L-confirm rule section 5; ``wrist_guard_history.side_rule``), REPORT ONLY: for each
    raw reading, the one-sided 97.5% two-way bounds of arm − base on the side away from the real-signer span within delta (2.5% of the
    span's width); the side from the base's mean; a missing reading left out; 3 Hz reported."""
    out = {}
    for rate in ("raw", "3hz"):
        out[rate] = {}
        for side in WRIST_SIDES:
            Db = wrist_matrix(shards, reference, base, rate, side, idx)
            D = wrist_matrix(shards, reference, arm, rate, side, idx) - Db
            lo = M.twoway(D, rs, level=ALPHA)["lower_adjusted"]
            up = -M.twoway(-D, rs, level=ALPHA)["lower_adjusted"]
            base_mean = float(np.nanmean(np.nanmean(Db, 1)))
            span = W5.SPAN[rate][side]
            delta = round(MARGIN_FRACTION * (span[1] - span[0]), 5)
            where, holds = H.side_rule(base_mean, lo, up, span, delta)
            out[rate][side] = dict(base=round(base_mean, 5), span=list(span), base_side=where, difference=round(float(np.nanmean(np.nanmean(D, 1))), 6),
                                   lower=round(float(lo), 6), upper=round(float(up), 6), margin=delta, holds=bool(holds), decides=False)
    return dict(arm=arm, base=base, holds=all(out[WRIST_RATE][s]["holds"] for s in WRIST_SIDES), readings=out, report_only=True,
                rule="the L-confirm rule's wrist guard (section 5), project-wide; reported here, deciding nothing")


def level_of(shards, reference, records, form, idx, rs, units) -> dict:
    refs = [records[i]["text"] for i in idx]
    out = {}
    for field in ("margin", "own", "blank_own", "specific", "spotting", "recall"):
        D = matrix(shards, reference, form, field, idx)
        out[field] = summary(mean_point(D), boot_means(D, rs))
    point, means = bleu_means(hypotheses(shards, reference, form, idx), refs, rs)
    out["bleu"] = summary(point, means, 4)
    num, den = recall_matrices(shards, reference, form, idx, units)
    out["content_word_recall"] = ED.ratio(num, den, rs) if den.sum() else None
    if form in FORMS:
        out["content_word_recall_by_status"] = {}
        for status in ("signed_exact", "signed_fallback", "signed_mapped", "dropped_unmatched"):
            n_, d_ = recall_matrices(shards, reference, form, idx, units, status=status)
            if d_.sum():
                out["content_word_recall_by_status"][status] = ED.ratio(n_, d_, rs)
    out["wrist"] = {}
    for rate in ("raw", "3hz"):
        out["wrist"][rate] = {}
        for side in WRIST_SIDES:
            W = wrist_matrix(shards, reference, form, rate, side, idx)
            s = summary(mean_point(W), boot_means(W, rs), 5)
            s["span_side"] = None if s["value"] is None else span_side(s["value"], rate, side)
            s["readings"] = int(np.isfinite(W[0]).sum())
            out["wrist"][rate][side] = s
    return out


def difference_of(shards, reference, records, a, b, idx, rs, units) -> dict:
    refs = [records[i]["text"] for i in idx]
    out = {}
    for field in ("margin", "own", "blank_own", "specific", "spotting"):
        out[field] = M.twoway(matrix(shards, reference, a, field, idx) - matrix(shards, reference, b, field, idx), rs, level=ALPHA)
    out["bleu"] = M.twoway_bleu(hypotheses(shards, reference, a, idx), hypotheses(shards, reference, b, idx), refs, rs, level=ALPHA)
    na, da = recall_matrices(shards, reference, a, idx, units)
    nb, db = recall_matrices(shards, reference, b, idx, units)
    out["content_word_recall"] = ED.ratio_difference(na, da, nb, db, rs) if da.sum() and db.sum() else None
    return out


def gap_shares(shards, reference, records, idx, rs) -> dict:
    """Per composed form, (form − blank) / (real − blank) on BLEU and spotting, and form margin / real margin on the likelihood margin
    (each margin is over its own duration-matched blank, so the blank's margin is 0 by construction): the point from the point values,
    the interval from the same resamples (a resample whose denominator is not positive has no share)."""
    refs = [records[i]["text"] for i in idx]
    bleu = {f: bleu_means(hypotheses(shards, reference, f, idx), refs, rs) for f in GAP_FORMS + REFERENCE_FORMS}
    spot = {f: (mean_point(m), boot_means(m, rs)) for f in GAP_FORMS + REFERENCE_FORMS for m in [matrix(shards, reference, f, "spotting", idx)]}
    marg = {f: (mean_point(m), boot_means(m, rs)) for f in GAP_FORMS + (REAL,) for m in [matrix(shards, reference, f, "margin", idx)]}

    def share(num_pt, num_bs, den_pt, den_bs):
        with np.errstate(all="ignore"):
            bs = np.where(den_bs > 0, num_bs / np.where(den_bs > 0, den_bs, 1.), np.nan)
        pt = num_pt / den_pt if den_pt > 0 else float("nan")
        return dict(summary(pt, bs, 4), denominator_positive=bool(den_pt > 0), resamples_without_share=int((~(den_bs > 0)).sum()))
    out = {}
    for f in GAP_FORMS:
        out[f] = dict(bleu=share(bleu[f][0] - bleu[BLANK][0], bleu[f][1] - bleu[BLANK][1], bleu[REAL][0] - bleu[BLANK][0], bleu[REAL][1] - bleu[BLANK][1]),
                      spotting=share(spot[f][0] - spot[BLANK][0], spot[f][1] - spot[BLANK][1], spot[REAL][0] - spot[BLANK][0],
                                     spot[REAL][1] - spot[BLANK][1]),
                      margin=share(marg[f][0], marg[f][1], marg[REAL][0], marg[REAL][1]))
    return out


def stratum_report(shards, reference, records, idx, units, *, boot: int) -> dict:
    if not idx:
        return dict(sentences=0)
    rs = M.resamples(len(DRAWS), [records[i]["video"] for i in idx], boot)
    rows0 = [shards[DRAWS[0]]["rows"][i] for i in idx]
    changed = sum(r["forms"][V5]["words"] != r["forms"][V4]["words"] for r in rows0)
    return dict(sentences=len(idx), clusters=len({records[i]["video"] for i in idx}), l_changes=changed,
                levels={f: level_of(shards, reference, records, f, idx, rs, units) for f in REPORT_FORMS},
                differences={f"{a} minus {b}": difference_of(shards, reference, records, a, b, idx, rs, units) for a, b in PAIRS},
                gap_share=gap_shares(shards, reference, records, idx, rs),
                wrist_guard={f"{a} against {b}": wrist_guard(shards, reference, records, a, b, idx, rs) for a, b in GUARD_PAIRS},
                lengths=dict(MPR.length_read(shards, idx), real=real_lengths(reference, idx)))


def real_lengths(reference: dict, idx) -> dict:
    fr = np.array([reference["rows"][i][REAL]["frames"] for i in idx], float)
    ratio = fr / np.array([reference["rows"][i]["official_frames"] for i in idx], float)
    return dict(frames_mean=round(float(fr.mean()), 2), ratio_to_official=dict(median=round(float(np.median(ratio)), 4),
                                                                              p95=round(float(np.percentile(ratio, 95)), 4)))


def reference_void(reference: dict | None, control: dict | None, shards: dict, records: list[dict], *, declared: str) -> list[str]:
    """Why the reference cannot be read with the draws: missing; its control did not hold; a smoke; another rule, code or set; not the
    sentences in order; its environment rows differ from the draws' blank at the official frames (another environment)."""
    if reference is None or control is None:
        return ["the reference is not stored"]
    out = []
    if control.get("reproduced") is not True:
        out.append("the reference control did not hold")
    if reference.get("smoke") or control.get("smoke"):
        out.append("the reference is a smoke's")
    if reference.get("rule_sha256") != declared or reference.get("declared_rule_sha256") != declared:
        out.append("the reference was read under another rule")
    if reference.get("code_digest") != code_digest() or control.get("code_digest") != code_digest():
        out.append("the reference was read by other code")
    if reference.get("reference_states_sha256") != REFERENCE_STATES_SHA or reference.get("sets") != {s: pin_of(s)[1] for s in STRATA}:
        out.append("the reference read other states or sets")
    if [r["id"] for r in reference.get("rows") or []] != [r["id"] for r in records]:
        return out + ["the reference is not the sentences in order"]
    for k in sorted(shards):
        for i, row in enumerate(reference["rows"][:ENV_CHECK]):
            d = shards[k]["rows"][i]
            if row["official_frames"] != d["official_frames"]:
                out.append(f"draw {k}: the official frames differ from the reference's")
                break
            if abs(row["env"]["own"] - d["forms"][OFFICIAL]["blank_own"]) > LIKELIHOOD_TOLERANCE:
                out.append(f"draw {k}: the blank at the official frames differs from the reference pod's (another environment)")
                break
    return out


def report(plan: dict, shards: dict, controls: dict, records: list[dict], reference: dict | None, ref_control: dict | None, *, declared: str,
           entries: dict, units: dict, boot: int = BOOT) -> dict:
    """The rule's report (section 7). Refused: controls under another rule, draws read by other code, a draw missing, the sets not their
    pinned sizes. Void (written, no figure): the meaning pack read's ``void_reasons`` on the draws, or ``reference_void``. Otherwise every
    stratum's levels, paired differences, gap shares, the wrist guard (report only) and lengths; nothing adopted."""
    present = [k for k in DRAWS if k in shards and k in controls]
    other_rule = [k for k in present if controls[k].get("rule_sha256") != declared]
    if other_rule:
        raise SystemExit(f"draw {other_rule[0]}: its control names rule {controls[other_rule[0]].get('rule_sha256')}, not the declared {declared}")
    digests = {controls[k].get("code_digest") for k in present}
    if present and digests != {code_digest()}:
        raise SystemExit(f"the draws were read by code {sorted(map(str, digests))}, not this code {code_digest()}")
    out = dict(kind=f"{PROBE}-report", report_only=True, adopts=None, forms=list(REPORT_FORMS), labels=LABELS, draws=list(DRAWS),
               draws_read=present, sentences=len(records), code_digest=code_digest(), note=NOT_DECIDED, plan_sha256=plan.get("_sha256"),
               base_timing=plan.get("base_timing"),
               rule=dict(rule_constants(), sha256=rule_sha256(), declared_sha256=declared, declared_utc=declared_time(), alpha_one_sided=ALPHA,
                         bootstrap=boot))
    void = MPR.void_reasons(plan, {k: shards[k] for k in present}, controls, records) + reference_void(reference, ref_control, shards, records,
                                                                                                      declared=declared)
    missing = [k for k in DRAWS if k not in present]
    if void:
        return dict(out, void=True, void_reasons=void, missing_draws=missing, outcome="void: no figure is reported; not retried")
    if missing:
        raise SystemExit(f"draws {missing[:5]} are not final: no report")
    sizes = {s: sum(r["stratum"] == s for r in records) for s in STRATA}
    if sizes != {s: pin_of(s)[2] for s in STRATA}:
        raise SystemExit(f"strata of {sizes}, not the pinned {({s: pin_of(s)[2] for s in STRATA})}")
    idx = dict(natural=[i for i, r in enumerate(records) if r["stratum"] == "natural"],
               complete_sentence=[i for i, r in enumerate(records) if r["stratum"] == "natural" and r.get("complete_sentence")],
               fleurs=[i for i, r in enumerate(records) if r["stratum"] == "fleurs"])
    rows0 = shards[DRAWS[0]]["rows"]
    idx["l_changes"] = [i for i in idx["natural"] if rows0[i]["forms"][V5]["words"] != rows0[i]["forms"][V4]["words"]]
    strata = {name: stratum_report(shards, reference, records, ix, units, boot=boot) for name, ix in idx.items()}
    signers = sorted({records[i]["signer"] for i in idx["fleurs"]})
    by_signer = {}
    for sg in signers:
        ix = [i for i in idx["fleurs"] if records[i]["signer"] == sg]
        rs = M.resamples(len(DRAWS), [records[i]["video"] for i in ix], boot)
        by_signer[sg] = dict(sentences=len(ix), levels={f: dict(margin=summary(mean_point(m), boot_means(m, rs)))
                                                        for f in (V5, REAL) for m in [matrix(shards, reference, f, "margin", ix)]})
    nat = strata["natural"]
    led = json.loads((ROOT / LEDGER_FILE).read_text())
    return dict(out, void=False, strata=strata, fleurs_by_interpreter=by_signer,
                wrist_drift_ledger=dict(file=LEDGER_FILE, sha256=hashlib.sha256((ROOT / LEDGER_FILE).read_bytes()).hexdigest(), ledger=led,
                                        dm70_v5_raw={s: nat["levels"][V5]["wrist"]["raw"][s]["value"] for s in WRIST_SIDES},
                                        dm70_v5_inside_span={s: nat["levels"][V5]["wrist"]["raw"][s]["span_side"] == "inside" for s in WRIST_SIDES},
                                        dm70_real_raw={s: nat["levels"][REAL]["wrist"]["raw"][s]["value"] for s in WRIST_SIDES}),
                headline=dict(v5_minus_v4=dict(margin=nat["differences"][f"{V5} minus {V4}"]["margin"], bleu=nat["differences"][f"{V5} minus {V4}"]["bleu"]),
                              levels={f: dict(margin=nat["levels"][f]["margin"], bleu=nat["levels"][f]["bleu"]) for f in REPORT_FORMS},
                              gap_share_v5=nat["gap_share"][V5]),
                estimand=("on dm70-fresh-v1-test (2,000 fresh DailyMoth captions, 230 episodes, a SEEN host): each form's level and the paired "
                          "differences, clusters = episodes; real = the stored 224-px extraction; FLEURS (450 clips, 3 unseen interpreters, 165 "
                          "documents): report only, clusters = documents"),
                outcome=NOT_DECIDED, entries_sha256=entries.get("_sha256"))


def run_report(args) -> int:
    """The report (CPU), write-once: the stored plan must be the plan this code makes now; every draw's shard and control, the reference
    and its control; the content units from the store's resources."""
    from tok_probes import write_report_once
    declared = check_declared(args.declared_sha)
    if args.bootstrap != BOOT:
        raise SystemExit(f"--bootstrap {args.bootstrap}: a declared report reads the rule's {BOOT} resamples")
    store = open_store(args.store)
    base = args.prefix.rstrip("/") + "/"
    if store.exists(f"{base}verdict.json"):
        raise SystemExit("the report stands (write-once)")
    plan_raw = store.get(f"{base}inputs/plan.json")
    if plan_raw != json.dumps(MPR.make_plan(store), indent=1, sort_keys=True, default=float).encode():
        raise SystemExit("the stored plan is not the plan this code makes now")
    plan = dict(json.loads(plan_raw), _sha256=hashlib.sha256(plan_raw).hexdigest())
    records = load_records(store)
    entries_raw = store.get(f"{base}inputs/entries.json")
    entries = dict(json.loads(entries_raw), _sha256=hashlib.sha256(entries_raw).hexdigest())
    shards, controls = {}, {}
    for k in DRAWS:
        folder = f"{base}draws/draw{k}/"
        if store.exists(folder + "control.json"):
            shards[k] = json.loads(store.get(f"{folder}run-draw{k}.json"))
            controls[k] = json.loads(store.get(folder + "control.json"))
    reference = json.loads(store.get(f"{base}reference/reference.json")) if store.exists(f"{base}reference/control.json") else None
    ref_control = json.loads(store.get(f"{base}reference/control.json")) if reference is not None else None
    res = MPR.resources(store)
    units = sentence_units(records, res)
    out = dict(report(plan, shards, controls, records, reference, ref_control, declared=declared, entries=entries, units=units, boot=args.bootstrap),
               declared_rule_sha256=declared)
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(report="written", void=out["void"])), flush=True)          # no figure
    return 2 if out["void"] else 0


# ---- the dry run: real R2, read-only, counts only (no instrument) -----------------------------------------------------------

def srt_check(store, records: list[dict]) -> dict:
    """Why the real reference is not re-extracted from the full mirror's raw episodes (counts only, test clips only, canonical TSVs): a clip's
    7-digit global index n names row n − 1 of ``srt_data.tsv``; does that row name the clip's episode and caption, and does its SRT span
    match the clip's duration?"""
    m = json.loads(F.pinned(store, F.DM70_MANIFEST))
    shas = {o["key"]: o["sha256"] for o in m["objects"]}
    srt = F.tsv_rows(F.pinned(store, (F.DM70_TRAIN_TSV["srt_data"], shas[F.DM70_TRAIN_TSV["srt_data"]])), 4)
    man = {r[0]: r for r in F.tsv_rows(F.pinned(store, (F.DM70_TRAIN_TSV["manifest"], shas[F.DM70_TRAIN_TSV["manifest"]])), 3)}

    def seconds(t):
        h, mi, rest = t.split(":")
        s, ms = rest.split(",")
        return int(h) * 3600 + int(mi) * 60 + int(s) + int(ms) / 1000

    c = collections.Counter()
    diffs = []
    for r in records:
        if r["stratum"] != "natural":
            continue
        clip = r["name"] + ".mp4"
        row = srt[int(clip[:7]) - 1]
        c["clips"] += 1
        c["episode_matches"] += row[0] == r["video"]
        c["caption_matches"] += F.text_key(row[3]) == F.text_key(r["text"])
        d = abs((seconds(row[2]) - seconds(row[1])) - float(man[clip][1]))
        diffs.append(d)
        c["span_within_50ms"] += d <= .05
        c["span_within_500ms"] += d <= .5
    return dict(c, span_minus_duration_abs_median=round(float(np.median(diffs)), 3), span_minus_duration_abs_p90=round(float(np.percentile(diffs, 90)), 3),
                span_minus_duration_abs_max=round(float(np.max(diffs)), 3))


def run_dry_run(args) -> int:
    """Everything before any spend, from the real store, read-only, counts only (no caption, no instrument): RC0 v5's switch, both sets, the
    real states listed (their pin), every sentence's forms and frames (text only), the extra entries, the reads per draw, the structure for
    the power model, the stored caches, the SRT check."""
    LC.check_frozen()
    store = open_store(args.store, mode="dry-run")
    base = base_timing(store)
    done_raw = store.get(EXTRACTION_DONE[0])
    done = json.loads(done_raw)
    records = load_records(store)
    reps = extraction_reports(store, records)
    manifest = reference_manifest(store, records, reps)
    res = MPR.resources(store)
    b = S.bundle(store, res)
    TFC.check_bundle(b)
    memo = {}
    recs = []
    for r in records:
        if r["text"] not in memo:
            memo[r["text"]] = timing_record(r["text"], res, b, "tstar")
        recs.append(dict(memo[r["text"]], id=r["id"], stratum=r["stratum"]))
    misses = sum(len(check_timing(x)) for x in recs)
    held = set().union(*MPR.cached_lists(store).values())
    words = {w for x in recs for f in FORMS for w in x["forms"][f]["words"]}
    todo = {f: [i for i, x in enumerate(recs) if copy_source(x, f) is None] for f in FORMS}
    out = dict(kind=f"{PROBE}-dry-run", base=base, extraction_done_sha256=hashlib.sha256(done_raw).hexdigest(),
               extraction_done=dict(test=done.get("test"), dev=done.get("dev"), refused=done.get("refused"), fleurs=done.get("fleurs")),
               reference_states_sha256=manifest_sha256(manifest), reference_states=len(manifest),
               sets={s: dict(sha256=pin_of(s)[1], records=sum(r["stratum"] == s for r in records),
                             clusters=len({r["video"] for r in records if r["stratum"] == s}),
                             texts=len({F.text_key(r["text"]) for r in records if r["stratum"] == s})) for s in STRATA},
               complete_sentence=sum(bool(r.get("complete_sentence")) for r in records),
               fleurs_interpreters=dict(collections.Counter(r["signer"] for r in records if r["stratum"] == "fleurs")),
               timing_misses=misses, entries=len(words), extra=len(words - held), letters_needed=sorted(w for w in words - held if len(w) == 1),
               reads_per_draw={f: len(v) for f, v in todo.items()}, reads_total=sum(len(v) for v in todo.values()))
    for s in STRATA:
        xs = [x for x in recs if x["stratum"] == s]
        traced = [x for x in xs if x["coverage"] is not None]
        content = sum(x["coverage"][V4]["content"] for x in traced)
        rf = np.array([m[3] for m, r in zip(manifest, records) if r["stratum"] == s], float)
        off = np.array([x["official"]["frames"] for x in xs], float)
        hp = np.array([reps[r["id"]]["hand_presence"] for r in records if r["stratum"] == s], float)
        out[s] = dict(l_changes=sum(p_changes(x) for x in xs), official_equals_v4_words=sum(x["forms"][OFFICIAL]["words"] == x["forms"][V4]["words"] for x in xs),
                      signs_per_sentence={f: round(float(np.mean([len(x["forms"][f]["words"]) for x in xs])), 3) for f in FORMS},
                      frames_mean={f: round(float(np.mean([x["forms"][f]["frames"] for x in xs])), 2) for f in FORMS},
                      density={f: round(float(np.mean([TVL.density(len(x["forms"][f]["words"]), x["forms"][f]["frames"]) for x in xs])), 4) for f in FORMS},
                      coverage={f: round(sum(x["coverage"][f]["signed"] for x in traced) / content, 4) if content else None for f in FORMS},
                      content_untraced=len(xs) - len(traced),
                      completeness={f: MPR.completeness(xs, f)["complete_share"] for f in FORMS},
                      long_share={f: round(MPR.long_share(xs, f), 4) for f in FORMS},
                      empty={f: sum(not x["forms"][f]["words"] for x in xs) for f in FORMS},
                      real_frames=dict(mean=round(float(rf.mean()), 2), median=float(np.median(rf)), p10=float(np.percentile(rf, 10)),
                                       p90=float(np.percentile(rf, 90))),
                      real_over_official=dict(median=round(float(np.median(rf / off)), 4), p10=round(float(np.percentile(rf / off, 10)), 4),
                                              p90=round(float(np.percentile(rf / off, 90)), 4)),
                      hand_presence=dict(min=round(float(hp.min()), 4), p10=round(float(np.percentile(hp, 10)), 4), median=round(float(np.median(hp)), 4)))
        vid = {}
        out[s]["structure"] = dict(clusters=[vid.setdefault(r["video"], len(vid)) for r in records if r["stratum"] == s],
                                   changed=[int(p_changes(x)) for x in xs],
                                   note="anonymised cluster index per sentence (set order) and whether L changes it: the power model's clusters")
    perm, nxt = text_maps([r["stratum"] for r in records], texts=[r["text"] for r in records])
    base_perm, base_nxt = _TV_STRATUM_MAPS([r["stratum"] for r in records])
    out["maps"] = dict(derangement_repaired=sum(a != b for a, b in zip(perm, base_perm)), next_repaired=sum(a != b for a, b in zip(nxt, base_nxt)),
                       same_text_pairs=sum(F.text_key(records[i]["text"]) == F.text_key(records[perm[i]]["text"]) for i in range(len(records))))
    out["srt_check"] = srt_check(store, records)
    out["stacked_caches_complete"] = sum(store.exists(f"{S.PREFIX}/caches/draw{k}/index.json")
                                         and not TV.stacked_complete(json.loads(store.get(f"{S.PREFIX}/caches/draw{k}/index.json")), k) for k in DRAWS)
    out["timed_caches_pinned"] = sum(hashlib.sha256(store.get(TFC.timed_key(k))).hexdigest() == MPR.TIMED_CACHES[k] for k in DRAWS)
    out["cost"] = cost(out)
    print(json.dumps(out, indent=1, default=str), flush=True)
    return 0


#: measured on L40S by the earlier reads (reports/lexical_miss_confirm_rule.md section 7): seconds per sentence-form read; word-cache
#: samples per hour; the price
READ_SECONDS = (1.8, 2.6)
CACHE_SAMPLES_PER_HOUR = 2892
CACHE_N = 16
L40S_PER_HOUR = 1.09
PODS_N = 5
SMOKE_HOURS = .6                           # a pod's smoke: a10's reproduction check, a 4-sample extra cache and one smoke draw (estimate)


def cost(dry: dict) -> dict:
    """The estimate (rule section 9): per draw, the reads (``reads_per_draw``) at ``READ_SECONDS`` and the extra cache (``extra`` x 16
    samples); the reference (real and blank on every sentence, the environment rows); the pod-hours and dollars at ``L40S_PER_HOUR``; the
    wall time with the busiest pod's draws."""
    reads = dry["reads_total"]
    cache_h = dry["extra"] * CACHE_N / CACHE_SAMPLES_PER_HOUR
    per_draw = [reads * s / 3600 + cache_h for s in READ_SECONDS]
    n_ref = 2 * sum(v["records"] for v in dry["sets"].values()) + ENV_CHECK
    ref_h = [n_ref * s / 3600 for s in READ_SECONDS]
    total = [len(DRAWS) * p + r + (PODS_N + 1) * SMOKE_HOURS for p, r in zip(per_draw, ref_h)]    # a smoke on each draw pod and the reference pod
    busiest = max(len(v) for v in PODS.values())
    return dict(reads_per_draw=reads, extra_cache_hours_per_draw=round(cache_h, 2), hours_per_draw=[round(x, 2) for x in per_draw],
                reference_hours=[round(x, 2) for x in ref_h], l40s_hours=[round(x, 1) for x in total],
                dollars=[round(x * L40S_PER_HOUR, 0) for x in total], worst_case_dollars=round(1.5 * total[1] * L40S_PER_HOUR, 0),
                wall_hours_busiest_pod=[round(busiest * p + SMOKE_HOURS, 1) for p in per_draw], pods=PODS_N, rate_per_hour=round(PODS_N * L40S_PER_HOUR, 2),
                smoke_hours=round((PODS_N + 1) * SMOKE_HOURS, 1),
                draws=len(DRAWS))


# ---- power (rule section 6): v5 − v4 at the sizes seen --------------------------------------------------------------------------

def simulate(*, clusters: list[int], changed: list[int], draws: int, truth: float, sd: float, draw_sd: float, rho: float, reps: int,
             boot: int, seed: int = 0) -> dict:
    """The planning model on a set's structure: per draw and changed sentence, D = truth + sd·z_i + d_k, z_i with a share ``rho`` common to
    its cluster's sentences, d_k ~ N(0, draw_sd) shared by the draw's changed sentences; an unchanged sentence's difference is exactly 0.
    Read as the report reads it (two-way bootstrap over draws and clusters): the share of reads whose 95% interval excludes 0 on the
    natural set (``resolved``) and on the changed subset, and the mean standard errors."""
    rng = np.random.default_rng(seed)
    of, mask = np.asarray(clusters), np.asarray(changed, float)
    idx = np.flatnonzero(mask)
    hits = dict(resolved=0, changed_resolved=0)
    ses, ses_c = [], []
    for r in range(reps):
        rs_n, rs_c = M.resamples(draws, list(of), boot, seed=r), M.resamples(draws, list(of[idx]), boot, seed=10 ** 6 + r)
        z = math.sqrt(rho) * rng.normal(0, 1, of.max() + 1)[of] + math.sqrt(1 - rho) * rng.normal(0, 1, len(of))
        D = (truth + sd * z[None, :] + rng.normal(0, draw_sd, draws)[:, None]) * mask[None, :]
        a, c = M.twoway(D, rs_n, level=ALPHA), M.twoway(D[:, idx], rs_c, level=ALPHA)
        hits["resolved"] += (a["ci95"][0] > 0) or (a["ci95"][1] < 0)
        hits["changed_resolved"] += (c["ci95"][0] > 0) or (c["ci95"][1] < 0)
        ses.append(a["se"])
        ses_c.append(c["se"])
    return dict({k: round(v / reps, 4) for k, v in hits.items()}, se=round(float(np.mean(ses)), 5), se_changed=round(float(np.mean(ses_c)), 5),
                sentences=len(of), changed=len(idx), clusters=int(of.max() + 1), draws=draws, truth=truth, sd=round(sd, 5),
                draw_sd=round(draw_sd, 5), rho=rho, reps=reps, boot=boot)


def calibrate(lc: dict, structure: dict, *, rho: float, reps: int, boot: int) -> dict:
    """The sentence SD and draw SD of v5 − v4 that reproduce the L-confirm verdict's changed-subset standard error on its own structure
    (2,216 sentences, 806 videos, 32 draws): draw_sd from the natural set's per-draw spread over the changed share; SE^2 = a·sd^2 + b solved
    from simulations at sd = 0 and sd = 1."""
    share = sum(structure["changed"]) / len(structure["changed"])
    draw_sd = float(np.std(lc["natural_per_draw"], ddof=1)) / share
    kw = dict(clusters=structure["clusters"], changed=structure["changed"], draws=lc["draws"], truth=0., draw_sd=draw_sd, rho=rho, reps=reps, boot=boot)
    b0 = simulate(sd=0., **kw)["se_changed"] ** 2
    a1 = simulate(sd=1., **kw)["se_changed"] ** 2 - b0
    sd = math.sqrt(max(lc["changed_se"] ** 2 - b0, 0.) / a1) if a1 > 0 else float("nan")
    return dict(sd=sd, draw_sd=draw_sd, share=share, b=b0, a=a1)


def lc_figures(store) -> dict:
    """The L-confirm verdict's v5 − v4 figures (pinned bytes): the natural set's difference, its per-draw values and SE; the changed
    subset's difference and SE; BLEU's difference and interval."""
    v = json.loads(G.pinned(store, LC_VERDICT))
    p = v["primary"]
    return dict(draws=len(p["likelihood_margin"]["per_draw"]), natural_difference=p["likelihood_margin"]["difference"],
                natural_se=p["likelihood_margin"]["se"], natural_per_draw=p["likelihood_margin"]["per_draw"],
                changed_difference=p["changed_subset"]["likelihood_margin"]["difference"], changed_se=p["changed_subset"]["likelihood_margin"]["se"],
                changed_sentences=p["changed_subset"]["sentences"], bleu_difference=p["bleu"]["difference"], bleu_ci95=p["bleu"]["ci95"],
                bleu_per_draw_sd=round(float(np.std(p["bleu"]["per_draw"], ddof=1)), 6))


def run_power(args) -> int:
    """Power to resolve v5 − v4's likelihood margin on the DM70 test set at the size the L-confirm read saw (its changed-subset effect, and
    half of it), for 8, 16 and 32 draws and two cluster correlations; calibrated on the L-confirm read's own structure and stored verdict.
    BLEU: the normal approximation from the L-confirm interval (rule section 6)."""
    from tok_probes import write_report_once
    store = open_store(args.store)
    lc = lc_figures(store)
    lc_structure = json.loads((ROOT / LC_STRUCTURE_FILE).read_text())["structure"]
    dm = json.loads(Path(args.structure_file).read_text())["natural"]["structure"]
    out = dict(kind=f"{PROBE}-power", lc=dict({k: v for k, v in lc.items() if k != "natural_per_draw"}), reps=args.reps, boot=args.boot,
               level="two-sided 95%: resolved when the two-way interval excludes 0", results={}, calibration={})
    for rho in POWER_RHO:
        cal = calibrate(lc, lc_structure, rho=rho, reps=max(100, args.reps // 4), boot=args.boot)
        out["calibration"][f"rho{rho:g}"] = {k: round(v, 6) for k, v in cal.items()}
        for draws in POWER_DRAWS:
            for name, truth in (("seen", lc["changed_difference"]), ("half", lc["changed_difference"] / 2)):
                key = f"rho{rho:g}-draws{draws}-{name}"
                r = simulate(clusters=dm["clusters"], changed=dm["changed"], draws=draws, truth=truth, sd=cal["sd"], draw_sd=cal["draw_sd"],
                             rho=rho, reps=args.reps, boot=args.boot)
                r["mde80_natural"] = round(2.8 * r["se"], 5)            # two-sided 5%, 80% power, normal approximation
                r["mde80_changed"] = round(2.8 * r["se_changed"], 5)
                out["results"][key] = r
                print(key, {k: r[k] for k in ("resolved", "changed_resolved", "se", "se_changed")}, flush=True)
    m_lc = np.bincount(lc_structure["clusters"]).mean()
    m_dm = np.bincount(dm["clusters"]).mean()
    se_lc = (lc["bleu_ci95"][1] - lc["bleu_ci95"][0]) / 3.92
    for rho in POWER_RHO:
        n_lc = len(lc_structure["clusters"]) / (1 + (m_lc - 1) * rho)
        n_dm = len(dm["clusters"]) / (1 + (m_dm - 1) * rho)
        se = se_lc * math.sqrt(n_lc / n_dm)
        z = abs(lc["bleu_difference"]) / se
        from scipy.stats import norm
        out["results"][f"bleu-rho{rho:g}"] = dict(se_approx=round(se, 4), power_at_seen=round(float(norm.cdf(z - 1.96) + norm.cdf(-z - 1.96)), 4),
                                                  difference_seen=lc["bleu_difference"], mde80=round(2.8 * se, 4),
                                                  note="normal approximation, 32 draws as the L-confirm read")
    out["bleu_draw_component"] = {str(k): round(lc["bleu_per_draw_sd"] / math.sqrt(k), 4) for k in POWER_DRAWS}
    out["bleu_draw_component_note"] = ("the L-confirm read's per-draw SD of the v5 - v4 BLEU difference over the square root of the draws: the part of "
                                       "a BLEU difference's SE that more draws can remove")
    busiest = {str(k): math.ceil(k / PODS_N) for k in POWER_DRAWS}
    out["busiest_pod_draws"] = busiest
    write_report_once(Path(args.output_file), out)
    return 0


# ---- the rebinding -------------------------------------------------------------------------------------------------------------

NAMES = dict(PROBE=PROBE, JOB_FILE=JOB_FILE, RULE=RULE, EXTRA_FILES=EXTRA_FILES, PREFIX=PREFIX, STRATA=STRATA, BASE=BASE, ARM=ARM, FORMS=FORMS,
             DECISION=DECISION, DRAWS=DRAWS, PODS=PODS, KEPT_FOLDERS=KEPT_FOLDERS, SMOKE_SENTENCES=X.SMOKE_SENTENCES)
FUNCTIONS = ("code_digest", "rule_sha256", "declared_time", "check_declared", "allowed", "open_store", "base_timing", "selection",
             "timing_record", "rule_constants", "check_timing", "pin_of", "load_records", "compose_forms", "copy_source", "read_subsets",
             "p_changes")


def bound():
    """The meaning pack read's module with this read's names (``NAMES``; ``FUNCTIONS``; ``check_preconditions`` = ``text_report``, which
    never refuses; ``smoke_texts`` = the lexical-miss read's), restored on exit."""
    names = dict(NAMES, **{f: globals()[f] for f in FUNCTIONS})
    names.update(check_preconditions=text_report, smoke_texts=X.smoke_texts)
    return swapped(MPR, **names)


def build_parser() -> argparse.ArgumentParser:
    p = MPR.build_parser()
    p.description = __doc__.split("\n\n")[0]
    sub = next(a for a in p._actions if isinstance(a, argparse._SubParsersAction))
    pw = sub.choices["power"]
    pw.add_argument("--structure-file", required=True, help="the dry run's output (reports/fresh_baseline_dry_run.json)")
    pw.add_argument("--store", default="r2")
    rs = sub.add_parser("reference-start")
    rs.add_argument("--run", required=True)
    rs.add_argument("--rerun-cause")
    rr = sub.add_parser("run-reference")
    rr.add_argument("--declared-sha")
    rr.add_argument("--output-dir", required=True)
    rr.add_argument("--device", default="cuda")
    rr.add_argument("--smoke", action="store_true")
    rp = sub.add_parser("report")
    rp.add_argument("--prefix", required=True)
    rp.add_argument("--declared-sha", required=True)
    rp.add_argument("--output-file", required=True)
    rp.add_argument("--bootstrap", type=int, default=BOOT)
    for q in (rs, rr, rp):
        q.add_argument("--store", default="r2")
    return p


COMMANDS = ("inputs", "entries", "plan", "preflight", "start", "run-draw", "control", "smoke-check", "upload", "recover-draw", "others",
            "upload-log", "exists", "index-sha", "extra-prefix", "dry-run", "power", "reference-start", "run-reference", "report")


def main(argv=None) -> int:
    LC.check_frozen()
    args = build_parser().parse_args(argv)
    if args.command not in COMMANDS:
        raise SystemExit(f"{args.command}: not a command of this read (verdict: use report)")
    if args.command == "run-reference" and not args.smoke and not args.declared_sha:
        raise SystemExit("run-reference needs --declared-sha (or --smoke)")
    with bound():
        own = {"inputs": run_inputs, "dry-run": run_dry_run, "power": run_power, "reference-start": run_reference_start,
               "run-reference": run_reference, "report": run_report}
        if args.command in own:
            return own[args.command](args)
        return {"entries": MPR.run_entries, "plan": MPR.run_plan, "preflight": MPR.run_preflight, "start": MPR.run_start, "run-draw": MPR.run_draw,
                "control": MPR.run_control, "smoke-check": MPR.run_smoke_check, "upload": MPR.run_upload, "recover-draw": MPR.run_recover_draw,
                "others": MPR.run_others, "upload-log": MPR.run_upload_log, "exists": MPR.run_exists, "index-sha": MPR.run_index_sha,
                "extra-prefix": MPR.run_extra_prefix}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
