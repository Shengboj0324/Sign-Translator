"""Evaluator diagnostics: where does the translation lose meaning? REPORT ONLY.

Nothing here trains, decides adoption, reranks or selects (house rule: an instrument is never a loss, a reranker or a best-of-N
chooser). Every number this script writes is a description of stored reads, or of a destructive control on instrument v1.

Inputs: the meaning pack read's stored reads (R2 ``round20/meaning-pack-read/``: 32 draws, 201-232, every sentence of its four strata in
the forms R (RC0 candidate v3, the base at T*) and R+P (candidate v4)). Only the natural (800) and changed (831) strata are used. No other
sentence set is opened: no How2Sign test or c00, no C20, no reserve, no rater draw, no D20.

**1. Content-word recall** (``recall``, Mac, stored outputs only). Per sentence and draw: the share of the reference's content words
(``signtranslator.eval.content_words``: nouns, verbs, adjectives, adverbs, numbers, names, other unlisted words; lemmatised by the
committed lexicon; function words excluded by a fixed list; negation and modal words reported apart) that v1's English output recovers.
Split by form, word class, and whether the sign plan signs the word (its selection row is kept: exact, inflection fallback, or mapped by a
contraction, number or modality rule) or drops it (unmatched). Baselines, each scored against the same reference words:
- ``mismatched``: v1's output for another sentence of the same stratum and draw (the read's own derangement, ``stratum_maps``), the
  reader's output when the signing carries another sentence;
- ``prior``: per reference word, the rate at which v1's outputs for the 20 sentences of the same stratum nearest in frame count (the
  sentence itself excluded) contain it, over the 32 draws: what the reader writes at that length whatever is signed;
- ``blank``: v1's output for the duration-matched blank (a function of the frame count only), when ``--blank-file`` holds the GPU job's
  decodes (``controls-blanks``); the stored reads keep the blank's likelihood, not its text;
- ``real``: not available. The read's sentences are OpenASL captions read as text only (no real signing was read).
Intervals: the two-way percentile bootstrap over the 32 draws and the sentences' videos (``modality_read.resamples``), 2,000 resamples,
seed 0. A pooled recall is (recovered words) / (reference words), per draw, averaged over draws.

**2. Failure taxonomy** (``recall`` too). Per sentence and reference content word, over the 32 draws: r, the share of draws whose output
recovers it; b, its baseline rate (the larger of ``prior`` and, when decoded, ``blank``). Each word falls in one category, in this order:
(a) vocabulary miss: the plan does not sign it; (d) evaluator artefact: signed, b at least ``ARTEFACT_MIN_RATE`` and r not above
b + ``ARTEFACT_MARGIN``; (b) signed, never recovered (r = 0); (c) signed, recovered in some draws only (0 < r < 1); recovered (r = 1).
Shares, mean r and b per category, and the most frequent words per category. The per-sentence table (it holds caption words) goes to the
private store only (``--store-key``), never to the repository.

**3. Destructive controls on v1** (``controls-*``, a GPU job: ``runpod/fleet/evaluator_diagnostics.sh``). On ``CONTROL_SENTENCES`` natural
sentences x ``CONTROL_DRAWS`` (fixed below), the base form R is composed again from the stored word caches by the read's own engine
(``meaning_pack_read.compose_at`` + finger filter E at the stored frames), then:
- ``normal``: as composed (checked against the stored cores, windows, frames and six wrist readings);
- ``reversed``: the same material and the same frame plan with the sequence reversed: each sign keeps its clip, core window and core
  frames, the joins keep their frame counts in mirrored order (checked); only the order (and so which signs each bridge joins) changes
  (``compose_normal_and_reversed``);
- ``hands_masked``: both hands channels held at the dataset's neutral pose (``sensitivity_ladder.neutral_fingers``: d2's identity decode of
  a blank clip, identity rotations), the body channel (arms, wrist rotations) and every other channel kept (checked).
Each is read by v1: the hypothesis, own and deranged reference likelihood per token (the stored derangement). The blank's likelihood is the
stored one (same frames, checked). ``controls-blanks`` decodes v1's blank at every frame count R and R+P use (for section 1's blank).
``controls-report`` (Mac) summarises: BLEU, likelihood margin over blank, sentence-specific margin (own - deranged) and content-word
recall per control, each paired against normal with the two-way bootstrap over the 4 draws and the videos.

    python scripts/evaluator_diagnostics.py fetch --cache-dir C                    the stored reads to a local folder (read-only)
    python scripts/evaluator_diagnostics.py tokens --cache-dir C --output-file F    every token, for scripts/build_content_lexicon.py
    python scripts/evaluator_diagnostics.py recall --cache-dir C --output-file reports/evaluator_diagnostics.json \
        --report-file reports/evaluator_diagnostics.md [--blank-file B] [--store-key K] [--sentences-file F]
    python scripts/evaluator_diagnostics.py controls-subset [--output-file F]
    python scripts/evaluator_diagnostics.py controls-run --draw K --output-dir W [--smoke] [--device cuda]
    python scripts/evaluator_diagnostics.py controls-blanks --output-file W/blanks.json [--device cuda] [--limit N]
    python scripts/evaluator_diagnostics.py start --run R --output-file W/started.json
    python scripts/evaluator_diagnostics.py upload --file F --key K                 write-once, under this script's prefix only
    python scripts/evaluator_diagnostics.py fetch-results --dir D                  the GPU job's blanks and control draws (read-only)
    python scripts/evaluator_diagnostics.py controls-report --dir D --cache-dir C --output-file F
"""
from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import meaning_pack_read as MPR  # noqa: E402
from signtranslator.eval import content_words as CW  # noqa: E402

PROBE = "evaluator-diagnostics"
JOB_FILE = "runpod/fleet/evaluator_diagnostics.sh"
EXTRA_FILES = (JOB_FILE, "signtranslator/eval/content_lexicon.json")
R20 = MPR.R20
PREFIX = f"{R20}/evaluator-diagnostics"
MP_PREFIX = MPR.PREFIX
DRAWS = tuple(MPR.DRAWS)
STRATA = ("natural", "changed")
FORMS = ("R", "R+P")
SET_FILES = dict(natural="fresh-set.json", changed="changed-set.json", names="names-set.json", clock="clock-set.json")
SET_SHA = dict(natural=MPR.SET_SHA, changed=MPR.CHANGED_SHA, names=MPR.NAMES_SHA, clock=MPR.CLOCK_SHA)
KEPT = ("exact", "fallback")
BOOT = 2000
PRIOR_NEIGHBOURS = 20
ARTEFACT_MIN_RATE = .05          # a baseline rate below this is no artefact
ARTEFACT_MARGIN = .10            # signed, and recovered no more than baseline + this: an evaluator artefact
TOP_WORDS = 15
CATEGORIES = ("a_vocabulary_miss", "b_signed_never_recovered", "c_signed_some_draws", "d_evaluator_artefact", "recovered")
NOT_DECIDED = "report only: describes stored reads and destructive controls; decides, trains, reranks and selects nothing"
# ---- the controls -----------------------------------------------------------------------------------------------------------------
CONTROL_DRAWS = (201, 209, 217, 225)
CONTROL_SENTENCES = 200
CONTROL_MIN_WORDS = 3
CONTROL_SALT = "evaluator-diagnostics|controls"
CONTROLS = ("normal", "reversed", "hands_masked")
SMOKE_DRAW, SMOKE_SENTENCES = 201, 3
WRIST_TOLERANCE = 1e-6
LIKELIHOOD_TOLERANCE = 1e-3
MAX_EXCLUDED = .05               # a draw with more sentences failing the composition checks than this share stops (no read)
SMOKE_MIN_IDENTICAL = .67        # the smoke: at least 2 of 3 normal hypotheses equal to the stored ones (batching may move a beam)
BLANK_BATCH = 32


# ---- store ------------------------------------------------------------------------------------------------------------------------

def allowed(key: str) -> bool:
    """Reads: what the meaning pack read may open (``meaning_pack_read.allowed``), and this script's prefix."""
    return key.startswith(f"{PREFIX}/") or MPR.allowed(key)


class Store:
    """Reads checked by ``allowed``; writes only under ``PREFIX``, never over an existing object."""

    def __init__(self, store) -> None:
        self._store = store
        self.s3 = getattr(store, "s3", None)
        self.bucket = getattr(store, "bucket", None)

    def _check(self, key: str) -> None:
        if not allowed(key):
            raise SystemExit(f"{key}: outside what the evaluator diagnostics may open")

    def get(self, key: str) -> bytes:
        self._check(key)
        return self._store.get(key)

    def exists(self, key: str) -> bool:
        self._check(key)
        return self._store.exists(key)

    def list(self, prefix: str) -> list[str]:
        self._check(prefix)
        return [k for k in self._store.list(prefix) if allowed(k)]

    def put(self, key: str, payload: bytes):
        if not key.startswith(f"{PREFIX}/"):
            raise SystemExit(f"{key}: the evaluator diagnostics write only under {PREFIX}/")
        if self._store.exists(key):
            raise SystemExit(f"{key} exists (write-once)")
        return self._store.put(key, payload)


def open_store(spec: str = "r2") -> Store:
    from train_text_to_motion import make_store
    return Store(make_store(spec))


def code_digest() -> str:
    from signtranslator.eval import provenance
    return provenance.code_digest(extra_files=EXTRA_FILES)


def shard_key(k: int) -> str:
    return f"{MP_PREFIX}/draws/draw{k}/run-draw{k}.json"


def write_once(path: Path, payload: dict) -> None:
    from tok_probes import write_report_once
    write_report_once(Path(path), payload)


# ---- the stored reads -------------------------------------------------------------------------------------------------------------

def fetch(store, cache: Path) -> dict:
    """The 32 draws' shards, the four sets, the entry list and the plan, to ``cache`` (kept if present; the sets SHA-checked)."""
    cache.mkdir(parents=True, exist_ok=True)
    keys = {f"draw{k}.json": shard_key(k) for k in DRAWS}
    keys.update({f"set-{s}.json": f"{MP_PREFIX}/inputs/{f}" for s, f in SET_FILES.items()})
    keys.update({"entries.json": f"{MP_PREFIX}/inputs/entries.json", "plan.json": f"{MP_PREFIX}/inputs/plan.json"})
    for name, key in keys.items():
        path = cache / name
        if not path.exists():
            data = store.get(key)
            tmp = path.with_name(name + f".{os.getpid()}.tmp")
            tmp.write_bytes(data)
            tmp.replace(path)
    for s, sha in SET_SHA.items():
        got = hashlib.sha256((cache / f"set-{s}.json").read_bytes()).hexdigest()
        if got != sha:
            raise SystemExit(f"the {s} set is {got}, not the pinned {sha}")
    return {n: hashlib.sha256((cache / n).read_bytes()).hexdigest() for n in sorted(keys)}


def load_inputs(cache: Path) -> dict:
    """{entries, plan, entries_sha256, plan_sha256, records (in the read's order, with text and video), shards {draw: rows}}; every shard
    checked against the stored entry list and plan."""
    entries_raw, plan_raw = (cache / "entries.json").read_bytes(), (cache / "plan.json").read_bytes()
    entries, plan = json.loads(entries_raw), json.loads(plan_raw)
    by_id = {}
    for s in SET_FILES:
        for r in json.loads((cache / f"set-{s}.json").read_bytes())["records"]:
            by_id[r["id"]] = dict(r, stratum=s)
    records = [by_id[s["id"]] for s in entries["sentences"]]
    if [r["stratum"] for r in records] != [s["stratum"] for s in entries["sentences"]]:
        raise SystemExit("the entry list's strata are not the sets'")
    e_sha, p_sha = hashlib.sha256(entries_raw).hexdigest(), hashlib.sha256(plan_raw).hexdigest()
    shards = {}
    for k in DRAWS:
        d = json.loads((cache / f"draw{k}.json").read_bytes())
        if d["draw"] != k or d["entries_sha256"] != e_sha or d["plan_sha256"] != p_sha or d.get("smoke"):
            raise SystemExit(f"draw {k}: another draw, entry list or plan")
        if [r["id"] for r in d["rows"]] != [r["id"] for r in records]:
            raise SystemExit(f"draw {k}: another sentence order")
        shards[k] = d["rows"]
    return dict(entries=entries, plan=plan, entries_sha256=e_sha, plan_sha256=p_sha, records=records, shards=shards)


def run_fetch(args) -> int:
    shas = fetch(open_store(args.store), Path(args.cache_dir))
    print(json.dumps(dict(files=len(shas))), flush=True)
    return 0


def run_fetch_results(args) -> int:
    """The GPU job's outputs (blanks.json, controls/draw<K>.json) to a local folder; a missing one is reported, not fatal."""
    store, out = open_store(args.store), Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    got = {}
    for name, key in [("blanks.json", f"{PREFIX}/blanks.json")] + [(f"controls-draw{k}.json", f"{PREFIX}/controls/draw{k}.json")
                                                                  for k in CONTROL_DRAWS]:
        if store.exists(key):
            (out / name).write_bytes(store.get(key))
            got[name] = True
        else:
            got[name] = False
    print(json.dumps(got), flush=True)
    return 0


def run_tokens(args) -> int:
    data = load_inputs(Path(args.cache_dir))
    from signtranslator.generation.compositional import normalise
    toks = set()
    for r in data["records"]:
        toks.update(normalise(r["text"]))
    for rows in data["shards"].values():
        for row in rows:
            for f in FORMS:
                toks.update(normalise(row["forms"][f]["hypothesis"]))
    Path(args.output_file).write_text("\n".join(sorted(toks)) + "\n")
    print(json.dumps(dict(tokens=len(toks))), flush=True)
    return 0


# ---- 1 and 2: units, recall, taxonomy ---------------------------------------------------------------------------------------------

def signed_positions(rows: list[dict]) -> list[dict]:
    """Per ``normalise`` token of the sentence: {signed, kind, entry, via} from the selection rows. Rows are in token order; an expanded
    row with no tokens continues the token before it. A token is signed when any row covering it is kept (exact or fallback)."""
    out, pos = [], 0
    for r in rows:
        n = len(r["tokens"])
        if n == 0:
            if not out:
                raise ValueError("a continuation row before any token")
            span = [out[-1]]
        else:
            span = []
            for _ in range(n):
                out.append(dict(signed=False, kind=r["kind"], entry=None, via=None))
                span.append(out[-1])
                pos += 1
        if r["kind"] in KEPT:
            for x in span:
                if not x["signed"]:
                    x.update(signed=True, kind=r["kind"], entry=r["entry"], via=r.get("via"))
    return out


def plan_status(x: dict) -> str:
    """signed_exact, signed_fallback (an inflection), signed_mapped (a contraction, number or modality rule), or dropped_<kind>."""
    if not x["signed"]:
        return f"dropped_{x['kind']}"
    if x.get("via"):
        return "signed_mapped"
    return f"signed_{x['kind']}"


def sentence_units(text: str, rows: list[dict], lexicon: dict) -> list[dict]:
    """The reference's content and extra-class tokens with their plan status."""
    from signtranslator.generation.compositional import normalise
    cls = CW.classify(text, lexicon)
    pos = signed_positions(rows)
    if len(pos) != len(cls) or len(normalise(text)) != len(cls):
        raise SystemExit(f"selection rows cover {len(pos)} tokens, the text has {len(cls)}")
    out = []
    for c, p in zip(cls, pos):
        if c["cls"] in CW.CONTENT_CLASSES or c["cls"] in CW.EXTRA_CLASSES:
            out.append(dict(c, signed=p["signed"], status=plan_status(p), entry=p["entry"]))
    return out


def build_units(data: dict, res: dict, lexicon: dict) -> dict:
    """{form: [units per sentence]} on the used strata (other sentences: None), each form's selection checked against the stored words."""
    out = {f: [None] * len(data["records"]) for f in FORMS}
    for i, (r, s) in enumerate(zip(data["records"], data["entries"]["sentences"])):
        if r["stratum"] not in STRATA:
            continue
        for f in FORMS:
            rows, words, groups = MPR.selection(r["text"], res, f)
            if list(words) != list(s["forms"][f]["words"]):
                raise SystemExit(f"{r['id']} {f}: the selection's words are not the stored ones")
            for k in DRAWS:
                if list(data["shards"][k][i]["forms"][f]["words"]) != list(words):
                    raise SystemExit(f"{r['id']} {f} draw {k}: the read's words are not the selection's")
            out[f][i] = sentence_units(r["text"], rows, lexicon)
    return out


def keys_matrix(data: dict, lexicon: dict) -> dict:
    """{form: {draw: [hypothesis keys per sentence]}} (None outside the used strata)."""
    out = {}
    for f in FORMS:
        out[f] = {}
        for k in DRAWS:
            out[f][k] = [CW.hypothesis_keys(row["forms"][f]["hypothesis"], lexicon) if row["stratum"] in STRATA else None
                         for row in data["shards"][k]]
    return out


def derangement(data: dict) -> list[int]:
    import timed_vocab_read as TV
    perm, _ = TV.stratum_maps([r["stratum"] for r in data["records"]])
    return perm


def prior_neighbours(data: dict, form: str) -> list[list[int] | None]:
    """Per sentence, the ``PRIOR_NEIGHBOURS`` other sentences of its stratum nearest in the form's frame count (ties by index)."""
    frames = [s["forms"][form]["frames"] for s in data["entries"]["sentences"]]
    out = []
    for i, r in enumerate(data["records"]):
        if r["stratum"] not in STRATA:
            out.append(None)
            continue
        pool = [j for j, q in enumerate(data["records"]) if q["stratum"] == r["stratum"] and j != i]
        pool.sort(key=lambda j: (abs(frames[j] - frames[i]), j))
        out.append(pool[:PRIOR_NEIGHBOURS])
    return out


def unit_table(data: dict, units: dict, keys: dict, lexicon: dict, blanks: dict | None) -> dict:
    """{form: [per sentence: [per unit: {..., hits (32,), mismatched (32,), prior, blank}]]}."""
    perm = derangement(data)
    out = {}
    for f in FORMS:
        near = prior_neighbours(data, f)
        rows = []
        for i, us in enumerate(units[f]):
            if us is None:
                rows.append(None)
                continue
            frames = data["entries"]["sentences"][i]["forms"][f]["frames"]
            bkeys = CW.hypothesis_keys(blanks[str(frames)], lexicon) if blanks is not None else None
            items = []
            for u in us:
                uk = CW.unit_keys(u)
                hits = np.array([bool(uk & keys[f][k][i]) for k in DRAWS])
                mism = np.array([bool(uk & keys[f][k][perm[i]]) for k in DRAWS])
                prior = float(np.mean([bool(uk & keys[f][k][j]) for k in DRAWS for j in near[i]]))
                blank = None if bkeys is None else float(bool(uk & bkeys))
                items.append(dict(u, hits=hits, mismatched=mism, prior=prior, blank=blank))
            rows.append(items)
        out[f] = rows
    return out


def baseline_of(u: dict) -> float:
    return max(u["prior"], u["blank"] or 0.) if u["blank"] is not None else u["prior"]


def category(u: dict) -> str:
    r = float(u["hits"].mean())
    if not u["signed"]:
        return "a_vocabulary_miss"
    b = baseline_of(u)
    if b >= ARTEFACT_MIN_RATE and r <= b + ARTEFACT_MARGIN:
        return "d_evaluator_artefact"
    if r == 0:
        return "b_signed_never_recovered"
    if r < 1:
        return "c_signed_some_draws"
    return "recovered"


# ---- bootstrap ---------------------------------------------------------------------------------------------------------------------

def resamples(videos: list[str], boot: int):
    import modality_read as M
    return M.resamples(len(DRAWS), videos, boot)


def ratio(num: np.ndarray, den: np.ndarray, rs) -> dict:
    """Pooled ratio sum(num)/sum(den) per draw, averaged over draws: point, two-way bootstrap 95% interval, the words counted."""
    import warnings
    draws, w = rs
    per = num.sum(1) / np.where(den.sum(1) > 0, den.sum(1), np.nan)
    a, b = num @ w.T, den @ w.T
    r = a / np.where(b > 0, b, np.nan)
    with warnings.catch_warnings():          # a resample that takes no sentence holding these words has no ratio
        warnings.simplefilter("ignore", RuntimeWarning)
        means = np.nanmean(np.take_along_axis(r, draws.T, axis=0), axis=0)
    return dict(value=round(float(np.nanmean(per)), 4), ci95=[round(float(np.nanpercentile(means, 2.5)), 4),
                round(float(np.nanpercentile(means, 97.5)), 4)], words=int(den[0].sum()))


def ratio_difference(num_a, den_a, num_b, den_b, rs) -> dict:
    import warnings
    draws, w = rs
    per = num_a.sum(1) / den_a.sum(1) - num_b.sum(1) / den_b.sum(1)
    ra = (num_a @ w.T) / np.where(den_a @ w.T > 0, den_a @ w.T, np.nan)
    rb = (num_b @ w.T) / np.where(den_b @ w.T > 0, den_b @ w.T, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        means = np.nanmean(np.take_along_axis(ra - rb, draws.T, axis=0), axis=0)
    return dict(value=round(float(np.mean(per)), 4), ci95=[round(float(np.nanpercentile(means, 2.5)), 4),
                round(float(np.nanpercentile(means, 97.5)), 4)])


def matrices(rows: list, idx: list[int], keep, field: str) -> tuple[np.ndarray, np.ndarray]:
    """(numerator, denominator), each (draws, sentences): per sentence and draw, the kept units' hits on ``field`` and their count."""
    K, S_ = len(DRAWS), len(idx)
    num, den = np.zeros((K, S_)), np.zeros((K, S_))
    for c, i in enumerate(idx):
        for u in rows[i]:
            if not keep(u):
                continue
            den[:, c] += 1
            if field == "hits":
                num[:, c] += u["hits"]
            elif field == "mismatched":
                num[:, c] += u["mismatched"]
            elif field == "prior":
                num[:, c] += u["prior"]
            elif field == "blank":
                num[:, c] += u["blank"] or 0.
            else:
                raise ValueError(field)
    return num, den


def recall_block(rows: list, idx: list[int], keep, rs, has_blank: bool) -> dict:
    out = {}
    nh, d = matrices(rows, idx, keep, "hits")
    if d.sum() == 0:
        return dict(words=0)
    out["recall"] = ratio(nh, d, rs)
    for base in ("mismatched", "prior") + (("blank",) if has_blank else ()):
        nb, _ = matrices(rows, idx, keep, base)
        out[base] = ratio(nb, d, rs)
        out[f"recall_minus_{base}"] = ratio(nh - nb, d, rs)
    out["real"] = None
    return out


def selectors() -> dict:
    content = lambda u: u["cls"] in CW.CONTENT_CLASSES      # noqa: E731
    sel = {"content": content, "content_signed": lambda u: content(u) and u["signed"],
           "content_dropped": lambda u: content(u) and not u["signed"]}
    for st in ("signed_exact", "signed_fallback", "signed_mapped", "dropped_unmatched", "dropped_stop"):
        sel[f"content_{st}"] = (lambda s: lambda u: content(u) and u["status"] == s)(st)
    for c in CW.CONTENT_CLASSES + CW.EXTRA_CLASSES:
        sel[f"class_{c}"] = (lambda c: lambda u: u["cls"] == c)(c)
        sel[f"class_{c}_signed"] = (lambda c: lambda u: u["cls"] == c and u["signed"])(c)
        sel[f"class_{c}_dropped"] = (lambda c: lambda u: u["cls"] == c and not u["signed"])(c)
    return sel


def recall_report(data: dict, table: dict, *, boot: int, has_blank: bool) -> dict:
    out = {}
    sel = selectors()
    content = sel["content"]
    for f in FORMS:
        out[f] = {}
        for st in STRATA:
            idx = [i for i, r in enumerate(data["records"]) if r["stratum"] == st]
            rs = resamples([data["records"][i]["video"] for i in idx], boot)
            rows = table[f]
            block = {name: recall_block(rows, idx, keep, rs, has_blank) for name, keep in sel.items()}
            ns, ds = matrices(rows, idx, sel["content_signed"], "hits")
            nd, dd = matrices(rows, idx, sel["content_dropped"], "hits")
            ps, _ = matrices(rows, idx, sel["content_signed"], "prior")
            pd_, _ = matrices(rows, idx, sel["content_dropped"], "prior")
            block["signed_minus_dropped"] = ratio_difference(ns, ds, nd, dd, rs)
            block["signed_minus_dropped_above_prior"] = ratio_difference(ns - ps, ds, nd - pd_, dd, rs)
            words = sum(sum(content(u) for u in rows[i]) for i in idx)
            block["sentences"] = len(idx)
            block["videos"] = len({data["records"][i]["video"] for i in idx})
            block["content_words_per_sentence"] = round(words / len(idx), 3)
            out[f][st] = block
    return out


def missing_mass(u: dict) -> float:
    """What a unit leaves unrecovered over the draws: 1 - r; for an evaluator artefact 1 - max(0, r - b) (its recovery above baseline)."""
    r = float(u["hits"].mean())
    return 1. - max(0., r - baseline_of(u)) if category(u) == "d_evaluator_artefact" else 1. - r


def reader_keys(data: dict, lexicon: dict) -> frozenset:
    """Every key any stored v1 output holds (every draw, form and stratum of the read): what the reader writes at all."""
    keys = set()
    for rows in data["shards"].values():
        for row in rows:
            for x in row["forms"].values():
                keys |= CW.hypothesis_keys(x["hypothesis"], lexicon)
    return frozenset(keys)


def in_vocabulary(u: dict, vocab) -> bool:
    """A dropped word whose lexicon lemma (or another candidate lemma) is itself a vocabulary entry the selection could match ("said": say;
    not a stop word)."""
    from signtranslator.generation.compositional import STOP_WORDS
    return any(len(x) > 1 and x in vocab and x not in STOP_WORDS for x in (u["lemma"], *u.get("alts", ())) if x != u["token"])


def taxonomy(data: dict, table: dict, *, written: frozenset, vocab) -> dict:
    """Per form and stratum: content words per category (count, share, share of the words not recovered, share of the missing mass, mean r,
    mean b), the top words per category, per word class, sentences by their most frequent missing category; within (a) the dropped words a
    lemma would sign; within (b) the words v1 never writes in any stored output; the signed words' recovery histogram; and per sign entry,
    the entries never read anywhere."""
    out = {}
    edges = [0., 1e-9, .25, .5, .75, 1. - 1e-9, 1.]
    for f in FORMS:
        out[f] = {}
        for st in STRATA:
            idx = [i for i, r in enumerate(data["records"]) if r["stratum"] == st]
            cats, mass = collections.Counter(), collections.Counter()
            stats = collections.defaultdict(lambda: [0., 0.])
            words = collections.defaultdict(collections.Counter)
            by_class = collections.defaultdict(collections.Counter)
            dominant = collections.Counter()
            lemma_miss, lemma_words = 0, collections.Counter()
            unwritten, unwritten_words = 0, collections.Counter()
            entries = collections.defaultdict(list)
            hist = np.zeros(len(edges) - 1, int)
            for i in idx:
                seen = collections.Counter()
                for u in table[f][i]:
                    if u["cls"] not in CW.CONTENT_CLASSES:
                        continue
                    c = category(u)
                    r = float(u["hits"].mean())
                    cats[c] += 1
                    mass[c] += missing_mass(u)
                    stats[c][0] += r
                    stats[c][1] += baseline_of(u)
                    words[c][u["lemma"]] += 1
                    by_class[u["cls"]][c] += 1
                    if c != "recovered":
                        seen[c] += 1
                    if c == "a_vocabulary_miss" and in_vocabulary(u, vocab):
                        lemma_miss += 1
                        lemma_words[u["lemma"]] += 1
                    if c == "b_signed_never_recovered" and not (CW.unit_keys(u) & written):
                        unwritten += 1
                        unwritten_words[u["lemma"]] += 1
                    if u["signed"]:
                        entries[u["entry"]].append(r)
                        hist[0 if r == 0 else 5 if r == 1 else int(np.searchsorted(edges, r, side="right")) - 1] += 1
                dominant[seen.most_common(1)[0][0] if seen else "nothing_missing"] += 1
            total = sum(cats.values())
            missing, total_mass = total - cats["recovered"], sum(mass.values())
            never = {e: v for e, v in entries.items() if len(v) >= 5 and max(v) == 0}
            signed_units = sum(len(v) for v in entries.values())
            out[f][st] = dict(
                content_words=total,
                categories={c: dict(words=cats[c], share=round(cats[c] / total, 4) if total else None,
                                    share_of_missing=None if c == "recovered" else (round(cats[c] / missing, 4) if missing else None),
                                    share_of_missing_mass=round(mass[c] / total_mass, 4) if total_mass else None,
                                    mean_recovery=round(stats[c][0] / cats[c], 4) if cats[c] else None,
                                    mean_baseline=round(stats[c][1] / cats[c], 4) if cats[c] else None) for c in CATEGORIES},
                top_words={c: [[w, n] for w, n in words[c].most_common(TOP_WORDS)] for c in CATEGORIES},
                by_class={k: {c: v[c] for c in CATEGORIES} for k, v in sorted(by_class.items())},
                sentences_by_dominant_missing=dict(dominant),
                a_lemma_in_vocabulary=dict(words=lemma_miss, share_of_a=round(lemma_miss / cats["a_vocabulary_miss"], 4) if cats["a_vocabulary_miss"] else None,
                                           top=[[w, n] for w, n in lemma_words.most_common(TOP_WORDS)]),
                b_reader_never_writes=dict(words=unwritten, share_of_b=round(unwritten / cats["b_signed_never_recovered"], 4)
                                           if cats["b_signed_never_recovered"] else None,
                                           top=[[w, n] for w, n in unwritten_words.most_common(TOP_WORDS)]),
                signed_recovery_histogram=dict(bins=["0", "(0, .25)", "[.25, .5)", "[.5, .75)", "[.75, 1)", "1"], words=hist.tolist()),
                entries=dict(signed=len(entries), signed_words=signed_units,
                             never_read_entries=len(never), never_read_words=sum(len(v) for v in never.values()),
                             never_read_share_of_signed_words=round(sum(len(v) for v in never.values()) / signed_units, 4) if signed_units else None,
                             never_read_top=[[e, len(v)] for e, v in sorted(never.items(), key=lambda kv: (-len(kv[1]), kv[0]))[:TOP_WORDS]],
                             with_5_words=sum(len(v) >= 5 for v in entries.values()),
                             read_at_least_half_the_time=sorted([e for e, v in entries.items() if len(v) >= 5 and np.mean(v) >= .5]),
                             entry_mean_recovery_spread=dict(
                                 p10=round(float(np.percentile([np.mean(v) for v in entries.values() if len(v) >= 5], 10)), 4),
                                 median=round(float(np.median([np.mean(v) for v in entries.values() if len(v) >= 5])), 4),
                                 p90=round(float(np.percentile([np.mean(v) for v in entries.values() if len(v) >= 5], 90)), 4)))
                if any(len(v) >= 5 for v in entries.values()) else None)
    return out


def form_differences(data: dict, table: dict, *, boot: int) -> dict:
    """R+P minus R, paired per draw and sentence on the same reference words: recall of content words, of negation and of modal words."""
    out = {}
    for st in STRATA:
        idx = [i for i, r in enumerate(data["records"]) if r["stratum"] == st]
        rs = resamples([data["records"][i]["video"] for i in idx], boot)
        out[st] = {}
        for name, keep in (("content", lambda u: u["cls"] in CW.CONTENT_CLASSES), ("negation", lambda u: u["cls"] == "negation"),
                           ("modal", lambda u: u["cls"] == "modal")):
            na, da = matrices(table["R+P"], idx, keep, "hits")
            nb, db = matrices(table["R"], idx, keep, "hits")
            if not np.array_equal(da, db):
                raise SystemExit("the forms' reference words differ")
            if da.sum() == 0:
                continue
            out[st][name] = dict(ratio(na - nb, da, rs), signed_share_R=round(sum(u["signed"] for i in idx for u in table["R"][i] if keep(u)) / da[0].sum(), 4),
                                 signed_share_RP=round(sum(u["signed"] for i in idx for u in table["R+P"][i] if keep(u)) / da[0].sum(), 4))
    return out


def sentence_table(data: dict, table: dict) -> list[dict]:
    """The private per-sentence table (caption words): per sentence and form, every content unit with its category."""
    out = []
    for i, r in enumerate(data["records"]):
        if r["stratum"] not in STRATA:
            continue
        row = dict(id=r["id"], stratum=r["stratum"], video=r["video"], forms={})
        for f in FORMS:
            units = []
            for u in table[f][i]:
                units.append(dict(token=u["token"], lemma=u["lemma"], cls=u["cls"], status=u["status"], entry=u["entry"],
                                  recovery=round(float(u["hits"].mean()), 4), mismatched=round(float(u["mismatched"].mean()), 4),
                                  prior=round(u["prior"], 4), blank=u["blank"],
                                  category=category(u) if u["cls"] in CW.CONTENT_CLASSES else None))
            counts = collections.Counter(x["category"] for x in units if x["category"])
            row["forms"][f] = dict(units=units, categories=dict(counts))
        out.append(row)
    return out


def recall_payload(data: dict, table: dict, *, boot: int, has_blank: bool, lexicon: dict, vocab) -> dict:
    return dict(kind=f"{PROBE}-recall", report_only=True, not_decided=NOT_DECIDED, forms=list(FORMS), strata=list(STRATA),
                draws=list(DRAWS), entries_sha256=data["entries_sha256"], plan_sha256=data["plan_sha256"], sets=dict(SET_SHA),
                lexicon=dict(file=str(CW.LEXICON_FILE.relative_to(ROOT)), sha256=hashlib.sha256(CW.LEXICON_FILE.read_bytes()).hexdigest(),
                             source=lexicon.get("source")),
                constants=dict(boot=BOOT if boot is None else boot, prior_neighbours=PRIOR_NEIGHBOURS, artefact_min_rate=ARTEFACT_MIN_RATE,
                               artefact_margin=ARTEFACT_MARGIN, seed=0),
                baselines=dict(mismatched="v1's output for the deranged partner sentence (same stratum, same draw)",
                               prior=f"rate in v1's outputs for the {PRIOR_NEIGHBOURS} same-stratum sentences nearest in frame count, 32 draws",
                               blank="v1's output for the duration-matched blank" if has_blank else None,
                               real="not available: the read's captions were read as text only, no real signing"),
                recall=recall_report(data, table, boot=boot, has_blank=has_blank),
                form_differences=form_differences(data, table, boot=boot),
                taxonomy=taxonomy(data, table, written=reader_keys(data, lexicon), vocab=vocab), code_digest=code_digest())


def run_recall(args) -> int:
    store = open_store(args.store)
    data = load_inputs(Path(args.cache_dir))
    lexicon = CW.load_lexicon()
    res = MPR.resources(store)
    blanks = json.loads(Path(args.blank_file).read_text())["hypotheses"] if args.blank_file else None
    units = build_units(data, res, lexicon)
    keys = keys_matrix(data, lexicon)
    table = unit_table(data, units, keys, lexicon, blanks)
    payload = recall_payload(data, table, boot=args.boot, has_blank=blanks is not None, lexicon=lexicon, vocab=res["vocab"])
    write_once(Path(args.output_file), payload)
    if args.report_file:
        Path(args.report_file).write_text(markdown(payload))
    if args.sentences_file or args.store_key:
        body = json.dumps(dict(kind=f"{PROBE}-sentences", private=True, rows=sentence_table(data, table)), sort_keys=True).encode()
        if args.sentences_file:
            Path(args.sentences_file).write_bytes(body)
        if args.store_key:
            store.put(args.store_key, body)
    print(json.dumps(dict(written=args.output_file)), flush=True)
    return 0


# ---- the report ---------------------------------------------------------------------------------------------------------------------

def fmt(x: dict | None, pct: bool = True) -> str:
    if not x or "value" not in x:
        return "n/a"
    m = 100 if pct else 1
    v, (lo, hi) = x["value"] * m, [c * m for c in x["ci95"]]
    return f"{v:.1f} [{lo:.1f}, {hi:.1f}]" if pct else f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def headline(p: dict) -> list[str]:
    """The answers in one place (R, natural set: the official form on the pool estimand), every figure from the payload."""
    b, t = p["recall"]["R"]["natural"], p["taxonomy"]["R"]["natural"]
    c = t["categories"]
    e = t["entries"] or {}
    share = lambda k: f"{100 * c[k]['share_of_missing']:.1f}%"                                   # noqa: E731
    mass = lambda k: f"{100 * c[k]['share_of_missing_mass']:.1f}%"                               # noqa: E731
    return ["## Headline (R, natural set)", "",
            f"- **Percent of draws in which v1 recovers a signed content word: {fmt(b['content_signed']['recall'])}; a dropped one: "
            f"{fmt(b['content_dropped']['recall'])}** (another sentence's signing: {fmt(b['content_signed']['mismatched'])} and "
            f"{fmt(b['content_dropped']['mismatched'])}; the reader's length prior: {fmt(b['content_signed']['prior'])} and "
            f"{fmt(b['content_dropped']['prior'])}). Signed minus dropped: {fmt(b['signed_minus_dropped'])} points.",
            f"- Overall content-word recall {fmt(b['content']['recall'])} percent; "
            f"{100 * b['content_signed']['recall']['words'] / b['content']['recall']['words']:.1f}% of reference content words are signed at all.",
            f"- Missing content words (share of words not recovered in every draw / share of the missing mass over draws): (a) vocabulary miss "
            f"{share('a_vocabulary_miss')} / {mass('a_vocabulary_miss')}; (b) signed, never recovered {share('b_signed_never_recovered')} / "
            f"{mass('b_signed_never_recovered')}; (c) signed, recovered in some draws {share('c_signed_some_draws')} / {mass('c_signed_some_draws')} "
            f"(mean r {c['c_signed_some_draws']['mean_recovery']}); (d) evaluator artefact {share('d_evaluator_artefact')} / "
            f"{mass('d_evaluator_artefact')}.",
            f"- Within (a), {100 * (t['a_lemma_in_vocabulary']['share_of_a'] or 0):.1f}% are words whose lemma is a vocabulary entry (irregular "
            f"forms the inflection fallback misses). Within (b), {100 * (t['b_reader_never_writes']['share_of_b'] or 0):.1f}% are words v1 never "
            f"writes in any stored output (a reader vocabulary gap)."
            + (f" {e.get('never_read_entries')} sign entries (of {e.get('with_5_words')} signing at least 5 reference words) are never read in "
               f"any draw or sentence: {100 * (e.get('never_read_share_of_signed_words') or 0):.1f}% of signed words." if e else ""),
            ""]


def markdown(p: dict) -> str:
    """The committed report: aggregates and single words only (no caption)."""
    L = ["# Evaluator diagnostics: where the translation loses meaning", "",
         f"**{p['not_decided']}.** Generated by `scripts/evaluator_diagnostics.py recall` from the meaning pack read's stored reads "
         f"(R2 `round20/meaning-pack-read/`, 32 draws, entries `{p['entries_sha256'][:12]}`); content-word lexicon "
         f"`{p['lexicon']['sha256'][:12]}`; code digest `{p['code_digest'][:12]}`. Percentages; intervals are the two-way bootstrap "
         f"over draws and videos ({p['constants']['boot']} resamples, seed 0).", "",
         "Forms: **R** is RC0 candidate v3 (the base, at T*), **R+P** is candidate v4 (R with the modality mapping). Strata: **natural** (800 "
         "fresh OpenASL captions, the pool estimand) and **changed** (831 captions whose words the mapping changes).", "",
         "Baselines: **mismatched** is v1's output for another sentence's signing (same stratum and draw); **prior** is how often v1 writes "
         f"the word for the {p['constants']['prior_neighbours']} same-stratum sentences nearest in length; **blank** "
         + ("is v1's output for the duration-matched blank." if p["baselines"]["blank"] else
            "is not yet available (the stored reads keep the blank's likelihood, not its text; the GPU job decodes it).")
         + " **Real signing is not available** for these sentences (text-only captions).", ""]
    L += headline(p)
    for f in p["forms"]:
        for st in p["strata"]:
            b = p["recall"][f][st]
            L += [f"## 1. Content-word recall: {f}, {st} ({b['sentences']} sentences, {b['videos']} videos, "
                  f"{b['content_words_per_sentence']} content words per sentence)", "",
                  "| Words | n (per draw) | v1 recall | mismatched | prior | recall − prior |", "|---|---:|---:|---:|---:|---:|"]
            for name in ["content", "content_signed", "content_dropped", "content_signed_exact", "content_signed_fallback",
                         "content_signed_mapped", "content_dropped_unmatched"] + [f"class_{c}" for c in CW.CONTENT_CLASSES] \
                    + [f"class_{c}_{s}" for c in ("noun", "verb", "adj", "adv", "number", "name") for s in ("signed", "dropped")] \
                    + [f"class_{c}_{s}" for c in CW.EXTRA_CLASSES for s in ("signed", "dropped")]:
                x = b.get(name) or {}
                if not x.get("words") and "recall" not in x:
                    continue
                L.append(f"| {name.replace('content_', 'content: ').replace('class_', '')} | {x['recall']['words']} | {fmt(x['recall'])} | "
                         f"{fmt(x['mismatched'])} | {fmt(x['prior'])} | {fmt(x['recall_minus_prior'])} |")
            L += ["", f"Signed minus dropped recall: {fmt(b['signed_minus_dropped'])} points; above the prior on each side: "
                  f"{fmt(b['signed_minus_dropped_above_prior'])} points.", ""]
    L += ["## 1b. R+P minus R (paired per draw and sentence, same reference words)", "",
          "| Stratum | words | recall difference (points) | signed share R | signed share R+P |", "|---|---|---:|---:|---:|"]
    for st, block in p["form_differences"].items():
        for name, x in block.items():
            L.append(f"| {st} | {name} ({x['words']}) | {fmt(x)} | {100 * x['signed_share_R']:.1f} | {100 * x['signed_share_RP']:.1f} |")
    L.append("")
    for f in p["forms"]:
        for st in p["strata"]:
            t = p["taxonomy"][f][st]
            L += [f"## 2. Failure taxonomy: {f}, {st} ({t['content_words']} reference content words)", "",
                  "| Category | words | share | share of missing words | share of missing mass | mean recovery r | mean baseline b |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
            for c, x in t["categories"].items():
                som = "" if x["share_of_missing"] is None else f"{100 * x['share_of_missing']:.1f}"
                L.append(f"| {c} | {x['words']} | {100 * (x['share'] or 0):.1f} | {som} | {100 * (x['share_of_missing_mass'] or 0):.1f} | "
                         f"{x['mean_recovery']} | {x['mean_baseline']} |")
            L += ["", "Most frequent words per category (lemma: sentences):", ""]
            for c in ("a_vocabulary_miss", "b_signed_never_recovered", "c_signed_some_draws", "d_evaluator_artefact"):
                L.append(f"- **{c}**: " + ", ".join(f"{w} {n}" for w, n in t["top_words"][c]))
            a, b_, e, h = t["a_lemma_in_vocabulary"], t["b_reader_never_writes"], t["entries"], t["signed_recovery_histogram"]
            L += ["", f"- (a) dropped although the word's lemma is a vocabulary entry (the inflection fallback misses it): {a['words']} words "
                  f"({100 * (a['share_of_a'] or 0):.1f}% of (a)): " + ", ".join(f"{w} {n}" for w, n in a["top"]),
                  f"- (b) words v1 never writes in any of the read's stored outputs (a reader vocabulary gap, not the motion): {b_['words']} "
                  f"({100 * (b_['share_of_b'] or 0):.1f}% of (b)): " + ", ".join(f"{w} {n}" for w, n in b_["top"]),
                  "- Signed words by recovery over the 32 draws: " + ", ".join(f"{k} {v}" for k, v in zip(h["bins"], h["words"]))]
            if e:
                L += [f"- Sign entries: {e['signed']} signed; {e['with_5_words']} sign at least 5 reference words; {e['never_read_entries']} of "
                      f"those are never read in any draw or sentence ({e['never_read_words']} words, "
                      f"{100 * e['never_read_share_of_signed_words']:.1f}% of signed words): "
                      + ", ".join(f"{w} {n}" for w, n in e["never_read_top"]) + f". Per-entry mean recovery p10 / median / p90: "
                      f"{e['entry_mean_recovery_spread']['p10']} / {e['entry_mean_recovery_spread']['median']} / {e['entry_mean_recovery_spread']['p90']}; "
                      f"read at least half the time: {', '.join(e['read_at_least_half_the_time']) or 'none'}."]
            L += ["", "Sentences by their most frequent missing category: "
                  + ", ".join(f"{k} {v}" for k, v in sorted(t["sentences_by_dominant_missing"].items())), ""]
    L += ["## Definitions", "",
          "- Content words: nouns, verbs, adjectives, adverbs, numbers, names, and alphabetic words the lexicon does not hold; function "
          "words by a fixed list (`signtranslator/eval/content_words.py`); negation and modal words reported apart. Word class is context "
          "free (WordNet's most frequent part of speech), so it is rough.",
          "- Signed: the sign plan keeps a selection row covering the word (exact entry, inflection fallback, or a contraction, number or "
          "modality mapping). Dropped: the plan leaves it unmatched.",
          "- Recovered: the output holds the word, its lemma, or its number value.",
          f"- Taxonomy order: (a) not signed; (d) signed, baseline b ≥ {p['constants']['artefact_min_rate']} and r ≤ b + "
          f"{p['constants']['artefact_margin']}; (b) signed, r = 0; (c) signed, 0 < r < 1; recovered, r = 1. r is the share of the 32 "
          "draws whose output recovers the word; b is the prior rate (or the blank's, when larger).",
          "- The per-sentence table holds caption words and stays in the private store.", ""]
    return "\n".join(L)


# ---- 3. the controls ------------------------------------------------------------------------------------------------------------------

def control_subset(entries: dict) -> list[int]:
    """``CONTROL_SENTENCES`` natural-set sentences whose R form signs at least ``CONTROL_MIN_WORDS`` words and reads differently reversed,
    the first by SHA-256(salt | id), in the read's order."""
    cand = []
    for i, s in enumerate(entries["sentences"]):
        w = s["forms"]["R"]["words"]
        if s["stratum"] == "natural" and len(w) >= CONTROL_MIN_WORDS and list(w) != list(w)[::-1]:
            cand.append((hashlib.sha256(f"{CONTROL_SALT}|{s['id']}".encode()).hexdigest(), i))
    if len(cand) < CONTROL_SENTENCES:
        raise SystemExit(f"only {len(cand)} candidates")
    return sorted(i for _, i in sorted(cand)[:CONTROL_SENTENCES])


def stored_inputs(store) -> tuple[dict, dict, bytes, bytes]:
    plan_raw, entries_raw = store.get(f"{MP_PREFIX}/inputs/plan.json"), store.get(f"{MP_PREFIX}/inputs/entries.json")
    return json.loads(plan_raw), json.loads(entries_raw), plan_raw, entries_raw


def run_controls_subset(args) -> int:
    _, entries, _, e_raw = stored_inputs(open_store(args.store))
    idx = control_subset(entries)
    body = dict(kind=f"{PROBE}-control-subset", entries_sha256=hashlib.sha256(e_raw).hexdigest(), draws=list(CONTROL_DRAWS),
                indices=idx, ids=[entries["sentences"][i]["id"] for i in idx])
    if args.output_file:
        write_once(Path(args.output_file), body)
    print(json.dumps(dict(sentences=len(idx), draws=len(CONTROL_DRAWS))), flush=True)
    return 0


def load_states(store, keys: dict, needed: set) -> dict:
    """{entry: chosen best-of-16 state} for the needed entries of the draw's three cache parts, merged as the read's ``run-draw`` merges
    ``stacked_read.load_cache_states`` (stacked, then timed, then extra, a later part's entry replacing an earlier one's); each index
    SHA-pinned, each state SHA-checked. Only the needed entries are loaded."""
    import stacked_read as S
    import vocab_gate as G
    from evaluate_text_to_motion import load_state
    chosen = {}
    for part, (key, sha) in keys.items():
        index = json.loads(G.pinned(store, (key, sha)))
        for row in index["entries"]:
            if row["entry"] in needed:
                c = row["chosen"][str(S.CACHE_N)] if str(S.CACHE_N) in row["chosen"] else row["chosen"][max(row["chosen"], key=int)]
                chosen[row["entry"]] = c
    missing = sorted(needed - set(chosen))
    if missing:
        raise SystemExit(f"{missing[0]}: in no cache part of this draw")
    return {w: load_state(store, c["state_key"], c["state_sha256"]) for w, c in sorted(chosen.items())}


def same_wrist(a: dict, b: dict) -> float:
    """The largest absolute difference between two six-reading dicts (None-safe; a None on one side only is infinite)."""
    worst = 0.
    for rate in b:
        for side in b[rate]:
            x, y = (a.get(rate) or {}).get(side), b[rate][side]
            if x is None and y is None:
                continue
            if x is None or y is None:
                return math.inf
            worst = max(worst, abs(float(x) - float(y)))
    return worst


def compose_normal_and_reversed(b: dict, res: dict, states: dict, words, groups, frames: int, *, margin: float, sample_id: str):
    """(normal state, its plan and windows, reversed state, its plan and windows), from one material.

    Normal is ``meaning_pack_read.compose_at`` step for step (the read's engine: ``round15_stage2.plan_words``, ``cached_material``,
    ``render_form`` sign-fitted at exactly ``frames``). Reversed takes the SAME material and the SAME frame plan and only reverses the
    sequence: the pieces in reverse order (``parts_from_pieces``: each word keeps its clip and core window; the lead becomes the last word's
    approach, the trail the first word's return), the plan's cores and gaps reversed, rendered by ``compositional.render`` as
    ``render_form`` renders. Re-planning the reversed word list instead (as the first job did) re-apportions the leftover frames: the
    sign-fitted plan's largest-remainder rounding breaks ties by position (``compositional_grammar.allocate``), so a few cores moved by one
    frame; that was a timing change, not only an order change."""
    from functools import partial
    import round15_stage2 as r2
    from round20_lib import cached_material
    from signtranslator.generation.compositional import CORE_RULE, parts_from_pieces, render
    from signtranslator.generation import timed_vocabulary as TVL
    if any(g is not None for g in groups):
        raise ValueError("a spelled word: the reversal control takes plain signs only")
    planned = r2.plan_words(list(words), b["plan_model"], res["vocab"])
    job = dict(mode="core_crossfade", words=list(words), generate=planned["generate"], targets=planned["targets"],
               weights=planned["weights"], block="matched")
    cores = partial(r2.sign_core, fractions=b["fractions"], margin=margin, tighten=False)
    material = cached_material(job, states, cores=cores, rule=dict(CORE_RULE, margin=margin))
    state, fp = r2.render_form(material, job, frames / TVL.FPS, b["model"], timing="sign-fitted", total_fit="pad", sample_id=sample_id)
    if fp["frames"] != frames or len(state.timestamps) != frames:
        raise SystemExit(f"composed {fp['frames']} frames, not the planned {frames}")
    n = len(words)
    rev_plan = dict(fp, cores=list(fp["cores"])[::-1], gaps=list(fp["gaps"])[::-1])
    rev_parts = parts_from_pieces(material["pieces"], list(range(n))[::-1])
    rev = render(rev_parts, rev_plan, sample_id=sample_id)
    windows = [len(c.timestamps) for c in material["parts"]["cores"]]
    return (state, dict(frames=fp["frames"], cores=[int(x) for x in fp["cores"]], gaps=[int(x) for x in fp["gaps"]], windows=windows),
            rev, dict(frames=len(rev.timestamps), cores=[int(x) for x in rev_plan["cores"]], gaps=[int(x) for x in rev_plan["gaps"]],
                      windows=[len(c.timestamps) for c in rev_parts["cores"]]))


def compose_controls(b: dict, res: dict, states: dict, sentence: dict, index: int, plan: dict, tokenizer, stored: dict) -> tuple[dict, dict]:
    """({control: state}, checks) for one sentence: normal as the read composed it, reversed (order only), hands masked."""
    import round15_compose_eval as CE
    import sensitivity_ladder as SL
    import stacked_read as S
    from signtranslator.generation.composition_v2 import finger_filter_state
    x = sentence["forms"]["R"]
    margin = float(plan["base_options"][plan["base_options"].index("--core-margin") + 1])
    hz, order = plan["finger"]
    sid = f"round15-eval-{S.VARIANT}@predicted:{index}"
    normal, fp, rev, rp = compose_normal_and_reversed(b, res, states, x["words"], x["groups"], x["frames"], margin=margin, sample_id=sid)
    normal = finger_filter_state(normal, hz, order=order)
    rev = finger_filter_state(rev, hz, order=order)
    masked = SL.neutral_fingers(normal, tokenizer)
    checks = dict(
        normal_cores=fp["cores"] == stored["cores"], normal_windows=fp["windows"] == stored["windows"],
        normal_frames=fp["frames"] == stored["frames"] == x["frames"],
        normal_wrist_max_diff=same_wrist(CE.span_readings(normal), stored["wrist"]),
        reversed_frames=rp["frames"] == fp["frames"] and len(rev.timestamps) == len(normal.timestamps),
        reversed_cores=rp["cores"] == fp["cores"][::-1] and rp["gaps"] == fp["gaps"][::-1],
        reversed_windows=rp["windows"] == fp["windows"][::-1],
        masked_kept=all(np.array_equal(masked.channels[n].values, normal.channels[n].values)
                        and np.array_equal(masked.channels[n].valid, normal.channels[n].valid)
                        for n in normal.channels if n not in ("left_hand", "right_hand")),
        masked_hands_constant=all(np.array_equal(masked.channels[n].values, np.repeat(masked.channels[n].values[:1], len(masked.timestamps), 0))
                                  for n in ("left_hand", "right_hand")),
        masked_hands_changed=bool(any(not np.array_equal(masked.channels[n].values, normal.channels[n].values) for n in ("left_hand", "right_hand"))))
    return dict(normal=normal, reversed=rev, hands_masked=masked), checks


def check_failures(checks: dict) -> list[str]:
    bad = [k for k, v in checks.items() if k != "normal_wrist_max_diff" and v is not True]
    if not checks["normal_wrist_max_diff"] <= WRIST_TOLERANCE:
        bad.append("normal_wrist_max_diff")
    return bad


def read_v1(store, forms: dict, idx: list[int], texts: list[str], perm: list[int], device: str, log=print) -> dict:
    """{control: [per sentence: {hypothesis, own, deranged, tokens, frames}]}: v1 (round 15's translator, the read's loader) in blocks of
    32 of this subset, the same batches for every control."""
    import torch
    import round15_compose_eval as CE
    from pilot_content_check import MIX_SHA
    from score_back_translation import load_translator, reference_log_likelihood, translate
    kp = json.loads(store.get(f"training-runs/{CE.TRANSLATOR_RUN}/best.json"))["checkpoint_key"]
    translator, kind = load_translator(store, kp, MIX_SHA)
    translator = translator.to(torch.device(device))
    out = {}
    for name, states in forms.items():
        rows = [dict() for _ in idx]
        for start in range(0, len(idx), 32):
            group = list(range(start, min(start + 32, len(idx))))
            sts = [states[g] for g in group]
            for g, h in zip(group, translate(translator, kind, sts)):
                rows[g]["hypothesis"] = h
            own = reference_log_likelihood(translator, kind, sts, [texts[idx[g]] for g in group])
            wrong = reference_log_likelihood(translator, kind, sts, [texts[perm[idx[g]]] for g in group])
            for g, a, w in zip(group, own, wrong):
                rows[g].update(own=a["per_token"], deranged=w["per_token"], tokens=a["tokens"], frames=len(states[g].timestamps))
            log(json.dumps(dict(control=name, read=group[-1] + 1, of=len(idx))))
        out[name] = rows
    del translator
    return out


def run_controls_run(args) -> int:
    import s2_lib as L
    import stacked_read as S
    import timed_vocab_read as TV
    import timing_floor_cap_read as TFC
    from tok_probes import environment
    store = open_store(args.store)
    plan, entries, plan_raw, entries_raw = stored_inputs(store)
    k = SMOKE_DRAW if args.smoke else args.draw
    if k not in CONTROL_DRAWS:
        raise SystemExit(f"draw {k} is not a control draw")
    shard = json.loads(store.get(shard_key(k)))
    if shard["entries_sha256"] != hashlib.sha256(entries_raw).hexdigest() or shard["plan_sha256"] != hashlib.sha256(plan_raw).hexdigest():
        raise SystemExit(f"draw {k}: the stored read was made from other inputs")
    idx = control_subset(entries)
    if args.smoke:
        idx = idx[:SMOKE_SENTENCES]
    if args.limit:
        idx = idx[:args.limit]
    keys = dict(stacked=(f"{S.PREFIX}/caches/draw{k}/index.json", plan["caches"][str(k)]["stacked"]),
                timed=(TFC.timed_key(k), plan["caches"][str(k)]["timed"]),
                extra=(shard["caches"]["extra"]["key"], shard["caches"]["extra"]["sha256"]))
    for part in ("stacked", "timed"):
        if shard["caches"][part]["sha256"] != keys[part][1] or shard["caches"][part]["key"] != keys[part][0]:
            raise SystemExit(f"draw {k}: the {part} cache is not the plan's")
    res = MPR.resources(store)
    b = S.bundle(store, res)
    TFC.check_bundle(b)
    needed = {w for i in idx for w in entries["sentences"][i]["forms"]["R"]["words"]}
    states = load_states(store, keys, needed)
    tokenizer = L.load_tokenizer(store)
    forms = {c: [] for c in CONTROLS}
    subset, checks, failures, kept = list(idx), [], [], []
    for i in idx:
        stored = shard["rows"][i]["forms"]["R"]
        try:
            made, ch = compose_controls(b, res, states, entries["sentences"][i], i, plan, tokenizer, stored)
        except ValueError as error:                        # a sentence the controls cannot be built for: excluded, recorded
            failures.append(dict(index=i, id=entries["sentences"][i]["id"], failed=[f"not built: {error}"]))
            continue
        bad = check_failures(ch)
        if bad:                                            # excluded from every control of this draw, recorded with its checks
            failures.append(dict(index=i, id=entries["sentences"][i]["id"], failed=bad, checks=ch))
            continue
        for c in CONTROLS:
            forms[c].append(made[c])
        checks.append(ch)
        kept.append(i)
    print(json.dumps(dict(draw=k, composed=len(idx), excluded=len(failures), kept=len(kept))), flush=True)
    for f in failures:
        print(json.dumps(dict(draw=k, excluded=f["index"], failed=f["failed"])), flush=True)
    if len(failures) > MAX_EXCLUDED * len(idx):
        raise SystemExit(f"draw {k}: {len(failures)} of {len(idx)} sentences fail the composition checks, over the {MAX_EXCLUDED:.0%} the job "
                         f"accepts (first: {failures[0]['failed']})")
    if args.compose_only:
        body = dict(kind=f"{PROBE}-compose-check", draw=k, subset=idx, kept=kept, excluded=failures, code_digest=code_digest())
        write_once(Path(args.output_dir) / f"compose-check-draw{k}.json", body)
        return 0
    idx = kept
    records = MPR.load_records(store)
    if [r["id"] for r in records] != [s["id"] for s in entries["sentences"]]:
        raise SystemExit("the pinned sets are not the entry list's sentences")
    texts = [r["text"] for r in records]
    perm, _ = TV.stratum_maps([s["stratum"] for s in entries["sentences"]])
    reads = read_v1(store, forms, idx, texts, perm, args.device, log=lambda m: print(m, flush=True))
    rows = []
    for c_i, i in enumerate(idx):
        stored = shard["rows"][i]["forms"]["R"]
        row = dict(index=i, id=entries["sentences"][i]["id"], blank_own=stored["blank_own"], stored_own=stored["own"],
                   stored_hypothesis_equal=reads["normal"][c_i]["hypothesis"] == stored["hypothesis"], checks=checks[c_i], forms={})
        for c in CONTROLS:
            r = reads[c][c_i]
            if r["frames"] != stored["frames"]:
                raise SystemExit(f"{row['id']} {c}: {r['frames']} frames, the stored blank's are {stored['frames']}")
            row["forms"][c] = r
        row["normal_own_diff"] = abs(reads["normal"][c_i]["own"] - stored["own"])
        rows.append(row)
    identical = float(np.mean([r["stored_hypothesis_equal"] for r in rows]))
    worst = float(max(r["normal_own_diff"] for r in rows))
    payload = dict(kind=f"{PROBE}-controls-draw", report_only=True, not_decided=NOT_DECIDED, draw=k, smoke=args.smoke, controls=list(CONTROLS),
                   entries_sha256=shard["entries_sha256"], plan_sha256=shard["plan_sha256"], caches={p: list(v) for p, v in keys.items()},
                   subset=subset,
                   read=idx, rows=rows, reproduction=dict(hypotheses_identical=round(identical, 4), own_max_abs_diff=worst),
                   excluded=failures, code_digest=code_digest(), environment=environment())
    out = Path(args.output_dir)
    write_once(out / f"controls-draw{k}.json", payload)
    print(json.dumps(dict(draw=k, sentences=len(rows), hypotheses_identical=round(identical, 3), own_max_abs_diff=round(worst, 6))), flush=True)
    if args.smoke and (identical < SMOKE_MIN_IDENTICAL or worst > LIKELIHOOD_TOLERANCE):
        print("ALERT the smoke does not reproduce the stored read", flush=True)
        return 2
    return 0


def blank_frames(entries: dict) -> list[int]:
    """Every frame count R and R+P use on the natural and changed strata, ascending."""
    return sorted({s["forms"][f]["frames"] for s in entries["sentences"] if s["stratum"] in STRATA for f in FORMS})


def run_controls_blanks(args) -> int:
    import torch
    import round15_compose_eval as CE
    import stacked_read as S
    from pilot_content_check import MIX_SHA
    from score_back_translation import load_translator, translate
    store = open_store(args.store)
    _, entries, _, entries_raw = stored_inputs(store)
    res = MPR.resources(store)
    template = S.blank_template(store, res["manifest"])
    frames = blank_frames(entries)
    if args.limit:
        frames = frames[:args.limit]
    kp = json.loads(store.get(f"training-runs/{CE.TRANSLATOR_RUN}/best.json"))["checkpoint_key"]
    translator, kind = load_translator(store, kp, MIX_SHA)
    translator = translator.to(torch.device(args.device))
    hyps = {}
    for start in range(0, len(frames), BLANK_BATCH):
        chunk = frames[start:start + BLANK_BATCH]
        for n, h in zip(chunk, translate(translator, kind, [S.blank_of(template, n) for n in chunk])):
            hyps[str(n)] = h
        print(json.dumps(dict(blanks=len(hyps), of=len(frames))), flush=True)
    write_once(Path(args.output_file), dict(kind=f"{PROBE}-blanks", report_only=True, entries_sha256=hashlib.sha256(entries_raw).hexdigest(),
                                            frames=frames, hypotheses=hyps, code_digest=code_digest()))
    return 0


# ---- the controls' summary (Mac) --------------------------------------------------------------------------------------------------

def controls_summary(shards: dict, records_by_index: dict, lexicon: dict, *, boot: int) -> dict:
    """Per control: BLEU, likelihood margin over blank, sentence-specific margin, content-word recall; each against normal, paired per
    draw and sentence (two-way bootstrap over the draws and the videos)."""
    import modality_read as M
    from sentence_exposure_diagnostic import bleu_from_stats, bleu_stats
    draws = sorted(shards)
    if any(shards[k]["subset"] != shards[draws[0]]["subset"] for k in draws):
        raise SystemExit("the draws were given other subsets")
    read = [{r["index"] for r in shards[k]["rows"]} for k in draws]
    idx = sorted(set.intersection(*read))              # a sentence excluded in any draw is left out of every draw (reported)
    excluded = sorted(set(shards[draws[0]]["subset"]) - set(idx))
    shards = {k: dict(shards[k], rows=[r for i in idx for r in shards[k]["rows"] if r["index"] == i]) for k in draws}
    videos = [records_by_index[i]["video"] for i in idx]
    texts = [records_by_index[i]["text"] for i in idx]
    draws_rs, w = M.resamples(len(draws), videos, boot)
    rs = (draws_rs, w)

    def field(c, f):
        return np.array([[r["forms"][c][f] for r in shards[k]["rows"]] for k in draws], float)
    blank = np.array([[r["blank_own"] for r in shards[k]["rows"]] for k in draws], float)
    units = []
    for t in texts:
        units.append([u for u in CW.classify(t, lexicon) if u["cls"] in CW.CONTENT_CLASSES])
    out = dict(draws=draws, sentences=len(idx), videos=len(set(videos)), controls={},
               excluded=dict(sentences=excluded, by_draw={str(k): [dict(index=f["index"], failed=f["failed"]) for f in shards[k].get("excluded", [])]
                                                         for k in draws}))
    rec = {}
    for c in CONTROLS:
        hyps = [[r["forms"][c]["hypothesis"] for r in shards[k]["rows"]] for k in draws]
        num = np.zeros((len(draws), len(idx)))
        den = np.zeros_like(num)
        for a in range(len(draws)):
            for s_, us in enumerate(units):
                keys = CW.hypothesis_keys(hyps[a][s_], lexicon)
                den[a, s_] = len(us)
                num[a, s_] = sum(CW.recovered(u, keys) for u in us)
        rec[c] = (num, den)
        stats = np.stack([bleu_stats(h, texts) for h in hyps])
        bleu = [bleu_from_stats(stats[a].sum(0)) for a in range(len(draws))]
        out["controls"][c] = dict(bleu=round(float(np.mean(bleu)), 4), margin=M.twoway(field(c, "own") - blank, rs, level=.025),
                                  specific=M.twoway(field(c, "own") - field(c, "deranged"), rs, level=.025),
                                  content_recall=ratio(num, den, rs),
                                  hypotheses_equal_to_normal=round(float(np.mean([[h == g for h, g in zip(hyps[a], [r["forms"]["normal"]["hypothesis"] for r in shards[k]["rows"]])]
                                                                                  for a, k in enumerate(draws)])), 4))
        if c != "normal":
            hn = [[r["forms"]["normal"]["hypothesis"] for r in shards[k]["rows"]] for k in draws]
            out["controls"][c]["minus_normal"] = dict(
                margin=M.twoway(field(c, "own") - field("normal", "own"), rs, level=.025),
                specific=M.twoway((field(c, "own") - field(c, "deranged")) - (field("normal", "own") - field("normal", "deranged")), rs, level=.025),
                bleu=M.twoway_bleu(hyps, hn, texts, rs, level=.025),
                content_recall=ratio_difference(rec[c][0], rec[c][1], rec["normal"][0], rec["normal"][1], rs))
    out["reproduction"] = {str(k): shards[k]["reproduction"] for k in draws}
    return out


def run_controls_report(args) -> int:
    d = Path(args.dir)
    shards = {}
    for p in sorted(d.glob("controls-draw*.json")):
        x = json.loads(p.read_bytes())
        if x.get("smoke") and not args.include_smoke:
            continue
        shards[x["draw"]] = x
    if not shards:
        raise SystemExit(f"no control draw in {d}")
    data = load_inputs(Path(args.cache_dir))
    by_index = dict(enumerate(data["records"]))
    payload = dict(kind=f"{PROBE}-controls", report_only=True, not_decided=NOT_DECIDED,
                   summary=controls_summary(shards, by_index, CW.load_lexicon(), boot=args.boot), code_digest=code_digest())
    write_once(Path(args.output_file), payload)
    print(json.dumps(dict(written=args.output_file)), flush=True)
    return 0


# ---- job plumbing ---------------------------------------------------------------------------------------------------------------------

def run_start(args) -> int:
    """The start marker: this run, its code digest and the time, written once under ``PREFIX/started/`` before the first read."""
    from tok_probes import environment
    store = open_store(args.store)
    body = dict(kind=f"{PROBE}-started", run=args.run, code_digest=code_digest(), started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                environment=environment())
    data = json.dumps(body, indent=1, sort_keys=True).encode()
    store.put(f"{PREFIX}/started/{args.run}.json", data)
    if args.output_file:
        Path(args.output_file).write_bytes(data)
    print(json.dumps(dict(started=args.run)), flush=True)
    return 0


def run_upload(args) -> int:
    store = open_store(args.store)
    store.put(args.key, Path(args.file).read_bytes())
    print(json.dumps(dict(uploaded=args.key)), flush=True)
    return 0


def run_exists(args) -> int:
    return 0 if open_store(args.store).exists(args.key) else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--store", default="r2")
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("fetch"); s.add_argument("--cache-dir", required=True); s.set_defaults(fn=run_fetch)
    s = sub.add_parser("fetch-results"); s.add_argument("--dir", required=True); s.set_defaults(fn=run_fetch_results)
    s = sub.add_parser("tokens"); s.add_argument("--cache-dir", required=True); s.add_argument("--output-file", required=True)
    s.set_defaults(fn=run_tokens)
    s = sub.add_parser("recall")
    s.add_argument("--cache-dir", required=True); s.add_argument("--output-file", required=True); s.add_argument("--report-file")
    s.add_argument("--blank-file"); s.add_argument("--store-key"); s.add_argument("--sentences-file"); s.add_argument("--boot", type=int, default=BOOT)
    s.set_defaults(fn=run_recall)
    s = sub.add_parser("controls-subset"); s.add_argument("--output-file"); s.set_defaults(fn=run_controls_subset)
    s = sub.add_parser("controls-run")
    s.add_argument("--draw", type=int); s.add_argument("--output-dir", required=True); s.add_argument("--smoke", action="store_true")
    s.add_argument("--device", default="cuda"); s.add_argument("--limit", type=int)
    s.add_argument("--compose-only", action="store_true", help="composition and its checks only (no v1): a local dry run")
    s.set_defaults(fn=run_controls_run)
    s = sub.add_parser("controls-blanks"); s.add_argument("--output-file", required=True); s.add_argument("--device", default="cuda")
    s.add_argument("--limit", type=int); s.set_defaults(fn=run_controls_blanks)
    s = sub.add_parser("controls-report"); s.add_argument("--dir", required=True); s.add_argument("--cache-dir", required=True)
    s.add_argument("--output-file", required=True); s.add_argument("--boot", type=int, default=BOOT)
    s.add_argument("--include-smoke", action="store_true", help="a dry run's smoke file (never a report)"); s.set_defaults(fn=run_controls_report)
    s = sub.add_parser("start"); s.add_argument("--run", required=True); s.add_argument("--output-file"); s.set_defaults(fn=run_start)
    s = sub.add_parser("upload"); s.add_argument("--file", required=True); s.add_argument("--key", required=True); s.set_defaults(fn=run_upload)
    s = sub.add_parser("exists"); s.add_argument("--key", required=True); s.set_defaults(fn=run_exists)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
