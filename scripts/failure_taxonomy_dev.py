"""Per-sentence failure taxonomy of RC0 v5 (R+P+L) on the development set ``dm70-fresh-v1-dev``. REPORT ONLY.

Nothing here trains, decides adoption, reranks or selects (house rule: an instrument is never a loss, a reranker or a best-of-N
chooser). No instrument is run: every number describes the stored stage-A outputs of the declared left-margin freeze read (FL0.1,
``reports/wrist_freeze_rule.md`` on branch ``wrist-composition-research``, declared 2026-12-30 00:40 UTC), form R+P+L only, its 8 draws
221-228, and text-level facts of the same sentences (the sign plan, the meaning trace, the caption's real clip duration).

**Opened** (``GuardedStore``; every key recorded in the summary): the stage-A prefix's ``draws/``, ``inputs/`` and ``verdict.json``; the
dev set file at its pinned SHA-256; the vocabulary gates and the r10 manifest (text-level: the sign plan's vocabulary, and How2Sign
*train* captions as the reader's fine-tuning vocabulary). **Refused**: any key of stage B, the fresh test set, the FLEURS stratum, the
protected sets (C20, rater draw), How2Sign c00/test, any reserve.

**Units.** A sentence's content words are ``signtranslator.eval.content_words`` tokens of the content classes (noun, verb, adj, adv,
number, name, other), each with its plan status under R+P+L (``evaluator_diagnostics.sentence_units`` on
``lexical_miss_read.selection(text, res, "R+P+L")``; the selection's words are checked equal to the stored words of every draw). A unit
is *recovered* in a draw when its keys meet the keys of v1's English output (``content_words.hypothesis_keys``).

**Missed events.** Each (unit, draw) not recovered is one missed event, given one cause, first match:

- **(f) critical item**: the unit is a name or a number (the meaning trace's named-entity and number items, the content-word classes
  ``name`` and ``number``). Sentence-level negation and question items (meaning trace) add one event per draw whose output loses them.
- **(a) vocabulary miss**: the plan does not sign the word (no kept selection row covers it).
- **(g) evaluator artefact**: the word is signed but (g1) the reader cannot write it (its keys occur in no How2Sign train caption, v1's
  fine-tuning text, and in none of the 14,832 stored stage-A outputs of either form), or (g2) the sign was substituted (entry not the word or its
  lemma) and the output writes the entry's own word instead (meaning arrived as the gloss; the content-word metric misses it).
- **(b) wrong sign / concept mapping**: the word is signed by a substituted entry (an inflection fallback, contraction, number, modality
  or concept mapping whose entry is not the word or its lemma) and neither the word nor the entry comes back.
- **(d) timing / length**: the word is signed (exact or inflection) in a sentence whose timing is out of range: each composed sign
  gets less than ``TEMPO_LOW`` of the time the real signer spent per content word (``tempo`` = (frames / signs) / (real clip frames /
  content words)), or the signs are squeezed below ``SQUEEZE_LOW`` of their natural (variable-timing) length. (Revised once before any
  share was written: the first rule, composed / real clip duration below 0.5, flagged sentences for their dropped words, not their
  timing.)
- **(c) sign present, not recognised**: the word is signed (exact or inflection), timing in range, and not read back. Split by the
  sentence's recogniser-v2 spotting (stored ``recall`` minus ``recall_mismatched``): c1 spotting at or below its mismatched control (the
  signs are not recognisable either), c2 above it (some signs are spotted, the reader does not write them).

**Sentence classes.** ``carried`` when the content recall (recovered events / unit-draws) is at least ``CARRIED`` and no negation or
question is lost; ``no_content`` when the caption has no content unit and no critical item; else (f) when a negation or question is
lost in at least half the draws; else **(e) grammar / structure** when the words arrive but the sentence does not
(coverage at least ``E_COVERAGE``, signed-unit recovery at least ``E_SIGNED_RECALL``); else the main reason is the cause holding the most
missed events (ties: f, a, g, b, d, c). Shares are also given multi-label (a sentence has a cause when it holds at least ``PRESENT`` of
its missed events).

**Intervals.** Cluster bootstrap over the set's 48 episodes (videos), ``BOOT`` resamples, seed 0, percentile 95%. The draw dimension is
inside each sentence's classification (8 draws pooled); its stability is reported as the agreement between draws 221-224 and 225-228.

    python scripts/failure_taxonomy_dev.py fetch --cache-dir C            stored outputs and text inputs, read-only, to a local folder
    python scripts/failure_taxonomy_dev.py build --cache-dir C            per-sentence rows (caption text: keep out of the repository)
    python scripts/failure_taxonomy_dev.py report --cache-dir C --output-file reports/research/failure_taxonomy_dev.json \
        --report-file reports/research/failure_taxonomy_dev.md
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

R20 = "acquisition/2026-10-17-v1/youtube-asl-v1/round20"
STAGE_A = f"{R20}/wrist-freeze-read/stage-a"
DEV_SET = (f"{R20}/dm70-fresh-v1/inputs/dm70-fresh-v1-dev.json", "40af85a65c703633e087f5a99fbff59d7093bd0948c0e8cef7f12704a0c83737")
VERDICT_SHA = None                       # recorded, not pinned: the verdict is read for its declared rule and choice only
DECLARED_RULE_SHA = "8eb6f61f1a295e7aa9492e1578047fd2b56787428c73c51ef7b73a10a94ab43c"
POPSIGN_V1 = "acquisition/2026-10-17-v1/asl-signs-2023-v1/raw/sign_to_prediction_index_map.json"   # PopSign v1's 250 signs
POPSIGN_V21 = ROOT / "data" / "lexical_lists" / "popsign_v2_1_glosses.txt"                          # PopSign v2.1's 562 glosses
DM70_TRAIN_TSV = "acquisition/2026-10-17-v1/dailymoth-70h-v1/manifests/dailymoth-70h/manifests/train.tsv"
DM_MIN_CAPTIONS = 5          # a word in at least this many training-safe DailyMoth train captions: material for it exists
COMMISSIONED = ROOT / "reports" / "research" / "commissioned_sign_list.csv"                          # A7: P1 982, P2 497
DRAWS = tuple(range(221, 229))
FORM = "R+P+L"
FPS = 24.
N_SENTENCES = 927
#: refused substrings (lower case): stage B, the fresh test set, FLEURS, protected sets, How2Sign test signer and test, reserves
REFUSED = ("stage-b", "dm70-fresh-v1-test", "fleurs", "/protected/", "c20", "rater", "/c00", "reserve", "heldout", "/test/", "-test.")
# ---- taxonomy constants (fixed before the classification was first run) -------------------------------------------------------------
CARRIED = .5                 # content recall at or above: the sentence's content words largely come back
E_COVERAGE = .7              # (e): at least this share of content words signed ...
E_SIGNED_RECALL = .5         # ... and at least this share of signed (unit, draw) recovered, yet not carried
TEMPO_LOW = .5               # (d): frames per composed sign below this share of the real clip's frames per content word
SQUEEZE_LOW = .75            # (d): composed frames below this share of the plan's natural (variable-timing) frames
PRESENT = .25                # multi-label: a cause holding at least this share of a sentence's missed events
BOOT = 10000
TOP_WORDS = 25
CAUSES = ("f", "a", "g", "b", "d", "c")
CAUSE_NAMES = {"a": "vocabulary miss", "b": "wrong sign / concept mapping", "c": "sign present, not recognised", "d": "timing / length",
               "e": "grammar / structure", "f": "negation / question / number / name lost", "g": "evaluator artefact"}
SENTENCE_CLASSES = ("a", "b", "c", "d", "e", "f", "g")
NOT_DECIDED = "report only: describes stored stage-A (development) outputs; decides, trains, reranks and selects nothing"


# ---- store ----------------------------------------------------------------------------------------------------------------------

class GuardedStore:
    """Read-only; refuses every key holding a ``REFUSED`` substring and records every key opened."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.opened: list[str] = []

    @staticmethod
    def check(key: str) -> None:
        low = key.lower()
        if key == DEV_SET[0]:
            return
        hit = [s for s in REFUSED if s in low]
        if hit:
            raise SystemExit(f"{key}: refused ({hit[0]})")

    def get(self, key: str) -> bytes:
        self.check(key)
        self.opened.append(key)
        return self._inner.get(key)

    def exists(self, key: str) -> bool:
        self.check(key)
        return self._inner.exists(key)

    def list(self, prefix: str) -> list[str]:
        self.check(prefix)
        return [k for k in self._inner.list(prefix) if not any(s in k.lower() for s in REFUSED)]

    def put(self, key: str, payload: bytes):
        raise SystemExit("read-only")


def open_store(spec: str = "r2") -> GuardedStore:
    from train_text_to_motion import make_store
    return GuardedStore(make_store(spec))


# ---- fetch ----------------------------------------------------------------------------------------------------------------------

def fetch(store: GuardedStore, cache: Path) -> dict:
    cache.mkdir(parents=True, exist_ok=True)
    keys = {f"draw{k}.json": f"{STAGE_A}/draws/draw{k}/run-draw{k}.json" for k in DRAWS}
    keys.update({f"control{k}.json": f"{STAGE_A}/draws/draw{k}/control.json" for k in DRAWS})
    keys.update({"entries.json": f"{STAGE_A}/inputs/entries.json", "plan.json": f"{STAGE_A}/inputs/plan.json",
                 "verdict.json": f"{STAGE_A}/verdict.json", "dev.json": DEV_SET[0], "popsign_v1.json": POPSIGN_V1})
    shas = {}
    for name, key in keys.items():
        path = cache / name
        if not path.exists():
            path.write_bytes(store.get(key))
        shas[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if shas["dev.json"] != DEV_SET[1]:
        raise SystemExit("the dev set is not the pinned file")
    verdict = json.loads((cache / "verdict.json").read_text())
    if verdict.get("declared_rule_sha256") != DECLARED_RULE_SHA:
        raise SystemExit("stage A's verdict is not under the declared rule")
    # text-level resources: the plan's vocabulary and gates (sign plan), How2Sign train captions (the reader's fine-tuning text)
    import meaning_pack_read as MPR
    res = MPR.resources(store)
    from signtranslator.eval import content_words as CW
    lex = CW.load_lexicon()
    seen: set[str] = set()
    n_train = 0
    for r in res["manifest"]["records"]:
        if r.get("corpus") == "how2sign" or "how2sign" in str(r.get("corpus", "")).lower():
            if r.get("partition") == "train" and r.get("text"):
                n_train += 1
                seen |= CW.hypothesis_keys(r["text"], lex)
    (cache / "reader_train_keys.json").write_text(json.dumps(dict(records=n_train, keys=sorted(seen))))
    # DailyMoth train captions, training-safe clips only (signtranslator.data.dailymoth: episode and day outside the 278 eval episodes)
    from signtranslator.data import dailymoth as DM
    raw = store.get(DM70_TRAIN_TSV).decode("utf-8")
    eval_eps = DM.eval_set()
    counts: collections.Counter = collections.Counter()
    kept = 0
    for line in raw.splitlines():
        cols = line.split("\t")
        if len(cols) < 3 or cols[0] == "video_name":
            continue
        if DM.excluded(DM.Clip(cols[0], float(cols[1])), eval_eps):
            continue
        kept += 1
        counts.update(CW.hypothesis_keys(cols[2], lex))
    if kept != DM.EXPECTED["train_clips_kept"]:
        raise SystemExit(f"{kept} training-safe DailyMoth clips, not {DM.EXPECTED['train_clips_kept']}")
    (cache / "dm_train_keys.json").write_text(json.dumps(dict(clips=kept, counts=dict(counts))))
    (cache / "opened.json").write_text(json.dumps(dict(opened=sorted(set(store.opened)), sha256=shas), indent=1))
    return dict(shas=shas, train_records=n_train, train_keys=len(seen), dm_train_clips=kept)


def run_fetch(args) -> int:
    out = fetch(open_store(args.store), Path(args.cache_dir))
    print(json.dumps(out, indent=1))
    return 0


# ---- build: per-sentence rows -----------------------------------------------------------------------------------------------------

def load(cache: Path) -> dict:
    shards = {k: json.loads((cache / f"draw{k}.json").read_text()) for k in DRAWS}
    dev = json.loads((cache / "dev.json").read_text())
    entries = json.loads((cache / "entries.json").read_text())
    return dict(shards=shards, dev=dev, entries=entries, plan=json.loads((cache / "plan.json").read_text()),
                verdict=json.loads((cache / "verdict.json").read_text()))


def record_id(r: dict) -> str:
    return "dm70-" + r["clip"].rsplit(".mp4", 1)[0]


def entry_lemma_keys(entry: str, lex: dict) -> frozenset:
    from signtranslator.eval import content_words as CW
    return CW.hypothesis_keys(entry, lex)


def build(cache: Path, store_spec: str = "r2") -> list[dict]:
    """Per sentence: text, episode, real seconds, units (class, status, entry, per-draw hit / gloss hit), critical items, per-draw read
    fields of R+P+L. Checks the selection's words against the stored words of every draw."""
    import lexical_miss_read as X
    import meaning_pack_read as MPR
    import evaluator_diagnostics as ED
    from signtranslator.eval import content_words as CW
    data = load(cache)
    store = open_store(store_spec)
    res = MPR.resources(store)
    lex = CW.load_lexicon()
    recs = data["dev"]["records"]
    ids = [record_id(r) for r in recs]
    sents = data["entries"]["sentences"]
    if len(recs) != N_SENTENCES or [s["id"] for s in sents] != ids:
        raise SystemExit("the dev set and the stored entries differ in sentences or order")
    for k in DRAWS:
        if [row["id"] for row in data["shards"][k]["rows"]] != ids:
            raise SystemExit(f"draw {k}: rows not in the set's order")
    ambiguous = frozenset(data["plan"]["rule_constants"]["ambiguous"])
    out = []
    for i, (r, s) in enumerate(zip(recs, sents)):
        text = r["text"]
        rows, words, groups = X.selection(text, res, FORM)
        if list(words) != list(s["forms"][FORM]["words"]):
            raise SystemExit(f"{ids[i]}: the selection's words are not the stored ones")
        for k in DRAWS:
            if list(data["shards"][k]["rows"][i]["forms"][FORM]["words"]) != list(words):
                raise SystemExit(f"{ids[i]} draw {k}: the read's words are not the selection's")
        units = [u for u in ED.sentence_units(text, rows, lex) if u["cls"] in CW.CONTENT_CLASSES]
        reads = [data["shards"][k]["rows"][i]["forms"][FORM] for k in DRAWS]
        hkeys = [CW.hypothesis_keys(x["hypothesis"], lex) for x in reads]
        urows = []
        for u in units:
            uk = CW.unit_keys(u)
            entry = u.get("entry")
            ek = entry_lemma_keys(entry, lex) if entry else frozenset()
            substituted = bool(u["signed"]) and entry is not None and not (uk & ek)
            urows.append(dict(i=u["i"], token=u["token"], lemma=u.get("lemma"), cls=u["cls"], signed=bool(u["signed"]),
                              status=u["status"], entry=entry, substituted=substituted, homograph=u["token"] in ambiguous,
                              keys=sorted(uk), hits=[bool(uk & h) for h in hkeys],
                              gloss_hits=[bool(ek and (ek & h)) for h in hkeys] if substituted else [False] * len(DRAWS)))
        m = s["forms"][FORM]["meaning"]
        out.append(dict(id=ids[i], text=text, episode=r["video"], seconds=float(r["seconds"]), complete_sentence=r.get("complete_sentence"),
                        words=list(words), cores=list(s["forms"][FORM]["cores"]), frames=int(s["forms"][FORM]["frames"]),
                        vt_frames=int(s["forms"][FORM]["vt_frames"]), coverage=s["coverage"][FORM], meaning=m, units=urows,
                        hypotheses=[x["hypothesis"] for x in reads], own=[x["own"] for x in reads], blank_own=[x["blank_own"] for x in reads],
                        deranged=[x["deranged"] for x in reads], spot=[x["recall"] for x in reads],
                        spot_mismatched=[x["recall_mismatched"] for x in reads], read_frames=[x["frames"] for x in reads]))
    return out


def output_keys(cache: Path) -> list[str]:
    """Every key of every stored stage-A output, both forms (what the reader wrote on this set)."""
    from signtranslator.eval import content_words as CW
    lex = CW.load_lexicon()
    keys: set[str] = set()
    for k in DRAWS:
        for row in json.loads((cache / f"draw{k}.json").read_text())["rows"]:
            for f in row["forms"].values():
                keys |= CW.hypothesis_keys(f["hypothesis"], lex)
    return sorted(keys)


def run_build(args) -> int:
    cache = Path(args.cache_dir)
    rows = build(cache, args.store)
    (cache / "rows.json").write_text(json.dumps(rows))
    (cache / "reader_output_keys.json").write_text(json.dumps(output_keys(cache)))
    print(f"{len(rows)} sentences, {sum(len(r['units']) for r in rows)} units -> {cache / 'rows.json'}")
    return 0


# ---- classification -----------------------------------------------------------------------------------------------------------

NEG_RE = re.compile(r"\b(not|no|never|nothing|nobody|none|nowhere|neither|nor|cannot|without|\w+n't)\b", re.I)


def critical_items(row: dict) -> dict:
    """Sentence-level negation and question items of the meaning trace (R+P+L's record) and their per-draw loss in the output."""
    bt = row["meaning"]["by_type"]
    neg = bt.get("negation", {}).get("critical", 0)
    q = bt.get("question", {}).get("critical", 0)
    out = {}
    if neg:
        out["negation"] = [not NEG_RE.search(h or "") for h in row["hypotheses"]]
    if q:
        out["question"] = [not (h or "").strip().endswith("?") for h in row["hypotheses"]]
    return out


def timing_flags(row: dict) -> dict:
    real = row["seconds"] * FPS
    signs, content = len(row["words"]), len(row["units"])
    tempo = (row["frames"] / signs) / (real / content) if signs and content and real > 0 else None
    squeeze = row["frames"] / row["vt_frames"] if row["vt_frames"] else None
    flagged = (tempo is not None and tempo < TEMPO_LOW) or (squeeze is not None and squeeze < SQUEEZE_LOW)
    return dict(tempo=tempo, duration_ratio=row["frames"] / real if real > 0 else None, squeeze=squeeze, flagged=bool(flagged))


def spotting_gap(row: dict) -> float | None:
    v = [a - b for a, b in zip(row["spot"], row["spot_mismatched"]) if a is not None and b is not None]
    return float(np.mean(v)) if v else None


def unit_cause(u: dict, d: int, *, reader_gap: bool, timing: bool, spot_gap: float | None) -> str | None:
    """The cause of unit ``u``'s miss in draw index ``d`` (None when recovered)."""
    if u["hits"][d]:
        return None
    if u["cls"] in ("name", "number"):
        return "f"
    if not u["signed"]:
        return "a"
    if reader_gap:
        return "g1"
    if u["substituted"]:
        return "g2" if u["gloss_hits"][d] else "b"
    if timing:
        return "d"
    return "c2" if spot_gap is not None and spot_gap > 0 else "c1"


def classify(row: dict, reader_vocab: frozenset, draws: tuple[int, ...] | None = None) -> dict:
    """The sentence's missed events by cause, its class and figures. ``draws``: indices into the 8 draws (default all)."""
    idx = tuple(range(len(DRAWS))) if draws is None else draws
    tf = timing_flags(row)
    sg = spotting_gap(row)
    ev = collections.Counter()
    sub = collections.Counter()
    hits = n = signed_hits = signed_n = 0
    for u in row["units"]:
        gap = not (set(u["keys"]) & reader_vocab)
        for d in idx:
            n += 1
            hits += u["hits"][d]
            if u["signed"]:
                signed_n += 1
                signed_hits += u["hits"][d]
            c = unit_cause(u, d, reader_gap=gap, timing=tf["flagged"], spot_gap=sg)
            if c:
                sub[c] += 1
                ev[c[0]] += 1
    crit = critical_items(row)
    for name, lost in crit.items():
        for d in idx:
            if lost[d]:
                ev["f"] += 1
                sub[f"f_{name}"] += 1
    recall = hits / n if n else None
    coverage = (sum(u["signed"] for u in row["units"]) / len(row["units"])) if row["units"] else None
    signed_recall = signed_hits / signed_n if signed_n else None
    total = sum(ev.values())
    if not row["units"] and not crit:
        cls = "no_content"
    elif recall is not None and recall >= CARRIED and not any(crit[k][d] for k in crit for d in idx):
        cls = "carried"
    elif any(sum(crit[k][d] for d in idx) >= len(idx) / 2 for k in crit):
        cls = "f"                            # a negation or question lost in at least half the draws decides, whatever else arrives
    elif coverage is not None and coverage >= E_COVERAGE and signed_recall is not None and signed_recall >= E_SIGNED_RECALL:
        cls = "e"
    elif total == 0:
        cls = "carried"
    else:
        best = max(ev[c] for c in CAUSES)
        cls = next(c for c in CAUSES if ev[c] == best)
    present = sorted(c for c in CAUSES if total and ev[c] / total >= PRESENT)
    if cls == "e":
        present = sorted(set(present) | {"e"})
    return dict(cls=cls, events={c: ev[c] for c in CAUSES}, sub=dict(sub), recall=recall, coverage=coverage, signed_recall=signed_recall,
                present=present, timing=tf, spot_gap=sg, units=len(row["units"]), critical=sorted(crit))


# ---- bootstrap ------------------------------------------------------------------------------------------------------------------

def cluster_share(flags: np.ndarray, episodes: list[str], *, boot: int = BOOT, seed: int = 0) -> dict:
    """Share of sentences flagged, with the percentile 95% interval of the episode-cluster bootstrap."""
    eps = list(dict.fromkeys(episodes))
    of = np.array([eps.index(e) for e in episodes])
    num = np.bincount(of, weights=flags.astype(float), minlength=len(eps))
    den = np.bincount(of, minlength=len(eps)).astype(float)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(eps), (boot, len(eps)))
    shares = num[picks].sum(1) / den[picks].sum(1)
    return dict(share=round(float(flags.mean()), 4), ci95=[round(float(np.percentile(shares, 2.5)), 4),
                round(float(np.percentile(shares, 97.5)), 4)], n=int(flags.sum()))


def cluster_ratio(num_s: np.ndarray, den_s: np.ndarray, episodes: list[str], *, boot: int = BOOT, seed: int = 0) -> dict:
    eps = list(dict.fromkeys(episodes))
    of = np.array([eps.index(e) for e in episodes])
    num = np.bincount(of, weights=num_s, minlength=len(eps))
    den = np.bincount(of, weights=den_s, minlength=len(eps))
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(eps), (boot, len(eps)))
    d = den[picks].sum(1)
    r = num[picks].sum(1)[d > 0] / d[d > 0]          # a resample holding none of the sentences counted has no ratio
    return dict(value=round(float(num_s.sum() / den_s.sum()), 4), ci95=[round(float(np.percentile(r, 2.5)), 4),
                round(float(np.percentile(r, 97.5)), 4)])


# ---- report -------------------------------------------------------------------------------------------------------------------

def lever_lists(cache: Path) -> dict:
    """{name: frozenset of normalised forms}: PopSign v1 (250), PopSign v2.1 (562), commissioned P1, P1 + P2."""
    import csv
    from signtranslator.generation.compositional import normalise
    norm = lambda x: " ".join(normalise(x.replace("_", " ")))      # noqa: E731
    v1 = frozenset(norm(k) for k in json.loads((cache / "popsign_v1.json").read_text()))
    v21 = frozenset(norm(x) for x in POPSIGN_V21.read_text().splitlines() if x.strip())
    rows = list(csv.DictReader(COMMISSIONED.open()))
    p1 = frozenset(norm(r["lemma"]) for r in rows if r["priority"] == "P1")
    p12 = frozenset(norm(r["lemma"]) for r in rows if r["priority"] in ("P1", "P2"))
    dm = json.loads((cache / "dm_train_keys.json").read_text())["counts"]
    dmw = frozenset(k for k, c in dm.items() if c >= DM_MIN_CAPTIONS)
    return {"popsign_v1_250": v1, "popsign_v2_1_562": v21, "commissioned_p1": p1, "commissioned_p1_p2": p12, "dailymoth_train_5": dmw}


def in_list(u: dict, forms: frozenset) -> bool:
    return bool({u["token"], u["lemma"] or u["token"]} & forms)


def in_dm(u: dict, forms: frozenset) -> bool:
    return bool(set(u["keys"]) & forms)


def word_of(u: dict) -> str:
    return u["token"] if u["cls"] == "name" else (u["lemma"] or u["token"])


def order_agreement(row: dict) -> list[float]:
    """Per draw with at least two recovered content words (distinct positions): the share of recovered pairs the output writes in the
    caption's order (first occurrence of any key)."""
    from signtranslator.generation.compositional import normalise
    from signtranslator.eval import content_words as CW
    lex = CW.load_lexicon()
    out = []
    for d, h in enumerate(row["hypotheses"]):
        toks = normalise(h or "")
        pos = []
        for u in row["units"]:
            if not u["hits"][d]:
                continue
            keys = set(u["keys"])
            at = next((j for j, t in enumerate(toks) if ({t} | set(CW.hypothesis_keys(t, lex))) & keys), None)
            if at is not None:
                pos.append((u["i"], at))
        pairs = [(a, b) for k, a in enumerate(pos) for b in pos[k + 1:] if a[0] != b[0] and a[1] != b[1]]
        if pairs:
            out.append(sum((a[0] < b[0]) == (a[1] < b[1]) for a, b in pairs) / len(pairs))
    return out


def summarise(rows: list[dict], reader_vocab: frozenset, levers: dict, *, boot: int = BOOT) -> tuple[dict, list[dict]]:
    eps = [r["episode"] for r in rows]
    res = [classify(r, reader_vocab) for r in rows]
    n = len(rows)
    out: dict = dict(sentences=n, episodes=len(set(eps)), draws=list(DRAWS), form=FORM)
    # content recall, coverage, signed recall (unit-draws), episode cluster intervals
    hits = np.array([sum(sum(u["hits"]) for u in r["units"]) for r in rows], float)
    tot = np.array([len(r["units"]) * len(DRAWS) for r in rows], float)
    shits = np.array([sum(sum(u["hits"]) for u in r["units"] if u["signed"]) for r in rows], float)
    stot = np.array([sum(u["signed"] for u in r["units"]) * len(DRAWS) for r in rows], float)
    uhits = hits - shits
    out["content_recall"] = cluster_ratio(hits, tot, eps, boot=boot)
    out["coverage"] = cluster_ratio(stot, tot, eps, boot=boot)
    out["signed_recall"] = cluster_ratio(shits, stot, eps, boot=boot)
    out["unsigned_recall"] = cluster_ratio(uhits, tot - stot, eps, boot=boot)
    out["units"] = int(tot.sum() / len(DRAWS))
    # sentence classes
    classes = ["carried", "no_content"] + list(SENTENCE_CLASSES)
    out["main_reason"] = {c: cluster_share(np.array([x["cls"] == c for x in res]), eps, boot=boot) for c in classes}
    failing = np.array([x["cls"] not in ("carried", "no_content") for x in res])
    out["main_reason_among_failing"] = {c: cluster_ratio(np.array([x["cls"] == c for x in res], float), failing.astype(float), eps, boot=boot)
                                        for c in SENTENCE_CLASSES}
    out["present"] = {c: cluster_share(np.array([c in x["present"] for x in res]), eps, boot=boot) for c in SENTENCE_CLASSES}
    # missed events by cause (share of all missed unit-draws and lost critical items)
    ev = {c: np.array([x["events"][c] for x in res], float) for c in CAUSES}
    allev = sum(ev.values())
    out["missed_events"] = int(allev.sum())
    out["event_share"] = {c: cluster_ratio(ev[c], allev, eps, boot=boot) for c in CAUSES}
    subs = sorted({k for x in res for k in x["sub"]})
    out["sub_events"] = {k: int(sum(x["sub"].get(k, 0) for x in res)) for k in subs}
    out["sub_share"] = {k: cluster_ratio(np.array([x["sub"].get(k, 0) for x in res], float), allev, eps, boot=boot) for k in subs}
    # evidence checks ------------------------------------------------------------------------------------------------------------
    # (d) do signed (exact / inflection, non-name, non-number) words come back less in timing-flagged sentences?
    def signed_plain(r):
        us = [u for u in r["units"] if u["signed"] and not u["substituted"] and u["cls"] not in ("name", "number")]
        return float(sum(sum(u["hits"]) for u in us)), float(len(us) * len(DRAWS))
    sp = np.array([signed_plain(r) for r in rows])
    flag = np.array([x["timing"]["flagged"] for x in res])
    out["timing"] = dict(flagged=cluster_share(flag, eps, boot=boot),
                         recall_flagged=cluster_ratio(sp[:, 0] * flag, sp[:, 1] * flag, eps, boot=boot),
                         recall_unflagged=cluster_ratio(sp[:, 0] * ~flag, sp[:, 1] * ~flag, eps, boot=boot),
                         tempo_percentiles=[round(float(v), 3) for v in np.percentile(
                             [x["timing"]["tempo"] for x in res if x["timing"]["tempo"] is not None], [10, 25, 50, 75, 90])],
                         squeeze_below=int(sum(1 for x in res if x["timing"]["squeeze"] is not None and x["timing"]["squeeze"] < SQUEEZE_LOW)))
    bins = {}
    signs_n = np.array([len(r["words"]) for r in rows])
    for lab, lo, hi in (("1 sign", 1, 1), ("2-3 signs", 2, 3), ("4-5 signs", 4, 5), ("6+ signs", 6, 99)):
        m = (signs_n >= lo) & (signs_n <= hi)
        bins[lab] = dict(cluster_ratio(sp[:, 0] * m, sp[:, 1] * m, eps, boot=boot), sentences=int(m.sum()))
    out["signed_recall_by_signs"] = bins
    tq = [x["timing"]["tempo"] for x in res]
    tb = {}
    for lab, lo, hi in (("tempo < 0.5", 0, .5), ("0.5-0.75", .5, .75), ("0.75-1.0", .75, 1.), ("1.0+", 1., 99)):
        m = np.array([t is not None and lo <= t < hi for t in tq])
        tb[lab] = dict(cluster_ratio(sp[:, 0] * m, sp[:, 1] * m, eps, boot=boot), sentences=int(m.sum()))
    out["signed_recall_by_tempo"] = tb
    sg = np.array([x["spot_gap"] if x["spot_gap"] is not None else np.nan for x in res])
    out["spotting_gap"] = dict(percentiles=[round(float(v), 3) for v in np.nanpercentile(sg, [10, 25, 50, 75, 90])],
                               above_zero=round(float(np.nanmean(sg > 0)), 4), no_label_words=int(np.isnan(sg).sum()))
    # likelihood view per main reason: v1's per-token log-likelihood of the caption under the signing minus under the duration-matched
    # blank (margin) and minus another caption under the same signing (specific), sentence means over the 8 draws
    margin = np.array([np.mean(np.subtract(r["own"], r["blank_own"])) for r in rows])
    specific = np.array([np.mean(np.subtract(r["own"], r["deranged"])) for r in rows])
    by = {}
    for c in ("carried", *SENTENCE_CLASSES):
        m = np.array([x["cls"] == c for x in res])
        if m.sum() >= 5:
            by[c] = dict(sentences=int(m.sum()), margin=cluster_ratio(margin * m, m.astype(float), eps, boot=boot),
                         specific=cluster_ratio(specific * m, m.astype(float), eps, boot=boot))
    out["likelihood_by_class"] = by
    zero = np.array([x["recall"] == 0 for x in res])
    out["zero_recall_positive_margin"] = dict(zero_recall=int(zero.sum()), with_positive_margin=int((zero & (margin > 0)).sum()),
                                              with_positive_specific=int((zero & (specific > 0)).sum()))
    oa = [v for r in rows for v in order_agreement(r)]
    out["order_agreement"] = dict(draws_with_two=len(oa), mean=round(float(np.mean(oa)), 4) if oa else None)
    # (g1) cross-cut: missed events whose word the reader never writes, by cause
    gapc = collections.Counter()
    allc = collections.Counter()
    for r, x in zip(rows, res):
        for u in r["units"]:
            gap = not (set(u["keys"]) & reader_vocab)
            for d in range(len(DRAWS)):
                c = unit_cause(u, d, reader_gap=gap, timing=x["timing"]["flagged"], spot_gap=x["spot_gap"])
                if c:
                    allc[c[0]] += 1
                    gapc[c[0]] += gap
    out["reader_gap_by_cause"] = {c: dict(events=allc[c], unwritable=gapc[c], share=round(gapc[c] / allc[c], 4) if allc[c] else None)
                                  for c in CAUSES if c != "g"}
    names = [u for r in rows for u in r["units"] if u["cls"] == "name"]
    out["names"] = dict(units=len(names), signed=sum(u["signed"] for u in names),
                        unwritable=sum(not (set(u["keys"]) & reader_vocab) for u in names),
                        recall=round(sum(sum(u["hits"]) for u in names) / (len(names) * len(DRAWS)), 4) if names else None)
    # top missing words, overall and per cause --------------------------------------------------------------------------------
    per = collections.defaultdict(collections.Counter)
    sent = collections.defaultdict(lambda: collections.defaultdict(set))
    lever_ev = {c: collections.Counter() for c in (*CAUSES, "g1", "names")}
    for i, (r, x) in enumerate(zip(rows, res)):
        for u in r["units"]:
            gap = not (set(u["keys"]) & reader_vocab)
            for d in range(len(DRAWS)):
                c = unit_cause(u, d, reader_gap=gap, timing=x["timing"]["flagged"], spot_gap=x["spot_gap"])
                if not c:
                    continue
                w = word_of(u)
                for key in ("all", c[0], c):
                    per[key][w] += 1
                    sent[key][w].add(i)
                for name, forms in levers.items():
                    if (in_dm(u, forms) if name == "dailymoth_train_5" else in_list(u, forms)):
                        lever_ev[c[0]][name] += 1
                        if name == "dailymoth_train_5" and c == "g1":
                            lever_ev["g1"]["dm"] += 1
                        if name == "dailymoth_train_5" and u["cls"] == "name":
                            lever_ev["names"]["dm"] += 1
                if c == "g1":
                    lever_ev["g1"]["_all"] += 1
                if u["cls"] == "name":
                    lever_ev["names"]["_all"] += 1
                lever_ev[c[0]]["_all"] += 1
    def top(key):
        return [dict(word=w, missed_draws=v, sentences=len(sent[key][w]), sign=entry_of(rows, sent[key][w], w))
                for w, v in per[key].most_common(TOP_WORDS)]
    out["top_missing"] = {k: top(k) for k in ["all", *CAUSES, "c1", "c2", "g1", "g2"] if per[k]}
    out["distinct_missing_words"] = len(per["all"])
    out["dailymoth_train"] = dict(g1_share=round(lever_ev["g1"]["dm"] / lever_ev["g1"]["_all"], 4) if lever_ev["g1"]["_all"] else None,
                                  names_share=round(lever_ev["names"]["dm"] / lever_ev["names"]["_all"], 4) if lever_ev["names"]["_all"] else None)
    out["levers"] = {c: {name: dict(events=lever_ev[c][name], share=round(lever_ev[c][name] / lever_ev[c]["_all"], 4) if lever_ev[c]["_all"] else None)
                         for name in levers} | {"events": lever_ev[c]["_all"]} for c in CAUSES}
    # what-ifs (arithmetic on today's rates, not predictions)
    r_s = out["signed_recall"]["value"]
    T = float(tot.sum())
    def gain(events):
        return round(events * r_s / T, 4)
    wa = collections.Counter()
    for r, x in zip(rows, res):
        for u in r["units"]:
            if u["signed"] or u["cls"] in ("name", "number") or not (set(u["keys"]) & reader_vocab):
                continue
            for d in range(len(DRAWS)):
                if not u["hits"][d]:
                    wa["_all"] += 1
                    for name, forms in levers.items():
                        wa[name] += in_dm(u, forms) if name == "dailymoth_train_5" else in_list(u, forms)
    out["what_if"] = dict(signed_rate=r_s, unit_draws=int(T), note="(a) events v1 can write only, read back at today's signed rate",
                          all_a_signed=gain(wa["_all"]), a_in_popsign_v1=gain(wa["popsign_v1_250"]),
                          a_in_popsign_v2_1=gain(wa["popsign_v2_1_562"]), a_in_commissioned_p1=gain(wa["commissioned_p1"]),
                          a_in_commissioned_p1_p2=gain(wa["commissioned_p1_p2"]), a_in_dailymoth_train=gain(wa["dailymoth_train_5"]),
                          signed_rate_doubled=round(float(shits.sum()) / T, 4))
    # stability: classes from draws 221-224 against 225-228
    h1 = [classify(r, reader_vocab, (0, 1, 2, 3))["cls"] for r in rows]
    h2 = [classify(r, reader_vocab, (4, 5, 6, 7))["cls"] for r in rows]
    out["half_agreement"] = round(sum(a == b for a, b in zip(h1, h2)) / n, 4)
    out["half_shares"] = {c: [round(h1.count(c) / n, 4), round(h2.count(c) / n, 4)] for c in classes}
    per_sentence = []
    for r, x in zip(rows, res):
        miss = []
        for u in r["units"]:
            gap = not (set(u["keys"]) & reader_vocab)
            cs = [unit_cause(u, d, reader_gap=gap, timing=x["timing"]["flagged"], spot_gap=x["spot_gap"]) for d in range(len(DRAWS))]
            miss.append(dict(word=u["token"], cls=u["cls"], status=u["status"], entry=u["entry"], recovered=sum(u["hits"]),
                             causes=dict(collections.Counter(c for c in cs if c))))
        per_sentence.append(dict(id=r["id"], episode=r["episode"], text=r["text"], words=r["words"], hypotheses=r["hypotheses"],
                                 cls=x["cls"], present=x["present"], events=x["events"], sub=x["sub"], recall=x["recall"],
                                 coverage=x["coverage"], signed_recall=x["signed_recall"], timing=x["timing"], spot_gap=x["spot_gap"],
                                 critical=x["critical"], units=miss))
    return out, per_sentence


def entry_of(rows, idx, w) -> str | None:
    """The sign entry most often used for missed word ``w`` (None: dropped)."""
    c = collections.Counter(u["entry"] for i in idx for u in rows[i]["units"] if word_of(u) == w)
    return c.most_common(1)[0][0] if c else None


def pct(x: dict | None, key: str = "share") -> str:
    if x is None:
        return "n/a"
    v = x.get(key, x.get("value"))
    lo, hi = x["ci95"]
    return f"{100 * v:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]"


def markdown(summary: dict, meta: dict) -> str:
    S = summary
    L = []
    w = L.append
    w("# Per-sentence failure taxonomy: RC0 v5 (R+P+L) on the development set dm70-fresh-v1-dev")
    w("")
    w(f"**{NOT_DECIDED}.** Generated by `scripts/failure_taxonomy_dev.py report` from the stored stage-A outputs of the declared left-margin "
      f"freeze read (R2 `round20/wrist-freeze-read/stage-a/`, rule `{DECLARED_RULE_SHA[:12]}`, declared {meta['declared_utc']}, verdict "
      f"`{meta['verdict_sha256'][:12]}`: {meta['verdict_choice']}), form **R+P+L** only, draws 221-228; code digest `{meta['code_sha256'][:12]}`. "
      "Stage-B (test) outputs, the fresh test set, FLEURS, C20, the rater draw and How2Sign c00/test were not opened (the guard refuses "
      "them; every key opened is listed in the JSON). No instrument was run.")
    w("")
    w(f"Set: {S['sentences']} DailyMoth captions, {S['episodes']} episodes, {S['units']} content words (nouns, verbs, adjectives, adverbs, numbers, "
      "names, other). Intervals: episode-cluster bootstrap, 95% percentile, "
      f"{BOOT:,} resamples; the 8 draws are pooled inside each sentence. Percentages throughout.")
    w("")
    w("## Headline")
    w("")
    mr = S["main_reason"]
    w(f"- Content-word recall {pct(S['content_recall'])}: the plan signs {pct(S['coverage'])} of content words, v1 writes back "
      f"{pct(S['signed_recall'])} of signed ones and {pct(S['unsigned_recall'])} of unsigned ones. Only {mr['carried']['n']} of {S['sentences']} "
      f"sentences have half their content words come back (`carried`, {pct(mr['carried'])}).")
    order = sorted(SENTENCE_CLASSES, key=lambda c: -mr[c]["share"])
    w("- **Main reason per sentence** (share of all sentences): " + "; ".join(f"({c}) {CAUSE_NAMES[c]} {pct(mr[c])}" for c in order) + ".")
    es = S["event_share"]
    w("- **Share of all missed content** (unit-draw events plus lost negations and questions, "
      f"{S['missed_events']:,} events): " + "; ".join(f"({c}) {pct(es[c], 'value')}" for c in sorted(CAUSES, key=lambda c: -es[c]['value'])) + ".")
    sub = S["sub_share"]
    w(f"- (c) is mostly **c2**: {pct(sub.get('c2'), 'value')} of missed content sits in sentences whose signs the isolated-sign recogniser "
      f"spots above its mismatched control, against {pct(sub.get('c1'), 'value')} where it does not (c1). The signs are mostly there and "
      "recognisable one by one to an isolated-sign recogniser (partly selected for: each sign is the best of 16 by its sibling v3d); "
      "the sentence reader does not write them.")
    t = S["timing"]
    w(f"- Timing (d) has no support in these outputs: signed words come back at {pct(t['recall_flagged'], 'value')} in timing-flagged "
      f"sentences and {pct(t['recall_unflagged'], 'value')} elsewhere. Recall rises with the number of signs in the sentence instead "
      f"(1 sign {pct(S['signed_recall_by_signs']['1 sign'], 'value')}, 6+ signs {pct(S['signed_recall_by_signs']['6+ signs'], 'value')}).")
    nm = S["names"]
    w(f"- Names: {nm['units']} of {S['units']} content words ({100 * nm['units'] / S['units']:.1f}%) are names; {nm['signed']} are signed; "
      f"{nm['unwritable']} ({100 * nm['unwritable'] / nm['units']:.1f}%) are words v1 never writes; recall {100 * nm['recall']:.1f}%.")
    wi = S["what_if"]
    w(f"- Arithmetic on today's read-back rate ({100 * wi['signed_rate']:.1f}% of signed words), counting only (a) words v1 can write: signing "
      f"all of them would add {100 * wi['all_a_signed']:.1f} points of content recall; the PopSign v1 (250) words among them "
      f"{100 * wi['a_in_popsign_v1']:.2f}; PopSign v2.1 {100 * wi['a_in_popsign_v2_1']:.2f}; commissioned P1 {100 * wi['a_in_commissioned_p1']:.2f}; "
      f"P1 + P2 {100 * wi['a_in_commissioned_p1_p2']:.2f}; words in at least {DM_MIN_CAPTIONS} training-safe DailyMoth train captions "
      f"{100 * wi['a_in_dailymoth_train']:.2f}. Doubling the read-back rate of words already signed would add {100 * wi['signed_rate_doubled']:.1f}.")
    w("")
    w("## What this says to fix next (report only)")
    w("")
    rg = S["reader_gap_by_cause"]
    lv = S["levers"]
    w(f"1. **Read-back of signs already planned is the largest single loss.** (c) holds {pct(es['c'], 'value')} of missed content and "
      f"doubling today's read-back rate is worth {100 * wi['signed_rate_doubled']:.1f} points of content recall, against {100 * wi['all_a_signed']:.1f} "
      "for signing every missing word v1 can write. Context helps (more signs per sentence, more read back); timing does not show.")
    w(f"2. **Vocabulary breadth (a) is second, and its source is news data, not PopSign.** PopSign v1 holds {100 * lv['a']['popsign_v1_250']['share']:.1f}% "
      f"of (a) events; training-safe DailyMoth train captions hold {100 * lv['a']['dailymoth_train_5']['share']:.1f}%; the commissioned P1 list "
      f"{100 * lv['a']['commissioned_p1']['share']:.1f}%.")
    w(f"3. **Names and numbers (f) are as large as (a)**, but {100 * rg['f']['share']:.0f}% of those missed events, and {100 * rg['a']['share']:.0f}% "
      "of (a)'s, are words v1 never writes: for those words, fingerspelling or new entries would not show on v1. A news-capable reader is needed before "
      "those levers can be measured.")
    w(f"4. **Small on this measure:** wrong concept mappings (b) {pct(es['b'], 'value')}, negation and question loss "
      f"{pct(sub.get('f_negation'), 'value')} and {pct(sub.get('f_question'), 'value')}, grammar (e) one sentence (words rarely arrive, and when "
      f"two do, v1 keeps the caption's order in {100 * (S['order_agreement']['mean'] or 0):.0f}% of pairs).")
    w("")
    w("## 1. Classes")
    w("")
    w("| Class | Main reason (sentences) | n | Main reason among failing | Present (≥25% of a sentence's misses) | Share of missed content |")
    w("|---|---:|---:|---:|---:|---:|")
    for c in SENTENCE_CLASSES:
        es_c = pct(es[c], "value") if c in es else "n/a (sentence-level)"
        w(f"| ({c}) {CAUSE_NAMES[c]} | {pct(mr[c])} | {mr[c]['n']} | {pct(S['main_reason_among_failing'][c], 'value')} | "
          f"{pct(S['present'][c])} | {es_c} |")
    w(f"| carried (≥{int(100 * CARRIED)}% content recall) | {pct(mr['carried'])} | {mr['carried']['n']} | | | |")
    w(f"| no content words | {pct(mr['no_content'])} | {mr['no_content']['n']} | | | |")
    w("")
    w("Sub-causes (share of missed content):")
    w("")
    w("| Sub-cause | Events | Share |")
    w("|---|---:|---:|")
    labels = {"a": "(a) not signed", "b": "(b) substituted entry, neither word nor entry read", "c1": "(c1) signed; sentence's signs not spotted above control",
              "c2": "(c2) signed; recogniser spots the sentence's signs, reader does not write them", "d": "(d) signed; timing flagged",
              "f": "(f) name or number not read", "f_negation": "(f) negation lost in the output", "f_question": "(f) question lost in the output",
              "g1": "(g1) signed; v1 never writes the word", "g2": "(g2) substituted entry; v1 writes the entry's word"}
    for k in ("a", "b", "c1", "c2", "d", "f", "f_negation", "f_question", "g1", "g2"):
        if k in S["sub_events"]:
            w(f"| {labels[k]} | {S['sub_events'][k]:,} | {pct(sub[k], 'value')} |")
    w("")
    w("## 2. Evidence behind each class")
    w("")
    w(f"- **(d) timing.** Flagged sentences: {pct(t['flagged'])} (tempo below {TEMPO_LOW} or squeeze below {SQUEEZE_LOW}; "
      f"{t['squeeze_below']} squeezed). Tempo percentiles 10/25/50/75/90: {t['tempo_percentiles']}. Read-back of signed words "
      "(exact or inflection, not names or numbers) by tempo:")
    w("")
    w("| Tempo (time per sign / real time per content word) | Sentences | Signed read-back |")
    w("|---|---:|---:|")
    for k, v in S["signed_recall_by_tempo"].items():
        w(f"| {k} | {v['sentences']} | {pct(v, 'value')} |")
    w("")
    w("  By number of signs in the sentence (context):")
    w("")
    w("| Signs | Sentences | Signed read-back |")
    w("|---|---:|---:|")
    for k, v in S["signed_recall_by_signs"].items():
        w(f"| {k} | {v['sentences']} | {pct(v, 'value')} |")
    w("")
    g = S["spotting_gap"]
    w(f"- **(c) spotting.** Stored recogniser-v2 spotting recall minus its mismatched control, per sentence (mean of 8 draws): "
      f"percentiles 10/25/50/75/90 {g['percentiles']}; above zero in {100 * g['above_zero']:.1f}% of sentences; {g['no_label_words']} "
      "sentences have no recogniser-label word (no spotting value: c1). Spotting is stored per sentence, not per word, so c1/c2 is a "
      "sentence-level split.")
    oa = S["order_agreement"]
    w(f"- **(e) grammar / structure.** Draws with at least two recovered content words: {oa['draws_with_two']}; v1 writes them in the "
      f"caption's order in {100 * (oa['mean'] or 0):.1f}% of pairs. Words rarely arrive at all, so structure cannot yet be the main "
      "loss on this measure; a word-level measure is also blind to role, tense and agreement errors.")
    w("- **(g) evaluator artefact.** No real signing of these captions has been read (real DailyMoth reads exist only in stage B, not "
      "opened), so (g) uses two proxies: g1, the word is in neither v1's How2Sign fine-tuning captions "
      f"({meta['train_records']:,} train records, {meta['train_keys']:,} keys) nor any of the stored outputs ({meta['output_keys']:,} keys); "
      "g2, the output writes the substituted sign's own word. Share of each cause's missed events that are words v1 never writes:")
    w("")
    w("| Cause | Missed events | Words v1 never writes | Share |")
    w("|---|---:|---:|---:|")
    for c, v in S["reader_gap_by_cause"].items():
        w(f"| ({c}) {CAUSE_NAMES[c]} | {v['events']:,} | {v['unwritable']:,} | {100 * (v['share'] or 0):.1f}% |")
    w("")
    w("- **Likelihood view.** v1's per-token log-likelihood of the caption under the signing minus under the duration-matched blank "
      "(margin, nats) and minus another caption under the same signing (specific), by main reason:")
    w("")
    w("| Main reason | Sentences | Margin over blank | Sentence-specific |")
    w("|---|---:|---:|---:|")
    for c, v in S["likelihood_by_class"].items():
        lab = CAUSE_NAMES.get(c, c)
        w(f"| {lab} | {v['sentences']} | {v['margin']['value']:+.3f} [{v['margin']['ci95'][0]:+.3f}, {v['margin']['ci95'][1]:+.3f}] | "
          f"{v['specific']['value']:+.3f} [{v['specific']['ci95'][0]:+.3f}, {v['specific']['ci95'][1]:+.3f}] |")
    z = S["zero_recall_positive_margin"]
    w("")
    w(f"  Of {z['zero_recall']} sentences where no content word comes back in any draw, {z['with_positive_margin']} "
      f"({100 * z['with_positive_margin'] / z['zero_recall']:.0f}%) have a positive margin over blank and {z['with_positive_specific']} "
      f"({100 * z['with_positive_specific'] / z['zero_recall']:.0f}%) a positive sentence-specific margin, about the half that unrelated "
      "signing gives for the latter: for these sentences the likelihood holds little of the content the decoded English misses. Of the large "
      "classes, sentences whose main reason is (c) carry the largest sentence-specific margin: their signs move v1's likelihood towards the caption, yet the "
      "decoded English does not contain the words.")
    w("")
    w(f"- **Stability.** Classes from draws 221-224 and from 225-228 agree on {100 * S['half_agreement']:.1f}% of sentences.")
    w("")
    w("## 3. Top missing words")
    w("")
    w(f"{S['distinct_missing_words']:,} distinct words are missed at least once. Counts are missed (word, draw) events; sentences in brackets; "
      "the sign the plan uses after the arrow (none: dropped).")
    w("")
    for k, title in (("all", "All causes"), ("a", "(a) vocabulary miss"), ("f", "(f) names and numbers"), ("c2", "(c2) signed, spotted, not written"),
                     ("c1", "(c1) signed, not spotted"), ("b", "(b) substituted entry not read"), ("g1", "(g1) words v1 never writes"),
                     ("d", "(d) timing-flagged")):
        if k not in S["top_missing"]:
            continue
        items = S["top_missing"][k]
        w(f"- **{title}:** " + ", ".join(f"{x['word']}{' → ' + x['sign'] if x['sign'] and x['sign'] != x['word'] else ''} {x['missed_draws']} ({x['sentences']})"
                                         for x in items) + ".")
    w("")
    w("## 4. What the planned levers would address")
    w("")
    w("Share of each cause's missed events whose word (token or lemma) is on each list. PopSign v1 is the 250-sign vocabulary of the "
      "Kaggle asl-signs set; PopSign v2.1 the 562 glosses in `data/lexical_lists/`; P1 / P2 the commissioned-recording list "
      "(`reports/research/commissioned_sign_list.csv`); DailyMoth train the words of at least "
      f"{DM_MIN_CAPTIONS} captions of the 20,491 training-safe train clips (35.6 h, owner-approved A1; `signtranslator/data/dailymoth.py`).")
    w("")
    names = ("popsign_v1_250", "popsign_v2_1_562", "commissioned_p1", "commissioned_p1_p2", "dailymoth_train_5")
    w(f"| Cause | Missed events | PopSign v1 (250) | PopSign v2.1 (562) | Commissioned P1 | P1 + P2 | DailyMoth train (≥{DM_MIN_CAPTIONS} captions) |")
    w("|---|---:|---:|---:|---:|---:|---:|")
    for c in CAUSES:
        v = S["levers"][c]
        w(f"| ({c}) {CAUSE_NAMES[c]} | {v['events']:,} | " + " | ".join(f"{100 * (v[nm_]['share'] or 0):.1f}%" for nm_ in names) + " |")
    w("")
    w("| Lever (status) | Classes it acts on | What these outputs say |")
    w("|---|---|---|")
    lv = S["levers"]
    w(f"| PopSign v1 250 signs (mirrored, held) | (a) new entries; (c) more signers for held entries | {100 * lv['a']['popsign_v1_250']['share']:.1f}% of (a) and "
      f"{100 * lv['c']['popsign_v1_250']['share']:.1f}% of (c) events are PopSign v1 words: children's vocabulary, little news vocabulary. "
      f"At today's read-back rate the (a) part is worth {100 * wi['a_in_popsign_v1']:.2f} points of content recall. |")
    w(f"| PopSign v2.1 562 glosses (listing) | (a), (c) | {100 * lv['a']['popsign_v2_1_562']['share']:.1f}% of (a), {100 * lv['c']['popsign_v2_1_562']['share']:.1f}% of (c). |")
    w(f"| Commissioned recordings P1 / P1+P2 (plan, awaiting go) | (a), (c), (b) | {100 * lv['a']['commissioned_p1']['share']:.1f}% / "
      f"{100 * lv['a']['commissioned_p1_p2']['share']:.1f}% of (a); {100 * lv['b']['commissioned_p1_p2']['share']:.1f}% of (b) (an exact sign "
      "would replace the substitution). |")
    w(f"| Fingerspelling of names (L1 grader in progress; spelling off in RC0) | (f) names | names are {100 * nm['units'] / S['units']:.1f}% of content "
      f"words and {100 * nm['unwritable'] / nm['units']:.0f}% of them are words v1 never writes: a fingerspelled name would not show on v1 for most. |")
    w("| Meaning trace / guard (numbers, negation, questions) | (f) | see sub-causes: lost negations and questions are counted per draw. |")
    w("| Word bank, continuous exemplars and context durations (Track 2) | (c), (d) | (c2) dominates: isolated signs are recognisable but the "
      "reader does not write them; continuous forms and joins are the in-architecture lever on that. (d) has no support. |")
    w("| Left-margin freeze FL0.1, avatar v2 hands | (c1) motion quality | (c1) is a small share; these change motion naturalness, not the "
      "main miss. |")
    dmt = S["dailymoth_train"]
    w(f"| DailyMoth train continuous signing (A1, approved; word bank / generator data) | (a), (c), (b) | {100 * lv['a']['dailymoth_train_5']['share']:.1f}% of (a), "
      f"{100 * lv['c']['dailymoth_train_5']['share']:.1f}% of (c) and {100 * lv['b']['dailymoth_train_5']['share']:.1f}% of (b) events are words with "
      f"at least {DM_MIN_CAPTIONS} training-safe captions: the in-domain source for news vocabulary. |")
    w(f"| A news-domain reader (v1 or the parent fine-tuned on DailyMoth train; a U1-style neutral reader) | (g1), part of (c2), (f) names | "
      f"the (g1) words and {100 * nm['unwritable'] / nm['units']:.0f}% of names cannot be written by v1 whatever is signed; "
      f"{100 * (dmt['g1_share'] or 0):.0f}% of (g1) events and {100 * (dmt['names_share'] or 0):.0f}% of name events are words of at least "
      f"{DM_MIN_CAPTIONS} DailyMoth train captions. |")
    w("")
    w("## 5. Method")
    w("")
    w(__doc__.split("**Units.**", 1)[1].split("    python scripts", 1)[0].strip().replace("\n\n", "\n\n"))
    w("")
    w("Caveats: a word-level measure (content-word recall) cannot see roles, tense or agreement; v1 is a How2Sign-tuned reader read "
      "on news; spotting is stored per sentence, not per word; each sign's sample is the best of 16 by the pipeline recogniser v3d, a "
      "sibling of the spotting recogniser v2, so spotting above control is partly selected for and says the signs resemble their citation "
      "forms, not that a person reads them; real signing of these captions is not read, so (g) is a proxy; (d) is rule-assigned and "
      "unsupported by the read-back figures (section 2): read it as (c); the per-sentence rows (caption text) are kept out of the "
      "repository.")
    w("")
    return "\n".join(L)


def run_report(args) -> int:
    cache = Path(args.cache_dir)
    rows = json.loads((cache / "rows.json").read_text())
    train = json.loads((cache / "reader_train_keys.json").read_text())
    outk = json.loads((cache / "reader_output_keys.json").read_text())
    reader_vocab = frozenset(train["keys"]) | frozenset(outk)
    levers = lever_lists(cache)
    summary, per_sentence = summarise(rows, reader_vocab, levers)
    opened = json.loads((cache / "opened.json").read_text())
    verdict_raw = (cache / "verdict.json").read_bytes()
    verdict = json.loads(verdict_raw)
    meta = dict(declared_utc=verdict.get("declared_utc"), verdict_sha256=hashlib.sha256(verdict_raw).hexdigest(),
                verdict_choice=verdict.get("choice"), code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                train_records=train["records"], train_keys=len(train["keys"]), output_keys=len(outk),
                inputs_sha256=opened["sha256"], opened=opened["opened"], lever_sizes={k: len(v) for k, v in levers.items()},
                constants=dict(CARRIED=CARRIED, E_COVERAGE=E_COVERAGE, E_SIGNED_RECALL=E_SIGNED_RECALL, TEMPO_LOW=TEMPO_LOW,
                               SQUEEZE_LOW=SQUEEZE_LOW, PRESENT=PRESENT, BOOT=BOOT))
    payload = dict(kind="failure-taxonomy-dev", note=NOT_DECIDED, meta=meta, summary=summary)
    Path(args.output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output_file).write_text(json.dumps(payload, indent=1) + "\n")
    Path(args.report_file).write_text(markdown(summary, meta))
    if args.rows_file:
        rf = Path(args.rows_file).resolve()
        if ROOT.resolve() in rf.parents:
            raise SystemExit("the per-sentence rows hold caption text: write them outside the repository")
        rf.write_text(json.dumps(per_sentence, indent=1))
    print(json.dumps({k: summary[k] for k in ("content_recall", "main_reason", "event_share")}, indent=1))
    return 0


# ---- main -----------------------------------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "build", "report"):
        q = sub.add_parser(name)
        q.add_argument("--cache-dir", required=True)
        q.add_argument("--store", default="r2")
        if name == "report":
            q.add_argument("--output-file", required=True)
            q.add_argument("--report-file", required=True)
            q.add_argument("--rows-file", help="per-sentence classified rows (caption text): a path outside the repository")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return {"fetch": run_fetch, "build": run_build, "report": run_report}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
