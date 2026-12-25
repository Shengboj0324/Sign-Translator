"""Modality read (rule DRAFT: ``reports/modality_read_rule.md``): may the modality option join the RC0 candidate as candidate_v2? On
fresh sentences no instrument has read, does candidate_v1's form plus the modality mapping (``expanded_selection(..., modality=True)``, fix
targets = the union of vocabulary gates v1 and v2) keep instrument v1's likelihood margin over blank at predicted timing non-inferior
(margin 0.015 nats) and every guard, while signing modals the official form drops? Eval only: nothing trains; the only generation is the
word caches of entries the stacked read's caches lack (the official recipe).

**The rule is ``reports/modality_read_rule.md``.** A declared read refuses to start unless that file exists, does not read as a draft or as
not yet declared in its first 4,000 bytes, and its SHA-256 is the one the job is given (``MR_DECLARED``). This code computes the rule's
conditions and changes none of them.

**Arms** (``ARMS``; both composed by the stacked read's engine, ``stacked_read.compose_one``, at predicted timing on the official base):
- ``A``: candidate_v1's form (``configs/rc0/candidate_v1.json``, pinned by its canonical SHA-256): the official form, the finger filter E
  (5 Hz, 4th order) and the vocabulary options of gate v1 (contractions and digits on gate v1's G1 targets, the 17 admitted entries, no
  spelling);
- ``A+M``: the same with ``modality=True`` and the fix targets of ``vocab_gate_v2.union_gates`` (v1's targets plus MUST).
The NMM layer and the meaning guard are off in both arms, as in the stacked read (no instrument reads the NMM layer's brows and head as
such; the guard changes no state).

**Sentences** (``sentence-set``): OpenASL v1.0 English captions (``OPENASL``), outside YouTube-ASL's videos and every text any instrument or
the generator read or trained on (``EXCLUDED``: r10, r14b, r19, ASL STEM Wiki, the G4 manifest, FLORES dev and devtest, D20, C20, the rater
draw, the stacked read's 359; the reserve and the 1,000 are How2Sign val records of r10), 3-40 tokens, and **only sentences where the two
arms' word plans differ** (text only); at most 2 per video, in a hashed order, the first ``SET_SENTENCES``. Elsewhere the arms are
identical by construction, so that share is reported (``counts``), not read.

**Draws**: the stacked read's 201-232 (``DRAWS``). Each draw's cache is the stacked read's stored cache of that draw (pinned in the plan)
plus this read's cache of the entries it lacks (``round20_word_cache.py run --entries-file --draw K``, the same recipe and seeds). Two pods
(``PODS``).

**Two more forms per draw**: the official form O (the cumulative check: A+M against O at -0.03 nats, required) and the sham A+R (A+M
with each added modal sign replaced by a frequency-matched random non-modal sign from the same caches; report only).

**Verdict**: units are the 32 draws and the set's 403 videos; one two-way bootstrap (W5's, with videos for sentences) decides the
primary, the cumulative check and every guard. Report only: the sham, A against O, and the modal items each arm signs per the meaning
trace (``modal_recovery``).

    python scripts/modality_read.py sentence-set --output-file F
    python scripts/modality_read.py dry-run                                      real R2, read-only: counts only
    python scripts/modality_read.py inputs --expect-gpu NVIDIA_L40S --set-file W/set.json [--upload-set]
    python scripts/modality_read.py entries --output-file W/entries.json --extra-file W/extra.json [--smoke] [--store-key K --extra-key K2]
    python scripts/modality_read.py plan --output-file W/plan.json [--smoke] [--store-key K]
    python scripts/modality_read.py preflight --declared-sha SHA --prefix D --pod 0 --out-dir W/out --todo-file W/todo.txt
    python scripts/modality_read.py start --prefix D --run <UTC>p0 --out-dir W/out
    python scripts/modality_read.py run-draw --draw K --plan P --entries E --extra-cache-key K --extra-cache-sha256 S --output-dir W/out/draw<K>
    python scripts/modality_read.py control --draw K --plan P --entries E --dir W/out/draw<K> --output-file W/out/draw<K>/control.json
    python scripts/modality_read.py verdict --declared-sha SHA --prefix D --output-file W/verdict/verdict.json
    python scripts/modality_read.py power --output-file F                        the planning model's simulated level and power
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import stacked_read as S  # noqa: E402
import vocab_gate as G  # noqa: E402
import vocab_gate_v2 as G2  # noqa: E402

PROBE = "modality-read"
JOB_FILE = "runpod/fleet/modality_read.sh"
RULE = ROOT / "reports" / "modality_read_rule.md"
CANDIDATE_FILE = "configs/rc0/candidate_v1.json"
EXTRA_FILES = (JOB_FILE, "reports/modality_read_rule.md", CANDIDATE_FILE)
O = G.O
R20 = f"{O}/round20"
PREFIX = f"{R20}/modality-read"
# ---- the sentence source and every excluded text ------------------------------------------------------------------------------
OPENASL = ("acquisition/2026-10-30-v1/openasl-v1/openasl-v1.0.tsv", "e7e1559bcef5ac77d2c14c2ccfc9db54516768e296235f266b3f4f96de459a40")
YOUTUBE_ASL_IDS = (f"{O}/youtube_asl_video_ids.txt", "ca5622737279afc33b1f9ddfa585b5e8bd284f1be458c461e10887b03e519191")
R19 = (f"{O}/round19-mixed-v1/manifest.json", "99508be68ce97d9696d74691718e852da82133bc3b8f12da3905af414ea0b6af")
STEM = ("acquisition/2026-10-30-v1/asl-stem-wiki/asl-stem-wiki-v1/manifest.json", "f2571d8dd65985042f80dc57a938f9e1e206812eca03d6cce66324a022d78dc1")
FLORES_DEVTEST = ("acquisition/2026-10-30-v1/2m-flores-asl/files/data/devtest/metadata.csv",
                  "c8f9ba9d3449ea620e7d99418b67a16007936e713d0a302e48ca4fa1ffc9b393")
C20 = (f"{R20}/c20.json", "24ac16f220139365af2bc7a62e7555ab88d13e9adb9b0a5f078c8b4107f72956")
STACKED_SET = (S.SET_KEY, S.SET_SHA)
#: name -> (pin, format). Every text of every one is excluded by its normalised text; each must yield at least one text.
#: The manifests hold every How2Sign record (D20, the rater draw, C20, the reserve, the 1,000 and the 300 are How2Sign val records of
#: r10), YouTube-ASL's captions (r14b, r19: the generator's and instrument v2's training text) and ASL STEM Wiki (instrument v2's).
EXCLUDED = {
    "r10": (G.R10, "json"), "r14b": (G.R14B, "json"), "r19": (R19, "json"), "stem": (STEM, "json"), "g4": (S.G4_MANIFEST, "json"),
    "flores-dev": (S.FLORES_DEV, "csv"), "flores-devtest": (FLORES_DEVTEST, "csv"), "d20": (G.D20, "json"), "c20": (C20, "json"),
    "rater-draw": (G.RATER_EXPORT, "json"), "stacked-set": (STACKED_SET, "json"),
}
#: manifests whose YouTube video ids are excluded whole (a video any project manifest holds)
VIDEO_MANIFESTS = ("r10", "r14b", "r19")
SET_NAME = "openasl-modal-unread"
SET_SALT = "modality-read"
SET_SENTENCES = 600
PER_VIDEO = 2
MIN_TOKENS, MAX_TOKENS = 3, 40
SET_KEY = f"{PREFIX}/inputs/fresh-set.json"
SET_SHA = "e1d6c3a85f8e8410d7644d7ff10b3eadd86dada05b936e22ce959565c96e3bf0"   # `sentence-set`, built 2026-12-23 from the pinned inputs
# ---- the candidate, the gates, the stacked read's caches -----------------------------------------------------------------------
CANDIDATE_SHA256 = "6a1dcc804e8a9166a6edeca289ff5e4d14861833a23947b829be796fe48a0554"   # rc_translate.CANDIDATE_CONFIG_SHA256
GATE_V1 = G2.V1_GATE
GATE_V2 = (G2.GATE_KEY, "d607ff8d572000b40988e6ac3bd65d4ebd25b771a66e6ec9201f7718d4d3f35b")
STACKED_ENTRIES = (f"{S.PREFIX}/inputs/entries.json", "1ddc043a2341bace3bd16c17b206fdd6a9f2094e8e2cc1cee8d4804bf44e661d")
ARMS = ("A", "A+M")                                  # the decision pair
FORMS = ("O", "A", "A+M", "A+R")                     # O: the official form (the cumulative check); A+R: the sham control (report only)
SHAM_NEAREST = 20                                    # a sham sign is drawn from the 20 entries nearest the modal sign's frequency
DRAWS = tuple(range(201, 233))
PODS = {p: DRAWS[p::2] for p in range(2)}
SMOKE_DRAW = 201                                    # the smoke reads How2Sign train sentences on draw 201's stacked cache plus its own
SMOKE_SENTENCES = 5
CACHE_N = 16
RECIPE_KEYS = ("mix_key", "mix_sha256", "checkpoint_key", "generator_mix_sha256", "recognizer_run", "guidance", "part_temperature",
               "no_decoder_gains", "draw")
# ---- the rule's constants (reports/modality_read_rule.md); changed only before the declaration ---------------------------------
NI_MARGIN = .015
CUM_MARGIN = .030                                    # candidate_v2 against the official form: the two levers' margins summed
SPECIFIC_MARGIN = .015
BLEU_MARGIN = .50
SPOT_FLOOR = -.02
ALPHA = .025
BOOT = 10000
LIKELIHOOD_TOLERANCE = 1e-3
KEPT_FOLDERS = ("smoke", "partial", "logs", "void", "started", "inputs", "caches", "draws")
DECLARED_LINE = S.DECLARED_LINE
NOT_DECIDED = "eval only: the declared rule's outcome, computed here; nothing trains"
VAL1000_CACHE = f"{R20}/phase-b/cache-w14b-gains-val1000-n16/index.json"   # candidate_v1's second cache (its index only: the dry run)
STACKED_CACHE = re.compile(rf"^{re.escape(S.PREFIX)}/caches/draw(\d+)/(index\.json|states/[^/]+)$")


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
        raise SystemExit("no declared rule: set MR_DECLARED to the SHA-256 of reports/modality_read_rule.md")
    return T.check_declared(sha, rule=rule)


# ---- the store: what this read may open ----------------------------------------------------------------------------------------

def allowed(key: str) -> bool:
    """Under round20/: this read's prefix, D20, C20 and the rater draw (texts only, for exclusion), the stacked read's inputs (its set and
    entry list) and its stored word caches (index and states, draws 201-232: word samples, no sentence), both gates and their void folders,
    and a10's stored D20 cache and shard (the engine's reproduction check). Nothing else under round20/: no stacked read draw, consensus,
    log or verdict, no reserve. FLORES devtest: its metadata only (its texts are excluded, never read by an instrument)."""
    if "reserve" in key.lower():
        return False
    if key.startswith("acquisition/2026-10-30-v1/2m-flores-asl/files/data/devtest/"):
        return key == FLORES_DEVTEST[0]
    if not key.startswith(f"{R20}/"):
        return True
    m = STACKED_CACHE.match(key)
    if m:
        return int(m.group(1)) in DRAWS
    exact = {G.D20[0], C20[0], G.RATER_EXPORT[0], S.SET_KEY, STACKED_ENTRIES[0], GATE_V1[0], GATE_V2[0], S.A10_SHARD[0], VAL1000_CACHE}
    prefixes = (f"{PREFIX}/", f"{G.PREFIX}/void/", f"{G2.PREFIX}/void/", S.A10_CACHE[0].rsplit("/", 1)[0] + "/")
    return key in exact or key.startswith(prefixes)


class Store:
    """The read's store: every read checked by ``allowed``; writes only under ``PREFIX``."""

    def __init__(self, store) -> None:
        self._store = store
        self.s3 = getattr(store, "s3", None)
        self.bucket = getattr(store, "bucket", None)

    def _check(self, key: str) -> None:
        if not allowed(key):
            raise SystemExit(f"{key}: outside what the modality read may open")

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
            raise SystemExit(f"{key}: the modality read writes only under {PREFIX}/")
        return self._store.put(key, payload)


def open_store(spec: str) -> Store:
    from train_text_to_motion import make_store
    return Store(make_store(spec))


# ---- the fresh sentences -----------------------------------------------------------------------------------------------------

_TEXT = re.compile(rb'"text":\s*"((?:[^"\\]|\\.)*)"')
_VIDEO = re.compile(rb'"video_id":\s*"([^"\\]+)"')


def json_texts(raw: bytes) -> set:
    """Every normalised ``"text"`` value of a JSON document (any depth: a superset of its records' texts, so exclusion errs wide)."""
    from round20_lib import text_key
    return {text_key(json.loads(b'"' + m + b'"')) for m in _TEXT.findall(raw)} - {""}


def csv_texts(raw: bytes) -> set:
    from round20_lib import text_key
    return {text_key(r["sentence"]) for r in S.flores_rows(raw)} - {""}


def video_ids(raw: bytes) -> set:
    return {m.decode() for m in _VIDEO.findall(raw)}


def openasl_rows(raw: bytes) -> list[dict]:
    import csv
    import io
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE))
    if not rows or {"vid", "yid", "raw-text", "split"} - set(rows[0]):
        raise SystemExit("not the OpenASL v1.0 TSV")
    return rows


def exclusions(store) -> tuple[dict, set]:
    """({name: normalised texts}, excluded video ids), each source pinned; one source in memory at a time."""
    texts, videos = {}, set(G.pinned(store, YOUTUBE_ASL_IDS).decode().split())
    for name, (pin, kind) in EXCLUDED.items():
        raw = G.pinned(store, pin)
        texts[name] = json_texts(raw) if kind == "json" else csv_texts(raw)
        if name in VIDEO_MANIFESTS:
            videos |= video_ids(raw)
        del raw
        if not texts[name]:
            raise SystemExit(f"{name}: no text read from {pin[0]}: the exclusion would be empty")
    return texts, videos


def arm_options(v1: dict, union: dict) -> dict:
    """{arm: ``expanded_selection`` options}: O is the official selection (None); A is candidate_v1's (gate v1's targets and admitted entries, no spelling); A+M adds the
    modality mapping on the union's targets."""
    a = dict(contractions=True, digits=True, fix_targets=frozenset(v1["fix_targets"]), extra_vocab=dict(v1["admitted"]) or None)
    return {"O": None, "A": a, "A+M": dict(a, fix_targets=frozenset(union["fix_targets"]), modality=True)}


def selection(text: str, r10: dict, options: dict) -> tuple[list, list, list]:
    """(rows, words, groups) of one sentence under one arm's options (round 15's stage-1 path)."""
    from round15_compose_eval import stage1_selection
    from signtranslator.generation.vocabulary_expansion import words_and_groups
    details, _ = stage1_selection([text], r10, options)
    words, groups = words_and_groups(details[0])
    return details[0], words, groups


def modal_tokens(text: str) -> set | None:
    """Token indices inside a modal span: the meaning trace's modality items and the mapping's lexical spans (gonna, going to, able to);
    None when the trace cannot tokenise the text (the mapping then maps nothing)."""
    from signtranslator.generation.vocabulary_expansion import lexical_modal_spans
    from signtranslator.planning import meaning_trace as mt
    try:
        items, _, toks = mt.extract_items(text)
    except ValueError:
        return None
    spans = [(it["lo"], it["hi"]) for it in items if it["type"] == "modality"] + [(s["lo"], s["hi"]) for s in lexical_modal_spans(toks)]
    return {t for lo, hi in spans for t in range(lo, hi + 1)}


def changed_tokens(rows_a, rows_m) -> set:
    """Token indices where the arms' kept rows differ: every token of a (span, entry) pair that one arm has and the other has not."""
    from collections import Counter
    from signtranslator.generation.vocabulary_expansion import KEPT_EXPANDED, _row_spans

    def pairs(rows):
        return Counter((span, r["entry"]) for span, r in zip(_row_spans(rows), rows) if r["kind"] in KEPT_EXPANDED)
    a, m = pairs(rows_a), pairs(rows_m)
    return {t for (lo, hi), _ in (a - m) + (m - a) for t in range(lo, hi + 1)}


def arm_record(text: str, r10: dict, options: dict) -> dict:
    """The official form's and both arms' words for one sentence, the tokens where A and A+M differ and the modal tokens (text only)."""
    out = {}
    rows = {}
    for arm in ("O",) + ARMS:
        rows[arm], words, groups = selection(text, r10, options[arm])
        out[arm] = dict(words=words, groups=groups)
    changed, modal = changed_tokens(rows["A"], rows["A+M"]), modal_tokens(text)
    return dict(arms=out, changed=sorted(changed), modal=None if modal is None else sorted(modal),
                differ=out["A"]["words"] != out["A+M"]["words"])


def sham_labels() -> frozenset:
    """Entries a sham sign is never drawn from: every modal label of the mapping, and NOT."""
    from signtranslator.generation.vocabulary_expansion import MODALITY_RULES
    return frozenset(x for labels, _ in MODALITY_RULES.values() for x in labels) | {"not"}


def sham_substitutions(records: list[dict], *, salt: str = SET_SALT) -> dict:
    """{sentence id: [[word index in A+M's words, modal sign, sham sign], ...]}: each sign A+M adds over A (the multiset difference) is
    replaced, at its own position, by an entry drawn uniformly (seeded per sentence and position) from the ``SHAM_NEAREST`` non-modal
    entries whose frequency among the set's A+M words is nearest the modal sign's (log scale; ties by name). Every sham sign is a word the
    set already signs, so the caches hold it."""
    from collections import Counter
    freq = Counter(w for r in records for w in r["arms"]["A+M"]["words"])
    pool = sorted(w for w in freq if w not in sham_labels())
    out = {}
    for r in records:
        added = Counter(r["arms"]["A+M"]["words"]) - Counter(r["arms"]["A"]["words"])
        subs = []
        for k, w in enumerate(r["arms"]["A+M"]["words"]):
            if added[w] <= 0:
                continue
            added[w] -= 1
            near = sorted(pool, key=lambda x: (abs(np.log(freq[x]) - np.log(freq[w])), x))[:SHAM_NEAREST]
            seed = int(hashlib.sha256(f"{salt}|sham|{r['id']}|{k}".encode()).hexdigest()[:16], 16)
            subs.append([k, w, near[int(np.random.default_rng(seed).integers(0, len(near)))]])
        out[r["id"]] = subs
    return out


def sham_words(words: list, subs: list) -> list:
    out = list(words)
    for k, label, sham in subs:
        if out[k] != label:
            raise SystemExit(f"word {k} is {out[k]!r}, not the modal sign {label!r}")
        out[k] = sham
    return out


def sham_rows(rows: list[dict], subs: list) -> list[dict]:
    """A+M's selection rows with each substituted kept row's entry replaced (kept row j signs word j: no spelling in either arm)."""
    from signtranslator.generation.vocabulary_expansion import KEPT_EXPANDED
    at = {k: sham for k, _, sham in subs}
    out, j = [], 0
    for r in rows:
        if r["kind"] in KEPT_EXPANDED:
            r = dict(r, entry=at[j], via="sham") if j in at else r
            j += 1
        out.append(r)
    return out


def by_modality(rec: dict) -> bool:
    """The arms' words differ, and only at tokens inside modal spans."""
    return bool(rec["differ"] and rec["changed"] and rec["modal"] is not None and set(rec["changed"]) <= set(rec["modal"]))


def eligible(rows: list[dict], texts: dict, videos: set, r10: dict, options: dict) -> tuple[list[dict], dict]:
    """(eligible rows with their arm records, in OpenASL order; counts). Dropped in order: a YouTube-ASL or project-manifest video, an empty
    text, a repeated text, any excluded text (counted per source), a length outside 3-40 tokens; then the sentence is kept only if the arms'
    words differ, and only inside modal spans (a difference elsewhere is counted, ``differ_outside_modal``, and the sentence left out)."""
    from round20_lib import text_key
    from signtranslator.generation.compositional import normalise
    from signtranslator.planning import meaning_trace as mt
    counts = dict(rows=len(rows), video_excluded=0, empty=0, duplicate=0, excluded_text=0, length=0, pool=0, arms_differ=0,
                  differ_outside_modal=0, modal_item_unchanged=0, no_modal_item=0, by_source={k: 0 for k in texts})
    seen, out = set(), []
    for r in rows:
        if r["yid"] in videos:
            counts["video_excluded"] += 1
            continue
        k = text_key(r["raw-text"])
        if not k:
            counts["empty"] += 1
            continue
        if k in seen:
            counts["duplicate"] += 1
            continue
        seen.add(k)
        hit = [n for n, v in texts.items() if k in v]
        if hit:
            counts["excluded_text"] += 1
            for n in hit:
                counts["by_source"][n] += 1
            continue
        if not MIN_TOKENS <= len(normalise(r["raw-text"])) <= MAX_TOKENS:
            counts["length"] += 1
            continue
        counts["pool"] += 1
        rec = arm_record(r["raw-text"], r10, options)
        if not rec["differ"]:
            items, _, _ = mt.extract_items(r["raw-text"])
            counts["modal_item_unchanged" if any(it["type"] == "modality" for it in items) else "no_modal_item"] += 1
            continue
        if not by_modality(rec):
            counts["differ_outside_modal"] += 1
            continue
        counts["arms_differ"] += 1
        out.append(dict(r, record=rec))
    counts["unchanged_share"] = round(1 - (counts["arms_differ"] + counts["differ_outside_modal"]) / counts["pool"], 4) if counts["pool"] else None
    return out, counts


def draw_set(rows: list[dict], n: int = SET_SENTENCES, per_video: int = PER_VIDEO) -> list[dict]:
    """The first ``n`` rows in the order of SHA-256(salt | OpenASL clip id), at most ``per_video`` per video."""
    from collections import Counter
    order = sorted(rows, key=lambda r: hashlib.sha256(f"{SET_SALT}|{r['vid']}".encode()).hexdigest())
    taken, out = Counter(), []
    for r in order:
        if taken[r["yid"]] >= per_video:
            continue
        taken[r["yid"]] += 1
        out.append(r)
        if len(out) == n:
            break
    if len(out) != n:
        raise SystemExit(f"{len(out)} eligible sentences under the per-video cap, not {n}")
    return out


def set_payload(chosen: list[dict], counts: dict) -> dict:
    from collections import Counter
    labels = Counter(w for r in chosen for w in r["record"]["arms"]["A+M"]["words"]) - Counter(
        w for r in chosen for w in r["record"]["arms"]["A"]["words"])
    return dict(kind=f"{PROBE}-sentence-set", set=SET_NAME, source="OpenASL v1.0 English captions (CC BY-NC-ND 4.0, research use)",
                rule=("OpenASL captions outside YouTube-ASL's videos and every video of r10, r14b and r19; one row per normalised text; no text of "
                      f"{', '.join(EXCLUDED)}; {MIN_TOKENS}-{MAX_TOKENS} tokens; the arms' word plans differ (only inside modal spans); "
                      f"ordered by SHA-256('{SET_SALT}|' + clip id), at most {PER_VIDEO} per video, the first {SET_SENTENCES}"),
                pins=dict(openasl=OPENASL[1], youtube_asl_ids=YOUTUBE_ASL_IDS[1], gate_v1=GATE_V1[1], gate_v2=GATE_V2[1],
                          excluded={k: p[1] for k, (p, _) in EXCLUDED.items()}),
                counts=counts, sentences=len(chosen), videos=len({r["yid"] for r in chosen}), added_words=dict(sorted(labels.items())),
                records=[dict(id=f"openasl-{r['vid']}", text=r["raw-text"], video=r["yid"], split=r["split"]) for r in chosen])


def set_bytes(payload: dict) -> bytes:
    return json.dumps(payload, indent=1, sort_keys=True).encode()


def gates(store) -> tuple[dict, dict, dict]:
    """(gate v1, gate v2, their union), both pinned, neither void (``vocab_gate_v2.stored_union``)."""
    v1 = G2.v1_gate(store)
    union = G2.stored_union(store, GATE_V2[1])
    v2 = json.loads(G.pinned(store, GATE_V2))
    return v1, v2, union


def vocabulary(store) -> tuple[dict, dict]:
    """(r10, the r10 manifest): r10 on round 15's corpora, the declared 2,378 entries."""
    from signtranslator.generation.compositional import ROUND15_CORPORA, training_vocabulary
    m10 = G.manifest_at(store, G.R10)
    r10 = training_vocabulary(m10, ROUND15_CORPORA)
    if len(r10) != 2378:
        raise SystemExit(f"r10 holds {len(r10)} entries, not 2,378")
    return r10, m10


def build_set(store) -> tuple[bytes, dict]:
    v1, _, union = gates(store)
    texts, videos = exclusions(store)
    r10, _ = vocabulary(store)
    rows, counts = eligible(openasl_rows(G.pinned(store, OPENASL)), texts, videos, r10, arm_options(v1, union))
    return set_bytes(set_payload(draw_set(rows), counts)), counts


def load_set(store) -> dict:
    if SET_SHA == "PENDING":
        raise SystemExit("SET_SHA is not pinned: run sentence-set and commit its SHA-256 before any job")
    return json.loads(G.pinned(store, (SET_KEY, SET_SHA)))


def run_sentence_set(args) -> int:
    data, _ = build_set(open_store(args.store))
    with open(args.output_file, "xb") as f:
        f.write(data)
    print(json.dumps(dict(sentence_set=args.output_file, sha256=hashlib.sha256(data).hexdigest(), sentences=SET_SENTENCES)), flush=True)
    return 0


def run_inputs(args) -> int:
    """Before any spend: the GPU type, the set rebuilt to its pin (stored write-once, or the stored one byte-identical), the code digest."""
    import parent_controls as PC
    PC.check_gpu(args.expect_gpu)
    store = open_store(args.store)
    data, _ = build_set(store)
    if hashlib.sha256(data).hexdigest() != SET_SHA:
        raise SystemExit(f"the set rebuilt has SHA-256 {hashlib.sha256(data).hexdigest()}, not the pinned {SET_SHA}")
    if store.exists(SET_KEY):
        if store.get(SET_KEY) != data:
            raise SystemExit(f"{SET_KEY} stands with other bytes")
    elif args.upload_set:
        store.put(SET_KEY, data)
    Path(args.set_file).write_bytes(data)
    print(json.dumps(dict(inputs="clear", code_digest=code_digest(), sentence_set=SET_SHA[:8])), flush=True)
    return 0


# ---- the candidate, the entries and the plan ---------------------------------------------------------------------------------

def candidate(path: Path | None = None) -> dict:
    """candidate_v1, pinned by its canonical SHA-256: the finger filter and the base the arms share."""
    c = json.loads((path or ROOT / CANDIDATE_FILE).read_bytes())
    if G.canonical_sha256(c) != CANDIDATE_SHA256:
        raise SystemExit(f"{CANDIDATE_FILE} is not the pinned candidate_v1")
    comp, vg = c["composition"], c["vocabulary_gate"]
    if (comp["core_margin"], comp["core_squeeze_cap"], comp["length"]) != (.1, None, "predicted") or vg["sha256"] != GATE_V1[1] \
            or vg["options"] != dict(contractions=True, digits=True, gated_words=True, spelling=False) or c.get("draw_consensus") is not None:
        raise SystemExit("candidate_v1 is not the official base with gate v1's options and no consensus")
    return c


def resources(store) -> dict:
    v1, v2, union = gates(store)
    r10, m10 = vocabulary(store)
    admitted = dict(v1["admitted"])
    return dict(r10=r10, vocab=dict(r10, **admitted), admitted=admitted, manifest=m10, options=arm_options(v1, union), union=union)


def smoke_texts(res: dict) -> list[dict]:
    """The smoke's sentences: the first ``SMOKE_SENTENCES`` How2Sign c02 train records, in manifest order, whose arms differ (no
    evaluation set)."""
    out = []
    for r in res["manifest"]["records"]:
        if r.get("corpus") == G.H2S and r.get("partition") == "train" and r.get("signer_component") == "c02" and r.get("text"):
            if by_modality(arm_record(r["text"], res["r10"], res["options"])):
                out.append(dict(id=f"smoke-{r['sign']}", text=r["text"]))
                if len(out) == SMOKE_SENTENCES:
                    break
    return out


def entries_payload(records: list[dict], res: dict, stacked: dict, *, smoke: bool) -> tuple[dict, dict]:
    """(entries.json, extra.json): every entry any form signs with its seconds and each sentence's expected words and sham substitutions
    (``sham_substitutions``); the extra list is the
    entries the stacked read's caches lack (its entries.json), at the same seconds the stacked list gives the rest."""
    per, entries = [], {}
    for r in records:
        rec = arm_record(r["text"], res["r10"], res["options"])
        if not by_modality(rec):
            raise SystemExit(f"{r['id']}: the arms do not differ, or differ outside a modal span")
        per.append(dict(id=r["id"], **rec))
    subs = sham_substitutions(per)
    for rec in per:
        rec["sham"] = subs[rec["id"]]
        rec["arms"]["A+R"] = dict(words=sham_words(rec["arms"]["A+M"]["words"], rec["sham"]), groups=list(rec["arms"]["A+M"]["groups"]))
        for form in FORMS:
            for w in rec["arms"][form]["words"]:
                entries[w] = float(res["vocab"][w])
    clash = sorted(w for w in set(entries) & set(stacked) if float(stacked[w]) != entries[w])
    if clash:
        raise SystemExit(f"{clash[0]}: other seconds than the stacked read's entry list")
    extra = {w: s for w, s in sorted(entries.items()) if w not in stacked}
    if not extra:
        raise SystemExit("every entry is in the stacked caches: no extra cache (the job assumes one)")
    payload = dict(kind=f"{PROBE}-entries", smoke=smoke, entries=dict(sorted(entries.items())), extra=sorted(extra), sentences=per,
                   stacked_entries_sha256=STACKED_ENTRIES[1], set_sha256=None if smoke else SET_SHA)
    return payload, dict(entries=extra)


def store_once(store, key: str | None, data: bytes) -> None:
    if not key:
        return
    if store.exists(key):
        if store.get(key) != data:
            raise SystemExit(f"{key} stands with other bytes")
    else:
        store.put(key, data)


def run_entries(args) -> int:
    store = open_store(args.store)
    res = resources(store)
    stacked = json.loads(G.pinned(store, STACKED_ENTRIES))["entries"]
    records = smoke_texts(res) if args.smoke else load_set(store)["records"]
    payload, extra = entries_payload(records, res, stacked, smoke=args.smoke)
    for path, body, key in ((args.output_file, payload, args.store_key), (args.extra_file, extra, args.extra_key)):
        data = json.dumps(body, indent=1, sort_keys=True).encode()
        with open(path, "xb") as f:
            f.write(data)
        if not args.smoke:
            store_once(store, key, data)
    print(json.dumps(dict(entries=len(payload["entries"]), extra=len(extra["entries"]))), flush=True)
    return 0


def stacked_caches(store, draws) -> dict:
    """{draw: SHA-256 of the stacked read's stored cache index}: every draw's must stand (write-once, so the pin holds)."""
    out = {}
    for k in draws:
        key = f"{S.PREFIX}/caches/draw{k}/index.json"
        if not store.exists(key):
            raise SystemExit(f"{key} is not stored: the plan waits for the stacked read's cache of draw {k}")
        out[str(k)] = hashlib.sha256(store.get(key)).hexdigest()
    return out


def make_plan(store, *, smoke: bool = False) -> dict:
    import w2b_finger_read as W2B
    c = candidate()
    _, _, union = gates(store)
    draws = [SMOKE_DRAW] if smoke else list(DRAWS)
    return dict(kind=f"{PROBE}-plan", smoke=smoke, base="official", base_options=W2B.ARMS["official"],
                finger=[float(c["finger_filter"]["hz"]), int(c["finger_filter"]["order"])], arms=list(ARMS), candidate_sha256=CANDIDATE_SHA256,
                gates=dict(v1=dict(key=GATE_V1[0], sha256=GATE_V1[1]), v2=dict(key=GATE_V2[0], sha256=GATE_V2[1]),
                           union_fix_targets_sha256=union["fix_targets_sha256"]),
                stacked_entries_sha256=STACKED_ENTRIES[1], stacked_caches=stacked_caches(store, draws), draws=draws,
                set_sha256=None if smoke else SET_SHA, nmm=False, meaning_guard=False)


def run_plan(args) -> int:
    from tok_probes import write_report_once
    store = open_store(args.store)
    plan = make_plan(store, smoke=args.smoke)
    write_report_once(Path(args.output_file), plan)
    if not args.smoke:
        store_once(store, args.store_key, Path(args.output_file).read_bytes())
    print(json.dumps(dict(plan="written", draws=len(plan["draws"]))), flush=True)
    return 0


# ---- one draw: two caches, both arms composed and read ---------------------------------------------------------------------------

def official_recipe(settings: dict) -> bool:
    return (settings.get("checkpoint_key") == G.W14B[0] and settings.get("generator_mix_sha256") == G.R14B[1]
            and settings.get("recognizer_run") == "sign-recognizer-v3d" and not settings.get("no_decoder_gains")
            and settings.get("guidance") == 1.5 and settings.get("mix_key") == G.R10[0] and settings.get("mix_sha256") == G.R10[1])


def cache_misses(base: dict, extra: dict, draw: int, needed, *, smoke: bool = False) -> list[str]:
    """What must hold of a draw's two caches: both the official recipe at this draw (every recipe key equal), the stacked one best of 16,
    the extra one best of 16 (the smoke's best of 4), no entry in both, every needed entry in one."""
    misses = []
    bs, es = base.get("settings") or {}, extra.get("settings") or {}
    if any(bs.get(k) != es.get(k) for k in RECIPE_KEYS):
        misses.append("the two caches differ in their recipe")
    if bs.get("draw") != draw or es.get("draw") != draw:
        misses.append("a cache of another draw")
    if not official_recipe(bs) or not official_recipe(es):
        misses.append("a cache not of the official recipe")
    if bs.get("samples") != CACHE_N or es.get("samples") != (4 if smoke else CACHE_N):
        misses.append("a cache not best of its declared samples")
    b, e = {r["entry"] for r in base.get("entries") or []}, {r["entry"] for r in extra.get("entries") or []}
    if b & e:
        misses.append(f"{sorted(b & e)[0]}: in both caches")
    if set(needed) - b - e:
        misses.append(f"{sorted(set(needed) - b - e)[0]}: in neither cache")
    return misses


def form_words(text: str, res: dict, form: str, subs: list) -> tuple[list, list, list]:
    """(rows, words, groups) of one form: O, A and A+M by their selections, A+R as A+M with its sham substitutions."""
    from signtranslator.generation.vocabulary_expansion import words_and_groups
    if form != "A+R":
        return selection(text, res["r10"], res["options"][form])
    rows = sham_rows(selection(text, res["r10"], res["options"]["A+M"])[0], subs)
    words, groups = words_and_groups(rows)
    return rows, words, groups


def compose_arms(b: dict, res: dict, states: dict, records: list[dict], plan: dict, template, subs: dict) -> tuple[dict, dict]:
    """({form: [state per sentence]}, {form: [record per sentence]}): each form's words composed at predicted timing by the stacked read's
    engine (``stacked_read.compose_one``); the finger filter E on every form but the official one; a sentence with no word is its blank at
    predicted length."""
    from signtranslator.generation.composition_v2 import finger_filter_state
    margin = float(plan["base_options"][plan["base_options"].index("--core-margin") + 1])
    hz, order = plan["finger"]
    out, rec = {a: [] for a in FORMS}, {a: [] for a in FORMS}
    for i, r in enumerate(records):
        for arm in FORMS:
            rows, words, groups = form_words(r["text"], res, arm, subs[r["id"]])
            if words:
                s, fp = S.compose_one(b, res, states, r["text"], words, groups, rows, margin=margin, cap=None,
                                      sample_id=f"round15-eval-{S.VARIANT}@predicted:{i}")
                if arm != "O":
                    s = finger_filter_state(s, hz, order=order)
            else:
                s, fp = None, dict(frames=S.predicted_frames(b, r["text"]), fit="empty")
            out[arm].append(s)
            rec[arm].append(dict(fp, words=list(words), groups=list(groups), empty=s is None))
    for arm in FORMS:
        out[arm] = [s if s is not None else S.blank_of(template, rec[arm][i]["frames"]) for i, s in enumerate(out[arm])]
    return out, rec


def run_draw(args) -> int:
    from tok_probes import environment, write_report_once
    store = open_store(args.store)
    plan_raw, entries_raw = Path(args.plan).read_bytes(), Path(args.entries).read_bytes()
    plan, entries = json.loads(plan_raw), json.loads(entries_raw)
    if args.draw not in plan["draws"]:
        raise SystemExit(f"draw {args.draw} is not this plan's")
    res = resources(store)
    b = S.bundle(store, res)
    records = smoke_texts(res) if args.smoke else load_set(store)["records"]
    if [r["id"] for r in records] != [s["id"] for s in entries["sentences"]]:
        raise SystemExit("the entries list is not this set's")
    base_key = f"{S.PREFIX}/caches/draw{args.draw}/index.json"
    base_states, base_index = S.load_cache_states(store, base_key, plan["stacked_caches"][str(args.draw)])
    extra_states, extra_index = S.load_cache_states(store, args.extra_cache_key, args.extra_cache_sha256)
    misses = cache_misses(base_index, extra_index, args.draw, entries["entries"], smoke=args.smoke)
    if misses:
        raise SystemExit(f"draw {args.draw}: {misses[0]}")
    states = dict(base_states, **extra_states)
    template = S.blank_template(store, res["manifest"])
    forms, recs = compose_arms(b, res, states, records, plan, template, {s["id"]: s["sham"] for s in entries["sentences"]})
    texts = [r["text"] for r in records]
    reads = S.read_forms(store, forms, texts, args.device, template)
    rows = [dict(id=r["id"], forms={a: dict(recs[a][i], **reads[a][i]) for a in FORMS}) for i, r in enumerate(records)]

    def about(key, sha, index):
        st = index["settings"]
        return dict(key=key, sha256=sha, draw=st.get("draw"), samples=st.get("samples"), recipe={k: st.get(k) for k in RECIPE_KEYS})
    shard = dict(kind=f"{PROBE}-draw", draw=args.draw, smoke=args.smoke, plan_sha256=hashlib.sha256(plan_raw).hexdigest(),
                 entries_sha256=hashlib.sha256(entries_raw).hexdigest(), arms=list(FORMS),
                 caches=dict(stacked=about(base_key, plan["stacked_caches"][str(args.draw)], base_index),
                             extra=about(args.extra_cache_key, args.extra_cache_sha256, extra_index)),
                 set_sha256=None if args.smoke else SET_SHA, rows=rows, code_digest=code_digest(), rule_sha256=rule_sha256(),
                 environment=environment())
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_report_once(out / f"run-draw{args.draw}.json", shard)
    print(json.dumps(dict(draw=args.draw, sentences=len(rows), forms=len(FORMS))), flush=True)       # counts only
    return 0


# ---- per-draw control (structure; nothing here compares with an instrument figure) ----------------------------------------------

def control_rows(shard: dict, plan: dict, entries: dict, *, draw: int, smoke: bool = False) -> list[str]:
    """What must hold of one draw's read: its plan and entries, its set and order, both caches of this draw and the official recipe, every
    form on every sentence with the words the entries list expects (A and A+M differ only inside modal spans; the sham replaces exactly
    A+M's added signs), all at one predicted length, finite likelihoods."""
    misses = []
    if shard.get("plan_sha256") != plan.get("_sha256"):
        misses.append("another plan")
    if shard.get("entries_sha256") != entries.get("_sha256"):
        misses.append("another entries list")
    if shard.get("arms") != list(FORMS) or shard.get("draw") != draw or draw not in plan["draws"]:
        misses.append("another draw or other arms")
    if not smoke and shard.get("set_sha256") != SET_SHA:
        misses.append("another sentence set")
    caches = shard.get("caches") or {}
    for name in ("stacked", "extra"):
        c = caches.get(name) or {}
        rc = c.get("recipe") or {}
        if c.get("draw") != draw or not official_recipe(rc) or c.get("samples") != (4 if smoke and name == "extra" else CACHE_N):
            misses.append(f"the {name} cache is not this draw's official cache")
    if (caches.get("stacked") or {}).get("sha256") != plan["stacked_caches"].get(str(draw)):
        misses.append("the stacked cache is not the plan's")
    expected = {s["id"]: s for s in entries["sentences"]}
    rows = shard.get("rows") or []
    if [r.get("id") for r in rows] != [s["id"] for s in entries["sentences"]]:
        misses.append("not the set's sentences in order")
    for row in rows:
        forms, want = row.get("forms") or {}, expected.get(row.get("id"))
        if sorted(forms) != sorted(FORMS) or want is None:
            misses.append(f"{row.get('id')}: an arm missing")
            continue
        if not by_modality(want):
            misses.append(f"{row['id']}: the arms do not differ by modality alone")
        for arm, x in forms.items():
            if not all(np.isfinite(float(x.get(k) if x.get(k) is not None else np.nan)) for k in ("own", "deranged", "blank_own")):
                misses.append(f"{row['id']} {arm}: a likelihood is missing")
            if x.get("words") != want["arms"][arm]["words"]:
                misses.append(f"{row['id']} {arm}: other words than the entries list's")
        if len({x.get("frames") for x in forms.values()}) != 1:
            misses.append(f"{row['id']}: the forms are not at one predicted length")
        m, sham = want["arms"]["A+M"]["words"], want["arms"]["A+R"]["words"]
        subs = want.get("sham") or []
        try:
            replaced = sham_words(m, subs)
        except (SystemExit, IndexError):
            replaced = None
        if not subs or replaced != sham or {k for k, (x, y) in enumerate(zip(m, sham)) if x != y} != {k for k, _, _ in subs} \
                or any(w in sham_labels() for _, _, w in subs):
            misses.append(f"{row['id']}: the sham does not replace exactly the modal signs by non-modal ones")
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
    misses = control_rows(shard, plan, entries, draw=args.draw, smoke=args.smoke)
    out = dict(kind=f"{PROBE}-control", draw=args.draw, smoke=args.smoke, reproduced=not misses, misses=misses[:50], missed=len(misses),
               code_digest=code_digest(), rule_sha256=rule_sha256(), environment=environment(), plan_sha256=plan["_sha256"])
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(control=args.draw, reproduced=out["reproduced"], missed=len(misses))), flush=True)
    if misses and getattr(args, "void_prefix", None) and not args.smoke:
        store = open_store(args.store)
        key = f"{args.void_prefix.rstrip('/')}/draw{args.draw}-{code_digest()}.json"
        if not store.exists(key):
            store.put(key, json.dumps(out, indent=1, sort_keys=True).encode())
    return 0 if not misses else 3


def run_smoke_check(args) -> int:
    """Per pod, before anything else: the stacked read's reproduction of a10's stored D20 composition (plan, motion row, the blank's
    likelihood), with this read's store."""
    import types
    store = open_store(args.store)
    real = S.open_store
    try:
        S.open_store = lambda spec: store
        return S.run_smoke_check(types.SimpleNamespace(store=args.store, output_file=args.output_file, device=args.device))
    finally:
        S.open_store = real


# ---- the verdict -----------------------------------------------------------------------------------------------------------------

def values(shards: dict, arm: str, field: str) -> np.ndarray:
    """(draws, sentences) of one per-sentence field of an arm; ``margin`` (own minus the blank at the arm's length) and ``specific`` (own
    minus deranged) are derived."""
    rows = []
    for k in DRAWS:
        vals = []
        for row in shards[k]["rows"]:
            x = row["forms"][arm]
            if field == "margin":
                v = None if x.get("own") is None or x.get("blank_own") is None else x["own"] - x["blank_own"]
            elif field == "specific":
                v = None if x.get("own") is None or x.get("deranged") is None else x["own"] - x["deranged"]
            else:
                v = x.get(field)
            vals.append(np.nan if v is None else float(v))
        rows.append(vals)
    return np.asarray(rows, float)


def wrist_means(shards: dict, arm: str) -> dict:
    """{rate: {side: the mean over draws of each draw's sentence mean}} of an arm's six span readings."""
    import round15_compose_eval as CE
    out = {}
    for rate in CE.SPAN_RATES:
        out[rate] = {}
        for side in CE.SPAN_SIDES:
            M = np.array([[np.nan if (r["forms"][arm]["wrist"].get(rate) or {}).get(side) is None else r["forms"][arm]["wrist"][rate][side]
                           for r in shards[k]["rows"]] for k in DRAWS], float)
            out[rate][side] = float(np.nanmean(np.nanmean(M, 1)))
    return out


def resamples(K: int, clusters: list, boot: int, seed: int = 0):
    """The two-way bootstrap's resamples with videos as the sentence units: (draw indices (boot, K), sentence weights (boot, S)). Each
    resample takes K draws and as many videos as the set holds, with replacement and independently; a sentence's weight is the number of
    times its video was taken (``w5_variant_verdict.resamples`` when every sentence is its own video)."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, K, (boot, K))
    ids = {c: i for i, c in enumerate(dict.fromkeys(clusters))}
    of = np.array([ids[c] for c in clusters])
    picks = rng.integers(0, len(ids), (boot, len(ids)))
    counts = np.stack([np.bincount(row, minlength=len(ids)) for row in picks]).astype(float)
    return draws, counts[:, of]


def twoway(D: np.ndarray, rs, *, level: float) -> dict:
    """``w5_variant_verdict.twoway_mean`` on given resamples ``rs`` (draws, sentence weights)."""
    import w5_variant_verdict as V
    D = np.asarray(D, float)
    K, S_ = D.shape
    ok = np.isfinite(D)
    vals = np.where(ok, D, 0.)
    draws, w = rs
    per = (vals @ w.T) / (ok.astype(float) @ w.T)
    means = np.take_along_axis(per, draws.T, axis=0).mean(0)
    per_draw = np.nanmean(np.where(ok, D, np.nan), axis=1)
    return dict(difference=round(float(per_draw.mean()), 6), lower_adjusted=round(float(np.percentile(means, 100 * level)), 6),
                ci95=[round(float(np.percentile(means, 2.5)), 6), round(float(np.percentile(means, 97.5)), 6)],
                se=round(float(means.std(ddof=1)), 6), draws=K, sentences=S_, per_draw=[round(float(x), 6) for x in per_draw],
                t=V.t_interval(per_draw, level))


def twoway_bleu(hyps_a: list, hyps_b: list, refs, rs, *, level: float) -> dict:
    """``w5_variant_verdict.twoway_bleu`` on given resamples: per draw the corpus-BLEU difference, each resample's video weights on every
    draw's statistics, its draws averaging them."""
    from sentence_exposure_diagnostic import bleu_from_stats, bleu_stats
    A = np.stack([bleu_stats(h, refs) for h in hyps_a])
    B = np.stack([bleu_stats(h, refs) for h in hyps_b])
    K = A.shape[0]
    per_draw = np.array([bleu_from_stats(A[k].sum(0)) - bleu_from_stats(B[k].sum(0)) for k in range(K)])
    draws, w = rs
    means = np.empty(len(w))
    for b in range(len(w)):
        sa, sb = np.einsum("s,ksd->kd", w[b], A), np.einsum("s,ksd->kd", w[b], B)
        means[b] = np.array([bleu_from_stats(sa[k]) - bleu_from_stats(sb[k]) for k in range(K)])[draws[b]].mean()
    return dict(difference=round(float(per_draw.mean()), 4), lower_adjusted=round(float(np.percentile(means, 100 * level)), 4),
                ci95=[round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)], draws=K,
                per_draw=[round(float(x), 4) for x in per_draw])


def conditions(shards: dict, records: list[dict], *, boot: int) -> dict:
    """A+M against A, paired per draw and sentence, every bound the two-way bootstrap over the 32 draws and the set's videos (one set of
    resamples for every condition): the primary, the guards, and the cumulative check of A+M against the official form O. Report only:
    A against O (the stacked levers on these sentences) and the sham A+R against A."""
    rs = resamples(len(DRAWS), [r["video"] for r in records], boot)

    def diff(a, b, field, level=ALPHA):
        return twoway(values(shards, a, field) - values(shards, b, field), rs, level=level)
    lik = diff("A+M", "A", "margin")
    spec = diff("A+M", "A", "specific")
    spot = diff("A+M", "A", "recall")
    cumulative = diff("A+M", "O", "margin")
    hyps = {a: [[r["forms"][a]["hypothesis"] for r in shards[k]["rows"]] for k in DRAWS] for a in ARMS}
    bleu = twoway_bleu(hyps["A+M"], hyps["A"], [r["text"] for r in records], rs, level=ALPHA)
    wrist = S.wrist_floor(wrist_means(shards, "A"), wrist_means(shards, "A+M"))
    checks = dict(non_inferior=bool(lik["lower_adjusted"] > -NI_MARGIN), bleu_guard=bool(bleu["lower_adjusted"] > -BLEU_MARGIN),
                  spotting_guard=bool(spot["ci95"][0] > SPOT_FLOOR), sentence_specific=bool(spec["lower_adjusted"] > -SPECIFIC_MARGIN),
                  wrist_floor=wrist["passes"], cumulative_non_inferior=bool(cumulative["lower_adjusted"] > -CUM_MARGIN))
    sham = diff("A+R", "A", "margin")
    sham_ni = bool(sham["lower_adjusted"] > -NI_MARGIN)
    right_vs_wrong = diff("A+M", "A+R", "margin")
    sensitivity = dict(sham_margin=sham, sham_non_inferior=sham_ni, report_only=True, right_against_sham=right_vs_wrong,
                       reading=("the sham also passes non-inferiority: this read cannot show that v1 detects a wrong sign in the modal slot; "
                                "an adoption claims only no detectable harm on v1") if sham_ni else
                               "the sham fails non-inferiority: v1 detects a wrong sign in the modal slot on this set")
    return dict(units="draws and videos", checks=checks, passes=all(checks.values()),
                superior=bool(all(checks.values()) and lik["lower_adjusted"] > 0.), likelihood_margin=lik, sentence_specific=spec, spotting=spot,
                bleu=bleu, wrist=wrist, cumulative=cumulative, levers_against_official=dict(diff("A", "O", "margin"), report_only=True),
                sensitivity=sensitivity)


def modal_recovery(records: list[dict], res: dict, *, boot: int, seed: int = 0) -> dict:
    """Report only (text only, the same every draw): per arm the meaning trace's modality items by state, and the items each arm signs
    (realized, or uncertain because the mapping signed them); the per-sentence difference with a video bootstrap."""
    from signtranslator.planning import meaning_trace as mt
    states = {a: {k: 0 for k in mt.STATES} for a in ARMS}
    signed = {a: [] for a in ARMS}
    for r in records:
        for arm in ARMS:
            rows, _, _ = selection(r["text"], res["r10"], res["options"][arm])
            items = [it for it in mt.meaning_trace(r["text"], rows)["items"] if it["type"] == "modality"]
            for it in items:
                states[arm][it["state"]] += 1
            signed[arm].append(sum(it["state"] == "realized" or (it["state"] == "uncertain" and it.get("state_reason") == "mapped")
                                   for it in items))
    d = np.array(signed["A+M"], float) - np.array(signed["A"], float)
    _, w = resamples(1, [r.get("video", r["id"]) for r in records], boot, seed)
    means = (w @ d) / w.sum(1)
    return dict(states=states, signed={a: int(sum(v)) for a, v in signed.items()}, items=sum(states["A"].values()),
                difference_per_sentence=round(float(d.mean()), 4),
                ci95=[round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)], report_only=True)


def void_reasons(plan: dict, shards: dict, controls: dict, signs: list[str]) -> list[str]:
    wrong, first = [], None
    for k in sorted(shards):
        c, sh = controls.get(k) or {}, shards[k]
        if c.get("reproduced") is not True:
            wrong.append(f"draw {k}: its control did not hold")
        if c.get("smoke") or sh.get("smoke"):
            wrong.append(f"draw {k}: a smoke's read")
        if c.get("plan_sha256") != plan.get("_sha256") or sh.get("plan_sha256") != plan.get("_sha256"):
            wrong.append(f"draw {k}: read under another plan")
        if [r["id"] for r in sh["rows"]] != signs:
            wrong.append(f"draw {k}: not the fresh set in its order")
        blank = [r["forms"]["A"]["blank_own"] for r in sh["rows"]]
        frames = [r["forms"]["A"]["frames"] for r in sh["rows"]]
        if first is None:
            first = (k, blank, frames)
        else:
            if frames != first[2]:
                wrong.append(f"draw {k}: A's predicted lengths differ from draw {first[0]}'s")
            if any(abs(a - b) > LIKELIHOOD_TOLERANCE for a, b in zip(blank, first[1])):
                wrong.append(f"draw {k}: the blank's likelihoods differ from draw {first[0]}'s (another environment)")
    return wrong


def verdict(plan: dict, shards: dict, controls: dict, records: list[dict], set_counts: dict, *, declared: str, res: dict | None,
            boot: int = BOOT) -> dict:
    """The rule's verdict (section 5 of reports/modality_read_rule.md). Refused: controls under another rule, draws read by more than one
    code or by other code than this, a draw missing. Void (written, nothing adopted): a control miss, a smoke, another plan, an
    environment difference."""
    present = [k for k in DRAWS if k in shards and k in controls]
    other_rule = [k for k in present if controls[k].get("rule_sha256") != declared]
    if other_rule:
        raise SystemExit(f"draw {other_rule[0]}: its control names rule {controls[other_rule[0]].get('rule_sha256')}, not the declared {declared}")
    digests = {controls[k].get("code_digest") for k in present}
    if present and digests != {code_digest()}:
        raise SystemExit(f"the draws were read by code {sorted(map(str, digests))}, not this code {code_digest()}")
    signs = [r["id"] for r in records]
    out = dict(kind=f"{PROBE}-verdict", arms=list(ARMS), forms=list(FORMS), candidate="candidate_v1 + modality (fix targets: gate v1 and v2 united)",
               draws=list(DRAWS), draws_read=present, sentences=len(signs), code_digest=code_digest(), note=NOT_DECIDED, set_counts=set_counts,
               plan_sha256=plan.get("_sha256"),
               rule=dict(sha256=rule_sha256(), declared_sha256=declared, declared_utc=declared_time(), ni_margin=NI_MARGIN, cumulative_margin=CUM_MARGIN,
                         specific_margin=SPECIFIC_MARGIN, bleu_margin=BLEU_MARGIN, spotting_floor=SPOT_FLOOR, alpha_one_sided=ALPHA, bootstrap=boot))
    void = void_reasons(plan, {k: shards[k] for k in present}, controls, signs)
    missing = [k for k in DRAWS if k not in present]
    if void:
        return dict(out, void=True, void_reasons=void, missing_draws=missing, adopted=False,
                    outcome="void: modality is not adopted; candidate_v1 stays as it is; not retried")
    if missing:
        raise SystemExit(f"draws {missing[:5]} are not final: no verdict")
    if len(signs) != SET_SENTENCES:
        raise SystemExit(f"{len(signs)} sentences, not {SET_SENTENCES}")
    primary = conditions(shards, records, boot=boot)
    rs = resamples(len(DRAWS), [r["video"] for r in records], boot)
    levels = {a: twoway(values(shards, a, "margin"), rs, level=ALPHA) for a in FORMS}
    recovery = modal_recovery(records, res, boot=boot) if res is not None else None
    adopted = primary["passes"]
    return dict(out, void=False, primary=primary, headline=dict(difference=primary["likelihood_margin"], arms=levels,
                                                                 superiority_claimed=primary["superior"]),
                modal_recovery=recovery, adopted=adopted,
                estimand=("the effect on OpenASL-style sentences whose word plan the modality option changes; in the pool that is "
                          f"{set_counts.get('arms_differ')} of {set_counts.get('pool')} sentences, so the pool-wide effect is that share of it"),
                outcome=("modality joins the candidate as candidate_v2 (non-inferior" + (", superior" if primary["superior"] else "")
                         + ("; no detectable harm on v1 only: the sham also passed" if primary["sensitivity"]["sham_non_inferior"] else "")
                         + "); it is RC0's form only where candidate_v1 is" if adopted else "modality fails: candidate_v1 stays as it is"))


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
    fresh = load_set(store)
    shards, controls = {}, {}
    for k in DRAWS:
        folder = f"{base}draws/draw{k}/"
        if not store.exists(folder + "control.json"):
            continue
        shards[k] = json.loads(store.get(f"{folder}run-draw{k}.json"))
        controls[k] = json.loads(store.get(folder + "control.json"))
    out = dict(verdict(plan, shards, controls, fresh["records"], fresh["counts"], declared=declared, res=resources(store), boot=args.bootstrap),
               declared_rule_sha256=declared)
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(verdict="written", void=out["void"])), flush=True)          # no figure, no adoption
    return 2 if out["void"] else 0


# ---- power: the planning model ------------------------------------------------------------------------------------------------

PROXIES = S.PROXIES                                  # (rho, r): A5's and the shuffle's, W5's planning model
SE1_359 = dict(central=.0068, conservative=.0077)    # D20's one-draw SE scaled to 359 sentences (the stacked read's)
#: the other planning figures (reports/modality_read_rule.md section 5): the video share of the sentence effect, the correlation of the
#: sentence-specific margin with the primary, recogniser v2 recall's per-sentence SD (second - first on the 1,000: 95% half-width 0.0085),
#: corpus BLEU's per-draw SD of a difference (second - first on the 1,000: half-width 0.30, scaled to 600 sentences)
PLANNING = dict(video_share=.2, specific_correlation=.7, recall_sd=round(.0043 * 1000 ** .5, 4), bleu_sd=round(.153 * (1000 / 600) ** .5, 4))


def planned_clusters(sentences: int = SET_SENTENCES, videos: int = 403) -> list[int]:
    """The set's video structure: ``sentences - videos`` videos with two sentences, the rest with one."""
    pairs = sentences - videos
    return [v for v in range(pairs) for _ in (0, 1)] + list(range(pairs, videos))


def planned_matrix(rng, *, se1: float, rho: float, r: float, draws: int, clusters, draw_scale: float, video_share: float) -> np.ndarray:
    """One (draws, sentences) matrix of the planning model: sentence effects (a ``video_share`` of them shared by a video's sentences),
    a draw effect r se1 that does not shrink with more sentences, residuals; sigma = se1 sqrt(359)."""
    sigma = se1 * np.sqrt(359)
    of = np.asarray(clusters)
    s = (rng.normal(0, np.sqrt(video_share * rho) * sigma, of.max() + 1)[of] + rng.normal(0, np.sqrt((1 - video_share) * rho) * sigma, len(of)))
    return (s[None, :] + rng.normal(0, draw_scale * r * se1, draws)[:, None] + rng.normal(0, np.sqrt(1 - rho) * sigma, (draws, len(of))))


def simulate(rho: float, r: float, *, se1: float = SE1_359["central"], draws: int = len(DRAWS), truth: float = 0., draw_scale: float = 1.,
             reps: int = 1000, boot: int = 1000, seed: int = 0, planning: dict | None = None) -> dict:
    """Simulated reads of the planning model (W5's, with the stacked read's SE1; the draw effect does NOT shrink with more sentences: the
    arms differ by three or four modal signs whose sample each draw fixes for every sentence), decided as the verdict decides: one set of
    two-way resamples over draws and videos per read. Per read: the primary (truth ``truth``), the sentence-specific margin (correlated
    ``specific_correlation``, truth 0), recall (its own SD, truth 0), corpus BLEU per draw (truth 0, a draw bootstrap: the sentence part
    is in its per-draw SD) and the cumulative check (the primary plus an independent stacked-lever difference of the same model, truth 0).
    The wrist floor is not simulated (a mean over 19,200 sentence reads; assumed to hold). Returns each condition's pass share, P2, the
    level (the primary's bound above its truth) and the joint pass share of every simulated condition."""
    p = dict(PLANNING, **(planning or {}))
    rng = np.random.default_rng(seed)
    clusters = planned_clusters()
    kw = dict(rho=rho, r=r, draws=draws, clusters=clusters, draw_scale=draw_scale, video_share=p["video_share"])
    hits = dict(level=0, p1=0, p2=0, specific=0, spotting=0, bleu=0, cumulative=0, joint=0)
    kappa = p["specific_correlation"]
    for k in range(reps):
        rs = resamples(draws, clusters, boot, seed=k)
        m1 = planned_matrix(rng, se1=se1, **kw)
        lik = twoway(truth + m1, rs, level=ALPHA)["lower_adjusted"]
        spec = twoway(kappa * m1 + np.sqrt(1 - kappa ** 2) * planned_matrix(rng, se1=se1, **kw), rs, level=ALPHA)["lower_adjusted"]
        spot = twoway(planned_matrix(rng, se1=p["recall_sd"] / np.sqrt(359), **kw), rs, level=ALPHA)["ci95"][0]
        cum = twoway(truth + m1 + planned_matrix(rng, se1=se1, **kw), rs, level=ALPHA)["lower_adjusted"]
        b = rng.normal(0, p["bleu_sd"], draws)
        bleu = float(np.percentile(b[rs[0]].mean(1), 100 * ALPHA))
        ok = dict(p1=lik > -NI_MARGIN, specific=spec > -SPECIFIC_MARGIN, spotting=spot > SPOT_FLOOR, bleu=bleu > -BLEU_MARGIN,
                  cumulative=cum > -CUM_MARGIN)
        for c, v in ok.items():
            hits[c] += v
        hits["joint"] += all(ok.values())
        hits["level"] += lik > truth
        hits["p2"] += lik > 0
    return dict({k: round(v / reps, 4) for k, v in hits.items()}, rho=rho, r=r, se1=se1, draws=draws, sentences=len(clusters),
                videos=max(clusters) + 1, truth=truth, draw_scale=draw_scale, reps=reps, boot=boot, planning=p)


def run_power(args) -> int:
    from tok_probes import write_report_once
    out = {}
    for name, (rho, r) in PROXIES.items():
        for se in ("central", "conservative"):
            for scale in (1., 2.):
                for truth in (0., .008):
                    out[f"{name}-{se}-x{scale:g}-truth{truth:g}"] = simulate(rho, r, se1=SE1_359[se], truth=truth, draw_scale=scale,
                                                                             reps=args.reps, boot=args.boot)
    write_report_once(Path(args.output_file), dict(kind=f"{PROBE}-power", level=ALPHA, margin=NI_MARGIN, results=out))
    for k, v in out.items():
        print(k, {x: v[x] for x in ("level", "p1", "p2", "specific", "spotting", "bleu", "cumulative", "joint")}, flush=True)
    return 0


# ---- the dry run: real R2, read-only, counts only -----------------------------------------------------------------------------

#: candidate_v1's stored word caches (configs/rc0/candidate_v1.json ``words.caches``): where candidate_v2 would take each new modal sign
DEPLOY_CACHES = {"future": "phase-a", "maybe": "phase-a", "must": "phase-b"}


def deployment_caches(store, config: dict | None = None) -> dict:
    """{modal sign: the candidate_v1 caches (by their folder) holding it}, each cache index pinned by the candidate's SHA-256."""
    c = config or candidate()
    out = {w: [] for w in DEPLOY_CACHES}
    for x in c["words"]["caches"]:
        names = {r["entry"] for r in json.loads(G.pinned(store, (x["key"], x["sha256"])))["entries"]}
        for w in out:
            if w in names:
                out[w].append(x["key"].split("/round20/")[1].split("/")[0])
    return out


def run_dry_run(args) -> int:
    """The set, the entries and the plan's inputs from the real store, read-only: counts only (no text, no instrument)."""
    store = open_store(args.store)
    data, counts = build_set(store)
    payload = json.loads(data)
    res = resources(store)
    stacked = json.loads(G.pinned(store, STACKED_ENTRIES))["entries"]
    entries, extra = entries_payload(payload["records"], res, stacked, smoke=False)
    caches = {k: store.exists(f"{S.PREFIX}/caches/draw{k}/index.json") for k in DRAWS}
    print(json.dumps(dict(set_sha256=hashlib.sha256(data).hexdigest(), counts=counts, sentences=payload["sentences"], videos=payload["videos"],
                          added_words=payload["added_words"], entries=len(entries["entries"]), extra_entries=len(extra["entries"]),
                          stacked_entries=len(stacked), stacked_caches_stored=sum(caches.values()),
                          stacked_caches_missing=[k for k, v in caches.items() if not v], candidate=candidate()["name"],
                          union_fix_targets=len(res["union"]["fix_targets"]), deployment_caches=deployment_caches(store)), indent=1), flush=True)
    return 0


# ---- preflight, start markers, first read stands, uploads (the stacked read's, for two pods) -------------------------------------

def pod_of_run(run: str) -> int | None:
    m = re.fullmatch(r"\d{8}T\d{6}Zp([01])", run)
    return int(m.group(1)) if m else None


def draw_state(store, base: str) -> dict:
    out = {k: dict(final=store.exists(f"{base}draws/draw{k}/control.json"), seen=[]) for k in DRAWS}
    for k in DRAWS:
        if not out[k]["final"] and store.list(f"{base}draws/draw{k}/"):
            out[k]["seen"].append(f"draws/draw{k}")
    root = f"{base}partial/"
    for key in store.list(root):
        parts = key[len(root):].split("/")
        if len(parts) == 3 and parts[1].startswith("draw") and parts[2].startswith("run-draw"):
            k = int(parts[1][len("draw"):])
            if k in out and f"partial/{parts[0]}/draw{k}" not in out[k]["seen"]:
                out[k]["seen"].append(f"partial/{parts[0]}/draw{k}")
    return out


def check_rerun(store, prefix: str, pod: int, digest: str, place: dict, cause: str | None, out: Path, abandoned=(), recover=()) -> list[int]:
    """As the stacked read's: nothing outside the kept folders; no void; a marker of this pod without its log refuses unless named
    abandoned (with 'pod <id>'); any earlier run needs a cause; a seen draw is recovered, never read again; every stored control by this
    code in this environment record. Returns the draws still to read."""
    import tok_rt_read as T
    base = prefix.rstrip("/") + "/"
    stray = [k for k in store.list(base) if k[len(base):].split("/", 1)[0] not in KEPT_FOLDERS]
    if stray:
        raise SystemExit(f"{stray[0]} stands outside {', '.join(f'{f}/' for f in KEPT_FOLDERS)}: a verdict or other file stands (write-once)")
    if store.list(f"{base}void/"):
        raise SystemExit("the read was voided: a rerun needs new code and a new declaration")
    mixed = [key for folder in ("draws/", "partial/") for key in store.list(f"{base}{folder}") if key.endswith("/control.json")
             and (T.body_of(store, key).get("code_digest") != digest or T.body_of(store, key).get("environment") != place)]
    if mixed:
        raise SystemExit(f"{mixed[0]}: a stored control.json was written by other code or in another environment record")
    if cause is not None and not cause.strip():
        raise SystemExit("--rerun-cause is blank")
    T.check_abandoned(abandoned, cause)
    markers = [m for m in T.started_markers(store, base) if pod_of_run(m["run"]) == pod]
    running = [m["run"] for m in markers if not m["logged"] and m["run"] not in abandoned]
    if running:
        raise SystemExit(f"pod {pod}'s read started in run {running[0]} and that run has no log: it may still be running")
    state = draw_state(store, base)
    seen = sorted(k for k in PODS[pod] if state[k]["seen"] and not state[k]["final"])
    named = {}
    for source in recover:
        m = re.fullmatch(r"(?:partial/\d{8}T\d{6}Zp[01]/draw|draws/draw)(\d+)", source.strip("/"))
        k = int(m.group(1)) if m else None
        if k not in seen or source.strip("/") not in state[k]["seen"]:
            raise SystemExit(f"--recover {source}: not a seen, unfinished draw of pod {pod}")
        named[k] = source
    unnamed = [k for k in seen if k not in named]
    if unnamed:
        raise SystemExit(f"draw {unnamed[0]} was read under {state[unnamed[0]]['seen'][0]}: its first read stands; name it in RECOVER_DRAWS")
    earlier = [m["key"] for m in markers] + [k for k in T.declared_logs(store, base) if pod_of_run(k.rsplit("/", 1)[1][:-len(".log")]) == pod]
    if earlier and not cause:
        raise SystemExit(f"{len(earlier)} earlier declared runs of pod {pod}: a rerun needs --rerun-cause")
    if cause and not (out / "rerun.json").exists():
        from tok_probes import write_report_once
        write_report_once(out / "rerun.json", dict(kind=f"{PROBE}-rerun", pod=pod, cause=cause, earlier=earlier, abandoned=sorted(abandoned),
                                                   code_digest=digest, rule_sha256=rule_sha256()))
    return [k for k in PODS[pod] if not state[k]["final"] and k not in named]


def run_preflight(args) -> int:
    from tok_probes import environment, write_report_once
    rule = check_declared(args.declared_sha)
    store = open_store(args.store)
    if store.exists(f"{args.prefix.rstrip('/')}/verdict.json"):
        raise SystemExit("the verdict stands: this read is finished (write-once)")
    todo = check_rerun(store, args.prefix, args.pod, code_digest(), environment(), args.rerun_cause, Path(args.out_dir),
                       tuple(args.abandoned_run or ()), tuple(args.recover or ()))
    Path(args.todo_file).write_text(" ".join(str(k) for k in todo))
    write_report_once(Path(args.out_dir) / "preflight.json", dict(kind=f"{PROBE}-preflight", pod=args.pod, declared_rule_sha256=rule,
                                                                   code_digest=code_digest(), recover=sorted(args.recover or ()), todo=todo))
    print(json.dumps(dict(preflight="clear", pod=args.pod, draws_to_read=len(todo), code_digest=code_digest())), flush=True)
    return 0


def run_start(args) -> int:
    from datetime import datetime, timezone
    import tok_rt_read as T
    from tok_probes import environment
    store = open_store(args.store)
    base = args.prefix.rstrip("/") + "/"
    pod = pod_of_run(args.run)
    if pod is None:
        raise SystemExit(f"--run {args.run}: <UTC>p<pod>")
    rerun = Path(args.out_dir) / "rerun.json"
    known = set(json.loads(rerun.read_bytes()).get("earlier", [])) if rerun.exists() else set()
    key = f"{base}started/v1-{code_digest()}-{args.run}.json"
    others = [m["key"] for m in T.started_markers(store, base) if pod_of_run(m["run"]) == pod and m["key"] not in known]
    if store.exists(key) or others:
        raise SystemExit(f"{key if store.exists(key) else others[0]}: another start of pod {pod}'s read")
    store.put(key, json.dumps(dict(kind=f"{PROBE}-started", pod=pod, run=args.run, code_digest=code_digest(), rule_sha256=rule_sha256(),
                                   environment=environment(), started_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")),
                              indent=1, sort_keys=True).encode())
    others = [m["key"] for m in T.started_markers(store, base) if pod_of_run(m["run"]) == pod and m["key"] not in known and m["key"] != key]
    if others:
        raise SystemExit(f"{others[0]}: another start of pod {pod}'s read at the same time")
    print(json.dumps(dict(started=key)), flush=True)
    return 0


def run_others(args) -> int:
    store = open_store(args.store)
    voided = store.list(f"{args.prefix.rstrip('/')}/void/")
    if voided:
        raise SystemExit(f"{voided[0]}: the read is void; this pod stops")
    print(json.dumps(dict(others="clear")), flush=True)
    return 0


def upload_rank(rel: str) -> tuple:
    """A recovery's mark first, then inside a draw its shard, control.json last (the draw's commit key); verdict.json last of all."""
    name = rel.split("/")[-1]
    return ((0 if name == "recovered-from.json" else 3 if name.startswith("run-draw") else 4 if name == "control.json"
             else 9 if name == "verdict.json" else 1), rel)


def ordered_uploads(out_dir: Path, prefix: str) -> list[tuple[Path, str]]:
    paths = [q for q in Path(out_dir).rglob("*") if q.is_file() and q.suffix == ".json" and ".tmp" not in q.name]
    rels = sorted((str(q.relative_to(out_dir)) for q in paths), key=upload_rank)
    return [(Path(out_dir) / rel, f"{prefix.rstrip('/')}/{rel}") for rel in rels]


def run_upload(args) -> int:
    store = open_store(args.store)
    keys = ordered_uploads(Path(args.out_dir), args.prefix)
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
    """A seen draw's first read stands (the stacked read's ``recover-draw``): only after the declared preflight that names it; its shard
    from the source; its control re-run on that shard if none stands; a resumed upload, control.json last. Nothing is read again."""
    from tok_probes import write_report_once
    import types
    rule = check_declared(args.declared_sha)
    pre = Path(args.preflight_file)
    if not pre.exists():
        raise SystemExit("recover-draw runs only after the declared preflight")
    body = json.loads(pre.read_bytes())
    if body.get("declared_rule_sha256") != rule or args.source.strip("/") not in [x.strip("/") for x in body.get("recover", [])]:
        raise SystemExit(f"the preflight did not clear {args.source} under the declared rule")
    store = open_store(args.store)
    base = args.prefix.rstrip("/") + "/"
    m = re.fullmatch(r"(?:partial/\d{8}T\d{6}Zp[01]/draw|draws/draw)(\d+)", args.source.strip("/"))
    if not m or int(m.group(1)) != args.draw:
        raise SystemExit(f"--from {args.source} is not draw {args.draw}")
    k = args.draw
    if store.exists(f"{base}draws/draw{k}/control.json"):
        raise SystemExit(f"draw {k} is final")
    files = {}
    for loc in dict.fromkeys((args.source.strip("/"), f"draws/draw{k}")):
        folder = f"{base}{loc}/"
        for key in store.list(folder):
            name = key[len(folder):]
            if "/" in name or not (name.startswith("run-draw") or name == "control.json"):
                continue
            data = store.get(key)
            if name in files and files[name] != data:
                raise SystemExit(f"{name}: two stored copies with other bytes")
            files[name] = data
    if f"run-draw{k}.json" not in files:
        raise SystemExit(f"draw {k}: no shard to recover from")
    out = Path(args.out_dir) / f"draw{k}"
    out.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (out / name).write_bytes(data)
    write_report_once(out / "recovered-from.json", dict(kind=f"{PROBE}-recovered", source=args.source.strip("/"), copied=sorted(files)))
    if "control.json" in files:
        first = json.loads(files["control.json"])
        if first.get("code_digest") != code_digest():
            raise SystemExit(f"draw {k}: its stored control.json was written by other code")
        code = 0 if first.get("reproduced") is True else 3
    else:
        code = run_control(types.SimpleNamespace(store=args.store, plan=args.plan, entries=args.entries, draw=k, dir=str(out),
                                                 output_file=str(out / "control.json"), smoke=False, void_prefix=args.void_prefix))
    up = run_upload(types.SimpleNamespace(store=args.store, out_dir=str(out), prefix=f"{base}draws/draw{k}", partial=False, resume=True))
    return code or up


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
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sentence-set")
    s.add_argument("--output-file", required=True)
    dr = sub.add_parser("dry-run")
    i = sub.add_parser("inputs")
    i.add_argument("--expect-gpu")
    i.add_argument("--set-file", required=True)
    i.add_argument("--upload-set", action="store_true")
    e = sub.add_parser("entries")
    e.add_argument("--output-file", required=True)
    e.add_argument("--extra-file", required=True)
    e.add_argument("--smoke", action="store_true")
    e.add_argument("--store-key")
    e.add_argument("--extra-key")
    pl = sub.add_parser("plan")
    pl.add_argument("--output-file", required=True)
    pl.add_argument("--smoke", action="store_true")
    pl.add_argument("--store-key")
    pre = sub.add_parser("preflight")
    pre.add_argument("--declared-sha", required=True)
    pre.add_argument("--prefix", required=True)
    pre.add_argument("--pod", type=int, required=True, choices=sorted(PODS))
    pre.add_argument("--out-dir", required=True)
    pre.add_argument("--todo-file", required=True)
    pre.add_argument("--rerun-cause")
    pre.add_argument("--abandoned-run", nargs="*")
    pre.add_argument("--recover", nargs="*")
    st = sub.add_parser("start")
    st.add_argument("--prefix", required=True)
    st.add_argument("--run", required=True)
    st.add_argument("--out-dir", required=True)
    rd = sub.add_parser("run-draw")
    rd.add_argument("--draw", type=int, required=True)
    rd.add_argument("--plan", required=True)
    rd.add_argument("--entries", required=True)
    rd.add_argument("--extra-cache-key", required=True)
    rd.add_argument("--extra-cache-sha256", required=True)
    rd.add_argument("--output-dir", required=True)
    rd.add_argument("--device", default="cuda")
    rd.add_argument("--smoke", action="store_true")
    c = sub.add_parser("control")
    c.add_argument("--draw", type=int, required=True)
    c.add_argument("--plan", required=True)
    c.add_argument("--entries", required=True)
    c.add_argument("--dir", required=True)
    c.add_argument("--output-file", required=True)
    c.add_argument("--smoke", action="store_true")
    c.add_argument("--void-prefix")
    sc = sub.add_parser("smoke-check")
    sc.add_argument("--output-file", required=True)
    sc.add_argument("--device", default="cuda")
    u = sub.add_parser("upload")
    u.add_argument("--out-dir", required=True)
    u.add_argument("--prefix", required=True)
    u.add_argument("--partial", action="store_true")
    u.add_argument("--resume", action="store_true")
    r = sub.add_parser("recover-draw")
    r.add_argument("--prefix", required=True)
    r.add_argument("--from", dest="source", required=True)
    r.add_argument("--draw", type=int, required=True)
    r.add_argument("--plan", required=True)
    r.add_argument("--entries", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--declared-sha", required=True)
    r.add_argument("--preflight-file", required=True)
    r.add_argument("--void-prefix")
    v = sub.add_parser("verdict")
    v.add_argument("--prefix", required=True)
    v.add_argument("--declared-sha", required=True)
    v.add_argument("--output-file", required=True)
    v.add_argument("--bootstrap", type=int, default=BOOT)
    pw = sub.add_parser("power", help="the planning model's simulated level and power (rule section 4); no store")
    pw.add_argument("--reps", type=int, default=1000)
    pw.add_argument("--boot", type=int, default=1000)
    pw.add_argument("--output-file", required=True)
    ot = sub.add_parser("others")
    ot.add_argument("--prefix", required=True)
    ot.add_argument("--run", required=True)
    log = sub.add_parser("upload-log")
    log.add_argument("--file", required=True)
    log.add_argument("--key", required=True)
    ex = sub.add_parser("exists")
    ex.add_argument("--key", required=True)
    ix = sub.add_parser("index-sha")
    ix.add_argument("--key", required=True)
    for q in (s, dr, i, e, pl, pre, st, rd, c, sc, u, r, v, ot, log, ex, ix):
        q.add_argument("--store", default="r2")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return {"sentence-set": run_sentence_set, "dry-run": run_dry_run, "inputs": run_inputs, "entries": run_entries, "plan": run_plan,
            "preflight": run_preflight, "start": run_start, "run-draw": run_draw, "control": run_control, "smoke-check": run_smoke_check,
            "upload": run_upload, "recover-draw": run_recover_draw, "verdict": run_verdict, "power": run_power, "others": run_others,
            "upload-log": run_upload_log, "exists": run_exists, "index-sha": run_index_sha}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
