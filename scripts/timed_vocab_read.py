"""Timed vocabulary read (rule DRAFT: ``reports/timed_vocab_rule.md``): may RC0 take the vocabulary fixes when each added sign gets its own
time? The stacked read (2026-12-23) found official + finger filter F + vocabulary fixes V non-inferior on every likelihood and BLEU guard, but
V crossed the wrist floor: V adds signs at the same predicted sentence length, so signing gets denser and the wrists faster. V_t keeps V's
words and gives each added sign its own time (``signtranslator.generation.timed_vocabulary.timed_frames``: the form is lengthened so its
lexical density never rises above the official form's and no official sign loses frames). Eval only: nothing trains; the only generation is
the word caches of the entries the stacked read's caches lack (the official recipe, the same draws and seeds).

**The rule is ``reports/timed_vocab_rule.md``.** A declared read refuses to start unless that file exists, does not read as a draft in its
first 4,000 bytes, and its SHA-256 is the one the job is given (``TV_DECLARED``). This code computes the rule's conditions and changes none.

**Forms** (``FORMS``; every one composed by the stacked read's engine at its own frame count, ``compose_at``; F, the finger filter E of
candidate_v1, on every form but B):
- ``B``: the official form at predicted timing (the stacked read's B);
- ``B+F+Vt``: candidate_v1's words (gate v1's free fixes and admitted entries, no spelling) at the timed length: the decision arm;
- ``B+F+V``: the same words at the official length (the stacked read's B+F+V, report only: what the timing changes);
- ``B+F+Vt+M``: the modality mapping on the union of gates v1 and v2's targets, timed (report only);
- ``B+F+t``: the official words at B+F+Vt's frames (report only: the timing without V's words).
Each form's blank is the blank at that form's own length (``stacked_read.read_forms``): duration-matched per form and sentence.

**Sentences** (``sentence-set``): OpenASL v1.0 captions outside every text and video the modality read excluded (``modality_read.EXCLUDED``,
YouTube-ASL's and every project manifest's videos) and outside the modality read's 600 (set ``e1d6c3a8``), 3-40 tokens, one per normalised
text, in the order of SHA-256('timed-vocab-read|' + clip id), at most 2 per video, the first ``SET_SENTENCES``. No arm filter: the pool-wide
effect is the estimand. A second, separately pinned stratum (``draw_changed``, ``CHANGED_SENTENCES``) of captions V changes gives the
changed-subset guard its power; it never enters the pooled primary.

**Draws** 201-232 (the stacked read's), each draw's cache two pinned parts: the stacked read's stored cache (declared reuse: the same
sampling code, recipe, seeds and entries) and this read's extra cache of every entry it lacks, built here. The modality read (stopped
2026-12-23 19:48 UTC) is not used for caches. Five pods (``PODS``).

**Verdict**: B+F+Vt against B, paired per draw and sentence; every bound the two-way bootstrap over the 32 draws and the set's videos
(``modality_read.resamples``/``twoway``). Primary (natural set): likelihood margin over each form's own blank, non-inferiority at -0.015
nats; guards: the same margin on every sentence V changes (both strata) at -0.03 nats, sentence-specific margin, recogniser v2 spotting (own
minus next-sentence recall), BLEU, the wrist floor. Report only: B+F+V against B, B+F+Vt against B+F+V, B+F+Vt+M, B+F+t, raw own and blank
differences, and the density read.

    python scripts/timed_vocab_read.py derive --output-file F                    How2Sign c02/c04 train text only: the rule's derivation
    python scripts/timed_vocab_read.py motion-check --draws 201,202 --sentences 800 --output-file F    train sentences, motion only, no instrument
    python scripts/timed_vocab_read.py sentence-set --output-file F
    python scripts/timed_vocab_read.py dry-run                                   real R2, read-only: counts only
    python scripts/timed_vocab_read.py inputs --expect-gpu NVIDIA_L40S --set-file W/set.json [--upload-set]
    python scripts/timed_vocab_read.py entries --output-file W/entries.json --extra-file W/extra.json [--smoke] [--store-key K --extra-key K2]
    python scripts/timed_vocab_read.py plan --output-file W/plan.json [--smoke] [--store-key K]
    python scripts/timed_vocab_read.py preflight --declared-sha SHA --prefix D --pod 0 --out-dir W/out --todo-file W/todo.txt
    python scripts/timed_vocab_read.py start --prefix D --run <UTC>p0 --out-dir W/out
    python scripts/timed_vocab_read.py run-draw --draw K --plan P --entries E --extra-cache-key K --extra-cache-sha256 S --output-dir W/out/draw<K>
    python scripts/timed_vocab_read.py control --draw K --plan P --entries E --dir W/out/draw<K> --output-file W/out/draw<K>/control.json
    python scripts/timed_vocab_read.py verdict --declared-sha SHA --prefix D --output-file W/verdict/verdict.json
    python scripts/timed_vocab_read.py power --output-file F                     the planning model's simulated level and power
"""
from __future__ import annotations

import argparse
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
import vocab_gate as G  # noqa: E402
import vocab_gate_v2 as G2  # noqa: E402
from signtranslator.generation import timed_vocabulary as TVL  # noqa: E402

PROBE = "timed-vocab-read"
JOB_FILE = "runpod/fleet/timed_vocab_read.sh"
RULE = ROOT / "reports" / "timed_vocab_rule.md"
EXTRA_FILES = (JOB_FILE, "reports/timed_vocab_rule.md", M.CANDIDATE_FILE)
O = G.O
R20 = f"{O}/round20"
PREFIX = f"{R20}/timed-vocab-read"
# ---- the sentence source, every excluded text, and the modality read's set ----------------------------------------------------
OPENASL = M.OPENASL
MODALITY_SET = (M.SET_KEY, M.SET_SHA)                                   # the modality read's 600: their texts are excluded
STACKED_ENTRIES = M.STACKED_ENTRIES
STACKED_ENTRY_COUNT = 794
SET_NAME = "openasl-unread-pool"
SET_SALT = "timed-vocab-read"
SET_SENTENCES = 800
PER_VIDEO = 2
MIN_TOKENS, MAX_TOKENS = M.MIN_TOKENS, M.MAX_TOKENS
SET_KEY = f"{PREFIX}/inputs/fresh-set.json"
SET_SHA = "790dc77ddc9eb8c08124e4aa32d7278bbf7248f6e1193ac6c14c2a6aa349ceca"   # `sentence-set`, built 2026-12-23 from the pinned inputs
#: The changed stratum (S1 of the review): fresh OpenASL captions V changes, outside the natural set's sentences and videos, for the
#: changed-subset guard only (never in the pooled primary).
CHANGED_NAME = "openasl-v-changed"
CHANGED_SALT = "timed-vocab-read|changed"
CHANGED_SENTENCES = 370
CHANGED_KEY = f"{PREFIX}/inputs/changed-set.json"
CHANGED_SHA = "8620e2220ba760f2146d6678625ba682622d8aae6b8acc3b7b8bf16f470aabb6"   # `sentence-set`, built 2026-12-23 from the pinned inputs
STRATA = ("natural", "changed")
# ---- forms ---------------------------------------------------------------------------------------------------------------------
FORMS = ("B", "B+F+V", "B+F+Vt", "B+F+Vt+M", "B+F+t")
DECISION = ("B+F+Vt", "B")                           # the arm, against the official form
SELECTION = {"B": "O", "B+F+V": "A", "B+F+Vt": "A", "B+F+Vt+M": "A+M", "B+F+t": "O"}   # modality_read.arm_options' selections
TIMED = ("B+F+Vt", "B+F+Vt+M")                       # frames by the rule; B+F+t: the official words at B+F+Vt's frames (report only)
FILTERED = ("B+F+V", "B+F+Vt", "B+F+Vt+M", "B+F+t")
STRATUM_FORMS = {"natural": FORMS, "changed": ("B", "B+F+Vt", "B+F+t")}
DRAWS = tuple(range(201, 233))
PODS = {p: DRAWS[p::5] for p in range(5)}                # 7, 7, 6, 6, 6 draws: five L40S at $5.45/h
SMOKE_DRAW = 201
SMOKE_SENTENCES = 5
CACHE_N = 16
CACHE_PARTS = ("stacked", "extra")
#: The stacked read's caches are reused, not regenerated: their sampling code is unchanged since the stacked read's code (2c7471d), so a cache
#: of the same entry, draw, seeds and recipe made now is the same draw of the generator (GPU nondeterminism aside). The plan refuses unless
#: every file of the sampling path still has the SHA-256 it had at 13ea125 (reports/timed_vocab_rule.md section 4).
SAMPLING_SHA = {
    "scripts/round20_word_cache.py": "5df18c6559786a1110ea4c51b5e2b03dfeff2392da8f4c579124a3c032d05f61",
    "scripts/round20_lib.py": "85e478f6bfab50055cd646e92d53577f6a8a460f399e755c34648389c7894d88",
    "scripts/evaluate_text_to_motion.py": "a5d43d13a77772282ad73db53abce5ab11bc9de65ad443311ea8aecaea948403",
    "scripts/exposure_diagnostic.py": "8382c43cbdc022ffd2d1d0cf3a27d22161759b55f2d668cfe88939d8d762d13d",
    "scripts/validate_sign_recognizer.py": "bec36c011dc9b85f669840db620d99f866ce0e431e4e27a99ccdbe6fee082bd7",
    "signtranslator/generation/motion_rvq.py": "c4b8588c4f97c4863de71659f9e198bcf14445ab1eed455f6308b388bedf09db",
    "signtranslator/generation/rerank.py": "ef399f4974797659d46e046704b15e07979ef64571c672ca7a808d42987d64c3",
}
SAMPLING_PATH = tuple(SAMPLING_SHA)
RECIPE_KEYS = M.RECIPE_KEYS
# ---- the rule's constants (reports/timed_vocab_rule.md); changed only before the declaration -------------------------------------
NI_MARGIN = .015
SPECIFIC_MARGIN = .015
BLEU_MARGIN = .50
SPOT_FLOOR = -.02
CHANGED_MARGIN = .03                                 # the changed-subset guard: likelihood margin on the sentences V changes (both strata)
ALPHA = .025
BOOT = 10000
LIKELIHOOD_TOLERANCE = 1e-3
EMPTY_DENSITY = TVL.EMPTY_DENSITY
READ_KEYS = ("hypothesis", "own", "deranged", "tokens", "blank_own", "recall", "recall_mismatched", "wrist")
KEPT_FOLDERS = ("smoke", "partial", "logs", "void", "started", "inputs", "caches", "draws")
DECLARED_LINE = S.DECLARED_LINE
NOT_DECIDED = "eval only: the declared rule's outcome, computed here; nothing trains"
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
        raise SystemExit("no declared rule: set TV_DECLARED to the SHA-256 of reports/timed_vocab_rule.md")
    return T.check_declared(sha, rule=rule)


# ---- the store: what this read may open ----------------------------------------------------------------------------------------

def allowed(key: str) -> bool:
    """Under round20/: this read's prefix; D20, C20 and the rater draw (texts only, for exclusion); the stacked read's set and entry list and
    its stored word caches of draws 201-232; the modality read's set (its texts are excluded); both gates and their void folders; a10's stored D20 cache and shard (the engine's reproduction check). Nothing else under
    round20/: no draw, consensus, log, plan or verdict of another read; no reserve. FLORES devtest: its metadata only."""
    if "reserve" in key.lower():
        return False
    if key.startswith("acquisition/2026-10-30-v1/2m-flores-asl/files/data/devtest/"):
        return key == M.FLORES_DEVTEST[0]
    if not key.startswith(f"{R20}/"):
        return True
    m = STACKED_CACHE.match(key)
    if m:
        return int(m.group(1)) in DRAWS
    exact = {G.D20[0], M.C20[0], G.RATER_EXPORT[0], S.SET_KEY, STACKED_ENTRIES[0], MODALITY_SET[0], M.GATE_V1[0],
             M.GATE_V2[0], S.A10_SHARD[0]}
    prefixes = (f"{PREFIX}/", f"{G.PREFIX}/void/", f"{G2.PREFIX}/void/", S.A10_CACHE[0].rsplit("/", 1)[0] + "/")
    return key in exact or key.startswith(prefixes)


class Store(M.Store):
    """The read's store: every read checked by ``allowed``; writes only under ``PREFIX``."""

    def _check(self, key: str) -> None:
        if not allowed(key):
            raise SystemExit(f"{key}: outside what the timed vocabulary read may open")

    def list(self, prefix: str) -> list[str]:
        self._check(prefix)
        return [k for k in self._store.list(prefix) if allowed(k)]

    def put(self, key: str, payload: bytes):
        if not key.startswith(f"{PREFIX}/"):
            raise SystemExit(f"{key}: the timed vocabulary read writes only under {PREFIX}/")
        return self._store.put(key, payload)


def open_store(spec: str) -> Store:
    from train_text_to_motion import make_store
    return Store(make_store(spec))


# ---- the fresh sentences -----------------------------------------------------------------------------------------------------

def exclusions(store) -> tuple[dict, set]:
    """The modality read's exclusions (``modality_read.exclusions``: every pinned source's texts, YouTube-ASL's and the project manifests'
    videos) plus the modality read's own 600 texts (its stored set, pinned)."""
    from round20_lib import text_key
    texts, videos = M.exclusions(store)
    modal = json.loads(G.pinned(store, MODALITY_SET))
    texts["modality-set"] = {text_key(r["text"]) for r in modal["records"]} - {""}
    if len(texts["modality-set"]) != M.SET_SENTENCES:
        raise SystemExit(f"the modality set holds {len(texts['modality-set'])} texts, not {M.SET_SENTENCES}")
    return texts, videos


def eligible(rows: list[dict], texts: dict, videos: set) -> tuple[list[dict], dict]:
    """(eligible rows in OpenASL order, counts). Dropped in order: a YouTube-ASL or project-manifest video, an empty text, a repeated text,
    any excluded text (counted per source), a length outside 3-40 tokens. No arm filter."""
    from round20_lib import text_key
    from signtranslator.generation.compositional import normalise
    counts = dict(rows=len(rows), video_excluded=0, empty=0, duplicate=0, excluded_text=0, length=0, pool=0,
                  by_source={k: 0 for k in texts})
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
        out.append(r)
    return out, counts


def draw_set(rows: list[dict], n: int = SET_SENTENCES, per_video: int = PER_VIDEO, salt: str = SET_SALT) -> list[dict]:
    """The first ``n`` rows in the order of SHA-256(salt | OpenASL clip id), at most ``per_video`` per video."""
    from collections import Counter
    order = sorted(rows, key=lambda r: hashlib.sha256(f"{salt}|{r['vid']}".encode()).hexdigest())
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
    return dict(kind=f"{PROBE}-sentence-set", set=SET_NAME, source="OpenASL v1.0 English captions (CC BY-NC-ND 4.0, research use)",
                rule=("OpenASL captions outside YouTube-ASL's videos and every video of r10, r14b and r19; one row per normalised text; no text of "
                      f"{', '.join(M.EXCLUDED)} or of the modality read's set ({M.SET_SHA[:8]}); {MIN_TOKENS}-{MAX_TOKENS} tokens; ordered by "
                      f"SHA-256('{SET_SALT}|' + clip id), at most {PER_VIDEO} per video, the first {SET_SENTENCES}"),
                pins=dict(openasl=OPENASL[1], youtube_asl_ids=M.YOUTUBE_ASL_IDS[1], modality_set=MODALITY_SET[1],
                          excluded={k: p[1] for k, (p, _) in M.EXCLUDED.items()}),
                counts=counts, sentences=len(chosen), videos=len({r["yid"] for r in chosen}),
                records=[dict(id=f"openasl-{r['vid']}", text=r["raw-text"], video=r["yid"], split=r["split"]) for r in chosen])


def set_bytes(payload: dict) -> bytes:
    return json.dumps(payload, indent=1, sort_keys=True).encode()


def pool(store) -> tuple[list[dict], dict]:
    texts, videos = exclusions(store)
    return eligible(M.openasl_rows(G.pinned(store, OPENASL)), texts, videos)


def build_set(store) -> tuple[bytes, dict]:
    rows, counts = pool(store)
    return set_bytes(set_payload(draw_set(rows), counts)), counts


def load_set(store) -> dict:
    if SET_SHA == "PENDING":
        raise SystemExit("SET_SHA is not pinned: run sentence-set and commit its SHA-256 before any job")
    return json.loads(G.pinned(store, (SET_KEY, SET_SHA)))


def v_changes(text: str, res: dict) -> bool:
    """V (candidate_v1's options) changes the official word plan of ``text`` (text only)."""
    return M.selection(text, res["r10"], res["options"]["O"])[1] != M.selection(text, res["r10"], res["options"]["A"])[1]


def draw_changed(rows: list[dict], natural: list[dict], changes, n: int = CHANGED_SENTENCES, per_video: int = PER_VIDEO,
                 salt: str = CHANGED_SALT) -> tuple[list[dict], dict]:
    """(the changed stratum, counts): pool rows outside the natural set's clips whose plan V changes (``changes(text)``), at most
    ``per_video`` per video, the first ``n`` in this order: rows of videos the natural set does not use first, then rows of its videos (the
    disjoint videos run out: 272 of them under the cap), each tier in the order of SHA-256(salt | clip id). A shared video is one cluster of
    the guard's bootstrap."""
    from collections import Counter
    clips, videos = {r["vid"] for r in natural}, {r["yid"] for r in natural}
    counts = dict(in_natural_set=0, unchanged=0, video_cap=0, from_natural_videos=0)
    taken, out = Counter(), []
    for r in sorted(rows, key=lambda r: (r["yid"] in videos, hashlib.sha256(f"{salt}|{r['vid']}".encode()).hexdigest())):
        if r["vid"] in clips:
            counts["in_natural_set"] += 1
            continue
        if taken[r["yid"]] >= per_video:
            counts["video_cap"] += 1
            continue
        if not changes(r["raw-text"]):
            counts["unchanged"] += 1
            continue
        taken[r["yid"]] += 1
        counts["from_natural_videos"] += r["yid"] in videos
        out.append(r)
        if len(out) == n:
            break
    if len(out) != n:
        raise SystemExit(f"{len(out)} changed sentences outside the natural set, not {n}")
    return out, counts


def changed_payload(chosen: list[dict], counts: dict) -> dict:
    return dict(kind=f"{PROBE}-changed-set", set=CHANGED_NAME, source="OpenASL v1.0 English captions (CC BY-NC-ND 4.0, research use)",
                rule=(f"the natural set's pool ({SET_SHA[:8]}) outside its clips, captions whose plan candidate_v1's vocabulary options change, "
                      f"at most {PER_VIDEO} per video, videos the natural set does not use first, each tier ordered by SHA-256('{CHANGED_SALT}|' + "
                      f"clip id), the first {CHANGED_SENTENCES}; for the changed-subset guard only"),
                pins=dict(natural_set=SET_SHA, gate_v1=M.GATE_V1[1]), counts=counts, sentences=len(chosen),
                videos=len({r["yid"] for r in chosen}),
                records=[dict(id=f"openasl-{r['vid']}", text=r["raw-text"], video=r["yid"], split=r["split"]) for r in chosen])


def build_changed(store, res: dict | None = None) -> bytes:
    rows, _ = pool(store)
    res = res or resources(store)
    chosen, counts = draw_changed(rows, draw_set(rows), lambda t: v_changes(t, res))
    return set_bytes(changed_payload(chosen, counts))


def load_changed(store) -> dict:
    if CHANGED_SHA == "PENDING":
        raise SystemExit("CHANGED_SHA is not pinned: run sentence-set and commit its SHA-256 before any job")
    return json.loads(G.pinned(store, (CHANGED_KEY, CHANGED_SHA)))


def load_records(store) -> list[dict]:
    """The read's sentences: the natural set (stratum ``natural``), then the changed stratum (``changed``)."""
    return ([dict(r, stratum="natural") for r in load_set(store)["records"]]
            + [dict(r, stratum="changed") for r in load_changed(store)["records"]])


def run_sentence_set(args) -> int:
    store = open_store(args.store)
    data, _ = build_set(store)
    changed = build_changed(store)
    with open(args.output_file, "xb") as f:
        f.write(data)
    with open(args.output_file + ".changed.json", "xb") as f:
        f.write(changed)
    print(json.dumps(dict(sentence_set=args.output_file, sha256=hashlib.sha256(data).hexdigest(), sentences=SET_SENTENCES,
                          changed_sha256=hashlib.sha256(changed).hexdigest(), changed=CHANGED_SENTENCES)), flush=True)
    return 0


def run_inputs(args) -> int:
    """Before any spend: the GPU type, the set rebuilt to its pin (stored write-once, or the stored one byte-identical), the code digest."""
    import parent_controls as PC
    PC.check_gpu(args.expect_gpu)
    store = open_store(args.store)
    data, _ = build_set(store)
    changed = build_changed(store)
    for key, pin, body in ((SET_KEY, SET_SHA, data), (CHANGED_KEY, CHANGED_SHA, changed)):
        if hashlib.sha256(body).hexdigest() != pin:
            raise SystemExit(f"{key} rebuilt has SHA-256 {hashlib.sha256(body).hexdigest()}, not the pinned {pin}")
        if store.exists(key):
            if store.get(key) != body:
                raise SystemExit(f"{key} stands with other bytes")
        elif args.upload_set:
            store.put(key, body)
    Path(args.set_file).write_bytes(data)
    print(json.dumps(dict(inputs="clear", code_digest=code_digest(), sentence_set=SET_SHA[:8], changed_set=CHANGED_SHA[:8])), flush=True)
    return 0


# ---- timing: each form's words and frames ------------------------------------------------------------------------------------

def plan_weight(words, b: dict, res: dict) -> float:
    """The fitted plan's body weight of ``words``: their isolated annotated weights under the plan model (``round15_stage2.plan_words``, the
    admitted entries' own annotated timing excluded, as ``stacked_read.bundle`` builds it) plus the transitions' (the gap ratio of the
    stage-2 model's timing, as ``round15_stage2._fitted`` uses)."""
    import round15_stage2 as r2
    from signtranslator.generation import compositional_grammar as cg
    if not words:
        return 0.
    return TVL.body_weight(r2.plan_words(list(words), b["plan_model"], res["vocab"])["weights"], cg.gap_ratio(b["model"]["timing"]))


def official_frames(b: dict, text: str) -> int:
    from signtranslator.generation.composition_v2 import predicted_seconds
    return TVL.official_frames(predicted_seconds(b["duration"], text))


def timing_record(text: str, res: dict, b: dict) -> dict:
    """Every form's words and frames for one sentence (text only): B at the official frames; B+F+V at the official frames; the timed forms at
    ``timed_frames`` of their words against the official words; each with its sign count and body weight."""
    sel = {}
    for name in ("O", "A", "A+M"):
        _, words, groups = M.selection(text, res["r10"], res["options"][name])
        if any(g is not None for g in groups):
            raise SystemExit("a spelled word: spelling is off in every form of this read")
        sel[name] = list(words)
    f0 = official_frames(b, text)
    n0, w0 = len(sel["O"]), round(plan_weight(sel["O"], b, res), 6)        # rounded first: the record's weights give its frames exactly
    forms = {}
    for form in FORMS:
        if form == "B+F+t":
            continue
        words = sel[SELECTION[form]]
        n, w = len(words), round(plan_weight(words, b, res), 6)
        frames = TVL.timed_frames(f0, n0, w0, n, w, same=words == sel["O"]) if form in TIMED else f0
        forms[form] = dict(words=words, frames=frames, n=n, w=w)
    forms["B+F+t"] = dict(words=list(sel["O"]), frames=forms["B+F+Vt"]["frames"], n=n0, w=w0)     # timing without V's words
    return dict(official=dict(frames=f0, n=n0, w=w0), forms={f: forms[f] for f in FORMS})


def check_timing(rec: dict) -> list[str]:
    """What must hold of one sentence's timing record: B and B+F+V at the official frames; B+F+V and B+F+Vt the same words; B's words kept in
    order in B+F+V; every timed form's frames ``timed_frames`` of its recorded counts and weights, never fewer than the official frames, its
    density never above B's and its frames per unit of plan weight never below B's."""
    out = []
    off, forms = rec["official"], rec["forms"]
    if forms["B"]["frames"] != off["frames"] or forms["B+F+V"]["frames"] != off["frames"]:
        out.append("an untimed form not at the official length")
    if forms["B+F+V"]["words"] != forms["B+F+Vt"]["words"]:
        out.append("B+F+V and B+F+Vt sign other words")
    if forms["B"]["words"] != [] and not S.is_subsequence(forms["B"]["words"], forms["B+F+V"]["words"]):
        out.append("the official words are not kept in order in B+F+V")
    if len(forms["B"]["words"]) != off["n"]:
        out.append("the official count is not B's")
    if forms["B+F+t"]["words"] != forms["B"]["words"] or forms["B+F+t"]["frames"] != forms["B+F+Vt"]["frames"]:
        out.append("B+F+t is not the official words at B+F+Vt's frames")
    for f in TIMED:
        x = forms[f]
        same = x["words"] == forms["B"]["words"]
        want = TVL.timed_frames(off["frames"], off["n"], off["w"], x["n"], x["w"], same=same)
        if x["frames"] != want or x["n"] != len(x["words"]):
            out.append(f"{f}: not the rule's frames")
        if x["frames"] < off["frames"]:
            out.append(f"{f}: shorter than the official form")
        if off["n"] and x["n"] and not same:
            if x["n"] * off["frames"] > off["n"] * x["frames"]:
                out.append(f"{f}: denser than the official form")
            if x["frames"] * off["w"] < off["frames"] * x["w"] - 1e-6 * off["frames"]:
                out.append(f"{f}: fewer frames per unit of plan weight than the official form")
    return out


def compose_at(b: dict, res: dict, states: dict, words, frames: int, *, margin: float, sample_id: str):
    """(state, plan record) of ``words`` composed at exactly ``frames`` frames: ``stacked_read.compose_one``'s path (``rc_translate.compose``'s),
    the reference length given as frames / 24 so the sign-fitted plan fills exactly ``frames`` (at the official frames this is
    ``compose_one``'s state)."""
    from functools import partial
    import round15_stage2 as r2
    from round20_lib import cached_material
    from signtranslator.generation.compositional import CORE_RULE
    planned = r2.plan_words(list(words), b["plan_model"], res["vocab"])
    job = dict(mode="core_crossfade", words=list(words), generate=planned["generate"], targets=planned["targets"],
               weights=planned["weights"], block="matched")
    cores = partial(r2.sign_core, fractions=b["fractions"], margin=margin, tighten=False)
    material = cached_material(job, states, cores=cores, rule=dict(CORE_RULE, margin=margin))
    state, fp = r2.render_form(material, job, frames / TVL.FPS, b["model"], timing="sign-fitted", total_fit="pad", sample_id=sample_id)
    if fp["frames"] != frames or len(state.timestamps) != frames:
        raise SystemExit(f"composed {fp['frames']} frames, not the planned {frames}")
    return state, dict(frames=fp["frames"], fit=fp["fit"])


def compose_forms(b: dict, res: dict, states: dict, sentences: list[dict], plan: dict, template) -> tuple[dict, dict]:
    """({form: [state per sentence]}, {form: [record per sentence]}): each form's words at its recorded frames (``compose_at``); the finger
    filter on every form but B; a form with no word is the blank at its frames."""
    from signtranslator.generation.composition_v2 import finger_filter_state
    margin = float(plan["base_options"][plan["base_options"].index("--core-margin") + 1])
    hz, order = plan["finger"]
    out, rec = {f: [] for f in FORMS}, {f: [] for f in FORMS}
    for i, s in enumerate(sentences):
        done = {}
        for f in FORMS:
            if f not in STRATUM_FORMS[s.get("stratum", "natural")]:
                out[f].append(None)
                rec[f].append(None)
                continue
            x = s["forms"][f]
            key = (tuple(x["words"]), x["frames"], f in FILTERED)
            if key not in done:
                if x["words"]:
                    st, fp = compose_at(b, res, states, x["words"], x["frames"], margin=margin, sample_id=f"round15-eval-{S.VARIANT}@predicted:{i}")
                    if f in FILTERED:
                        st = finger_filter_state(st, hz, order=order)
                else:
                    st, fp = S.blank_of(template, x["frames"]), dict(frames=x["frames"], fit="empty")
                done[key] = (st, fp)
            st, fp = done[key]
            out[f].append(st)
            rec[f].append(dict(fp, words=list(x["words"]), empty=not x["words"]))
    return out, rec


def read_plan(sentences: list[dict]) -> dict:
    """{form: [sentence indices it is read on]}: B and B+F+Vt on every sentence; every other form of the sentence's stratum
    (``STRATUM_FORMS``) only where its words or frames differ from B+F+Vt's (elsewhere its state is B+F+Vt's, the same words at the same
    frames with the same filter, so B+F+Vt's reads are its own: ``copied_from``). A form outside the stratum is neither composed nor read."""
    out = {f: [] for f in FORMS}
    for i, s in enumerate(sentences):
        t = s["forms"]["B+F+Vt"]
        for f in STRATUM_FORMS[s.get("stratum", "natural")]:
            x = s["forms"][f]
            if f in ("B", "B+F+Vt") or (x["words"], x["frames"]) != (t["words"], t["frames"]):
                out[f].append(i)
    return out


def stratum_maps(kinds: list[str], seed: int = 0) -> tuple[list[int], list[int]]:
    """(deranged, next): per sentence the index whose text is its deranged reference (a derangement, seed ``seed``, within its own stratum)
    and the index whose words are its next-sentence (mismatched) words: the next sentence of its own stratum, cyclically. So the natural set's
    mismatched references come from the natural set only."""
    from sentence_exposure_diagnostic import derangement
    perm, nxt = [None] * len(kinds), [None] * len(kinds)
    for kind in dict.fromkeys(kinds):
        idx = [i for i, k in enumerate(kinds) if k == kind]
        d = derangement(len(idx), seed) if len(idx) > 1 else [0]
        for j, i in enumerate(idx):
            perm[i], nxt[i] = idx[d[j]], idx[(j + 1) % len(idx)]
    return perm, nxt


def read_subsets(store, forms: dict, todo: dict, texts: list[str], device: str, template, kinds: list[str] | None = None) -> dict:
    """``stacked_read.read_forms`` on each form's listed sentences only (``todo``: {form: [indices]}): v1's hypothesis, own and deranged
    reference log-likelihood per token (a derangement, seed 0, within each stratum: ``stratum_maps``; with one stratum, ``read_forms``'s), the
    blank at the form's own length, recogniser v2's own-word and next-sentence recall (the next sentence of its own stratum), the six span
    readings. Translation and likelihood run per block of 32 sentences of
    the whole set (``round15_compose_eval.blocks``), so a form read on every sentence is read exactly as ``read_forms`` reads it."""
    import torch
    import round15_compose_eval as CE
    from pilot_content_check import MIX_SHA
    from score_back_translation import load_translator, reference_log_likelihood, translate
    import sentence_word_spotting as sws
    import validate_sign_recognizer as vsr
    from evaluate_text_to_motion import at_rate
    n = len(texts)
    perm, nxt = stratum_maps(list(kinds or ["natural"] * n))
    kp = json.loads(store.get(f"training-runs/{CE.TRANSLATOR_RUN}/best.json"))["checkpoint_key"]
    translator, kind = load_translator(store, kp, MIX_SHA)
    translator = translator.to(torch.device(device))
    out = {f: [None] * n for f in forms}
    blanks = {}
    for f, states in forms.items():
        for i in todo[f]:
            out[f][i] = dict()
        for group in CE.blocks(todo[f], 32):
            sts = [states[i] for i in group]
            for i, h in zip(group, translate(translator, kind, sts)):
                out[f][i]["hypothesis"] = h
            own = reference_log_likelihood(translator, kind, sts, [texts[i] for i in group])
            wrong = reference_log_likelihood(translator, kind, sts, [texts[perm[i]] for i in group])
            for i, a, w in zip(group, own, wrong):
                out[f][i].update(own=a["per_token"], deranged=w["per_token"], tokens=a["tokens"], frames=len(states[i].timestamps))
                blanks.setdefault((i, len(states[i].timestamps)), None)
    keys = sorted(blanks)
    for start in range(0, len(keys), 32):
        chunk = keys[start:start + 32]
        sts = [S.blank_of(template, frames) for i, frames in chunk]
        for (i, frames), a in zip(chunk, reference_log_likelihood(translator, kind, sts, [texts[i] for i, _ in chunk])):
            blanks[(i, frames)] = a["per_token"]
    for f in forms:
        for i in todo[f]:
            out[f][i]["blank_own"] = blanks[(i, out[f][i]["frames"])]
    del translator
    recogniser, labels, _ = vsr.load_model(store, "sign-recognizer-v2", device)
    index = {g: k for k, g in enumerate(labels)}
    words = [sws.sentence_labels(t, set(labels)) for t in texts]
    for f, states in forms.items():
        for i in todo[f]:
            pred = sws.window_predictions(recogniser, at_rate(states[i], CE.FPS), device, windows=CE.SPOT["windows"], hop=CE.SPOT["hop"],
                                          k=CE.SPOT["top_k"])
            own = sws.score_form([pred], [words[i]], index)[0]
            other = sws.score_form([pred], [words[nxt[i]]], index)[0]
            out[f][i].update(recall=own["recall"], recall_mismatched=other["recall"], wrist=CE.span_readings(states[i]))
    return out


def fill_copies(reads: dict, todo: dict, sentences: list[dict]) -> dict:
    """Every form's reads on every sentence of its stratum: a sentence a form was not read on takes B+F+Vt's reads (its state is B+F+Vt's),
    marked ``copied_from``; a form outside the sentence's stratum is None."""
    out = {}
    for f, rows in reads.items():
        listed = set(todo[f])
        out[f] = [None if f not in STRATUM_FORMS[sentences[i].get("stratum", "natural")] else dict(rows[i]) if i in listed
                  else dict(reads["B+F+Vt"][i], copied_from="B+F+Vt") for i in range(len(rows))]
    return out


# ---- the rule's derivation: How2Sign c02/c04 train text, no instrument -------------------------------------------------------

def train_texts(manifest) -> list[dict]:
    """How2Sign train records of signers c02 and c04 with a text (no evaluation set: D20, C20, the reserve, the 1,000 and the rater draw are
    val records of c01, c03 and c05)."""
    return [dict(sign=r["sign"], text=r["text"], signer=r["signer_component"]) for r in manifest["records"]
            if r.get("corpus") == G.H2S and r.get("partition") == "train" and r.get("signer_component") in ("c02", "c04") and r.get("text")]


def candidate_frames(rec: dict, form: str, b: dict, res: dict) -> dict:
    """The frames of one form's words under each candidate rule the derivation compares: a, each added entry's ASLLRP target seconds plus one
    gap (the in-context sign: ``compositional_grammar.target_seconds``); b, density kept (F0 n / n0); c, plan weight kept (F0 W / W0); d,
    the declared rule (``timed_frames``: the larger of b and c, never shorter); and the untimed form (F0)."""
    from collections import Counter
    from signtranslator.generation import compositional_grammar as cg
    off, x = rec["official"], rec["forms"][form]
    f0, n0, w0, n, w = off["frames"], off["n"], off["w"], x["n"], x["w"]
    added = list((Counter(x["words"]) - Counter(rec["forms"]["B"]["words"])).elements())
    timing = b["model"]["timing"]
    a = max(f0, math.ceil(f0 + TVL.FPS * sum(cg.target_seconds(e, timing, res["vocab"])[0] + float(timing["gap"]) for e in added) - 1e-9))
    return dict(untimed=f0, a=a, b=max(f0, -(-f0 * n // n0)) if n0 else f0, c=max(f0, math.ceil(f0 * w / w0 - 1e-9)) if n0 else f0,
                d=TVL.timed_frames(f0, n0, w0, n, w, same=x["words"] == rec["forms"]["B"]["words"]))


def derivation(recs: list[dict], b: dict, res: dict) -> dict:
    """Text-only figures on the train sentences: the official density's median (``EMPTY_DENSITY``), and per form (V, V+M) over the sentences
    the form changes, each candidate rule's mean density against the official, the share of sentences whose density rises, the share whose
    official signs lose plan scale, and the seconds added."""
    dens = [r["official"]["n"] * TVL.FPS / r["official"]["frames"] for r in recs if r["official"]["n"]]
    out = dict(sentences=len(recs), official_nonempty=len(dens), empty_density=round(float(np.median(dens)), 4),
               official_density_mean=round(float(np.mean(dens)), 4), forms={})
    for form, label in (("B+F+Vt", "V"), ("B+F+Vt+M", "V+M")):
        changed = [r for r in recs if r["forms"][form]["words"] != r["forms"]["B"]["words"]]
        rows = [r for r in changed if r["official"]["n"]]
        cand = [candidate_frames(r, form, b, res) for r in rows]
        d0 = np.array([r["official"]["n"] * TVL.FPS / r["official"]["frames"] for r in rows])
        n = np.array([r["forms"][form]["n"] for r in rows], float)
        scale0 = np.array([r["official"]["frames"] / r["official"]["w"] for r in rows])
        wv = np.array([r["forms"][form]["w"] for r in rows])
        f0 = np.array([r["official"]["frames"] for r in rows], float)
        rules = {}
        for k in ("untimed", "a", "b", "c", "d"):
            fr = np.array([c[k] for c in cand], float)
            d = n * TVL.FPS / fr
            rules[k] = dict(density_mean=round(float(d.mean()), 4), density_ratio=round(float(d.mean() / d0.mean()), 4),
                            rising_share=round(float(np.mean(d > d0 * (1 + 1e-9))), 4),
                            scale_below_share=round(float(np.mean(fr / wv < scale0 * (1 - 1e-9))), 4),
                            seconds_added_mean=round(float(np.mean(fr - f0) / TVL.FPS), 4))
        out["forms"][label] = dict(changed=len(changed), changed_share=round(len(changed) / len(recs), 4), with_official_words=len(rows),
                                   official_density_mean=round(float(d0.mean()), 4), rules=rules)
    return out


def run_derive(args) -> int:
    from tok_probes import write_report_once
    store = open_store(args.store)
    res = M.resources(store)
    b = S.bundle(store, res)
    texts = train_texts(res["manifest"])
    recs = [timing_record(t["text"], res, b) for t in texts]
    out = dict(kind=f"{PROBE}-derivation", source="How2Sign train, signers c02 and c04 (text only; no instrument)", **derivation(recs, b, res),
               duration=dict(intercept=b["duration"]["intercept"], slope=b["duration"]["slope"], records=b["duration"]["records"]),
               model_sha256=b["model"]["sha256"], code_digest=code_digest())
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(derived=args.output_file, empty_density=out["empty_density"])), flush=True)
    return 0


# ---- the motion check: train sentences, motion only (wrist speed), no instrument --------------------------------------------

def motion_check(sentences: list[dict], states_by_draw: dict, b: dict, res: dict, template) -> dict:
    """Per draw and train sentence, the six span readings of B, B+F+V and the timed forms (motion only: no back-translator, no recogniser), and
    their differences against B: per reading, the mean over sentences per draw, the mean over draws and the SD over draws."""
    import round15_compose_eval as CE
    c = M.candidate()
    plan = dict(base_options=["--core-margin", "0.1"], finger=[float(c["finger_filter"]["hz"]), int(c["finger_filter"]["order"])])
    per = {}
    for k, states in states_by_draw.items():
        forms, _ = compose_forms(b, res, states, sentences, plan, template)
        per[k] = {f: [CE.span_readings(s) for s in forms[f]] for f in FORMS}
    out = {}
    for f in FORMS[1:]:
        out[f] = {}
        for rate in CE.SPAN_RATES:
            out[f][rate] = {}
            for side in CE.SPAN_SIDES:
                means = []
                for k in per:
                    d = [a[rate][side] - z[rate][side] for a, z in zip(per[k][f], per[k]["B"])
                         if a[rate][side] is not None and z[rate][side] is not None]
                    means.append(float(np.mean(d)) if d else np.nan)
                out[f][rate][side] = dict(mean=round(float(np.nanmean(means)), 5),
                                          sd_over_draws=round(float(np.nanstd(means, ddof=1)), 5) if len(means) > 1 else None,
                                          per_draw=[round(x, 5) for x in means])
    base = {rate: {side: round(float(np.nanmean([np.nanmean([np.nan if r[rate][side] is None else r[rate][side] for r in per[k]["B"]])
                                                  for k in per])), 5) for side in CE.SPAN_SIDES} for rate in CE.SPAN_RATES}
    return dict(differences=out, base=base, draws=sorted(per), sentences=len(sentences))


def run_motion_check(args) -> int:
    """Train sentences (c02/c04) that V changes, whose every word (all forms) is in the stacked read's caches of the named draws, the first ``--sentences`` in a hashed order: their wrist readings by form (motion only)."""
    from tok_probes import write_report_once
    store = open_store(args.store)
    res = M.resources(store)
    b = S.bundle(store, res)
    draws = [int(x) for x in args.draws.split(",")]
    cached = set(json.loads(G.pinned(store, STACKED_ENTRIES))["entries"])
    texts = sorted(train_texts(res["manifest"]), key=lambda t: hashlib.sha256(f"{SET_SALT}|motion|{t['sign']}".encode()).hexdigest())
    chosen = []
    for t in texts:
        rec = timing_record(t["text"], res, b)
        words = {w for f in FORMS for w in rec["forms"][f]["words"]}
        if rec["official"]["n"] and rec["forms"]["B+F+Vt"]["words"] != rec["forms"]["B"]["words"] and words <= cached:
            chosen.append(dict(id=t["sign"], **rec))
            if len(chosen) == args.sentences:
                break
    template = S.blank_template(store, res["manifest"])
    states_by_draw = {}
    out = None
    for k in draws:
        a_key = f"{S.PREFIX}/caches/draw{k}/index.json"
        sa, _ = S.load_cache_states(store, a_key, hashlib.sha256(store.get(a_key)).hexdigest())
        states_by_draw = {k: sa}
        part = motion_check(chosen, states_by_draw, b, res, template)
        out = part if out is None else merge_motion(out, part)
        del sa, states_by_draw
    write_report_once(Path(args.output_file), dict(kind=f"{PROBE}-motion-check", **out, code_digest=code_digest()))
    print(json.dumps(dict(motion_check=args.output_file, sentences=len(chosen), draws=len(draws))), flush=True)
    return 0


def merge_motion(a: dict, b_: dict) -> dict:
    """Two motion checks of other draws on the same sentences merged (per-draw means joined; the means and SDs recomputed)."""
    out = dict(a, draws=a["draws"] + b_["draws"])
    for f in a["differences"]:
        for rate in a["differences"][f]:
            for side in a["differences"][f][rate]:
                pd = a["differences"][f][rate][side]["per_draw"] + b_["differences"][f][rate][side]["per_draw"]
                out["differences"][f][rate][side] = dict(mean=round(float(np.nanmean(pd)), 5), sd_over_draws=round(float(np.nanstd(pd, ddof=1)), 5),
                                                         per_draw=pd)
    n = len(a["draws"])
    out["base"] = {r: {s: round((a["base"][r][s] * n + b_["base"][r][s] * len(b_["draws"])) / (n + len(b_["draws"])), 5) for s in a["base"][r]}
                   for r in a["base"]}
    return out


# ---- entries, plan -----------------------------------------------------------------------------------------------------------

def resources(store) -> dict:
    return M.resources(store)


def smoke_texts(res: dict, b: dict) -> list[dict]:
    """The smoke's sentences: the first ``SMOKE_SENTENCES`` How2Sign c02 train records, in manifest order, where V adds a sign (so the timed
    form is longer than the official one; no evaluation set)."""
    out = []
    for r in res["manifest"]["records"]:
        if r.get("corpus") == G.H2S and r.get("partition") == "train" and r.get("signer_component") == "c02" and r.get("text"):
            rec = timing_record(r["text"], res, b)
            if rec["official"]["n"] and rec["forms"]["B+F+Vt"]["frames"] > rec["official"]["frames"]:
                out.append(dict(id=f"smoke-{r['sign']}", text=r["text"]))
                if len(out) == SMOKE_SENTENCES:
                    break
    return out


def entries_payload(records: list[dict], res: dict, b: dict, cached: dict, *, smoke: bool) -> tuple[dict, dict]:
    """(entries.json, extra.json): every entry any form signs (with its seconds), each sentence's timing record (words and frames per form);
    the extra list is the entries the stacked read's caches do not hold, built by this read. ``cached``: {"stacked": {entry: seconds}} of
    the stacked entry list; an entry it holds at other seconds refuses."""
    per, entries = [], {}
    for r in records:
        rec = timing_record(r["text"], res, b)
        misses = check_timing(rec)
        if misses:
            raise SystemExit(f"{r['id']}: {misses[0]}")
        stratum = r.get("stratum", "natural")
        per.append(dict(id=r["id"], stratum=stratum, **rec))
        for f in STRATUM_FORMS[stratum]:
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
    payload = dict(kind=f"{PROBE}-entries", smoke=smoke, entries=dict(sorted(entries.items())), extra=sorted(extra), sentences=per,
                   stacked_entries_sha256=STACKED_ENTRIES[1], set_sha256=None if smoke else SET_SHA,
                   changed_sha256=None if smoke else CHANGED_SHA, empty_density=EMPTY_DENSITY)
    return payload, dict(entries=extra)


def cached_lists(store) -> dict:
    return dict(stacked=json.loads(G.pinned(store, STACKED_ENTRIES))["entries"])


def run_entries(args) -> int:
    store = open_store(args.store)
    res = resources(store)
    b = S.bundle(store, res)
    records = smoke_texts(res, b) if args.smoke else load_records(store)
    payload, extra = entries_payload(records, res, b, cached_lists(store), smoke=args.smoke)
    for path, body, key in ((args.output_file, payload, args.store_key), (args.extra_file, extra, args.extra_key)):
        data = json.dumps(body, indent=1, sort_keys=True).encode()
        with open(path, "xb") as f:
            f.write(data)
        if not args.smoke:
            M.store_once(store, key, data)
    print(json.dumps(dict(entries=len(payload["entries"]), extra=len(extra["entries"]))), flush=True)
    return 0


def stacked_complete(index: dict, draw: int) -> list[str]:
    """What must hold of a reused stacked cache: draw ``draw``'s, the stacked entry list (all 794 entries), best of 16 with a chosen sample
    of 16 for every entry, the official recipe."""
    st = index.get("settings") or {}
    misses = []
    if st.get("draw") != draw or st.get("entries_file") != STACKED_ENTRIES[1] or st.get("samples") != CACHE_N or not M.official_recipe(st):
        misses.append("not the stacked read's official best-of-16 cache of this draw")
    rows = index.get("entries") or []
    if len(rows) != STACKED_ENTRY_COUNT or any(str(CACHE_N) not in (r.get("chosen") or {}) for r in rows):
        misses.append("an incomplete cache (an entry missing, or without its best-of-16 choice)")
    return misses


def stored_caches(store, draws) -> dict:
    """{draw: {stacked: SHA-256}} of the stacked read's stored cache index of each draw: every one must stand (write-once) and be complete
    (``stacked_complete``)."""
    out = {}
    for k in draws:
        out[str(k)] = {}
        key = f"{S.PREFIX}/caches/draw{k}/index.json"
        if not store.exists(key):
            raise SystemExit(f"{key} is not stored: the plan waits for the stacked read's cache of draw {k}")
        raw = store.get(key)
        misses = stacked_complete(json.loads(raw), k)
        if misses:
            raise SystemExit(f"{key}: {misses[0]}")
        out[str(k)]["stacked"] = hashlib.sha256(raw).hexdigest()
    return out


def sampling_path_misses(root: Path = ROOT) -> list[str]:
    """The sampling path's files whose SHA-256 is not the pinned one (13ea125): the stacked caches' reuse needs every one unchanged."""
    return [f for f, sha in SAMPLING_SHA.items() if hashlib.sha256((root / f).read_bytes()).hexdigest() != sha]


def make_plan(store, *, smoke: bool = False) -> dict:
    import w2b_finger_read as W2B
    changed = sampling_path_misses()
    if changed:
        raise SystemExit(f"{changed[0]} is not the sampling code the stacked caches were made with: the reuse does not hold")
    c = M.candidate()
    _, _, union = M.gates(store)
    draws = [SMOKE_DRAW] if smoke else list(DRAWS)
    return dict(kind=f"{PROBE}-plan", smoke=smoke, base="official", base_options=W2B.ARMS["official"],
                finger=[float(c["finger_filter"]["hz"]), int(c["finger_filter"]["order"])], forms=list(FORMS), decision=list(DECISION),
                candidate_sha256=M.CANDIDATE_SHA256,
                gates=dict(v1=dict(key=M.GATE_V1[0], sha256=M.GATE_V1[1]), v2=dict(key=M.GATE_V2[0], sha256=M.GATE_V2[1]),
                           union_fix_targets_sha256=union["fix_targets_sha256"]),
                timing=dict(rule="timed_vocabulary.timed_frames", empty_density=EMPTY_DENSITY, duration=list(S.DURATION_PIN),
                            stage2_model=S.MODEL_SHA),
                stacked_entries_sha256=STACKED_ENTRIES[1], caches=stored_caches(store, draws),
                sampling_path=dict(SAMPLING_SHA), draws=draws, set_sha256=None if smoke else SET_SHA,
                changed_sha256=None if smoke else CHANGED_SHA, changed_margin=CHANGED_MARGIN, nmm=False, meaning_guard=False)


def run_plan(args) -> int:
    from tok_probes import write_report_once
    store = open_store(args.store)
    plan = make_plan(store, smoke=args.smoke)
    write_report_once(Path(args.output_file), plan)
    if not args.smoke:
        M.store_once(store, args.store_key, Path(args.output_file).read_bytes())
    print(json.dumps(dict(plan="written", draws=len(plan["draws"]))), flush=True)
    return 0


# ---- the extra cache's folder: caches/draw<K>/, or a declared retry folder ----------------------------------------------------

MAX_RETRY = 9
_STATE_KEY = re.compile(rb'"state_key":\s*"([^"]+)"')


def extra_folders(draw: int, base: str = PREFIX) -> list[str]:
    """The draw's extra-cache folders in order: caches/draw<K>, then the retry folders caches/draw<K>-r1, -r2, ..."""
    return [f"{base}/caches/draw{draw}" + (f"-r{n}" if n else "") for n in range(MAX_RETRY + 1)]


def orphans(store, folder: str) -> list[str]:
    """Sample files in ``folder`` no stored shard file names: left by a shard that stopped after writing them and before its shard file.
    A rerun samples other bits on another device and ``round20_word_cache.py`` refuses them, so such a folder is never built in again."""
    keys = store.list(folder + "/")
    named = set()
    for k in keys:
        if re.fullmatch(re.escape(folder) + r"/shard-\d+-of-\d+\.json", k):
            named |= {m.decode() for m in _STATE_KEY.findall(store.get(k))}
    return sorted(k for k in keys if k.startswith(f"{folder}/states/") and k not in named)


def extra_folder(store, draw: int, base: str = PREFIX) -> tuple[str, bool]:
    """(folder, complete): the lowest-n folder that holds a complete index (complete), else the lowest-n folder a build may use: empty, or
    an unfinished build without orphan sample files (it resumes per shard). A folder with orphans is skipped for the next retry folder."""
    for folder in extra_folders(draw, base):
        if store.exists(f"{folder}/index.json"):
            return folder, True
        if not store.list(folder + "/") or not orphans(store, folder):
            return folder, False
    raise SystemExit(f"draw {draw}: every extra-cache folder up to -r{MAX_RETRY} holds orphan sample files")


def complete_extra(store, draw: int, base: str = PREFIX) -> str | None:
    """The key of the draw's accepted extra-cache index: the lowest-n folder's complete index (none: None)."""
    for folder in extra_folders(draw, base):
        if store.exists(f"{folder}/index.json"):
            return f"{folder}/index.json"
    return None


def run_extra_prefix(args) -> int:
    folder, _ = extra_folder(open_store(args.store), args.draw)
    print(folder, flush=True)
    return 0


# ---- one draw: two cache parts, every form composed and read -----------------------------------------------------------------

def cache_misses(parts: dict, draw: int, needed, *, smoke: bool = False) -> list[str]:
    """What must hold of a draw's cache parts ({part: index}): every one the official recipe at this draw (every recipe key equal across
    parts), the stored parts best of 16, the extra part best of 16 (the smoke's best of 4), no entry in two parts, every needed entry in one."""
    misses = []
    settings = {p: (parts[p].get("settings") or {}) for p in CACHE_PARTS if p in parts}
    if sorted(settings) != sorted(CACHE_PARTS):
        return [f"cache parts {sorted(settings)}, not {list(CACHE_PARTS)}"]
    first = settings["stacked"]
    if any(any(s.get(k) != first.get(k) for k in RECIPE_KEYS) for s in settings.values()):
        misses.append("the cache parts differ in their recipe")
    if any(s.get("draw") != draw for s in settings.values()):
        misses.append("a cache of another draw")
    if not all(M.official_recipe(s) for s in settings.values()):
        misses.append("a cache not of the official recipe")
    want = dict(stacked=CACHE_N, extra=4 if smoke else CACHE_N)
    if any(settings[p].get("samples") != want[p] for p in CACHE_PARTS):
        misses.append("a cache not best of its declared samples")
    held = {p: {r["entry"] for r in parts[p].get("entries") or []} for p in CACHE_PARTS}
    for i, p in enumerate(CACHE_PARTS):
        for q in CACHE_PARTS[i + 1:]:
            if held[p] & held[q]:
                misses.append(f"{sorted(held[p] & held[q])[0]}: in two cache parts")
    union = set().union(*held.values())
    if set(needed) - union:
        misses.append(f"{sorted(set(needed) - union)[0]}: in no cache part")
    return misses


def run_draw(args) -> int:
    from tok_probes import environment, write_report_once
    store = open_store(args.store)
    plan_raw, entries_raw = Path(args.plan).read_bytes(), Path(args.entries).read_bytes()
    plan, entries = json.loads(plan_raw), json.loads(entries_raw)
    if args.draw not in plan["draws"]:
        raise SystemExit(f"draw {args.draw} is not this plan's")
    res = resources(store)
    b = S.bundle(store, res)
    records = smoke_texts(res, b) if args.smoke else load_records(store)
    if [r["id"] for r in records] != [s["id"] for s in entries["sentences"]]:
        raise SystemExit("the entries list is not this set's")
    if [r.get("stratum", "natural") for r in records] != [s.get("stratum", "natural") for s in entries["sentences"]]:
        raise SystemExit("the entries list's strata are not this set's")
    keys = dict(stacked=(f"{S.PREFIX}/caches/draw{args.draw}/index.json", plan["caches"][str(args.draw)]["stacked"]),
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
                        todo, entries["sentences"])
    rows = draw_rows(records, recs, reads)

    def about(key, sha, index):
        st = index["settings"]
        return dict(key=key, sha256=sha, draw=st.get("draw"), samples=st.get("samples"), recipe={k: st.get(k) for k in RECIPE_KEYS},
                    entries_file=st.get("entries_file"), entries_listed=G.canonical_sha256(sorted(r["entry"] for r in index["entries"])))
    shard = dict(kind=f"{PROBE}-draw", draw=args.draw, smoke=args.smoke, plan_sha256=hashlib.sha256(plan_raw).hexdigest(),
                 entries_sha256=hashlib.sha256(entries_raw).hexdigest(), forms=list(FORMS),
                 caches={p: about(*keys[p], indexes[p]) for p in CACHE_PARTS}, set_sha256=None if args.smoke else SET_SHA, rows=rows,
                 code_digest=code_digest(), rule_sha256=rule_sha256(), environment=environment())
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_report_once(out / f"run-draw{args.draw}.json", shard)
    print(json.dumps(dict(draw=args.draw, sentences=len(rows), forms=len(FORMS))), flush=True)       # counts only
    return 0


def draw_rows(records: list[dict], recs: dict, reads: dict) -> list[dict]:
    """The shard's rows: per sentence its id, stratum and the forms of its stratum (composition record and reads)."""
    out = []
    for i, r in enumerate(records):
        stratum = r.get("stratum", "natural")
        out.append(dict(id=r["id"], stratum=stratum, forms={f: dict(recs[f][i], **reads[f][i]) for f in STRATUM_FORMS[stratum]}))
    return out


# ---- per-draw control (structure; nothing here compares with an instrument figure) ----------------------------------------------

def control_rows(shard: dict, plan: dict, entries: dict, *, draw: int, smoke: bool = False, extra_key: str | None = None) -> list[str]:
    """What must hold of one draw's read: its plan, entries, set and order; every cache part this draw's official cache (the stored ones the
    plan's); every form on every sentence with the entries list's words at the entries list's frames; each sentence's timing record holding
    the rule (``check_timing``); finite likelihoods."""
    misses = []
    if shard.get("plan_sha256") != plan.get("_sha256"):
        misses.append("another plan")
    if shard.get("entries_sha256") != entries.get("_sha256"):
        misses.append("another entries list")
    if shard.get("forms") != list(FORMS) or shard.get("draw") != draw or draw not in plan["draws"]:
        misses.append("another draw or other forms")
    if not smoke and (shard.get("set_sha256") != SET_SHA or entries.get("set_sha256") != SET_SHA
                      or entries.get("changed_sha256") != CHANGED_SHA):
        misses.append("another sentence set")
    if entries.get("empty_density") != EMPTY_DENSITY:
        misses.append("another empty-selection density")
    caches = shard.get("caches") or {}
    for part in CACHE_PARTS:
        c = caches.get(part) or {}
        want = 4 if smoke and part == "extra" else CACHE_N
        if c.get("draw") != draw or not M.official_recipe(c.get("recipe") or {}) or c.get("samples") != want:
            misses.append(f"the {part} cache is not this draw's official cache")
    if (caches.get("stacked") or {}).get("sha256") != (plan["caches"].get(str(draw)) or {}).get("stacked"):
        misses.append("the stacked cache is not the plan's")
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
        if want is None or row.get("stratum") != want.get("stratum", "natural") or sorted(forms) != sorted(STRATUM_FORMS[row.get("stratum")]):
            misses.append(f"{row.get('id')}: a form missing, or not its stratum's forms")
            continue
        for m in check_timing(want):
            misses.append(f"{row['id']}: {m}")
        for f, x in forms.items():
            if not all(np.isfinite(float(x.get(k) if x.get(k) is not None else np.nan)) for k in ("own", "deranged", "blank_own")):
                misses.append(f"{row['id']} {f}: a likelihood is missing")
            if x.get("words") != want["forms"][f]["words"]:
                misses.append(f"{row['id']} {f}: other words than the entries list's")
            if x.get("frames") != want["forms"][f]["frames"]:
                misses.append(f"{row['id']} {f}: not at the entries list's frames")
        t = want["forms"]["B+F+Vt"]
        for f in STRATUM_FORMS[row["stratum"]]:
            same = f not in ("B", "B+F+Vt") and (want["forms"][f]["words"], want["forms"][f]["frames"]) == (t["words"], t["frames"])
            x, y = forms[f], forms["B+F+Vt"]
            if bool(x.get("copied_from")) != same:
                misses.append(f"{row['id']} {f}: copied where its state is not B+F+Vt's, or read where it is")
            elif same and any(x.get(k) != y.get(k) for k in READ_KEYS):
                misses.append(f"{row['id']} {f}: its copied reads are not B+F+Vt's")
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
    extra_key = None if args.smoke else complete_extra(open_store(args.store), args.draw)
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
    """Per pod, before anything else: a10's stored D20 composition reproduced by this read's engine (``compose_at`` at the official frames
    in place of ``stacked_read.compose_one``): plan, motion row and the blank's likelihood, with this read's store."""
    import types
    store = open_store(args.store)
    real_store, real_compose = S.open_store, S.compose_one

    def compose_one(b, res, states, text, words, groups, rows, *, margin, cap, sample_id):
        if cap is not None or any(g is not None for g in groups):
            raise SystemExit("the reproduction check composes the official form only")
        return compose_at(b, res, states, words, official_frames(b, text), margin=margin, sample_id=sample_id)
    try:
        S.open_store, S.compose_one = (lambda spec: store), compose_one
        return S.run_smoke_check(types.SimpleNamespace(store=args.store, output_file=args.output_file, device=args.device))
    finally:
        S.open_store, S.compose_one = real_store, real_compose


# ---- the verdict -----------------------------------------------------------------------------------------------------------------

def values(shards: dict, form: str, field: str, idx) -> np.ndarray:
    """(draws, sentences of ``idx``) of one per-sentence field of a form; ``margin`` (own minus the blank at the form's own length),
    ``specific`` (own minus deranged), ``spotting`` (own-word recall minus next-sentence recall: a longer form gets more windows for both)
    and ``density`` (signs per second of the form's frames) are derived."""
    rows = []
    for k in DRAWS:
        vals = []
        for i in idx:
            x = shards[k]["rows"][i]["forms"][form]
            if field == "margin":
                v = None if x.get("own") is None or x.get("blank_own") is None else x["own"] - x["blank_own"]
            elif field == "specific":
                v = None if x.get("own") is None or x.get("deranged") is None else x["own"] - x["deranged"]
            elif field == "spotting":
                v = None if x.get("recall") is None or x.get("recall_mismatched") is None else x["recall"] - x["recall_mismatched"]
            elif field == "density":
                v = TVL.density(len(x["words"]), x["frames"])
            else:
                v = x.get(field)
            vals.append(np.nan if v is None else float(v))
        rows.append(vals)
    return np.asarray(rows, float)


def wrist_means(shards: dict, form: str, idx) -> dict:
    """{rate: {side: the mean over draws of each draw's mean over the sentences of ``idx``}} of a form's six span readings."""
    import round15_compose_eval as CE
    out = {}
    for rate in CE.SPAN_RATES:
        out[rate] = {}
        for side in CE.SPAN_SIDES:
            Mx = np.array([[np.nan if (shards[k]["rows"][i]["forms"][form]["wrist"].get(rate) or {}).get(side) is None
                            else shards[k]["rows"][i]["forms"][form]["wrist"][rate][side] for i in idx] for k in DRAWS], float)
            out[rate][side] = float(np.nanmean(np.nanmean(Mx, 1)))
    return out


def resamples_of(records: list[dict], idx, boot: int):
    """The two-way bootstrap's resamples over the draws and the videos of the sentences ``idx`` (a video's sentences go together)."""
    return M.resamples(len(DRAWS), [records[i]["video"] for i in idx], boot)


def compare(shards: dict, records: list[dict], arm: str, base: str, idx, *, boot: int, report_only: bool) -> dict:
    """One arm against one base on the sentences ``idx``, paired per draw and sentence; every bound the two-way bootstrap over the draws and
    those sentences' videos (one set of resamples for every condition)."""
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
    """The likelihood margin over each form's own blank, arm against base on ``idx``, with the raw own and blank differences."""
    rs = resamples_of(records, idx, boot)

    def diff(field):
        return M.twoway(values(shards, arm, field, idx) - values(shards, base, field, idx), rs, level=ALPHA)
    return dict(arm=arm, base=base, sentences=len(idx), likelihood_margin=diff("margin"), raw_own=diff("own"), raw_blank=diff("blank_own"))


def strata(shards: dict) -> tuple[list[int], list[int]]:
    """(natural, changed): the natural set's sentence indices, and the changed subset's: every changed-stratum sentence and every natural
    sentence whose B+F+Vt words are not B's (text only, the same every draw)."""
    rows = shards[DRAWS[0]]["rows"]
    natural = [i for i, r in enumerate(rows) if r["stratum"] == "natural"]
    changed = [i for i, r in enumerate(rows) if r["stratum"] == "changed"
               or (r["stratum"] == "natural" and r["forms"]["B+F+Vt"]["words"] != r["forms"]["B"]["words"])]
    return natural, changed


def density_read(shards: dict, idx) -> dict:
    """Text only (the same every draw), on the sentences ``idx``: each form's mean density (selected entries per second of its own frames),
    the timed forms' density against B per sentence (never above it by the rule), and each form's mean frames."""
    rows = [shards[DRAWS[0]]["rows"][i] for i in idx]
    out = {}
    for f in FORMS:
        d = np.array([TVL.density(len(r["forms"][f]["words"]), r["forms"][f]["frames"]) for r in rows])
        fr = np.array([r["forms"][f]["frames"] for r in rows], float)
        out[f] = dict(density_mean=round(float(d.mean()), 4), frames_mean=round(float(fr.mean()), 2))
    b = np.array([TVL.density(len(r["forms"]["B"]["words"]), r["forms"]["B"]["frames"]) for r in rows])
    for f in TIMED + ("B+F+V",):
        d = np.array([TVL.density(len(r["forms"][f]["words"]), r["forms"][f]["frames"]) for r in rows])
        changed = np.array([r["forms"][f]["words"] != r["forms"]["B"]["words"] for r in rows])
        out[f].update(changed_share=round(float(changed.mean()), 4), rising_share=round(float(np.mean(d > b + 1e-9)), 4),
                      density_difference=round(float((d - b).mean()), 4))
    return out


def void_reasons(plan: dict, shards: dict, controls: dict, records: list[dict], *, entries_sha256: str | None = None,
                 extra_sha256: str | None = None, extra_keys: dict | None = None) -> list[str]:
    """Why the stored draws cannot be read together: a control that did not hold; a smoke; another plan; not the set's sentences in order
    or strata; another entries list than the stored one; an extra cache built from another entry list than the stored one; any form's
    frames or blank likelihoods differing between draws (another environment)."""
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
        frames = [[r["forms"][f]["frames"] for f in sorted(r["forms"])] for r in sh["rows"]]
        blank = [[r["forms"][f]["blank_own"] for f in sorted(r["forms"])] for r in sh["rows"]]
        if first is None:
            first = (k, blank, frames)
        else:
            if frames != first[2]:
                wrong.append(f"draw {k}: the forms' lengths differ from draw {first[0]}'s")
            if any(abs(a - b) > LIKELIHOOD_TOLERANCE for x, y in zip(blank, first[1]) for a, b in zip(x, y)):
                wrong.append(f"draw {k}: the blank's likelihoods differ from draw {first[0]}'s (another environment)")
    return wrong


def verdict(plan: dict, shards: dict, controls: dict, records: list[dict], set_counts: dict, *, declared: str, boot: int = BOOT,
            entries_sha256: str | None = None, extra_sha256: str | None = None, extra_keys: dict | None = None) -> dict:
    """The rule's verdict (section 5 of reports/timed_vocab_rule.md). ``records``: the natural set, then the changed stratum, each with its
    ``stratum``. Refused: controls under another rule, draws read by more than one code or by other code than this, a draw missing, the sets
    not their declared sizes. Void (written, nothing adopted): a control miss, a smoke, another plan, set, entries list or extra list, an
    environment difference. The pooled primary and its guards read the natural set only; the changed-subset guard reads every sentence V
    changes, in both strata."""
    present = [k for k in DRAWS if k in shards and k in controls]
    other_rule = [k for k in present if controls[k].get("rule_sha256") != declared]
    if other_rule:
        raise SystemExit(f"draw {other_rule[0]}: its control names rule {controls[other_rule[0]].get('rule_sha256')}, not the declared {declared}")
    digests = {controls[k].get("code_digest") for k in present}
    if present and digests != {code_digest()}:
        raise SystemExit(f"the draws were read by code {sorted(map(str, digests))}, not this code {code_digest()}")
    out = dict(kind=f"{PROBE}-verdict", forms=list(FORMS), decision=list(DECISION), candidate="candidate_v1's words with timed vocabulary (V_t)",
               draws=list(DRAWS), draws_read=present, sentences=len(records), code_digest=code_digest(), note=NOT_DECIDED, set_counts=set_counts,
               plan_sha256=plan.get("_sha256"),
               rule=dict(sha256=rule_sha256(), declared_sha256=declared, declared_utc=declared_time(), ni_margin=NI_MARGIN,
                         changed_margin=CHANGED_MARGIN, specific_margin=SPECIFIC_MARGIN, bleu_margin=BLEU_MARGIN, spotting_floor=SPOT_FLOOR,
                         alpha_one_sided=ALPHA, bootstrap=boot, empty_density=EMPTY_DENSITY))
    void = void_reasons(plan, {k: shards[k] for k in present}, controls, records, entries_sha256=entries_sha256, extra_sha256=extra_sha256,
                        extra_keys=extra_keys)
    missing = [k for k in DRAWS if k not in present]
    if void:
        return dict(out, void=True, void_reasons=void, missing_draws=missing, adopted=False,
                    outcome="void: V_t is not adopted; RC0 stays on the official form; not retried")
    if missing:
        raise SystemExit(f"draws {missing[:5]} are not final: no verdict")
    natural, changed = strata(shards)
    n_changed_stratum = sum(r["stratum"] == "changed" for r in records)
    if len(natural) != SET_SENTENCES or n_changed_stratum != CHANGED_SENTENCES:
        raise SystemExit(f"{len(natural)} natural and {n_changed_stratum} changed-stratum sentences, not {SET_SENTENCES} and {CHANGED_SENTENCES}")
    primary = compare(shards, records, *DECISION, natural, boot=boot, report_only=False)
    sub = margin_only(shards, records, *DECISION, changed, boot=boot)
    sub["passes"] = bool(sub["likelihood_margin"]["lower_adjusted"] > -CHANGED_MARGIN)
    checks = dict(primary["checks"], changed_subset=sub["passes"])
    primary = dict(primary, checks=checks, passes=all(checks.values()), superior=bool(all(checks.values()) and
                                                                                     primary["likelihood_margin"]["lower_adjusted"] > 0.),
                   changed_subset=sub)
    report = {"B+F+V against B": compare(shards, records, "B+F+V", "B", natural, boot=boot, report_only=True),
              "B+F+Vt against B+F+V": compare(shards, records, "B+F+Vt", "B+F+V", natural, boot=boot, report_only=True),
              "B+F+Vt+M against B": compare(shards, records, "B+F+Vt+M", "B", natural, boot=boot, report_only=True),
              "B+F+Vt+M against B+F+Vt": compare(shards, records, "B+F+Vt+M", "B+F+Vt", natural, boot=boot, report_only=True),
              "changed: B+F+Vt against B+F+t (V's words at equal timing)": margin_only(shards, records, "B+F+Vt", "B+F+t", changed, boot=boot),
              "changed: B+F+t against B (the timing and F, official words)": margin_only(shards, records, "B+F+t", "B", changed, boot=boot)}
    rs = resamples_of(records, natural, boot)
    levels = {f: M.twoway(values(shards, f, "margin", natural), rs, level=ALPHA) for f in FORMS}
    adopted = primary["passes"]
    return dict(out, void=False, primary=primary, report_only=report, density=density_read(shards, natural),
                changed_sentences=dict(natural=len(changed) - n_changed_stratum, stratum=n_changed_stratum),
                headline=dict(difference=primary["likelihood_margin"], forms=levels, superiority_claimed=primary["superior"]), adopted=adopted,
                estimand=("the pool-wide effect on OpenASL captions outside every excluded text and video (natural set); the changed-subset guard: "
                          "the effect on captions V changes (both strata)"),
                outcome=("B+F+Vt passes: the timed vocabulary fixes may join RC0 (non-inferior" + (", superior" if primary["superior"] else "")
                         + "); a configuration that switches them on must cite this verdict" if adopted
                         else "B+F+Vt fails: RC0 stays on the official form"))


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
    counts = dict(natural=load_set(store)["counts"], changed=load_changed(store)["counts"])
    entries_sha = hashlib.sha256(store.get(f"{base}inputs/entries.json")).hexdigest()
    extra_sha = hashlib.sha256(store.get(f"{base}inputs/extra.json")).hexdigest()
    shards, controls = {}, {}
    for k in DRAWS:
        folder = f"{base}draws/draw{k}/"
        if not store.exists(folder + "control.json"):
            continue
        shards[k] = json.loads(store.get(f"{folder}run-draw{k}.json"))
        controls[k] = json.loads(store.get(folder + "control.json"))
    extra_keys = {k: complete_extra(store, k) for k in DRAWS}
    out = dict(verdict(plan, shards, controls, records, counts, declared=declared, boot=args.bootstrap, entries_sha256=entries_sha,
                       extra_sha256=extra_sha, extra_keys=extra_keys), declared_rule_sha256=declared)
    write_report_once(Path(args.output_file), out)
    print(json.dumps(dict(verdict="written", void=out["void"])), flush=True)          # no figure, no adoption
    return 2 if out["void"] else 0


# ---- power: the planning model from the stacked read's stored verdict ----------------------------------------------------------

#: The stacked read's B+F+V against B (its stored verdict, 359 FLORES sentences x 32 draws): the two-way bootstrap SE and the SD of the 32
#: per-draw means, per condition; BLEU's per-draw SD. ``planning_figures`` turns them into a sentence and a draw component. Spotting
#: (own-word recall minus next-sentence recall) from its stored draws (the verdict's own two-way bootstrap of recall reproduced exactly).
STACKED = dict(sentences=359, draws=32, margin=dict(se=.002434, per_draw_sd=.002224, difference=.006803),
               specific=dict(se=.00348, per_draw_sd=.002326), spotting=dict(se=.001167, per_draw_sd=.003273), bleu_per_draw_sd=.1099,
               changed_share=36 / 359)
#: The stacked read's B+F+V against B on its 36 sentences V changes (its stored draws): the SD over sentences of each sentence's mean over
#: the 32 draws, the residual SD (draw by sentence) and the SD of the 32 per-draw means; the changed-subset guard's planning model.
CHANGED_PLANNING = dict(sentences=36, sentence_mean_sd=.1214, residual_sd=.1006, per_draw_sd=.0157, difference=.0767)
#: OpenASL's share of sentences V changes (``dry-run``, text only), for scaling the sentence component; set before the declaration.
OPENASL_CHANGED_SHARE = .1013


def planning_figures(cond: dict, *, sentences: int, draws: int, inflate: float = 1.) -> dict:
    """(sentence SD, draw SD) of the planning model D = truth + s_i + d_u + e from a stored condition's bootstrap SE and per-draw SD:
    per-draw means vary by d_u and e / sqrt(S) (sd_pd^2 = draw^2 + e^2 / S); the two-way SE^2 = sd_pd^2 / K + s^2 / S. The residual e is
    folded into the draw SD (conservative: it then does not shrink with more sentences). ``inflate`` multiplies the sentence SD."""
    sd_pd, se = cond["per_draw_sd"], cond["se"]
    s2 = max(sentences * (se ** 2 - sd_pd ** 2 / draws), 0.)
    return dict(sentence_sd=float(np.sqrt(s2)) * inflate, draw_sd=float(sd_pd))


def simulate(*, sentences: int, draws: int = len(DRAWS), truth: float = 0., inflate: float = 1., draw_scale: float = 1., reps: int = 500,
             boot: int = 500, seed: int = 0) -> dict:
    """Simulated reads of the planning model, decided as the verdict decides (one set of two-way resamples over draws and videos per read,
    the set's videos laid out as ``M.planned_clusters`` with 70% single-sentence videos): the primary (truth ``truth``), the sentence-specific
    margin (its own figures, correlated 0.7 with the primary, truth 0), spotting (its figures, truth 0) and BLEU (per-draw SD, truth 0). The
    wrist floor is not simulated here (rule section 5 gives its own estimate)."""
    rng = np.random.default_rng(seed)
    clusters = M.planned_clusters(sentences, int(round(sentences * .67)))
    of = np.asarray(clusters)
    figs = {k: planning_figures(STACKED[k], sentences=STACKED["sentences"], draws=STACKED["draws"], inflate=inflate)
            for k in ("margin", "specific", "spotting")}

    def matrix(f):
        s = rng.normal(0, np.sqrt(.2) * f["sentence_sd"], of.max() + 1)[of] + rng.normal(0, np.sqrt(.8) * f["sentence_sd"], len(of))
        return s[None, :] + rng.normal(0, draw_scale * f["draw_sd"], draws)[:, None]
    hits = dict(level=0, p1=0, p2=0, specific=0, spotting=0, bleu=0, joint=0)
    for k in range(reps):
        rs = M.resamples(draws, clusters, boot, seed=k)
        m1 = matrix(figs["margin"])
        lik = M.twoway(truth + m1, rs, level=ALPHA)["lower_adjusted"]
        spec = M.twoway(.7 * m1 / max(figs["margin"]["sentence_sd"], 1e-12) * figs["specific"]["sentence_sd"]
                        + np.sqrt(1 - .49) * matrix(figs["specific"]), rs, level=ALPHA)["lower_adjusted"]
        spot = M.twoway(matrix(figs["spotting"]), rs, level=ALPHA)["ci95"][0]
        bl = rng.normal(0, STACKED["bleu_per_draw_sd"] * np.sqrt(STACKED["sentences"] / sentences), draws)
        bleu = float(np.percentile(bl[rs[0]].mean(1), 100 * ALPHA))
        ok = dict(p1=lik > -NI_MARGIN, specific=spec > -SPECIFIC_MARGIN, spotting=spot > SPOT_FLOOR, bleu=bleu > -BLEU_MARGIN)
        for c, v in ok.items():
            hits[c] += v
        hits["joint"] += all(ok.values())
        hits["level"] += lik > truth
        hits["p2"] += lik > 0
    return dict({k: round(v / reps, 4) for k, v in hits.items()}, sentences=sentences, draws=draws, truth=truth, inflate=inflate,
                draw_scale=draw_scale, reps=reps, boot=boot, figures=figs)


def simulate_changed(*, sentences: int, draws: int = len(DRAWS), truth: float = 0., inflate: float = 1., reps: int = 1000, boot: int = 1000,
                     seed: int = 0, margin: float = CHANGED_MARGIN) -> dict:
    """The changed-subset guard decided as the verdict decides (a two-way bootstrap over draws and videos, a third of the videos holding two
    sentences), on ``CHANGED_PLANNING``: per draw and sentence D = truth + s_i + d_u + e, s_i with the sentence SD (``inflate`` times the
    stacked read's, its residual share removed; 20% shared by a video's sentences), e the residual SD, d_u the per-draw SD at the stacked
    read's 36 sentences, not shrunk (conservative). Returns the pass share, the level (bound above the truth) and the mean SE."""
    p = CHANGED_PLANNING
    rng = np.random.default_rng(seed)
    clusters = M.planned_clusters(sentences, int(round(sentences * .67)))
    of = np.asarray(clusters)
    s_sd = inflate * np.sqrt(max(p["sentence_mean_sd"] ** 2 - p["residual_sd"] ** 2 / p.get("draws", 32), 0.))
    hits, level, ses = 0, 0, []
    for k in range(reps):
        rs = M.resamples(draws, clusters, boot, seed=k)
        sv = rng.normal(0, np.sqrt(.2) * s_sd, of.max() + 1)[of] + rng.normal(0, np.sqrt(.8) * s_sd, len(of))
        D = truth + sv[None, :] + rng.normal(0, p["per_draw_sd"], draws)[:, None] + rng.normal(0, p["residual_sd"], (draws, len(of)))
        r = M.twoway(D, rs, level=ALPHA)
        hits += r["lower_adjusted"] > -margin
        level += r["lower_adjusted"] > truth
        ses.append(r["se"])
    return dict(passes=round(hits / reps, 4), level=round(level / reps, 4), se=round(float(np.mean(ses)), 5), sentences=sentences, truth=truth,
                inflate=inflate, margin=margin, reps=reps, boot=boot)


def run_power(args) -> int:
    from tok_probes import write_report_once
    out = {}
    share = OPENASL_CHANGED_SHARE or STACKED["changed_share"]
    inflate = float(np.sqrt(max(share / STACKED["changed_share"], 1.)))
    for n in [int(x) for x in args.sentences.split(",")]:
        for infl_name, infl in (("stacked", 1.), ("openasl", inflate), ("openasl2", 2 * inflate)):
            for scale in (1., 2.):
                for truth in (0., -.005):
                    out[f"n{n}-{infl_name}-x{scale:g}-truth{truth:g}"] = simulate(sentences=n, truth=truth, inflate=infl, draw_scale=scale,
                                                                                  reps=args.reps, boot=args.boot)
    changed = {}
    for n in [int(x) for x in args.changed.split(",")]:
        for infl in (1., 1.5):
            for truth in (0., -.02, -.025, -.03, -.035):
                changed[f"n{n}-x{infl:g}-truth{truth:g}"] = simulate_changed(sentences=n, truth=truth, inflate=infl, reps=args.reps, boot=args.boot)
    for k, v in changed.items():
        print(k, {x: v[x] for x in ("passes", "level", "se")}, flush=True)
    write_report_once(Path(args.output_file), dict(kind=f"{PROBE}-power", level=ALPHA, margin=NI_MARGIN, inflate=inflate, results=out,
                                                   changed_margin=CHANGED_MARGIN, changed=changed))
    for k, v in out.items():
        print(k, {x: v[x] for x in ("level", "p1", "p2", "specific", "spotting", "bleu", "joint")}, flush=True)
    return 0


# ---- the dry run: real R2, read-only, counts only -----------------------------------------------------------------------------

def run_dry_run(args) -> int:
    """The pool, the set, the entries and the plan's inputs from the real store, read-only: counts only (no text, no instrument). Text-only
    shares over the whole pool (which share each form changes and lengthens) and, per candidate set size, the extra entries a cache needs."""
    store = open_store(args.store)
    rows, counts = pool(store)
    res = resources(store)
    b = S.bundle(store, res)
    cached = cached_lists(store)
    held = set(cached["stacked"])
    sizes = {}
    order_rows = None
    for n in sorted({int(x) for x in args.sizes.split(",")} | {SET_SENTENCES}):
        chosen = draw_set(rows, n=n)
        if n == SET_SENTENCES:
            order_rows = chosen
        recs = [timing_record(r["raw-text"], res, b) for r in chosen]
        words = {w for r in recs for f in FORMS for w in r["forms"][f]["words"]}
        sizes[n] = dict(videos=len({r["yid"] for r in chosen}), entries=len(words), extra=len(words - held),
                        v_changed=round(float(np.mean([r["forms"]["B+F+Vt"]["words"] != r["forms"]["B"]["words"] for r in recs])), 4),
                        v_lengthened=round(float(np.mean([r["forms"]["B+F+Vt"]["frames"] > r["official"]["frames"] for r in recs])), 4),
                        m_changed=round(float(np.mean([r["forms"]["B+F+Vt+M"]["words"] != r["forms"]["B"]["words"] for r in recs])), 4),
                        official_empty=int(sum(1 for r in recs if not r["official"]["n"])),
                        density=dict(B=round(float(np.mean([r["official"]["n"] * 24 / r["official"]["frames"] for r in recs])), 4),
                                     V=round(float(np.mean([r["forms"]["B+F+V"]["n"] * 24 / r["forms"]["B+F+V"]["frames"] for r in recs])), 4),
                                     Vt=round(float(np.mean([r["forms"]["B+F+Vt"]["n"] * 24 / r["forms"]["B+F+Vt"]["frames"] for r in recs])), 4),
                                     VtM=round(float(np.mean([r["forms"]["B+F+Vt+M"]["n"] * 24 / r["forms"]["B+F+Vt+M"]["frames"]
                                                              for r in recs])), 4)),
                        timing_misses=sum(len(check_timing(r)) for r in recs),
                        reads_per_draw={f: len(v) for f, v in read_plan(recs).items()})
    data = set_bytes(set_payload(order_rows, counts))
    stratum, ch_counts = draw_changed(rows, order_rows, lambda t: v_changes(t, res))
    changed_data = set_bytes(changed_payload(stratum, ch_counts))
    nat = [dict(timing_record(r["raw-text"], res, b), stratum="natural") for r in order_rows]
    chg = [dict(timing_record(r["raw-text"], res, b), stratum="changed") for r in stratum]
    allrecs = nat + chg
    words = {w for r in allrecs for f in STRATUM_FORMS[r["stratum"]] for w in r["forms"][f]["words"]}
    todo = read_plan(allrecs)
    both = dict(changed_set_sha256=hashlib.sha256(changed_data).hexdigest(), changed_counts=ch_counts, changed_videos=len({r["yid"] for r in stratum}),
                changed_subset=sum(r["forms"]["B+F+Vt"]["words"] != r["forms"]["B"]["words"] for r in nat) + len(chg),
                changed_stratum_lengthened=sum(r["forms"]["B+F+Vt"]["frames"] > r["official"]["frames"] for r in chg),
                entries=len(words), extra=len(words - held), reads_per_draw={f: len(v) for f, v in todo.items()},
                reads_total=sum(len(v) for v in todo.values()), timing_misses=sum(len(check_timing(r)) for r in allrecs))
    complete = []
    for k in DRAWS:
        key = f"{S.PREFIX}/caches/draw{k}/index.json"
        complete.append(store.exists(key) and not stacked_complete(json.loads(store.get(key)), k))
    print(json.dumps(dict(set_sha256=hashlib.sha256(data).hexdigest(), counts=counts, sizes=sizes, both_strata=both, stacked_entries=len(cached["stacked"]),
                          stacked_caches_complete=sum(complete), candidate=M.candidate()["name"],
                          union_fix_targets=len(res["union"]["fix_targets"])), indent=1), flush=True)
    return 0


# ---- preflight, start markers, first read stands, uploads (the modality read's, for four pods) ---------------------------------

def pod_of_run(run: str) -> int | None:
    m = re.fullmatch(r"\d{8}T\d{6}Zp([0-4])", run)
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
    """As the modality read's: nothing outside the kept folders; no void; a marker of this pod without its log refuses unless named
    abandoned (with 'pod <id>'); any earlier run needs a cause; a seen draw is recovered, never read again; every stored control by this code
    in this environment record. Returns the draws still to read."""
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
        m = re.fullmatch(r"(?:partial/\d{8}T\d{6}Zp[0-4]/draw|draws/draw)(\d+)", source.strip("/"))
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


upload_rank = M.upload_rank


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
    """A seen draw's first read stands (the modality read's ``recover-draw``): only after the declared preflight that names it; its shard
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
    m = re.fullmatch(r"(?:partial/\d{8}T\d{6}Zp[0-4]/draw|draws/draw)(\d+)", args.source.strip("/"))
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
    dv = sub.add_parser("derive")
    dv.add_argument("--output-file", required=True)
    mc = sub.add_parser("motion-check")
    mc.add_argument("--draws", default="201,202,203,204,205")
    mc.add_argument("--sentences", type=int, default=800)
    mc.add_argument("--output-file", required=True)
    s = sub.add_parser("sentence-set")
    s.add_argument("--output-file", required=True)
    dr = sub.add_parser("dry-run")
    dr.add_argument("--sizes", default="200,300,400,600,800")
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
    pw = sub.add_parser("power", help="the planning model's simulated level and power (rule section 5); no store")
    pw.add_argument("--sentences", default="800")
    pw.add_argument("--changed", default="200,300,451,600")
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
    xp = sub.add_parser("extra-prefix", help="the draw's extra-cache folder (caches/draw<K>/ or a retry folder)")
    xp.add_argument("--draw", type=int, required=True)
    for q in (dv, mc, s, dr, i, e, pl, pre, st, rd, c, sc, u, r, v, ot, log, ex, ix, xp):
        q.add_argument("--store", default="r2")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return {"derive": run_derive, "motion-check": run_motion_check, "sentence-set": run_sentence_set, "dry-run": run_dry_run,
            "inputs": run_inputs, "entries": run_entries, "plan": run_plan, "preflight": run_preflight, "start": run_start,
            "run-draw": run_draw, "control": run_control, "smoke-check": run_smoke_check, "upload": run_upload,
            "recover-draw": run_recover_draw, "verdict": run_verdict, "power": run_power, "others": run_others,
            "upload-log": run_upload_log, "exists": run_exists, "index-sha": run_index_sha,
            "extra-prefix": run_extra_prefix}[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
