"""Levers 2 and 3 on W5's draws: the declared read (docs/NEXT_PHASE_PLAN.md, "Levers 2 and 3 on W5's draws: declared
(2026-12-20 19:24 UTC)", commit 9135931). Local, streaming, one process under 4 GB, run once after W5's verdict. Eval only:
nothing trains, nothing generates, no instrument runs; W5's stored draws, caches and reads are the only inputs.

**The rule, as declared** (its section's text is pinned: ``RULE_SHA256``; this code changes none of it):
- Data: W5's draws 9-32, D20, predicted timing (``core_crossfade@predicted``). Decisions are on the arm W5's verdict adopts,
  or the official arm if it adopts none (``w2b_finger_read.base_arm``, the same function W2(b) uses). All four arms are reported.
- Lever 2, draw consensus: 3 disjoint groups of 8 draws (``GROUPS``: 9-16, 17-24, 25-32). In each group, per sentence, the
  consensus pick is the draw whose composed motion is nearest the other seven by the frame-aligned mean joint distance of
  ``scripts/phase3/lever23.py`` (its own ``pair_dist``, ``BODY`` and ``HANDS``, imported, not copied: each part divided by its
  median over the group's pairs, the two parts averaged, the mean over the other seven). Statistic: v1's likelihood margin over
  each form's own blank (``w5_variant_verdict.margins``), the pick minus the group's mean draw, averaged over the 3 groups.
  Two-way percentile bootstrap over sentences x groups (``w5_variant_verdict.resamples``: groups and sentences resampled
  independently), ``BOOT`` = 10,000 resamples, seed 0.
  Candidate only if (all strict): the one-sided 97.5% lower bound > +0.010 nats; BLEU's lower bound (the same one-sided level)
  > -0.50; recogniser v2 spotting's 95% lower bound > -0.02. Closed if the (97.5%) upper bound < +0.010. Otherwise unresolved.
  Report only: v1's own pick (the draw of the highest margin in the group), an upper bound.
- Lever 3, join fit: per arm, within each sentence across the 24 draws, the slope of v1's margin on the join position
  discontinuity (``seams``' first value in ``scripts/phase3/lever23.py``: the mean wrist chord across the joins, v1 view),
  z-scored within sentence; the slope's 95% interval by bootstrap over sentences (10,000, seed 0). Candidate only if the slope
  is negative with its upper bound < 0 on BOTH the official arm and the adopted arm; closed if either slope is positive with
  its lower bound > 0; otherwise unresolved.

**Composed motion.** W5 stores no composed motion: only the word caches (one chosen sample per entry) and the reads' per-clip
plans and motion rows. ``Composer`` re-composes every draw x arm from the draw's stored cache with W5's own run line
(``runpod/fleet/w5_variants.sh``'s BASE, the arm's options, parsed by ``round15_compose_eval.main``'s own parser) and the
compose path of ``scripts/w5/variant_motion.py`` (``cached_material``, ``render_round20``, true length and @predicted), and
proves every clip with words equal to W5's stored shard row before anything is used: the whole stored plan (true-length
frames, fit, cores, gaps, word reasons, sources and tracked shares; predicted frames, fit and squeeze-cap record) and the
whole stored motion rows (wrist speed, hands tracked, wrist spread, seconds) of both forms, exact. One mismatch stops the read
before any outcome is opened. The capped arms' invariants are checked as variant_motion checks them.

**Order, first read stands.** ``plan`` (W5's verdict, the decision arm, every input pinned) -> ``run``: compose and prove
(outcome-blind, resumable from the work directory), the consensus picks and join features (outcome-blind, stored before any
outcome), a memory headroom check, then the write-once marker ``outcomes-read.json``, an attempt record ``attempts/attempt-<n>.json``
and only then W5's likelihoods, hypotheses and spotting -> ``statistics.json`` -> ``verdict``: the gates -> ``verdict.json``, written
last. A failure after the marker is finished by a later run from the stored features, under the same code digest and stored plan
(nothing is left to choose; each attempt is recorded). Stored statistics refuse a second run; a stored verdict refuses everything.
The verdict carries ``declared`` (the full plan commit, as ``stacked_read`` reads it), ``declared_rule`` and ``reviewed_code_digest``.
Figures never go to stdout: only counts and states.

Data scope: D20 only, as the rule says. W5's D20 reads hold all 500 D20 rows, the 260 rater-draw rows among them; the rule
reads D20, so they are read, and counted in ``rows``. C20, the reserve, How2Sign test and c00 are never read.

    nice env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python scripts/lever23_w5_read.py plan --output-file W/plan.json
    ... python scripts/lever23_w5_read.py run --work-dir W
    ... python scripts/lever23_w5_read.py verdict --output-file W/verdict.json
    ... python scripts/lever23_w5_read.py check-motion --draw 9 --clips 20 --work-dir W     (outcome-blind loader check)
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import warnings

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import tok_probes as P  # noqa: E402
import w2b_finger_read as WB  # noqa: E402
import w5_variant_verdict as V  # noqa: E402
from signtranslator.eval import provenance  # noqa: E402

PROBE = "levers23-w5"                  # main's stacked_read reads kind "levers23-w5-verdict" under round20/levers23-w5/
O = "acquisition/2026-10-17-v1/youtube-asl-v1"
PREFIX = f"{O}/round20/levers23-w5"
PLAN_KEY = f"{PREFIX}/plan.json"
FEATURES_KEY = f"{PREFIX}/features.json"
MARKER_KEY = f"{PREFIX}/outcomes-read.json"
STATISTICS_KEY = f"{PREFIX}/statistics.json"
VERDICT_KEY = f"{PREFIX}/verdict.json"


def motion_key(draw: int) -> str:
    return f"{PREFIX}/motion/draw{draw}.json"


# the declaration
DECLARED_COMMIT = "913593177629f5adc04aca2781d4e3c1fec466de"
RULE_DOC = "docs/NEXT_PHASE_PLAN.md"
RULE_HEADING = "Levers 2 and 3 on W5's draws: declared (2026-12-20 19:24 UTC)"
RULE_SHA256 = "e1439ce04ae0601fdeb647d107ce2c1e153e7c07e2280e2c91745fdebb54c8d1"     # the section's text at 9135931 (rule_text)
# W5's verdict and its declared commit (W2(b)'s pins, the same function decides the arm)
W5_VERDICT = WB.W5_VERDICT
W5_DECLARED = WB.W5_DECLARED
assert W5_DECLARED.startswith("49ce09bc")
W5 = V.OUT
ARMS = ("official", "v1", "v2", "v3")
FORM = V.FORM
VARIANT = "core_crossfade"
DRAWS = V.DRAWS
GROUPS = (tuple(range(9, 17)), tuple(range(17, 25)), tuple(range(25, 33)))
# the rule's constants
BOOT = 10000
SEED = 0
LIK_FLOOR = .010            # nats: lever 2's candidate bar (lower bound) and closing bar (upper bound)
BLEU_FLOOR = -.50
SPOT_FLOOR = -.02
ONE_SIDED = .025            # one-sided 97.5% bounds: likelihood and BLEU lower, likelihood upper (percentiles 2.5 and 97.5)
CI95_TAIL = .025            # a 95% interval's tails: spotting's 95% lower bound (as W5's guard, its ci95[0]) and lever 3's interval
K_COST = "lever 2 at K = 8: eight word-cache generations (eight draws) per sentence instead of one, then one consensus pick"
LEVER3_COST = "an all-16-samples cache, about $3.5 (the rule's figure)"
RSS_CAP = 4 * 2 ** 30
OUTCOME_HEADROOM = 2 ** 30   # the outcomes phase: 96 reports and shards parsed one at a time, the arrays and the 10,000-resample bootstraps
# W5's run line (runpod/fleet/w5_variants.sh BASE, at DEV=cpu: composition never touches the device), then each run's cache and arm
R10, R10_SHA = V.R10, WB.R10_SHA
D20_KEY, D20_SHA = WB.D20_KEY, V.D20_SHA
MODEL = "42389ca48d48ac9923843557d66cd3e98c0faf0d5df54a3d5752ddb41f4e6f21"
DURATION = "-0.083,0.3691,18289"
W5_BASE = (f"--mix-key {R10} --mix-sha256 {R10_SHA} --sentences-key {D20_KEY} --sentences-sha256 {D20_SHA} "
           f"--selection stage1 --timing sign-fitted --expect-model-sha256 {MODEL} --likelihood --device cpu "
           f"--variants {VARIANT} --recognizer-run sign-recognizer-v2 --predicted-duration --expect-duration-model={DURATION} "
           f"--wrist-span-read")
CLIPS = V.CLIPS
CACHE_N = V.CACHE_N
ARM_OPTIONS = {"official": "--core-margin 0.1", "v1": "--core-margin 0", "v2": "--core-margin 0 --core-squeeze-cap 1.5",
               "v3": "--core-margin 0 --core-squeeze-cap 1.25"}
FPS = 24.
EXTRA_FILES = ("scripts/phase3/lever23.py", "scripts/phase3/common.py", "scripts/w5/variant_motion.py", "runpod/fleet/w5_variants.sh")
NOT_DECIDED = "eval only: the declared rule's outcome, computed here; report only for raters; nothing trains"


def run_line(cache_key: str, cache_sha: str, arm: str) -> list[str]:
    """W5's ``arm`` run of one draw (``runpod/fleet/w5_variants.sh``: run $BASE --clips 500 --word-cache-key IDX --word-cache-sha256
    SHA --word-cache-n 16 OPTIONS), without its output key."""
    return (f"run {W5_BASE} --clips {CLIPS} --word-cache-key {cache_key} --word-cache-sha256 {cache_sha} "
            f"--word-cache-n {CACHE_N} {ARM_OPTIONS[arm]}").split()


@functools.lru_cache(maxsize=1)
def code_digest() -> str:
    try:
        return provenance.code_digest(extra_files=EXTRA_FILES)
    except OSError as error:
        raise SystemExit(f"no code digest ({error}): a read that cannot name its code is void")


def rule_text(doc: str) -> str:
    """The declared section: from its heading to the next section heading (or the end), trailing space trimmed."""
    heading = f"### {RULE_HEADING}"
    a = doc.find(heading)
    if a < 0:
        raise SystemExit(f"{RULE_DOC} has no section '{RULE_HEADING}'")
    b = doc.find("\n### ", a + 1)
    return doc[a:len(doc) if b < 0 else b].rstrip() + "\n"


def check_rule(path: Path = ROOT / RULE_DOC) -> str:
    sha = hashlib.sha256(rule_text(path.read_text()).encode()).hexdigest()
    if sha != RULE_SHA256:
        raise SystemExit(f"the declared section reads {sha[:12]}, not the declared {RULE_SHA256[:12]}: the rule moved")
    return sha


def declared_rule() -> dict:
    """The rule's place: ``declared`` itself is the full plan commit (``stacked_read.CONSENSUS_DECLARED`` reads it)."""
    return dict(commit=DECLARED_COMMIT, section=RULE_HEADING, doc=RULE_DOC, section_sha256=RULE_SHA256)


@functools.lru_cache(maxsize=1)
def phase3():
    """``scripts/phase3/lever23.py`` (its ``pair_dist``, ``seams``, ``BODY``, ``HANDS``), imported with the search path restored."""
    import importlib
    saved = list(sys.path)
    sys.path.insert(0, str(ROOT / "scripts" / "phase3"))
    try:
        return importlib.import_module("lever23")
    finally:
        sys.path[:] = saved


def check_rss(what: str = "") -> None:
    if P.peak_rss_bytes() > RSS_CAP:
        raise SystemExit(f"peak RSS over the 4 GB cap {what}: stopped")


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def dumps(obj) -> bytes:
    return json.dumps(obj, indent=1, sort_keys=True, default=_plain).encode()


def _plain(x):
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    raise TypeError(type(x))


def put_once(store, key: str, payload: bytes, *, identical_ok: bool = False) -> str:
    """Write-once: a stored object refuses, unless ``identical_ok`` and its bytes are these (a resumed, deterministic write)."""
    if store.exists(key):
        if identical_ok and store.get(key) == payload:
            return "stood"
        raise SystemExit(f"{key} stands (write-once)")
    store.put(key, payload)
    return "written"


def pinned(store, key: str, sha: str) -> bytes:
    b = store.get(key)
    if sha256(b) != sha:
        raise SystemExit(f"{key} differs from its pin")
    return b


# ---- plan ----------------------------------------------------------------------------------------------------------------------

def report_key(draw: int, attempt: int, arm: str) -> str:
    return V.report_key(draw, attempt, arm)


def shard_key(draw: int, attempt: int, arm: str) -> str:
    """W5's arm runs are single-shard: the run's own part ``-shard0.json`` (``w5_variants.sh`` arm)."""
    return report_key(draw, attempt, arm)[:-len(".json")] + "-shard0.json"


def make_plan(store) -> dict:
    """W5's verdict (refused until stored and W5's declared read), the decision arm, and every input pinned by its hash."""
    check_rule()
    raw = store.get(W5_VERDICT) if store.exists(W5_VERDICT) else None
    w5 = json.loads(raw) if raw is not None else None
    arm = WB.base_arm(w5)
    attempts = w5.get("attempts") or {}
    out = dict(kind=f"{PROBE}-plan", declared=DECLARED_COMMIT, declared_rule=declared_rule(), code_digest=code_digest(), decision_arm=arm,
               lever3_arms=sorted({"official", arm}, key=ARMS.index), groups=[list(g) for g in GROUPS],
               w5_verdict=dict(key=W5_VERDICT, sha256=sha256(raw), last_modified=WB.last_modified(store, W5_VERDICT),
                               declared=w5.get("declared"), void=bool(w5.get("void")), adopted=w5.get("adopted")),
               inputs=dict(d20=dict(key=D20_KEY, sha256=D20_SHA), r10=dict(key=R10, sha256=R10_SHA),
                           rater_export=dict(key=WB.RATER_EXPORT, sha256=WB.RATER_EXPORT_SHA)),
               draws={})
    for k in DRAWS:
        a = attempts.get(str(k))
        if a not in V.ATTEMPTS:
            raise SystemExit(f"draw {k}: W5's verdict names no attempt")
        ck = V.cache_key(k, a)
        row = dict(attempt=a, cache_key=ck, cache_sha256=sha256(store.get(ck)), arms={})
        for name in ARMS:
            rk, sk = report_key(k, a, name), shard_key(k, a, name)
            for key in (rk, sk):
                if not store.exists(key):
                    raise SystemExit(f"draw {k}: {key} is not stored")
            row["arms"][name] = dict(report_key=rk, report_sha256=sha256(store.get(rk)), shard_key=sk, shard_sha256=sha256(store.get(sk)))
        out["draws"][str(k)] = row
    return out


def run_plan(args) -> int:
    from train_text_to_motion import make_store
    store = make_store(args.store)
    if store.exists(VERDICT_KEY):
        raise SystemExit("the verdict stands: this read is finished (write-once)")
    plan = make_plan(store)
    state = put_once(store, PLAN_KEY, dumps(plan), identical_ok=True)
    if args.output_file:
        Path(args.output_file).write_bytes(dumps(plan))
    print(json.dumps(dict(plan=state, decision_arm=plan["decision_arm"], draws=len(plan["draws"]))), flush=True)
    return 0


def stored_plan(store) -> dict:
    """The stored plan, which must equal the plan made now (W5's verdict, the inputs and this code unchanged)."""
    if not store.exists(PLAN_KEY):
        raise SystemExit("no stored plan: run `plan` first")
    raw = store.get(PLAN_KEY)
    if raw != dumps(make_plan(store)):
        raise SystemExit(f"{PLAN_KEY} differs from the plan made now: an input, W5's verdict or this code moved")
    return json.loads(raw)


# ---- shard rows (outcome fields dropped on parse) -------------------------------------------------------------------------------

KEPT_ROW_FIELDS = ("clip", "sign", "plans", "motion", "frames_reference")


def shard_rows(raw: bytes) -> tuple[dict, dict]:
    """(settings, {clip: row}) of a stored shard, each row cut to its plan and motion fields at once (its likelihoods, hypotheses
    and spotting are never kept)."""
    s = json.loads(raw)
    rows = {int(c["clip"]): {f: c.get(f) for f in KEPT_ROW_FIELDS} for c in s["clips"]}
    settings = s["settings"]
    del s
    return settings, rows


def normal(x):
    """JSON's view of a value (tuples as lists, numpy scalars as numbers): what a stored row holds."""
    return json.loads(json.dumps(x, default=_plain))


# ---- composition (outcome-blind) ------------------------------------------------------------------------------------------------

class CachingStore:
    """Read-only view of a store with a local byte cache (content is SHA-checked by every caller that pins it) and threaded prefetch."""

    def __init__(self, inner, root: Path):
        self.inner, self.root = inner, Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key):
        return self.root / sha256(key.encode())

    def get(self, key, *a, **k):
        p = self._path(key)
        if p.exists():
            return p.read_bytes()
        b = self.inner.get(key)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
        tmp.write_bytes(b)
        os.replace(tmp, p)
        return b

    def prefetch(self, keys, workers: int = 8) -> None:
        from concurrent.futures import ThreadPoolExecutor
        todo = [k for k in keys if not self._path(k).exists()]
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(self.get, todo))

    def forget(self, keys) -> None:
        for k in keys:
            self._path(k).unlink(missing_ok=True)

    def exists(self, key):
        return self._path(key).exists() or self.inner.exists(key)

    def put(self, *a, **k):
        raise RuntimeError("read-only: composition writes nothing to the store")


def parse_args_of(argv: list[str]):
    """The args object ``round15_compose_eval.run`` would receive (its own parser and refusals; its run replaced by a capture)."""
    import tempfile
    import round15_compose_eval as ce
    seen = {}
    real_run = ce.run
    ce.run = lambda a: seen.setdefault("args", a) and {}
    try:
        with tempfile.TemporaryDirectory() as tmp:
            if ce.main(argv + ["--store", f"dir:{tmp}", "--output-file", str(Path(tmp) / "never-written.json")]) != 0:
                raise SystemExit("round15_compose_eval refused the run line")
    finally:
        ce.run = real_run
    return seen["args"]


def check_arm_args(name: str, x) -> None:
    """The arm's parsed options are W5's and nothing else moves the composition."""
    import round15_compose_eval as ce
    margin, cap = V.ARMS[name]
    if x.core_margin != margin or getattr(x, "core_squeeze_cap", None) != cap:
        raise SystemExit(f"{name}: margin {x.core_margin}, cap {getattr(x, 'core_squeeze_cap', None)}")
    if not (x.timing == "sign-fitted" and x.retime == "reference" and x.predicted_duration and x.word_cache_n == CACHE_N
            and x.space_normalise == "off" and not x.lowpass_hz and not getattr(x, "finger_filter", None)
            and not getattr(x, "arm_scale", None) and not getattr(x, "vocabulary_extra_file", None) and not x.tighten_cores
            and x.bridge == "linear" and not ce.comp_a_on(x) and ce.round20_on(x) and x.selection == "stage1" and x.clips == CLIPS):
        raise SystemExit(f"{name}: a composition setting is not W5's")


class Composer:
    """Re-composes W5's draws (``scripts/w5/variant_motion.py``'s path, W5's run line per draw and arm) and proves each clip
    equal to W5's stored shard row. ``line(draw, arm) -> argv``; ``shard(draw, arm) -> stored shard bytes``."""

    def __init__(self, store, line, shard, *, arms=ARMS, clips: int = CLIPS, cache_draw: bool = True, log=print):
        import round15_compose_eval as ce
        import round15_stage2 as r2
        import round15_stage2_fit as fit
        from compositional_baseline import shuffle_order
        from evaluate_text_to_motion import at_rate, load_state
        from round20_lib import load_sentence_set
        from sentence_exposure_diagnostic import derangement
        from signtranslator.data_engineering.corpus_manifest import load_manifest
        from signtranslator.generation.composition_v2 import fit_duration_model
        from signtranslator.generation.compositional import crossfade_frames, isolated_corpora, training_vocabulary
        import tempfile
        self.store, self.line, self.shard, self.log, self.arms = store, line, shard, log, tuple(arms)
        self.cache_draw = cache_draw            # W5's caches name their draw (a10's, the check-motion smoke, names none)
        first = {a: parse_args_of(line(DRAWS[0], a)) for a in self.arms}
        for a, x in first.items():
            check_arm_args(a, x)
        self.seed = first["official"].seed
        with tempfile.TemporaryDirectory() as t:
            path = Path(t) / "m.json"
            path.write_bytes(pinned(store, R10, R10_SHA) + b"\n")
            manifest = load_manifest(path, expected_sha256=R10_SHA)
        d20 = json.loads(pinned(store, D20_KEY, D20_SHA))
        if d20.get("set") != "D20":
            raise SystemExit("the sentence set is not D20")
        self.val = load_sentence_set(d20, manifest, R10, R10_SHA)[:clips]
        self.signs = [r["sign"] for r in self.val]
        if any(r.get("signer_component") == "c00" for r in self.val):
            raise SystemExit("a c00 record in D20")
        self.corpora = isolated_corpora(manifest)
        self.vocab = training_vocabulary(manifest, self.corpora)
        self.model, _ = fit.fit_model(fit.agc._store("r2"), R10, R10_SHA, self.corpora)      # as variant_motion and the run
        if self.model["sha256"] != MODEL:
            raise SystemExit(f"stage-2 model {self.model['sha256']}")
        self.fractions = fit.sign_fractions(manifest, self.vocab)
        self.duration = fit_duration_model(manifest)
        ce.check_duration_model(self.duration, DURATION)
        del manifest
        texts = self.texts = [r["text"] for r in self.val]
        n = len(self.val)
        details, words1 = ce.stage1_selection(texts, self.vocab)
        plans = [r2.plan_words(w, self.model, self.vocab, rows=d) for w, d in zip(words1, details)]
        self.ref_frames, seconds = [], []
        for i, r in enumerate(self.val):          # one reference at a time: its length only is kept
            ref = at_rate(load_state(store, r["continuous"]["state_key"], r["continuous"]["state_sha256"]), FPS)
            seconds.append(float(ref.timestamps[-1] - ref.timestamps[0]) + 1 / FPS)
            self.ref_frames.append(len(ref.timestamps))
            del ref
        self.seconds = seconds
        orders = [shuffle_order(len(pl["entries"]), i, 0) for i, pl in enumerate(plans)]
        jobs = r2.plan_jobs([VARIANT], plans, derangement(n, self.seed + 1), orders, seconds=seconds, vocab=self.vocab,
                            timing="sign-fitted", overlap=crossfade_frames(.15))
        self.jobs = [jobs[(VARIANT, "", i)] for i in range(n)]
        del jobs, plans
        check_rss("after the composition set-up")

    def words(self) -> list[str]:
        return sorted({w for j in self.jobs if j is not None for w in j["words"]})

    def compose_draw(self, draw: int, *, clips=None) -> dict:
        """{arm: dict(points, valid, labels, offsets, frames, seam, empty)} of one draw, every clip proven equal to W5's stored
        row; plus "checks": counts only."""
        from functools import partial
        import types
        import round15_compose_eval as ce
        import round15_stage2 as r2
        from compositional_baseline import motion_rows
        from evaluate_text_to_motion import at_rate
        from round20_lib import cached_material, right_tracked_share
        from signtranslator.data.keypoints2d import from_state, normalise
        from signtranslator.generation.composition_v2 import frame_labels, predicted_seconds
        from signtranslator.generation.compositional import CORE_RULE
        sys.path.insert(0, str(ROOT / "scripts" / "w5"))
        try:
            import variant_motion as VM
        finally:
            sys.path.remove(str(ROOT / "scripts" / "w5"))
        L = phase3()
        xs = {a: parse_args_of(self.line(draw, a)) for a in self.arms}
        for a, x in xs.items():
            check_arm_args(a, x)
        x0 = xs["official"]
        mine = list(range(len(self.val))) if clips is None else list(clips)
        need = sorted({w for i in mine if self.jobs[i] is not None for w in self.jobs[i]["words"]})
        index = json.loads(self.store.get(x0.word_cache_key))
        rows = {r["entry"]: r for r in index["entries"]}
        keys = [rows[w]["chosen"][str(CACHE_N)]["state_key"] for w in need if w in rows]
        if hasattr(self.store, "prefetch"):
            self.store.prefetch(keys)
        _, states = ce.load_word_cache(self.store, x0, self.vocab, self.corpora, need)
        stored = {}
        for a, x in xs.items():
            settings, srows = shard_rows(self.shard(draw, a))
            wc = (settings.get("round20") or {}).get("word_cache") or {}
            if (settings.get("core_margin") != x.core_margin or (settings.get("round20") or {}).get("core_squeeze_cap") != x.core_squeeze_cap
                    or wc.get("key") != x.word_cache_key or wc.get("sha256") != x.word_cache_sha256 or (self.cache_draw and wc.get("draw") != draw)):
                raise SystemExit(f"draw {draw} {a}: the stored shard was run with other settings or another cache")
            if [srows[i]["sign"] for i in sorted(srows)] != self.signs:
                raise SystemExit(f"draw {draw} {a}: the stored shard holds other clips than D20's")
            stored[a] = srows
        out = {a: dict(points=[], valid=[], labels=[], offsets=[0], frames=[], seam=[], empty=[]) for a in self.arms}
        checks = {a: dict(clips_equal=0, empty=0) for a in self.arms}
        t0 = time.time()
        for n_done, i in enumerate(mine, 1):
            job = self.jobs[i]
            if job is None:
                for a in self.arms:
                    if (stored[a][i]["plans"] or {}).get(VARIANT) is not None:
                        raise SystemExit(f"draw {draw} {a} clip {i}: no words here, but the stored row has a plan")
                    o = out[a]
                    o["offsets"].append(o["offsets"][-1]); o["frames"].append(0); o["seam"].append(np.nan); o["empty"].append(True)
                    checks[a]["empty"] += 1
                continue
            ref = types.SimpleNamespace(timestamps=np.zeros(self.ref_frames[i]))     # motion_rows reads only its length
            pred = predicted_seconds(self.duration, self.texts[i])
            materials, plans_of, natives = {}, {}, {}
            for a, x in xs.items():
                if x.core_margin not in materials:
                    cores = partial(r2.sign_core, fractions=self.fractions, margin=x.core_margin, tighten=x.tighten_cores)
                    m = cached_material(job, states, cores=cores, rule=dict(CORE_RULE, margin=x.core_margin))
                    for seg, piece in zip(m.get("segments") or (), m.get("pieces") or ()):
                        seg["right_tracked"] = round(right_tracked_share(piece["state"]), 4)
                    materials[x.core_margin] = m
                m = materials[x.core_margin]
                st_t, fp_t = ce.render_round20(x, m, job, self.seconds[i], self.model, self.vocab, order=None,
                                               sample_id=f"round15-eval-{VARIANT}:{i}", space=None)
                st_p, fp_p = ce.render_round20(x, m, job, pred, self.model, self.vocab, order=None,
                                               sample_id=f"round15-eval-{VARIANT}{ce.PREDICTED}:{i}", space=None)
                if len(st_p.timestamps) != fp_p["frames"]:
                    raise SystemExit(f"draw {draw} {a} clip {i}: rendered length differs from the plan")
                plan = dict(frames=fp_t["frames"], fit=fp_t["fit"], overlong=fp_t["overlong"],
                            **({"squeeze_cap": fp_t["squeeze_cap"]} if "squeeze_cap" in fp_t else {}))
                plan["round20"] = ce.clip_round20(fp_t, m["segments"])
                plan["predicted"] = dict(frames=fp_p["frames"], fit=fp_p["fit"],
                                         **({"squeeze_cap": fp_p["squeeze_cap"]} if "squeeze_cap" in fp_p else {}))
                mt, mp = motion_rows([st_t, st_p], [ref, ref], FPS)
                row = stored[a][i]
                same = dict(plan=normal(plan) == normal((row["plans"] or {}).get(VARIANT)),
                            motion_true=normal(mt) == normal(row["motion"].get(VARIANT)),
                            motion_predicted=normal(mp) == normal(row["motion"].get(FORM)),
                            frames_reference=self.ref_frames[i] == row["frames_reference"])
                if not all(same.values()):
                    raise SystemExit(f"draw {draw} {a} clip {i}: the re-composition differs from W5's stored row "
                                     f"({', '.join(k for k, v in same.items() if not v)}): nothing is read")
                natives[a] = [len(c.timestamps) for c in m["parts"]["cores"]]
                plans_of[a] = fp_p
                points, valid = from_state(at_rate(st_p, FPS))
                z = normalise(points, valid, y_down=False).astype(np.float32)
                labels = frame_labels(fp_p)
                if not len(labels) == len(z) == fp_p["frames"]:
                    raise SystemExit(f"draw {draw} {a} clip {i}: labels, points and plan differ in length")
                pos = L.seams(z, valid, labels)[0]
                o = out[a]
                o["points"].append(z); o["valid"].append(np.asarray(valid, bool)); o["labels"].append(labels.astype(np.int16))
                o["offsets"].append(o["offsets"][-1] + len(z)); o["frames"].append(len(z)); o["seam"].append(pos); o["empty"].append(False)
                checks[a]["clips_equal"] += 1
                del st_t, st_p, points, z
            if self.arms == ARMS:           # variant_motion's checks of the margin-0 and capped arms
                if not (plans_of["v1"]["cores"] == plans_of["official"]["cores"] and plans_of["v1"]["gaps"] == plans_of["official"]["gaps"]
                        and natives["v1"] == natives["v2"] == natives["v3"]):
                    raise SystemExit(f"draw {draw} clip {i}: v1's plan is not the official plan with margin-0 cores")
                for a, cap in (("v2", 1.5), ("v3", 1.25)):
                    VM.check_cap(plans_of[a], plans_of["v1"], natives["v1"], cap)
            if n_done % 50 == 0:
                self.log(json.dumps(dict(draw=draw, clips=n_done, of=len(mine), seconds=round(time.time() - t0))))
                check_rss(f"in draw {draw}")
        del states
        for a in self.arms:
            o = out[a]
            nonempty = [p for p in o["points"]]
            o["points"] = np.concatenate(nonempty) if nonempty else np.zeros((0, 48, 2), np.float32)
            o["valid"] = np.concatenate(o["valid"]) if o["valid"] else np.zeros((0, 48), bool)
            o["labels"] = np.concatenate(o["labels"]) if o["labels"] else np.zeros(0, np.int16)
            for f in ("offsets", "frames"):
                o[f] = np.asarray(o[f], np.int64)
            o["seam"] = np.asarray(o["seam"], float)
            o["empty"] = np.asarray(o["empty"], bool)
        check_rss(f"after draw {draw}")
        return dict(arms=out, checks=checks, clips=mine, keys=keys)


# ---- the work directory: composed motion per draw and arm (npy, memory-mapped when read) ------------------------------------------

def arm_dir(work: Path, draw: int, arm: str) -> Path:
    return Path(work) / "motion" / f"draw{draw}" / arm


ARRAYS = ("points", "valid", "labels", "offsets", "frames", "seam", "empty")


def record_path(work: Path, draw: int) -> Path:
    return Path(work) / "motion" / f"draw{draw}.json"


def save_arrays(work: Path, draw: int, composed: dict) -> None:
    record_path(work, draw).unlink(missing_ok=True)          # the record goes last: a draw without it is recomposed
    for a, o in composed["arms"].items():
        d = arm_dir(work, draw, a)
        d.mkdir(parents=True, exist_ok=True)
        for f in ARRAYS:
            np.save(d / f"{f}.npy", o[f], allow_pickle=False)


def save_record(work: Path, draw: int, record: dict) -> None:
    p = record_path(work, draw)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_bytes(dumps(record))
    os.replace(tmp, p)


def arrays_sha256(work: Path, draw: int, arm: str) -> dict:
    d = arm_dir(work, draw, arm)
    return {f: sha256((d / f"{f}.npy").read_bytes()) for f in ARRAYS}


def local_record(work: Path, draw: int, plan_row: dict) -> dict | None:
    """A finished draw of this code on this cache whose arrays are the recorded ones, else None (recomposed)."""
    p = record_path(work, draw)
    if not p.exists():
        return None
    r = json.loads(p.read_bytes())
    if r.get("cache_sha256") != plan_row["cache_sha256"] or r.get("code_digest") != code_digest():
        return None
    try:
        if any(arrays_sha256(work, draw, a) != r["arms"][a]["arrays_sha256"] for a in ARMS):
            return None
    except (OSError, KeyError):
        return None
    return r


def load_arm(work: Path, draw: int, arm: str, mmap: bool = True) -> dict:
    d = arm_dir(work, draw, arm)
    return {f: np.load(d / f"{f}.npy", mmap_mode="r" if mmap and f in ("points", "valid", "labels") else None, allow_pickle=False)
            for f in ARRAYS}


def motion_record(draw: int, plan_row: dict, composed: dict, work: Path) -> dict:
    """The proof record of one draw (counts and hashes, no figure)."""
    arms = {a: dict(composed["checks"][a], shard_sha256=plan_row["arms"][a]["shard_sha256"], arrays_sha256=arrays_sha256(work, draw, a))
            for a in ARMS}
    return dict(kind=f"{PROBE}-motion", draw=draw, attempt=plan_row["attempt"], cache_key=plan_row["cache_key"],
                cache_sha256=plan_row["cache_sha256"], code_digest=code_digest(), clips=len(composed["clips"]), arms=arms,
                proof="every clip with words: the stored plan and both motion rows equal, exact; the capped arms' invariants")


# ---- features: consensus and the join measure (outcome-blind) -----------------------------------------------------------------------

def group_consensus(arrays: list[dict], clips) -> tuple[np.ndarray, dict]:
    """``scripts/phase3/lever23.py``'s consensus for one group (``arrays``: the group's draws, each {points, valid, offsets}):
    per sentence and draw, the mean over the other draws of the pair distance (body and hands each divided by its median over
    all of the group's pairs, then averaged). Lower = more central. Returns ((D, S) scores, medians)."""
    L = phase3()
    D, S = len(arrays), len(arrays[0]["offsets"]) - 1
    pair_b = np.full((S, D, D), np.nan)
    pair_h = np.full((S, D, D), np.nan)
    body, hands = list(L.BODY), list(L.HANDS)
    for i in clips:
        parts = []
        for x in arrays:
            a, b = int(x["offsets"][i]), int(x["offsets"][i + 1])
            parts.append((np.asarray(x["points"][a:b]), np.asarray(x["valid"][a:b])))
        if len({len(p[0]) for p in parts}) != 1:
            raise SystemExit(f"clip {i}: the group's draws differ in frames: the frame-aligned distance is undefined")
        for a in range(D):
            for b in range(a + 1, D):
                pa, pb = parts[a], parts[b]
                pair_b[i, a, b] = pair_b[i, b, a] = L.pair_dist(pa[0], pa[1], pb[0], pb[1], body)
                pair_h[i, a, b] = pair_h[i, b, a] = L.pair_dist(pa[0], pa[1], pb[0], pb[1], hands)
    iu = np.triu_indices(D, 1)
    clips = list(clips)
    mb = float(np.nanmedian(pair_b[clips][:, iu[0], iu[1]]))
    mh = float(np.nanmedian(pair_h[clips][:, iu[0], iu[1]]))
    out = np.full((D, S), np.nan)
    with warnings.catch_warnings():             # the diagonal (a draw with itself) is NaN in both parts: nanmean skips it
        warnings.simplefilter("ignore", RuntimeWarning)
        for i in clips:
            M = np.nanmean(np.stack([pair_b[i] / mb, pair_h[i] / mh]), 0)
            out[:, i] = np.nanmean(M, 1)
    return out, dict(body_median=mb, hands_median=mh)


def consensus_picks(scores: np.ndarray) -> tuple[np.ndarray, int]:
    """Per sentence: the draw (index within the group) of the lowest consensus score, the first on a tie; -1 where any draw's
    score is not a number. Returns (picks, ties)."""
    D, S = scores.shape
    picks = np.full(S, -1, int)
    ties = 0
    for s in range(S):
        col = scores[:, s]
        if not np.isfinite(col).all():
            continue
        best = np.flatnonzero(col == col.min())
        ties += int(len(best) > 1)
        picks[s] = int(best[0])
    return picks, ties


def make_features(work: Path, arms=ARMS, log=print) -> dict:
    """Per arm: per group the consensus scores, the medians and the picks; the 24 draws' join measure."""
    out = {}
    for arm in arms:
        seam = np.stack([load_arm(work, k, arm)["seam"] for k in DRAWS])
        frames = np.stack([load_arm(work, k, arm)["frames"] for k in DRAWS])
        empty = np.stack([load_arm(work, k, arm)["empty"] for k in DRAWS])
        if (empty != empty[0]).any():
            raise SystemExit(f"{arm}: draws differ in which sentences have words")
        clips = [i for i in range(empty.shape[1]) if not empty[0, i]]
        groups = []
        for g in GROUPS:
            arrays = [load_arm(work, k, arm) for k in g]
            scores, med = group_consensus(arrays, clips)
            picks, ties = consensus_picks(scores)
            groups.append(dict(draws=list(g), scores=scores, picks=picks, ties=ties, **med))
            del arrays
            check_rss(f"features {arm}")
        same = int(sum(len(set(frames[:, i])) == 1 for i in clips))
        out[arm] = dict(seam=seam, groups=groups, clips=clips, clips_with_words=len(clips), frames_equal_all_24=same)
        log(json.dumps(dict(features=arm, clips=len(clips))))
    return out


def features_payload(features: dict) -> dict:
    return dict(kind=f"{PROBE}-features", code_digest=code_digest(), outcome_blind=True,
                note="consensus scores (lower = more central) and picks per group, the join measure per draw; no outcome was opened",
                arms={a: dict(seam_pos=f["seam"], clips=f["clips"], clips_with_words=f["clips_with_words"], frames_equal_all_24=f["frames_equal_all_24"],
                              groups=[dict(draws=g["draws"], picks=g["picks"], ties=g["ties"], body_median=g["body_median"],
                                           hands_median=g["hands_median"], scores=g["scores"]) for g in f["groups"]])
                      for a, f in features.items()})


def features_from_payload(payload: dict) -> dict:
    out = {}
    for a, f in payload["arms"].items():
        out[a] = dict(seam=np.array(f["seam_pos"], float), clips=list(f["clips"]), clips_with_words=f["clips_with_words"],
                      groups=[dict(g, picks=np.array(g["picks"], int), scores=np.array(g["scores"], float)) for g in f["groups"]])
    return out


# ---- statistics ----------------------------------------------------------------------------------------------------------------

def twoway(Dm: np.ndarray, *, boot: int = BOOT, seed: int = SEED) -> dict:
    """``Dm`` (K groups, S sentences; NaN where missing): the mean over groups of each group's sentence mean, and the two-way
    percentile bootstrap of ``w5_variant_verdict`` (its ``resamples``: K groups and S sentences with replacement, independently).
    Unrounded, so a gate never reads a rounded bound."""
    Dm = np.asarray(Dm, float)
    K, S = Dm.shape
    ok = np.isfinite(Dm)
    vals = np.where(ok, Dm, 0.)
    groups, w = V.resamples(K, S, boot, seed)
    with np.errstate(invalid="ignore", divide="ignore"):
        per = (vals @ w.T) / (ok.astype(float) @ w.T)              # (K, boot)
    means = np.take_along_axis(per, groups.T, axis=0).mean(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        per_group = np.nanmean(np.where(ok, Dm, np.nan), axis=1)
    return bounds(float(per_group.mean()), means, per_group=[float(x) for x in per_group], groups=K, sentences=S)


def bounds(point: float, means: np.ndarray, **extra) -> dict:
    finite = means[np.isfinite(means)]
    return dict(point=point, lower_one_sided_97_5=float(np.percentile(finite, 100 * ONE_SIDED)),
                upper_one_sided_97_5=float(np.percentile(finite, 100 * (1 - ONE_SIDED))),
                ci95=[float(np.percentile(finite, 100 * CI95_TAIL)), float(np.percentile(finite, 100 * (1 - CI95_TAIL)))],
                resamples=int(len(means)), resamples_finite=int(len(finite)), **extra)


def twoway_bleu_choice(chosen: list, draws: list, *, boot: int = BOOT, seed: int = SEED) -> dict:
    """Per group g: corpus BLEU of the chosen hypotheses minus the mean over the group's draws of each draw's corpus BLEU (the
    same sentences); the mean over groups; the same two-way bootstrap (each resample's sentence counts weight every group's
    statistics, its groups average them). ``chosen``: per group (S, 10) BLEU terms; ``draws``: per group (D, S, 10)."""
    from sentence_exposure_diagnostic import bleu_from_stats
    K = len(chosen)
    S = chosen[0].shape[0]

    def diff(A, B):
        return bleu_from_stats(A) - float(np.mean([bleu_from_stats(b) for b in B]))
    per_group = np.array([diff(chosen[g].sum(0), draws[g].sum(1)) for g in range(K)])
    groups, w = V.resamples(K, S, boot, seed)
    sa = [w @ chosen[g] for g in range(K)]                          # (boot, 10)
    sb = [np.einsum("bs,dsf->bdf", w, draws[g]) for g in range(K)]  # (boot, D, 10)
    means = np.empty(boot)
    for b in range(boot):
        d = np.array([diff(sa[g][b], sb[g][b]) for g in range(K)])
        means[b] = d[groups[b]].mean()
    return bounds(float(per_group.mean()), means, per_group=[float(x) for x in per_group], groups=K, sentences=S)


def lever2_arm(m: np.ndarray, stats: np.ndarray, recall: np.ndarray, features: dict, *, boot: int = BOOT) -> dict:
    """One arm's lever 2: ``m`` (24, S) v1 margins, ``stats`` (24, S, 10) BLEU terms, ``recall`` (24, S) v2 own-word recall
    (NaN where none), in ``DRAWS`` order; ``features``: this arm's groups (picks). Sentences: those with a pick in every group
    and a margin on all 24 draws (the same set for the three statistics)."""
    idx = {k: n for n, k in enumerate(DRAWS)}
    G = features["groups"]
    if [list(g["draws"]) for g in G] != [list(g) for g in GROUPS]:
        raise SystemExit("the features' groups are not the declared groups")
    valid = np.isfinite(m).all(0) & np.all([g["picks"] >= 0 for g in G], 0)
    cols = np.flatnonzero(valid)
    out = dict(sentences=int(len(cols)), ties=[int(g["ties"]) for g in G])
    for name, pick_of in (("consensus", lambda g, rows: g["picks"]), ("v1_own_pick_report_only", lambda g, rows: own_pick(m[rows]))):
        lik, spot, ch, dr = [], [], [], []
        for g in G:
            rows = [idx[k] for k in g["draws"]]
            p = pick_of(g, rows)[cols]
            mg, rg = m[rows][:, cols], recall[rows][:, cols]
            lik.append(mg[p, np.arange(len(cols))] - mg.mean(0))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                spot.append(rg[p, np.arange(len(cols))] - np.nanmean(rg, 0))
            sg = stats[rows][:, cols]
            ch.append(sg[p, np.arange(len(cols))])
            dr.append(sg)
        out[name] = dict(likelihood=twoway(np.stack(lik), boot=boot), bleu=twoway_bleu_choice(ch, dr, boot=boot),
                         spotting=twoway(np.stack(spot), boot=boot))
    return out


def own_pick(m_group: np.ndarray) -> np.ndarray:
    """v1's own pick (report only): per sentence the draw of the highest margin in the group, the first on a tie; -1 on a NaN."""
    D, S = m_group.shape
    out = np.full(S, -1, int)
    for s in range(S):
        col = m_group[:, s]
        if np.isfinite(col).all():
            out[s] = int(np.flatnonzero(col == col.max())[0])
    return out


def lever3_arm(m: np.ndarray, seam: np.ndarray, *, boot: int = BOOT, seed: int = SEED) -> dict:
    """Within each sentence, across the draws with both a margin and a join measure (at least 3, the measure not constant): the
    measure z-scored within the sentence (population SD), the margin centred within it; the pooled within-sentence slope
    sum(z y) / sum(z^2), and its 95% percentile interval by bootstrap over sentences (``boot`` resamples, seed ``seed``)."""
    m, seam = np.asarray(m, float), np.asarray(seam, float)
    num, den = [], []
    for s in range(m.shape[1]):
        ok = np.isfinite(m[:, s]) & np.isfinite(seam[:, s])
        if ok.sum() < 3:
            continue
        x, y = seam[ok, s], m[ok, s]
        sd = x.std()
        if not sd > 0:
            continue
        z = (x - x.mean()) / sd
        num.append(float(np.sum(z * (y - y.mean()))))
        den.append(float(np.sum(z * z)))
    num, den = np.array(num), np.array(den)
    S = len(num)
    if S == 0:
        return dict(sentences=0, slope=None, ci95=None)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, S, (boot, S))
    w = np.stack([np.bincount(r, minlength=S) for r in draws]).astype(float)
    slopes = (w @ num) / (w @ den)
    return dict(sentences=S, slope=float(num.sum() / den.sum()), ci95=[float(np.percentile(slopes, 100 * CI95_TAIL)),
                                                                    float(np.percentile(slopes, 100 * (1 - CI95_TAIL)))],
                resamples=boot, seed=seed, unit="nats per within-sentence SD of the join position discontinuity")


# ---- the gates -----------------------------------------------------------------------------------------------------------------

def lever2_outcome(stats: dict) -> dict:
    """The decision arm's consensus statistics -> candidate / closed / unresolved, with each condition."""
    lik, bleu, spot = stats["likelihood"], stats["bleu"], stats["spotting"]
    spot_lb = spot["ci95"][0] if spot and spot.get("ci95") else None
    cond = dict(likelihood_lower_above_floor=bool(lik["lower_one_sided_97_5"] > LIK_FLOOR),
                bleu_lower_above_floor=bool(bleu["lower_one_sided_97_5"] > BLEU_FLOOR),
                spotting_lower_above_floor=bool(spot_lb is not None and spot_lb > SPOT_FLOOR))
    if all(cond.values()):
        outcome = "candidate"
    elif lik["upper_one_sided_97_5"] < LIK_FLOOR:
        outcome = "closed"
    else:
        outcome = "unresolved"
    return dict(outcome=outcome, conditions=cond, closed_if=dict(likelihood_upper_below_floor=bool(lik["upper_one_sided_97_5"] < LIK_FLOOR)),
                likelihood_lower=lik["lower_one_sided_97_5"], likelihood_upper=lik["upper_one_sided_97_5"],
                bleu_lower=bleu["lower_one_sided_97_5"], spotting_lower_95=spot_lb)


def lever3_outcome(by_arm: dict, deciding: list[str]) -> dict:
    """Candidate only if the slope is negative with its upper bound below 0 on every deciding arm (the official and the adopted);
    closed if any deciding arm's slope is positive with its lower bound above 0; else unresolved."""
    rows = {a: by_arm[a] for a in deciding}

    def negative(s):
        return s.get("slope") is not None and s["slope"] < 0 and s["ci95"][1] < 0

    def positive(s):
        return s.get("slope") is not None and s["slope"] > 0 and s["ci95"][0] > 0
    if rows and all(negative(s) for s in rows.values()):
        outcome = "candidate"
    elif any(positive(s) for s in rows.values()):
        outcome = "closed"
    else:
        outcome = "unresolved"
    return dict(outcome=outcome, deciding_arms=list(deciding), negative={a: negative(s) for a, s in rows.items()},
                positive={a: positive(s) for a, s in rows.items()})


# ---- outcomes (only after the marker) ------------------------------------------------------------------------------------------

def load_outcomes(store, plan: dict, signs: list[str] | None = None, log=print) -> dict:
    """Per arm: (24, S) margins, (24, S, 10) BLEU terms and (24, S) recalls, from W5's stored reports and shards (each pinned
    by the plan's hash before it is parsed), plus the void reasons (clip sets, references or settings not one read's)."""
    from round20_compare import shard_recalls
    from sentence_exposure_diagnostic import bleu_stats
    out = {a: dict(m=[], stats=[], recall=[]) for a in ARMS}
    void, refs0, signs0 = [], None, signs
    for k in DRAWS:
        row = plan["draws"][str(k)]
        for a in ARMS:
            pin = row["arms"][a]
            report = json.loads(pinned(store, pin["report_key"], pin["report_sha256"]))
            shard = json.loads(pinned(store, pin["shard_key"], pin["shard_sha256"]))
            if report.get("shards") != [0]:
                void.append(f"draw {k} {a}: the report is not its single shard's merge")
            wc = ((report.get("settings") or {}).get("round20") or {}).get("word_cache") or {}
            if wc.get("draw") != k or wc.get("sha256") != row["cache_sha256"]:
                void.append(f"draw {k} {a}: the report's cache is not the draw's")
            if refs0 is None:
                refs0 = report["references"]
            if signs0 is None:
                signs0 = report["signs"]
            if report["references"] != refs0 or report["signs"] != signs0:
                void.append(f"draw {k} {a}: another clip set")
            out[a]["m"].append(V.margins(report))
            out[a]["stats"].append(bleu_stats(report["forms"][FORM]["hypotheses"], report["references"]))
            r = shard_recalls(report, [shard], FORM)
            out[a]["recall"].append(np.full(len(report["signs"]), np.nan) if r is None else np.array([np.nan if x is None else x for x in r], float))
            if r is None:
                void.append(f"draw {k} {a}: no per-clip spotting")
            del report, shard
        check_rss(f"outcomes draw {k}")
        log(json.dumps(dict(outcomes_draw=k)))
    for a in ARMS:
        out[a] = {f: np.stack(v) for f, v in out[a].items()}
    return dict(arms=out, void=void, signs=signs0)


def statistics(outcomes: dict, features: dict, *, boot: int = BOOT) -> dict:
    out = {}
    for a in ARMS:
        o, f = outcomes["arms"][a], features[a]
        out[a] = dict(lever2=lever2_arm(o["m"], o["stats"], o["recall"], f, boot=boot), lever3=lever3_arm(o["m"], f["seam"], boot=boot))
    return out


def attempt_key(n: int) -> str:
    return f"{PREFIX}/attempts/attempt-{n}.json"


def stored_attempts(store) -> list[int]:
    out = []
    for key in store.list(f"{PREFIX}/attempts/"):
        m = key.rsplit("/", 1)[1]
        if m.startswith("attempt-") and m.endswith(".json") and m[len("attempt-"):-len(".json")].isdigit():
            out.append(int(m[len("attempt-"):-len(".json")]))
    return sorted(out)


def check_headroom() -> None:
    """Before the marker: the outcomes and the bootstrap need about ``OUTCOME_HEADROOM`` more than the peak so far. A run that has
    composed may stop here; the next run reuses its proven draws without composing, at a lower peak."""
    if P.peak_rss_bytes() + OUTCOME_HEADROOM > RSS_CAP:
        raise SystemExit(f"peak RSS leaves under {OUTCOME_HEADROOM / 2 ** 30:.0f} GB below the 4 GB cap before the outcomes: run again "
                         "(the proven draws and the stored features are reused; no outcome was opened)")


def run_read(store, plan: dict, work: Path, *, composer_factory, boot: int = BOOT, log=print) -> dict:
    """compose and prove -> features (stored) -> headroom -> marker -> attempt record -> outcomes -> statistics (stored).
    A marker standing without statistics (a failure after the outcomes were opened) is finished from the stored features under
    the same code digest and the same stored plan: nothing is left to choose; each attempt is recorded, write-once.
    Returns the statistics payload."""
    from datetime import datetime, timezone
    if store.exists(VERDICT_KEY):
        raise SystemExit("the verdict stands: this read is finished (write-once)")
    if store.exists(STATISTICS_KEY):
        raise SystemExit(f"{STATISTICS_KEY} stands: the first read stands (no rerun)")
    plan_sha = sha256(store.get(PLAN_KEY))
    if store.exists(MARKER_KEY):          # the outcomes were opened: finish from what is stored, never compose or choose again
        marker = json.loads(store.get(MARKER_KEY))
        if marker.get("code_digest") != code_digest() or marker.get("plan_sha256") != plan_sha:
            raise SystemExit(f"{MARKER_KEY} was written by other code or under another plan: the read cannot be finished by this code")
        if not store.exists(FEATURES_KEY) or sha256(store.get(FEATURES_KEY)) != marker.get("features_sha256"):
            raise SystemExit(f"{FEATURES_KEY} is not the one the marker names")
        recomputed = True
        log(json.dumps(dict(resume="after the marker", attempts_before=len(stored_attempts(store)))))
    else:
        recomputed = False
        work = Path(work)
        composer = None
        for k in DRAWS:
            row = plan["draws"][str(k)]
            record = local_record(work, k, row)
            if record is None:
                if composer is None:
                    composer = composer_factory()
                composed = composer.compose_draw(k)
                save_arrays(work, k, composed)
                record = motion_record(k, row, composed, work)
                save_record(work, k, record)
                if hasattr(composer.store, "forget"):
                    composer.store.forget(composed["keys"])
                del composed
            put_once(store, motion_key(k), dumps(record), identical_ok=True)
            log(json.dumps(dict(draw=k, composed="proven", arms=len(record["arms"]))))
            check_rss(f"draw {k}")
        del composer
        feats = make_features(work, log=log)
        put_once(store, FEATURES_KEY, dumps(features_payload(feats)), identical_ok=True)
        del feats
        check_headroom()
        put_once(store, MARKER_KEY, dumps(dict(kind=f"{PROBE}-outcomes-read", code_digest=code_digest(), plan_sha256=plan_sha,
                                               features_sha256=sha256(store.get(FEATURES_KEY)),
                                               opened_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))))
    feats = features_from_payload(json.loads(store.get(FEATURES_KEY)))          # what is stored is what is used
    n = (max(stored_attempts(store)) if stored_attempts(store) else 0) + 1
    put_once(store, attempt_key(n), dumps(dict(kind=f"{PROBE}-attempt", attempt=n, recomputed=recomputed, code_digest=code_digest(),
                                               plan_sha256=plan_sha, features_sha256=sha256(store.get(FEATURES_KEY)),
                                               started_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))))
    outcomes = load_outcomes(store, plan, log=log)
    rows = row_counts(store, plan, outcomes["signs"], feats)
    stats = statistics(outcomes, feats, boot=boot)
    payload = dict(kind=f"{PROBE}-statistics", code_digest=code_digest(), plan_sha256=plan_sha,
                   features_sha256=sha256(store.get(FEATURES_KEY)), bootstrap=boot, seed=SEED, void_reasons=outcomes["void"],
                   rows=rows, arms=stats, attempt=n, attempts=[attempt_key(k) for k in stored_attempts(store)])
    put_once(store, STATISTICS_KEY, dumps(payload))
    return payload


def row_counts(store, plan: dict, signs: list[str], feats: dict) -> dict:
    """D20's rows in W5's reads and the rater-draw rows among them (the rule reads D20 whole)."""
    export = json.loads(pinned(store, plan["inputs"]["rater_export"]["key"], plan["inputs"]["rater_export"]["sha256"]))
    rater = {r["sign"] for r in export["states"]}
    return dict(d20_rows_in_w5_reads=len(signs), rater_draw_rows_in_w5_reads=int(sum(s in rater for s in signs)),
                nonrater_rows=int(sum(s not in rater for s in signs)),
                clips_with_words={a: f["clips_with_words"] for a, f in feats.items()},
                rater_draw_rows_with_words={a: int(sum(signs[i] in rater for i in f["clips"])) for a, f in feats.items()},
                note="the rule reads D20; W5's D20 reads hold every D20 row, the rater draw's among them")


def run_run(args) -> int:
    from train_text_to_motion import make_store
    store = make_store(args.store)
    plan = stored_plan(store)
    work = Path(args.work_dir)

    def factory():
        cache = CachingStore(store, work / "r2cache")

        def line(draw, arm):
            r = plan["draws"][str(draw)]
            return run_line(r["cache_key"], r["cache_sha256"], arm)

        def shard(draw, arm):
            pin = plan["draws"][str(draw)]["arms"][arm]
            return pinned(cache, pin["shard_key"], pin["shard_sha256"])
        return Composer(cache, line, shard, log=lambda s: print(s, flush=True))
    payload = run_read(store, plan, work, composer_factory=factory, log=lambda s: print(s, flush=True))
    print(json.dumps(dict(statistics=STATISTICS_KEY, void_reasons=len(payload["void_reasons"]))), flush=True)
    return 0


# ---- verdict -------------------------------------------------------------------------------------------------------------------

def make_verdict(plan: dict, stats: dict) -> dict:
    arm = plan["decision_arm"]
    void = list(stats.get("void_reasons") or [])
    by_arm = stats["arms"]
    lev3 = {a: by_arm[a]["lever3"] for a in ARMS}
    out = dict(kind=f"{PROBE}-verdict", declared=DECLARED_COMMIT, declared_rule=declared_rule(), code_digest=code_digest(),
               reviewed_code_digest=code_digest(), decision_arm=arm, void=bool(void), void_reasons=void, w5_verdict=plan["w5_verdict"],
               attempt=stats.get("attempt"), attempts=stats.get("attempts"), plan_sha256=stats["plan_sha256"],
               features_sha256=stats["features_sha256"], rows=stats["rows"], bootstrap=stats["bootstrap"], seed=stats["seed"],
               note=NOT_DECIDED,
               rule=dict(groups=[list(g) for g in GROUPS], likelihood_floor=LIK_FLOOR, bleu_floor=BLEU_FLOOR, spotting_floor=SPOT_FLOOR,
                         likelihood_and_bleu_bound="one-sided 97.5% (percentile 2.5; upper: 97.5)",
                         spotting_bound="95% lower bound (percentile 2.5, as W5's guard)", lever3_interval="95% (percentiles 2.5, 97.5)"))
    if void:
        out["lever2"] = dict(outcome="void", decision_arm=arm, statistics={a: by_arm[a]["lever2"] for a in ARMS})
        out["lever3"] = dict(outcome="void", statistics=lev3)
        return out
    g2 = lever2_outcome(by_arm[arm]["lever2"]["consensus"])
    out["lever2"] = dict(g2, decision_arm=arm, cost=K_COST if g2["outcome"] == "candidate" else None,
                         statistics={a: by_arm[a]["lever2"] for a in ARMS},
                         report_only=dict(v1_own_pick="an upper bound; v1 never chooses", gates_on_other_arms={
                             a: lever2_outcome(by_arm[a]["lever2"]["consensus"])["outcome"] for a in ARMS if a != arm}))
    g3 = lever3_outcome(lev3, plan["lever3_arms"])
    out["lever3"] = dict(g3, cost=LEVER3_COST if g3["outcome"] == "candidate" else None, statistics=lev3)
    return out


def run_verdict(args) -> int:
    from train_text_to_motion import make_store
    store = make_store(args.store)
    if store.exists(VERDICT_KEY):
        raise SystemExit("the verdict stands: the first read stands (write-once)")
    plan = stored_plan(store)
    if not store.exists(STATISTICS_KEY):
        raise SystemExit("no stored statistics: `run` first")
    stats = json.loads(store.get(STATISTICS_KEY))
    if stats.get("code_digest") != code_digest() or stats.get("plan_sha256") != sha256(store.get(PLAN_KEY)):
        raise SystemExit("the statistics were made by other code or under another plan")
    if stats.get("bootstrap") != BOOT or stats.get("seed") != SEED:
        raise SystemExit(f"the statistics used {stats.get('bootstrap')} resamples at seed {stats.get('seed')}, not the declared {BOOT} at {SEED}")
    v = make_verdict(plan, stats)
    data = dumps(v)
    if args.output_file:
        with open(args.output_file, "xb") as f:
            f.write(data)
    put_once(store, VERDICT_KEY, data)
    print(json.dumps(dict(verdict=VERDICT_KEY, void=v["void"], lever2=v["lever2"]["outcome"], lever3=v["lever3"]["outcome"])), flush=True)
    return 0


# ---- check-motion: the loader on some clips of one draw (outcome-blind; writes nothing) ----------------------------------------

def run_check_motion(args) -> int:
    """Re-compose some clips of one stored W5 draw (all four arms) and prove them equal to its stored shard rows; or, with ``--a10``,
    the official arm on a10's stored cache against a10's stored shard (the draw W5's pods reproduce). Plans and motion only."""
    from train_text_to_motion import make_store
    store = make_store(args.store)
    cache = CachingStore(store, Path(args.work_dir) / "r2cache")
    if args.a10:
        import importlib
        sys.path.insert(0, str(ROOT / "scripts" / "w5"))
        try:
            VM = importlib.import_module("variant_motion")
        finally:
            sys.path.remove(str(ROOT / "scripts" / "w5"))

        def line(draw, arm):
            return f"{VM.A10} --wrist-span-read {ARM_OPTIONS[arm]}".split()

        def shard(draw, arm):
            return pinned(cache, VM.STORED, VM.STOREDSHA)
        arms = ("official",)
    else:
        def line(draw, arm):
            ck = V.cache_key(draw, args.attempt)
            return run_line(ck, sha256(cache.get(ck)), arm)

        def shard(draw, arm):
            return cache.get(shard_key(draw, args.attempt, arm))
        arms = ARMS
    t0 = time.time()
    comp = Composer(cache, line, shard, arms=arms, cache_draw=not args.a10, log=lambda s: print(s, flush=True))
    t1 = time.time()
    out = comp.compose_draw(args.draw, clips=range(args.start, args.start + args.clips))
    print(json.dumps(dict(check_motion="equal", draw=args.draw, a10=bool(args.a10), clips=args.clips, arms=list(arms),
                          setup_seconds=round(t1 - t0), compose_seconds=round(time.time() - t1),
                          checks={a: out["checks"][a] for a in arms}, peak_rss_gb=round(P.peak_rss_bytes() / 2 ** 30, 2))), flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    a = sub.add_parser("plan")
    a.add_argument("--output-file")
    a = sub.add_parser("run")
    a.add_argument("--work-dir", required=True)
    a = sub.add_parser("verdict")
    a.add_argument("--output-file")
    a = sub.add_parser("check-motion")
    a.add_argument("--draw", type=int, default=9)
    a.add_argument("--attempt", type=int, default=1)
    a.add_argument("--start", type=int, default=0)
    a.add_argument("--clips", type=int, default=10)
    a.add_argument("--a10", action="store_true")
    a.add_argument("--work-dir", required=True)
    for s in sub.choices.values():
        s.add_argument("--store", default="r2")
    args = p.parse_args(argv)
    return dict(plan=run_plan, run=run_run, verdict=run_verdict, check_motion=run_check_motion)[args.command.replace("-", "_")](args)


if __name__ == "__main__":
    raise SystemExit(main())
