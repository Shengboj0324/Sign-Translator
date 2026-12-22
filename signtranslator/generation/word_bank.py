"""Continuous-signing word bank (docs/research/two_week_build_plan.md, Track 2): caption-constrained word spotting.

Our composition stitches per-word motion learned from isolated citation-form corpora. The literature's largest
stitching gain came from continuous-signing word instances (Walsh et al. 2024, 3.12 -> 6.67 BLEU-4). We hold hours of
continuous signing with English captions but no word boundaries. This module finds them. It is the pure core: numpy
only, no store, no torch, no model. ``scripts/word_bank.py`` feeds it the selector's window reads.

**Candidates** (``caption_candidates``): the caption's words are selected exactly as the composition selects them
(``compositional.select_words`` on the generator's training vocabulary: greedy longest entry, inflection fallback, stop
words dropped). Each entry maps to the selector's label by the best-of-16 cache's rule (``entry_label``, identical to
``scripts/round20_lib.entry_label``). An entry with no label cannot be spotted and is counted, never guessed. Repeats
count once.

**Reads.** The pipeline selector, recogniser v3d (``SELECTOR_RUN``; the best-of-16 word chooser, not an instrument),
reads windows of the clip (``window_spans``): cores of ``WindowGrid.core_seconds`` every ``hop_frames`` frames, each
read with ``pad_seconds`` of context either side (v3d's own in-context gate, G7, read annotated ASLLRP signs with 0.1 s
of context). For a window and a candidate label, ``score`` is the label's log-probability and ``margin`` is the score
minus the best *other* label's log-probability (positive: the label is the window's top-1). ``loc_margin`` is the
score minus the same label's best score on a window disjoint from it (how sure the selector is that the word is here
and not elsewhere in the clip). Instruments are never used (``check_selector_run``): v1, its parent, the mirror and
recogniser v2 are refused by name, and any run other than v3d is refused.

**Gate and assignment** (``segment``). A window passes for a word when score >= ``Gate.min_score``, margin >=
``Gate.min_margin`` and loc_margin >= ``Gate.min_loc_margin``. Passing windows are ranked by the score less
``Gate.length_penalty`` x log2(core length / shortest core) and thinned per word by non-maximum suppression (IoU > 0.5
to a better kept window) to the best ``keep`` (default 6). The assignment then gives each word
at most one span, the spans pairwise disjoint, and **no order constraint** (ASL order differs from English). It is
exact over the thinned candidates (``assign``, a weighted-interval dynamic programme over word subsets): it maximises
the number of words placed, then the sum of their ranking scores. Above ``EXACT_WORDS`` candidate words it falls back to a
greedy choice by score, and says so.

**Records** (``bank_record``, ``validate_record``): ``{word, label, corpus, clip_id, signer, path, start_frame,
end_frame, fps, score, margin, loc_margin, caption_sha, state_sha256, bank_version}``; frames are inclusive indices of
the clip resampled to ``fps`` (24), ``path`` is ``two-camera`` or ``one-camera``. How2Sign two-camera records are never spotted on two-camera states: they are the one-camera clip's spans carried
onto the two-camera clip of the same clip id (``slice_start``, ``carry_span``: the two-camera clock is a slice of the
one-camera clock). A record from a How2Sign signer other
than c02 / c04 is refused (c01, c03, c05 are the validation signers the realigned train CSV also holds; c00 is the held
-out signer), as are ASLLRP records (validation ground truth only) and records whose spans overlap in one clip
(``check_disjoint``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from typing import Iterable, Mapping, Sequence

import numpy as np

BANK_VERSION = "word-bank-v1"
FPS = 24.

# ---- the selector (allowed) and the instruments (never) -------------------------------------------------------------

SELECTOR_RUN = "sign-recognizer-v3d"
SELECTOR_CHECKPOINT = "training-runs/sign-recognizer-v3d/checkpoints/step-00012000.pt"
SELECTOR_CHECKPOINT_SHA256 = "0c6c10e232037e869f3983ed6df16df44b3e0a092cbfa34d40ca744cbf00a4e2"
SELECTOR_CONFIG_SHA256 = "6b9c2b16752f51de69e943de476a18ea2045942ef5fec11aa052f557bb344625"
SELECTOR_CLASSES = 2731
#: Instruments: v1, its parent (UWB), the one-camera mirror, recogniser v2. They grade the generator and never choose.
INSTRUMENT_RUNS = ("back-translator-kp2d-uwb-ft-v1", "back-translator-kp2d-uwb-v2",
                   "back-translator-kp2d-uwb-ft-mono-v1", "sign-recognizer-v2")


class InstrumentRefused(RuntimeError):
    """A run other than the pipeline selector was asked to segment."""


def check_selector_run(run: str, checkpoint_key: str | None = None) -> str:
    """``run`` itself when it is the pipeline selector (and ``checkpoint_key``, when given, is its pinned checkpoint);
    otherwise raises: an instrument by name, any other run as unknown. Back-translators are refused by prefix too."""
    if run in INSTRUMENT_RUNS or str(run).startswith("back-translator"):
        raise InstrumentRefused(f"{run} is an instrument: it never chooses or segments")
    if run != SELECTOR_RUN:
        raise InstrumentRefused(f"{run} is not the pipeline selector {SELECTOR_RUN}")
    if checkpoint_key is not None and checkpoint_key != SELECTOR_CHECKPOINT:
        raise InstrumentRefused(f"{checkpoint_key} is not the selector's pinned checkpoint {SELECTOR_CHECKPOINT}")
    return run


# ---- corpora, paths and signers -------------------------------------------------------------------------------------

H2S_TWO_VIEW = "how2sign-two-view-text-v1"        # Sapiens two-camera states (the r10 mix's How2Sign records)
H2S_MONOCULAR = "how2sign-video-estimate-v1"       # the same clips' one-camera MediaPipe states
YOUTUBE = "youtube-asl-v1"
ASLLRP = "asllrp-dai2-gloss-v1"                    # ground truth for validation only, never banked
PATHS = {H2S_TWO_VIEW: "two-camera", H2S_MONOCULAR: "one-camera", YOUTUBE: "one-camera"}
BANK_CORPORA = tuple(PATHS)
H2S_CORPORA = (H2S_TWO_VIEW, H2S_MONOCULAR)
H2S_BANK_SIGNERS = frozenset({"c02", "c04"})
#: How2Sign c00 is the held-out signer; c01, c03, c05 are the validation (D20 / C20) signers.
EVALUATION_SIGNERS = frozenset({"c00", "c01", "c03", "c05"})
ASLLRP_TEST_SIGNERS = frozenset({"Ben"})


class SignerRefused(ValueError):
    """A record from a signer (or corpus) the bank must never read."""


def check_signer(corpus: str, signer: str | None) -> str:
    """The signer when ``corpus`` may be banked from them; raises ``SignerRefused`` otherwise."""
    if corpus in H2S_CORPORA:
        if signer in EVALUATION_SIGNERS:
            raise SignerRefused(f"How2Sign signer {signer} is an evaluation signer: never banked")
        if signer not in H2S_BANK_SIGNERS:
            raise SignerRefused(f"How2Sign signer {signer!r} is not c02 or c04")
        return signer
    if corpus == YOUTUBE:
        if not signer or not str(signer).startswith("yt:") or len(str(signer)) < 4:
            raise SignerRefused(f"YouTube-ASL signer {signer!r} must be its channel, 'yt:<channel id>'")
        return signer
    if corpus == ASLLRP:
        raise SignerRefused("ASLLRP is validation ground truth (research only): never banked")
    raise SignerRefused(f"{corpus!r} is not a bank corpus")


def check_validation_signer(signer: str | None) -> str:
    """ASLLRP validation reads train and val signers only: the test signer (Ben) is never read."""
    if signer in ASLLRP_TEST_SIGNERS or not signer:
        raise SignerRefused(f"ASLLRP signer {signer!r} is the test partition or unknown: never read")
    return signer


# ---- caption candidates ---------------------------------------------------------------------------------------------

def entry_label(entry: str, labels) -> str | None:
    """The selector's label of a vocabulary entry (``scripts/round20_lib.entry_label``'s rule): the entry upper-cased,
    a multi-word entry joined by a space, without spaces or with hyphens; None when no form is a label."""
    labels = labels if isinstance(labels, (set, frozenset, dict)) else set(labels)
    words = entry.upper().split()
    for form in (" ".join(words), "".join(words), "-".join(words)):
        if form in labels:
            return form
    return None


def caption_sha(caption: str) -> str:
    return hashlib.sha256((caption or "").encode("utf-8")).hexdigest()


def caption_candidates(caption: str, vocab, labels) -> dict:
    """``{"candidates": [(entry, label)], "unlabelled": [entry], "entries": [entry]}`` for one caption: the entries the
    composition would select (English order, first occurrence each), those with a selector label, and those without."""
    from .compositional import select_words
    entries, seen = [], set()
    for e in select_words(caption, vocab):
        if e not in seen:
            seen.add(e)
            entries.append(e)
    cands, unlabelled, used = [], [], set()
    for e in entries:
        lab = entry_label(e, labels)
        if lab is None or lab == "I":           # the label "I" is the pronoun's (round20_word_cache), never a letter
            unlabelled.append(e)
        elif lab not in used:                   # two entries with one label are one word to spot
            used.add(lab)
            cands.append((e, lab))
    return dict(candidates=cands, unlabelled=unlabelled, entries=entries)


# ---- windows --------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class WindowGrid:
    core_seconds: tuple = (.25, .35, .5, .7, .95)
    pad_seconds: float = .1
    hop_frames: int = 2
    fps: float = FPS

    def to_dict(self) -> dict:
        return dict(asdict(self), core_seconds=list(self.core_seconds))


def window_spans(frames: int, grid: WindowGrid = WindowGrid()) -> np.ndarray:
    """(W, 4) int array of windows over a clip of ``frames`` frames: core ``lo``, ``hi`` (inclusive) and the read's cut
    ``[cut_lo, cut_hi)`` (the core with ``pad_seconds`` either side, clipped). Cores of each length every
    ``hop_frames``; a length longer than the clip is skipped; a clip shorter than every length is one whole-clip core.
    Rows are unique and sorted."""
    if frames < 1:
        return np.zeros((0, 4), dtype=np.int64)
    pad, hop = int(round(grid.pad_seconds * grid.fps)), max(int(grid.hop_frames), 1)
    rows = set()
    for s in grid.core_seconds:
        n = max(int(round(s * grid.fps)), 1)
        if n > frames:
            continue
        starts = list(range(0, frames - n + 1, hop))
        if starts[-1] != frames - n:                 # the clip's last frames are always covered
            starts.append(frames - n)
        for a in starts:
            rows.add((a, a + n - 1))
    if not rows:
        rows.add((0, frames - 1))
    out = np.array(sorted(rows), dtype=np.int64)
    return np.column_stack([out, np.maximum(out[:, 0] - pad, 0), np.minimum(out[:, 1] + 1 + pad, frames)])


def span_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of two half-open intervals ``[start, stop)``."""
    inter = max(0., min(a[1], b[1]) - max(a[0], b[0]))
    union = (a[1] - a[0]) + (b[1] - b[0]) - inter
    return inter / union if union > 0 else 0.


def frames_iou(a, b) -> float:
    """IoU of two inclusive frame spans ``(lo, hi)``."""
    return span_iou((a[0], a[1] + 1), (b[0], b[1] + 1))


# ---- the selector's reads, compact ------------------------------------------------------------------------------------

def compact_reads(logp: np.ndarray, keep_ids: Iterable[int]) -> dict:
    """What segmentation needs of a (W, C) log-softmax: the kept labels' columns and each window's top two."""
    logp = np.asarray(logp, dtype=np.float32)
    if logp.ndim != 2 or logp.shape[1] < 2:
        raise ValueError("log-probabilities must be (windows, classes >= 2)")
    keep = sorted(set(int(i) for i in keep_ids))
    if logp.shape[0]:
        part = np.argpartition(-logp, 1, axis=1)[:, :2]
        vals = np.take_along_axis(logp, part, 1)
        order = np.argsort(-vals, axis=1, kind="stable")
        top_idx = np.take_along_axis(part, order, 1)
        top_val = np.take_along_axis(vals, order, 1)
    else:
        top_idx, top_val = np.zeros((0, 2), np.int64), np.zeros((0, 2), np.float32)
    return dict(ids=np.array(keep, dtype=np.int64), cols=logp[:, keep], top1=top_val[:, 0].copy(),
                top1_id=top_idx[:, 0].astype(np.int64), top2=top_val[:, 1].copy())


def label_reads(compact: Mapping, label_id: int) -> tuple[np.ndarray, np.ndarray]:
    """(score, margin) per window for one kept label: its log-probability, and that minus the best other label's."""
    where = np.flatnonzero(np.asarray(compact["ids"]) == int(label_id))
    if not len(where):
        raise KeyError(f"label {label_id} was not kept in the compact reads")
    score = np.asarray(compact["cols"])[:, where[0]].astype(np.float64)
    other = np.where(np.asarray(compact["top1_id"]) == int(label_id), compact["top2"], compact["top1"]).astype(np.float64)
    return score, score - other


def disjoint_matrix(spans: np.ndarray) -> np.ndarray:
    """(W, W) bool: window j's core shares no frame with window i's."""
    spans = np.asarray(spans)
    lo, hi = spans[:, 0], spans[:, 1]
    return (hi[None, :] < lo[:, None]) | (lo[None, :] > hi[:, None])


def location_margins(spans: np.ndarray, score: np.ndarray, disjoint: np.ndarray | None = None) -> np.ndarray:
    """(W,) each window's score minus the best score of the same label on a window whose core is disjoint from its
    core (+inf when none is)."""
    score = np.asarray(score, dtype=np.float64)
    dis = disjoint_matrix(spans) if disjoint is None else disjoint
    other = np.where(dis, score[None, :], -np.inf).max(1) if len(score) else np.zeros(0)
    return score - other


# ---- the gate and the assignment ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Gate:
    """The floors a window must pass for a word, and ``length_penalty`` (lambda): passing windows are ranked, thinned
    and assigned by score - lambda log2(core frames / the clip's shortest core frames), so a longer window must read
    better to win (the selector favours long windows: on ASLLRP dev their spans ran 2x the annotated sign). The floors
    always apply to the raw score; records keep the raw score."""
    min_score: float
    min_margin: float
    min_loc_margin: float = -math.inf
    length_penalty: float = 0.

    def to_dict(self) -> dict:
        return dict(min_score=self.min_score, min_margin=self.min_margin,
                    min_loc_margin=None if self.min_loc_margin == -math.inf else self.min_loc_margin,
                    length_penalty=self.length_penalty)

    @classmethod
    def from_dict(cls, d: Mapping) -> "Gate":
        loc = d.get("min_loc_margin")
        return cls(float(d["min_score"]), float(d["min_margin"]), -math.inf if loc is None else float(loc),
                   float(d.get("length_penalty") or 0.))

    def key(self) -> str:
        loc = "none" if self.min_loc_margin == -math.inf else f"{self.min_loc_margin:g}"
        return f"s{self.min_score:g}_m{self.min_margin:g}_l{loc}_p{self.length_penalty:g}"


@dataclass(frozen=True)
class Candidate:
    word: str
    label: str
    lo: int
    hi: int
    score: float
    margin: float
    loc_margin: float
    rank: float | None = None          # the ranking score (length-penalised); None: the raw score

    @property
    def value(self) -> float:
        return self.score if self.rank is None else self.rank


EXACT_WORDS = 12
KEEP = 6
NMS_IOU = .5


def word_candidates(word: str, label: str, spans: np.ndarray, score: np.ndarray, margin: np.ndarray, gate: Gate,
                    *, loc: np.ndarray | None = None, keep: int = KEEP, nms_iou: float = NMS_IOU) -> list[Candidate]:
    """The gate's passing windows of one word, thinned: best ranking score first (ties: shorter, then earlier), a window
    dropped when its core's IoU with a kept one exceeds ``nms_iou``, at most ``keep``. ``loc``: the word's
    ``location_margins`` over every window of the clip (computed when not given)."""
    spans = np.asarray(spans)
    score, margin = np.asarray(score, dtype=np.float64), np.asarray(margin, dtype=np.float64)
    loc = location_margins(spans, score) if loc is None else np.asarray(loc, dtype=np.float64)
    ok = np.flatnonzero((score >= gate.min_score) & (margin >= gate.min_margin) & (loc >= gate.min_loc_margin))
    if not len(ok):
        return []
    n = (spans[:, 1] - spans[:, 0] + 1).astype(np.float64)
    rank = score - gate.length_penalty * np.log2(n / n.min()) if gate.length_penalty else score
    order = ok[np.lexsort((spans[ok, 0], spans[ok, 1] - spans[ok, 0], -rank[ok]))]
    kept: list[int] = []
    for i in order:
        if all(frames_iou(spans[i, :2], spans[j, :2]) <= nms_iou for j in kept):
            kept.append(int(i))
            if len(kept) >= keep:
                break
    return [Candidate(word, label, int(spans[i, 0]), int(spans[i, 1]), float(score[i]), float(margin[i]),
                      float(loc[i]), None if not gate.length_penalty else float(rank[i])) for i in kept]


def assign(candidates: Sequence[Candidate], *, exact_words: int = EXACT_WORDS) -> tuple[list[Candidate], str]:
    """(chosen candidates in time order, method). At most one span per word, spans pairwise disjoint, no order
    constraint. ``exact``: weighted interval scheduling over the candidates sorted by end frame, with the set of words
    used in the state, maximising (words placed, sum of ranking scores); ties keep the earlier state.
    ``greedy`` above ``exact_words`` distinct words: best score first, skipping used words and overlaps."""
    cands = sorted(candidates, key=lambda c: (c.hi, c.lo, c.word, -c.value))
    words = sorted({c.word for c in cands})
    if len(words) > exact_words:
        chosen, used = [], set()
        for c in sorted(cands, key=lambda c: (-c.value, c.lo, c.word)):
            if c.word not in used and all(c.hi < d.lo or c.lo > d.hi for d in chosen):
                chosen.append(c)
                used.add(c.word)
        return sorted(chosen, key=lambda c: (c.lo, c.word)), "greedy"
    bit = {w: 1 << k for k, w in enumerate(words)}
    ends = np.array([c.hi for c in cands], dtype=np.int64)
    # dp[i]: {mask: (value, back)} over cands[:i]; value (count, score sum); back ("skip",) or ("take", p, prev mask)
    dp: list[dict] = [{0: ((0, 0.), None)}]
    for i, c in enumerate(cands, start=1):
        cur = {m: (v, ("skip",)) for m, (v, _) in dp[i - 1].items()}
        p = min(int(np.searchsorted(ends, c.lo, side="left")), i - 1)     # cands[:p] all end before c starts
        for m, (v, _) in dp[p].items():
            if m & bit[c.word]:
                continue
            new, m2 = (v[0] + 1, v[1] + c.value), m | bit[c.word]
            if m2 not in cur or new > cur[m2][0]:
                cur[m2] = (new, ("take", p, m))
        dp.append(cur)
    final = dp[-1]
    mask = min(final, key=lambda m: (-final[m][0][0], -final[m][0][1], m))
    chosen, i = [], len(cands)
    while i > 0 and mask:
        back = dp[i][mask][1]
        if back[0] == "skip":
            i -= 1
        else:
            chosen.append(cands[i - 1])
            i, mask = back[1], back[2]
    if mask:
        raise AssertionError("the assignment's back-pointers did not reach the empty set")
    return sorted(chosen, key=lambda c: (c.lo, c.word)), "exact"


def word_reads(compact: Mapping, spans: np.ndarray, candidates: Sequence[tuple[str, str]],
               label_index: Mapping[str, int]) -> dict:
    """{label: (score, margin, loc)} per window for each candidate label: computed once per clip, read by any gate."""
    dis = disjoint_matrix(spans)
    out = {}
    for _, label in candidates:
        score, margin = label_reads(compact, label_index[label])
        out[label] = (score, margin, location_margins(spans, score, dis))
    return out


def segment(compact: Mapping, spans: np.ndarray, candidates: Sequence[tuple[str, str]], label_index: Mapping[str, int],
            gate: Gate, *, reads: Mapping | None = None, keep: int = KEEP, exact_words: int = EXACT_WORDS) -> dict:
    """One clip: ``{"spans": [Candidate] in time order, "method", "words_gated"}`` for ``candidates`` (entry, label)
    given the selector's compact reads over ``spans`` (``window_spans``); ``reads``: ``word_reads``' cache."""
    reads = word_reads(compact, spans, candidates, label_index) if reads is None else reads
    pool, gated = [], 0
    for word, label in candidates:
        score, margin, loc = reads[label]
        cs = word_candidates(word, label, spans, score, margin, gate, loc=loc, keep=keep)
        gated += bool(cs)
        pool += cs
    chosen, method = assign(pool, exact_words=exact_words)
    check_disjoint([(c.lo, c.hi) for c in chosen])
    if len({c.word for c in chosen}) != len(chosen):
        raise AssertionError("a word was placed twice")
    return dict(spans=chosen, method=method, words_gated=gated)


# ---- two-camera spans from one-camera spotting ----------------------------------------------------------------------

class AlignmentRefused(ValueError):
    """A two-camera clip that is not a frame-exact slice of its one-camera clip, or a rate that is not the bank's."""


def slice_start(mono_ts, two_ts, *, tol: float = 1e-6) -> int:
    """The one-camera frame index where the two-camera clip starts. The two-camera clip's native timestamps must be
    consecutive native timestamps of the one-camera clip (``two_view_states.triangulated_state``: ``times =
    monocular.timestamps[frames]``), each equal within ``tol`` seconds; anything else raises ``AlignmentRefused``."""
    mono_ts, two_ts = np.asarray(mono_ts, dtype=np.float64), np.asarray(two_ts, dtype=np.float64)
    if not len(two_ts) or len(two_ts) > len(mono_ts):
        raise AlignmentRefused(f"two-camera clip of {len(two_ts)} frames against {len(mono_ts)} one-camera frames")
    k = int(np.argmin(np.abs(mono_ts - two_ts[0])))
    if k + len(two_ts) > len(mono_ts):
        raise AlignmentRefused("the two-camera clip runs past the one-camera clip")
    off = np.abs(mono_ts[k:k + len(two_ts)] - two_ts)
    if float(off.max()) > tol:
        raise AlignmentRefused(f"the two-camera clock is not a slice of the one-camera clock (offset {off.max():.6f} s)")
    return k


def carry_span(lo: int, hi: int, *, fps: float, mono_t0: float, two_t0: float, two_frames: int):
    """An inclusive span of the one-camera clip resampled to ``fps`` from its first timestamp ``mono_t0``, on the
    two-camera clip resampled to ``fps`` from ``two_t0`` (same clock, seconds): ``(lo, hi)`` there, or None when the
    span is not wholly inside the two-camera clip's ``two_frames`` frames."""
    d = (float(mono_t0) - float(two_t0)) * fps
    lo2, hi2 = int(round(lo + d)), int(round(hi + 1 + d)) - 1
    if lo2 < 0 or hi2 > two_frames - 1 or hi2 < lo2:
        return None
    return lo2, hi2


def check_rates(*rates: float, fps: float = FPS, tol: float = .01) -> None:
    """Every resampled clip of a pair runs at ``fps`` (within ``tol``); raises ``AlignmentRefused``."""
    for r in rates:
        if abs(float(r) - fps) > tol * fps:
            raise AlignmentRefused(f"a clip runs at {r:.3f} fps, not {fps:g}")


def control_candidates(caps: Sequence[Sequence], k: int) -> list:
    """The other-sentence control of item ``k``: item k + 1's candidates (cyclic) whose labels are not item k's own.
    ``caps``: each item's [(entry, label)]. The validation and the bank build it the same way."""
    if len(caps) < 2:
        return []
    own = {lb for _, lb in caps[k]}
    return [x for x in caps[(k + 1) % len(caps)] if x[1] not in own]


# ---- records --------------------------------------------------------------------------------------------------------

class OverlapRefused(ValueError):
    """Two spans of one clip overlap."""


def check_disjoint(spans: Iterable[Sequence[int]]) -> None:
    """Raises ``OverlapRefused`` when any two inclusive frame spans share a frame (or a span is reversed)."""
    s = sorted((int(a), int(b)) for a, b in spans)
    for a, b in s:
        if b < a:
            raise OverlapRefused(f"span ({a}, {b}) is reversed")
    for (a0, b0), (a1, b1) in zip(s, s[1:]):
        if a1 <= b0:
            raise OverlapRefused(f"spans ({a0}, {b0}) and ({a1}, {b1}) overlap")


RECORD_KEYS = ("word", "label", "corpus", "clip_id", "signer", "path", "start_frame", "end_frame", "fps", "score",
               "margin", "loc_margin", "caption_sha", "state_sha256", "bank_version")


def bank_record(c: Candidate, *, corpus: str, clip_id: str, signer: str, caption: str, state_sha256: str,
                fps: float = FPS) -> dict:
    """One bank record (module docstring), checked."""
    rec = dict(word=c.word, label=c.label, corpus=corpus, clip_id=clip_id, signer=signer, path=PATHS.get(corpus),
               start_frame=int(c.lo), end_frame=int(c.hi), fps=float(fps), score=round(float(c.score), 5),
               margin=round(float(c.margin), 5),
               loc_margin=None if not math.isfinite(c.loc_margin) else round(float(c.loc_margin), 5),
               caption_sha=caption_sha(caption), state_sha256=state_sha256, bank_version=BANK_VERSION)
    return validate_record(rec)


def validate_record(rec: Mapping) -> dict:
    """``rec`` when it is a well-formed bank record of an allowed corpus, path and signer; raises otherwise."""
    missing = [k for k in RECORD_KEYS if k not in rec]
    if missing:
        raise ValueError(f"bank record lacks {missing}")
    check_signer(rec["corpus"], rec["signer"])
    if rec["path"] != PATHS[rec["corpus"]]:
        raise ValueError(f"{rec['corpus']} is {PATHS[rec['corpus']]}, not {rec['path']}")
    if not (isinstance(rec["start_frame"], int) and isinstance(rec["end_frame"], int)
            and 0 <= rec["start_frame"] <= rec["end_frame"]):
        raise ValueError(f"bad frames {rec['start_frame']}..{rec['end_frame']}")
    if not (isinstance(rec["fps"], float) and rec["fps"] > 0):
        raise ValueError("fps must be a positive float")
    for k in ("caption_sha", "state_sha256"):
        if not (isinstance(rec[k], str) and len(rec[k]) == 64):
            raise ValueError(f"{k} must be a SHA-256")
    if not rec["word"] or not rec["label"]:
        raise ValueError("a record needs its word and label")
    return dict(rec)


def check_bank(records: Iterable[Mapping]) -> dict:
    """Every record valid, one span per (clip, path, word) and no overlap within a clip's path; counts back."""
    by_clip: dict = {}
    n = 0
    for r in records:
        validate_record(r)
        by_clip.setdefault((r["corpus"], r["clip_id"]), []).append(r)
        n += 1
    for key, rs in by_clip.items():
        if len({r["word"] for r in rs}) != len(rs):
            raise ValueError(f"{key}: a word has two spans")
        check_disjoint([(r["start_frame"], r["end_frame"]) for r in rs])
    return dict(records=n, clips=len(by_clip))


__all__ = ["BANK_VERSION", "FPS", "SELECTOR_RUN", "SELECTOR_CHECKPOINT", "SELECTOR_CHECKPOINT_SHA256",
           "SELECTOR_CONFIG_SHA256", "SELECTOR_CLASSES", "INSTRUMENT_RUNS", "InstrumentRefused", "check_selector_run",
           "H2S_TWO_VIEW", "H2S_MONOCULAR", "YOUTUBE", "ASLLRP", "PATHS", "BANK_CORPORA", "H2S_CORPORA",
           "H2S_BANK_SIGNERS", "EVALUATION_SIGNERS", "SignerRefused", "check_signer", "check_validation_signer",
           "entry_label", "caption_sha", "caption_candidates", "WindowGrid", "window_spans", "span_iou", "frames_iou",
           "compact_reads", "label_reads", "disjoint_matrix", "location_margins", "word_reads", "Gate", "Candidate", "word_candidates", "assign",
           "segment", "control_candidates", "AlignmentRefused", "slice_start", "carry_span", "check_rates", "OverlapRefused", "check_disjoint", "RECORD_KEYS", "bank_record", "validate_record", "check_bank"]
