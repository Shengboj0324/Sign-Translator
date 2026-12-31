"""The DailyMoth news word bank's pure core (``reports/research/dm_news_word_bank.md`` sections 3-4; ``reports/dm_news_bank_build.md``):
Tier B recurrence spotting, the joint disjoint assignment with Tier A, the S3 quality gate and the bank's entry format. numpy only: no
store, no model, no reader. **No instrument** (back-translator v1, its parent, the mirror, recogniser v2, the fingerspelling grader) is
imported or called by anything here, and no recogniser either: Tier B is recogniser-free by design (v3d is allowed only as the Tier A
selector, whose spans arrive here as plain records).

**Features** (``frame_features``), per frame at 24 fps, three groups:
- ``wrists``: both wrists from the shoulder in the chest frame (``composition_space.wrist_from_shoulder``), 6 values;
- ``fingers``: the dominant hand's 15 finger rotations (6D), 90 values;
- ``mouth``: the mouth blendshapes (``jawOpen`` and every ``mouth*``), news signers mouth English words.
Each group is z-scored per episode (``episode_stats``), invalid frames become the group's mean (0), and each group is scaled by
1/sqrt(its width) so the three weigh the same in a frame distance (``normalise``).

**Spotting** (``spot``) for one lemma w: positives P (up to 40 clips whose caption holds w, from at least 3 episodes; ``pick_positives``)
and negatives N (40 clips without w, matched on length; ``pick_negatives``). Every positive's windows (cores of ``CORE_SECONDS``, every
``HOP`` frames; ``window_grid``) are scored: the median over the other positives of the window's best subsequence-DTW distance
(``window_dtw``) minus the same median over the negatives. Each positive's best window is its candidate; the prototype is the medoid of the
better half of those candidates; it is re-matched into every clip and the medoid of the better half of its matches becomes the next
prototype, twice (multiple-instance refinement, Buehler et al. 2009; Pfister et al. 2013). The result keeps, per clip, the prototype's
best match (distance and span), the AUC of positive against negative distances (``auc``: computed from distances, nothing learned), the
consistency (median distance to the accepted instances) and the accepted instances: matches whose distance is at most the
``accept_quantile`` quantile of the negatives' distances.

**Assignment** (``assign_joint``): one clip's candidate spans from every lemma, Tier A's and Tier B's, at most one per word, pairwise
disjoint, no order constraint (ASL order differs from English). Exact over word subsets (weighted interval scheduling) up to ``EXACT_WORDS``
words: it maximises the words placed, then Tier A's words placed (the labelled selector outranks recurrence), then the sum of values.

**Gate** (``gate_word``, S3): a word enters the bank only when every check holds (support >= 5 instances from >= 3 episodes; consistency at
most the bank-dev bound; AUC >= 0.8; physical checks on each instance: hands tracked on >= 90% of core frames, the dominant forearm
solved, the elbows in the image, a core of 0.15-1.2 s, not a fingerspelling span, not a point (IX); the caption leak check passed). Its
thresholds come only from bank-dev (``fit_thresholds``, which refuses any other episode).

**Entries** (``bank_entry``): ``dm:<lemma>``, the word-cache state format: a state clip (the instance's span plus ``EXEMPLAR_PAD`` seconds
each side, 24 fps) with ``state_key``/``state_sha256``, its typical seconds (the clip's own length, so the composition's sign-fitted core is
exactly the span plus the core margin) and core fraction, ranked instances (medoid first: draw k uses the k-th).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence

import numpy as np

from ..data import dailymoth as D

FPS = 24.
CORE_SECONDS = (.2, .35, .5, .7, 1.)
HOP = 2
MAX_POSITIVES = 40
MIN_EPISODES = 3
NEGATIVES = 40
REFINE = 2
EXACT_WORDS = 12
PREFIX = "dm:"
VIA = "dm-bank"
BANK_VERSION = "dm-news-bank-v1"
EXEMPLAR_PAD = .1
GROUPS = ("wrists", "fingers", "mouth")
#: instruments: never imported, never called, never a selector (v3d may be the Tier A selector only)
INSTRUMENT_RUNS = ("back-translator-kp2d-uwb-ft-v1", "back-translator-kp2d-uwb-v2", "back-translator-kp2d-uwb-ft-mono-v1",
                   "sign-recognizer-v2", "fingerspelling-grader")
TIER_A_SELECTOR = "sign-recognizer-v3d"


# ---- features --------------------------------------------------------------------------------------------------------------------

def at_rate(state, fps: float = FPS):
    """``state`` resampled to ``fps`` when its median rate differs by more than 1% (``pose.resample``)."""
    t = np.asarray(state.timestamps)
    rate = 1. / float(np.median(np.diff(t))) if len(t) > 1 else fps
    if abs(rate - fps) <= .01 * fps:
        return state
    from ..pose.resample import resample_motion
    return resample_motion(state, fps)


def mouth_names(names: Sequence[str]) -> list[int]:
    return [k for k, n in enumerate(names) if n == "jawOpen" or n.startswith("mouth")]


def dominant_side(state) -> str:
    """The side whose wrist moves more (mean speed from the shoulder in the chest frame); ties: Right."""
    from .composition_space import wrist_from_shoulder
    speed = {}
    for side in ("Left", "Right"):
        p, ok = wrist_from_shoulder(state, side)
        both = ok[1:] & ok[:-1]
        speed[side] = float(np.linalg.norm(np.diff(p, axis=0), axis=-1)[both].mean()) if both.any() else 0.
    return "Left" if speed["Left"] > speed["Right"] else "Right"


def frame_features(state, dominant: str) -> dict:
    """{group: ((T, d) float, (T,) valid)} of a 24 fps state (module docstring); NaN where invalid."""
    from .composition_space import wrist_from_shoulder
    T = len(state.timestamps)
    out = {}
    w, ok = [], []
    for side in ("Left", "Right"):
        p, v = wrist_from_shoulder(state, side)
        w.append(np.where(v[:, None], p, np.nan))
        ok.append(v)
    out["wrists"] = (np.concatenate(w, axis=1), ok[0] | ok[1])
    hand = state.channels[f"{dominant.lower()}_hand"]
    valid = hand.valid.all(axis=1) if hand.valid.ndim == 2 else hand.valid
    vals = np.asarray(hand.values, dtype=np.float64).reshape(T, -1)
    out["fingers"] = (np.where(valid[:, None], vals, np.nan), valid.astype(bool))
    face = state.channels["face"]
    idx = mouth_names(face.labels)
    if idx:
        fv = np.asarray(face.values, dtype=np.float64)[:, idx, 0]
        fok = face.valid[:, idx].all(axis=1)
        out["mouth"] = (np.where(fok[:, None], fv, np.nan), fok.astype(bool))
    else:
        out["mouth"] = (np.full((T, 1), np.nan), np.zeros(T, dtype=bool))
    return out


def episode_stats(clips: Iterable[Mapping]) -> dict:
    """{group: (mean (d,), std (d,))} over every valid frame of an episode's clips (``frame_features`` outputs)."""
    acc: dict = {}
    for f in clips:
        for g, (x, _) in f.items():
            acc.setdefault(g, []).append(x)
    out = {}
    for g, xs in acc.items():
        x = np.concatenate(xs, axis=0)
        with np.errstate(invalid="ignore"):
            mu = np.nanmean(x, axis=0) if np.isfinite(x).any() else np.zeros(x.shape[1])
            sd = np.nanstd(x, axis=0) if np.isfinite(x).any() else np.ones(x.shape[1])
        mu = np.where(np.isfinite(mu), mu, 0.)
        sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.)
        out[g] = (mu, sd)
    return out


def normalise(feats: Mapping, stats: Mapping) -> np.ndarray:
    """(T, D) float32: each group z-scored with its episode's stats, NaN -> 0, scaled by 1/sqrt(width); groups in ``GROUPS`` order."""
    parts = []
    for g in GROUPS:
        x, _ = feats[g]
        mu, sd = stats[g]
        z = (x - mu) / sd
        z = np.where(np.isfinite(z), z, 0.)
        parts.append(z / math.sqrt(x.shape[1]))
    return np.concatenate(parts, axis=1).astype(np.float32)


# ---- lemmas (the coverage study's own rule: scripts/dm_bank_coverage.py) ---------------------------------------------------------------

def lemma(token: str, lexicon: Mapping) -> str:
    """A token's lexicon lemma, else its irregular lemma, else itself (``dm_bank_coverage.lemma``)."""
    from . import lexical_miss as L
    row = lexicon["words"].get(token)
    return row[1] if row and row[1] else L.IRREGULAR.get(token, token)


def never_bankable(form: str) -> bool:
    """Function, stop, modal and negation words, numbers, single letters and L's forbidden targets (``dm_bank_coverage.never_bankable``)."""
    from ..eval import content_words as CW
    from . import lexical_miss as L
    from .compositional import STOP_WORDS
    return (len(form) < 2 or not form.isalpha() or form in STOP_WORDS or form in CW.FUNCTION_WORDS or form in CW.MODAL_WORDS
            or form in CW.NEGATION_WORDS or L.forbidden_target(form))


def caption_lemmas(caption: str, lexicon: Mapping) -> tuple[frozenset, dict]:
    """(bankable lemmas of a caption, {surface token: lemma}) over its ``normalise`` tokens."""
    from .compositional import normalise
    out, surface = set(), {}
    for t in normalise(caption):
        lm = lemma(t, lexicon)
        surface.setdefault(t, lm)
        if not never_bankable(lm):
            out.add(lm)
    return frozenset(out), surface


def bankable(clips: Iterable[Mapping], k: int = 5) -> dict[str, int]:
    """{lemma: captions holding it} for the lemmas in at least ``k`` captions (``clips``: {lemmas})."""
    df: dict[str, int] = {}
    for c in clips:
        for lm in c["lemmas"]:
            df[lm] = df.get(lm, 0) + 1
    return {lm: n for lm, n in sorted(df.items()) if n >= k}


# ---- distances and subsequence DTW -------------------------------------------------------------------------------------------------

def frame_costs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(len(a), len(b)) Euclidean distances between frames."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    sq = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T
    return np.sqrt(np.clip(sq, 0., None))


def window_grid(frames: int, core_seconds=CORE_SECONDS, hop: int = HOP, fps: float = FPS) -> list[tuple[int, np.ndarray]]:
    """[(length m, starts)] of the windows of a clip: cores of each length every ``hop`` frames (the last frames always covered); a length
    longer than the clip is skipped; a clip shorter than every length gives one whole-clip window."""
    out = []
    for s in core_seconds:
        m = max(int(round(s * fps)), 1)
        if m > frames:
            continue
        starts = list(range(0, frames - m + 1, hop))
        if starts[-1] != frames - m:
            starts.append(frames - m)
        out.append((m, np.array(starts, dtype=np.int64)))
    if not out and frames >= 1:
        out.append((frames, np.array([0], dtype=np.int64)))
    return out


def window_dtw_multi(costs: np.ndarray, lengths: Sequence[int], starts: np.ndarray) -> dict:
    """Subsequence DTW of windows of clip A (rows of ``costs``, (nA, nB)) against all of clip B, for every window length in ``lengths`` and
    every start in ``starts`` at once: free start and end in B; steps (1,1), (1,2) and (2,1) (slope constrained: a window can neither
    collapse onto one frame of B nor stretch over many); each cell's cost counted once; the path cost divided by its number of cells. A
    window of length m starting at s is the first m rows of the start's recursion, so one pass serves every length. Returns
    ``{m: (best normalised distance (W,), B start (W,), B end inclusive (W,))}``; a window running past A's end is +inf."""
    C = np.asarray(costs, dtype=np.float64)
    nA, nB = C.shape
    starts = np.asarray(starts, dtype=np.int64)
    W = len(starts)
    lengths = sorted({int(m) for m in lengths if m >= 1})
    inf = np.inf
    out = {}
    if not lengths or nB < 1 or W == 0:
        return {m: (np.full(W, inf), np.zeros(W, dtype=np.int64), np.zeros(W, dtype=np.int64)) for m in lengths}
    M = lengths[-1]
    Cp = np.vstack([C, np.full((M, nB), inf)])               # rows past A's end: +inf
    cols = np.broadcast_to(np.arange(nB, dtype=np.int64), (W, nB))
    rows_prev = Cp[starts]
    D_prev, L_prev, S_prev = rows_prev.copy(), np.ones((W, nB)), cols.copy()
    D_prev2 = L_prev2 = S_prev2 = rows_prev2 = None
    def read(D, L, S):
        with np.errstate(invalid="ignore", divide="ignore"):
            norm = np.where(np.isfinite(D), D / np.maximum(L, 1), inf)
        end = np.argmin(norm, axis=1)
        r = np.arange(W)
        return norm[r, end], S[r, end].astype(np.int64), end.astype(np.int64)
    if 1 in lengths:
        out[1] = read(D_prev, L_prev, S_prev)
    d = np.empty((3, W, nB)); l = np.empty((3, W, nB)); sidx = np.empty((3, W, nB), dtype=np.int64)
    for i in range(1, M):
        c = Cp[starts + i]
        d.fill(inf); l.fill(0); sidx.fill(0)
        d[0, :, 1:] = D_prev[:, :-1] + c[:, 1:]; l[0, :, 1:] = L_prev[:, :-1] + 1; sidx[0, :, 1:] = S_prev[:, :-1]
        d[1, :, 2:] = D_prev[:, :-2] + c[:, 1:-1] + c[:, 2:]; l[1, :, 2:] = L_prev[:, :-2] + 2; sidx[1, :, 2:] = S_prev[:, :-2]
        if i == 1:                                          # the path starts at (0, j) and steps down to (1, j)
            d[2] = rows_prev + c; l[2] = 2; sidx[2] = cols
        else:
            d[2, :, 1:] = D_prev2[:, :-1] + rows_prev[:, 1:] + c[:, 1:]; l[2, :, 1:] = L_prev2[:, :-1] + 2; sidx[2, :, 1:] = S_prev2[:, :-1]
        k = np.argmin(d, axis=0)[None]
        D = np.take_along_axis(d, k, 0)[0]
        L = np.take_along_axis(l, k, 0)[0]
        S = np.take_along_axis(sidx, k, 0)[0]
        D_prev2, L_prev2, S_prev2, rows_prev2 = D_prev, L_prev, S_prev, rows_prev
        D_prev, L_prev, S_prev, rows_prev = D, L, S, c
        if i + 1 in lengths:
            out[i + 1] = read(D, L, S)
    return out


def window_dtw(costs: np.ndarray, m: int, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``window_dtw_multi`` for one window length ``m``: (best normalised distance, B start, B end inclusive) per start."""
    return window_dtw_multi(costs, [m], starts)[int(m)]


def match(query: np.ndarray, clip: np.ndarray) -> tuple[float, int, int]:
    """(distance, start, end inclusive) of the best subsequence-DTW match of a whole ``query`` segment in ``clip``."""
    if len(clip) == 0 or len(query) == 0:
        return math.inf, 0, 0
    d, s, e = window_dtw(frame_costs(query, clip), len(query), np.array([0]))
    return float(d[0]), int(s[0]), int(e[0])


def widen(lo: int, hi: int, frames: int, min_frames: int) -> tuple[int, int]:
    """A span widened symmetrically (then shifted inside the clip) to at least ``min_frames`` frames. The slope-constrained match of an
    m-frame query can cover as few as m/2 frames of the clip; without this, re-using matches as prototypes shrinks the prototype at every
    refinement (the first ASLLRP run collapsed to a 2-frame median core)."""
    n = hi - lo + 1
    if n >= min_frames or frames <= 0:
        return lo, hi
    need = min(min_frames, frames) - n
    lo -= need // 2
    hi += need - need // 2
    if lo < 0:
        hi, lo = hi - lo, 0
    if hi > frames - 1:
        lo, hi = max(0, lo - (hi - frames + 1)), frames - 1
    return int(lo), int(hi)


def segment_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Symmetric segment distance: the mean of a matched inside b and b matched inside a."""
    return .5 * (match(a, b)[0] + match(b, a)[0])


# ---- picking clips ----------------------------------------------------------------------------------------------------------------

def _rank(salt: str, name: str) -> str:
    return hashlib.sha256(f"{salt}|{name}".encode()).hexdigest()


def pick_positives(clips: Sequence[Mapping], lemma: str, *, salt: str = BANK_VERSION, limit: int = MAX_POSITIVES,
                   min_episodes: int = MIN_EPISODES) -> list[Mapping]:
    """Up to ``limit`` clips whose lemma set holds ``lemma``, spread over episodes (round robin over episodes in keyed-hash order, each
    episode's clips in keyed-hash order); [] when they come from fewer than ``min_episodes`` episodes. ``clips``: {name, episode, lemmas,
    frames}."""
    pos = [c for c in clips if lemma in c["lemmas"]]
    by_ep: dict[str, list] = {}
    for c in sorted(pos, key=lambda c: _rank(f"{salt}|{lemma}", c["name"])):
        by_ep.setdefault(c["episode"], []).append(c)
    if len(by_ep) < min_episodes:
        return []
    order = sorted(by_ep, key=lambda e: _rank(f"{salt}|{lemma}|ep", e))
    out, k = [], 0
    while len(out) < limit and any(len(by_ep[e]) > k for e in order):
        for e in order:
            if len(by_ep[e]) > k and len(out) < limit:
                out.append(by_ep[e][k])
        k += 1
    return out


def pick_negatives(clips: Sequence[Mapping], lemma: str, positives: Sequence[Mapping], *, salt: str = BANK_VERSION,
                   n: int = NEGATIVES) -> list[Mapping]:
    """``n`` clips without ``lemma``, matched on length: for each positive in turn the unused clip of nearest length (ties: keyed hash),
    cycling over the positives until ``n`` are chosen."""
    pool = sorted((c for c in clips if lemma not in c["lemmas"]), key=lambda c: _rank(f"{salt}|{lemma}|neg", c["name"]))
    if not pool or not positives:
        return []
    lengths = np.array([c["frames"] for c in pool], dtype=np.float64)
    used = np.zeros(len(pool), dtype=bool)
    out = []
    k = 0
    while len(out) < min(n, len(pool)):
        target = positives[k % len(positives)]["frames"]
        d = np.where(used, np.inf, np.abs(lengths - target))
        j = int(np.argmin(d))
        used[j] = True
        out.append(pool[j])
        k += 1
    return out


# ---- the spotter ------------------------------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class SpotParams:
    core_seconds: tuple = CORE_SECONDS
    hop: int = HOP
    refine: int = REFINE
    medoid_share: float = .5            # the better half of the candidates/matches choose the medoid
    accept_quantile: float = .05        # an instance's distance must be at most this quantile of the negatives' distances

    def to_dict(self) -> dict:
        return dict(dataclasses.asdict(self), core_seconds=list(self.core_seconds))


def window_scores(feats: Sequence[np.ndarray], positives: Sequence[int], negatives: Sequence[int], params: SpotParams) -> list[dict]:
    """Per positive p: its best window ``{clip, lo, hi, score}``, score = median over the other positives of the window's best DTW
    distance minus the same median over the negatives (lower is better). Windows: ``window_grid``."""
    out = []
    for p in positives:
        A = feats[p]
        grids = window_grid(len(A), params.core_seconds, params.hop)
        if not grids:
            continue
        others = [q for q in positives if q != p]
        starts = np.unique(np.concatenate([st for _, st in grids]))
        lengths = [m for m, _ in grids]
        res = {q: window_dtw_multi(frame_costs(A, feats[q]), lengths, starts) for q in others + list(negatives)}
        best = None
        for m, st in grids:
            sel = np.searchsorted(starts, st)
            dp = np.stack([res[q][m][0][sel] for q in others]) if others else np.zeros((1, len(st)))
            dn = np.stack([res[q][m][0][sel] for q in negatives]) if negatives else np.zeros((1, len(st)))
            score = np.median(dp, axis=0) - np.median(dn, axis=0)
            k = int(np.argmin(score))
            if best is None or score[k] < best["score"]:
                best = dict(clip=int(p), lo=int(st[k]), hi=int(st[k] + m - 1), score=float(score[k]))
        out.append(best)
    return out


def medoid(segments: Sequence[np.ndarray]) -> int:
    """Index of the segment with the smallest summed symmetric distance to the others (ties: the first)."""
    n = len(segments)
    if n == 1:
        return 0
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            D[i, j] = D[j, i] = segment_distance(segments[i], segments[j])
    return int(np.argmin(D.sum(1)))


def auc(pos: Sequence[float], neg: Sequence[float]) -> float | None:
    """P(a positive distance < a negative distance), ties half (the Mann-Whitney statistic from distances; nothing learned)."""
    p = np.asarray([x for x in pos if math.isfinite(x)], dtype=np.float64)
    n = np.asarray([x for x in neg if math.isfinite(x)], dtype=np.float64)
    if not len(p) or not len(n):
        return None
    less = (p[:, None] < n[None, :]).sum()
    ties = (p[:, None] == n[None, :]).sum()
    return float((less + .5 * ties) / (len(p) * len(n)))


def spot(feats: Sequence[np.ndarray], positives: Sequence[int], negatives: Sequence[int], params: SpotParams = SpotParams()) -> dict | None:
    """One lemma (module docstring). ``feats``: normalised (T, D) per clip; ``positives``/``negatives``: indices into ``feats``. Returns
    ``{prototype: {clip, lo, hi}, matches: {clip: (distance, lo, hi)}, auc, consistency, accepted: [clip], threshold, history}`` or None
    when nothing can be scored."""
    positives, negatives = list(positives), list(negatives)
    cands = [c for c in window_scores(feats, positives, negatives, params) if c is not None]
    if len(cands) < 2:
        return None
    cands.sort(key=lambda c: (c["score"], c["clip"]))
    top = cands[:max(2, int(math.ceil(params.medoid_share * len(cands))))]
    k = medoid([feats[c["clip"]][c["lo"]:c["hi"] + 1] for c in top])
    proto = dict(clip=top[k]["clip"], lo=top[k]["lo"], hi=top[k]["hi"])
    history = [dict(proto)]
    matches = {}
    min_frames = max(int(round(min(params.core_seconds) * FPS)), 1)
    for _ in range(params.refine + 1):
        q = feats[proto["clip"]][proto["lo"]:proto["hi"] + 1]
        matches = {}
        for c in positives + negatives:
            d, lo, hi = match(q, feats[c])
            matches[c] = (d, *widen(lo, hi, len(feats[c]), min_frames))
        if len(history) > params.refine:
            break
        ranked = sorted((c for c in positives), key=lambda c: (matches[c][0], c))
        top = ranked[:max(2, int(math.ceil(params.medoid_share * len(ranked))))]
        segs = [feats[c][matches[c][1]:matches[c][2] + 1] for c in top]
        k = medoid(segs)
        proto = dict(clip=top[k], lo=matches[top[k]][1], hi=matches[top[k]][2])
        history.append(dict(proto))
    neg_d = [matches[c][0] for c in negatives]
    pos_d = {c: matches[c][0] for c in positives if c != proto["clip"]}
    threshold = float(np.quantile([d for d in neg_d if math.isfinite(d)], params.accept_quantile)) if any(map(math.isfinite, neg_d)) else -math.inf
    accepted = sorted(c for c in positives if matches[c][0] <= threshold or c == proto["clip"])
    cons = [matches[c][0] for c in accepted if c != proto["clip"]]
    return dict(prototype=proto, matches={int(c): (float(d), int(lo), int(hi)) for c, (d, lo, hi) in matches.items()},
                auc=auc(list(pos_d.values()), neg_d), consistency=float(np.median(cons)) if cons else None,
                accepted=[int(c) for c in accepted], threshold=threshold, history=history,
                positives=[int(c) for c in positives], negatives=[int(c) for c in negatives])


# ---- the joint disjoint assignment (Tier A with Tier B) ---------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Span:
    word: str
    tier: str                      # "A" (v3d selector) or "B" (recurrence)
    lo: int
    hi: int
    value: float                   # comparable within a tier only: Tier A's ranks first anyway

    def __post_init__(self):
        if self.tier not in ("A", "B"):
            raise ValueError(f"tier {self.tier!r}: A or B")
        if self.hi < self.lo:
            raise ValueError("a span ends before it starts")


def assign_joint(spans: Sequence[Span], *, exact_words: int = EXACT_WORDS) -> tuple[list[Span], str]:
    """(chosen spans in time order, method) for one clip: at most one span per word, pairwise disjoint, no order constraint; maximises
    (words placed, Tier A words placed, sum of values). ``exact`` over word subsets (weighted interval scheduling with the used-word set in
    the state) up to ``exact_words`` words, else ``greedy`` (Tier A first, then by value)."""
    cands = sorted(spans, key=lambda s: (s.hi, s.lo, s.word, s.tier, -s.value))
    words = sorted({s.word for s in cands})
    if len(words) > exact_words:
        chosen, used = [], set()
        for s in sorted(cands, key=lambda s: (s.tier != "A", -s.value, s.lo, s.word)):
            if s.word not in used and all(s.hi < d.lo or s.lo > d.hi for d in chosen):
                chosen.append(s)
                used.add(s.word)
        return sorted(chosen, key=lambda s: (s.lo, s.word)), "greedy"
    bit = {w: 1 << k for k, w in enumerate(words)}
    ends = np.array([s.hi for s in cands], dtype=np.int64)
    dp: list[dict] = [{0: ((0, 0, 0.), None)}]
    for i, s in enumerate(cands, start=1):
        cur = {m: (v, ("skip",)) for m, (v, _) in dp[i - 1].items()}
        p = min(int(np.searchsorted(ends, s.lo, side="left")), i - 1)
        for m, (v, _) in dp[p].items():
            if m & bit[s.word]:
                continue
            new, m2 = (v[0] + 1, v[1] + (s.tier == "A"), v[2] + s.value), m | bit[s.word]
            if m2 not in cur or new > cur[m2][0]:
                cur[m2] = (new, ("take", p, m))
        dp.append(cur)
    final = dp[-1]
    mask = min(final, key=lambda m: (-final[m][0][0], -final[m][0][1], -final[m][0][2], m))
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
    chosen = sorted(chosen, key=lambda s: (s.lo, s.word))
    check_disjoint(chosen)
    return chosen, "exact"


def check_disjoint(spans: Sequence[Span]) -> None:
    s = sorted(spans, key=lambda x: (x.lo, x.hi))
    if len({x.word for x in s}) != len(s):
        raise AssertionError("a word placed twice in one clip")
    for a, b in zip(s, s[1:]):
        if b.lo <= a.hi:
            raise AssertionError(f"spans {a.word} ({a.lo}, {a.hi}) and {b.word} ({b.lo}, {b.hi}) overlap")


def tier_b_value(distance: float, threshold: float) -> float:
    """A Tier B span's value: how far below its lemma's acceptance threshold its distance lies (>= 0 for an accepted instance)."""
    return float(threshold - distance) if math.isfinite(threshold) and math.isfinite(distance) else 0.


# ---- physical checks -------------------------------------------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Physical:
    """Per-frame flags of a clip at 24 fps (S2b computes them from the state and the stored raw landmarks)."""
    hand: dict                     # side -> (T,) bool: that hand tracked
    forearm: dict                  # side -> (T,) bool: forearm solved
    elbow_in_image: dict           # side -> (T,) bool
    wrist_speed: dict              # side -> (T,) metres/frame from the shoulder in the chest frame (0 where invalid)
    finger_speed: np.ndarray       # (T,) dominant hand: mean finger-joint angular speed, radians/frame (0 where invalid)
    index_extended: np.ndarray     # (T,) dominant hand: index straight, middle/ring/pinky curled


#: geometric rules fixed in code (not tuned on any set): a fingerspelling span changes handshape fast at a static wrist; a point (IX) holds
#: an index-only handshape
PHYSICAL = dict(min_tracked=.90, min_core_seconds=.15, max_core_seconds=1.2,
                fs_finger_speed=.12, fs_wrist_speed=.004, fs_share=.6, ix_share=.6, ix_index_max_rad=.25, ix_others_min_rad=.6)


def finger_flexion(rot6d: np.ndarray) -> np.ndarray:
    """(T, 15) rotation angle (radians) of each finger joint from its rest (straight) pose, from (T, 15, 6) 6D rotations."""
    import torch
    from ..pose.rotations import rotation_6d_to_matrix
    R = rotation_6d_to_matrix(torch.as_tensor(np.asarray(rot6d, dtype=np.float64))).numpy()
    tr = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1., 1.)
    return np.arccos(tr)


def physical_flags(state, *, dominant: str, elbow_in_image: Mapping | None = None) -> Physical:
    """``Physical`` of a 24 fps state. ``elbow_in_image``: side -> (T,) from the raw landmarks resampled to the state's frames (all True
    when not given: the check then rests on the forearm alone)."""
    from .composition_space import wrist_from_shoulder
    T = len(state.timestamps)
    hand = {s: state.channels[f"{s.lower()}_hand"].valid.any(axis=1) for s in ("Left", "Right")}
    body = state.channels["body"]
    labels = list(body.labels)
    forearm = {s: body.valid[:, labels.index(f"{s}Forearm")].astype(bool) for s in ("Left", "Right")}
    speed = {}
    for s in ("Left", "Right"):
        p, ok = wrist_from_shoulder(state, s)
        v = np.zeros(T)
        if T > 1:
            st = np.linalg.norm(np.diff(p, axis=0), axis=-1)
            good = ok[1:] & ok[:-1]
            v[1:] = np.where(good, st, 0.)
        speed[s] = v
    hd = state.channels[f"{dominant.lower()}_hand"]
    flex = finger_flexion(hd.values) if T else np.zeros((0, 15))
    hv = hd.valid.all(axis=1)
    fs = np.zeros(T)
    if T > 1:
        fs[1:] = np.where(hv[1:] & hv[:-1], np.abs(np.diff(flex, axis=0)).mean(1), 0.)
    labels_h = list(hd.labels)
    def finger(name):
        return [labels_h.index(l) for l in labels_h if name in l]
    idx, others = finger("Index"), finger("Middle") + finger("Ring") + finger("Pinky")
    if T and idx and others:            # index straight (mean joint flexion small), middle, ring and pinky curled
        ix = hv & (flex[:, idx].mean(1) <= PHYSICAL["ix_index_max_rad"]) & (flex[:, others].mean(1) >= PHYSICAL["ix_others_min_rad"])
    else:
        ix = np.zeros(T, dtype=bool)
    ein = {s: np.ones(T, dtype=bool) for s in ("Left", "Right")} if elbow_in_image is None else \
        {s: np.asarray(elbow_in_image[s], dtype=bool) for s in ("Left", "Right")}
    return Physical(hand=hand, forearm=forearm, elbow_in_image=ein, wrist_speed=speed, finger_speed=fs, index_extended=ix)


def physical_check(phys: Physical, lo: int, hi: int, dominant: str, rules: Mapping = PHYSICAL, fps: float = FPS) -> list[str]:
    """The physical checks one instance fails (empty: passes): tracking, forearm, elbows, core length, fingerspelling, point."""
    sl = slice(lo, hi + 1)
    n = hi - lo + 1
    fails = []
    secs = n / fps
    if not rules["min_core_seconds"] <= secs <= rules["max_core_seconds"]:
        fails.append("core_length")
    if phys.hand[dominant][sl].mean() < rules["min_tracked"]:
        fails.append("hand_tracked")
    if phys.forearm[dominant][sl].mean() < rules["min_tracked"]:
        fails.append("forearm")
    if phys.elbow_in_image[dominant][sl].mean() < rules["min_tracked"]:
        fails.append("elbow_in_image")
    fast_static = (phys.finger_speed[sl] >= rules["fs_finger_speed"]) & (phys.wrist_speed[dominant][sl] <= rules["fs_wrist_speed"])
    if fast_static.mean() >= rules["fs_share"]:
        fails.append("fingerspelling")
    if phys.index_extended[sl].mean() >= rules["ix_share"]:
        fails.append("point_ix")
    return fails


# ---- thresholds (bank-dev only) and the gate ------------------------------------------------------------------------------------------

GATE = dict(min_instances=5, min_episodes=3, min_auc=.8)


def fit_thresholds(real: Sequence[Mapping], null: Sequence[Mapping], *, episodes: Iterable[str], weeks: frozenset,
                   null_quantile: float = .05) -> dict:
    """The consistency bound from **bank-dev only**: the ``null_quantile`` quantile of the null pseudo-lemmas' consistency (random positive
    sets: a real word's instances must sit closer to their prototype than 95% of random sets'). ``episodes``: every episode the spotting
    results read; any episode that is not bank-dev (an evaluation episode first of all) is refused. ``real``/``null``: ``spot`` results
    (``consistency``, ``auc``). Returns the thresholds with the null and real distributions' summaries (no names)."""
    from ..data import dm_bank_source as S
    eps = sorted(set(episodes))
    if not eps:
        raise ValueError("no bank-dev episodes")
    if any(D.blocked_episode(e) for e in eps):
        raise PermissionError("an evaluation episode, day or week reached the threshold fit")
    S.assert_split(eps, "bank-dev", weeks)
    nc = [r["consistency"] for r in null if r and r.get("consistency") is not None]
    if len(nc) < 20:
        raise ValueError(f"{len(nc)} null pseudo-lemmas with a consistency: at least 20 are needed to set the bound")
    bound = float(np.quantile(nc, null_quantile))
    rc = [r["consistency"] for r in real if r and r.get("consistency") is not None]
    na = [r["auc"] for r in null if r and r.get("auc") is not None]
    ra = [r["auc"] for r in real if r and r.get("auc") is not None]
    q = lambda v: [round(float(x), 4) for x in np.quantile(v, [.05, .25, .5, .75, .95])] if v else None  # noqa: E731
    return dict(kind="dm-news-bank-thresholds", consistency_max=round(bound, 6), null_quantile=null_quantile, min_auc=GATE["min_auc"],
                min_instances=GATE["min_instances"], min_episodes=GATE["min_episodes"], physical=dict(PHYSICAL),
                episodes=len(eps), episodes_sha256=hashlib.sha256("\n".join(eps).encode()).hexdigest(),
                null=dict(n=len(nc), consistency=q(nc), auc=q(na), auc_pass_rate=round(float(np.mean([a >= GATE["min_auc"] for a in na])), 4) if na else None),
                real=dict(n=len(rc), consistency=q(rc), auc=q(ra), auc_pass_rate=round(float(np.mean([a >= GATE["min_auc"] for a in ra])), 4) if ra else None,
                          consistency_pass_rate=round(float(np.mean([c <= bound for c in rc])), 4) if rc else None))


def thresholds_sha256(th: Mapping) -> str:
    return hashlib.sha256(json.dumps(th, sort_keys=True).encode()).hexdigest()


def gate_word(result: Mapping, instances: Sequence[Mapping], thresholds: Mapping, *, leak_ok: bool) -> list[str]:
    """The checks a word fails (empty: enters the bank). ``result``: its ``spot`` result; ``instances``: its accepted instances after the
    joint assignment and the physical checks, each ``{episode, ...}``; ``leak_ok``: every instance's caption passed the guarded leak check."""
    fails = []
    if len(instances) < thresholds["min_instances"] or len({i["episode"] for i in instances}) < thresholds["min_episodes"]:
        fails.append("support")
    c = result.get("consistency")
    if c is None or c > thresholds["consistency_max"]:
        fails.append("consistency")
    a = result.get("auc")
    if a is None or a < thresholds["min_auc"]:
        fails.append("specificity")
    if not leak_ok:
        fails.append("caption_leak")
    return fails


# ---- bank entries and the fill table ---------------------------------------------------------------------------------------------------

def entry_of(lemma: str) -> str:
    if not lemma or " " in lemma or lemma != lemma.lower():
        raise ValueError(f"not a bank lemma: {lemma!r}")
    return PREFIX + lemma


def exemplar_window(lo: int, hi: int, frames: int, pad: float = EXEMPLAR_PAD, fps: float = FPS) -> tuple[int, int]:
    """(first, last) frame of an exemplar clip: the core plus ``pad`` seconds each side, clipped to the clip."""
    p = int(round(pad * fps))
    return max(0, lo - p), min(frames - 1, hi + p)


def core_fraction(lo: int, hi: int, first: int, last: int) -> tuple[float, float]:
    """The core's (start, end) fraction of the exemplar clip ``[first, last]`` such that ``compositional.fraction_window`` at margin 0 gives
    exactly the frames ``lo..hi`` (its lo is ceil(start x T), its hi floor(end x T)); the composition's core margin then widens it."""
    T = last - first + 1
    return round((lo - first) / T, 9), round((hi - first) / T, 9)


ENTRY_KEYS = ("entry", "lemma", "state_key", "state_sha256", "seconds", "fraction", "core_seconds", "instances", "bank_version", "via")


def bank_entry(lemma: str, exemplars: Sequence[Mapping]) -> dict:
    """One entry in the word-cache state format: ``state_key``/``state_sha256`` and ``seconds`` of draw 0's exemplar (the medoid), its core
    ``fraction``, the median spotted core seconds, and every ranked exemplar (``instances``: draw k uses instance k mod n)."""
    if not exemplars:
        raise ValueError("an entry needs at least one exemplar")
    for e in exemplars:
        for k in ("state_key", "state_sha256", "seconds", "fraction", "core_seconds", "episode"):
            if k not in e:
                raise ValueError(f"an exemplar lacks {k}")
    first = exemplars[0]
    return dict(entry=entry_of(lemma), lemma=lemma, state_key=first["state_key"], state_sha256=first["state_sha256"],
                seconds=float(first["seconds"]), fraction=list(first["fraction"]),
                core_seconds=round(float(np.median([e["core_seconds"] for e in exemplars])), 4),
                instances=[{k: e[k] for k in ("state_key", "state_sha256", "seconds", "fraction", "core_seconds")} for e in exemplars],
                bank_version=BANK_VERSION, via=VIA)


def validate_entry(e: Mapping) -> dict:
    missing = [k for k in ENTRY_KEYS if k not in e]
    if missing:
        raise ValueError(f"bank entry lacks {missing}")
    if e["entry"] != entry_of(e["lemma"]) or e["via"] != VIA or e["bank_version"] != BANK_VERSION:
        raise ValueError(f"{e['entry']}: not a {BANK_VERSION} entry")
    for x in [e] + list(e["instances"]):
        if not (isinstance(x["state_sha256"], str) and len(x["state_sha256"]) == 64):
            raise ValueError("state_sha256 must be a SHA-256")
        a, b = x["fraction"]
        if not 0 <= a < b <= 1:
            raise ValueError("fraction must be 0 <= start < end <= 1")
        if not x["seconds"] > 0:
            raise ValueError("seconds must be positive")
    return dict(e)


def draw_instance(entry: Mapping, draw: int) -> dict:
    """The exemplar a draw uses: instance ``draw mod n`` (draw 0 the medoid)."""
    inst = entry["instances"]
    return dict(inst[int(draw) % len(inst)])


def fill_table(entries: Mapping[str, Mapping], surface: Mapping[str, str]) -> dict[str, str]:
    """{English form: bank key (the lemma)} for ``popsign_vocab.fill_popsign(..., via=VIA, prefix=PREFIX)``: every surface form whose lemma
    has an entry. ``surface``: {form: lemma} of the training-safe captions."""
    lemmas = {e["lemma"] for e in entries.values()}
    tab = {lm: lm for lm in lemmas}
    tab.update({f: lm for f, lm in surface.items() if lm in lemmas})
    return dict(sorted(tab.items()))


def bank_sha256(index: Mapping) -> str:
    return hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()


__all__ = ["FPS", "CORE_SECONDS", "HOP", "MAX_POSITIVES", "MIN_EPISODES", "NEGATIVES", "REFINE", "PREFIX", "VIA", "BANK_VERSION",
           "GROUPS", "INSTRUMENT_RUNS", "lemma", "never_bankable", "caption_lemmas", "bankable", "at_rate", "dominant_side", "frame_features", "episode_stats", "normalise", "frame_costs",
           "window_grid", "window_dtw_multi", "window_dtw", "match", "widen", "segment_distance", "pick_positives", "pick_negatives", "SpotParams",
           "window_scores", "medoid", "auc", "spot", "Span", "assign_joint", "check_disjoint", "tier_b_value", "Physical", "PHYSICAL",
           "finger_flexion", "physical_flags", "physical_check", "GATE", "fit_thresholds", "thresholds_sha256", "gate_word", "entry_of",
           "exemplar_window", "core_fraction", "bank_entry", "validate_entry", "draw_instance", "fill_table", "bank_sha256"]
