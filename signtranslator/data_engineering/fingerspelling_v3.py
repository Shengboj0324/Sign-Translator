"""Instrument L1 v3 (DRAFT until ``reports/fingerspelling_instrument_rule_v3.md`` is declared): pure functions.

- :func:`forced_align`: CTC Viterbi alignment of a known token sequence to per-frame log-probabilities (the frozen v2
  checkpoint's, on TRAINING clips for the synthetic positives, on test clips for GI and G3b').
- :func:`token_spans`: per token, its emission frames and its neighbour-safe limits (midpoints to the neighbours'
  emissions), so a crop never contains another token's emission.
- :func:`crop_window` / :func:`crop_landmarks` / :func:`held_letter`: isolated-letter and short-word crops, and
  held-letter positives (a letter's peak frame held 0.4-1.2 s inside its own segment), in landmark space, so the
  ordinary feature pipeline (resampling, low-pass, augmentation) applies unchanged.
- :func:`epoch_plan`: the per-epoch mixture of item kinds (full clips, crops, held letters, signing negatives, rest
  negatives, no-hand negatives).
- :func:`wilson_lower`: the Wilson score lower bound (GX, GI).

No I/O, no model: everything here is tested directly.
"""
from __future__ import annotations

import math

import numpy as np

BLANK = 0


def forced_align(lp: np.ndarray, ids) -> list[int] | None:
    """The most probable CTC path of ``ids`` through ``lp`` (T, V) log-probabilities, as a state per frame: ``-1`` for
    blank, ``k`` for token ``k`` (0-based). None when no path exists (too few frames). Ties prefer staying, then the
    one-step move, then the skip (deterministic)."""
    ids = [int(i) for i in ids]
    lp = np.asarray(lp, dtype=np.float64)
    t_len = len(lp)
    if not ids:
        return [-1] * t_len
    ext = [BLANK]
    for i in ids:
        ext += [i, BLANK]
    ext = np.array(ext)
    s_len = len(ext)
    if t_len == 0:
        return None
    neg = -np.inf
    skip_ok = np.zeros(s_len, dtype=bool)
    skip_ok[2:] = (ext[2:] != BLANK) & (ext[2:] != ext[:-2])
    emit = lp[:, ext]                                      # (T, S)
    back = np.zeros((t_len, s_len), dtype=np.int8)        # 0 stay, 1 from s-1, 2 from s-2
    cur = np.full(s_len, neg)
    cur[0] = emit[0, 0]
    if s_len > 1:
        cur[1] = emit[0, 1]
    for t in range(1, t_len):
        one = np.full(s_len, neg)
        one[1:] = cur[:-1]
        two = np.full(s_len, neg)
        two[2:] = np.where(skip_ok[2:], cur[:-2], neg)
        best, how = cur.copy(), np.zeros(s_len, dtype=np.int8)
        m = one > best
        best[m], how[m] = one[m], 1
        m = two > best
        best[m], how[m] = two[m], 2
        back[t] = how
        cur = best + emit[t]
    end = [s_len - 1, s_len - 2] if s_len > 1 else [0]
    s = max(end, key=lambda k: cur[k])
    if not np.isfinite(cur[s]):
        return None
    path = [0] * t_len
    for t in range(t_len - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    return [-1 if ext[s] == BLANK else (s - 1) // 2 for s in path]


def token_spans(path: list[int], lp: np.ndarray, ids) -> list[dict]:
    """Per token: ``first``/``last`` emission frame, ``peak`` (its most probable frame among them), and ``lo``/``hi``,
    the neighbour-safe limits (frames strictly between the previous token's last emission and this one's first, split
    at the midpoint; the clip's ends for the first and last token)."""
    lp = np.asarray(lp)
    n = len(ids)
    frames = [[] for _ in range(n)]
    for t, k in enumerate(path):
        if k >= 0:
            frames[k].append(t)
    if any(not f for f in frames):
        raise ValueError("a token has no emission frame")
    out = []
    for k, f in enumerate(frames):
        peak = max(f, key=lambda t: (lp[t, ids[k]], -t))
        out.append(dict(first=f[0], last=f[-1], peak=int(peak)))
    for k, s in enumerate(out):
        s["lo"] = 0 if k == 0 else (out[k - 1]["last"] + s["first"]) // 2 + 1
        s["hi"] = len(path) - 1 if k == n - 1 else (s["last"] + out[k + 1]["first"]) // 2
    return out


def crop_window(spans: list[dict], i: int, j: int, margin_left: int, margin_right: int) -> tuple[int, int]:
    """Frames [start, end] (inclusive) of tokens i..j with natural margins, never past the neighbour-safe limits."""
    start = max(spans[i]["lo"], spans[i]["first"] - int(margin_left))
    end = min(spans[j]["hi"], spans[j]["last"] + int(margin_right))
    return int(start), int(end)


def word_runs(text: str) -> list[tuple[int, int]]:
    """[start, end) token ranges of maximal runs of letters a-z (crops stay inside one word)."""
    runs, start = [], None
    for k, ch in enumerate(text):
        if "a" <= ch <= "z":
            if start is None:
                start = k
        elif start is not None:
            runs.append((start, k))
            start = None
    if start is not None:
        runs.append((start, len(text)))
    return runs


def pick_crop(text: str, rng, max_letters: int = 6, p_single: float = 0.4) -> tuple[int, int] | None:
    """Tokens i..j (inclusive) of one word: a single letter with probability ``p_single``, else 2..max_letters."""
    runs = word_runs(text)
    if not runs:
        return None
    a, b = runs[int(rng.integers(len(runs)))]
    n_max = min(max_letters, b - a)
    n = 1 if (n_max == 1 or rng.random() < p_single) else int(rng.integers(2, n_max + 1))
    i = int(rng.integers(a, b - n + 1))
    return i, i + n - 1


def clock(times, frames: int, fps: float) -> np.ndarray:
    """Seconds from the clip's first frame (the clip's own times when usable, else nominal)."""
    from signtranslator.data_engineering.fingerspelling_features import usable_times
    c = usable_times(times, frames, fps)
    if c is None:
        c = np.arange(frames) / fps
    return np.asarray(c, dtype=np.float64) - float(c[0])


def crop_landmarks(pose, left, right, times, fps: float, t0: float, t1: float):
    """Raw frames whose time (from the clip start) lies in [t0, t1] -> (pose, left, right, times) or None."""
    c = clock(times, len(pose), fps)
    keep = np.flatnonzero((c >= t0 - 1e-6) & (c <= t1 + 1e-6))
    if len(keep) < 2:
        return None
    return pose[keep], left[keep], right[keep], c[keep] - c[keep[0]]


def present_frame_near(present: np.ndarray, c: np.ndarray, t_target: float, t_lo: float, t_hi: float) -> int | None:
    """The raw frame with the hand present nearest ``t_target`` among frames whose time lies in [t_lo, t_hi]; None if
    the hand is absent throughout (a hold of a missing hand would be a no-hand input labelled with a letter)."""
    idx = np.flatnonzero(np.asarray(present, dtype=bool) & (c >= t_lo - 1e-6) & (c <= t_hi + 1e-6))
    if not len(idx):
        return None
    return int(idx[np.argmin(np.abs(c[idx] - t_target))])


def held_letter(pose, left, right, times, fps: float, t0: float, t_peak: float, t1: float, hold_s: float, rng,
                noise_sd: float = 0.02, drop_p: float = 0.0, hold_index: int | None = None):
    """A held-letter positive: the raw frames of [t0, t_peak], then the frame nearest ``t_peak`` (or ``hold_index``)
    held for ``hold_s``
    seconds (independent hand-joint noise of ``noise_sd`` hand units per frame; the hands dropped on a held frame with
    probability ``drop_p``, the clip's own missing rate, so the hold keeps the tracking style), then the frames of
    (t_peak, t1]. Times are re-laid at 1/fps through the hold. Returns (pose, left, right, times) or None."""
    from signtranslator.data_engineering.fingerspelling_features import hand_noise
    c = clock(times, len(pose), fps)
    before = np.flatnonzero((c >= t0 - 1e-6) & (c <= t_peak + 1e-6))
    after = np.flatnonzero((c > t_peak + 1e-6) & (c <= t1 + 1e-6))
    if not len(before):
        return None
    p = int(np.argmin(np.abs(c - t_peak))) if hold_index is None else int(hold_index)
    n = max(1, int(round(hold_s * fps)))
    hp, hl, hr = (np.repeat(np.asarray(a[p:p + 1], dtype=np.float32), n, axis=0) for a in (pose, left, right))
    hl, hr = hand_noise(hl, noise_sd, rng), hand_noise(hr, noise_sd, rng)
    if drop_p > 0:
        drop = rng.random(n) < drop_p
        hl[drop] = np.nan
        hr[drop] = np.nan
    t_before = c[before] - c[before[0]]
    t_hold = t_before[-1] + (np.arange(n) + 1) / fps
    t_after = (c[after] - c[after[0]] + t_hold[-1] + 1 / fps) if len(after) else np.zeros(0)
    cat = lambda a, h: np.concatenate([np.asarray(a[before], dtype=np.float32), h,     # noqa: E731
                                       np.asarray(a[after], dtype=np.float32)])
    return cat(pose, hp), cat(left, hl), cat(right, hr), np.concatenate([t_before, t_hold, t_after])


KINDS = ("full", "crop", "held", "neg_sign", "neg_sign_h2s", "neg_rest", "no_hand")


def epoch_plan(n_full: int, pools: dict, shares: dict, rng) -> list[tuple[str, int]]:
    """One epoch's items: every full clip once, and for every other kind ``round(total * share)`` items, where
    ``total = n_full / shares['full']``; indices into each kind's pool, drawn without replacement while the pool lasts
    (a fresh permutation per pass). A kind with an empty pool gets no items (counted by the caller)."""
    if abs(sum(shares.values()) - 1.0) > 1e-6 or shares.get("full", 0) <= 0:
        raise ValueError("shares must sum to 1 with a positive full share")
    total = n_full / shares["full"]
    plan = [("full", k) for k in range(n_full)]
    for kind, share in sorted(shares.items()):
        if kind == "full":
            continue
        if kind not in KINDS:
            raise ValueError(f"unknown kind {kind!r}")
        size = int(pools.get(kind, 0))
        want = int(round(total * share))
        if size <= 0 or want <= 0:
            continue
        idx = []
        while len(idx) < want:
            idx += [int(i) for i in rng.permutation(size)]
        plan += [(kind, i) for i in idx[:want]]
    order = rng.permutation(len(plan))
    return [plan[i] for i in order]


def wilson_lower(successes: int, n: int, z: float = 1.959963984540054) -> float:
    """Wilson score lower bound of a binomial proportion (two-sided 95% by default); 0 when n = 0."""
    if n <= 0:
        return 0.0
    p = successes / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return float((centre - half) / denom)


def min_successes(n: int, bound: float) -> int:
    """The fewest successes out of ``n`` whose Wilson lower bound reaches ``bound`` (n + 1 if none)."""
    for k in range(n + 1):
        if wilson_lower(k, n) >= bound:
            return k
    return n + 1


__all__ = ["forced_align", "token_spans", "crop_window", "word_runs", "pick_crop", "clock", "crop_landmarks",
           "present_frame_near", "held_letter", "KINDS", "epoch_plan", "wilson_lower", "min_successes"]
