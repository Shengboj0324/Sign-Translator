"""Non-manual activity of a motion state, and C/W ratios with an entry bootstrap (clean retrain stage 2, guard N;
``reports/clean_retrain_s2_prep_bars.md`` PT8; ``docs/research/clean_retrain_stage2_plan.md`` section 4.4).

Pure functions on arrays (no store, no model):

- ``face_velocity_rms``: the ``face`` channel (52 blendshape weights, one value each), frame differences x fps, RMS
  over every (step, blendshape) whose two frames are both valid for that blendshape; None with no such element.
- ``blink_events``: the ``blink`` channel holds two eyes (each in [0, 1]). The event signal is the mean of the two
  eyes on frames where both are valid; an event is an upward crossing of 0.5 between two consecutive frames that are
  both valid (x[t-1] < 0.5 <= x[t]). ``blink_rate`` = events per second of clip (frames / fps).
- ``entry_means``: per entry, the mean of its states' values (None values left out; an entry with no value dropped).
- ``ratio_interval``: C/W = mean over entries of C's entry means divided by the same for W, on the entries both arms
  have; a paired entry bootstrap (entries resampled with replacement, the same draw for both arms) gives the 2.5th and
  97.5th percentiles.
- ``inside``: an interval lies within [1/L, L].
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

THRESHOLD = .5


def face_velocity_rms(values, valid, fps: float) -> float | None:
    """RMS of the face channel's per-frame velocity (units per second) over elements valid in both frames."""
    v = np.asarray(values, np.float64)
    if v.ndim == 3:
        v = v[..., 0] if v.shape[-1] == 1 else v.reshape(v.shape[0], -1)
    ok = np.asarray(valid, bool)
    if ok.ndim == 1:
        ok = np.repeat(ok[:, None], v.shape[1], 1)
    if ok.shape != v.shape:
        raise ValueError(f"valid {ok.shape} does not match values {v.shape}")
    if len(v) < 2:
        return None
    both = ok[1:] & ok[:-1]
    if not both.any():
        return None
    d = (v[1:] - v[:-1])[both] * float(fps)
    if not np.all(np.isfinite(d)):
        raise ValueError("non-finite face values on valid frames")
    return float(np.sqrt(np.mean(d ** 2)))


def blink_signal(values, valid) -> tuple[np.ndarray, np.ndarray]:
    """((T,) mean of the two eyes, (T,) both eyes valid)."""
    v = np.asarray(values, np.float64)
    if v.ndim == 3:
        v = v[..., 0]
    ok = np.asarray(valid, bool)
    if ok.ndim == 1:
        ok = np.repeat(ok[:, None], v.shape[1], 1)
    if v.ndim != 2 or v.shape[1] != 2 or ok.shape != v.shape:
        raise ValueError(f"the blink channel must be (T, 2[, 1]) with matching validity, not {v.shape} / {ok.shape}")
    both = ok.all(1)
    return np.where(both, v.mean(1), np.nan), both


def blink_events(values, valid) -> int:
    """Upward crossings of 0.5 by the two-eye mean between consecutive frames both valid."""
    x, ok = blink_signal(values, valid)
    if len(x) < 2:
        return 0
    pair = ok[1:] & ok[:-1]
    up = pair & (x[:-1] < THRESHOLD) & (x[1:] >= THRESHOLD)
    return int(up.sum())


def blink_rate(values, valid, fps: float) -> float | None:
    """Blink events per second of clip (frames / fps); None for an empty clip."""
    frames = len(np.asarray(values))
    if frames == 0:
        return None
    return blink_events(values, valid) / (frames / float(fps))


def state_activity(state, fps: float, *, face_valid=None, blink_valid=None) -> dict:
    """Both measures of one ``MultichannelMotion``. ``face_valid`` / ``blink_valid`` override the state's own validity
    (a round trip measured on its source clip's observed frames)."""
    face, blink = state.channels["face"], state.channels["blink"]
    return dict(face_rms=face_velocity_rms(face.values, face.valid if face_valid is None else face_valid, fps),
                blink_rate=blink_rate(blink.values, blink.valid if blink_valid is None else blink_valid, fps))


def entry_means(rows: Sequence[tuple[str, float | None]]) -> dict[str, float]:
    """{entry: mean of its non-None values}."""
    acc: dict[str, list[float]] = {}
    for entry, value in rows:
        if value is not None:
            if not np.isfinite(value):
                raise ValueError(f"{entry}: non-finite value")
            acc.setdefault(entry, []).append(float(value))
    return {e: float(np.mean(v)) for e, v in sorted(acc.items())}


def ratio_interval(c: Mapping[str, float], w: Mapping[str, float], *, resamples: int = 10_000, seed: int = 0,
                   level: float = .95) -> dict:
    """C/W of the pooled means over the entries both arms have, with a paired entry-bootstrap interval."""
    entries = sorted(set(c) & set(w))
    if len(entries) < 2:
        raise ValueError("a ratio needs at least two shared entries")
    a = np.array([c[e] for e in entries]); b = np.array([w[e] for e in entries])
    if b.mean() <= 0:
        return dict(entries=len(entries), ratio=None, lo=None, hi=None, c_mean=float(a.mean()), w_mean=float(b.mean()),
                    note="W's mean is 0: no ratio")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(entries), size=(resamples, len(entries)))
    num, den = a[idx].mean(1), b[idx].mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(den > 0, num / np.where(den > 0, den, 1.), np.inf)
    q = (1 - level) / 2
    # linear interpolation as usual; with an infinite resample (a zero W mean), order statistics (no interpolation)
    lo, hi = np.quantile(r, [q, 1 - q], method="linear" if np.isfinite(r).all() else "inverted_cdf")
    return dict(entries=len(entries), ratio=float(a.mean() / b.mean()), lo=float(lo), hi=float(hi),
                c_mean=float(a.mean()), w_mean=float(b.mean()), zero_denominator_resamples=int((den <= 0).sum()))


def deviation(interval: Mapping) -> float:
    """max(hi, 1/lo): how far the interval reaches from 1 in either direction (inf for lo <= 0 or no ratio)."""
    lo, hi = interval.get("lo"), interval.get("hi")
    if lo is None or hi is None or not lo > 0:
        return float("inf")
    return float(max(hi, 1. / lo))


def inside(interval: Mapping, limit: float) -> bool:
    """The interval lies within [1/limit, limit]."""
    lo, hi = interval.get("lo"), interval.get("hi")
    return lo is not None and hi is not None and lo >= 1. / limit and hi <= limit


__all__ = ["THRESHOLD", "face_velocity_rms", "blink_signal", "blink_events", "blink_rate", "state_activity",
           "entry_means", "ratio_interval", "deviation", "inside"]
