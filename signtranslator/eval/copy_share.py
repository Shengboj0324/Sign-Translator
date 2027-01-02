"""Clean retrain stage 2: guard W2's copy measure (docs/research/clean_retrain_stage2_plan.md section 4.4, W2; the
pre-test bars reports/clean_retrain_s2_prep_bars.md, PT2). Defined once; the stage-2 read, the clean plan's P(b) and
gate M use the same definition.

- **Features** (``copy_features``): per frame, the normalised 2D keypoints (``keypoints2d.from_state`` then
  ``keypoints2d.normalise``, shoulder units, y up, hands local) of the arms (shoulders, elbows, wrists) and both hands'
  21 points: (T, 96), zeros where a point is invalid. The state is read at 24 fps.
- **Distance:** ``s0_metrics.dtw_distances`` (frame cost ||a - b|| / sqrt(D), normalised by n + m).
- **Threshold** of an arm, per corpus (``thresholds``): the 5th percentile, over the train clips of entries with at
  least 2 clips in that corpus, of the distance from the clip's own round trip through *that arm's tokenizer*
  (pre-gain) to the nearest *other* train clip of the same entry in that corpus. ``pooled`` is the same percentile over
  both corpora's distances together (one-clip entries are scored against it).
- **Copy** (``copy_flags``): a sample is a copy if it is nearer than the threshold of the clip's corpus to any of its
  entry's train clips, each clip against its own corpus's threshold; an entry with a single train clip in all is scored
  against the pooled threshold instead, and reported apart.
- **Share** (``entry_shares``): per entry, the share of its samples that are copies; the copy share is their mean.
- **Exposure** (``slope_read``, ``schedule``): OLS slope of per-entry copy share on views, entry bootstrap (the 97.5th
  percentile) and the leave-one-checkpoint-out slopes; the schedule is recipe-matched only if the bound and every
  leave-one-out slope are at most +0.02 copy share per 100 views (plan section 3.2).
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

FPS = 24.
PERCENTILE = 5.
SLOPE_LIMIT = .02              # copy share per 100 views
BOUND_PERCENTILE = 97.5


def at_24(state):
    """``state`` resampled to 24 fps when its median rate differs by more than 1%."""
    from signtranslator.pose.resample import resample_motion
    if len(state.timestamps) > 1:
        rate = 1. / float(np.median(np.diff(state.timestamps)))
        if abs(rate - FPS) > .01 * FPS:
            return resample_motion(state, FPS)
    return state


def copy_features(state) -> np.ndarray:
    """(T, 96) float64 arm and hand keypoints of ``state`` at 24 fps (module docstring)."""
    from signtranslator.data.keypoints2d import from_state, normalise
    state = at_24(state)
    points, valid = from_state(state)
    out = normalise(points, valid, y_down=False)
    return np.asarray(out, np.float64).reshape(len(out), -1)


def distances(pairs_a: Sequence[np.ndarray], pairs_b: Sequence[np.ndarray]) -> np.ndarray:
    from signtranslator.eval.s0_metrics import dtw_distances
    if not len(pairs_a):
        return np.zeros(0)
    return dtw_distances(list(pairs_a), list(pairs_b))


def loo_distances(clips: Mapping[str, Sequence[tuple[str, np.ndarray, np.ndarray]]]) -> dict[str, list[float]]:
    """Per corpus, one distance per train clip of an entry with >= 2 clips in that corpus: from the clip's round trip
    to the nearest *other* clip of the same entry and corpus. ``clips[corpus]``: (entry, real features, round-trip
    features) per clip."""
    out = {}
    for corpus, rows in clips.items():
        by_entry: dict[str, list[int]] = {}
        for k, (entry, _, _) in enumerate(rows):
            by_entry.setdefault(entry, []).append(k)
        a, b, owner = [], [], []
        for entry, ks in by_entry.items():
            if len(ks) < 2:
                continue
            for i in ks:
                for j in ks:
                    if i != j:
                        a.append(rows[i][2]); b.append(rows[j][1]); owner.append(i)
        d = distances(a, b)
        best: dict[int, float] = {}
        for i, x in zip(owner, d):
            best[i] = min(best.get(i, np.inf), float(x))
        out[corpus] = [best[i] for i in sorted(best)]
    return out


def thresholds(loo: Mapping[str, Sequence[float]], percentile: float = PERCENTILE) -> dict[str, float]:
    """{corpus: 5th percentile of its leave-one-out distances, ..., "pooled": the same over all corpora}."""
    out = {c: float(np.percentile(np.asarray(v, float), percentile)) for c, v in loo.items() if len(v)}
    pooled = [x for v in loo.values() for x in v]
    if not pooled:
        raise ValueError("no entry has two clips in a corpus: no threshold")
    out["pooled"] = float(np.percentile(np.asarray(pooled, float), percentile))
    return out


def copy_flags(samples: Sequence[np.ndarray], refs: Sequence[tuple[str, np.ndarray]], thr: Mapping[str, float]
               ) -> tuple[list[bool], bool]:
    """(one copy flag per sample, whether the entry is a one-clip entry). ``refs``: (corpus, features) of the entry's
    train clips. A one-clip entry (a single train clip in all) is scored against ``thr["pooled"]``; otherwise each clip
    against its own corpus's threshold."""
    if not refs:
        raise ValueError("an entry without train clips has no copy reference")
    one = len(refs) == 1
    a, b, lim = [], [], []
    for s in samples:
        for corpus, f in refs:
            a.append(s); b.append(f)
            lim.append(thr["pooled"] if one else thr[corpus])
    d = distances(a, b).reshape(len(samples), len(refs))
    flags = (d < np.asarray(lim).reshape(len(samples), len(refs))).any(1)
    return [bool(x) for x in flags], one


def entry_shares(flags: Mapping[str, Sequence[bool]]) -> dict[str, float]:
    return {e: float(np.mean(f)) for e, f in flags.items() if len(f)}


def bootstrap_mean(values: Sequence[float], n: int = 10_000, seed: int = 0) -> dict:
    v = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    means = v[idx].mean(1)
    return dict(mean=float(v.mean()), lo=float(np.percentile(means, 2.5)), hi=float(np.percentile(means, 97.5)),
                sd_entries=float(v.std(ddof=1)) if len(v) > 1 else 0., entries=int(len(v)))


def ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    xc = x - x.mean()
    den = float((xc ** 2).sum())
    if den <= 0:
        raise ValueError("views must differ")
    return float((xc * (y - y.mean())).sum() / den)


def slope_read(shares: Mapping[float, Mapping[str, float]], n: int = 10_000, seed: int = 0) -> dict:
    """OLS slope of per-entry copy share on views (copy share per 100 views), over the entries every checkpoint has;
    its entry bootstrap (``n`` resamples, seed) and 97.5th percentile; the leave-one-checkpoint-out slopes.
    ``shares``: {views: {entry: share}}."""
    views = sorted(shares)
    if len(views) < 3:
        raise ValueError("three checkpoints are needed for leave-one-out slopes")
    entries = sorted(set.intersection(*(set(shares[v]) for v in views)))
    Y = np.array([[shares[v][e] for v in views] for e in entries])          # (E, C)
    x = np.array(views, float)

    def fit(cols, rows=None):
        y = Y[rows] if rows is not None else Y
        xs = np.repeat(x[cols][None], len(y), 0).ravel()
        return 100. * ols_slope(xs, y[:, cols].ravel())
    allc = list(range(len(views)))
    slope = fit(allc)
    rng = np.random.default_rng(seed)
    boots = np.array([fit(allc, rng.integers(0, len(entries), len(entries))) for _ in range(n)])
    loo = {str(views[k]): fit([c for c in allc if c != k]) for k in allc}
    return dict(views=views, entries=len(entries), slope_per_100_views=slope,
                bound_97_5=float(np.percentile(boots, BOUND_PERCENTILE)),
                interval_95=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                leave_one_checkpoint_out=loo, bootstrap=n, seed=seed)


def schedule(read: Mapping, limit: float = SLOPE_LIMIT) -> str:
    """"recipe-matched" only if the bound and every leave-one-checkpoint-out slope are <= ``limit``; else
    "epoch-matched" (the default)."""
    ok = read["bound_97_5"] <= limit and all(v <= limit for v in read["leave_one_checkpoint_out"].values())
    return "recipe-matched" if ok else "epoch-matched"


# ---- non-manual activity (guard N's measures; PT8 reads them) ------------------------------------------------------

def nonmanual(state) -> dict:
    """face-channel velocity RMS (frame differences x 24 over consecutive valid frames, RMS over them and the
    channel's dimensions) and blink events per second (upward crossings of 0.5 by the blink channel on consecutive
    valid frames, per second of clip), read at 24 fps; None where a channel is missing or never valid twice in a row.
    A multi-dimensional blink channel (one per eye) counts its mean events per dimension."""
    state = at_24(state)
    T = len(state.timestamps)
    seconds = T / FPS
    out = dict(seconds=seconds, face_velocity_rms=None, blink_events_per_s=None)
    face = state.channels.get("face")
    if face is not None:
        v = np.asarray(face.values, float).reshape(T, -1)
        ok = np.asarray(face.valid).reshape(T, -1).all(1) if np.asarray(face.valid).ndim > 1 else np.asarray(face.valid)
        pair = ok[1:] & ok[:-1]
        if pair.any():
            d = (v[1:] - v[:-1])[pair] * FPS
            out["face_velocity_rms"] = float(np.sqrt(np.mean(d ** 2)))
    blink = state.channels.get("blink")
    if blink is not None:
        b = np.asarray(blink.values, float).reshape(T, -1)
        ok = np.asarray(blink.valid).reshape(T, -1).all(1) if np.asarray(blink.valid).ndim > 1 else np.asarray(blink.valid)
        pair = ok[1:] & ok[:-1]
        if pair.any():
            up = (b[:-1] < .5) & (b[1:] >= .5) & pair[:, None]
            out["blink_events_per_s"] = float(up.sum() / b.shape[1] / seconds)
    return out
