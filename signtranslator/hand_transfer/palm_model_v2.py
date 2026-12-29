"""Palm-offset models from ALL finger bone directions (DEVELOPMENT; opt-in; the V4 model is unchanged).

The V4 palm model (:mod:`.compensation`, ``palm-offset-ridge-v1``) predicts the palm-frame offsets of points 1, 5, 13
and 17 linearly from 7 bone directions (the thumb's three bones and each finger's first). Its held-out-person R² is
0.40 overall and only 0.19 for the thumb base's x (radial-ulnar position), which is what separates A (thumb beside the
index) from S (thumb across the fingers): every redesign stage that places the thumb base where that model says loses
A to S (``docs/research/hand_redesign.md`` §5).

These models use all 15 finger bone directions (45 features) and the same 12 targets, in the right-hand convention
(a left hand through the mirrored z, as V4):
- ``quad-ridge``: ridge on the features and their pairwise products (standardised; intercept unpenalised);
- ``knn``: the mean target of the k nearest training frames (standardised features).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np

from .compensation import TARGET_POINTS, _side_flip, _unit, palm_frame, targets_from_points

#: (start, end) of the 15 finger bones, and the canonical joint that rotates each.
ALL_BONES = ((1, 2), (2, 3), (3, 4), (5, 6), (6, 7), (7, 8), (9, 10), (10, 11), (11, 12), (13, 14), (14, 15), (15, 16),
             (17, 18), (18, 19), (19, 20))
ALL_JOINTS = tuple(f"{f}{k}" for f in ("Thumb", "Index", "Middle", "Ring", "Pinky") for k in (1, 2, 3))
VERSION = "palm-offset-v2"


def features_all_from_points(points: np.ndarray, side: str = "Right") -> tuple[np.ndarray, np.ndarray]:
    """(T, 45) palm-frame directions of the 15 finger bones (right-hand convention) and validity."""
    frame, ok = palm_frame(points)
    dirs = np.stack([_unit(points[:, b] - points[:, a]) for a, b in ALL_BONES], axis=1)
    local = np.einsum("tji,tkj->tki", frame, dirs) * _side_flip(side)
    return local.reshape(len(points), -1), ok & np.isfinite(points).all(axis=(1, 2))


def features_all_from_canonical(canonical, side: str = "Right") -> np.ndarray:
    """(T, 45) the same features from a retargeted motion's canonical worlds (what a state carries)."""
    from ..avatar_render.retarget import CANONICAL_REST
    frame = canonical.world[f"{side}Hand"]
    dirs = np.stack([canonical.world[f"{side}Hand{j}"] @ CANONICAL_REST[f"{side}Hand{j}"] for j in ALL_JOINTS], 1)
    return (np.einsum("tji,tkj->tki", frame, dirs) * _side_flip(side)).reshape(len(frame), -1)


def _quad(x: np.ndarray) -> np.ndarray:
    i, j = np.triu_indices(x.shape[1])
    return np.concatenate([x, x[:, i] * x[:, j]], axis=1)


@dataclass(frozen=True)
class QuadRidgeModel:
    mean: np.ndarray           # (Q,) feature means (expanded features)
    std: np.ndarray            # (Q,)
    weights: np.ndarray        # (Q + 1, 12)
    alpha: float
    frames: int
    kind: str = "quad-ridge"
    feature_set: str = "all"
    version: str = VERSION

    def predict(self, features: np.ndarray) -> np.ndarray:
        q = (_quad(features) - self.mean) / self.std
        return np.concatenate([q, np.ones((len(q), 1))], axis=1) @ self.weights

    def to_json(self) -> dict:
        return dict(kind=self.kind, version=self.version, feature_set=self.feature_set, alpha=self.alpha,
                    frames=self.frames, mean=self.mean.tolist(), std=self.std.tolist(), weights=self.weights.tolist())

    @classmethod
    def from_json(cls, d: dict) -> "QuadRidgeModel":
        return cls(np.asarray(d["mean"]), np.asarray(d["std"]), np.asarray(d["weights"]), float(d["alpha"]),
                   int(d["frames"]), kind=d.get("kind", "quad-ridge"))

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_json(), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class KNNModel:
    x: np.ndarray              # (N, 45) standardised training features
    y: np.ndarray              # (N, 12)
    mean: np.ndarray
    std: np.ndarray
    k: int
    kind: str = "knn"
    feature_set: str = "all"
    version: str = VERSION

    def predict(self, features: np.ndarray, chunk: int = 512) -> np.ndarray:
        q = (features - self.mean) / self.std
        out = np.empty((len(q), self.y.shape[1]))
        sq = (self.x ** 2).sum(1)
        for s in range(0, len(q), chunk):
            d = sq[None] - 2. * q[s:s + chunk] @ self.x.T
            nn = np.argpartition(d, self.k, axis=1)[:, :self.k]
            out[s:s + chunk] = self.y[nn].mean(1)
        return out

    @property
    def frames(self) -> int:
        return len(self.x)


def _data(hands: list[np.ndarray], targets=targets_from_points):
    xs, ys = [], []
    for h in hands:
        h = np.asarray(h, dtype=np.float64)
        f, ok = features_all_from_points(h)
        y = targets(h)
        ok &= np.isfinite(f).all(1) & np.isfinite(y).all(1)
        xs.append(f[ok])
        ys.append(y[ok])
    return np.concatenate(xs), np.concatenate(ys)


def fit_quad_ridge(hands: list[np.ndarray], alpha: float = 10.0, targets=targets_from_points) -> QuadRidgeModel:
    """``targets``: (T, 21, 3) -> (T, K) palm-frame targets (default: the palm offsets of points 1, 5, 13, 17)."""
    x, y = _data(hands, targets)
    q = _quad(x)
    mean, std = q.mean(0), q.std(0)
    std = np.where(std > 1e-9, std, 1.)
    qb = np.concatenate([(q - mean) / std, np.ones((len(q), 1))], axis=1)
    reg = alpha * np.eye(qb.shape[1])
    reg[-1, -1] = 0.
    w = np.linalg.solve(qb.T @ qb + reg, qb.T @ y)
    return QuadRidgeModel(mean, std, w, alpha, len(x))


def fit_knn(hands: list[np.ndarray], k: int = 16) -> KNNModel:
    x, y = _data(hands)
    mean, std = x.mean(0), x.std(0)
    std = np.where(std > 1e-9, std, 1.)
    return KNNModel(((x - mean) / std).astype(np.float64), y, mean, std, k)


def r2(model, hands: list[np.ndarray], targets=targets_from_points) -> dict:
    """Held-out R² per target (and mean) of ``model`` on the given hands."""
    x, y = _data(hands, targets)
    pred = model.predict(x)
    res = ((y - pred) ** 2).sum(0)
    tot = ((y - y.mean(0)) ** 2).sum(0)
    r = 1 - res / tot
    out = dict(r2_per_target=r.round(3).tolist(), r2_mean=float(r.mean()), frames=len(x))
    if targets is targets_from_points:
        out["targets"] = [f"point {p} {a}" for p in TARGET_POINTS for a in "xyz"]
    return out


__all__ = ["QuadRidgeModel", "KNNModel", "fit_quad_ridge", "fit_knn", "r2", "features_all_from_points",
           "features_all_from_canonical", "ALL_BONES", "ALL_JOINTS", "VERSION"]
