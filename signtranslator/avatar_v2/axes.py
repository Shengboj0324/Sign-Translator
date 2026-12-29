"""Hinge axes and joint ranges calibrated from real hands (avatar v2; development; fit persons only).

For each hinge-like joint the axis is a robust unsigned estimate (:func:`hinge_axis`), over frames where the joint is
clearly bent, of ``unit(parent × child)`` (parent and child bone directions from the median-filtered landmarks),
oriented to the majority bend (flexion) and expressed in the parent's
**anatomical frame**: y along the parent bone, x the palm's x (17 -> 5, towards the thumb) made perpendicular to y,
z = x × y (palmar for a right hand). The same frame
is rebuilt on the rig (:func:`signtranslator.avatar_v2.hand_rig.build_rest`), so the calibrated axis becomes the v2
bone's rest x.

Ranges: with those axes, each joint's flexion ``a`` (about the axis) and sideways ``b`` (out of the flexion plane) over
every valid filtered frame; the 2nd and 98th percentiles give soft limits for the fitter. MediaPipe's depth noise still
widens them (PIP flexion beyond anatomy), so they catch gross violations only.

**Only hinges** (PIP, DIP, thumb MCP and IP) are used as rig axes: an MCP's parent here is wrist -> knuckle, which is
not the rig's metacarpal (``hand_rig.build_rest`` refuses MCP axes).
"""
from __future__ import annotations

import numpy as np

#: rig bone (no side) -> (parent landmark bone, child landmark bone) as point pairs.
JOINTS = {
    "finger1-2": ((1, 2), (2, 3)), "finger1-3": ((2, 3), (3, 4)),
    **{f"finger{f}-1": ((0, m), (m, m + 1)) for f, m in ((2, 5), (3, 9), (4, 13), (5, 17))},
    **{f"finger{f}-2": ((m, m + 1), (m + 1, m + 2)) for f, m in ((2, 5), (3, 9), (4, 13), (5, 17))},
    **{f"finger{f}-3": ((m + 1, m + 2), (m + 2, m + 3)) for f, m in ((2, 5), (3, 9), (4, 13), (5, 17))},
}


def _unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n > 1e-12, n, 1.)


def anatomical_frames(points: np.ndarray, parent: tuple) -> np.ndarray:
    """(T, 3, 3) parent anatomical frames (columns x, y, z) from (T, 21, 3) right-hand landmarks."""
    y = _unit(points[:, parent[1]] - points[:, parent[0]])
    px = points[:, 5] - points[:, 17]
    x = _unit(px - (px * y).sum(-1, keepdims=True) * y)
    return np.stack([x, y, np.cross(x, y)], axis=-1)


def joint_angles(points: np.ndarray, joint: str, axis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(a, b) per frame: the child bone in the parent's anatomical frame, as the swing ``Rx(a) Rz(b)`` about a frame
    whose x is ``axis`` (the child at rest along y): a = flexion about the axis, b = sideways out of its plane."""
    parent, child = JOINTS[joint]
    f = anatomical_frames(points, parent)
    d = np.einsum("tji,tj->ti", f, _unit(points[:, child[1]] - points[:, child[0]]))   # child in the parent frame
    x = _unit(np.asarray(axis, dtype=np.float64))
    yv = np.array([0., 1., 0.])
    y = _unit(yv - (yv @ x) * x)
    z = np.cross(x, y)
    local = np.stack([d @ x, d @ y, d @ z], axis=-1)
    return np.arctan2(local[:, 2], local[:, 1]), -np.arcsin(np.clip(local[:, 0], -1., 1.))


def median_filter(points: np.ndarray, window: int = 5) -> np.ndarray:
    """Per-coordinate running median over time (odd ``window``; edges use the frames available)."""
    h = window // 2
    out = np.empty_like(points)
    for t in range(len(points)):
        out[t] = np.median(points[max(0, t - h): t + h + 1], axis=0)
    return out


def hinge_axis(samples: np.ndarray, cone_deg: float = 30., passes: int = 3) -> np.ndarray:
    """A robust UNSIGNED axis from unit samples (T, 3): the leading eigenvector of sum(a aᵀ), oriented towards the
    majority of the samples (for a hinge that mostly flexes: + = flexion), then refined by the mean of the samples
    (flipped into its hemisphere) within ``cone_deg`` of it."""
    e = np.linalg.eigh(samples.T @ samples)[1][:, -1]
    if (samples @ e > 0).sum() < (samples @ e < 0).sum():
        e = -e
    for _ in range(passes):
        flipped = samples * np.sign(samples @ e)[:, None]
        near = flipped[flipped @ e > np.cos(np.radians(cone_deg))]
        if len(near) < 10:
            break
        e = _unit(near.mean(0))
    return e


def calibrate(hands: list[np.ndarray], min_flexion_deg: float = 25., max_flexion_deg: float = 120.,
              window: int = 5, range_pct: float = 2., min_frames: int = 100) -> dict:
    """{joint: dict(axis, frames, tilt_deg, ranges)} from right-hand landmark arrays (T, 21, 3) of the FIT persons,
    each clip median-filtered over ``window`` frames first (MediaPipe jitter). Ranges are the ``range_pct`` and
    ``100 - range_pct`` percentiles of flexion and sideways angles about the calibrated axis."""
    clips = [median_filter(np.asarray(h, dtype=np.float64), window) for h in hands if len(h)]
    pts = np.concatenate(clips)
    pts = pts[np.isfinite(pts).all(axis=(1, 2))]
    out = {}
    for joint, (parent, child) in JOINTS.items():
        f = anatomical_frames(pts, parent)
        dp = _unit(pts[:, parent[1]] - pts[:, parent[0]])
        dc = _unit(pts[:, child[1]] - pts[:, child[0]])
        bend = np.degrees(np.arccos(np.clip((dp * dc).sum(-1), -1., 1.)))
        use = (bend > min_flexion_deg) & (bend < max_flexion_deg)
        if use.sum() < min_frames:
            raise ValueError(f"{joint}: only {int(use.sum())} clearly bent frames (need {min_frames})")
        samples = np.einsum("tji,tj->ti", f[use], _unit(np.cross(dp[use], dc[use])))
        axis = hinge_axis(samples)
        a, b = joint_angles(pts, joint, axis)
        a0, b0 = joint_angles(pts, joint, np.array([1., 0., 0.]))
        lo, hi = range_pct, 100. - range_pct
        out[joint] = dict(axis=[float(v) for v in axis], frames=int(use.sum()),
                          tilt_deg=float(np.degrees(np.arccos(np.clip(axis[0], -1., 1.)))),
                          ranges=dict(flexion_lo=float(np.percentile(a, lo)), flexion_hi=float(np.percentile(a, hi)),
                                      sideways_lo=float(np.percentile(b, lo)), sideways_hi=float(np.percentile(b, hi)),
                                      sideways_median=float(np.median(b)), percentiles=[lo, hi]),
                          uncalibrated_sideways_median=float(np.median(b0)))
    return out


__all__ = ["JOINTS", "calibrate", "joint_angles", "anatomical_frames", "hinge_axis", "median_filter"]
