# W2(b) shared: the finger filters under test, applied to a hand channel's (T, 15, 6) values over its valid runs, and the
# finger measures (hand_motion_compare's functions). Zero-phase Butterworth = composition_v2.lowpass_values with the order
# given, then Gram-Schmidt back onto SO(3): exactly what composition_v2.finger_filter_state does to the hand channels.
import os, sys
REPO = os.path.expanduser("~/src/Sign-Translator")
WT = os.environ.get("W2B_REPO", REPO + "/.claude/worktrees/agent-a5345fdb811ea148c")
sys.path[:0] = [WT, WT + "/scripts"]
import numpy as np
from signtranslator.generation.composition_v2 import lowpass_values
from signtranslator.generation.compositional import _gram_schmidt
import hand_motion_compare as H

FPS = 24.
CAPTURE_DOMINANT_RAW = .3609      # 3D-LEX dominant mean rad/s, reports/hand_motion_compare.json (sha f0e50d18)

# name -> spec. "w" is the chosen filter (cutoff.json: relative-Wiener fit), "e" the confirmation-edge filter.
FILTERS = {
    "raw": None,
    "w": ("bw", 1.9, 1),
    "e": ("bw", 5.0, 4),
    "b6": ("bw", 6.0, 4),
    "b3": ("bw", 3.0, 4),
    "b2": ("bw", 2.0, 4),
    "oneeuro": ("oneeuro", 1.9, .8, 1.0),
}


def butter(values, mask, hz, order):
    v, bad = _gram_schmidt(lowpass_values(values, mask, hz, fps=FPS, order=order))
    out = np.where(bad[..., None], values, v)
    return np.where(mask[..., None], out, values)


def _runs(m):
    d = np.diff(np.r_[0, m.astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def one_euro(values, mask, min_cutoff, beta, d_cutoff):
    """Causal One-Euro (Casiez et al. 2012) per joint over its valid runs, on the 6D values; the cutoff rises with the joint's
    filtered 6D speed (units/s, about rad/s). Causal: it delays motion, unlike the zero-phase filters."""
    out = np.array(values, dtype=np.float64, copy=True)
    te = 1. / FPS
    alpha = lambda fc: 1. / (1. + 1. / (2 * np.pi * fc * te))
    ad = alpha(d_cutoff)
    for j in range(values.shape[1]):
        for a, b in _runs(mask[:, j]):
            x_prev = out[a, j].copy(); dx_prev = np.zeros(6)
            for t in range(a + 1, b):
                x = values[t, j]
                dx = (x - x_prev) / te
                dx_hat = ad * dx + (1 - ad) * dx_prev
                fc = min_cutoff + beta * np.linalg.norm(dx_hat)
                a_ = alpha(fc)
                x_hat = a_ * x + (1 - a_) * x_prev
                out[t, j] = x_hat; x_prev = x_hat; dx_prev = dx_hat
    v, bad = _gram_schmidt(out)
    out = np.where(bad[..., None], values, v)
    return np.where(mask[..., None], out, values)


def apply(values, mask, name):
    spec = FILTERS[name]
    if spec is None:
        return np.asarray(values, dtype=np.float64)
    if spec[0] == "bw":
        return butter(values, mask, spec[1], spec[2])
    return one_euro(values, mask, *spec[1:])


def mean_speed(values, mask):
    """hand_row's speed: mean geodesic speed (rad/s) over steps valid on both frames, all 15 joints; None under MIN_FRAMES."""
    whole = mask.all(axis=1)
    if whole.sum() < H.MIN_FRAMES:
        return None
    R = H.matrices(values, mask)
    speed, _, ok = H._speeds(R, mask)
    return float(np.nanmean(speed)) if ok.any() else None
