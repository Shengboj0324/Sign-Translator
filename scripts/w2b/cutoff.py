# W2(b) step 1: the finger filter's cutoff from the two-view confirmation spectrum of W2(a) (report only, local).
#
# Input: W2(a)'s per-clip Welch sums (data/stats.npz, sha in the report): front auto-spectrum P_ff and front-side cross-spectrum
# Re C_fs of the 15 finger bends, matched clips (aligned lag) and mismatched clips (the null), 417 clips x 2 hands, 0.5 Hz bins.
# Confirmed fraction c(f) = (Re C_fs - Re C_fs,null) / P_ff: the share of the front's power at f that the side camera confirms.
#
# The filter is the relative Wiener gain g(f) = c(f) / c(0): the MSE-optimal linear estimate of the confirmed signal, rescaled to
# unity at DC so that a held handshape is never moved. A zero-phase (forward-backward) Butterworth has amplitude gain |H|^2, so we
# fit |H(f; fc, n)|^2 to g(f) by least squares over every bin (0-12 Hz), grid over fc (0.05 Hz) and order n in 1..4.
# Also: f_half, where g first falls to 0.5 (the filtfilt half-gain point), and the confirmation edge, the highest bin whose
# 95% lower bound is above 0. Bootstrap: the same 2,000 clip resamples (seed 0) as W2(a).
import json, os, sys, hashlib
import numpy as np
from scipy.signal import butter, sosfreqz

W2A = "/private/tmp/claude-501/s/211360666117/scratchpad/w2a/data/"
OUT = "/private/tmp/claude-501/s/211360666117/scratchpad/w2b/data/cutoff.json"
FPS, BOOT, SEED = 24., 2000, 0
FREQS = np.arange(25) * .5
FC_GRID = np.round(np.arange(.5, 8.0001, .05), 2)
ORDERS = (1, 2, 3, 4)


def gain(fc, n, f=FREQS):
    sos = butter(n, fc, fs=FPS, output="sos")
    _, h = sosfreqz(sos, worN=f, fs=FPS)
    return np.abs(h) ** 2                      # forward-backward: amplitude gain |H|^2, zero phase


GAINS = {(fc, n): gain(fc, n) for fc in FC_GRID for n in ORDERS}


def curve(m, mm):
    """confirmed fraction per bin from summed (4, F) stats: [Pff, Pss, ReCfs (delay corrected), windows]"""
    return (m[2] - mm[2]) / m[0]


def half_point(g):
    k = np.flatnonzero(g < .5)
    if not len(k):
        return None
    k = k[0]
    if k == 0:
        return 0.
    return float(FREQS[k - 1] + (g[k - 1] - .5) / (g[k - 1] - g[k]) * (FREQS[k] - FREQS[k - 1]))


def fit(g, weights=None, orders=ORDERS):
    w = np.ones_like(g) if weights is None else weights
    best = None
    for (fc, n), G in GAINS.items():
        if n not in orders:
            continue
        sse = float((w * (G - g) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, fc, n)
    return best


def main():
    path = W2A + "stats.npz"
    sha = hashlib.sha256(open(path, "rb").read()).hexdigest()
    Z = np.load(path)
    m = sum(Z[f"matched|spec|raw|{h}"][:, :15].sum(1) for h in (0, 1))       # (N, 5, F)
    mm = sum(Z[f"mismatched|spec|raw|{h}"][:, :15].sum(1) for h in (0, 1))
    N = len(m)
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(N, np.full(N, 1. / N), size=BOOT).astype(float)
    c0 = curve(m.sum(0), mm.sum(0))
    g0 = c0 / c0[0]
    vel_w = (m.sum(0)[0] * (2 * np.pi * FREQS) ** 2)
    vel_w = vel_w / vel_w.sum()
    point = dict(half=half_point(g0), fit={n: fit(g0, orders=(n,)) for n in ORDERS}, fit_best=fit(g0),
                 fit_velocity_weighted=fit(g0, vel_w), half_norm_half_hz=half_point(c0 / c0[1]))
    cb, halves, fits, fits_n = [], [], [], {n: [] for n in ORDERS}
    for c in counts:
        a, b = (c[:, None, None] * m).sum(0), (c[:, None, None] * mm).sum(0)
        cc = curve(a, b)
        cb.append(cc)
        g = cc / cc[0]
        halves.append(half_point(g))
        fits.append(fit(g))
        for n in ORDERS:
            fits_n[n].append(fit(g, orders=(n,))[1])
    cb = np.array(cb)
    lo, hi = np.percentile(cb, 2.5, 0), np.percentile(cb, 97.5, 0)
    edge = float(FREQS[np.flatnonzero(lo > 0).max()]) if (lo > 0).any() else None
    first_zero = float(FREQS[np.flatnonzero(lo <= 0).min()])
    gb = cb / cb[:, :1]
    best_n = point["fit_best"][2]
    fc_best = point["fit_best"][1]
    out = dict(
        source=dict(stats=path, sha256=sha, clips=int(N), bins_hz=FREQS.tolist(), boot=BOOT, seed=SEED),
        confirmed_fraction=[dict(f=float(f), est=round(float(x), 4), ci95=[round(float(a), 4), round(float(b), 4)])
                            for f, x, a, b in zip(FREQS, c0, lo, hi)],
        relative_gain=[dict(f=float(f), est=round(float(x), 4), ci95=[round(float(np.percentile(gb[:, k], 2.5)), 4),
                                                                      round(float(np.percentile(gb[:, k], 97.5)), 4)])
                       for k, (f, x) in enumerate(zip(FREQS, g0))],
        confirmation_edge_hz=dict(last_bin_lower_bound_above_0=edge, first_bin_lower_bound_at_or_below_0=first_zero),
        half_point_hz=dict(est=round(point["half"], 3), ci95=[round(float(np.percentile(halves, 2.5)), 3),
                                                              round(float(np.percentile(halves, 97.5)), 3)],
                           normalised_at_0_5_hz=round(point["half_norm_half_hz"], 3)),
        fit=dict(best=dict(fc=point["fit_best"][1], order=best_n, sse=round(point["fit_best"][0], 5)),
                 per_order={n: dict(fc=point["fit"][n][1], sse=round(point["fit"][n][0], 5),
                                    fc_ci95=[float(np.percentile(fits_n[n], 2.5)), float(np.percentile(fits_n[n], 97.5))])
                            for n in ORDERS},
                 best_order_share_in_boot={n: round(float(np.mean([f[2] == n for f in fits])), 3) for n in ORDERS},
                 velocity_weighted=dict(fc=point["fit_velocity_weighted"][1], order=point["fit_velocity_weighted"][2]),
                 chosen_gain_at_bins=[round(float(x), 4) for x in GAINS[(fc_best, best_n)]]),
    )
    # what each candidate keeps of the confirmed and unconfirmed bend-velocity power (spectral, all hands), with intervals
    w2 = (2 * np.pi * FREQS) ** 2
    cands = {"chosen": (fc_best, best_n), "b6": (6., 4), "b4": (4., 4), "b3": (3., 4), "b2": (2., 4)}

    def split(a, b, G):
        P, S = a[0] * w2, (a[2] - b[2]) * w2
        G2 = G ** 2                                         # power gain of an amplitude gain G
        return np.array([(S * G2).sum() / S.sum(), ((P - S) * G2).sum() / (P - S).sum(), (S * G2).sum() / (P * G2).sum(),
                         (P * G2).sum() / P.sum()])
    split_out = {}
    for name, (fc, n) in cands.items():
        G = gain(fc, n)
        pt = split(m.sum(0), mm.sum(0), G)
        bs = np.array([split((c[:, None, None] * m).sum(0), (c[:, None, None] * mm).sum(0), G) for c in counts[:500]])
        split_out[name] = {k: dict(est=round(float(pt[j]), 4), ci95=[round(float(np.percentile(bs[:, j], 2.5)), 4),
                                                                      round(float(np.percentile(bs[:, j], 97.5)), 4)])
                           for j, k in enumerate(("confirmed_velocity_power_kept", "unconfirmed_velocity_power_kept",
                                                  "confirmed_share_of_kept", "total_velocity_power_kept"))}
        split_out[name]["fc"], split_out[name]["order"] = fc, n
    out["spectral_split"] = split_out
    data = json.dumps(out, indent=1)
    open(OUT, "w").write(data)
    print(data[:6000])


if __name__ == "__main__":
    main()
