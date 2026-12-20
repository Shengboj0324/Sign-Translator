"""Lever 1 projection (report only): each length model's D20 lengths (lever1_length.py, fitted on How2Sign train only)
through step 2's dose-response g(x) (lever1_stored.py: piecewise-linear in x = log(length / true length), g(0) = 0),
projected gain = mean_i [g(x_i) - g(x'_i)], x = the current predicted length's error, x' = the model's.
Intervals: the 2,000 sentence-clustered bootstrap fits of g. Wrist: per-clip log-log interpolation between the stored
predicted and true-length wrist speeds (pooled exponent where the two lengths are within 5%), mean over draws, over real.
Writes out/lever1_project.json.
"""
from __future__ import annotations

import numpy as np

from common import ARMS, OUT, write_json


def g(b, x):
    return b[..., 0:1] * np.maximum(x, 0) + b[..., 1:2] * np.maximum(-x, 0)


def main():
    pc = np.load(OUT / "lever1_perclip.npz")
    ln = np.load(OUT / "lever1_lengths.npz")
    import json
    st = json.loads((OUT / "lever1_stored.json").read_text())
    names = [str(n) for n in ln["names"]]
    true_f = ln["true_frames"]
    pred_f = pc["pred_frames"]
    assert np.array_equal(true_f, pc["true_frames"])
    x = pc["x"]
    out = dict(models={}, note="g fitted on D20's stored A5 reads (per clip, mean of 8 draws); lengths from train-only models")
    for arm in ARMS:
        ok = pc[f"{arm}_ok"]
        wT, wP, wR = pc[f"{arm}_wrist_T"], pc[f"{arm}_wrist_P"], pc[f"{arm}_wrist_real"]
        lr = np.log(true_f / pred_f)
        lw = np.log(wT / wP)
        good = ok[None, :] & np.isfinite(lw) & (np.abs(lr)[None, :] > .05)
        beta_pool = float(np.sum((lw * lr[None, :])[good]) / np.sum((lr[None, :] ** 2 * np.ones_like(lw))[good]))
        out.setdefault("wrist_loglog_exponent_pooled", {})[arm] = beta_pool
        for name, frames in zip(names, ln["frames"]):
            xn = np.log(frames / true_f)
            row = out["models"].setdefault(name, {})
            r = {}
            for metric in ("likelihood_margin", "bleu_linearised"):
                d = st["arms"][arm]["dose_response"][metric]
                b = np.array([d["b_over"], d["b_under"]])
                boots = pc[f"{arm}_{metric}_boots"]
                gain = float(np.mean(g(b[None], x[ok])[0] - g(b[None], xn[ok])[0]))
                gb = (g(boots, x[ok][None, :]) - g(boots, xn[ok][None, :])).mean(1)
                r[metric] = dict(projected_gain=gain, ci95=[float(np.percentile(gb, 2.5)), float(np.percentile(gb, 97.5))])
            # wrist at the model's length
            beta = np.where(np.abs(lr) > .05, np.log(wT / wP) / np.where(np.abs(lr) > .05, lr, 1.), beta_pool)
            wN = wP * (frames / pred_f)[None, :] ** beta
            ratios = [np.nanmean(np.where(ok, wN[k], np.nan)) / np.nanmean(np.where(ok, wR[k], np.nan)) for k in range(len(wN))]
            r["wrist_ratio_to_real_interpolated"] = float(np.mean(ratios))
            r["length_over_true_pooled_on_clips_with_words"] = float(frames[ok].sum() / true_f[ok].sum())
            r["length_over_current_predicted_pooled"] = float(frames[ok].sum() / pred_f[ok].sum())
            row[arm] = r
    write_json("lever1_project.json", out)


if __name__ == "__main__":
    main()
