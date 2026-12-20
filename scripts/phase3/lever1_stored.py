"""Lever 1, steps 1-2 (report only, stored A5 reads, D20): is v1's likelihood also higher at true length than at predicted
timing for the same composed form, and how does the gain depend on the length error?

Per draw (8), arm (top10 primary, margin0 secondary), clip:
  margin_true = ll(core_crossfade) - ll(blank)                 (true length, its own-length blank)
  margin_pred = ll(core_crossfade@predicted) - ll(blank@predicted)
  d_margin = margin_true - margin_pred;  d_raw = ll(core_crossfade) - ll(core_crossfade@predicted)
Two-way bootstrap over sentences x draws (comp_a5_read.mean_row / bleu_row, seed 0) and a t interval over the 8 draws.
BLEU true minus predicted (corpus, per draw), also minus each length's own blank. v2 spotting recall (shards) as a content check.
Dose-response: x = log(predicted frames / true frames) per clip (the same in every draw); per-clip d_margin and a linearised
per-sentence BLEU contribution (gradient of corpus BLEU at the predicted form's summed statistics, per draw), regressed on
x with a piecewise-linear no-intercept model g(x) = b_over*max(x,0) + b_under*max(-x,0) (g(0)=0: no length error, no gain),
with a sentence-clustered bootstrap (draws kept). Writes out/lever1_stored.json and out/lever1_perclip.npz (no pickle).
"""
from __future__ import annotations

import numpy as np

from common import ARMS, B, BP, DRAWS, OUT, P, T, load_all, ll, t_ci, write_json

BOOT = 2000


def bleu_grad(stats_sum):
    from signtranslator.eval.s0_metrics import bleu_from_statistics
    g = np.zeros_like(stats_sum)
    base = bleu_from_statistics(stats_sum)
    for k in range(len(stats_sum)):
        h = 1e-3 * max(1., abs(stats_sum[k]))
        e = stats_sum.copy(); e[k] += h
        g[k] = (bleu_from_statistics(e) - base) / h
    return g


def piecewise_fit(x, y, w=None):
    """b_over, b_under of y = b_over*max(x,0) + b_under*max(-x,0) (least squares, no intercept)."""
    X = np.stack([np.maximum(x, 0), np.maximum(-x, 0)], 1)
    if w is not None:
        X, y = X * np.sqrt(w)[:, None], y * np.sqrt(w)
    return np.linalg.lstsq(X, y, rcond=None)[0]


def g_of(b, x):
    return b[0] * np.maximum(x, 0) + b[1] * np.maximum(-x, 0)


def main():
    from comp_a5_read import bleu_row, mean_row
    from round20_compare import shard_recalls
    from signtranslator.eval.s0_metrics import bleu_from_statistics, bleu_statistics
    data = load_all()
    out = dict(source="round20/comp-a5 draw1-8 attempt1 (summary sha 4f3d1f38)", boot=BOOT, seed=0, arms={})
    npz = {}
    ref_report, ref_clips = data["top10"][1]
    refs = ref_report["references"]
    true_frames = np.array([c["frames_reference"] for c in ref_clips], float)
    pred_frames = np.array([(c["plans"].get(T) or {}).get("predicted", {}).get("frames", np.nan) for c in ref_clips], float)
    for arm in ARMS:
        for d in DRAWS:
            clips = data[arm][d][1]
            tf = np.array([c["frames_reference"] for c in clips], float)
            pf = np.array([(c["plans"].get(T) or {}).get("predicted", {}).get("frames", np.nan) for c in clips], float)
            both = np.isfinite(pf) & np.isfinite(pred_frames)
            assert np.array_equal(tf, true_frames) and np.array_equal(pf[both], pred_frames[both]), "frames differ between draws"
            assert not (np.isfinite(pf) & ~np.isfinite(pred_frames)).any(), "an arm has words where top10 has none"
    has = np.isfinite(pred_frames)
    x = np.where(has, np.log(pred_frames / true_frames), np.nan)
    out["length"] = dict(clips_with_words=int(has.sum()), pooled_pred_over_true=float(pred_frames[has].sum() / true_frames[has].sum()),
                         mean_per_clip_ratio=float(np.mean(pred_frames[has] / true_frames[has])),
                         median_abs_log_ratio=float(np.median(np.abs(x[has]))), mean_abs_log_ratio=float(np.mean(np.abs(x[has]))),
                         share_pred_longer=float(np.mean(x[has] > 0)))
    npz["x"] = x
    npz["true_frames"] = true_frames
    npz["pred_frames"] = pred_frames
    for arm in ARMS:
        rows = {}
        dm, draw_raw, dblank = [], [], []
        st_T, st_P, st_B, st_BP = [], [], [], []
        spot_T, spot_P = [], []
        wr = {k: [] for k in ("T", "P", "real")}
        for d in DRAWS:
            r, clips = data[arm][d]
            mt, mp = ll(r, T) - ll(r, B), ll(r, P) - ll(r, BP)
            dm.append(mt - mp)
            draw_raw.append(ll(r, T) - ll(r, P))
            dblank.append(ll(r, B) - ll(r, BP))
            st_T.append(bleu_statistics(r["forms"][T]["hypotheses"], refs)); st_P.append(bleu_statistics(r["forms"][P]["hypotheses"], refs))
            st_B.append(bleu_statistics(r["forms"][B]["hypotheses"], refs)); st_BP.append(bleu_statistics(r["forms"][BP]["hypotheses"], refs))
            shard = [dict(clips=clips, settings=r["settings"])]
            spot_T.append(np.array([np.nan if v is None else v for v in shard_recalls(r, shard, T)], float))
            spot_P.append(np.array([np.nan if v is None else v for v in shard_recalls(r, shard, P)], float))
            for k, f in (("T", T), ("P", P), ("real", "real")):
                wr[k].append(np.array([np.nan if (c["motion"].get(f) or {}).get("wrist_speed") is None else c["motion"][f]["wrist_speed"] for c in clips]))
        dm, draw_raw, dblank = np.array(dm), np.array(draw_raw), np.array(dblank)
        st_T, st_P, st_B, st_BP = map(np.array, (st_T, st_P, st_B, st_BP))
        rows["margin_true_minus_pred"] = mean_row(dm, boot=BOOT, seed=0)
        rows["margin_true_minus_pred"]["t_ci95_full"] = t_ci(np.nanmean(dm, 1))
        rows["raw_ll_true_minus_pred"] = mean_row(draw_raw, boot=BOOT, seed=0)
        rows["blank_true_minus_blank_pred"] = mean_row(dblank, boot=BOOT, seed=0)
        rows["margin_pred_mean"] = float(np.nanmean([np.nanmean(ll(data[arm][d][0], P) - ll(data[arm][d][0], BP)) for d in DRAWS]))
        rows["margin_true_mean"] = float(np.nanmean([np.nanmean(ll(data[arm][d][0], T) - ll(data[arm][d][0], B)) for d in DRAWS]))
        rows["bleu_true_minus_pred"] = bleu_row(st_T, st_P, boot=BOOT, seed=0)
        rows["bleu_true"] = [float(bleu_from_statistics(s.sum(0))) for s in st_T]
        rows["bleu_pred"] = [float(bleu_from_statistics(s.sum(0))) for s in st_P]
        rows["bleu_blank_true"] = float(bleu_from_statistics(st_B[0].sum(0)))
        rows["bleu_blank_pred"] = float(bleu_from_statistics(st_BP[0].sum(0)))
        # BLEU over own-length blank: (T - B) - (P - BP); blanks identical across draws (checked)
        assert all(np.array_equal(st_B[0], s) for s in st_B) and all(np.array_equal(st_BP[0], s) for s in st_BP)
        rows["bleu_over_own_blank_true_minus_pred"] = dict(
            per_draw=[float(a - b - (rows["bleu_blank_true"] - rows["bleu_blank_pred"])) for a, b in zip(rows["bleu_true"], rows["bleu_pred"])])
        rows["bleu_over_own_blank_true_minus_pred"]["mean"] = float(np.mean(rows["bleu_over_own_blank_true_minus_pred"]["per_draw"]))
        rows["spotting_true_minus_pred"] = mean_row(np.array(spot_T) - np.array(spot_P), boot=BOOT, seed=0)
        wT, wP, wR = (np.array(wr[k]) for k in ("T", "P", "real"))
        rows["wrist"] = dict(true_length_ratio_to_real=float(np.mean([np.nanmean(a) / np.nanmean(rr) for a, rr in zip(wT, wR)])),
                             predicted_ratio_to_real=float(np.mean([np.nanmean(a) / np.nanmean(rr) for a, rr in zip(wP, wR)])),
                             true_length_abs=float(np.nanmean(wT)), predicted_abs=float(np.nanmean(wP)), real_abs=float(np.nanmean(wR)),
                             note="mean over clips of the stored per-clip wrist_speed (raw pooled), over real's mean on the same clips, then mean over draws")
        # ---- dose-response ----
        arm_has = np.array([(c["plans"].get(T) or {}).get("predicted") is not None for c in data[arm][1][1]])
        rows["clips_with_words"] = int(arm_has.sum())
        ok = has & arm_has & np.all(np.isfinite(dm), 0)
        # linearised per-sentence BLEU contributions (per draw), scaled so their mean is the corpus difference
        lin = []
        for k in range(len(DRAWS)):
            g = bleu_grad(st_P[k].sum(0))
            lin.append((st_T[k] - st_P[k]) @ g)               # per sentence; sum ~ corpus BLEU_T - BLEU_P
        lin = np.array(lin)
        lin_check = [float(lin[k].sum()) for k in range(len(DRAWS))]
        rows["bleu_linearisation_check"] = dict(sum_of_contributions=lin_check, corpus_difference=rows["bleu_true_minus_pred"]["per_draw"])
        n = ok.sum()
        ylik = np.nanmean(dm, 0)                           # per clip, mean over draws
        ybleu = lin.mean(0) * len(lin[0])                  # per clip in "corpus BLEU per mean-sentence" units: mean_i = corpus diff
        dose = {}
        rng = np.random.default_rng(0)
        idx = np.flatnonzero(ok)
        for name, y in (("likelihood_margin", ylik), ("bleu_linearised", ybleu)):
            b = piecewise_fit(x[idx], y[idx])
            boots = []
            for _ in range(BOOT):
                s = rng.choice(idx, len(idx))
                boots.append(piecewise_fit(x[s], y[s]))
            boots = np.array(boots)
            # with an intercept, for reference
            Xi = np.stack([np.ones(len(idx)), np.maximum(x[idx], 0), np.maximum(-x[idx], 0)], 1)
            bi = np.linalg.lstsq(Xi, y[idx], rcond=None)[0]
            # bins by x (sextiles)
            qs = np.quantile(x[idx], np.linspace(0, 1, 7))
            bins = []
            for lo, hi in zip(qs[:-1], qs[1:]):
                m = (x[idx] >= lo) & (x[idx] <= hi)
                bins.append(dict(x_lo=float(lo), x_hi=float(hi), ratio_lo=float(np.exp(lo)), ratio_hi=float(np.exp(hi)), n=int(m.sum()), mean_gain=float(y[idx][m].mean())))
            # gain vs |pred/true - 1| (linear, with intercept)
            a = np.abs(np.exp(x[idx]) - 1)
            ba = np.polyfit(a, y[idx], 1)
            dose[name] = dict(b_over=float(b[0]), b_under=float(b[1]),
                              b_over_ci95=[float(np.percentile(boots[:, 0], 2.5)), float(np.percentile(boots[:, 0], 97.5))],
                              b_under_ci95=[float(np.percentile(boots[:, 1], 2.5)), float(np.percentile(boots[:, 1], 97.5))],
                              with_intercept=dict(intercept=float(bi[0]), b_over=float(bi[1]), b_under=float(bi[2])),
                              on_abs_ratio_error=dict(slope=float(ba[0]), intercept=float(ba[1])),
                              fitted_mean=float(g_of(b, x[idx]).mean()), observed_mean=float(y[idx].mean()), bins=bins, clips=int(n))
            npz[f"{arm}_{name}_boots"] = boots
        rows["dose_response"] = dose
        npz[f"{arm}_dmargin"] = dm
        npz[f"{arm}_bleu_lin"] = lin
        npz[f"{arm}_ok"] = ok
        npz[f"{arm}_wrist_T"], npz[f"{arm}_wrist_P"], npz[f"{arm}_wrist_real"] = wT, wP, wR
        out["arms"][arm] = rows
    np.savez(OUT / "lever1_perclip.npz", **npz)
    write_json("lever1_stored.json", out)


if __name__ == "__main__":
    main()
