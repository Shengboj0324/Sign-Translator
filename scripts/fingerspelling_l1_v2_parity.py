"""Free parity diagnosis (data only, no model): our extraction against the training source's copies of the parity
person's clips (Route A: participant 241 = fsboard:0ba8), on v2's ACTUAL INPUT FEATURES (features_v2).

    fingerspelling_l1_v2_parity.py --config configs/fingerspelling/l1_v2_draft.json --out FILE.json

Per same-clip pair (fingerspelling_l1_v2.parity_pairs, copy >= half our clip):
- canonical decisions of both (slot, mirror);
- temporal alignment: the best integer offset (|k| <= 60) on hand-shape features, then a banded DTW (+-6 frames) as
  the residual after free per-frame timing;
- the feature gap per group (hand shape, wrist, velocities), in feature units and in z units (pooled std of the source);
- yardsticks from our own clip: frame-to-frame hand change, and the change between frames >= 10 apart (letter scale);
- similarity (Procrustes scale + rotation) residual of the hand shape: does a per-frame similarity explain the gap;
- smoothing and lag: high-frequency share (> 5 Hz) of the hand-speed spectrum, and the cross-correlation lag;
- per joint; fast vs slow frames (our hand speed above/below its median); detection disagreement; slot or mirror flips.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import fingerspelling_l1 as L1  # noqa: E402
import fingerspelling_l1_v2 as V2  # noqa: E402
from signtranslator.data_engineering import fingerspelling_features as FF  # noqa: E402

SL = FF.feature_slices_v2(21)
LOWPASS_HZ = None        # the diagnosis was run before the v2 low-pass and centroid centring were adopted


def feats(side):
    pose, left, right, times, w, h = side
    fps = float(1 / np.median(np.diff(times))) if times is not None and len(times) > 1 else 30.
    return FF.features_v2(pose, left, right, w, h, fps, times=times, lowpass_hz=LOWPASS_HZ)


def best_offset(a, b, max_shift=60):
    pa, pb = a[:, SL["present"]][:, 0] > 0, b[:, SL["present"]][:, 0] > 0
    best = None
    for k in range(-max_shift, max_shift + 1):
        ia = np.arange(len(a))
        ib = ia - k
        ok = (ib >= 0) & (ib < len(b))
        ia, ib = ia[ok], ib[ok]
        both = pa[ia] & pb[ib]
        if both.sum() < 30:
            continue
        d = np.median(np.linalg.norm(a[ia[both], SL["hand"]] - b[ib[both], SL["hand"]], axis=1))
        if best is None or d < best[0]:
            best = (d, k, ia[both], ib[both])
    return best


def dtw_residual(a, b, k, band=6):
    """Mean hand-feature distance along a DTW path restricted to |i - (j + k)| <= band, over frames present in both."""
    pa, pb = a[:, SL["present"]][:, 0] > 0, b[:, SL["present"]][:, 0] > 0
    ia, ib = np.flatnonzero(pa), np.flatnonzero(pb)
    if len(ia) < 10 or len(ib) < 10:
        return None
    A, B = a[ia][:, SL["hand"]], b[ib][:, SL["hand"]]
    n, m = len(A), len(B)
    inf = np.inf
    D = np.full((n + 1, m + 1), inf)
    D[0, 0] = 0
    for i in range(1, n + 1):
        lo = np.searchsorted(ib, ia[i - 1] - k - band)
        hi = np.searchsorted(ib, ia[i - 1] - k + band, side="right")
        for j in range(max(1, lo + 1), min(m, hi) + 1):
            c = np.linalg.norm(A[i - 1] - B[j - 1])
            D[i, j] = c + min(D[i - 1, j - 1], D[i - 1, j], D[i, j - 1])
    if not np.isfinite(D[n, m]):
        return None
    return float(D[n, m] / (n + m))


def procrustes_residual(ha, hb):
    """Per-frame similarity (scale + rotation) fit of hb onto ha (both (F, 21, 2), wrist at 0): median residual."""
    out = []
    for x, y in zip(ha, hb):
        x0, y0 = x - x.mean(0), y - y.mean(0)
        u, s, vt = np.linalg.svd(y0.T @ x0)
        r = u @ vt
        scale = s.sum() / max((y0 ** 2).sum(), 1e-12)
        out.append(np.linalg.norm(x0 - scale * y0 @ r, axis=1).mean())
    return float(np.median(out)) if out else None


def hf_share(speed, fps=30., cut=5.):
    s = np.nan_to_num(speed - np.nanmean(speed))
    if len(s) < 16:
        return None
    p = np.abs(np.fft.rfft(s)) ** 2
    f = np.fft.rfftfreq(len(s), 1 / fps)
    return float(p[f > cut].sum() / max(p[f > 0].sum(), 1e-12))


def pair_row(o, s):
    """One same-clip pair's row (see the module doc); returns (row, the source's aligned feature rows or None)."""
    xo, io_ = feats(o)
    xs, is_ = feats(s)
    bo = best_offset(xo, xs)
    row = dict(slot_same=io_["slot"] == is_["slot"], mirror_same=io_["mirrored"] == is_["mirrored"],
               present_ours=io_["present_share"], present_src=is_["present_share"])
    if bo is None:
        row["aligned"] = False
        return row, None
    dist, k, ia, ib = bo
    A, B = xo[ia], xs[ib]
    row.update(aligned=True, offset=int(k), frames=int(len(ia)))
    for g in ("hand", "wrist", "hand_velocity", "wrist_velocity"):
        row[f"gap_{g}"] = float(np.median(np.linalg.norm(A[:, SL[g]] - B[:, SL[g]], axis=1)))
    ha, hb = A[:, SL["hand"]].reshape(-1, 21, 2), B[:, SL["hand"]].reshape(-1, 21, 2)
    row["per_joint"] = [float(v) for v in np.median(np.linalg.norm(ha - hb, axis=-1), axis=0)]
    row["procrustes_residual"] = procrustes_residual(ha, hb)
    row["raw_centred"] = float(np.median([np.linalg.norm((x - x.mean(0)) - (y - y.mean(0)), axis=1).mean()
                                          for x, y in zip(ha, hb)]))
    row["dtw"] = dtw_residual(xo, xs, k)
    # yardsticks from our clip: frame-to-frame change; change between frames >= 10 apart (different letters)
    po = xo[:, SL["present"]][:, 0] > 0
    H = xo[po][:, SL["hand"]]
    row["yard_frame"] = float(np.median(np.linalg.norm(H[1:] - H[:-1], axis=1))) if len(H) > 1 else None
    row["yard_letter"] = float(np.median(np.linalg.norm(H[10:] - H[:-10], axis=1))) if len(H) > 10 else None
    # fast vs slow frames by our hand speed
    sp = np.linalg.norm(xo[ia][:, SL["hand_velocity"]], axis=1)
    err = np.linalg.norm(A[:, SL["hand"]] - B[:, SL["hand"]], axis=1)
    med = np.median(sp)
    row["gap_fast"], row["gap_slow"] = float(np.median(err[sp > med])), float(np.median(err[sp <= med]))
    # smoothing and lag on the hand-speed signal
    so = np.linalg.norm(xo[:, SL["hand_velocity"]], axis=1)
    ss = np.linalg.norm(xs[:, SL["hand_velocity"]], axis=1)
    row["hf_ours"], row["hf_src"] = hf_share(so), hf_share(ss)
    a_sig, b_sig = so[ia] - so[ia].mean(), ss[ib] - ss[ib].mean()
    lags = range(-5, 6)
    cc = [np.corrcoef(a_sig[max(0, l):len(a_sig) + min(0, l)], b_sig[max(0, -l):len(b_sig) - max(0, l)])[0, 1]
          for l in lags]
    row["lag_frames"] = int(list(lags)[int(np.nanargmax(cc))])
    row["speed_corr"] = float(np.nanmax(cc))
    # detection disagreement on aligned frames
    pa_ = xo[:, SL["present"]][:, 0] > 0
    pb_ = xs[:, SL["present"]][:, 0] > 0
    ia2 = np.arange(len(xo))
    ib2 = ia2 - k
    okk = (ib2 >= 0) & (ib2 < len(xs))
    row["detect_disagree"] = float(np.mean(pa_[ia2[okk]] != pb_[ib2[okk]]))
    return row, B


def summarise(rows, src_all) -> dict:
    """Quantiles over the aligned pairs' rows (see the module doc)."""
    al = [r for r in rows if r.get("aligned")]

    def q(key):
        v = [r[key] for r in al if r.get(key) is not None]
        return [float(np.percentile(v, p)) for p in (10, 50, 90)] if v else None
    pooled = np.concatenate(src_all) if src_all else None
    zstd = {g: float(np.median(pooled[:, SL[g]].std(0))) for g in ("hand", "wrist")} if pooled is not None else None
    report = dict(
        pairs=len(rows), aligned=len(al),
        slot_agreement=float(np.mean([r["slot_same"] for r in rows])) if rows else None,
        mirror_agreement=float(np.mean([r["mirror_same"] for r in rows])) if rows else None,
        offset=q("offset"), frames=q("frames"),
        gap_hand=q("gap_hand"), gap_wrist=q("gap_wrist"), gap_hand_velocity=q("gap_hand_velocity"),
        dtw_hand=q("dtw"), procrustes_residual=q("procrustes_residual"), raw_centred=q("raw_centred"),
        yard_frame=q("yard_frame"), yard_letter=q("yard_letter"), gap_fast=q("gap_fast"), gap_slow=q("gap_slow"),
        hf_ours=q("hf_ours"), hf_src=q("hf_src"), lag_frames=q("lag_frames"), speed_corr=q("speed_corr"),
        detect_disagree=q("detect_disagree"), present_ours=q("present_ours"), present_src=q("present_src"),
        per_joint_median=[float(v) for v in np.median([r["per_joint"] for r in al], axis=0)] if al else None,
        source_feature_std_median=zstd,
        note=("features_v2 units: hand = coordinates / (wrist -> index MCP), 42 values; distances are L2 over the group "
              "per frame, medians over frames then quantiles [p10, p50, p90] over clips. Data only: no model reading."))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args(argv)
    d = dict(L1.load_config(args.config)["data"])
    store = L1.r2_store()
    rows, src_all = [], []
    cand = short = 0
    for phrase, o, s in V2.parity_pairs(store, d, args.limit):
        cand += 1
        if len(s[2]) < V2.G0_SAME_CLIP_SHARE * len(o[2]):
            short += 1
            continue
        row, B = pair_row(o, s)
        if B is not None:
            src_all.append(B)
        rows.append(row)
    report = dict(candidate_pairs=cand, not_same_clip=short, **summarise(rows, src_all))
    Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
