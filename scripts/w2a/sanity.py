# Positive controls and alignment: wrist height (pose world y) agreement across views, its velocity, best lag; finger lag profile.
import sys, os, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np
from scipy.signal import butter, sosfiltfilt
files = sorted(glob.glob(W2 + "feat/*.npz"))
sos = butter(4, 6., fs=24., output="sos")
lags = range(-12, 13)
acc = {"y": np.zeros((25, 3)), "vy": np.zeros((25, 3)), "fing": np.zeros((25, 3)), "fing_mean": np.zeros((25, 3))}
best = []; per_clip_r = []
def add(key, a, b):
    for k, lag in enumerate(lags):
        L = len(a)
        x = a[max(0, -lag):L - max(0, lag)]; y = b[max(0, lag):L - max(0, -lag)]
        m = np.isfinite(x) & np.isfinite(y)
        if m.sum() < 24: continue
        u, v = x[m] - x[m].mean(), y[m] - y[m].mean()
        acc[key][k] += ((u * v).sum(), (u * u).sum(), (v * v).sum())
for f in files:
    z = np.load(f)
    fy, sy = z["front_wrist_y"].astype(float), z["side_wrist_y"].astype(float)
    if len(fy) != len(z["front_Left_bend_raw"]) or len(fy) < 48:
        continue
    rs = []
    for h in (0, 1):
        a, b = fy[:, h], sy[:, h]
        if np.isfinite(a).sum() < 48 or np.isfinite(b).sum() < 48: continue
        add("y", a, b)
        a6 = a.copy(); b6 = b.copy()
        m = np.isfinite(a) & np.isfinite(b)
        if m.all():
            a6, b6 = sosfiltfilt(sos, a), sosfiltfilt(sos, b)
            add("vy", np.diff(a6), np.diff(b6))
        mm = np.isfinite(a) & np.isfinite(b)
        rs.append(np.corrcoef(a[mm], b[mm])[0, 1])
        # best lag of wrist height for this clip-hand
        cs = []
        for lag in lags:
            L = len(a); x = a[max(0, -lag):L - max(0, lag)]; y = b[max(0, lag):L - max(0, -lag)]; k = np.isfinite(x) & np.isfinite(y)
            cs.append(np.corrcoef(x[k], y[k])[0, 1] if k.sum() > 24 else -9)
        best.append(list(lags)[int(np.argmax(cs))])
    per_clip_r += rs
    for side in ("Left", "Right"):
        A, B = z[f"front_{side}_bend_raw"].astype(float), z[f"side_{side}_bend_raw"].astype(float)
        for j in range(15):
            add("fing", A[:, j], B[:, j])
        add("fing_mean", np.nanmean(A[:, 3:], 1) if np.isfinite(A).any() else A[:, 0], np.nanmean(B[:, 3:], 1) if np.isfinite(B).any() else B[:, 0])
out = {k: [round(float(v[k2, 0] / np.sqrt(v[k2, 1] * v[k2, 2])), 4) if v[k2, 1] > 0 else None for k2 in range(25)] for k, v in acc.items()}
out["lags"] = list(lags)
out["wrist_height_best_lag_hist"] = {str(l): best.count(l) for l in sorted(set(best))}
out["wrist_height_corr_per_clip_hand"] = dict(n=len(per_clip_r), median=float(np.median(per_clip_r)), p10=float(np.percentile(per_clip_r, 10)))
json.dump(out, open(W2 + "data/sanity.json", "w"), indent=1)
for k in ("y", "vy", "fing", "fing_mean"): print(k, "lag0", out[k][12], "lag-12..12", out[k])
print(out["wrist_height_best_lag_hist"], out["wrist_height_corr_per_clip_hand"])
