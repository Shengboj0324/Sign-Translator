# Time offset between How2Sign's front and side clips, from the wrists only (never the fingers). Added after the first
# read showed that equal frame counts and timestamps do not mean synchrony: lag-0 wrist agreement was near zero.
# Signal: image-vertical wrist position (pose landmarks 15, 16; both cameras are level, so vertical image motion is shared
# up to scale), 4th-order zero-phase Butterworth 6 Hz, first difference. Cross-products are pooled over both wrists and over
# all D20 clips of the same source video (first 11 characters of the name: the YouTube id), lags -48..+48 frames. The offset
# is per video (clips of one video agree, data/offsets.json `per_clip`), refined to a fraction of a frame by a parabola
# through the peak and its neighbours. lag > 0: the side's frame t+lag shows the front's frame t.
# Accepted when the video's pooled peak r >= 0.5, the peak is not at the lag range's edge, and it beats every lag more than
# 3 frames away by >= 0.1.
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np
from scipy.signal import butter, sosfiltfilt
from collections import defaultdict
sos = butter(4, 6., fs=24., output="sos")
LAGS = np.arange(-48, 49)
R_MIN, SEP = .5, .1

def sums_for(F, S):
    out = np.zeros((len(LAGS), 3))
    for w in (15, 16):
        a = np.diff(sosfiltfilt(sos, F["pose_image"][:, w, 1].astype(float)))
        b = np.diff(sosfiltfilt(sos, S["pose_image"][:, w, 1].astype(float)))
        for k, lag in enumerate(LAGS):
            if len(a) - abs(lag) < 24:
                continue
            x = a[max(0, -lag):len(a) - max(0, lag)]; y = b[max(0, lag):len(b) - max(0, -lag)]
            if len(x) < 24:
                continue
            x = x - x.mean(); y = y - y.mean()
            out[k] += ((x * y).sum(), (x * x).sum(), (y * y).sum())
    return out

def peak(s):
    r = np.where(s[:, 1] * s[:, 2] > 0, s[:, 0] / np.sqrt(np.maximum(s[:, 1] * s[:, 2], 1e-30)), -1.)
    k = int(np.argmax(r))
    frac = float(LAGS[k])
    if 0 < k < len(r) - 1:
        den = r[k - 1] - 2 * r[k] + r[k + 1]
        if den < 0:
            frac += float(.5 * (r[k - 1] - r[k + 1]) / den)
    far = np.abs(LAGS - LAGS[k]) > 3
    sep = float(r[k] - r[far].max())
    return dict(lag=int(LAGS[k]), lag_frac=round(frac, 3), r=round(float(r[k]), 4), r_lag0=round(float(r[LAGS == 0][0]), 4),
                separation=round(sep, 4), edge=bool(k in (0, len(r) - 1)))

per_clip, by_video = {}, defaultdict(lambda: np.zeros((len(LAGS), 3)))
for r in d20():
    sign = r["sign"]; sname = sign.replace("-rgb_front", "-rgb_side")
    if not (os.path.exists(W2 + f"data/raw/front/{sign}.npz") and os.path.exists(W2 + f"data/raw/side/{sname}.npz")):
        continue
    F, S = np.load(W2 + f"data/raw/front/{sign}.npz"), np.load(W2 + f"data/raw/side/{sname}.npz")
    T = len(F["times"])
    ok = F["pose_found"] & S["pose_found"]
    if T < 24 or not ok.all():
        per_clip[sign] = dict(frames=T, video=sign[:11], usable=False, reason="under 24 frames" if T < 24 else "a frame without pose in a view")
        continue
    s = sums_for(F, S)
    by_video[sign[:11]] += s
    per_clip[sign] = dict(frames=T, video=sign[:11], usable=True, **peak(s))
videos = {}
for v, s in by_video.items():
    p = peak(s)
    p["accepted"] = bool(p["r"] >= R_MIN and not p["edge"] and p["separation"] >= SEP)
    p["clips"] = sum(1 for c in per_clip.values() if c["video"] == v and c["usable"])
    videos[v] = p
for sign, c in per_clip.items():
    v = videos.get(c["video"])
    c["video_lag"] = v["lag"] if v else None
    c["video_lag_frac"] = v["lag_frac"] if v else None
    c["accepted"] = bool(v and v["accepted"] and c["usable"])
json.dump(dict(rule=__doc__ if False else open(__file__).read().split("import sys")[0], per_video=videos, per_clip=per_clip),
          open(W2 + "data/offsets.json", "w"), indent=1)
acc = [c for c in per_clip.values() if c["accepted"]]
print("clips", len(per_clip), "usable", sum(c["usable"] for c in per_clip.values()), "accepted", len(acc),
      "videos", len(videos), "accepted videos", sum(v["accepted"] for v in videos.values()))
# within-video consistency: accepted clips whose own peak (r >= .5) differs from the video's lag
own = [(c["lag"] - c["video_lag"]) for c in acc if c["r"] >= .5]
print("clip-own minus video lag (clips with own r>=.5):", {d: own.count(d) for d in sorted(set(own))})
lags = [v["lag"] for v in videos.values() if v["accepted"]]
print("accepted video lags: min", min(lags), "max", max(lags), "zero", lags.count(0), "median", float(np.median(lags)))
print("video r: median", float(np.median([v["r"] for v in videos.values()])), "r at lag 0 median", float(np.median([v["r_lag0"] for v in videos.values()])))
# Cross-check against the two-view pipeline's own epipolar lag per session (tv_lags.py; same convention: side[t+lag] <-> front[t])
tv = json.load(open(W2 + "data/tv_lags.json"))
diffs, both = [], 0
for sign, c in per_clip.items():
    t = tv.get(sign[:-len("-rgb_front")])
    if not c.get("accepted") or t is None or t.get("lag_frames") is None:
        continue
    both += 1; diffs.append(c["video_lag"] - t["lag_frames"])
from collections import Counter
cmp_ = dict(clips_compared=both, equal=diffs.count(0), within_1=sum(abs(d) <= 1 for d in diffs), hist=dict(Counter(diffs)))
tvl = [t.get("lag_frames") for t in tv.values()]
cmp_["two_view_lag_none"] = sum(l is None for l in tvl)
cmp_["two_view_lag_zero"] = sum(l == 0 for l in tvl)
json.dump(cmp_, open(W2 + "data/offsets_vs_two_view.json", "w"), indent=1)
print("vs two-view epipolar lag:", cmp_)
