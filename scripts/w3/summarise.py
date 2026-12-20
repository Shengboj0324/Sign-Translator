# W3 summary over the 500 D20 rows written by convert.py: coverage, convention checks, agreement, lag, speed.
import os, json, glob, sys
import numpy as np
W = os.environ.get("W3_DIR", "/private/tmp/claude-501/s/211360666117/scratchpad/w3/")  # local scratch; never R2
rows = [json.loads(l) for f in sorted(glob.glob(W + "out/rows/*.jsonl")) for l in open(f)]
rng = np.random.default_rng(0)
out = {}


def boot(x, n=2000):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], dtype=float)
    if not len(x):
        return None
    idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return dict(mean=round(float(x.mean()), 4), lo=round(float(np.percentile(m, 2.5)), 4), hi=round(float(np.percentile(m, 97.5)), 4), n=len(x))


refused = [r for r in rows if "refused" in r]
ok = [r for r in rows if "refused" not in r]
out["clips"] = dict(total=len(rows), converted=len(ok), refused=len(refused), groups={g: sum(r["group"] == g for r in ok) for g in ("c01", "c03", "c05")},
                    frames=int(sum(r["frames"] for r in ok)), frame_count_equal=sum(r["frames"] == r["sa_rows"] for r in ok),
                    contiguous=sum(r["contiguous"] for r in ok), tv_exact=sum(r["tv_exact"] for r in ok),
                    fps=dict(zip(*np.unique([round(r["fps"]) for r in ok], return_counts=True))) if ok else {})
out["clips"]["fps"] = {str(k): int(v) for k, v in out["clips"]["fps"].items()}
F = sum(r["frames"] for r in ok)
cov = {}
for side in ("left", "right"):
    S = side.capitalize()
    flag = sum(r["report"][f"{side}_flag_frames"] for r in ok)
    hand = sum(r["report"][f"{side}_hand_frames"] for r in ok)
    mono = sum(r["report"][f"{side}_monocular_hand_frames"] for r in ok)
    tvw = sum(r["measures"][S]["whole"]["tv"] for r in ok)
    tvf = sum(r["tv_frames"] for r in ok)
    per_clip = np.array([r["report"][f"{side}_hand_frames"] / r["frames"] for r in ok])
    mono_clip = np.array([r["report"][f"{side}_monocular_hand_frames"] / r["frames"] for r in ok])
    cov[side] = dict(signavatars_flag=round(flag / F, 4), signavatars_whole_hand=round(hand / F, 4), monocular_whole_hand=round(mono / F, 4),
                     two_view_whole_hand_of_its_frames=round(tvw / tvf, 4), sa_clip_mean=round(float(per_clip.mean()), 4), sa_clip_min=round(float(per_clip.min()), 4),
                     sa_clip_p10=round(float(np.percentile(per_clip, 10)), 4), mono_clip_mean=round(float(mono_clip.mean()), 4), mono_clip_min=round(float(mono_clip.min()), 4),
                     clips_sa_below_0_9=int((per_clip < .9).sum()), clips_mono_below_0_9=int((mono_clip < .9).sum()),
                     frames_sa_only=None)
    cov[side]["wrist_frames_share"] = round(sum(r["wrist_frames"][f"{side}_wrist_frames"] for r in ok) / F, 4)
out["coverage"] = cov
out["coverage"]["frames"] = F

rep = {}
for kind in ("verified", "swapped", "no_mean"):
    for side in ("Left", "Right"):
        med = [r["reprojection"][kind][side]["median"] for r in ok if r.get("reprojection") and r["reprojection"][kind]]
        tips = [r["reprojection"][kind][side]["tips"] for r in ok if r.get("reprojection") and r["reprojection"][kind]]
        rep[f"{kind}_{side}"] = dict(median_of_clip_medians=round(float(np.median(med)), 3), p90=round(float(np.percentile(med, 90)), 3), max=round(float(np.max(med)), 3),
                                     tips_median=round(float(np.median(tips)), 3), n=len(med))
out["reprojection_px_vs_pred_2d"] = rep
# how often verified beats each alternative, per clip-hand
wins = {}
for kind in ("swapped", "no_mean"):
    w = [r["reprojection"]["verified"][s]["median"] < r["reprojection"][kind][s]["median"] for r in ok for s in ("Left", "Right")]
    wins[kind] = f"{sum(w)}/{len(w)}"
out["reprojection_verified_better"] = wins

agree = {}
PAIRS = ("sa_tv", "mono_tv", "sa_mono", "sau_tv", "sau_mono", "nomean_tv", "swapblocks_tv", "sa_tv_swapped")
for side in ("Left", "Right", "both"):
    sides = ("Left", "Right") if side == "both" else (side,)
    d = {}
    for p in PAIRS:
        ms = [r["measures"][s][p] for r in ok for s in sides if r["measures"][s][p]]
        d[p] = dict(r=boot([m["r"] for m in ms]), shape_r=boot([m["shape_r"] for m in ms]), mad_deg=boot([m["mad_deg"] for m in ms]))
    # paired differences on the same clip-sides: SignAvatars vs monocular, both against two-view
    diff = [r["measures"][s]["sa_tv"]["r"] - r["measures"][s]["mono_tv"]["r"] for r in ok for s in sides
            if r["measures"][s]["sa_tv"] and r["measures"][s]["mono_tv"] and r["measures"][s]["sa_tv"]["r"] is not None and r["measures"][s]["mono_tv"]["r"] is not None]
    d["paired_r_sa_tv_minus_mono_tv"] = boot(diff)
    diffm = [r["measures"][s]["sa_tv"]["mad_deg"] - r["measures"][s]["mono_tv"]["mad_deg"] for r in ok for s in sides if r["measures"][s]["sa_tv"] and r["measures"][s]["mono_tv"]]
    d["paired_mad_sa_tv_minus_mono_tv"] = boot(diffm)
    diffs = [r["measures"][s]["sa_tv"]["shape_r"] - r["measures"][s]["mono_tv"]["shape_r"] for r in ok for s in sides
             if r["measures"][s]["sa_tv"] and r["measures"][s]["mono_tv"] and r["measures"][s]["sa_tv"]["shape_r"] is not None and r["measures"][s]["mono_tv"]["shape_r"] is not None]
    d["paired_shape_r_sa_tv_minus_mono_tv"] = boot(diffs)
    agree[side] = d
out["agreement"] = agree

# mismatched-clip null: SignAvatars of clip i against two-view of clip i+1, same side, first min(T) frames
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from convert import pair_measures
null = {"sa_tv": [], "mono_tv": [], "sa_mono": []}
signs = [r["sign"] for r in ok]
for i, s in enumerate(signs):
    t = signs[(i + 1) % len(signs)]
    for side in ("Left", "Right"):
        a = np.load(W + f"out/bends_{s}_{side}.npz"); b = np.load(W + f"out/bends_{t}_{side}.npz")
        n = min(len(a["sa"]), len(b["tv"]))
        for key, (x, y) in dict(sa_tv=(a["sa"], b["tv"]), mono_tv=(a["mono"], b["tv"]), sa_mono=(a["sa"], b["mono"])).items():
            m = pair_measures(x[:n].astype(float), y[:n].astype(float))
            if m:
                null[key].append(m)
out["mismatched_null"] = {k: dict(r=boot([m["r"] for m in v]), shape_r=boot([m["shape_r"] for m in v]), mad_deg=boot([m["mad_deg"] for m in v])) for k, v in null.items()}

# the paired comparison on one frame set: frames where SignAvatars, monocular and two-view all have the whole hand
def three_way():
    per, frames = [], 0
    for i, s in enumerate(signs):
        for side in ("Left", "Right"):
            b = np.load(W + f"out/bends_{s}_{side}.npz")
            sa, mo, tv = (b[k].astype(float) for k in ("sa", "mono", "tv"))
            ok = np.isfinite(sa).all(1) & np.isfinite(mo).all(1) & np.isfinite(tv).all(1)
            if ok.sum() < 12:
                continue
            frames += int(ok.sum())
            def r(x, y):
                v = [np.corrcoef(x[ok, j], y[ok, j])[0, 1] for j in range(15) if x[ok, j].std() > 1e-9 and y[ok, j].std() > 1e-9]
                return float(np.mean(v)) if v else None
            a, m = r(sa, tv), r(mo, tv)
            if a is not None and m is not None:
                per.append((s[:11], a, m))                  # the YouTube id: How2Sign clip names start with it
    vids = sorted({v for v, _, _ in per})
    d = np.array([a - m for _, a, m in per])
    by = {v: [a - m for w, a, m in per if w == v] for v in vids}
    boots = []
    for _ in range(2000):
        pick = rng.integers(0, len(vids), len(vids))
        boots.append(np.mean(np.concatenate([by[vids[k]] for k in pick])))
    return dict(frames=frames, clip_hands=len(per), videos=len(vids),
                sa_tv=boot([a for _, a, _ in per]), mono_tv=boot([m for _, _, m in per]),
                paired_by_clip_hand=boot(d), paired_by_video=dict(mean=round(float(d.mean()), 4),
                lo=round(float(np.percentile(boots, 2.5)), 4), hi=round(float(np.percentile(boots, 97.5)), 4)))


out["three_way_common_frames"] = three_way()
out["frame_sets"] = ("agreement.* pairs use, per clip-hand, the frames where both paths of that pair have the whole hand "
                     "(all 15 joints valid); three_way_common_frames uses the frames where all three paths do; "
                     "mismatched_null pairs clip i with clip i+1 on their first min(T) frames")

lags = {}
for key in ("lag_sa_mono", "lag_sa_tv", "lag_mono_tv"):
    curves = [r["measures"][s][key] for r in ok for s in ("Left", "Right") if r["measures"][s][key]]
    mean = {int(l): float(np.mean([c[str(l)] if str(l) in c else c[l] for c in curves])) for l in range(-3, 4)}
    best = max(mean, key=mean.get)
    y0, y1, y2 = mean[best - 1], mean[best], mean[best + 1]
    sub = best + .5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    peaks = [max(range(-3, 4), key=lambda l: c[str(l)]) for c in curves]
    lags[key] = dict(curve={k: round(v, 4) for k, v in mean.items()}, peak=best, subframe_peak=round(float(sub), 3), clip_peaks=dict(zip(*[x.tolist() for x in np.unique(peaks, return_counts=True)])), n=len(curves))
out["lag"] = lags
spd = {}
for k in ("sa", "sau", "mono", "tv"):
    v = [r["measures"][s]["speed"][k] for r in ok for s in ("Left", "Right") if r["measures"][s]["speed"][k] is not None]
    spd[k] = dict(median_deg_per_s=round(float(np.median(v)), 1), mean=round(float(np.mean(v)), 1))
out["finger_speed_per_joint"] = spd
lvl = {}
for k, p in (("sa", "sa_tv"), ("mono", "mono_tv"), ("nomean", "nomean_tv")):
    v = [r["measures"][s][p]["mean_x_deg"] for r in ok for s in ("Left", "Right") if r["measures"][s][p]]
    lvl[k] = round(float(np.mean(v)), 2)
lvl["tv"] = round(float(np.mean([r["measures"][s]["sa_tv"]["mean_y_deg"] for r in ok for s in ("Left", "Right") if r["measures"][s]["sa_tv"]])), 2)
out["mean_bend_deg"] = lvl
# by signer group
grp = {}
for g in ("c01", "c03", "c05"):
    rs = [r for r in ok if r["group"] == g]
    grp[g] = {p: boot([r["measures"][s][p]["r"] for r in rs for s in ("Left", "Right") if r["measures"][s][p]])["mean"] for p in ("sa_tv", "mono_tv", "sa_mono")}
out["by_group_r"] = grp
json.dump(out, open(W + "out/summary.json", "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
