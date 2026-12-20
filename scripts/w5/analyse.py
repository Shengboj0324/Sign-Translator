"""Tables for reports/w5_wrist_split.md from the w5_split.py parts. Bootstrap over sentences, seed 0, 2,000 resamples."""
import glob
import hashlib
import json
import sys

import numpy as np

FPS = 24.
BOOT, SEED = 2000, 0
SPAN = {  # plan, "Real-signer wrist span, rerun with clips counted" (2026-11-01 17:34 UTC), p10-p90 of group means
    "raw": dict(pooled=(.859, 1.546), left=(.910, 1.615), right=(.796, 1.608)),
    "3hz": dict(pooled=(.728, 1.364), left=(.772, 1.399), right=(.670, 1.289))}
SIDES3 = ("pooled", "left", "right")

files = sorted(glob.glob(sys.argv[1] + "/part_*.json"), key=lambda f: int(f.split("_")[-1].split(".")[0]))
rows, shas = [], {}
for f in files:
    b = open(f, "rb").read()
    shas[f.split("/")[-1]] = hashlib.sha256(b).hexdigest()
    rows += json.loads(b)["rows"]
assert [r["clip"] for r in rows] == list(range(500)), "clips missing"
full = [r for r in rows if not r.get("empty")]
out = dict(parts=shas, clips=len(rows), clips_with_words=len(full))

# ---- checks ---------------------------------------------------------------------------------------------------------
chk = [r["check"] for r in full]
out["checks"] = dict(
    speed_max_abs_diff=max(abs(c["stored_speed"] - c["rebuilt_speed"]) for c in chk),
    frames_equal=sum(c["stored_frames"] == c["rebuilt_frames"] for c in chk),
    export_rows=sum("export_sha_equal" in c for c in chk),
    export_sha_equal=sum(bool(c.get("export_sha_equal")) for c in chk),
    export_lohi_equal=sum(bool(c.get("export_lohi_equal")) for c in chk))


def sp(pair):
    return pair[0] * FPS / pair[1] if pair[1] else np.nan


def side_pair(d, side):
    """[path, steps] for a side or both pooled, from {left: [p, n], right: [p, n]}."""
    if side == "pooled":
        return [d["left"][0] + d["right"][0], d["left"][1] + d["right"][1]]
    return d[side]


def region(d, side, reg):
    if side == "pooled":
        return [d["left"][reg][0] + d["right"][reg][0], d["left"][reg][1] + d["right"][reg][1]]
    return d[side][reg]


# per clip arrays: [clip, quantity]
def arrays(rate, side):
    a = {k: [] for k in ("S", "vc", "vnat", "Sr", "Pc", "Tc", "Pj", "Tj", "Pn", "Tn", "Pr", "Tr")}
    for r in full:
        s = r["sentence"][rate]
        c, j = region(s, side, "core"), region(s, side, "join")
        n = side_pair(r["native"][rate], side)
        re = side_pair(r["real"][rate], side)
        a["Pc"].append(c[0]); a["Tc"].append(c[1]); a["Pj"].append(j[0]); a["Tj"].append(j[1])
        a["Pn"].append(n[0]); a["Tn"].append(n[1]); a["Pr"].append(re[0]); a["Tr"].append(re[1])
        a["S"].append(sp([c[0] + j[0], c[1] + j[1]])); a["vc"].append(sp(c)); a["vnat"].append(sp(n)); a["Sr"].append(sp(re))
    return {k: np.array(v, dtype=float) for k, v in a.items()}


def chain(a, w):
    """3-factor chain on clip means (weights w = resample counts): native -> squeeze -> joins."""
    m = lambda x: np.nansum(x * w) / np.sum(w * np.isfinite(x))          # noqa: E731
    S, vc, vn, Sr = m(a["S"]), m(a["vc"]), m(a["vnat"]), m(a["Sr"])
    ratio = S / Sr
    F = dict(native=vn / Sr, squeeze=vc / vn, joins=S / vc)
    L = np.log(ratio)
    # order 2: joins added to cores at native timing first (S01: native cores + the planned joins' path and frames), then the squeeze
    S01 = m((a["Pn"] + a["Pj"]) * FPS / (a["Tn"] + a["Tj"]))
    sh_sq = .5 * (np.log(vc / vn) + np.log(S / S01))
    sh_j = .5 * (np.log(S01 / vn) + np.log(S / vc))
    res_sh = dict(S01=S01, S01_ratio=S01 / Sr, shapley_logshare_native=np.log(vn / Sr) / L, shapley_logshare_squeeze=sh_sq / L, shapley_logshare_joins=sh_j / L,
                  shapley_F_squeeze=np.exp(sh_sq), shapley_F_joins=np.exp(sh_j))
    res = dict(ratio=ratio, S=S, Sr=Sr, vc=vc, vnat=vn, **res_sh, **{f"F_{k}": v for k, v in F.items()},
               **{f"logshare_{k}": np.log(v) / L for k, v in F.items()},
               add_native=(vn - Sr) / (S - Sr), add_squeeze=(vc - vn) / (S - Sr), add_joins=(S - vc) / (S - Sr))
    # path/time view on sums
    s = lambda k: np.sum(a[k] * w)                                         # noqa: E731
    Pc, Tc, Pj, Tj, Pn, Tn, Pr, Tr = (s(k) for k in ("Pc", "Tc", "Pj", "Tj", "Pn", "Tn", "Pr", "Tr"))
    T = Tc + Tj
    r_sum = ((Pc + Pj) / T) / (Pr / Tr)
    G = dict(native=(Pn / Tn) / (Pr / Tr), length=Tn / T, retention=Pc / Pn, join_path=1 + Pj / Pc)
    res.update(ratio_sum=r_sum, **{f"G_{k}": v for k, v in G.items()}, **{f"G_logshare_{k}": np.log(v) / np.log(r_sum) for k, v in G.items()},
               q_core=Tn / Tc, core_time_share=Tc / T, join_path_share=Pj / (Pc + Pj), core_speed_over_join=(Pc / Tc) / (Pj / Tj))
    return res


def boot(fn, n):
    rng = np.random.default_rng(SEED)
    point = fn(np.ones(n))
    draws = {k: [] for k in point}
    for _ in range(BOOT):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        r = fn(w)
        for k in point:
            draws[k].append(r[k])
    return {k: dict(point=round(float(point[k]), 4), ci95=[round(float(np.percentile(draws[k], 2.5)), 4), round(float(np.percentile(draws[k], 97.5)), 4)]) for k in point}


out["decomposition"] = {}
for rate in ("raw", "3hz"):
    for side in SIDES3:
        a = arrays(rate, side)
        out["decomposition"][f"{rate}|{side}"] = boot(lambda w: chain(a, w), len(full))

# headline in the metric's own convention: form over 494, real over all 500
real500 = np.nanmean([sp(side_pair(r["real"]["raw"], "pooled")) for r in rows])
form494 = np.mean([r["check"]["rebuilt_speed"] for r in full])
stored_real500 = np.mean([r["stored_real_speed"] for r in rows if r["stored_real_speed"] is not None])
out["headline"] = dict(form_mean=round(form494, 4), real_mean_500=round(real500, 4), stored_real_mean_500=round(stored_real500, 4),
                       ratio_metric_convention=round(form494 / real500, 4), real_mean_494=round(float(np.nanmean([sp(side_pair(r["real"]["raw"], "pooled")) for r in full])), 4))

# ---- squeeze per word --------------------------------------------------------------------------------------------------
N = np.array([w["native_frames"] for r in full for w in r["words"]], float)
n = np.array([w["planned_frames"] for r in full for w in r["words"]], float)
A = np.array([w["weight"] for r in full for w in r["words"]], float)
scale = np.array([r["plan"]["scale"] for r in full for _ in r["words"]], float)
q = N / n
qs = (N - 1) / np.maximum(n - 1, 1)
pct = lambda x: {f"p{p}": round(float(np.percentile(x, p)), 3) for p in (10, 25, 50, 75, 90)}   # noqa: E731
out["squeeze"] = dict(
    words=int(len(N)), frames_ratio=dict(mean=round(float(q.mean()), 3), geo_mean=round(float(np.exp(np.log(q).mean())), 3), **pct(q),
                                         share_over_1=round(float((q > 1).mean()), 3), share_over_1_5=round(float((q > 1.5).mean()), 3), share_over_2=round(float((q > 2).mean()), 3), share_over_3=round(float((q > 3).mean()), 3)),
    steps_ratio=dict(mean=round(float(qs.mean()), 3), geo_mean=round(float(np.exp(np.log(qs).mean())), 3), **pct(qs)),
    pooled_frames=round(float(N.sum() / n.sum()), 3),
    native_frames=dict(mean=round(float(N.mean()), 2), **pct(N)), planned_frames=dict(mean=round(float(n.mean()), 2), **pct(n)),
    # n_k ~ scale * 24 * A_k: split the geometric mean of N/n into the plan's length scale and native over the weight's frames
    geo_one_over_scale=round(float(np.exp(-np.log(scale).mean())), 3), geo_native_over_weight_frames=round(float(np.exp(np.log(N / (24 * A)).mean())), 3),
    plan_scale=dict(mean=round(float(np.mean([r["plan"]["scale"] for r in full])), 4), **pct([r["plan"]["scale"] for r in full])),
    short_planned_core_share=round(float((n < 8).mean()), 3))
gaps = np.array([g for r in full for g in r["plan"]["gaps"]], float)
frames = np.array([r["plan"]["frames"] for r in full], float)
out["plan"] = dict(join_frame_share=round(float(gaps.sum() / frames.sum()), 4), gap_frames=dict(mean=round(float(gaps.mean()), 2), **pct(gaps)),
                   predicted_over_true_pooled=round(float(frames.sum() / np.sum([r["ref_frames"] for r in full])), 4),
                   chord_pooled=dict(**pct([max(x for x in c if x is not None) for r in full for c in r["chords"] if any(x is not None for x in c)])))

# ---- variants ------------------------------------------------------------------------------------------------------------
names = list(full[0]["variants"])
ref_frames = np.array([r["ref_frames"] for r in full], float)
pred_frames = np.array([r["plan"]["frames"] for r in full], float)


def variant_fn(name, rate, side):
    v = np.array([sp(side_pair(r["variants"][name][rate], side)) for r in full])
    real = np.array([sp(side_pair(r["real"][rate], side)) for r in full])
    fr = np.array([r["variants"][name]["frames"] for r in full], float)
    def fn(w):
        m = lambda x: np.nansum(x * w) / np.sum(w * np.isfinite(x))    # noqa: E731
        return dict(ratio=m(v) / m(real), absolute=m(v), seconds_over_reference=np.sum(fr * w) / np.sum(ref_frames * w),
                    over_official_length=np.sum(fr * w) / np.sum(pred_frames * w))
    return fn


out["variants"] = {}
for name in names:
    out["variants"][name] = {}
    for rate in ("raw", "3hz"):
        for side in SIDES3:
            res = boot(variant_fn(name, rate, side), len(full)) if (rate, side) == ("raw", "pooled") else {
                k: dict(point=round(float(x), 4)) for k, x in variant_fn(name, rate, side)(np.ones(len(full))).items()}
            lo, hi = SPAN[rate][side]
            res["inside_span"] = bool(lo <= res["absolute"]["point"] <= hi)
            out["variants"][name][f"{rate}|{side}"] = res
    out["variants"][name]["passes_of_six"] = sum(out["variants"][name][f"{r}|{s}"]["inside_span"] for r in ("raw", "3hz") for s in SIDES3)

json.dump(out, open(sys.argv[2], "x"), indent=1)
print(json.dumps(out["checks"]), json.dumps(out["headline"]))
