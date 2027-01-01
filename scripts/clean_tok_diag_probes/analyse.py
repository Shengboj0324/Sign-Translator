"""Analysis of the clean_tok_diag outputs (report only)."""
import json, sys, os
import numpy as np

D = sys.argv[1]
GROUPS = ["words-asllvd", "words-rit", "d20", "tr-asllvd", "tr-rit", "tr-plan", "tr-h2s", "tr-yt"]
CH = ("face", "blink", "head_rotation", "left_hand", "right_hand", "body")
EXPLODE = {"face": 2.5, "blink": 2.5}          # a single-frame unit-space error no honest reconstruction can reach (both channels span about 2 units)
out = {}
data = {g: json.load(open(f"{D}/{g}.json")) for g in GROUPS if os.path.exists(f"{D}/{g}.json")}


def pooled(rows, ch, idx=0, keep=None):
    s = n = 0.
    for i, r in enumerate(rows):
        if ch in r and (keep is None or keep[i]):
            s += r[ch][idx]; n += r[ch][2]
    return s / n if n else float("nan")


def exploded(rows, ch, thr):
    return [bool(ch in r and r[ch][4] > thr) for r in rows]


read = json.load(open(f"{D}/read.json")) if os.path.exists(f"{D}/read.json") else None
for g, r in data.items():
    res = dict(n=len(r["clips"]))
    e1, e16 = r["errors"], r.get("errors_b16", {})
    res["b16"] = {t: {c: pooled(e16[t], c) for c in CH} for t in e16}
    res["b1"] = {t: {c: pooled(e1[t], c) for c in CH} for t in e1}
    res["b1_floor"] = {t: {c: pooled(e1[t], c, 1) for c in CH} for t in e1}
    pairs = [("Tc", "d2"), ("s8c", "s8"), ("d2c-2k", "d2"), ("s8c-6k", "s8"), ("d2", "s8"), ("Tc", "s8c")]
    res["ratio_b1"] = {f"{a}/{b}": {c: res["b1"][a][c] / res["b1"][b][c] for c in CH}
                       for a, b in pairs if a in e1 and b in e1}
    res["ratio_b1_floor"] = {f"{a}/{b}": {c: res["b1_floor"][a][c] / res["b1_floor"][b][c] for c in CH}
                             for a, b in pairs if a in e1 and b in e1}
    if "Tc" in e16 and "d2" in e16:
        res["ratio_b16"] = {c: res["b16"]["Tc"][c] / res["b16"]["d2"][c] for c in CH}
    # explosions: clips with a single face or blink frame error above the threshold
    res["explosions"] = {}
    for mode, E in (("b1", e1), ("b16", e16)):
        for t in E:
            flags = [any(f) for f in zip(*[exploded(E[t], c, thr) for c, thr in EXPLODE.items()])]
            res["explosions"][f"{mode}:{t}"] = int(sum(flags))
            if mode == "b16" and t == "Tc":
                keep = [not f for f in flags]
                res["ratio_b16_without_exploded"] = {c: pooled(E["Tc"], c, keep=keep) / pooled(E["d2"], c, keep=keep) for c in CH}
                res["exploded_signs_b16_Tc"] = [cl["sign"] for cl, f in zip(r["clips"], flags) if f]
    # per-clip ratio distribution (b1)
    if "Tc" in e1:
        res["clip_ratio_b1_pct"] = {}
        for c in ("face", "blink", "right_hand"):
            rr = [a[c][0] / b[c][0] for a, b in zip(e1["Tc"], e1["d2"]) if c in a and c in b and b[c][0] > 0]
            res["clip_ratio_b1_pct"][c] = np.percentile(rr, [10, 25, 50, 75, 90]).round(3).tolist()
    # coverage
    cov = {}
    for c in ("face", "blink", "left_hand", "right_hand"):
        v = [cl["stats"][c]["valid"] if cl["stats"][c] else 0. for cl in r["clips"]]
        conf = [cl["stats"][c]["confidence"] for cl in r["clips"] if cl["stats"][c] and cl["stats"][c]["confidence"] is not None]
        obs = [cl["stats"][c]["observed_of_valid"] for cl in r["clips"] if cl["stats"][c] and cl["stats"][c]["observed_of_valid"] is not None]
        cov[c] = dict(valid_mean=float(np.mean(v)), valid_zero=float(np.mean(np.asarray(v) == 0)),
                      confidence=float(np.mean(conf)) if conf else None, observed_of_valid=float(np.mean(obs)) if obs else None)
    res["coverage"] = cov
    # face/blink value statistics pooled over valid frames
    st = {}
    for c in ("face", "blink"):
        rows = [cl["stats"][c] for cl in r["clips"] if cl["stats"][c] and cl["stats"][c].get("n")]
        n = sum(x["n"] for x in rows)
        s1 = np.sum([x["sum"] for x in rows], 0); s2 = np.sum([x["sumsq"] for x in rows], 0)
        mean = s1 / n; sd = np.sqrt(np.maximum(s2 / n - mean ** 2, 0))
        sp = [x["speed"] for x in rows if "speed" in x]
        st[c] = dict(frames=int(n), mean=mean.tolist(), sd=sd.tolist(), speed=float(np.mean(sp)))
    res["values"] = st
    # signal scale (channel_errors' scale: MAD from the clip mean, unit space) from d2's batch-1 rows
    if "d2" in e1:
        res["signal_scale"] = {c: pooled(e1["d2"], c, 3) for c in CH}
    out[g] = res

# canary against the declared read (batch-16)
if read:
    cw = read["channels_words"]
    out["canary"] = {g: {t: {c: (out[g]["b16"][t][c], cw[corp][f"rt_{'clean' if t == 'Tc' else 'd2'}"][c]) for c in CH}
                         for t in ("d2", "Tc")} for g, corp in (("words-asllvd", "asllvd-text-v1"), ("words-rit", "rit-text-r6"))
                     if g in out}
    if "d20" in out:
        ch = read["channels"]
        out["canary"]["d20"] = {t: {c: (out["d20"]["b16"][t][c], ch[f"rt_{'clean' if t == 'Tc' else 'd2'}"][c]) for c in CH}
                                for t in ("d2", "Tc")}

# distribution: standardised mean difference of the eval words' face / blink against each training source
ref = {g: out[g]["values"] for g in out if g.startswith("tr-")}
for g in ("words-asllvd", "words-rit"):
    if g not in out:
        continue
    smd = {}
    for t, v in ref.items():
        row = {}
        for c in ("face", "blink"):
            m1, s1 = np.asarray(out[g]["values"][c]["mean"]), np.asarray(out[g]["values"][c]["sd"])
            m2, s2 = np.asarray(v[c]["mean"]), np.asarray(v[c]["sd"])
            d = np.abs(m1 - m2) / np.sqrt((s1 ** 2 + s2 ** 2) / 2 + 1e-12)
            row[c] = dict(mean_abs_smd=float(d.mean()), max_smd=float(d.max()), dims_over_0_5=int((d > .5).sum()))
        smd[t] = row
    out[g]["smd_vs_train"] = smd
json.dump(out, open(f"{D}/analysis.json", "w"), indent=1, default=float)


def f(x):
    return "nan" if x != x else f"{x:.3f}"


for g, res in out.items():
    if g == "canary":
        continue
    print(f"== {g} n={res['n']}")
    for k in ("ratio_b16", "ratio_b16_without_exploded"):
        if k in res:
            print(f"  {k}: " + ", ".join(f"{c} {f(v)}" for c, v in res[k].items()))
    for p, v in res["ratio_b1"].items():
        print(f"  b1 {p}: " + ", ".join(f"{c} {f(x)}" for c, x in v.items()))
    for p, v in res["ratio_b1_floor"].items():
        if p == "Tc/d2":
            print(f"  b1-floor {p}: " + ", ".join(f"{c} {f(x)}" for c, x in v.items()))
    print("  explosions", res["explosions"])
    if "clip_ratio_b1_pct" in res:
        print("  per-clip b1 Tc/d2 pct", res["clip_ratio_b1_pct"])
    print("  coverage", {c: {k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()} for c, v in res["coverage"].items()})
    print("  values", {c: dict(frames=v["frames"], mean_of_means=round(float(np.mean(v["mean"])), 4), mean_sd=round(float(np.mean(v["sd"])), 4), speed=round(v["speed"], 5)) for c, v in res["values"].items()})
    if "signal_scale" in res:
        print("  signal scale", {c: round(v, 4) for c, v in res["signal_scale"].items()})
    if "smd_vs_train" in res:
        for t, v in res["smd_vs_train"].items():
            print(f"  smd vs {t}:", {c: {k: round(x, 3) for k, x in d.items()} for c, d in v.items()})
if "canary" in out:
    print("canary", json.dumps(out["canary"], default=lambda x: round(x, 6))[:3000])
