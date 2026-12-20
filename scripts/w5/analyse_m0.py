import glob, json, hashlib, sys
import numpy as np
FPS=24.; BOOT, SEED = 2000, 0
SPAN = {"raw": dict(pooled=(.859, 1.546), left=(.910, 1.615), right=(.796, 1.608)), "3hz": dict(pooled=(.728, 1.364), left=(.772, 1.399), right=(.670, 1.289))}
files = sorted(glob.glob("out/m0_*.json"), key=lambda f: int(f.split("_")[-1].split(".")[0]))
rows = []
for f in files: rows += json.load(open(f))["rows"]
assert [r["clip"] for r in rows] == list(range(500))
full = [r for r in rows if not r.get("empty")]
def sp(p): return p[0]*FPS/p[1] if p[1] else np.nan
def sidep(d, s): return [d["left"][0]+d["right"][0], d["left"][1]+d["right"][1]] if s=="pooled" else d[s]
ref = np.array([r["ref_frames"] for r in full], float); pred = np.array([r["plan"]["frames"] if "plan" in r else r["check"]["rebuilt_frames"] for r in full], float)
out = dict(checks=dict(speed_max_abs_diff=max(abs(r["check"]["stored_speed"]-r["check"]["rebuilt_speed"]) for r in full)))
N = np.array([w["native_frames"] for r in full for w in r["m0_words"]], float); n = np.array([w["planned_frames"] for r in full for w in r["m0_words"]], float)
A = np.array([w["weight"] for r in full for w in r["m0_words"]], float)
q = N/n
out["m0_squeeze"] = dict(mean=round(float(q.mean()),3), geo=round(float(np.exp(np.log(q).mean())),3), median=round(float(np.median(q)),3), steps_mean=round(float(((N-1)/np.maximum(n-1,1)).mean()),3), native_mean=round(float(N.mean()),2), geo_native_over_weight=round(float(np.exp(np.log(N/(24*A)).mean())),3), weight_frames_mean=round(float((24*A).mean()),2))
rng = np.random.default_rng(SEED); W = [np.bincount(rng.integers(0, len(full), len(full)), minlength=len(full)).astype(float) for _ in range(BOOT)]
out["variants"] = {}
for name in full[0]["variants"]:
    fr = np.array([r["variants"][name]["frames"] for r in full], float)
    res = {}
    for rate in ("raw", "3hz"):
        for s in ("pooled", "left", "right"):
            v = np.array([sp(sidep(r["variants"][name][rate], s)) for r in full]); re = np.array([sp(sidep(r["real"][rate], s)) for r in full])
            m = lambda x, w: np.nansum(x*w)/np.sum(w*np.isfinite(x))
            pt = m(v, np.ones(len(v)))/m(re, np.ones(len(v)))
            d = dict(ratio=round(float(pt),4), absolute=round(float(m(v, np.ones(len(v)))),4))
            if (rate, s) == ("raw", "pooled"):
                b = [m(v, w)/m(re, w) for w in W]; d["ratio_ci95"] = [round(float(np.percentile(b, 2.5)),4), round(float(np.percentile(b, 97.5)),4)]
            lo, hi = SPAN[rate][s]; d["inside_span"] = bool(lo <= d["absolute"] <= hi)
            res[f"{rate}|{s}"] = d
    res["passes_of_six"] = sum(res[k]["inside_span"] for k in res)
    res["seconds_over_reference"] = round(float(fr.sum()/ref.sum()),4); res["over_official_length"] = round(float(fr.sum()/pred.sum()),4)
    out["variants"][name] = res
json.dump(out, open("out/analysis_m0.json", "x"), indent=1)
print(json.dumps(out["checks"]), json.dumps(out["m0_squeeze"]))
for k, v in out["variants"].items(): print(k, v["raw|pooled"], v["raw|left"]["ratio"], v["raw|right"]["ratio"], v["3hz|pooled"]["ratio"], v["passes_of_six"], v["seconds_over_reference"], v["over_official_length"])
