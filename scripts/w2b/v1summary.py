# W2(b): summary of the local v1 likelihood read (v1local.py parts): per form mean own per-token log-likelihood, margin over its
# own blank, own minus deranged; paired filtered minus raw with a sentence bootstrap (2,000, seed 0); anchors against stored reads.
import json, glob
import numpy as np

D = "/private/tmp/claude-501/s/211360666117/scratchpad/w2b/data/"
rows = {}
for f in sorted(glob.glob(D + "v1/part_*.json")):
    rows.update(json.load(open(f))["rows"])
rows = [rows[k] for k in sorted(rows, key=int)]
rng = np.random.default_rng(0)


def boot(x, B=2000):
    x = np.asarray(x, float)
    n = len(x)
    m = np.array([x[rng.integers(0, n, n)].mean() for _ in range(B)])
    return dict(est=round(float(x.mean()), 4), ci95=[round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)],
                one_sided_lower_0_025_over_2=round(float(np.percentile(m, 1.25)), 4), n=n)


out = dict(anchor={}, forms={}, paired={})
g = [r for r in rows if r.get("stored_gen_own") is not None]
out["anchor"]["gen_raw_vs_stored_a10_max_abs"] = float(max(abs(r["gen_raw"][0] - r["stored_gen_own"]) for r in g))
out["anchor"]["gen_n"] = len(g)
m = [r for r in rows if "mono_raw" in r and r.get("stored_mono_nll") is not None]
out["anchor"]["mono_raw_vs_stored_w3_max_abs"] = float(max(abs(-r["mono_raw"][0] - r["stored_mono_nll"]) for r in m))
out["anchor"]["mono_n"] = len(m)
for prefix in ("gen", "mono"):
    have = [r for r in rows if f"{prefix}_raw" in r]
    for F in ("raw", "w", "e"):
        f = f"{prefix}_{F}"
        out["forms"][f] = dict(own=boot([r[f][0] for r in have]), minus_blank=boot([r[f][0] - r[f"{prefix}_blank"][0] for r in have]),
                               own_minus_deranged=boot([r[f][0] - r[f][1] for r in have]))
        if F != "raw":
            out["paired"][f"{f}_minus_{prefix}_raw"] = dict(
                own=boot([r[f][0] - r[f"{prefix}_raw"][0] for r in have]),
                clip_specific=boot([(r[f][0] - r[f][1]) - (r[f"{prefix}_raw"][0] - r[f"{prefix}_raw"][1]) for r in have]))
json.dump(out, open(D + "v1summary.json", "w"), indent=1)
print(json.dumps(out, indent=1))
