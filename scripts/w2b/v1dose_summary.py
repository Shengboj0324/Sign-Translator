# W2(b), report only: v1's likelihood response over more cutoffs (run_v1dose.sh; known before the rule draft, disclosed there).
# Paired per sentence against the raw form: over its blank (blank unchanged by a finger filter) and clip-specific (own minus
# deranged); sentence bootstrap 2,000, seed 0. Writes data/v1dose.json.
import json, glob
import numpy as np

D = "/private/tmp/claude-501/s/211360666117/scratchpad/w2b/data/"
base, dose = {}, {}
for f in glob.glob(D + "v1/part_*.json"):
    base.update(json.load(open(f))["rows"])
for f in glob.glob(D + "v1/dose_*.json"):
    dose.update(json.load(open(f))["rows"])
rng = np.random.default_rng(0)


def b(x):
    x = np.array(x)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)])
    return round(float(x.mean()), 4), [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


ks = sorted(base, key=int)
out = {}
for p in ("gen", "mono"):
    for F in ("w", "b2", "w25", "b3", "w35", "b4", "e", "b6"):
        src = base if F in ("w", "e") else dose
        own = [src[k][f"{p}_{F}"][0] - base[k][f"{p}_raw"][0] for k in ks]
        cs = [(src[k][f"{p}_{F}"][0] - src[k][f"{p}_{F}"][1]) - (base[k][f"{p}_raw"][0] - base[k][f"{p}_raw"][1]) for k in ks]
        out[f"{p}_{F}"] = dict(minus_blank=b(own), clip_specific=b(cs))
        print(p, F, "over-blank", b(own), "clip-specific", b(cs))
json.dump(out, open(D + "v1dose.json", "w"), indent=1)
