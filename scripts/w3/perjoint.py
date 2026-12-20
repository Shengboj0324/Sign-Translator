import os, json, glob, numpy as np
W = os.environ.get("W3_DIR", "/private/tmp/claude-501/s/211360666117/scratchpad/w3/")  # local scratch; never R2
J = [f"{f}{k}" for f in ("Thumb", "Index", "Middle", "Ring", "Pinky") for k in (1, 2, 3)]
signs = sorted({f.split("bends_")[1].rsplit("_", 1)[0] for f in glob.glob(W + "out/bends_*_Left.npz")})
r = {p: [[] for _ in J] for p in ("sa_tv", "mono_tv")}; sd = {k: [[] for _ in J] for k in ("sa", "mono", "tv")}
for s in signs:
    for side in ("Left", "Right"):
        b = np.load(W + f"out/bends_{s}_{side}.npz")
        for j in range(15):
            for k in sd:
                x = b[k][:, j]; x = x[np.isfinite(x)]
                if len(x) > 12: sd[k][j].append(np.degrees(x.std()))
            for p, (a, c) in (("sa_tv", ("sa", "tv")), ("mono_tv", ("mono", "tv"))):
                x, y = b[a][:, j], b[c][:, j]; ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() > 12 and x[ok].std() > 1e-9 and y[ok].std() > 1e-9: r[p][j].append(np.corrcoef(x[ok], y[ok])[0, 1])
out = {J[j]: dict(r_sa_tv=round(float(np.mean(r["sa_tv"][j])), 3), r_mono_tv=round(float(np.mean(r["mono_tv"][j])), 3),
                  sd_sa=round(float(np.median(sd["sa"][j])), 1), sd_mono=round(float(np.median(sd["mono"][j])), 1), sd_tv=round(float(np.median(sd["tv"][j])), 1)) for j in range(15)}
json.dump(out, open(W + "out/perjoint.json", "w"), indent=1)
for k, v in out.items(): print(k, v)
