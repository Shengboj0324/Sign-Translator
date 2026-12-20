import os, json, glob, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
W = os.environ.get("W3_DIR", "/private/tmp/claude-501/s/211360666117/scratchpad/w3/")  # local scratch; never R2
rows = [json.loads(l) for f in sorted(glob.glob(W + "out/rows/*.jsonl")) for l in open(f)]
sign = "1p2RAtkTCxY_3-11-rgb_front"
fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
b = np.load(W + f"out/bends_{sign}_Right.npz")
for ax, (j, name) in zip(axes, ((3, "Index MCP"), (4, "Index PIP"), (0, "Thumb CMC"))):
    for k, lab, c in (("tv", "two-view", "#1f77b4"), ("mono", "monocular", "#999999"), ("sa", "SignAvatars", "#d62728")):
        ax.plot(np.degrees(b[k][:, j]), label=lab, color=c, lw=1.2 if k != "mono" else .8)
    ax.set_ylabel(name + " bend (deg)")
axes[0].legend(loc="upper right", fontsize=8); axes[-1].set_xlabel("frame (24 fps)")
fig.suptitle(f"D20 {sign}, right hand"); fig.tight_layout(); fig.savefig(W + "out/plot_timeseries.png", dpi=110)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
for i, m in enumerate(("r", "mad_deg")):
    for p, lab, c in (("sa_tv", "SignAvatars vs two-view", "#d62728"), ("mono_tv", "monocular vs two-view", "#999999")):
        v = [r["measures"][s][p][m] for r in rows for s in ("Left", "Right") if r["measures"][s][p] and r["measures"][s][p][m] is not None]
        ax[i].hist(v, bins=40, alpha=.55, label=lab, color=c)
    ax[i].set_xlabel({"r": "per-clip finger-bend correlation over time", "mad_deg": "per-clip mean |bend difference| (deg)"}[m])
ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(W + "out/plot_agreement.png", dpi=110)
print("ok")
