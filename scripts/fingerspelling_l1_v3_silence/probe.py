"""Part of the L1 v3 silence diagnosis (reports/fingerspelling_l1_v3_silence_diagnosis.md); paths point at the scratch work dir of 2026-12-27."""
"""Landmark-only probe (no v3 reading): can a linear classifier trained to separate TRAINING positives from TRAINING
negatives (v3's own training material) tell the eval sets apart? Per-frame v2 features; plus hand size in pixels."""
import sys, json, io
sys.path.insert(0, '.'); sys.path.insert(0, 'scripts')
import numpy as np, torch
import fingerspelling_l1 as L1, fingerspelling_l1_v3 as V3
from signtranslator.data_engineering import fingerspelling_features as FF, fsboard as FSB

store = L1.r2_store(); sets = V3.sets_manifest(); rng = np.random.default_rng(0)
sl = FF.feature_slices_v2(21)


def frames_of(pose, left, right, w, h, times, cap=60):
    pose, left, right = (np.asarray(a, dtype=np.float32) for a in (pose, left, right))
    fps = float(1 / np.median(np.diff(times))) if times is not None and len(times) > 1 else 30.
    c = FF.canonical_v2(pose, left, right, w, h)
    x, _ = FF.features_v2(pose, left, right, w, h, fps, times=times, lowpass_hz=12.0)
    p = x[:, sl["present"]][:, 0] > 0
    x = x[p]
    if len(x) > cap:
        x = x[rng.choice(len(x), cap, replace=False)]
    return x, c["hand_scale"]


def shard_clips(payloads, limit, kinds=None):
    out = []
    for b in payloads:
        sh = FSB.CachedShard.from_bytes(b)
        for i, rec in enumerate(sh.index["clips"]):
            if kinds and rec["video_name"].split(":")[-2] not in kinds:
                continue
            _, pose, left, right = sh.clip(i)
            out.append((pose, left, right, rec["width"], rec["height"], sh.times(i)))
            if len(out) >= limit:
                return out
    return out


def hol(keys, limit):
    out = []
    for k in keys[:limit]:
        z = np.load(io.BytesIO(store.get(k)))
        pose, left, right = FF.from_holistic_array(z["holistic"].astype(np.float32))
        w, h = (int(v) for v in z["size"])
        out.append((pose, left, right, w, h, np.asarray(z["times"], dtype=np.float64)))
    return out


comp = sorted(k for k in store.list("acquisition/2026-10-17-v1/asl-fingerspelling-2023-v1/cache-v1/aslfs2023/train/") if k.endswith(".npz"))
g0 = sorted(k for k in store.list("acquisition/2026-10-17-v1/derived/fsboard-v1-g0video-holistic-v1/") if k.endswith(".npz"))
src = {
    "TRAIN_pos_competition": shard_clips([store.get(k) for k in comp[4:7]], 600),
    "TRAIN_neg_aslc": shard_clips(V3.load_set(store, "aslc_train/swap", sets)[10:14], 500, kinds=("whole",)),
    "TRAIN_neg_h2s": shard_clips(V3.load_set(store, "h2s_train_c02/swap", sets)[4:7], 300),
    "g0_fsboard_clean": hol(g0, 150),
    "gx": shard_clips([store.get(sets["gx"]["key"])], 93),
    "fleurs": shard_clips([store.get("acquisition/2026-10-17-v1/fleurs-asl-v1/derived/fingerspelling-gate-v1/sentences.npz")], 300),
    "g5": shard_clips([store.get(L1.G5_KEY)], 400),
    "flores2m": shard_clips([store.get(sets["flores2m"]["key"])], 224),
    "aslc_gate_clean": shard_clips(V3.load_set(store, "aslc_gate/clean", sets)[:3], 300, kinds=("whole",)),
}
import glob as _g
src["avatar_renders_authored_v3"] = []
for f in sorted(_g.glob("/private/tmp/claude-501/s/211360666117/scratchpad/l1/diag/renders/hol/*.npz")):
    z = np.load(f); pose, left, right = FF.from_holistic_array(z["holistic"].astype(np.float32))
    w, h = (int(v) for v in z["size"]); src["avatar_renders_authored_v3"].append((pose, left, right, w, h, np.asarray(z["times"], dtype=np.float64)))
for var in ("S30", "S15", "S07", "P15"):
    out = []
    for f in sorted(_g.glob(f"/private/tmp/claude-501/s/211360666117/scratchpad/l1/diag/v03ad/hol/{var}__*.npz")):
        z = np.load(f); pose, left, right = FF.from_holistic_array(z["holistic"].astype(np.float32))
        w, h = (int(v) for v in z["size"]); out.append((pose, left, right, w, h, np.asarray(z["times"], dtype=np.float64)))
    src[f"TRAINPERSON_03ad_{var}"] = out
feats, scales = {}, {}
for name, clips in src.items():
    xs, ss = [], []
    for c in clips:
        x, s = frames_of(*c)
        if len(x):
            xs.append(x); ss.append(s)
    feats[name] = np.concatenate(xs); scales[name] = np.array(ss)
    print(name, feats[name].shape, "hand centroid size px median", round(float(np.median(scales[name])), 1), flush=True)


def fit(cols, label):
    X = np.concatenate([feats["TRAIN_pos_competition"][:, cols], feats["TRAIN_neg_aslc"][:, cols], feats["TRAIN_neg_h2s"][:, cols]])
    y = np.concatenate([np.zeros(len(feats["TRAIN_pos_competition"])), np.ones(len(feats["TRAIN_neg_aslc"]) + len(feats["TRAIN_neg_h2s"]))])
    wts = np.where(y == 0, 0.5 / (y == 0).mean(), 0.5 / (y == 1).mean())
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32); wt = torch.tensor(wts, dtype=torch.float32)
    lin = torch.nn.Linear(Xt.shape[1], 1); opt = torch.optim.Adam(lin.parameters(), lr=0.05)
    idx = rng.permutation(len(X)); tr, te = idx[: int(0.8 * len(X))], idx[int(0.8 * len(X)):]
    for _ in range(300):
        opt.zero_grad()
        l = (torch.nn.functional.binary_cross_entropy_with_logits(lin(Xt[tr])[:, 0], yt[tr], reduction="none") * wt[tr]).mean()
        l.backward(); opt.step()
    with torch.no_grad():
        acc = float(((lin(Xt[te])[:, 0] > 0).float() == yt[te]).float().mean())
        out = {n: float(torch.sigmoid(lin(torch.tensor((f[:, cols] - mu) / sd, dtype=torch.float32))[:, 0]).mean()) for n, f in feats.items()}
    return dict(probe=label, heldout_frame_accuracy_pos_vs_neg=acc, mean_negative_probability=out)


res = dict(hand_centroid_px_median={k: float(np.median(v)) for k, v in scales.items()},
           probes=[fit(np.r_[sl["hand"]], "hand shape only (42)"), fit(np.r_[sl["wrist"]], "wrist position only (2)"),
                   fit(np.r_[sl["hand_velocity"], sl["wrist_velocity"]], "velocities only (44)"),
                   fit(np.arange(feats["gx"].shape[1]), "all features (89)")])
for p in res["probes"]:
    print(json.dumps(p), flush=True)
json.dump(res, open(sys.argv[1], "w"), indent=1)
