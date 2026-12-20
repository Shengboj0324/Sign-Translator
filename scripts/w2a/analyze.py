# W2(a) step 3: agreement of the two single-camera estimates (front, side) of D20, against mismatched-clip and
# time-shifted nulls; bootstrap by clip (seed 0). Reads feat/*.npz and data/feat_rows/*.jsonl; writes data/analysis.json.
import sys, os, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np
from scipy.signal import csd, welch

FPS = 24.
FILTERS = ("raw", "6hz", "3hz")
JOINTS = tuple(f"{f}{k}" for f in ("Thumb", "Index", "Middle", "Ring", "Pinky") for k in (1, 2, 3))
FEATS = JOINTS + ("spread_index_middle", "spread_middle_ring", "spread_ring_pinky")
MIN_COMMON = 24          # frames valid in both views (1 s) for a clip-hand to count
SHIFTS = (24, 48)        # time-shifted nulls: 1 s and 2 s, both directions
SWAP_MARGIN = .05        # image heights: see swap_flags
NPERSEG, NOVERLAP = 48, 24
BOOT, SEED = 2000, 0

def load():
    off = json.load(open(W2 + "data/offsets.json"))["per_clip"]
    if "--lag-source" in sys.argv and sys.argv[sys.argv.index("--lag-source") + 1] == "two_view":
        tv = json.load(open(W2 + "data/tv_lags.json"))
        off = {k: dict(accepted=tv.get(k[:-len("-rgb_front")], {}).get("lag_frames") is not None,
                       video_lag_frac=float(tv.get(k[:-len("-rgb_front")], {}).get("lag_frames") or 0)) for k in off}
    rows = {}
    for f in sorted(glob.glob(W2 + "data/feat_rows/*.jsonl")):
        for l in open(f):
            r = json.loads(l); rows[r["sign"]] = r
    clips = []
    for sign in sorted(rows):
        p = W2 + f"feat/{sign}.npz"
        if not os.path.exists(p):
            continue
        z = dict(np.load(p, allow_pickle=False))
        o = off[sign]
        T = len(z["front_Left_bend_raw"])
        native = len(z["front_times"])
        fps = (native - 1) / (z["front_times"][-1] - z["front_times"][0]) if native > 1 else FPS
        rows[sign]["native_fps"] = float(fps)
        if o.get("accepted"):
            lag24 = o["video_lag_frac"] * FPS / fps          # offsets are in native frames; features are on the 24 fps grid
            z["lag"] = int(round(lag24)); z["delta"] = float(lag24 - round(lag24))
        else:
            z["lag"] = None; z["delta"] = None
        # image-vertical wrists (pose 15, 16) of both views on the 24 fps grid, for the left/right swap check
        for view, name in (("front", sign), ("side", sign.replace("-rgb_front", "-rgb_side"))):
            raw = np.load(W2 + f"data/raw/{view}/{name}.npz")
            y = np.where(raw["pose_found"][:, None], raw["pose_image"][:, [15, 16], 1].astype(float), np.nan)
            t = raw["times"]
            grid = t[0] + np.arange(T) / FPS
            z[f"{view}_wrist_img_y"] = y[np.clip(np.searchsorted(t, grid - 1e-6), 0, len(t) - 1)]
        clips.append((sign, rows[sign], z))
    return clips

def swap_flags(fy, sy):
    """(n,) True where the aligned side frame orders the wrists vertically opposite to the front frame, both by more than
    SWAP_MARGIN of the image height: a left/right swap of the side's pose (hands are assigned to pose wrists)."""
    df, ds = fy[:, 0] - fy[:, 1], sy[:, 0] - sy[:, 1]
    return np.nan_to_num((np.sign(df) != np.sign(ds)) & (np.abs(df) > SWAP_MARGIN) & (np.abs(ds) > SWAP_MARGIN), nan=0).astype(bool)

def near_hand(z):
    """0 if the anatomical left is nearer the side camera (smaller MediaPipe z), else 1; from the side view's shoulders."""
    d = z["side_shoulder_z"][:, 0] - z["side_shoulder_z"][:, 1]
    return (0 if np.nanmedian(d) < 0 else 1), float(np.nanmedian(d))

def seg(a, b, shift):
    """Front a and side b (time first) cut to their common length, b shifted by `shift` frames later."""
    L = min(len(a), len(b))
    a, b = a[:L], b[:L]
    if abs(shift) >= L:
        return a[:0], b[:0]
    if shift > 0:
        return a[:L - shift], b[shift:]
    if shift < 0:
        return a[-shift:], b[:L + shift]
    return a, b

def level_stats(x, y):
    """x, y (n, J) with NaN = invalid; per column: n, Sxx, Syy, Sxy (centred within the clip), sum (x-y)^2 centred, n*mean(x-y), sum x, sum y."""
    J = x.shape[1]; out = np.zeros((J, 8))
    for j in range(J):
        m = np.isfinite(x[:, j]) & np.isfinite(y[:, j])
        n = int(m.sum())
        if n < MIN_COMMON:
            continue
        a, b = x[m, j].astype(float), y[m, j].astype(float)
        da, db = a - a.mean(), b - b.mean()
        out[j] = (n, (da * da).sum(), (db * db).sum(), (da * db).sum(), ((da - db) ** 2).sum(), (a - b).mean() * n, a.sum(), b.sum())
    return out

def vec_stats(x, y):
    """x, y (n, J, 3) rotation-vector steps; per joint: n, sum|x|^2, sum|y|^2, sum x.y (uncentred: power)."""
    J = x.shape[1]; out = np.zeros((J, 4))
    m = np.isfinite(x).all(-1) & np.isfinite(y).all(-1)
    for j in range(J):
        k = m[:, j]
        n = int(k.sum())
        if n < MIN_COMMON:
            continue
        a, b = x[k, j].astype(float), y[k, j].astype(float)
        out[j] = (n, (a * a).sum(), (b * b).sum(), (a * b).sum())
    return out

def spec_stats(x, y, delta=0.):
    """Welch auto- and cross-spectra of x, y (n, J) over runs of frames valid in both of >= NPERSEG; per joint and frequency:
    windows-weighted sums of Pxx, Pyy, Re Pxy after removing the residual sub-frame delay, the window count, and Re Pxy uncorrected."""
    J = x.shape[1]; F = NPERSEG // 2 + 1
    out = np.zeros((J, 5, F))
    freqs = np.arange(F) * FPS / NPERSEG
    rot = np.exp(2j * np.pi * freqs * delta / FPS)     # the side still lags by delta frames after the integer shift
    for j in range(J):
        m = np.isfinite(x[:, j]) & np.isfinite(y[:, j])
        k = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
        for a0, b0 in zip(k[::2], k[1::2]):
            if b0 - a0 < NPERSEG:
                continue
            a, b = x[a0:b0, j].astype(float), y[a0:b0, j].astype(float)
            nw = (b0 - a0 - NPERSEG) // (NPERSEG - NOVERLAP) + 1
            kw = dict(fs=FPS, nperseg=NPERSEG, noverlap=NOVERLAP, detrend="linear", window="hann")
            _, pxx = welch(a, **kw); _, pyy = welch(b, **kw); _, pxy = csd(a, b, **kw)
            out[j, 0] += nw * pxx; out[j, 1] += nw * pyy; out[j, 2] += nw * (pxy * rot).real; out[j, 3] += nw; out[j, 4] += nw * pxy.real
    return out

def arr(z, view, side, key):
    return z[f"{view}_{side}_{key}"].astype(float)

def pair_stats(zi, zj, shift, flag=True, delta=0., spectral=False):
    """All statistics for front of clip i against side of clip j (j == i for matched and shifted), side moved `shift` frames.
    flag: drop aligned frames where the side's pose has swapped left and right (swap_flags)."""
    out = {}
    fy, sy = seg(zi["front_wrist_img_y"], zj["side_wrist_img_y"], shift)
    bad = swap_flags(fy, sy) if flag else np.zeros(len(fy), bool)
    out["swap_frames"] = np.array([[bad.sum(), len(bad)]] * 1, float)
    for h, side in enumerate(("Left", "Right")):
        for F in FILTERS:
            fx = np.concatenate([arr(zi, "front", side, f"bend_{F}"), arr(zi, "front", side, f"spread_{F}")], 1)
            sy_ = np.concatenate([arr(zj, "side", side, f"bend_{F}"), arr(zj, "side", side, f"spread_{F}")], 1)
            a, b = seg(fx, sy_, shift)
            a, b = a.copy(), b.copy(); a[bad] = np.nan; b[bad] = np.nan
            out[("level", F, h)] = level_stats(a, b)
            ra, rb = np.diff(a[:, :15], axis=0) * FPS, np.diff(b[:, :15], axis=0) * FPS
            out[("rate", F, h)] = level_stats(ra, rb)
            a3, b3 = seg(arr(zi, "front", side, f"step_{F}"), arr(zj, "side", side, f"step_{F}"), shift)
            a3, b3 = a3.copy(), b3.copy()
            sb = bad[:-1] | bad[1:] if len(bad) > 1 else bad[:0]
            sb = sb[:len(a3)]
            a3[sb] = np.nan; b3[sb] = np.nan
            out[("vec", F, h)] = vec_stats(a3, b3)
            out[("speed", F, h)] = level_stats(np.linalg.norm(a3, axis=-1) * FPS, np.linalg.norm(b3, axis=-1) * FPS)
            if spectral and F == "raw":
                out[("spec", F, h)] = spec_stats(a, b, delta)
    return out

def main():
    allclips = load()
    clips = [c for c in allclips if c[2]["lag"] is not None and len(c[2]["front_Left_bend_raw"]) >= MIN_COMMON + 1]
    N = len(clips)
    print("clips", len(allclips), "aligned and long enough", N, flush=True)
    T = [len(z["front_Left_bend_raw"]) for _, _, z in clips]
    use_flags = "--no-swap-mask" not in sys.argv
    order = np.argsort(T, kind="stable")
    partner = np.empty(N, int)
    for k, i in enumerate(order):
        partner[i] = order[(k + 1) % N]
    kinds = {"matched": [], "lag0": [], "mismatched": []} | {f"shift{s:+d}": [] for s in SHIFTS for s in (s, -s)}
    for i in range(N):
        zi = clips[i][2]; lag = zi["lag"]
        kinds["matched"].append(pair_stats(zi, zi, lag, use_flags, zi["delta"], spectral=True))
        kinds["lag0"].append(pair_stats(zi, zi, 0, False))
        j = partner[i]
        kinds["mismatched"].append(pair_stats(zi, clips[j][2], 0, False, 0., spectral=True))
        for s in SHIFTS:
            for sh in (s, -s):
                kinds[f"shift{sh:+d}"].append(pair_stats(zi, zi, lag + sh, use_flags))
        if i % 50 == 0:
            print(i, flush=True)
    keys = [k for k in kinds["matched"][0].keys() if k != "swap_frames"]
    arrays = {kind: {k: np.stack([p[k] for p in kinds[kind]]) for k in (kk for kk in keys if all(kk in p for p in kinds[kind]))} for kind in kinds}
    meta = dict(signs=[c[0] for c in clips], signer=[c[1]["signer"] for c in clips], frames=T,
                dominant=[c[1]["dominant_front"] for c in clips], near=[near_hand(c[2]) for c in clips],
                swap_frames=[int(p["swap_frames"][0, 0]) for p in kinds["matched"]], partner=partner.tolist(), use_swap_mask=use_flags,
                lag=[c[2]["lag"] for c in clips], delta=[c[2]["delta"] for c in clips], excluded=sorted({c[0] for c in allclips} - {c[0] for c in clips}),
                speed_rows={c[0]: {k: c[1].get(k) for k in ("front_Left", "front_Right", "side_Left", "side_Right")} for c in clips},
                pose_found={c[0]: [float(c[2]["front_pose_found"].mean()), float(c[2]["side_pose_found"].mean())] for c in clips},
                whole_valid={c[0]: {f"{v}_{s}": float(c[2][f"{v}_{s}_whole"].mean()) for v in ("front", "side") for s in ("Left", "Right")} for c in clips},
                both_valid={c[0]: {s: float((c[2][f"front_{s}_whole"] & c[2][f"side_{s}_whole"]).mean()) for s in ("Left", "Right")} for c in clips})
    tag = ("" if use_flags else "_noswapmask") + ("_tvlag" if "--lag-source" in sys.argv else "")
    np.savez_compressed(W2 + f"data/stats{tag}.npz", **{f"{kind}|{k[0]}|{k[1]}|{k[2]}": v for kind, d in arrays.items() for k, v in d.items()})
    json.dump(meta, open(W2 + f"data/stats_meta{tag}.json", "w"))
    print("saved", flush=True)

if __name__ == "__main__":
    main()
