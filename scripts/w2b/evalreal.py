# W2(b) step 2: the candidate finger filters on REAL single-camera D20 (How2Sign train c01/c03/c05; never c00, test or C20),
# with the side camera as an independent witness (W2(a)'s 417 aligned clips, its lags, swap mask and mismatched-clip null).
# Per filter F (applied to each camera's own estimate):
#   confirmed_kept      = shared velocity power(front_F, side_raw) / shared(front_raw, side_raw)   (above the null)
#   unconfirmed_kept    = unshared velocity power of front_F / that of front_raw
#   agreement_velocity  = shared(front_F, side_F) / power(front_F): two-view agreement after filtering both
#   agreement_level_r   = bend-level r(front_F, side_F) minus the mismatched r
#   level_confirmed_kept= shared bend-level covariance(front_F, side_raw) / shared(front_raw, side_raw): handshapes kept
#   dominant speed / 3D-LEX (raw 0.3609, and 3D-LEX through the same filter from capture.json if present)
# Bootstrap: 2,000 clip resamples, seed 0 (W2(a)'s draws). Writes data/evalreal.json.
import os, sys, json, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import filt
from filt import FILTERS, apply, mean_speed, FPS, H
sys.path.insert(0, "/private/tmp/claude-501/s/211360666117/scratchpad/w2a/scripts")
import numpy as np
import analyze as AZ
from features import load_clip, state_of
from evaluate_text_to_motion import at_rate

W2A = "/private/tmp/claude-501/s/211360666117/scratchpad/w2a/"
OUT = "/private/tmp/claude-501/s/211360666117/scratchpad/w2b/data/evalreal.json"
NAMES = tuple(FILTERS)
BOOT, SEED = 2000, 0


def hand_feats(values, mask):
    whole = mask.all(axis=1)
    R = H.matrices(values, mask)
    b = H.bends(R, False); b[~whole] = np.nan
    w = H.log_steps(R); ok = whole[:-1] & whole[1:]; w[~ok] = np.nan
    return b.astype(np.float32), w.astype(np.float32)


def solve(path, sign):
    clip, _ = load_clip(path)
    return at_rate(state_of(clip, sign), FPS)


def main():
    t0 = time.time()
    clips = [c for c in AZ.load() if c[2]["lag"] is not None and len(c[2]["front_Left_bend_raw"]) >= AZ.MIN_COMMON + 1]
    N = len(clips)
    print("clips", N, flush=True)
    feats, speeds = [], []
    for k, (sign, row, z) in enumerate(clips):
        side_name = sign.replace("-rgb_front", "-rgb_side")
        fs = solve(W2A + f"data/raw/front/{sign}.npz", sign)
        ss = solve(W2A + f"data/raw/side/{side_name}.npz", sign)
        per = {}
        sp = {}
        for side in ("Left", "Right"):
            fv, fm = H.hand_channel(fs, side, False)
            sv, sm = H.hand_channel(ss, side, False)
            per[side] = {}
            sp[side] = {}
            for F in NAMES:
                ff, sf = apply(fv, fm, F), apply(sv, sm, F)
                per[side][F] = (hand_feats(ff, fm), hand_feats(sf, sm))
                sp[side][F] = mean_speed(ff, fm)
        # sanity: raw bends equal W2(a)'s stored features
        if k < 5:
            for side in ("Left", "Right"):
                a = per[side]["raw"][0][0]; b = z[f"front_{side}_bend_raw"]
                assert np.allclose(np.nan_to_num(a), np.nan_to_num(b), atol=1e-5), (sign, side)
        feats.append(per)
        speeds.append(dict(sign=sign, dominant=row.get("dominant_front"), speed=sp))
        if k % 50 == 0:
            print(k, f"{time.time() - t0:.0f}s", flush=True)
    order = np.argsort([len(c[2]["front_Left_bend_raw"]) for c in clips], kind="stable")
    partner = np.empty(N, int)
    for k, i in enumerate(order):
        partner[i] = order[(k + 1) % N]

    def pair(i, j, shift, F, side_filter, flag):
        zi, zj = clips[i][2], clips[j][2]
        fy, sy = AZ.seg(zi["front_wrist_img_y"], zj["side_wrist_img_y"], shift)
        bad = AZ.swap_flags(fy, sy) if flag else np.zeros(len(fy), bool)
        lev = np.zeros(8); vec = np.zeros(4)
        for side in ("Left", "Right"):
            (fb, fw), _ = feats[i][side][F]
            _, (sb, sw) = feats[j][side][side_filter]
            a, b = AZ.seg(fb, sb, shift); a, b = a.astype(float).copy(), b.astype(float).copy()
            a[bad] = np.nan; b[bad] = np.nan
            lev += AZ.level_stats(a, b).sum(0)
            a3, b3 = AZ.seg(fw, sw, shift); a3, b3 = a3.astype(float).copy(), b3.astype(float).copy()
            sb_ = (bad[:-1] | bad[1:])[:len(a3)] if len(bad) > 1 else bad[:0]
            a3[sb_] = np.nan; b3[sb_] = np.nan
            vec += AZ.vec_stats(a3, b3).sum(0)
        return lev, vec

    S = {}
    for F in NAMES:
        for wit in ("raw", "same"):
            sf = "raw" if wit == "raw" else F
            m = [pair(i, i, clips[i][2]["lag"], F, sf, True) for i in range(N)]
            mm = [pair(i, partner[i], 0, F, sf, False) for i in range(N)]
            S[(F, wit)] = dict(lev=np.array([x[0] for x in m]), vec=np.array([x[1] for x in m]),
                               lev0=np.array([x[0] for x in mm]), vec0=np.array([x[1] for x in mm]))
        print("stats", F, f"{time.time() - t0:.0f}s", flush=True)
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(N, np.full(N, 1. / N), size=BOOT).astype(float)
    W = np.vstack([np.ones(N), counts])                   # row 0: the point estimate

    def tot(x):
        return W @ x                                      # (1+BOOT, cols)

    def corr(lev):                                        # level r from summed level stats: n, Sxx, Syy, Sxy
        return lev[:, 3] / np.sqrt(lev[:, 1] * lev[:, 2])
    base_v = tot(S[("raw", "raw")]["vec"]); base_v0 = tot(S[("raw", "raw")]["vec0"])
    base_l = tot(S[("raw", "raw")]["lev"]); base_l0 = tot(S[("raw", "raw")]["lev0"])
    shared_raw = base_v[:, 3] - base_v0[:, 3] * base_v[:, 1] / base_v0[:, 1]     # null scaled to the same front power
    unshared_raw = base_v[:, 1] - shared_raw
    lshared_raw = base_l[:, 3] - base_l0[:, 3] * base_l[:, 1] / base_l0[:, 1]
    cap = {}
    if os.path.exists(os.path.dirname(OUT) + "/capture.json"):
        cap = json.load(open(os.path.dirname(OUT) + "/capture.json"))["dominant_mean"]

    def iv(x):
        return dict(est=round(float(x[0]), 4), ci95=[round(float(np.percentile(x[1:], 2.5)), 4), round(float(np.percentile(x[1:], 97.5)), 4)])
    out = dict(clips=N, boot=BOOT, seed=SEED, filters={k: FILTERS[k] for k in NAMES}, per_filter={})
    dom = [s for s in speeds if s["dominant"] in ("Left", "Right") and s["speed"][s["dominant"]]["raw"] is not None]
    di = np.array([speeds.index(s) for s in dom])
    for F in NAMES:
        v, v0 = tot(S[(F, "raw")]["vec"]), tot(S[(F, "raw")]["vec0"])
        shared = v[:, 3] - v0[:, 3] * v[:, 1] / v0[:, 1]
        vs, vs0 = tot(S[(F, "same")]["vec"]), tot(S[(F, "same")]["vec0"])
        shared_both = vs[:, 3] - vs0[:, 3] * vs[:, 1] / vs0[:, 1]
        l, l0 = tot(S[(F, "raw")]["lev"]), tot(S[(F, "raw")]["lev0"])
        lshared = l[:, 3] - l0[:, 3] * l[:, 1] / l0[:, 1]
        ls, ls0 = tot(S[(F, "same")]["lev"]), tot(S[(F, "same")]["lev0"])
        sp = np.array([s["speed"][s["dominant"]][F] for s in dom])
        sp_raw = np.array([s["speed"][s["dominant"]]["raw"] for s in dom])
        Wd = W[:, di]
        mean_sp = (Wd @ sp) / Wd.sum(1)
        mean_raw = (Wd @ sp_raw) / Wd.sum(1)
        row = dict(confirmed_velocity_kept=iv(shared / shared_raw),
                   unconfirmed_velocity_kept=iv((v[:, 1] - shared) / unshared_raw),
                   total_velocity_power_kept=iv(v[:, 1] / base_v[:, 1]),
                   agreement_velocity_shared_share_front=iv(shared_both / vs[:, 1]),
                   agreement_velocity_shared_share_front_vs_raw_side=iv(shared / v[:, 1]),
                   agreement_level_r=iv(corr(ls) - corr(ls0)),
                   level_confirmed_kept=iv(lshared / lshared_raw),
                   dominant_speed=iv(mean_sp), dominant_speed_over_raw=iv(mean_sp / mean_raw),
                   dominant_speed_over_3dlex_raw=iv(mean_sp / filt.CAPTURE_DOMINANT_RAW))
        if F in cap:
            row["dominant_speed_over_3dlex_same_filter"] = iv(mean_sp / cap[F])
        out["per_filter"][F] = row
        print(F, json.dumps(row)[:600], flush=True)
    out["dominant_clips"] = int(len(dom))
    json.dump(out, open(OUT, "w"), indent=1)
    np.savez_compressed(os.path.dirname(OUT) + "/evalreal_speeds.npz", speeds=json.dumps(speeds))
    print("done", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
