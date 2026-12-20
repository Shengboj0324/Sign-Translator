# W2(a) step 4: pooled agreement with bootstrap intervals by clip (seed 0, 2,000 draws), per hand group; speeds; spectra.
# Reads data/stats{tag}.npz, data/stats_meta{tag}.json; writes data/summary{tag}.json.
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import numpy as np

FPS = 24.
BOOT, SEED = 2000, 0
FILTERS = ("raw", "6hz", "3hz")
JOINTS = tuple(f"{f}{k}" for f in ("Thumb", "Index", "Middle", "Ring", "Pinky") for k in (1, 2, 3))
FEATS = JOINTS + ("spread_index_middle", "spread_middle_ring", "spread_ring_pinky")
CAPTURE = {"raw": .3609, "6hz": .3659, "3hz": .3505}     # 3D-LEX dominant mean rad/s, reports/hand_motion_compare.json (sha f0e50d18)
CAPTURE_CI = {"raw": [.3402, .3817], "6hz": [.3448, .3869], "3hz": [.3309, .3708]}
tag = sys.argv[1] if len(sys.argv) > 1 else ""
Z = np.load(W2 + f"data/stats{tag}.npz")
meta = json.load(open(W2 + f"data/stats_meta{tag}.json"))
N = len(meta["signs"])
NULL_SHIFTS = ("shift+24", "shift-24", "shift+48", "shift-48")

def A(kind, q, F, h):
    return Z[f"{kind}|{q}|{F}|{h}"]                      # (N, J, stats) or (N, J, 4, F) for spec

# groups: (N, 2) weights over (clip, hand)
dom = np.array([[1. if d == "Left" else 0., 1. if d == "Right" else 0.] for d in meta["dominant"]])
near = np.array([[1., 0.] if n[0] == 0 else [0., 1.] for n in meta["near"]])
signer = np.array(meta["signer"])
GROUPS = {"all": np.ones((N, 2)), "dominant": dom, "non_dominant": 1 - dom, "side_near": near, "side_far": 1 - near,
          "anat_left": np.tile([1., 0.], (N, 1)), "anat_right": np.tile([0., 1.], (N, 1))}
for s in ("c01", "c03", "c05"):
    GROUPS[f"all_{s}"] = np.ones((N, 2)) * (signer == s)[:, None]

def per_clip(kind, q, F, g, cols):
    """(N, stats) sums over the group's hands and the chosen feature columns."""
    w = GROUPS[g]
    return sum(w[:, h, None] * A(kind, q, F, h)[:, cols].sum(1) for h in (0, 1))

rng = np.random.default_rng(SEED)
COUNTS = rng.multinomial(N, np.full(N, 1. / N), size=BOOT).astype(float)   # one fixed set of clip resamples for every measure

def boot(fn, *sums):
    """fn on the full sums and on each bootstrap resample of clips; returns point, 95% percentile interval."""
    point = fn(*[s.sum(0) for s in sums])
    draws = np.array([fn(*[c @ s for s in sums]) for c in COUNTS])
    lo, hi = np.nanpercentile(draws, [2.5, 97.5], axis=0)
    return point, lo, hi

def r3(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)

def iv(p):
    return dict(est=r3(p[0]), ci95=[r3(p[1]), r3(p[2])])

def level_block(q, F, g, cols):
    m = per_clip("matched", q, F, g, cols)
    mm = per_clip("mismatched", q, F, g, cols)
    sh = sum(per_clip(k, q, F, g, cols) for k in NULL_SHIFTS)
    cov = lambda s: s[3] / max(s[0], 1)
    out = dict(units_frames=int(m[:, 0].sum()))
    out["corr"] = iv(boot(lambda s: s[3] / np.sqrt(s[1] * s[2]), m))
    out["corr_null_mismatched"] = iv(boot(lambda s: s[3] / np.sqrt(s[1] * s[2]), mm))
    l0 = per_clip("lag0", q, F, g, cols)
    out["corr_unaligned_lag0"] = iv(boot(lambda s: s[3] / np.sqrt(s[1] * s[2]), l0))
    out["corr_null_shifted"] = iv(boot(lambda s: s[3] / np.sqrt(s[1] * s[2]), sh))
    out["shared_share_front_vs_mismatched"] = iv(boot(lambda a, b: (cov(a) - cov(b)) / (a[1] / a[0]), m, mm))
    out["shared_share_front_vs_shifted"] = iv(boot(lambda a, b: (cov(a) - cov(b)) / (a[1] / a[0]), m, sh))
    out["shared_share_side_vs_mismatched"] = iv(boot(lambda a, b: (cov(a) - cov(b)) / (a[2] / a[0]), m, mm))
    out["rms_front"] = iv(boot(lambda s: np.sqrt(s[1] / s[0]), m))
    out["rms_side"] = iv(boot(lambda s: np.sqrt(s[2] / s[0]), m))
    out["rms_diff_centred"] = iv(boot(lambda s: np.sqrt(s[4] / s[0]), m))
    out["rms_diff_centred_mismatched"] = iv(boot(lambda s: np.sqrt(s[4] / s[0]), mm))
    out["mean_offset_front_minus_side"] = iv(boot(lambda s: s[5] / s[0], m))
    return out

def vec_block(F, g, cols=slice(None)):
    m = per_clip("matched", "vec", F, g, cols); mm = per_clip("mismatched", "vec", F, g, cols)
    sh = sum(per_clip(k, "vec", F, g, cols) for k in NULL_SHIFTS)
    out = {}
    out["shared_power_front"] = iv(boot(lambda a, b: (a[3] / a[0] - b[3] / b[0]) / (a[1] / a[0]), m, mm))
    out["shared_power_front_vs_shifted"] = iv(boot(lambda a, b: (a[3] / a[0] - b[3] / b[0]) / (a[1] / a[0]), m, sh))
    out["shared_power_side"] = iv(boot(lambda a, b: (a[3] / a[0] - b[3] / b[0]) / (a[2] / a[0]), m, mm))
    out["corr"] = iv(boot(lambda s: s[3] / np.sqrt(s[1] * s[2]), m))
    out["corr_null_mismatched"] = iv(boot(lambda s: s[3] / np.sqrt(s[1] * s[2]), mm))
    l0 = per_clip("lag0", "vec", F, g, cols)
    out["shared_power_front_unaligned_lag0"] = iv(boot(lambda a, b: (a[3] / a[0] - b[3] / b[0]) / (a[1] / a[0]), l0, mm))
    out["rms_speed_front"] = iv(boot(lambda s: np.sqrt(s[1] / s[0]) * FPS, m))
    out["rms_speed_side"] = iv(boot(lambda s: np.sqrt(s[2] / s[0]) * FPS, m))
    out["rms_speed_shared"] = iv(boot(lambda a, b: np.sqrt(max(a[3] / a[0] - b[3] / b[0], 0.)) * FPS, m, mm))
    out["rms_speed_nonshared_front"] = iv(boot(lambda a, b: np.sqrt(max(a[1] / a[0] - (a[3] / a[0] - b[3] / b[0]), 0.)) * FPS, m, mm))
    return out

def per_unit_corr(q, F, cols):
    """median over clip-hands of the within-clip correlation (columns pooled), matched and mismatched."""
    res = {}
    for kind in ("matched", "mismatched"):
        vals = []
        for h in (0, 1):
            s = A(kind, q, F, h)[:, cols].sum(1)
            ok = s[:, 0] >= 48
            vals += list((s[ok, 3] / np.sqrt(s[ok, 1] * s[ok, 2])))
        v = np.array(vals)
        res[kind] = dict(n=len(v), median=r3(np.median(v)), p25=r3(np.percentile(v, 25)), p75=r3(np.percentile(v, 75)))
    return res

def between_clips(F, g, cols):
    """Agreement of clip means (each clip-hand's mean of a feature over frames valid in both views): correlation across
    clip-hands after removing each feature's mean, pooled over features; null: front mean of clip i against side mean of
    its length-matched partner. Bootstrap by clip."""
    w = GROUPS[g]
    def means(kind):
        rows = []
        for h in (0, 1):
            s = A(kind, "level", F, h)[:, cols]                      # (N, J, 8)
            ok = (s[..., 0] >= 24) & (w[:, h, None] > 0)
            mf = np.where(ok, s[..., 6] / np.maximum(s[..., 0], 1), np.nan); ms = np.where(ok, s[..., 7] / np.maximum(s[..., 0], 1), np.nan)
            rows.append((mf, ms))
        return rows
    def corr_from(idx, rows):
        xs, ys = [], []
        for mf, ms in rows:
            xs.append(mf[idx]); ys.append(ms[idx])
        x, y = np.concatenate(xs, 0), np.concatenate(ys, 0)
        num = den_x = den_y = 0.
        for j in range(x.shape[1]):
            k = np.isfinite(x[:, j]) & np.isfinite(y[:, j])
            if k.sum() < 3: continue
            a, b = x[k, j] - x[k, j].mean(), y[k, j] - y[k, j].mean()
            num += (a * b).sum(); den_x += (a * a).sum(); den_y += (b * b).sum()
        return num / np.sqrt(den_x * den_y)
    out = {}
    for kind in ("matched", "mismatched"):
        rows = means(kind)
        base = np.arange(N)
        point = corr_from(base, rows)
        draws = [corr_from(np.repeat(base, c.astype(int)), rows) for c in COUNTS[:500]]
        out[kind] = dict(est=r3(point), ci95=[r3(np.percentile(draws, 2.5)), r3(np.percentile(draws, 97.5))], boot=500)
    return out

def spectral(g, cols):
    freqs = np.arange(25) * .5
    w = 2 * np.pi * freqs
    def sums(kind):
        S = sum(GROUPS[g][:, h, None, None] * A(kind, "spec", "raw", h)[:, cols].sum(1) for h in (0, 1))   # (N, 4, F)
        return S.reshape(N, -1)
    m, mm = sums("matched"), sums("mismatched")
    sh = lambda x: x.reshape(5, 25)
    out = dict(freqs=freqs.tolist())
    out["shared_fraction_by_freq"] = [iv(p) for p in zip(*boot(lambda a, b: (sh(a)[2] - sh(b)[2]) / sh(a)[0], m, mm))]
    out["shared_fraction_by_freq_integer_alignment_only"] = [r3(x) for x in (sh(m.sum(0))[4] - sh(mm.sum(0))[4]) / sh(m.sum(0))[0]]
    out["shared_fraction_of_side_by_freq"] = [r3(x) for x in (sh(m.sum(0))[2] - sh(mm.sum(0))[2]) / sh(m.sum(0))[1]]
    out["front_power_by_freq"] = [r3(x) for x in sh(m.sum(0))[0] / sh(m.sum(0))[3].max()]
    out["side_power_by_freq"] = [r3(x) for x in sh(m.sum(0))[1] / sh(m.sum(0))[3].max()]
    out["coherence_re_by_freq"] = [r3(x) for x in sh(m.sum(0))[2] / np.sqrt(sh(m.sum(0))[0] * sh(m.sum(0))[1])]
    def vel_share(a, b):
        A_, B_ = sh(a), sh(b)
        return ((A_[2] - B_[2]) * w ** 2).sum() / (A_[0] * w ** 2).sum()
    out["shared_velocity_power_front"] = iv(boot(vel_share, m, mm))
    cut = {}
    for fc in (1., 1.5, 2., 3., 4., 6., 8.):
        below = freqs <= fc
        def f_removed(a, b, below=below):
            A_, B_ = sh(a), sh(b); tot = (A_[0] * w ** 2).sum(); shared = (A_[2] - B_[2]) * w ** 2
            return np.array([(A_[0] * w ** 2)[~below].sum() / tot, shared[~below].sum() / tot, shared[below].sum() / tot,
                             (A_[0] * w ** 2)[below].sum() / tot - shared[below].sum() / tot])
        p, lo, hi = boot(f_removed, m, mm)
        cut[f"{fc:g}"] = dict(zip(("front_vel_power_above", "shared_vel_power_above", "shared_vel_power_kept", "nonshared_vel_power_kept"),
                                  [dict(est=r3(a), ci95=[r3(b), r3(c)]) for a, b, c in zip(p, lo, hi)]))
    out["cutoff_split_of_front_velocity_power"] = cut
    return out

def speeds():
    """dominant hand mean geodesic speed (hand_motion_compare.hand_row) per view, and the shared-only estimate."""
    out = {}
    dom_side = meta["dominant"]
    for F in FILTERS:
        fr, sd = [], []
        for sign, d in zip(meta["signs"], dom_side):
            rows = meta["speed_rows"][sign]
            if d is None or rows.get(f"front_{d}") is None or rows.get(f"side_{d}") is None:
                fr.append(np.nan); sd.append(np.nan); continue
            fr.append(rows[f"front_{d}"][f"speed_{F}"]); sd.append(rows[f"side_{d}"][f"speed_{F}"])
        fr, sd = np.array(fr, float), np.array(sd, float)
        ok = np.isfinite(fr) & np.isfinite(sd)
        m = per_clip("matched", "vec", F, "dominant", slice(None)); mm = per_clip("mismatched", "vec", F, "dominant", slice(None))
        fs = np.where(ok, fr, 0.)[:, None]; n = ok[:, None].astype(float)
        def est(a, b, fsum, nsum):
            rho = (a[3] / a[0] - b[3] / b[0]) / (a[1] / a[0])
            mean = fsum[0] / nsum[0]
            return np.array([mean, rho, mean * np.sqrt(max(rho, 0.)), mean * np.sqrt(max(rho, 0.)) / CAPTURE[F], mean / CAPTURE[F]])
        p, lo, hi = boot(est, m, mm, fs, n)
        names = ("front_mean_speed", "shared_power_fraction", "shared_only_mean_speed", "shared_only_over_3dlex", "front_over_3dlex")
        out[F] = {k: dict(est=r3(a), ci95=[r3(b), r3(c)]) for k, a, b, c in zip(names, p, lo, hi)}
        out[F]["side_mean_speed"] = r3(np.nanmean(sd[ok])); out[F]["clips"] = int(ok.sum())
        out[F]["3dlex_mean_speed"] = dict(est=CAPTURE[F], ci95=CAPTURE_CI[F])
    return out

def main():
    S = dict(clips=N, signers={s: int((signer == s).sum()) for s in ("c01", "c03", "c05")},
             swap_frames_total=int(sum(meta["swap_frames"])), frames_total=int(sum(meta["frames"])),
             near_hand_counts={"left_near": int(sum(n[0] == 0 for n in meta["near"])), "right_near": int(sum(n[0] == 1 for n in meta["near"]))},
             excluded_unaligned_or_short=len(meta["excluded"]), lag_hist={str(l): meta["lag"].count(l) for l in sorted(set(meta["lag"]))},
             abs_residual_delta_median=r3(np.median(np.abs(meta["delta"]))),
             dominant_counts={k: int(sum(d == k for d in meta["dominant"])) for k in ("Left", "Right", None)})
    bend, spread, pip = list(range(15)), [15, 16, 17], [4, 7, 10, 13]
    S["levels"] = {}; S["rates"] = {}; S["speed_magnitude"] = {}; S["vec"] = {}
    for g in GROUPS:
        for F in FILTERS:
            S["levels"][f"{g}|{F}|bends"] = level_block("level", F, g, bend)
            S["rates"][f"{g}|{F}|bends"] = level_block("rate", F, g, bend)
            S["speed_magnitude"][f"{g}|{F}"] = level_block("speed", F, g, bend)
            S["vec"][f"{g}|{F}"] = vec_block(F, g)
            if g in ("all", "dominant", "side_near", "side_far"):
                S["levels"][f"{g}|{F}|spread"] = level_block("level", F, g, spread)
                S["rates"][f"{g}|{F}|pip"] = level_block("rate", F, g, pip)
        print("group", g, flush=True)
    S["per_feature_levels_raw_all"] = {FEATS[j]: level_block("level", "raw", "all", [j]) for j in range(18)}
    S["per_joint_rates_6hz_all"] = {JOINTS[j]: level_block("rate", "6hz", "all", [j]) for j in range(15)}
    S["per_joint_vec_6hz_all"] = {JOINTS[j]: vec_block("6hz", "all", [j]) for j in range(15)}
    S["per_unit_corr"] = {f"{q}|{F}": per_unit_corr(q, F, list(range(15))) for q in ("level", "rate") for F in FILTERS}
    S["between_clip_means"] = {f"{g}|{F}|{name}": between_clips(F, g, cols) for g in ("all", "side_near", "side_far") for F in ("raw",)
                               for name, cols in (("bends", bend), ("spread", spread))}
    S["spectral"] = {g: spectral(g, list(range(15))) for g in ("all", "dominant", "side_near", "side_far")}
    S["spectral_spread_all"] = spectral("all", [15, 16, 17])
    S["speeds_dominant"] = speeds()
    json.dump(S, open(W2 + f"data/summary{tag}.json", "w"), indent=1)
    print("done")

if __name__ == "__main__":
    main()
