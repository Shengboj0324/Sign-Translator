# W2(b) step 3: the candidate finger filters on GENERATED D20 output (the official composition form, 234 non-rater sentences
# rebuilt by gen_rebuild.py) beside REAL single-camera D20 front states of the same sentences (W2(a)'s landmarks, the stored
# pipeline exactly). Per filter: dominant finger speed (and its ratio to 3D-LEX raw and through the same filter), lag-1
# velocity autocorrelation (jitter: negative = frame-to-frame reversal), within-core handshape stability (mean finger speed and
# RMS bend deviation from the core median, cores of >= 6 planned frames) and how far the filter moves each core's median
# handshape. Plus the bend spectra of generated against real (does the generator carry the camera's noise?). Paired
# bootstrap over sentences, 2,000 draws, seed 0. Writes data/evalgen.json.
import os, sys, json, glob, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import filt
from filt import FILTERS, apply, mean_speed, FPS, H
sys.path.insert(0, "/private/tmp/claude-501/s/211360666117/scratchpad/w2a/scripts")
import numpy as np
from scipy.signal import welch
from features import load_clip, state_of
from evaluate_text_to_motion import at_rate
from signtranslator.pose.multichannel import MultichannelMotion

W2A = "/private/tmp/claude-501/s/211360666117/scratchpad/w2a/"
D = "/private/tmp/claude-501/s/211360666117/scratchpad/w2b/data/"
NAMES = tuple(FILTERS) + ("snap",)
BOOT, SEED = 2000, 0
MIN_CORE = 6


def load_index():
    rows = []
    for f in sorted(glob.glob(D + "gen/index_*.jsonl")):
        rows += [json.loads(l) for l in open(f)]
    return [r for r in rows if not r.get("empty")]


def core_spans(plan):
    out, t = [], plan["lead"]
    for k, n in enumerate(plan["cores"]):
        out.append((t, t + n))
        t += n + (plan["gaps"][k] if k < len(plan["gaps"]) else 0)
    assert t + plan["trail"] == plan["frames"], plan
    return out


def snap(values, mask, spans):
    """Evaluation bracket: each core's middle half held at the core's median handshape (6D chordal median, re-orthonormalised),
    with 2-frame linear blends at each side. Moves held poses by design; removes within-word handshape change."""
    from signtranslator.generation.compositional import _gram_schmidt
    out = np.array(values, dtype=np.float64, copy=True)
    for a, b in spans:
        n = b - a
        if n < MIN_CORE:
            continue
        m = mask[a:b].all(1)
        if m.sum() < 3:
            continue
        med, _ = _gram_schmidt(np.median(values[a:b][m], axis=0))
        lo, hi = a + n // 4, b - n // 4
        for t in range(lo, hi):
            w = min(1., (t - lo + 1) / 3, (hi - t) / 3)
            out[t] = (1 - w) * values[t] + w * med
    v, bad = _gram_schmidt(out)
    out = np.where(bad[..., None], values, v)
    return np.where(mask[..., None], out, values)


def bends_of(values, mask):
    R = H.matrices(values, mask)
    b = H.bends(R, False)
    b[~mask.all(1)] = np.nan
    return b, R


def autocorr(values, mask):
    R = H.matrices(values, mask)
    _, v, ok = H._speeds(R, mask)
    both = ok[:-1] & ok[1:]
    top = (v[:-1] * v[1:]).sum(-1)[both].sum()
    bottom = (.5 * ((v[:-1] ** 2).sum(-1) + (v[1:] ** 2).sum(-1)))[both].sum()
    return float(top / bottom) if bottom > 0 else np.nan


def spectrum(b):
    """Welch PSD of the 15 bends over whole-valid runs of >= 48 frames (2 s windows): summed (25,) and windows."""
    P = np.zeros(25); nw = 0
    m = np.isfinite(b).all(1)
    k = np.flatnonzero(np.diff(np.r_[0, m.astype(int), 0]))
    for a0, b0 in zip(k[::2], k[1::2]):
        if b0 - a0 < 48:
            continue
        _, p = welch(b[a0:b0], fs=FPS, nperseg=48, noverlap=24, detrend="linear", axis=0)
        w = (b0 - a0 - 48) // 24 + 1
        P += w * p.sum(1); nw += w
    return P, nw


def hand_measures(values, mask, spans, F):
    v = snap(values, mask, spans) if F == "snap" else apply(values, mask, F)
    b, _ = bends_of(v, mask)
    speed = mean_speed(v, mask)
    cs, cd = [], []
    R = H.matrices(v, mask)
    sp, _, ok = H._speeds(R, mask)
    for a, e in spans:
        if e - a < MIN_CORE:
            continue
        seg = b[a:e]
        good = np.isfinite(seg).all(1)
        if good.sum() < MIN_CORE:
            continue
        med = np.median(seg[good], 0)
        cd.append(float(np.sqrt(((seg[good] - med) ** 2).mean())))
        s = sp[a:e - 1]
        cs.append(float(np.nanmean(s)) if np.isfinite(s).any() else np.nan)
    return dict(speed=speed, autocorr=autocorr(v, mask), core_speed=cs, core_dev=cd, bends=b)


def main():
    t0 = time.time()
    idx = load_index()
    cap = json.load(open(D + "capture.json"))["dominant_mean"]
    rows = []
    specs = {"gen": np.zeros(25), "real": np.zeros(25)}
    nws = {"gen": 0, "real": 0}
    for k, r in enumerate(idx):
        g = MultichannelMotion.load(D + f"gen/{r['clip']:03d}.npz", expected_sha256=r["state_sha256"])
        assert len(g.timestamps) == r["plan"]["frames"]
        assert np.allclose(np.diff(g.timestamps), 1 / FPS, rtol=.01)
        spans = core_spans(r["plan"])
        sign = r["sign"]
        real = None
        fp = W2A + f"data/raw/front/{sign}.npz"
        if os.path.exists(fp):
            clip, _ = load_clip(fp)
            real = at_rate(state_of(clip, sign), FPS)
        row = dict(clip=r["clip"], sign=sign, gen={}, real={})
        rawrows, travel = {}, {}
        for side in ("Left", "Right"):
            values, mask = H.hand_channel(g, side, False)
            rawrows[side] = H.hand_row(values, mask, side, False)
            travel[side] = H.arm_travel(g, side, False)
            row["gen"][side] = {}
            for F in NAMES:
                m = hand_measures(values, mask, spans, F)
                if F == "raw":
                    base_b = m["bends"]
                    P, w = spectrum(m["bends"]); specs["gen"] += P; nws["gen"] += w
                # core median handshape shift against raw (rad, mean over joints)
                shift = []
                for a, e in spans:
                    if e - a < MIN_CORE:
                        continue
                    A_, B_ = base_b[a:e], m["bends"][a:e]
                    good = np.isfinite(A_).all(1) & np.isfinite(B_).all(1)
                    if good.sum() >= MIN_CORE:
                        shift.append(float(np.abs(np.median(B_[good], 0) - np.median(A_[good], 0)).mean()))
                m["core_median_shift"] = shift
                del m["bends"]
                row["gen"][side][F] = m
        row["gen_dominant"] = H.dominant_of(rawrows, travel)
        row["gen_mask_valid_share"] = {s: float(H.hand_channel(g, s, False)[1].mean()) for s in ("Left", "Right")}
        if real is not None:
            rrows, rtravel = {}, {}
            for side in ("Left", "Right"):
                values, mask = H.hand_channel(real, side, False)
                rrows[side] = H.hand_row(values, mask, side, False)
                rtravel[side] = H.arm_travel(real, side, False)
                row["real"][side] = {}
                for F in FILTERS:
                    v = apply(values, mask, F)
                    row["real"][side][F] = dict(speed=mean_speed(v, mask), autocorr=autocorr(v, mask))
                    if F == "raw":
                        b, _ = bends_of(v, mask)
                        P, w = spectrum(b); specs["real"] += P; nws["real"] += w
            row["real_dominant"] = H.dominant_of(rrows, rtravel)
        rows.append(row)
        if k % 40 == 0:
            print(k, f"{time.time() - t0:.0f}s", flush=True)
    json.dump(dict(rows=rows, spectra={k: (specs[k] / max(nws[k], 1)).tolist() for k in specs}, windows=nws),
              open(D + "evalgen_rows.json", "w"), default=lambda o: o.item())
    # ---- summary ----
    N = len(rows)
    rng = np.random.default_rng(SEED)
    W = np.vstack([np.ones(N), rng.multinomial(N, np.full(N, 1. / N), size=BOOT).astype(float)])

    def iv(x):
        return dict(est=round(float(x[0]), 4), ci95=[round(float(np.nanpercentile(x[1:], 2.5)), 4), round(float(np.nanpercentile(x[1:], 97.5)), 4)])

    def wmean(vals):
        vals = np.array(vals, float); ok = np.isfinite(vals)
        return (W[:, ok] @ vals[ok]) / W[:, ok].sum(1)

    def gen_dom(F, key):
        return [r["gen"][r["gen_dominant"]][F][key] if r["gen_dominant"] else np.nan for r in rows]

    def gen_core(F, key):
        return [np.nanmean(r["gen"][r["gen_dominant"]][F][key]) if r["gen_dominant"] and len(r["gen"][r["gen_dominant"]][F][key]) else np.nan for r in rows]

    def real_dom(F, key):
        return [r["real"][r["real_dominant"]][F][key] if r.get("real_dominant") and r["real"][r["real_dominant"]][F][key] is not None else np.nan for r in rows]
    out = dict(sentences=N, boot=BOOT, seed=SEED, capture_dominant_mean=cap, per_filter={})
    graw = wmean(gen_dom("raw", "speed"))
    rraw = wmean(real_dom("raw", "speed"))
    craw = wmean(gen_core("raw", "core_speed"))
    for F in NAMES:
        gs = wmean(gen_dom(F, "speed"))
        row = dict(gen_dominant_speed=iv(gs), gen_speed_over_raw=iv(gs / graw),
                   gen_speed_over_3dlex_raw=iv(gs / filt.CAPTURE_DOMINANT_RAW),
                   gen_autocorr_lag1=iv(wmean(gen_dom(F, "autocorr"))),
                   gen_core_speed=iv(wmean(gen_core(F, "core_speed"))),
                   gen_core_speed_over_raw=iv(wmean(gen_core(F, "core_speed")) / craw),
                   gen_core_bend_rms_dev=iv(wmean(gen_core(F, "core_dev"))),
                   gen_core_median_shift_rad=iv(wmean(gen_core(F, "core_median_shift"))))
        if F in cap:
            row["gen_speed_over_3dlex_same_filter"] = iv(gs / cap[F])
        if F in FILTERS:
            rs = wmean(real_dom(F, "speed"))
            row.update(real_dominant_speed=iv(rs), real_speed_over_raw=iv(rs / rraw), gen_over_real_same_filter=iv(gs / rs),
                       real_autocorr_lag1=iv(wmean(real_dom(F, "autocorr"))))
        out["per_filter"][F] = row
        print(F, json.dumps(row)[:700], flush=True)
    f = np.arange(25) * .5
    sg, sr = np.array(specs["gen"]), np.array(specs["real"])
    w2 = (2 * np.pi * f) ** 2
    out["spectra"] = dict(freqs=f.tolist(), gen_bend_psd=(sg / max(nws["gen"], 1)).tolist(), real_bend_psd=(sr / max(nws["real"], 1)).tolist(),
                          gen_velocity_share_above_2hz=float((sg * w2)[f > 2].sum() / (sg * w2).sum()),
                          real_velocity_share_above_2hz=float((sr * w2)[f > 2].sum() / (sr * w2).sum()),
                          gen_velocity_share_above_5hz=float((sg * w2)[f >= 5].sum() / (sg * w2).sum()),
                          real_velocity_share_above_5hz=float((sr * w2)[f >= 5].sum() / (sr * w2).sum()), windows=nws)
    out["validity"] = dict(gen_hand_valid_share_mean={s: float(np.mean([r["gen_mask_valid_share"][s] for r in rows])) for s in ("Left", "Right")})
    json.dump(out, open(D + "evalgen.json", "w"), indent=1, default=lambda o: o.item())
    print(json.dumps(out["spectra"], default=lambda o: o.item())[:400], "\ndone", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
