"""Levers 2 and 3 (report only, A5's 8 stored D20 draws at predicted timing; never v1, its parent or the mirror as a scorer).

Outcome: v1's likelihood margin over its own-length blank, m[d, i] = ll(core_crossfade@predicted) - ll(blank@predicted)
(stored per clip), and corpus BLEU of the stored @predicted hypotheses. Every draw of a sentence has the same plan (text
only), so the rebuilt forms are frame-aligned across draws (checked).

Scorers per (draw, sentence), none from v1's lineage:
  consensus   frame-aligned distance to the other 7 draws (v1-view normalised points; body = shoulders, elbows and wrists in
              shoulder units, hands = 40 hand-local points in palm units; each part divided by its median over all pairs,
              then averaged); lower = more central (an MBR / medoid choice)
  v2_spot     recogniser v2's own-word recall at predicted timing (stored per clip); higher better
  v3d         mean over the sentence's words of the chosen sample's stored score in the draw's word cache; higher better
  seam_pos    mean over joins of the wrist chord between the last frame of core k and the first of core k+1 (shoulder units)
  seam_vel    mean over joins of the wrist velocity discontinuity |v_in - v_join| + |v_join - v_out| (shoulder units / s)
  seam_hand   mean over joins of the hand-local shape change across the join (palm units)
  mix3        within-sentence linear mix of consensus, v2_spot, v3d, fitted on the tuning half only
Lever 2 simulation: halves by a seeded permutation (seed 0 primary, then seeds 0-19); each half's direction (and mix
weights) tuned on the other half (cross-fitting), so every sentence's choice is held out. Gains against the mean draw
(the expected value of a random draw): likelihood (mean per sentence) and corpus BLEU (chosen hypotheses minus the mean of
the 8 draws' BLEU on the same sentences); sentence bootstrap (2,000, seed 0). Ties: the mean over tied draws for
likelihood, a seeded random tied draw for BLEU. v1's own pick (argmax m) is an upper bound, report only.
Lever 3: within-sentence (sentence fixed effects) slope of m on each seam feature, sentence-clustered bootstrap.
"""
from __future__ import annotations

import json

import numpy as np

from common import ARMS, BP, DATA, DRAWS, OUT, P, load_all, ll, write_json

BOOT = 2000
SPLITS = 20
E_K = {2: .5642, 4: 1.0294, 8: 1.4236}
LOWER_BETTER = ("consensus", "seam_pos", "seam_vel", "seam_hand")
SCORERS = ("consensus", "v2_spot", "v3d", "seam_pos", "seam_vel", "seam_hand")
WRISTS = (4, 5)
BODY = (0, 1, 2, 3, 4, 5, 6, 27)          # shoulders, elbows, wrists (arm chain), each hand's wrist point
HANDS = tuple(range(7, 27)) + tuple(range(28, 48))


RSS_CAP_GB = 4.0


def rss_gb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30      # bytes on macOS (peak resident)


def check_rss():
    if rss_gb() > RSS_CAP_GB:
        raise SystemExit(f"peak RSS {rss_gb():.2f} GB over the {RSS_CAP_GB} GB cap: aborting")


def load_rebuild(draw, arm):
    j = json.loads((OUT / f"rebuild-draw{draw}-{arm}.json").read_text())
    z = np.load(OUT / f"rebuild-draw{draw}-{arm}.npz")
    assert j["all_checks_pass"]
    return j, z


def seams(points, valid, labels):
    """(pos, vel, hand) means over the joins of one composed sentence, NaN without a join."""
    ks = sorted(set(int(k) for k in labels if k >= 0))
    pos, vel, hand = [], [], []
    for k in ks[:-1]:
        a = int(np.flatnonzero(labels == k)[-1])
        b = int(np.flatnonzero(labels == k + 1)[0])
        pp, vv = [], []
        for w in WRISTS:
            if valid[a, w] and valid[b, w]:
                pp.append(np.linalg.norm(points[b, w] - points[a, w]))
                if a >= 1 and b + 1 < len(points) and valid[a - 1, w] and valid[b + 1, w]:
                    vin = (points[a, w] - points[a - 1, w]) * 24.
                    vout = (points[b + 1, w] - points[b, w]) * 24.
                    vj = (points[b, w] - points[a, w]) * 24. / (b - a)
                    vv.append(np.linalg.norm(vin - vj) + np.linalg.norm(vout - vj))
        hh = []
        for h0 in (7, 28):
            idx = list(range(h0, h0 + 20))
            if valid[a, h0] and valid[b, h0]:
                hh.append(np.mean(np.linalg.norm(points[b, idx] - points[a, idx], axis=-1)))
        if pp:
            pos.append(np.mean(pp))
        if vv:
            vel.append(np.mean(vv))
        if hh:
            hand.append(np.mean(hh))
    f = lambda v: float(np.mean(v)) if v else np.nan      # noqa: E731
    return f(pos), f(vel), f(hand)


def pair_dist(za, va, zb, vb, idx):
    ok = va[:, idx] & vb[:, idx]
    if not ok.any():
        return np.nan
    d = np.linalg.norm(za[:, idx] - zb[:, idx], axis=-1)
    return float(d[ok].mean())


def build_features(arm, data):
    n = len(data[arm][1][0]["signs"])
    D = len(DRAWS)
    feats = {s: np.full((D, n), np.nan) for s in SCORERS}
    m = np.array([ll(data[arm][d][0], P) - ll(data[arm][d][0], BP) for d in DRAWS])
    hyps = [data[arm][d][0]["forms"][P]["hypotheses"] for d in DRAWS]
    wrist = np.array([[np.nan if (c["motion"].get(P) or {}).get("wrist_speed") is None else c["motion"][P]["wrist_speed"] for c in data[arm][d][1]] for d in DRAWS])
    for k, d in enumerate(DRAWS):
        feats["v2_spot"][k] = [np.nan if c["spotting"].get(P) is None else c["spotting"][P]["own"]["recall"] for c in data[arm][d][1]]
    # v3d: chosen sample's stored score per entry, per draw (rebuild JSON rows only; no arrays held)
    meta = {}
    for k, d in enumerate(DRAWS):
        j = json.loads((OUT / f"rebuild-draw{d}-{arm}.json").read_text())
        assert j["all_checks_pass"]
        rows = {r["entry"]: r for r in json.loads((DATA / f"draw{d}-cache__attempt1__index.json").read_text())["entries"]}
        if arm == "top10":
            rows.update({r["entry"]: r for r in json.loads((DATA / f"draw{d}-extra__attempt1__index.json").read_text())["entries"]})
        meta[k] = {}
        for row in j["rows"]:
            if row.get("empty"):
                continue
            feats["v3d"][k, row["clip"]] = np.mean([rows[w]["chosen"]["16"]["score"] for w in row["words"]])
            meta[k][row["clip"]] = (json.dumps(row["plan_pred"], sort_keys=True), row["words"])
        del j, rows
        check_rss()
    clips = sorted(i for i in meta[0] if all(i in meta[k] for k in range(D)))
    for i in clips:
        assert len({meta[k][i][0] for k in range(D)}) == 1, f"clip {i}: plans differ between draws"
        assert all(meta[k][i][1] == meta[0][i][1] for k in range(D)), f"clip {i}: words differ between draws"
    del meta
    # streamed: per chunk of clips, each draw's arrays loaded once (np.load of an uncompressed npz, copied slices), then freed
    pair_b = np.full((n, D, D), np.nan)
    pair_h = np.full((n, D, D), np.nan)
    CHUNK = 100
    for c0 in range(0, len(clips), CHUNK):
        chunk = clips[c0:c0 + CHUNK]
        parts = {}
        for k, d in enumerate(DRAWS):
            with np.load(OUT / f"rebuild-draw{d}-{arm}.npz", allow_pickle=False) as z:
                off = z["offsets"]
                pts, val, lab = z["points"], z["valid"], z["labels"]       # each read once per draw per chunk
                for i in chunk:
                    a, b = int(off[i]), int(off[i + 1])
                    parts[(k, i)] = (pts[a:b].copy(), val[a:b].copy(), lab[a:b].copy())
                del pts, val, lab, off
            check_rss()
        for i in chunk:
            for k in range(D):
                p_, v_, l_ = parts[(k, i)]
                feats["seam_pos"][k, i], feats["seam_vel"][k, i], feats["seam_hand"][k, i] = seams(p_, v_, l_)
            for a in range(D):
                for b in range(a + 1, D):
                    pa, pb = parts[(a, i)], parts[(b, i)]
                    pair_b[i, a, b] = pair_b[i, b, a] = pair_dist(pa[0], pa[1], pb[0], pb[1], list(BODY))
                    pair_h[i, a, b] = pair_h[i, b, a] = pair_dist(pa[0], pa[1], pb[0], pb[1], list(HANDS))
        del parts
        check_rss()
        print(f"{arm}: clips {c0 + len(chunk)}/{len(clips)}, rss {rss_gb():.2f} GB", flush=True)
    iu = np.triu_indices(D, 1)
    mb = float(np.nanmedian(pair_b[:, iu[0], iu[1]]))
    mh = float(np.nanmedian(pair_h[:, iu[0], iu[1]]))
    for i in clips:
        M = np.nanmean(np.stack([pair_b[i] / mb, pair_h[i] / mh]), 0)
        feats["consensus"][:, i] = np.nanmean(M, 1)
    return m, hyps, wrist, feats, dict(body_median=float(mb), hands_median=float(mh))


def within(x):
    return x - np.nanmean(x, 0, keepdims=True)


def choose(score, rng):
    """per sentence: (list of tied best draws) for a score (higher better), NaN columns -> all draws."""
    out = []
    for i in range(score.shape[1]):
        s = score[:, i]
        if not np.isfinite(s).any():
            out.append(np.arange(score.shape[0]))
            continue
        s = np.where(np.isfinite(s), s, -np.inf)
        out.append(np.flatnonzero(s == s.max()))
    return out


def fit_mix(feats_std, m, idx):
    X = np.stack([within(f[:, idx]).ravel() for f in feats_std], 1)
    y = within(m[:, idx]).ravel()
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    return np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]


def zscore_within(f):
    w = within(f)
    sd = np.nanstd(w)
    return w / (sd if sd > 0 else 1.)


def simulate(arm, m, hyps, feats, refs, valid, seed):
    """Cross-fitted held-out choice per sentence for every scorer; returns {scorer: chosen-draw sets}, direction info."""
    from signtranslator.eval.s0_metrics import bleu_from_statistics  # noqa: F401
    rng = np.random.default_rng(seed)
    n = m.shape[1]
    perm = rng.permutation(np.flatnonzero(valid))
    halves = (np.sort(perm[: len(perm) // 2]), np.sort(perm[len(perm) // 2:]))
    sets, info = {}, {}
    zs = {s: zscore_within(feats[s]) for s in SCORERS}
    for s in list(SCORERS) + ["mix3"]:
        chosen = [None] * n
        dirs = []
        for tune, test in ((halves[0], halves[1]), (halves[1], halves[0])):
            if s == "mix3":
                w = fit_mix([zs["consensus"], zs["v2_spot"], zs["v3d"]], m, tune)
                score = w[0] * zs["consensus"] + w[1] * zs["v2_spot"] + w[2] * zs["v3d"]
                dirs.append([float(x) for x in w])
            else:
                gains = {}
                for sign in (1., -1.):
                    c = choose(sign * feats[s][:, tune], rng)
                    gains[sign] = np.mean([m[cc, tune[j]].mean() - m[:, tune[j]].mean() for j, cc in enumerate(c)])
                sign = max(gains, key=gains.get)
                dirs.append(sign)
                score = sign * feats[s]
            c = choose(score[:, test], rng)
            for j, i in enumerate(test):
                chosen[i] = c[j]
        sets[s] = chosen
        info[s] = dirs
    own = [None] * n
    for i in np.flatnonzero(valid):
        own[i] = np.flatnonzero(m[:, i] == np.nanmax(m[:, i]))
    sets["v1_own_pick_UPPER_BOUND"] = own
    return sets, info, halves


def evaluate(m, stats, sets, valid, rng_seed=0):
    """Per scorer: per-sentence likelihood gain vector, BLEU gain with sentence-bootstrap intervals."""
    from signtranslator.eval.s0_metrics import bleu_from_statistics
    rng = np.random.default_rng(rng_seed)
    idx = np.flatnonzero(valid)
    out = {}
    mean_m = np.nanmean(m, 0)
    for s, chosen in sets.items():
        g = np.array([np.mean(m[chosen[i], i]) - mean_m[i] for i in idx])
        pick = np.array([rng.choice(chosen[i]) for i in idx])
        st_ch = stats[pick, idx]                                    # (n, 10)
        st_d = stats[:, idx]                                        # (D, n, 10)
        bleu = float(bleu_from_statistics(st_ch.sum(0)) - np.mean(bleu_from_statistics(st_d.sum(1))))
        bl, gl = [], []
        rr = np.random.default_rng(0)
        for _ in range(BOOT):
            r = rr.integers(0, len(idx), len(idx))
            gl.append(g[r].mean())
            bl.append(bleu_from_statistics(st_ch[r].sum(0)) - np.mean(bleu_from_statistics(st_d[:, r].sum(1))))
        out[s] = dict(likelihood_gain=float(g.mean()), likelihood_ci95=[float(np.percentile(gl, 2.5)), float(np.percentile(gl, 97.5))],
                      bleu_gain=bleu, bleu_ci95=[float(np.percentile(bl, 2.5)), float(np.percentile(bl, 97.5))], per_sentence=g)
    return out


def main():
    import sys
    from signtranslator.eval.s0_metrics import bleu_statistics
    arms = tuple(sys.argv[1:]) or ARMS
    data = load_all(arms)
    refs = data[arms[0]][1][0]["references"]
    result = dict(arms={}, boot=BOOT, splits=SPLITS)
    for arm in arms:
        m, hyps, wrist, feats, scale = build_features(arm, data)
        stats = np.array([bleu_statistics(h, refs) for h in hyps])
        valid = np.isfinite(m).all(0) & np.isfinite(feats["consensus"]).all(0)
        D, n = m.shape
        r = dict(sentences=int(valid.sum()), consensus_scale=scale)
        # within-sentence structure
        wm = within(m[:, valid])
        sigma_w = float(np.sqrt(np.nanmean(wm ** 2) * D / (D - 1)))
        r["sigma_w_likelihood"] = sigma_w
        r["v1_margin_mean"] = float(np.nanmean(m[:, valid]))
        rho = {}
        for s in SCORERS:
            wf = within(feats[s][:, valid])
            ok = np.isfinite(wf) & np.isfinite(wm)
            rho[s] = float(np.corrcoef(wf[ok], wm[ok])[0, 1])
        r["within_sentence_corr_with_v1_margin"] = rho
        r["expected_gain_rho_sigma_eK8"] = {s: float(abs(v) * sigma_w * E_K[8]) for s, v in rho.items()}
        # primary split (seed 0)
        sets, dirs, halves = simulate(arm, m, hyps, feats, refs, valid, 0)
        ev = evaluate(m, stats, sets, valid)
        own = ev["v1_own_pick_UPPER_BOUND"]["likelihood_gain"]
        prim = {}
        for s, e in ev.items():
            prim[s] = {k: v for k, v in e.items() if k != "per_sentence"}
            prim[s]["share_of_v1_own_pick"] = float(e["likelihood_gain"] / own) if own else None
            if s in dirs:
                prim[s]["tuned"] = dirs[s]
            # wrist of the chosen draw against the mean draw (ratio to the mean draw's wrist)
            idx = np.flatnonzero(valid)
            wc = np.array([np.nanmean(wrist[sets[s][i], i]) for i in idx])
            prim[s]["wrist_chosen_over_mean_draw"] = float(np.nanmean(wc) / np.nanmean(wrist[:, idx]))
        r["split_seed0"] = prim
        # 20 seeded splits: held-out likelihood and BLEU gains (point estimates)
        many = {s: dict(lik=[], bleu=[]) for s in list(SCORERS) + ["mix3", "v1_own_pick_UPPER_BOUND"]}
        for seed in range(SPLITS):
            sets_k, _, _ = simulate(arm, m, hyps, feats, refs, valid, seed)
            from signtranslator.eval.s0_metrics import bleu_from_statistics
            idx = np.flatnonzero(valid)
            rng = np.random.default_rng(seed)
            mean_m = np.nanmean(m, 0)
            for s, chosen in sets_k.items():
                many[s]["lik"].append(float(np.mean([np.mean(m[chosen[i], i]) - mean_m[i] for i in idx])))
                pick = np.array([rng.choice(chosen[i]) for i in idx])
                many[s]["bleu"].append(float(bleu_from_statistics(stats[pick, idx].sum(0)) - np.mean(bleu_from_statistics(stats[:, idx].sum(1)))))
        r["splits_0_19"] = {s: dict(lik_mean=float(np.mean(v["lik"])), lik_min=float(np.min(v["lik"])), lik_max=float(np.max(v["lik"])),
                                    bleu_mean=float(np.mean(v["bleu"])), bleu_min=float(np.min(v["bleu"])), bleu_max=float(np.max(v["bleu"])))
                            for s, v in many.items()}
        # K-curve for the best non-v1 scorer and own pick: random subsets of K draws (expected direction fixed by split 0 tuning)
        # ---- lever 3: within-sentence slope of m on seam features (sentence fixed effects) ----
        lev3 = {}
        for s in ("seam_pos", "seam_vel", "seam_hand"):
            ok_s = valid & np.isfinite(feats[s]).all(0)
            X, Y = within(feats[s][:, ok_s]), within(m[:, ok_s])
            sd = float(np.sqrt(np.mean(X ** 2) * D / (D - 1)))
            slope = float((X * Y).sum() / (X ** 2).sum())
            rr = np.random.default_rng(0)
            bs = []
            for _ in range(BOOT):
                c = rr.integers(0, X.shape[1], X.shape[1])
                bs.append((X[:, c] * Y[:, c]).sum() / (X[:, c] ** 2).sum())
            ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
            # achievable reduction within 8 draws: the min-seam draw against the mean draw
            red = float(np.mean(np.nanmin(feats[s][:, ok_s], 0) - np.nanmean(feats[s][:, ok_s], 0)))
            lev3[s] = dict(sentences=int(ok_s.sum()), slope_per_unit=slope, slope_ci95=ci, within_sd=sd, slope_per_within_sd=slope * sd,
                           slope_per_within_sd_ci95=[c * sd for c in ci], best_of_8_reduction=red, projected_gain_best_of_8=float(slope * red),
                           projected_gain_ci95=sorted([float(ci[0] * red), float(ci[1] * red)]), feature_mean=float(np.nanmean(feats[s][:, ok_s])))
        r["lever3"] = lev3
        result["arms"][arm] = r
        check_rss()
        print(f"{arm} done, peak rss {rss_gb():.2f} GB", flush=True)
        np.savez(OUT / f"lever23_features_{arm}.npz", m=m, **{f"f_{k}": v for k, v in feats.items()}, wrist=wrist, valid=valid)
    write_json(f"lever23_{'_'.join(arms)}.json", result)


if __name__ == "__main__":
    main()
