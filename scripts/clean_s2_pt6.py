"""Clean retrain stage 2, pre-test PT6 (reports/clean_retrain_s2_prep_bars.md, committed e72a41f before this ran).

Variance components from stored reads and a simulation of the stage-2 read's conditions under C = W, to set the size
(captions N x draws K) and decide the pre-test's bar: P(at least GO-ADEQUATE | C = W) >= 0.80 at a size whose
recomputed stage-2 cost is within $130. Report only: reads stored per-sentence rows, runs no model or instrument.

**Sources** (each payload's SHA-256 is recorded by ``extract``):
- W5's 24 fresh word draws on D20 (draws 9-32, ``levers23-w5/plan.json`` -> each draw's *official* arm shard): one arm
  (W14b, best of 16 by v3d, gains on, r10), the same form in every draw. Not prior-vs-prior and not form-vs-form: a
  single arm repeated, so it gives one arm's draw-to-draw variance (within-sentence ``sigma_e`` and the draw-common
  ``sigma_g``). A paired C - W read with independent draws of two priors has twice each.
- The one-draw pair ``phase-a/a8-r16-r10`` (R16, one sample per entry) against ``phase-a/a0-w14b-r10`` (W14b, one sample),
  D20, reference length: the prior-against-prior per-sentence differences; the prior x caption interaction is what is
  left after removing two arms' draw noise. ``a0``'s own margin over blank is W's one-sample margin (D20; weak, plan 5.2).
  ``phase-a/a4-w14b-n16-r10`` (best of 16 from the same cache) minus a0 is the D20 best-of-16 gain.
- The lexical-miss confirmation read's 32 draws (``lexical-miss-confirm/draws/draw201-232``): 2,216 fresh OpenASL
  captions, form R+P+L at T* (predicted timing), W14b words **best of 16 by v3d** (RC0 candidate v4's words). No stored
  OpenASL read with one sample per entry exists, so this read gives the OpenASL structure (video clustering, draw
  components, wrist levels) and, minus the D20 best-of-16 gain, an *estimate* of W's one-sample margin there.
- ``phase-a/a5-r16-vs-w14b-r10.json``: the word-level paired top-5 interval (recogniser v3d; W1's reader is v2).

**Model** (per metric, per sentence s of video j, draw k): X = mu + c_s + g_k + e_sk, c_s = b_j + w_s with video
share ``icc``. A paired C - W metric has ``sigma_c`` = the prior x caption interaction, ``sigma_g`` and ``sigma_e``
sqrt(2) times one arm's. The read's bounds as the plan states them: the t interval over the K draw means and the
two-way (videos x draws) bound; the two-way bootstrap is approximated by its normal form
SE^2 = var(video means) / V + var(draw means) / K (checked against the real two-way bootstrap in the tests).

Subcommands: ``extract --out DIR`` (R2 -> compact rows, DIR/sources.json) and ``run --rows DIR --output FILE``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re

import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

O = "acquisition/2026-10-17-v1/youtube-asl-v1/round20"
W5_PLAN = f"{O}/levers23-w5/plan.json"
PHASE_A = {"a0": f"{O}/phase-a/a0-w14b-r10-shard0.json", "a8": f"{O}/phase-a/a8-r16-r10-shard0.json",
           "a4n16": f"{O}/phase-a/a4-w14b-n16-r10-shard0.json"}
PHASE_A_REPORTS = {"a0": f"{O}/phase-a/a0-w14b-r10.json", "a8": f"{O}/phase-a/a8-r16-r10.json"}
A5_WORDS = f"{O}/phase-a/a5-r16-vs-w14b-r10.json"
LC_DRAWS = tuple(range(201, 233))
LC_KEY = f"{O}/lexical-miss-confirm/draws/draw{{d}}/run-draw{{d}}.json"

SIZES = ((1600, 16), (1600, 24), (2400, 24), (1600, 32), (2400, 32), (3200, 32))   # the bar's order ("in order of cost")
PER_VIDEO = 2                      # S: at most 2 captions per video (plan 4.4); simulated as exactly 2
BAR = 0.80
BOUND_USD = 130.
L40S_USD = 1.09
CPU_USD = 2.
NI_MARGIN = -0.024                 # P (parity only)
BLEU_FLOOR = -0.50                 # G1
SPOT_FLOOR = -0.02                 # G2
W1_FLOOR = -0.05                   # W1
W1_ENTRIES, W1_SAMPLES = 600, 16
# W5's pinned real-signer span (w5_variant_verdict.SPAN, raw) and the project-wide wrist guard's delta (2.5% of width)
SPAN = {"pooled": (.85933, 1.54568), "left": (.90985, 1.61506), "right": (.79564, 1.60822)}
DELTA = {s: round(.025 * (hi - lo), 5) for s, (lo, hi) in SPAN.items()}
Z975 = 1.959963984540054


# ---- cost (plan section 4.1) -------------------------------------------------------------------------------------

FIXED_HOURS = {"S2-1 smoke": (1.0, 1.5), "S2-2 L11c leg": (2.1, 2.6), "S2-3 F12 leg (21k default .. 60k)": (3.2, 9.2),
               "S2-3 rc1-c training": (3.0, 5.0), "S2-4 word read W": (7.0, 8.0)}


def stage2_cost(captions: int, draws: int, entries: int = 1400, end: str = "upper") -> dict:
    """L40S hours and dollars of stage 2 at ``captions`` x ``draws`` (plan 4.1's arithmetic): the fixed steps, then S2-5 =
    the word cache (entries x 1 sample x 2K arm-draws / 2,892 samples per L40S-hour) + the reads (2 N K caption-forms at
    1.8 or 2.6 s each) + the canary (1 or 2 h); dollars at $1.09/h plus about $2 of CPU pod. ``end``: lower or upper."""
    if end not in ("lower", "upper"):
        raise ValueError("end is lower or upper")
    if captions <= 0 or draws <= 0 or entries <= 0:
        raise ValueError("captions, draws and entries must be positive")
    i = 0 if end == "lower" else 1
    fixed = sum(v[i] for v in FIXED_HOURS.values())
    cache = entries * 2 * draws / 2892.
    reads = 2 * captions * draws * (1.8, 2.6)[i] / 3600.
    canary = (1., 2.)[i]
    hours = fixed + cache + reads + canary
    return dict(hours=round(hours, 2), usd=round(hours * L40S_USD + CPU_USD, 2), s2_5_hours=round(cache + reads + canary, 2),
                cache_hours=round(cache, 2), read_hours=round(reads, 2), fixed_hours=round(fixed, 2), end=end, entries=entries)


# ---- components --------------------------------------------------------------------------------------------------

def _complete(X: np.ndarray, videos) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, float)
    if X.ndim != 2:
        raise ValueError("X is (draws, sentences)")
    ok = ~np.isnan(X).any(0)
    return X[:, ok], np.asarray(videos)[ok]


def video_icc(values: np.ndarray, videos) -> float:
    """One-way ANOVA intra-class correlation of ``values`` by video (unequal group sizes), clipped to [0, 1]."""
    _, inv = np.unique(np.asarray(videos), return_inverse=True)
    n = np.bincount(inv).astype(float)
    V, N = len(n), len(values)
    if V < 2 or V == N:
        return 0.
    means = np.bincount(inv, values) / n
    grand = values.mean()
    msb = (n * (means - grand) ** 2).sum() / (V - 1)
    msw = ((values - means[inv]) ** 2).sum() / (N - V)
    n0 = (N - (n ** 2).sum() / N) / (V - 1)
    icc = (msb - msw) / (msb + (n0 - 1) * msw) if msb + (n0 - 1) * msw > 0 else 0.
    return float(min(max(icc, 0.), 1.))


def components(X, videos) -> dict:
    """One arm's components of a (draws K, sentences N) matrix: mean; ``sigma_e`` the within-sentence SD across draws
    (pooled); ``sigma_g`` the draw-common SD (the draw means' variance beyond sigma_e^2 / N); ``sigma_c`` the caption SD
    (the caption means' variance beyond sigma_e^2 / K); ``icc`` the caption means' video share. Sentences with a missing
    reading in any draw are left out."""
    X, v = _complete(X, videos)
    K, N = X.shape
    if K < 2 or N < 2:
        raise ValueError("components need at least 2 draws and 2 sentences")
    cap, dm = X.mean(0), X.mean(1)
    se2 = ((X - cap) ** 2).sum() / ((K - 1) * N)
    sg2 = max(dm.var(ddof=1) - se2 / N, 0.)
    sc2 = max(cap.var(ddof=1) - se2 / K, 0.)
    return dict(mean=float(X.mean()), sigma_e=float(math.sqrt(se2)), sigma_g=float(math.sqrt(sg2)),
                sigma_c=float(math.sqrt(sc2)), icc=video_icc(cap, v), draw_mean_sd=float(dm.std(ddof=1)), N=int(N), K=int(K),
                videos=int(len(np.unique(v))))


def one_draw_caption_sd(x, sigma_e: float) -> float:
    """The caption-level SD of one arm read in a single draw: its per-sentence SD with one draw's noise removed."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    return float(math.sqrt(max(x.var(ddof=1) - sigma_e ** 2, 0.)))


def interaction_sd(d, sigma_e_arm: float) -> float:
    """The prior x caption interaction SD from one draw of per-sentence paired differences ``d`` of two priors: what is
    left of var(d) after two independent arms' draw noise (2 sigma_e^2)."""
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    return float(math.sqrt(max(d.var(ddof=1) - 2 * sigma_e_arm ** 2, 0.)))


def paired(arm: dict, sigma_int: float, icc: float) -> dict:
    """A paired C - W metric's components under C = W: mean 0, the interaction as its caption part, twice the arm's
    draw variances."""
    return dict(mu=0., sigma_c=sigma_int, icc=icc, sigma_g=math.sqrt(2) * arm["sigma_g"],
                sigma_e=math.sqrt(2) * arm["sigma_e"])


# ---- the read's bounds -------------------------------------------------------------------------------------------

def bounds_of(Y: np.ndarray, per_video: int = PER_VIDEO, K_axis: int = -1) -> dict:
    """Bounds of the mean of a (..., V, K) array of per-video sums (``per_video`` sentences each): the t interval over
    the K draw means and the two-way normal bound. Returns arrays of mean, t lower/upper, two-way lower/upper."""
    from scipy import stats
    V, K = Y.shape[-2], Y.shape[-1]
    N = V * per_video
    m = Y.sum(-2) / N                                         # (..., K) draw means
    vbar = Y.sum(-1) / (per_video * K)                        # (..., V) video means over draws
    mean = m.mean(-1)
    sd_m = m.std(-1, ddof=1)
    t = stats.t.ppf(.975, K - 1)
    se2 = np.sqrt(vbar.var(-1, ddof=1) / V + sd_m ** 2 / K)
    return dict(mean=mean, t_lo=mean - t * sd_m / math.sqrt(K), t_hi=mean + t * sd_m / math.sqrt(K),
                tw_lo=mean - Z975 * se2, tw_hi=mean + Z975 * se2, se_two_way=se2)


def simulate_reads(comp, N: int, K: int, sims: int, rng: np.random.Generator, per_video: int = PER_VIDEO,
                   chunk: int = 50) -> dict:
    """Simulated reads of one metric (``comp``: mu, sigma_c, icc, sigma_g, sigma_e) at N captions (per_video per video)
    and K draws: the bounds of ``bounds_of`` for each read. A list of comps (same length) is simulated jointly with the
    correlation matrices in each comp's ``rho`` (g, c, e; identity if absent)."""
    comps = comp if isinstance(comp, list) else [comp]
    M = len(comps)
    if N % per_video:
        raise ValueError("N must be a multiple of per_video")
    V = N // per_video

    def cov(name):
        s = np.array([c[f"sigma_{name}"] for c in comps])
        rho = np.asarray(comps[0].get("rho", {}).get(name, np.eye(M)), float)
        return rho * np.outer(s, s)
    icc = np.array([c["icc"] for c in comps])
    mu = np.array([c["mu"] for c in comps])
    Lg, Lc, Le = (np.linalg.cholesky(cov(x) + 1e-18 * np.eye(M)) for x in ("g", "c", "e"))
    out = {}
    done = 0
    while done < sims:
        n = min(chunk, sims - done)
        g = rng.standard_normal((n, K, M)) @ Lg.T                               # (n, K, M)
        zc = rng.standard_normal((n, V, per_video + 1, M)) @ Lc.T               # caption draws, shared and own parts
        b = zc[:, :, 0] * np.sqrt(icc)                                          # video part
        w = zc[:, :, 1:] * np.sqrt(1 - icc)                                     # sentence part
        C = per_video * b + w.sum(2)                                            # (n, V, M) video sums of c
        E = (rng.standard_normal((n, V, K, M)) @ Le.T) * math.sqrt(per_video)   # sums of e over the video's sentences
        Y = per_video * (mu + g)[:, None, :, :] + C[:, :, None, :] + E          # (n, V, K, M)
        Y = np.moveaxis(Y, -1, 1)                                               # (n, M, V, K)
        b_ = bounds_of(Y, per_video)
        for key, val in b_.items():
            out.setdefault(key, []).append(val)
        done += n
    return {k: np.concatenate(v, 0) for k, v in out.items()}                    # each (sims, M)


def two_way_bootstrap(Y: np.ndarray, per_video: int, B: int, rng: np.random.Generator) -> tuple[float, float]:
    """The percentile two-way bootstrap (videos and draws resampled with replacement) of the mean of a (V, K) array of
    per-video sums: (2.5th, 97.5th) percentiles. The read's real procedure; the simulation uses its normal form."""
    V, K = Y.shape
    wv = rng.multinomial(V, np.full(V, 1. / V), size=B)
    wk = rng.multinomial(K, np.full(K, 1. / K), size=B)
    means = np.einsum("bv,vk,bk->b", wv, Y, wk) / (wv.sum(1) * per_video * wk.sum(1))
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---- pass probabilities ------------------------------------------------------------------------------------------

def p_both_lower_above(sim: dict, floor: float, col: int = 0) -> float:
    return float(((sim["t_lo"][:, col] > floor) & (sim["tw_lo"][:, col] > floor)).mean())


def p_two_way_lower_above(sim: dict, floor: float, col: int = 0) -> float:
    return float((sim["tw_lo"][:, col] > floor).mean())


def side_rule(base: float, lo, hi, span: tuple, delta: float):
    """``wrist_guard_history.side_rule``'s decision on arrays of bounds: above the span, upper <= delta; below,
    lower >= -delta; inside, the arm's bounds within delta of the span."""
    bottom, top = span
    if base > top:
        return hi <= delta
    if base < bottom:
        return lo >= -delta
    return (hi <= (top - base) + delta) & (lo >= (bottom - base) - delta)


def p_wrist(sim: dict, bases: dict, sides=("pooled", "left", "right")) -> dict:
    holds = [side_rule(bases[s], sim["tw_lo"][:, i], sim["tw_hi"][:, i], SPAN[s], DELTA[s]) for i, s in enumerate(sides)]
    out = {s: float(h.mean()) for s, h in zip(sides, holds)}
    out["all"] = float(np.logical_and.reduce(holds).mean())
    return out


def p_bleu(sd_draw_arm: float, se_caption_500: float, N: int, K: int, sims: int, rng, scale_draw: bool = False) -> float:
    """G1 under C = W: the paired per-draw corpus BLEU difference (SD sqrt(2) x one arm's per-draw SD, not shrunk with N
    unless ``scale_draw``) and a caption part (the one-draw pair's sentence-bootstrap SE at 500, scaled 1/sqrt(N)), both
    normal; the two-way lower bound must be >= -0.50."""
    sd = math.sqrt(2) * sd_draw_arm * (math.sqrt(500 / N) if scale_draw else 1.)
    se_c = se_caption_500 * math.sqrt(500 / N)
    d = rng.normal(0., sd, (sims, K))
    c = rng.normal(0., se_c, sims)
    mean = d.mean(1) + c
    se = np.sqrt(d.var(1, ddof=1) / K + se_c ** 2)
    return float((mean - Z975 * se >= BLEU_FLOOR).mean())


def p_w1(se_at: float, entries_at: int, entries: int = W1_ENTRIES) -> float:
    """W1 under C = W: the paired per-entry top-5 difference's lower bound above -0.05, normal, SE scaled to ``entries``."""
    from scipy import stats
    se = se_at * math.sqrt(entries_at / entries)
    return float(stats.norm.cdf(-W1_FLOOR / se - Z975))


def joint(probabilities: dict, w2: float | None, n_guard: float | None) -> dict:
    """P(at least GO-ADEQUATE | C = W) as the product of A, G1, G2, G3 own, G4, W1, W2 and N (independent factors, the
    bar's rule). W2 and N default to flagged placeholders of 1.0 (no loss) until PT2 and PT8 give them."""
    f = dict(probabilities)
    f["W2"] = 1. if w2 is None else float(w2)
    f["N"] = 1. if n_guard is None else float(n_guard)
    value = 1.
    for k in ("A", "G1", "G2", "G3_own", "G4", "W1", "W2", "N"):
        value *= f[k]
    return dict(factors=f, p=round(value, 4), placeholders=[k for k, v in (("W2", w2), ("N", n_guard)) if v is None])


def choose_size(per_size: dict, w2: float | None = None, n_guard: float | None = None, entries: int = 1400,
                sizes=SIZES) -> dict:
    """The declared size: the first of ``sizes`` (cost order) whose joint P >= 0.80 and whose stage-2 cost (upper end)
    is within $130; otherwise a failure (hard stop)."""
    rows = []
    for n, k in sizes:
        j = joint(per_size[(n, k)], w2, n_guard)
        cost = stage2_cost(n, k, entries, "upper")
        rows.append(dict(captions=n, draws=k, p=j["p"], usd_upper=cost["usd"], within_bound=cost["usd"] <= BOUND_USD,
                         meets=j["p"] >= BAR and cost["usd"] <= BOUND_USD, placeholders=j["placeholders"]))
    chosen = next((r for r in rows if r["meets"]), None)
    return dict(rows=rows, chosen=chosen, passes=chosen is not None)


# ---- extraction (R2, read-only) ----------------------------------------------------------------------------------

def _store():
    from signtranslator.data.text_motion_dataset import R2Store
    return R2Store(os.environ)


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _d20_rows(clips, form, blank):
    out = {k: [] for k in ("margin", "specific", "spot", "wrist")}
    for c in clips:
        lk = c["likelihood"]
        own, bl = lk.get(form, [None])[0], lk.get(blank, [None])[0]
        mis = lk.get(form, [None, None])[1]
        out["margin"].append(np.nan if own is None or bl is None else own - bl)
        out["specific"].append(np.nan if own is None or mis is None else own - mis)
        sp = c["spotting"].get(form)
        r, rm = (sp or {}).get("own", {}).get("recall"), (sp or {}).get("mismatched", {}).get("recall")
        out["spot"].append(np.nan if r is None or rm is None else r - rm)
        ws = ((c.get("wrist_six") or {}).get(form, {}).get("raw", {}).get("pooled") if "@" in form
              else (c["motion"].get(form) or {}).get("wrist_speed"))
        out["wrist"].append(np.nan if ws is None else ws)
    return out


def extract(out_dir: Path) -> dict:
    store = _store()
    out_dir.mkdir(parents=True, exist_ok=True)
    sources, arrays = {}, {}
    raw = store.get(W5_PLAN); sources[W5_PLAN] = _sha(raw); plan = json.loads(raw)
    signs = None
    for d in sorted(plan["draws"], key=int):
        arm = plan["draws"][d]["arms"]["official"]
        raw = store.get(arm["shard_key"])
        if _sha(raw) != arm["shard_sha256"]:
            raise SystemExit(f"{arm['shard_key']}: not the SHA-256 W5's plan records")
        sources[arm["shard_key"]] = arm["shard_sha256"]
        clips = json.loads(raw)["clips"]
        s = [c["sign"] for c in clips]
        signs = signs or s
        if s != signs:
            raise SystemExit("W5 draws do not share the sentence order")
        for form, blank in (("core_crossfade@predicted", "blank@predicted"), ("core_crossfade", "blank")):
            for k, v in _d20_rows(clips, form, blank).items():
                arrays.setdefault(f"w5|{form}|{k}", []).append(v)
        rep = store.get(arm["report_key"])
        if _sha(rep) != arm["report_sha256"]:
            raise SystemExit(f"{arm['report_key']}: not the SHA-256 W5's plan records")
        sources[arm["report_key"]] = arm["report_sha256"]
        forms = json.loads(rep)["forms"]
        for form in ("core_crossfade", "core_crossfade@predicted"):
            arrays.setdefault(f"w5bleu|{form}", []).append([forms[form]["bleu"]])
    for name, key in PHASE_A.items():
        raw = store.get(key); sources[key] = _sha(raw)
        clips = json.loads(raw)["clips"]
        if [c["sign"] for c in clips] != signs:
            raise SystemExit(f"{key}: not D20 in W5's order")
        for k, v in _d20_rows(clips, "core_crossfade", "blank").items():
            arrays[f"{name}|core_crossfade|{k}"] = [v]
    bleu = {}
    for name, key in PHASE_A_REPORTS.items():
        raw = store.get(key); sources[key] = _sha(raw)
        rep = json.loads(raw)
        bleu[name] = rep["forms"]["core_crossfade"]["bleu"]
        comp = ((rep.get("comparators") or {}).get("a0-w14b-r10") or {})
        if comp:
            bleu[f"{name}_vs_a0"] = comp
    raw = store.get(A5_WORDS); sources[A5_WORDS] = _sha(raw)
    a5 = json.loads(raw)
    ids = None
    lc = {}
    for d in LC_DRAWS:
        key = LC_KEY.format(d=d)
        raw = store.get(key); sources[key] = _sha(raw)
        rows = [r for r in json.loads(raw)["rows"] if r["stratum"] == "natural"]
        del raw
        rid = [r["id"] for r in rows]
        ids = ids or rid
        if rid != ids:
            raise SystemExit("the confirmation read's draws do not share the caption order")
        for form in ("R+P", "R+P+L"):
            f = [r["forms"][form] for r in rows]
            get = lambda x, k: np.nan if x.get(k) is None else x[k]  # noqa: E731
            lc.setdefault(f"{form}|margin", []).append([get(x, "own") - get(x, "blank_own") for x in f])
            lc.setdefault(f"{form}|specific", []).append([get(x, "own") - get(x, "deranged") for x in f])
            lc.setdefault(f"{form}|spot", []).append([get(x, "recall") - get(x, "recall_mismatched") for x in f])
            for side in ("pooled", "left", "right"):
                lc.setdefault(f"{form}|wrist_{side}", []).append(
                    [np.nan if not x.get("wrist") or x["wrist"]["raw"].get(side) is None else x["wrist"]["raw"][side] for x in f])
    np.savez_compressed(out_dir / "d20_rows.npz", signs=np.array(signs), **{k: np.array(v, float) for k, v in arrays.items()})
    np.savez_compressed(out_dir / "lc_rows.npz", ids=np.array(ids), **{k: np.array(v, float) for k, v in lc.items()})
    meta = dict(sources=dict(sorted(sources.items())), phase_a_bleu=bleu, a5_words=a5)
    (out_dir / "sources.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    return meta


def openasl_video(caption_id: str) -> str:
    m = re.match(r"openasl-(.*)-\d\d:\d\d:\d\d\.\d+-\d\d:\d\d:\d\d\.\d+$", caption_id)
    if not m:
        raise ValueError(f"not an OpenASL caption id: {caption_id}")
    return m.group(1)


def how2sign_video(sign: str) -> str:
    """The YouTube video of a How2Sign clip id (``<video>_<n>-<m>-rgb_front``; video ids may hold ``_`` and ``-``)."""
    m = re.match(r"^(.+)_\d+-\d+-rgb_front$", sign)
    if not m:
        raise ValueError(f"not a How2Sign clip id: {sign}")
    return m.group(1)


# ---- the pre-test ------------------------------------------------------------------------------------------------

def estimate(rows_dir: Path) -> dict:
    """Every component the simulation needs, from the extracted rows (see the module docstring)."""
    D = np.load(rows_dir / "d20_rows.npz")
    L = np.load(rows_dir / "lc_rows.npz")
    meta = json.loads((rows_dir / "sources.json").read_text())
    vd = np.array([how2sign_video(s) for s in D["signs"]])
    vl = np.array([openasl_video(i) for i in L["ids"]])
    comp = {}
    for form in ("core_crossfade@predicted", "core_crossfade"):
        for m in ("margin", "specific", "spot", "wrist"):
            comp[f"w5|{form}|{m}"] = components(D[f"w5|{form}|{m}"], vd)
    for m in ("margin", "specific", "spot", "wrist_pooled", "wrist_left", "wrist_right"):
        comp[f"lc|R+P+L|{m}"] = components(L[f"R+P+L|{m}"], vl)
    one = lambda a, m: D[f"{a}|core_crossfade|{m}"][0]  # noqa: E731
    e_true = {m: comp[f"w5|core_crossfade|{m}"]["sigma_e"] for m in ("margin", "specific", "spot", "wrist")}
    pair = {m: one("a8", m) - one("a0", m) for m in ("margin", "specific", "spot", "wrist")}
    inter = {m: interaction_sd(pair[m], e_true[m]) for m in pair}
    # correlations of the three wrist readings (OpenASL) for G4's joint simulation: per component
    W = [L[f"R+P+L|wrist_{s}"] for s in ("pooled", "left", "right")]
    ok = ~np.isnan(np.stack(W)).any((0, 1))
    W = [w[:, ok] for w in W]
    cap = np.stack([w.mean(0) for w in W]); dm = np.stack([w.mean(1) for w in W])
    res = np.stack([(w - w.mean(0)).ravel() for w in W])
    rho = dict(g=np.corrcoef(dm).tolist(), c=np.corrcoef(cap).tolist(), e=np.corrcoef(res).tolist())
    bleu_arm = {f: float(np.std(D[f"w5bleu|{f}"][:, 0], ddof=1)) for f in ("core_crossfade", "core_crossfade@predicted")}
    a0_a8 = meta["phase_a_bleu"].get("a8_vs_a0") or {}
    a5 = meta["a5_words"]["all_samples"]["top5"]["difference"]
    est = dict(
        components={k: {kk: round(vv, 6) if isinstance(vv, float) else vv for kk, vv in v.items()} for k, v in comp.items()},
        a0=dict(margin=float(np.nanmean(one("a0", "margin"))), margin_sd=float(np.nanstd(one("a0", "margin"), ddof=1)),
                specific=float(np.nanmean(one("a0", "specific"))), specific_sd=float(np.nanstd(one("a0", "specific"), ddof=1))),
        best_of_16_gain_d20=dict(margin=float(np.nanmean(one("a4n16", "margin") - one("a0", "margin"))),
                                 specific=float(np.nanmean(one("a4n16", "specific") - one("a0", "specific")))),
        a8_minus_a0={m: dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v, ddof=1))) for m, v in pair.items()},
        interaction_sd=inter, wrist_rho=rho, bleu_arm_draw_sd=bleu_arm,
        bleu_pair_a8_a0=dict(a0=meta["phase_a_bleu"].get("a0"), a8=meta["phase_a_bleu"].get("a8"),
                             note="sentence bootstrap of a8 - a0 from the plan's record: +0.044 [-0.315, +0.391]"),
        w1_top5_a5=dict(ci95=a5["ci95"], n=a5["n"], se=(a5["ci95"][1] - a5["ci95"][0]) / (2 * Z975),
                        reader="recogniser v3d (W1's reader is v2)"),
        wrist_levels_lc={s: comp[f"lc|R+P+L|wrist_{s}"]["mean"] for s in ("pooled", "left", "right")},
    )
    return est


A8_A0_BLEU_CI = (-0.315, 0.391)       # docs/NEXT_PHASE_PLAN.md "Round 20 A5 sentence read": a8 - a0 paired BLEU


def scenario_inputs(est: dict, scenario: str) -> dict:
    """Per metric, the simulation components under C = W.
    - ``d20`` (the bar's primary): mu from a0 (W's one-sample margin, D20); the draw part from W5 (@predicted), the
      caption part from a0 (one arm) or a8 - a0 (the pair); video shares from the OpenASL read.
    - ``openasl_estimate``: mu = the confirmation read's best-of-16 R+P+L margin minus the D20 best-of-16 gain (an
      estimate, flagged); draw and caption parts of the arm from the confirmation read; the pair's interaction as d20.
    G4 reads the OpenASL read's wrist components and levels in both (the read's own set and form)."""
    c = est["components"]
    inter = est["interaction_sd"]
    icc = {m: c[f"lc|R+P+L|{m}"]["icc"] for m in ("margin", "specific", "spot")}
    if scenario == "d20":
        arm = {m: c[f"w5|core_crossfade@predicted|{m}"] for m in ("margin", "specific", "spot")}
        e_true = {m: c[f"w5|core_crossfade|{m}"]["sigma_e"] for m in ("margin", "specific")}
        mu = dict(margin=est["a0"]["margin"], specific=est["a0"]["specific"])
        sc = dict(margin=math.sqrt(max(est["a0"]["margin_sd"] ** 2 - e_true["margin"] ** 2, 0.)),
                  specific=math.sqrt(max(est["a0"]["specific_sd"] ** 2 - e_true["specific"] ** 2, 0.)))
    elif scenario == "openasl_estimate":
        arm = {m: c[f"lc|R+P+L|{m}"] for m in ("margin", "specific", "spot")}
        gain = est["best_of_16_gain_d20"]
        mu = dict(margin=arm["margin"]["mean"] - gain["margin"], specific=arm["specific"]["mean"] - gain["specific"])
        sc = dict(margin=arm["margin"]["sigma_c"], specific=arm["specific"]["sigma_c"])
    else:
        raise ValueError(scenario)
    single = lambda m: dict(mu=mu[m], sigma_c=sc[m], icc=icc[m], sigma_g=arm[m]["sigma_g"], sigma_e=arm[m]["sigma_e"])  # noqa: E731
    wr = [paired(c[f"lc|R+P+L|wrist_{s}"], inter["wrist"], c[f"lc|R+P+L|wrist_{s}"]["icc"]) for s in ("pooled", "left", "right")]
    for w in wr:
        w["rho"] = est["wrist_rho"]
    return dict(P=paired(arm["margin"], inter["margin"], icc["margin"]), A=single("margin"),
                G2=paired(arm["spot"], inter["spot"], icc["spot"]), G3_own=single("specific"), G4=wr)


def run(rows_dir: Path, sims: int = 4000, seed: int = 0, entries: int = 1400, w2=None, n_guard=None) -> dict:
    est = estimate(rows_dir)
    rng = np.random.default_rng(seed)
    bleu_sd = est["bleu_arm_draw_sd"]["core_crossfade@predicted"]
    bleu_se500 = (A8_A0_BLEU_CI[1] - A8_A0_BLEU_CI[0]) / (2 * Z975)
    w1 = p_w1(est["w1_top5_a5"]["se"], est["w1_top5_a5"]["n"])
    out = dict(kind="clean-s2-pt6", bar="reports/clean_retrain_s2_prep_bars.md (e72a41f): P(at least GO-ADEQUATE | C = W) "
               ">= 0.80 at a size whose recomputed stage-2 cost is within $130", seed=seed, sims=sims, entries=entries,
               estimates=est, scenarios={},
               sources=json.loads((rows_dir / "sources.json").read_text())["sources"])
    for scenario in ("d20", "openasl_estimate"):
        inp = scenario_inputs(est, scenario)
        per_size, detail = {}, {}
        for n, k in SIZES:
            r = {}
            sim = simulate_reads(inp["P"], n, k, sims, rng)
            r["P_parity"] = p_both_lower_above(sim, NI_MARGIN)
            r["P_parity_t_only"] = float((sim["t_lo"][:, 0] > NI_MARGIN).mean())
            sim = simulate_reads(inp["A"], n, k, sims, rng)
            r["A"] = p_both_lower_above(sim, 0.)
            sim = simulate_reads(inp["G2"], n, k, sims, rng)
            r["G2"] = p_two_way_lower_above(sim, SPOT_FLOOR)
            sim = simulate_reads(inp["G3_own"], n, k, sims, rng)
            r["G3_own"] = p_both_lower_above(sim, 0.)
            sim = simulate_reads(inp["G4"], n, k, sims, rng)
            g4 = p_wrist(sim, est["wrist_levels_lc"])
            r["G4"], r["G4_sides"] = g4["all"], g4
            # sensitivity (report only): W's level just inside the span (0.01 below each top) instead of the OpenASL
            # read's levels, which lie above it on pooled and left
            r["G4_if_level_inside_by_0.01"] = p_wrist(sim, {s: SPAN[s][1] - .01 for s in SPAN})["all"]
            r["G1"] = p_bleu(bleu_sd, bleu_se500, n, k, sims, rng)
            r["G1_draw_sd_scaled"] = p_bleu(bleu_sd, bleu_se500, n, k, sims, rng, scale_draw=True)
            r["W1"] = w1
            per_size[(n, k)] = {f: r[f] for f in ("A", "G1", "G2", "G3_own", "G4", "W1")}
            detail[f"{n}x{k}"] = dict(r, cost_upper=stage2_cost(n, k, entries, "upper"), cost_lower=stage2_cost(n, k, 1100, "lower"),
                                      joint_without_w2_n=joint(per_size[(n, k)], None, None)["p"])
        out["scenarios"][scenario] = dict(inputs=inp, sizes=detail, choice=choose_size(per_size, w2, n_guard, entries))
    out["notes"] = [
        "W2 and N enter as placeholders of 1.0 (flagged in each choice row) until PT2 and PT8 give them; they can only lower P.",
        "No stored OpenASL read with one sample per entry exists: the OpenASL reads (timed vocabulary, T*, meaning pack, lexical "
        "miss, its confirmation, stacked) used best-of-16 caches chosen by v3d. openasl_estimate's mu is the confirmation read's "
        "best-of-16 R+P+L margin minus the D20 best-of-16 gain (a4n16 - a0): an estimate, not a measurement.",
        "The draw components come from best-of-16 draws; one sample per entry may vary more between draws (unmeasured).",
        "G4 is the paired wrist guard of lexical_miss_confirm_read (side rule, delta 2.5% of W5's span) applied to C - W with "
        "independent draws of the two priors: the draw-common wrist component (sigma_g 0.031-0.045 per arm on OpenASL) does not "
        "cancel as it does in a form-against-form read on shared draws, and it does not shrink with captions.",
        "The prior x caption interaction is what a8 - a0 leaves after two arms' best-of-16 draw noise; it is 0 for the specific "
        "margin and the wrist (all of a8 - a0's spread is draw noise at that level) and 0.092 for the margin.",
        "G1 uses D20's per-draw BLEU SD (W5, @predicted) unshrunk with N and a8 - a0's sentence-bootstrap SE scaled 1/sqrt(N); W1 "
        "uses the A5 word read's top-5 SE (recogniser v3d, not v2).",
        "Guards are independent factors (the bar's rule); A and G3 own are correlated in truth, so the product is conservative there.",
    ]
    out["primary"] = "d20"
    out["passes_primary"] = out["scenarios"]["d20"]["choice"]["passes"]
    return out


# ---- round 2 (reports/clean_retrain_s2_rule_bars.md, d2aa3fb): per-arm wrist WA, S = 1,223, W from PT9 ----------------

SPAN_3HZ = {"pooled": (.72822, 1.36361), "left": (.77157, 1.39871), "right": (.67013, 1.28867)}   # w5_variant_verdict.SPAN["3hz"]
S_CAPTIONS = 1223                       # PT5: every caption the unread pool supplies at <= 2 per video (D5)
SIM_CAPTIONS = 1222                     # simulated as 611 videos x 2 (the simulation needs a whole number of videos)
ROUND2_DRAWS = (16, 24, 32)
WA_SIDES = ("pooled", "left", "right")


def wa_holds(sim: dict, spans: dict, scale: float = 1., sides=WA_SIDES) -> np.ndarray:
    """WA on simulated single-arm wrist reads (columns = sides): each side's two-way 95% interval, times ``scale`` (3 Hz
    readings as raw x their measured ratio), inside its span."""
    ok = [(sim["tw_lo"][:, i] * scale >= spans[s][0]) & (sim["tw_hi"][:, i] * scale <= spans[s][1]) for i, s in enumerate(sides)]
    return np.logical_and.reduce(ok)


def p_wa(sim: dict, ratio_3hz: dict) -> dict:
    """P(WA) at raw (W5 raw span) and at 3 Hz (raw bounds x the side's 3 Hz / raw level ratio, W5 3 Hz span), jointly."""
    raw = wa_holds(sim, SPAN)
    hz3 = np.logical_and.reduce([(sim["tw_lo"][:, i] * ratio_3hz[s] >= SPAN_3HZ[s][0]) & (sim["tw_hi"][:, i] * ratio_3hz[s] <= SPAN_3HZ[s][1])
                                 for i, s in enumerate(WA_SIDES)])
    return dict(raw=float(raw.mean()), hz3=float(hz3.mean()), all=float((raw & hz3).mean()))


def round2_inputs(est: dict, pt9: dict, adjust_specific: bool = True) -> dict:
    """Components under C = W for round 2: A and G3 own centred on PT9's one-sample estimates (margin, specific), spread
    as the OpenASL confirmation read's arm; WA a single arm centred on PT9's one-sample wrist levels with the OpenASL
    read's wrist components and side correlations; P and G2 as round 1's openasl_estimate."""
    base = scenario_inputs(est, "openasl_estimate")
    c = est["components"]
    gain = est["best_of_16_gain_d20"]
    mu_margin = pt9["w_clean_one_sample_estimate"]["margin"]
    mu_specific = pt9["w_clean_specific"]["level"] - (gain["specific"] if adjust_specific else 0.)   # PT10: measured, no adjustment
    arm = {m: c[f"lc|R+P+L|{m}"] for m in ("margin", "specific")}
    single = lambda m, mu: dict(mu=mu, sigma_c=arm[m]["sigma_c"], icc=arm[m]["icc"], sigma_g=arm[m]["sigma_g"],  # noqa: E731
                                sigma_e=arm[m]["sigma_e"])
    lv = pt9["w_clean_one_sample_estimate"]["wrist"]
    wr = []
    for s in WA_SIDES:
        w = c[f"lc|R+P+L|wrist_{s}"]
        wr.append(dict(mu=lv[f"raw/{s}"], sigma_c=w["sigma_c"], icc=w["icc"], sigma_g=w["sigma_g"], sigma_e=w["sigma_e"],
                       rho=est["wrist_rho"]))
    ratio = {s: lv[f"3hz/{s}"] / lv[f"raw/{s}"] for s in WA_SIDES}
    return dict(P=base["P"], G2=base["G2"], A=single("margin", mu_margin), G3_own=single("specific", mu_specific), WA=wr,
                ratio_3hz=ratio, mu=dict(margin=mu_margin, specific=mu_specific, wrist={s: lv[f"raw/{s}"] for s in WA_SIDES}))


def joint2(f: dict, w2: float, n_guard: float) -> float:
    value = float(w2) * float(n_guard)
    for k in ("A", "G1", "G2", "G3_own", "WA", "W1"):
        value *= f[k]
    return value


def run_round2(rows_dir: Path, pt9: dict, sims: int = 4000, seed: int = 0, entries: int = 821, w2: float = .75,
               n_guard: float = 1., adjust_specific: bool = True) -> dict:
    est = estimate(rows_dir)
    rng = np.random.default_rng(seed)
    bleu_sd = est["bleu_arm_draw_sd"]["core_crossfade@predicted"]
    bleu_se500 = (A8_A0_BLEU_CI[1] - A8_A0_BLEU_CI[0]) / (2 * Z975)
    w1 = p_w1(est["w1_top5_a5"]["se"], est["w1_top5_a5"]["n"])
    inp = round2_inputs(est, pt9, adjust_specific)
    rows, n = [], SIM_CAPTIONS
    for k in ROUND2_DRAWS:
        r = {}
        sim = simulate_reads(inp["P"], n, k, sims, rng)
        r["P_parity"] = p_both_lower_above(sim, NI_MARGIN)
        sim = simulate_reads(inp["A"], n, k, sims, rng)
        r["A"] = p_both_lower_above(sim, 0.)
        sim = simulate_reads(inp["G2"], n, k, sims, rng)
        r["G2"] = p_two_way_lower_above(sim, SPOT_FLOOR)
        sim = simulate_reads(inp["G3_own"], n, k, sims, rng)
        r["G3_own"] = p_both_lower_above(sim, 0.)
        sim = simulate_reads(inp["WA"], n, k, sims, rng)
        wa = p_wa(sim, inp["ratio_3hz"])
        r["WA"], r["WA_detail"] = wa["all"], wa
        r["G1"] = p_bleu(bleu_sd, bleu_se500, n, k, sims, rng)
        r["W1"], r["W2"], r["N"] = w1, w2, n_guard
        r["joint"] = round(joint2(r, w2, n_guard), 4)
        cost = stage2_cost(S_CAPTIONS, k, entries, "upper")
        rows.append(dict(captions=S_CAPTIONS, draws=k, **{kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()},
                         usd_upper=cost["usd"], within_bound=cost["usd"] <= BOUND_USD,
                         meets=r["joint"] >= BAR and cost["usd"] <= BOUND_USD))
    chosen = next((x for x in rows if x["meets"]), None)
    return dict(kind="clean-s2-pt6-round2", bar="reports/clean_retrain_s2_rule_bars.md (d2aa3fb) PT6: P(at least GO-ADEQUATE | "
                "C = W) >= 0.80 at the smallest K whose stage-2 cost is <= $130", seed=seed, sims=sims, entries=entries,
                inputs={k: v for k, v in inp.items()}, rows=rows, chosen=chosen, passes=chosen is not None,
                notes=["S has 1,223 captions in 633 videos; simulated as 611 videos x 2 (1,222).",
                       "W's margin, specific margin and wrist levels are PT9's W-clean measurements on the spent development set, "
                       "adjusted to one sample with D20's a0 against a4 n16 (margin -0.048, specific -0.0455, wrist x a0/a4 pooled).",
                       "Spreads (sigma_c, icc, sigma_g, sigma_e, side correlations) are the OpenASL confirmation read's best-of-16 "
                       "arm components; one-sample draws may vary more (unmeasured).",
                       "WA at 3 Hz is simulated as the raw reads scaled by PT9's measured 3 Hz / raw level ratio per side.",
                       "W2 = 0.75 (round 1's independent-arm estimate from PT2's per-entry SD); N = 1.0 (PT8).",
                       "Guards are independent factors; A and G3 own are positively correlated in truth, so the product is conservative."],
                estimates=est)


def p_a_at(rows_dir: Path, pt9: dict, mu: float, ks=ROUND2_DRAWS, sims: int = 4000, seed: int = 0) -> dict:
    """P(A passes) when C's own margin over blank is ``mu`` (PT10: W's measured one-sample margin - 0.025), per K, with
    round 2's A components (the OpenASL read's arm spreads)."""
    est = estimate(rows_dir)
    inp = round2_inputs(est, pt9, adjust_specific=False)
    rng = np.random.default_rng(seed)
    return {str(k): round(p_both_lower_above(simulate_reads(dict(inp["A"], mu=mu), SIM_CAPTIONS, k, sims, rng), 0.), 4) for k in ks}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("extract"); e.add_argument("--out", required=True)
    r = sub.add_parser("run")
    r.add_argument("--rows", required=True); r.add_argument("--output", required=True)
    r.add_argument("--sims", type=int, default=4000); r.add_argument("--seed", type=int, default=0)
    r.add_argument("--entries", type=int, default=1400)
    r.add_argument("--w2", type=float, help="P(W2 passes | C = W) from PT2 (default: placeholder 1.0, flagged)")
    r.add_argument("--n-guard", type=float, help="P(N passes | C = W) from PT8 (default: placeholder 1.0, flagged)")
    r2 = sub.add_parser("run2")
    r2.add_argument("--rows", required=True); r2.add_argument("--pt9", required=True); r2.add_argument("--output", required=True)
    r2.add_argument("--sims", type=int, default=4000); r2.add_argument("--seed", type=int, default=0)
    r2.add_argument("--entries", type=int, default=821)
    a = ap.parse_args(argv)
    if a.cmd == "extract":
        meta = extract(Path(a.out))
        print(json.dumps({"sources": len(meta["sources"])}))
        return 0
    if a.cmd == "run2":
        out = run_round2(Path(a.rows), json.loads(Path(a.pt9).read_text()), a.sims, a.seed, a.entries)
        Path(a.output).write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
        print(json.dumps(dict(chosen=out["chosen"], rows=[(r["draws"], r["joint"], r["A"], r["WA"], r["usd_upper"]) for r in out["rows"]])))
        return 0
    out = run(Path(a.rows), a.sims, a.seed, a.entries, a.w2, a.n_guard)
    Path(a.output).write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    for s, v in out["scenarios"].items():
        print(s, json.dumps(v["choice"]["chosen"]), [(r["captions"], r["draws"], r["p"]) for r in v["choice"]["rows"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
