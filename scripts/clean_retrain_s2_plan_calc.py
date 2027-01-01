"""Clean retrain stage 2 planning numbers (report only; decides nothing; reads no data, instrument or model).

Writes ``reports/clean_retrain_stage2_plan_calc.json`` with three blocks used by
``docs/research/clean_retrain_stage2_plan.md``:

1. ``exposure``: how often the prior sees each isolated-word training clip under W14b's chain (L11c -> F12 -> W14b) and
   under the same recipe on the clean mix, from the recorded step counts, batch size and corpus weights
   (``training-runs/<run>/run.json``) and the per-corpus train record counts (``reports/release_licence_audit.md`` section
   2 row 5; ``reports/clean_retrain_stage1.md`` section 1). ``WeightedRandomSampler`` draws a record with probability
   proportional to its corpus weight (``scripts/train_motion_tokens.py`` lines 542-545), so a clip of corpus c is seen
   ``steps * batch * w_c / sum_k(n_k * w_k)`` times in expectation.
2. ``power``: P(pass) of the stage-2 sentence read's parity primary (non-inferiority of the paired v1 margin at -0.024
   nats), requiring both the t interval over K draw means and a two-way normal bound (draw plus fixed-caption variance),
   by Monte Carlo under two variance models (``VARIANCE_MODELS``; see the comment there). The optimistic model's full
   1/sqrt(N) scaling of the draw SD is not consistent with its own caption figure (review 2): it overstates power, so
   the two models bracket the truth only loosely; PT6 replaces both with measured components.
3. ``forecast``: a Monte Carlo sum of triangular component deltas (v1 likelihood margin over blank, clean build minus RC0
   v6). Each component's (low, mode, high) and its source are listed in ``COMPONENTS``. It is a planning forecast with
   stated assumptions (independence, additivity), not a measurement.

Run: ``OMP_NUM_THREADS=1 nice python scripts/clean_retrain_s2_plan_calc.py`` (about 1 min; numpy and scipy).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

BATCH = 64  # every prior run.json: args.batch_size

# Per-corpus train records. W14b chain: round10 (L11c, F12) and round14b (W14b); release_licence_audit.md section 2 rows
# 5, 5a. Clean: round10's own records of the clean corpora; How2Sign restricted to c02 (17,945 of round10's 18,289 =
# c02 17,945 + c04 344, reports/clean_retrain_stage1.md section 1).
ROUND10 = {"youtube": 99_918, "how2sign": 18_289, "asllvd": 5_155, "rit": 5_295, "wlasl": 1_045, "plans": 1_652}
ROUND14B = dict(ROUND10, semlex=26_698)
CLEAN = {"how2sign": 17_945, "asllvd": 5_155, "rit": 5_295, "plans": 1_652}

# (steps, corpus weights) from each run.json's args (weights not listed are 1; a repeated flag keeps the last value).
L11C = (20_000, {"asllvd": 60, "rit": 60, "wlasl": 60})      # used to step 20000 (F12's init_key)
F12 = (60_000, {"asllvd": 3, "rit": 3, "wlasl": 3})
W14B = (30_000, {"asllvd": 3, "rit": 3, "wlasl": 3, "semlex": 2})

NI_MARGIN = -0.024
A5_SD_500 = 0.0245


def views_per_clip(counts: dict, steps: int, weights: dict, corpus: str) -> float:
    total = sum(n * weights.get(c, 1) for c, n in counts.items())
    return steps * BATCH * weights.get(corpus, 1) / total


def share(counts: dict, weights: dict, corpora: tuple) -> float:
    total = sum(n * weights.get(c, 1) for c, n in counts.items())
    return sum(counts[c] * weights.get(c, 1) for c in corpora if c in counts) / total


def exposure() -> dict:
    words = ("asllvd", "rit", "wlasl", "semlex")
    legs_w14b = [("L11c", ROUND10, L11C), ("F12", ROUND10, F12), ("W14b", ROUND14B, W14B)]
    out = {"w14b_chain": {}, "clean_recipe": {}, "clean_epoch_matched": {}}
    tot = 0.0
    for name, counts, (steps, w) in legs_w14b:
        v = views_per_clip(counts, steps, w, "asllvd")
        tot += v
        out["w14b_chain"][name] = {"steps": steps, "asllvd_clip_views": round(v, 1),
                                   "word_share_of_draws": round(share(counts, w, words), 3)}
    out["w14b_chain"]["total_asllvd_clip_views"] = round(tot, 1)
    # Clean, recipe-matched: the same legs on the clean mix (no Sem-Lex, so the W14b leg only continues training).
    tot_c = 0.0
    for name, (steps, w) in (("L11c", L11C), ("F12", F12), ("W14b", W14B)):
        v = views_per_clip(CLEAN, steps, w, "asllvd")
        tot_c += v
        out["clean_recipe"][name] = {"steps": steps, "asllvd_clip_views": round(v, 1),
                                     "word_share_of_draws": round(share(CLEAN, w, words), 3)}
    out["clean_recipe"]["total_asllvd_clip_views"] = round(tot_c, 1)
    out["clean_recipe"]["total_without_W14b_leg"] = round(
        views_per_clip(CLEAN, *L11C, "asllvd") + views_per_clip(CLEAN, *F12, "asllvd"), 1)
    # Epoch-matched: L11c leg unchanged; F12 leg shortened so the total equals the W14b chain's total.
    l11 = views_per_clip(CLEAN, *L11C, "asllvd")
    per_step = views_per_clip(CLEAN, 1, F12[1], "asllvd")
    f12_steps = int(round((tot - l11) / per_step, -3))
    out["clean_epoch_matched"] = {"L11c_steps": L11C[0], "F12_steps": f12_steps,
                                  "total_asllvd_clip_views": round(l11 + f12_steps * per_step, 1)}
    out["ratio_clean_recipe_to_w14b_chain"] = round(tot_c / tot, 2)
    out["ratio_clean_no_w14b_leg_to_w14b_chain"] = round(out["clean_recipe"]["total_without_W14b_leg"] / tot, 2)
    return out


# Variance models for a paired prior-against-prior v1 margin difference (no multi-draw prior-against-prior read exists).
# A draw's mean difference = true delta + c + e_draw, with c ~ N(0, SIGMA_C^2 / N) fixed by the caption set (it does not
# average out over draws) and e_draw ~ N(0, sd_draw^2). Sources: A5 (added words, 8 draws, 500 D20 sentences) has a
# between-draw SD of 0.0245 (release_licence_audit.md 4.2); the one-draw R16-against-W14b read on D20 (500 sentences) has
# a per-sentence bootstrap interval [-0.011, +0.037] (plan 'Round 20 A5 sentence read'), SE 0.0122, i.e. a per-caption SD
# of about 0.27 for one draw, an upper bound on SIGMA_C. The independent reviewer's split of the same figures gives 0.19.
VARIANCE_MODELS = {
    "optimistic": {"sd_draw_500": A5_SD_500, "draw_sd_scales_with_captions": True, "sigma_c": 0.19},
    "conservative": {"sd_draw_500": A5_SD_500, "draw_sd_scales_with_captions": False, "sigma_c": 0.27},
}


def _pass(rng, delta, n, k, model, sims):
    """P(both the t interval over draws and the two-way normal bound exceed the margin), by simulation."""
    from scipy import stats  # noqa: PLC0415  (scipy is in the project venv)
    m = VARIANCE_MODELS[model]
    sd_draw = m["sd_draw_500"] * (math.sqrt(500 / n) if m["draw_sd_scales_with_captions"] else 1.0)
    se_c = m["sigma_c"] / math.sqrt(n)
    delta = np.broadcast_to(np.asarray(delta, dtype=float), (sims,))
    c = rng.normal(0.0, se_c, size=sims)
    x = rng.normal((delta + c)[:, None], sd_draw, size=(sims, k))
    mean, s = x.mean(1), x.std(1, ddof=1)
    lb_t = mean - stats.t.ppf(0.975, k - 1) * s / math.sqrt(k)
    lb_two = mean - 1.959964 * np.sqrt(s ** 2 / k + se_c ** 2)
    return float(((lb_t > NI_MARGIN) & (lb_two > NI_MARGIN)).mean())


def power(rng: np.random.Generator, sims: int = 20_000) -> dict:
    rows = []
    for model in VARIANCE_MODELS:
        for n in (800, 1600, 2400):
            for k in (8, 12, 16):
                for delta in (0.0, -0.005, -0.010, -0.015, -0.020, -0.024):
                    rows.append({"model": model, "captions": n, "draws": k, "true_delta": delta,
                                 "p_pass": round(_pass(rng, delta, n, k, model, sims), 3)})
    return {"ni_margin": NI_MARGIN, "variance_models": VARIANCE_MODELS, "rows": rows,
            "note": "P(primary passes): t interval over draw means AND a two-way normal bound (draw + caption variance). "
                    "Captions are assumed independent; clustering by video (<= 2 per video) is left to PT6."}


# Component deltas of the v1 likelihood margin over blank at predicted timing, clean build minus RC0 v6 (nats).
COMPONENTS = {
    "tokenizer_Tc_prime": {
        "tri": (-0.030, -0.013, 0.009),
        "source": "stage 1b P: T-c' - d2 round trip -0.0026 [-0.0144, +0.0087] overall, but -0.013 on c03, the 107 clips "
                  "v1 never trained on (reports/clean_retrain_stage1b.md 5.2; stage 1 audit finding 1): mode -0.013",
    },
    "prior_data_loss": {
        "tri": (-0.040, -0.010, 0.010),
        "source": "unmeasured (YouTube never ablated, audit section 3); scale from prior-vs-prior reads: A5 R16-W14b +0.015 "
                  "[-0.011, +0.037] (plan 'Round 20 A5'), W14b-F12 +0.19 BLEU [-0.07, +0.48] (plan 'Round 15 amendment 5 "
                  "result'); low end = about a0's whole margin over blank on D20 (+0.017) plus the A5-R16 read's half-width (0.024)",
    },
    "selector_v3d_replaced": {
        "tri": (-0.048, -0.024, 0.0),
        "source": "v3d best-of-16 gain over one sample +0.048 [+0.026, +0.072] (plan 'Round 20 A4 complete'); a clean "
                  "selector keeps 0-100% of it, mode half (the plan's -0.024 margin is that half)",
    },
    "prior_x_selector_interaction": {
        "tri": (-0.037, -0.010, 0.010),
        "source": "R16 - W14b was +0.015 at one sample but -0.022 [-0.044, -0.001] at best-of-16 (plan 'Round 20 A5 "
                  "sentence read', 'R16 at best of 16'): an interaction of about -0.037; applies to the clean build only",
    },
    "vocabulary_no_recovery": {
        "tri": (-0.039, -0.020, 0.0),
        "source": "clean build loses 6.3-6.9 points of natural content tokens (reports/research/clean_retrain_plan.md 0.1); "
                  "lever L's +8.5 points gave +0.0478 margin, +0.0306 own likelihood (docs/MODEL_CARD.md) -> 0.0036-0.0056 "
                  "nats per point; the r10-vs-r14b oracle (plan 'Round 20 A1') gained nothing from doubled coverage -> 0",
    },
    "vocabulary_with_rungs_0_to_3": {
        "tri": (-0.020, -0.005, 0.005),
        "source": "rungs (0)-(3) add back +4.7 points (clean_retrain_plan.md 3.2), leaving about -1.6 to -2.2 points",
    },
}


def forecast(rng: np.random.Generator, sims: int = 200_000) -> dict:
    def draw(name):
        lo, mode, hi = COMPONENTS[name]["tri"]
        return rng.triangular(lo, mode, hi, size=sims)

    tok, prior, sel = draw("tokenizer_Tc_prime"), draw("prior_data_loss"), draw("selector_v3d_replaced")
    inter = draw("prior_x_selector_interaction")
    voc0, voc1 = draw("vocabulary_no_recovery"), draw("vocabulary_with_rungs_0_to_3")
    scen = {
        "stage2_read_generator_only (tokenizer + prior)": tok + prior,
        "clean_build_vs_rc0_v6, no vocabulary recovery": tok + prior + sel + inter + voc0,
        "clean_build_vs_rc0_v6, with rungs 0-3": tok + prior + sel + inter + voc1,
    }
    out = {}
    for k, v in scen.items():
        q = np.percentile(v, [10, 50, 90])
        out[k] = {"p10": round(float(q[0]), 4), "median": round(float(q[1]), 4), "p90": round(float(q[2]), 4),
                  "p_true_delta_above_ni_margin": round(float((v > NI_MARGIN).mean()), 3),
                  "p_true_delta_above_zero": round(float((v > 0).mean()), 3)}
    # P(the stage-2 primary passes) with the true difference drawn from the generator-only forecast.
    gen = (tok + prior)[:40_000]
    integrated = {}
    for model in VARIANCE_MODELS:
        for n, k in ((800, 16), (1600, 16), (2400, 16), (1600, 12)):
            integrated[f"{model}_{n}_captions_{k}_draws"] = round(_pass(rng, gen, n, k, model, gen.size), 3)
    return {"components": {k: {"low_mode_high": v["tri"], "source": v["source"]} for k, v in COMPONENTS.items()},
            "scenarios": out, "p_stage2_primary_passes_under_forecast": integrated,
            "note_go": "P(primary) only; GO also needs G1-G4, W1, W2 and N (not simulated here)", "assumptions": "independent components, additive on the margin; triangular spreads are "
            "judgement bounded by the cited reads, not fitted distributions"}


def entry_stats(path: str) -> dict:
    import collections  # noqa: PLC0415
    import hashlib  # noqa: PLC0415
    raw = Path(path).read_bytes()
    recs = json.loads(raw)["records"]
    clips, perf = collections.Counter(), collections.defaultdict(set)
    for r in recs:
        if r["corpus"] in ("asllvd-text-v1", "rit-text-r6") and r["partition"] == "train":
            t = r["text"].strip().lower()
            clips[t] += 1
            perf[t].add((r["corpus"], r["performer_sha256"]))
    v = sorted(clips.values())
    pv = sorted(len(x) for x in perf.values())
    words = ("not", "future", "must", "maybe", "should", "cannot", "one", "two", "three", "four", "five", "six", "seven",
             "eight", "nine", "ten", "hundred", "thousand", "zero")
    return {"manifest_sha256": hashlib.sha256(raw).hexdigest(), "entries": len(v), "median_clips": float(np.median(v)),
            "p10_clips": v[len(v) // 10], "p90_clips": v[9 * len(v) // 10], "entries_1_clip": sum(1 for a in v if a == 1),
            "entries_le_2_clips": sum(1 for a in v if a <= 2), "median_performers": float(np.median(pv)),
            "entries_1_performer": sum(1 for a in pv if a == 1),
            "note": "performer hashes are salted per corpus, so performer counts are upper bounds",
            "train_clips_of": {w: clips.get(w, 0) for w in words}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", default="reports/clean_retrain_stage2_plan_calc.json")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--clean-manifest", help="optional local copy of clean-tok-core-v1's manifest.json (SHA-256 22a79baa...) "
                    "for the clean-entry counts (ASLLVD and RIT train records)")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    res = {"kind": "clean-retrain-stage2-plan-calc", "note": "report only; decides nothing", "seed": a.seed,
           "exposure": exposure(), "power": power(rng), "forecast": forecast(rng)}
    if a.clean_manifest:
        res["clean_entries"] = entry_stats(a.clean_manifest)
    Path(a.output).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("exposure",)}, indent=1))
    print(json.dumps(res["forecast"]["scenarios"], indent=1))


if __name__ == "__main__":
    main()
