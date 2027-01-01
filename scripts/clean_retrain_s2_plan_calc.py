"""Clean retrain stage 2 planning numbers (report only; decides nothing; reads no data, instrument or model).

Writes ``reports/clean_retrain_stage2_plan_calc.json`` with three blocks used by
``docs/research/clean_retrain_stage2_plan.md``:

1. ``exposure``: how often the prior sees each isolated-word training clip under W14b's chain (L11c -> F12 -> W14b) and
   under the same recipe on the clean mix, from the recorded step counts, batch size and corpus weights
   (``training-runs/<run>/run.json``) and the per-corpus train record counts (``reports/release_licence_audit.md`` section
   2 row 5; ``reports/clean_retrain_stage1.md`` section 1). ``WeightedRandomSampler`` draws a record with probability
   proportional to its corpus weight (``scripts/train_motion_tokens.py`` lines 542-545), so a clip of corpus c is seen
   ``steps * batch * w_c / sum_k(n_k * w_k)`` times in expectation.
2. ``power``: P(pass) of the stage-2 sentence read's primary (non-inferiority of the paired v1 margin at -0.024 nats, t
   interval over K draw means) for true differences and draw counts, by Monte Carlo. The between-draw SD of a paired
   prior-against-prior likelihood difference is A5's 0.0245 nats on 500 sentences (``reports/release_licence_audit.md``
   section 4.2 "Power"), scaled by sqrt(500 / N) for N captions.
3. ``forecast``: a Monte Carlo sum of triangular component deltas (v1 likelihood margin over blank, clean build minus RC0
   v6). Each component's (low, mode, high) and its source are listed in ``COMPONENTS``. It is a planning forecast with
   stated assumptions (independence, additivity), not a measurement.

Run: ``OMP_NUM_THREADS=1 nice python scripts/clean_retrain_s2_plan_calc.py`` (about 10 s; numpy only).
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


def power(rng: np.random.Generator, sims: int = 20_000) -> dict:
    from scipy import stats  # noqa: PLC0415  (scipy is in the project venv)
    rows = []
    for n in (800, 1200):
        sd = A5_SD_500 * math.sqrt(500 / n)
        for k in (8, 12, 16):
            t = stats.t.ppf(0.975, k - 1)
            for delta in (0.0, -0.005, -0.010, -0.015, -0.020, -0.024):
                x = rng.normal(delta, sd, size=(sims, k))
                m = x.mean(1)
                s = x.std(1, ddof=1)
                lb = m - t * s / math.sqrt(k)
                rows.append({"captions": n, "draws": k, "true_delta": delta, "draw_sd": round(sd, 4),
                             "p_pass": round(float((lb > NI_MARGIN).mean()), 3)})
    return {"ni_margin": NI_MARGIN, "a5_draw_sd_500": A5_SD_500, "rows": rows,
            "note": "t interval over draw means only; the two-way bootstrap is usually less binding (audit section 4.2)"}


# Component deltas of the v1 likelihood margin over blank at predicted timing, clean build minus RC0 v6 (nats).
COMPONENTS = {
    "tokenizer_Tc_prime": {
        "tri": (-0.014, -0.0026, 0.009),
        "source": "stage 1b P: T-c' - d2 round trip -0.0026, bootstrap [-0.0144, +0.0087] (reports/clean_retrain_stage1b.md 5.2)",
    },
    "prior_data_loss": {
        "tri": (-0.040, -0.010, 0.010),
        "source": "unmeasured (YouTube never ablated, audit section 3); scale from prior-vs-prior reads: A5 R16-W14b +0.015 "
                  "[-0.011, +0.037] (plan 'Round 20 A5'), W14b-F12 +0.19 BLEU [-0.07, +0.48] (plan 'Round 15 amendment 5 "
                  "result'); low end = about a0's whole margin over blank on D20 (+0.017) plus A5's interval width",
    },
    "selector_v3d_replaced": {
        "tri": (-0.048, -0.024, 0.0),
        "source": "v3d best-of-16 gain over one sample +0.048 [+0.026, +0.072] (plan 'Round 20 A4 complete'); a clean "
                  "selector keeps 0-100% of it, mode half (the plan's -0.024 margin is that half)",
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
    voc0, voc1 = draw("vocabulary_no_recovery"), draw("vocabulary_with_rungs_0_to_3")
    scen = {
        "stage2_read_generator_only (tokenizer + prior)": tok + prior,
        "clean_build_vs_rc0_v6, no vocabulary recovery": tok + prior + sel + voc0,
        "clean_build_vs_rc0_v6, with rungs 0-3": tok + prior + sel + voc1,
    }
    out = {}
    for k, v in scen.items():
        q = np.percentile(v, [10, 50, 90])
        out[k] = {"p10": round(float(q[0]), 4), "median": round(float(q[1]), 4), "p90": round(float(q[2]), 4),
                  "p_above_ni_margin": round(float((v > NI_MARGIN).mean()), 3), "p_above_zero": round(float((v > 0).mean()), 3)}
    # P(the stage-2 primary passes) with the true difference drawn from the generator-only forecast.
    from scipy import stats  # noqa: PLC0415
    gen = (tok + prior)[:50_000]
    integrated = {}
    for k in (8, 12, 16):
        sd = A5_SD_500 * math.sqrt(500 / 800)
        x = rng.normal(gen[:, None], sd, size=(gen.size, k))
        lb = x.mean(1) - stats.t.ppf(0.975, k - 1) * x.std(1, ddof=1) / math.sqrt(k)
        integrated[f"800_captions_{k}_draws"] = round(float((lb > NI_MARGIN).mean()), 3)
    return {"components": {k: {"low_mode_high": v["tri"], "source": v["source"]} for k, v in COMPONENTS.items()},
            "scenarios": out, "p_stage2_primary_passes_under_forecast": integrated, "assumptions": "independent components, additive on the margin; triangular spreads are "
            "judgement bounded by the cited reads, not fitted distributions"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--output", default="reports/clean_retrain_stage2_plan_calc.json")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    res = {"kind": "clean-retrain-stage2-plan-calc", "note": "report only; decides nothing", "seed": a.seed,
           "exposure": exposure(), "power": power(rng), "forecast": forecast(rng)}
    Path(a.output).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("exposure",)}, indent=1))
    print(json.dumps(res["forecast"]["scenarios"], indent=1))


if __name__ == "__main__":
    main()
