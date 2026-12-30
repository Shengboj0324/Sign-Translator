"""Power of the DRAFT wrist read (review B3): the held fresh baseline's planning model and bootstrap (``fresh_baseline_read.simulate``'s
model; ``modality_read.resamples`` and ``twoway``, the two-way bootstrap over draws and clusters), applied to each guard of the trim arm
against RC0 v5, on DM70 test's own structure (2,000 captions in 230 episodes: ``reports/fresh_baseline_dry_run.json``) and on a
model of the dev pool (927 captions in 48 episodes, the declared set rule's counts; the dev set itself is not opened).

Per guard: D = truth + sd·z_i + d_k, z_i with a share ``rho`` common to its cluster, d_k ~ N(0, draw_sd); every sentence changed (the
trim changes the composed motion of almost every caption). Inputs (truth, sd, draw_sd, rho) come from the second development set's
read (``read_dev.py``: 600 OpenASL captions in 220 videos, 4 dev draws), passed in a JSON file. Decision rules as the plan states them:
- primary and sentence-specific: one-sided 97.5% lower bound (``lower_adjusted`` at level 0.025) above -0.015;
- spotting: the 2.5th percentile (``ci95[0]``, as ``meaning_pack_read`` computes the guard) above -0.02;
- stage A eligibility: point estimates (``difference``) at or above the stage-A thresholds.
Writes one JSON (refuses to overwrite)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

ALPHA = .025
BARS = {"margin": ("lower_adjusted", -.015), "specific": ("lower_adjusted", -.015), "spotting": ("ci95_low", -.02)}


def dev_structure(n: int = 927, clusters: int = 48, seed: int = 0) -> list[int]:
    """A model of the dev pool's clusters: ``n`` captions in ``clusters`` episodes, at most 20 per episode (the set rule's k), sizes as
    even as that allows (the dev pool takes every eligible clip at k = 20)."""
    sizes = [n // clusters + (1 if c < n % clusters else 0) for c in range(clusters)]
    if max(sizes) > 20:
        raise ValueError("more than 20 captions per episode")
    return [c for c, s in enumerate(sizes) for _ in range(s)]


def simulate(clusters, draws: int, truth: float, sd: float, draw_sd: float, rho: float, reps: int, boot: int, seed: int = 0) -> dict:
    import modality_read as M
    rng = np.random.default_rng(seed)
    of = np.asarray(clusters)
    out = dict(lower_adjusted=[], ci95_low=[], difference=[], se=[])
    for r in range(reps):
        rs = M.resamples(draws, list(of), boot, seed=r)
        z = math.sqrt(rho) * rng.normal(0, 1, of.max() + 1)[of] + math.sqrt(1 - rho) * rng.normal(0, 1, len(of))
        D = truth + sd * z[None, :] + rng.normal(0, draw_sd, draws)[:, None]
        a = M.twoway(D, rs, level=ALPHA)
        out["lower_adjusted"].append(a["lower_adjusted"])
        out["ci95_low"].append(a["ci95"][0])
        out["difference"].append(a["difference"])
        out["se"].append(a["se"])
    return {k: np.asarray(v) for k, v in out.items()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True, help="{guard: {truth, sd, draw_sd, rho}} per arm: {arm: {...}}")
    p.add_argument("--structure-file", type=Path, default=ROOT / "reports" / "fresh_baseline_dry_run.json")
    p.add_argument("--reps", type=int, default=400)
    p.add_argument("--boot", type=int, default=1000)
    p.add_argument("--test-draws", type=int, default=16)
    p.add_argument("--dev-draws", type=int, default=8)
    p.add_argument("--stage-a", default='{"margin": -0.005, "specific": -0.005, "spotting": -0.012}',
                   help="stage A eligibility thresholds on point estimates")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"{args.output} exists")
    test = json.loads(args.structure_file.read_text())["natural"]["structure"]["clusters"]
    dev = dev_structure()
    inputs = json.loads(args.inputs.read_text())
    thr = json.loads(args.stage_a)
    res = dict(kind="wrist-read-power", reps=args.reps, boot=args.boot, test=dict(sentences=len(test), clusters=int(max(test) + 1),
               draws=args.test_draws), dev=dict(sentences=len(dev), clusters=48, draws=args.dev_draws, note="model of the dev pool"),
               bars={k: list(v) for k, v in BARS.items()}, stage_a_thresholds=thr, arms={})
    for arm, guards in inputs.items():
        a = res["arms"][arm] = {}
        pass_b, elig = {}, {}
        for g, x in guards.items():
            for rho in sorted({float(x["rho"]), .2, .5}):
                kw = dict(truth=x["truth"], sd=x["sd"], draw_sd=x["draw_sd"], rho=rho, reps=args.reps, boot=args.boot)
                tb = simulate(test, args.test_draws, **kw)
                td = simulate(dev, args.dev_draws, seed=1, **kw)
                stat, bar = BARS[g]
                pb = float(np.mean(tb[stat] > bar))
                pe = float(np.mean(td["difference"] >= thr[g]))
                a[f"{g}-rho{rho:g}"] = dict(stage_b_pass=round(pb, 3), stage_b_se=round(float(tb["se"].mean()), 5),
                                            stage_a_eligible=round(pe, 3), stage_a_se=round(float(td["se"].mean()), 5), **x)
                pass_b.setdefault(rho, []).append(pb)
                elig.setdefault(rho, []).append(pe)
        for rho in pass_b:
            a[f"joint-rho{rho:g}"] = dict(stage_b_all_guards=round(float(np.prod(pass_b[rho])), 3),
                                          stage_a_eligible_all=round(float(np.prod(elig[rho])), 3),
                                          adoption_if_chosen=round(float(np.prod(pass_b[rho]) * np.prod(elig[rho])), 3),
                                          note="products: guards treated as independent (they are positively correlated, so the joint is "
                                               "at least the product)")
        print(arm, {k: v for k, v in a.items() if k.startswith("joint")}, flush=True)
    data = json.dumps(res, indent=1).encode()
    with open(args.output, "xb") as f:
        f.write(data)
    print(args.output, hashlib.sha256(data).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
