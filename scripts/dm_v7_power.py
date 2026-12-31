"""Power of the candidate v7 read (``reports/dm_v7_read_rule.md``): simulated pass probabilities of every modelled check, stage A's go,
stage B's adoption, both together, the harm curve and the minimum changed count. Planning only: it reads no data of either set.

**Model.** v7 − v6 is exactly 0 on a sentence the fill does not change. On a changed sentence s of episode e in draw d:

    D_sd = mu + u_e + v_s + w_sd + z_d

- ``u_e``: an episode effect, variance ``rho * sigma^2`` (``rho``: the within-episode share);
- ``v_s``: a sentence effect, variance ``(1 - rho) * (1 - DRAW_SHARE) * sigma^2``;
- ``w_sd``: draw noise with variance ``(1 - rho) * DRAW_SHARE * sigma^2 * K``, so its K-draw mean has variance
  ``(1 - rho) * DRAW_SHARE * sigma^2`` and ``sigma`` stays the spread of a sentence's draw-averaged difference whatever K is;
- ``z_d``: a draw effect shared by every changed sentence of draw d, sd ``DRAW_EFFECT * sigma``.

The sentence-specific margin has the same structure, with sigma scaled by ``SPECIFIC_RATIO`` (L-confirm: 0.27 / 0.24). Each of its
components correlates ``SPECIFIC_CORR`` with the margin's. Both have the same true change ``mu``.

**Estimator.** This is ``modality_read.twoway`` exactly, aggregated to episodes: the read's resamples (``modality_read.resamples`` over
the set's episodes: K draws with replacement and the episodes with replacement, independently), per draw the weighted mean over
sentences, then the mean over the resampled draws. ``lower_adjusted`` is the 2.5th percentile. The whole-set means count unchanged
sentences as 0. The changed-subset means count changed sentences only. ``tests/test_dm_v7_power.py`` checks the aggregation against
``modality_read.twoway`` on sentence-level data.

**Checks modelled** (the rule's §7 and §8):
- stage B: the primary (whole-set margin, ``lower_adjusted`` > −0.015), the sentence-specific margin (> −0.015), and the
  changed-subset margin and sentence-specific margin (> −0.04);
- stage A: the same four on point estimates (≥).

BLEU, spotting and the wrist guard are not modelled: on every earlier word-changing read they passed with probability ≥ 0.89 at truth
0.

    python scripts/dm_v7_power.py --workers 4 --output-file reports/dm_v7_power.json
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

NOT_DECIDED = "planning only: a simulation on the sets' structure; reads no data and decides nothing"
DRAW_SHARE = .25
DRAW_EFFECT = .10
SPECIFIC_RATIO = .27 / .24
SPECIFIC_CORR = .7
ALPHA = .025
PRIMARY, SPECIFIC, CHANGED = -.015, -.015, -.04
DEV = dict(sentences=927, episodes=48, changed=180, draws=8)
TEST = dict(sentences=2000, episodes=230, draws=15)
SHARES = (.15, .20, .25)
MUS = (.11, 0., -.02, -.03, -.04)
RHOS = (0., .2, .5)
SIGMAS = (.24, .36)
HARM_MUS = (.11, .05, .02, 0., -.01, -.02, -.03, -.04, -.05, -.06)
MIN_COUNT_GRID = (100, 150, 200, 250, 300, 400, 500)
MIN_COUNT_POWER = .80
REPS, BOOT = 2000, 2000
CONFIRM_REPS, CONFIRM_BOOT = 200, 10000


def structure(sentences: int, episodes: int, changed: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """(sentences per episode, changed sentences per episode): sentences spread as evenly as the counts allow (the dev set holds 927
    in 48 episodes), the changed ones placed at random among them."""
    n = np.full(episodes, sentences // episodes)
    n[: sentences - n.sum()] += 1
    owner = np.repeat(np.arange(episodes), n)
    picked = rng.choice(sentences, changed, replace=False)
    return n.astype(float), np.bincount(owner[picked], minlength=episodes).astype(float)


def simulate_sums(nc: np.ndarray, K: int, mu: float, rho: float, sigma: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """(margin sums, sentence-specific sums) over each episode's changed sentences per draw, both (episodes, K)."""
    E = len(nc)
    owner = np.repeat(np.arange(E), nc.astype(int))
    S = len(owner)
    c = SPECIFIC_CORR
    out = []
    z = [rng.standard_normal(E), rng.standard_normal(S), rng.standard_normal((S, K)), rng.standard_normal(K)]
    for k, scale in enumerate((sigma, sigma * SPECIFIC_RATIO)):
        if k == 1:                                       # correlated components for the sentence-specific margin
            z = [c * a + np.sqrt(1 - c * c) * rng.standard_normal(a.shape) for a in z]
        u = np.sqrt(rho) * scale * z[0]
        v = np.sqrt((1 - rho) * (1 - DRAW_SHARE)) * scale * z[1]
        w = np.sqrt((1 - rho) * DRAW_SHARE * K) * scale * z[2]
        dz = DRAW_EFFECT * scale * z[3]
        D = mu + u[owner][:, None] + v[:, None] + w + dz[None, :]
        sums = np.zeros((E, K))
        np.add.at(sums, owner, D)
        out.append(sums)
    return out[0], out[1]


def twoway_agg(sums: np.ndarray, n: np.ndarray, rs) -> tuple[float, float]:
    """(point estimate, lower_adjusted at ALPHA) of ``modality_read.twoway`` on episode aggregates: ``sums`` (E, K) the per-episode sums
    of the differences, ``n`` the per-episode sentence counts entering the mean, ``rs`` the read's resamples (draws, episode counts)."""
    draws, w = rs
    point = float((sums.sum(0) / n.sum()).mean())
    per = (w @ sums) / (w @ n)[:, None]                  # (boot, K): each resample's per-draw means
    means = np.take_along_axis(per, draws, axis=1).mean(1)
    return point, float(np.percentile(means, 100 * ALPHA))


def one_replicate(n, nc, K, mu, rho, sigma, rng, boot) -> dict:
    import modality_read as MR
    m, s = simulate_sums(nc, K, mu, rho, sigma, rng)
    rs = MR.resamples(K, list(range(len(n))), boot, seed=int(rng.integers(2 ** 31)))
    out = {}
    for name, sums, den, bar in (("primary", m, n, PRIMARY), ("specific", s, n, SPECIFIC), ("changed_margin", m, nc, CHANGED),
                                 ("changed_specific", s, nc, CHANGED)):
        point, lower = twoway_agg(sums, den, rs)
        out[name] = (point >= bar, lower > bar)
    return out


def scenario(args) -> dict:
    stage, sentences, episodes, changed, K, mu, rho, sigma, reps, boot, seed = args
    rng = np.random.default_rng(seed)
    n, nc = structure(sentences, episodes, changed, rng)
    rows = [one_replicate(n, nc, K, mu, rho, sigma, rng, boot) for _ in range(reps)]
    names = ("primary", "specific", "changed_margin", "changed_specific")
    pick = 0 if stage == "A" else 1                      # stage A: point estimates; stage B: lower bounds
    passed = {k: np.array([r[k][pick] for r in rows]) for k in names}
    joint = np.logical_and.reduce([passed[k] for k in names])
    return dict(stage=stage, sentences=sentences, episodes=episodes, changed=changed, draws=K, mu=mu, rho=rho, sigma=sigma, reps=reps,
                boot=boot, pass_probability={k: round(float(v.mean()), 4) for k, v in passed.items()},
                joint=round(float(joint.mean()), 4), joint_se=round(float(np.sqrt(joint.mean() * (1 - joint.mean()) / reps)), 4))


def grid(reps: int, boot: int, seed0: int = 0) -> list[tuple]:
    jobs = []
    for k, (mu, rho, sigma) in enumerate(itertools.product(MUS, RHOS, SIGMAS)):
        jobs.append(("A", DEV["sentences"], DEV["episodes"], DEV["changed"], DEV["draws"], mu, rho, sigma, reps, boot, seed0 + 10 * k))
        for j, share in enumerate(SHARES):
            jobs.append(("B", TEST["sentences"], TEST["episodes"], int(round(share * TEST["sentences"])), TEST["draws"], mu, rho, sigma, reps,
                         boot, seed0 + 10 * k + j + 1))
    return jobs


def harm_jobs(reps: int, boot: int) -> list[tuple]:
    return [("B", TEST["sentences"], TEST["episodes"], 390, TEST["draws"], mu, .2, sigma, reps, boot, 50000 + k)
            for k, (mu, sigma) in enumerate(itertools.product(HARM_MUS, SIGMAS))]


def count_jobs(reps: int, boot: int) -> list[tuple]:
    return [("B", TEST["sentences"], TEST["episodes"], c, TEST["draws"], 0., rho, sigma, reps, boot, 70000 + k)
            for k, (c, rho, sigma) in enumerate(itertools.product(MIN_COUNT_GRID, (.2, .5), SIGMAS))]


def minimum_count(rows: list[dict]) -> dict:
    """Per (rho, sigma): the smallest changed count whose stage-B joint pass at truth 0 is at least ``MIN_COUNT_POWER``."""
    out = {}
    for rho, sigma in itertools.product((.2, .5), SIGMAS):
        ok = sorted(r["changed"] for r in rows if r["rho"] == rho and r["sigma"] == sigma and r["joint"] >= MIN_COUNT_POWER)
        out[f"rho={rho},sigma={sigma}"] = ok[0] if ok else None
    return out


def through_both(rows: list[dict]) -> list[dict]:
    """Stage A's go times stage B's adoption (independent sets) for each (mu, rho, sigma, share)."""
    a = {(r["mu"], r["rho"], r["sigma"]): r["joint"] for r in rows if r["stage"] == "A"}
    return [dict(mu=r["mu"], rho=r["rho"], sigma=r["sigma"], changed=r["changed"], go_a=a[(r["mu"], r["rho"], r["sigma"])], adopt_b=r["joint"],
                 both=round(a[(r["mu"], r["rho"], r["sigma"])] * r["joint"], 4)) for r in rows if r["stage"] == "B"]


def run(jobs, workers: int) -> list[dict]:
    if workers <= 1:
        return [scenario(j) for j in jobs]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(scenario, jobs))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reps", type=int, default=REPS)
    p.add_argument("--boot", type=int, default=BOOT)
    p.add_argument("--confirm-reps", type=int, default=CONFIRM_REPS)
    p.add_argument("--confirm-boot", type=int, default=CONFIRM_BOOT)
    p.add_argument("--output-file", required=True)
    a = p.parse_args(argv)
    if a.workers > 8:
        raise SystemExit("at most 8 worker processes on the Mac")
    t = time.time()
    main_rows = run(grid(a.reps, a.boot), a.workers)
    harm = run(harm_jobs(a.reps, a.boot), a.workers)
    counts = run(count_jobs(a.reps, a.boot), a.workers)
    confirm = run([j for j in grid(a.confirm_reps, a.confirm_boot, seed0=90000) if j[5] in (0., -.04) and j[6] == .2], a.workers)
    out = dict(kind="dm-v7-power", not_decided=NOT_DECIDED,
               model=dict(draw_share=DRAW_SHARE, draw_effect=DRAW_EFFECT, specific_ratio=SPECIFIC_RATIO, specific_corr=SPECIFIC_CORR,
                          alpha=ALPHA, bars=dict(primary=PRIMARY, specific=SPECIFIC, changed=CHANGED), dev=DEV, test=TEST,
                          estimator="modality_read.resamples + twoway (episode aggregates)", not_modelled=["BLEU", "spotting", "wrist guard"]),
               scenarios=main_rows, through_both=through_both(main_rows), harm_curve=harm, minimum_count=dict(power=MIN_COUNT_POWER,
               grid=counts, minimum=minimum_count(counts)), confirm=confirm, seconds=round(time.time() - t, 1))
    Path(a.output_file).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(dict(minimum=out["minimum_count"]["minimum"], seconds=out["seconds"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
