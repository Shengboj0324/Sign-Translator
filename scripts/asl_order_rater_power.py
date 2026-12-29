"""Power of the paired English-order vs ASL-order rater test (docs/research/grammar_redesign.md, section 5).
Simulation only: no rater, no clip, no declared read.

Reuses ``scripts/rater_pilot_power.py`` unchanged (its logit model: sentence SD 1, rater SD 0.5, base 60% correct; the
declared reading ``human_study._by_the_rule`` on ``human_study._cluster_row``, method D's t(R-1) interval and the
sign-flip test in the same direction). Two layouts:

- ``four_arm``: the stored script's own layout, 4 systems in a Latin square, two of them compared. This is the 2x2
  factorial (order x NMM) read one cell against another (e.g. ASL order + NMM against English order + NMM): each arm
  gets a quarter of the sentences per rater.
- ``two_arm``: 2 groups, so each arm gets half of the sentences per rater: a two-arm study, or the factorial's main
  effect of order pooled over the NMM levels (the same number of observations per order level).

"A true 10-point gain" is the ``accuracy`` reading (the intercepts are solved so the mean accuracy over sentences and
raters moves by 10 points); ``logit`` is the median-sentence reading, as the stored script defines them. The sign does
not matter to the simulation: the script reads a drop of the second arm, which is the same power as a gain.

    python scripts/asl_order_rater_power.py --sims 1000 --output reports/asl_order_rater_power.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import rater_pilot_power as rpp  # noqa: E402

CONFIGS = ((40, 8), (60, 8), (60, 12), (80, 12), (120, 12), (120, 16))
EFFECTS = (.15, .10, .05, 0.)


def run(layout: str, U: int, R: int, effect: float, reading: str, sims: int, seed: int) -> dict:
    if layout == "two_arm":
        rpp.GROUPS, rpp.COMPOSITION, rpp.SHUFFLED = 2, 0, 1
    elif layout == "four_arm":
        rpp.GROUPS, rpp.COMPOSITION, rpp.SHUFFLED = 4, 0, 2
    else:
        raise ValueError(layout)
    row = rpp.simulate(U, R, effect, reading, sims=sims, seed=seed)
    row["layout"] = layout
    return row


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sims", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261228)
    ap.add_argument("--output", type=Path)
    args = ap.parse_args(argv)
    if args.output and args.output.exists():
        raise SystemExit(f"refusing to overwrite {args.output}")
    rows = []
    for layout in ("two_arm", "four_arm"):
        for U, R in CONFIGS:
            for effect in EFFECTS:
                rows.append(run(layout, U, R, effect, "accuracy", args.sims, args.seed))
                print(json.dumps(rows[-1]), flush=True)
    report = dict(kind="asl-order-rater-power", seed=args.seed, sims=args.sims, base=rpp.BASE,
                  sentence_sd=rpp.SENTENCE_SD, rater_sd=rpp.RATER_SD, simulation_only=True,
                  model="scripts/rater_pilot_power.py, unchanged; layouts set its GROUPS / compared systems", rows=rows)
    if args.output:
        args.output.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
