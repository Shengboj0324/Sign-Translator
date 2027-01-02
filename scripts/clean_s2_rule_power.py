"""Clean retrain stage 2, the draft rule's power simulation (reports/clean_retrain_stage2_rule.md section 8). Report only.

At the draft's size (S = 1,223 captions, simulated as 611 videos x 2; K = 16 draws), with PT6 round 2's components:
1. the parity primary P at true C - W differences 0, -0.005, -0.010, -0.015, -0.020 and -0.024 (the false-GO rate);
2. condition A at W (= C) margins over blank from 0 to PT9's estimate;
3. WA at pooled raw levels from PT9's estimate up to and past the span's top (all sides shifted together);
4. G3 own at specific margins from 0 up.
Each at 4,000 simulated reads, seed 0."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import clean_s2_pt6 as P6  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", required=True, help="clean_s2_pt6.py extract's directory")
    ap.add_argument("--pt9", default="reports/clean_retrain_s2_pt9.json")
    ap.add_argument("--pt10", help="PT10's JSON: W's measured one-sample means replace PT9's adjusted ones (no adjustment)")
    ap.add_argument("--draws", type=int, default=16)
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    est = P6.estimate(Path(a.rows))
    if a.pt10:
        t = json.loads(Path(a.pt10).read_text())
        measured = dict(w_clean_one_sample_estimate=dict(margin=t["margin"]["level"], wrist=t["wrist_levels"]),
                        w_clean_specific=dict(level=t["specific"]["level"]))
        inp = P6.round2_inputs(est, measured, adjust_specific=False)
    else:
        inp = P6.round2_inputs(est, json.loads(Path(a.pt9).read_text()))
    rng = np.random.default_rng(0)
    n, k = P6.SIM_CAPTIONS, a.draws
    out = dict(kind="clean-s2-rule-power", source="PT10 (measured)" if a.pt10 else "PT9 (adjusted)", captions=P6.S_CAPTIONS, simulated_captions=n, draws=k, sims=a.sims,
               mu=inp["mu"], parity={}, A={}, WA={}, G3_own={})
    for delta in (0., -.005, -.010, -.015, -.020, -.024):
        c = dict(inp["P"], mu=delta)
        out["parity"][str(delta)] = round(P6.p_both_lower_above(P6.simulate_reads(c, n, k, a.sims, rng), P6.NI_MARGIN), 4)
    for mu in (0., .01, .02, .03, .04, .05, .06, inp["mu"]["margin"]):
        c = dict(inp["A"], mu=mu)
        out["A"][str(round(mu, 4))] = round(P6.p_both_lower_above(P6.simulate_reads(c, n, k, a.sims, rng), 0.), 4)
    for mu in (0., .02, .05, .1, inp["mu"]["specific"]):
        c = dict(inp["G3_own"], mu=mu)
        out["G3_own"][str(round(mu, 4))] = round(P6.p_both_lower_above(P6.simulate_reads(c, n, k, a.sims, rng), 0.), 4)
    base = inp["mu"]["wrist"]["pooled"]
    for top in (base, 1.45, 1.50, 1.52, 1.53, 1.545, 1.56):
        shift = top - base
        wa = copy.deepcopy(inp["WA"])
        for w in wa:
            w["mu"] += shift
        ratio = {s: inp["ratio_3hz"][s] for s in P6.WA_SIDES}
        sim = P6.simulate_reads(wa, n, k, a.sims, rng)
        out["WA"][f"pooled {round(top, 3)}"] = P6.p_wa(sim, ratio)
    Path(a.output).write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    print(json.dumps(out, default=float)[:2500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
