"""Clean retrain stage 2b, PT-L3 (reports/clean_retrain_s2b_pretest_bars.md): P(at least GO-ADEQUATE | C = W) under the
leg rule. Stage 2's PT10 factors for A, G1, G3 own and WA (instruments the rule does not touch), W2 = N = 1.0 as stage
2; G2 re-simulated with PT-L2's rule-on arm components (interaction SD = max(stage 2's 0.05103, the rule-on arm's
sigma_c), stage 2's video ICC 0.02775); W1 by the normal form of the entry bootstrap with PT-L2's rule-on pooled
per-sample variance and a 0.1565 interaction SD over the 1,028 W entries. Bar: >= 0.80 at K = 24."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

BAR, K_BAR = .80, 24
KS = (16, 24, 32, 40)
S2_G2 = dict(sigma_int=.05103332959813469, icc=.02775)        # reports/clean_retrain_s2_pt6_round2.json inputs.G2
W1_INTERACTION = .1565                                       # PT6 round 3: largest sibling-pair per-entry SD
W1_ENTRIES, W1_SAMPLES, W1_FLOOR = 1028, 16, -.05


def p_w1(v: float, s: float, entries: int = W1_ENTRIES, samples: int = W1_SAMPLES) -> float:
    from scipy import stats
    se = math.sqrt(2 * v / samples + s ** 2) / math.sqrt(entries)
    return float(stats.norm.cdf(-W1_FLOOR / se - 1.959963984540054))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ptl2", default="reports/clean_retrain_s2b_ptl2.json")
    ap.add_argument("--pt10", default="reports/clean_retrain_s2_pt10.json")
    ap.add_argument("--pt2", default="reports/clean_retrain_s2_pt2.json")
    ap.add_argument("--sims", type=int, default=4000)
    ap.add_argument("--output", default="reports/clean_retrain_s2b_ptl3.json")
    a = ap.parse_args(argv)
    import clean_s2_pt6 as P6
    l2 = json.loads(Path(a.ptl2).read_text())
    pt10 = {r["draws"]: r for r in json.loads(Path(a.pt10).read_text())["power"]}
    sens = json.loads(Path(a.pt10).read_text())["w2_sensitivity"]
    out = dict(kind="clean-s2b-ptl3", bars="reports/clean_retrain_s2b_pretest_bars.md PT-L3", bar=BAR, k_bar=K_BAR, sims=a.sims,
               inputs=dict(ptl2_G2=l2["G2"], ptl2_W1=l2["W1"], stage2_G2=S2_G2, w1_interaction=W1_INTERACTION), rows=[])
    for form in ("rule", "plain"):
        arm = l2["G2"][form]
        out["inputs"][f"G2_sigma_int_{form}"] = max(S2_G2["sigma_int"], arm["sigma_c"])
    for k in KS:
        row = dict(draws=k)
        for form, tag in (("rule", ""), ("plain", "_no_rule")):
            arm = l2["G2"][form]
            for s_int, suffix in ((max(S2_G2["sigma_int"], arm["sigma_c"]), ""), (0., "_pure")):
                rng = np.random.default_rng(0)
                comp = P6.paired(arm, s_int, S2_G2["icc"])
                row[f"G2{tag}{suffix}"] = round(P6.p_two_way_lower_above(P6.simulate_reads(comp, P6.SIM_CAPTIONS, k, a.sims, rng), P6.SPOT_FLOOR), 4)
            v = l2["W1"][form]["pooled_sample_variance"]
            row[f"W1{tag}"] = round(p_w1(v, W1_INTERACTION), 4)
            row[f"W1{tag}_pure"] = round(p_w1(v, 0.), 4)
        base = pt10.get(k)
        if base:
            row.update(A=base["A"], G1=base["G1"], G3_own=base["G3_own"], WA=base["WA"], P_parity=base["P_parity"], stage2_G2=base["G2"],
                       stage2_joint=base["joint"], usd_upper_stage2=base["usd_upper"])
            row["joint"] = round(row["A"] * row["G1"] * row["G2"] * row["G3_own"] * row["WA"] * row["W1"], 4)
            row["joint_w2_rho05"] = round(row["joint"] * sens["rho 0.5"]["w2"], 4)
            row["joint_w2_rho03"] = round(row["joint"] * sens["rho 0.3"]["w2"], 4)
        out["rows"].append(row)
    # report only: W2 (word level; it does not depend on K) with stage 2's paired model at 600 and at the real 1,028 entries
    from scipy import stats
    sd = json.loads(Path(a.pt2).read_text())["checkpoints"]["w14b"]["copy_share"]["sd_entries"]
    out["w2_report_only"] = {f"rho {rho} shift {shift} entries {n}": round(float(stats.norm.cdf((.05 - shift) / (sd * math.sqrt(2 * (1 - rho)) / math.sqrt(n)) - 1.959963984540054)), 4)
                             for rho in (.5, .3) for shift in (0., .036) for n in (600, W1_ENTRIES)}
    out["w2_report_only"]["sd_entries"] = sd
    at = next(r for r in out["rows"] if r["draws"] == K_BAR)
    out["decision"] = dict(joint_at_24=at["joint"], passes=bool(at["joint"] >= BAR))
    Path(a.output).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out["rows"]), json.dumps(out["decision"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
