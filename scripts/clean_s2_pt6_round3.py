"""Clean retrain stage 2, PT6 round 3 (reports/clean_retrain_s2_rule_bars.md, round 3 addendum, 15ba171): round 2's
simulation with W2's pass probability under C = W computed as the plan defines W2 (paired per-entry difference, entry
bootstrap), from PT2's stored per-entry copy shares. Report only; reads only committed JSON."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

W2_LIMIT = .05
W2_ENTRIES = 600
Z975 = 1.959964


def p_w2_paired(share_x: dict, share_w: dict, entries: int = W2_ENTRIES, limit: float = W2_LIMIT) -> dict:
    """P(W2 passes | C = W) for one sibling pair: d_e = x_e - w_e centred to mean 0, SE = sd(d) / sqrt(entries),
    P = Phi(limit / SE - 1.96)."""
    from scipy import stats
    keys = sorted(set(share_x) & set(share_w))
    if len(keys) < 2:
        raise ValueError("need at least two shared entries")
    d = np.array([share_x[k] - share_w[k] for k in keys])
    sd = float(d.std(ddof=1))
    se = sd / math.sqrt(entries)
    return dict(entries_measured=len(keys), mean_difference=round(float(d.mean()), 4), sd_difference=round(sd, 4),
                se_at=round(se, 5), p=float(stats.norm.cdf(limit / se - Z975)) if se > 0 else 1.)


def p_w2_independent(sd_entries: float, entries: int = W2_ENTRIES, limit: float = W2_LIMIT) -> float:
    """Round 1's model (independent arms, between-entry SD): reported beside."""
    from scipy import stats
    se = math.sqrt(2) * sd_entries / math.sqrt(entries)
    return float(stats.norm.cdf(limit / se - Z975))


def rejoint(rows: list[dict], w2: float, bar: float = .8, bound: float = 130.) -> dict:
    """Round 2's rows with W2's factor replaced: the joint, and the first K meeting the bar within the bound."""
    out = []
    for r in rows:
        j = r["A"] * r["G1"] * r["G2"] * r["G3_own"] * r["WA"] * r["W1"] * r["N"] * w2
        out.append(dict(draws=r["draws"], joint=round(j, 4), usd_upper=r["usd_upper"], meets=j >= bar and r["usd_upper"] <= bound))
    chosen = next((x for x in out if x["meets"]), None)
    return dict(rows=out, chosen=chosen, passes=chosen is not None)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pt2", default="reports/clean_retrain_s2_pt2.json")
    ap.add_argument("--round2", default="reports/clean_retrain_s2_pt6_round2.json")
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    pt2 = json.loads(Path(a.pt2).read_text())["checkpoints"]
    r2 = json.loads(Path(a.round2).read_text())
    w = pt2["w14b"]["per_entry"]
    pairs = {f"{x}_vs_w14b": p_w2_paired(pt2[x]["per_entry"], w) for x in ("f12", "l11c")}
    w2 = min(v["p"] for v in pairs.values())
    out = dict(kind="clean-s2-pt6-round3", bar="reports/clean_retrain_s2_rule_bars.md round 3 addendum (15ba171)", pairs=pairs,
               w2_used=round(w2, 4), w2_independent_round1_model=round(p_w2_independent(pt2["w14b"]["copy_share"]["sd_entries"]), 4),
               result=rejoint(r2["rows"], w2), with_w2_075=rejoint(r2["rows"], .75), with_w2_1=rejoint(r2["rows"], 1.))
    Path(a.output).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(dict(pairs=pairs, w2=out["w2_used"], result=out["result"]), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
