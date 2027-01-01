"""Power simulation for the avatar v3 declared letter read (DEVELOPMENT data only; decides nothing).

    avatar_v3_power.py --dev reports/avatar_v3_render_transfer_dev.json --out reports/avatar_v3_power_simulation.json
                       [--persons 30] [--crops-per-person 20] [--reps 2000]

From the development read's per-crop rows (frozen v3 readings of source, today and v3 renders), draw simulated
populations of ``--persons`` persons by resampling development persons with replacement (person clusters kept), each
contributing ``--crops-per-person`` crops resampled from that person's own crops, and apply the draft rule's decision
(``hand_transfer_test.decide`` with the draft's bounds, arms ``fix`` = v3 and ``today``). Reported: the probability
of each test passing and of adoption, under (a) the development effect as observed and (b) a null world where v3's
readings are replaced by today's on every crop (the false-adoption rate; must be near zero). Development persons
were read by earlier hand work and v3 was built while looking at them, so (a) is optimistic.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
#: the draft rule's bounds (reports/avatar_v3_declared_test_draft.md §4), hand_transfer_test's form
BOUNDS = dict(alpha=0.025, t1_lower=0.02, t2_fraction=0.35, t3_min_crops=20, t3_harm=-0.05, v2_harm=-0.02,
              thumb_merges=(("s", "a"), ("e", "n"), ("m", "n"), ("o", "n"), ("d", "l"), ("y", "i"), ("i", "y")),
              t4_letters=("a", "n", "l", "i", "o", "m", "e", "s", "d", "y"))


def simulate(rows: list, persons: int, crops: int, reps: int, seed: int, null: bool) -> dict:
    import hand_transfer_test as HTT
    by = collections.defaultdict(list)
    for r in rows:
        by[r["person"]].append(r)
    keys = sorted(by)
    rng = np.random.default_rng(seed)
    passed = collections.Counter()
    for k in range(reps):
        sim = []
        for j, p in enumerate(rng.choice(len(keys), persons)):
            pool = by[keys[p]]
            for i in rng.choice(len(pool), crops):
                r = pool[i]
                read = dict(r["read"], fix=r["read"]["today" if null else "v3"])
                read2 = dict(r["read_v2"], fix=r["read_v2"]["today" if null else "v3"])
                sim.append(dict(person=f"sim{j}", letter=r["letter"], read=read, read_v2=read2))
        d = HTT.decide(sim, b=BOUNDS)
        for t in ("T1", "T2", "T3", "V2"):
            passed[t] += bool(d[t]["passed"])
        passed["adopt"] += bool(d["adopt"])
    return {k: v / reps for k, v in passed.items()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dev", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--persons", type=int, default=30)
    p.add_argument("--crops-per-person", type=int, default=20)
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20270101)
    args = p.parse_args(argv)
    dev = json.loads(Path(args.dev).read_text())
    rows = [r for r in dev["per_crop"] if "v3" in r["read"] and "today" in r["read"]]
    out = dict(development=True, source=args.dev, crops=len(rows), dev_persons=len({r["person"] for r in rows}),
               persons=args.persons, crops_per_person=args.crops_per_person, reps=args.reps, bounds=BOUNDS)
    for crops in sorted({10, args.crops_per_person, 30}):
        out[f"observed_effect_{crops}_crops"] = simulate(rows, args.persons, crops, args.reps, args.seed, False)
        out[f"null_{crops}_crops"] = simulate(rows, args.persons, crops, args.reps, args.seed + 1, True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k.startswith(("observed", "null"))}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
