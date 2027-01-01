"""Power simulation for the avatar v3 declared letter read (DEVELOPMENT data only; decides nothing).

    avatar_v3_power.py --dev reports/avatar_v3_render_transfer_dev.json --out reports/avatar_v3_power_simulation.json
                       [--arm v3] [--reps 2000]

Simulated populations follow the draft rule's design (reports/avatar_v3_declared_test_draft.md §2): ``persons``
persons (30, and the rule's 24-person minimum) each contributing ``clips`` clips (10 and 20: the rule's range). A
simulated person resamples one development person (with replacement, persons clustered); its clips resample that
person's own clips (with replacement), and each clip brings all its letter crops (crops within a clip stay together).
The draft rule's decision is applied (``hand_transfer_test.decide`` with :data:`BOUNDS`; arms ``fix`` = the v3 arm,
``today``). Reported per scenario: how often each test passes and adoption happens, under
- (a) the development effect as observed;
- (b) an exchangeable null: per (simulated person, unique clip) the two arms' readings (both readers) are swapped with
  probability 1/2, the same swap every time that clip is drawn, so the true gain is 0 and a person with few clips keeps
  its between-arm spread. Adoption here is a false adoption: it must be rare.
The number of development persons and clips resampled is reported. Development persons were read by earlier hand work
and v3 was built while looking at them, so (a) is optimistic.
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
BOUNDS = dict(alpha=0.025, t1_lower=-0.02, t2_fraction=0.35, t3_min_crops=20, t3_harm=-0.05, v2_harm=-0.02,
              thumb_merges=(("s", "a"), ("e", "n"), ("m", "n"), ("o", "n"), ("d", "l"), ("y", "i"), ("i", "y")),
              t4_letters=("a", "n", "l", "i", "o", "m", "e", "s", "d", "y"))


def simulate(rows: list, arm: str, persons: int, clips: int, reps: int, seed: int, null: bool) -> dict:
    import hand_transfer_test as HTT
    by = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        by[r["person"]][r["clip"]].append(r)
    keys = sorted(by)
    rng = np.random.default_rng(seed)
    passed = collections.Counter()
    for _ in range(reps):
        sim = []
        for j, p in enumerate(rng.choice(len(keys), persons)):
            person_clips = sorted(by[keys[p]])
            # null: one exchangeable swap per (simulated person, unique clip), so a clip drawn several times keeps the
            # same sign and the between-arm variance of a person with few clips is not averaged away
            swaps = {c: null and rng.random() < .5 for c in range(len(person_clips))}
            for c in rng.choice(len(person_clips), clips):
                swap = swaps[c]
                for r in by[keys[p]][person_clips[c]]:
                    a, t = (("today", arm) if swap else (arm, "today"))
                    read = dict(r["read"], fix=r["read"][a], today=r["read"][t])
                    read2 = dict(r["read_v2"], fix=r["read_v2"][a], today=r["read_v2"][t])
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
    p.add_argument("--arm", default="v3")
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20270101)
    args = p.parse_args(argv)
    dev = json.loads(Path(args.dev).read_text())
    rows = [r for r in dev["per_crop"] if args.arm in r["read"] and "today" in r["read"]]
    out = dict(development=True, source=args.dev, arm=args.arm, crops=len(rows),
               dev_persons=len({r["person"] for r in rows}), dev_clips=len({r["clip"] for r in rows}),
               reps=args.reps, bounds=BOUNDS, scenarios={})
    for persons in (24, 30):
        for clips in (10, 20):
            key = f"{persons}_persons_{clips}_clips"
            out["scenarios"][key] = dict(
                observed=simulate(rows, args.arm, persons, clips, args.reps, args.seed, False),
                exchangeable_null=simulate(rows, args.arm, persons, clips, args.reps, args.seed + 1, True))
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("dev_persons", "dev_clips", "crops", "scenarios")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
