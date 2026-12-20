"""W5 phase 2: a pod's environment check before any draw (runpod/fleet/w5_variants.sh). The pod's official arm on the stored cache
must read real, blank and blank@predicted exactly as the stored a10 read did: every hypothesis identical on every checked clip
(``round20_compare same-codes --whole-read``'s counts) and every per-clip likelihood (own reference, and its token count) equal,
exactly, as the verdict's void rule assumes across all reports. Exits 1 and writes nothing on any difference; else writes one
JSON, write-once, that the verdict requires for every pod and attempt it reads.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

FORMS = ("real", "blank", "blank@predicted")


def environment_check(run: dict, stored: dict, compare: dict, clips: int) -> dict:
    """{"ok": bool, "clips", "differences": [...]}: ``run`` is the pod's shard, ``stored`` the a10 shard, ``compare`` the
    same-codes record of the two."""
    wrong = []
    if compare.get("same") is not True or compare.get("clips") != clips:
        wrong.append(f"same-codes: same {compare.get('same')}, clips {compare.get('clips')} (need {clips})")
    counts = compare.get("hypotheses_identical") or {}
    for f in FORMS:
        if counts.get(f) != clips:
            wrong.append(f"{f}: {counts.get(f)} of {clips} hypotheses identical to the stored a10 read")
    a = {r["clip"]: r for r in run.get("clips", [])}
    b = {r["clip"]: r for r in stored.get("clips", [])}
    for i in range(clips):
        x, y = a.get(i), b.get(i)
        if x is None or y is None or x.get("sign") != y.get("sign"):
            wrong.append(f"clip {i}: not in both reads")
            continue
        for f in FORMS:
            lx, ly = (x.get("likelihood") or {}).get(f), (y.get("likelihood") or {}).get(f)
            if lx is None or ly is None or [lx[0], lx[2]] != [ly[0], ly[2]]:
                wrong.append(f"clip {i} {f}: likelihood {lx} against stored {ly}")
    return dict(ok=not wrong, clips=clips, forms=list(FORMS), differences=wrong[:50], difference_count=len(wrong))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run", required=True, help="the pod's shard of the official arm on the stored cache")
    p.add_argument("--stored", required=True, help="the stored a10 shard")
    p.add_argument("--compare", required=True, help="the same-codes --whole-read record of the two")
    p.add_argument("--clips", type=int, required=True)
    p.add_argument("--store", default="r2")
    p.add_argument("--output-key", required=True)
    args = p.parse_args(argv)
    from train_text_to_motion import make_store
    store = make_store(args.store)
    if store.exists(args.output_key):
        raise SystemExit(f"{args.output_key} exists: refusing to overwrite")
    out = environment_check(*(json.loads(store.get(k)) for k in (args.run, args.stored, args.compare)), args.clips)
    out.update(run=args.run, stored=args.stored, compare=args.compare)
    if not out["ok"]:
        print(f"ALERT w5 pod environment differs from the stored a10 read: {'; '.join(out['differences'][:5])}", flush=True)
        return 1
    store.put(args.output_key, json.dumps(out, indent=1).encode())
    print(f"w5 pod environment: real, blank and blank@predicted exactly as the stored a10 read on {args.clips} clips", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
