"""Clean retrain stage 2b: the draw-range check (as stage 2's, reports/clean_retrain_s2_draw_check.json). Lists every R2
key under round20/, derived/ and training-runs/, collects every draw number a key names (``draw<N>`` or ``draw-<N>``),
and reports any in stage 2b's ranges (S 341-364, W read 365-380); and greps scripts/*.py, scripts/**/*.py and
runpod/fleet/*.sh for those numbers as draws outside stage 2b's own files. Report only."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
PREFIXES = ("acquisition/2026-10-17-v1/youtube-asl-v1/round20/", "acquisition/2026-10-17-v1/derived/", "training-runs/")
RANGE = range(341, 381)
OWN = {"scripts/clean_prior_s2b_read.py", "scripts/clean_s2b_draw_check.py", "scripts/clean_s2b_mutants.py", "runpod/fleet/clean_prior_s2b_read.sh",
       "runpod/fleet/clean_prior_s2b_smoke.sh", "runpod/fleet/clean_prior_s2b_chain.sh"}
KEY_DRAW = re.compile(r"draw[-_]?(\d+)")
CODE_DRAW = re.compile(r"(?:draw\w*\s*[=:(,]\s*|range\()\s*(3[4-8]\d)\b")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--output", required=True)
    a = ap.parse_args(argv)
    from signtranslator.data.text_motion_dataset import R2Store
    store = R2Store(os.environ)
    keys, found = 0, set()
    hits = []
    for p in PREFIXES:
        for k in store.list(p):
            keys += 1
            for m in KEY_DRAW.finditer(k):
                n = int(m.group(1))
                found.add(n)
                if n in RANGE:
                    hits.append(k)
    code = []
    for f in sorted(list(ROOT.glob("scripts/**/*.py")) + list(ROOT.glob("runpod/fleet/*.sh"))):
        rel = str(f.relative_to(ROOT))
        if rel in OWN:
            continue
        for i, line in enumerate(f.read_text(errors="ignore").split("\n")):
            for m in CODE_DRAW.finditer(line):
                if int(m.group(1)) in RANGE:
                    code.append(f"{rel}:{i + 1}: {line.strip()[:160]}")
    out = dict(kind="clean-s2b-draw-range-check", when=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), keys_scanned=keys,
               draws_found=sorted(found), highest_below_900=max([d for d in found if d < 900], default=None),
               checked="341-380 (S 341-364, W read 365-380)", hits=hits[:50], unused=not hits and not code, repository_grep=code)
    Path(a.output).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "draws_found"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
