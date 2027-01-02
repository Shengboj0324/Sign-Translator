"""Clean retrain stage 2, checkpoints C1 and C2 (reports/clean_retrain_stage2_rule.md section 7): the free-run hit rate
on the pinned word list against its thresholds, and leg 1's training health. Writes one JSON per check (write-once) and
exits 0 on a pass, 3 on a stop (the chain script stops on 3).

- ``words --exposure KEY --check c1|c2``: ``exposure_diagnostic.py``'s output on the pinned list
  (``reports/clean_retrain_s2_c1c2_words.json``): the word list must be exactly the pinned one; C1 passes iff free-run
  top-5 >= 0.64, C2 iff >= 0.6267.
- ``health --run RUN``: leg 1's logged steps: no non-finite loss, and no run of >= 50 consecutive steps whose gradient
  norm exceeds 8 x the running median (the median of the 200 steps before it)."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
WORDS = ROOT / "reports" / "clean_retrain_s2_c1c2_words.json"
SPIKE_RATIO, SPIKE_RUN, WINDOW = 8., 50, 200


def word_check(report: dict, check: str, pinned: dict) -> dict:
    labels = [w["label"] for w in pinned["words"]]
    got = [r["word"] for r in report["per_word"]]
    threshold = pinned[check]["threshold"]
    rate = float(report["top5"]["free_run"])
    same = got == labels
    return dict(check=check, words_are_the_pinned_list=same, free_run_top5=rate, threshold=threshold,
                passes=bool(same and rate >= threshold), checkpoint_key=report.get("checkpoint_key"),
                decoder_gains=report.get("decoder_gains"))


def health(entries: list[dict]) -> dict:
    nonfinite = [e["step"] for e in entries if not math.isfinite(float(e["loss"]))]
    norms = [float(e["grad_norm"]) for e in entries]
    longest, run = 0, 0
    for i, g in enumerate(norms):
        past = norms[max(0, i - WINDOW):i]
        spike = len(past) >= 20 and g > SPIKE_RATIO * statistics.median(past)
        run = run + 1 if spike else 0
        longest = max(longest, run)
    return dict(steps=len(entries), nonfinite_steps=nonfinite[:10], longest_spike_run=longest,
                passes=bool(not nonfinite and longest < SPIKE_RUN))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("words"); w.add_argument("--exposure", required=True); w.add_argument("--check", choices=("c1", "c2"), required=True)
    h = sub.add_parser("health"); h.add_argument("--run", required=True); h.add_argument("--upto", type=int, default=20000)
    for p in (w, h):
        p.add_argument("--output-key", required=True)
    a = ap.parse_args(argv)
    from signtranslator.data.text_motion_dataset import R2Store
    store = R2Store(os.environ)
    if store.exists(a.output_key):
        raise SystemExit(f"{a.output_key} exists (write-once)")
    if a.cmd == "words":
        out = word_check(json.loads(store.get(a.exposure)), a.check, json.loads(WORDS.read_text()))
    else:
        key = f"training-runs/{a.run}/log/step-{a.upto:08d}.json"
        entries = [e for e in json.loads(store.get(key)) if e["step"] <= a.upto]
        out = dict(health(entries), log_key=key)
    store.put(a.output_key, json.dumps(out, indent=1, sort_keys=True).encode())
    print(json.dumps(out), flush=True)
    return 0 if out["passes"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
