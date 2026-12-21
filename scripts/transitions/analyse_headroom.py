"""Summarise the join headroom read (``headroom_joins.py`` parts): v1 likelihood margins over blank, paired
differences with sentence-bootstrap intervals, corpus BLEU and paired BLEU differences (``compare_pilot_lexicon``'s
bootstrap), and the anchors. Optionally a second set of parts with learned joins (forms ``*_learned``). Writes JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def boot_mean(x, boot=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(boot)]
    return dict(value=round(float(x.mean()), 4), ci95=[round(float(np.quantile(m, .025)), 4),
                                                       round(float(np.quantile(m, .975)), 4)])


def load(paths):
    clips, texts = [], {}
    for p in paths:
        r = json.loads(Path(p).read_text())
        clips += r["clips"]
        texts.update(r["texts"])
    return [c for c in clips if "likelihood" in c], clips, texts


def summarise(paths, stored_real_hyps=True) -> dict:
    from compare_pilot_lexicon import paired_bleu_difference
    from signtranslator.generation.motion_to_text import corpus_bleu
    live, allc, texts = load(paths)
    forms = list(live[0]["likelihood"])
    refs = [texts[str(c["clip"])] for c in live]
    out = dict(clips=len(live), skipped={}, anchors={}, margin={}, paired={}, bleu={}, paired_bleu={})
    for c in allc:
        if "skipped" in c:
            out["skipped"][c["skipped"]] = out["skipped"].get(c["skipped"], 0) + 1
    for f in ("real", "blank"):
        d = [abs(c["likelihood"][f][0] - c["stored"][f][0]) for c in live]
        out["anchors"][f"{f}_max_abs_diff"] = max(d)
    h = [c for c in live if "real" in c["hypotheses"]]
    out["anchors"]["real_hypotheses_equal"] = f"{sum(c['hypotheses']['real'] == c['stored_real_hypothesis'] for c in h)} of {len(h)}"
    blank = np.array([c["likelihood"]["blank"][0] for c in live])
    for f in forms:
        if f == "blank":
            continue
        v = np.array([c["likelihood"][f][0] for c in live])
        out["margin"][f] = boot_mean(v - blank)
        if f != "real":
            out["paired"][f"real_minus_{f}"] = boot_mean(np.array([c["likelihood"]["real"][0] for c in live]) - v)
    hyps = {f: [c["hypotheses"].get(f) for c in live] for f in forms if all(f in c["hypotheses"] for c in live)}
    hyps["real"] = [c["stored_real_hypothesis"] for c in live]
    for f, hs in hyps.items():
        out["bleu"][f] = round(corpus_bleu(hs, refs)["bleu"], 3)
    for f in hyps:
        if f == "real":
            continue
        d, (lo, hi) = paired_bleu_difference(hyps["real"], hyps[f], refs)
        out["paired_bleu"][f"real_minus_{f}"] = dict(value=round(d, 3), ci95=[round(lo, 3), round(hi, 3)])
    for a, b in (("joined_plan_learned", "joined_plan"), ("joined_aligned_learned", "joined_aligned"),
                 ("joined_plan_mj", "joined_plan")):
        if a in forms and b in forms:
            out["paired"][f"{a}_minus_{b}"] = boot_mean(np.array([c["likelihood"][a][0] - c["likelihood"][b][0] for c in live]))
            if a in hyps and b in hyps:
                d, (lo, hi) = paired_bleu_difference(hyps[a], hyps[b], refs)
                out["paired_bleu"][f"{a}_minus_{b}"] = dict(value=round(d, 3), ci95=[round(lo, 3), round(hi, 3)])
    out["join_share"] = round(float(np.sum([c["join_frames"] for c in live]) / np.sum([c["frames"] for c in live])), 4)
    out["bridge_error"] = dict(plan=round(float(np.mean([c["error_plan"] for c in live])), 4),
                               aligned=round(float(np.mean([c["error_aligned"] for c in live])), 4),
                               moved_share=round(float(np.mean([c["moved"] / c["joins"] for c in live])), 4))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parts", nargs="+")
    p.add_argument("--output-file", required=True)
    args = p.parse_args(argv)
    if Path(args.output_file).exists():
        raise SystemExit(f"{args.output_file} exists")
    out = summarise(args.parts)
    Path(args.output_file).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
