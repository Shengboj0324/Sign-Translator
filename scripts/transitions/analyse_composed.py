"""Summarise the local composition read (``read_composed.py`` parts): the official form at predicted timing with the
composition's linear joins against the same parts and plans with learned joins, on D20 through v1.

- Anchors: the linear form's likelihood and hypothesis against the stored a10 read.
- Likelihood margin per sentence: ll(form) - ll(stored blank@predicted); paired learned - linear, sentence bootstrap.
- Corpus BLEU of each form; paired BLEU (``compare_pilot_lexicon.paired_bleu_difference``).
- Wrist: the real-signer span's six readings (``wrist_by_signer.clip_row``, the span's own clip read) of each form,
  means over clips, against the pinned span (``reports/wrist_by_signer.json``); and the run's own wrist_speed ratio to
  real (stored a10 real mean).
One process, streams the composed states one at a time. Writes JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]

from analyse_headroom import boot_mean  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parts", nargs="+")
    p.add_argument("--composed-dir", required=True)
    p.add_argument("--output-file", required=True)
    p.add_argument("--form", default="learned", help="the form compared with linear (learned or minimum_jerk)")
    args = p.parse_args(argv)
    if Path(args.output_file).exists():
        raise SystemExit(f"{args.output_file} exists")
    from compare_pilot_lexicon import paired_bleu_difference
    from signtranslator.generation.motion_to_text import corpus_bleu
    from signtranslator.pose.multichannel import MultichannelMotion
    from wrist_by_signer import clip_row
    rows, texts = [], {}
    for f in args.parts:
        r = json.loads(Path(f).read_text())
        rows += r["rows"]
        texts.update(r["texts"])
    rows.sort(key=lambda r: r["clip"])
    index = {}
    for f in sorted(Path(args.composed_dir).glob("index-*.json")):
        for r in json.loads(f.read_text())["rows"]:
            index[r["clip"]] = r
    refs = [texts[str(r["clip"])] for r in rows]
    out = dict(clips=len(rows), exact_rebuild=sum(r["exact_rebuild"] for r in rows))
    d = [abs(r["likelihood"]["linear"][0] - r["stored"]["likelihood"][0]) for r in rows]
    out["anchors"] = dict(linear_likelihood_max_abs_diff=max(d),
                          linear_hypotheses_equal=f"{sum(r['hypotheses']['linear'] == r['stored']['hypothesis'] for r in rows)} of {len(rows)}")
    blank = np.array([r["stored"]["blank"][0] for r in rows])
    lin = np.array([r["likelihood"]["linear"][0] for r in rows])
    F = args.form
    lrn = np.array([r["likelihood"][F][0] for r in rows])
    real = np.array([r["stored"]["real"][0] for r in rows])
    out["form"] = F
    out["margin"] = {"linear": boot_mean(lin - blank), F: boot_mean(lrn - blank)}
    out["paired_likelihood_form_minus_linear"] = boot_mean(lrn - lin)
    out["real_margin_true_length_for_scale"] = boot_mean(real - np.array([r["stored"]["blank"][0] for r in rows]))
    # own minus deranged (the content check)
    out["own_minus_deranged"] = {n: boot_mean([r["likelihood"][n][0] - r["likelihood"][n][1] for r in rows])
                                 for n in ("linear", F)}
    hl = [r["hypotheses"]["linear"] for r in rows]
    hn = [r["hypotheses"][F] for r in rows]
    out["bleu"] = {"linear": round(corpus_bleu(hl, refs)["bleu"], 3), F: round(corpus_bleu(hn, refs)["bleu"], 3)}
    dlt, (lo, hi) = paired_bleu_difference(hn, hl, refs)
    out["paired_bleu_form_minus_linear"] = dict(value=round(dlt, 3), ci95=[round(lo, 3), round(hi, 3)])
    # wrist
    span = json.loads((ROOT / "reports" / "wrist_by_signer.json").read_text())["real_signer_span"]["span"]
    six = {n: {rate: {side: [] for side in ("pooled", "left", "right")} for rate in ("raw", "3hz")} for n in ("linear", F)}
    keys = dict(pooled="wrist_speed", left="left_speed", right="right_speed")
    for r in rows:
        for n in ("linear", F):
            st = MultichannelMotion.load(Path(args.composed_dir) / f"{r['clip']}-{n}.npz",
                                         expected_sha256=index[r["clip"]][f"{n}_sha256"])
            c = clip_row(st)
            for rate in ("raw", "3hz"):
                for side, key in keys.items():
                    v = c[rate].get(key)
                    if v is not None:
                        six[n][rate][side].append(v)
    out["wrist_six"] = {}
    for n in six:
        out["wrist_six"][n] = {}
        inside = 0
        for rate in ("raw", "3hz"):
            for side in ("pooled", "left", "right"):
                m = float(np.mean(six[n][rate][side]))
                lo_, hi_ = span[rate][side]
                ok = lo_ <= m <= hi_
                inside += ok
                out["wrist_six"][n][f"{rate}_{side}"] = dict(mean=round(m, 4), span=[lo_, hi_], inside=ok)
        out["wrist_six"][n]["inside_of_6"] = inside
    out["wrist_speed_run_mean"] = {n: round(float(np.mean([r["motion"][n]["wrist_speed"] for r in rows])), 4)
                                   for n in ("linear", F)}
    Path(args.output_file).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
