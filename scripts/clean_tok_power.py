"""Power simulation for the clean-tokenizer stop/go rule (reports/clean_retrain_stage1_rule.md section 5). Mac only, stored
reads only: no instrument runs and nothing trains.

The rule compares two tokenizers' round trips of the same 240 D20-free clips. Its noise is the clip-to-clip spread of the
paired difference, which no stored read measures for a *retrained* tokenizer. The nearest stored analogues are D20 reads
(tok-probes B4/B5, tok-probes-v1) of d2 variants against d2's own round trip: post-hoc codebooks (k256, k512, k1024,
fsq10), no quantiser, truncated stages (q_body4, h8b4f2) and, as the widest case, real against the round trip. Each gives
an empirical vector of per-clip differences on D20-free. The simulation centres it, shifts it by a true difference and
resamples 240 clips, then applies the rule's own statistics (``clean_tok_check.mean_bounds`` with 1,000 resamples; the
rule uses 10,000). BLEU: the same for the paired corpus-BLEU difference. Words: paired top-5 outcomes drawn with a
discordance rate, at the pooled word count.

Usage: ``python scripts/clean_tok_power.py --stored-dir DIR --output-file reports/clean_retrain_stage1_power.json``
(DIR holds the stored form JSONs named as in ``FILES``, each SHA-checked).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import clean_tok_check as K  # noqa: E402

FILES = {  # name -> (file, sha256)
    "v1/real": ("tok-probes-v1_forms_form-real.json", "498dcb55529b225b095443b146af0a7c5fa2226012365446070e085d9df829a9"),
    "v1/blank": ("tok-probes-v1_forms_form-blank.json", "12aeebc3b9692f0825c86a170a8fb81b3f151ce05a9475e582f58b967c0d7bdb"),
    "v1/rt_nearest": ("tok-probes-v1_forms_form-rt_nearest.json", "4577be5a56205038e97c6ff2b091015e9cf3a072f5f1ae40a7708c26819d2817"),
}
PROBE_FORMS = ("round_trip", "k256", "k512", "k1024", "fsq10", "no_quant", "q_body4", "h8b4f2")
PAIRS = [("k512", "round_trip"), ("k256", "round_trip"), ("k1024", "round_trip"), ("fsq10", "round_trip"),
         ("no_quant", "round_trip"), ("q_body4", "round_trip"), ("h8b4f2", "round_trip"), ("v1/real", "v1/rt_nearest")]
SHIFTS = (.012, 0., -.012, -.024, -.036, -.048)
BLEU_SHIFTS = (0., -.25, -.5, -1.)
SIMS, SIM_BOOT, N_WORDS = 1000, 1000, 552


def load(stored_dir: Path, signs: list[str], probe_shas: dict) -> dict:
    out = {}
    names = dict(FILES, **{f: (f"tok-probes_forms_form-{f}.json", probe_shas.get(f)) for f in PROBE_FORMS})
    for name, (file, sha) in names.items():
        raw = (stored_dir / file).read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if sha is not None and digest != sha:
            raise SystemExit(f"{file}: SHA-256 {digest}, expected {sha}")
        data = json.loads(raw)
        at = {s: i for i, s in enumerate(data["signs"])}
        ix = [at[s] for s in signs]
        out[name] = dict(nll=np.asarray(data["nll"], np.float64)[ix, 0], hyps=[data["hypotheses"][i] for i in ix],
                         refs=[data["references"][i] for i in ix], sha256=digest)
    return out


def primary_power(d: np.ndarray, rng) -> dict:
    centred = d - d.mean()
    out = {}
    for shift in SHIFTS:
        passes = 0
        for _ in range(SIMS):
            sample = centred[rng.integers(0, len(d), len(d))] + shift
            b = K.mean_bounds(sample, boot=SIM_BOOT, seed=int(rng.integers(1 << 31)))
            passes += b["bootstrap"][0] > K.MARGIN_NATS and b["t"][0] > K.MARGIN_NATS
        out[f"{shift:+.3f}"] = round(passes / SIMS, 3)
    return out


def bleu_power(a: dict, b: dict, rng) -> dict:
    from signtranslator.eval import s0_metrics as M
    sa, sb = M.bleu_statistics(a["hyps"], a["refs"]), M.bleu_statistics(b["hyps"], b["refs"])
    n = len(a["refs"])
    diffs = np.array([M.bleu_from_statistics(sa[i].sum(0)) - M.bleu_from_statistics(sb[i].sum(0))
                      for i in (rng.integers(0, n, n) for _ in range(SIMS))])
    centred = diffs - diffs.mean()
    return dict(sd=round(float(diffs.std()), 3),
                p_guard_passes={f"{s:+.2f}": round(float(np.mean(centred + s >= K.BLEU_MARGIN)), 3) for s in BLEU_SHIFTS})


def word_power(rng) -> dict:
    out = {}
    for disc in (.10, .20, .30):
        row = {}
        for shift in (0., -.05, -.10):
            # paired binary outcomes: discordant pairs split so that the expected difference is ``shift``
            up, down = disc / 2 + shift / 2, disc / 2 - shift / 2
            draws = rng.choice(3, size=(SIMS, N_WORDS), p=[up, down, 1 - up - down])
            diff = (draws == 0).mean(1) - (draws == 1).mean(1)
            row[f"{shift:+.2f}"] = round(float(np.mean(diff >= K.WORD_MARGIN)), 3)
        out[f"discordance {disc:.2f}"] = row
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stored-dir", required=True)
    parser.add_argument("--d20-free-file", required=True)
    parser.add_argument("--probe-shas", help="JSON file: form -> SHA-256 of the tok-probes forms (recorded in the output)")
    parser.add_argument("--output-file", required=True)
    args = parser.parse_args(argv)
    raw = Path(args.d20_free_file).read_bytes()
    K.check_sha(raw, K.D20_FREE[1], "d20-free")
    signs = [r["sign"] for r in json.loads(raw)["records"]]
    probe_shas = json.loads(Path(args.probe_shas).read_text()) if args.probe_shas else {}
    forms = load(Path(args.stored_dir), signs, probe_shas)
    rng = np.random.default_rng(20270101)
    rows = {}
    for a, b in PAIRS:
        d = forms[b]["nll"] - forms[a]["nll"]                 # margin(a) - margin(b), per clip
        rows[f"{a} - {b}"] = dict(sd=round(float(d.std(ddof=1)), 4), observed_mean=round(float(d.mean()), 4),
                                  p_pass_by_true_difference=primary_power(d, rng),
                                  bleu=bleu_power(forms[a], forms[b], rng))
    blank = forms["v1/blank"]["nll"]
    levels = {f: round(float(np.mean(blank - forms[f]["nll"])), 4) for f in ("v1/real", "v1/rt_nearest")}
    report = dict(kind="clean-tok-s1-power", clips=len(signs), sims=SIMS, sim_boot=SIM_BOOT,
                  rule=dict(margin_nats=K.MARGIN_NATS, bleu_margin=K.BLEU_MARGIN, word_margin=K.WORD_MARGIN),
                  d2_levels_on_d20_free=dict(margins_over_blank=levels),
                  pairs=rows, words=word_power(rng),
                  inputs={k: v["sha256"] for k, v in forms.items()})
    Path(args.output_file).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: dict(sd=v["sd"], p=v["p_pass_by_true_difference"], bleu=v["bleu"]["p_guard_passes"]) for k, v in rows.items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
