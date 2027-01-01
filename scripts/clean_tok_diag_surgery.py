"""Clean retrain stage 1 diagnosis, report only: T-c with its outlier codebook entries disabled (a CPU counterfactual).

An entry is an outlier when its norm exceeds ``--factor`` times the median norm of its part's stage codebook. Disabled
entries are moved to a far sentinel (norm 1e12) so the nearest-neighbour search never picks them; nothing else changes.
The modified tokenizer exists only in memory and is never saved or used for anything but this measurement.

Writes, per group, batch-16 (the read's padding and order) and batch-1 per-clip errors, in ``clean_tok_diag``'s format.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]


def disable_outliers(model, factor: float) -> dict:
    import torch
    counts = {}
    with torch.no_grad():
        for part, _ in model.parts:
            codes = model.quantizers[part].codes                      # (Q, C, D)
            norms = codes.norm(dim=-1)
            bad = norms > factor * norms.median(1, keepdim=True).values
            codes[bad] = 1e12 / codes.shape[-1] ** .5
            counts[part] = [int(x) for x in bad.sum(1)]
    return counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", default="words-asllvd,words-rit")
    parser.add_argument("--models", default="Tc,d2", help="tokenizers to treat (each as '<name>-fix')")
    parser.add_argument("--factor", type=float, default=50.)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    import numpy as np
    import torch
    import clean_tok_diag as D
    import diagnose_tokenizer as dt
    import s2_lib as L
    from evaluate_text_to_motion import at_rate
    from signtranslator.data.layout_adapter import conform
    from signtranslator.data_engineering.corpus_manifest import ContentCache, load_sample
    from train_text_to_motion import make_store
    torch.set_num_threads(1)
    store = make_store("r2")
    read = json.loads(store.get(D.READ[0]))
    emix = L.load_manifest_at(store, L.EVAL_MIX, L.EVAL_MIX_SHA)
    cache = ContentCache(Path(args.cache), 4 * 2 ** 30)
    template = load_sample(next(r for r in emix["records"] if r.get("corpus") == L.H2S and r.get("partition") == "train"),
                           "continuous", cache=cache, fetch=store.get)
    at = {(r["corpus"], r["sign"]): r for r in emix["records"] if r.get("partition") == "val"}
    corpus_of = {"words-asllvd": "asllvd-text-v1", "words-rit": "rit-text-r6"}
    out = dict(factor=args.factor, disabled={}, groups={})
    models = {}
    for name in args.models.split(","):
        m, _ = dt.load_tokenizer(store, D.TOKENIZERS[name])
        out["disabled"][name] = disable_outliers(m.eval(), args.factor)
        models[name + "-fix"] = m
    for g in args.groups.split(","):
        recs = [at[(c, s)] for s, c in zip(read["words"]["signs"], read["words"]["corpora"]) if c == corpus_of[g]]
        states = [at_rate(conform(load_sample(r, "continuous", cache=cache, fetch=store.get), template), D.FPS) for r in recs]
        out["groups"][g] = {name: dict(b16=D.per_example_errors(m, states, 16), b1=D.per_example_errors(m, states, 1))
                            for name, m in models.items()}
        print(g, len(states), flush=True)
    Path(args.out).write_text(json.dumps(out))
    print(json.dumps(out["disabled"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
