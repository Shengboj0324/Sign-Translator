"""Stage B of the local composition read: back-translator v1 reads the states ``compose_learned.py`` wrote (the
official form with linear joins and with learned joins) on D20 at predicted timing (report only, local CPU).

Per clip: v1's per-token likelihood of the own reference and of the stored deranged reference, and the beam-4
hypothesis, for both forms. Anchors: the linear form must reproduce the stored a10 read's likelihood of
``core_crossfade@predicted`` (to the stored rounding) and its hypothesis; both are counted. The blank at predicted
length is the stored ``blank@predicted`` likelihood (the same for both forms). Writes one JSON, refuses to overwrite.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]

O = "acquisition/2026-10-17-v1/youtube-asl-v1"
STORED_SHARD = f"{O}/round20/phase-a/a10-predicted-gains-r10-shard0.json"
STORED_SHARD_SHA = "659b4f0050e19c0e27e5f924dc56f172ffe9d726330fc1246ebbe886b56cbc49"
TRANSLATOR_RUN = "back-translator-kp2d-uwb-ft-v1"
FORM = "core_crossfade@predicted"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--composed-dir", required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--clips", type=int, default=500)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--forms", default="linear,learned")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--output-file", required=True)
    args = p.parse_args(argv)
    if Path(args.output_file).exists():
        raise SystemExit(f"{args.output_file} exists")
    import torch
    torch.set_num_threads(1)
    import score_back_translation as sbt
    from signtranslator.pose.multichannel import MultichannelMotion
    from tcommon import CachingStore, load_v1_lean
    from train_text_to_motion import make_store
    store = CachingStore(make_store("r2"), Path(args.cache_dir))
    raw = store.get(STORED_SHARD)
    if hashlib.sha256(raw).hexdigest() != STORED_SHARD_SHA:
        raise SystemExit("the stored a10 shard differs from its pin")
    shard = json.loads(raw)
    del raw
    rows = {c["clip"]: c for c in shard["clips"]}
    texts, perm = shard["texts"], shard["reference_derangement"]
    index = {}
    for f in sorted(Path(args.composed_dir).glob("index-*.json")):
        for r in json.loads(f.read_text())["rows"]:
            index[r["clip"]] = r
    kp = json.loads(store.get(f"training-runs/{TRANSLATOR_RUN}/best.json"))["checkpoint_key"]
    translator, kind = load_v1_lean(store, kp, Path(args.cache_dir))
    clips = [i for i in range(args.start, min(500, args.start + args.clips)) if i in index and "check" in index[i]]
    out = []
    for b0 in range(0, len(clips), args.batch):
        group = clips[b0:b0 + args.batch]
        states = {name: [MultichannelMotion.load(Path(args.composed_dir) / f"{i}-{name}.npz",
                                                 expected_sha256=index[i][f"{name}_sha256"]) for i in group]
                  for name in args.forms.split(",")}
        res = {}
        for name, st in states.items():
            own = sbt.reference_log_likelihood(translator, kind, st, [texts[i] for i in group], batch=args.batch)
            wrong = sbt.reference_log_likelihood(translator, kind, st, [texts[perm[i]] for i in group], batch=args.batch)
            hyp = sbt.translate(translator, kind, st, batch=args.batch)
            res[name] = (own, wrong, hyp)
        for k, i in enumerate(group):
            row = rows[i]
            out.append(dict(clip=i, sign=row["sign"],
                            likelihood={n: [res[n][0][k]["per_token"], res[n][1][k]["per_token"], res[n][0][k]["tokens"]]
                                        for n in res},
                            hypotheses={n: res[n][2][k] for n in res},
                            stored=dict(likelihood=row["likelihood"][FORM], blank=row["likelihood"]["blank@predicted"],
                                        real=row["likelihood"]["real"], hypothesis=row["hypotheses"][FORM]),
                            motion=index[i]["motion"], exact_rebuild=index[i]["check"]["exact"]))
        print(f"{b0 + len(group)} of {len(clips)}, rss {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB",
              flush=True)
    payload = dict(kind="transition-composed-read", settings=vars(args), translator=kp, rows=out,
                   texts={str(i): texts[i] for i in clips},
                   peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)
    tmp = Path(args.output_file).with_suffix(".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, args.output_file)
    print("done", args.output_file, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
