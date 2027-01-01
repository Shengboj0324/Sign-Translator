"""Clean retrain stage 1 diagnosis (REPORT ONLY; report: ``reports/clean_retrain_stage1_diagnosis.md``).

Why does T-c (d2c's best, the clean tokenizer) reconstruct ASLLVD / RIT faces and blinks 2-2.5x worse than d2? This
script measures, per clip, for several clip groups:

- coverage of each channel (valid, observed-of-valid, mean confidence on valid frames) and the face / blink value
  statistics (sum, sum of squares, frame-to-frame speed) over valid frames;
- per tokenizer, per channel: the summed absolute reconstruction error over the channel's valid frames, both for the
  full 8-stage round trip (``tokenizer_domain_check.channel_errors``'s quantity, computed per example in batches of 16
  in the read's order, so the pooled word values reproduce the declared read's) and for the "floor" (the decoder on the
  unquantised latents: encoder/decoder alone, no codebook).

Nothing here trains, selects or decides; no declared read is made. Groups (``--group``):
  words-asllvd / words-rit: the declared read's 411 / 141 word clips (order from read.json), loaded as the read did;
  d20: D20-free's 240 How2Sign val clips (loaded as the read did);
  tr-asllvd / tr-rit / tr-plan / tr-h2s: seeded samples of the clean mix's training records (ASLLVD, RIT, ASLLRP plans,
  How2Sign c02); tr-yt: a seeded sample of d2's YouTube-ASL training records; val-asllvd-all: every ASLLVD val clip.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

O = "acquisition/2026-10-17-v1/youtube-asl-v1"
P = "acquisition/2026-10-17-v1/derived/clean-retrain-s1"
READ = (f"{P}/check/read.json", "cd492595e8b9d42cc04b63a7902431e05710198f958b14890bd533015b9af89f")
CLEAN_MIX = (f"{P}/clean-tok-core-v1/manifest.json", "22a79baacd04eb5a5805c75990c2a23f66982c0c54be9275b8396500261f79bd")
D2_MIX = (f"{O}/round3c-mixed-v1/manifest.json", "004bf6596a2330ee5f840bfeef0d233174f63d0602f72465b6c28a21078d00fd")
TOKENIZERS = {
    "d2": "training-runs/tokens-rvq-d0b-r3d-d2/checkpoints/step-00005000.pt",
    "Tc": "training-runs/tokens-rvq-clean-s1-d2c/checkpoints/step-00006000.pt",
    "s8": "training-runs/tokens-rvq-d0b-r3c-s8/checkpoints/step-00034000.pt",
    "s8c": "training-runs/tokens-rvq-clean-s1-s8c/checkpoints/step-00022000.pt",
    "d2c-2k": "training-runs/tokens-rvq-clean-s1-d2c/checkpoints/step-00002000.pt",
    "s8c-6k": "training-runs/tokens-rvq-clean-s1-s8c/checkpoints/step-00006000.pt",
}
SHAS = {"d2": "021ee00a777261f915c2738efb671115c71eaf790f953ffc791931761dda08de",
        "Tc": "1f67e6ea6dc8cae9ab51da792b5ae6133f83cf7ef787d57d3f6118e56269502f",
        "s8": "36f2c84ec96d958d2d1adb3feb15413fca1ed07bac3cf3e3e5b9db2b6b0606e1",
        "s8c": "86bb44d3c692e0d998121294eeb8c5a322fa86e1f7d95ae3ad20f351d329b091"}
STAT_CHANNELS = ("face", "blink", "head_rotation", "left_hand", "right_hand", "body")
FPS = 24.


def per_example_errors(model, states, batch: int = 16) -> list[dict]:
    """Per example: {channel: [full_sum, floor_sum, count, scale_sum, full_max]} over the channel's valid frames (the
    quantity of ``tokenizer_domain_check.channel_errors``, whose pooled mean is sum(full_sum) / sum(count); full_max is
    the largest single-frame error). ``batch`` 16 in the read's order reproduces the read's padding; 1 has none."""
    import torch
    import diagnose_tokenizer as dt
    from signtranslator.data.multichannel import collate_multichannel
    from signtranslator.generation.text_to_motion import diffusion_layout, diffusion_targets
    cfg = model.config.motion
    layout = diffusion_layout(cfg)
    out = []
    with torch.no_grad():
        for i in range(0, len(states), batch):
            b = collate_multichannel(states[i:i + batch])
            unit = diffusion_targets(cfg, b)
            rec = dt.reconstructions(model, unit)
            fv = b.frame_valid
            rows = [dict() for _ in range(unit.shape[0])]
            off = 0
            for entry in layout:
                name, width = entry[0], entry[3]
                valid = b.channels[name].valid.any(-1) & fv if name in b.channels else fv
                x = unit[..., off:off + width]
                full = (rec["full"][..., off:off + width] - x).abs().mean(-1) * valid
                floor = (rec["floor"][..., off:off + width] - x).abs().mean(-1) * valid
                m = (x * valid[..., None]).sum(1, keepdim=True) / valid.sum(1).clamp(min=1)[:, None, None]
                scale = (x - m).abs().mean(-1) * valid
                for j in range(unit.shape[0]):
                    n = int(valid[j].sum())
                    if n:
                        rows[j][name] = [float(full[j].sum()), float(floor[j].sum()), n, float(scale[j].sum()),
                                         float(full[j].max())]
                off += width
            out += rows
    return out


def clip_statistics(state) -> dict:
    """Coverage and value statistics of one state (valid frames only)."""
    out = dict(frames=int(len(state.timestamps)))
    for name in STAT_CHANNELS:
        ch = state.channels.get(name)
        if ch is None:
            out[name] = None
            continue
        valid = np.asarray(ch.valid).any(-1)
        observed = (np.asarray(ch.observed) & np.asarray(ch.valid)).any(-1)
        conf = np.asarray(ch.confidence)
        row = dict(valid=float(valid.mean()), observed_of_valid=float(observed[valid].mean()) if valid.any() else None,
                   confidence=float(conf[valid].mean()) if valid.any() else None)
        if name in ("face", "blink") and valid.any():
            v = np.asarray(ch.values, np.float64).reshape(len(valid), -1)[valid]
            row.update(n=int(len(v)), sum=v.sum(0).round(6).tolist(), sumsq=(v ** 2).sum(0).round(6).tolist())
            both = valid[1:] & valid[:-1]
            if both.any():
                full = np.asarray(ch.values, np.float64).reshape(len(valid), -1)
                d = np.abs(full[1:] - full[:-1])[both]
                row.update(speed=float(d.mean()), speed_n=int(both.sum()))
        out[name] = row
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", required=True)
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--tokenizers", default=",".join(TOKENIZERS), help="batch-1 (unpadded) errors")
    parser.add_argument("--batched", default="d2,Tc", help="also batch-16 errors in the group's order (the read's padding)")
    args = parser.parse_args(argv)
    import hashlib
    import torch
    import diagnose_tokenizer as dt
    import s2_lib as L
    from evaluate_text_to_motion import at_rate
    from signtranslator.data.layout_adapter import conform
    from signtranslator.data_engineering.corpus_manifest import ContentCache, load_sample
    from train_text_to_motion import make_store
    torch.set_num_threads(1)
    store = make_store("r2")
    started = time.time()
    raw = store.get(READ[0])
    assert hashlib.sha256(raw).hexdigest() == READ[1]
    read = json.loads(raw)
    emix = L.load_manifest_at(store, L.EVAL_MIX, L.EVAL_MIX_SHA)
    cache = ContentCache(Path(args.cache), 4 * 2 ** 30)
    template = load_sample(next(r for r in emix["records"] if r.get("corpus") == L.H2S and r.get("partition") == "train"),
                           "continuous", cache=cache, fetch=store.get)

    def words_of(corpus):
        at = {(r["corpus"], r["sign"]): r for r in emix["records"] if r.get("partition") == "val"}
        return [at[(c, s)] for s, c in zip(read["words"]["signs"], read["words"]["corpora"]) if c == corpus]

    def sample(manifest, corpus, partition, n, component=None):
        rows = [r for r in manifest["records"] if r["corpus"] == corpus and r["partition"] == partition
                and (component is None or r.get("signer_component") == component)]
        rng = np.random.default_rng(0)
        return [rows[i] for i in sorted(rng.choice(len(rows), min(n, len(rows)), replace=False))]

    g = args.group
    conformed = True
    if g == "words-asllvd":
        records = words_of("asllvd-text-v1")
    elif g == "words-rit":
        records = words_of("rit-text-r6")
    elif g == "d20":
        from clean_tok_check import sentence_records
        _, records, _ = sentence_records(store, 0)
        conformed = False
    elif g == "val-asllvd-all":
        records = [r for r in emix["records"] if r["corpus"] == "asllvd-text-v1" and r["partition"] == "val"]
    else:
        cmix = L.load_manifest_at(store, *CLEAN_MIX)
        if g == "tr-asllvd":
            records = sample(cmix, "asllvd-text-v1", "train", args.n)
        elif g == "tr-rit":
            records = sample(cmix, "rit-text-r6", "train", args.n)
        elif g == "tr-plan":
            records = sample(cmix, "asllrp-dai2-plan-v2", "train", args.n)
        elif g == "tr-h2s":
            records = sample(cmix, L.H2S, "train", args.n, "c02")
        elif g == "tr-yt":
            records = sample(L.load_manifest_at(store, *D2_MIX), "youtube-asl-v1", "train", args.n)
        else:
            raise SystemExit(f"unknown group {g}")
    if conformed:
        states = [at_rate(conform(load_sample(r, "continuous", cache=cache, fetch=store.get), template), FPS) for r in records]
    else:
        states = L.load_states(store, records, threads=2)
    loaded = time.time()
    result = dict(group=g, clips=[dict(corpus=r["corpus"], sign=r["sign"], partition=r["partition"],
                                       performer=r.get("performer_sha256"), component=r.get("signer_component"),
                                       stats=clip_statistics(s)) for r, s in zip(records, states)],
                  errors={}, errors_b16={}, seconds={})
    for name in dict.fromkeys(args.tokenizers.split(",") + [b for b in args.batched.split(",") if b]):
        key = TOKENIZERS[name]
        blob = store.get(key)
        if name in SHAS and hashlib.sha256(blob).hexdigest() != SHAS[name]:
            raise SystemExit(f"{name}: SHA mismatch")
        model, _ = dt.load_tokenizer(store, key)
        t = time.time()
        if name in args.tokenizers.split(","):
            result["errors"][name] = per_example_errors(model.eval(), states, batch=1)
        if name in args.batched.split(","):
            result["errors_b16"][name] = per_example_errors(model.eval(), states, batch=16)
        result["seconds"][name] = round(time.time() - t, 1)
    result["seconds"]["load"] = round(loaded - started, 1)
    Path(args.out).write_text(json.dumps(result))
    print(g, len(records), result["seconds"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
