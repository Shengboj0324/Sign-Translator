"""Clean retrain stage 1b: the tokenizer checkpoint health check (rule: ``reports/clean_retrain_stage1b_rule.md``).

Stage 1's T-c carried a poisoned left-hand codebook (entries of norm up to 721,839 against d2's 55) and an encoder that
answers all-zero frames with latents of norm ~10^8, so a clip that batch padding extends by one zero frame decoded to
garbage (``reports/clean_retrain_stage1_diagnosis.md``). This module measures, for one tokenizer (its EMA weights, as
every reader loads them), on a fixed set of clips:

- ``codebook``: per part and stage, the largest and the median codebook entry norm; ``outlier_ratio`` is the largest
  entry over its own stage's median, over every part and stage; ``max_norm`` the largest entry norm;
- ``zero``: per part, the largest encoder latent norm on an all-zero 40-frame input over the largest latent norm on the
  clips' valid tokens (each clip alone); ``zero_ratio`` is the largest over parts;
- ``padding``: each clip alone, with 0 and with p in ``PADS`` zero frames appended (what batch padding feeds the
  tokenizer), the pooled reconstruction error of every channel on the clip's own valid frames; ``padding_ratio`` is the
  largest error(p) / error(0) over channels and p;
- ``batch``: the pooled error of every channel with the clips alone (b1) and in consecutive batches of 16 in the given
  order (b16, the reads' batching); ``batch_ratio`` is the largest b16 / b1 over channels.

The error is ``tokenizer_domain_check.channel_errors``'s quantity: the mean absolute error of the full 8-stage round
trip in the unit space over each channel's valid frames, no gains. ``healthy`` applies the declared limits (calibrated on
stored checkpoints before declaring; ``reports/clean_retrain_stage1b_health_calibration.json``). Nothing here trains.

CLI (calibration, report only): ``python scripts/clean_tok_health.py --checkpoints NAME=KEY,... --out FILE --cache DIR``
measures stored checkpoints on the health clips (``health_records``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

PADS = (1, 2, 3, 4, 8, 16)
BATCH = 16
ZERO_FRAMES = 40
# ---- the declared health limits (rule section 3): a checkpoint is healthy only when every measure is at or below ----
# calibrated on 19 stored checkpoints before declaring (rule section 3): the structural limits sit at the geometric
# midpoint between the largest accepted tokenizer's value and the smallest defective checkpoint's
OUTLIER_RATIO_LIMIT = 1500.     # largest codebook entry / its stage's median entry norm (any part, any stage);
                                # accepted max 267 (d1), defective min 8,322 (d2c step 8,000)
ZERO_RATIO_LIMIT = 4000.        # all-zero-input latent norm / largest real latent norm (any part);
                                # accepted max 543 (d4), defective min 29,371 (d2c step 4,000)
PADDING_RATIO_LIMIT = 1.10      # error with p zero frames appended / error alone (any channel, any p in PADS);
                                # accepted max 1.0053, d2c step 2,000 1.0166, defective min 1.91
BATCH_RATIO_LIMIT = 1.10        # error in batches of 16 / error alone (any channel); accepted max 1.0047, T-c 1.55
# the health clips: seeded samples of the clean mix, none of them a judge clip (How2Sign c04 is the mix's checkpoint-
# selection set; the others are training clips); the order is the b16 order
CLEAN_MIX = ("acquisition/2026-10-17-v1/derived/clean-retrain-s1/clean-tok-core-v1/manifest.json",
             "22a79baacd04eb5a5805c75990c2a23f66982c0c54be9275b8396500261f79bd")
HEALTH_SAMPLE = (("how2sign-two-view-text-v1", "val", 32), ("asllvd-text-v1", "train", 16), ("rit-text-r6", "train", 16),
                 ("asllrp-dai2-plan-v2", "train", 16), ("how2sign-two-view-text-v1", "train", 16))
HEALTH_SEED = 1
FPS = 24.


def health_records(manifest) -> list[dict]:
    """The health clips: for each (corpus, partition, n) of ``HEALTH_SAMPLE``, n records drawn without replacement
    (seed ``HEALTH_SEED``, in manifest order), concatenated in that order."""
    rng = np.random.default_rng(HEALTH_SEED)
    out = []
    for corpus, partition, n in HEALTH_SAMPLE:
        rows = [r for r in manifest["records"] if r.get("corpus") == corpus and r.get("partition") == partition]
        if len(rows) < n:
            raise SystemExit(f"health sample: {corpus}/{partition} has {len(rows)} records, fewer than {n}")
        out += [rows[i] for i in sorted(rng.choice(len(rows), n, replace=False))]
    return out


def load_health_states(store, manifest, cache_dir: str) -> tuple[list[dict], list]:
    """(records, states): conformed to How2Sign's layouts and resampled to 24 fps, as the trainer reads them."""
    from evaluate_text_to_motion import at_rate
    from signtranslator.data.layout_adapter import conform
    from signtranslator.data_engineering.corpus_manifest import ContentCache, load_sample
    cache = ContentCache(Path(cache_dir), 4 * 2 ** 30)
    records = health_records(manifest)
    template = load_sample(next(r for r in manifest["records"] if r.get("corpus") == "how2sign-two-view-text-v1"
                                and r.get("partition") == "train"), "continuous", cache=cache, fetch=store.get)
    states = [at_rate(conform(load_sample(r, "continuous", cache=cache, fetch=store.get), template), FPS) for r in records]
    return records, states


# ---- measures (pure functions of a model and states) ---------------------------------------------------------------------

def codebook_statistics(model) -> dict:
    parts = {}
    worst, top = 0., 0.
    for part, _ in model.parts:
        norms = model.quantizers[part].codes.detach().double().norm(dim=-1)          # (Q, C)
        largest, median = norms.max(1).values, norms.median(1).values
        ratios = (largest / median.clamp_min(1e-12)).tolist()
        parts[part] = dict(max_norm=[round(float(x), 3) for x in largest], median_norm=[round(float(x), 4) for x in median],
                           ratio=[round(float(x), 2) for x in ratios])
        worst, top = max(worst, max(ratios)), max(top, float(largest.max()))
    return dict(parts=parts, outlier_ratio=round(worst, 3), max_norm=round(top, 3))


def _round_trip(model, unit, frames: int):
    latents = model.encode(unit)
    quantized, _, _ = model.quantize(latents)
    return model.decode_latents(quantized, unit.shape[1])[:, :frames], latents


def _accumulate(totals: dict, model, batch, unit, rec) -> None:
    """Add each channel's summed absolute error and frame count over valid frames (channel_errors' quantity)."""
    from signtranslator.generation.text_to_motion import diffusion_layout
    off = 0
    for entry in diffusion_layout(model.config.motion):
        name, width = entry[0], entry[3]
        valid = batch.channels[name].valid.any(-1) & batch.frame_valid if name in batch.channels else batch.frame_valid
        if valid.any():
            err = (rec[..., off:off + width] - unit[..., off:off + width]).abs().mean(-1)[valid]
            s, n = totals.get(name, (0., 0))
            totals[name] = (s + float(err.sum()), n + int(valid.sum()))          # as channel_errors sums
        off += width


def measure(model, states, *, pads=PADS, batch: int = BATCH) -> dict:
    """Every health measure of ``model`` on ``states`` (see the module docstring), on the model's device (inputs are
    built on the CPU and moved; errors are summed on the CPU)."""
    import torch
    import torch.nn.functional as F
    from signtranslator.data.multichannel import collate_multichannel
    from signtranslator.generation.text_to_motion import diffusion_targets
    model = model.eval()
    device = next(model.parameters()).device
    cfg = model.config.motion
    alone = {p: {} for p in (0, *pads)}
    batched, real_max = {}, {}
    with torch.no_grad():
        for s in states:
            b = collate_multichannel([s])
            unit = diffusion_targets(cfg, b)
            frames = unit.shape[1]
            on = unit.to(device)
            for p in (0, *pads):
                rec, latents = _round_trip(model, F.pad(on, (0, 0, 0, p)), frames)
                _accumulate(alone[p], model, b, unit, rec.cpu())
                if p == 0:
                    valid = model.token_valid(b.frame_valid)[0]
                    for part, z in latents.items():
                        z = z[0].cpu()
                        top = float(z[valid].norm(dim=-1).max()) if bool(valid.any()) else 0.
                        real_max[part] = max(real_max.get(part, 0.), top)
        for i in range(0, len(states), batch):
            b = collate_multichannel(states[i:i + batch])
            unit = diffusion_targets(cfg, b)
            rec, _ = _round_trip(model, unit.to(device), unit.shape[1])
            _accumulate(batched, model, b, unit, rec.cpu())
        zero = model.encode(torch.zeros(1, ZERO_FRAMES, cfg_width(model), device=device))
    errors = {p: {k: s / n for k, (s, n) in alone[p].items()} for p in alone}
    b16 = {k: s / n for k, (s, n) in batched.items()}
    padding_ratio = max(errors[p][k] / errors[0][k] for p in pads for k in errors[0] if errors[0][k] > 0)
    batch_ratio = max(b16[k] / errors[0][k] for k in errors[0] if errors[0][k] > 0)
    zero_parts = {part: dict(zero=round(float(z[0].norm(dim=-1).max()), 3), real=round(real_max[part], 3))
                  for part, z in zero.items()}
    zero_ratio = max(v["zero"] / max(v["real"], 1e-12) for v in zero_parts.values())
    return dict(codebook=codebook_statistics(model), zero=dict(parts=zero_parts, zero_ratio=round(zero_ratio, 3)),
                padding=dict(errors={str(p): {k: round(v, 6) for k, v in e.items()} for p, e in errors.items()},
                             padding_ratio=round(padding_ratio, 4)),
                batch=dict(b1={k: round(v, 6) for k, v in errors[0].items()}, b16={k: round(v, 6) for k, v in b16.items()},
                           batch_ratio=round(batch_ratio, 4)),
                clips=len(states))


def full_float32() -> None:
    """No TF32 on GPUs (reads compare errors across platforms to 1e-3)."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def cfg_width(model) -> int:
    return int(model.config.width)


def healthy(measures: dict) -> dict:
    """The declared health verdict of one checkpoint's measures: every ratio finite and at or below its limit."""
    values = dict(outlier_ratio=measures["codebook"]["outlier_ratio"], zero_ratio=measures["zero"]["zero_ratio"],
                  padding_ratio=measures["padding"]["padding_ratio"], batch_ratio=measures["batch"]["batch_ratio"])
    limits = dict(outlier_ratio=OUTLIER_RATIO_LIMIT, zero_ratio=ZERO_RATIO_LIMIT, padding_ratio=PADDING_RATIO_LIMIT,
                  batch_ratio=BATCH_RATIO_LIMIT)
    failed = sorted(k for k, v in values.items() if not (isinstance(v, (int, float)) and math.isfinite(v) and v <= limits[k]))
    return dict(healthy=not failed, failed=failed, values=values, limits=limits)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoints", required=True, help="NAME=KEY[@SHA256],...; KEY may be prior:KEY (its tokenizer)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    import io
    import torch
    import diagnose_tokenizer as dt
    import s2_lib as L
    from signtranslator.generation.motion_rvq import MotionRVQ, RVQPriorConfig
    from train_text_to_motion import make_store
    torch.set_num_threads(args.threads)
    store = make_store("r2")
    manifest = L.load_manifest_at(store, *CLEAN_MIX)
    records, states = load_health_states(store, manifest, args.cache)
    out = dict(records=[dict(corpus=r["corpus"], sign=r["sign"], partition=r["partition"]) for r in records],
               limits=dict(outlier_ratio=OUTLIER_RATIO_LIMIT, zero_ratio=ZERO_RATIO_LIMIT,
                           padding_ratio=PADDING_RATIO_LIMIT, batch_ratio=BATCH_RATIO_LIMIT), checkpoints={})
    for item in args.checkpoints.split(","):
        name, spec = item.split("=", 1)
        key, _, sha = spec.partition("@")
        started = time.time()
        if key.startswith("prior:"):                   # a prior's embedded tokenizer (what generation decodes with)
            key = key[6:]
            blob = store.get(key)
            saved = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
            model = MotionRVQ(RVQPriorConfig.from_dict(saved["config"]).tokenizer)
            model.load_state_dict(saved["tokenizer_state"])
            source = dict(prior=key, tokenizer_key=saved.get("tokenizer_key"), tokenizer_sha256=saved.get("tokenizer_sha256"))
        else:
            blob = store.get(key)
            model, saved = dt.load_tokenizer(store, key)
            source = dict(step=saved.get("step"), validation=(saved.get("validation") or {}).get("val/loss"))
        digest = hashlib.sha256(blob).hexdigest()
        if sha and digest != sha:
            raise SystemExit(f"{name}: SHA-256 {digest}, expected {sha}")
        m = measure(model.eval(), states)
        out["checkpoints"][name] = dict(key=key, sha256=digest, source=source, measures=m, verdict=healthy(m),
                                        seconds=round(time.time() - started, 1))
        print(name, json.dumps(out["checkpoints"][name]["verdict"]), round(time.time() - started, 1), flush=True)
        Path(args.out).write_text(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
