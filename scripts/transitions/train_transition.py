"""Train the transition model (``signtranslator.generation.transition_model``) on windows from ``build_windows.py``.

CPU by default (``--device mps`` works too). AdamW, cosine schedule with warmup, gradient clipping, a fixed seed.
Every ``--eval-every`` steps the held-out windows' loss is logged; the last step's weights are saved (no selection on
held-out data, so held-out metrics stay unbiased). Writes ``<prefix>.pt`` (weights and config only) and
``<prefix>.json`` (settings, the windows' hashes, the loss curve). Refuses to overwrite.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]

KEYS = ("ctx_a", "ok_a", "target", "ok_t", "ctx_b", "ok_b", "n")


def load_windows(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in KEYS}


def batch_of(data: dict, idx, torch):
    out = {k: torch.from_numpy(np.ascontiguousarray(data[k][idx])) for k in KEYS}
    out["n"] = out["n"].long()
    return out


def evaluate_loss(model, data, torch, tl, batch: int = 256, weights=None) -> dict:
    model.eval()
    sums, count = {}, 0
    with torch.no_grad():
        for i in range(0, len(data["n"]), batch):
            b = batch_of(data, np.arange(i, min(i + batch, len(data["n"]))), torch)
            pred = model(b["ctx_a"], b["ok_a"], b["ctx_b"], b["ok_b"], b["n"])
            terms = tl.transition_loss(pred, b["target"], b["ok_t"], b["ctx_a"], b["ok_a"], b["ctx_b"], b["ok_b"], b["n"],
                                       weights=weights)
            k = len(b["n"])
            for name, v in terms.items():
                sums[name] = sums.get(name, 0.) + float(v) * k
            count += k
    model.train()
    return {k: round(v / count, 5) for k, v in sums.items()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train", required=True, nargs="+", help="windows npz files (How2Sign train split; ASLLRP train)")
    p.add_argument("--heldout", required=True, help="windows npz (How2Sign held-out videos)")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=.1)
    p.add_argument("--baseline", choices=("linear", "minimum_jerk"), default="linear")
    p.add_argument("--context", type=int, default=8)
    p.add_argument("--max-gap", type=int, default=24)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--loss-weights", help="JSON of transition_loss weights (default: the module's)")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--output-prefix", required=True)
    args = p.parse_args(argv)
    out_pt, out_json = Path(f"{args.output_prefix}.pt"), Path(f"{args.output_prefix}.json")
    if out_pt.exists() or out_json.exists():
        raise SystemExit(f"{args.output_prefix}.* exists")
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    from signtranslator.generation import transition_model as tl
    parts = [load_windows(t) for t in args.train]
    train = {k: np.concatenate([d[k] for d in parts]) for k in KEYS}
    del parts
    held = load_windows(args.heldout)
    for d in (train, held):
        if d["ctx_a"].shape[1] != args.context or d["target"].shape[1] != args.max_gap:
            raise SystemExit("the windows' context or gap size differs from the model's")
    cfg = tl.TransitionConfig(context=args.context, max_gap=args.max_gap, width=args.width, layers=args.layers,
                              heads=args.heads, dropout=args.dropout, baseline=args.baseline)
    model = tl.build_model(cfg).to(args.device)
    weights = json.loads(args.loss_weights) if args.loss_weights else None
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    rng = np.random.default_rng(args.seed)
    curve = [dict(step=0, heldout=evaluate_loss(model, held, torch, tl, weights=weights))]
    print(f"params {params}, train {len(train['n'])}, heldout {len(held['n'])}, start {curve[0]}", flush=True)
    clock = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        lr = args.lr * (step / args.warmup if step <= args.warmup else
                        .5 * (1 + math.cos(math.pi * (step - args.warmup) / max(1, args.steps - args.warmup))))
        for g in opt.param_groups:
            g["lr"] = lr
        b = batch_of(train, rng.integers(0, len(train["n"]), args.batch), torch)
        b = {k: v.to(args.device) for k, v in b.items()}
        pred = model(b["ctx_a"], b["ok_a"], b["ctx_b"], b["ok_b"], b["n"])
        terms = tl.transition_loss(pred, b["target"], b["ok_t"], b["ctx_a"], b["ok_a"], b["ctx_b"], b["ok_b"], b["n"],
                                   weights=weights)
        opt.zero_grad()
        terms["total"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            model.cpu()
            row = dict(step=step, train_total=round(float(terms["total"].detach()), 5), heldout=evaluate_loss(model, held, torch, tl, weights=weights),
                       seconds=round(time.time() - clock, 1))
            model.to(args.device)
            curve.append(row)
            print(json.dumps(row), flush=True)
    model.cpu().eval()
    sha = tl.save_model(model, out_pt)
    payload = dict(kind="transition-model-run", settings=vars(args), config=cfg.__dict__, config_sha256=cfg.sha256(),
                   params=params, model_sha256=sha, curve=curve,
                   train_npz_sha256=[hashlib.sha256(Path(t).read_bytes()).hexdigest() for t in args.train],
                   heldout_npz_sha256=hashlib.sha256(Path(args.heldout).read_bytes()).hexdigest(),
                   peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)
    out_json.write_text(json.dumps(payload, indent=1))
    print("saved", out_pt, sha, f"peak {payload['peak_rss_gb']:.2f} GB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
