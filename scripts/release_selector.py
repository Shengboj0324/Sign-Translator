"""Release-clean best-of-16 selector: the sentence set and the held-out recogniser read of its comparison with v3d
(reports/release_licence_audit.md, section 4, a draft rule: nothing here is declared).

Two subcommands, both write-once (``--output-key`` or ``--output-file``) and read-only on everything else.

**free-set**: D20 without the rater draw. The draw (``round20/rater-read-1/draw.json``, pinned) lists the 260 D20 clips
that went to raters (``signs``: its pilot 60 and main 200); they are excluded by sign id only, and nothing else of
the draw is read. The rest of D20, in D20's order, is written as a round-20 sentence set named ``D20-free`` (240
clips; ``round20_lib.set_payload``), so ``round15_compose_eval.py --sentences-key`` and ``round20_word_cache.py`` take
it as they take D20. Refused: any set but D20 (its pinned hash), a draw drawn from another set, a draw sign outside
D20, or a result of another size than D20 minus the draw.

**accuracy**: recogniser accuracy on held-out releasable clips, the release-clean selector (``--run``, trained with
``train_sign_recognizer.py --release-clean``) against a comparator (``--baseline-run``, v3d). The clips are the
``gate:<corpus>`` halves of the release-clean run's own data (``train_sign_recognizer.build_v3_data`` rebuilt from its
run.json and checked against its ``data_sha256``): ASLLVD and RIT validation clips that checkpoint selection never
read; the test partitions and How2Sign signer 9 are refused by ``recognizer_corpora.check_loadable`` as always. Each
clip's label is its generator entry; the comparator reads the same clip through ``round20_lib.entry_label`` on its
own label space, so both read "is this clip the entry it is" exactly as best-of-16 asks. Per recogniser: top-1 and
top-5 on the clips it can label, and on the clips both can label (the paired set) the differences with a bootstrap
over entries (clips of one entry resampled together; ``--bootstrap`` resamples, seed 0). Real clips only (the
decoded copies are the tokenizer's, which a public build replaces).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

O = "acquisition/2026-10-17-v1/youtube-asl-v1"
D20_KEY = f"{O}/round20/d20.json"
D20_SHA = "d311703b748821822f65f8e65c5e6bd81422d5e16231171f0ab1ea54e185dabe"
DRAW_KEY = f"{O}/round20/rater-read-1/draw.json"
DRAW_SHA = "84711a05ffc13767d4118de08acef33c012ec7694c42e0c783fafbd9aea5c487"
OUT_PREFIX = f"{O}/round20/release-audit"
FREE_SET = "D20-free"
# the stored D20-free set (written once by ``free-set``, 2026-12-20): D20's 240 clips outside rater draw 1
FREE_SET_KEY = f"{OUT_PREFIX}/d20-free.json"
FREE_SET_SHA = "44bdb083c3ef5f865b704716e608d625d03f5293bc882e306722e75456d38b50"


def pinned(store, key: str, sha: str) -> bytes:
    payload = store.get(key)
    if hashlib.sha256(payload).hexdigest() != sha:
        raise SystemExit(f"{key} does not match its pin {sha[:12]}")
    return payload


def free_set(d20: dict, draw: dict, *, d20_sha: str) -> dict:
    """D20's records outside the draw's ``signs``, in D20's order, as a round-20 sentence set (module text)."""
    from round20_lib import SET_SEED
    if d20.get("kind") != "round20-sentence-set" or d20.get("set") != "D20":
        raise SystemExit("free-set: the sentence set must be D20")
    if draw.get("sentences_sha256") != d20_sha:
        raise SystemExit("free-set: the rater draw was drawn from another sentence set")
    signs = list(draw.get("signs") or ())
    in_d20 = {r["sign"] for r in d20["records"]}
    if not signs or len(set(signs)) != len(signs) or not set(signs) <= in_d20:
        raise SystemExit("free-set: the draw's signs must be distinct D20 clips")
    excluded = set(signs)
    records = [r for r in d20["records"] if r["sign"] not in excluded]
    if len(records) != len(d20["records"]) - len(excluded):
        raise SystemExit("free-set: D20 repeats a clip")
    return dict(kind="round20-sentence-set", set=FREE_SET, seed=SET_SEED,
                rule=(f"D20 (sha {d20_sha[:12]}) without the {len(excluded)} clips of rater draw 1 "
                      f"(draw.json sha {DRAW_SHA[:12]}, its signs: pilot and main), in D20's order; the draw is read "
                      "for its sign ids only"),
                manifest_key=d20["manifest_key"], manifest_sha256=d20["manifest_sha256"],
                counts=dict(d20=len(d20["records"]), excluded_rater_draw=len(excluded), kept=len(records)),
                sentences=len(records), records=[dict(r) for r in records])


def ranks_of(logits, index: dict, labels: list) -> list:
    """The rank (1 = top) of each clip's label among its logits; None for a clip without a label."""
    out = []
    for row, label in zip(logits, labels):
        if label is None:
            out.append(None)
            continue
        at = row[index[label]]
        out.append(int((row > at).sum()) + 1)
    return out


def paired_summary(rows: list[dict], *, bootstrap: int, seed: int = 0) -> dict:
    """``rows``: per clip ``entry``, ``rank`` (the selector's) and ``baseline_rank`` (either may be None). Each
    recogniser on the clips it labels; differences (selector minus baseline) on the clips both label, with a 95%
    bootstrap interval over entries."""
    def acc(ranks, k):
        return round(float(np.mean([r <= k for r in ranks])), 4) if ranks else None
    out = {}
    for name, field in (("selector", "rank"), ("baseline", "baseline_rank")):
        ranks = [r[field] for r in rows if r[field] is not None]
        out[name] = dict(clips=len(ranks), top1=acc(ranks, 1), top5=acc(ranks, 5))
    both = [r for r in rows if r["rank"] is not None and r["baseline_rank"] is not None]
    paired = dict(clips=len(both), entries=len({r["entry"] for r in both}))
    if both:
        by = collections.defaultdict(list)
        for r in both:
            by[r["entry"]].append(r)
        entries = sorted(by)
        rng = np.random.default_rng(seed)
        for k in (1, 5):
            diff = {e: (sum(x["rank"] <= k for x in by[e]) - sum(x["baseline_rank"] <= k for x in by[e]), len(by[e]))
                    for e in entries}
            point = sum(d for d, _ in diff.values()) / len(both)
            draws = []
            for _ in range(bootstrap):
                pick = rng.integers(0, len(entries), len(entries))
                num = sum(diff[entries[i]][0] for i in pick)
                den = sum(diff[entries[i]][1] for i in pick)
                draws.append(num / den)
            lo, hi = (np.percentile(draws, [2.5, 97.5]) if draws else (None, None))
            paired[f"top{k}"] = dict(selector=acc([r["rank"] for r in both], k),
                                     baseline=acc([r["baseline_rank"] for r in both], k),
                                     difference=round(point, 4),
                                     ci95=[round(float(lo), 4), round(float(hi), 4)] if draws else None)
    out["paired"] = paired
    return out


def accuracy(store, args) -> dict:
    import torch
    import train_sign_recognizer as trainer
    import validate_sign_recognizer as vsr
    from round20_lib import entry_label
    from signtranslator.data_engineering.corpus_manifest import ContentCache, load_sample
    from signtranslator.data.layout_adapter import conform
    from signtranslator.pose.resample import resample_motion
    from signtranslator.generation.recognizer_corpora import check_loadable
    run = json.loads(store.get(f"training-runs/{args.run}/run.json"))
    release = (run.get("data") or {}).get("release")
    if not release or not release.get("clean_data"):
        raise SystemExit(f"{args.run} is not a release-clean run (train_sign_recognizer.py --release-clean)")
    a = SimpleNamespace(**dict(trainer.V3_DEFAULTS, **run["args"]))
    cache = ContentCache(Path(args.cache_dir), 8 * 2 ** 30)
    records, labels, _, template, digest = trainer.build_v3_data(store, a, cache, f"training-runs/{args.run}")
    if digest != run["data_sha256"]:
        raise SystemExit("the rebuilt data differ from the run's data_sha256")
    gate = [r for r in records if r["partition"].startswith("gate:")
            and r["continuous"].get("seconds", 0.) <= float(run["args"].get("max_seconds", 8.))]
    if args.limit:
        gate = gate[:args.limit]
    model, own_labels, best = vsr.load_model(store, args.run, args.device)
    base, base_labels, base_best = vsr.load_model(store, args.baseline_run, args.device)
    own_index = {g: k for k, g in enumerate(own_labels)}
    base_index = {g: k for k, g in enumerate(base_labels)}
    fps = float(run["args"].get("fps") or 0.) or None
    rows = []
    for start in range(0, len(gate), 64):
        part = gate[start:start + 64]
        states = []
        for r in part:
            check_loadable(r)
            s = load_sample(r, "continuous", cache=cache, fetch=store.get)
            s = conform(s, template) if template is not None else s
            states.append(resample_motion(s, fps) if fps else s)
        own = vsr.logits_of(model, states, args.device).double()
        theirs = vsr.logits_of(base, states, args.device).double()
        own_l = [r["gloss"]["label"] if r["gloss"]["label"] in own_index else None for r in part]
        base_l = [entry_label(r["gloss"]["label"], base_labels) for r in part]
        for r, a1, b1 in zip(part, ranks_of(own, own_index, own_l), ranks_of(theirs, base_index, base_l)):
            rows.append(dict(sign=r["sign"], corpus=r["corpus"], entry=r["gloss"]["label"], rank=a1,
                             baseline_rank=b1))
    by_corpus = {c: paired_summary([r for r in rows if r["corpus"] == c], bootstrap=args.bootstrap)
                 for c in sorted({r["corpus"] for r in rows})}
    return dict(kind="release-selector-accuracy", run=args.run, run_checkpoint=best.get("checkpoint_key"),
                baseline_run=args.baseline_run, baseline_checkpoint=base_best.get("checkpoint_key"),
                data_sha256=digest, clips=len(rows), limit=args.limit, form="real clips, gate halves only",
                overall=paired_summary(rows, bootstrap=args.bootstrap), by_corpus=by_corpus, rows=rows)


def write_once(store, args, payload: dict) -> str:
    data = json.dumps(payload, indent=1, sort_keys=True).encode()
    if args.output_key:
        if not args.output_key.startswith(OUT_PREFIX + "/") and args.store == "r2":
            raise SystemExit(f"--output-key: this tool writes under {OUT_PREFIX}/ only")
        if store.exists(args.output_key):
            raise SystemExit(f"{args.output_key} exists: written once")
        store.put(args.output_key, data)
    else:
        path = Path(args.output_file)
        if path.exists():
            raise SystemExit(f"{path} exists: written once")
        path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("free-set")
    f.add_argument("--d20-key", default=D20_KEY)
    f.add_argument("--d20-sha256", default=D20_SHA)
    f.add_argument("--draw-key", default=DRAW_KEY)
    f.add_argument("--draw-sha256", default=DRAW_SHA)
    a = sub.add_parser("accuracy")
    a.add_argument("--run", required=True, help="the release-clean selector's run")
    a.add_argument("--baseline-run", default="sign-recognizer-v3d")
    a.add_argument("--device", default="cpu")
    a.add_argument("--bootstrap", type=int, default=10000)
    a.add_argument("--limit", type=int, help="the first K gate clips only (smoke)")
    a.add_argument("--cache-dir", default=str(Path.home() / ".cache" / "sign-translator-release"))
    for q in (f, a):
        q.add_argument("--store", default="r2", help="r2, or dir:/path (tests)")
        out = q.add_mutually_exclusive_group(required=True)
        out.add_argument("--output-key")
        out.add_argument("--output-file")
    args = p.parse_args(argv)
    from train_text_to_motion import make_store
    store = make_store(args.store)
    if args.command == "free-set":
        d20 = json.loads(pinned(store, args.d20_key, args.d20_sha256))
        draw = json.loads(pinned(store, args.draw_key, args.draw_sha256))
        payload = free_set(d20, draw, d20_sha=args.d20_sha256)
    else:
        payload = accuracy(store, args)
    print(f"{args.output_key or args.output_file} {write_once(store, args, payload)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
