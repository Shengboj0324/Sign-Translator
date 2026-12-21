"""Training and held-out windows of real continuous signing for the transition model (local, R2 read-only).

**How2Sign** (``how2sign-two-view-text-v1`` of the evaluation mix, the states D20's real clips are read from): train
partition only, never signer component c00, never val, test or heldout_official (so never D20, C20, the reserve or the
rater draws, which are all val). Clips are split by YouTube video (the sign id before its first ``_``) into ``train``
and ``heldout`` by a hash of the video id (``--heldout-share``), so no video gives windows to both. How2Sign has no
sign-level alignment, so a window is placed at random: ``n`` frames (uniform in [``--min-gap``, ``--max-gap``]) with
``--context`` real frames either side, every frame of the arm chain valid at both boundary frames and on at least
``--min-valid`` of the gap. The model therefore learns in-betweening of continuous signing in general, not only
between-sign transitions.

**ASLLRP** (``asllrp-dai2-plan-v2``: the Sign Bank's continuous utterances with annotated sign spans): the val
partition (signer Jonathan) for evaluation, the train partition (Cory, Rachel, RIT P02 and P03) for training, both at
*true* between-sign transitions: the frames strictly between one annotated
sign's last frame and the next one's first, when that gap is 2 to ``--max-gap`` frames at 24 fps. Never test (Ben).

Writes one npz per split (no pickle): ``ctx_a``/``ctx_b`` (W, C, JOINTS, 6) float32 and ``ok_a``/``ok_b`` validity,
``target`` (W, G, JOINTS, 6) and ``ok_t`` (frames past each ``n`` zero and invalid), ``n`` (W,), ``clip`` (W,) the
clip's index in the split's list, plus a JSON of the clips (sign, state SHA-256, video, signer, windows). Refuses to
overwrite. Streams one clip at a time.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(Path(__file__).resolve().parent)]

O = "acquisition/2026-10-17-v1/youtube-asl-v1"
EVAL_MIX = f"{O}/round10-mixed-v1/manifest.json"
EVAL_MIX_SHA = "ccfd10b8961e95523ac7938c84261c89f22c8ae786af961908fbeba21fa5647a"
H2S = "how2sign-two-view-text-v1"
ASLLRP = "asllrp-dai2-plan-v2"
UTTERANCES = "acquisition/2026-10-17-v1/derived/signbank-v1/utterances.json"
FPS = 24.


def video_of(sign: str) -> str:
    return sign.split("_")[0] if "_" in sign else sign


def heldout(video: str, share: float) -> bool:
    """Whether a video is held out: the first 8 bytes of SHA-256("transitions-v1:" + video) below ``share``."""
    h = int(hashlib.sha256(f"transitions-v1:{video}".encode()).hexdigest()[:16], 16) / 16 ** 16
    return h < share


def how2sign_records(manifest, share: float) -> dict:
    """{"train": [...], "heldout": [...]}: How2Sign train records, c00 never, split by video."""
    out = {"train": [], "heldout": []}
    for r in manifest["records"]:
        if r.get("corpus") != H2S or r.get("partition") != "train":
            continue
        if r.get("signer_component") in (None, "c00"):
            continue
        if not (r.get("continuous") or {}).get("state_key"):
            continue
        out["heldout" if heldout(video_of(r["sign"]), share) else "train"].append(r)
    for v in out.values():
        v.sort(key=lambda r: r["sign"])
    return out


def chain_index():
    from signtranslator.generation.transition_model import ARM_CHAIN, MODEL_BODY
    return [MODEL_BODY.index(j) for j in ARM_CHAIN]


def window_ok(ok: np.ndarray, s: int, n: int, context: int, min_valid: float) -> bool:
    """Arm chain valid on both boundary frames (s - 1 and s + n) and on at least ``min_valid`` of the gap, and the
    window with its context inside the clip."""
    T = len(ok)
    if s - context < 0 or s + n + context > T:
        return False
    chain = ok[:, chain_index()].all(-1)
    return bool(chain[s - 1] and chain[s + n] and chain[s:s + n].mean() >= min_valid)


def cut(values, ok, s: int, n: int, context: int, max_gap: int):
    """(ctx_a, ok_a, target, ok_t, ctx_b, ok_b) of the gap [s, s + n), the target padded to ``max_gap`` frames."""
    from signtranslator.generation.transition_model import JOINTS
    tgt = np.zeros((max_gap, JOINTS, 6), np.float32)
    okt = np.zeros((max_gap, JOINTS), bool)
    tgt[:n], okt[:n] = values[s:s + n], ok[s:s + n]
    return (values[s - context:s], ok[s - context:s], tgt, okt, values[s + n:s + n + context],
            ok[s + n:s + n + context])


def random_windows(values, ok, rng, count: int, *, context: int, min_gap: int, max_gap: int, min_valid: float,
                   tries: int = 40):
    """Up to ``count`` non-overlapping random windows (gap plus contexts) of one clip."""
    T = len(values)
    taken = np.zeros(T, bool)
    out = []
    for _ in range(tries):
        if len(out) >= count:
            break
        n = int(rng.integers(min_gap, max_gap + 1))
        lo, hi = context, T - n - context
        if hi < lo:
            continue
        s = int(rng.integers(lo, hi + 1))
        if taken[s - context:s + n + context].any() or not window_ok(ok, s, n, context, min_valid):
            continue
        taken[s - context:s + n + context] = True
        out.append((s, n))
    return out


def stack(rows: list[tuple]) -> dict:
    names = ("ctx_a", "ok_a", "target", "ok_t", "ctx_b", "ok_b")
    return {k: np.stack([r[i] for r in rows]) for i, k in enumerate(names)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=("how2sign", "asllrp-val", "asllrp-train"), required=True)
    p.add_argument("--split", choices=("train", "heldout"), default="train", help="How2Sign only")
    p.add_argument("--clips", type=int, default=1000, help="How2Sign: the first N of a seeded shuffle of the split")
    p.add_argument("--windows", type=int, default=8, help="How2Sign: random windows per clip")
    p.add_argument("--heldout-share", type=float, default=.1)
    p.add_argument("--context", type=int, default=8)
    p.add_argument("--min-gap", type=int, default=2)
    p.add_argument("--max-gap", type=int, default=24)
    p.add_argument("--min-valid", type=float, default=.8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lowpass-hz", type=float, help="low-pass every clip first (composition_v2.lowpass_state), as the "
                   "generated cores are smooth; the window positions and validity are the raw clip's")
    p.add_argument("--cache-dir", required=True)
    p.add_argument("--output-prefix", required=True)
    args = p.parse_args(argv)
    out_npz, out_json = Path(f"{args.output_prefix}.npz"), Path(f"{args.output_prefix}.json")
    if out_npz.exists() or out_json.exists():
        raise SystemExit(f"{args.output_prefix}.* exists")
    from evaluate_text_to_motion import at_rate, load_state
    from s2_lib import load_manifest_at
    from signtranslator.generation.transition_model import state_features
    from tcommon import CachingStore
    from train_text_to_motion import make_store
    store = CachingStore(make_store("r2"), Path(args.cache_dir))
    manifest = load_manifest_at(store, EVAL_MIX, EVAL_MIX_SHA)
    rng = np.random.default_rng(args.seed)
    rows, clips = [], []
    if args.source == "how2sign":
        recs = how2sign_records(manifest, args.heldout_share)[args.split]
        n_total = len(recs)
        del manifest
        order = np.random.default_rng(args.seed + 1).permutation(len(recs))[:args.clips]
        chosen = [recs[k] for k in sorted(order)]
        del recs
        for r in chosen:
            if r["partition"] != "train" or r.get("signer_component") == "c00" or r.get("corpus") != H2S:
                raise SystemExit(f"{r['sign']}: not a How2Sign train record outside c00")
            state = at_rate(load_state(store, r["continuous"]["state_key"], r["continuous"]["state_sha256"]), FPS)
            if args.lowpass_hz:
                from signtranslator.generation.composition_v2 import lowpass_state
                state = lowpass_state(state, args.lowpass_hz)
            values, ok = state_features(state)
            wins = random_windows(values, ok, rng, args.windows, context=args.context, min_gap=args.min_gap,
                                  max_gap=args.max_gap, min_valid=args.min_valid)
            for s, n in wins:
                rows.append(cut(values, ok, s, n, args.context, args.max_gap) + (n, len(clips), s))
            clips.append(dict(sign=r["sign"], state_sha256=r["continuous"]["state_sha256"], video=video_of(r["sign"]),
                              signer=r.get("signer_component"), frames=len(values), windows=[[s, n] for s, n in wins]))
        meta = dict(pool=n_total)
    else:
        from signtranslator.data.layout_adapter import conform  # noqa: F401  (layout checked below)
        part = "val" if args.source == "asllrp-val" else "train"
        recs = [r for r in manifest["records"] if r.get("corpus") == ASLLRP and r.get("partition") == part]
        del manifest
        utter = json.loads(store.get(UTTERANCES))
        frames_of = {}
        for u in utter["items"]:
            if u.get("utterance_video"):
                frames_of[f"{u['collection']}:{Path(u['utterance_video']).stem}"] = u.get("frames")
        del utter
        skipped = {}
        for r in sorted(recs, key=lambda r: r["sign"]):
            if r["partition"] != part or part == "test":
                raise SystemExit("ASLLRP: never the test partition")
            uf = None
            for key, f in frames_of.items():
                if key.endswith(":" + r["sign"].split(":")[-1]) or key == r["sign"]:
                    uf = f
                    break
            if not uf or None in uf[:2]:
                skipped["untimed"] = skipped.get("untimed", 0) + 1
                continue
            u0, u1 = uf[:2]
            raw = load_state(store, r["continuous"]["state_key"], r["continuous"]["state_sha256"])
            native = np.asarray(raw.timestamps, float) - float(raw.timestamps[0])
            scale = len(native) / (u1 - u0 + 1)
            if abs(scale - 1.) > .03:
                skipped["span"] = skipped.get("span", 0) + 1
                continue
            state = at_rate(raw, FPS)
            t = np.asarray(state.timestamps, float) - float(state.timestamps[0])
            if args.lowpass_hz:
                from signtranslator.generation.composition_v2 import lowpass_state
                state = lowpass_state(state, args.lowpass_hz)
            values, ok = state_features(state)
            at = lambda k: float(native[min(len(native) - 1, int(round((k - u0) * scale)))])   # noqa: E731
            spans = [(at(g["frames"][0]), at(g["frames"][1])) for g in r["gloss_sequence"]
                     if g.get("frames") and None not in g["frames"][:2]]
            wins = []
            for (a0, a1), (b0, b1) in zip(spans[:-1], spans[1:]):
                s = int(np.searchsorted(t, a1 + 1e-9))              # first frame after A's last annotated frame
                e = int(np.searchsorted(t, b0 - 1e-9))              # B's first annotated frame
                n = e - s
                if not args.min_gap <= n <= args.max_gap or not window_ok(ok, s, n, args.context, args.min_valid):
                    continue
                wins.append((s, n))
                rows.append(cut(values, ok, s, n, args.context, args.max_gap) + (n, len(clips), s))
            clips.append(dict(sign=r["sign"], state_sha256=r["continuous"]["state_sha256"], frames=len(values),
                              windows=[[s, n] for s, n in wins]))
        meta = dict(pool=len(recs), skipped=skipped)
    if not rows:
        raise SystemExit("no windows")
    arrays = stack([r[:6] for r in rows])
    arrays["n"] = np.array([r[6] for r in rows], np.int16)
    arrays["clip"] = np.array([r[7] for r in rows], np.int32)
    arrays["start"] = np.array([r[8] for r in rows], np.int32)
    tmp = out_npz.with_name(out_npz.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, out_npz)
    payload = dict(kind="transition-windows", settings=vars(args), mix=EVAL_MIX, mix_sha256=EVAL_MIX_SHA,
                   windows=int(len(rows)), clips=clips, npz_sha256=hashlib.sha256(out_npz.read_bytes()).hexdigest(),
                   peak_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, **meta)
    out_json.write_text(json.dumps(payload))
    print(json.dumps(dict(windows=len(rows), clips=len(clips), peak_rss_gb=payload["peak_rss_gb"], **meta)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
