"""L1 v3 style check (data only; no model): does the swapped extraction of the negatives carry the positives' tracking
style? Spelling-hand presence and frame-to-frame jitter, as the extractor-match search measured them
(``reports/fingerspelling_extractor_match_search.md``: on the same 0ba8 clips, presence 0.98 clean vs 0.49 swapped vs
0.53 for the competition copy; jitter step 0.030 clean vs 0.082 swapped vs 0.083 copy).

    fingerspelling_l1_v3_style_check.py --out reports/fingerspelling_l1_v3_style_check.json [--limit 400]

Reads the pinned ASL Citizen gate set in both styles (the same clips extracted clean and swapped: the paired
comparison) and, for reference, positives from two competition training cache shards. Presence and jitter of lexical
signs and of fingerspelling differ by content, so the primary check is the **paired swapped/clean ratio on the same
negative clips**, against the same ratio on the 0ba8 positives in the match search.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

#: The match search's paired figures on the same positives (0ba8, 109 pairs; report section "BGR").
MATCH_SEARCH = dict(presence_clean=0.98, presence_swapped=0.49, presence_copy=0.53, jitter_clean=0.030,
                    jitter_swapped=0.082, jitter_copy=0.083)


def spelling_hand(left, right):
    from signtranslator.data_engineering import fingerspelling_features as FF
    return left if FF.dominant_slot_v2(left, right) == "left" else right


def presence_and_jitter(hand: np.ndarray, width: float, height: float):
    """(presence share, median jitter step or None): the step is the mean joint displacement between consecutive
    present frames of the wrist-relative shape, in units of wrist -> index MCP (pixels), as the match search."""
    pres = np.isfinite(hand[..., :2]).all(axis=(1, 2))
    if len(hand) < 2:
        return float(pres.mean()) if len(hand) else 0.0, None
    px = hand[..., :2] * np.array([width, height])
    rel = px - px[:, :1]
    scale = np.linalg.norm(rel[:, 5], axis=1)
    shape = rel / np.where(scale > 0, scale, np.nan)[:, None, None]
    step = np.linalg.norm(np.diff(shape, axis=0), axis=-1).mean(-1)
    ok = pres[1:] & pres[:-1] & np.isfinite(step)
    return float(pres.mean()), (float(np.median(step[ok])) if ok.sum() > 5 else None)


def rest_stats(payloads, stems=None) -> dict:
    """Per kind (whole, rest-start, rest-end): items, mean spelling-hand presence, share with >= 1 visible frame; and
    for whole clips the GF-lex-visible rule (>= 0.8 within the visible span, >= 15 visible frames)."""
    from signtranslator.data_engineering import fsboard as FSB
    import fingerspelling_l1_v3 as V3
    acc = {}
    for b in payloads:
        shard = FSB.CachedShard.from_bytes(b)
        for i, rec in enumerate(shard.index["clips"]):
            stem, kind = rec["video_name"].split(":")[0], rec["video_name"].split(":")[-2]
            if stems is not None and stem not in stems:
                continue
            _, pose, left, right = shard.clip(i)
            share, frames = V3.visibility(left, right)
            pres = float(np.asarray(V3.spelling_present(left, right)).mean())
            a = acc.setdefault(kind, dict(items=0, presence=[], any_visible=0, lex_visible=0))
            a["items"] += 1
            a["presence"].append(pres)
            a["any_visible"] += frames > 0
            a["lex_visible"] += bool(V3.passes("lex_visible", left, right))
    return {k: dict(items=v["items"], presence_mean=float(np.mean(v["presence"])),
                    any_visible_share=v["any_visible"] / max(1, v["items"]),
                    lex_visible_share=v["lex_visible"] / max(1, v["items"])) for k, v in sorted(acc.items())}


def corpus_stats(payloads, limit: int, kinds=("whole",)) -> dict:
    from signtranslator.data_engineering import fsboard as FSB
    rows = {}
    for b in payloads:
        shard = FSB.CachedShard.from_bytes(b)
        for i, rec in enumerate(shard.index["clips"]):
            name = rec["video_name"]
            parts = name.split(":")
            if len(parts) >= 3 and parts[-2] not in kinds:
                continue
            _, pose, left, right = shard.clip(i)
            p, j = presence_and_jitter(np.asarray(spelling_hand(left, right), dtype=np.float32), rec["width"], rec["height"])
            rows[parts[0] if len(parts) >= 3 else name] = (p, j)
            if len(rows) >= limit:
                return rows
    return rows


def summary(rows: dict) -> dict:
    p = [v[0] for v in rows.values()]
    j = [v[1] for v in rows.values() if v[1] is not None]
    return dict(clips=len(rows), presence_mean=float(np.mean(p)) if p else None,
                jitter_median=float(np.median(j)) if j else None, jitter_clips=len(j))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--from-prefix", help="read the set's shards from this R2 prefix (before they are pinned)")
    ap.add_argument("--train-side", action="store_true",
                    help="TRAIN-SIDE signers: the clean check set aslc_train_check paired with aslc_train/swap")
    args = ap.parse_args(argv)
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    store = L1.r2_store()

    def shards(name):
        if args.from_prefix:
            return [store.get(k) for k in sorted(store.list(f"{args.from_prefix}/{name}/")) if k.endswith(".npz")]
        return V3.load_set(store, name, V3.sets_manifest())
    names = ("aslc_train_check/clean", "aslc_train/swap") if args.train_side else ("aslc_gate/clean", "aslc_gate/swap")
    clean_b, swap_b = shards(names[0]), shards(names[1])
    clean = corpus_stats(clean_b, args.limit)
    stems = set(clean)
    swap = {k: v for k, v in corpus_stats(swap_b, 10 ** 9).items() if k in stems}
    paired = [k for k in clean if k in swap]
    pr = [swap[k][0] / clean[k][0] for k in paired if clean[k][0] > 0]
    jr = [swap[k][1] / clean[k][1] for k in paired if clean[k][1] and swap[k][1]]
    keys = sorted(k for k in store.list("acquisition/2026-10-17-v1/asl-fingerspelling-2023-v1/cache-v1/aslfs2023/train/")
                  if k.endswith(".npz"))[:2]
    pos = corpus_stats([store.get(k) for k in keys], args.limit)
    out = dict(
        about=__doc__.split("\n\n")[0], match_search_same_positives=MATCH_SEARCH,
        negatives_clean=summary({k: clean[k] for k in paired}), negatives_swapped=summary({k: swap[k] for k in paired}),
        paired=dict(clips=len(paired), presence_ratio_swapped_over_clean_median=float(np.median(pr)) if pr else None,
                    jitter_ratio_swapped_over_clean_median=float(np.median(jr)) if jr else None, jitter_pairs=len(jr),
                    positives_ratio_in_match_search=dict(
                        presence=MATCH_SEARCH["presence_swapped"] / MATCH_SEARCH["presence_clean"],
                        jitter=MATCH_SEARCH["jitter_swapped"] / MATCH_SEARCH["jitter_clean"])),
        positives_competition_train=summary(pos),
        sets=list(names), rest_and_visibility=dict(clean=rest_stats(clean_b), swapped=rest_stats(swap_b, stems)),
        note=("no model is run; landmarks are summarised only (presence, jitter, visibility), never read; "
              + ("42 TRAIN-SIDE signers (400 clean check clips)" if args.train_side else "held-out GATE signers")))
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out["paired"], indent=1))
    print(json.dumps(dict(neg_clean=out["negatives_clean"], neg_swap=out["negatives_swapped"],
                          positives=out["positives_competition_train"])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
