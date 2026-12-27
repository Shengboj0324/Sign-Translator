"""Route A counts and the low-pass derivation, reproducibly, from the competition cache INDEXES and the split files only
(no landmark array is read): exactly the corpus rules of ``fingerspelling_l1.Corpus`` for a v2 config.

    fingerspelling_l1_v2_counts.py --config configs/fingerspelling/l1_v2_draft.json --index-dir DIR --split-dir DIR
                                   --out FILE

- counts per split (sequences, persons) after every exclusion and clip filter, and the dropped counts by reason;
- the low-pass derivation: signed characters per second over whole clip durations on the final TRAINING set (the
  clips that train), p50/p90/p99/p99.9, and the cutoff = 1.5 x p99 (rule section 4);
- the G0 signer's expected pairs from FSboard metadata (``--fsboard-metadata``, ``--kaggle-files``), and how many have a
  phrase unseen in training.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import fingerspelling_l1 as L1  # noqa: E402
from signtranslator.data_engineering import fingerspelling_features as FF  # noqa: E402
from signtranslator.data_engineering import fsboard as FSB  # noqa: E402

LOWPASS_MARGIN = 1.5


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--index-dir", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--fsboard-metadata")
    ap.add_argument("--kaggle-files")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cfg = L1.load_config(args.config)
    d = dict(cfg["data"])
    for k in ("signer_map", "exclude_signers", "exclude_prompt_hashes", "heldout_persons"):
        d[k] = str(Path(args.split_dir) / f"{k}.json")
    rules = L1.route_rules(d)
    cand, drop = [], collections.Counter()
    for p in sorted(glob.glob(str(Path(args.index_dir) / "*.json"))):
        for rec in json.loads(Path(p).read_text())["clips"]:
            key = FSB.record_key(rec)
            who = rules.person(rec, key)
            if key in rules.excluded or who in rules.excluded:
                drop["excluded_signer"] += 1
                continue
            if rules.bad_prompts and FSB.prompt_hash(rec["prompt"]) in rules.bad_prompts:
                drop["excluded_prompt"] += 1
                continue
            cand.append((rec, who, rules.split(rec["split"], who)))
    train_keys = {FSB.phrase_key(r["prompt"]) for r, _, sp in cand if sp == "train"}
    st = cfg["augment"]["stretch"]
    counts = collections.defaultdict(lambda: [0, set()])
    rates = []
    for rec, who, sp in cand:
        if sp != "train" and FSB.phrase_key(rec["prompt"]) in train_keys:
            drop[f"{sp}_phrase_seen_in_train"] += 1
            continue
        ids, _ = L1.encode_prompt(rec["prompt"])
        frames = int(round((rec["frames"] - 1) / rec["fps"] * FF.TARGET_FPS)) + 1 if rec["fps"] > 0 else 0
        hand = max(rec["left_frames"], rec["right_frames"])
        if not ids:
            drop["empty_prompt"] += 1
            continue
        if frames * st[1] > d.get("max_frames", 768):
            drop["too_long"] += 1
            continue
        if frames < L1.ctc_min(ids):                       # v2 filters at the clip's own speed (stretch_min 1.0)
            drop["ctc_infeasible"] += 1
            continue
        if hand < d.get("min_present_share", 0.25) * rec["frames"]:
            drop["hand_scarce"] += 1
            continue
        if hand * FF.TARGET_FPS / max(rec["fps"], 1e-9) < L1.ctc_min(ids):
            drop["hand_frames_below_target"] += 1
            continue
        counts[sp][0] += 1
        counts[sp][1].add(who)
        if sp == "train":
            rates.append(L1.signed_characters(rec["prompt"]) / (frames / FF.TARGET_FPS))
    rates = np.array(rates)
    q = {f"p{p}": float(np.percentile(rates, p)) for p in (50, 90, 99, 99.9)}
    out = dict(usable={k: dict(sequences=v[0], persons=len(v[1])) for k, v in sorted(counts.items())},
               dropped=dict(drop), phrase_identity="fsboard.phrase_key (letters-only)",
               lowpass=dict(training_clips=int(len(rates)), signed_chars_per_s=q, margin=LOWPASS_MARGIN,
                            cutoff_hz=LOWPASS_MARGIN * q["p99"], declared_hz=d.get("lowpass_hz")))
    if args.fsboard_metadata and args.kaggle_files:
        import fingerspelling_l1_v2 as V2
        meta = [e for e in json.loads(Path(args.fsboard_metadata).read_text()) if e["signerId"] == V2.G0_SIGNER]
        comp = collections.defaultdict(list)
        for p in glob.glob(str(Path(args.index_dir) / "*.json")):
            for r in json.loads(Path(p).read_text())["clips"]:
                if r["signer_id"] == V2.G0_PARTICIPANT:
                    comp[V2.norm(r["prompt"])].append(r["frames"])
        vids = {l.split(",")[0].rsplit("/", 1)[1] for l in Path(args.kaggle_files).read_text().splitlines()
                if f"daun_v3-train/{V2.G0_SIGNER}_" in l}
        same = unseen = dup = 0
        used = set()
        for e in sorted(meta, key=lambda e: e["clipFilename"]):
            if e["clipFilename"] not in vids:
                continue
            ph = V2.norm(e["phrase"])
            h = comp.get(ph, [])
            if len(h) != 1:
                continue
            if ph in used:
                dup += 1
                continue
            if h[0] < V2.G0_SAME_CLIP_SHARE * (e["annotationEndTimeS"] - e["annotationStartTimeS"]) * 30:
                continue
            used.add(ph)
            same += 1
            unseen += FSB.phrase_key(e["phrase"]) not in train_keys
        out["g0"] = dict(signer=V2.G0_SIGNER, participant=V2.G0_PARTICIPANT, same_clip_pairs=same,
                         duplicates_paired_once=dup, phrase_unseen=unseen,
                         bounds_on="phrase_unseen" if unseen >= V2.G0_MIN_CLIPS else "all")
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
