"""Per-signer active-hand side over every Sem-Lex val and train clip (report-only; CPU; nothing is written but the local
report). docs/NEXT_PHASE_PLAN.md, "Sem-Lex orientation test: UNRESOLVED" (2026-10-29, 01:22 UTC), declared rule.

Per clip, the pixel-space active half of ``semlex_orientation_test`` (the image half of the hand detection with more
frame-to-frame motion; undecided below ``MIN_PAIRS`` consecutive detected pairs or on a tie) on the **original** raw
landmarks stored with ``states-video-v1`` (``landmarks-video-v1``; every clip with a final state in the full-pass
extraction reports, ``build_semlex_manifest.video_results``; hashed against the report). No re-extraction.

**Rule (declared):** a signer is decided with at least ``MIN_DECIDED`` decided clips and at least ``MIN_SHARE`` of them
on one side. Normalisation goes ahead when at least 80% of signers are decided **and** the decided signers hold at
least 80% of the clips (the per-clip decided fraction is reported too). Then image-right signers are re-extracted from
flipped video, image-left signers keep ``states-video-v1``, undecided signers are excluded; otherwise orientation
stays unresolved.

The Sem-Lex metadata has no recording date or session id (its columns are listed in the report), so the within-signer
stability check uses the two proxies available: the signer's side in val against train, and in the first against the
second half of their clips by the metadata's row index.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from semlex_orientation_test import active_half, clip_hands, half_motion  # noqa: E402

MIN_DECIDED = 20
MIN_SHARE = .75
SIGNER_SHARE = CLIP_SHARE = .8
CLIPS_PER_MINUTE_PER_POD = 175.     # earlier states-video-v1 passes: 150-223 clips/min on a 28-worker CPU pod
POD_DOLLARS_PER_HOUR = 1.12


def side_of(sides: list) -> dict:
    """A group's decided clips, image-left fraction and side under the declared rule."""
    left, right = sides.count("image_left"), sides.count("image_right")
    decided = left + right
    frac = left / decided if decided else None
    side = None
    if decided >= MIN_DECIDED and max(left, right) / decided >= MIN_SHARE:
        side = "image_left" if left > right else "image_right"
    return dict(clips=len(sides), decided=decided, frac_left=frac, side=side)


def majority(sides: list) -> str | None:
    left, right = sides.count("image_left"), sides.count("image_right")
    return None if left == right else ("image_left" if left > right else "image_right")


def summarise(rows: list) -> dict:
    by: dict = {}
    for r in rows:
        by.setdefault(r["signer"], []).append(r)
    signers = {}
    for signer, clips in sorted(by.items(), key=lambda kv: (len(kv[0]), kv[0])):
        sides = [c["side"] for c in clips]
        entry = side_of(sides)
        ordered = sorted(clips, key=lambda c: c["row_index"])
        half = len(ordered) // 2
        entry["stability"] = dict(
            val=majority([c["side"] for c in clips if c["split"] == "val"]),
            train=majority([c["side"] for c in clips if c["split"] == "train"]),
            first_half=majority([c["side"] for c in ordered[:half]]),
            second_half=majority([c["side"] for c in ordered[half:]]),
            val_frac_left=side_of([c["side"] for c in clips if c["split"] == "val"])["frac_left"],
            train_frac_left=side_of([c["side"] for c in clips if c["split"] == "train"])["frac_left"])
        signers[signer] = entry
    decided = {s: v for s, v in signers.items() if v["side"]}
    total = sum(v["clips"] for v in signers.values())
    held = sum(v["clips"] for v in decided.values())
    signer_share = len(decided) / len(signers) if signers else 0.
    clip_share = held / total if total else 0.
    proceed = signer_share >= SIGNER_SHARE and clip_share >= CLIP_SHARE
    flip = {s: v["clips"] for s, v in decided.items() if v["side"] == "image_right"}
    flip_clips = sum(flip.values())
    pod_hours = flip_clips / CLIPS_PER_MINUTE_PER_POD / 60.
    return dict(signers=signers, signer_count=len(signers), decided_signers=len(decided), signer_share=signer_share,
                clips=total, clips_of_decided_signers=held, clip_share=clip_share,
                clips_decided=sum(r["side"] is not None for r in rows),
                decision="normalise" if proceed else "unresolved",
                image_left_signers=sorted((s for s, v in decided.items() if v["side"] == "image_left"), key=int),
                image_right_signers_to_reextract=dict(sorted(flip.items(), key=lambda kv: int(kv[0]))),
                excluded_undecided=sorted((s for s in signers if s not in decided), key=int),
                reextraction=dict(clips=flip_clips, pod_hours=round(pod_hours, 2),
                                  dollars=round(pod_hours * POD_DOLLARS_PER_HOUR, 2),
                                  assumption=f"{CLIPS_PER_MINUTE_PER_POD:.0f} clips/min per 28-worker CPU pod at "
                                             f"${POD_DOLLARS_PER_HOUR}/h, extraction only (no streaming overhead)"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--store", default="r2")
    p.add_argument("--threads", type=int, default=12, help="fetch threads in this one process")
    p.add_argument("--per-signer", type=int, default=0, help="sample at most this many clips per signer (0: all)")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    import hashlib
    from build_semlex_manifest import FINAL_STATES, VIDEO_PREFIX, video_results
    from convert_semlex_poses import METADATA_KEY, METADATA_SHA256, make_store
    from signtranslator.data_engineering.video_landmarks import load_raw_landmarks
    store = make_store(args.store)
    results, read = video_results(store, VIDEO_PREFIX, ("val", "train"))
    meta = store.get(METADATA_KEY)
    if hashlib.sha256(meta).hexdigest() != METADATA_SHA256:
        raise SystemExit("metadata bytes differ from the pinned hash")
    table = list(csv.DictReader(io.StringIO(meta.decode())))
    columns = list(table[0])
    rows_of = {}
    for row in table:
        rows_of.setdefault((row["video_id"], row["split"]), row)
    jobs = []
    for (video, split), r in sorted(results.items()):
        if r.get("status") not in FINAL_STATES or not r.get("landmarks_key") or split not in ("val", "train"):
            continue
        row = rows_of.get((video, split))
        if row is None:
            continue
        jobs.append(dict(video_id=video, split=split, signer=row["signer_id"], row_index=int(row[""] or 0),
                         key=r["landmarks_key"], sha256=r["landmarks_sha256"]))
    if args.per_signer:
        by: dict = {}
        for j in sorted(jobs, key=lambda j: hashlib.sha256(f"signer-sides-v1:{j['video_id']}".encode()).hexdigest()):
            by.setdefault(j["signer"], []).append(j)
        jobs = [j for v in by.values() for j in v[:args.per_signer]]

    def work(job):
        clip = load_raw_landmarks(store.get(job["key"]), expected_sha256=job["sha256"])
        motion = half_motion(clip_hands(clip))
        return dict(job, side=active_half(motion), pairs={h: m["pairs"] for h, m in motion.items()})
    clock = time.monotonic()
    rows = []
    with ThreadPoolExecutor(args.threads) as pool:
        for n, row in enumerate(pool.map(work, jobs)):
            rows.append(row)
            if n % 5000 == 0:
                print(f"{n} of {len(jobs)} clips, {time.monotonic() - clock:.0f} s", flush=True)
    summary = summarise(rows)
    report = dict(measure="semlex-signer-sides-v1", script="scripts/semlex_signer_sides.py",
                  rule=dict(min_decided=MIN_DECIDED, min_share=MIN_SHARE, signer_share=SIGNER_SHARE,
                            clip_share=CLIP_SHARE), sampled_per_signer=args.per_signer or None,
                  metadata_columns=columns, session_or_date_columns=[c for c in columns if any(
                      w in c.lower() for w in ("date", "session", "time", "day", "record"))],
                  reports=read["used"], wall_s=round(time.monotonic() - clock, 1), summary=summary, rows=rows)
    Path(args.out).write_text(json.dumps(report, indent=1))
    s = summary
    print(f"{'signer':>6} {'clips':>6} {'decided':>7} {'frac_left':>9} side        val/train   halves")
    for signer, v in s["signers"].items():
        st = v["stability"]
        print(f"{signer:>6} {v['clips']:>6} {v['decided']:>7} "
              f"{'-' if v['frac_left'] is None else format(v['frac_left'], '.2f'):>9} {str(v['side']):11} "
              f"{str(st['val'])[6:] or '-'}/{str(st['train'])[6:] or '-'}  {str(st['first_half'])[6:]}/"
              f"{str(st['second_half'])[6:]}")
    print(json.dumps({k: v for k, v in s.items() if k != "signers"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
