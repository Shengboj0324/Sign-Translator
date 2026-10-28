"""Arm-recovery step A (docs/NEXT_PHASE_PLAN.md, "recover YouTube-ASL arms"): why YouTube-ASL forearms are untracked.

Reads a random sample of YouTube-ASL records of a manifest, loads each stored state and measures per clip the fraction
of frames with: either hand tracked, either forearm tracked (``side_tracks``: forearm and upper arm), the chest and
pelvis roots valid. In ``video_landmarks.solve_rotations`` the upper arms are children of the chest, and without
``upright_chest`` the chest needs both hips visible, so a framing that cuts the hips leaves every arm invalid while the
hands (whose finger chains have the palm as their own root) stay tracked. The per-video reports
(``<prefix>/videos/<id>.json``) add the channel and the video height. Prints a summary and writes per-clip rows as JSON
(``--out``, local).
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
PREFIX = "acquisition/2026-10-17-v1/youtube-asl-v1"


def clip_fractions(state) -> dict:
    from canonicalize_asl_citizen import side_tracks
    body = state.channels["body"]
    labels = list(body.labels)
    tracks = side_tracks(state)
    hand = tracks["Left"][1] | tracks["Right"][1]
    arm = tracks["Left"][0] | tracks["Right"][0]
    v = lambda name: body.valid[:, labels.index(name)]
    return dict(frames=int(len(state.timestamps)), hand=float(hand.mean()), arm=float(arm.mean()),
                chest=float(v("Chest").mean()), pelvis=float(v("Pelvis").mean()),
                arm_given_hand=float(arm[hand].mean()) if hand.any() else None)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--manifest", required=True, help="local copy of the manifest")
    p.add_argument("--sample", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    from signtranslator.data.text_motion_dataset import R2Store
    from evaluate_text_to_motion import load_state
    store = R2Store(os.environ)
    records = [r for r in json.loads(Path(args.manifest).read_text())["records"] if r.get("corpus") == "youtube-asl-v1"]
    sample = random.Random(args.seed).sample(records, min(args.sample, len(records)))
    videos = {}

    def video_meta(vid):
        if vid not in videos:
            try:
                videos[vid] = json.loads(store.get(f"{PREFIX}/videos/{vid}.json")).get("meta") or {}
            except Exception:  # noqa: BLE001 - a missing report only loses the metadata
                videos[vid] = {}
        return videos[vid]

    def one(r):
        c = r["continuous"]
        row = clip_fractions(load_state(store, c["state_key"], c["state_sha256"]))
        meta = video_meta(r["source"]["video_id"])
        return dict(row, sign=r["sign"], video=r["source"]["video_id"], channel=r["source"].get("channel_id"),
                    height=meta.get("height"), fps=meta.get("fps"), partition=r["partition"])

    with ThreadPoolExecutor(args.threads) as pool:
        rows = list(pool.map(one, sample))
    Path(args.out).write_text(json.dumps(rows))
    arm = np.array([r["arm"] for r in rows]); hand = np.array([r["hand"] for r in rows])
    chest = np.array([r["chest"] for r in rows]); pelvis = np.array([r["pelvis"] for r in rows])
    untracked = arm <= .5
    print(f"clips {len(rows)}; arm-untracked (<=50% frames) {untracked.mean():.3f}; hand>=0.5 among them "
          f"{(hand[untracked] >= .5).mean():.3f}")
    print("arm fraction histogram (0,0-.1,.1-.5,.5-.9,.9-1):",
          [int((arm == 0).sum()), int(((arm > 0) & (arm < .1)).sum()), int(((arm >= .1) & (arm <= .5)).sum()),
           int(((arm > .5) & (arm < .9)).sum()), int((arm >= .9).sum())])
    print(f"chest valid fraction: untracked median {np.median(chest[untracked]):.3f}, tracked median "
          f"{np.median(chest[~untracked]):.3f}; corr(arm, chest) {np.corrcoef(arm, chest)[0, 1]:.3f}")
    print(f"arm > chest on any clip (arm valid where chest is not): {int((arm > chest + 1e-9).sum())}")
    by_video = collections.defaultdict(list)
    for r in rows:
        by_video[r["video"]].append(r["arm"] <= .5)
    multi = [v for v in by_video.values() if len(v) > 1]
    print(f"videos with >1 sampled clip {len(multi)}; all-same verdict {sum(len(set(v)) == 1 for v in multi)}")
    by_channel = collections.defaultdict(list)
    for r in rows:
        by_channel[r["channel"]].append(r["arm"] <= .5)
    shares = np.array([np.mean(v) for v in by_channel.values() if len(v) >= 3])
    print(f"channels with >=3 clips {len(shares)}: untracked share 0: {int((shares == 0).sum())}, (0,.5]: "
          f"{int(((shares > 0) & (shares <= .5)).sum())}, (.5,1): {int(((shares > .5) & (shares < 1)).sum())}, "
          f"1: {int((shares == 1).sum())}")
    for h in sorted({r["height"] for r in rows}, key=lambda x: x or 0):
        sel = [r["arm"] <= .5 for r in rows if r["height"] == h]
        print(f"height {h}: clips {len(sel)}, untracked {np.mean(sel):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
