"""Arm-recovery step A: framing of arm-untracked vs arm-tracked YouTube-ASL videos, read from the UWB keypoints.

The YouTube-ASL source videos are not kept (staged copies are deleted once extracted) and YouTube bot-checks the home
connection, so the framing is measured on the YouTube-ASL Clip Keypoint Dataset already in the private store (UWB,
CC BY 4.0; MediaPipe Holistic 2D in pixels with the frame ``size``). Holistic reports all 33 pose points, extrapolating
those outside the image, so a point's pixel position against the frame tells whether it was in view.

For the rows of ``diagnose_youtube_arms.py`` (``--rows``), up to ``--per-kind`` videos whose sampled clip had no
tracked forearm (``untracked``: arm fraction 0) and as many fully tracked ones (``tracked``: >= 0.9) are looked up in
the UWB zips; for each, the middle UWB clip of the same video is read (a video's clips mostly share one verdict:
82% of the between-clip variance is between videos) and per frame: both hips in the image, at least one elbow in the image, both shoulders in the image; and the medians of hip
and elbow height over the frame height. Prints a summary per kind and writes per-video rows (``--out``, local JSON).
"""
from __future__ import annotations

import argparse
import collections
import json
import os
from pathlib import Path
import random
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
PREFIX = "acquisition/2026-10-17-v1/youtube-asl-uwb-keypoints-v1"
CLIP = re.compile(r"^(?P<video>.+)\.(?P<a>\d+)-(?P<b>\d+)\.json$")
L_SH, R_SH, L_EL, R_EL, L_HIP, R_HIP = 11, 12, 13, 14, 23, 24


def framing(clip: dict) -> dict | None:
    height, width = clip["size"][:2]          # UWB stores (height, width): 1920 x 1080 videos read [1080, 1920]
    poses = [np.asarray(f["pose_landmarks"], float)[:, :2] for f in clip["keypoints"] if f.get("pose_landmarks")]
    if not poses:
        return None
    p = np.stack(poses)
    inside = (p[..., 0] >= 0) & (p[..., 0] < width) & (p[..., 1] >= 0) & (p[..., 1] < height)
    return dict(frames=len(clip["keypoints"]), pose_frames=len(poses), width=width, height=height,
                hips_in=float(inside[:, [L_HIP, R_HIP]].all(1).mean()),
                elbow_in=float(inside[:, [L_EL, R_EL]].any(1).mean()),
                both_elbows_in=float(inside[:, [L_EL, R_EL]].all(1).mean()),
                shoulders_in=float(inside[:, [L_SH, R_SH]].all(1).mean()),
                hip_y=float(np.median(p[:, [L_HIP, R_HIP], 1]) / height),
                elbow_y=float(np.median(p[:, [L_EL, R_EL], 1]) / height))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", required=True)
    p.add_argument("--per-kind", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    from signtranslator.data.text_motion_dataset import R2Store
    from build_uwb_keypoint_shards import open_zip
    store = R2Store(os.environ)
    rows = json.loads(Path(args.rows).read_text())
    kinds = {}
    for r in rows:
        kind = "untracked" if r["arm"] == 0 else "tracked" if r["arm"] >= .9 else None
        if kind and r["video"] not in kinds:
            kinds[r["video"]] = (kind, r)
    members = collections.defaultdict(list)          # video -> [(zip key, member, first frame)]
    zips = sorted(k for k in store.list(PREFIX + "/") if k.endswith(".zip"))
    handles = {k: open_zip(store, k) for k in zips}
    for key, z in handles.items():
        for name in z.namelist():
            m = CLIP.match(name)
            if m and m["video"] in kinds:
                members[m["video"]].append((key, name, int(m["a"])))
    picked = collections.defaultdict(list)
    order = list(kinds)
    random.Random(args.seed).shuffle(order)
    for video in order:
        kind, r = kinds[video]
        if members[video] and len(picked[kind]) < args.per_kind:
            picked[kind].append(video)
    out = []
    for kind, videos in picked.items():
        for video in videos:
            r = kinds[video][1]
            key, name, _ = members[video][len(members[video]) // 2]
            f = framing(json.loads(handles[key].read(name)))
            if f is not None:
                out.append(dict(kind=kind, video=video, uwb_clip=name, channel=r["channel"], arm=r["arm"], **f))
    Path(args.out).write_text(json.dumps(out))
    print(f"videos with a UWB clip: untracked {len(picked['untracked'])}, tracked {len(picked['tracked'])} "
          f"(of {sum(k == 'untracked' for k, _ in kinds.values())} / {sum(k == 'tracked' for k, _ in kinds.values())})")
    for kind in ("untracked", "tracked"):
        sel = [o for o in out if o["kind"] == kind]
        if not sel:
            continue
        col = lambda k: np.array([o[k] for o in sel])
        print(f"{kind}: n={len(sel)}; median share of frames with both hips in frame {np.median(col('hips_in')):.2f} "
              f"(clips with hips in on >50% of frames: {(col('hips_in') > .5).mean():.2f}); "
              f"an elbow in frame {np.median(col('elbow_in')):.2f} (clips >50%: {(col('elbow_in') > .5).mean():.2f}); "
              f"both elbows {np.median(col('both_elbows_in')):.2f}; shoulders {np.median(col('shoulders_in')):.2f}; "
              f"median hip y/H {np.median(col('hip_y')):.2f}, elbow y/H {np.median(col('elbow_y')):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
