"""Arm-recovery step A trial: re-extract a few YouTube-ASL clips locally and compare forearm tracking across settings.

For every clip of ``--sample`` (JSON list from ``diagnose_youtube_arms.py`` rows: sign, video, start, end, state_key,
state_sha256, kind; or a ``video_key`` and ``video_key_sha256`` of a video
staged in the private store, with no state), the video is fetched once with yt-dlp (same format rule as ``acquire_youtube_asl.py``: best MP4
stream of at most 720 px, no audio, no captions; one download at a time, ``--interval`` seconds apart; a bot check
stops the run, nothing is circumvented), the landmarkers run on the cue window (``extract_clip``, ROI crops, exactly
as the corpus was extracted, starting ``--warmup`` seconds early so the trackers settle) and the video is deleted.
From the same landmarks, states are solved under four settings:

- ``base``: the corpus's settings (``canonical_from_landmarks`` defaults);
- ``upright``: ``upright_chest=True`` (chest up axis from the camera vertical; arms no longer need the hips);
- ``vis03``: pose visibility threshold 0.3 instead of 0.5 (hips with lower visibility count);
- ``upright_vis03``: both.

Per clip and setting: forearm-tracked fraction (``side_tracks``, either side), hand fraction, and whether the finger
channels are identical to ``base``. Landmark diagnostics: median visibility of shoulders, elbows, wrists and hips, and
the share of frames whose hips / elbows lie outside the image; for ``upright``, the share of newly tracked arm frames
whose elbow is outside the image (an extrapolated elbow). The stored state's fractions are reported beside the base
re-run as a reproduction check. Writes a JSON report (``--out``) and optionally a copy to the store (``--store-key``,
write-once).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
PAD = .2                                 # acquire_youtube_asl.py --pad default
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 11, 12, 13, 14, 15, 16, 23, 24
BLOCK = ("confirm you", "not a bot", "sign in to", "please sign in", "http error 429", "too many requests")


def download(video_id: str, directory: Path) -> Path:
    import yt_dlp
    opts = dict(quiet=True, no_warnings=True, noprogress=True, outtmpl=str(directory / "%(id)s.%(ext)s"),
                format="bv*[height<=720][ext=mp4]/bv*[height<=720]/b[height<=720]", noplaylist=True, retries=3)
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
    except Exception as error:  # noqa: BLE001
        if any(p in str(error).lower() for p in BLOCK):
            raise SystemExit(f"BLOCKED at {video_id}: stopping (no circumvention)") from None
        raise
    return next(p for p in directory.iterdir() if p.suffix in (".mp4", ".webm", ".mkv"))


def fractions(state) -> dict:
    from canonicalize_asl_citizen import side_tracks
    t = side_tracks(state)
    arm = t["Left"][0] | t["Right"][0]
    hand = t["Left"][1] | t["Right"][1]
    return dict(arm=float(arm.mean()), hand=float(hand.mean()), left_arm=float(t["Left"][0].mean()),
                right_arm=float(t["Right"][0].mean()), frames=int(len(arm)), arm_mask=arm)


def same_hands(a, b) -> bool:
    return all(np.array_equal(a.channels[n].valid, b.channels[n].valid)
               and np.allclose(a.channels[n].values, b.channels[n].values) for n in ("left_hand", "right_hand"))


def upper_arm_change(a, b):
    """Median angle (degrees) between two states' upper-arm local rotations on frames where both are valid: what the
    upright chest changes on clips whose hips are seen (the chest loses its lean, the upper arm takes it)."""
    import torch
    from signtranslator.pose.rotations import rotation_6d_to_matrix
    body_a, body_b = a.channels["body"], b.channels["body"]
    angles = []
    for joint in ("LeftUpperArm", "RightUpperArm"):
        k = list(body_a.labels).index(joint)
        ok = body_a.valid[:, k] & body_b.valid[:, k]
        if not ok.any():
            continue
        ra = rotation_6d_to_matrix(torch.as_tensor(body_a.values[ok, k], dtype=torch.float64)).numpy()
        rb = rotation_6d_to_matrix(torch.as_tensor(body_b.values[ok, k], dtype=torch.float64)).numpy()
        cos = (np.einsum("tij,tij->t", ra, rb) - 1) / 2
        angles.append(np.degrees(np.arccos(np.clip(cos, -1, 1))))
    return float(np.median(np.concatenate(angles))) if angles else None


def solve(part, threshold: float, upright: bool):
    from signtranslator.data_engineering.video_landmarks import Y_UP, assign_hands, canonical_from_landmarks
    points = None
    if threshold != .5:
        assigned = assign_hands(part)
        points = dict(world=part.pose_world @ Y_UP.T,
                      visible=(part.pose_visibility >= threshold) & part.pose_found[:, None],
                      hands={s: (lm @ Y_UP.T, ok) for s, (lm, ok) in assigned.items()})
    state, _ = canonical_from_landmarks(part, sample_id="trial", source_id="trial", source_sha256="0" * 64,
                                        clock_id="trial", inference_method="trial", points=points,
                                        upright_chest=upright)
    return state


def diagnostics(part) -> dict:
    vis, img, found = part.pose_visibility, part.pose_image, part.pose_found
    out_of_frame = lambda j: float((((img[:, j] < 0) | (img[:, j] > 1)).any(-1) & found).mean())
    med = lambda js: float(np.median(vis[found][:, js])) if found.any() else 0.
    return dict(pose_found=float(found.mean()), vis_shoulders=med([L_SH, R_SH]), vis_elbows=med([L_EL, R_EL]),
                vis_wrists=med([L_WR, R_WR]), vis_hips=med([L_HIP, R_HIP]),
                hips_out_of_frame=min(out_of_frame(L_HIP), out_of_frame(R_HIP)),
                elbow_out_of_frame=max(out_of_frame(L_EL), out_of_frame(R_EL)),
                hip_y_median=float(np.median(img[found][:, [L_HIP, R_HIP], 1])) if found.any() else None)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--sample", required=True)
    p.add_argument("--models-dir", required=True)
    p.add_argument("--work-dir", required=True, help="each video goes into its own new empty directory here")
    p.add_argument("--out", required=True)
    p.add_argument("--store-key")
    p.add_argument("--interval", type=float, default=20.)
    p.add_argument("--warmup", type=float, default=3.)
    args = p.parse_args(argv)
    from signtranslator.data.text_motion_dataset import R2Store
    from signtranslator.data_engineering.video_landmarks import extract_clip, verify_models
    from acquire_youtube_asl import slice_clip
    from evaluate_text_to_motion import load_state
    store = R2Store(os.environ)
    models = verify_models(Path(args.models_dir))
    results, last = [], 0.
    for item in json.loads(Path(args.sample).read_text()):
        stored = fractions(load_state(store, item["state_key"], item["state_sha256"])) if item.get("state_key") else None
        directory = Path(tempfile.mkdtemp(prefix=f"yt-{item['video']}-", dir=args.work_dir))
        try:
            try:
                if item.get("video_key"):        # a staged copy in the private store (SHA-checked)
                    payload = store.get(item["video_key"])
                    if hashlib.sha256(payload).hexdigest() != item["video_key_sha256"]:
                        raise ValueError("staged video SHA-256 differs")
                    video = directory / Path(item["video_key"]).name
                    video.write_bytes(payload)
                else:
                    time.sleep(max(0., last + args.interval - time.time()))
                    last = time.time()
                    video = download(item["video"], directory)
            except SystemExit:
                raise
            except Exception as error:  # noqa: BLE001 - an unavailable video is reported, the run goes on
                results.append(dict(item, status="download_failed", reason=str(error)[:200])); continue
            t0 = time.time()
            clip = extract_clip(video, models, start_seconds=max(item["start"] - PAD - args.warmup, 0.),
                                stop_seconds=item["end"] + PAD, roi=True)
            video_sha = hashlib.sha256(video.read_bytes()).hexdigest()
        finally:
            shutil.rmtree(directory, ignore_errors=True)
        part = slice_clip(clip, item["start"] - PAD, item["end"] + PAD)
        states = {name: solve(part, th, up) for name, th, up in (("base", .5, False), ("upright", .5, True),
                                                                   ("vis03", .3, False), ("upright_vis03", .3, True))}
        f = {name: fractions(s) for name, s in states.items()}
        new = f["upright"]["arm_mask"] & ~f["base"]["arm_mask"]
        img = part.pose_image
        side_out = ((img[:, [L_EL, R_EL]] < 0) | (img[:, [L_EL, R_EL]] > 1)).any(-1)     # (T, Left/Right)
        elbow_out = side_out.any(-1)
        for name in ("upright", "upright_vis03"):           # the same, counting only arms whose elbow is in the image
            from canonicalize_asl_citizen import side_tracks
            t = side_tracks(states[name])
            inframe = (t["Left"][0] & ~side_out[:, 0]) | (t["Right"][0] & ~side_out[:, 1])
            f[name + "_inframe"] = dict(arm=float(inframe.mean()), arm_mask=inframe)
        row = dict(item, status="ok", video_sha256=video_sha, extract_seconds=round(time.time() - t0, 1),
                   upper_arm_angle_deg=upper_arm_change(states["base"], states["upright"]),
                   stored=None if stored is None else {k: v for k, v in stored.items() if k != "arm_mask"},
                   settings={n: {k: v for k, v in x.items() if k != "arm_mask"} for n, x in f.items()},
                   hands_identical={n: same_hands(states["base"], s) for n, s in states.items() if n != "base"},
                   upright_new_arm_frames=int(new.sum()),
                   upright_new_with_elbow_out_of_frame=float(elbow_out[new].mean()) if new.any() else None,
                   **diagnostics(part))
        results.append(row)
        print(json.dumps(dict(sign=item["sign"], kind=item["kind"], stored_arm=None if stored is None else round(stored["arm"], 3),
                              **{n: round(x["arm"], 3) for n, x in f.items()}, hips_vis=round(row["vis_hips"], 2),
                              hips_out=round(row["hips_out_of_frame"], 2), elbows_vis=round(row["vis_elbows"], 2),
                              hands_identical=row["hands_identical"]["upright"])), flush=True)
    payload = json.dumps(dict(created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), results=results),
                         indent=1).encode()
    Path(args.out).write_bytes(payload)
    if args.store_key:
        if store.exists(args.store_key):
            raise SystemExit("refusing to overwrite an existing key")
        store.put(args.store_key, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
