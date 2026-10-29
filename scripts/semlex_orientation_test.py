"""Sem-Lex orientation test, re-declared (docs/NEXT_PHASE_PLAN.md, "Sem-Lex flipped-video gate: FAILED as declared;
orientation test re-declared", 2026-10-29 01:13 UTC). Report-only, CPU; nothing is written but the local report.

It compares the two **natural** MediaPipe extractions of the same Sem-Lex val clips, the original video
(``states-video-v1``) and the flipped video (``extract_semlex_videos.py --hflip``); no reflection of estimates
(``mirror_state``, ``flip_landmarks``) is used anywhere.

1. **F12 likelihood, flipped minus original:** per clip, F12's (step 60000) teacher-forced log-likelihood per part-valid
   code of the frozen tokenizer's codes under the clip's text (``semlex_hflip_gate.score``), for the flipped state minus
   for the original state. Positive: F12 fits the flipped extraction better. Both states are served as the trainer
   serves them (the round14-mixed-v1 record's usable channels, How2Sign's layout, 24 fps) with the trim window of the
   manifest builder's rule recomputed on each state (the record's window when the rule finds none, counted). Signer-
   clustered bootstrap 95% interval.
2. **Pixel-space dominant side:** per clip, the image half (normalised image x < 0.5: ``image_left``) of the more active
   MediaPipe hand detection (``active_half``): every detected hand is put in the half of its wrist's image x on that
   frame; a half's motion is the summed frame-to-frame displacement, averaged over the 21 hand points, over consecutive
   frames with a detection in that half; the clip's side is the half with more motion, undecided when the two halves
   together have fewer than ``MIN_PAIRS`` consecutive detected pairs or the motions tie. A signer's (or channel's) side
   is the majority of their decided clips (undecided on a tie or none). Read on:
   - (i) Sem-Lex's **original** video: the raw hand landmarks stored with ``states-video-v1``
     (``landmarks-video-v1``, hashed against the record);
   - (ii) the baseline. How2Sign's stored monocular landmarks hold pose world points only (no image-space hand
     coordinates; checked per clip), and our YouTube-ASL extraction stored no raw landmarks (only
     ``--arm-recovery`` would, and it wrote none). The baseline is therefore YouTube-ASL **train** clips of the
     YouTube-ASL Clip Keypoint Dataset (UWB, MediaPipe Holistic 2D hands, CC BY 4.0, in our store): clips of videos in
     round14-mixed-v1's YouTube-ASL train records, one per channel (hash order), from UWB's train translations,
     x normalised by the clip's frame width (``size`` = [height, width]).

**Decision** (declared): the flipped extraction is adopted when (1) has a lower bound above 0 **and** Sem-Lex's
original side is opposite to the baseline's majority side for at least 70% of decided signers; the original extraction
when (1) has an upper bound below 0 **and** Sem-Lex's original side is the same as the baseline's for at least 70% of
decided signers; otherwise unresolved. All decided signers count (signer 38, left-handed, is also reported apart).
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import semlex_hflip_gate as gate  # noqa: E402

UWB_PREFIX = "acquisition/2026-10-17-v1/youtube-asl-uwb-keypoints-v1"
H2S_MONOCULAR = "acquisition/2026-10-17-v1/derived/how2sign-video-estimate-v1/landmarks"
H2S_SIGNERS = ("c01", "c03", "c05")                  # How2Sign val; signer 9 (test) is never read
MIN_PAIRS = 5
SHARE = .7
HALVES = ("image_left", "image_right")
OPPOSITE = {"image_left": "image_right", "image_right": "image_left"}


# --------------------------------------------------------------------------------------------- pixel-space side

def half_motion(hands: list[list[np.ndarray]]) -> dict:
    """``hands[t]``: the (21, 2) normalised image points of every hand detected on frame t. Per half: consecutive
    detected pairs and the summed mean point displacement over them (the first detection of a half per frame)."""
    tracks = {h: [None] * len(hands) for h in HALVES}
    for t, detections in enumerate(hands):
        for points in detections:
            half = "image_left" if points[0, 0] < .5 else "image_right"
            if tracks[half][t] is None:
                tracks[half][t] = np.asarray(points, dtype=np.float64)
    out = {}
    for half, track in tracks.items():
        pairs = [(a, b) for a, b in zip(track[:-1], track[1:]) if a is not None and b is not None]
        out[half] = dict(pairs=len(pairs), motion=float(sum(np.linalg.norm(b - a, axis=1).mean() for a, b in pairs)),
                         frames=sum(p is not None for p in track))
    return out


def active_half(motion: dict) -> str | None:
    a, b = motion["image_left"], motion["image_right"]
    if a["pairs"] + b["pairs"] < MIN_PAIRS or a["motion"] == b["motion"]:
        return None
    return "image_left" if a["motion"] > b["motion"] else "image_right"


def clip_hands(clip) -> list[list[np.ndarray]]:
    """Per frame, the detected hands' (21, 2) image points of a ``ClipLandmarks``."""
    found = np.asarray(clip.hands_found, dtype=bool)
    return [[np.asarray(clip.hands_image[t, k], dtype=np.float64) for k in np.flatnonzero(found[t])]
            for t in range(len(found))]


def holistic_hands(clip: dict) -> list[list[np.ndarray]]:
    """Per frame, the Holistic hands' (21, 2) points of a UWB clip, normalised by its frame width (``size`` is
    [height, width]); y by its height."""
    height, width = clip["size"]
    scale = np.array([width, height], dtype=np.float64)
    out = []
    for frame in clip["keypoints"]:
        out.append([np.asarray(frame[part], dtype=np.float64)[:, :2] / scale
                    for part in ("left_hand_landmarks", "right_hand_landmarks") if frame.get(part)])
    return out


def group_sides(rows, group: str = "group") -> dict:
    by: dict = {}
    for r in rows:
        by.setdefault(r[group], []).append(r["side"])
    out = {}
    for g, sides in sorted(by.items(), key=lambda kv: (len(kv[0]), kv[0])):
        left, right = sides.count("image_left"), sides.count("image_right")
        out[g] = dict(side="image_left" if left > right else "image_right" if right > left else None,
                      image_left=left, image_right=right, undecided=sides.count(None))
    return out


# ------------------------------------------------------------------------------------------------- the decision

def decide(likelihood: dict, semlex: dict, baseline_side: str | None) -> dict:
    """The declared rule on (1) the bootstrap of flipped-minus-original log-likelihood and (2) the per-signer sides."""
    decided = {s: v["side"] for s, v in semlex.items() if v["side"] is not None}
    if baseline_side is None or not decided:
        return dict(decision="unresolved", reason="no baseline majority side" if baseline_side is None
                    else "no decided Sem-Lex signer", opposite_share=None, same_share=None)
    opposite = sum(v == OPPOSITE[baseline_side] for v in decided.values()) / len(decided)
    same = 1. - opposite
    if likelihood["lo"] > 0. and opposite >= SHARE:
        verdict = "flipped"
    elif likelihood["hi"] < 0. and same >= SHARE:
        verdict = "original"
    else:
        verdict = "unresolved"
    return dict(decision=verdict, opposite_share=opposite, same_share=same, decided_signers=len(decided),
                likelihood_lower_above_0=likelihood["lo"] > 0., likelihood_upper_below_0=likelihood["hi"] < 0.)


# ----------------------------------------------------------------------------------------------------- per clip

def semlex_job(job) -> dict:
    record, result = job
    from build_semlex_manifest import trim_window
    src = record["source"]
    original = dict(state_key=src["extracted_state_key"], state_sha256=src["extracted_state_sha256"])
    rows = {}
    for name, ref in (("original", original), ("flipped", result)):
        window, reason = trim_window(gate.raw_state(ref["state_key"], ref["state_sha256"]), **gate.TRIM)
        served = json.loads(json.dumps(record))
        served["continuous"].update(state_key=ref["state_key"], state_sha256=ref["state_sha256"],
                                    window_seconds=list(window) if window is not None
                                    else record["continuous"]["window_seconds"])
        served.pop("mirror", None)
        text, state = gate.serve(served)
        assert text == record["text"]
        scored = gate.score(state, text)["text"]
        rows[name] = dict(nll_pv=scored["nll_pv"], nll=scored["nll"], pv_codes=scored["pv_codes"],
                          window_fallback=window is None)
    raw = gate.raw_landmarks(gate._W["reference"], src["landmarks_key"], src["landmarks_sha256"])
    motion = half_motion(clip_hands(raw))
    return dict(video_id=src["video_id"], signer=src["signer_id"], text=record["text"], **rows,
                flipped_minus_original=rows["original"]["nll_pv"] - rows["flipped"]["nll_pv"],
                original_motion=motion, side=active_half(motion))


# -------------------------------------------------------------------------------------------------------- run

def baseline_youtube(store, manifest: dict, n: int, zip_name: str) -> tuple[list, dict]:
    from build_uwb_keypoint_shards import open_zip
    channels = {}
    for r in manifest["records"]:
        if r.get("corpus") == "youtube-asl-v1" and r.get("partition") == "train":
            channels.setdefault(r["source"]["video_id"], r["source"]["channel_id"])
    train = {clip for entry in json.loads(store.get(f"{UWB_PREFIX}/YT.translations.train.json")).values()
             for clip in entry.get("clip_order", [])}                      # UWB train clips (keyed by video)
    rows, used, size_checks = [], set(), dict(points=0, beyond_width=0)
    with open_zip(store, f"{UWB_PREFIX}/{zip_name}") as archive:
        members = []
        for info in archive.infolist():
            clip_id = Path(info.filename).name[:-5] if info.filename.endswith(".json") else None
            if clip_id is None or clip_id not in train:
                continue
            video = clip_id.rsplit(".", 1)[0]
            if video in channels:
                members.append((hashlib.sha256(f"orientation-v1:{clip_id}".encode()).hexdigest(), info, clip_id, video))
        for _, info, clip_id, video in sorted(members, key=lambda m: m[0]):
            if len(rows) >= n:
                break
            channel = channels[video]
            if channel in used:
                continue
            clip = json.loads(archive.read(info))
            height, width = clip["size"]
            xs = np.array([p[0] for f in clip["keypoints"] for part in ("pose_landmarks", "left_hand_landmarks",
                                                                         "right_hand_landmarks")
                           for p in (f.get(part) or [])], dtype=np.float64)
            size_checks["points"] += int(xs.size)
            size_checks["beyond_width"] += int((xs > width * 1.02).sum())
            motion = half_motion(holistic_hands(clip))
            side = active_half(motion)
            if side is None:
                continue                                   # undecided clips are not the channel's sample
            used.add(channel)
            rows.append(dict(clip_id=clip_id, video_id=video, group=channel, side=side, motion=motion))
    return rows, dict(zip=zip_name, candidates=len(members), size_checks=size_checks)


def how2sign_has_hand_image(store, manifest: dict, n: int) -> dict:
    """Whether How2Sign's stored monocular landmarks carry image-space hand coordinates (val, c01/c03/c05 only)."""
    records = sorted((r for r in manifest["records"] if r.get("corpus") == "how2sign-two-view-text-v1"
                      and r.get("partition") == "val" and r.get("signer_component") in H2S_SIGNERS),
                     key=lambda r: hashlib.sha256(f"orientation-v1:{r['sign']}".encode()).hexdigest())[:n]
    fields = set()
    for r in records:
        key = f"{H2S_MONOCULAR}/{r['sign']}.npz"
        if store.exists(key):
            with np.load(io.BytesIO(store.get(key)), allow_pickle=False) as archive:
                fields |= set(archive.files)
    return dict(clips_checked=len(records), fields=sorted(fields),
                hand_image=bool({"hands_image", "hands_found"} <= fields))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--hflip-store", required=True)
    p.add_argument("--reports-prefix", required=True, help="the flipped extraction's reports")
    p.add_argument("--store", default="r2")
    p.add_argument("--manifest", default=f"{gate.MIX_KEY}@{gate.MIX_SHA256}")
    p.add_argument("--cache", required=True)
    p.add_argument("--youtube-clips", type=int, default=100)
    p.add_argument("--uwb-zip", default="raw_keypoints_1.zip")
    p.add_argument("--how2sign-clips", type=int, default=40)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    hflip_store, store = gate.make_store(args.hflip_store), gate.make_store(args.store)
    keys = sorted(k for k in hflip_store.list(args.reports_prefix) if k.endswith(".json"))
    results, read = gate.hflip_results(hflip_store, keys)
    key, _, sha = args.manifest.partition("@")
    payload = store.get(key)
    if hashlib.sha256(payload).hexdigest() != sha:
        raise SystemExit("manifest bytes differ from the pinned hash")
    manifest = json.loads(payload)
    records = {r["source"]["video_id"]: r for r in manifest["records"]
               if r.get("corpus") == gate.CORPUS and r.get("partition") == "val"}
    jobs = [(records[v], results[v]) for v in sorted(results) if v in records]
    clock = time.monotonic()
    gate._init(dict(store=args.store, hflip_store=args.hflip_store, cache=args.cache, manifest=manifest,
                    prior=gate.PRIOR, tokenizer=gate.TOKENIZER, hflip_keys=sorted(r["state_key"] for _, r in jobs)))
    rows = []
    for n, job in enumerate(jobs):
        rows.append(semlex_job(job))
        r = rows[-1]
        print(n, r["video_id"], r["signer"], f"{r['flipped_minus_original']:+.3f}", r["side"], flush=True)
    likelihood = gate.cluster_bootstrap([r["flipped_minus_original"] for r in rows], [r["signer"] for r in rows])
    semlex = group_sides([dict(r, group=r["signer"]) for r in rows])
    how2sign = how2sign_has_hand_image(store, manifest, args.how2sign_clips)
    youtube, youtube_info = baseline_youtube(store, manifest, args.youtube_clips, args.uwb_zip)
    channels = group_sides(youtube)
    decided = [v["side"] for v in channels.values() if v["side"]]
    counts = {h: decided.count(h) for h in HALVES}
    baseline = max(HALVES, key=counts.get) if decided and counts["image_left"] != counts["image_right"] else None
    rule = decide(likelihood, semlex, baseline)
    without_38 = decide(likelihood, {s: v for s, v in semlex.items() if s not in gate.LEFT_HANDED}, baseline)
    report = dict(test="semlex-orientation-v1", script="scripts/semlex_orientation_test.py", reports=read,
                  manifest=dict(key=key, sha256=sha), models=gate._W["info"], min_pairs=MIN_PAIRS, share=SHARE,
                  likelihood=likelihood,
                  window_fallbacks={n: sum(r[n]["window_fallback"] for r in rows) for n in ("original", "flipped")},
                  semlex=dict(clips=len(rows), clip_sides={h: sum(r["side"] == h for r in rows) for h in HALVES} |
                              dict(undecided=sum(r["side"] is None for r in rows)), per_signer=semlex,
                              signer_38=semlex.get("38")),
                  baseline=dict(how2sign=how2sign, youtube=youtube_info | dict(
                      clips=len(youtube), channels=len(channels), channel_sides=counts, majority=baseline,
                      majority_share=counts[baseline] / len(decided) if baseline else None)),
                  decision=rule, decision_without_signer_38=without_38, wall_s=round(time.monotonic() - clock, 1),
                  rows=rows, youtube_rows=youtube)
    Path(args.out).write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps(dict(likelihood=likelihood, semlex_sides=report["semlex"]["clip_sides"],
                          semlex_signers={h: sum(v["side"] == h for v in semlex.values()) for h in HALVES},
                          signer_38=semlex.get("38"), how2sign=how2sign, baseline=report["baseline"]["youtube"],
                          decision=rule, without_38=without_38), default=float, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
