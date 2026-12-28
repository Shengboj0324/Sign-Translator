"""MediaPipe extraction variants for the extractor-match search (data only): one runner for any installed mediapipe.

    python -I fingerspelling_extractor_variants.py --jobs JOBS.json --workers 4 [--info INFO.json]

Runs in an isolated venv per mediapipe version (it imports neither this repository nor torch; only mediapipe, av,
numpy, and opencv for the ``bgr``/``cv2`` options). Each job is ``{"video", "out", "variant": {...}}``; the variant
keys (all optional, defaults = our extractor, ``scripts/legacy_holistic_arrays.py``):

- ``api``: ``holistic`` (``mp.solutions.holistic``), ``hands`` (``mp.solutions.hands``, two hands; slots by the
  reported handedness, see :func:`hands_slots`), ``tasks_hand`` (Tasks ``HandLandmarker``, ``VIDEO`` mode) or
  ``tasks_holistic`` (Tasks ``HolisticLandmarker``, ``VIDEO`` mode); Tasks models come from ``model_dir``.
- ``model_complexity`` (1), ``static_image_mode`` (false), ``smooth_landmarks`` (true), ``refine_face_landmarks``
  (true), ``min_detection_confidence`` / ``min_tracking_confidence`` (0.5 / 0.5).
- ``short_side``: resize every (rotated) frame so its short side is this many pixels (area interpolation, cv2), before
  Holistic; null = native. Landmarks are normalised, so they stay comparable.
- ``colour``: ``rgb`` (correct) or ``bgr`` (channels swapped, the classic OpenCV mistake).
- ``rotation``: ``auto`` (apply the display matrix: the signer upright, as ours) or ``none_unrotate`` (Holistic on the
  stored landscape frame, landmarks rotated back to the portrait frame afterwards).
- ``decoder``: ``pyav`` (ours) or ``cv2`` (``cv2.VideoCapture``; it applies the display rotation itself).

A job may carry ``first_frame``: decoded frames before it are not passed to the graph (NaN rows keep the indexing), so
the graph starts fresh on that frame (e.g. the first frame of the competition's copy).

Output per job: ``.npz`` with ``holistic`` (T, 553, 3) float32 (face 0..477 (468 without refinement), pose 478..510,
left hand 511..531, right hand 532..552; NaN where not detected), ``times``, ``frame_index``, ``size`` (portrait w, h)
and ``seconds`` (wall time).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np

DEFAULT = dict(api="holistic", model_complexity=1, static_image_mode=False, smooth_landmarks=True,
               refine_face_landmarks=True, min_detection_confidence=0.5, min_tracking_confidence=0.5,
               short_side=None, colour="rgb", rotation="auto", decoder="pyav", model_dir=None)


def display_turns(stream) -> int:
    angle = (getattr(stream, "side_data", None) or {}).get("DISPLAYMATRIX")
    return 0 if angle is None else int(round(float(angle) / 90.0)) % 4


def frames_pyav(path, rotate: bool):
    """(t, rgb, turns) per frame, the stored frame rotated by the display matrix when ``rotate``."""
    import av
    with av.open(path) as container:
        stream = container.streams.video[0]
        turns = display_turns(stream)
        last = -float("inf")
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * frame.time_base)
            if t <= last:
                continue
            last = t
            rgb = frame.to_ndarray(format="rgb24")
            yield t, (np.rot90(rgb, turns) if rotate and turns else rgb), turns


def frames_cv2(path, rotate: bool):
    import cv2
    cap = cv2.VideoCapture(path)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1 if rotate else 0)
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            yield cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0, bgr[:, :, ::-1], 0
    finally:
        cap.release()


def hands_slots(result):
    """Solutions/Tasks Hands output -> (left, right) in Holistic's slots (the person's own hands). The legacy Hands
    solution labels handedness as if the image were mirrored (selfie view); our video is not mirrored, so its label
    "Left" is the person's right hand. The Tasks HandLandmarker's label is the person's own hand (checked on a clip
    against Holistic's slot). The more confident hand wins a slot when both carry the same label."""
    slots = {"left": None, "right": None}
    best = {"left": -1.0, "right": -1.0}
    pairs = []
    solutions = hasattr(result, "multi_hand_landmarks")
    if solutions:
        for lm, hd in zip(result.multi_hand_landmarks or [], result.multi_handedness or []):
            c = hd.classification[0]
            pairs.append((np.array([[p.x, p.y, p.z] for p in lm.landmark]), c.label, c.score))
    else:
        for lm, hd in zip(result.hand_landmarks or [], result.handedness or []):
            pairs.append((np.array([[p.x, p.y, p.z] for p in lm]), hd[0].category_name, hd[0].score))
    for pts, label, score in pairs:
        if solutions:
            slot = "right" if label == "Left" else "left"
        else:
            slot = "right" if label == "Right" else "left"
        if score > best[slot]:
            slots[slot], best[slot] = pts, score
    return slots["left"], slots["right"]


def unrotate(points, turns):
    """Normalised (x, y) of a landscape frame -> the portrait frame after ``turns`` counter-clockwise quarter turns."""
    p = points.copy()
    for _ in range(turns):
        x, y = p[..., 0].copy(), p[..., 1].copy()
        p[..., 0], p[..., 1] = y, 1.0 - x       # np.rot90 (counter-clockwise): (x, y) -> (y, 1 - x)
    return p


def make_model(v):
    import mediapipe as mp
    if v["api"] == "holistic":
        return mp.solutions.holistic.Holistic(
            static_image_mode=v["static_image_mode"], model_complexity=v["model_complexity"],
            smooth_landmarks=v["smooth_landmarks"], refine_face_landmarks=v["refine_face_landmarks"],
            min_detection_confidence=v["min_detection_confidence"],
            min_tracking_confidence=v["min_tracking_confidence"])
    if v["api"] == "hands":
        return mp.solutions.hands.Hands(static_image_mode=v["static_image_mode"], max_num_hands=2,
                                        model_complexity=min(1, v["model_complexity"]),
                                        min_detection_confidence=v["min_detection_confidence"],
                                        min_tracking_confidence=v["min_tracking_confidence"])
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    mode = vision.RunningMode.IMAGE if v["static_image_mode"] else vision.RunningMode.VIDEO
    if v["api"] == "tasks_hand":
        opts = vision.HandLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(Path(v["model_dir"]) / "hand_landmarker.task")),
            running_mode=mode, num_hands=2, min_hand_detection_confidence=v["min_detection_confidence"],
            min_hand_presence_confidence=v["min_tracking_confidence"],
            min_tracking_confidence=v["min_tracking_confidence"])
        return vision.HandLandmarker.create_from_options(opts)
    if v["api"] == "tasks_holistic":
        opts = vision.HolisticLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(Path(v["model_dir"]) / "holistic_landmarker.task")),
            running_mode=mode, min_pose_detection_confidence=v["min_detection_confidence"],
            min_hand_landmarks_confidence=v["min_tracking_confidence"])
        return vision.HolisticLandmarker.create_from_options(opts)
    raise ValueError(v["api"])


def process(model, v, rgb, t_ms):
    """One frame -> (553, 3) row (normalised to the frame passed in)."""
    row = np.full((553, 3), np.nan)
    if v["api"] in ("holistic", "hands"):
        r = model.process(rgb)
    else:
        import mediapipe as mp
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        r = model.detect(image) if v["static_image_mode"] else model.detect_for_video(image, t_ms)
    if v["api"] == "holistic":
        parts = ((r.face_landmarks, 0), (r.pose_landmarks, 478), (r.left_hand_landmarks, 511),
                 (r.right_hand_landmarks, 532))
        for lm, start in parts:
            if lm is not None:
                pts = np.array([[p.x, p.y, p.z] for p in lm.landmark])
                row[start:start + len(pts)] = pts
    elif v["api"] == "tasks_holistic":
        parts = ((r.face_landmarks, 0), (r.pose_landmarks, 478), (r.left_hand_landmarks, 511),
                 (r.right_hand_landmarks, 532))
        for lm, start in parts:
            if lm:
                pts = np.array([[p.x, p.y, p.z] for p in lm])
                row[start:start + len(pts)] = pts
    else:
        left, right = hands_slots(r)
        if left is not None:
            row[511:532] = left
        if right is not None:
            row[532:553] = right
    return row


def run(job: dict) -> dict:
    import cv2
    out = Path(job["out"])
    if out.exists():
        return dict(out=str(out), status="present")
    v = {**DEFAULT, **job.get("variant", {})}
    rotate = v["rotation"] == "auto"
    gen = frames_pyav if v["decoder"] == "pyav" else frames_cv2
    model = make_model(v)
    rows, times, index, size = [], [], [], None
    start = time.time()
    t_ms = 0
    try:
        for i, (t, rgb, turns) in enumerate(gen(job["video"], rotate)):
            if i < int(job.get("first_frame", 0)):          # not passed to the graph: a NaN row keeps the indexing
                rows.append(np.full((553, 3), np.nan))
                times.append(t)
                index.append(i)
                continue
            h, w = rgb.shape[:2]
            if v["short_side"]:
                s = float(v["short_side"]) / min(h, w)
                rgb = cv2.resize(rgb, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
            if v["colour"] == "bgr":
                rgb = rgb[:, :, ::-1]
            rgb = np.ascontiguousarray(rgb)
            fh, fw = rgb.shape[:2]
            t_ms = max(t_ms + 1, int(round(t * 1000)))
            row = process(model, v, rgb, t_ms)
            if not rotate and turns:
                row[:, :2] = unrotate(row[:, :2], turns)
                if turns % 2:
                    fw, fh = fh, fw
            size = (fw, fh)
            rows.append(row)
            times.append(t)
            index.append(i)
    finally:
        model.close()
    if not rows:
        return dict(out=str(out), status="no-frames")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, holistic=np.stack(rows).astype(np.float32), times=np.array(times),
                        frame_index=np.array(index, dtype=np.int64), size=np.array(size),
                        seconds=np.array(time.time() - start))
    return dict(out=str(out), status="written", frames=len(rows), seconds=round(time.time() - start, 1))


def info() -> dict:
    import mediapipe as mp
    root = Path(mp.__file__).parent / "modules"
    models = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(root.rglob("*.tflite"))}
    return dict(mediapipe=mp.__version__, has_solutions=hasattr(mp, "solutions"), models=models)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--jobs")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--info")
    args = p.parse_args(argv)
    if args.info:
        Path(args.info).write_text(json.dumps(info(), indent=1))
    if args.jobs:
        jobs = json.loads(Path(args.jobs).read_text())
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for result in pool.map(run, jobs, chunksize=1):
                print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
