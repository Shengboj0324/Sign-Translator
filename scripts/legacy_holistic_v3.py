"""L1 v3's extractor: legacy MediaPipe Holistic (``mediapipe.solutions.holistic``), as ``legacy_holistic_arrays.py`` (v2's,
frozen) plus one job option, ``"swap_rb": true``: the frame's red and blue channels are swapped before Holistic (BGR
fed as RGB), the pipeline that made the 2023 competition landmarks (``reports/fingerspelling_extractor_match_search.md``),
so v3's training negatives share the positives' tracking style. Landmarks are stored as float32 (v2's store float16),
byte-identical to the match-search runner's ``bgr`` configuration (tested on a real clip,
``reports/fingerspelling_l1_v3_extractor_equivalence.json``).

v2's description follows.

Run legacy MediaPipe Holistic (``mediapipe.solutions.holistic``) as Sem-Lex did; write Sem-Lex-layout arrays.

Runs in its own venv (``~/.venvs/semlex-legacy-mp``: Python 3.11, mediapipe==0.10.14 and av==12.3.0 from PyPI); it
imports neither this repository nor torch. Only ``model_complexity=1`` (``pose_landmark_full.tflite``, shipped in the
wheel) is allowed: complexity 0 and 2 make mediapipe download a model from Google storage at first use, which this
project does not do. ``refine_face_landmarks=True`` gives the 478-point mesh (468 + 10 iris) of Sem-Lex's layout.

Input: a JSON list of jobs ``{"video": path, "box": [x0, y0, w, h] or null, "out": path}``, optionally with
``"frames": [first, last]`` (decoded frame indices, inclusive: only that window is passed to Holistic) and
``"rotation": "auto"`` (apply the stream's display matrix, as a player does: phone video such as FSboard's is stored
landscape with a 90-degree display rotation; without it Holistic sees the signer lying on their side; the angle
applied is stored as ``rotation``; jobs without the key are unchanged) and ``"stride": k`` (pass every k-th decoded
frame to Holistic, e.g. 2 for 60 fps video read at 30 fps; ``frame_index`` keeps the decoded numbers; default 1) or
``"target_fps": f`` (stride = max(1, round(stream rate / f)), so 60 fps is read at 30 and 24 or 30 fps at full rate;
the stride used is stored as ``stride``). Each video is decoded with
PyAV in order (frames with a missing or non-increasing timestamp are skipped, as ``extract_clip`` does), cropped to the
box in memory, and passed to Holistic in video mode (``static_image_mode=False``, the default smoothing). Output per
job: ``.npz`` with ``holistic`` (T, 553, 3) float16 (face 0..477, pose 478..510, left hand 511..531, right hand
532..552; NaN where not detected), ``pose_visibility`` (T, 33) float16 (diagnostic: Sem-Lex stored none), ``times``
(T,) float64, ``frame_index`` (T,) int64 (the decoded frame number of each row) and ``size`` (w, h).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

COMPLEXITY = 1


def display_rotation(stream) -> int:
    """Counter-clockwise quarter turns (0-3) that the stream's display matrix asks for (PyAV ``side_data``
    ``DISPLAYMATRIX``, in degrees counter-clockwise); 0 without one. A non-multiple of 90 degrees raises."""
    angle = (getattr(stream, "side_data", None) or {}).get("DISPLAYMATRIX")
    if angle is None:
        return 0
    k = float(angle) / 90.0
    if abs(k - round(k)) > 1e-3:
        raise ValueError(f"display rotation {angle} is not a multiple of 90 degrees")
    return int(round(k)) % 4


def model_hashes() -> dict:
    import mediapipe as mp
    root = Path(mp.__file__).parent / "modules"
    names = ("pose_landmark/pose_landmark_full.tflite", "pose_detection/pose_detection.tflite",
             "face_landmark/face_landmark_with_attention.tflite", "hand_landmark/hand_landmark_full.tflite",
             "holistic_landmark/hand_recrop.tflite", "face_detection/face_detection_short_range.tflite",
             "palm_detection/palm_detection_full.tflite")
    return {n: hashlib.sha256((root / n).read_bytes()).hexdigest() for n in names}


def run(job: dict) -> dict:
    import av
    import mediapipe as mp
    out = Path(job["out"])
    if out.exists():
        return dict(out=str(out), status="present")
    modules = Path(mp.__file__).parent / "modules"
    if not (modules / "pose_landmark/pose_landmark_full.tflite").exists():
        raise RuntimeError("pose_landmark_full.tflite is missing from the wheel")
    holistic = mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=COMPLEXITY,
                                              refine_face_landmarks=True)
    rows, vis, times, index, size = [], [], [], [], None
    box = job.get("box")
    window = job.get("frames")
    turns = 0
    swap_rb = bool(job.get("swap_rb", False))
    stride = int(job.get("stride", 1))
    if stride < 1:
        raise ValueError("stride must be >= 1")
    decoded = -1
    try:
        with av.open(job["video"]) as container:
            stream = container.streams.video[0]
            if job.get("target_fps"):
                rate = float(stream.average_rate or stream.guessed_rate or 0)
                stride = max(1, int(round(rate / float(job["target_fps"])))) if rate > 0 else 1
            if job.get("rotation") == "auto":
                turns = display_rotation(stream)
            elif job.get("rotation") not in (None, 0):
                raise ValueError(f"rotation must be 'auto' or absent, got {job.get('rotation')!r}")
            last = -float("inf")
            for frame in container.decode(stream):
                if frame.pts is None:
                    continue
                t = float(frame.pts * frame.time_base)
                if t <= last:
                    continue
                last = t
                decoded += 1
                if window is not None and decoded < window[0]:
                    continue
                if window is not None and decoded > window[1]:
                    break
                if (decoded - (window[0] if window is not None else 0)) % stride:
                    continue
                rgb = frame.to_ndarray(format="rgb24")
                if turns:
                    rgb = np.rot90(rgb, turns)
                if swap_rb:
                    rgb = rgb[:, :, ::-1]
                if box is not None:
                    x0, y0, w, h = box
                    rgb = rgb[y0:y0 + h, x0:x0 + w]
                rgb = np.ascontiguousarray(rgb)
                size = (rgb.shape[1], rgb.shape[0])
                r = holistic.process(rgb)
                row = np.full((553, 3), np.nan)
                v = np.zeros(33)
                for landmarks, start in ((r.face_landmarks, 0), (r.pose_landmarks, 478),
                                         (r.left_hand_landmarks, 511), (r.right_hand_landmarks, 532)):
                    if landmarks is not None:
                        points = np.array([[l.x, l.y, l.z] for l in landmarks.landmark])
                        row[start:start + len(points)] = points
                if r.pose_landmarks is not None:
                    v = np.array([l.visibility for l in r.pose_landmarks.landmark])
                rows.append(row)
                vis.append(v)
                times.append(t)
                index.append(decoded)
    finally:
        holistic.close()
    if not rows:
        return dict(out=str(out), status="no-frames")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, holistic=np.stack(rows).astype(np.float32), pose_visibility=np.stack(vis).astype(np.float16),
                        times=np.array(times), frame_index=np.array(index, dtype=np.int64), size=np.array(size),
                        rotation=np.array(90 * turns), stride=np.array(stride), swap_rb=np.array(swap_rb))
    return dict(out=str(out), status="written", frames=len(rows))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--jobs", required=True, help="JSON list of {video, box, out}")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--hashes", help="write the mediapipe version and model SHA-256s here")
    args = p.parse_args(argv)
    import mediapipe as mp
    if args.hashes:
        Path(args.hashes).write_text(json.dumps(dict(mediapipe=mp.__version__, model_complexity=COMPLEXITY,
                                                     refine_face_landmarks=True, models=model_hashes()), indent=1))
    jobs = json.loads(Path(args.jobs).read_text())
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run, jobs, chunksize=2):
            print(json.dumps(result), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
