# Scratch copy of signtranslator/data_engineering/video_landmarks.py::extract_clip (repo c8a14db, lines 474-609), changed in ONE place:
# the hand crop side may be given per frame in pixels (hand_side_px, (T,) array) instead of hand_scale x this view's shoulder width.
# Reason: How2Sign's side camera sees the shoulders end-on (median 8-59 px against ~200 px front), so the front's rule gives
# ~20-50 px crops and MediaPipe finds no hand (probe: 0.2% of frames). The side view's hands are about the front's pixel size
# (Sapiens boxes, data/sapiens_boxes.json), so the side gets the front's own crop side for the same frame.
# With hand_side_px=None this is the repo function line for line (checked by test_copy.py).
from __future__ import annotations
from pathlib import Path
import numpy as np
from signtranslator.data_engineering.video_landmarks import (ClipLandmarks, square_crop, L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST)
def extract_clip(video: Path, models: dict[str, Path], *, start_seconds: float = 0.,
                 stop_seconds: float | None = None, roi: bool = True,
                 face_scale: float = .9, hand_scale: float = .9, count_people_every: int = 0, hand_side_px=None) -> ClipLandmarks:
    """Run the landmarkers over every decoded frame in [start, stop).

    With ``roi`` (default), face and hand landmarkers run on square crops centred on
    the pose's nose and wrists, sized by shoulder width, each in its own tracker.
    This keeps them in range on full-body shots; landmarks are mapped back to
    full-image coordinates. In ROI mode the face matrix's translation refers to the
    crop's camera, so the adapter reports head translation as unavailable.

    With ``count_people_every`` = n > 0, every n-th frame also goes through a separate pose landmarker in image mode
    that looks for up to three people. ``other_person`` records the second widest person's shoulder width relative
    to the widest's, which lets a single-signer filter drop interviews and group shots. The signer's own tracker
    stays single-person: asking it for two people changed a lone signer's landmarks (median 2%, 90th percentile 13%
    of the image width on a CMU Panoptic clip).
    """
    import av
    with av.open(str(video)) as probe:                  # refuse unreadable clips before loading models
        if not probe.streams.video:
            raise ValueError("the file has no video stream")
    import mediapipe as mp
    vision = mp.tasks.vision
    base = mp.tasks.BaseOptions
    mode = vision.RunningMode.VIDEO

    def hand_tracker(count):
        return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=base(model_asset_path=str(models["hand_landmarker.task"])), running_mode=mode, num_hands=count))

    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=base(model_asset_path=str(models["pose_landmarker_heavy.task"])), running_mode=mode))
    face = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=base(model_asset_path=str(models["face_landmarker.task"])), running_mode=mode,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True, num_faces=1))
    hands_trackers = [hand_tracker(1), hand_tracker(1)] if roi else [hand_tracker(2)]
    counter = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=base(model_asset_path=str(models["pose_landmarker_heavy.task"])),
        running_mode=vision.RunningMode.IMAGE, num_poses=3)) if count_people_every > 0 else None
    other = 0.
    rows, names, sizes = [], None, set()

    def to_image(array):
        return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(array))

    with av.open(str(video)) as container:
        stream = container.streams.video[0]
        if start_seconds > 0:
            container.seek(int(start_seconds / stream.time_base), stream=stream, backward=True)
        last_ms, last_t = -1, -float("inf")
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float(frame.pts * frame.time_base)
            if t < start_seconds:
                continue
            if t <= last_t:        # a duplicate or backward timestamp (some downloaded streams): that frame is dropped
                continue
            last_t = t
            if stop_seconds is not None and t >= stop_seconds:
                break
            ms = max(int(round(t * 1000)), last_ms + 1)  # landmarkers need strictly increasing ms
            last_ms = ms
            rgb = frame.to_ndarray(format="rgb24")
            height, width = rgb.shape[:2]
            size = np.array([width, height], dtype=np.float64)
            sizes.add((int(width), int(height)))
            p = pose.detect_for_video(to_image(rgb), ms)
            row = dict(t=t, pose_found=bool(p.pose_world_landmarks), hw=[], hi=[])
            if counter is not None:
                if len(rows) % count_people_every == 0:
                    widths = sorted((float(np.linalg.norm(np.array([lm[L_SHOULDER].x - lm[R_SHOULDER].x,
                                                                    lm[L_SHOULDER].y - lm[R_SHOULDER].y]) * size))
                                     for lm in counter.detect(to_image(rgb)).pose_landmarks), reverse=True)
                    other = widths[1] / max(widths[0], 1e-6) if len(widths) > 1 else 0.
                row["other"] = other
            row["pw"] = np.array([[l.x, l.y, l.z] for l in p.pose_world_landmarks[0]]) if row["pose_found"] else np.zeros((33, 3))
            row["pv"] = np.array([l.visibility for l in p.pose_landmarks[0]]) if row["pose_found"] else np.zeros(33)
            row["pi"] = np.array([[l.x, l.y] for l in p.pose_landmarks[0]]) if row["pose_found"] else np.zeros((33, 2))
            face_input, hand_inputs = None, []
            if roi and row["pose_found"]:
                pixels = row["pi"] * size
                shoulder = float(np.linalg.norm(pixels[L_SHOULDER] - pixels[R_SHOULDER]))
                face_input = square_crop(rgb, pixels[0], face_scale * shoulder)
                hand_inputs = [square_crop(rgb, pixels[w], hand_scale * shoulder if hand_side_px is None else float(hand_side_px[min(len(rows), len(hand_side_px) - 1)])) for w in (L_WRIST, R_WRIST)]
            elif not roi:
                face_input = (np.ascontiguousarray(rgb), np.zeros(2))
                hand_inputs = [(np.ascontiguousarray(rgb), np.zeros(2))]
            # Every tracker sees one image per frame (a blank 16x16 when no crop exists),
            # so each video-mode stream keeps strictly increasing timestamps.
            blank = np.zeros((16, 16, 3), np.uint8)
            for tracker, item in zip(hands_trackers, hand_inputs or [(None, None)] * len(hands_trackers)):
                crop, offset = item if item is not None else (None, None)
                h = tracker.detect_for_video(to_image(crop if crop is not None else blank), ms)
                if crop is None:
                    continue
                scale = np.array(crop.shape[1::-1], dtype=np.float64)
                for world, image_lm in zip(h.hand_world_landmarks, h.hand_landmarks):
                    row["hw"].append(np.array([[l.x, l.y, l.z] for l in world]))
                    row["hi"].append((np.array([[l.x, l.y] for l in image_lm]) * scale + offset) / size)
            crop, offset = face_input if face_input is not None else (None, None)
            f = face.detect_for_video(to_image(crop if crop is not None else blank), ms)
            row["face_found"] = crop is not None and bool(f.face_blendshapes)
            if row["face_found"]:
                categories = f.face_blendshapes[0]
                current = tuple(c.category_name for c in categories)
                if names is None:
                    names = current
                elif current != names:
                    raise ValueError("blendshape categories changed between frames")
                row["bs"] = np.array([c.score for c in categories])
                row["fm"] = np.asarray(f.facial_transformation_matrixes[0], dtype=np.float64)
            rows.append(row)
    for detector in (pose, face, *hands_trackers, *([counter] if counter is not None else [])):
        detector.close()
    if not rows:
        raise ValueError("no frames in the requested window")
    times = np.array([r["t"] for r in rows])
    if np.any(np.diff(times) <= 0):
        raise ValueError("video presentation timestamps do not strictly increase")
    width_bs = len(names) if names is not None else 0
    slots = 2
    hw = np.zeros((len(rows), slots, 21, 3))
    hi = np.zeros((len(rows), slots, 21, 2))
    hf = np.zeros((len(rows), slots), dtype=bool)
    for t, r in enumerate(rows):
        for k, (w, i) in enumerate(zip(r["hw"][:slots], r["hi"][:slots])):
            hw[t, k], hi[t, k], hf[t, k] = w, i, True
    return ClipLandmarks(
        times=times, pose_world=np.stack([r["pw"] for r in rows]), pose_visibility=np.stack([r["pv"] for r in rows]),
        pose_image=np.stack([r["pi"] for r in rows]), pose_found=np.array([r["pose_found"] for r in rows]),
        hands_world=hw, hands_image=hi, hands_found=hf,
        blendshapes=np.stack([r.get("bs", np.zeros(width_bs)) for r in rows]),
        blendshape_names=names or (), face_matrix=np.stack([r.get("fm", np.eye(4)) for r in rows]),
        face_found=np.array([r["face_found"] for r in rows]), roi=roi,
        other_person=np.array([r["other"] for r in rows]) if counter is not None else None, image_size=next(iter(sizes)) if len(sizes) == 1 else None)   # None: the frame size changed
