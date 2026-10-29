"""Flipped-frame Sem-Lex extraction: ``extract_clip(hflip=True)`` mirrors the decoded pixels before every landmarker
(fake MediaPipe on a real lossless video), the default path is untouched, the extractor's flipped prefixes never mix
with the un-flipped ones, and the report and states state the flip; plus the gate's pure measures."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import types

import av
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "scripts")]
import convert_semlex_poses as poses  # noqa: E402
import extract_semlex_videos as job  # noqa: E402
import semlex_hflip_gate as gate  # noqa: E402
from test_extract_semlex_videos_script import BASE, CALLS, GOOD, build, fake_clip  # noqa: E402

from signtranslator.data_engineering import video_landmarks as vl  # noqa: E402
from signtranslator.pose.multichannel import MultichannelMotion  # noqa: E402

W, H, FRAMES = 64, 48, 4


# ------------------------------------------------------------------------------------------- extract_clip, pixels

def asymmetric_frame(k: int) -> np.ndarray:
    """A red marker left of centre (moving one pixel a frame) and a green one on the right edge: no mirror symmetry."""
    image = np.full((H, W, 3), 40, np.uint8)
    image[20:26, 9 + k:15 + k] = (250, 10, 10)
    image[5:8, 58:61] = (10, 220, 30)
    return image


def write_video(path: Path) -> list[np.ndarray]:
    """A lossless (FFV1) video of the asymmetric frames; returns the frames as written."""
    frames = [asymmetric_frame(k) for k in range(FRAMES)]
    with av.open(str(path), "w") as container:
        stream = container.add_stream("ffv1", rate=25)
        stream.width, stream.height, stream.pix_fmt = W, H, "bgr0"
        for image in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return frames


def marker_xy(image: np.ndarray) -> tuple[float, float]:
    """Normalised image coordinates of the red marker's centre (pixel centres at +0.5)."""
    ys, xs = np.nonzero((image[..., 0] > 200) & (image[..., 1] < 60) & (image[..., 2] < 60))
    return (xs.mean() + .5) / image.shape[1], (ys.mean() + .5) / image.shape[0]


def fake_mediapipe(seen: dict):
    """Landmarkers that record every image they are given. The pose places all 33 landmarks on the red marker (so the
    ROI crops are 16 px squares around it); hands and face find nothing."""
    point = lambda x, y: types.SimpleNamespace(x=x, y=y, z=0., visibility=1.)

    class Landmarker:
        def __init__(self, kind, options):
            self.kind = kind if getattr(options, "running_mode", None) != "IMAGE" else "counter"
            seen.setdefault(self.kind, [])

        def _record(self, image):
            seen[self.kind].append(np.array(image.data))

        def detect_for_video(self, image, ms):
            self._record(image)
            if self.kind == "pose":
                x, y = marker_xy(image.data)
                return types.SimpleNamespace(pose_world_landmarks=[[point(0., 0.)] * 33],
                                             pose_landmarks=[[point(x, y)] * 33])
            if self.kind == "hand":
                return types.SimpleNamespace(hand_world_landmarks=[], hand_landmarks=[])
            return types.SimpleNamespace(face_blendshapes=[], facial_transformation_matrixes=[])

        def detect(self, image):
            self._record(image)
            return types.SimpleNamespace(pose_landmarks=[])

        def close(self):
            pass

    def factory(kind):
        return types.SimpleNamespace(create_from_options=lambda options: Landmarker(kind, options))
    options = lambda **kw: types.SimpleNamespace(**kw)
    vision = types.SimpleNamespace(
        PoseLandmarker=factory("pose"), HandLandmarker=factory("hand"), FaceLandmarker=factory("face"),
        PoseLandmarkerOptions=options, HandLandmarkerOptions=options, FaceLandmarkerOptions=options,
        RunningMode=types.SimpleNamespace(VIDEO="VIDEO", IMAGE="IMAGE"))
    return types.SimpleNamespace(tasks=types.SimpleNamespace(vision=vision, BaseOptions=options),
                                 Image=lambda image_format, data: types.SimpleNamespace(data=data),
                                 ImageFormat=types.SimpleNamespace(SRGB="SRGB"), __version__="fake-0")


def run_extract(tmp_path, monkeypatch, **kw):
    frames = write_video(tmp_path / "clip.mkv")
    seen: dict = {}
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mediapipe(seen))
    clip = vl.extract_clip(tmp_path / "clip.mkv", {n: Path(n) for n in vl.MODEL_SHA256}, count_people_every=1, **kw)
    return frames, seen, clip


def test_hflip_frame_mirrors_columns_into_a_contiguous_array():
    image = asymmetric_frame(0)
    flipped = vl.hflip_frame(image)
    assert flipped.flags["C_CONTIGUOUS"] and flipped.shape == image.shape and flipped.dtype == image.dtype
    assert np.array_equal(flipped[:, 0], image[:, -1]) and np.array_equal(vl.hflip_frame(flipped), image)
    assert not np.array_equal(flipped, image)


def test_hflip_flips_the_pixels_before_every_landmarker_and_crop(tmp_path, monkeypatch):
    frames, seen, clip = run_extract(tmp_path, monkeypatch, hflip=True)
    want = [vl.hflip_frame(f) for f in frames]
    assert len(seen["pose"]) == len(seen["counter"]) == FRAMES
    for k in range(FRAMES):
        assert np.array_equal(seen["pose"][k], want[k]) and np.array_equal(seen["counter"][k], want[k])
        x, y = marker_xy(frames[k])
        assert clip.pose_image[k, 0] == pytest.approx([1. - x, y])              # the flipped image's coordinates
        # the ROI crops (face and both hands) are windows of the flipped frame around the flipped marker
        x0 = int(round((1. - x) * W)) - 8
        y0 = int(round(y * H)) - 8
        window = want[k][max(y0, 0):y0 + 16, max(x0, 0):x0 + 16]
        crops = [seen["face"][k], seen["hand"][2 * k], seen["hand"][2 * k + 1]]
        assert all(np.array_equal(c, window) for c in crops)
    assert clip.image_size == (W, H) and clip.roi


def test_default_extraction_sees_the_decoded_pixels_unchanged(tmp_path, monkeypatch):
    frames, seen, clip = run_extract(tmp_path, monkeypatch)                 # the default
    (tmp_path / "explicit").mkdir()
    _, seen_off, clip_off = run_extract(tmp_path / "explicit", monkeypatch, hflip=False)
    for k in range(FRAMES):
        assert np.array_equal(seen["pose"][k], frames[k]) and np.array_equal(seen["counter"][k], frames[k])
        assert clip.pose_image[k, 0] == pytest.approx(marker_xy(frames[k]))
    for name in ("times", "pose_image", "pose_world", "hands_found", "face_found", "other_person"):
        assert np.array_equal(getattr(clip, name), getattr(clip_off, name))
    assert all(np.array_equal(a, b) for a, b in zip(seen["pose"], seen_off["pose"]))


def test_inference_method_states_the_flip_only_when_asked(monkeypatch):
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mediapipe({}))
    plain, flipped = vl.inference_method(), vl.inference_method(hflip=True)
    assert flipped == plain + vl.HFLIP_METHOD and "frames horizontally flipped before estimation" in flipped
    assert "flipped" not in plain


# ------------------------------------------------------------------------------------------------ the extractor

def fake_extract_clip(video, models, *, roi=True, **kw):
    """Stands in for MediaPipe; records whether the flip was asked for."""
    assert roi is True and set(kw) <= {"hflip"}
    payload = Path(video).read_bytes()
    CALLS.append((payload, kw.get("hflip", False)))
    kind, *rest = payload.decode().split(":")
    if kind == "corrupt":
        raise ValueError("the file has no video stream")
    return fake_clip(int(rest[0]), int(rest[1]), pose=kind != "nopose")


@pytest.fixture
def env(tmp_path, monkeypatch):
    CALLS.clear()
    monkeypatch.setattr(vl, "extract_clip", fake_extract_clip)
    monkeypatch.setattr(vl, "inference_method", lambda: "test-method")   # CI has no mediapipe
    monkeypatch.setattr(job, "MAX_MEMBER_BYTES", 4096)
    digest, meta_sha, pinned = build(tmp_path)
    monkeypatch.setattr(poses, "KNOWN_MISSING", pinned)
    return tmp_path, digest, meta_sha


def run(root, digest, meta_sha, *extra):
    args = job.parse_args(["--split", "val", "--archive-sha256", digest, "--metadata-sha256", meta_sha,
                           "--store", f"dir:{root}", "--workers", "0", *extra])
    return job.run(args, models={})


def test_flipped_prefixes_are_new_and_refuse_to_collide():
    assert job.prefixes(False, True) == (f"{BASE}/states-video-hflip-v1", f"{BASE}/landmarks-video-hflip-v1")
    assert job.prefixes(True, True) == (f"{BASE}/adapter-dev/smoke/states-video-hflip-v1",
                                        f"{BASE}/adapter-dev/smoke/landmarks-video-hflip-v1")
    assert job.prefixes(False) == (f"{BASE}/states-video-v1", f"{BASE}/landmarks-video-v1")   # unchanged
    for hflip in (False, True):
        job.check_prefixes(*job.prefixes(False, hflip), hflip)
        job.check_prefixes(*job.prefixes(True, hflip), hflip)
    refused = [((f"{BASE}/states-video-v1", f"{BASE}/landmarks-video-hflip-v1"), True),
               ((f"{BASE}/states-video-hflip-v1", f"{BASE}/landmarks-video-v1"), True),
               ((f"{BASE}/states-video-v1-unmirrored", f"{BASE}/landmarks-video-hflip-v1"), True),
               ((f"{BASE}/states-video-hflip-v1/states-video-v1", f"{BASE}/landmarks-video-hflip-v1"), True),
               ((f"{BASE}/elsewhere", f"{BASE}/landmarks-video-hflip-v1"), True),
               ((f"{BASE}/states-video-hflip-v1", f"{BASE}/landmarks-video-hflip-v1"), False),
               ((f"{BASE}/states-video-v1", f"{BASE}/landmarks-video-hflip-v1"), False),
               ((f"{BASE}/states-video-v1-unmirrored", f"{BASE}/landmarks-video-v1"), False),
               ((f"{BASE}/states-video-hflip-v1", f"{BASE}/states-video-hflip-v1/x"), True)]
    for (states, landmarks), hflip in refused:
        with pytest.raises(SystemExit):
            job.check_prefixes(states, landmarks, hflip)


def test_a_flipped_run_refuses_the_unflipped_prefixes(env):
    root, digest, meta_sha = env
    for states, landmarks in ((f"{BASE}/states-video-v1", f"{BASE}/landmarks-video-v1"),
                              (f"{BASE}/states-video-hflip-v1", f"{BASE}/landmarks-video-v1")):
        with pytest.raises(SystemExit, match="may not write"):
            run(root, digest, meta_sha, "--hflip", "--states-prefix", states, "--landmarks-prefix", landmarks)
    with pytest.raises(SystemExit, match="un-flipped run"):
        run(root, digest, meta_sha, "--states-prefix", f"{BASE}/states-video-hflip-v1",
            "--landmarks-prefix", f"{BASE}/landmarks-video-hflip-v1")
    assert not CALLS and not (root / f"{BASE}/states-video-v1").exists()


def test_a_flipped_run_writes_its_own_prefixes_and_states_the_flip(env):
    root, digest, meta_sha = env
    report = run(root, digest, meta_sha, "--hflip")
    assert report["status_counts"] == {"converted": 4, "refused": 7} and job.exit_code(report) == 0
    assert CALLS and all(flag is True for _, flag in CALLS)                 # every clip extracted from flipped frames
    states, landmarks = job.prefixes(False, True)
    assert report["states_prefix"] == states and report["landmarks_prefix"] == landmarks
    assert not (root / f"{BASE}/states-video-v1").exists() and not (root / f"{BASE}/landmarks-video-v1").exists()
    stored = json.loads((root / report["report_key"]).read_text())
    assert report["report_key"].startswith(f"{states}/reports/val-shard-000-of-001-")
    assert stored["hflip"] is True and stored["convention"] == dict(job.CONVENTION, hflip=True)
    assert stored["inference_method"] == "test-method" + vl.HFLIP_METHOD + job.GENERATOR_METHOD
    for r in report["results"]:
        if r["status"] != "converted":
            continue
        assert r["state_key"] == f"{states}/val/{r['video_id']}.npz"
        raw = (root / r["landmarks_key"]).read_bytes()
        assert job.flipped_method(job.landmarks_method(raw))
        state = MultichannelMotion.load(root / r["state_key"], expected_sha256=r["state_sha256"])
        assert all("frames horizontally flipped before estimation" in c.inference_method
                   for c in state.channels.values() if c.inference_method is not None)
    # an un-flipped run beside it is untouched: its convention and method are as before
    CALLS.clear()
    plain = run(root, digest, meta_sha)
    assert plain["hflip"] is False and plain["convention"] == job.CONVENTION and "hflip" not in plain["convention"]
    assert plain["inference_method"] == "test-method" + job.GENERATOR_METHOD
    assert all(flag is False for _, flag in CALLS)


def test_a_flipped_rerun_resumes_and_never_solves_unflipped_landmarks(env):
    root, digest, meta_sha = env
    first = {r["video_id"]: r for r in run(root, digest, meta_sha, "--hflip")["results"]}
    CALLS.clear()
    second = {r["video_id"]: r for r in run(root, digest, meta_sha, "--hflip")["results"]}
    assert not [c for c in CALLS if c[0].startswith(b"good:30")]             # resumed from the stored landmarks
    assert all(second[v]["status"] == "already_present" and second[v]["state_sha256"] == first[v]["state_sha256"]
               for v in GOOD)
    # un-flipped landmarks found under the flipped prefix (a mixed-up copy): failed, nothing solved from them
    states, landmarks = job.prefixes(False, True)
    raw = root / f"{landmarks}/val/{GOOD[0]}.npz"
    raw.write_bytes(job.tag_landmarks(vl.save_raw_landmarks(fake_clip(30, 1)), "test-method" + job.GENERATOR_METHOD))
    (root / f"{states}/val/{GOOD[0]}.npz").unlink()
    third = {r["video_id"]: r for r in run(root, digest, meta_sha, "--hflip")["results"]}
    assert third[GOOD[0]]["status"] == "failed" and "without the frame flip" in third[GOOD[0]]["reason"]
    assert not (root / f"{states}/val/{GOOD[0]}.npz").exists()


def test_a_clip_list_and_an_output_store(env, tmp_path_factory):
    root, digest, meta_sha = env
    out = tmp_path_factory.mktemp("out")
    clips = root / "clips.txt"
    clips.write_text(f"# two clips\n{GOOD[1]}\n\n{GOOD[0]}\n")
    report = run(root, digest, meta_sha, "--hflip", "--clips", str(clips), "--output-store", f"dir:{out}")
    assert sorted(r["video_id"] for r in report["results"]) == sorted(GOOD[:2]) and report["smoke"] is True
    assert report["clip_list"]["count"] == 2 and report["clip_list"]["not_found"] == []
    assert report["members_read"] == 2                                       # stopped once both were seen
    assert report["states_prefix"] == f"{BASE}/adapter-dev/smoke/states-video-hflip-v1"
    assert (out / report["report_key"]).exists() and not (root / report["report_key"]).exists()
    assert (out / report["results"][0]["state_key"]).exists() and report["output_store"] == f"dir:{out}"
    for bad in ("bad id\n", f"{GOOD[0]}\n{GOOD[0]}\n", "\n"):
        clips.write_text(bad)
        with pytest.raises(SystemExit, match="--clips"):
            run(root, digest, meta_sha, "--hflip", "--clips", str(clips))


# ------------------------------------------------------------------------------------------------- gate measures

def cue(arm=10, height=None, path=None):
    return dict(arm_frames=arm, arm_tracked=arm / 10, height_p90=height, path=path)


def test_dominant_slot_needs_both_cues_and_treats_an_unsolved_arm_as_low_and_still():
    assert gate.dominant_slot(dict(Left=cue(height=-.2, path=.01), Right=cue(height=.0, path=.03))) == "Right"
    assert gate.dominant_slot(dict(Left=cue(height=.1, path=.04), Right=cue(height=.0, path=.03))) == "Left"
    assert gate.dominant_slot(dict(Left=cue(height=.1, path=.01), Right=cue(height=.0, path=.03))) is None
    assert gate.dominant_slot(dict(Left=cue(0), Right=cue(height=-.3, path=.02))) == "Right"
    assert gate.dominant_slot(dict(Left=cue(0), Right=cue(0))) is None


def test_handedness_summary_reports_the_left_handed_signer_apart():
    rows = [dict(signer=s, flipped=dict(dominant=d)) for s, d in
            (("1", "Right"), ("1", "Right"), ("1", "Left"), ("2", "Left"), ("2", None), ("3", "Right"), ("3", "Left"),
             ("38", "Left"), ("38", "Left"))]
    h = gate.handedness_summary(rows, "flipped")
    assert h["signers"] == 3 and h["signers_decided"] == 2 and h["signers_right"] == 1 and h["right_share"] == .5
    assert h["per_signer"]["3"]["slot"] is None and h["left_handed"]["38"]["slot"] == "Left"
    assert (h["clips_right"], h["clips_left"], h["clips_undecided"]) == (3, 3, 1)


def test_cluster_bootstrap_resamples_signers():
    b = gate.cluster_bootstrap([1., 1., 1., 3.], ["a", "a", "a", "b"], reps=500)
    assert b["mean"] == 1.5 and b["signers"] == 2 and b["positive"] == 4
    assert b["lo"] == pytest.approx(1.) and b["hi"] == pytest.approx(3.)     # whole signers: means 1 (aaa), 3 (b)
    same = gate.cluster_bootstrap([.2] * 6, list("abcabc"), reps=200)
    assert same["lo"] == pytest.approx(.2) and same["hi"] == pytest.approx(.2)


def test_detector_active_half_and_the_flip_diagnostic():
    clip = fake_clip(12, 3)
    found = np.zeros((12, 2), bool)
    found[:, 0] = found[:, 1] = True
    hands_image = np.zeros((12, 2, 21, 2))
    hands_image[:, 0, 0] = np.c_[np.full(12, .3), .4 + .05 * np.sin(np.arange(12))]   # image left: high, moving
    hands_image[:, 1, 0] = [.7, .9]                                                    # image right: low, still
    clip = replace(clip, hands_found=found, hands_image=hands_image)
    assert gate.detector_active(gate.detector_sides(clip)) == "image_left"
    assert gate.detector_active(gate.detector_sides(vl.flip_landmarks(clip))) == "image_right"
    rows = [dict(detector=dict(original="image_left", flipped="image_right"), unmirrored=dict(dominant="Right"),
                 flipped=dict(dominant="Left")),
            dict(detector=dict(original="image_left", flipped=None), unmirrored=dict(dominant="Right"),
                 flipped=dict(dominant="Right"))]
    d = gate.diagnostic_summary(rows)
    assert (d["detector_flip_equivariant"], d["detector_both_decided"]) == (1, 1)
    assert (d["slot_same_across_flip"], d["slot_both_decided"]) == (1, 2)
