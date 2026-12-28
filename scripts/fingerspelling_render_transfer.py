"""The render-transfer gate of instrument L1 v3-R (DRAFT; reports/fingerspelling_instrument_rule_v3r.md): real
TRAINING fingerspelling retargeted onto the avatar, rendered through the phone-selfie grading camera, re-extracted with
the CLEAN extractor and read by the FROZEN v3 checkpoint, against the same clips' own readings.

    fingerspelling_render_transfer.py select    --split-dir DIR --out reports/fingerspelling_render_transfer_selection.json
    fingerspelling_render_transfer.py calibrate --split-dir DIR --work-dir DIR --out reports/fingerspelling_selfie_camera.json
    fingerspelling_render_transfer.py render    --split-dir DIR --work-dir DIR [--limit N]
    fingerspelling_render_transfer.py read      --split-dir DIR --work-dir DIR --out reports/fingerspelling_render_transfer_result.json

Three readings per clip, so that retargeting loss and reader loss can be told apart:
- **L0, source:** the clip's own competition landmarks (the material v3 trained on);
- **L1, rig oracle:** the retargeted rig's own hand joints, projected through the grading camera (no render, no
  MediaPipe on the hand), with the face points of the render's extraction;
- **L2, render:** the rendered video re-extracted with the clean extractor (the grading path).

Selection (fixed before any render; :func:`select`): Route A TRAIN-split clips (v2's pinned split files) of competition
cache shards 00000-00019, ranked by SHA-256(SALT + video name + clip index); the first GATE_N meeting the conditions are
the gate, the next CAL_N calibrate the camera.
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

SALT = "l1v3r-transfer-v1:"
GATE_N, CAL_N = 200, 8
SHARDS = 20
SHARD_LO = 0
MIN_LETTERS, MIN_SECONDS, MAX_SECONDS, MIN_PRESENCE = 3, 1.5, 8.0, 0.5
PERSONS = None                       # rt-v2: only these persons may be drawn
WORK_SUBDIR = "gate"
#: rt-v2 (2026-12-28; reports/fingerspelling_render_transfer_gate_v2.md): a NEW salt, shards 00020-00059, only the
#: persons the committed split (reports/fingerspelling_render_transfer_persons_v2.json) leaves to rt-v2 (none of rt-v1's
#: 44, none of the 14 diagnostic persons), and source clips whose spelling hand is present on >= 85% of frames (the
#: diagnosis: interpolating the swapped style's missing frames carries most of rt-v1's loss; graded renders have no gaps).
VERSIONS = dict(
    v1=dict(),
    v2=dict(SALT="l1v3r-transfer-v2:", SHARDS=60, SHARD_LO=20, MIN_PRESENCE=0.85, CAL_N=0, WORK_SUBDIR="gate-v2",
            SELECTION_FILE=ROOT / "reports" / "fingerspelling_render_transfer_selection_v2.json",
            PERSONS="reports/fingerspelling_render_transfer_persons_v2.json"))


def configure(version: str) -> None:
    g = globals()
    for k, v in VERSIONS[version].items():
        g[k] = v
    if g["PERSONS"]:
        g["PERSONS"] = set(json.loads((ROOT / g["PERSONS"]).read_text())["rt_v2_eligible"])
V3_CHECKPOINT_KEY = "training-runs/fingerspelling-l1-v3/runs/l1v3-a/checkpoints/epoch-106.pt"
V3_CHECKPOINT_SHA256 = "6ff25828430c2ed9b0162fbaeee4127f9c063406eda2455631b38a1d69b3bd84"
CAMERA_FILE = ROOT / "reports" / "fingerspelling_selfie_camera.json"
SELECTION_FILE = ROOT / "reports" / "fingerspelling_render_transfer_selection.json"


def log(*parts):
    import time
    print(time.strftime("%H:%M:%S", time.gmtime()), *parts, flush=True)


# ---- source -------------------------------------------------------------------------------------------------------

def corpus(split_dir: Path):
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v2 as V2
    cfg = L1.load_config(ROOT / "configs" / "fingerspelling" / "l1_v3_draft.json")
    d = V2.localise(cfg, split_dir)
    store = L1.r2_store()
    keys = sorted(k for k in store.list(L1.cache_prefix(d["studies"][0], "train", d.get("cache_root"))) if k.endswith(".npz"))
    names = [k.rsplit("/", 1)[-1][:-4] for k in keys[SHARD_LO:SHARDS]]
    c = L1.Corpus([store.get(k) for k in keys[SHARD_LO:SHARDS]], {"train", "dev"}, d, stretch_max=cfg["augment"]["stretch"][1])
    return c, names, d


def rank_key(video_name: str, clip: int) -> str:
    return hashlib.sha256(f"{SALT}{video_name}:{clip}".encode()).hexdigest()


def eligible(c, e) -> bool:
    import fingerspelling_l1 as L1
    from signtranslator.data_engineering import fingerspelling_features as FF
    rec = c.shards[e.shard].index["clips"][e.clip]
    seconds = (rec["frames"] - 1) / rec["fps"] if rec["fps"] else 0.
    _, _, left, right = c.shards[e.shard].clip(e.clip)
    hand = left if FF.dominant_slot_v2(np.asarray(left), np.asarray(right)) == "left" else right
    return (e.split == "train" and (PERSONS is None or e.signer in PERSONS)
            and len(L1.letters_only(e.prompt)) >= MIN_LETTERS and MIN_SECONDS <= seconds <= MAX_SECONDS
            and float(FF.present(np.asarray(hand)).mean()) >= MIN_PRESENCE)


def select(c, names) -> dict:
    ranked = sorted(c.entries, key=lambda e: rank_key(c.shards[e.shard].index["clips"][e.clip]["video_name"], e.clip))
    picked = []
    for e in ranked:
        if eligible(c, e):
            rec = c.shards[e.shard].index["clips"][e.clip]
            picked.append(dict(shard=names[e.shard], clip=e.clip, video_name=rec["video_name"], person=e.signer,
                               frames=rec["frames"], fps=rec["fps"]))
            if len(picked) >= GATE_N + CAL_N:
                break
    return dict(rule=dict(salt=SALT, shards=f"aslfs2023 train cache {SHARD_LO:05d}-{SHARDS - 1:05d}", split="Route A train",
                          persons="all" if PERSONS is None else f"{len(PERSONS)} rt-v2-eligible persons",
                          min_letters=MIN_LETTERS, seconds=[MIN_SECONDS, MAX_SECONDS], min_spelling_hand_presence=MIN_PRESENCE),
                gate=picked[:GATE_N], calibration=picked[GATE_N:])


def find(c, names, item):
    s = names.index(item["shard"])
    for e in c.entries:
        if e.shard == s and e.clip == item["clip"]:
            return e
    raise KeyError(item)


#: Metres per face width (ear to ear) when the source wrist's displacement is carried onto the avatar.
FACE_WIDTH_M = .15
#: The rig's wrist -> middle-finger MCP distance (fingerspelling.MCP["middle"]): real hands are scaled to it.
HAND_LENGTH_M = .0965


#: How missing source hand frames are filled before driving the avatar: ``linear`` (rt-v1: in-between shapes are
#: invented across a gap) or ``nearest`` (each missing frame takes the nearest valid frame: no shape is invented).
GAP_FILL = "linear"


def interpolate_track(hand: np.ndarray, mode: str | None = None) -> np.ndarray | None:
    """Missing frames of a (T, 21, 3) track filled (``GAP_FILL``; the ends held); None if never present."""
    ok = np.isfinite(hand).all(axis=(1, 2))
    if not ok.any():
        return None
    idx, good = np.arange(len(hand)), np.flatnonzero(ok)
    if (mode or GAP_FILL) == "nearest":
        pos = np.searchsorted(good, idx).clip(0, len(good) - 1)
        prev = good[(pos - 1).clip(0, len(good) - 1)]
        nxt = good[pos]
        pick = np.where(np.abs(idx - prev) <= np.abs(nxt - idx), prev, nxt)
        return np.asarray(hand, dtype=np.float64)[pick]
    out = np.empty_like(hand, dtype=np.float64)
    for j in range(hand.shape[1]):
        for q in range(hand.shape[2]):
            out[:, j, q] = np.interp(idx, good, hand[good, j, q])
    return out


def source_hand(rec, pose, left, right):
    """The spelling hand of a competition clip as y-up metric offsets from its wrist (T, 21, 3), made a RIGHT hand
    (mirrored when the canonical frame says the hand is on the image's other side), the wrist's displacement from its
    median in metres (T, 3), and the decision record."""
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.data_engineering.video_landmarks import Y_UP
    w, h = float(rec["width"]), float(rec["height"])
    c = FF.canonical_v2(pose, left, right, w, h)
    hand = np.asarray(left if c["slot"] == "left" else right, dtype=np.float64)
    track = interpolate_track(hand)
    if track is None:
        raise ValueError("no spelling hand")
    pts = (track * np.array([w, h, w])) @ Y_UP.T                     # pixels, y-up, z toward the viewer
    if c["mirrored"]:
        pts[..., 0] *= -1.
    rel = pts - pts[:, :1]
    length = np.median(np.linalg.norm(rel[:, 9], axis=1))
    local = rel / length * HAND_LENGTH_M
    wrist = pts[:, 0] - np.median(pts[:, 0], axis=0)
    move = wrist / c["face_width"] * FACE_WIDTH_M
    move[:, 2] = 0.                                                   # depth of a monocular wrist is not used
    return local, move, dict(slot=c["slot"], mirrored=bool(c["mirrored"]), present=float(c["present"].mean()))


def slowed(rec, pose, left, right, times, prompt: str, rate: float):
    """The clip resampled at 30 fps and slowed so that it spells ``rate`` letters per second over its whole duration
    (never sped up): the grading scope is 2.4-4.5 letters/s; competition clips run near 5-7."""
    import fingerspelling_l1 as L1
    from signtranslator.data_engineering import fingerspelling_features as FF
    t = np.asarray(times, dtype=np.float64)
    seconds = float(t[-1] - t[0]) if len(t) > 1 else 0.
    letters = len(L1.letters_only(prompt))
    stretch = max(1., letters / rate / seconds) if seconds > 0 else 1.
    out = [FF.resample_landmarks(np.asarray(a, dtype=np.float32), rec["fps"], stretch=stretch, times=t)
           for a in (pose, left, right)]
    new_t = np.arange(len(out[0])) / FF.TARGET_FPS
    return (*out, new_t, stretch)


def source_state(rec, pose, left, right, times, sample_id: str, smooth_sigma_frames: float = 0., hand=None):
    """The grading geometry with a REAL hand: the authored fingerspelling placement (fingerspelling.SPELL_WRIST and
    SPELL_POLE from the right shoulder, the left arm at its authored rest) plus the source wrist's own small
    displacement, carrying the source's hand shape and orientation (relative to the camera) on the right hand; then
    the project's landmark IK, as fingerspelling.build_state builds authored words."""
    from contextlib import contextmanager
    from signtranslator.generation import fingerspelling as fs
    local, move, decision = hand if hand is not None else source_hand(rec, pose, left, right)
    if smooth_sigma_frames > 0:          # the smoothness control: the real hand smoothed toward authored smoothness
        from scipy.ndimage import gaussian_filter1d
        local = gaussian_filter1d(local, smooth_sigma_frames, axis=0, mode="nearest")
        move = gaussian_filter1d(move, smooth_sigma_frames, axis=0, mode="nearest")
    shoulder = np.array([-fs.SHOULDER_HALF, fs.SHOULDER_HEIGHT, 0.])
    base = shoulder + np.asarray(fs.SPELL_WRIST)
    pole = shoulder + np.asarray(fs.SPELL_POLE)
    rights = [fs.Key(pose={"__points__": local[t]}, wrist=base + move[t], rot=np.eye(3), pole=pole) for t in range(len(local))]
    lefts = [fs._rest_key("Left")] * len(local)
    original = fs.hand_points

    @contextmanager
    def real_points():
        fs.hand_points = lambda p: p["__points__"] if "__points__" in p else original(p)
        try:
            yield
        finally:
            fs.hand_points = original
    t = np.asarray(times, dtype=np.float64)
    with real_points():
        state = fs.build_state(rights, lefts, t - t[0], sample_id=sample_id, clock_id=f"{sample_id}-clock")
    return state, decision


# ---- rig, render -----------------------------------------------------------------------------------------------------

class Avatar:
    def __init__(self):
        from render_avatar import INTAKE
        from signtranslator.avatar_render.collision import build_field
        from signtranslator.avatar_render.makehuman import load_makehuman_rig
        from signtranslator.avatar_render.makehuman_eyes import load_makehuman_eyes
        from signtranslator.avatar_render.makehuman_face import load_makehuman_face_units
        from signtranslator.avatar_render.makehuman_mouth import load_makehuman_mouth
        from signtranslator.avatar_render.makehuman_wardrobe import body_corner_uvs, load_wardrobe
        from signtranslator.avatar_render.retarget import build_retarget_binding
        self.rig = load_makehuman_rig(INTAKE / "makehuman")
        self.face_units = load_makehuman_face_units(INTAKE / "makehuman-face", self.rig)
        self.wardrobe = load_wardrobe(INTAKE / "makehuman-system-assets", self.rig)
        self.attachments = {"eyes": load_makehuman_eyes(INTAKE / "makehuman-eyes", self.rig),
                            **load_makehuman_mouth(INTAKE / "makehuman-mouth", self.rig), **self.wardrobe.attachments}
        self.binding = build_retarget_binding(self.rig)
        self.field = build_field(self.rig, drawn=self.wardrobe.attachments)
        self.uvs = lambda keep: body_corner_uvs(INTAKE / "makehuman", self.rig, keep)
        self.index = {n: i for i, n in enumerate(self.rig.bone_names)}

    def motion(self, state, motion_filter: bool = True):
        """The production path of render_avatar.py: fill, filter, retarget, collision correction."""
        from signtranslator.avatar_render.collision import apply_correction
        from signtranslator.avatar_render.motion_filter import FILTER_V1, fill_gaps, filter_state
        from signtranslator.avatar_render.retarget import retarget_state
        filled, _ = fill_gaps(state)
        filtered = filter_state(filled, FILTER_V1) if motion_filter else filled
        retargeted = retarget_state(self.rig, self.binding, filtered, allow_inferred=True, face_units=self.face_units)
        return apply_correction(self.rig, self.field, retargeted)

    def hand_points(self, globals_, side: str) -> np.ndarray:
        """(T, 21, 3) MediaPipe-indexed hand points of the posed rig (as retarget.rest_landmarks, on posed globals)."""
        s = side[0]
        head = lambda bone: globals_[:, self.index[bone], :3, 3]                          # noqa: E731
        tip = lambda bone: head(bone) + .2 * globals_[:, self.index[bone], :3, 1]         # noqa: E731
        out = np.zeros((globals_.shape[0], 21, 3))
        out[:, 0] = head(f"wrist.{s}")
        for k in range(5):
            chain = [f"finger{k + 1}-{segment}.{s}" for segment in (1, 2, 3)]
            for j, bone in enumerate(chain):
                out[:, 1 + 4 * k + j] = head(bone)
            out[:, 4 + 4 * k] = tip(chain[-1])
        return out

    def render(self, retargeted, camera: dict, out_dir: Path, blender: Path, times) -> dict:
        from fingerspelling_render import add_selfie_camera, project_selfie
        from render_avatar import pose_and_bundle, read_png, run_blender
        from signtranslator.generation.stream_render import encode_timestamped_video
        out_dir.mkdir(parents=True, exist_ok=False)
        globals_, _, _, _ = pose_and_bundle(
            self.rig, retargeted, self.attachments, out_dir / "bundle.npz",
            deleted_vertices=self.wardrobe.body_deleted_vertices, skin_uvs=self.uvs,
            skin_texture=self.wardrobe.skin_texture, extra=dict(source="render-transfer gate (training clip)"))
        bundle_sha256 = add_selfie_camera(out_dir / "bundle.npz", camera)
        with np.load(out_dir / "bundle.npz", allow_pickle=False) as z:          # what Blender will read, kept as proof
            (out_dir / "camera.json").write_text(str(z["camera.selfie"]))
        run_blender(blender, out_dir / "bundle.npz", out_dir / "frames", camera["width"], out_dir / "blender.log",
                    script=ROOT / "scripts" / "render_avatar_selfie.py")        # the selfie camera, render_avatar.py unchanged
        images = [read_png(out_dir / "frames" / f"frame-{i:06d}.png") for i in range(len(times))]
        encode_timestamped_video(images, np.asarray(times, dtype=np.float64) - float(times[0]), out_dir / "render.mp4",
                                 quality="constant")
        oracle = {}
        for side in ("Left", "Right"):
            px = project_selfie(self.hand_points(globals_, side), camera)
            oracle[side] = np.concatenate([px / np.array([camera["width"], camera["height"]]),
                                           np.zeros(px.shape[:-1] + (1,))], axis=-1).astype(np.float32)
        np.savez_compressed(out_dir / "oracle.npz", left=oracle["Left"], right=oracle["Right"],
                            times=np.asarray(times, dtype=np.float64) - float(times[0]))
        import shutil
        shutil.rmtree(out_dir / "frames")
        (out_dir / "bundle.npz").unlink()
        return dict(frames=len(images), bundle_sha256=bundle_sha256)


def extract(videos, out_dir: Path, workers: int = 3) -> list[Path]:
    from fingerspelling_landmarks_v3 import extract as ex
    return ex(videos, out_dir, workers=workers, rotation="auto", target_fps=30.)


def hol_arrays(path: Path):
    from signtranslator.data_engineering import fingerspelling_features as FF
    z = np.load(path)
    pose, left, right = FF.from_holistic_array(z["holistic"].astype(np.float32))
    w, h = (int(v) for v in z["size"])
    return pose, left, right, w, h, np.asarray(z["times"], dtype=np.float64)


# ---- calibration --------------------------------------------------------------------------------------------------

def framing(pose, left, right, w, h) -> dict:
    """The framing statistics measured on the training clips (nose, face width / width, hand / face)."""
    from signtranslator.data_engineering import fingerspelling_features as FF
    p = np.asarray(pose, dtype=np.float64)
    nose = np.nanmedian(p[:, 0, :2], axis=0)
    fw = np.nanmedian(np.linalg.norm((p[:, 7, :2] - p[:, 8, :2]) * [w, h], axis=1))
    c = FF.canonical_v2(pose, left, right, w, h)
    hand = np.asarray(left if c["slot"] == "left" else right)[c["present"]]
    extra = dict(hand_x=float(np.median(hand[:, :, 0].mean(1))), hand_y=float(np.median(hand[:, :, 1].mean(1))),
                 wrist_x_fw=float(np.median(c["wrist"][c["present"], 0])),
                 wrist_y_fw=float(np.median(c["wrist"][c["present"], 1]))) if len(hand) else \
        dict(hand_x=None, hand_y=None, wrist_x_fw=None, wrist_y_fw=None)
    return dict(**extra, nose_x=float(nose[0]), nose_y=float(nose[1]), face_width_over_width=float(fw / w),
                shoulder_y=float(np.nanmedian((p[:, 11, 1] + p[:, 12, 1]) / 2)),
                hand_over_face=float(c["hand_scale"] / c["face_width"]) if c["present"].any() else None,
                presence=float(c["present"].mean()))


def cmd_calibrate(args) -> int:
    """Two passes on the CALIBRATION clips (never the gate's): render, extract, measure the framing, and move the
    camera (distance from the hand/face ratio given the rig hand's depth in front of the face; field of view from the
    face width; shift from the nose)."""
    from fingerspelling_render import SELFIE_TARGET, selfie_camera
    sel = json.loads(SELECTION_FILE.read_text())
    c, names, _ = corpus(Path(args.split_dir))
    av = Avatar()
    face_centre = np.array([0., 7.55, 0.95])      # first guess (rig head bone + face offset, decimetres)
    face_width, distance = 1.5, 5.3
    passes = []
    work = Path(args.work_dir) / "calibration"
    for k in range(args.passes):
        cam = selfie_camera(face_centre, face_width, distance)
        stats, depth = [], []
        for item in sel["calibration"]:
            e = find(c, names, item)
            rec, pose, left, right = c.shards[e.shard].clip(e.clip)
            times = c.shards[e.shard].times(e.clip)
            state, _ = source_state(rec, pose, left, right, times, item["video_name"])
            motion, _ = av.motion(state)
            from signtranslator.avatar_render.motion_quality import forward_kinematics
            g = forward_kinematics(av.rig, motion.local_rotations)
            for side in ("Left", "Right"):
                hp = av.hand_points(g, side).mean(1)
                raised = hp[:, 1] > face_centre[1] - 3.                         # hand up near the face
                if raised.any():
                    depth.append(float(np.median(hp[raised, 2] - face_centre[2])))
            d = work / f"pass{k}" / item["video_name"].replace("/", "_")
            av.render(motion, cam, d, Path(args.blender), times)
            out = extract([d / "render.mp4"], d / "hol")[0]
            stats.append(framing(*hol_arrays(out)[:5]))
        m = {key: float(np.nanmedian([s[key] for s in stats if s[key] is not None])) for key in stats[0]}
        delta = float(np.median(depth)) if depth else 1.5
        passes.append(dict(camera=cam, measured=m, hand_depth_in_front_of_face=delta))
        log(f"pass {k}: {json.dumps(m)} hand depth {delta:.2f}")
        # update: face width and nose from the measurement, distance from the hand/face ratio
        face_width *= m["face_width_over_width"] / SELFIE_TARGET["face_width_over_width"]
        face_centre[0] += (m["nose_x"] - SELFIE_TARGET["nose_x"]) * cam["width"] / cam["focal_px"] * cam["distance"]
        face_centre[1] -= (m["nose_y"] - SELFIE_TARGET["nose_y"]) * cam["height"] / cam["focal_px"] * cam["distance"]
        if m["hand_over_face"] and delta > 0:
            r0 = m["hand_over_face"] * (distance - delta) / distance          # the ratio without perspective
            if SELFIE_TARGET["hand_over_face"] > r0:
                distance = float(np.clip(delta * SELFIE_TARGET["hand_over_face"] / (SELFIE_TARGET["hand_over_face"] - r0),
                                         delta + 1.0, 12.))
    final = selfie_camera(face_centre, face_width, distance)
    target = json.loads(Path(args.target).read_text()) if args.target else None
    Path(args.out).write_text(json.dumps(dict(camera=final, passes=passes, fsboard_training_framing=target,
                                              calibration_clips=[i["video_name"] for i in sel["calibration"]]),
                                         indent=1, default=float) + "\n")
    log(f"camera: {json.dumps({k: final[k] for k in ('lens_mm', 'hfov_deg', 'distance', 'location_source')})}")
    return 0


def cmd_verify(args) -> int:
    """Render the calibration clips through a given camera and measure the framing (no reading)."""
    sel = json.loads(SELECTION_FILE.read_text())
    cam = json.loads(Path(args.camera).read_text())
    c, names, _ = corpus(Path(args.split_dir))
    av = Avatar()
    stats = []
    for item in sel["calibration"]:
        e = find(c, names, item)
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        times = c.shards[e.shard].times(e.clip)
        state, _ = source_state(rec, pose, left, right, times, item["video_name"])
        motion, _ = av.motion(state)
        d = Path(args.work_dir) / "verify" / item["video_name"].replace("/", "_")
        av.render(motion, cam, d, Path(args.blender), times)
        stats.append(framing(*hol_arrays(extract([d / "render.mp4"], d / "hol")[0])[:5]))
    m = {key: float(np.nanmedian([s[key] for s in stats if s[key] is not None])) for key in stats[0]}
    Path(args.out).write_text(json.dumps(dict(camera=cam, per_clip=stats, median=m), indent=1) + "\n")
    log(json.dumps(m))
    return 0


# ---- render ----------------------------------------------------------------------------------------------------------

MARKER_PREFIX = "training-runs/fingerspelling-l1-v3/render-transfer"


def once_marker(store, key: str, fields: dict, resume: bool = False) -> str:
    """A once-only start marker, written BEFORE any render of a draw (write-once). Returns ``written`` for a new start;
    a marker already there means the draw was started before: refused unless ``resume`` (``resumed``)."""
    from signtranslator.data_engineering.fsboard import put_once
    payload = json.dumps(dict(fields, started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                         sort_keys=True).encode()
    status = put_once(store, key, payload)
    if status == "written":
        return "written"
    if not resume:
        raise SystemExit(f"ALERT {key} exists: this draw was already started (read once; --resume continues it)")
    return "resumed"


def render_marker(store, version: str, resume: bool) -> str:
    """A render-transfer draw is rendered once (future versions; rt-v1 and rt-v2 predate the marker)."""
    key = f"{MARKER_PREFIX}/{version}/render-started.json"
    once_marker(store, key, dict(version=version,
                                 selection_sha256=hashlib.sha256(SELECTION_FILE.read_bytes()).hexdigest()), resume)
    return key


def cmd_render(args) -> int:
    import fingerspelling_l1 as L1
    if args.version not in ("v1", "v2"):                     # every draw after rt-v2 writes its marker first
        render_marker(L1.r2_store(), args.version, args.resume)
    sel = json.loads(SELECTION_FILE.read_text())
    camera = json.loads(CAMERA_FILE.read_text())["camera"]
    c, names, _ = corpus(Path(args.split_dir))
    import render_pool
    work = Path(args.work_dir) / WORK_SUBDIR
    jobs, records = [], []
    for item in sel["gate"][: args.limit or None]:
        d = work / item["video_name"].replace("/", "_")
        if (d / "hol").exists():
            continue
        if d.exists():
            import shutil
            shutil.rmtree(d)
        try:
            e = find(c, names, item)
            rec, pose, left, right = c.shards[e.shard].clip(e.clip)
            times = c.shards[e.shard].times(e.clip)
            state, report = source_state(rec, pose, left, right, times, item["video_name"])
        except Exception as error:                     # counted: the gate needs >= MIN_READ clips
            d.mkdir(parents=True, exist_ok=True)
            (d / "failed.txt").write_text(repr(error))
            log(f"FAILED {item['video_name']}: {error!r}")
            continue
        jobs.append(dict(state=state, camera=camera, out_dir=str(d), blender=str(args.blender), times=times))
        records.append(dict(item=item, state_report=report))
    results = render_pool.run(jobs, args.workers, log=log)
    for job, record, info in zip(jobs, records, results):
        if info.get("ok"):
            (Path(job["out_dir"]) / "record.json").write_text(json.dumps(dict(record, collision=info.get("collision")),
                                                                         default=float) + "\n")
    log(json.dumps(dict(rendered=sum(bool(r.get("ok")) for r in results), failed=sum(not r.get("ok") for r in results),
                        **render_pool.memory_summary(results))))
    return 0


# ---- read and gate ---------------------------------------------------------------------------------------------------

#: Thresholds written and committed BEFORE any read of the gate's renders (reports/fingerspelling_render_transfer_gate.md).
GATE = dict(min_read=180, render_cer_hi=0.25, gap_hi=0.15, max_empty_share=0.05)


def shape_error(src_left, src_right, dst_left, dst_right, w0, h0, w1, h1):
    """Median per-joint distance (hand units) between the canonical spelling-hand shapes of two tracks of the same
    clip, on frames where both have the hand (same clock: the render keeps the source's frames)."""
    from signtranslator.data_engineering import fingerspelling_features as FF
    pose0 = np.full((len(src_left), 25, 3), np.nan, dtype=np.float32)
    pose1 = np.full((len(dst_left), 25, 3), np.nan, dtype=np.float32)
    a = FF.canonical_v2(pose0, src_left, src_right, w0, h0)
    b = FF.canonical_v2(pose1, dst_left, dst_right, w1, h1)
    n = min(len(a["hand"]), len(b["hand"]))
    both = a["present"][:n] & b["present"][:n]
    if both.sum() < 3:
        return None
    ha, hb = a["hand"][:n][both], b["hand"][:n][both]
    if a["mirrored"] != b["mirrored"]:
        hb = hb * np.array([-1., 1.])
    return float(np.median(np.linalg.norm(ha - hb, axis=-1).mean(-1)))


def selfie_scope_check(render_dir: Path, size) -> None:
    """Refuse a render outside v3-R's scope: the extracted frame must be the grading camera's (720 x 1280), and when
    the render kept its camera (every render since rt-v2's read), that camera must be the pinned one up to a variant
    offset."""
    camera = json.loads(CAMERA_FILE.read_text())["camera"]
    if tuple(int(v) for v in size) != (camera["width"], camera["height"]):
        raise SystemExit(f"ALERT {render_dir.name}: frame {tuple(size)} is not the selfie camera's: out of v3-R's scope")
    f = render_dir / "camera.json"
    if f.exists():
        got = json.loads(f.read_text())
        for k in ("kind", "width", "height", "lens_mm", "focal_px"):
            if got.get(k) != camera.get(k):
                raise SystemExit(f"ALERT {render_dir.name}: camera {k} differs from the pinned grading camera")


def paired_bootstrap(clusters, refs, h0, h2, reps=2000, seed=0) -> dict:
    """Corpus CER of the render readings and the paired gap (render - source), percentile intervals resampling
    persons with replacement."""
    from signtranslator.models.fingerspelling_ctc import edit_distance
    by = {}
    for p, r, a, b in zip(clusters, refs, h0, h2):
        x = by.setdefault(p, [0, 0, 0])
        x[0] += edit_distance(r, a)
        x[1] += edit_distance(r, b)
        x[2] += len(r)
    keys = sorted(by)
    arr = np.array([by[k] for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(keys), size=(reps, len(keys)))
    s = arr[draws].sum(1)
    cer2, gap = s[:, 1] / s[:, 2], (s[:, 1] - s[:, 0]) / s[:, 2]
    tot = arr.sum(0)
    return dict(persons=len(keys), cer_source=tot[0] / tot[2], cer_render=tot[1] / tot[2], gap=(tot[1] - tot[0]) / tot[2],
                cer_render_hi=float(np.percentile(cer2, 97.5)), gap_hi=float(np.percentile(gap, 97.5)),
                gap_hi_two_attempts=float(np.percentile(gap, 98.75)))     # info: a Bonferroni level for 2 draws


def cmd_read(args) -> int:
    import torch
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.models import fingerspelling_ctc as M
    sel = json.loads(SELECTION_FILE.read_text())
    c, names, d = corpus(Path(args.split_dir))
    store = L1.r2_store()
    blob = store.get(V3_CHECKPOINT_KEY)
    if hashlib.sha256(blob).hexdigest() != V3_CHECKPOINT_SHA256:
        raise SystemExit("ALERT the v3 checkpoint differs from its pin")
    ck = torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)
    v3 = M.FingerspellingCTC(M.CTCConfig(**ck["config"])).eval()
    v3.load_state_dict(ck["model"])
    v2 = V3.load_v2_checkpoint(store, "cpu")
    rows, failed = [], 0
    for item in sel["gate"]:
        dd = Path(args.work_dir) / WORK_SUBDIR / item["video_name"].replace("/", "_")
        hol = sorted((dd / "hol").glob("*.npz")) if (dd / "hol").exists() else []
        if not hol:
            failed += 1
            continue
        e = find(c, names, item)
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        x0 = c.features(e)
        p2, l2, r2, w2, h2, t2 = hol_arrays(hol[0])
        selfie_scope_check(dd, (w2, h2))
        fps2 = float(1 / np.median(np.diff(t2)))
        x2, _ = FF.features_v2(p2, l2, r2, w2, h2, fps2, times=t2, lowpass_hz=d.get("lowpass_hz"))
        o = np.load(dd / "oracle.npz")
        n = min(len(p2), len(o["left"]))
        x1, _ = FF.features_v2(p2[:n], o["left"][:n], o["right"][:n], w2, h2, fps2, times=t2[:n], lowpass_hz=d.get("lowpass_hz"))
        rows.append(dict(item=item, ref=L1.letters_only(e.prompt), x=(x0, x1, x2),
                         shape_src_render=shape_error(left, right, l2, r2, rec["width"], rec["height"], w2, h2),
                         shape_src_oracle=shape_error(left, right, o["left"], o["right"], rec["width"], rec["height"], w2, h2),
                         presence_render=float(FF.canonical_v2(p2, l2, r2, w2, h2)["present"].mean())))
    out = dict(gate=GATE, clips_selected=len(sel["gate"]), clips_read=len(rows), clips_failed=failed)
    readings = {}
    for tag, m in (("v3", v3), ("v2", v2)):
        hy = [[L1.letters_only(h) for h in V3.read_features(m, [r["x"][k] for r in rows], "cpu")] for k in range(3)]
        readings[tag] = hy
        refs = [r["ref"] for r in rows]
        persons = [r["item"]["person"] for r in rows]
        out[tag] = dict(
            L0_source_cer=M.cer(refs, hy[0]), L1_rig_oracle_cer=M.cer(refs, hy[1]), L2_render_cer=M.cer(refs, hy[2]),
            empty_share=dict(L0=float(np.mean([not h for h in hy[0]])), L1=float(np.mean([not h for h in hy[1]])),
                             L2=float(np.mean([not h for h in hy[2]]))),
            paired_render_vs_source=paired_bootstrap(persons, refs, hy[0], hy[2]),
            paired_oracle_vs_source=paired_bootstrap(persons, refs, hy[0], hy[1]))
    se = [r["shape_src_render"] for r in rows if r["shape_src_render"] is not None]
    so = [r["shape_src_oracle"] for r in rows if r["shape_src_oracle"] is not None]
    out["retargeting"] = dict(
        shape_error_source_vs_render_median=float(np.median(se)) if se else None,
        shape_error_source_vs_rig_oracle_median=float(np.median(so)) if so else None,
        render_presence_median=float(np.median([r["presence_render"] for r in rows])) if rows else None,
        unit="mean per-joint distance between canonical (centroid-centred, centroid-size-scaled) hand shapes")
    pr = out["v3"]["paired_render_vs_source"]
    out["passed"] = dict(read=len(rows) >= GATE["min_read"], render_cer=pr["cer_render_hi"] <= GATE["render_cer_hi"],
                         gap=pr["gap_hi"] <= GATE["gap_hi"], silence=out["v3"]["empty_share"]["L2"] <= GATE["max_empty_share"])
    out["all_passed"] = all(out["passed"].values())
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True, default=float) + "\n")
    log(json.dumps({k: out[k] for k in ("clips_read", "clips_failed", "passed", "all_passed", "retargeting")}, default=float))
    log(json.dumps({t: {k: out[t][k] for k in ("L0_source_cer", "L1_rig_oracle_cer", "L2_render_cer", "empty_share")}
                    for t in ("v3", "v2")}, default=float))
    return 0


def cmd_select(args) -> int:
    c, names, _ = corpus(Path(args.split_dir))
    sel = select(c, names)
    Path(args.out).write_text(json.dumps(sel, indent=1, sort_keys=True) + "\n")
    log(f"gate {len(sel['gate'])}, calibration {len(sel['calibration'])}, persons "
        f"{len({i['person'] for i in sel['gate']})}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name, fn in (("select", cmd_select), ("calibrate", cmd_calibrate), ("verify", cmd_verify), ("render", cmd_render),
                     ("read", cmd_read)):
        c = sub.add_parser(name)
        c.add_argument("--split-dir", required=True)
        c.add_argument("--work-dir")
        c.add_argument("--out")
        c.add_argument("--limit", type=int)
        c.add_argument("--passes", type=int, default=3)
        c.add_argument("--target")
        c.add_argument("--camera")
        c.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
        c.set_defaults(func=fn)
        c.add_argument("--version", choices=sorted(VERSIONS), default="v1")
        c.add_argument("--resume", action="store_true")
        c.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)
    configure(args.version)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
