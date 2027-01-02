"""RC0 candidate v7 (RC0 v6 + forearm-roll-v1) paired no-harm read on render-transfer letters.

    rc0_forearm_v7_read.py code-digest
    rc0_forearm_v7_read.py draw     --work-dir DIR                         (-> reports/rc0_forearm_v7_draw.json; landmarks only)
    rc0_forearm_v7_read.py dev      --split-dir DIR --work-dir DIR --out FILE [--clips 40]   (development persons, quiet)
    rc0_forearm_v7_read.py simulate --dev FILE --out FILE [--sims 2000]     (power on the quiet development read)
    rc0_forearm_v7_read.py run      --declared-sha SHA --work-dir DIR       (the declared read; once)

Rule: ``reports/rc0_forearm_v7_rule.md``. Arms, both RC0's production render path through the pinned phone-selfie grading
camera (``fingerspelling_render_transfer.Avatar``, render_avatar.py's frozen Blender side, the clean extractor):
- ``today``: RC0 v6's avatar (collision correction as shipped);
- ``today_roll``: the same path with ``render_avatar_roll.roll_correction()`` (the correction followed by forearm-roll-v1).

**Quiet rendering.** Every Blender process this script starts holds the machine-wide atomic directory lock
``~/.sign-translator-ops/blender.lock.d`` (``mkdir`` succeeds = held; ``rmdir`` when that one render ends; waits while another
process holds it). While the render runs, the process table is polled; a render during which any other Blender process ran is
discarded and re-rendered (at most ``MAX_CONTENDED`` times; still contended -> the read is INVALID).

**Checks before any letter is read** (any failure -> INVALID): motion invariants (joint positions within 1e-9, world rotations
differ only at lowerarm02, local rotations only at lowerarm02 and wrist, bone directions within 1e-9); bundle invariants (per-frame
posed vertices of every mesh bit-identical on every frame whose pose the fix leaves alone; every non-vertex array bit-identical but
``provenance`` and the production camera's ``camera.centre``/``camera.span``, which the selfie camera replaces); rig oracles equal
within 1e-6 px; rendered frames' decoded pixels identical on every unchanged frame; the forearm-roll record present on every roll render;
the A/A check (``AA_CLIPS`` clips drawn by ``AA_SALT``, both arms rendered a second time: every PNG frame and the bundle
identical to the first render in decoded pixels, video and extraction; a clip the fix leaves alone gives the
same video and extraction in both arms).
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

RULE_FILE = ROOT / "reports" / "rc0_forearm_v7_rule.md"
ALLOCATION_FILE = ROOT / "reports" / "rc0_forearm_v7_allocation.json"
DRAW_FILE = ROOT / "reports" / "rc0_forearm_v7_draw.json"
LIST_FILE = ROOT / "reports" / "fsboard_valtest_v1_list.json"
LIST_SHA256 = "1675d2e6a336370abb2f69e3d4439eb1c356fb9ac94b3da0858115776d26f3f0"
ALLOCATION_SHA256 = None          # pinned in the rule (the committed allocation file's SHA-256 is checked there)
VALTEST_PREFIX = "acquisition/2026-10-17-v1/fsboard-valtest-v1/"
META_KEY = "acquisition/2026-10-17-v1/fsboard-v1/daun_v3/metadata/daun_v3-{split}.json"
PREFIX = "training-runs/rc0-forearm-v7-read"
LOCK_DIR = Path.home() / ".sign-translator-ops" / "blender.lock.d"
BLENDER = "/Applications/Blender.app/Contents/MacOS/Blender"
ARMS = ("today", "today_roll")
SEED = 20261231                                   # crop margins, as every render-transfer read
AA_SALT = "rc0-forearm-v7-aa-v1:"
AA_CLIPS = 5
MAX_CONTENDED = 3
QUIET_S, QUIET_CAP_S = 60., 7200.                # before a re-render: no Blender seen for 60 s (waiting at most 2 h)
#: the draw (fixed before declaration): the persons of the allocation's forearm half; per person the list's clips in rank order
#: (drawn, then the pool), each cut to its annotated span +- ``WINDOW_PAD_S`` (clipped to the video), kept when the spelling
#: hand is present on >= ``MIN_PRESENCE`` of the annotated span's frames; the first ``CLIPS_PER_PERSON`` kept clips per person;
#: a person with fewer than ``MIN_CLIPS`` is dropped; the read runs only with >= ``MIN_PERSONS`` persons.
WINDOW_PAD_S = .3
MIN_PRESENCE = .85
CLIPS_PER_PERSON = 10
MIN_CLIPS = 10
MIN_PERSONS = 12
#: the decision (rule section 3): one-sided 97.5% Student-t bounds on per-person values, every person weighted equally
BOUNDS = dict(alpha=0.025, n1_margin=-0.02, n2_min_crops=20, n2_harm=-0.05, v2_harm_cer=0.02)
#: the code the declared read runs (decision, draw, harness, the fix and its wrapper, the production render path, readers,
#: alignment, features, extractor, camera, configs); pinned by the rule's ``Code digest`` line.
CODE_FILES = (
    "scripts/rc0_forearm_v7_read.py", "scripts/hand_transfer_test.py", "scripts/second_reader_eval.py",
    "scripts/render_avatar_roll.py", "signtranslator/avatar_roll/__init__.py", "signtranslator/avatar_roll/forearm_roll.py",
    "scripts/fingerspelling_render_transfer.py", "scripts/fingerspelling_render.py", "scripts/render_avatar.py",
    "scripts/render_avatar_selfie.py", "reports/fingerspelling_selfie_camera.json", "scripts/avatar_v2_render_transfer.py",
    "signtranslator/generation/fingerspelling.py", "signtranslator/generation/stream_render.py",
    "scripts/fingerspelling_landmarks_v3.py", "scripts/legacy_holistic_v3.py", "scripts/fingerspelling_landmarks.py",
    "scripts/fingerspelling_l1.py", "scripts/fingerspelling_l1_v2.py", "scripts/fingerspelling_l1_v3.py",
    "scripts/fingerspelling_v3r_grade.py", "signtranslator/data_engineering/fingerspelling_v3.py",
    "signtranslator/data_engineering/fingerspelling_features.py", "signtranslator/data_engineering/fsboard.py",
    "signtranslator/models/fingerspelling_ctc.py", "signtranslator/data_engineering/video_landmarks.py",
    "signtranslator/data_engineering/landmark_kinematics.py", "configs/fingerspelling/l1_v3_draft.json",
    "reports/fsboard_valtest_v1_list.json", "reports/rc0_forearm_v7_allocation.json", "reports/rc0_forearm_v7_draw.json",
    "scripts/fsboard_valtest_fetch.py", "configs/rc0/candidate_v7.json", "configs/rc0/candidate_v6.json",
)
#: the renderer versions the read must run with (candidate v7's overlay; the determinism evidence was measured with these)
BLENDER_VERSION = "Blender 5.3.0 | build hash: 02f0899d78e3"
DEV_R2 = "renders/rc0-forearm-v7-dev-2027-01-01/dev_result_full.json"
V7_AVATAR_DIGEST = "6e0caebd794e57f5a23493e76e8da9950e4bdbfd848bc6e11bfd66ca5a0ace4f"
#: RC0 v6's avatar code digest (rc_translate.avatar_code_digest), unchanged by this read
RC0_AVATAR_DIGEST = "5ea19db370026a160479e92528543e839eb7f0bc209c30fe402c85fc5cb6ce64"


class Stop(BaseException):
    """SIGTERM: stops the read (cleanup runs: the render lock is released, subprocess.run kills its Blender child). Never caught
    as a failed render or a read error."""


def _stop(*_):
    raise Stop("SIGTERM")


def log(*parts):
    print(time.strftime("%H:%M:%S", time.gmtime()), *parts, flush=True)


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def code_files(root: Path = ROOT, files=CODE_FILES) -> list[str]:
    """``files`` plus every git-tracked Python file under scripts/ and signtranslator/ (so every transitive import is covered;
    untracked copies, e.g. iCloud duplicates, are not), listed from this checkout."""
    out = subprocess.run(["git", "ls-files", "scripts", "signtranslator"], cwd=ROOT, capture_output=True, text=True, check=True)
    py = {f for f in out.stdout.splitlines() if f.endswith(".py")}
    return sorted(set(files) | py)


def code_digest(root: Path = ROOT, files=CODE_FILES) -> str:
    """SHA-256 over ``code_files`` (path and content, sorted)."""
    h = hashlib.sha256()
    for f in code_files(root, files):
        h.update(f.encode() + b"\0" + (Path(root) / f).read_bytes() + b"\0")
    return h.hexdigest()


# ---- quiet rendering -------------------------------------------------------------------------------------------------

def blender_processes(exclude: set | None = None) -> list[int]:
    """PIDs of running Blender binaries (not the thumbnailer), minus ``exclude``."""
    out = subprocess.run(["ps", "-axo", "pid=,comm="], capture_output=True, text=True).stdout
    pids = []
    for line in out.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[1].endswith("/Blender.app/Contents/MacOS/Blender"):
            pids.append(int(parts[0]))
    return [p for p in pids if p not in (exclude or set())]


@contextlib.contextmanager
def blender_lock(lock_dir: Path = LOCK_DIR, poll: float = 3.0, note=None):
    """The machine-wide render lock: atomic ``mkdir`` (held while it exists); ``rmdir`` on exit. Waits while held."""
    t0, warned = time.time(), 0
    while True:
        try:
            lock_dir.mkdir()
            break
        except FileExistsError:
            waited = time.time() - t0
            if waited > 600 * (warned + 1):
                warned += 1
                log(f"waiting for the Blender lock {lock_dir} ({waited / 60:.0f} min)")
            time.sleep(poll)
    if note is not None:
        note["lock_wait_s"] = round(time.time() - t0, 1)
    try:
        yield
    finally:
        lock_dir.rmdir()


class Watch:
    """Polls the process table while one render runs: records every Blender process that is not this render's."""

    def __init__(self, before: set, poll: float = 1.0):
        self.before, self.poll, self.others, self.stop = set(before), poll, set(), threading.Event()
        self.mine = set()

    def run(self):
        while not self.stop.is_set():
            now = set(blender_processes())
            new = now - self.before - self.mine - self.others
            if new:                                  # a Blender descended from this process is ours; any other is not
                self.mine |= new & _children(os.getpid())
                new -= self.mine
            self.others |= new | (now & self.before)
            self.stop.wait(self.poll)


def _children(pid: int) -> set:
    out = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
    table = [tuple(int(x) for x in line.split()) for line in out.splitlines() if line.strip()]
    kids, frontier = set(), {pid}
    while frontier:
        nxt = {p for p, pp in table if pp in frontier} - kids
        kids |= nxt
        frontier = nxt
    return kids


def bundle_hashes(bundle: Path) -> dict:
    """Per-frame SHA-256 of every ``*.vertices`` array (axis 0 = frame) and the SHA-256 of every other array."""
    out = dict(frames={}, arrays={}, file=sha(bundle.read_bytes()))
    with np.load(bundle, allow_pickle=False) as z:
        for k in sorted(z.files):
            a = np.ascontiguousarray(z[k])
            if k.endswith(".vertices") and a.ndim == 3:
                out["frames"][k] = [sha(a[i].tobytes()) for i in range(a.shape[0])]
            else:
                out["arrays"][k] = sha(a.tobytes() + str(a.dtype).encode() + str(a.shape).encode())
    return out


def _pixels(path: Path) -> bytes:
    from render_avatar import read_png
    a = np.ascontiguousarray(read_png(path))
    return str(a.shape).encode() + a.tobytes()


def quiet_run_blender(original, record: dict):
    """``render_avatar.run_blender`` under the lock, with the process watch; afterwards (frames still on disk) the bundle's and
    every PNG frame's hashes go into ``record``."""
    def run(blender, bundle, frames_dir, resolution, log_path, **kw):
        with blender_lock(note=record):
            before = set(blender_processes())
            record["blender_running_at_start"] = sorted(before)
            watch = Watch(before)
            th = threading.Thread(target=watch.run, daemon=True)
            th.start()
            t = time.time()
            try:
                original(blender, bundle, frames_dir, resolution, log_path, **kw)
            finally:
                watch.stop.set()
                th.join()
            record["blender_seconds"] = round(time.time() - t, 1)
            record["other_blender_pids"] = sorted(watch.others)
        record["bundle"] = bundle_hashes(Path(bundle))
        # the decoded pixels (Blender's PNG files carry a Date text chunk, so file bytes always differ)
        record["png"] = [sha(_pixels(p)) for p in sorted(Path(frames_dir).glob("frame-*.png"))]
    return run


@contextlib.contextmanager
def single_thread_encoder():
    """Within the block, every video stream opened for writing through PyAV gets ``threads=1`` added to its codec options. The
    selfie path's H.264 encode (``stream_render._encode_constant_rate``: libx264 under a VBV rate) is not reproducible with
    x264's default frame threads: the same frames encoded twice decode to different pictures (73 of 78 frames, measured
    2027-01-01). One encoder thread makes it reproducible; every other encoder setting is unchanged, for both arms alike."""
    import av
    real_open = av.open

    class Stream:
        def __init__(self, s):
            object.__setattr__(self, "_s", s)

        def __getattr__(self, k):
            return getattr(self._s, k)

        def __setattr__(self, k, v):
            if k == "options":
                v = dict(v, threads="1")
            setattr(self._s, k, v)

    class Container:
        def __init__(self, c):
            self._c = c

        def __getattr__(self, k):
            return getattr(self._c, k)

        def add_stream(self, *a, **k):
            return Stream(self._c.add_stream(*a, **k))

        def __enter__(self):
            self._c.__enter__()
            return self

        def __exit__(self, *e):
            return self._c.__exit__(*e)

    def open_(*a, **k):
        c = real_open(*a, **k)
        writing = k.get("mode", a[1] if len(a) > 1 else "r") == "w"
        return Container(c) if writing else c
    av.open = open_
    try:
        yield
    finally:
        av.open = real_open


# ---- arms ------------------------------------------------------------------------------------------------------------

def avatar():
    import fingerspelling_render_transfer as T
    return T.Avatar()


def arm_motion(av, state, arm: str):
    """(retargeted motion, collision record) of one arm on RC0's production path."""
    if arm == "today":
        return av.motion(state)
    import render_avatar_roll as RR
    with RR.roll_correction():
        return av.motion(state)


def motion_invariants(av, today, roll) -> dict:
    """The fix moves no joint and turns only lowerarm02 about its own axis (wrist local rotation follows): measured on the
    drawn pose (forward kinematics of the local rotations, as the bundle poses the mesh)."""
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    names = list(av.rig.bone_names)
    g0 = np.asarray(forward_kinematics(av.rig, today.local_rotations), dtype=np.float64)
    g1 = np.asarray(forward_kinematics(av.rig, roll.local_rotations), dtype=np.float64)
    l0, l1 = np.asarray(today.local_rotations), np.asarray(roll.local_rotations)
    pos = float(np.abs(g0[..., :3, 3] - g1[..., :3, 3]).max())
    ydir = float(np.abs(g0[..., :3, 1] - g1[..., :3, 1]).max())
    rot_bones = sorted({names[b] for b in np.flatnonzero(np.abs(g0[..., :3, :3] - g1[..., :3, :3]).max(axis=(0, 2, 3)) > 1e-9)})
    loc_bones = sorted({names[b] for b in np.flatnonzero(np.abs(l0 - l1).reshape(l0.shape[0], l0.shape[1], -1).max(axis=(0, 2)) > 0)})
    changed = np.flatnonzero(np.abs(l0 - l1).reshape(l0.shape[0], -1).max(axis=1) > 0)
    ok = (pos <= 1e-9 and ydir <= 1e-9 and set(rot_bones) <= {"lowerarm02.L", "lowerarm02.R"}
          and set(loc_bones) <= {"lowerarm02.L", "lowerarm02.R", "wrist.L", "wrist.R"})
    return dict(ok=bool(ok), joint_max_diff=pos, bone_direction_max_diff=ydir, world_rotation_bones=rot_bones,
                local_rotation_bones=loc_bones, changed_frames=[int(i) for i in changed], frames=int(l0.shape[0]))


def render_one(av, motion, camera, out_dir: Path, times, blender: str, arm: str, roll_record=None) -> dict:
    """One render through RC0's production selfie path (``Avatar.render``), quietly; then the clean extraction. Writes
    ``render_info.json``."""
    import fingerspelling_render_transfer as T
    import render_avatar as ra
    rec = dict(arm=arm)
    original = ra.run_blender
    ra.run_blender = quiet_run_blender(original, rec)
    try:
        with single_thread_encoder():
            info = av.render(motion, camera, out_dir, Path(blender), times)
    finally:
        ra.run_blender = original
    T.extract([out_dir / "render.mp4"], out_dir / "hol", workers=1)
    hol = sorted((out_dir / "hol").glob("*.npz"))
    rec.update(info, video_sha256=sha((out_dir / "render.mp4").read_bytes()),
               hol_sha256=sha(hol[0].read_bytes()) if hol else None, forearm_roll=roll_record,
               oracle_sha256=sha((out_dir / "oracle.npz").read_bytes()))
    (out_dir / "render_info.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def render_quiet(av, motion, camera, out_dir: Path, times, blender: str, arm: str, roll_record=None) -> dict:
    """``render_one`` until no other Blender process ran during it (at most ``MAX_CONTENDED`` + 1 attempts), with one retry of
    a failed render. Returns the record (``contended`` true if every attempt saw another Blender; ``failed`` on two failures)."""
    failures, attempts = 0, []
    while True:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        try:
            rec = render_one(av, motion, camera, out_dir, times, blender, arm, roll_record)
        except (Exception, SystemExit) as error:                     # noqa: BLE001 - a failed render is recorded
            failures += 1
            attempts.append(dict(failed=repr(error)))
            if failures >= 2:
                return dict(arm=arm, failed=True, attempts=attempts)
            continue
        attempts.append(dict(other_blender_pids=rec["other_blender_pids"], blender_seconds=rec["blender_seconds"]))
        if not rec["other_blender_pids"]:
            rec["attempts"] = attempts
            (out_dir / "render_info.json").write_text(json.dumps(rec, indent=1) + "\n")
            return rec
        if len([a for a in attempts if "other_blender_pids" in a]) > MAX_CONTENDED:
            rec.update(attempts=attempts, contended=True)
            (out_dir / "render_info.json").write_text(json.dumps(rec, indent=1) + "\n")
            return rec
        log(f"{out_dir.name} {arm}: another Blender ran during the render ({rec['other_blender_pids']}); waiting for quiet, then "
            "re-rendering")
        wait_quiet()


def wait_quiet(quiet_s: float = QUIET_S, cap_s: float = QUIET_CAP_S, poll: float = 2.) -> float:
    """Wait until no Blender process has been seen for ``quiet_s`` seconds (at most ``cap_s``); returns the seconds waited."""
    t0 = last = time.time()
    while time.time() - last < quiet_s and time.time() - t0 < cap_s:
        if blender_processes():
            last = time.time()
        time.sleep(poll)
    return time.time() - t0


def pair_checks(inv: dict, r0: dict, r1: dict, d0: Path, d1: Path, width: int, height: int) -> dict:
    """Bundle, PNG and oracle identity of one clip's two arms on the frames the fix leaves alone."""
    changed = set(inv["changed_frames"])
    f0, f1 = r0["bundle"]["frames"], r1["bundle"]["frames"]
    vert_bad = sorted({i for k in set(f0) | set(f1) for i in range(inv["frames"])
                       if i not in changed and (k not in f0 or k not in f1 or len(f0[k]) != inv["frames"]
                                                or len(f1[k]) != inv["frames"] or f0[k][i] != f1[k][i])})
    a0, a1 = r0["bundle"]["arrays"], r1["bundle"]["arrays"]
    free = {"provenance", "camera.centre", "camera.span"}
    array_bad = sorted(k for k in set(a0) | set(a1) if k not in free and a0.get(k) != a1.get(k))
    png_bad = [i for i in range(inv["frames"]) if i not in changed and r0["png"][i] != r1["png"][i]] \
        if len(r0["png"]) == len(r1["png"]) == inv["frames"] else ["frame count"]
    png_changed_differ = sum(r0["png"][i] != r1["png"][i] for i in changed if i < len(r0["png"]) and i < len(r1["png"]))
    with np.load(d0 / "oracle.npz") as z0, np.load(d1 / "oracle.npz") as z1:
        scale = np.array([width, height, 1.])
        odiff = max(float(np.nanmax(np.abs((z0[s] - z1[s]).astype(np.float64) * scale))) for s in ("left", "right"))
    roll_ok = r1.get("forearm_roll") is not None and r1["forearm_roll"].get("version") == "forearm-roll-v1"
    # a clip whose pose the fix leaves alone must give the same video and the same extraction in both arms
    unchanged_same = bool(changed) or (r0.get("video_sha256") == r1.get("video_sha256") and r0.get("hol_sha256") == r1.get("hol_sha256"))
    ok = not vert_bad and not array_bad and not png_bad and odiff <= 1e-6 and roll_ok and unchanged_same
    return dict(ok=bool(ok), unchanged_frames=inv["frames"] - len(changed), changed_frames=len(changed),
                vertex_frames_differing_unchanged=vert_bad[:20], arrays_differing=array_bad,
                png_frames_differing_unchanged=png_bad[:20], png_changed_frames_differing=int(png_changed_differ),
                oracle_max_diff_px=odiff, roll_record=roll_ok, unchanged_clip_video_and_extraction_identical=unchanged_same)


def aa_check(first: dict, second: dict) -> dict:
    same_png = first.get("png") == second.get("png") and bool(first.get("png"))
    same_bundle = first["bundle"]["file"] == second["bundle"]["file"]
    differing = sum(a != b for a, b in zip(first.get("png", []), second.get("png", []))) if not same_png else 0
    video = first.get("video_sha256") is not None and first.get("video_sha256") == second.get("video_sha256")
    hol = first.get("hol_sha256") is not None and first.get("hol_sha256") == second.get("hol_sha256")
    return dict(ok=bool(same_png and same_bundle and video and hol), png_identical=bool(same_png), bundle_identical=bool(same_bundle),
                png_frames_differing=int(differing), frames=len(first.get("png", [])), video_identical=video,
                extraction_identical=hol)


def aa_pick(names: list[str], n: int = AA_CLIPS) -> list[str]:
    return sorted(names, key=lambda v: sha((AA_SALT + v).encode()))[:n]


# ---- reading -------------------------------------------------------------------------------------------------------

def read_clip(v2, item: dict, rec, pose, left, right, times, prompt, dirs: dict, rng, skipped,
              changed: list | None = None) -> tuple[list, dict | None]:
    """(crop rows, full-clip row) of one clip: v2 alignment on the source (CER <= 0.2), every letter cropped at its span with
    margins 3-10 (``rng``), source-window presence >= 0.85, the same window cut from each arm's extraction; the full-clip v2
    CER of each arm's whole render."""
    import fingerspelling_render_transfer as T
    import hand_transfer_test as HTT
    import second_reader_eval as SR
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.data_engineering import fingerspelling_v3 as F3
    x = FF.features_v2(pose, left, right, rec["width"], rec["height"], float(rec["fps"]), times=times, lowpass_hz=12.0)[0]
    a = HTT.align(v2, x, prompt)
    if a is None:
        skipped["unaligned"] += 1
        return [], None
    spans, cer, text = a
    if cer > 0.2:
        skipped["misread"] += 1
        return [], None
    cc = FF.canonical_v2(pose, left, right, rec["width"], rec["height"])
    arrays = {}
    for arm, dd in dirs.items():
        p2, l2, r2, w2, h2, tr = T.hol_arrays(sorted((dd / "hol").glob("*.npz"))[0])
        T.selfie_scope_check(dd, (w2, h2))
        arrays[arm] = (p2, l2, r2, w2, h2, tr)
    full = dict(person=item["person"], clip=item["video_name"], source_cer=float(cer))
    for arm, (p2, l2, r2, w2, h2, tr) in arrays.items():
        fps = float(1 / np.median(np.diff(tr)))
        xr = FF.features_v2(p2, l2, r2, w2, h2, fps, times=tr, lowpass_hz=12.0)[0]
        reading, rc = SR.full_cer(v2, xr, prompt)
        full[f"{arm}_cer"] = rc
    rows = []
    for k in [i for i, ch in enumerate(text) if ch.isalpha()]:
        m_l, m_r = (int(rng.integers(3, 11)) for _ in range(2))
        lo, hi = F3.crop_window(spans, k, k, m_l, m_r)
        t0, t1 = lo / FF.TARGET_FPS, hi / FF.TARGET_FPS
        src = F3.crop_landmarks(pose, left, right, times, float(rec["fps"]), t0, t1)
        if src is None:
            skipped["no_hand"] += 1
            continue
        hand = src[1] if cc["slot"] == "left" else src[2]
        if float(FF.present(np.asarray(hand)).mean()) < 0.85:
            skipped["source_window_presence"] += 1
            continue
        xs = {"source": FF.features_v2(*src[:3], rec["width"], rec["height"], float(rec["fps"]), times=src[3],
                                       lowpass_hz=12.0)[0]}
        for arm, (p2, l2, r2, w2, h2, tr) in arrays.items():
            fps = float(1 / np.median(np.diff(tr)))
            ren = F3.crop_landmarks(p2, l2, r2, tr, fps, t0, t1)
            if ren is None:
                break
            xs[arm] = FF.features_v2(*ren[:3], w2, h2, fps, times=ren[3], lowpass_hz=12.0)[0]
        if len(xs) != 1 + len(arrays):
            skipped["no_render_hand"] += 1
            continue
        ct = np.asarray(times, dtype=np.float64)[list(changed or [])] - float(times[0]) if changed else np.zeros(0)
        touched = bool(((ct >= t0 - 1e-6) & (ct <= t1 + 1e-6)).any())
        rows.append(dict(person=item["person"], letter=text[k], clip=item["video_name"], touched=touched, x=xs))
    return rows, full


def read_rows(store, rows: list) -> None:
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_v3r_grade as G
    v3 = G.load_reader(store)
    v2 = V3.load_v2_checkpoint(store, "cpu")
    for key, model in (("read", v3), ("read_v2", v2)):
        for arm in ("source", *ARMS):
            reads = V3.read_features(model, [r["x"][arm] for r in rows], "cpu")
            for r, rd in zip(rows, reads):
                r.setdefault(key, {})[arm] = L1.letters_only(rd)
    for r in rows:
        r.pop("x")


# ---- decision (pure) -----------------------------------------------------------------------------------------------

def decide(rows: list[dict], full: list[dict], b: dict = BOUNDS) -> dict:
    """N1, N2 and V2 of the rule (section 3). ``rows``: per crop dict(person, letter, read={today, today_roll}); ``full``: per
    clip dict(person, today_cer, today_roll_cer)."""
    import hand_transfer_test as HTT
    persons = sorted({r["person"] for r in rows})
    by = {p: [r for r in rows if r["person"] == p] for p in persons}

    def acc(rs, arm):
        return float(np.mean([r["read"][arm] == r["letter"] for r in rs]))
    gains = [acc(by[p], "today_roll") - acc(by[p], "today") for p in persons]
    n1 = dict(HTT.t_bounds(gains, b["alpha"]), accuracy_today=acc(rows, "today") if rows else None,
              accuracy_today_roll=acc(rows, "today_roll") if rows else None, margin=b["n1_margin"])
    n1["passed"] = n1["lower"] is not None and n1["lower"] >= b["n1_margin"]
    letters, pvals = {}, {}
    for ch in "abcdefghijklmnopqrstuvwxyz":
        mine = [r for r in rows if r["letter"] == ch]
        if len(mine) < b["n2_min_crops"]:
            continue
        per = [acc([r for r in by[p] if r["letter"] == ch], "today_roll") - acc([r for r in by[p] if r["letter"] == ch], "today")
               for p in persons if any(r["letter"] == ch for r in by[p])]
        letters[ch.upper()] = dict(crops=len(mine), **HTT.t_bounds(per, b["alpha"]))
        pvals[ch.upper()] = HTT.harm_p(per, b["n2_harm"])
    rejected = HTT.holm(pvals, b["alpha"])
    for k in letters:
        letters[k].update(harm_p=pvals[k], harm_declared=rejected[k])
    n2 = dict(letters=letters, harm=[k for k, v in rejected.items() if v], passed=not any(rejected.values()),
              family=len([p for p in pvals.values() if p is not None]), harm_bound=b["n2_harm"])
    fp = sorted({r["person"] for r in full})
    complete = bool(full) and all(r.get("today_cer") is not None and r.get("today_roll_cer") is not None for r in full)
    if complete:
        ch2 = [float(np.mean([r["today_roll_cer"] - r["today_cer"] for r in full if r["person"] == p])) for p in fp]
        v2 = dict(HTT.t_bounds(ch2, b["alpha"]), bound=b["v2_harm_cer"], clips=len(full),
                  cer_today=float(np.mean([r["today_cer"] for r in full])),
                  cer_today_roll=float(np.mean([r["today_roll_cer"] for r in full])))
        v2["passed"] = None if v2["upper"] is None else v2["upper"] <= b["v2_harm_cer"]    # non-inferiority; None: INVALID
    else:
        v2 = dict(passed=None, note="missing second-reader (frozen v2 full-clip) readings: the read is INVALID")
    out = dict(persons=len(persons), crops=len(rows), N1=n1, N2=n2, V2=v2)
    out["adopt"] = bool(n1["passed"] and n2["passed"] and v2["passed"] is True)
    touched = [r for r in rows if r.get("touched")]
    if touched:                                      # report-only: the crops whose window holds a frame the fix changes
        tp = sorted({r["person"] for r in touched})
        g = [acc([r for r in touched if r["person"] == p], "today_roll") - acc([r for r in touched if r["person"] == p], "today")
             for p in tp]
        out["N1_touched_report_only"] = dict(HTT.t_bounds(g, b["alpha"]), crops=len(touched),
                                             accuracy_today=acc(touched, "today"), accuracy_today_roll=acc(touched, "today_roll"))
    return out


# ---- power simulation (development, quiet) ---------------------------------------------------------------------------

def simulate(rows: list[dict], full: list[dict], persons: int, clips: int, sims: int = 2000, seed: int = 0,
             shift: float = 0., cer_shift: float = 0., letter: str | None = None, letter_shift: float = 0.) -> dict:
    """Adoption probability of this rule's decision on ``persons`` persons x ``clips`` clips, drawn from the development
    persons (persons with replacement, each person's clips resampled with replacement). True harms, added to the v7 arm:
    ``shift``: a share of v7's correct v3 readings turned wrong (negative) or wrong ones right (positive), crop by crop at
    random, so the mean accuracy moves by ``shift``; ``cer_shift``: added to v7's full-clip v2 CER of every clip;
    ``letter``/``letter_shift``: only crops of that letter, their v7 accuracy moved by ``letter_shift``. Records how often
    each test passes and N2's declared harms."""
    rng = np.random.default_rng(seed)
    clips_of = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        clips_of[r["person"]][r["clip"]].append(r)
    full_of = {(r["person"], r["clip"]): r for r in full}
    people = sorted(clips_of)
    base = _acc(rows)
    lbase = _acc([r for r in rows if r["letter"] == letter]) if letter else None
    tally = collections.Counter()

    def moved(read, truth, amount, b):
        if amount < 0 and read == truth and rng.random() < -amount / max(1e-9, b):
            return "?"
        if amount > 0 and read != truth and rng.random() < amount / max(1e-9, 1 - b):
            return truth
        return read
    for _ in range(sims):
        rs, fs = [], []
        for pi, k in enumerate(rng.integers(0, len(people), persons)):
            p = people[k]
            ids = sorted(clips_of[p])
            tag = f"s{pi}"
            for c in rng.integers(0, len(ids), clips):
                for r in clips_of[p][ids[c]]:
                    read = dict(r["read"])
                    read["today_roll"] = moved(read["today_roll"], r["letter"], shift, base)
                    if letter and r["letter"] == letter:
                        read["today_roll"] = moved(read["today_roll"], r["letter"], letter_shift, lbase)
                    rs.append(dict(r, person=tag, read=read))
                f = full_of.get((p, ids[c]))
                if f is not None:
                    fs.append(dict(f, person=tag, today_roll_cer=f["today_roll_cer"] + cer_shift))
        d = decide(rs, fs)
        tally["adopt"] += d["adopt"]
        for k in ("N1", "N2", "V2"):
            tally[k] += bool(d[k]["passed"])
        for h in d["N2"]["harm"]:
            tally["harm:" + h] += 1
    return dict(sims=sims, persons=persons, clips_per_person=clips, shift=shift, cer_shift=cer_shift, letter=letter,
                letter_shift=letter_shift, dev_persons=len(people), adoption_probability=tally["adopt"] / sims,
                pass_rates={k: tally[k] / sims for k in ("N1", "N2", "V2")},
                n2_harm_rates={k[5:]: v / sims for k, v in sorted(tally.items()) if k.startswith("harm:")})


def _acc(rows) -> float:
    return float(np.mean([r["read"]["today_roll"] == r["letter"] for r in rows])) if rows else 0.


def cmd_simulate(args) -> int:
    raw = Path(args.dev).read_bytes()
    d = json.loads(raw)
    rows, full = d["per_crop"], d["per_clip_full"]
    common = collections.Counter(r["letter"] for r in rows).most_common(1)[0][0]
    out = dict(source=str(args.dev), source_sha256=sha(raw), source_r2=DEV_R2, dev_crops=len(rows), dev_clips=len(full),
               scenarios=[])
    plan = [dict(persons=p, clips=c, shift=sh) for p, c in ((14, 10), (14, 12), (12, 10), (14, 20))
            for sh in (0., -0.01, -0.02, -0.03, -0.04)]
    plan += [dict(persons=p, clips=c) for p, c in ((14, 5), (12, 5))]                              # attrition
    plan += [dict(persons=14, clips=10, cer_shift=x) for x in (0.01, 0.02, 0.03, 0.04)]             # V2 under a real CER harm
    plan += [dict(persons=14, clips=10, letter=common, letter_shift=x) for x in (-0.15, -0.3, -0.5)]  # N2: one letter harmed
    for kw in plan:
        persons, clips = kw.pop("persons"), kw.pop("clips")
        s_ = simulate(rows, full, persons, clips, sims=args.sims, **kw)
        out["scenarios"].append(s_)
        log(json.dumps({k: v for k, v in s_.items() if k not in ("sims", "dev_persons")}))
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    return 0


# ---- FSboard population ----------------------------------------------------------------------------------------------

def verify_valtest(store, names: list[str]) -> dict:
    """The fetched population is the committed list: the MANIFEST names this list and every video; each ``names`` video's size
    and MD5 (the single-part ETag) match the list, and its extraction exists."""
    rows = {r["name"]: r for r in json.loads(LIST_FILE.read_text())["rows"]}
    if sha(LIST_FILE.read_bytes()) != LIST_SHA256:
        raise SystemExit("ALERT the valtest list is not the approved one")
    m = json.loads(store.get(VALTEST_PREFIX + "MANIFEST.json"))
    if m.get("listing", {}).get("sha256") != LIST_SHA256 or set(m.get("files", {})) != set(rows):
        raise SystemExit("ALERT the valtest MANIFEST does not list every video of the committed list")
    bad = []
    for n in names:
        h = store.s3.head_object(Bucket=store.bucket, Key=VALTEST_PREFIX + "video/" + n)
        if int(h["ContentLength"]) != rows[n]["bytes"] or h["ETag"].strip('"') != rows[n]["md5"]:
            bad.append(n)
        store.s3.head_object(Bucket=store.bucket, Key=VALTEST_PREFIX + "holistic-v3/" + n[:-4] + ".npz")
    if bad:
        raise SystemExit(f"ALERT {len(bad)} videos differ from the list: {bad[:5]}")
    return dict(verified=len(names), manifest_written_utc=m.get("written_utc"))


def phrases(store, needed: dict) -> dict:
    """name -> phrase from FSboard's metadata, each checked against the list's phrase SHA-256."""
    out = {}
    for split in ("validation", "test"):
        meta = json.loads(store.get(META_KEY.format(split=split)))
        for e in meta:
            if e["clipFilename"] in needed:
                out[e["clipFilename"]] = e["phrase"]
    for n, r in needed.items():
        if sha(out[n].encode()) != r["phrase_sha256"]:
            raise SystemExit(f"ALERT {n}: the phrase differs from the committed list")
    return out


def window(row: dict, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(frames of the render window: annotated span +- WINDOW_PAD_S, in video time; frames of the annotated span)."""
    s0, s1 = (t - row["clip_s"][0] for t in row["span_s"])
    t = np.asarray(times, dtype=np.float64)
    return (np.flatnonzero((t >= s0 - WINDOW_PAD_S) & (t <= s1 + WINDOW_PAD_S)),
            np.flatnonzero((t >= s0) & (t <= s1)))


def fsboard_clip(store, row: dict):
    """(rec, pose, left, right, times (from 0), span presence) of one clip cut to its window, from our extraction."""
    from signtranslator.data_engineering import fingerspelling_features as FF
    z = np.load(io.BytesIO(store.get(VALTEST_PREFIX + "holistic-v3/" + row["name"][:-4] + ".npz")))
    pose, left, right = FF.from_holistic_array(z["holistic"].astype(np.float32))
    w, h = (int(v) for v in z["size"])
    times = np.asarray(z["times"], dtype=np.float64)
    keep, span = window(row, times)
    if len(span) < 2 or len(keep) < 2:
        return None
    hand = left if FF.dominant_slot_v2(np.asarray(left)[span], np.asarray(right)[span]) == "left" else right
    presence = float(FF.present(np.asarray(hand)[span]).mean())
    t = times[keep] - times[keep[0]]
    fps = float(1 / np.median(np.diff(t)))
    rec = dict(width=w, height=h, fps=fps, video_name=row["name"])
    return rec, np.asarray(pose)[keep], np.asarray(left)[keep], np.asarray(right)[keep], t, presence


def draw(store) -> dict:
    """The draw (landmark presence only, no reader), forearm half only."""
    alloc = json.loads(ALLOCATION_FILE.read_text())
    half = {a["signer"] for a in alloc["forearm_v7"]}
    reserved = {a["signer"] for a in alloc["reserved_avatar_v3"]}
    assert not half & reserved and len(half) == 15
    rows = [r for r in json.loads(LIST_FILE.read_text())["rows"] if r["signer"] in half]
    verify_valtest(store, [r["name"] for r in rows])
    by = collections.defaultdict(list)
    for r in rows:
        by[r["signer"]].append(r)
    kept, checked = {}, {}
    for signer in sorted(by):
        order = sorted(by[signer], key=lambda r: (r["role"] != "draw", r["rank"]))
        kept[signer], checked[signer] = [], []
        for r in order:
            if len(kept[signer]) >= CLIPS_PER_PERSON:
                break
            c = fsboard_clip(store, r)
            pres = None if c is None else c[-1]
            checked[signer].append(dict(name=r["name"], role=r["role"], rank=r["rank"], presence=pres))
            if pres is not None and pres >= MIN_PRESENCE:
                kept[signer].append(dict(name=r["name"], video_name=r["name"], person=f"fsboard:{signer}", split=r["split"],
                                         role=r["role"], rank=r["rank"], frames=int(len(c[4])), seconds=float(c[4][-1])))
    persons = [s for s in sorted(kept) if len(kept[s]) >= MIN_CLIPS]
    clips = [c for s in persons for c in kept[s]]
    return dict(kind="rc0-forearm-v7-draw", allocation_sha256=sha(ALLOCATION_FILE.read_bytes()), list_sha256=LIST_SHA256,
                rule=dict(window_pad_s=WINDOW_PAD_S, min_presence=MIN_PRESENCE, clips_per_person=CLIPS_PER_PERSON,
                          min_clips=MIN_CLIPS, min_persons=MIN_PERSONS, order="drawn clips in rank order, then the pool"),
                persons=len(persons), dropped=[s for s in sorted(kept) if s not in persons], runs=len(persons) >= MIN_PERSONS,
                per_person={s: len(kept[s]) for s in sorted(kept)}, checked=checked, clips=clips,
                frames=int(sum(c["frames"] for c in clips)), aa_clips=aa_pick([c["video_name"] for c in clips]))


def cmd_draw(args) -> int:
    import fingerspelling_l1 as L1
    out = draw(L1.r2_store())
    DRAW_FILE.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("clips", "checked")}))
    return 0


# ---- one read (development or declared) --------------------------------------------------------------------------------

def render_and_check(items: list, load, work: Path, blender: str, aa: list[str], progress=None) -> dict:
    """Render both arms of every item quietly (arm order alternating clip by clip), then the A/A renders; check everything.
    ``load(item)`` -> (rec, pose, left, right, times, prompt). Returns per-clip records and the check summary."""
    import fingerspelling_render_transfer as T
    camera = json.loads(T.CAMERA_FILE.read_text())["camera"]
    av = avatar()
    clips, failures = {}, []
    t0 = time.time()
    for n, item in enumerate(items):
        v = item["video_name"]
        try:
            rec, pose, left, right, times, prompt = load(item)
            state, _ = T.source_state(rec, pose, left, right, times, v)
            m0, c0 = arm_motion(av, state, "today")
            m1, c1 = arm_motion(av, state, "today_roll")
            inv = motion_invariants(av, m0, m1)
        except Exception as error:                                     # noqa: BLE001 - recorded; the read is INVALID
            failures.append(v)
            clips[v] = dict(item=item, error=repr(error), motion=dict(ok=False, changed_frames=[], frames=0), _recs={})
            continue
        order = ARMS if n % 2 == 0 else ARMS[::-1]
        recs = {}
        for arm in order:
            d = work / arm / v.replace("/", "_")
            recs[arm] = render_quiet(av, m0 if arm == "today" else m1, camera, d, times, blender, arm,
                                     roll_record=c1.get("forearm_roll") if arm == "today_roll" else None)
        entry = dict(item=item, motion=inv, renders={a: {k: recs[a].get(k) for k in ("failed", "contended", "attempts",
                                                                                      "blender_seconds", "lock_wait_s",
                                                                                      "video_sha256", "hol_sha256")}
                                                      for a in ARMS})
        if any(recs[a].get("failed") or recs[a].get("contended") for a in ARMS):
            failures.append(v)
        else:
            entry["pair"] = pair_checks(inv, recs["today"], recs["today_roll"], work / "today" / v.replace("/", "_"),
                                        work / "today_roll" / v.replace("/", "_"), camera["width"], camera["height"])
        entry["_recs"] = recs
        clips[v] = entry
        if progress:
            progress(n + 1, len(items), time.time() - t0)
    aa_out = {}
    for v in aa:
        if v in failures:
            aa_out[f"{v}"] = dict(ok=False, failed=True, note="its first render failed")
            continue
        item = clips[v]["item"]
        rec, pose, left, right, times, prompt = load(item)
        state, _ = T.source_state(rec, pose, left, right, times, v)
        for arm in ARMS:
            m, c = arm_motion(av, state, arm)
            d = work / "aa" / arm / v.replace("/", "_")
            r2 = render_quiet(av, m, camera, d, times, blender, arm, roll_record=c.get("forearm_roll"))
            first = clips[v]["_recs"][arm]
            aa_out[f"{arm}:{v}"] = dict(ok=False, failed=True) if r2.get("failed") or r2.get("contended") or first.get("failed") \
                else aa_check(first, r2)
    for e in clips.values():
        e.pop("_recs")
    checks = dict(
        motion_ok=all(e["motion"]["ok"] for e in clips.values()),
        aa_ok=bool(aa_out) and all(a["ok"] for a in aa_out.values()),
        failed_or_contended=failures,
        clips_changed=sum(bool(e["motion"]["changed_frames"]) for e in clips.values()),
        frames_changed=sum(len(e["motion"]["changed_frames"]) for e in clips.values()),
        frames=sum(e["motion"]["frames"] for e in clips.values()))
    checks["pairs_ok"] = all(e.get("pair", {}).get("ok", False) for k, e in clips.items() if k not in failures)
    return dict(clips=clips, aa=aa_out, checks=checks)


def read_all(store, items: list, load, work: Path, failures: list, changed: dict | None = None) -> tuple[list, list, dict]:
    import fingerspelling_l1_v3 as V3
    v2 = V3.load_v2_checkpoint(store, "cpu")
    rng = np.random.default_rng(SEED)
    rows, full, skipped, errors = [], [], collections.Counter(), []
    for item in items:
        v = item["video_name"]
        rec, pose, left, right, times, prompt = load(item)
        if v in failures:
            skipped["render_failed"] += 1
            continue
        dirs = {arm: work / arm / v.replace("/", "_") for arm in ARMS}
        try:
            r, f = read_clip(v2, item, rec, pose, left, right, times, prompt, dirs, rng, skipped, (changed or {}).get(v))
        except (Exception, SystemExit) as error:                        # noqa: BLE001 - recorded; the read is INVALID
            skipped["read_error"] += 1
            errors.append(dict(clip=v, error=repr(error)))
            continue
        rows += r
        if f is not None:
            full.append(f)
    read_rows(store, rows)
    return rows, full, dict(skipped, read_errors=errors) if errors else dict(skipped)


def summary(rows, full) -> dict:
    import avatar_v2_render_transfer as V2H
    ok = lambda r, a: float(r["read"][a] == r["letter"])              # noqa: E731
    return dict(accuracy={a: V2H.person_bootstrap(rows, lambda r, a=a: ok(r, a)) for a in ("source", *ARMS)},
                roll_minus_today=V2H.person_bootstrap(rows, lambda r: ok(r, "today_roll") - ok(r, "today")),
                touched_crops=sum(bool(r.get("touched")) for r in rows),
                reads_differing=dict(v3=sum(r["read"]["today_roll"] != r["read"]["today"] for r in rows),
                                     v2_crops=sum(r["read_v2"]["today_roll"] != r["read_v2"]["today"] for r in rows),
                                     crops=len(rows)),
                v2_crop_accuracy={a: float(np.mean([r["read_v2"][a] == r["letter"] for r in rows])) for a in ("source", *ARMS)}
                if rows else None,
                confusions={a: collections.Counter(f"{r['letter'].upper()}->{r['read'][a].upper() or '-'}" for r in rows
                                                   if r["read"][a] != r["letter"]).most_common(20) for a in ARMS},
                differing_crops=[dict(person=r["person"], clip=r["clip"], letter=r["letter"], today=r["read"]["today"],
                                      today_roll=r["read"]["today_roll"]) for r in rows
                                 if r["read"]["today_roll"] != r["read"]["today"]])


def cmd_dev(args) -> int:
    """The quiet development read on rt-v2 gate clips 1..--clips (development persons; for the power simulation and the
    quiet-rendering evidence; never an adoption read)."""
    import fingerspelling_l1 as L1
    import fingerspelling_render_transfer as T
    import avatar_v3_render_transfer as AV3
    store = L1.r2_store()
    T.configure("v2")
    c, names, _ = T.corpus(Path(args.split_dir))
    sel = json.loads(T.SELECTION_FILE.read_text())["gate"][: args.clips]
    src, items = {}, []
    for e, video, rec, pose, left, right, times, _ in AV3.sources_for(T, c, names, sel):
        src[video] = (rec, pose, left, right, times, e.prompt)
        items.append(dict(video_name=video, person=e.signer))
    load = lambda item: src[item["video_name"]]                       # noqa: E731
    work = Path(args.work_dir)
    aa = aa_pick([i["video_name"] for i in items])
    res = render_and_check(items, load, work, args.blender, aa,
                           progress=lambda k, n, s: log(f"dev clips {k}/{n} ({s / 60:.1f} min)"))
    rows, full, skipped = read_all(store, items, load, work, res["checks"]["failed_or_contended"],
                                   {v: e["motion"]["changed_frames"] for v, e in res["clips"].items()})
    out = dict(development=True, clips=len(items), persons=len({r["person"] for r in rows}), checks=res["checks"], aa=res["aa"],
               skipped=skipped, decision_dev=decide(rows, full), per_clip=res["clips"], per_crop=rows, per_clip_full=full,
               **summary(rows, full))
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(dict(checks=res["checks"], aa_ok=res["checks"]["aa_ok"], crops=len(rows),
                          roll_minus_today=out["roll_minus_today"], decision=dict(
                              adopt=out["decision_dev"]["adopt"], N1=out["decision_dev"]["N1"], V2=out["decision_dev"]["V2"])),
                     default=float))
    return 0


DEMO_PREFIX = "renders/rc0-demo-v6-2027-01-01/"


def cmd_demo_invariants(args) -> int:
    """The mechanical invariants on RC0 v6's ten stored demo states (production path, no render): the fix moves no joint, turns
    only lowerarm02 (wrist local rotation follows); the count of frames it changes."""
    import tempfile
    import fingerspelling_l1 as L1
    from signtranslator.pose.multichannel import MultichannelMotion
    store = L1.r2_store()
    av = avatar()
    out = {}
    for k in range(1, 11):
        key = f"{DEMO_PREFIX}v1-{k:02d}/candidate-v6/avatar.state.npz"
        raw = store.get(key)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.npz"
            path.write_bytes(raw)
            state = MultichannelMotion.load(path, expected_sha256=sha(raw))
        m0, _ = arm_motion(av, state, "today")
        m1, c1 = arm_motion(av, state, "today_roll")
        inv = motion_invariants(av, m0, m1)
        out[f"v1-{k:02d}"] = dict(state_sha256=sha(raw), ok=inv["ok"], frames=inv["frames"], changed_frames=len(inv["changed_frames"]),
                                  joint_max_diff=inv["joint_max_diff"], bone_direction_max_diff=inv["bone_direction_max_diff"],
                                  world_rotation_bones=inv["world_rotation_bones"], local_rotation_bones=inv["local_rotation_bones"],
                                  roll=c1.get("forearm_roll", {}).get("sides"))
        log(k, json.dumps({q: out[f"v1-{k:02d}"][q] for q in ("ok", "frames", "changed_frames", "joint_max_diff")}))
    summary_ = dict(states=len(out), all_ok=all(v["ok"] for v in out.values()),
                    frames=sum(v["frames"] for v in out.values()), changed=sum(v["changed_frames"] for v in out.values()),
                    joint_max_diff=max(v["joint_max_diff"] for v in out.values()),
                    bone_direction_max_diff=max(v["bone_direction_max_diff"] for v in out.values()), per_state=out)
    Path(args.out).write_text(json.dumps(summary_, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in summary_.items() if k != "per_state"}, default=float))
    return 0


def declared_rule(declared_sha: str, path: Path = RULE_FILE) -> str:
    """Refuse unless the rule is declared, is the file with ``declared_sha``, and pins this code, allocation and draw."""
    import re
    raw = Path(path).read_bytes()
    if sha(raw) != declared_sha:
        raise SystemExit("ALERT the rule's SHA-256 differs from --declared-sha")
    text = raw.decode()
    head = raw[:4000].decode(errors="ignore")
    if "draft" in head.lower() or not re.search(r"^Declared \d{4}-\d\d-\d\d \d\d:\d\d UTC", head, re.M):
        raise SystemExit("ALERT the rule is not declared (no Declared line in its first 4,000 bytes, or the word draft)")
    for label, want in (("Code digest", code_digest()), ("Draw SHA-256", sha(DRAW_FILE.read_bytes())),
                        ("Allocation SHA-256", sha(ALLOCATION_FILE.read_bytes()))):
        m = re.search(label + r":\s*`([0-9a-f]{64})`", text)
        if not m or m.group(1) != want:
            raise SystemExit(f"ALERT the rule does not pin this {label.lower()}")
    import rc_translate
    import render_avatar as ra
    if rc_translate.avatar_code_digest() != RC0_AVATAR_DIGEST:
        raise SystemExit("ALERT RC0's avatar code digest changed")
    if rc_translate.avatar_v7_code_digest() != V7_AVATAR_DIGEST or \
            json.loads((ROOT / "configs/rc0/candidate_v7.json").read_text())["avatar"]["code_digest"] != V7_AVATAR_DIGEST:
        raise SystemExit("ALERT candidate v7's renderer digest is not the pinned one")
    if ra.blender_version(Path(BLENDER)) != BLENDER_VERSION:
        raise SystemExit(f"ALERT Blender is not {BLENDER_VERSION}")
    if not json.loads(DRAW_FILE.read_text()).get("runs"):
        raise SystemExit("ALERT the draw left fewer than the minimum persons: the read does not run")
    return text


def versions() -> dict:
    """The libraries a render, its encode and its extraction ran with."""
    import platform
    import av
    import mediapipe
    import torch
    import render_avatar as ra
    return dict(blender=ra.blender_version(Path(BLENDER)), python=platform.python_version(), numpy=np.__version__,
                torch=torch.__version__, pyav=av.__version__, ffmpeg={k: list(v) for k, v in av.library_versions.items()},
                mediapipe=mediapipe.__version__, macos=platform.mac_ver()[0], machine=platform.machine())


def git_clean() -> bool:
    out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True)
    return out.returncode == 0 and not out.stdout.strip()


def cmd_run(args) -> int:
    """The declared read: once."""
    import fingerspelling_l1 as L1
    import fingerspelling_render_transfer as T
    declared_rule(args.declared_sha)
    if not git_clean():
        raise SystemExit("ALERT the tree is dirty: the declared read runs only on the committed code")
    store = L1.r2_store()
    d = json.loads(DRAW_FILE.read_text())
    items = d["clips"]
    verify_valtest(store, [i["name"] for i in items])
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    if store.exists(f"{PREFIX}/result.json") or store.exists(f"{PREFIX}/verdict.json"):
        raise SystemExit("ALERT a result of this read is stored: it is read once and never re-run")
    fields = dict(rule_sha256=args.declared_sha, code_digest=code_digest(), commit=commit, draw_sha256=sha(DRAW_FILE.read_bytes()),
                  blender_processes_at_start=blender_processes(), versions=versions())
    status = T.once_marker(store, f"{PREFIX}/started.json", fields, resume=args.resume)
    if status == "resumed":                          # an interrupted run (no result stored): every render is redone
        from signtranslator.data_engineering.fsboard import put_once
        n = 1
        while put_once(store, f"{PREFIX}/resumed-{n}.json", json.dumps(dict(fields, reason=args.resume_reason,
                       utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), sort_keys=True).encode()) != "written":
            n += 1
    rows_by_name = {r["name"]: r for r in json.loads(LIST_FILE.read_text())["rows"]}
    texts = phrases(store, {i["name"]: rows_by_name[i["name"]] for i in items})
    cache = {}

    def load(item):
        if item["name"] not in cache:
            c = fsboard_clip(store, rows_by_name[item["name"]])
            cache[item["name"]] = (*c[:5], texts[item["name"]])
        return cache[item["name"]]
    work = Path(args.work_dir)
    res = render_and_check(items, load, work, BLENDER, d["aa_clips"],
                           progress=lambda k, n, s: log(f"clips {k}/{n} ({s / 60:.1f} min)"))
    ck = res["checks"]
    void = []
    if ck["failed_or_contended"]:
        void.append(f"renders failed twice or contended: {ck['failed_or_contended'][:5]}")
    if not ck["motion_ok"]:
        void.append("motion invariants failed")
    if not ck["pairs_ok"]:
        void.append("bundle/PNG/oracle/roll-record invariants failed")
    if not ck["aa_ok"]:
        void.append("A/A reproducibility failed")
    result = dict(kind="rc0-forearm-v7-read-result", rule_sha256=args.declared_sha, code_digest=code_digest(), commit=commit,
                  versions=versions(), v7_avatar_digest=V7_AVATAR_DIGEST, rc0_avatar_digest=RC0_AVATAR_DIGEST,
                  draw_sha256=sha(DRAW_FILE.read_bytes()), checks=ck, aa=res["aa"], per_clip=res["clips"],
                  utc_renders_done=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if not void:                                    # letters are read only when every check before reading passed
        rows, full, skipped = read_all(store, items, load, work, [], {v: e["motion"]["changed_frames"] for v, e in res["clips"].items()})
        dec = decide(rows, full)
        persons = dec["persons"]
        if dec["V2"]["passed"] is None:
            void.append("missing second-reader readings")
        if skipped.get("read_error"):
            void.append(f"{skipped['read_error']} clip(s) could not be read: {skipped.get('read_errors', [])[:3]}")
        if persons < MIN_PERSONS:
            void.append(f"only {persons} persons with crops (< {MIN_PERSONS})")
        result.update(decision=dec, skipped=skipped, per_crop=rows, per_clip_full=full, **summary(rows, full))
    result["void"] = bool(void)
    result["void_reasons"] = void
    result["verdict"] = "INVALID" if void else ("ADOPT" if result["decision"]["adopt"] else "NOT ADOPTED")
    result["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    blob = json.dumps(result, indent=1, sort_keys=True, default=float).encode()
    L1.put_or_fail(store, f"{PREFIX}/result.json", blob)
    verdict = dict(kind="rc0-forearm-v7-read-verdict", rule_sha256=args.declared_sha, code_digest=code_digest(), commit=commit,
                   result_sha256=sha(blob), verdict=result["verdict"], void=result["void"], void_reasons=void,
                   adopt=bool(result.get("decision", {}).get("adopt")) and not void,
                   n1_touched_report_only=None if void else result["decision"].get("N1_touched_report_only"),
                   conditions=None if void else {k: {q: result["decision"][k].get(q) for q in
                                                     ("mean", "lower", "upper", "passed", "harm", "family", "margin", "bound")
                                                     if q in result["decision"][k]} for k in ("N1", "N2", "V2")},
                   candidate="rc0-candidate-v7", v7_avatar_digest=V7_AVATAR_DIGEST, utc=result["utc"])
    vblob = json.dumps(verdict, indent=1, sort_keys=True, default=float).encode()
    L1.put_or_fail(store, f"{PREFIX}/verdict.json", vblob)
    (ROOT / "reports" / "rc0_forearm_v7_result.json").write_bytes(blob + b"\n")
    (ROOT / "reports" / "rc0_forearm_v7_verdict.json").write_bytes(vblob + b"\n")
    print(json.dumps(dict(verdict=verdict["verdict"], void_reasons=void, verdict_sha256=sha(vblob),
                          conditions=verdict["conditions"]), default=float))
    return 0


def main(argv=None) -> int:
    import signal
    # SIGTERM runs the cleanup (the render lock is released, subprocess.run kills its Blender child)
    signal.signal(signal.SIGTERM, _stop)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("code-digest")
    c.set_defaults(func=lambda a: print(code_digest()) or 0)
    c = sub.add_parser("draw")
    c.set_defaults(func=cmd_draw)
    c = sub.add_parser("dev")
    c.add_argument("--split-dir", required=True)
    c.add_argument("--work-dir", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--clips", type=int, default=40)
    c.add_argument("--blender", default=BLENDER)
    c.set_defaults(func=cmd_dev)
    c = sub.add_parser("demo-invariants")
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_demo_invariants)
    c = sub.add_parser("simulate")
    c.add_argument("--dev", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--sims", type=int, default=2000)
    c.set_defaults(func=cmd_simulate)
    c = sub.add_parser("run")                        # renders with BLENDER only: the binary whose version is checked
    c.add_argument("--declared-sha", required=True)
    c.add_argument("--work-dir", required=True)
    c.add_argument("--resume", action="store_true",
                   help="continue an interrupted read (only while no result is stored; every render is redone; recorded)")
    c.add_argument("--resume-reason", default="")
    c.set_defaults(func=cmd_run)
    args = p.parse_args(argv)
    try:
        return args.func(args)
    except Stop:
        log("stopped (SIGTERM)")
        return 143


if __name__ == "__main__":
    raise SystemExit(main())
