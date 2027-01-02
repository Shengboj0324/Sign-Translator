"""Avatar v3q handshape no-harm read against RC0 as it renders today (candidate v7), on render-transfer letters.

    avatar_v3q_read.py code-digest
    avatar_v3q_read.py arm-keys                                           (the render keys the rule pins)
    avatar_v3q_read.py dev      --split-dir DIR --work-dir DIR --out FILE [--clips 40]   (development persons, quiet)
    avatar_v3q_read.py simulate --dev FILE --out FILE [--sims 1000]       (power)
    avatar_v3q_read.py run      --declared-sha SHA --work-dir DIR         (the declared read; once)

Rule: ``reports/avatar_v3q_rule.md``. Arms, both through the pinned phone-selfie grading camera's intrinsics and the clean
extractor, rendered by the development harness ``avatar_v3_render_transfer.py`` exactly as the development reads did:
- ``rc0``: RC0 as it renders today, candidate v7 (RC0 v6's production path, ``fingerspelling_render_transfer.Avatar``,
  with ``render_avatar_roll.roll_correction()``: the collision correction followed by forearm-roll-v1; the harness arm
  ``today_roll``); the pinned selfie camera;
- ``v3q``: avatar v3 with skin pivots, no hand fit, fixed thumb base and the ``mp13`` hand proportions (the harness arm
  ``v3q``); the v3-placed selfie camera (``reports/avatar_v3_selfie_camera.json``, same intrinsics).

**Quiet, reproducible rendering** (as ``rc0_forearm_v7_read.py``): every Blender process holds the machine-wide lock
``~/.sign-translator-ops/blender.lock.d`` (mkdir = held, rmdir = released); the process table is polled while it runs and a
render during which any other Blender ran is discarded and redone after a quiet minute (at most ``MAX_CONTENDED`` times);
the H.264 encode runs with one encoder thread (``single_thread_encoder``) in both arms. The A/A check re-renders
``AA_CLIPS`` clips in both arms after all renders: decoded pixels of every frame, the bundle's arrays, the video and the
extraction must be identical.

Nothing here reads a reserved FSboard person except ``run``, which refuses unless the rule is declared and pins this code.
"""
from __future__ import annotations

import argparse
import collections
from fractions import Fraction
import hashlib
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

import rc0_forearm_v7_read as F7                                   # noqa: E402  (lock, watch, encoder, population)

RULE_FILE = ROOT / "reports" / "avatar_v3q_rule.md"
ALLOCATION_FILE = F7.ALLOCATION_FILE
LIST_FILE = F7.LIST_FILE
PREFIX = "training-runs/avatar-v3q-read"
BLENDER = F7.BLENDER
BLENDER_VERSION = F7.BLENDER_VERSION
ARMS = ("rc0", "v3q")
HARNESS_ARM = {"rc0": "today_roll", "v3q": "v3q"}
SEED = 20261231                                   # crop margins, as every render-transfer read
AA_SALT = "avatar-v3q-aa-v1:"
AA_CLIPS = 5
MAX_CONTENDED = 3
#: the draw (made inside ``run``, after declaration; the reserved half only): per person the list's clips in rank order
#: (drawn, then the pool), each cut to its annotated span +- WINDOW_PAD_S, kept when the spelling hand is present on
#: >= MIN_PRESENCE of the annotated span's frames; the first CLIPS_PER_PERSON kept clips per person; a person with fewer
#: than MIN_CLIPS kept clips is dropped; the read runs only with >= MIN_PERSONS persons (else: DOES NOT RUN, nothing read).
WINDOW_PAD_S = .3
MIN_PRESENCE = .85
CLIPS_PER_PERSON = 20
MIN_CLIPS = 10
MIN_PERSONS = 12
#: the decision (rule section 3). T1 and V2 one-sided 97.5% Student t on per-person values; T3a the Holm per-letter harm
#: test of the hand-transfer rule; T3b the per-letter large-drop guard (pooled crops of a letter with >= t3b_min_crops).
BOUNDS = dict(alpha=0.025, t1_margin=-0.02, t3a_min_crops=20, t3a_harm=-0.05, t3b_min_crops=30, t3b_drop=-0.15,
              v2_harm_cer=0.02)
#: A/A tolerance on decoded PNG pixels (v3's EEVEE render differs from itself by 1 level on 1 pixel in a few frames,
#: development 2027-01-02; RC0's is exact): a frame may differ on at most AA_MAX_PIXELS pixels by at most AA_MAX_LEVELS
#: levels. The video, the extraction and the bundle's arrays must be identical regardless.
AA_MAX_PIXELS = 100
AA_MAX_LEVELS = 2
#: report-only (the draft's T2): the named F064 merges, intended -> read
MERGES = (("s", "a"), ("e", "n"), ("m", "n"), ("o", "n"), ("d", "l"), ("y", "i"), ("i", "y"))
T2_REPORT_FACTOR = -0.35                         # the draft's bound, reported (upper <= -0.35 x rc0's mean merge rate)
#: RC0 v6's avatar code digest (unchanged by this read) and candidate v7's renderer digest (the rc0 arm)
RC0_AVATAR_DIGEST = F7.RC0_AVATAR_DIGEST
V7_AVATAR_DIGEST = F7.V7_AVATAR_DIGEST
CODE_FILES = tuple(sorted(set(F7.CODE_FILES) - {"reports/rc0_forearm_v7_draw.json"}) + [
    "scripts/avatar_v3q_read.py", "scripts/avatar_v3_render_transfer.py", "scripts/render_avatar_v3.py",
    "scripts/avatar_v3_power.py", "reports/avatar_v3_selfie_camera.json", "reports/avatar_v2_hand_rig.json",
    "reports/avatar_v3_build.json"])
DEV_R2 = "renders/avatar-v3q-dev-2027-01-02/files/dev_result_full.json"      # store_local_files.py adds files/
FOREARM_RESULT = ROOT / "reports" / "rc0_forearm_v7_result.json"

log = F7.log
sha = F7.sha


def code_digest(root: Path = ROOT) -> str:
    """SHA-256 over CODE_FILES plus every tracked Python file under scripts/ and signtranslator/ (path and content)."""
    return F7.code_digest(root, CODE_FILES)


def asset_digest(arm: str) -> dict:
    """The render inputs that are neither code nor the v3 scene/exports. rc0: every git-tracked file of RC0's MakeHuman
    intake (meshes, rigs, textures, wardrobe). v3q: every PNG of the avatar package, which the v3 scene references by
    file path at render time (``avatar_v3_scene._index_images``; the textures are not packed into the .blend)."""
    if arm == "rc0":
        from render_avatar import INTAKE
        rel = str(INTAKE.relative_to(ROOT))
        out = subprocess.run(["git", "ls-files", "-z", rel], cwd=ROOT, capture_output=True, text=True, check=True)
        files = sorted(f for f in out.stdout.split("\0") if f)
        paths = [(f, ROOT / f) for f in files]
    else:
        from signtranslator.avatar_v3.assets import PACKAGE_DIR
        paths = sorted((str(p.relative_to(PACKAGE_DIR)), p) for p in PACKAGE_DIR.rglob("*")
                       if p.is_file() and p.suffix.lower() == ".png")
    h = hashlib.sha256()
    for rel, p in paths:
        h.update(rel.encode() + b"\0" + hashlib.sha256(p.read_bytes()).digest())
    return dict(files=len(paths), sha256=h.hexdigest())


def arm_keys() -> dict:
    """Per arm: ``arm_key``, the SHA-256 over the harness's ``arm_code`` (every file the arm's render depends on; for v3q
    also the Blender scene and the rig exports outside the repository) and ``asset_digest`` (RC0's MakeHuman intake; the
    v3 package's textures); ``arm_code_sha256`` alone (as the development read recorded it); for v3q the rig identity."""
    import avatar_v3_render_transfer as H
    out = {}
    for arm, h in HARNESS_ARM.items():
        code = H.arm_code(h)
        assets = asset_digest(arm)
        out[arm] = dict(harness_arm=h, arm_code_sha256=sha(json.dumps(code, sort_keys=True).encode()), assets=assets,
                        arm_key=sha(json.dumps(dict(code=code, assets=assets), sort_keys=True).encode()),
                        scene_sha256=code.get("scene"), exports={k: v for k, v in code.items() if k.startswith("export/")})
    from signtranslator.avatar_v3.rig import rig_identity
    out["v3q"]["rig_identity"] = rig_identity(H._avatar("v3q").rig)
    cams = H.cameras()
    for arm, h in HARNESS_ARM.items():
        out[arm]["camera_sha256"] = sha(json.dumps({k: v for k, v in cams[h].items() if k != "placement"},
                                                   sort_keys=True).encode())
    return out


# ---- rendering -------------------------------------------------------------------------------------------------------

def quiet_blender(original, record: dict, keep_dir: Path | None = None):
    """Wrap a ``run_blender`` (``render_avatar``'s or ``render_avatar_v3``'s: both take (blender, bundle, frames_dir, ...))
    with the lock and the process watch; afterwards the bundle's and every PNG frame's decoded-pixel hashes go into
    ``record`` (the renderers delete both afterwards). ``keep_dir``: the PNG frames are also copied there (A/A clips, for
    measuring any pixel difference)."""
    def run(*a, **kw):
        bundle, frames_dir = Path(a[1]), Path(a[2])
        with F7.blender_lock(note=record):
            before = set(F7.blender_processes())
            record["blender_running_at_start"] = sorted(before)
            watch = F7.Watch(before)
            th = threading.Thread(target=watch.run, daemon=True)
            th.start()
            t = time.time()
            try:
                out = original(*a, **kw)
            finally:
                watch.stop.set()
                th.join()
            record["blender_seconds"] = round(time.time() - t, 1)
            record["other_blender_pids"] = sorted(watch.others)
        record["bundle"] = F7.bundle_hashes(bundle)
        record["png"] = [sha(F7._pixels(p)) for p in sorted(frames_dir.glob("frame-*.png"))]
        if keep_dir is not None:
            shutil.copytree(frames_dir, keep_dir)
        return out
    return run


def render_one(arm: str, motion, out_dir: Path, times, blender: str, keep_frames: bool = False) -> dict:
    """One render of ``arm`` through the harness avatar, quietly, one encoder thread; then the clean extraction and the
    parity oracle (``oracle_tip.npz``, report-only). Writes ``render_info.json``."""
    import avatar_v3_render_transfer as H
    import fingerspelling_render_transfer as T
    import render_avatar as ra
    import render_avatar_v3 as rv
    h = HARNESS_ARM.get(arm, arm)
    av, camera = H._avatar(h), H.cameras()[h]
    rec = dict(arm=arm, harness_arm=h)
    originals = ra.run_blender, rv.run_blender
    keep = out_dir / "frames_kept" if keep_frames else None
    ra.run_blender, rv.run_blender = quiet_blender(originals[0], rec, keep), quiet_blender(originals[1], rec, keep)
    try:
        with F7.single_thread_encoder():
            info = av.render(motion, camera, out_dir, Path(blender), times)
    finally:
        ra.run_blender, rv.run_blender = originals
    T.extract([out_dir / "render.mp4"], out_dir / "hol", workers=1)
    if not (out_dir / H.ORACLE_FILES["mesh"]).exists():          # RC0's renderer writes only the bone02 oracle
        g = H.arm_globals(h, av, motion)
        H.write_oracle(out_dir / H.ORACLE_FILES["mesh"], lambda side: H.arm_oracle_points(h, av, g, side, "mesh"),
                       camera, times)
    hol = sorted((out_dir / "hol").glob("*.npz"))
    rec.update(info, video_sha256=sha((out_dir / "render.mp4").read_bytes()),
               hol_sha256=sha(hol[0].read_bytes()) if hol else None, frames_expected=len(times))
    (out_dir / "render_info.json").write_text(json.dumps(rec, indent=1) + "\n")
    return rec


def render_quiet(arm: str, motion, out_dir: Path, times, blender: str, keep_frames: bool = False) -> dict:
    """``render_one`` until no other Blender ran during it (at most MAX_CONTENDED + 1 attempts), one retry of a failed
    render. Returns the record (``contended`` true if every attempt saw another Blender; ``failed`` on two failures)."""
    failures, attempts = 0, []
    while True:
        if out_dir.exists():
            shutil.rmtree(out_dir)
        try:
            rec = render_one(arm, motion, out_dir, times, blender, keep_frames)
        except (Exception, SystemExit) as error:                     # noqa: BLE001 - a failed render is recorded
            failures += 1
            attempts.append(dict(failed=repr(error)))
            log(f"{out_dir.name} {arm}: render failed ({error!r})")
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
        log(f"{out_dir.name} {arm}: another Blender ran during the render ({rec['other_blender_pids']}); waiting for "
            "quiet, then re-rendering")
        F7.wait_quiet()


def render_checks(rec: dict) -> dict:
    """One render's own checks: every frame rendered and encoded, the extraction present."""
    n = rec.get("frames_expected")
    ok = (not rec.get("failed") and not rec.get("contended") and len(rec.get("png", [])) == n
          and rec.get("frames") == n and rec.get("hol_sha256") is not None)
    return dict(ok=bool(ok), frames=n, png=len(rec.get("png", [])))


def pixel_diff(a: Path, b: Path) -> dict:
    """Decoded-pixel differences between two kept frame folders: frames compared, frames differing, the most pixels
    differing in one frame, the largest channel difference."""
    from render_avatar import read_png
    fa, fb = sorted(a.glob("frame-*.png")), sorted(b.glob("frame-*.png"))
    if not fa or [f.name for f in fa] != [f.name for f in fb]:
        return dict(frames=len(fa), comparable=False)
    differing, worst_pixels, worst_levels = [], 0, 0
    for x, y in zip(fa, fb):
        d = np.abs(read_png(x).astype(np.int16) - read_png(y).astype(np.int16)).max(-1)
        if d.any():
            differing.append(x.name)
            worst_pixels, worst_levels = max(worst_pixels, int((d > 0).sum())), max(worst_levels, int(d.max()))
    return dict(frames=len(fa), comparable=True, frames_differing=differing, max_pixels=worst_pixels, max_levels=worst_levels)


def aa_check(first: dict, second: dict, pixels: dict | None = None) -> dict:
    """A/A: the bundle's arrays (per-frame vertices and every other array; not the file, whose zip entries carry the
    write time), the video and the extraction identical; the decoded pixels of every frame identical, or (``pixels``,
    measured on the kept frames) within AA_MAX_PIXELS pixels and AA_MAX_LEVELS levels per frame."""
    same_png = bool(first.get("png")) and first.get("png") == second.get("png")
    within = same_png or bool(pixels and pixels.get("comparable") and pixels["max_pixels"] <= AA_MAX_PIXELS
                              and pixels["max_levels"] <= AA_MAX_LEVELS)
    b0, b1 = first.get("bundle", {}), second.get("bundle", {})
    same_bundle = bool(b0) and b0.get("frames") == b1.get("frames") and b0.get("arrays") == b1.get("arrays")
    differing = sum(a != b for a, b in zip(first.get("png", []), second.get("png", []))) if not same_png else 0
    video = first.get("video_sha256") is not None and first.get("video_sha256") == second.get("video_sha256")
    hol = first.get("hol_sha256") is not None and first.get("hol_sha256") == second.get("hol_sha256")
    return dict(ok=bool(within and same_bundle and video and hol), png_identical=bool(same_png),
                png_within_tolerance=bool(within), pixels=pixels, bundle_identical=bool(same_bundle),
                png_frames_differing=int(differing), frames=len(first.get("png", [])), video_identical=video,
                extraction_identical=hol)


def aa_pick(names: list[str], n: int = AA_CLIPS) -> list[str]:
    return sorted(names, key=lambda v: sha((AA_SALT + v).encode()))[:n]


def clip_dir(work: Path, arm: str, v: str) -> Path:
    """One render's directory (``/`` and ``:`` replaced: the scratch drive is exFAT, which refuses ``:``)."""
    return work / arm / v.replace("/", "_").replace(":", "_")


def render_and_check(items: list, load, work: Path, blender: str, aa: list[str], progress=None) -> dict:
    """Render both arms of every item quietly (arm order alternating clip by clip), then the A/A renders.
    ``load(item)`` -> (rec, pose, left, right, times, prompt)."""
    import avatar_v3_render_transfer as H
    import fingerspelling_render_transfer as T
    clips, failures = {}, []
    t0 = time.time()

    def motions(item):
        rec, pose, left, right, times, prompt = load(item)
        state, _ = T.source_state(rec, pose, left, right, times, item["video_name"])
        return {arm: H._avatar(HARNESS_ARM[arm]).motion(state)[0] for arm in ARMS}, times, H.state_sha(state)
    for n, item in enumerate(items):
        v = item["video_name"]
        try:
            ms, times, ssha = motions(item)
        except Exception as error:                                     # noqa: BLE001 - recorded; the read is INVALID
            failures.append(v)
            clips[v] = dict(item=item, error=repr(error), _recs={})
            continue
        recs = {}
        for arm in (ARMS if n % 2 == 0 else ARMS[::-1]):
            recs[arm] = render_quiet(arm, ms[arm], clip_dir(work, arm, v), times, blender, keep_frames=v in aa)
        checks = {a: render_checks(recs[a]) for a in ARMS}
        if not all(c["ok"] for c in checks.values()):
            failures.append(v)
        clips[v] = dict(item=item, state_sha256=ssha, checks=checks, _recs=recs,
                        renders={a: {k: recs[a].get(k) for k in ("failed", "contended", "attempts", "blender_seconds",
                                                                 "lock_wait_s", "video_sha256", "hol_sha256")}
                                 for a in ARMS})
        if progress:
            progress(n + 1, len(items), time.time() - t0)
    aa_out = {}
    for v in aa:
        if v in failures:
            aa_out[v] = dict(ok=False, failed=True, note="its first render failed")
            continue
        ms, times, _ = motions(clips[v]["item"])
        for arm in ARMS:
            r2 = render_quiet(arm, ms[arm], clip_dir(work / "aa", arm, v), times, blender, keep_frames=True)
            first = clips[v]["_recs"][arm]
            if r2.get("failed") or r2.get("contended"):
                aa_out[f"{arm}:{v}"] = dict(ok=False, failed=True)
                continue
            pix = None if first.get("png") == r2.get("png") else pixel_diff(
                clip_dir(work, arm, v) / "frames_kept", clip_dir(work / "aa", arm, v) / "frames_kept")
            aa_out[f"{arm}:{v}"] = aa_check(first, r2, pix)
    for e in clips.values():
        e.pop("_recs")
    checks = dict(renders_ok=not failures, failed_or_contended=failures,
                  aa_ok=bool(aa_out) and all(a["ok"] for a in aa_out.values()), clips=len(items))
    return dict(clips=clips, aa=aa_out, checks=checks)


# ---- reading ---------------------------------------------------------------------------------------------------------

def read_clip(v2, item: dict, rec, pose, left, right, times, prompt, work: Path, rng, skipped) -> tuple[list, dict | None]:
    """(crop rows, full-clip row) of one clip: v2 alignment on the source (CER <= 0.2); every letter cropped at its span
    with margins 3-10 (``rng``), kept when the source window's spelling hand is present on >= 0.85 of frames; the same
    window cut from each arm's extraction and from each arm's parity oracle (report-only); the full-clip v2 CER of each
    arm's whole render."""
    import avatar_v3_render_transfer as H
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
    for arm in ARMS:
        dd = clip_dir(work, arm, item["video_name"])
        p2, l2, r2, w2, h2, tr = T.hol_arrays(sorted((dd / "hol").glob("*.npz"))[0])
        T.selfie_scope_check(dd, (w2, h2))
        arrays[arm] = (p2, l2, r2, w2, h2, tr)
        arrays[f"{arm}_oracle"] = H.oracle_arrays(dd, p2, l2, r2, w2, h2, tr, H.ORACLE_FILES["mesh"])
    full = dict(person=item["person"], clip=item["video_name"], source_cer=float(cer))
    for arm in ARMS:
        p2, l2, r2, w2, h2, tr = arrays[arm]
        fps = float(1 / np.median(np.diff(tr)))
        xr = FF.features_v2(p2, l2, r2, w2, h2, fps, times=tr, lowpass_hz=12.0)[0]
        _, full[f"{arm}_cer"] = SR.full_cer(v2, xr, prompt)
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
        for key, (p2, l2, r2, w2, h2, tr) in arrays.items():
            fps = float(1 / np.median(np.diff(tr)))
            ren = F3.crop_landmarks(p2, l2, r2, tr, fps, t0, t1)
            if ren is None:
                break
            xs[key] = FF.features_v2(*ren[:3], w2, h2, fps, times=ren[3], lowpass_hz=12.0)[0]
        if len(xs) != 1 + len(arrays):
            skipped["no_render_hand"] += 1
            continue
        rows.append(dict(person=item["person"], letter=text[k], clip=item["video_name"], x=xs))
    return rows, full


READ_KEYS = ("source", *ARMS, *(f"{a}_oracle" for a in ARMS))


def read_rows(store, rows: list) -> None:
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_v3r_grade as G
    v3 = G.load_reader(store)
    v2 = V3.load_v2_checkpoint(store, "cpu")
    for key, model in (("read", v3), ("read_v2", v2)):
        for k in READ_KEYS:
            reads = V3.read_features(model, [r["x"][k] for r in rows], "cpu")
            for r, rd in zip(rows, reads):
                r.setdefault(key, {})[k] = L1.letters_only(rd)
    for r in rows:
        r.pop("x")


def read_all(store, items: list, load, work: Path, failures: list) -> tuple[list, list, dict]:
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
        try:
            r, f = read_clip(v2, item, rec, pose, left, right, times, prompt, work, rng, skipped)
        except (Exception, SystemExit) as error:                        # noqa: BLE001 - recorded; the read is INVALID
            skipped["read_error"] += 1
            errors.append(dict(clip=v, error=repr(error)))
            continue
        rows += r
        if f is not None:
            full.append(f)
    read_rows(store, rows)
    return rows, full, dict(skipped, read_errors=errors) if errors else dict(skipped)


# ---- decision (pure) -------------------------------------------------------------------------------------------------

def _acc(rs, arm, key="read") -> float:
    return float(np.mean([r[key][arm] == r["letter"] for r in rs]))


def decide(rows: list[dict], full: list[dict], b: dict = BOUNDS) -> dict:
    """T1, T3 (T3a and T3b) and V2 of the rule (section 3); T2 and the rest report-only. ``rows``: per crop
    dict(person, letter, read={rc0, v3q, ...}); ``full``: per clip dict(person, rc0_cer, v3q_cer)."""
    import hand_transfer_test as HTT
    persons = sorted({r["person"] for r in rows})
    by = {p: [r for r in rows if r["person"] == p] for p in persons}
    gains = [_acc(by[p], "v3q") - _acc(by[p], "rc0") for p in persons]
    t1 = dict(HTT.t_bounds(gains, b["alpha"]), margin=b["t1_margin"],
              accuracy_rc0=_acc(rows, "rc0") if rows else None, accuracy_v3q=_acc(rows, "v3q") if rows else None)
    t1["passed"] = t1["lower"] is not None and t1["lower"] >= b["t1_margin"]
    letters, pvals, drops = {}, {}, []
    for ch in "abcdefghijklmnopqrstuvwxyz":
        mine = [r for r in rows if r["letter"] == ch]
        if not mine:
            continue
        right = {a: sum(r["read"][a] == r["letter"] for r in mine) for a in ARMS}
        pooled = (right["v3q"] - right["rc0"]) / len(mine)
        e = dict(crops=len(mine), persons=len({r["person"] for r in mine}), rc0=_acc(mine, "rc0"),
                 v3q=_acc(mine, "v3q"), pooled_change=pooled)
        if len(mine) >= b["t3a_min_crops"]:
            per = [_acc([r for r in by[p] if r["letter"] == ch], "v3q") - _acc([r for r in by[p] if r["letter"] == ch], "rc0")
                   for p in persons if any(r["letter"] == ch for r in by[p])]
            e.update(HTT.t_bounds(per, b["alpha"]))
            pvals[ch.upper()] = HTT.harm_p(per, b["t3a_harm"])
        if len(mine) >= b["t3b_min_crops"]:
            e["t3b_tested"] = True
            # exact: compare whole counts with the bound as a fraction (a difference of float means can miss -0.15)
            if right["v3q"] - right["rc0"] <= Fraction(str(b["t3b_drop"])) * len(mine):
                drops.append(ch.upper())
        letters[ch.upper()] = e
    rejected = HTT.holm(pvals, b["alpha"])
    for k, p in pvals.items():
        letters[k].update(harm_p=p, harm_declared=rejected[k])
    t3a = dict(harm=[k for k, v in rejected.items() if v], family=len([p for p in pvals.values() if p is not None]),
               harm_bound=b["t3a_harm"], min_crops=b["t3a_min_crops"])
    t3a["passed"] = not t3a["harm"]
    t3b = dict(dropped=drops, tested=sum(bool(e.get("t3b_tested")) for e in letters.values()), drop_bound=b["t3b_drop"],
               min_crops=b["t3b_min_crops"])
    t3b["passed"] = not drops
    t3 = dict(T3a=t3a, T3b=t3b, letters=letters, passed=t3a["passed"] and t3b["passed"])
    fp = sorted({r["person"] for r in full})
    complete = bool(full) and all(r.get("rc0_cer") is not None and r.get("v3q_cer") is not None for r in full)
    if complete:
        ch2 = [float(np.mean([r["v3q_cer"] - r["rc0_cer"] for r in full if r["person"] == p])) for p in fp]
        v2 = dict(HTT.t_bounds(ch2, b["alpha"]), bound=b["v2_harm_cer"], clips=len(full),
                  cer_rc0=float(np.mean([r["rc0_cer"] for r in full])), cer_v3q=float(np.mean([r["v3q_cer"] for r in full])))
        v2["passed"] = None if v2["upper"] is None else v2["upper"] <= b["v2_harm_cer"]
    else:
        v2 = dict(passed=None, note="missing second-reader (frozen v2 full-clip) readings: the read is INVALID")
    out = dict(persons=len(persons), crops=len(rows), T1=t1, T3=t3, V2=v2)
    out["adopt"] = bool(t1["passed"] and t3["passed"] and v2["passed"] is True)
    out["T2_report_only"] = merges_report(rows, by, persons, b)
    return out


def merges_report(rows, by, persons, b=BOUNDS) -> dict:
    """The draft's T2, report-only: per-person rate of the named merges among crops of their intended letters."""
    import hand_transfer_test as HTT
    named = {i for i, _ in MERGES}

    def rate(rs, arm):
        rs = [r for r in rs if r["letter"] in named]
        return float(np.mean([(r["letter"], r["read"][arm]) in MERGES for r in rs])) if rs else None
    pairs = [(rate(by[p], "rc0"), rate(by[p], "v3q")) for p in persons]
    pairs = [(a, c) for a, c in pairs if a is not None]
    if not pairs:
        return dict(persons=0)
    t = HTT.t_bounds([c - a for a, c in pairs], b["alpha"])
    mean_rc0 = float(np.mean([a for a, _ in pairs]))
    counts = {f"{i.upper()}->{o.upper()}": dict(rc0=sum(r["letter"] == i and r["read"]["rc0"] == o for r in rows),
                                                 v3q=sum(r["letter"] == i and r["read"]["v3q"] == o for r in rows))
              for i, o in MERGES}
    return dict(t, rate_rc0=mean_rc0, rate_v3q=float(np.mean([c for _, c in pairs])), persons=len(pairs),
                draft_bound=T2_REPORT_FACTOR * mean_rc0,
                draft_would_pass=t["upper"] is not None and t["upper"] <= T2_REPORT_FACTOR * mean_rc0, counts=counts)


def summary(rows, full) -> dict:
    import avatar_v2_render_transfer as V2H
    ok = lambda r, a: float(r["read"][a] == r["letter"])              # noqa: E731
    keys = [k for k in READ_KEYS if rows and k in rows[0]["read"]]
    out = dict(accuracy={a: V2H.person_bootstrap(rows, lambda r, a=a: ok(r, a)) for a in keys},
               v3q_minus_rc0=V2H.person_bootstrap(rows, lambda r: ok(r, "v3q") - ok(r, "rc0")),
               reads_differing=dict(v3=sum(r["read"]["v3q"] != r["read"]["rc0"] for r in rows), crops=len(rows)),
               v2_crop_accuracy={a: float(np.mean([r["read_v2"][a] == r["letter"] for r in rows])) for a in keys}
               if rows else None,
               confusions={a: collections.Counter(f"{r['letter'].upper()}->{r['read'][a].upper() or '-'}" for r in rows
                                                  if r["read"][a] != r["letter"]).most_common(25) for a in keys},
               per_letter={ch.upper(): dict(n=sum(r["letter"] == ch for r in rows),
                                            **{a: float(np.mean([r["read"][a] == ch for r in rows if r["letter"] == ch]))
                                               for a in keys})
                           for ch in "abcdefghijklmnopqrstuvwxyz" if any(r["letter"] == ch for r in rows)},
               precision_report_only={ch.upper(): {a: _precision(rows, ch, a) for a in ARMS} for ch in "anliomesdy"})
    if rows and "rc0_oracle" in rows[0]["read"]:
        out["gap_oracle_minus_render"] = {a: V2H.person_bootstrap(rows, lambda r, a=a: ok(r, f"{a}_oracle") - ok(r, a))
                                          for a in ARMS}
    return out


def _precision(rows, ch, arm):
    said = [r for r in rows if r["read"][arm] == ch]
    return dict(read_as=len(said), precision=float(np.mean([r["letter"] == ch for r in said])) if said else None)


# ---- power simulation --------------------------------------------------------------------------------------------------

def discordance(rows: list[dict], prior: float = 10.) -> dict:
    """Per letter (and pooled, key None): the share of development crops read right by exactly one arm, shrunk to the
    pooled share with ``prior`` pseudo-crops."""
    def share(rs):
        return sum((r["read"]["rc0"] == r["letter"]) != (r["read"]["v3q"] == r["letter"]) for r in rs), len(rs)
    k, n = share(rows)
    pooled = k / max(n, 1)
    out = {None: pooled}
    for ch in {r["letter"] for r in rows}:
        k, n = share([r for r in rows if r["letter"] == ch])
        out[ch] = (k + prior * pooled) / (n + prior)
    return out


def letter_shifts(rows: list[dict], prior: float = 10.) -> dict:
    """Per letter: the development accuracy change v3q - rc0, shrunk to the pooled change with ``prior`` pseudo-crops
    (the observed-effect scenario)."""
    pooled = _acc(rows, "v3q") - _acc(rows, "rc0")
    out = {}
    for ch in {r["letter"] for r in rows}:
        rs = [r for r in rows if r["letter"] == ch]
        out[ch] = (len(rs) * (_acc(rs, "v3q") - _acc(rs, "rc0")) + prior * pooled) / (len(rs) + prior)
    return out


def simulate_fsboard(base: list[dict], disc: dict, persons: int, clips: int, sims: int, seed: int = 0,
                     shifts: dict | None = None, shift: float = 0., letter: str | None = None, letter_shift: float = 0.,
                     cer_deltas=None, cer_shift: float = 0., person_sd: float = 0., v2_person_sd: float = 0.,
                     b: dict = BOUNDS) -> dict:
    """Adoption rates on FSboard-shaped data. Persons are drawn with replacement from the forearm half's persons (their
    real crops, letters and real RC0 v7 readings on FSboard); each person's clips are resampled with replacement to
    ``clips``. Per crop the null is exchangeable: the other arm's correctness equals RC0's except with the letter's
    development discordance ``disc``, and the two arms' labels are swapped with probability 1/2 (so each person's
    expected change is 0 and person effects are shared by both arms). Effects are then added to v3q: ``shifts`` (letter
    -> accuracy change, the observed-effect scenario), ``shift`` (every letter) and ``letter_shift`` on ``letter``, by
    turning v3q's right reads wrong (or wrong reads right) at random at the rate that moves the letter's base accuracy
    by that amount (the rate is taken against the letter's accuracy after the swap, which pulls it towards 1/2 by half
    the discordance). ``person_sd``: a per-person random change of v3q's accuracy (every letter), N(0, person_sd): the
    person-to-person spread of the arm difference beyond crop sampling. ``cer_deltas``: per-clip full-clip CER changes
    resampled per clip (V2), plus ``cer_shift`` and a per-person N(0, ``v2_person_sd``)."""
    rng = np.random.default_rng(seed)
    clips_of = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in base:
        clips_of[r["person"]][r["clip"]].append(r)
    people = sorted(clips_of)
    lacc = {}
    for ch in {r["letter"] for r in base}:
        a, dd = _acc([r for r in base if r["letter"] == ch], "rc0"), disc.get(ch, disc[None])
        lacc[ch] = a + dd * (1 - 2 * a) / 2                          # both arms' expected accuracy after the swap
    tally = collections.Counter()

    def moved(right, ch, delta):
        a = lacc[ch]
        if delta < 0 and right and rng.random() < -delta / max(a, 1e-9):
            return False
        if delta > 0 and not right and rng.random() < delta / max(1 - a, 1e-9):
            return True
        return right
    for _ in range(sims):
        rs, fs = [], []
        for pi, k in enumerate(rng.integers(0, len(people), persons)):
            ids = sorted(clips_of[people[k]])
            u = float(rng.normal(0, person_sd)) if person_sd else 0.
            v = float(rng.normal(0, v2_person_sd)) if v2_person_sd else 0.
            for ci, c in enumerate(rng.integers(0, len(ids), clips)):
                clip = f"s{pi}c{ci}"
                for r in clips_of[people[k]][ids[c]]:
                    ch = r["letter"]
                    c0 = r["read"]["rc0"] == ch
                    c1 = (not c0) if rng.random() < disc.get(ch, disc[None]) else c0
                    if rng.random() < .5:
                        c0, c1 = c1, c0
                    delta = (shifts or {}).get(ch, 0.) + shift + (letter_shift if ch == letter else 0.) + u
                    c1 = moved(c1, ch, delta)
                    rs.append(dict(person=f"s{pi}", letter=ch, clip=clip,
                                   read=dict(rc0=ch if c0 else "?", v3q=ch if c1 else "?")))
                dc = float(cer_deltas[rng.integers(len(cer_deltas))]) if cer_deltas else 0.
                fs.append(dict(person=f"s{pi}", clip=clip, rc0_cer=0., v3q_cer=dc + cer_shift + v))
        d = decide(rs, fs, b)
        tally["adopt"] += d["adopt"]
        tally["T1"] += bool(d["T1"]["passed"])
        tally["T3"] += bool(d["T3"]["passed"])
        tally["T3a"] += bool(d["T3"]["T3a"]["passed"])
        tally["T3b"] += bool(d["T3"]["T3b"]["passed"])
        tally["V2"] += bool(d["V2"]["passed"])
        for h in set(d["T3"]["T3a"]["harm"]) | set(d["T3"]["T3b"]["dropped"]):
            tally["fail:" + h] += 1
        if letter:
            tally["letter_crops"] += d["T3"]["letters"].get(letter.upper(), {}).get("crops", 0)
    return dict(sims=sims, persons=persons, clips_per_person=clips, shift=shift, letter=letter, letter_shift=letter_shift,
                cer_shift=cer_shift, person_sd=person_sd, v2_person_sd=v2_person_sd,
                letter_accuracy_after_swap=lacc.get(letter) if letter else None, adoption_probability=tally["adopt"] / sims,
                pass_rates={k: tally[k] / sims for k in ("T1", "T3", "T3a", "T3b", "V2")},
                letter_fail_rates={k[5:]: v / sims for k, v in sorted(tally.items()) if k.startswith("fail:")},
                mean_letter_crops=tally["letter_crops"] / sims if letter else None)


def cmd_simulate(args) -> int:
    raw = Path(args.dev).read_bytes()
    dev = json.loads(raw)["per_crop"]
    fr_raw = FOREARM_RESULT.read_bytes()
    base = [dict(person=r["person"], clip=r["clip"], letter=r["letter"], read=dict(rc0=r["read"]["today_roll"]))
            for r in json.loads(fr_raw)["per_crop"]]
    full = json.loads(raw)["per_clip_full"]
    dcer = [f["v3q_cer"] - f["rc0_cer"] for f in full if f.get("v3q_cer") is not None]
    centred = [x - float(np.mean(dcer)) for x in dcer]
    cer = dict(clips=len(dcer), mean=float(np.mean(dcer)), median=float(np.median(dcer)), sd=float(np.std(dcer, ddof=1)))
    disc, obs = discordance(dev), letter_shifts(dev)
    out = dict(dev=str(args.dev), dev_sha256=sha(raw), dev_r2=DEV_R2, base=str(FOREARM_RESULT.relative_to(ROOT)),
               base_sha256=sha(fr_raw), base_crops=len(base), bounds=BOUNDS, cer_change_dev=cer,
               discordance={str(k): v for k, v in disc.items()}, letter_shifts_observed=obs,
               scenarios=[])
    plan = []
    #: person-to-person spread of the arm difference beyond crop sampling, method of moments on the development read:
    #: per-crop gain (v3q right - rc0 right) minus the letter's shrunk development change; person means' observed variance
    #: minus the variance expected from crop sampling (and clip effects, estimated as 0): 0.0089 - 0.0060 -> sd 0.053
    #: (the independent reviewer's estimate by a similar route: 0.060); the full-clip CER change: per-person means'
    #: variance 0.0117 against 0.0050 expected -> sd 0.08. Both very noisy (16 persons). Table: 0, about half, estimate.
    spreads = ((0., 0.), (0.03, 0.04), (0.053, 0.08))
    for ps, vs in spreads:
        sp = dict(person_sd=ps, v2_person_sd=vs)
        for p, c in ((15, 20), (15, 10), (12, 10), (15, 15)):
            plan += [dict(persons=p, clips=c, trans="null", **sp), dict(persons=p, clips=c, trans="observed", **sp)]
            plan += [dict(persons=p, clips=c, trans="null", shift=s, **sp) for s in (-0.02, -0.03, -0.05)]
            plan += [dict(persons=p, clips=c, trans="null", letter=L, letter_shift=s, **sp) for L in ("y", "e")
                     for s in (-0.15, -0.3)]
        plan += [dict(persons=p, clips=c, trans="null", cer_shift=x, **sp) for p, c in ((15, 20), (15, 10))
                 for x in (0.01, 0.02, 0.03)]
    #: design exploration for the per-letter guard (T3b): false fails under the null, detection of a Y-sized drop
    designs = {f"t3b_{n}_{-d:.2f}": dict(BOUNDS, t3b_min_crops=n, t3b_drop=d) for n in (15, 20, 30) for d in (-0.10, -0.15, -0.20)}
    designs["t3b_off"] = dict(BOUNDS, t3b_min_crops=10 ** 9)
    for name, bb in designs.items():
        for c in (10, 20):
            plan += [dict(persons=15, clips=c, trans="null", b=bb, design=name),
                     dict(persons=15, clips=c, trans="null", letter="y", letter_shift=-0.3, b=bb, design=name)]
    for kw in plan:
        kw = dict(kw)
        tag = kw.pop("trans")
        kw["cer_deltas"] = dcer if tag == "observed" else centred
        design = kw.pop("design", "rule")
        if tag == "observed":
            kw["shifts"] = obs
        s_ = simulate_fsboard(base, disc, kw.pop("persons"), kw.pop("clips"), sims=args.sims, **kw)
        s_.update(transitions=tag, design=design)
        out["scenarios"].append(s_)
        log(json.dumps({k: v for k, v in s_.items() if k != "sims"}, default=float))
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    return 0


# ---- FSboard population (run only) --------------------------------------------------------------------------------------

def draw(store) -> dict:
    """The draw of the declared read (landmark presence only, no reader), reserved half only."""
    alloc = json.loads(ALLOCATION_FILE.read_text())
    half = {a["signer"] for a in alloc["reserved_avatar_v3"]}
    other = {a["signer"] for a in alloc["forearm_v7"]}
    assert not half & other and len(half) == 15
    rows = [r for r in json.loads(LIST_FILE.read_text())["rows"] if r["signer"] in half]
    F7.verify_valtest(store, [r["name"] for r in rows])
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
            c = F7.fsboard_clip(store, r)
            pres = None if c is None else c[-1]
            checked[signer].append(dict(name=r["name"], role=r["role"], rank=r["rank"], presence=pres))
            if pres is not None and pres >= MIN_PRESENCE:
                kept[signer].append(dict(name=r["name"], video_name=r["name"], person=f"fsboard:{signer}", split=r["split"],
                                         role=r["role"], rank=r["rank"], frames=int(len(c[4])), seconds=float(c[4][-1])))
    persons = [s for s in sorted(kept) if len(kept[s]) >= MIN_CLIPS]
    clips = [c for s in persons for c in kept[s]]
    return dict(kind="avatar-v3q-draw", allocation_sha256=sha(ALLOCATION_FILE.read_bytes()), list_sha256=F7.LIST_SHA256,
                rule=dict(window_pad_s=WINDOW_PAD_S, min_presence=MIN_PRESENCE, clips_per_person=CLIPS_PER_PERSON,
                          min_clips=MIN_CLIPS, min_persons=MIN_PERSONS, order="drawn clips in rank order, then the pool"),
                persons=len(persons), dropped=[s for s in sorted(kept) if s not in persons], runs=len(persons) >= MIN_PERSONS,
                per_person={s: len(kept[s]) for s in sorted(kept)}, checked=checked, clips=clips,
                frames=int(sum(c["frames"] for c in clips)), aa_clips=aa_pick([c["video_name"] for c in clips]))


def declared_rule(declared_sha: str, path: Path = RULE_FILE) -> str:
    """Refuse unless the rule is declared, is the file with ``declared_sha``, pins this code, the allocation and both arms'
    render keys, and the pinned avatars and Blender are unchanged."""
    import re
    raw = Path(path).read_bytes()
    if sha(raw) != declared_sha:
        raise SystemExit("ALERT the rule's SHA-256 differs from --declared-sha")
    text = raw.decode()
    head = raw[:4000].decode(errors="ignore")
    low = head.lower()
    if "draft" in low or "not declared" in low or not re.search(r"^Declared \d{4}-\d\d-\d\d \d\d:\d\d UTC", head, re.M):
        raise SystemExit("ALERT the rule is not declared (no Declared line in its first 4,000 bytes, or a marker of an "
                         "undeclared text: 'draft', 'not declared')")
    keys = arm_keys()
    pins = [("Code digest", code_digest()), ("Allocation SHA-256", sha(ALLOCATION_FILE.read_bytes())),
            ("rc0 arm key", keys["rc0"]["arm_key"]), ("v3q arm key", keys["v3q"]["arm_key"]),
            ("v3q rig identity", keys["v3q"]["rig_identity"]), ("Library versions", versions_digest())]
    for label, want in pins:
        m = re.search(re.escape(label) + r":\s*`([0-9a-f]{64})`", text)
        if not m or m.group(1) != want:
            raise SystemExit(f"ALERT the rule does not pin this {label}")
    import rc_translate
    import render_avatar as ra
    if rc_translate.avatar_code_digest() != RC0_AVATAR_DIGEST:
        raise SystemExit("ALERT RC0's avatar code digest changed")
    if rc_translate.avatar_v7_code_digest() != V7_AVATAR_DIGEST:
        raise SystemExit("ALERT candidate v7's renderer digest is not the pinned one")
    if ra.blender_version(Path(BLENDER)) != BLENDER_VERSION:
        raise SystemExit(f"ALERT Blender is not {BLENDER_VERSION}")
    return text


def versions_digest() -> str:
    """SHA-256 of the library versions a render, its encode, its extraction and its reading run with (Blender, PyAV and
    its FFmpeg libraries, MediaPipe, torch, numpy, Python, macOS): pinned so the declared read runs what development ran."""
    v = F7.versions()
    return sha(json.dumps({k: v[k] for k in ("blender", "pyav", "ffmpeg", "mediapipe", "torch", "numpy", "python", "macos")},
                          sort_keys=True).encode())


def head_is_declaring_commit() -> bool:
    """HEAD is the commit that last changed the rule (the declaring commit): the run uses that tree exactly."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    last = subprocess.run(["git", "log", "-1", "--format=%H", "--", str(RULE_FILE.relative_to(ROOT))], cwd=ROOT,
                          capture_output=True, text=True).stdout.strip()
    return bool(head) and head == last


def check_resume(started: dict, fields: dict) -> None:
    """A resume continues only the same declared read: rule, code, commit and render keys as the started marker's."""
    for k in ("rule_sha256", "code_digest", "commit", "arm_keys"):
        if started.get(k) != fields.get(k):
            raise SystemExit(f"ALERT --resume: {k} differs from the started read's; refused")


def cmd_run(args) -> int:
    """The declared read: once."""
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_render_transfer as T
    import fingerspelling_v3r_grade as G
    declared_rule(args.declared_sha)
    if not F7.git_clean():
        raise SystemExit("ALERT the tree is dirty: the declared read runs only on the committed code")
    if not head_is_declaring_commit():
        raise SystemExit("ALERT HEAD is not the commit that declared the rule: run from a checkout of that commit")
    store = L1.r2_store()
    if store.exists(f"{PREFIX}/result.json") or store.exists(f"{PREFIX}/verdict.json"):
        raise SystemExit("ALERT a result of this read is stored: it is read once and never re-run")
    G.load_reader(store)                             # both frozen readers fetched and hash-checked before anything starts
    V3.load_v2_checkpoint(store, "cpu")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    fields = dict(rule_sha256=args.declared_sha, code_digest=code_digest(), commit=commit, arm_keys=arm_keys(),
                  blender_processes_at_start=F7.blender_processes(), versions=F7.versions())
    if args.resume and store.exists(f"{PREFIX}/started.json"):
        check_resume(json.loads(store.get(f"{PREFIX}/started.json")), fields)
    status = T.once_marker(store, f"{PREFIX}/started.json", fields, resume=args.resume)
    if status == "resumed":                          # an interrupted run (no result stored): every render is redone
        from signtranslator.data_engineering.fsboard import put_once
        n = 1
        while put_once(store, f"{PREFIX}/resumed-{n}.json", json.dumps(dict(fields, reason=args.resume_reason,
                       utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), sort_keys=True).encode()) != "written":
            n += 1
    d = draw(store)
    dblob = json.dumps(d, indent=1, sort_keys=True).encode()
    L1.put_or_fail(store, f"{PREFIX}/draw.json", dblob)
    (ROOT / "reports" / "avatar_v3q_draw.json").write_bytes(dblob + b"\n")
    result = dict(kind="avatar-v3q-read-result", rule_sha256=args.declared_sha, code_digest=code_digest(), commit=commit,
                  versions=F7.versions(), arm_keys=fields["arm_keys"], rc0_avatar_digest=RC0_AVATAR_DIGEST,
                  v7_avatar_digest=V7_AVATAR_DIGEST, draw_sha256=sha(dblob), draw_summary={
                      k: d[k] for k in ("persons", "dropped", "per_person", "runs", "frames")})
    void = []
    if not d["runs"]:
        void.append(f"the draw left {d['persons']} persons (< {MIN_PERSONS}): the read does not run")
    else:
        items = d["clips"]
        rows_by_name = {r["name"]: r for r in json.loads(LIST_FILE.read_text())["rows"]}
        texts = F7.phrases(store, {i["name"]: rows_by_name[i["name"]] for i in items})
        cache = {}

        def load(item):
            if item["name"] not in cache:
                c = F7.fsboard_clip(store, rows_by_name[item["name"]])
                cache[item["name"]] = (*c[:5], texts[item["name"]])
            return cache[item["name"]]
        work = Path(args.work_dir)
        res = render_and_check(items, load, work, BLENDER, d["aa_clips"],
                               progress=lambda k, n, s: log(f"clips {k}/{n} ({s / 60:.1f} min)"))
        ck = res["checks"]
        if ck["failed_or_contended"]:
            void.append(f"renders failed twice, contended or incomplete: {ck['failed_or_contended'][:5]}")
        if not ck["aa_ok"]:
            void.append("A/A reproducibility failed")
        result.update(checks=ck, aa=res["aa"], per_clip=res["clips"],
                      utc_renders_done=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        if not void:                                # letters are read only when every check before reading passed
            rows, full, skipped = read_all(store, items, load, work, [])
            dec = decide(rows, full)
            if dec["V2"]["passed"] is None:
                void.append("missing second-reader readings")
            if skipped.get("read_error"):
                void.append(f"{skipped['read_error']} clip(s) could not be read: {skipped.get('read_errors', [])[:3]}")
            if dec["persons"] < MIN_PERSONS:
                void.append(f"only {dec['persons']} persons with crops (< {MIN_PERSONS})")
            result.update(decision=dec, skipped=skipped, per_crop=rows, per_clip_full=full, **summary(rows, full))
    result["void"] = bool(void)
    result["void_reasons"] = void
    result["verdict"] = "INVALID" if void else ("ADOPT" if result["decision"]["adopt"] else "NOT ADOPTED")
    result["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    blob = json.dumps(result, indent=1, sort_keys=True, default=float).encode()
    L1.put_or_fail(store, f"{PREFIX}/result.json", blob)
    dec = result.get("decision", {})
    verdict = dict(kind="avatar-v3q-read-verdict", rule_sha256=args.declared_sha, code_digest=code_digest(), commit=commit,
                   result_sha256=sha(blob), verdict=result["verdict"], void=result["void"], void_reasons=void,
                   adopt=bool(dec.get("adopt")) and not void, candidate="avatar-v3q",
                   permits="the blinded paired Deaf-rater comparison only (rule section 0)",
                   conditions=None if void else dict(
                       T1={q: dec["T1"].get(q) for q in ("mean", "lower", "upper", "passed", "margin")},
                       T3a={q: dec["T3"]["T3a"].get(q) for q in ("harm", "family", "passed")},
                       T3b={q: dec["T3"]["T3b"].get(q) for q in ("dropped", "tested", "passed")},
                       V2={q: dec["V2"].get(q) for q in ("mean", "lower", "upper", "passed", "bound")}),
                   utc=result["utc"])
    vblob = json.dumps(verdict, indent=1, sort_keys=True, default=float).encode()
    L1.put_or_fail(store, f"{PREFIX}/verdict.json", vblob)
    (ROOT / "reports" / "avatar_v3q_result.json").write_bytes(blob + b"\n")
    (ROOT / "reports" / "avatar_v3q_verdict.json").write_bytes(vblob + b"\n")
    print(json.dumps(dict(verdict=verdict["verdict"], void_reasons=void, verdict_sha256=sha(vblob),
                          conditions=verdict["conditions"]), default=float))
    return 0


# ---- development read ----------------------------------------------------------------------------------------------------

def cmd_dev(args) -> int:
    """The quiet development read on rt-v2 gate clips 1..--clips (development persons; never an adoption read)."""
    import avatar_v3_render_transfer as H
    import fingerspelling_l1 as L1
    import fingerspelling_render_transfer as T
    store = L1.r2_store()
    HARNESS_ARM["v3q"] = args.candidate                  # development only; the declared run uses the pinned mapping
    T.configure("v2")
    c, names, _ = T.corpus(Path(args.split_dir))
    sel = json.loads(T.SELECTION_FILE.read_text())["gate"][: args.clips]
    src, items = {}, []
    for e, video, rec, pose, left, right, times, _ in H.sources_for(T, c, names, sel):
        src[video] = (rec, pose, left, right, times, e.prompt)
        items.append(dict(video_name=video, person=e.signer))
    load = lambda item: src[item["video_name"]]                       # noqa: E731
    work = Path(args.work_dir)
    aa = aa_pick([i["video_name"] for i in items])[: args.aa]
    res = render_and_check(items, load, work, args.blender, aa,
                           progress=lambda k, n, s: log(f"dev clips {k}/{n} ({s / 60:.1f} min)"))
    rows, full, skipped = read_all(store, items, load, work, res["checks"]["failed_or_contended"])
    out = dict(development=True, candidate_harness_arm=args.candidate, clips=len(items),
               persons=len({r["person"] for r in rows}), code_digest=code_digest(),
               arm_keys=arm_keys(), versions=F7.versions(), checks=res["checks"], aa=res["aa"], skipped=skipped,
               decision_dev=decide(rows, full), per_clip=res["clips"], per_crop=rows, per_clip_full=full, **summary(rows, full))
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    dd = out["decision_dev"]
    print(json.dumps(dict(checks=res["checks"], crops=len(rows), accuracy={k: v for k, v in out["accuracy"].items()},
                          v3q_minus_rc0=out["v3q_minus_rc0"], T1=dd["T1"], T3a=dd["T3"]["T3a"], T3b=dd["T3"]["T3b"],
                          V2=dd["V2"], adopt=dd["adopt"]), default=float))
    return 0


def cmd_aa_pixels(args) -> int:
    """Development: per A/A clip and arm, the decoded-pixel differences between the first render's kept frames and the
    A/A render's (frames differing, pixels differing, the largest absolute channel difference)."""
    from render_avatar import read_png
    work, out = Path(args.work_dir), {}
    for arm in ARMS:
        for d in sorted((work / "aa" / arm).glob("*")):
            a, b = work / arm / d.name / "frames_kept", d / "frames_kept"
            if not a.exists() or not b.exists():
                continue
            frames = []
            for f in sorted(a.glob("frame-*.png")):
                x, y = read_png(f).astype(np.int16), read_png(b / f.name).astype(np.int16)
                diff = np.abs(x - y)
                if diff.any():
                    frames.append(dict(frame=f.name, pixels=int((diff.max(-1) > 0).sum()), max_abs=int(diff.max()),
                                       mean_abs_over_differing=float(diff.max(-1)[diff.max(-1) > 0].mean())))
            out[f"{arm}:{d.name}"] = dict(frames=len(list(a.glob("frame-*.png"))), differing=frames)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: dict(frames=v["frames"], differing=len(v["differing"]),
                              max_abs=max([f["max_abs"] for f in v["differing"]], default=0),
                              pixels=sum(f["pixels"] for f in v["differing"])) for k, v in out.items()}, indent=1))
    return 0


def cmd_read_only(args) -> int:
    """Development only, diagnostics: read existing renders (``--work-dir`` holds ``rc0/`` and ``v3q/``, e.g. links to
    earlier renders) on rt-v2 gate clips 1..--clips, without rendering and without the A/A; same crops and decision."""
    import avatar_v3_render_transfer as H
    import fingerspelling_l1 as L1
    import fingerspelling_render_transfer as T
    store = L1.r2_store()
    T.configure("v2")
    c, names, _ = T.corpus(Path(args.split_dir))
    sel = json.loads(T.SELECTION_FILE.read_text())["gate"][: args.clips]
    src, items = {}, []
    for e, video, rec, pose, left, right, times, _ in H.sources_for(T, c, names, sel):
        src[video] = (rec, pose, left, right, times, e.prompt)
        items.append(dict(video_name=video, person=e.signer))
    rows, full, skipped = read_all(store, items, lambda item: src[item["video_name"]], Path(args.work_dir), [])
    out = dict(development=True, read_only=True, label=args.label, clips=len(items), skipped=skipped,
               decision_dev=decide(rows, full), per_crop=rows, per_clip_full=full, **summary(rows, full))
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    d = out["decision_dev"]
    print(json.dumps(dict(label=args.label, crops=len(rows), accuracy={k: v["mean"] for k, v in out["accuracy"].items()},
                          v3q_minus_rc0=out["v3q_minus_rc0"], T1=d["T1"]["lower"], V2=[d["V2"]["cer_rc0"], d["V2"]["cer_v3q"],
                                                                                        d["V2"]["upper"]]), default=float))
    return 0


def main(argv=None) -> int:
    import signal
    signal.signal(signal.SIGTERM, F7._stop)
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("code-digest")
    c.set_defaults(func=lambda a: print(code_digest()) or 0)
    c = sub.add_parser("arm-keys")
    c.set_defaults(func=lambda a: print(json.dumps(arm_keys(), indent=1)) or 0)
    c = sub.add_parser("dev")
    c.add_argument("--split-dir", required=True)
    c.add_argument("--work-dir", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--clips", type=int, default=40)
    c.add_argument("--aa", type=int, default=AA_CLIPS)
    c.add_argument("--blender", default=BLENDER)
    c.add_argument("--candidate", default=HARNESS_ARM["v3q"],
                   help="development only: the harness arm rendered as the candidate (labelled v3q in the output)")
    c.set_defaults(func=cmd_dev)
    c = sub.add_parser("read-only")
    c.add_argument("--split-dir", required=True)
    c.add_argument("--work-dir", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--clips", type=int, default=40)
    c.add_argument("--label", default="")
    c.set_defaults(func=cmd_read_only)
    c = sub.add_parser("aa-pixels")
    c.add_argument("--work-dir", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_aa_pixels)
    c = sub.add_parser("simulate")
    c.add_argument("--dev", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--sims", type=int, default=1000)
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
    except F7.Stop:
        log("stopped (SIGTERM)")
        return 143


if __name__ == "__main__":
    raise SystemExit(main())
