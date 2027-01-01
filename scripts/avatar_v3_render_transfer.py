"""Avatar v3 render-transfer letter check on DEVELOPMENT clips (the path of scripts/avatar_v2_render_transfer.py).

    avatar_v3_render_transfer.py camera                     (-> reports/avatar_v3_selfie_camera.json)
    avatar_v3_render_transfer.py framing --split-dir DIR --work-dir DIR      (calibration clips: framing, no letters)
    avatar_v3_render_transfer.py run --split-dir DIR --work-dir DIR --out reports/avatar_v3_render_transfer_dev.json
                                     [--clips 40] [--workers 2] [--arms today,v3]

**Camera.** The pinned phone-selfie grading camera (reports/fingerspelling_selfie_camera.json: 720 x 1280, lens
38.33 mm, 50.3 deg hfov) keeps its intrinsics exactly (so ``selfie_scope_check`` passes). It is placed for v3's face
by the same construction (``fingerspelling_render.selfie_camera`` with the pinned target): face centre and face width
are carried from the MakeHuman rig to v3 by the nose tip and the ear-to-ear head width measured on both rest meshes,
and the distance scales with the face width, so the face fills the same share of the picture at the same place.
``framing`` measures the extracted framing of both avatars on the rt-v1 calibration clips (never a gate clip);
``camera --correct-from FRAMING`` then applies one pass of the calibration update (face width, nose), intrinsics held.

**Resume** accepts a stored render only when its key matches: the arm, every code file it depends on (``arm_code``),
the scene, the camera, the state's content and the Blender version.

**Clips and reading** exactly as ``avatar_v2_render_transfer.py run``: the first ``--clips`` rt-v2 gate clips (the
40 development clips of the v2 iterations; development persons), v2-aligned letter spans (CER <= 0.2), margins
3-10 (seed 20261231), source-window presence >= 0.85, 12 Hz features, frozen v3 reads (frozen v2 second reader),
``selfie_scope_check`` on every render, paired rig oracle per arm. Arms:
- ``today``: RC0's avatar, production path (``fingerspelling_render_transfer.Avatar``; render_avatar.py unchanged);
- ``v3``: avatar v3 (``render_avatar_v3`` pipeline: fill, FILTER_V1, v3 retarget, collision on the check view,
  helpers, correctives), rendered through the v3-placed selfie camera; oracle: v3's joints with today's fingertip
  definition (0.2 units along the last bone; v3's mesh fingertips in ``oracle_mesh.npz``, report-only);
- ``v3d1`` / ``v3d1s``: v3 with the opt-in hand fit ``d1`` / ``d1s`` (``signtranslator.avatar_v3.hand_fit``);
- ``v3s`` / ``v3sd1``: v3 with the finger pivots re-seated where the skin weights bend (``rig.skin_pivots``), without
  / with the d1 fit.
**DEVELOPMENT ONLY.** These persons were read by earlier hand work; nothing here is an adoption read.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import collections
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
SEED = 20261231
MAX_WORKERS = 2                                 # Mac safety: at most two Blender processes at once
CAMERA_FILE = ROOT / "reports" / "avatar_v3_selfie_camera.json"
#: v3 arms and their hand fit (signtranslator.avatar_v3.hand_fit)
#: v3 arms: hand fit and finger pivots (signtranslator.avatar_v3.rig.PIVOTS). ``v3`` is the current default (skin
#: pivots, no fit); ``v3p*`` the package pivots (development round 1 called them v3 / v3d1); ``v3s*`` round 2's names
#: for the skin pivots; ``v3m`` skin pivots with the knuckles re-seated too
ARM_FITS = {"v3": "off", "v3d1": "d1", "v3p": "off", "v3pd1": "d1", "v3s": "off", "v3sd1": "d1", "v3m": "off"}
ARM_PIVOTS = {"v3": "skin", "v3d1": "skin", "v3p": "package", "v3pd1": "package", "v3s": "skin", "v3sd1": "skin",
              "v3m": "skin_mcp"}
V3_CODE = ("scripts/avatar_v3_render_transfer.py", "scripts/render_avatar_v3.py", "signtranslator/avatar_v3/rig.py",
           "signtranslator/avatar_v3/hand_fit.py", "signtranslator/avatar_v3/hands.py",
           "signtranslator/avatar_v3/retarget.py", "signtranslator/avatar_v3/check_view.py",
           "signtranslator/avatar_v3/assets.py", "reports/avatar_v3_selfie_camera.json")
_AV = {}


#: what today's arm runs (RC0's production render path through the selfie camera, the clean extractor)
#: ``today_roll``: today's path with RC0's forearm roll fix (scripts/render_avatar_roll.py; report-only development arm)
ROLL_CODE = ("scripts/render_avatar_roll.py", "signtranslator/avatar_roll/__init__.py", "signtranslator/avatar_roll/forearm_roll.py")
TODAY_CODE = ("scripts/fingerspelling_render_transfer.py", "scripts/fingerspelling_render.py", "scripts/render_avatar.py",
              "scripts/render_avatar_selfie.py", "scripts/fingerspelling_landmarks_v3.py",
              "signtranslator/generation/stream_render.py", "signtranslator/generation/fingerspelling.py")


def code_shas() -> dict:
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in V3_CODE if (ROOT / f).exists()}


def arm_code(arm: str) -> dict:
    """SHA-256 of every file an arm's render depends on (today: the production path; v3 arms: that plus every v3 file,
    the hand-fit inputs and the scene), so a resumed render made by other code is refused."""
    import render_avatar_v3 as rv
    files = set(TODAY_CODE) | {str(p.relative_to(ROOT)) for p in (ROOT / "signtranslator" / "avatar_render").glob("*.py")}
    if arm == "today_roll":
        files |= set(ROLL_CODE)
    if arm in ARM_FITS:
        files |= set(V3_CODE) | set(rv.CODE_FILES) | {
            "scripts/avatar_v2_build.py", "reports/avatar_v2_hand_rig.json", "signtranslator/hand_transfer/compensation.py",
            "signtranslator/data_engineering/landmark_kinematics.py", "signtranslator/pose/multichannel.py",
            "signtranslator/generation/canonical_skeleton.py"}
    out = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in sorted(files) if (ROOT / f).exists()}
    if arm in ARM_FITS:
        from signtranslator.avatar_v3.assets import EXPORT_DIR
        out["scene"] = hashlib.sha256(rv.SCENE.read_bytes()).hexdigest()
        for k in ("body", "arms", "hair"):                      # the rig's inputs
            out[f"export/{k}"] = hashlib.sha256((EXPORT_DIR / f"{k}.npz").read_bytes()).hexdigest()
    return out


def state_sha(state) -> str:
    """A content hash of a canonical state (clock and every channel's values and validity)."""
    h = hashlib.sha256(np.ascontiguousarray(state.timestamps, dtype=np.float64).tobytes())
    for name in sorted(state.channels):
        c = state.channels[name]
        h.update(name.encode() + np.ascontiguousarray(c.values).tobytes() + np.ascontiguousarray(c.valid).tobytes())
    return h.hexdigest()


def job_key(arm: str, state, camera: dict, blender: str) -> str:
    import render_avatar as ra
    payload = dict(arm=arm, fit=ARM_FITS.get(arm), pivots=ARM_PIVOTS.get(arm), code=arm_code(arm), state=state_sha(state),
                   camera={k: v for k, v in camera.items() if k != "placement"}, libraries=ra.library_versions(Path(blender)))
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


# ---- camera ------------------------------------------------------------------------------------------------------------

def _face_measures(vertices: np.ndarray, head_mask: np.ndarray) -> dict:
    """Nose tip (frontmost head vertex near the midline) and ear-to-ear width (x range of head vertices within
    0.4 units of the nose height... measured at eye height: the band 0.2-0.8 units above the nose tip)."""
    h = vertices[head_mask]
    mid = h[np.abs(h[:, 0]) < .15]
    nose = mid[np.argmax(mid[:, 2])]
    band = h[(h[:, 1] > nose[1] + .2) & (h[:, 1] < nose[1] + .8)]
    return dict(nose=nose.tolist(), width=float(band[:, 0].max() - band[:, 0].min()))


def mh_face() -> dict:
    from render_avatar import INTAKE
    from signtranslator.avatar_render.makehuman import load_makehuman_rig
    rig = load_makehuman_rig(INTAKE / "makehuman")
    head = [i for i, n in enumerate(rig.bone_names) if n == "head"]
    body = np.array(["body" in g for g in rig.face_groups])
    used = np.unique(np.concatenate([np.asarray(rig.faces[i]) for i in np.flatnonzero(body)]))
    mask = np.zeros(len(rig.rest_vertices), dtype=bool)
    mask[used] = True
    dominant = rig.weights.numpy().argmax(1)
    return _face_measures(rig.rest_vertices.numpy(), mask & np.isin(dominant, head))


def v3_face(rig) -> dict:
    a, b = rig.parts["body"]
    dominant = rig.weights.numpy()[a:b].argmax(1)
    skin = np.zeros(b - a, dtype=bool)
    for f in range(*rig.part_faces["body"]):
        if rig.face_material[f] == "body:Skin_Face":
            skin[np.asarray(rig.faces[f]) - a] = True
    return _face_measures(rig.rest_vertices.numpy()[a:b], skin & (dominant == rig.index()["head"]))


def v3_selfie_camera(rig) -> dict:
    import fingerspelling_render_transfer as T
    from fingerspelling_render import selfie_camera
    pinned = json.loads(T.CAMERA_FILE.read_text())["camera"]
    mh, v3 = mh_face(), v3_face(rig)
    s = v3["width"] / mh["width"]
    offset = np.asarray(pinned["face_centre_source"]) - np.asarray(mh["nose"])
    centre = np.asarray(v3["nose"]) + offset * s
    cam = selfie_camera(centre, pinned["face_width_source"] * s, pinned["distance"] * s, target=pinned["target"])
    for k in ("kind", "width", "height"):
        if cam[k] != pinned[k]:
            raise SystemExit(f"v3 camera {k} differs from the pinned camera")
    for k in ("lens_mm", "focal_px", "hfov_deg"):
        if abs(cam[k] - pinned[k]) > 1e-9 * max(1., abs(pinned[k])):
            raise SystemExit(f"v3 camera {k} {cam[k]} differs from the pinned {pinned[k]}")
        cam[k] = pinned[k]                          # bit-identical intrinsics (selfie_scope_check compares exactly)
    cam["placement"] = dict(rule="pinned camera carried from the MakeHuman face to v3's by nose tip and ear-to-ear "
                                 "width; distance scaled by the width ratio", mh_face=mh, v3_face=v3, scale=s)
    return cam


def corrected_camera(cam: dict, measured: dict) -> dict:
    """One calibration pass (``fingerspelling_render_transfer.cmd_calibrate``'s update for face width and nose), with
    the intrinsics held: the distance scales with the face width, so the field of view and focal length stay pinned."""
    from fingerspelling_render import selfie_camera
    t = cam["target"]
    face_width = cam["face_width_source"] * measured["face_width_over_width"] / t["face_width_over_width"]
    centre = np.asarray(cam["face_centre_source"], dtype=np.float64)
    centre[0] += (measured["nose_x"] - t["nose_x"]) * cam["width"] / cam["focal_px"] * cam["distance"]
    centre[1] -= (measured["nose_y"] - t["nose_y"]) * cam["height"] / cam["focal_px"] * cam["distance"]
    out = selfie_camera(centre, face_width, cam["distance"] * face_width / cam["face_width_source"], target=t)
    for k in ("lens_mm", "focal_px", "hfov_deg"):
        if abs(out[k] - cam[k]) > 1e-9 * max(1., abs(cam[k])):
            raise SystemExit(f"correction changed {k}")
        out[k] = cam[k]
    out["placement"] = dict(cam["placement"], passes=cam["placement"].get("passes", []) + [dict(measured=measured)])
    return out


def cmd_camera(args) -> int:
    from signtranslator.avatar_v3.rig import build_rig
    if args.correct_from:
        cam = corrected_camera(json.loads(CAMERA_FILE.read_text())["camera"], json.loads(Path(args.correct_from).read_text())["v3"])
    else:
        cam = v3_selfie_camera(build_rig())
    CAMERA_FILE.write_text(json.dumps(dict(camera=cam), indent=1) + "\n")
    print(json.dumps({k: cam[k] for k in ("lens_mm", "distance", "location_source", "placement")}, indent=1))
    return 0


# ---- v3 avatar --------------------------------------------------------------------------------------------------------

class V3Avatar:
    """The v3 production path of render_avatar_v3.py, with the selfie camera and a rig oracle."""

    def __init__(self, fit: str = "off", pivots: str = "skin"):
        from signtranslator.avatar_render.collision import build_field
        from signtranslator.avatar_v3.check_view import mh_view
        from signtranslator.avatar_v3.retarget import build_binding
        from signtranslator.avatar_v3.rig import build_rig
        self.rig = build_rig(finger_pivots=pivots)
        self.binding = build_binding(self.rig)
        self.view = mh_view(self.rig)
        self.field = build_field(self.view)
        self.index = self.rig.index()
        self.fit = fit
        from signtranslator.avatar_v3.hands import tip_offsets
        self.tips = tip_offsets(self.rig)

    def motion(self, state, motion_filter: bool = True):
        from dataclasses import replace
        from signtranslator.avatar_render.collision import apply_correction
        from signtranslator.avatar_render.motion_filter import FILTER_V1, fill_gaps, filter_state
        from signtranslator.avatar_v3.retarget import corrective_weights, finish_pose, retarget_state
        filled, _ = fill_gaps(state)
        filtered = filter_state(filled, FILTER_V1) if motion_filter else filled
        r = retarget_state(self.rig, self.binding, filtered, allow_inferred=True)
        corrected, record = apply_correction(self.view, self.field, r)
        from signtranslator.avatar_v3.hand_fit import fit_hands
        corrected, _ = fit_hands(self.rig, corrected, self.fit)
        local, worlds, rolls = finish_pose(self.rig, corrected.local_rotations)
        correctives, crec = corrective_weights(self.rig, worlds, rolls)
        w = r.shape_weights.copy()
        for k, n in enumerate(r.shape_names):
            if n in correctives:
                w[:, k] = correctives[n]
        return replace(r, local_rotations=local, target_globals=worlds, shape_weights=w, correctives=crec), record

    def hand_points(self, globals_, side: str) -> np.ndarray:
        from signtranslator.avatar_v3.hands import hand_points
        return hand_points(self.rig, self.tips, globals_, side)

    def bone_tip_points(self, globals_, side: str) -> np.ndarray:
        """The 21 points with today's oracle fingertip: the last bone's head plus 0.2 units along its y axis."""
        out = self.hand_points(globals_, side)
        s = side[0].lower()
        for k, f in enumerate(("thumb", "index", "middle", "ring", "pinky")):
            g = globals_[:, self.index[f"{f}_03_{s}"]]
            out[:, 4 + 4 * k] = g[:, :3, 3] + .2 * g[:, :3, 1]
        return out

    def render(self, motion, camera: dict, out_dir: Path, blender: Path, times) -> dict:
        import render_avatar as ra
        import render_avatar_v3 as rv
        from fingerspelling_render import project_selfie
        from signtranslator.generation.stream_render import encode_timestamped_video
        out_dir.mkdir(parents=True, exist_ok=False)
        globals_, parts = rv.pose_frames(self.rig, motion.local_rotations, motion.shape_names, motion.shape_weights)
        bundle = out_dir / "bundle.npz"
        rv.write_bundle(bundle, self.rig, parts, times, "bulk", camera["width"], dict(source="render-transfer (dev)"))
        with np.load(bundle, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files}
        arrays["camera.selfie"] = np.array(json.dumps({k: v for k, v in camera.items() if k != "placement"},
                                                      sort_keys=True))
        bundle.unlink()
        with bundle.open("xb") as stream:
            np.savez(stream, **arrays)
        (out_dir / "camera.json").write_text(str(arrays["camera.selfie"]))
        bundle_sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
        rv.run_blender(blender, bundle, out_dir / "frames", out_dir / "blender.log")
        images = [ra.read_png(out_dir / "frames" / f"frame-{i:06d}.png") for i in range(len(times))]
        encode_timestamped_video(images, np.asarray(times, dtype=np.float64) - float(times[0]), out_dir / "render.mp4",
                                 quality="constant")
        # oracle.npz: the fingertip as today's oracle defines it (0.2 units along the last bone), so the two arms'
        # oracles differ only by the rig; oracle_mesh.npz (report-only): v3's mesh fingertips
        for name, points in (("oracle.npz", self.bone_tip_points), ("oracle_mesh.npz", self.hand_points)):
            oracle = {}
            for side in ("Left", "Right"):
                px = project_selfie(points(globals_, side), camera)
                oracle[side] = np.concatenate([px / np.array([camera["width"], camera["height"]]),
                                               np.zeros(px.shape[:-1] + (1,))], axis=-1).astype(np.float32)
            np.savez_compressed(out_dir / name, left=oracle["Left"], right=oracle["Right"],
                                times=np.asarray(times, dtype=np.float64) - float(times[0]))
        shutil.rmtree(out_dir / "frames")
        bundle.unlink()
        return dict(frames=len(images), bundle_sha256=bundle_sha)


# ---- workers ----------------------------------------------------------------------------------------------------------

def _init():
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    for p in (str(ROOT), str(ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        os.nice(10)
    except OSError:
        pass


def _avatar(arm: str):
    if arm not in _AV:
        if arm == "today":
            import fingerspelling_render_transfer as T
            _AV[arm] = T.Avatar()
        elif arm == "today_roll":
            import fingerspelling_render_transfer as T
            import render_avatar_roll as RR

            class RollAvatar(T.Avatar):
                """Today's production path, the collision correction followed by the forearm roll fix."""
                def motion(self, state, motion_filter: bool = True):
                    with RR.roll_correction():
                        return super().motion(state, motion_filter)
            _AV[arm] = RollAvatar()
        else:
            _AV[arm] = V3Avatar(ARM_FITS[arm], ARM_PIVOTS[arm])
    return _AV[arm]


def _job(job: dict) -> dict:
    import fingerspelling_render_transfer as T
    out = Path(job["out_dir"])
    info_file = out / "render_info.json"
    if info_file.exists():
        info = json.loads(info_file.read_text())
        if info.get("arm") != job["arm"] or info.get("key") != job["key"]:
            return dict(ok=False, out_dir=str(out), error="existing render made by another arm, code, scene, camera, "
                                                          "state or libraries (refused; remove it to re-render)")
        if hashlib.sha256((out / "render.mp4").read_bytes()).hexdigest() != info.get("video_sha256") or \
                not sorted((out / "hol").glob("*.npz")):
            return dict(ok=False, out_dir=str(out), error="stored render's video or extraction is not the recorded one")
        return dict(ok=True, out_dir=str(out), resumed=True)
    if out.exists():
        shutil.rmtree(out)
    try:
        av = _avatar(job["arm"])
        motion, _ = av.motion(job["state"])
        rendered = av.render(motion, job["camera"], out, Path(job["blender"]), job["times"])
        T.extract([out / "render.mp4"], out / "hol", workers=1)
        if arm_code(job["arm"]) != job["code"]:          # the code changed while this render ran: refuse it
            raise RuntimeError("the code, scene or exports changed during this render")
        rig_id = None
        if job["arm"] in ARM_FITS:
            from signtranslator.avatar_v3.rig import rig_identity
            rig_id = rig_identity(av.rig)
        info = dict(arm=job["arm"], key=job["key"], code=job["code"], rig_identity=rig_id,
                    binding_sha256=getattr(getattr(av, "binding", None), "sha256", lambda: None)(), bundle_sha256=rendered.get("bundle_sha256"),
                    video_sha256=hashlib.sha256((out / "render.mp4").read_bytes()).hexdigest(),
                    frames=rendered.get("frames"))
        info_file.write_text(json.dumps(info, indent=1) + "\n")
        return dict(ok=True, out_dir=str(out))
    except Exception as error:
        out.mkdir(parents=True, exist_ok=True)
        (out / "failed.txt").write_text(repr(error))
        return dict(ok=False, out_dir=str(out), error=repr(error))


def render_jobs(jobs: list, workers: int, log) -> list:
    ctx = multiprocessing.get_context("spawn")
    results = []
    with ProcessPoolExecutor(max_workers=max(1, min(workers, MAX_WORKERS)), mp_context=ctx, initializer=_init) as pool:
        futures = [pool.submit(_job, j) for j in jobs]
        for k, f in enumerate(as_completed(futures), 1):
            results.append(f.result())
            if k % 5 == 0 or k == len(jobs):
                log(f"renders {k}/{len(jobs)}")
    return results


def sources_for(T, c, names, sel):
    out = []
    for item in sel:
        e = T.find(c, names, item)
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        times = np.asarray(c.shards[e.shard].times(e.clip))
        video = item["video_name"]
        state, _ = T.source_state(dict(rec), np.asarray(pose), np.asarray(left), np.asarray(right), times, video)
        out.append((e, video, dict(rec), np.asarray(pose), np.asarray(left), np.asarray(right), times, state))
    return out


def cameras() -> dict:
    import fingerspelling_render_transfer as T
    v3 = json.loads(CAMERA_FILE.read_text())["camera"]
    today = json.loads(T.CAMERA_FILE.read_text())["camera"]
    return dict(today=today, today_roll=today, **{arm: v3 for arm in ARM_FITS})


def cmd_framing(args) -> int:
    import fingerspelling_render_transfer as T
    T.configure("v1")
    sel = json.loads(T.SELECTION_FILE.read_text())["calibration"]
    c, names, _ = T.corpus(Path(args.split_dir))
    sources = sources_for(T, c, names, sel)
    cams, code = cameras(), code_shas()
    work = Path(args.work_dir) / "framing"
    jobs = [dict(arm=arm, state=s[7], camera=cams[arm], out_dir=str(work / arm / s[1].replace("/", "_")),
                 blender=args.blender, times=s[6], code=arm_code(arm),
                 key=job_key(arm, s[7], cams[arm], args.blender)) for arm in ("today", "v3") for s in sources]
    res = render_jobs(jobs, args.workers, T.log)
    stats = collections.defaultdict(list)
    for j, r in zip(jobs, res):
        if r["ok"]:
            stats[j["arm"]].append(T.framing(*T.hol_arrays(sorted((Path(j["out_dir"]) / "hol").glob("*.npz"))[0])[:5]))
    out = {arm: {k: float(np.nanmedian([s[k] for s in v if s[k] is not None])) for k in v[0]} for arm, v in stats.items()}
    out["pinned_target"] = cams["today"]["target"]
    out["failed"] = [r for r in res if not r["ok"]]
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, indent=1, default=float))
    return 0


def cmd_run(args) -> int:
    import avatar_v2_render_transfer as V2H
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_render_transfer as T
    import fingerspelling_v3r_grade as G
    import hand_transfer_test as HTT
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.data_engineering import fingerspelling_v3 as F3
    store = L1.r2_store()
    T.configure("v2")
    c, names, _ = T.corpus(Path(args.split_dir))
    sel = json.loads(T.SELECTION_FILE.read_text())["gate"][: args.clips]
    sources = sources_for(T, c, names, sel)
    arms = tuple(args.arms.split(","))
    cams, code = cameras(), code_shas()
    work = Path(args.work_dir)
    dirs = {arm: work / arm for arm in arms}
    jobs = [dict(arm=arm, state=s[7], camera=cams[arm], out_dir=str(dirs[arm] / s[1].replace("/", "_")),
                 blender=args.blender, times=s[6], code=arm_code(arm),
                 key=job_key(arm, s[7], cams[arm], args.blender)) for arm in arms for s in sources]
    res = render_jobs(jobs, args.workers, T.log)
    retry = [j for j, r in zip(jobs, res) if not r["ok"]]
    if retry:
        T.log(f"retrying {len(retry)} failed render(s) once")
        res = [r for r in res if r["ok"]] + render_jobs(retry, args.workers, T.log)
    failed = [r for r in res if not r["ok"]]
    v3 = G.load_reader(store)
    v2 = V3.load_v2_checkpoint(store, "cpu")
    rng = np.random.default_rng(SEED)
    rows, skipped = [], collections.Counter()
    for e, video, rec, pose, left, right, times, _ in sources:
        x = FF.features_v2(pose, left, right, rec["width"], rec["height"], float(rec["fps"]), times=times,
                           lowpass_hz=12.0)[0]
        a = HTT.align(v2, x, e.prompt)
        if a is None:
            skipped["unaligned"] += 1
            continue
        spans, cer, text = a
        if cer > 0.2:
            skipped["misread"] += 1
            continue
        cc = FF.canonical_v2(pose, left, right, rec["width"], rec["height"])
        arrays = {}
        for arm in arms:
            dd = dirs[arm] / video.replace("/", "_")
            if (dd / "failed.txt").exists() or not (dd / "render_info.json").exists():
                arrays = None
                break
            p2, l2, r2, w2, h2, tr = T.hol_arrays(sorted((dd / "hol").glob("*.npz"))[0])
            T.selfie_scope_check(dd, (w2, h2))
            arrays[arm] = (p2, l2, r2, w2, h2, tr)
            arrays[f"{arm}_oracle"] = V2H.oracle_arrays(dd, p2, l2, r2, w2, h2, tr)
        if arrays is None:
            skipped["render_failed"] += 1
            continue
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
            rows.append(dict(person=e.signer, letter=text[k], clip=video, x=xs))
    keys = ("source", *V2H.arrays_keys(arms))
    for key, model in (("read", v3), ("read_v2", v2)):
        for arm in keys:
            reads = V3.read_features(model, [r["x"][arm] for r in rows], "cpu")
            for r, rd in zip(rows, reads):
                r.setdefault(key, {})[arm] = L1.letters_only(rd)
    for r in rows:
        r.pop("x")

    def ok(r, arm):
        return float(r["read"][arm] == r["letter"])
    confusions = {arm: collections.Counter(f"{r['letter'].upper()}->{r['read'][arm].upper() or '-'}" for r in rows
                                           if r["read"][arm] != r["letter"]).most_common(25) for arm in keys}
    out = dict(development=True, clips=len(sources), crops=len(rows), persons=len({r["person"] for r in rows}),
               arms=list(arms), code=code, cameras={k: {q: v[q] for q in ("lens_mm", "location_source", "distance")}
                                                    for k, v in cams.items()},
               skipped=dict(skipped), failed=failed,
               accuracy={arm: V2H.person_bootstrap(rows, lambda r, a=arm: ok(r, a)) for arm in keys},
               accuracy_v2={arm: float(np.mean([r["read_v2"][arm] == r["letter"] for r in rows])) for arm in keys},
               gap_oracle_minus_render={arm: V2H.person_bootstrap(rows, lambda r, a=arm: ok(r, f"{a}_oracle") - ok(r, a))
                                        for arm in arms},
               confusions=confusions,
               per_letter={ch.upper(): dict(n=sum(r["letter"] == ch for r in rows),
                                            **{arm: float(np.mean([r["read"][arm] == ch for r in rows
                                                                   if r["letter"] == ch])) for arm in keys})
                           for ch in "abcdefghijklmnopqrstuvwxyz" if any(r["letter"] == ch for r in rows)},
               per_crop=rows)
    import avatar_v3_power as PW
    if "today" in arms and "today_roll" in arms:
        out["today_roll_minus_today"] = V2H.person_bootstrap(rows, lambda r: ok(r, "today_roll") - ok(r, "today"))
        out["today_roll_reads_differing"] = dict(v3=sum(r["read"]["today_roll"] != r["read"]["today"] for r in rows),
                                                 v2=sum(r["read_v2"]["today_roll"] != r["read_v2"]["today"] for r in rows),
                                                 crops=len(rows))
    for arm in [a for a in arms if a in ARM_FITS] if "today" in arms else []:
        out[f"{arm}_minus_today"] = V2H.person_bootstrap(rows, lambda r, a=arm: ok(r, a) - ok(r, "today"))
        out[f"decision_forecast_dev_{arm}"] = HTT.decide([dict(r, read=dict(r["read"], fix=r["read"][arm]),
                                                               read_v2=dict(r["read_v2"], fix=r["read_v2"][arm]))
                                                          for r in rows], b=PW.BOUNDS)
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: out[k] for k in ("crops", "persons", "accuracy", "gap_oracle_minus_render", "skipped")},
                     default=float))
    for k in [k for k in out if k.endswith("_minus_today")]:
        print(k, json.dumps(out[k]))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    cam = sub.add_parser("camera")
    cam.add_argument("--correct-from", help="a framing JSON (the v3 arm's measured framing on the calibration clips)")
    for name in ("framing", "run"):
        c = sub.add_parser(name)
        c.add_argument("--split-dir", required=True)
        c.add_argument("--work-dir", required=True)
        c.add_argument("--workers", type=int, default=2)
        c.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
        c.add_argument("--out", required=True)
        if name == "run":
            c.add_argument("--clips", type=int, default=40)
            c.add_argument("--arms", default="today,v3")
    args = p.parse_args(argv)
    return dict(camera=cmd_camera, framing=cmd_framing, run=cmd_run)[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
