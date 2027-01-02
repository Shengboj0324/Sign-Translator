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
#: Render noise (2027-01-01, reports/avatar_v3_thumb.md): with several Blender processes at once, byte-identical
#: bundles gave different videos and 2.6% of letter crops flipped between runs. Serial rendering did NOT make the
#: videos identical either (first frames identical, then about 8-13% of pixels differ, cause not found), though
#: today's reads then agreed on 76 of 76 crops and v3q's on 74 of 76. So: the render and extraction of each clip hold
#: the project's shared Blender lock (BLENDER_LOCK: a directory created atomically with mkdir; every agent's Blender
#: renders must hold it; held one clip at a time so other renders interleave), one worker, and comparisons are made
#: within one run, with repeated renders where the noise matters.
MAX_WORKERS = 1
BLENDER_LOCK = Path.home() / ".sign-translator-ops" / "blender.lock.d"
LOCK_POLL_S = 2.0


class blender_lock:
    """Hold the shared Blender lock: mkdir succeeds = held (an ``owner.json`` inside names the holder); released by
    removing it. Waits (polling) while another render holds it; never breaks another holder's lock."""

    def __enter__(self):
        import time
        waited = 0.
        while True:
            try:
                BLENDER_LOCK.mkdir(parents=False)
                break
            except FileExistsError:
                time.sleep(LOCK_POLL_S)
                waited += LOCK_POLL_S
        (BLENDER_LOCK / "owner.json").write_text(json.dumps(dict(pid=os.getpid(), who="avatar_v3_render_transfer",
                                                                 since=time.time(), waited_s=waited)))
        return self

    def __exit__(self, *exc):
        shutil.rmtree(BLENDER_LOCK, ignore_errors=True)
        return False


CAMERA_FILE = ROOT / "reports" / "avatar_v3_selfie_camera.json"
#: v3 arms and their hand fit (signtranslator.avatar_v3.hand_fit)
#: v3 arms: hand fit and finger pivots (signtranslator.avatar_v3.rig.PIVOTS). ``v3`` is the current default (skin
#: pivots, no fit); ``v3p*`` the package pivots (development round 1 called them v3 / v3d1); ``v3s*`` round 2's names
#: for the skin pivots; ``v3m`` skin pivots with the knuckles re-seated too
ARM_FITS = {"v3": "off", "v3d1": "d1", "v3p": "off", "v3pd1": "d1", "v3s": "off", "v3sd1": "d1", "v3m": "off",
            "v3t": "off", "v3q": "off", "v3tq": "off", "v3r": "off", "v3tr": "off", "v3u": "off", "v3uq": "off",
            "v3ur": "off", "v3qc": "off", "v3qs": "off", "v3qt": "off", "v3qh": "off", "v3qy": "off", "v3qz": "off",
            "v3qb": "off", "v3qo": "off"}
ARM_PIVOTS = {"v3": "skin", "v3d1": "skin", "v3p": "package", "v3pd1": "package", "v3s": "skin", "v3sd1": "skin",
              "v3m": "skin_mcp", "v3t": "skin", "v3q": "skin", "v3tq": "skin", "v3r": "skin", "v3tr": "skin",
              "v3u": "skin", "v3uq": "skin", "v3ur": "skin", "v3qc": "skin", "v3qs": "skin", "v3qt": "skin",
              "v3qh": "skin", "v3qy": "skin", "v3qz": "skin", "v3qb": "skin", "v3qo": "skin"}
#: branch avatar-v3-thumb (signtranslator.avatar_v3.thumb): ``v3t`` the movable thumb base; ``v3q`` the MediaPipe
#: 13-person proportions, ``v3r`` the reader-view (dev40) proportions; ``v3tq`` / ``v3tr`` combined. Every other arm
#: has the fixed base and the package proportions. ``v3u*``: the movable base with the thumb's metacarpal skin carried
ARM_THUMB = {"v3t": "movable", "v3tq": "movable", "v3tr": "movable", "v3u": "movable_skin", "v3uq": "movable_skin",
             "v3ur": "movable_skin"}
ARM_PROPS = {"v3q": "mp13", "v3tq": "mp13", "v3r": "dev40", "v3tr": "dev40", "v3uq": "mp13", "v3ur": "dev40", "v3qc": "mp13c",
             "v3qs": "mp13", "v3qt": "mp13t", "v3qh": "mp13", "v3qy": "mp13", "v3qz": "mp13",
             "v3qb": "mp13", "v3qo": "mp13"}
#: ``v3qc`` (branch avatar-v3q-declared-test, 2027-01-02): mp13c proportions (mp13 corrected per digit to MediaPipe's view)
#: and its own camera, shifted (intrinsics and distance unchanged) so that v3's spelling wrist sits where RC0's does on the
#: calibration clips (v3's longer upper arm put the hand lower and wider, at the image edge on 4.5% of frames)
#: ``v3qs``: v3q (mp13) with v3qc's camera only (the dropout fix alone); ``v3qt``: mp13t (mp13 with the thumb scaled to keep
#: a real hand's thumb-to-finger proportion in MediaPipe's view) with v3qc's camera
ARM_CAMERA = {a: ROOT / "reports" / "avatar_v3qc_selfie_camera.json" for a in ("v3qc", "v3qs", "v3qt", "v3qy")}
#: ``v3qh``: mp13 with a camera placed by the hand (RC0's median wrist position AND palm size in pixels, calibration
#: clips; v3's hand is 7-14% smaller in pixels); ``v3qy``: v3qs with the thumb aim (``avatar_v3.thumb.aim_thumb``)
ARM_CAMERA["v3qh"] = ROOT / "reports" / "avatar_v3qh_selfie_camera.json"
#: ``v3qz`` (iteration 2): the thumb aim applied BEFORE the collision correction (v3qy applies it after, so the aim
#: could push the thumb into the fingers); v3qs's camera
ARM_CAMERA["v3qz"] = ARM_CAMERA["v3qs"]
ARM_THUMB_AIM = {"v3qy": "after_collision", "v3qz": "before_collision"}
#: appearance arms (owner 2027-01-02: thumb appearance without a pose change), v3qs's pose and camera. ``v3qb``: RC0's
#: backdrop, ambient and soft-shadow quality (render_avatar.RENDER_SETTINGS; RC0's backdrop was chosen darker than the
#: skin for contrast, v3's is twice as bright); ``v3qo``: v3qb plus screen-space ambient occlusion within 5 cm
ARM_CAMERA.update(v3qb=ARM_CAMERA["v3qs"], v3qo=ARM_CAMERA["v3qs"])
_RC0_LOOK = dict(backdrop=(0.07, 0.08, 0.10), ambient=(0.20, 0.22, 0.26), shadow_rays=3, shadow_steps=6)
ARM_RENDER = {"v3qb": dict(_RC0_LOOK), "v3qo": dict(_RC0_LOOK, ambient_occlusion=dict(distance_m=0.05))}
V3_CODE = ("scripts/avatar_v3_render_transfer.py", "scripts/render_avatar_v3.py", "signtranslator/avatar_v3/rig.py",
           "signtranslator/avatar_v3/hand_fit.py", "signtranslator/avatar_v3/hands.py",
           "signtranslator/avatar_v3/retarget.py", "signtranslator/avatar_v3/check_view.py",
           "signtranslator/avatar_v3/assets.py", "signtranslator/avatar_v3/thumb.py",
           "reports/avatar_v3_selfie_camera.json")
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
    files = set(TODAY_CODE) | {str(p.relative_to(ROOT)) for p in (ROOT / "signtranslator" / "avatar_render").glob("*.py")} | {
        "scripts/avatar_v3_render_transfer.py", "signtranslator/avatar_v3/hands.py"}      # harness, parity oracle
    if arm == "today_roll":
        files |= set(ROLL_CODE)
    if arm in ARM_FITS:
        files |= set(V3_CODE) | set(rv.CODE_FILES) | {
            "scripts/avatar_v2_build.py", "reports/avatar_v2_hand_rig.json", "signtranslator/hand_transfer/compensation.py",
            "signtranslator/data_engineering/landmark_kinematics.py", "signtranslator/pose/multichannel.py",
            "signtranslator/generation/canonical_skeleton.py"}
    out = {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in sorted(files) if (ROOT / f).exists()}
    if arm in ARM_CAMERA:
        out[str(ARM_CAMERA[arm].relative_to(ROOT))] = hashlib.sha256(ARM_CAMERA[arm].read_bytes()).hexdigest()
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
    payload = dict(arm=arm, tip_fraction=TIP_FRACTION, max_workers=MAX_WORKERS, render_lock=str(BLENDER_LOCK),
                   fit=ARM_FITS.get(arm), pivots=ARM_PIVOTS.get(arm), thumb_base=ARM_THUMB.get(arm, "fixed"),
                   proportions=ARM_PROPS.get(arm, "package"), code=arm_code(arm), state=state_sha(state),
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

    def __init__(self, fit: str = "off", pivots: str = "skin", thumb_base: str = "fixed", proportions: str = "package",
                 thumb_aim: str | None = None, render_settings: dict | None = None):
        from signtranslator.avatar_render.collision import build_field
        from signtranslator.avatar_v3.check_view import mh_view
        from signtranslator.avatar_v3.retarget import build_binding
        from signtranslator.avatar_v3.rig import build_rig
        self.rig = build_rig(finger_pivots=pivots, proportions=proportions, thumb_shapes=thumb_base == "movable_skin")
        self.thumb_base = thumb_base
        self.thumb_aim = thumb_aim
        self.render_settings = render_settings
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
        if self.thumb_aim == "before_collision":
            from signtranslator.avatar_v3.thumb import aim_thumb
            r, _ = aim_thumb(self.rig, r, self.tips)
        corrected, record = apply_correction(self.view, self.field, r)
        from signtranslator.avatar_v3.hand_fit import fit_hands
        corrected, _ = fit_hands(self.rig, corrected, self.fit)
        from signtranslator.avatar_v3.thumb import apply_thumb_base
        corrected, _ = apply_thumb_base(self.rig, corrected, self.thumb_base)
        if self.thumb_aim == "after_collision":
            from signtranslator.avatar_v3.thumb import aim_thumb
            corrected, _ = aim_thumb(self.rig, corrected, self.tips)
        local, worlds, rolls = finish_pose(self.rig, corrected.local_rotations)
        correctives, crec = corrective_weights(self.rig, worlds, rolls)
        w = r.shape_weights.copy()
        for k, n in enumerate(r.shape_names):
            if n in correctives:
                w[:, k] = correctives[n]
        out = replace(r, local_rotations=local, target_globals=worlds, shape_weights=w, correctives=crec,
                      local_translations=corrected.local_translations)
        if self.thumb_base == "movable_skin":
            from signtranslator.avatar_v3.thumb import with_thumb_shapes
            out = with_thumb_shapes(self.rig, out)
        return out, record

    def hand_points(self, globals_, side: str) -> np.ndarray:
        from signtranslator.avatar_v3.hands import hand_points
        return hand_points(self.rig, self.tips, globals_, side)

    def oracle_points(self, globals_, side: str, tip: str) -> np.ndarray:
        """The 21 oracle points with fingertip definition ``tip`` (:data:`TIP_DEFS`)."""
        if tip == "bone02":
            return self.bone_tip_points(globals_, side)
        if tip != "mesh":
            raise ValueError(tip)
        return _mesh_tip_points(self.hand_points(globals_, side), globals_, self.index, self.tips, side,
                                lambda k, s: f"{FINGER_NAMES[k]}_03_{s}", lambda s: s.lower())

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
        from signtranslator.generation.stream_render import encode_timestamped_video
        out_dir.mkdir(parents=True, exist_ok=False)
        globals_, parts = rv.pose_frames(self.rig, motion.local_rotations, motion.shape_names, motion.shape_weights,
                                         motion.local_translations)
        bundle = out_dir / "bundle.npz"
        rv.write_bundle(bundle, self.rig, parts, times, "bulk", camera["width"], dict(source="render-transfer (dev)"),
                        settings=self.render_settings)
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
        # oracle.npz: the fingertip as today's oracle defined it (``bone02``); oracle_tip.npz: the parity definition
        # (``mesh``, the same rule on both rigs); oracle_mesh.npz (report-only): v3's full mesh fingertips
        for name, points in (("oracle.npz", self.bone_tip_points), ("oracle_mesh.npz", self.hand_points),
                             (ORACLE_FILES["mesh"], lambda g, side: self.oracle_points(g, side, "mesh"))):
            write_oracle(out_dir / name, lambda side, points=points: points(globals_, side), camera, times)
        shutil.rmtree(out_dir / "frames")
        bundle.unlink()
        return dict(frames=len(images), bundle_sha256=bundle_sha)


# ---- oracle fingertips (parity) ----------------------------------------------------------------------------------------

#: Oracle fingertip definitions. ``bone02``: the last bone's head plus 0.2 units along its y (the harness's definition
#: for both arms until 2027-01-01; it lands 3-5 mm inside RC0's fingertips, 0-5 mm past v3's and 10 mm short of v3's
#: thumb). ``mesh`` (the parity definition): the last bone's head plus TIP_FRACTION of the offset to the rig's OWN mesh
#: fingertip (``avatar_v3.hands.mesh_tip_offsets``, one rig-agnostic rule: the vertex dominated by the last bone that
#: lies furthest along its rest y), carried rigidly by that bone. RC0's mesh tips use its drawn body faces only (the
#: MakeHuman helper tights and skirt extend past the fingers).
TIP_DEFS = ("bone02", "mesh")
#: arms rendered on RC0's MakeHuman rig (today's production path; ``today_roll`` adds the forearm roll fix)
TODAY_ARMS = ("today", "today_roll")
TIP_FRACTION = 1.0
FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
ORACLE_FILES = {"bone02": "oracle.npz", "mesh": "oracle_tip.npz"}


def _mesh_tip_points(points, globals_, index, offsets, side, last_bone, side_key) -> np.ndarray:
    out = points.copy()
    s = side_key(side[0])
    for k in range(5):
        g = globals_[:, index[last_bone(k, s)]]
        out[:, 4 + 4 * k] = g[:, :3, 3] + np.einsum("tij,j->ti", g[:, :3, :3], TIP_FRACTION * offsets[(s, k)])
    return out


def today_tip_offsets(rig) -> dict:
    """RC0's MakeHuman rig: (side "L"/"R", finger index) -> mesh fingertip offset, by ``mesh_tip_offsets``."""
    from signtranslator.avatar_v3.hands import mesh_tip_offsets
    body = [i for i, g in enumerate(rig.face_groups) if "body" in g]
    used = np.unique(np.concatenate([np.asarray(rig.faces[i]) for i in body]))
    return mesh_tip_offsets(rig.bone_names, rig.rest_globals.numpy(), rig.rest_vertices.numpy()[used],
                            rig.weights.numpy()[used], {(s, k): f"finger{k + 1}-3.{s}" for s in "LR" for k in range(5)})


def today_oracle_points(av, globals_, side: str, tip: str) -> np.ndarray:
    """RC0's oracle points (``fingerspelling_render_transfer.Avatar.hand_points``) with fingertip definition ``tip``."""
    pts = av.hand_points(globals_, side)
    if tip == "bone02":
        return pts
    if tip != "mesh":
        raise ValueError(tip)
    if not hasattr(av, "_mesh_tips"):
        av._mesh_tips = today_tip_offsets(av.rig)
    return _mesh_tip_points(pts, globals_, av.index, av._mesh_tips, side, lambda k, s: f"finger{k + 1}-3.{s}",
                            lambda s: s.upper())


def arm_globals(arm: str, av, motion) -> np.ndarray:
    """(T, B, 4, 4) bone globals of an arm's motion, as its render computes them (``today`` and ``today_roll`` share
    RC0's MakeHuman rig; the roll fix changes only local rotations)."""
    if arm in TODAY_ARMS:
        import torch
        return np.stack([av.rig.pose(torch.from_numpy(np.ascontiguousarray(m))).bone_globals.numpy()
                         for m in motion.local_rotations])
    from signtranslator.avatar_v3.thumb import forward_kinematics
    return forward_kinematics(av.rig, motion.local_rotations, getattr(motion, "local_translations", None))


def arm_oracle_points(arm: str, av, globals_, side: str, tip: str) -> np.ndarray:
    return today_oracle_points(av, globals_, side, tip) if arm in TODAY_ARMS else av.oracle_points(globals_, side, tip)


def write_oracle(path: Path, points_fn, camera: dict, times) -> dict:
    from fingerspelling_render import project_selfie
    oracle = {}
    for side in ("Left", "Right"):
        px = project_selfie(points_fn(side), camera)
        oracle[side] = np.concatenate([px / np.array([camera["width"], camera["height"]]),
                                       np.zeros(px.shape[:-1] + (1,))], axis=-1).astype(np.float32)
    np.savez_compressed(path, left=oracle["Left"], right=oracle["Right"],
                        times=np.asarray(times, dtype=np.float64) - float(times[0]))
    return oracle


def oracle_arrays(dd: Path, p2, l2, r2, w2, h2, tr, name: str):
    """``avatar_v2_render_transfer.oracle_arrays`` with the oracle file named: the render's extracted pose with the
    spelling hand replaced by the projected rig points (same frames)."""
    from signtranslator.data_engineering import fingerspelling_features as FF
    z = np.load(dd / name)
    ot = np.asarray(z["times"], dtype=np.float64)
    idx = np.clip(np.searchsorted(ot, tr - tr[0]), 0, len(ot) - 1)
    o = {"left": np.asarray(z["left"])[idx], "right": np.asarray(z["right"])[idx]}
    slot = FF.canonical_v2(p2, l2, r2, w2, h2)["slot"]
    hand = np.asarray(l2 if slot == "left" else r2)
    ok = np.isfinite(hand[:, 0, :2]).all(-1)
    dist = {k: float(np.median(np.linalg.norm(v[ok, 0, :2] - hand[ok, 0, :2], axis=-1))) if ok.any() else np.inf
            for k, v in o.items()}
    side = min(dist, key=dist.get)                   # the oracle hand nearest the extracted spelling hand
    oh = o[side].astype(np.float32)
    nan = np.full_like(oh, np.nan)
    return (p2, oh, nan, w2, h2, tr) if slot == "left" else (p2, nan, oh, w2, h2, tr)


def cmd_oracles(args) -> int:
    """Write ``oracle_tip.npz`` (the ``mesh`` definition) next to every stored render of the given arms, from the same
    motion the render used (recomputed; the production path is deterministic). Validation: the recomputed ``bone02``
    oracle must equal the stored ``oracle.npz`` (max abs difference <= 1e-5 of the picture), else the arm is refused."""
    import fingerspelling_render_transfer as T
    T.configure("v2")
    c, names, _ = T.corpus(Path(args.split_dir))
    sel = json.loads(T.SELECTION_FILE.read_text())["gate"][: args.clips]
    sources = sources_for(T, c, names, sel)
    cams = cameras()
    report = {}
    for arm in args.arms.split(","):
        av = _avatar(arm)
        worst, written = 0., 0
        for e, video, rec, pose, left, right, times, state in sources:
            dd = Path(args.work_dir) / arm / video.replace("/", "_")
            if not (dd / "render_info.json").exists():
                continue
            motion = av.motion(state)
            motion = motion[0] if isinstance(motion, tuple) else motion
            g = arm_globals(arm, av, motion)
            check = {}
            for side in ("Left", "Right"):
                from fingerspelling_render import project_selfie
                px = project_selfie(arm_oracle_points(arm, av, g, side, "bone02"), cams[arm])
                check[side] = px / np.array([cams[arm]["width"], cams[arm]["height"]])
            with np.load(dd / "oracle.npz") as z:
                diff = max(float(np.abs(np.asarray(z[k])[..., :2] - check[s]).max()) for k, s in (("left", "Left"), ("right", "Right")))
            worst = max(worst, diff)
            if diff > 1e-5:
                raise SystemExit(f"{arm} {video}: recomputed oracle differs from the stored one by {diff}")
            write_oracle(dd / ORACLE_FILES["mesh"], lambda side: arm_oracle_points(arm, av, g, side, "mesh"), cams[arm], times)
            written += 1
        report[arm] = dict(written=written, max_abs_diff_bone02_recomputed=worst, tip_fraction=TIP_FRACTION)
        T.log(arm, report[arm])
    Path(args.out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


# ---- workers ----------------------------------------------------------------------------------------------------------

def _init():
    import signal
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))     # a killed worker still releases the Blender lock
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
            _AV[arm] = V3Avatar(ARM_FITS[arm], ARM_PIVOTS[arm], ARM_THUMB.get(arm, "fixed"), ARM_PROPS.get(arm, "package"),
                                thumb_aim=ARM_THUMB_AIM.get(arm), render_settings=ARM_RENDER.get(arm))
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
        for name, sha in (info.get("oracle_sha256") or {}).items():
            if not (out / name).exists() or hashlib.sha256((out / name).read_bytes()).hexdigest() != sha:
                return dict(ok=False, out_dir=str(out), error=f"stored {name} is not the recorded one")
        if not info.get("oracle_sha256"):
            return dict(ok=False, out_dir=str(out), error="stored render has no recorded oracle hashes (older harness)")
        return dict(ok=True, out_dir=str(out), resumed=True)
    if out.exists():
        shutil.rmtree(out)
    try:
        av = _avatar(job["arm"])
        motion, _ = av.motion(job["state"])
        with blender_lock():                              # the shared lock, one clip per hold (MAX_WORKERS note)
            rendered = av.render(motion, job["camera"], out, Path(job["blender"]), job["times"])
            T.extract([out / "render.mp4"], out / "hol", workers=1)
        if not (out / ORACLE_FILES["mesh"]).exists():       # today's renderer writes only the bone02 oracle
            g = arm_globals(job["arm"], av, motion)
            write_oracle(out / ORACLE_FILES["mesh"], lambda side: arm_oracle_points(job["arm"], av, g, side, "mesh"),
                         job["camera"], job["times"])
        if arm_code(job["arm"]) != job["code"]:          # the code changed while this render ran: refuse it
            raise RuntimeError("the code, scene or exports changed during this render")
        rig_id = None
        if job["arm"] in ARM_FITS:
            from signtranslator.avatar_v3.rig import rig_identity
            rig_id = rig_identity(av.rig)
        info = dict(arm=job["arm"], key=job["key"], code=job["code"], rig_identity=rig_id,
                    binding_sha256=getattr(getattr(av, "binding", None), "sha256", lambda: None)(), bundle_sha256=rendered.get("bundle_sha256"),
                    video_sha256=hashlib.sha256((out / "render.mp4").read_bytes()).hexdigest(),
                    oracle_sha256={n: hashlib.sha256((out / n).read_bytes()).hexdigest() for n in ORACLE_FILES.values()},
                    frames=rendered.get("frames"), workers=MAX_WORKERS, render_lock=str(BLENDER_LOCK))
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
    out = dict(today=today, today_roll=today, **{arm: v3 for arm in ARM_FITS})
    for arm, f in ARM_CAMERA.items():
        if f.exists():
            out[arm] = json.loads(f.read_text())["camera"]
    return out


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
            arrays[f"{arm}_oracle"] = oracle_arrays(dd, p2, l2, r2, w2, h2, tr, ORACLE_FILES["bone02"])
            if args.tip_oracle:
                if not (dd / ORACLE_FILES["mesh"]).exists():
                    raise SystemExit(f"{dd}: no {ORACLE_FILES['mesh']} (run the oracles command first)")
                arrays[f"{arm}_oracle_tip"] = oracle_arrays(dd, p2, l2, r2, w2, h2, tr, ORACLE_FILES["mesh"])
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
    keys = ("source", *V2H.arrays_keys(arms), *([f"{a}_oracle_tip" for a in arms] if args.tip_oracle else []))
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
               tip_fraction=TIP_FRACTION if args.tip_oracle else None,
               gap_oracle_tip_minus_render={arm: V2H.person_bootstrap(rows, lambda r, a=arm: ok(r, f"{a}_oracle_tip") - ok(r, a))
                                            for arm in arms} if args.tip_oracle else None,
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
    for name in ("framing", "run", "oracles"):
        c = sub.add_parser(name)
        c.add_argument("--split-dir", required=True)
        c.add_argument("--work-dir", required=True)
        c.add_argument("--workers", type=int, default=1)
        c.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
        c.add_argument("--out", required=True)
        if name in ("run", "oracles"):
            c.add_argument("--clips", type=int, default=40)
            c.add_argument("--arms", default="today,v3")
        if name == "run":
            c.add_argument("--tip-oracle", action="store_true",
                           help="also read each arm's parity oracle (oracle_tip.npz, the mesh-tip definition)")
    args = p.parse_args(argv)
    return dict(camera=cmd_camera, framing=cmd_framing, run=cmd_run, oracles=cmd_oracles)[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
