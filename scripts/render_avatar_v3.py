"""Render a canonical state on avatar v3 (OPT-IN; RC0's ``render_avatar.py`` is unchanged and does not load this).

    render_avatar_v3.py --state STATE.npz [--sha256 HEX] --out-dir NEW_DIR --allow-inferred [--quality bulk|demo]
                        [--face neutral|au] [--start-seconds S] [--max-seconds S]
    render_avatar_v3.py --key R2_KEY --sha256 HEX --out-dir NEW_DIR --allow-inferred ...

The pipeline is ``render_avatar.py``'s, with the v3 rig (docs/research/avatar_v3_design.md):
1. gaps filled and every channel filtered with the production filter (``motion_filter.FILTER_V1``);
2. retargeted by ``signtranslator.avatar_v3.retarget`` (bone directions copied exactly; B152 twist split; helpers) on
   the v3 rig with its finger pivots re-seated where the skin weights bend (``--finger-pivots skin``, the default);
3. hands covered by the drawn body moved out along the camera axis by the production correction
   (``collision.apply_correction``), run on the MakeHuman-named view of the v3 rig; then the helpers and the
   shape correctives are recomputed from the corrected arm;
4. skinned in the project Python (sparse linear blend skinning plus shape deltas, checked against Blender's own
   deformation in tests/test_avatar_v3.py) and written to a bundle;
5. rendered by Blender from the pre-built scene (``scripts/avatar_v3_scene.py``) with :data:`RENDER_SETTINGS`: a fixed
   orthographic front camera in interpreter framing (the same frame for every clip), a neutral backdrop and soft
   three-point lighting. ``bulk`` is EEVEE at 768 px and 32 samples; ``demo`` EEVEE at 1080 px and 128 samples;
6. encoded to H.264 with the state's own timestamps and decoded back to verify them.

``verification.json`` records the direction errors (median/p95 per group, valid frames only) and RC0's acceptance
thresholds, the left/right checks (structural, per-frame lateral, and a rendered raised-left-arm probe), the
collision record, shake and articulation before and after the filter, hands outside the frame, a re-render
determinism check of frame 0, timings, the code digest of every v3 file and the settings hash (read at start and end;
a render whose two differ is refused). Nothing is uploaded from here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
SCENE = Path.home() / ".sign-translator-ops" / "avatar-v3" / "scene" / "avatar_v3_scene.blend"
#: Everything Blender is told, per quality. Positions are in the project frame (decimetres, x = signer's left, y up,
#: z towards the camera, pelvis at y = 0); the Blender side converts them to the scene's frame.
RENDER_SETTINGS = dict(
    # The whole signing space, rest included: the 42 hand landmarks of the ten public demo states reach x -3.6..+5.9 and
    # y -2.4..+8.0 dm (hands hanging at rest to wide reaches), the hair top 8.7; this square frame holds that envelope
    # with at least 0.4 dm to spare on every side (x +-6.4, y -3.1..+9.7). Fixed: the same for every clip.
    frame_centre=(0., 3.3), frame_span=12.8,
    backdrop=(0.16, 0.17, 0.19), ambient=(0.25, 0.26, 0.28), view_transform="Standard", look="None",
    key=dict(energy=2600., location=(-9., 11., 16.), size=9., colour=(1., .97, .93)),
    fill=dict(energy=1200., location=(11., 6., 14.), size=12., colour=(.93, .96, 1.)),
    rim=dict(energy=1500., location=(4., 13., -14.), size=8., colour=(1., 1., 1.)),
    aim=(0., 4.5, 0.),
    quality=dict(bulk=dict(engine="BLENDER_EEVEE", samples=32, resolution=768),
                 demo=dict(engine="BLENDER_EEVEE", samples=128, resolution=1080)),
)
ACCEPTANCE = {"upper_arm": 5., "forearm": 5., "finger": 10., "thumb": 10.}      # render_avatar.ACCEPTANCE
CODE_FILES = ("scripts/render_avatar_v3.py", "scripts/avatar_v3_scene.py", "scripts/avatar_v3_build.py",
              "scripts/avatar_v3_export.py", "signtranslator/avatar_v3/__init__.py", "signtranslator/avatar_v3/assets.py",
              "signtranslator/avatar_v3/rig.py", "signtranslator/avatar_v3/retarget.py",
              "signtranslator/avatar_v3/check_view.py", "signtranslator/avatar_v3/hands.py",
              "signtranslator/avatar_v3/hand_fit.py", "signtranslator/avatar_v3/thumb.py",
              "signtranslator/hand_transfer/anatomical.py",
              "signtranslator/hand_transfer/palm_model_v2.py", "signtranslator/hand_transfer/compensation.py",
              "reports/hand_redesign_palm_model_v2.json",
              "reports/hand_transfer_bone_ratios.json", "scripts/avatar_v2_build.py", "reports/avatar_v2_hand_rig.json",
              "scripts/render_avatar.py", "signtranslator/avatar_render/makehuman.py",
              "signtranslator/avatar_render/rigged.py", "signtranslator/data_engineering/video_landmarks.py",
              "signtranslator/avatar_render/retarget.py",
              "signtranslator/avatar_render/collision.py", "signtranslator/avatar_render/motion_filter.py",
              "signtranslator/avatar_render/motion_quality.py", "signtranslator/avatar_render/retarget_check.py",
              "signtranslator/generation/stream_render.py")


# --------------------------------------------------------------------------- inside Blender

def render_inside_blender(bundle: Path, out_dir: Path, first_only: bool) -> None:
    import bpy
    import mathutils
    import numpy as np
    archive = np.load(bundle, allow_pickle=False)
    settings = json.loads(str(archive["settings"]))
    q = settings["quality"][str(archive["quality"])]
    shift = archive["origin_shift"]

    def to_scene(p):                          # project frame (dm, pelvis origin) -> package Blender world (m)
        p = (np.asarray(p, dtype=np.float64) - shift) / 10.
        return np.stack((p[..., 0], -p[..., 2], p[..., 1]), axis=-1)

    bpy.ops.wm.open_mainfile(filepath=str(archive["scene"]), load_ui=False)
    scene = bpy.context.scene
    scene.render.engine = q["engine"]
    scene.eevee.taa_render_samples = q["samples"]
    scene.eevee.use_shadows = True
    # optional appearance settings (absent from RENDER_SETTINGS, so the default render is unchanged): soft-shadow quality
    # as RC0's renderer sets it, and screen-space ambient occlusion (darkens crevices such as thumb against fingers)
    if "shadow_rays" in settings:
        scene.eevee.shadow_ray_count = int(settings["shadow_rays"])
        scene.eevee.shadow_step_count = int(settings["shadow_steps"])
    if settings.get("ambient_occlusion"):
        ao = settings["ambient_occlusion"]
        scene.eevee.use_raytracing = True
        scene.eevee.use_fast_gi = True
        scene.eevee.fast_gi_method = "AMBIENT_OCCLUSION_ONLY"
        scene.eevee.fast_gi_distance = float(ao["distance_m"])
    scene.view_settings.view_transform = settings["view_transform"]
    scene.view_settings.look = settings["look"]
    scene.render.resolution_x = scene.render.resolution_y = int(archive["resolution"])
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    world = bpy.data.worlds.new("v3")
    scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    ambient, backdrop = nodes["Background"], nodes.new("ShaderNodeBackground")
    ambient.inputs[0].default_value = (*settings["ambient"], 1.)
    backdrop.inputs[0].default_value = (*settings["backdrop"], 1.)
    ray, mix = nodes.new("ShaderNodeLightPath"), nodes.new("ShaderNodeMixShader")
    links.new(ray.outputs["Is Camera Ray"], mix.inputs[0])
    links.new(ambient.outputs[0], mix.inputs[1])
    links.new(backdrop.outputs[0], mix.inputs[2])
    links.new(mix.outputs[0], nodes["World Output"].inputs[0])
    centre = to_scene([settings["frame_centre"][0], settings["frame_centre"][1], 0.])
    cam = bpy.data.cameras.new("front")
    cam.type = "ORTHO"
    cam.ortho_scale = settings["frame_span"] / 10.
    cam.clip_start, cam.clip_end = .01, 100.
    camera = bpy.data.objects.new("front", cam)
    camera.location = (float(centre[0]), -6., float(centre[2]))
    camera.rotation_euler = (1.5707963267948966, 0., 0.)
    scene.collection.objects.link(camera)
    scene.camera = camera
    if "camera.selfie" in archive.files:
        # the pinned phone-selfie grading camera's intrinsics (fingerspelling_render.selfie_camera), placed for v3's
        # face (avatar_v3_render_transfer.v3_selfie_camera); location in the project frame
        selfie = json.loads(str(archive["camera.selfie"]))
        cam.type = "PERSP"
        cam.sensor_fit = "HORIZONTAL"
        cam.sensor_width = 36.
        cam.lens = float(selfie["lens_mm"])
        camera.location = to_scene(selfie["location_source"]).tolist()
        scene.render.resolution_x, scene.render.resolution_y = int(selfie["width"]), int(selfie["height"])
    aim = mathutils.Vector(to_scene(settings["aim"]).tolist())
    for name in ("key", "fill", "rim"):
        spec = settings[name]
        light = bpy.data.lights.new(name, "AREA")
        light.energy, light.size, light.color = spec["energy"] / 100., spec["size"] / 10., spec["colour"]
        light.use_shadow = True
        lamp = bpy.data.objects.new(name, light)
        lamp.location = to_scene(spec["location"]).tolist()
        lamp.rotation_euler = (aim - lamp.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lamp)
    meshes = [(bpy.data.objects[p].data, to_scene(archive[f"{p}.vertices"])) for p in ("body", "hands", "hair")]
    for mesh, v in meshes:
        if len(mesh.vertices) != v.shape[1]:
            raise SystemExit(f"{mesh.name}: scene has {len(mesh.vertices)} vertices, bundle {v.shape[1]}")
    frames = 1 if first_only else meshes[0][1].shape[0]
    for index in range(frames):
        for mesh, v in meshes:
            mesh.vertices.foreach_set("co", v[index].reshape(-1))
            mesh.update()
        scene.render.filepath = str(out_dir / f"frame-{index:06d}.png")
        bpy.ops.render.render(write_still=True)


# --------------------------------------------------------------------------- project Python

def code_digest() -> str:
    digest = hashlib.sha256()
    for f in sorted(CODE_FILES):
        digest.update(f.encode() + b"\0" + hashlib.sha256((ROOT / f).read_bytes()).digest())
    return digest.hexdigest()


def frame():
    import numpy as np
    x, y = RENDER_SETTINGS["frame_centre"]
    return np.array([x, y, 0.]), float(RENDER_SETTINGS["frame_span"])


def project(points, centre, span, resolution):
    import numpy as np
    points = np.asarray(points, dtype=np.float64)
    column = (points[..., 0] - (centre[0] - span / 2)) / span * resolution
    row = ((centre[1] + span / 2) - points[..., 1]) / span * resolution
    return np.stack((column, row), axis=-1)


def settings_payload(quality: str, face: str, blender: Path, hand_fit: str = "off", pivots: str = "skin",
                     thumb_base: str = "fixed", proportions: str = "package") -> dict:
    import render_avatar as ra
    from signtranslator.avatar_render import collision
    from signtranslator.avatar_render.motion_filter import FILTER_V1
    return dict(render=RENDER_SETTINGS, quality=quality, face=face, hand_fit=hand_fit, finger_pivots=pivots,
                **({} if thumb_base == "fixed" and proportions == "package" else
                   dict(thumb_base=thumb_base, proportions=proportions)), filter=FILTER_V1.describe(),
                collision=dict(settings=collision.CORRECTION_V2.__dict__, clearance=collision.CLEARANCE,
                               depth_cap=collision.DEPTH_CAP),
                code_digest=code_digest(), scene_sha256=hashlib.sha256(SCENE.read_bytes()).hexdigest(),
                libraries=ra.library_versions(blender))


def run_blender(blender: Path, bundle: Path, frames_dir: Path, log: Path, first_only: bool = False) -> float:
    frames_dir.mkdir()
    started = time.perf_counter()
    done = subprocess.run([str(blender), "--background", "--factory-startup", "--python-exit-code", "1", "--python",
                           str(Path(__file__).resolve()), "--", "--inside-blender", str(bundle), str(frames_dir),
                           "1" if first_only else "0"], capture_output=True, text=True)
    log.write_text(done.stdout + done.stderr)
    if done.returncode:
        raise SystemExit(f"Blender failed with {done.returncode}; see {log}")
    return time.perf_counter() - started


def pose_frames(rig, local, shape_names, shape_weights, translations=None):
    """(T, B, 4, 4) globals and per-part (T, V, 3) vertices. ``translations``: the movable thumb base's bone offsets
    (``avatar_v3.thumb``), None by default (rotations only: exactly the production forward kinematics)."""
    from signtranslator.avatar_v3.rig import Skinner
    from signtranslator.avatar_v3.thumb import forward_kinematics
    globals_ = forward_kinematics(rig, local, translations)
    vertices = Skinner(rig, shape_names)(globals_, shape_weights)
    return globals_, {p: vertices[:, a:b].astype("float32") for p, (a, b) in rig.parts.items()}


def write_bundle(path: Path, rig, parts: dict, clock, quality: str, resolution: int, extra: dict,
                 settings: dict | None = None) -> str:
    """The Blender bundle. ``settings``: overrides of :data:`RENDER_SETTINGS` (development appearance arms; None: the
    table as it is, so every existing render is unchanged)."""
    import numpy as np
    arrays = {f"{p}.vertices": v for p, v in parts.items()}
    arrays.update(clock=np.asarray(clock), origin_shift=np.asarray(rig.record["origin_shift_units"]),
                  scene=np.array(str(SCENE)), quality=np.array(quality), resolution=np.array(resolution),
                  settings=np.array(json.dumps(dict(RENDER_SETTINGS, **(settings or {})))), provenance=np.array(json.dumps(extra, default=float)))
    with path.open("xb") as stream:
        np.savez(stream, **arrays)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hands_in_frame(rig, parts: dict, globals_, resolution: int) -> dict:
    """Per frame, are both hands wholly in the picture? Two reads: the 42 hand landmarks (joints and mesh fingertips,
    ``avatar_v3.hands``) and every hand-mesh vertex, per side; plus the frames of each in signing space (that side's
    wrist above the pelvis, y > 0). The frame is meant to hold the whole signing space, rest included: every count
    should be zero."""
    import numpy as np
    from signtranslator.avatar_v3.hands import hand_points, in_frame, tip_offsets
    centre, span = frame()
    proj = lambda p: project(p, centre, span, resolution)                                  # noqa: E731
    tips = tip_offsets(rig)
    a, _ = rig.parts["hands"]
    rest_x = rig.rest_vertices.numpy()[a:a + parts["hands"].shape[1], 0]
    index = rig.index()
    out = {}
    for side, s, mask in (("left", "l", rest_x > 0), ("right", "r", rest_x < 0)):
        landmarks = in_frame(hand_points(rig, tips, globals_, side.capitalize()), proj, (resolution, resolution))
        vertices = in_frame(parts["hands"][:, mask], proj, (resolution, resolution))
        signing = globals_[:, index[f"hand_{s}"], 1, 3] > 0.
        out[side] = dict(frames=int(len(landmarks)), frames_landmark_outside=int((~landmarks).sum()),
                         frames_vertex_outside=int((~vertices).sum()),
                         frames_landmark_outside_in_signing_space=int((~landmarks & signing).sum()),
                         frames_in_signing_space=int(signing.sum()))
    out["all_42_landmarks_in_frame_every_frame"] = bool(all(out[k]["frames_landmark_outside"] == 0 for k in ("left", "right")))
    return out


def mirror_probe(rig, binding, out_dir: Path, blender: Path) -> dict:
    """A synthetic raised-left-arm state rendered at 128 px: foreground above the head must be on the viewer's right."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    from signtranslator.avatar_render.retarget_check import image_mirror_check, state_from_points
    from signtranslator.avatar_v3.retarget import rest_landmarks, retarget_state
    from signtranslator.data_engineering.video_landmarks import L_ELBOW, L_SHOULDER, L_WRIST
    world, visible, hands = rest_landmarks(rig)
    centre = world[0, L_SHOULDER]
    arm = world[0, L_ELBOW] - centre
    arm /= np.linalg.norm(arm)
    axis = np.cross(arm, [0., 1., 0.])
    rot = Rotation.from_rotvec(axis / np.linalg.norm(axis) * np.arccos(arm[1])).as_matrix()
    for p in (L_ELBOW, L_WRIST):
        world[0, p] = (world[0, p] - centre) @ rot.T + centre
    pts, found = hands["Left"]
    hands = dict(hands, Left=((pts - centre) @ rot.T + centre, found))
    state = state_from_points(np.array([0.]), world, visible, hands, sample_id="v3-mirror-probe-raised-left-arm")
    r = retarget_state(rig, binding, state, allow_inferred=True)
    globals_, parts = pose_frames(rig, r.local_rotations, r.shape_names, r.shape_weights)
    probe = out_dir / "mirror-probe"
    probe.mkdir()
    write_bundle(probe / "bundle.npz", rig, parts, np.array([0.]), "bulk", 128, dict(probe=True))
    _patch_resolution(probe / "bundle.npz", 128)
    run_blender(blender, probe / "bundle.npz", probe / "frames", probe / "blender.log")
    import av
    with av.open(str(probe / "frames" / "frame-000000.png")) as c:
        image = next(c.decode(video=0)).to_ndarray(format="rgb24")
    c0, span = frame()
    a, b = rig.parts["body"]
    head = rig.index()["head"]
    dominant = rig.weights.numpy()[a:b].argmax(1)
    head_top = float(parts["body"][0][dominant == head, 1].max())
    row = int(np.floor(project([[0., head_top, 0.]], c0, span, 128)[0, 1])) - 2
    check = image_mirror_check(image, image[0, 0], head_top_row=max(row, 1))
    wrist = globals_[0, rig.index()["hand_l"], :3, 3]
    check.update(left_wrist_source_xyz=wrist.tolist(), left_wrist_above_head=bool(wrist[1] > head_top),
                 rule="the signer's left is drawn on the viewer's right")
    check["passed"] = bool(check["passed"] and check["left_wrist_above_head"] and wrist[0] > 0)
    return check


def _patch_resolution(path: Path, resolution: int) -> None:
    import numpy as np
    with np.load(path, allow_pickle=False) as a:
        arrays = {k: a[k] for k in a.files}
    arrays["resolution"] = np.array(resolution)
    path.unlink()
    with path.open("xb") as stream:
        np.savez(stream, **arrays)


def main(argv=None) -> int:
    if "--inside-blender" in sys.argv:
        a = sys.argv[sys.argv.index("--inside-blender") + 1:]
        render_inside_blender(Path(a[0]), Path(a[1]), a[2] == "1")
        return 0
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--state", type=Path)
    source.add_argument("--key")
    parser.add_argument("--sha256")
    parser.add_argument("--store", default="r2")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--blender", type=Path, default=DEFAULT_BLENDER)
    parser.add_argument("--quality", choices=("bulk", "demo"), default="bulk")
    parser.add_argument("--face", choices=("neutral", "au"), default="neutral")
    parser.add_argument("--finger-pivots", choices=("package", "skin", "skin_mcp"), default="skin",
                        help="B156's finger pivots as exported, or re-seated where the skin weights bend (rig.skin_pivots)")
    parser.add_argument("--hand-fit", choices=("off", "d1", "d1s"), default="off",
                        help="opt-in development hand fit (signtranslator.avatar_v3.hand_fit); off = the direction copy")
    parser.add_argument("--thumb-base", choices=("fixed", "movable", "movable_skin"), default="fixed",
                        help="opt-in, development: the movable thumb base (signtranslator.avatar_v3.thumb)")
    parser.add_argument("--proportions", choices=("package", "mp13", "dev40"), default="package",
                        help="opt-in, development: digits re-bound (signtranslator.avatar_v3.thumb)")
    parser.add_argument("--start-seconds", type=float)
    parser.add_argument("--max-seconds", type=float)
    parser.add_argument("--allow-inferred", action="store_true")
    parser.add_argument("--no-probe", action="store_true", help="skip the rendered mirror probe (structural and lateral checks stay)")
    parser.add_argument("--no-rerender", action="store_true", help="skip the frame-0 re-render determinism check")
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))
    return _render(args)


def _render(args) -> int:
    from dataclasses import replace
    import numpy as np
    import render_avatar as ra
    from signtranslator.avatar_render.collision import apply_correction, arm_image_changes, build_field
    from signtranslator.avatar_render.motion_filter import FILTER_V1, fill_gaps, filter_state
    from signtranslator.avatar_render.motion_quality import articulation, forward_kinematics, preservation, shake, strip_arrays
    from signtranslator.avatar_render.retarget import canonical_motion
    from signtranslator.avatar_render.retarget_check import direction_errors, lateral_agreement, structural_handedness
    from signtranslator.avatar_v3.check_view import mh_view
    from signtranslator.avatar_v3.retarget import build_binding, corrective_weights, finish_pose, retarget_state
    from signtranslator.avatar_v3.rig import build_rig
    from signtranslator.generation.stream_render import encode_timestamped_video, verify_timestamped_video

    timings = {}
    t0 = time.perf_counter()
    settings_start = ra.payload_sha256(settings_payload(args.quality, args.face, args.blender, args.hand_fit, args.finger_pivots,
                                                 args.thumb_base, args.proportions))
    state, source_record = ra.load_input_state(args)
    full_frames = len(state.timestamps)
    state = ra.slice_state(state, args.start_seconds, args.max_seconds)
    args.out_dir.mkdir(parents=False, exist_ok=False)
    resolution = RENDER_SETTINGS["quality"][args.quality]["resolution"]
    rig = build_rig(finger_pivots=args.finger_pivots, proportions=args.proportions,
                    thumb_shapes=args.thumb_base == "movable_skin")
    binding = build_binding(rig)
    view = mh_view(rig)
    stored = canonical_motion(state, allow_inferred=args.allow_inferred, rest_locals=binding.rest_locals())
    filled, gaps_filled = fill_gaps(state)
    filtered = filter_state(filled, FILTER_V1)
    fps = 1. / float(np.median(np.diff(state.timestamps))) if len(state.timestamps) > 1 else 24.
    options = dict(allow_inferred=args.allow_inferred, face=args.face)
    before_filter = retarget_state(rig, binding, filled, **options)
    uncorrected = retarget_state(rig, binding, filtered, **options)
    t1 = time.perf_counter()
    field = build_field(view)
    corrected, collision = apply_correction(view, field, uncorrected)
    from signtranslator.avatar_v3.hand_fit import fit_hands
    corrected, fit_record = fit_hands(rig, corrected, args.hand_fit)
    from signtranslator.avatar_v3.thumb import apply_thumb_base
    corrected, thumb_record = apply_thumb_base(rig, corrected, args.thumb_base)
    local, worlds, rolls = finish_pose(rig, corrected.local_rotations)
    correctives, corrective_record = corrective_weights(rig, worlds, rolls)
    weights = uncorrected.shape_weights.copy()
    for k, n in enumerate(uncorrected.shape_names):
        if n in correctives:
            weights[:, k] = correctives[n]
    final = replace(uncorrected, local_rotations=local, target_globals=worlds, shape_weights=weights,
                    correctives=corrective_record, local_translations=corrected.local_translations)
    if args.thumb_base == "movable_skin":
        from signtranslator.avatar_v3.thumb import with_thumb_shapes
        final = with_thumb_shapes(rig, final)
    timings["collision_s"] = time.perf_counter() - t1
    t1 = time.perf_counter()
    globals_, parts = pose_frames(rig, final.local_rotations, final.shape_names, final.shape_weights,
                                  final.local_translations)
    timings["skin_s"] = time.perf_counter() - t1
    bundle = args.out_dir / "bundle.npz"
    bundle_sha = write_bundle(bundle, rig, parts, state.timestamps, args.quality, resolution,
                              dict(source=source_record, retarget=final.provenance()))
    checked = replace(uncorrected, canonical=replace(uncorrected.canonical, raw_valid=stored.raw_valid,
                                                     chain_valid=stored.chain_valid))
    drawn = forward_kinematics(view, final.local_rotations)
    before_correction = forward_kinematics(view, uncorrected.local_rotations)
    errors = direction_errors(view, filtered, checked, drawn)
    errors_before = direction_errors(view, filtered, checked, before_correction)
    lateral = lateral_agreement(view, filtered, checked, drawn)
    handedness = structural_handedness(view)
    arm_in_image = arm_image_changes(view, before_correction, drawn, resolution / frame()[1])
    motion = None
    if len(state.timestamps) >= 12:
        motion = ra.motion_quality_record(view, before_filter, uncorrected, fps, FILTER_V1, gaps_filled,
                                          frame()[1] / resolution, shake, articulation, preservation, strip_arrays)
    probe = None if args.no_probe else mirror_probe(rig, binding, args.out_dir, args.blender)
    timings["python_s"] = time.perf_counter() - t0
    blender_s = run_blender(args.blender, bundle, args.out_dir / "frames", args.out_dir / "blender.log")
    images = [ra.read_png(args.out_dir / "frames" / f"frame-{i:06d}.png") for i in range(len(state.timestamps))]
    deterministic = None
    if not args.no_rerender:
        run_blender(args.blender, bundle, args.out_dir / "rerender", args.out_dir / "rerender.log", first_only=True)
        rerender = ra.read_png(args.out_dir / "rerender" / "frame-000000.png")
        deterministic = dict(identical=bool(np.array_equal(images[0], rerender)),
                             pixels_differing=float((np.abs(images[0].astype(int) - rerender.astype(int)).max(-1) > 0).mean()),
                             max_level_difference=int(np.abs(images[0].astype(int) - rerender.astype(int)).max()))
    video = args.out_dir / "avatar.mp4"
    encoded = encode_timestamped_video(images, state.timestamps, video, quality=ra.ENCODER["quality"])
    verified = verify_timestamped_video(video, state.timestamps)
    settings_end = ra.payload_sha256(settings_payload(args.quality, args.face, args.blender, args.hand_fit, args.finger_pivots,
                                                 args.thumb_base, args.proportions))
    if settings_end != settings_start:
        raise SystemExit("the code, scene, libraries or settings changed while this render ran: it is refused")
    groups = errors["groups"]
    acceptance = {g: dict(threshold_median_deg=lim, median_deg=groups[g]["median_deg"], n=groups[g]["n"],
                          passed=groups[g]["n"] > 0 and groups[g]["median_deg"] < lim) for g, lim in ACCEPTANCE.items()}
    lateral_ok = all(v["agreement"] is None or v["agreement"] == 1. for v in lateral.values())
    mirror_ok = bool((probe is None or probe["passed"]) and lateral_ok and handedness["left_bones_at_positive_x"]
                     and handedness["right_bones_at_negative_x"])
    record = dict(
        schema_version=1, renderer="scripts/render_avatar_v3.py", avatar="v3", source=source_record,
        sample_id=state.sample_id, clock_id=state.clock_id, frames=len(state.timestamps), source_frames=full_frames,
        window=dict(start_seconds=args.start_seconds, max_seconds=args.max_seconds), quality=args.quality,
        face=args.face, hand_fit=args.hand_fit, finger_pivots=args.finger_pivots, thumb_base=args.thumb_base,
        thumb_base_record=thumb_record, proportions=args.proportions, hand_fit_record=fit_record, resolution=resolution, rig=rig.record, binding_sha256=binding.sha256(), bundle_sha256=bundle_sha,
        video=video.name, video_sha256=hashlib.sha256(video.read_bytes()).hexdigest(),
        camera=dict(kind="orthographic front, one frame for every clip", centre_source=frame()[0].tolist(),
                    span_source_units=frame()[1]),
        render_settings=RENDER_SETTINGS, render_settings_sha256=settings_end, code_digest=code_digest(),
        libraries=ra.library_versions(args.blender), collision=collision, motion=motion,
        direction_errors=errors, direction_errors_before_correction=errors_before, arm_in_image_after_correction=arm_in_image,
        acceptance=dict(groups=acceptance, mirror=mirror_ok,
                        passed=bool(all(a["passed"] for a in acceptance.values()) and mirror_ok)),
        mirror=dict(structural=handedness, lateral_agreement=lateral, rendered_probe=probe),
        hands_in_frame=hands_in_frame(rig, parts, globals_, resolution), fill=final.canonical.fill,
        posed_inferred_values=final.canonical.posed_inferred_values, face_record=final.face,
        correctives=corrective_record, options=final.options, deterministic_rerender=deterministic,
        encoding={k: v for k, v in encoded.items() if k != "ticks"}, verification=verified,
        timings=dict(timings, blender_s=blender_s, blender_s_per_frame=blender_s / len(images),
                     total_s=time.perf_counter() - t0),
        limitations=[
            "Bone directions are copied; lengths are Civilian_F's and B156's, so contacts are not preserved.",
            "Twist about limb axes is not observed; chosen (elbow hinge; B152 0.33/0.67 forearm split).",
            "Helper and corrective drivers follow the package where it specifies them; wrist flexion helpers and the "
            "Act_ pose correctives are left at rest.",
            "The body's forearm twist pivots use B156's positions (up to 6 mm from the body's own).",
            "Finger pivots: with --finger-pivots skin (the default) B156's PIP, DIP, thumb MCP and IP pivots are moved "
            "0.8-1.6 cm proximally to where B156's own skin weights bend (rig.skin_pivots); the mesh and weights are the "
            "package's. The forearm roll is limited to B152's -80..+87 deg per frame.",
            "EEVEE render; not a qualified avatar appearance or a signing-fidelity result.",
        ], accepted_provenance=False)
    (args.out_dir / "verification.json").write_text(json.dumps(record, indent=2, default=float) + "\n")
    summary = {g: (round(v["median_deg"], 4) if v["median_deg"] is not None else None, v["n"]) for g, v in groups.items()}
    print(json.dumps(dict(frames=record["frames"], acceptance=record["acceptance"]["passed"], mirror=mirror_ok,
                          errors=summary, hands_in_frame=record["hands_in_frame"], deterministic=deterministic,
                          timings=record["timings"], video=str(video)), indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
