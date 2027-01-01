"""Avatar v3 (opt-in): rig graft, skinning against Blender, retarget, correctives, check view, RC0 untouched.

Tests that need the owner's package exports (``~/.sign-translator-ops/avatar-v3/export``) or Blender skip without them;
the RC0-untouched tests always run.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from signtranslator.avatar_v3.assets import EXPORT_DIR, PACKAGE_DIR, SOURCES  # noqa: E402

HAVE_EXPORTS = all((EXPORT_DIR / f"{k}.npz").exists() for k in ("body", "arms", "hair"))
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")
needs_exports = pytest.mark.skipif(not HAVE_EXPORTS, reason="owner package exports not present")
needs_blender = pytest.mark.skipif(not (HAVE_EXPORTS and BLENDER.exists() and PACKAGE_DIR.exists()),
                                   reason="Blender or the package not present")


@pytest.fixture(scope="module")
def rig():
    """The package pivots (the skinning check compares with Blender's own armature, which has them)."""
    from signtranslator.avatar_v3.rig import build_rig
    return build_rig(finger_pivots="package")


@pytest.fixture(scope="module")
def binding(rig):
    from signtranslator.avatar_v3.retarget import build_binding
    return build_binding(rig)


# ---------------------------------------------------------------------------------------------------- RC0 untouched

def test_rc0_avatar_closure_and_pins_are_untouched():
    import rc_translate
    assert rc_translate.avatar_code_digest() == "5ea19db370026a160479e92528543e839eb7f0bc209c30fe402c85fc5cb6ce64"
    files = [str(f.resolve().relative_to(ROOT)) for f in rc_translate.avatar_code_files(ROOT)]
    assert not any("avatar_v3" in f for f in files)
    for name, count in (("candidate_v4_code_pins.json", 177), ("candidate_v5_code_pins.json", 185)):
        pins = json.loads((ROOT / "configs" / "rc0" / name).read_text())
        pins = pins.get("files", pins)
        assert len(pins) == count
        assert not [f for f, h in pins.items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]
        assert not any("avatar_v3" in f for f in pins)


def test_rc0_renderer_does_not_import_v3():
    text = (ROOT / "scripts" / "render_avatar.py").read_text()
    assert "avatar_v3" not in text
    for f in (ROOT / "signtranslator" / "avatar_render").glob("*.py"):
        assert "avatar_v3" not in f.read_text(), f


# ---------------------------------------------------------------------------------------------------- rig

@needs_exports
def test_rig_graft_structure(rig):
    from signtranslator.avatar_v3.rig import GAME_BONES
    rig.validate()
    assert rig.bone_names[0] == "pelvis" and rig.parents.count(-1) == 1
    assert not set(GAME_BONES) & set(rig.bone_names)
    assert {"eye_L", "eye_R", "thenar_l", "web_thumb_r", "index_01_half_l", "wrist_vol_r"} <= set(rig.bone_names)
    w = rig.weights.numpy()
    assert np.allclose(w.sum(1), 1., atol=1e-12) and (w >= 0).all()
    starts = [rig.parts[p] for p in ("body", "hands", "hair")]
    assert starts[0][0] == 0 and starts[0][1] == starts[1][0] and starts[1][1] == starts[2][0]
    assert starts[2][1] == rig.rest_vertices.shape[0]
    for part, (a, b) in rig.parts.items():
        assert len(rig.source_index[part]) == b - a
        fa, fb = rig.part_faces[part]
        used = np.unique(np.concatenate([np.asarray(f) for f in rig.faces[fa:fb]]))
        assert used.min() == a and used.max() == b - 1 and len(used) == b - a       # no loose vertex
    # hands come only from B156's Skin; no body hand skin beyond the cut remains
    assert all(m == "hands:Skin" for m in rig.face_material[slice(*rig.part_faces["hands"])])
    assert rig.record["body_vertices_dropped"] > 1000


@needs_exports
def test_rest_frames_point_at_their_chain_child(rig):
    from signtranslator.avatar_v3.rig import chain_children
    rest = rig.rest_globals.numpy()
    index = rig.index()
    for bone, child in chain_children(rig.bone_names).items():
        d = rest[index[child], :3, 3] - rest[index[bone], :3, 3]
        assert np.dot(rest[index[bone], :3, 1], d / np.linalg.norm(d)) > 1 - 1e-9, bone
    r = rest[:, :3, :3]
    assert np.allclose(np.einsum("bji,bjk->bik", r, r), np.eye(3), atol=1e-12)
    assert np.allclose(np.linalg.det(r), 1., atol=1e-12)


@needs_exports
def test_handedness_of_the_rest_rig(rig):
    rest = rig.rest_globals.numpy()
    for n, i in rig.index().items():
        if n.endswith("_l") or n == "eye_L":
            assert rest[i, 0, 3] > -1e-9, n
        if n.endswith("_r") or n == "eye_R":
            assert rest[i, 0, 3] < 1e-9, n
    assert rest[rig.index()["eye_L"], 2, 3] > rest[rig.index()["head"], 2, 3]        # eyes in front: z faces camera


@needs_blender
def test_numpy_skinning_matches_blender(rig, tmp_path):
    """The instrument check: V3Rig.pose against Blender's own armature deformation of the package files."""
    import torch
    from scipy.spatial.transform import Rotation
    from signtranslator.avatar_v3.assets import to_project_points
    rng = np.random.default_rng(3)
    idx = rig.index()
    bones = ["spine_03", "neck_01", "head", "clavicle_l", "upperarm_l", "lowerarm_l", "hand_l", "thumb_01_l",
             "thumb_02_l", "index_01_l", "middle_02_l", "ring_metacarpal_l", "pinky_01_l", "upperarm_r", "hand_r",
             "thumb_01_r", "index_01_half_r", "web_thumb_r", "wrist_inner_r", "eye_L"]
    rots = {b: Rotation.from_rotvec(rng.normal(0, .35, 3)) for b in bones}
    shapes = {"AU_JawDrop": .8, "AU_BrowInnerUp_L": 1., "B148_Oppose_R": 1., "WRIST_DTM_Flex_L": .7}
    L = np.tile(np.eye(3), (len(rig.bone_names), 1, 1))
    Q = rig.frame_change
    for b, r in rots.items():
        L[idx[b]] = Q[idx[b]].T @ r.as_matrix() @ Q[idx[b]]
    posed = rig.pose(torch.from_numpy(L), shape_weights=shapes).vertices.numpy()
    shift = np.asarray(rig.record["origin_shift_units"])
    twist = [idx[f"lowerarm_twist_0{k}_{s}"] for k in (1, 2) for s in "lr"]
    for part, key in (("body", "body"), ("hands", "arms"), ("hair", "hair")):
        rel, _, _, kind = SOURCES[key]
        q = {b: [float(x) for x in np.roll(r.as_quat(), 1)] for b, r in rots.items()}
        sh = {k: v for k, v in shapes.items() if (k.startswith("AU_") and key == "body") or
              (k.startswith(("B148", "WRIST")) and key == "arms")}
        pose_file = tmp_path / f"{key}.json"
        pose_file.write_text(json.dumps(dict(rotations=q, shapes=sh)))
        out = tmp_path / f"{key}.npz"
        done = subprocess.run([str(BLENDER), "--background", "--factory-startup", "--python-exit-code", "1", "--python",
                               str(ROOT / "scripts" / "avatar_v3_blender_pose.py"), "--", str(PACKAGE_DIR / rel),
                               str(pose_file), str(out)] + (["--fbx"] if kind == "fbx" else []),
                              capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-2000:]
        with np.load(out) as z:
            assert not bool(z["preserve_volume"])
            blender = to_project_points(z["vertices"])[rig.source_index[part]] + shift
        a, b = rig.parts[part]
        err = np.linalg.norm(blender - posed[a:b], axis=1) * 100.                            # mm
        moved = np.linalg.norm(blender - rig.rest_vertices.numpy()[a:b], axis=1) * 100.
        assert np.median(moved) > 1.                                                       # the pose did something
        on_twist = rig.weights.numpy()[a:b][:, twist].sum(1) > 0
        assert err[~on_twist].max() < 0.01, (part, err[~on_twist].max())
        # the body's sleeve pivots about B156's moved twist centres (6.2 and 3.6 mm from the body's own): bounded
        assert err[on_twist].max(initial=0.) < 5., part


# ---------------------------------------------------------------------------------------------------- retarget

def _rest_state(rig, frames=3, perturb=None, seed=0):
    from signtranslator.avatar_render.retarget_check import state_from_points
    from signtranslator.avatar_v3.retarget import rest_landmarks
    from signtranslator.data_engineering.video_landmarks import L_ELBOW, L_WRIST, R_ELBOW, R_WRIST
    world, visible, hands = rest_landmarks(rig)
    world = np.repeat(world, frames, 0)
    if perturb is not None:                           # move elbows and wrists too, so the arm checks are not at rest
        rng = np.random.default_rng(seed + 100)
        for j in (L_ELBOW, L_WRIST, R_ELBOW, R_WRIST):
            world[:, j] += rng.normal(0, 8 * perturb, (frames, 3))
    visible = np.repeat(visible, frames, 0)
    hands = {k: (np.repeat(p, frames, 0), np.repeat(f, frames)) for k, (p, f) in hands.items()}
    if perturb is not None:
        rng = np.random.default_rng(seed)
        for k, (p, f) in hands.items():
            p = p.copy()
            p[:, 1:] += rng.normal(0, perturb, p[:, 1:].shape)
            hands[k] = (p, f)
    return state_from_points(np.arange(frames) / 30., world, visible, hands, sample_id="v3-test")


@needs_exports
def test_rest_state_poses_the_rig_at_rest(rig, binding):
    from signtranslator.avatar_v3.retarget import retarget_state
    r = retarget_state(rig, binding, _rest_state(rig), allow_inferred=True)
    dev = np.abs(r.local_rotations - np.eye(3)).max()
    assert dev < 1e-6, dev
    w = dict(zip(r.shape_names, r.shape_weights[0]))
    assert w["Head_Broad"] == pytest.approx(.62) and w["Blink"] == pytest.approx(.19)
    assert all(w[n] == 0. for n in w if n.startswith(("PRON", "SUP", "TWIST", "WRIST", "B148")))


@needs_exports
def test_direction_copy_is_exact_on_perturbed_hands(rig, binding):
    from dataclasses import replace
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.avatar_render.retarget import canonical_motion
    from signtranslator.avatar_render.retarget_check import direction_errors
    from signtranslator.avatar_v3.check_view import mh_view
    from signtranslator.avatar_v3.retarget import retarget_state
    state = _rest_state(rig, frames=4, perturb=.08, seed=2)
    r = retarget_state(rig, binding, state, allow_inferred=True)
    assert np.abs(r.local_rotations[:, rig.index()["lowerarm_l"]] - np.eye(3)).max() > .05     # arms really moved
    view = mh_view(rig)
    stored = canonical_motion(state, allow_inferred=True, rest_locals=binding.rest_locals())
    checked = replace(r, canonical=replace(r.canonical, raw_valid=stored.raw_valid, chain_valid=stored.chain_valid))
    e = direction_errors(view, state, checked, forward_kinematics(view, r.local_rotations))["groups"]
    for g in ("upper_arm", "forearm", "thumb", "finger"):
        assert e[g]["n"] > 0 and e[g]["max_deg"] < 1e-4, (g, e[g])


def _roll_locals(rig, s: str, degrees) -> np.ndarray:
    """Locals with only hand_<s> rolled about the forearm axis by each of ``degrees`` (one frame each)."""
    from signtranslator.avatar_render.retarget import _expmap
    idx = rig.index()
    rest = rig.rest_globals.numpy()[:, :3, :3]
    lo, hand = idx[f"lowerarm_{s}"], idx[f"hand_{s}"]
    rel = rest[lo].T @ rest[hand]
    local = np.tile(np.eye(3), (len(degrees), len(rig.bone_names), 1, 1))
    for t, deg in enumerate(degrees):
        local[t, hand] = rel.T @ _expmap(np.array([0., 1., 0.]) * np.radians(deg)) @ rel   # forearm rest y: elbow->wrist
    return local


def _signed_twist(rig, worlds, bone: str, s: str) -> np.ndarray:
    """Signed angle (deg) of ``bone``'s world delta relative to the forearm's, about the forearm axis."""
    from signtranslator.avatar_render.retarget import _twist_about
    idx = rig.index()
    rest = rig.rest_globals.numpy()[:, :3, :3]
    lo, b = idx[f"lowerarm_{s}"], idx[bone]
    rel = np.swapaxes(worlds[:, lo] @ rest[lo].T, -1, -2) @ (worlds[:, b] @ rest[b].T)
    axis = worlds[0, lo][:, 1]
    return np.degrees((_twist_about(rel, axis) + np.pi) % (2 * np.pi) - np.pi)


@needs_exports
def test_forearm_roll_split_signed_and_clamped(rig):
    """Inside B152's range the twist bones take +1/3 and +2/3 of the SIGNED roll and wrist_inner all of it; beyond it
    the roll is held at the range's end (pronation -80, supination +87, anatomical sign; right + / left - about
    elbow -> wrist)."""
    from signtranslator.avatar_v3.retarget import finish_pose
    for s in "lr":
        anat = 1. if s == "r" else -1.
        for deg, want in ((60., 60.), (-40., -40.), (120., 87.), (-120., -80.)):   # one clip each (no unwrap link)
            _, worlds, rolls = finish_pose(rig, _roll_locals(rig, s, [anat * deg]))
            assert np.degrees(rolls[s][0]) == pytest.approx(anat * want, abs=1e-6), (s, deg)
            for stem, share in (("lowerarm_twist_02", 1 / 3), ("lowerarm_twist_01", 2 / 3), ("wrist_inner", 1.)):
                got = _signed_twist(rig, worlds, f"{stem}_{s}", s)[0]
                assert got == pytest.approx(anat * want * share, abs=1e-5), (s, deg, stem, got)


@needs_exports
def test_forearm_roll_never_snaps_and_recovers_in_range(rig):
    """Raw rolls about elbow -> wrist crossing +-180 deg and then coming back inside B152's range: no frame-to-frame
    snap while out of range (hysteresis), and in-range frames keep their own value afterwards (the second review's
    finding: a cumulative unwrap pinned the rest of a clip to a range end)."""
    from signtranslator.avatar_v3.retarget import finish_pose
    for s in "lr":
        anat = 1. if s == "r" else -1.
        anatomical = [-170., -175., -179., 178., 174., 170., 90., 40., 20., -30.]
        raw = [anat * d for d in anatomical]
        _, worlds, rolls = finish_pose(rig, _roll_locals(rig, s, raw))
        got = anat * np.degrees(rolls[s])
        assert np.abs(np.diff(got[:7])).max() < 1e-6, got                      # one excursion: one end, no snapping
        assert got[0] == pytest.approx(-80.)                                  # starts outside: the nearer end
        assert np.allclose(got[7:], [40., 20., -30.], atol=1e-6), got         # back in range: its own value


def test_limit_roll_edges():
    from signtranslator.avatar_v3.retarget import limit_roll
    d = lambda x: np.degrees(limit_roll(np.radians(np.asarray(x, dtype=float))))                        # noqa: E731
    assert np.allclose(d([0., 50., -70., 87., -80.]), [0., 50., -70., 87., -80.])
    assert np.allclose(d([100.]), [87.]) and np.allclose(d([-100.]), [-80.])
    assert np.allclose(d([-175.]), [-80.]) and np.allclose(d([175.]), [87.])   # a clip starting outside: nearer end
    assert np.allclose(d([-60., -100., -179., 179., 100., 60.]), [-60., -80., -80., -80., -80., 60.])  # held, then back
    assert np.allclose(d([80., 120., 179., -179., -100., -50.]), [80., 87., 87., 87., 87., -50.])
    out = d([150., np.nan, 30.])
    assert np.allclose(out, [87., 87., 30.])                                   # NaN repeats the previous frame
    assert np.allclose(d([np.nan, 10.]), [0., 10.])


def _forearm_forward_state(rig, side: str, palm: str):
    """Upper arm hanging, forearm pointing straight forward (+z, towards the camera), hand in line with it, palm facing
    ``palm`` ("up": +y, "down": -y). Built from landmarks, so the roll sign convention of the code is not assumed."""
    from signtranslator.avatar_render.retarget_check import state_from_points
    from signtranslator.avatar_v3.retarget import rest_landmarks
    from signtranslator.data_engineering.video_landmarks import L_ELBOW, L_SHOULDER, L_WRIST, R_ELBOW, R_SHOULDER, R_WRIST
    world, visible, hands = rest_landmarks(rig)
    world = world.copy()
    sh, el, wr = (L_SHOULDER, L_ELBOW, L_WRIST) if side == "Left" else (R_SHOULDER, R_ELBOW, R_WRIST)
    upper = np.linalg.norm(world[0, el] - world[0, sh])
    fore = np.linalg.norm(world[0, wr] - world[0, el])
    world[0, el] = world[0, sh] + [0., -upper, 0.]
    world[0, wr] = world[0, el] + [0., 0., fore]
    pts, f = hands[side]
    rel = pts[0] - pts[0, 0]
    # the hand's own frame: distal (wrist -> middle MCP), radial (little MCP -> index MCP), volar = sign * radial x distal
    distal = rel[9] / np.linalg.norm(rel[9])
    radial = rel[5] - rel[17]
    radial -= radial @ distal * distal
    radial /= np.linalg.norm(radial)
    sign = -1. if side == "Right" else 1.            # right hand: radial x distal is volar; left: dorsal (mirror)
    volar = -sign * np.cross(radial, distal)
    src = np.stack((distal, volar, np.cross(distal, volar)), axis=1)
    want_volar = np.array([0., 1., 0.]) if palm == "up" else np.array([0., -1., 0.])
    want_distal = np.array([0., 0., 1.])
    dst = np.stack((want_distal, want_volar, np.cross(want_distal, want_volar)), axis=1)
    rot = dst @ src.T
    hands = dict(hands)
    hands[side] = ((rel @ rot.T + world[0, wr])[None], f)
    return state_from_points(np.array([0.]), world, visible, hands, sample_id=f"forward-{side}-{palm}")


@needs_exports
def test_supination_and_pronation_drive_the_right_channels(rig, binding):
    """Forearm forward: palm UP is supination, palm DOWN pronation (anatomy, coordinate-checked); SUP_Flat must fire
    on palm up and PRON_UlnarHead on palm down, on both sides, and never the opposite one."""
    from signtranslator.avatar_v3.retarget import retarget_state
    for side in ("Left", "Right"):
        S = side[0]
        w = {}
        for palm in ("up", "down"):
            r = retarget_state(rig, binding, _forearm_forward_state(rig, side, palm), allow_inferred=True)
            w[palm] = dict(zip(r.shape_names, r.shape_weights[0]))
        assert w["up"][f"SUP_Flat_{S}"] > w["down"][f"SUP_Flat_{S}"], (side, w)
        assert w["down"][f"PRON_UlnarHead_{S}"] > w["up"][f"PRON_UlnarHead_{S}"], (side, w)
        assert w["up"][f"PRON_UlnarHead_{S}"] == 0. and w["down"][f"SUP_Flat_{S}"] == 0., (side, w)


@needs_exports
def test_au_sources_name_real_shapes(rig):
    from signtranslator.avatar_v3.retarget import AU_CORRECTIVES, AU_SOURCES, IDENTITY_PRESET
    targets = {t for v in AU_SOURCES.values() for t, _ in v}
    assert targets <= set(rig.shapes)
    assert set(AU_CORRECTIVES) <= set(rig.shapes) and set(IDENTITY_PRESET) <= set(rig.shapes)
    # every contract AU shape except tongue, neck, swallow and breathing is reachable from MediaPipe
    contract = {n for n in rig.shapes if n.startswith("AU_") and not n.startswith("AU_Fix")}
    unreached = contract - targets
    assert unreached == {"AU_NostrilFlare_L", "AU_NostrilFlare_R", "AU_LipTighten", "AU_LipShrugLower", "AU_CheekSuck",
                         "AU_TongueOut", "AU_TongueUp", "AU_TongueBack", "AU_NeckTense", "AU_Swallow", "AU_Breathe"}


@needs_exports
def test_au_weights_baseline_and_products(rig):
    from types import SimpleNamespace
    from signtranslator.avatar_v3.retarget import au_weights
    t = np.arange(10) / 30.
    names = ("jawOpen", "mouthFunnel", "browInnerUp")
    vals = np.zeros((10, 3, 1))
    vals[:, 0, 0] = np.linspace(.1, .9, 10)
    vals[:, 1, 0] = .5
    vals[5:, 2, 0] = .8
    face = SimpleNamespace(labels=names, values=vals, valid=np.ones((10, 3), dtype=bool))
    blink = SimpleNamespace(labels=(), values=np.zeros((10, 0, 1)), valid=np.zeros((10, 0), dtype=bool))
    w, rec = au_weights(SimpleNamespace(timestamps=t, channels=dict(face=face, blink=blink)))
    assert w["AU_JawDrop"][0] == 0. and w["AU_JawDrop"][-1] > .5                  # clip-median baseline removed
    assert np.all(w["AU_LipFunnel"] == 0.)                                         # constant: all baseline
    assert np.allclose(w["AU_Fix_JawDrop_LipFunnel"], w["AU_JawDrop"] * w["AU_LipFunnel"])
    assert w["AU_BrowInnerUp_L"][-1] == w["AU_BrowInnerUp_R"][-1] > 0
    assert set(rec["rendered_coefficients"]) == set(names)


@needs_exports
def test_check_view_is_one_to_one_and_classifies_hands(rig):
    from signtranslator.avatar_render import collision
    from signtranslator.avatar_v3.check_view import mh_name_map, mh_view
    m = mh_name_map(rig)
    assert len(set(m.values())) == len(m)
    view = mh_view(rig)
    index = {n: i for i, n in enumerate(view.bone_names)}
    for k in ("upperarm01.L", "upperarm02.L", "lowerarm01.R", "lowerarm02.R", "wrist.L", "finger1-3.R",
              "metacarpal4.L", "spine01", "spine05", "neck02", "head", "root", "eye.L"):
        assert k in index, k
    for name in view.bone_names:                                                    # every hand bone counts as hand
        orig = rig.bone_names[index[name]]
        if any(orig.startswith(p) for p in ("thumb", "index", "middle", "ring", "pinky", "thenar", "hypothenar", "web")):
            assert name.startswith(collision.HAND_PREFIXES), (orig, name)
    # MakeHuman's spine counts from the top: spine01 is UE's spine_05
    assert rig.bone_names[index["spine01"]] == "spine_05" and rig.bone_names[index["root"]] == "pelvis"


@needs_exports
def test_collision_correction_runs_and_keeps_hand_rotation(rig, binding):
    from signtranslator.avatar_render.collision import apply_correction, build_field
    from signtranslator.avatar_v3.check_view import mh_view
    from signtranslator.avatar_v3.retarget import retarget_state
    from signtranslator.avatar_render.retarget_check import state_from_points
    from signtranslator.avatar_v3.retarget import rest_landmarks
    from signtranslator.data_engineering.video_landmarks import R_ELBOW, R_WRIST
    world, visible, hands = rest_landmarks(rig)
    # bring the right wrist into the chest (behind the body surface)
    target = np.array([0., 4.0, -0.5])
    shift = target - world[0, R_WRIST]
    world = world.copy()
    world[0, R_WRIST] += shift
    world[0, R_ELBOW] += shift * .4
    p, f = hands["Right"]
    hands = dict(hands, Right=(p + shift, f))
    state = state_from_points(np.array([0.]), world, visible, hands)
    r = retarget_state(rig, binding, state, allow_inferred=True)
    view = mh_view(rig)
    corrected, rec = apply_correction(view, build_field(view), r)
    h = rig.index()["hand_r"]
    assert np.allclose(corrected.target_globals[:, h], r.target_globals[:, h], atol=1e-9)
    assert rec["moved"]["R"]["frames_depth_moved"] == 1


# ---------------------------------------------------------------------------------------------------- render-side

def test_render_v3_cli_is_opt_in_and_pins_code():
    import ast
    import render_avatar_v3 as rv
    assert all((ROOT / f).exists() for f in rv.CODE_FILES)
    # every repository module render_avatar_v3 and the v3 package import is covered by the code digest
    imported = set()
    for f in ("scripts/render_avatar_v3.py", *[str(p.relative_to(ROOT)) for p in (ROOT / "signtranslator" / "avatar_v3").glob("*.py")]):
        for node in ast.walk(ast.parse((ROOT / f).read_text())):
            if isinstance(node, ast.ImportFrom) and node.module and node.level:
                base = "signtranslator/avatar_v3" if f.startswith("signtranslator") else "scripts"
                parts = base.split("/")[:len(base.split("/")) - (node.level - 1)]
                imported.add("/".join(parts + node.module.split(".")) + ".py")
            elif isinstance(node, ast.Import):
                for n in node.names:
                    if (ROOT / "scripts" / f"{n.name}.py").exists():
                        imported.add(f"scripts/{n.name}.py")
    imported = {i for i in imported if (ROOT / i).exists()}
    assert imported <= set(rv.CODE_FILES), sorted(imported - set(rv.CODE_FILES))
    assert len(rv.code_digest()) == 64
    assert rv.RENDER_SETTINGS["quality"]["bulk"]["engine"] == "BLENDER_EEVEE"


@needs_exports
def test_rest_hands_hanging_straight_down_are_in_frame(rig, binding):
    """Independent of the demo states the frame was sized on: both arms hanging straight down with the hands in line
    (the lowest rest position) keep all 42 hand landmarks and every hand vertex inside render_avatar_v3's frame."""
    import render_avatar_v3 as rv
    from signtranslator.avatar_render.retarget_check import state_from_points
    from signtranslator.avatar_v3.retarget import rest_landmarks, retarget_state
    from signtranslator.data_engineering.video_landmarks import L_ELBOW, L_SHOULDER, L_WRIST, R_ELBOW, R_SHOULDER, R_WRIST
    world, visible, hands = rest_landmarks(rig)
    world = world.copy()
    hands = dict(hands)
    for side, (sh, el, wr) in (("Left", (L_SHOULDER, L_ELBOW, L_WRIST)), ("Right", (R_SHOULDER, R_ELBOW, R_WRIST))):
        up, fo = (np.linalg.norm(world[0, b] - world[0, a]) for a, b in ((sh, el), (el, wr)))
        old_wrist = world[0, wr].copy()
        world[0, el] = world[0, sh] + [0., -up, 0.]
        world[0, wr] = world[0, el] + [0., -fo, 0.]
        pts, f = hands[side]
        rel = pts[0] - old_wrist
        d = rel[9] / np.linalg.norm(rel[9])                          # turn the hand so it points straight down
        from signtranslator.avatar_render.retarget import _swing
        rot = _swing(d[None], np.array([[0., -1., 0.]]))[0]
        hands[side] = ((rel @ rot.T + world[0, wr])[None], f)
    state = state_from_points(np.array([0.]), world, visible, hands, sample_id="arms-hanging")
    r = retarget_state(rig, binding, state, allow_inferred=True)
    g, parts = rv.pose_frames(rig, r.local_rotations, r.shape_names, r.shape_weights)
    assert g[0, rig.index()["hand_l"], 1, 3] < -.5                     # the hands really hang low (wrist at the hip)
    from signtranslator.avatar_v3.hands import hand_points, tip_offsets
    assert hand_points(rig, tip_offsets(rig), g, "Left")[0, :, 1].min() < -2.   # fingertips at mid-thigh
    out = rv.hands_in_frame(rig, parts, g, 768)
    assert out["all_42_landmarks_in_frame_every_frame"]
    assert out["left"]["frames_vertex_outside"] == 0 and out["right"]["frames_vertex_outside"] == 0


@needs_exports
def test_skin_pivots_move_joints_proximally_and_keep_the_mesh(rig):
    """The skin-derived re-seat: rest mesh and weights unchanged; every re-seated joint moves proximally along its own
    segment (never past the previous joint), by 0.5-2 cm; each half joint keeps sharing its joint's pivot; bones
    that are not re-seated keep their heads."""
    from signtranslator.avatar_v3.rig import build_rig, reseated
    skin = build_rig(finger_pivots="skin")
    assert torch_equal(skin.rest_vertices, rig.rest_vertices) and torch_equal(skin.weights, rig.weights)
    a, b = rig.rest_globals.numpy(), skin.rest_globals.numpy()
    idx = rig.index()
    moved = set()
    for s in "lr":
        for finger, bone in reseated("skin"):
            k = int(bone[-1])
            i = idx[f"{bone}_{s}"]
            prev = idx[f"{finger}_0{k - 1}_{s}"]
            seg = a[i, :3, 3] - a[prev, :3, 3]
            step = b[i, :3, 3] - a[i, :3, 3]
            assert .05 < np.linalg.norm(step) < .2, (bone, s, np.linalg.norm(step))          # 0.5-2 cm
            assert np.linalg.norm(np.cross(step, seg)) < 1e-6 * np.linalg.norm(seg) and step @ seg < 0   # along, back
            assert np.linalg.norm(b[i, :3, 3] - b[prev, :3, 3]) > .1 and (b[i, :3, 3] - a[prev, :3, 3]) @ seg > 0  # past the previous joint
            half = f"{bone}_half_{s}"
            if half in idx:
                assert np.allclose(b[idx[half], :3, 3], b[i, :3, 3]), half
                moved.add(idx[half])
            moved.add(i)
    others = [j for j in range(len(rig.bone_names)) if j not in moved]
    assert np.allclose(a[others, :3, 3], b[others, :3, 3], atol=1e-12)
    assert skin.record["finger_pivots"] == "skin" and rig.record["finger_pivots"] == "package"


def torch_equal(x, y) -> bool:
    import torch
    return bool(torch.equal(x, y))


@needs_exports
def test_skin_pivot_is_the_half_share_crossing(rig):
    """Recompute the rotation share (the moved bone's subtree, its half helper at 1/2, over the finger chain) of hand
    vertices within 2 mm of the plane through each right-hand re-seated PIP, across the finger: about 1/2 at the
    re-seated pivot, above 0.8 at the package pivot (where the skin has already bent)."""
    from signtranslator.avatar_v3.rig import build_rig
    skin = build_rig(finger_pivots="skin")
    idx = rig.index()
    a, b = rig.parts["hands"]
    V, W = rig.rest_vertices.numpy()[a:b], rig.weights.numpy()[a:b]
    names = rig.bone_names
    chain = [j for j, n in enumerate(names) if n.startswith("index_") and n.endswith("_r")]
    side = [idx["index_02_r"], idx["index_03_r"]]
    half = idx["index_02_half_r"]
    p_new = skin.rest_globals.numpy()[idx["index_02_r"], :3, 3]
    p_old = rig.rest_globals.numpy()[idx["index_02_r"], :3, 3]
    axis = p_old - rig.rest_globals.numpy()[idx["index_01_r"], :3, 3]
    axis /= np.linalg.norm(axis)

    def share_at(p):
        t = (V - p) @ axis
        near = (np.abs(t) < .02) & (np.linalg.norm((V - p) - np.outer(t, axis), axis=1) < .25) & (W[:, chain].sum(1) > .5)
        return float(((W[near][:, side].sum(1) + .5 * W[near, half]) / W[near][:, chain].sum(1)).mean())
    assert abs(share_at(p_new) - .5) < .12, share_at(p_new)
    assert share_at(p_old) > .8, share_at(p_old)          # at the package pivot the skin has already bent
    for f in ("middle", "ring", "pinky"):                  # the other fingers' PIPs too
        side = [idx[f"{f}_02_r"], idx[f"{f}_03_r"]]
        half = idx[f"{f}_02_half_r"]
        chain = [j for j, n in enumerate(names) if n.startswith(f"{f}_") and n.endswith("_r")]
        p_new = skin.rest_globals.numpy()[idx[f"{f}_02_r"], :3, 3]
        p_old = rig.rest_globals.numpy()[idx[f"{f}_02_r"], :3, 3]
        axis = p_old - rig.rest_globals.numpy()[idx[f"{f}_01_r"], :3, 3]
        axis /= np.linalg.norm(axis)
        assert abs(share_at(p_new) - .5) < .15 and share_at(p_old) > .75, (f, share_at(p_new), share_at(p_old))
