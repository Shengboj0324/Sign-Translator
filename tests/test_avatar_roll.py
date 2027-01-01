"""RC0 forearm roll fix (opt-in, ``signtranslator/avatar_roll``): the wrap, the anatomical limit, RC0's θ reproduced exactly,
only the roll channel changes (every joint position and every other bone's world rotation kept), RC0's avatar untouched."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from signtranslator.avatar_roll import forearm_roll as FR  # noqa: E402

INTAKE = ROOT / "Sign Translator Stage Documentation" / "evidence" / "w1-w2-2026-09-26" / "source-intake"
RC0_AVATAR_DIGEST = "5ea19db370026a160479e92528543e839eb7f0bc209c30fe402c85fc5cb6ce64"
LO, HI = np.radians(FR.ROLL_RANGE_DEG[0]), np.radians(FR.ROLL_RANGE_DEG[1])
REST_DEG = -9.1445                                         # the default rig's rest hand roll (test_rest_anatomical_roll...)
MAX_SHARE_DEG = FR.SHARE * max(abs(FR.ROLL_RANGE_DEG[0] - REST_DEG), abs(FR.ROLL_RANGE_DEG[1] - REST_DEG)) + 1e-6


# ----------------------------------------------------------------------------------------------------- pure functions

def test_wrap_is_the_nearest_equivalent():
    x = np.array([0., np.pi - 1e-9, np.pi, -np.pi, 3 * np.pi, -3 * np.pi, 2 * np.pi + .3, -2 * np.pi - .3, 7.5, -7.5, 1e4])
    w = FR.wrap(x)
    assert ((w >= -np.pi) & (w < np.pi)).all()
    k = (x - w) / (2 * np.pi)
    assert np.allclose(k, np.round(k), atol=1e-9)
    assert np.allclose(FR.wrap(np.array([2 * np.pi + .3, -2 * np.pi - .3])), [.3, -.3])


def test_limit_roll_keeps_inside_frames_bit_for_bit():
    a = np.random.default_rng(0).uniform(LO, HI, 500)
    assert np.array_equal(FR.limit_roll(a), a)


def test_limit_roll_holds_the_end_it_left_by_through_the_far_side():
    # supinate past +87, go on round through +-180 (wrapped: -179 ... -100), come back: the whole excursion holds +87
    deg = np.array([60., 86., 100., 150., 179., -179., -150., -100., -150., 179., 120., 80., 40.])
    out = np.degrees(FR.limit_roll(np.radians(deg)))
    assert np.allclose(out, [60., 86., 87., 87., 87., 87., 87., 87., 87., 87., 87., 80., 40.])
    # pronation mirrors it
    deg = np.array([-50., -79., -90., -179., 179., 100., -120., -60.])
    assert np.allclose(np.degrees(FR.limit_roll(np.radians(deg))), [-50., -79., -80., -80., -80., -80., -80., -60.])


def test_limit_roll_reentry_from_the_other_side_and_clip_start_outside():
    deg = np.array([80., 100., -170., -120., -70.])            # left by +87, came back in by -80: the re-entry is the roll's own
    assert np.allclose(np.degrees(FR.limit_roll(np.radians(deg))), [80., 87., 87., 87., -70.])
    assert np.isclose(np.degrees(FR.limit_roll(np.radians([95.]))[0]), 87.)      # nearer end on the circle
    assert np.isclose(np.degrees(FR.limit_roll(np.radians([-95.]))[0]), -80.)
    assert np.isclose(np.degrees(FR.limit_roll(np.radians([-170.]))[0]), -80.)   # 90 deg from -80, 103 from +87
    assert np.isclose(np.degrees(FR.limit_roll(np.radians([175.]))[0]), 87.)


def test_limit_roll_non_finite_frames_pass_and_change_nothing():
    deg = np.array([80., np.nan, 100., np.inf, 120., 10.])
    out = np.degrees(FR.limit_roll(np.radians(deg)))
    assert np.isnan(out[1]) and np.isnan(out[3])
    assert np.allclose(out[[0, 2, 4, 5]], [80., 87., 87., 10.])


def test_limit_roll_holds_the_end_crossed_the_short_way_after_a_big_jump():
    # one frame jumps 100 deg from 0: it left by +87 (the short way), not by -80 (the end nearer the last in-range roll)
    assert np.allclose(np.degrees(FR.limit_roll(np.radians([0., 100., 60.]))), [0., 87., 60.])
    assert np.allclose(np.degrees(FR.limit_roll(np.radians([10., -100., -100., -70.]))), [10., -80., -80., -70.])
    # from 80 to -170 the short way is +110 (through +87 and 180)
    assert np.allclose(np.degrees(FR.limit_roll(np.radians([80., -170.]))), [80., 87.])


def test_limit_roll_agrees_with_avatar_v3_when_no_frame_jumps_past_the_midpoint():
    """Avatar v3 holds the end nearer the last in-range roll; the two rules differ only after a jump over 83.5 deg."""
    from signtranslator.avatar_v3.retarget import ROLL_RANGE_DEG, limit_roll as v3_limit
    assert tuple(ROLL_RANGE_DEG) == tuple(FR.ROLL_RANGE_DEG)
    rng = np.random.default_rng(1)
    for _ in range(50):
        a = FR.wrap(np.cumsum(rng.uniform(-np.radians(80.), np.radians(80.), 200)) + rng.uniform(-np.pi, np.pi))
        assert np.array_equal(FR.limit_roll(a), v3_limit(a))


def test_roll_plan_passes_non_finite_frames():
    out = FR.roll_plan(np.array([.1, np.nan, 7., np.inf]), "R", np.radians(REST_DEG))
    assert out[0] == .1 and np.isnan(out[1]) and np.isnan(out[3]) and np.isclose(out[2], 7. - 2 * np.pi)


def test_limit_roll_refuses_a_range_without_rest():
    with pytest.raises(ValueError):
        FR.limit_roll(np.zeros(3), (10., 80.))


@pytest.mark.parametrize("side", ["L", "R"])
def test_roll_plan_in_range_bit_for_bit_and_long_way_equivalent(side):
    rest = np.radians(REST_DEG)
    rng = np.random.default_rng(2)
    sign = FR.SIDE_SIGN[side]
    anatomical = rng.uniform(LO + 1e-6, HI - 1e-6, 400)
    theta = sign * (anatomical - rest)
    theta = theta[(theta >= -np.pi) & (theta < np.pi)]
    assert np.array_equal(FR.roll_plan(theta, side, rest), theta)                     # nothing to fix: the same bits
    for k in (1., -1., 2., -3.):                                                          # the same roll, the long way round
        assert np.allclose(FR.roll_plan(theta + 2 * np.pi * k, side, rest), theta, atol=1e-12)


@pytest.mark.parametrize("side", ["L", "R"])
def test_roll_plan_long_clip_no_drift(side):
    rest = np.radians(REST_DEG)
    rng = np.random.default_rng(3)
    theta = np.cumsum(rng.normal(0., .5, 20000))                 # a random walk over many turns
    out = FR.roll_plan(theta, side, rest)
    anatomical = rest + FR.SIDE_SIGN[side] * out
    assert (anatomical >= LO - 1e-12).all() and (anatomical <= HI + 1e-12).all()
    inside = (rest + FR.SIDE_SIGN[side] * FR.wrap(theta) >= LO) & (rest + FR.SIDE_SIGN[side] * FR.wrap(theta) <= HI)
    assert np.allclose(out[inside], FR.wrap(theta)[inside], atol=1e-12)                 # every in-range frame is its own roll
    assert inside.mean() > .3 and (~inside).mean() > .3


# ----------------------------------------------------------------------------------------------------- on the rig

needs_rig = pytest.mark.skipif(not (INTAKE / "makehuman").exists(), reason="MakeHuman assets not present")


@pytest.fixture(scope="module")
def rig():
    from signtranslator.avatar_render.makehuman import load_makehuman_rig
    return load_makehuman_rig(INTAKE / "makehuman")


@pytest.fixture(scope="module")
def binding(rig):
    from signtranslator.avatar_render.retarget import build_retarget_binding
    return build_retarget_binding(rig)


def rolled_state(rig, rolls: dict, fps: float = 24.):
    """Rest landmarks with each hand turned about its own forearm axis (elbow -> wrist), around the wrist, by ``rolls[side]``
    (T,) radians per frame: a controlled forearm roll."""
    from scipy.spatial.transform import Rotation
    from signtranslator.avatar_render.retarget import rest_landmarks
    from signtranslator.avatar_render.retarget_check import state_from_points
    from signtranslator.data_engineering.video_landmarks import L_ELBOW, L_WRIST, R_ELBOW, R_WRIST
    world, visible, hands = rest_landmarks(rig)
    frames = len(next(iter(rolls.values())))
    world, visible = np.repeat(world, frames, 0), np.repeat(visible, frames, 0)
    out = {}
    for side, (elbow, wrist) in (("Left", (L_ELBOW, L_WRIST)), ("Right", (R_ELBOW, R_WRIST))):
        points, _ = hands[side]
        axis = world[0, wrist] - world[0, elbow]
        axis = axis / np.linalg.norm(axis)
        angles = np.asarray(rolls.get(side[0], np.zeros(frames)), dtype=np.float64)
        turn = Rotation.from_rotvec(axis[None] * angles[:, None]).as_matrix()
        centre = points[0, 0]
        out[side] = (np.einsum("tij,nj->tni", turn, points[0] - centre) + centre, np.ones(frames, dtype=bool))
    return state_from_points(np.arange(frames) / fps, world, visible, out, sample_id="synthetic-forearm-roll")


def _fk(rig, local):
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    return forward_kinematics(rig, local)


def _check_only_roll_changed(rig, before, after):
    index = {n: i for i, n in enumerate(rig.bone_names)}
    allowed_world = {index["lowerarm02.L"], index["lowerarm02.R"]}
    allowed_local = allowed_world | {index["wrist.L"], index["wrist.R"]}
    ga, gb = _fk(rig, before.local_rotations), _fk(rig, after.local_rotations)
    assert np.abs(ga[..., :3, 3] - gb[..., :3, 3]).max() < 1e-9                        # every joint position (source units)
    rot = np.abs(ga[..., :3, :3] - gb[..., :3, :3]).max(axis=(0, 2, 3))
    assert set(np.flatnonzero(rot > 1e-9)) <= allowed_world
    assert np.abs(ga[..., :3, 1] - gb[..., :3, 1]).max() < 1e-9                        # every bone direction, lowerarm02's too
    loc = np.abs(before.local_rotations - after.local_rotations).max(axis=(0, 2, 3))
    assert set(np.flatnonzero(loc > 0.)) <= allowed_local
    tw = np.abs(before.target_globals - after.target_globals).max(axis=(0, 2, 3))
    assert set(np.flatnonzero(tw > 0.)) <= allowed_world


def _share(rig, motion, side):
    """The roll lowerarm02 actually carries relative to lowerarm01, from the output (radians, wrapped)."""
    from signtranslator.avatar_render.retarget import _twist_about
    index = {n: i for i, n in enumerate(rig.bone_names)}
    rest = rig.rest_globals.numpy()[:, :3, :3]
    f1, f2 = index[f"lowerarm01.{side}"], index[f"lowerarm02.{side}"]
    g = motion.target_globals
    rel = np.swapaxes(g[:, f1], -1, -2) @ g[:, f2] @ rest[f2].T @ rest[f1]
    return FR.wrap(_twist_about(rel, np.array([0., 1., 0.])))


@needs_rig
def test_rest_anatomical_roll_is_near_neutral_and_mirrored(rig):
    left, right = FR.rest_anatomical_roll(rig, "L"), FR.rest_anatomical_roll(rig, "R")
    assert np.isclose(left, right, atol=1e-9)
    assert np.isclose(np.degrees(right), REST_DEG, atol=1e-3)       # the default rig's rest hand: 9 deg pronated from thumb-up


@needs_rig
def test_rc0_theta_is_reproduced_bit_for_bit(rig, binding, monkeypatch):
    from signtranslator.avatar_render import retarget as R
    seen = []
    original = R._twist_about

    def spy(rotation, axis):
        out = original(rotation, axis)
        seen.append(out.copy())
        return out
    monkeypatch.setattr(R, "_twist_about", spy)
    t = np.linspace(0., 4 * np.pi, 97)
    state = rolled_state(rig, {"L": t, "R": -1.3 * t})
    motion = R.retarget_state(rig, binding, state, allow_inferred=True)
    monkeypatch.setattr(R, "_twist_about", original)
    assert len(seen) == 2
    for side, theta in zip("LR", seen):                  # SIDES order: Left, Right
        assert np.array_equal(FR.rc0_forearm_twist(rig, motion.target_globals, side), theta)


@needs_rig
@pytest.mark.parametrize("name", ["fast_pronation", "through_wrap", "static_in_range", "static_near_180", "rest"])
def test_fix_changes_only_the_roll_channel(rig, binding, name):
    from signtranslator.avatar_render.retarget import retarget_state
    t = np.arange(120)
    rolls = dict(
        fast_pronation={"L": np.radians(np.clip(t * -25., -170., 0.)), "R": np.radians(np.clip(t * 25., 0., 170.))},
        through_wrap={"L": np.radians(t * 9.), "R": np.radians(-t * 7.)},
        static_in_range={"L": np.full(len(t), .8), "R": np.full(len(t), -.5)},
        static_near_180={"L": np.full(len(t), np.radians(179.)), "R": np.full(len(t), np.radians(-179.))},
        rest={"L": np.zeros(len(t)), "R": np.zeros(len(t))})[name]
    motion = retarget_state(rig, binding, rolled_state(rig, rolls), allow_inferred=True)
    fixed, record = FR.fix_forearm_roll(rig, motion)
    _check_only_roll_changed(rig, motion, fixed)
    for side in "LR":
        rest = FR.rest_anatomical_roll(rig, side)
        theta = FR.rc0_forearm_twist(rig, motion.target_globals, side)
        want = FR.SHARE * FR.roll_plan(theta, side, rest)
        assert np.allclose(FR.wrap(_share(rig, fixed, side) - want), 0., atol=1e-7)        # lowerarm02 carries the fixed share
        assert (np.abs(np.degrees(_share(rig, fixed, side))) <= MAX_SHARE_DEG).all()
        anatomical = np.degrees(rest + FR.SIDE_SIGN[side] * FR.roll_plan(theta, side, rest))
        assert (anatomical >= FR.ROLL_RANGE_DEG[0] - 1e-6).all() and (anatomical <= FR.ROLL_RANGE_DEG[1] + 1e-6).all()
        share = np.degrees(_share(rig, fixed, side))
        assert (np.abs(np.diff(share)) <= 90.).all()                                        # never RC0's 180 deg snap
    if name == "rest":
        assert all(record["sides"][s]["changed_frames"] == 0 for s in "LR")
        assert np.array_equal(fixed.local_rotations, motion.local_rotations)


@needs_rig
def test_fix_is_refused_twice_and_on_another_motion(rig, binding):
    from signtranslator.avatar_render.retarget import retarget_state
    t = np.arange(20)
    motion = retarget_state(rig, binding, rolled_state(rig, {"L": t * .3, "R": -t * .3}), allow_inferred=True)
    fixed, _ = FR.fix_forearm_roll(rig, motion)
    with pytest.raises(ValueError):
        FR.fix_forearm_roll(rig, fixed)
    other = retarget_state(rig, binding, rolled_state(rig, {"L": t[:10] * .3, "R": t[:10] * 0.}), allow_inferred=True)
    with pytest.raises(ValueError):
        FR.fix_forearm_roll(rig, motion, source=other)


def hand_in_torso_state(rig, rolls: dict, fps: float = 24.):
    """Both hands pushed into the belly (upper arm down, forearm pointing at the midline and back), the wrist flexed 35 deg, each
    hand turned about its forearm by ``rolls[side]``: the collision correction must move them."""
    from scipy.spatial.transform import Rotation
    from signtranslator.avatar_render.retarget import _swing, rest_landmarks
    from signtranslator.avatar_render.retarget_check import state_from_points
    from signtranslator.data_engineering.video_landmarks import L_ELBOW, L_SHOULDER, L_WRIST, R_ELBOW, R_SHOULDER, R_WRIST
    world, visible, hands = rest_landmarks(rig)
    frames = len(next(iter(rolls.values())))
    world = world.copy()
    out = {}
    unit = lambda v: v / np.linalg.norm(v)                                                   # noqa: E731
    for side, (sh, el, wr) in (("Left", (L_SHOULDER, L_ELBOW, L_WRIST)), ("Right", (R_SHOULDER, R_ELBOW, R_WRIST))):
        s_, e_, w_ = world[0, sh], world[0, el], world[0, wr]
        points, _ = hands[side]
        elbow = s_ + np.linalg.norm(e_ - s_) * unit(np.array([0., -1., -.15]))
        fore = unit(np.array([-np.sign(s_[0]), 0., -.25]))
        wrist = elbow + np.linalg.norm(w_ - e_) * fore
        swing = _swing(unit(w_ - e_), fore).reshape(3, 3)
        flex = Rotation.from_rotvec(unit(np.cross(fore, [0., 1., 0.])) * np.radians(35.)).as_matrix()   # wrist flexion:
        moved = (points[0] - w_) @ swing.T @ flex.T + wrist           # a pure twist would be untouched by the forearm's swing
        world[0, el], world[0, wr] = elbow, wrist
        turn = Rotation.from_rotvec(fore[None] * np.asarray(rolls[side[0]], dtype=np.float64)[:, None]).as_matrix()
        out[side] = (np.einsum("tij,nj->tni", turn, moved - wrist) + wrist, np.ones(frames, dtype=bool))
    world, visible = np.repeat(world, frames, 0), np.repeat(visible, frames, 0)
    return state_from_points(np.arange(frames) / fps, world, visible, out, sample_id="synthetic-hand-in-torso")


@pytest.fixture(scope="module")
def field(rig):
    from signtranslator.avatar_render.collision import build_field
    from signtranslator.avatar_render.makehuman_wardrobe import load_wardrobe
    return build_field(rig, drawn=load_wardrobe(INTAKE / "makehuman-system-assets", rig).attachments)


@needs_rig
def test_fix_after_the_collision_correction_keeps_every_joint(rig, binding, field):
    """The candidate placement: the correction runs on RC0's retarget (and moves the hands); the fix then turns lowerarm02 only,
    by half of the roll planned from the uncorrected retarget's θ (the one RC0 applied)."""
    import render_avatar_roll as RR
    from signtranslator.avatar_render.collision import apply_correction
    from signtranslator.avatar_render.retarget import retarget_state
    t = np.arange(40)
    motion = retarget_state(rig, binding, hand_in_torso_state(rig, {"L": np.radians(t * 9.), "R": np.radians(-t * 7.)}),
                            allow_inferred=True)
    corrected, record = apply_correction(rig, field, motion)
    assert all(record["moved"][s]["frames_depth_moved"] > 0 for s in "LR")
    fixed, roll = FR.fix_forearm_roll(rig, corrected, source=motion)
    _check_only_roll_changed(rig, corrected, fixed)
    assert roll["computed_on"] == "source"
    drawn_offset = 0.
    for side in "LR":
        rest = FR.rest_anatomical_roll(rig, side)
        source_theta = FR.rc0_forearm_twist(rig, motion.target_globals, side)
        corrected_theta = FR.rc0_forearm_twist(rig, corrected.target_globals, side)
        drawn_offset = max(drawn_offset, float(np.abs(FR.wrap(corrected_theta - source_theta)).max()))
        want = FR.SHARE * FR.roll_plan(source_theta, side, rest)
        assert np.allclose(FR.wrap(_share(rig, fixed, side) - want), 0., atol=1e-7)
    assert drawn_offset > 1e-6                          # the correction did change the drawn twist: source matters
    # a motion with the same clock and sample id that is not this one's source (as the unfiltered retarget would be)
    other = retarget_state(rig, binding, hand_in_torso_state(rig, {"L": np.radians(t * 9. + 1.), "R": np.radians(-t * 7.)}),
                           allow_inferred=True)
    assert other.sample_id == motion.sample_id and np.array_equal(other.clock, motion.clock)
    with pytest.raises(ValueError):
        FR.fix_forearm_roll(rig, corrected, source=other)
    # the wrapper's correction is exactly the correction followed by the fix, with the fixed-pose measures added
    wrapped, wrapped_record = RR.with_roll(apply_correction)(rig, field, motion)
    assert np.array_equal(wrapped.local_rotations, fixed.local_rotations)
    assert np.array_equal(wrapped.target_globals, fixed.target_globals)
    assert wrapped_record["forearm_roll"] == roll
    assert {"after_forearm_roll", "hidden_after_forearm_roll", "cover_by_other_limb_after_forearm_roll"} <= set(wrapped_record)
    assert wrapped_record["moved"] == record["moved"]


@needs_rig
@pytest.mark.parametrize("side", ["L", "R"])
def test_anatomical_sign_matches_the_palm(rig, binding, side):
    """Supination turns the palm up, pronation down (forearm near horizontal at rest): the sign convention, from geometry."""
    from signtranslator.avatar_render.retarget import retarget_state
    rest = FR.rest_anatomical_roll(rig, side)
    sign = FR.SIDE_SIGN[side]
    anatomical = np.radians([80., -75.])
    rolls = {side: sign * (anatomical - rest), ("R" if side == "L" else "L"): np.zeros(2)}
    motion = retarget_state(rig, binding, rolled_state(rig, rolls), allow_inferred=True)
    g = _fk(rig, motion.local_rotations)
    index = {n: i for i, n in enumerate(rig.bone_names)}
    head = lambda b: g[:, index[f"{b}.{side}"], :3, 3]                                      # noqa: E731
    radial, distal = head("finger2-1") - head("finger5-1"), head("finger3-1") - head("wrist")
    volar = sign * np.cross(radial, distal)
    up = volar[:, 1] / np.linalg.norm(volar, axis=-1)
    assert up[0] > .5 and up[1] < -.5
    theta = FR.rc0_forearm_twist(rig, motion.target_globals, side)
    assert np.allclose(np.degrees(rest + sign * FR.wrap(theta)), [80., -75.], atol=.5)


@needs_rig
def test_fix_removes_the_long_way_frames(rig, binding):
    """A roll that RC0 sends the long way round on some frames: after the fix no lowerarm02 share exceeds the range's half."""
    from signtranslator.avatar_render.retarget import retarget_state
    t = np.arange(150)
    motion = retarget_state(rig, binding, rolled_state(rig, {"L": np.radians(80. * np.sin(t / 7.)),
                                                             "R": np.radians(170. * np.sin(t / 11.))}), allow_inferred=True)
    fixed, record = FR.fix_forearm_roll(rig, motion)
    for side in "LR":
        theta = FR.rc0_forearm_twist(rig, motion.target_globals, side)
        share = np.degrees(_share(rig, fixed, side))
        assert np.abs(share).max() <= MAX_SHARE_DEG
        # the rc0 share (wrapped) equals the fix's wherever RC0's theta was already the nearest and in range
        same = (np.abs(theta) < np.pi) & (np.abs(FR.roll_plan(theta, side, FR.rest_anatomical_roll(rig, side)) - theta) == 0.)
        assert np.allclose(FR.wrap(_share(rig, motion, side))[same], np.radians(share)[same], atol=1e-9)
        assert record["sides"][side]["long_way_frames"] == int((np.abs(theta) > np.pi).sum())


# ----------------------------------------------------------------------------------------------------- RC0 untouched

def test_rc0_avatar_closure_and_pins_are_untouched():
    import rc_translate
    assert rc_translate.avatar_code_digest() == RC0_AVATAR_DIGEST
    files = [str(f.resolve().relative_to(ROOT)) for f in rc_translate.avatar_code_files(ROOT)]
    assert not any("avatar_roll" in f or "render_avatar_roll" in f for f in files)
    for name, count in (("candidate_v4_code_pins.json", 177), ("candidate_v5_code_pins.json", 185),
                        ("candidate_v6_code_pins.json", 8)):
        pins = json.loads((ROOT / "configs" / "rc0" / name).read_text())
        pins = pins.get("files", pins)
        assert len(pins) == count
        assert not [f for f, h in pins.items() if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != h]


def test_wrapper_installs_once_and_names_the_fix(monkeypatch):
    import render_avatar as ra
    import render_avatar_roll as rr
    from signtranslator.avatar_render import collision
    monkeypatch.setattr(collision, "apply_correction", collision.apply_correction)
    monkeypatch.setattr(ra, "render_options_for", ra.render_options_for)
    plain = ra.render_options_for()
    rr.install()
    patched = collision.apply_correction
    rr.install()
    assert collision.apply_correction is patched and getattr(patched, "forearm_roll", False)
    options = ra.render_options_for()
    assert options["forearm_roll"] == dict(version=FR.VERSION, range_deg=list(FR.ROLL_RANGE_DEG), share=FR.SHARE)
    assert {k: v for k, v in options.items() if k != "forearm_roll"} == plain
