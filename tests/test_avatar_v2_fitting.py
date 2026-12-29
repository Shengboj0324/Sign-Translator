"""Avatar v2: hinge-axis calibration, anatomical limits (both hands), relational thumb (D3) terms, relations mask."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_hinge_axis_recovers_known_axes_including_thumb_like_ones():
    from signtranslator.avatar_v2.axes import hinge_axis
    rng = np.random.default_rng(11)
    for tilt in (10., 35., 84., 105.):                                 # finger-like and thumb-like (near z) axes
        e = np.array([np.cos(np.radians(tilt)), 0.2, np.sin(np.radians(tilt))])
        e /= np.linalg.norm(e)
        sign = np.where(rng.random(4000) < 0.8, 1., -1.)                # 80% flexion, 20% extension samples
        samples = sign[:, None] * e + rng.normal(0, 0.25, (4000, 3))
        samples /= np.linalg.norm(samples, axis=1, keepdims=True)
        got = hinge_axis(samples)
        assert np.degrees(np.arccos(np.clip(got @ e, -1, 1))) < 2., tilt


def test_joint_angles_read_a_known_rotation():
    from scipy.spatial.transform import Rotation
    from signtranslator.avatar_v2.axes import anatomical_frames, joint_angles
    pts = np.zeros((1, 21, 3))
    pts[0, 5], pts[0, 17], pts[0, 9] = [0.5, 1., 0.], [-0.4, 0.9, 0.], [0., 1., 0.]
    pts[0, 6] = pts[0, 5] + [0., 0.4, 0.]                               # index proximal along the palm's y
    axis = np.array([np.cos(0.3), 0., np.sin(0.3)])                     # an oblique hinge in the parent frame
    frame = anatomical_frames(pts, (5, 6))[0]
    yv = np.array([0., 1., 0.])
    rest_dir = yv - (yv @ axis) * axis
    rest_dir /= np.linalg.norm(rest_dir)
    child = Rotation.from_rotvec(0.9 * axis).apply(rest_dir)            # flexed 0.9 rad about the hinge
    pts[0, 7] = pts[0, 6] + 0.25 * (frame @ child)
    a, b = joint_angles(pts, "finger2-2", axis)
    assert abs(a[0] - 0.9) < 1e-9 and abs(b[0]) < 1e-9


@pytest.fixture(scope="module")
def v2():
    for p in (str(ROOT), str(ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        import avatar_v2_build as B
        rig, _ = B.load_v2()
    except Exception as error:                                         # rig assets absent on this machine
        pytest.skip(f"rig unavailable: {error!r}")
    return rig


def _fitter_at_rest(rig, side, options):
    from signtranslator.hand_transfer.anatomical import HandFitter, HandSkeleton
    sk = HandSkeleton.from_rig(rig, side)
    f = HandFitter(sk, options)
    rest = rig.rest_globals.numpy()
    ids = [sk.rig_index[n] for n in sk.names]
    base = np.tile(np.eye(3), (1, len(ids), 1, 1))
    return f, base, rest[None, ids[0], :3, :3], rest[None, ids[0], :3, 3]


def test_anatomical_limits_penalise_both_hands_alike(v2):
    """A limit range the rest pose violates gives the same penalty on the right hand and on the left (its mirror)."""
    from signtranslator.hand_transfer.anatomical import FitOptions
    cal = json.loads((ROOT / "configs" / "avatar_v2" / "hand_axes_v1.json").read_text())["joints"]
    limits = tuple((j, tuple(cal[j]["axis"]), 1.0, 1.2, -0.01, 0.01) for j in ("finger2-2", "finger1-3"))
    out = {}
    for side in ("Right", "Left"):
        opts = FitOptions(w_thumb=0., w_arch=0., limits=limits, w_limit_anat=1., w_prior_thumb=0., w_prior_fingers=0.)
        f, base, wr, wp = _fitter_at_rest(v2, side, opts)
        theta0 = f.init_params(base, wr)
        target = f.palm_points(wr, wp, f.locals(base, theta0))
        r = f.residuals(theta0, base, wr, wp, target, theta0, f.plan(target, target))
        out[side] = r[0][np.abs(r[0]) > 0]
    assert out["Right"].sum() > 0.1 and np.allclose(np.sort(out["Right"]), np.sort(out["Left"]), atol=1e-9)


def test_relational_thumb_term_places_the_thumb_against_the_fingers(v2):
    from signtranslator.hand_transfer.anatomical import FitOptions
    opts = FitOptions(w_thumb=0., w_arch=0., w_thumb_rel=1.)
    f, base, wr, wp = _fitter_at_rest(v2, "Right", opts)
    theta0 = f.init_params(base, wr)
    bent = theta0.copy()
    bent[:, :6] += np.array([.4, -.3, .3, .1, .3, 0.])                  # thumb CMC, MCP, IP
    target = f.palm_points(wr, wp, f.locals(base, bent))
    rel = np.stack([target[:, a] - target[:, b] for a, b in opts.thumb_rel_pairs], 1)
    _, loc, _ = f.fit(base, wr, wp, np.zeros_like(target), rel)
    got = f.palm_points(wr, wp, loc)
    start = f.palm_points(wr, wp, f.locals(base, theta0))

    def err(p):
        return float(np.linalg.norm((p[:, 4] - p[:, 6]) - rel[:, 0]))
    assert err(got) < 0.1 * err(start)
    with pytest.raises(ValueError):
        f.fit(base, wr, wp, target, None)                              # relations are required with w_thumb_rel


def test_frames_without_relations_keep_the_direction_copy(v2):
    import avatar_v2_build as B
    from render_avatar import INTAKE
    from signtranslator.avatar_render.makehuman_face import load_makehuman_face_units
    from signtranslator.avatar_render.retarget import build_retarget_binding, retarget_state
    from signtranslator.avatar_v2.thumb_targets import predict_relations
    from signtranslator.generation import fingerspelling as fs
    from signtranslator.hand_transfer.anatomical import FitOptions, fit_motion
    m = retarget_state(v2, build_retarget_binding(v2), fs.spell("ASY").state, allow_inferred=True,
                       face_units=load_makehuman_face_units(INTAKE / "makehuman-face", v2))
    T = len(m.local_rotations)
    rel = predict_relations(B.thumb_model(), m.canonical, "Right")
    rel[: T // 2] = np.nan
    tgt = np.zeros((T, 21, 3))
    tgt[:, 9] = [0., 1., 0.]
    out, _, info = fit_motion(v2, m, tgt, options=FitOptions(w_thumb=0., w_arch=0., w_thumb_rel=1.), relations=rel)
    assert info["frames"] == T - T // 2
    assert np.array_equal(out.local_rotations[: T // 2], m.local_rotations[: T // 2])
    assert not np.allclose(out.local_rotations[T // 2:], m.local_rotations[T // 2:])


def test_predict_relations_mirrors_a_left_hand(v2):
    import avatar_v2_build as B
    from render_avatar import INTAKE
    from signtranslator.avatar_render.makehuman_face import load_makehuman_face_units
    from signtranslator.avatar_render.retarget import build_retarget_binding, retarget_state
    from signtranslator.avatar_v2.thumb_targets import predict_relations
    from signtranslator.generation import fingerspelling as fs
    from signtranslator.hand_transfer.palm_model_v2 import features_all_from_canonical
    m = retarget_state(v2, build_retarget_binding(v2), fs.spell("Y").state, allow_inferred=True,
                       face_units=load_makehuman_face_units(INTAKE / "makehuman-face", v2))
    model = B.thumb_model()
    left = predict_relations(model, m.canonical, "Left")
    want = model.predict(features_all_from_canonical(m.canonical, "Left")).reshape(len(left), -1, 3) * [1., 1., -1.]
    assert np.allclose(left, want)
    with pytest.raises(ValueError):                                    # a thumb model is not a palm model
        from signtranslator.hand_transfer.anatomical import state_target_hand
        state_target_hand(m.canonical, model, np.ones(20))


def test_relations_move_the_thumb_not_the_fingers(v2):
    """With the relations' finger points held fixed (default), an unreachable relation target moves only the thumb:
    the index and middle fingers stay exactly at the start; without it the solver also bends the fingers."""
    from signtranslator.hand_transfer.anatomical import FitOptions
    rel = np.tile(np.array([[-0.6, -0.2, 0.5], [-0.8, -0.3, 0.5], [-0.3, -0.5, 0.4], [-0.5, -0.3, 0.4]]), (1, 1, 1))
    moved = {}
    for fixed in (True, False):
        opts = FitOptions(w_thumb=0., w_arch=0., w_thumb_rel=1., thumb_rel_fixed_fingers=fixed)
        f, base, wr, wp = _fitter_at_rest(v2, "Right", opts)
        theta0 = f.init_params(base, wr)
        _, loc, _ = f.fit(base, wr, wp, np.zeros((1, 21, 3)), rel)
        start = f.palm_points(wr, wp, f.locals(base, theta0))
        got = f.palm_points(wr, wp, loc)
        moved[fixed] = (float(np.abs(got[:, 5:13] - start[:, 5:13]).max()),
                        float(np.abs(got[:, 4] - start[:, 4]).max()))
    assert moved[True][0] < 1e-9 and moved[True][1] > 0.05
    assert moved[False][0] > 1e-3


def test_the_deviation_cap_bounds_every_angle(v2):
    from signtranslator.hand_transfer.anatomical import FitOptions
    rel = np.tile(np.array([[-2.0, -1.5, 1.5], [-2.0, -1.5, 1.5], [-2.0, -1.5, 1.5], [-2.0, -1.5, 1.5]]), (1, 1, 1))
    for cap, bound in ((None, None), (0.5, 0.5 + 0.12)):
        opts = FitOptions(w_thumb=0., w_arch=0., w_thumb_rel=1., max_dev=cap, w_max_dev=10.)
        f, base, wr, wp = _fitter_at_rest(v2, "Right", opts)
        theta0 = f.init_params(base, wr)
        theta, _, _ = f.fit(base, wr, wp, np.zeros((1, 21, 3)), rel)
        dev = float(np.abs(theta - theta0).max())
        if cap is None:
            assert dev > 0.7                                          # the absurd target drives some angle far
        else:
            assert dev < bound, dev


def test_wrapper_installs_nothing_for_today_and_guards_the_rig():
    import render_avatar_v2 as RV
    from signtranslator.avatar_render import makehuman, retarget
    before = (makehuman.load_makehuman_rig, retarget.retarget_state)
    originals = RV.install("v1", "off")
    assert (makehuman.load_makehuman_rig, retarget.retarget_state) == before
    with pytest.raises(ValueError):
        RV.install("v1", "d3c")                                        # fits are defined on the v2 rig only
    try:
        RV.install("v2", "d3c")
        assert makehuman.load_makehuman_rig is not before[0] and retarget.retarget_state is not before[1]
        from render_avatar import INTAKE
        v2rig = makehuman.load_makehuman_rig(INTAKE / "makehuman")      # the wrapped loader returns the v2 rig
        v1rig = before[0](INTAKE / "makehuman")
    finally:
        RV.restore(originals)
    assert (makehuman.load_makehuman_rig, retarget.retarget_state) == before
    with pytest.raises(RuntimeError):
        RV.fit_hands(v1rig, object(), "d3c")                           # a rig this process did not build as v2
    assert RV._rig_mark(v2rig) == RV._STATE["info"]["rest_rounded_sha256"]


def test_fit_record_keeps_both_hands(v2):
    import avatar_v2_build as B
    from render_avatar import INTAKE
    from signtranslator.avatar_render.makehuman_face import load_makehuman_face_units
    from signtranslator.avatar_render.retarget import build_retarget_binding, retarget_state
    from signtranslator.generation import fingerspelling as fs
    from signtranslator.hand_transfer.anatomical import FitOptions, fit_motion, state_target_hand
    m = retarget_state(v2, build_retarget_binding(v2), fs.spell("AB").state, allow_inferred=True,
                       face_units=load_makehuman_face_units(INTAKE / "makehuman-face", v2))
    for side in ("Right", "Left"):
        tgt = state_target_hand(m.canonical, B.palm_model(), B.ratios(), side)
        m, _, _ = fit_motion(v2, m, tgt, side=side, options=FitOptions(max_dev=0.8))
    rec = m.options["anatomical_hand"]
    assert set(rec) == {"Right", "Left"} and rec["Left"]["max_dev"] == 0.8


def test_skin_floor_keeps_the_thumb_tip_off_the_fingertips(v2):
    """Relations that ask the thumb tip to sit ON the index PIP: without a floor the thumb gets as close as it can
    (about 0.15); with a floor it stays about the floor away (on the mesh: pads touch instead of interpenetrating)."""
    from signtranslator.hand_transfer.anatomical import FitOptions
    gaps = {}
    for floor in (None, 0.4):                                        # 0.4: above the reachable minimum (~0.15)
        opts = FitOptions(w_thumb=0., w_arch=0., w_thumb_rel=1., thumb_rel_pairs=((4, 6),), skin_floor=floor,
                          floor_pairs=((4, 6),), w_floor=10.)
        f, base, wr, wp = _fitter_at_rest(v2, "Right", opts)
        _, loc, _ = f.fit(base, wr, wp, np.zeros((1, 21, 3)), np.zeros((1, 1, 3)))
        got = f.palm_points(wr, wp, loc)
        gaps[floor] = float(np.linalg.norm(got[0, 4] - got[0, 6]))
    assert gaps[None] < 0.2 and gaps[0.4] > 0.35, gaps
