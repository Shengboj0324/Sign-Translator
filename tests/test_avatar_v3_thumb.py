"""Avatar v3 hand switches (branch avatar-v3-thumb; opt-in): movable thumb base, landmark proportions, oracle-tip
parity. Defaults must stay byte-identical; every switch is checked against its own definition, with mutants.

Tests that need the owner's package exports skip without them.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from signtranslator.avatar_v3.assets import EXPORT_DIR  # noqa: E402

HAVE_EXPORTS = all((EXPORT_DIR / f"{k}.npz").exists() for k in ("body", "arms", "hair"))
needs_exports = pytest.mark.skipif(not HAVE_EXPORTS, reason="owner package exports not present")
#: the default (skin-pivot) rig and binding on main e8d5389, before this branch
DEFAULT_RIG_IDENTITY = "1ec5e8e1bf3bfc2fd71f6540f86d11a14aa1ecadc528118d61a4bb54a9a7ae93"
DEFAULT_BINDING_SHA = "20ce498390272f984f4d8e36ecbffc6d619e743c9f38aeda9b7e78139ea7ed9b"
PACKAGE_RIG_IDENTITY = "54d6f70e9cb7633c04807b4adb0e223ac4a1fe2d7fe0bbaa969f0f0307bafda0"


@pytest.fixture(scope="module")
def rig():
    from signtranslator.avatar_v3.rig import build_rig
    return build_rig()


@pytest.fixture(scope="module")
def rig_q():
    from signtranslator.avatar_v3.rig import build_rig
    return build_rig(proportions="mp13")


# ------------------------------------------------------------------------------------------------ defaults unchanged

@needs_exports
def test_default_rig_and_binding_are_unchanged(rig):
    from signtranslator.avatar_v3.retarget import build_binding
    from signtranslator.avatar_v3.rig import build_rig, rig_identity
    assert rig_identity(rig) == DEFAULT_RIG_IDENTITY
    assert build_binding(rig).sha256() == DEFAULT_BINDING_SHA
    assert rig_identity(build_rig(finger_pivots="package")) == PACKAGE_RIG_IDENTITY
    assert rig.record["proportions"] == "package" and rig.record["proportions_rebound"] is None
    with pytest.raises(ValueError):
        build_rig(proportions="longer")


def test_render_settings_of_the_default_carry_no_new_key():
    import inspect
    import render_avatar_v3 as rv
    sig = inspect.signature(rv.settings_payload)
    assert sig.parameters["thumb_base"].default == "fixed" and sig.parameters["proportions"].default == "package"
    src = inspect.getsource(rv.settings_payload)
    assert 'if thumb_base == "fixed" and proportions == "package"' in src   # default payload (and its hash) unchanged
    assert "signtranslator/avatar_v3/thumb.py" in rv.CODE_FILES


@needs_exports
def test_forward_kinematics_without_translations_is_production(rig):
    from signtranslator.avatar_render.motion_quality import forward_kinematics as production
    from signtranslator.avatar_v3.thumb import forward_kinematics
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(3)
    local = Rotation.from_rotvec(rng.normal(0, .3, (4 * len(rig.bone_names), 3))).as_matrix().reshape(4, -1, 3, 3)
    assert np.array_equal(forward_kinematics(rig, local), production(rig, local))
    zero = np.zeros(local.shape[:2] + (3,))
    assert np.allclose(forward_kinematics(rig, local, zero), production(rig, local), atol=1e-12, rtol=0)


@needs_exports
def test_translation_moves_the_thumb_subtree_only(rig):
    from signtranslator.avatar_v3.thumb import forward_kinematics
    index = rig.index()
    rest = rig.rest_globals.numpy()
    local = np.tile(np.eye(3), (1, len(rig.bone_names), 1, 1))
    t = np.zeros((1, len(rig.bone_names), 3))
    t[0, index["thumb_01_r"]] = [.05, -.03, .02]
    g = forward_kinematics(rig, local, t)
    world = rest[index["hand_r"], :3, :3] @ t[0, index["thumb_01_r"]]
    for b in ("thumb_01_r", "thumb_02_r", "thumb_03_r", "thenar_r", "thumb_02_half_r"):
        assert np.allclose(g[0, index[b], :3, 3] - rest[index[b], :3, 3], world, atol=1e-12)
    for b in ("hand_r", "index_01_r", "web_thumb_r", "thumb_01_l", "pinky_03_r"):
        assert np.allclose(g[0, index[b], :3, 3], rest[index[b], :3, 3], atol=1e-12)


# ------------------------------------------------------------------------------------------------ proportions

@needs_exports
def test_rebind_is_the_identity_when_the_targets_are_the_rig(rig):
    from signtranslator.avatar_v3.hands import tip_offsets
    from signtranslator.avatar_v3.thumb import SEGMENT_POINTS, rebind_proportions
    index = rig.index()
    rest = rig.rest_globals.numpy()
    tips = tip_offsets(rig)
    # the rig's own ratios (right hand; the left is the mirror and gets the same within rounding)
    palm = np.linalg.norm(rest[index["middle_01_r"], :3, 3] - rest[index["hand_r"], :3, 3])
    ratios = {}
    for k, (d, segs) in enumerate(SEGMENT_POINTS.items()):
        heads = [rest[index[f"{d}_0{q}_r"], :3, 3] for q in (1, 2, 3)]
        heads.append(heads[2] + rest[index[f"{d}_03_r"], :3, :3] @ tips[("r", k)])
        for q, seg in enumerate(segs):
            ratios[seg] = float(np.linalg.norm(heads[q + 1] - heads[q]) / palm)
    new_rest, new_v, record = rebind_proportions(rig.bone_names, rig.parents, rest, rig.rest_vertices.numpy(),
                                                 rig.weights.numpy(), tips, ratios)
    factors = [v["factor"] for b, v in record["segments"].items() if b.endswith("_r")]
    assert np.allclose(factors, 1., atol=1e-12)
    a, b = rig.parts["hands"]
    right = rig.rest_vertices.numpy()[a:b, 0] < 0
    assert np.allclose(new_v[a:b][right], rig.rest_vertices.numpy()[a:b][right], atol=1e-9)


@needs_exports
def test_mp13_segments_reach_their_targets_and_keep_the_rest(rig, rig_q):
    from signtranslator.avatar_v3.hands import tip_offsets
    from signtranslator.avatar_v3.thumb import SCALE_MAX, SCALE_MIN, SEGMENT_POINTS, mp13_ratios
    ratios = mp13_ratios()
    index = rig_q.index()
    rest = rig_q.rest_globals.numpy()
    tips = tip_offsets(rig_q)
    rec = rig_q.record["proportions_rebound"]["segments"]
    for s in "lr":
        palm = np.linalg.norm(rest[index[f"middle_01_{s}"], :3, 3] - rest[index[f"hand_{s}"], :3, 3])
        for k, (d, segs) in enumerate(SEGMENT_POINTS.items()):
            heads = [rest[index[f"{d}_0{q}_{s}"], :3, 3] for q in (1, 2, 3)]
            heads.append(heads[2] + rest[index[f"{d}_03_{s}"], :3, :3] @ tips[(s, k)])
            for q, seg in enumerate(segs):
                r = rec[f"{d}_0{q + 1}_{s}"]
                want = float(np.clip(ratios[seg] * palm / r["length_dm"], SCALE_MIN, SCALE_MAX)) * r["length_dm"]
                got = float(np.linalg.norm(heads[q + 1] - heads[q]))
                assert abs(got - want) < (3e-3 if q == 2 else 1e-9), (s, d, q, got, want)
    # weights, faces and shapes unchanged; vertices on no moved bone unchanged; the pivots keep their skin bends
    assert np.array_equal(rig_q.weights.numpy(), rig.weights.numpy()) and rig_q.faces == rig.faces
    from signtranslator.avatar_v3.thumb import _scaled_bones
    moved = [index[b] for s in "lr" for b in _scaled_bones(rig_q.bone_names, rig_q.parents, s)]
    still = rig.weights.numpy()[:, moved].sum(1) == 0
    assert np.array_equal(rig_q.rest_vertices.numpy()[still], rig.rest_vertices.numpy()[still])
    assert still.sum() > .6 * len(still)                  # body, hair and the palm (hands are 15k of 41k)
    # the re-bind's definition: a vertex wholly on one phalanx moves with its joint and is scaled along the segment
    # by that segment's factor about the joint, nothing across it (so the skin still bends at the re-seated pivot)
    base_rest = rig.rest_globals.numpy()
    w = rig.weights.numpy()
    for b_ in ("index_02_r", "thumb_03_l", "thumb_02_r", "pinky_03_r", "middle_01_l", "ring_02_l"):
        i = index[b_]
        group = [index[n] for n, src in _scaled_bones(rig.bone_names, rig.parents, b_[-1]).items() if src == b_]
        only = w[:, group].sum(1) > 1. - 1e-9                 # wholly on bones this segment's scaling moves
        assert only.sum() > 10, b_
        d, q = b_.split("_")[0], int(b_.split("_")[1])
        nxt = f"{d}_0{q + 1}_{b_[-1]}" if q < 3 else None
        old_h, new_h = base_rest[i, :3, 3], rest[i, :3, 3]
        if nxt:
            u = base_rest[index[nxt], :3, 3] - old_h
        else:
            u = base_rest[i, :3, :3] @ tip_offsets(rig)[(b_[-1], ("thumb", "index", "middle", "ring", "pinky").index(d))]
        u = u / np.linalg.norm(u)
        f = rec[b_]["factor"]
        v0, v1 = rig.rest_vertices.numpy()[only] - old_h, rig_q.rest_vertices.numpy()[only] - new_h
        assert np.allclose(v1 @ u, f * (v0 @ u), atol=1e-9)
        assert np.allclose(v1 - np.outer(v1 @ u, u), v0 - np.outer(v0 @ u, u), atol=1e-9)


# ------------------------------------------------------------------------------------------------ movable thumb base

class _Canonical:
    def __init__(self, frames):
        self.world = {"RightHand": np.tile(np.eye(3), (frames, 1, 1))}


def _translations_for(rig, monkeypatch, target_p1_right: np.ndarray):
    """thumb_base_translations with the state's implied hand replaced by one whose point 1 is given (palm units)."""
    import signtranslator.hand_transfer.anatomical as A
    from signtranslator.avatar_v3 import thumb

    def fake(canonical, model, ratios, side="Right", offsets=None):
        out = np.zeros((len(target_p1_right), 21, 3))
        out[:, 1] = target_p1_right
        return out * (np.array([1., 1., -1.]) if side == "Left" else 1.)    # each hand's own palm frame, as the model
    monkeypatch.setattr(A, "state_target_hand", fake)
    return thumb.thumb_base_translations(rig, _Canonical(len(target_p1_right)), palm_model=object(), ratios=object())


def _posed_p1_palm(rig, translations, s="r"):
    from signtranslator.avatar_v3.thumb import _rest_hand_points, forward_kinematics
    from signtranslator.hand_transfer.anatomical import to_palm
    index = rig.index()
    frames = len(translations)
    g = forward_kinematics(rig, np.tile(np.eye(3), (frames, len(rig.bone_names), 1, 1)), translations)
    pts = np.repeat(_rest_hand_points(rig, s)[None], frames, 0)
    pts[:, 1] = g[:, index[f"thumb_01_{s}"], :3, 3]
    return to_palm(pts)[:, 1]


@needs_exports
def test_thumb_base_lands_on_the_implied_base_and_is_limited(rig, monkeypatch):
    from signtranslator.avatar_v3.thumb import THUMB_BASE_MAX_DM, _rest_hand_points
    from signtranslator.hand_transfer.anatomical import to_palm
    base = to_palm(_rest_hand_points(rig, "r")[None])[0, 1]
    near = base + np.array([.03, -.1, .05])                   # about 1.1 cm: inside the limit
    far = base + np.array([0., -.6, 0.])                      # about 5.6 cm: limited
    nan = np.full(3, np.nan)
    t, record = _translations_for(rig, monkeypatch, np.stack([near, far, nan, base]))
    p1 = _posed_p1_palm(rig, t)
    assert np.allclose(p1[0], near, atol=1e-9)
    index = rig.index()
    world = t[:, index["thumb_01_r"]] @ rig.rest_globals.numpy()[index["hand_r"], :3, :3].T
    assert abs(np.linalg.norm(world[1]) - THUMB_BASE_MAX_DM) < 1e-12
    d = p1[1] - base
    assert d[1] < 0 and abs(d[0]) < 1e-9 and abs(d[2]) < 1e-9      # limited along the same direction
    r1, l1 = index["thumb_01_r"], index["thumb_01_l"]
    assert np.allclose(t[2], 0.) and np.allclose(t[3, r1], 0., atol=1e-12)
    assert np.linalg.norm(t[3, l1]) < 1e-6               # the left rig is the right's mirror to rounding
    assert np.allclose(_posed_p1_palm(rig, t, "l")[0], near * [1., 1., -1.], atol=1e-9)
    assert record["sides"]["Right"]["limited_frames"] == 1
    only = set(np.flatnonzero(np.abs(t).sum((0, 2)) > 0))
    assert only <= {index["thumb_01_r"], index["thumb_01_l"]}


@needs_exports
def test_thumb_base_mutants_are_caught(rig, monkeypatch):
    """A sign flip or a missing limit in the translation would be caught by the landing test's checks."""
    from signtranslator.avatar_v3.thumb import THUMB_BASE_MAX_DM, _rest_hand_points
    from signtranslator.hand_transfer.anatomical import to_palm
    base = to_palm(_rest_hand_points(rig, "r")[None])[0, 1]
    near = base + np.array([.03, -.1, .05])
    t, _ = _translations_for(rig, monkeypatch, near[None])
    assert not np.allclose(_posed_p1_palm(rig, -t)[0], near, atol=1e-6)            # sign flipped
    index = rig.index()
    hand = rig.rest_globals.numpy()[index["hand_r"], :3, :3]
    wrong_frame = t.copy()
    wrong_frame[:, index["thumb_01_r"]] = t[:, index["thumb_01_r"]] @ hand          # world/local swapped
    assert not np.allclose(_posed_p1_palm(rig, wrong_frame)[0], near, atol=1e-6)
    t2, _ = _translations_for(rig, monkeypatch, (base + np.array([0., -.6, 0.]))[None])
    assert np.linalg.norm(t2[0, index["thumb_01_r"]]) <= THUMB_BASE_MAX_DM + 1e-12   # an unlimited shift is ~0.56


@needs_exports
def test_apply_thumb_base_fixed_is_the_identity(rig):
    from signtranslator.avatar_v3.thumb import apply_thumb_base
    sentinel = object()
    assert apply_thumb_base(rig, sentinel, "fixed") == (sentinel, {})
    with pytest.raises(ValueError):
        apply_thumb_base(rig, sentinel, "loose")


# ------------------------------------------------------------------------------------------------ oracle-tip parity

@needs_exports
def test_oracle_tip_parity_definitions():
    import avatar_v3_render_transfer as H
    from render_avatar import INTAKE
    from signtranslator.avatar_render.makehuman import load_makehuman_rig
    mh = load_makehuman_rig(INTAKE / "makehuman")
    tips = H.today_tip_offsets(mh)
    for (s, k), off in tips.items():
        assert .15 < off[1] < .3, (s, k, off)          # along the finger, past 0.2 units on 4 of 5 digits
    assert sum(tips[("R", k)][1] > .2 for k in range(5)) == 4
    av = H.V3Avatar()
    from signtranslator.avatar_v3.rig import forward_kinematics
    local = np.tile(np.eye(3), (2, len(av.rig.bone_names), 1, 1))
    g = forward_kinematics(av.rig, local)
    assert H.TIP_FRACTION == 1.
    assert np.allclose(av.oracle_points(g, "Right", "mesh"), av.hand_points(g, "Right"), atol=1e-12)
    assert np.allclose(av.oracle_points(g, "Right", "bone02"), av.bone_tip_points(g, "Right"))
    with pytest.raises(ValueError):
        av.oracle_points(g, "Right", "nail")


def test_harness_arm_tables():
    import avatar_v3_render_transfer as H
    assert set(H.ARM_THUMB) <= set(H.ARM_FITS) and set(H.ARM_PROPS) <= set(H.ARM_FITS)
    assert H.ARM_THUMB.get("v3", "fixed") == "fixed" and H.ARM_PROPS.get("v3", "package") == "package"
    assert "signtranslator/avatar_v3/thumb.py" in H.V3_CODE


@needs_exports
def test_dev40_scales_each_digit_by_its_factor(rig):
    from signtranslator.avatar_v3.hands import tip_offsets
    from signtranslator.avatar_v3.rig import build_rig
    from signtranslator.avatar_v3.thumb import DEV40_FACTORS
    r = build_rig(proportions="dev40")
    assert r.record["proportions_rebound"]["factors"] == DEV40_FACTORS

    def chain(rg, s, d, k):
        index, rest = rg.index(), rg.rest_globals.numpy()
        heads = [rest[index[f"{d}_0{q}_{s}"], :3, 3] for q in (1, 2, 3)]
        heads.append(heads[2] + rest[index[f"{d}_03_{s}"], :3, :3] @ tip_offsets(rg)[(s, k)])
        return np.array([np.linalg.norm(heads[q + 1] - heads[q]) for q in range(3)])
    for s in "lr":
        for k, d in enumerate(("thumb", "index", "middle", "ring", "pinky")):
            ratio = chain(r, s, d, k) / chain(rig, s, d, k)
            assert np.allclose(ratio[:2], DEV40_FACTORS[d], atol=1e-9), (s, d, ratio)
            assert abs(ratio[2] - DEV40_FACTORS[d]) < 2e-2, (s, d, ratio)


# ------------------------------------------------------------------------------------------------ movable_skin

@needs_exports
def test_movable_skin_moves_each_vertex_by_its_mask():
    """At rest rotations, a thumb-base translation moves every vertex by mask(v) x the translation: pure hand skin by
    its spatial falloff (the bone does not move it), pure thumb skin fully, finger phalanges and the other hand not."""
    import render_avatar_v3 as rv
    from signtranslator.avatar_v3.rig import build_rig, rig_identity
    from signtranslator.avatar_v3 import thumb
    r = build_rig(thumb_shapes=True)
    assert rig_identity(r) != DEFAULT_RIG_IDENTITY and r.record["thumb_shapes"] is True
    index = r.index()
    rest = r.rest_globals.numpy()
    B = len(r.bone_names)
    t = np.zeros((1, B, 3))
    t[0, index["thumb_01_r"]] = [.04, -.08, .05]
    from dataclasses import make_dataclass
    Motion = make_dataclass("Motion", ["shape_names", "shape_weights", "local_translations"], frozen=True)
    m = thumb.with_thumb_shapes(r, Motion((), np.zeros((1, 0)), t))
    assert m.shape_names[-6:] == ("ThumbBase_X_L", "ThumbBase_Y_L", "ThumbBase_Z_L", "ThumbBase_X_R", "ThumbBase_Y_R",
                                  "ThumbBase_Z_R")
    assert np.allclose(m.shape_weights[0, -3:], t[0, index["thumb_01_r"]])
    _, parts = rv.pose_frames(r, np.tile(np.eye(3), (1, B, 1, 1)), m.shape_names, m.shape_weights, t)
    a, b = r.parts["hands"]
    moved = parts["hands"][0].astype(np.float64) - r.rest_vertices.numpy()[a:b]
    world = rest[index["hand_r"], :3, :3] @ t[0, index["thumb_01_r"]]
    mask, w_thumb = thumb.thumb_skin_mask(r.bone_names, r.parents, rest, r.rest_vertices.numpy(), r.weights.numpy(),
                                          (a, b), "r")
    want = mask[a:b, None] * world[None]
    assert np.abs(moved - want).max() < 1e-5                      # float32 vertices
    carried = mask[a:b] - w_thumb[a:b] > .3
    assert carried.sum() > 100                                    # hand skin around the metacarpal is carried
    left = r.rest_vertices.numpy()[a:b, 0] > 0
    assert np.abs(moved[left]).max() < 1e-6
    w = r.weights.numpy()[a:b]
    tips = [index[f"{d}_03_r"] for d in ("index", "middle", "ring", "pinky")]
    on_tips = w[:, tips].sum(1) > .99
    assert np.abs(moved[on_tips]).max() < 1e-6


@needs_exports
def test_movable_skin_needs_the_shapes(rig):
    from signtranslator.avatar_v3.thumb import apply_thumb_base
    with pytest.raises(ValueError):
        apply_thumb_base(rig, object(), "movable_skin")


@needs_exports
def test_thumb_base_on_a_real_state_both_hands(rig):
    """No fake: a real demo state through the production retarget and palm model v2, both hands. Where the shift is
    inside the limit, the posed thumb_01 head lies on the implied base in the posed hand's own palm frame; where it is
    limited, it moves exactly the limit towards it."""
    from signtranslator.avatar_v3.retarget import build_binding, retarget_state
    from signtranslator.avatar_v3.thumb import (THUMB_BASE_MAX_DM, DIGITS, forward_kinematics,
                                                 thumb_base_translations)
    from signtranslator.hand_transfer.anatomical import state_target_hand, to_palm
    from signtranslator.avatar_v3.hand_fit import _loaders
    from signtranslator.pose.multichannel import MultichannelMotion
    path = Path.home() / ".sign-translator-ops" / "avatar-v3" / "states" / "v4-v1-04.state.npz"
    if not path.exists():
        pytest.skip("demo state not present")
    import hashlib
    state = MultichannelMotion.load(path, expected_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    r = retarget_state(rig, build_binding(rig), state, allow_inferred=True)
    t, record = thumb_base_translations(rig, r.canonical)
    g = forward_kinematics(rig, r.local_rotations, t)
    index = rig.index()
    palm, ratios = _loaders()
    checked = 0
    for side, s in (("Right", "r"), ("Left", "l")):
        pts = np.zeros((len(g), 21, 3))
        pts[:, 0] = g[:, index[f"hand_{s}"], :3, 3]
        for k, d in enumerate(DIGITS):
            for j in range(3):
                pts[:, 1 + 4 * k + j] = g[:, index[f"{d}_0{j + 1}_{s}"], :3, 3]
        target = state_target_hand(r.canonical, palm, ratios, side)[:, 1]
        got = to_palm(pts)[:, 1]
        shift = np.linalg.norm(t[:, index[f"thumb_01_{s}"]], axis=-1)
        inside = shift < THUMB_BASE_MAX_DM - 1e-9
        assert np.allclose(got[inside], target[inside], atol=1e-6), side
        assert np.all(shift <= THUMB_BASE_MAX_DM + 1e-12)
        checked += int(inside.sum())
        assert record["sides"][side]["frames"] == len(g)
    assert checked > 0


@needs_exports
def test_movable_skin_is_approximate_under_thumb_rotation():
    """Disclosed limit (review S2): the shape channels are rest-space, so on skin shared between the hand and the thumb
    bones they are rotated by the thumb, not the hand. Bound the error for a 60 degree CMC flexion at a 1.5 cm shift."""
    import render_avatar_v3 as rv
    from dataclasses import make_dataclass
    from scipy.spatial.transform import Rotation
    from signtranslator.avatar_v3.rig import build_rig
    from signtranslator.avatar_v3 import thumb
    r = build_rig(thumb_shapes=True)
    index = r.index()
    B = len(r.bone_names)
    rest = r.rest_globals.numpy()
    local = np.tile(np.eye(3), (1, B, 1, 1))
    local[0, index["thumb_01_r"]] = Rotation.from_rotvec([0., 0., np.radians(60.)]).as_matrix()
    t = np.zeros((1, B, 3))
    t[0, index["thumb_01_r"]] = np.array([.6, -.6, .5]) / np.linalg.norm([.6, -.6, .5]) * thumb.THUMB_BASE_MAX_DM
    Motion = make_dataclass("Motion", ["shape_names", "shape_weights", "local_translations"], frozen=True)
    m = thumb.with_thumb_shapes(r, Motion((), np.zeros((1, 0)), t))
    _, with_base = rv.pose_frames(r, local, m.shape_names, m.shape_weights, t)
    _, rotated = rv.pose_frames(r, local, (), None)
    a, b = r.parts["hands"]
    moved = with_base["hands"][0].astype(np.float64) - rotated["hands"][0]
    world = rest[index["hand_r"], :3, :3] @ t[0, index["thumb_01_r"]]
    mask, w_thumb = thumb.thumb_skin_mask(r.bone_names, r.parents, rest, r.rest_vertices.numpy(), r.weights.numpy(),
                                          (a, b), "r")
    err = np.linalg.norm(moved - mask[a:b, None] * world[None], axis=1)
    hand_only = w_thumb[a:b] == 0
    assert err[hand_only].max() < 1e-5                           # skin on the hand alone: exact
    assert err.max() < .05                                       # shared skin: under 5 mm (disclosed, not exact)


def test_blender_lock_excludes_and_releases(tmp_path, monkeypatch):
    import threading
    import time
    import avatar_v3_render_transfer as H
    lock = tmp_path / "blender.lock.d"
    monkeypatch.setattr(H, "BLENDER_LOCK", lock)
    monkeypatch.setattr(H, "LOCK_POLL_S", 0.05)
    lock.mkdir()                                              # another agent holds it
    got = []

    def take():
        with H.blender_lock():
            got.append(time.time())
    th = threading.Thread(target=take)
    th.start()
    time.sleep(0.3)
    assert not got                                            # waits while held
    released = time.time()
    lock.rmdir()
    th.join(5)
    assert got and got[0] >= released and not lock.exists()   # took it after the release, and released it
