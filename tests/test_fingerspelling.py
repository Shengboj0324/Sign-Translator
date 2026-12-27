"""Authored manual alphabet (signtranslator/generation/fingerspelling.py): geometry, limits, contacts, timing, state."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

import signtranslator.generation.fingerspelling as fs

LETTERS = fs.LETTERS_AZ


def tips(letter):
    p = fs.hand_points(fs.handshape(letter))
    return {"thumb": p[4], "index": p[8], "middle": p[12], "ring": p[16], "pinky": p[20]}, p


def open_fingers(letter):
    f = fs.handshape(letter)["fingers"]
    return [n for n in fs.FINGERS if f[n]["mcp"] + f[n]["pip"] + f[n]["dip"] < 45.]


# ---- the rig's geometry ---------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def rig():
    from scripts.render_avatar import INTAKE
    from signtranslator.avatar_render.makehuman import load_makehuman_rig
    return load_makehuman_rig(INTAKE / "makehuman")


def test_hand_geometry_is_the_rigs(rig):
    from signtranslator.avatar_render.retarget import rest_landmarks
    _, _, hands = rest_landmarks(rig)
    p = hands["Right"][0][0] * .1                                   # source units are decimetres
    x = p[5] - p[17]
    x /= np.linalg.norm(x)
    z = np.cross(x, p[9] - p[0])
    z /= np.linalg.norm(z)
    local = (p - p[0]) @ np.stack([x, np.cross(z, x), z], 1)
    np.testing.assert_allclose(local[1], fs.CMC, atol=2e-5)
    for k, finger in enumerate(fs.FINGERS):
        np.testing.assert_allclose(local[5 + 4 * k], fs.MCP[finger], atol=2e-5)
    for name, idx in (("thumb", (1, 2, 3, 4)), ("index", (5, 6, 7, 8)), ("middle", (9, 10, 11, 12)),
                      ("ring", (13, 14, 15, 16)), ("pinky", (17, 18, 19, 20))):
        lengths = [np.linalg.norm(local[b] - local[a]) for a, b in zip(idx, idx[1:])]
        np.testing.assert_allclose(lengths, fs.LENGTHS[name], atol=2e-5)


def test_rig_draws_the_authored_finger_directions(rig):
    """The retarget poses the rig's finger bones along the authored directions (the alphabet state)."""
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.avatar_render.retarget import build_retarget_binding, retarget_state
    from signtranslator.avatar_render.retarget_check import direction_errors
    state = fs.alphabet_state()
    retargeted = retarget_state(rig, build_retarget_binding(rig), state, allow_inferred=True)
    errors = direction_errors(rig, state, retargeted, forward_kinematics(rig, retargeted.local_rotations))
    assert errors["groups"]["finger"]["median_deg"] < 1.
    assert errors["groups"]["thumb"]["median_deg"] < 1.


# ---- every letter ---------------------------------------------------------------------------------------------------

def test_spec_covers_the_alphabet_and_says_it_is_unreviewed():
    assert set(fs.LETTERS) == set(LETTERS)
    assert "fluent or Deaf signer" in fs.REVIEW_STATUS
    for letter, spec in fs.LETTERS.items():
        assert spec["describes"] and spec["doubt"], letter
        assert spec["orientation"] in fs.ORIENTATIONS


@pytest.mark.parametrize("letter", list(LETTERS))
def test_letter_within_joint_limits(letter):
    pose = fs.handshape(letter)
    for finger in fs.FINGERS:
        for joint, (lo, hi) in fs.FINGER_LIMITS.items():
            assert lo <= pose["fingers"][finger][joint] <= hi, (letter, finger, joint)
    for joint, (lo, hi) in fs.THUMB_LIMITS.items():
        assert lo - 1e-9 <= pose["thumb"][joint] <= hi + 1e-9, (letter, joint)
    key = fs._letter_key(letter, 0, None, 0.)
    assert fs.wrist_bend_degrees(key) <= fs.WRIST_BEND_LIMIT_DEG


def test_interpolated_frames_stay_within_limits():
    """Every sampled frame of a word holding every letter and every kind of join: fingers, thumb, wrist bend and
    forearm roll inside the declared limits (transitions, via-points and J/Z movements included)."""
    for word in ("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "JAZZ", "QUIZ", "SMITH", "MNTEAS", "LIZZY", "XTMNZZJ"):
        tl = fs.timeline(word)
        for k, key in enumerate(tl["keys"]):
            for finger in fs.FINGERS:
                for joint, (lo, hi) in fs.FINGER_LIMITS.items():
                    assert lo - 1e-9 <= key.pose["fingers"][finger][joint] <= hi + 1e-9, (word, k, finger, joint)
            for joint, (lo, hi) in fs.THUMB_LIMITS.items():
                assert lo - 1e-9 <= key.pose["thumb"][joint] <= hi + 1e-9, (word, k, joint)
            assert fs.wrist_bend_degrees(key) <= fs.WRIST_BEND_LIMIT_DEG, (word, k)
            assert abs(fs.forearm_roll_degrees(key)) <= fs.FOREARM_ROLL_LIMIT_DEG, (word, k)


def test_j_roll_is_inside_the_forearm_limit_with_margin():
    roll = fs.spell("J").record["max_forearm_roll_deg"]
    assert 100. < roll <= fs.FOREARM_ROLL_LIMIT_DEG - 20.


def test_handshape_returns_a_copy():
    pose = fs.handshape("A")
    pose["fingers"]["index"]["mcp"] = 0.
    pose["thumb"]["az"] = -99.
    assert fs.handshape("A")["fingers"]["index"]["mcp"] == fs.FIST_BY_FINGER["index"][0]
    assert fs.handshape("A")["thumb"]["az"] != -99.


def test_template_must_use_a_swing_ik_convention():
    from dataclasses import replace
    template = fs.spell("AB").state
    body = template.channels["body"]
    fs.spell("C", template=replace(template, channels=dict(
        template.channels, body=replace(body, convention="mediapipe-tasks-swing-ik-y-up-v1"))))
    bad = replace(template, channels=dict(template.channels, body=replace(body, convention="smplx-axis-angle-v1")))
    with pytest.raises(ValueError, match="swing-IK"):
        fs.spell("C", template=bad)


@pytest.mark.parametrize("letter", list(LETTERS))
def test_letter_has_no_self_intersection(letter):
    points = fs.hand_points(fs.handshape(letter))
    assert fs.collision_report(points)["max_overlap_m"] == 0.
    assert fs.collision_rate_of(points) == 0.


@pytest.mark.parametrize("letter", list(LETTERS))
def test_thumb_reaches_its_contact(letter):
    thumb = fs.handshape(letter)["thumb"]
    if fs.LETTERS[letter]["thumb"].get("target"):
        assert thumb["target_error_m"] < .0065, letter


@pytest.mark.parametrize("letter", list(LETTERS))
def test_open_fingertips_stay_apart(letter):
    """Fingertips of open fingers keep a floor from every other tip, unless the letter declares that contact."""
    t, _ = tips(letter)
    target = fs.LETTERS[letter]["thumb"].get("target") or ""
    touching = set(target.split(":", 1)[1].split("+")) if target.startswith("tip_of:") else set()
    for finger in open_fingers(letter):
        for other, point in t.items():
            if other == finger or (other == "thumb" and finger in touching):
                continue
            if letter == "R" and {finger, other} == {"index", "middle"}:   # R's declared wrap: tips together
                continue
            assert np.linalg.norm(t[finger] - point) > .015, (letter, finger, other)


def test_letters_differ_pairwise():
    """Every pair differs by at least 25 mm in the feature space (closest pair M-N, 27 mm); the confusable pairs the
    review named keep explicit margins."""
    features = {L: fs.letter_features(L) for L in LETTERS}
    gap = lambda a, b: float(np.linalg.norm(features[a] - features[b]))
    for a, b in itertools.combinations(LETTERS, 2):
        assert gap(a, b) > .025, (a, b)
    assert gap("A", "T") > .03 and gap("U", "V") > .028 and gap("M", "N") > .026
    assert gap("K", "R") > .05 and gap("K", "U") > .05 and gap("R", "U") > .03


def test_contrasts_by_movement_and_orientation():
    """I/J differ only by movement; U/H, K/P and G/Q only by orientation."""
    for a, b in (("I", "J"), ("U", "H"), ("K", "P"), ("G", "Q")):
        np.testing.assert_allclose(fs.hand_points(fs.handshape(a)), fs.hand_points(fs.handshape(b)), atol=1e-9)
    assert fs.LETTERS["J"]["movement"] == "J" and "movement" not in fs.LETTERS["I"]
    assert fs.LETTERS["U"]["orientation"] != fs.LETTERS["H"]["orientation"]


# ---- the checks the plan names: thumb in A/S/T/M/N/E, palm in G/H/P/Q, crossed R, hooked X ----------------------------

def test_thumb_placements():
    t, p = tips("A")
    assert t["thumb"][0] > p[6][0] + .008                           # A: beside the index, on the thumb side
    t, p = tips("S")
    assert t["thumb"][2] > max(p[10][2], p[11][2]) + .005          # S: in front of the folded fingers
    assert p[17][0] < t["thumb"][0] < p[5][0]
    s_thumb = t["thumb"]
    t, p = tips("T")
    assert p[9][0] < t["thumb"][0] < p[5][0]                       # T: between index and middle
    t, p = tips("N")                                               # v3: tips protrude between two fingers (HKNC),
    assert p[13][0] < t["thumb"][0] < p[9][0]                       # N: between middle and ring
    assert t["thumb"][2] < p[10][2]                                 # no further forward than the middle's knuckle
    t, p = tips("M")
    assert p[17][0] - .004 < t["thumb"][0] < p[13][0]               # M: between ring and little
    assert t["thumb"][2] < p[14][2] + .004                        # (covered behind: test_thumb_visibility_...)
    for letter in "MNT":                                           # none lies across the front like S
        assert tips(letter)[0]["thumb"][2] < s_thumb[2] - .015, letter
    t, p = tips("E")
    assert t["thumb"][2] < min(t["index"][2], t["middle"][2])       # E: under the fingertips
    t, _ = tips("B")
    assert t["thumb"][2] > 0 and t["thumb"][0] < fs.MCP["middle"][0]  # B: folded across the palm


def test_palm_facing():
    o = {L: fs.orientation(fs.LETTERS[L]["orientation"]) for L in LETTERS}
    for L in ("G", "H"):
        assert o[L][0, 1] > .9 and o[L][2, 2] < -.8                  # pointing to the signer's left, palm toward the signer
    assert o["H"][1, 2] < o["G"][1, 2]                              # H turned further down
    assert o["P"][2, 1] > .9 and o["P"][1, 2] < -.9                 # P: index forward, palm down
    assert o["Q"][1, 1] < -.6                                       # Q: pointing down
    for L in ("C", "O"):
        assert o[L][0, 2] > .8                                      # palm toward the midline
    for L in "ABDEFIKLMNRSTUVWXYZ":                                 # v3: Z upright, palm out (as D and I)
        assert o[L][2, 2] > .5 and o[L][1, 1] > .9                  # palm toward the viewer, fingers up


def test_together_fingers_touch_and_u_differs_from_v():
    for finger in ("index", "ring", "pinky"):                      # turned toward the middle finger
        assert np.sign(fs.TOGETHER[finger]) == (-1. if finger == "index" else 1.)
        assert abs(fs.TOGETHER[finger]) < 15.
    u, _ = tips("U")
    v, _ = tips("V")
    middle = fs.finger_points("middle", **fs.handshape("U")["fingers"]["middle"])
    a, b = middle[0], middle[3]
    t = np.clip((u["index"] - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    assert np.linalg.norm(u["index"] - (a + t * (b - a))) == pytest.approx(2 * fs.FINGER_RADIUS, abs=1e-4)
    assert np.linalg.norm(v["index"] - v["middle"]) > 2.2 * np.linalg.norm(u["index"] - u["middle"])


def test_thumbs_show_in_k_and_t_and_g_is_parallel():
    t, p = tips("T")                     # T (v3): tip between index and middle, level with the curled index's knuckle
    assert p[9][0] < t["thumb"][0] < p[5][0] and abs(t["thumb"][2] - p[6][2]) < .01
    assert t["thumb"][1] > p[10][1]                                # it shows above the middle finger's knuckle
    t, p = tips("K")                                               # K: between index and middle, in front of the palm
    assert p[9][0] < t["thumb"][0] < p[5][0] + .006 and t["thumb"][2] > .02
    _, p = tips("G")                                               # G: the thumb's last bone parallel to the index
    thumb, index = fs._unit(p[4] - p[3]), fs._unit(p[8] - p[5])
    assert np.degrees(np.arccos(thumb @ index)) < 8. and .012 < p[4][0] - p[8][0] < .03


def test_crossed_r_and_hooked_x():
    t, p = tips("R")
    assert t["middle"][0] > t["index"][0]                           # the middle has crossed to the thumb side
    assert np.linalg.norm(t["middle"] - t["index"]) <= .015         # wrapped, not an open X
    assert p[12][2] < p[8][2]                                       # and lies behind (dorsal to) the index
    from signtranslator.generation.fingerspelling import _segment_samples
    d = np.linalg.norm(_segment_samples(p[9:13])[:, None] - _segment_samples(p[5:9])[None], axis=-1)
    assert d[2:, 2:].min() >= 2 * fs.CORE_RADIUS
    x = fs.handshape("X")["fingers"]["index"]
    assert x["mcp"] == 0. and x["pip"] >= 80 and x["dip"] >= 40      # v3: base joint straight, hooked (HKNC)


# ---- movement and double letters ----------------------------------------------------------------------------------------

def _world_tips(word, tip_index):
    tl = fs.timeline(word)
    return tl, np.stack([fs.world_hand(k)[tip_index] for k in tl["keys"]])


def _hold(tl, n):
    return tl["plan"]["holds"][n]


def test_j_traces_down_then_toward_the_midline():
    tl, pinky = _world_tips("J", 20)
    seg = [s for s in tl["plan"]["segments"] if s.kind == "move"][0]
    frames = [k for k, t in enumerate(tl["times"]) if seg.start <= t <= seg.end]
    path = pinky[frames]
    low = path[:, 1].argmin()
    assert 0 < low < len(path) - 1
    assert path[low, 1] < path[0, 1] - .03                          # down
    assert path[-1, 0] > path[0, 0] + .03                           # ends toward the signer's left (midline)
    assert path[-1, 1] > path[low, 1]                               # and curls up
    end = tl["keys"][frames[-1]].rot
    assert end[:, 2] @ np.array([0., 0., 1.]) < 0                   # palm turned toward the signer


def test_z_traces_three_strokes():
    tl, index = _world_tips("Z", 8)
    moves = [s for s in tl["plan"]["segments"] if s.kind == "move"]
    assert len(moves) == 3
    corners = []
    for s in moves:
        k = int(np.argmin(np.abs(tl["times"] - s.start)))
        corners.append(index[k])
    corners.append(index[int(np.argmin(np.abs(tl["times"] - moves[-1].end)))])
    c = np.array(corners)
    assert c[0, 0] > c[1, 0] + .04 and c[2, 0] > c[1, 0] + .04 and c[2, 0] > c[3, 0] + .04   # left, right, left, right
    assert abs(c[0, 1] - c[1, 1]) < .005 and c[2, 1] < c[1, 1] - .04 and abs(c[2, 1] - c[3, 1]) < .005


def test_double_letters_slide_and_bounce():
    tl = fs.timeline("BOOK")
    holds = tl["plan"]["holds"]
    assert [h["double"] for h in holds] == [False, False, True, False]
    mid = lambda h: tl["keys"][int(round((h["start"] + h["end"]) / 2 * fs.FPS))]
    a, b = mid(holds[1]), mid(holds[2])
    assert b.wrist[0] - a.wrist[0] == pytest.approx(fs.DOUBLE_SLIDE + fs.DRIFT_PER_LETTER, abs=1e-9)
    np.testing.assert_allclose(fs.hand_points(a.pose), fs.hand_points(b.pose))
    between = [k for k, t in enumerate(tl["times"]) if holds[1]["end"] < t < holds[2]["start"]]
    assert min(tl["keys"][k].wrist[1] for k in between) < a.wrist[1] - .005


# ---- timing -----------------------------------------------------------------------------------------------------------

def test_timing_reuses_the_meaning_pack_table():
    from signtranslator.generation.vocabulary_expansion import letter_seconds
    for n in (1, 2, 3, 4, 5, 9):
        tm = fs.letter_timing(n)
        assert tm["slot"] == letter_seconds(n)
        assert tm["hold"] + tm["transition"] == pytest.approx(tm["slot"])


def test_letter_slots_and_rate():
    word = "MARTINEZ"[:7]                                          # seven letters, no J or Z
    plan = fs.schedule(word)
    starts = [h["start"] for h in plan["holds"]]
    slot = fs.letter_timing(len(word))["slot"]
    gaps = np.diff(starts)
    np.testing.assert_allclose(gaps[1:], slot, atol=1e-6)          # every letter after the first: one slot
    assert gaps[0] == pytest.approx(slot + fs.FIRST_EXTRA_SECONDS, abs=1e-6)
    assert plan["holds"][-1]["end"] - plan["holds"][-1]["start"] == pytest.approx(
        fs.HOLD_SECONDS + fs.LAST_EXTRA_SECONDS)
    record = fs.spell(word).record
    assert 2.0 <= record["letters_per_second"] <= 2.6


def test_movement_letters_take_their_movement_time():
    plan = fs.schedule("AZ")
    z = plan["holds"][1]
    assert z["end"] - z["start"] == pytest.approx(fs.MOVEMENT_SECONDS["Z"] + fs.HOLD_SECONDS + fs.LAST_EXTRA_SECONDS)


def test_transitions_use_phase_offsets_and_vias():
    rest = fs._rest_key()
    a, m = fs._letter_key("A", 0, None, 0.), fs._letter_key("M", 1, "A", 0.)
    plan = fs._transition_plan(a, m)
    assert plan["windows"]["thumb"][0] >= fs.THUMB_DELAY_WINDOW[0]  # the thumb goes under: it moves late
    assert fs._transition_plan(m, a)["windows"]["thumb"][1] <= fs.THUMB_EARLY_WINDOW[1]
    lifted = dict(windows=dict(fs.PHASE_WINDOWS), lift=True, thumb_via=None)
    mid = fs._blend_pose(a.pose, m.pose, .5, lifted)
    for f in fs.FINGERS:                                           # lifted halfway: less flexed than either end
        assert mid["fingers"][f]["mcp"] <= min(a.pose["fingers"][f]["mcp"], m.pose["fingers"][f]["mcp"]) + 1e-9
    early = fs._blend_pose(a.pose, m.pose, plan["windows"]["thumb"][0] * .9, plan)   # the thumb waits
    for k in ("az", "el", "mcp", "ip", "bend"):
        assert early["thumb"][k] == pytest.approx(a.pose["thumb"][k])
    plain = fs._transition_plan(fs._letter_key("U", 0, None, 0.), fs._letter_key("V", 1, "U", 0.))
    assert plain["candidate"] == 0 and plain["windows"] == fs.PHASE_WINDOWS       # nothing in the way: direct
    approach = fs._transition_plan(rest, a)
    assert approach["overlap_m"] <= approach["direct_overlap_m"]


def test_chosen_transition_never_overlaps_more_than_the_direct_one():
    word = "THEQUICKBROWNFXJMPSVLAZYDG"
    for x, y in zip(word, word[1:]):
        a, b = fs._letter_key(x, 0, None, 0.), fs._letter_key(y, 1, x, 0.)
        plan = fs._transition_plan(a, b)
        worst = max(fs.collision_report(fs.hand_points(fs._blend_pose(a.pose, b.pose, s, plan)))["max_overlap_m"]
                    for s in np.linspace(0, 1, fs.TRANSITION_SAMPLES))
        assert worst == plan["overlap_m"] <= plan["direct_overlap_m"], x + y
        if plan.get("thumb_via"):
            for k, (lo, hi) in fs.THUMB_LIMITS.items():
                assert lo <= plan["thumb_via"][k] <= hi


def test_demo_words_keep_transitions_mostly_clear():
    # SMITH's core grazes on 18% of frames in v3 (10% in v2): I->T now grazes 3.2 mm as S->M and M->I already did.
    for word, ceiling in (("BOB", 0.), ("ZOE", 0.), ("BOOK", 0.), ("JAZZ", .05), ("SMITH", .2)):
        assert fs.spell(word).record["collision_rate"]["core"] <= ceiling, word


# ---- the state and the composer ---------------------------------------------------------------------------------------

def test_spelled_state_is_rc0_compatible():
    from signtranslator.data_engineering.video_landmarks import BODY_LABELS
    from signtranslator.generation.compositional import concatenate, core_window
    spelled = fs.spell("bob")
    s = spelled.state
    for name in ("body", "left_hand", "right_hand"):
        c = s.channels[name]
        assert c.valid.all() and not c.observed.any()
        assert c.convention == fs.ROTATION_CONVENTION and c.coordinate_frame == fs.ROTATION_FRAME
    assert s.channels["body"].labels == BODY_LABELS
    assert len(s.channels["face"].labels) == 52
    w = spelled.window
    assert 0 < w["lo"] < w["hi"] < len(s.timestamps) - 1 and w["reason"] == "authored_spelling"
    np.testing.assert_allclose(np.diff(s.timestamps), 1 / fs.FPS)
    joined = concatenate([s, fs.spell("ZOE").state], 2)
    assert len(joined.timestamps) == len(s.timestamps) + len(fs.spell("ZOE").state.timestamps) - 2
    auto = core_window(s)
    assert auto["side"] == "Right" and auto["lo"] <= w["lo"] + 3 and auto["hi"] >= w["hi"] - 3
    left = s.channels["left_hand"].values
    np.testing.assert_allclose(left, left[:1].repeat(len(left), 0))   # the non-dominant hand is held


def test_template_supplies_held_channels():
    template = fs.spell("AB", sample_id="template").state
    face = template.channels["face"]
    from dataclasses import replace
    values = face.values.copy()
    values[:, 3] = .4
    template = replace(template, channels=dict(template.channels, face=replace(face, values=values)))
    s = fs.spell("CAT", template=template).state
    np.testing.assert_allclose(s.channels["face"].values[:, 3], .4)
    assert s.channels["face"].labels == face.labels


def test_spell_is_deterministic():
    a, b = fs.spell("JAZZ"), fs.spell("JAZZ")
    for name, c in a.state.channels.items():
        np.testing.assert_array_equal(c.values, b.state.channels[name].values)
    assert a.record == b.record and a.record["spec_sha256"] == fs.spec_sha256()


def test_spell_rejects_non_letters():
    for bad in ("", "O'NEIL", "R2D2", "é"):
        with pytest.raises(ValueError):
            fs.spell(bad)


def test_planner_hook_is_opt_in():
    rows = [dict(tokens=["mr"], entry="mr", kind="stop"),
            dict(tokens=["brown"], entry="brown", kind="spelled", via="names", letters=list("brown"))]
    assert fs.AUTHORED_SPELLING_DEFAULT is False
    assert fs.spelled_material(rows) == {}
    material = fs.spelled_material(rows, authored_spelling=True)
    assert set(material) == {"fs:BROWN"}
    cores = fs.cores_with_spelling(lambda word, clip: dict(lo=0, hi=1, reason="other"), material)
    assert cores("fs:BROWN", None)["reason"] == "authored_spelling"
    assert cores("house", None)["reason"] == "other"


# ---- v3: versions, the double Z, movement stills, thumb visibility, confusable groups ---------------------------------

def test_v2_is_reproducible_and_restored():
    v3_sha = fs.spec_sha256()
    v3_t = fs.handshape("T")
    with fs.use_spec("v2"):
        assert fs.spec_sha256() == fs.SPEC_SHA256_V2               # the v2 renders' INDEX spec_sha256
        assert fs.SPEC_VERSION == fs.SPEC_VERSION_V2 and fs.units("JAZZ") == list("JAZZ")
        assert fs.LETTERS["T"]["thumb"]["target"] == "between_index_middle"
        assert fs.handshape("T")["thumb"]["az"] != pytest.approx(v3_t["thumb"]["az"])
        with pytest.raises(KeyError):
            fs.unit_spec("ZZ")
    assert fs.spec_sha256() == v3_sha and fs.SPEC_VERSION == "fingerspelling-authored-v3"
    assert fs.handshape("T") == v3_t and fs.units("JAZZ") == ["J", "A", "ZZ"]
    assert set(fs.LETTERS_V2) == set("MNTXZ")
    with pytest.raises(ValueError):
        with fs.use_spec("v9"):
            pass


def test_double_z_is_one_v_traced_z():
    assert fs.units("PIZZAZZ") == ["P", "I", "ZZ", "A", "ZZ"] and fs.units("ZZZ") == ["ZZ", "Z"]
    np.testing.assert_allclose(fs.hand_points(fs.handshape("ZZ")), fs.hand_points(fs.handshape("V")), atol=1e-9)
    assert fs.unit_spec("ZZ")["movement"] == "Z"
    plan = fs.schedule("JAZZ")
    assert plan["letters"] == ["J", "A", "ZZ"] and plan["written"] == list("JAZZ")
    assert plan["timing"]["slot"] == fs.letter_timing(4)["slot"]    # the slot follows the written length
    assert [h["double"] for h in plan["holds"]] == [False, False, False]
    assert len([s for s in plan["segments"] if s.kind == "move"]) == 1 + 3          # J's stroke, one Z's three
    record = fs.spell("JAZZ").record
    assert record["letters"] == ["J", "A", "ZZ"]
    assert record["letters_per_second"] == pytest.approx(4 / record["core"]["seconds"], abs=1e-3)


def test_movement_stills_follow_the_path():
    tl = fs.timeline("Z")
    moves = [s for s in tl["plan"]["segments"] if s.kind == "move"]
    end = fs.sample(moves[-1], moves[-1].end)
    np.testing.assert_allclose(fs.movement_key("Z", 1.).wrist, end.wrist, atol=1e-9)
    np.testing.assert_allclose(fs.movement_key("Z", 0.).wrist, fs._letter_key("Z", 0, None, 0.).wrist, atol=1e-9)
    np.testing.assert_allclose(fs.sample(moves[0], moves[0].start).wrist, fs._letter_key("Z", 0, None, 0.).wrist,
                               atol=1e-9)                          # v3: the path starts where the letter formed
    corner = fs.movement_key("Z", 1 / 3).wrist - fs.movement_key("Z", 0.).wrist
    np.testing.assert_allclose(corner, np.subtract(fs.MOVEMENTS["Z"]["strokes"][0][-1][1],
                                                   fs.MOVEMENTS["Z"]["strokes"][0][0][1]), atol=1e-9)
    j_end = fs.movement_key("J", 1.).rot[:, 2]
    assert j_end @ np.array([0., 0., 1.]) < 0                       # J ends palm toward the signer
    with pytest.raises(ValueError):
        fs.movement_key("A", .5)


def test_thumb_visibility_from_the_front():
    """The references' thumb placements, seen from the camera (rig capsules): S's thumb lies across the front, A's
    beside the index, and T's, N's and M's tips protrude between two fingers while the thumb behind them is covered."""
    c = {L: fs.thumb_view_clearance(L) for L in "ASTMN"}
    assert (c["S"] > .005).all() and (c["A"] > 0).all()
    assert (c["T"] > 0).all()                                       # T: the whole last bone shows in the index-middle slot
    for L in "MN":
        assert c[L][-1] > .001 and c[L].min() < -.004, L          # the tip shows; the bone behind it is covered


def test_confusable_groups_differ_on_the_rig():
    """Measured on the rig's hand at one wrist (world frame): the thumb tips of M, N, S, T, A and E are at least 15 mm
    apart; U, V, R and K differ by at least 20 mm at some point; G, Q, H and P (orientation letters) by at least 9 cm."""
    def world(letter):
        key = fs._letter_key(letter, 0, None, 0.)
        return fs.world_hand(key) - key.wrist
    w = {L: world(L) for L in "MNSTAEUVRKGQHP"}
    for a, b in itertools.combinations("MNSTAE", 2):
        assert np.linalg.norm(w[a][4] - w[b][4]) > .015, (a, b)
    for a, b in itertools.combinations("UVRK", 2):
        assert np.linalg.norm(w[a] - w[b], axis=1).max() > .02, (a, b)
    for a, b in itertools.combinations("GQHP", 2):
        assert np.linalg.norm(w[a] - w[b], axis=1).max() > .09, (a, b)


def test_no_wrist_jump_into_a_movement():
    """v3: the wrist path is continuous where J or Z starts: the movement begins where the transition into the letter
    ended (v2: Z's path began 36 mm away, a one-frame jump at every Z)."""
    def gaps(word):
        segments = fs.schedule(word)["segments"]
        return [float(np.linalg.norm(fs.sample(b, b.start).wrist - fs.sample(a, a.end).wrist))
                for a, b in zip(segments, segments[1:]) if b.kind == "move" and a.kind != "move"]
    for word in ("ZOE", "JAZZ", "LIZZY", "OZ", "JOJO"):
        assert max(gaps(word)) < 1e-9, word
    with fs.use_spec("v2"):
        assert max(gaps("ZOE")) > .03                              # the v2 jump, kept for reproducibility
