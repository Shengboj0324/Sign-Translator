"""Authored ASL manual alphabet on the avatar's hand rig: 26 handshapes, letter-to-letter transitions, spelled words.

Week 1 of ``docs/research/fingerspelling_plan.md`` (Rank 1, "handshape keyframes and transitions"); the review guide and
the known doubts per letter are in ``docs/FINGERSPELLING.md``.

**Status: unreviewed.** Every handshape here was written from public, textual descriptions of the American manual
alphabet (sources below) by people who are not fluent signers. It needs review by a fluent or Deaf signer before any
reader, rater or release sees it as ASL. Nothing here is trained, and nothing is copied from any image or clip: the
spec is a set of joint angles, contact rules and movement paths, written as data in :data:`LETTERS`.

**Sources (descriptions only; nothing copied).** The handshape and orientation of each letter follow the textual
descriptions in public references of the American manual alphabet: the Wikipedia article "American manual alphabet"
(its per-letter descriptions), Gallaudet University's and Lifeprint's (ASL University) written fingerspelling notes,
and the general descriptions in Padden and Gunsauls (2003), "How the alphabet came to be used in a sign language",
Sign Language Studies 4(1). Where the references disagree (for example the thumb in I and X, the palm in H, which way
Z is drawn), the choice made here is stated in the letter's ``doubt`` field and in ``docs/FINGERSPELLING.md``.

**v3 (2026-12-27).** T, M, N, X and Z were re-checked against written descriptions (the Helen Keller National
Center's "ASL handshapes described", Signing Savvy, Lifeprint/ASLU, Wikipedia, Ava) and changed where v2 clearly
disagreed: T's thumb under the index with its tip between index and middle (v2 lay across the front, as S); M's and
N's tips forward to protrude between the fingers; X's base joint straight; Z upright, palm out. A double Z is one Z
traced with V (:data:`UNITS`), and movement paths start where the letter formed (v2's Z jumped 3.6 cm). Nothing was
tuned to a reader. ``use_spec("v2")`` restores v2 exactly (:data:`SPEC_SHA256_V2`). Table and citations:
``docs/FINGERSPELLING.md``, "v3".

**State format.** The canonical state stores swing-IK local rotations (``data_engineering.video_landmarks``): every
finger bone's direction relative to the palm frame, the palm frame relative to the forearm, the arm bones relative to
the chest. The avatar retarget (``avatar_render.retarget``) copies those bone *directions* onto the MakeHuman rig
exactly. So a handshape is authored here as 21 hand points (MediaPipe order) built by forward kinematics from joint
angles on **the rig's own hand geometry** (:data:`CMC`, :data:`MCP`, :data:`LENGTHS`, measured from the rig's rest
bones; a test re-measures them), and the state is solved from those points by the project's own landmark IK
(``video_landmarks.solve_rotations``), exactly as real clips are. The bone directions the rig draws are then the
authored ones.

**Hand frame** (right hand, metres; the palm frame ``solve_rotations`` builds): origin at the wrist, ``x`` radial
(toward the thumb: index MCP minus little-finger MCP), ``y`` distal (toward the middle MCP), ``z`` palmar (the palm's
normal). A finger's flexion turns it from ``+y`` toward ``+z``; abduction turns it in the palm plane, positive toward
the radial side. The thumb's first bone (``Thumb1``, CMC to MCP) points along azimuth ``az`` (from ``+y`` toward
``+x``) and elevation ``el`` (toward ``+z``); its MCP and IP flexion bend the next two bones in the plane that holds
the first bone and the direction ``bend`` degrees from the palm normal toward the little-finger side.

**Joint limits.** The MakeHuman rig declares no joint limits (``avatar_render.makehuman``: "no ... anatomical joint
limits"), so the limits used are declared anatomical ranges (:data:`FINGER_LIMITS`, :data:`THUMB_LIMITS`,
:data:`WRIST_BEND_LIMIT_DEG`), close to the American Academy of Orthopaedic Surgeons' normal ranges of motion (MCP
flexion 90, PIP 100-110, DIP 80-90, small hyperextension; thumb MCP 50-60, IP 80). Every letter is inside them (test),
and transitions interpolate inside the same box, so every frame is too.

**Contacts.** A thumb that touches a finger (A, B, D, E, F, K, M, N, O, S, T, U, V, W, ...) is placed by a small
deterministic inverse kinematics (:func:`solve_thumb`, ``scipy.optimize.least_squares`` from the letter's nominal
angles, inside the limits) onto a target defined from the finger points (:data:`THUMB_TARGETS`), at contact distance
``CONTACT_DISTANCE`` (the rig's finger and thumb radii, :data:`FINGER_RADIUS` and :data:`THUMB_RADIUS`, less a little
soft-tissue give). Self-intersection is checked with the hand graph's sphere proxy
(``hand_graph.metrics.collision_rate``) on core spheres of :data:`CORE_RADIUS` along every bone plus the palm
(:data:`PALM_SPHERES`, from the rig mesh's palmar surface): touching is allowed, deep interpenetration is not.

**Timing** reuses the meaning pack's table, ``vocabulary_expansion.LETTER_TIMING`` (Wheatland et al., normal style:
0.54 / 0.48 / 0.41 s per letter for 3 / 4 / 5+ letter words, about 1.9-2.4 letters/s). A letter's slot is its
transition from the previous letter plus its hold, :data:`HOLD_SECONDS` (0.09 s, Wheatland's 0.08-0.10 s normal
holds). The first and last letters are held longer (:data:`FIRST_EXTRA_SECONDS`, :data:`LAST_EXTRA_SECONDS`;
Wheatland et al. report longer first and last holds without numbers, so these two are declared choices). J and Z add
their movement (:data:`MOVEMENT_SECONDS`). Transitions are minimum-jerk in joint space (finger and thumb angles,
wrist position; the palm orientation by slerp on the same profile), with per-finger phase offsets
(:data:`PHASE_WINDOWS`). Interpolating angles directly passes the thumb through a finger in about 430 of the 650
letter pairs, so each transition (:func:`_transition_plan`) generalises Baowidan's (2021) thumb-delay and finger-flip
fixes: a thumb going under the fingers moves late and one coming out moves early, and a fixed list of candidates is
tried in order (direct; fingers lifted halfway; thumb swung out of the palm halfway, :data:`THUMB_VIAS`; both; then
thumb-leads and fingers-lead timings, :data:`SEQUENTIAL_WINDOWS`), keeping the first whose sampled poses clear the
self-intersection proxy, else the least overlap. About 190 pairs still graze it (median 2.4 mm into a 5.5 mm core); the
word's record lists every transition's choice and overlap.

**Composition.** :func:`spell` returns one state for a spelled word: a rest approach, the letters, a return to rest,
and the core window (first letter's hold to the last letter's hold), so the word can be spliced into RC0's
``core_crossfade`` composition as one entry (``round20_lib.cached_material``'s ``{"state", "lo", "hi"}``). The body,
the non-dominant (left) arm and hand and all non-manual channels are held still: the left arm at the rest measured on
RC0's word states (:data:`LEFT_REST`), the non-manual channels at a declared neutral or at a template state's medians
(``template=``, e.g. the neighbouring word). The channel layout is RC0's (two-view swing-IK convention), so the
composer's ``concatenate`` accepts it. :func:`spelled_material` is the planner hook: off unless called with
``authored_spelling=True``; nothing in RC0's configurations calls it.
"""
from __future__ import annotations

import copy
from contextlib import contextmanager
from dataclasses import dataclass, field
import hashlib
import json
import math

import numpy as np

#: v3 (2026-12-27): T, M, N, X and Z changed and the double-Z unit added, each against written references
#: (``docs/FINGERSPELLING.md``, "v3"). v2 (the review fixes, ``renders/fingerspelling-authored-v2``) still carried the
#: string "fingerspelling-authored-v1"; it is identified by :data:`SPEC_SHA256_V2` and restored by ``use_spec("v2")``.
SPEC_VERSION = "fingerspelling-authored-v3"
SPEC_VERSION_V2 = "fingerspelling-authored-v1"
SPEC_SHA256_V2 = "bc32e25dc79ccd3e63019ec5a75c7a3406e22bf0a9b9b32a85449c7f733e2fcd"
REVIEW_STATUS = "unreviewed: every handshape needs review by a fluent or Deaf signer before use"
FPS = 24.
LETTERS_AZ = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
FINGERS = ("index", "middle", "ring", "pinky")
CHAINS = ("thumb",) + FINGERS
#: Planner default: authored spelling is opt-in only and is not part of any RC0 configuration.
AUTHORED_SPELLING_DEFAULT = False

# ---- the rig's right hand, in the hand frame (metres), measured from the MakeHuman rest bones ---------------------
# ``avatar_render.retarget.rest_landmarks`` (bone heads; a distal bone's tip is head + 0.2 source units along it),
# expressed in the palm frame above. ``tests/test_fingerspelling.py`` re-measures every value from the rig.
CMC = (0.02939, 0.02687, 0.01383)
MCP = dict(index=(0.04775, 0.08782, -0.00061), middle=(0.02376, 0.09345, 0.0),
           ring=(0.00386, 0.0919, -0.00199), pinky=(-0.01583, 0.08782, -0.00061))
LENGTHS = dict(thumb=(0.02639, 0.03592, 0.02), index=(0.0252, 0.02264, 0.02), middle=(0.03184, 0.02497, 0.02),
               ring=(0.02817, 0.02369, 0.02), pinky=(0.02152, 0.0142, 0.02))
# Rig mesh radii (median vertex distance to the bone axis): proximal finger 0.0088-0.0096, distal 0.0067-0.0079,
# thumb distal 0.0071. The palmar surface lies about 0.012-0.014 above the bone plane over the distal palm.
FINGER_RADIUS, THUMB_RADIUS = .008, .008
CONTACT_DISTANCE = FINGER_RADIUS + THUMB_RADIUS - .002        # pads touching, 2 mm of soft-tissue give
CORE_RADIUS = .0055                                          # self-intersection proxy: deep overlap only
PALM_SURFACE = .013
PALM_SPHERES = tuple((x, y, 0.) for x in (-.012, 0., .012, .024, .036) for y in (.035, .05, .065, .08))
PALM_SPHERE_RADIUS = PALM_SURFACE - CORE_RADIUS + .0045      # a finger core may sit 4.5 mm into the soft palm
#: v3 M and N: the thumb tip protrudes between two folded fingers (HKNC: "the thumb tip protrudes between ..."): at
#: this height on the hand (metres from the wrist, distal) and this far in front of the second finger's DIP joint, so
#: the tip's front is level with the folded fingers instead of hidden under them (v2 had it 8-9 mm further back).
PROTRUDE_Y, PROTRUDE_DEPTH = .070, .002

# ---- declared joint limits (degrees; the rig declares none) ---------------------------------------------------------
FINGER_LIMITS = dict(mcp=(-25., 90.), pip=(-5., 110.), dip=(-10., 90.), abd=(-25., 25.))
THUMB_LIMITS = dict(az=(-30., 95.), el=(-20., 80.), mcp=(-15., 70.), ip=(-20., 90.), bend=(0., 90.))
WRIST_BEND_LIMIT_DEG = 85.          # angle between forearm and hand's distal axis (flexion/extension/deviation combined)
#: Hand roll about the forearm (pronation/supination) away from the neutral spelling posture ("forward"), carried to
#: the current forearm by the minimal rotation (:func:`forearm_roll_degrees`). Forearms turn about 160-180 degrees in
#: all and palm-forward spelling sits near the middle of that range; J's palm turn (MOVEMENTS, 120 degrees) needs the
#: most, so the declared limit allows it with margin.
FOREARM_ROLL_LIMIT_DEG = 150.

# ---- timing ---------------------------------------------------------------------------------------------------------
HOLD_SECONDS = .09
FIRST_EXTRA_SECONDS = .10
LAST_EXTRA_SECONDS = .20
MOVEMENT_SECONDS = dict(J=.30, Z=.42)
LEAD_SECONDS = .40                  # rest -> first letter, outside the core
TRAIL_SECONDS = .40                 # last letter -> rest, outside the core
REST_HOLD_FRAMES = 2
#: Transition sub-windows per chain (fractions of the transition): the fingers start index first.
PHASE_WINDOWS = dict(thumb=(0., 1.), index=(0., .85), middle=(.05, .9), ring=(.1, .95), pinky=(.15, 1.))
THUMB_DELAY_WINDOW = (.25, 1.)      # thumb going under the fingers moves late
THUMB_EARLY_WINDOW = (0., .75)      # thumb coming out from under them moves early
LIFT_DEG = (25., 30., 10.)          # fingers lifted (mcp, pip, dip) halfway when a transition needs it

# ---- placement (metres, the state's camera-aligned y-up frame: x the signer's left, z toward the viewer) -----------
SHOULDER_HALF, SHOULDER_HEIGHT, HIP_HALF = .18, .45, .10
UPPER_ARM, FOREARM = .28, .25
#: Spelling hand: wrist relative to the right shoulder. RC0's word states (45 cached CPU words, canonical_skeleton
#: forward kinematics) put the right wrist at a median (-0.021, -0.072, 0.312) from the shoulder in the upper half
#: of its height range, elbow (-0.053, -0.241, 0.135); spelling sits a little lower and to the side.
SPELL_WRIST = (-.03, -.05, .26)
SPELL_POLE = (-.08, -.30, .10)      # where the elbow points (relative to the shoulder)
#: Wrist drift toward the dominant side per letter, capped; double letters slide by DOUBLE_SLIDE and dip by BOUNCE.
DRIFT_PER_LETTER, DRIFT_CAP = -.006, -.04
DOUBLE_SLIDE, BOUNCE = -.035, .012
#: Non-dominant arm at rest, relative to the left shoulder (directions only). RC0's word states put it at a median
#: elbow (0.063, -0.272, 0.020), wrist (-0.074, -0.467, 0.071) in the lower half of the left wrist's height range; on
#: the MakeHuman body that hand sinks into the belly and render_avatar's collision correction moves the arm (18 degrees
#: off the state, failing its acceptance), so the rest used is 7 cm further forward and 7 cm less medial, which the
#: correction leaves untouched (checked on the rig: no change).
LEFT_REST = dict(elbow=(.08, -.27, .03), wrist=(.0, -.45, .14))

ORIENTATIONS = {
    # name: distal axis, palm normal (world), wrist offset from SPELL_WRIST, elbow pole. Re-orthonormalised.
    "forward": dict(distal=(0., 1., .25), palm=(.18, 0., 1.), offset=(0., 0., 0.), pole=SPELL_POLE),
    "three_quarter": dict(distal=(0., 1., .25), palm=(.6, 0., 1.), offset=(0., 0., 0.), pole=SPELL_POLE),
    "side": dict(distal=(0., 1., .25), palm=(1., 0., .55), offset=(0., 0., 0.), pole=SPELL_POLE),
    "point_medial": dict(distal=(1., .05, .3), palm=(0., -.15, -1.), offset=(.05, -.07, -.02),
                         pole=(-.26, -.18, .02)),
    "point_medial_down": dict(distal=(1., .05, .3), palm=(0., -.6, -1.), offset=(.05, -.07, -.02),
                              pole=(-.26, -.18, .02)),
    "point_forward_down": dict(distal=(.2, -.25, 1.), palm=(.15, -1., -.2), offset=(.01, -.09, .03),
                               pole=(-.08, -.25, -.02)),
    "point_down": dict(distal=(.1, -.8, .75), palm=(.1, .45, -1.), offset=(.01, -.09, .03),
                       pole=(-.08, -.25, -.02)),
    "palm_in": dict(distal=(.05, 1., .25), palm=(.75, 0., -.65), offset=(0., 0., 0.), pole=SPELL_POLE),
    "forward_tilted": dict(distal=(.05, .75, .65), palm=(.18, -.65, .75), offset=(0., -.03, 0.), pole=SPELL_POLE),
}

# ---- the alphabet --------------------------------------------------------------------------------------------------
# Finger tuple: (MCP, PIP, DIP flexion, abduction), degrees; abduction positive toward the thumb side.
EXT = (0., 0., 0., 0.)
FIST = (88., 92., 18., 0.)          # folded into the palm; fingertips on the palmar surface (rig proportions)
FIST_BY_FINGER = dict(index=(88., 92., 15., 0.), middle=(88., 92., 22., 0.), ring=(88., 92., 18., 0.),
                      pinky=(78., 80., 0., 0.))
CURL_C = (32., 42., 22., 0.)
def _together_abductions() -> dict:
    """Abductions (degrees) that make straight fingers touch: the middle finger stays at 0 and each neighbour turns
    toward it until its fingertip is two finger radii from the neighbour's straight finger (point to segment; the
    fingers differ in length, so tips are not level). Bisection on the rig's knuckle spacing and finger lengths: the
    knuckles are 20-24 mm apart, wider than a finger, so touching fingers converge slightly."""
    def segment(finger, abd):
        a = math.radians(abd)
        base = np.asarray(MCP[finger], dtype=np.float64)
        return base, base + sum(LENGTHS[finger]) * np.array([math.sin(a), math.cos(a), 0.])

    def gap(point, a, b):
        t = float(np.clip((point - a) @ (b - a) / ((b - a) @ (b - a)), 0., 1.))
        return float(np.linalg.norm(point - (a + t * (b - a))))

    out = dict(middle=0.)
    for finger, neighbour, sign in (("index", "middle", -1.), ("ring", "middle", 1.), ("pinky", "ring", 1.)):
        lo, hi = 0., 25.
        for _ in range(60):
            mid = .5 * (lo + hi)
            if gap(segment(finger, sign * mid)[1], *segment(neighbour, out[neighbour])) > 2 * FINGER_RADIUS:
                lo = mid
            else:
                hi = mid
        out[finger] = round(sign * lo, 3)
    return out


TOGETHER = _together_abductions()       # extended fingers touching side by side (U, H, B; C and the rest hand too)


def _f(base, abd=None, **over):
    m, p, d, a = base
    out = dict(mcp=m, pip=p, dip=d, abd=a if abd is None else abd)
    out.update(over)
    return out


def _fist(**over):
    return {f: _f(FIST_BY_FINGER[f], **over.get(f, {})) for f in FINGERS}


def _fold(finger: str):
    return _f(FIST_BY_FINGER[finger])


LETTERS = {
    # Each letter: fingers (angles), thumb (nominal angles az, el, mcp, ip, bend; ``target`` places the tip by IK),
    # orientation, movement, the description it follows (paraphrased) and what a reviewer should doubt.
    "A": dict(fingers=_fist(), thumb=dict(az=10., el=8., mcp=0., ip=5., bend=40., target="beside_index"),
              orientation="forward",
              describes="closed fist, thumb straight up along the side of the index finger",
              doubt="thumb height: at the index's middle knuckle here; some signers rest it lower"),
    "B": dict(fingers={f: _f(EXT, abd=TOGETHER[f]) for f in FINGERS},
              thumb=dict(az=-5., el=45., mcp=35., ip=30., bend=70., target="palm_base_ring"),
              orientation="forward",
              describes="four fingers straight up and together, thumb folded across the palm",
              doubt="thumb tip position on the palm (near the ring finger's base here)"),
    "C": dict(fingers={f: _f(CURL_C, abd=TOGETHER[f]) for f in FINGERS},
              thumb=dict(az=35., el=40., mcp=12., ip=12., bend=25.), orientation="side",
              describes="fingers together and curved, thumb curved opposite: the hand forms a C, palm to the side",
              doubt="openness of the C (thumb-index gap ~4-5 cm here)"),
    "D": dict(fingers=dict(index=_f(EXT), middle=_f((58., 72., 30., -2.)), ring=_f((60., 72., 30., 0.)),
                           pinky=_f((62., 72., 30., 2.))),
              thumb=dict(az=-5., el=50., mcp=25., ip=15., bend=55., target="tip_of:middle"),
              orientation="forward",
              describes="index straight up, the other three fingers curve to touch the thumb tip",
              doubt="whether the ring and little fingers also touch the thumb or only rest beside the middle"),
    "E": dict(fingers=dict(index=_f((18., 100., 65., -2.)), middle=_f((18., 100., 65., 0.)),
                           ring=_f((20., 100., 65., 1.)), pinky=_f((26., 95., 60., 3.))),
              thumb=dict(az=-15., el=40., mcp=45., ip=45., bend=75., target="under_tips"),
              orientation="forward",
              describes="fingers bent at the middle joints, fingertips resting on the thumb folded across the palm",
              doubt="closed E (tips on the thumb) chosen; an open E (tips above the thumb) is also common"),
    "F": dict(fingers=dict(index=_f((45., 55., 35., 0.)), middle=_f(EXT, abd=-2.), ring=_f(EXT, abd=-8.),
                           pinky=_f(EXT, abd=-14.)),
              thumb=dict(az=20., el=50., mcp=20., ip=20., bend=45., target="tip_of:index"),
              orientation="forward",
              describes="index and thumb tips touch in a circle, the other three fingers straight and spread",
              doubt="spread of the three fingers"),
    "G": dict(fingers=dict(index=_f(EXT), middle=_fold("middle"), ring=_fold("ring"), pinky=_fold("pinky")),
              thumb=dict(az=55., el=0., mcp=30., ip=20., bend=90.), orientation="point_medial",
              describes="index and thumb straight and parallel, pointing sideways, palm toward the signer",
              doubt="thumb's last bone within 5 degrees of parallel to the index, 2 cm gap; palm in vs. down varies"),
    "H": dict(fingers=dict(index=_f(EXT, abd=TOGETHER["index"]), middle=_f(EXT, abd=TOGETHER["middle"]),
                           ring=_fold("ring"), pinky=_fold("pinky")),
              thumb=dict(az=-5., el=45., mcp=25., ip=20., bend=55., target="on_ring"),
              orientation="point_medial_down",
              describes="index and middle straight together pointing sideways, palm toward the signer and down",
              doubt="palm in (toward signer) vs. palm down; both are described"),
    "I": dict(fingers=dict(index=_fold("index"), middle=_fold("middle"), ring=_fold("ring"), pinky=_f(EXT, abd=-4.)),
              thumb=dict(az=-5., el=40., mcp=30., ip=20., bend=60., target="across_fingers"),
              orientation="forward",
              describes="fist with the little finger straight up, thumb across the folded fingers",
              doubt="thumb across the fingers (S-like) chosen; some draw it beside the index (A-like)"),
    "J": dict(fingers=dict(index=_fold("index"), middle=_fold("middle"), ring=_fold("ring"), pinky=_f(EXT, abd=-4.)),
              thumb=dict(az=-5., el=40., mcp=30., ip=20., bend=60., target="across_fingers"),
              orientation="forward", movement="J",
              describes="I handshape; the little finger traces a J: down, then curving toward the signer's "
                        "midline and up, the palm turning toward the signer",
              doubt="size and depth of the hook; how far the palm turns"),
    "K": dict(fingers=dict(index=_f(EXT, abd=6.), middle=_f((45., 5., 0., -14.)), ring=_fold("ring"), pinky=_fold("pinky")),
              thumb=dict(az=5., el=50., mcp=15., ip=5., bend=40., target="middle_base"),
              orientation="forward",
              describes="index straight up, middle angled forward, thumb tip touching the middle finger between them",
              doubt="angle of the middle finger; thumb contact point; K, R and U share the raised index and middle, so "
                    "K depends on the forward middle finger and the visible thumb between them"),
    "L": dict(fingers=dict(index=_f(EXT), middle=_fold("middle"), ring=_fold("ring"), pinky=_fold("pinky")),
              thumb=dict(az=80., el=5., mcp=0., ip=0., bend=30.), orientation="forward",
              describes="index straight up, thumb straight out to the side: an L",
              doubt="none known"),
    "M": dict(fingers=dict(index=_f((80., 75., 20., -2.)), middle=_f((80., 75., 20., 0.)),
                           ring=_f((80., 75., 20., 1.)), pinky=_fold("pinky")),
              thumb=dict(az=-20., el=35., mcp=40., ip=10., bend=80., target="protrude:ring+pinky"),
              orientation="forward",
              describes="thumb tucked under the index, middle and ring fingers, its tip protruding between ring and "
                        "little",
              doubt="v3: the tip comes forward to the folded fingers' front (v2 hid it 7-8 mm behind them); the rig's "
                    "finger gap is about 4 mm, so only a sliver shows. Fingers kept as v2 (charts' tight form; "
                    "Lifeprint and Signing Savvy say fluent signers drape them more loosely)"),
    "N": dict(fingers=dict(index=_f((80., 75., 20., -2.)), middle=_f((80., 75., 20., 0.)), ring=_fold("ring"),
                           pinky=_fold("pinky")),
              thumb=dict(az=-15., el=35., mcp=35., ip=10., bend=75., target="protrude:middle+ring"),
              orientation="forward",
              describes="thumb tucked under the index and middle fingers, its tip protruding between middle and ring",
              doubt="as M"),
    "O": dict(fingers=dict(index=_f((45., 60., 30., -2.)), middle=_f((48., 60., 30., 0.)),
                           ring=_f((52., 60., 30., 2.)), pinky=_f((56., 60., 30., 4.))),
              thumb=dict(az=15., el=50., mcp=20., ip=20., bend=40., target="tip_of:index+middle"),
              orientation="side",
              describes="all fingertips curve to meet the thumb tip: an O, palm to the side",
              doubt="roundness; palm sideways vs. forward"),
    "P": dict(fingers=dict(index=_f(EXT, abd=6.), middle=_f((45., 5., 0., -14.)), ring=_fold("ring"), pinky=_fold("pinky")),
              thumb=dict(az=5., el=50., mcp=15., ip=5., bend=40., target="middle_base"),
              orientation="point_forward_down",
              describes="K handshape turned down: index points forward, middle points down, palm down",
              doubt="how far the hand points down; wrist flexion"),
    "Q": dict(fingers=dict(index=_f(EXT), middle=_fold("middle"), ring=_fold("ring"), pinky=_fold("pinky")),
              thumb=dict(az=55., el=0., mcp=30., ip=20., bend=90.), orientation="point_down",
              describes="G handshape turned down: index and thumb point down",
              doubt="palm toward the signer vs. down; the thumb-index gap"),
    "R": dict(fingers=dict(index=_f((8., 10., 0., -4.)), middle=_f((-8., 20., 10., 20.)), ring=_fold("ring"),
                           pinky=_fold("pinky")),
              thumb=dict(az=-5., el=45., mcp=25., ip=20., bend=55., target="on_ring"),
              orientation="forward",
              describes="index and middle crossed, the middle over the back of the index, thumb holds the others",
              doubt="crossing depth: fingers are drawn without twist (the state has no finger roll)"),
    "S": dict(fingers=_fist(), thumb=dict(az=-5., el=40., mcp=30., ip=20., bend=60., target="across_fingers"),
              orientation="forward",
              describes="closed fist, thumb across the front of the index and middle fingers",
              doubt="none known; must differ from A (thumb beside) and T/M/N (thumb under)"),
    "T": dict(fingers=dict(index=_f((55., 100., 30., 4.)), middle=_fold("middle"), ring=_fold("ring"),
                           pinky=_fold("pinky")),
              thumb=dict(az=10., el=45., mcp=20., ip=5., bend=50., target="under_index_gap"),
              orientation="forward",
              describes="thumb under the curled index finger, its tip protruding between the index and middle fingers",
              doubt="v3: the tip sits between index and middle at the index's knuckle, level with it (v2 put the "
                    "thumb in front of the index, as in S). Planar fingers: the index cannot roll over the thumb, so "
                    "it curls beside it"),
    "U": dict(fingers=dict(index=_f(EXT, abd=TOGETHER["index"]), middle=_f(EXT, abd=TOGETHER["middle"]),
                           ring=_fold("ring"), pinky=_fold("pinky")),
              thumb=dict(az=-5., el=45., mcp=25., ip=20., bend=55., target="on_ring"),
              orientation="forward",
              describes="index and middle straight up together, thumb holds ring and little fingers",
              doubt="none known; must differ from V (spread) and H (sideways)"),
    "V": dict(fingers=dict(index=_f(EXT, abd=14.), middle=_f(EXT, abd=-12.), ring=_fold("ring"), pinky=_fold("pinky")),
              thumb=dict(az=-5., el=45., mcp=25., ip=20., bend=55., target="on_ring"),
              orientation="forward",
              describes="index and middle straight up and spread in a V, thumb holds ring and little fingers",
              doubt="none known"),
    "W": dict(fingers=dict(index=_f(EXT, abd=10.), middle=_f(EXT, abd=0.), ring=_f(EXT, abd=-10.),
                           pinky=_f((50., 70., 30., 0.))),
              thumb=dict(az=-10., el=50., mcp=30., ip=20., bend=65., target="tip_of:pinky"),
              orientation="forward",
              describes="index, middle and ring straight and spread, thumb tip touching the little finger's tip",
              doubt="none known"),
    "X": dict(fingers=dict(index=_f((0., 90., 45., 0.)), middle=_fold("middle"), ring=_fold("ring"), pinky=_fold("pinky")),
              thumb=dict(az=-5., el=40., mcp=30., ip=20., bend=60., target="across_middle"),
              orientation="three_quarter",
              describes="fist with the index raised (base joint straight) and hooked at the middle and end joints, "
                        "thumb against the folded middle finger",
              doubt="palm forward vs. sideways (sources differ; three-quarter here); thumb across vs. beside"),
    "Y": dict(fingers=dict(index=_fold("index"), middle=_fold("middle"), ring=_fold("ring"), pinky=_f(EXT, abd=-18.)),
              thumb=dict(az=80., el=5., mcp=0., ip=0., bend=30.), orientation="forward",
              describes="thumb and little finger straight out, the other fingers folded",
              doubt="none known"),
    "Z": dict(fingers=dict(index=_f(EXT), middle=_fold("middle"), ring=_fold("ring"), pinky=_fold("pinky")),
              thumb=dict(az=-5., el=45., mcp=25., ip=20., bend=55., target="on_middle"),
              orientation="forward", movement="Z",
              describes="index straight up from the fist, palm out; the tip traces a Z in the air (as the signer "
                        "writes it)",
              doubt="drawn as the signer would write it, so the viewer sees it mirrored (Wikipedia: left-handed "
                    "signing mirrors it, 'therefore unreversed for the viewer'); path size and speed have no "
                    "written reference"),
}

#: The v2 entries of the letters v3 changed, verbatim (``use_spec("v2")`` restores them; v2 is what
#: ``renders/fingerspelling-authored-v2`` shows, spec SHA-256 :data:`SPEC_SHA256_V2`).
LETTERS_V2 = {
    "M": dict(fingers=dict(index=_f((80., 75., 20., -2.)), middle=_f((80., 75., 20., 0.)),
                           ring=_f((80., 75., 20., 1.)), pinky=_fold("pinky")),
              thumb=dict(az=-20., el=35., mcp=40., ip=10., bend=80., target="under_ring_pinky"),
              orientation="forward",
              describes="thumb tucked under the index, middle and ring fingers, its tip between ring and little",
              doubt="rig proportions: the thumb shows less under the folded fingers than on a real hand"),
    "N": dict(fingers=dict(index=_f((80., 75., 20., -2.)), middle=_f((80., 75., 20., 0.)), ring=_fold("ring"),
                           pinky=_fold("pinky")),
              thumb=dict(az=-15., el=35., mcp=35., ip=10., bend=75., target="under_middle_ring"),
              orientation="forward",
              describes="thumb tucked under the index and middle fingers, its tip between middle and ring",
              doubt="as M"),
    "T": dict(fingers=dict(index=_f((62., 100., 40., -4.)), middle=_fold("middle"), ring=_fold("ring"),
                           pinky=_fold("pinky")),
              thumb=dict(az=10., el=45., mcp=20., ip=5., bend=50., target="between_index_middle"),
              orientation="forward",
              describes="thumb tip poking up between the index and middle fingers, the index folded over it",
              doubt="how much thumb tip shows; from the front T is closest to A and S (thumb in front of the "
                    "knuckles here, so it shows between index and middle)"),
    "X": dict(fingers=dict(index=_f((15., 95., 55., 0.)), middle=_fold("middle"), ring=_fold("ring"), pinky=_fold("pinky")),
              thumb=dict(az=-5., el=40., mcp=30., ip=20., bend=60., target="across_middle"),
              orientation="three_quarter",
              describes="fist with the index raised and hooked, thumb against the folded middle finger",
              doubt="palm forward vs. sideways; thumb across vs. beside"),
    "Z": dict(fingers=dict(index=_f(EXT), middle=_fold("middle"), ring=_fold("ring"), pinky=_fold("pinky")),
              thumb=dict(az=-5., el=45., mcp=25., ip=20., bend=55., target="on_middle"),
              orientation="forward_tilted", movement="Z",
              describes="index straight, the tip traces a Z in the air (as the signer writes it)",
              doubt="drawn as the signer would write it, so the viewer sees it mirrored; some sources say the "
                    "opposite"),
}
#: A thumb under the fingers (Baowidan 2021: such transitions need the thumb delay and the finger lift).
TUCKED_TARGETS = frozenset({"under_ring_pinky", "under_middle_ring", "between_index_middle", "under_tips",
                            "under_index_gap", "protrude:ring+pinky", "protrude:middle+ring"})

#: v3: written units that are not one letter. A double Z is one Z traced with a V handshape (Lifeprint "ZZ": "done
#: with a 'V,' 'forward-2,' or 'bent-V' handshape that traces a 'Z' movement ... any other way it would actually be
#: non-standard"; asl.land's fingerspelling chart: "sign the motion for the letter Z with the 2 or V hand shape").
UNITS = {
    "ZZ": dict(fingers=dict(index=_f(EXT, abd=14.), middle=_f(EXT, abd=-12.), ring=_fold("ring"), pinky=_fold("pinky")),
               thumb=dict(az=-5., el=45., mcp=25., ip=20., bend=55., target="on_ring"),
               orientation="forward", movement="Z",
               describes="double Z: the V handshape (as V) traces one Z, palm out",
               doubt="V chosen of Lifeprint's V, forward-2 and bent-V; spread as V"),
}
#: v3 switch: spell "ZZ" as the one UNITS["ZZ"] movement (v2 spelled two Zs with a slide).
DOUBLE_Z_UNIT = True
#: v3 switch: a movement path starts where the letter was formed (its offsets are taken relative to the path's first
#: point). v2 used :data:`MOVEMENTS` as written, so Z, whose path starts 3.6 cm from the letter's position, jumped
#: 3.6 cm in one frame at the start of every Z (ZOE frame 11 to 12).
MOVEMENT_FROM_LETTER = True

# Movement paths: wrist offsets (metres, world) and palm rotations about the forearm-up axis (degrees), as polyline
# keys (fraction of the movement, offset, roll). J is one smooth stroke; Z is three strokes with a stop at each corner.
MOVEMENTS = {
    "J": dict(strokes=[[(0., (0., 0., 0.), 0.), (.35, (0., -.035, 0.), 10.), (.65, (.012, -.055, .01), 60.),
                        (.85, (.03, -.045, .01), 100.), (1., (.038, -.03, 0.), 120.)]]),
    "Z": dict(strokes=[[(0., (.03, .02, 0.), 0.), (1., (-.03, .02, 0.), 0.)],
                       [(0., (-.03, .02, 0.), 0.), (1., (.03, -.035, 0.), 0.)],
                       [(0., (.03, -.035, 0.), 0.), (1., (-.03, -.035, 0.), 0.)]]),
}


# ---- geometry -------------------------------------------------------------------------------------------------------

def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def finger_points(finger: str, mcp: float, pip: float, dip: float, abd: float) -> np.ndarray:
    """(4, 3) hand-frame points of one finger: MCP, PIP, DIP, tip (planar flexion after abduction)."""
    a = math.radians(abd)
    u = np.array([math.sin(a), math.cos(a), 0.])
    n = np.array([0., 0., 1.])
    out = [np.asarray(MCP[finger], dtype=np.float64)]
    total = 0.
    for length, angle in zip(LENGTHS[finger], (mcp, pip, dip)):
        total += math.radians(angle)
        out.append(out[-1] + length * (u * math.cos(total) + n * math.sin(total)))
    return np.stack(out)


def thumb_points(az: float, el: float, mcp: float, ip: float, bend: float) -> np.ndarray:
    """(4, 3) hand-frame points of the thumb: CMC, MCP, IP, tip (module docstring)."""
    a, e = math.radians(az), math.radians(el)
    d1 = np.array([math.sin(a) * math.cos(e), math.cos(a) * math.cos(e), math.sin(e)])
    z = np.array([0., 0., 1.])
    e1 = z - (z @ d1) * d1
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(e1, d1)                          # toward the little-finger side
    b = math.cos(math.radians(bend)) * e1 + math.sin(math.radians(bend)) * e2
    out = [np.asarray(CMC, dtype=np.float64)]
    out.append(out[-1] + LENGTHS["thumb"][0] * d1)
    for length, angle in zip(LENGTHS["thumb"][1:], (mcp, mcp + ip)):
        t = math.radians(angle)
        out.append(out[-1] + length * (d1 * math.cos(t) + b * math.sin(t)))
    return np.stack(out)


def hand_points(pose: dict) -> np.ndarray:
    """(21, 3) hand-frame points in MediaPipe order (0 wrist, 1-4 thumb, 5-8 index, ... 17-20 little finger)."""
    out = np.zeros((21, 3))
    out[1:5] = thumb_points(**{k: pose["thumb"][k] for k in ("az", "el", "mcp", "ip", "bend")})
    for k, finger in enumerate(FINGERS):
        f = pose["fingers"][finger]
        out[5 + 4 * k:9 + 4 * k] = finger_points(finger, f["mcp"], f["pip"], f["dip"], f["abd"])
    return out


def _segment_samples(points: np.ndarray, per: int = 3) -> np.ndarray:
    return np.concatenate([points[:1]] + [points[k] + (points[k + 1] - points[k]) * (np.arange(1, per + 1) / per)[:, None]
                                          for k in range(len(points) - 1)])


def collision_spheres(points21: np.ndarray):
    """Core spheres for the self-intersection proxy: (centres (N, 3), radii (N,), adjacency (N, N) allowed to touch,
    chain id per sphere). Spheres along every bone (3 per bone), the palm grid; neighbours on one chain, finger bases
    with each other and with the palm, and the thumb's first bone with the palm, may touch."""
    chains = {"thumb": points21[1:5]}
    for k, finger in enumerate(FINGERS):
        chains[finger] = points21[5 + 4 * k:9 + 4 * k]
    centres, owner, order = [], [], []
    for name, pts in chains.items():
        s = _segment_samples(pts)
        centres.append(s)
        owner += [name] * len(s)
        order += list(range(len(s)))
    centres.append(np.asarray(PALM_SPHERES))
    owner += ["palm"] * len(PALM_SPHERES)
    order += [0] * len(PALM_SPHERES)
    centres = np.concatenate(centres)
    radii = np.full(len(centres), CORE_RADIUS)
    radii[-len(PALM_SPHERES):] = PALM_SPHERE_RADIUS
    owner, order = np.array(owner), np.array(order)
    same = owner[:, None] == owner[None, :]
    near = np.abs(order[:, None] - order[None, :]) <= 3
    base = (order <= 1) & (owner != "palm") & (owner != "thumb")
    thumb_base = (owner == "thumb") & (order <= 3)
    palm = owner == "palm"
    adjacency = (same & near) | (palm[:, None] & palm[None, :])
    adjacency |= (base[:, None] & base[None, :]) | (base[:, None] & palm[None, :]) | (palm[:, None] & base[None, :])
    adjacency |= (thumb_base[:, None] & palm[None, :]) | (palm[:, None] & thumb_base[None, :])
    return centres, radii, adjacency, owner


def collision_report(points21: np.ndarray) -> dict:
    """The worst overlap (metres) of non-adjacent core spheres and the pair's chains; zero means no deep overlap."""
    centres, radii, adjacency, owner = collision_spheres(points21)
    d = np.linalg.norm(centres[:, None] - centres[None, :], axis=-1)
    overlap = np.where(~adjacency & np.triu(np.ones_like(adjacency), 1), radii[:, None] + radii[None, :] - d, -1.)
    i, j = np.unravel_index(np.argmax(overlap), overlap.shape)
    return dict(max_overlap_m=round(float(max(overlap[i, j], 0.)), 5),
                pair=(str(owner[i]), str(owner[j])) if overlap[i, j] > 0 else None)


def collision_rate_of(points: np.ndarray) -> float:
    """``hand_graph.metrics.collision_rate`` of (T, 21, 3) hand-frame points with the core-sphere proxy."""
    import torch
    from ..hand_graph.metrics import collision_rate
    points = np.asarray(points, dtype=np.float64).reshape(-1, 21, 3)
    spheres = [collision_spheres(p) for p in points]
    joints = torch.from_numpy(np.stack([s[0] for s in spheres]))
    return collision_rate(joints, torch.from_numpy(spheres[0][1]), torch.from_numpy(spheres[0][2]))


VIEW = (0., 0., 1.)            # toward the viewer (the renders' fixed camera), in the state's world frame


def thumb_view_clearance(unit: str, samples: int = 9) -> np.ndarray:
    """How visible the thumb's last bone is from the front: for ``samples`` points from the IP joint to the tip, the
    clearance (metres) between a ray from the thumb's front surface toward the viewer (:data:`VIEW`, through the unit's
    orientation) and the nearest finger surface (bone axis less :data:`FINGER_RADIUS`). Positive: that point shows;
    negative: a finger covers it. A rig-only measure (capsules, no skin), for the contacts the references name: M, N
    and T's tip "protrudes" between two fingers, S's thumb lies across the front, A's beside the index."""
    pose = handshape(unit)
    p = hand_points(pose)
    v = orientation(unit_spec(unit)["orientation"]).T @ np.asarray(VIEW)
    bones = [(p[a], p[b]) for k in range(4) for a, b in ((5 + 4 * k, 6 + 4 * k), (6 + 4 * k, 7 + 4 * k),
                                                           (7 + 4 * k, 8 + 4 * k))]
    s = np.linspace(0., 1., 41)
    out = []
    for f in np.linspace(0., 1., samples):
        o = p[3] + f * (p[4] - p[3]) + .8 * THUMB_RADIUS * v
        best = np.inf
        for a, b in bones:
            q = a + s[:, None] * (b - a)
            t = np.clip((q - o) @ v, 0., None)
            best = min(best, float(np.linalg.norm(o + t[:, None] * v - q, axis=1).min()))
        out.append(best - FINGER_RADIUS)
    return np.array(out)


# ---- thumb contacts -------------------------------------------------------------------------------------------------

def _palmar_normal(f: dict) -> np.ndarray:
    """Palm-side normal of a finger's proximal bone (+z when straight, -y when flexed 90 degrees)."""
    a, t = math.radians(f["abd"]), math.radians(f["mcp"])
    u = np.array([math.sin(a), math.cos(a), 0.])
    return -math.sin(t) * u + math.cos(t) * np.array([0., 0., 1.])


def thumb_target(kind: str, fingers: dict) -> tuple[np.ndarray, np.ndarray]:
    """Where the thumb tip goes, from the finger points (:data:`THUMB_TARGETS`), and per-axis weights (hand frame): a
    low weight leaves that axis to the thumb's nominal angles (e.g. how far up the index the thumb of A reaches)."""
    P = {f: finger_points(f, **fingers[f]) for f in FINGERS}
    cd = CONTACT_DISTANCE
    full = np.ones(3)
    if kind.startswith("tip_of:"):
        names = kind.split(":", 1)[1].split("+")
        tip = np.mean([P[n][3] for n in names], axis=0)
        return tip + cd * _unit(np.asarray(CMC) - tip), full
    if kind == "beside_index":                   # along the radial side of the folded index, up to its knuckle
        return P["index"][1] + np.array([cd, .004, -.006]), np.array([1., .15, 1.])
    if kind == "across_fingers":                 # over the front of the folded middle fingers' middle bones
        return .5 * (P["middle"][1] + P["middle"][2]) + np.array([-.004, 0., cd]), np.array([.3, 1., 1.])
    if kind == "across_middle":                  # against the folded middle finger (X)
        return .5 * (P["middle"][1] + P["middle"][2]) + np.array([-.006, -.002, cd + .002]), np.array([.3, 1., 1.])
    if kind == "on_ring":                        # holding the folded ring (and little) finger down
        return .5 * (P["ring"][1] + P["ring"][2]) + np.array([0., 0., cd]), np.array([.5, 1., 1.])
    if kind == "on_middle":                      # holding the folded middle, ring and little fingers
        return .5 * (P["middle"][1] + P["middle"][2]) + np.array([-.004, 0., cd]), np.array([.5, 1., 1.])
    if kind == "palm_base_ring":                 # folded across the palm, tip toward the ring and little fingers' base
        return np.array([-.010, .074, PALM_SURFACE + THUMB_RADIUS - .002]), np.array([.4, .5, 1.])
    if kind == "under_tips":                     # under the fingertips of the bent fingers
        tips = np.mean([P[n][3] for n in ("index", "middle", "ring")], axis=0)
        return tips + np.array([-.004, .0, -(cd - .002)]), np.array([.4, 1., 1.])
    if kind == "between_index_middle":           # tip showing in front, between the index's and middle's knuckles
        x = .5 * (P["index"][0][0] + P["middle"][0][0])
        y = .5 * (P["index"][1][1] + P["middle"][1][1]) + .004
        z = max(P["index"][1][2], P["middle"][1][2]) + .009      # in front of the knuckles, so it shows
        return np.array([x, y, z]), full
    if kind in ("under_ring_pinky", "under_middle_ring"):
        a, b = ("ring", "pinky") if kind == "under_ring_pinky" else ("middle", "ring")
        mid = .5 * (np.asarray(MCP[a]) + np.asarray(MCP[b]))
        return np.array([mid[0], .075, .019]), np.array([1., .5, 1.])
    if kind == "under_index_gap":                # v3 T: tip up out of the gap between index and middle, at the curled
        x = .5 * (P["index"][1][0] + P["middle"][1][0])     # index's knuckle and level with its bent finger (v2: in
        return np.array([x, P["index"][1][1] + .004, P["index"][1][2] + .008]), full   # front of it, as in S)
    if kind.startswith("protrude:"):             # v3 M/N: tip out between two folded fingers, its front level with them
        a, b = kind.split(":", 1)[1].split("+")
        x = .5 * (P[a][2][0] + P[b][2][0])
        return np.array([x, PROTRUDE_Y, P[b][2][2] + PROTRUDE_DEPTH]), full
    if kind == "middle_base":                    # under the forward-angled middle finger, between it and the index
        f = fingers["middle"]
        on = P["middle"][0] + .7 * (P["middle"][1] - P["middle"][0])
        return on + cd * _palmar_normal(f) + np.array([.011, 0., .004]), np.array([1., .4, 1.])
    raise ValueError(f"unknown thumb target {kind!r}")


THUMB_TARGETS = ("tip_of:<fingers>", "beside_index", "across_fingers", "across_middle", "on_ring", "on_middle",
                 "palm_base_ring", "under_tips", "between_index_middle", "under_ring_pinky", "under_middle_ring",
                 "middle_base")


#: Deterministic extra starting points for the thumb's inverse kinematics (offsets from the nominal az, el, bend).
THUMB_SEEDS = ((0., 0., 0.), (25., 0., 0.), (-25., 0., 0.), (0., 30., 0.), (25., 30., -20.), (-25., 30., 20.),
               (45., 15., 0.), (-40., 20., 20.))


def solve_thumb(thumb: dict, fingers: dict) -> dict:
    """The thumb's angles: its nominal ones, or (with a ``target``) the angles inside :data:`THUMB_LIMITS` nearest to
    the nominal ones that put the tip on the target (per-axis weights) and keep the thumb's core spheres clear of the
    fingers and the palm. Deterministic: least squares from the nominal angles and from each of :data:`THUMB_SEEDS`,
    the lowest cost kept (ties: the first)."""
    from scipy.optimize import least_squares
    keys = ("az", "el", "mcp", "ip", "bend")
    nominal = np.array([thumb[k] for k in keys], dtype=np.float64)
    if not thumb.get("target"):
        return {k: float(thumb[k]) for k in keys}
    target, weights = thumb_target(thumb["target"], fingers)
    finger_pts = np.concatenate([_segment_samples(finger_points(f, **fingers[f]))[2:] for f in FINGERS])
    palm = np.asarray(PALM_SPHERES)
    lo = np.array([THUMB_LIMITS[k][0] for k in keys])
    hi = np.array([THUMB_LIMITS[k][1] for k in keys])
    contact = thumb["target"].startswith("tip_of:")
    scale = np.array([60., 60., 60., 60., 90.])

    def residual(q):
        pts = thumb_points(*q)
        samples = _segment_samples(pts)
        d = np.linalg.norm(samples[2:][:, None] - finger_pts[None], axis=-1)
        clear = np.clip(2 * CORE_RADIUS + .0005 - d, 0., None).max(1) / .0005
        if contact:                                    # the touching tip itself is wanted
            clear = clear * 0.
        dp = np.linalg.norm(samples[4:][:, None] - palm[None], axis=-1)
        clear_palm = np.clip(CORE_RADIUS + PALM_SPHERE_RADIUS + .0005 - dp, 0., None).max(1) / .0005
        return np.concatenate([weights * (pts[3] - target) / .002, (q - nominal) / scale, clear, clear_palm])

    best = None
    for seed in THUMB_SEEDS:
        start = np.clip(nominal + np.array([seed[0], seed[1], 0., 0., seed[2]]), lo, hi)
        solved = least_squares(residual, start, bounds=(lo, hi), method="trf", xtol=1e-10, ftol=1e-10, gtol=1e-10,
                               max_nfev=1000)
        if best is None or solved.cost < best.cost - 1e-12:
            best = solved
    out = {k: float(v) for k, v in zip(keys, best.x)}
    out["target_error_m"] = float(np.linalg.norm(weights * (thumb_points(*best.x)[3] - target)))
    return out


_RESOLVED: dict = {}


def unit_spec(unit: str) -> dict:
    """The spec of a spelled unit: a letter of :data:`LETTERS`, or (v3) a :data:`UNITS` entry such as ``"ZZ"``."""
    unit = unit.upper()
    if unit in LETTERS:
        return LETTERS[unit]
    if DOUBLE_Z_UNIT and unit in UNITS:
        return UNITS[unit]
    raise KeyError(unit)


def units(word: str) -> list[str]:
    """The word's spelled units, left to right: one per letter, except (v3, :data:`DOUBLE_Z_UNIT`) a double Z, which
    is one ``"ZZ"`` unit ("ZZZ" is ZZ then Z)."""
    letters = [c for c in word.upper()]
    out, k = [], 0
    while k < len(letters):
        if DOUBLE_Z_UNIT and letters[k] == "Z" and k + 1 < len(letters) and letters[k + 1] == "Z":
            out.append("ZZ")
            k += 2
        else:
            out.append(letters[k])
            k += 1
    return out


_SPECS = {"v3": None, "v2": None}


@contextmanager
def use_spec(version: str):
    """Temporarily switch the module to an earlier spec: ``"v2"`` restores the five letters v3 changed
    (:data:`LETTERS_V2`), turns the double-Z unit off and restores v2's version string, so :func:`spec_sha256` is
    :data:`SPEC_SHA256_V2` and every function draws v2 (the renders in ``renders/fingerspelling-authored-v2``).
    ``"v3"`` is the module's own state. Not thread-safe: it swaps module globals and the handshape cache."""
    global SPEC_VERSION, DOUBLE_Z_UNIT, INFERENCE_METHOD, MOVEMENT_FROM_LETTER
    if version not in _SPECS:
        raise ValueError(f"unknown spec {version!r}; one of {sorted(_SPECS)}")
    saved = (SPEC_VERSION, DOUBLE_Z_UNIT, INFERENCE_METHOD, MOVEMENT_FROM_LETTER, {k: LETTERS[k] for k in LETTERS_V2},
             dict(_RESOLVED))
    try:
        if version == "v2":
            SPEC_VERSION, DOUBLE_Z_UNIT, MOVEMENT_FROM_LETTER = SPEC_VERSION_V2, False, False
            INFERENCE_METHOD = f"{SPEC_VERSION}: authored keyframes, not observed"
            LETTERS.update(LETTERS_V2)
            _RESOLVED.clear()
        yield version
    finally:
        SPEC_VERSION, DOUBLE_Z_UNIT, INFERENCE_METHOD, MOVEMENT_FROM_LETTER = saved[:4]
        LETTERS.update(saved[4])
        _RESOLVED.clear()
        _RESOLVED.update(saved[5])


def handshape(letter: str) -> dict:
    """The letter's resolved hand pose: finger angles and solved thumb angles (solved once and cached; every call
    returns a fresh deep copy, so a caller cannot change the cache)."""
    letter = letter.upper()
    if letter not in _RESOLVED:
        spec = unit_spec(letter)
        fingers = {f: dict(spec["fingers"][f]) for f in FINGERS}
        thumb = solve_thumb(spec["thumb"], fingers)
        _RESOLVED[letter] = dict(fingers=fingers, thumb=thumb)
    return copy.deepcopy(_RESOLVED[letter])


def rest_handshape() -> dict:
    """A relaxed hand for the arms at rest."""
    fingers = {f: dict(mcp=18. + 4 * k, pip=22. + 3 * k, dip=10., abd=TOGETHER[f]) for k, f in enumerate(FINGERS)}
    return dict(fingers=fingers, thumb=dict(az=35., el=30., mcp=10., ip=10., bend=30.))


def letter_features(letter: str) -> np.ndarray:
    """Hand-frame tip positions (5 x 3, metres) plus the world distal and palm axes, and a movement flag: what tells
    two letters apart."""
    pose = handshape(letter)
    p = hand_points(pose)
    o = orientation(unit_spec(letter)["orientation"])
    move = {"J": 1., "Z": -1.}.get(unit_spec(letter).get("movement"), 0.)
    return np.concatenate([p[[4, 8, 12, 16, 20]].ravel(), .05 * o[:, 1], .05 * o[:, 2], [.05 * move]])


# ---- orientation and arm ---------------------------------------------------------------------------------------------

def orientation(name: str, *, side: str = "Right") -> np.ndarray:
    """(3, 3) world matrix whose columns are the hand's radial, distal and palmar axes (right hand: proper rotation)."""
    o = ORIENTATIONS[name]
    d = _unit(o["distal"])
    p = np.asarray(o["palm"], dtype=np.float64)
    p = _unit(p - (p @ d) * d)
    r = np.cross(d, p) if side == "Right" else np.cross(p, d)
    return np.stack([r, d, p], axis=1)


def two_link_elbow(shoulder, wrist, pole, upper: float = UPPER_ARM, fore: float = FOREARM) -> np.ndarray:
    """The elbow of a two-bone arm from shoulder to wrist (nominal lengths, the reach clipped), bent toward ``pole``."""
    shoulder, wrist, pole = (np.asarray(v, dtype=np.float64) for v in (shoulder, wrist, pole))
    axis = wrist - shoulder
    dist = float(np.clip(np.linalg.norm(axis), abs(upper - fore) + 1e-6, upper + fore - 1e-6))
    axis = axis / np.linalg.norm(axis)
    a = (upper ** 2 - fore ** 2 + dist ** 2) / (2 * dist)
    h = math.sqrt(max(upper ** 2 - a ** 2, 0.))
    toward = pole - shoulder
    toward = toward - (toward @ axis) * axis
    toward = toward / np.linalg.norm(toward)
    return shoulder + a * axis + h * toward


# ---- schedule ---------------------------------------------------------------------------------------------------------

def _minimum_jerk(s):
    s = np.clip(s, 0., 1.)
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def _window(s, window):
    a, b = window
    return _minimum_jerk((s - a) / (b - a))


def _lerp(a, b, w):
    return a + (b - a) * w


def letter_timing(n: int, timing: dict | None = None) -> dict:
    """Seconds per letter slot for an ``n``-letter word (the meaning pack's ``vocabulary_expansion.LETTER_TIMING``)
    and the hold and transition inside it."""
    from .vocabulary_expansion import LETTER_TIMING, letter_seconds
    slot = letter_seconds(n, timing)
    if slot <= HOLD_SECONDS:
        raise ValueError("a letter slot must be longer than its hold")
    return dict(slot=slot, hold=HOLD_SECONDS, transition=slot - HOLD_SECONDS,
                style=dict(LETTER_TIMING, **(timing or {}))["style"])


@dataclass(frozen=True)
class Key:
    """A hand state: the hand pose, the wrist position (world, metres) and the hand's orientation matrix."""
    pose: dict
    wrist: np.ndarray
    rot: np.ndarray
    pole: np.ndarray
    letter: str | None = None
    tucked: bool = False


def _letter_key(letter: str, index: int, previous: str | None, drift_slides: float) -> Key:
    spec = unit_spec(letter)
    o = ORIENTATIONS[spec["orientation"]]
    shoulder = np.array([-SHOULDER_HALF, SHOULDER_HEIGHT, 0.])
    drift = max(DRIFT_PER_LETTER * index, DRIFT_CAP) + drift_slides
    wrist = shoulder + np.asarray(SPELL_WRIST) + np.asarray(o["offset"]) + np.array([drift, 0., 0.])
    return Key(pose=handshape(letter), wrist=wrist, rot=orientation(spec["orientation"]),
               pole=shoulder + np.asarray(o["pole"]), letter=letter,
               tucked=spec["thumb"].get("target") in TUCKED_TARGETS)


def _rest_key(side: str = "Right") -> Key:
    sign = 1. if side == "Left" else -1.
    shoulder = np.array([sign * SHOULDER_HALF, SHOULDER_HEIGHT, 0.])
    e = np.asarray(LEFT_REST["elbow"]) * np.array([sign, 1., 1.])
    w = np.asarray(LEFT_REST["wrist"]) * np.array([sign, 1., 1.])
    elbow = shoulder + UPPER_ARM * _unit(e)
    wrist = elbow + FOREARM * _unit(w - e)
    distal = _unit(wrist - elbow)
    palm = np.array([-sign, 0., -.3])                 # palm toward the thigh, a little back
    palm = _unit(palm - (palm @ distal) * distal)
    radial = np.cross(distal, palm) if side == "Right" else np.cross(palm, distal)
    return Key(pose=rest_handshape(), wrist=wrist, rot=np.stack([radial, distal, palm], axis=1), pole=elbow)


def _rotate_about(rot: np.ndarray, axis, degrees: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation
    return Rotation.from_rotvec(_unit(axis) * math.radians(degrees)).as_matrix() @ rot


#: Thumb via-points tried when a direct transition would pass the thumb through a finger: the thumb swings out of the
#: palm (palmar abduction, ``el`` up) and opens (``mcp``/``ip`` reduced) halfway. (az, el raise, opening share.)
THUMB_VIAS = ((10., 25., .5), (15., 45., .2))
TRANSITION_SAMPLES = 17
#: Sequential timings tried last: the thumb leads (moves first, the fingers follow) or the fingers lead.
SEQUENTIAL_WINDOWS = (dict(thumb=(0., .6), fingers=(.35, 1.)), dict(thumb=(.4, 1.), fingers=(0., .65)))


def _via_thumb(ta: dict, tb: dict, via) -> dict:
    d_az, d_el, share = via
    hi = {k: THUMB_LIMITS[k][1] for k in THUMB_LIMITS}
    return dict(az=min(max(ta["az"], tb["az"]) + d_az, hi["az"]), el=min(max(ta["el"], tb["el"]) + d_el, hi["el"]),
                mcp=share * min(ta["mcp"], tb["mcp"]), ip=share * min(ta["ip"], tb["ip"]),
                bend=.5 * (ta["bend"] + tb["bend"]))


def _transition_plan(a: Key, b: Key) -> dict:
    """Per-chain sub-windows of a transition and its via-points, chosen in a fixed order (Baowidan 2021's thumb-delay
    and finger-flip fixes, generalised): a thumb that goes under the fingers moves late and one that comes out moves
    early; then the first of (direct, fingers lifted halfway, thumb swung out halfway (:data:`THUMB_VIAS`), both) whose
    sampled poses keep the self-intersection proxy clear is kept, else the one with the least overlap."""
    windows = dict(PHASE_WINDOWS)
    if a.tucked and not b.tucked:
        windows["thumb"] = THUMB_EARLY_WINDOW
    elif b.tucked and not a.tucked:
        windows["thumb"] = THUMB_DELAY_WINDOW
    candidates = [dict(lift=False, thumb_via=None), dict(lift=True, thumb_via=None)]
    for via in THUMB_VIAS:
        candidates += [dict(lift=False, thumb_via=_via_thumb(a.pose["thumb"], b.pose["thumb"], via)),
                       dict(lift=True, thumb_via=_via_thumb(a.pose["thumb"], b.pose["thumb"], via))]
    if a.tucked or b.tucked:                      # a thumb going under or out from under the fingers: lift first
        candidates = [c for c in candidates if c["lift"]] + [c for c in candidates if not c["lift"]]
    for timing in SEQUENTIAL_WINDOWS:
        sequential = dict(thumb=timing["thumb"], **{f: timing["fingers"] for f in FINGERS})
        for via in THUMB_VIAS:
            candidates.append(dict(lift=True, thumb_via=_via_thumb(a.pose["thumb"], b.pose["thumb"], via),
                                   windows=sequential))
    def overlap(plan):
        return max(collision_report(hand_points(_blend_pose(a.pose, b.pose, s, plan)))["max_overlap_m"]
                   for s in np.linspace(0., 1., TRANSITION_SAMPLES))

    direct = overlap(dict(windows=windows, lift=False, thumb_via=None))
    best = None
    for k, c in enumerate(candidates):
        plan = dict(dict(windows=windows), **c)
        worst = overlap(plan)
        if best is None or worst < best[0] - 1e-12:
            best = (worst, plan, k)
        if worst == 0.:
            break
    worst, plan, k = best
    return dict(plan, candidate=k, overlap_m=worst, direct_overlap_m=direct)


def _two_halves(start: dict, via: dict, end: dict, w: float, keys) -> dict:
    if w < .5:
        ww = float(_minimum_jerk(w / .5))
        return {k: _lerp(start[k], via[k], ww) for k in keys}
    ww = float(_minimum_jerk((w - .5) / .5))
    return {k: _lerp(via[k], end[k], ww) for k in keys}


def _blend_pose(a: dict, b: dict, s: float, plan: dict) -> dict:
    fingers = {}
    for f in FINGERS:
        w = float(_window(s, plan["windows"][f]))
        fa, fb = a["fingers"][f], b["fingers"][f]
        if plan.get("lift"):
            via = {k: (max(min(fa[k], fb[k]) - lift, FINGER_LIMITS[k][0]) if k != "abd" else .5 * (fa[k] + fb[k]))
                   for k, lift in zip(("mcp", "pip", "dip", "abd"), LIFT_DEG + (0.,))}
            fingers[f] = _two_halves(fa, via, fb, w, ("mcp", "pip", "dip", "abd"))
        else:
            fingers[f] = {k: _lerp(fa[k], fb[k], w) for k in ("mcp", "pip", "dip", "abd")}
    w = float(_window(s, plan["windows"]["thumb"]))
    keys = ("az", "el", "mcp", "ip", "bend")
    if plan.get("thumb_via"):
        thumb = _two_halves(a["thumb"], plan["thumb_via"], b["thumb"], w, keys)
    else:
        thumb = {k: _lerp(a["thumb"][k], b["thumb"][k], w) for k in keys}
    return dict(fingers=fingers, thumb=thumb)


def _slerp(ra: np.ndarray, rb: np.ndarray, w: float) -> np.ndarray:
    from scipy.spatial.transform import Rotation, Slerp
    return Slerp([0., 1.], Rotation.from_matrix(np.stack([ra, rb])))([w]).as_matrix()[0]


@dataclass
class Segment:
    """One stretch of the timeline: a hold, a transition between two keys, or a movement stroke."""
    kind: str
    start: float
    end: float
    a: Key
    b: Key | None = None
    plan: dict | None = None
    path: list | None = None
    bounce: float = 0.
    letter_index: int | None = None


def movement_strokes(movement: str) -> list:
    """The movement's strokes as drawn: :data:`MOVEMENTS`, shifted to start at the letter (v3,
    :data:`MOVEMENT_FROM_LETTER`)."""
    strokes = MOVEMENTS[movement]["strokes"]
    if not MOVEMENT_FROM_LETTER:
        return strokes
    origin = np.asarray(strokes[0][0][1], dtype=np.float64)
    return [[(f, tuple(float(v) for v in np.asarray(off) - origin), roll) for f, off, roll in stroke]
            for stroke in strokes]


def _movement_segments(letter: str, key: Key, start: float, seconds: float, index: int) -> tuple[list, Key]:
    strokes = movement_strokes(letter)
    per = seconds / len(strokes)
    out, t = [], start
    for stroke in strokes:
        out.append(Segment("move", t, t + per, key, path=stroke, letter_index=index))
        t += per
    off, roll = np.asarray(strokes[-1][-1][1]), strokes[-1][-1][2]
    end = Key(pose=key.pose, wrist=key.wrist + off, rot=_rotate_about(key.rot, key.rot[:, 1], roll), pole=key.pole,
              letter=key.letter, tucked=key.tucked)
    return out, end


def schedule(word: str, *, timing: dict | None = None) -> dict:
    """The word's timeline: segments in seconds from the clip start (rest hold, approach, letters, return, rest hold),
    and the core's start and end (first letter's hold start, last letter's hold end). ``letters`` are the spelled
    units (:func:`units`: v3 spells a double Z as one ``"ZZ"`` unit); ``written`` the letters. The slot length follows
    the written word's length (the timing table is by word length)."""
    written = [c for c in word.upper()]
    if not written or any(c not in LETTERS for c in written):
        raise ValueError("a spelled word is one or more of the letters A-Z")
    letters = units(word)
    n = len(letters)
    tm = letter_timing(len(written), timing)
    rest = _rest_key("Right")
    segments = [Segment("hold", 0., REST_HOLD_FRAMES / FPS, rest)]
    t = REST_HOLD_FRAMES / FPS
    slides = 0.
    keys = []
    previous_end = rest
    core_start = None
    holds = []
    for i, letter in enumerate(letters):
        double = i > 0 and letters[i - 1] == letter
        if double:
            slides += DOUBLE_SLIDE
        key = _letter_key(letter, i, letters[i - 1] if i else None, slides)
        keys.append(key)
        seconds = LEAD_SECONDS if i == 0 else tm["transition"]
        segments.append(Segment("transition", t, t + seconds, previous_end, key, plan=_transition_plan(previous_end, key),
                                bounce=BOUNCE if double else 0., letter_index=i))
        t += seconds
        if core_start is None:
            core_start = t
        hold = tm["hold"] + (FIRST_EXTRA_SECONDS if i == 0 else 0.) + (LAST_EXTRA_SECONDS if i == n - 1 else 0.)
        letter_start = t
        end_key = key
        movement = unit_spec(letter).get("movement")
        if movement:
            moves, end_key = _movement_segments(movement, key, t, MOVEMENT_SECONDS[movement], i)
            segments += moves
            t = moves[-1].end
        segments.append(Segment("hold", t, t + hold, end_key, letter_index=i))
        t += hold
        holds.append(dict(letter=letter, index=i, start=round(letter_start, 6), end=round(t, 6), double=double,
                          movement=movement))
        previous_end = end_key
    core_end = t
    segments.append(Segment("transition", t, t + TRAIL_SECONDS, previous_end, rest,
                            plan=_transition_plan(previous_end, rest)))
    t += TRAIL_SECONDS
    segments.append(Segment("hold", t, t + REST_HOLD_FRAMES / FPS, rest))
    t += REST_HOLD_FRAMES / FPS
    return dict(letters=letters, written=written, timing=tm, segments=segments, core=(core_start, core_end), seconds=t,
                holds=holds)


def _path_point(path, s):
    fractions = [p[0] for p in path]
    offsets = np.array([p[1] for p in path], dtype=np.float64)
    rolls = np.array([p[2] for p in path], dtype=np.float64)
    off = np.array([np.interp(s, fractions, offsets[:, k]) for k in range(3)])
    return off, float(np.interp(s, fractions, rolls))


def sample(segment: Segment, t: float) -> Key:
    """The hand state at time ``t`` inside ``segment``."""
    s = 0. if segment.end <= segment.start else float(np.clip((t - segment.start) / (segment.end - segment.start), 0, 1))
    if segment.kind == "hold":
        return segment.a
    if segment.kind == "move":
        off, roll = _path_point(segment.path, float(_minimum_jerk(s)))
        a = segment.a
        return Key(pose=a.pose, wrist=a.wrist + off, rot=_rotate_about(a.rot, a.rot[:, 1], roll), pole=a.pole,
                   letter=a.letter, tucked=a.tucked)
    a, b = segment.a, segment.b
    w = float(_minimum_jerk(s))
    wrist = _lerp(a.wrist, b.wrist, w) - np.array([0., segment.bounce * math.sin(math.pi * s), 0.])
    return Key(pose=_blend_pose(a.pose, b.pose, s, segment.plan), wrist=wrist, rot=_slerp(a.rot, b.rot, w),
               pole=_lerp(a.pole, b.pole, w))


def timeline(word: str, *, timing: dict | None = None, fps: float = FPS) -> dict:
    """Frames of a word at ``fps``: per frame the right hand's state; the core window in frames."""
    plan = schedule(word, timing=timing)
    frames = int(math.floor(plan["seconds"] * fps + 1e-9)) + 1
    times = np.arange(frames) / fps
    segments = plan["segments"]
    keys = []
    k = 0
    for t in times:
        while k < len(segments) - 1 and t >= segments[k].end - 1e-12:
            k += 1
        keys.append(sample(segments[k], t))
    lo = int(math.ceil(plan["core"][0] * fps - 1e-9))
    hi = min(int(math.floor(plan["core"][1] * fps + 1e-9)), frames - 1)
    return dict(plan=plan, times=times, keys=keys, lo=lo, hi=hi)


# ---- points to state ---------------------------------------------------------------------------------------------------

def world_hand(key: Key, side: str = "Right") -> np.ndarray:
    """(21, 3) world points of a hand: the right-hand model mirrored for the left (radial axis flips)."""
    local = hand_points(key.pose)
    return key.wrist + local @ key.rot.T


def body_points(right: Key, left: Key) -> tuple[np.ndarray, np.ndarray]:
    """(33, 3) pose points and visibility: upright torso, both arms to their wrists (elbows by two-bone IK)."""
    from ..data_engineering.video_landmarks import (L_ANKLE, L_ELBOW, L_HIP, L_KNEE, L_SHOULDER, L_WRIST, R_ANKLE,
                                                    R_ELBOW, R_HIP, R_KNEE, R_SHOULDER, R_WRIST)
    pts = np.zeros((33, 3))
    vis = np.zeros(33, dtype=bool)
    ls, rs = np.array([SHOULDER_HALF, SHOULDER_HEIGHT, 0.]), np.array([-SHOULDER_HALF, SHOULDER_HEIGHT, 0.])
    for idx, value in ((L_SHOULDER, ls), (R_SHOULDER, rs), (L_HIP, (HIP_HALF, 0., 0.)), (R_HIP, (-HIP_HALF, 0., 0.)),
                       (L_KNEE, (HIP_HALF, -.45, .02)), (R_KNEE, (-HIP_HALF, -.45, .02)),
                       (L_ANKLE, (HIP_HALF, -.88, 0.)), (R_ANKLE, (-HIP_HALF, -.88, 0.)),
                       (L_WRIST, left.wrist), (R_WRIST, right.wrist),
                       (L_ELBOW, two_link_elbow(ls, left.wrist, left.pole)),
                       (R_ELBOW, two_link_elbow(rs, right.wrist, right.pole))):
        pts[idx], vis[idx] = value, True
    return pts, vis


def forearm_roll_degrees(key: Key) -> float:
    """Signed roll (degrees) of the right hand about its forearm, relative to the neutral spelling posture
    (``ORIENTATIONS["forward"]`` at the spelling wrist), carried to the current forearm by the minimal rotation between
    the two forearm directions; positive turns the palm toward the signer's midline (supination, as in J)."""
    shoulder = np.array([-SHOULDER_HALF, SHOULDER_HEIGHT, 0.])
    neutral = _letter_key("L", 0, None, 0.) if LETTERS["L"]["orientation"] == "forward" else None
    if neutral is None:
        raise AssertionError("the neutral posture letter must use the forward orientation")
    f0 = _unit(neutral.wrist - two_link_elbow(shoulder, neutral.wrist, neutral.pole))
    f1 = _unit(key.wrist - two_link_elbow(shoulder, key.wrist, key.pole))
    axis = np.cross(f0, f1)
    sine, cosine = float(np.linalg.norm(axis)), float(f0 @ f1)
    if sine < 1e-9:
        carry = np.eye(3)
    else:
        from scipy.spatial.transform import Rotation
        carry = Rotation.from_rotvec(axis / sine * math.atan2(sine, cosine)).as_matrix()
    ref = carry @ neutral.rot[:, 2]
    ref, palm = ref - (ref @ f1) * f1, key.rot[:, 2] - (key.rot[:, 2] @ f1) * f1
    if np.linalg.norm(ref) < 1e-6 or np.linalg.norm(palm) < 1e-6:
        return 0.
    ref, palm = _unit(ref), _unit(palm)
    return float(np.degrees(np.arctan2(np.cross(ref, palm) @ f1, ref @ palm)))


def wrist_bend_degrees(key: Key, side: str = "Right") -> float:
    """Angle between the forearm (elbow to wrist) and the hand's distal axis."""
    shoulder = np.array([(-1. if side == "Right" else 1.) * SHOULDER_HALF, SHOULDER_HEIGHT, 0.])
    elbow = two_link_elbow(shoulder, key.wrist, key.pole)
    return float(np.degrees(np.arccos(np.clip(_unit(key.wrist - elbow) @ key.rot[:, 1], -1., 1.))))


NEUTRAL = dict(
    root_translation=(("torso_anchor",), "two-view-session-world-y-up-metres", "body-space-anthropometric-scale-v1",
                      ((0., 0., -.012),)),
    head_rotation=(("Head",), "mediapipe-face-geometry-roi-camera-v1", "mediapipe-tasks-swing-ik-y-up-v1",
                   ((1., 0., 0., 0., 1., 0.),)),
    head_translation=(("cyclopean_eye",), "two-view-session-world-y-up-metres", "body-space-anthropometric-scale-v1",
                      ((-.025, .19, .11),)),
    left_gaze=(("LeftEye",), "mediapipe-face-geometry-roi-camera-v1", "gaze-blendshape-calibrated-mpiifacegaze-v1",
               (tuple(_unit((-.1, -.2, .97))),)),
    right_gaze=(("RightEye",), "mediapipe-face-geometry-roi-camera-v1", "gaze-blendshape-calibrated-mpiifacegaze-v1",
                (tuple(_unit((-.1, -.2, .97))),)),
    blink=(("eyeBlinkLeft", "eyeBlinkRight"), "mediapipe-eyeBlink-as-eyelid-closure", "mediapipe-tasks-swing-ik-y-up-v1",
           ((.05,), (.05,))),
)
ROTATION_FRAME, ROTATION_CONVENTION = "two-view-triangulated-camera1-y-up", "sapiens-two-view-swing-ik-y-up-v1"
#: The conventions whose body and hand rotations are the same swing IK (``pose.mirror.CONVENTIONS``): a template may
#: lend its frame and convention names only if it is one of them.
SWING_IK_CONVENTIONS = ("mediapipe-tasks-swing-ik-y-up-v1", "sapiens-two-view-swing-ik-y-up-v1")
INFERENCE_METHOD = f"{SPEC_VERSION}: authored keyframes, not observed"


def spec_sha256() -> str:
    """SHA-256 of everything that shapes a spelled word: the letter table, geometry, limits, timing and placement."""
    payload = dict(version=SPEC_VERSION, letters=LETTERS, cmc=CMC, mcp=MCP, lengths=LENGTHS, radii=(FINGER_RADIUS,
                   THUMB_RADIUS, CORE_RADIUS, PALM_SURFACE, PALM_SPHERE_RADIUS), palm=PALM_SPHERES,
                   limits=(FINGER_LIMITS, THUMB_LIMITS, WRIST_BEND_LIMIT_DEG, FOREARM_ROLL_LIMIT_DEG),
                   timing=(HOLD_SECONDS, FIRST_EXTRA_SECONDS, LAST_EXTRA_SECONDS, MOVEMENT_SECONDS, LEAD_SECONDS,
                           TRAIL_SECONDS, REST_HOLD_FRAMES, PHASE_WINDOWS, THUMB_DELAY_WINDOW, THUMB_EARLY_WINDOW,
                           LIFT_DEG, THUMB_VIAS, TRANSITION_SAMPLES, SEQUENTIAL_WINDOWS),
                   placement=(SHOULDER_HALF, SHOULDER_HEIGHT, HIP_HALF, UPPER_ARM, FOREARM, SPELL_WRIST, SPELL_POLE,
                              DRIFT_PER_LETTER, DRIFT_CAP, DOUBLE_SLIDE, BOUNCE, LEFT_REST),
                   orientations=ORIENTATIONS, movements=MOVEMENTS, neutral=NEUTRAL)
    if SPEC_VERSION != SPEC_VERSION_V2:              # v3's additions; v2's payload is exactly as it was
        payload.update(units=UNITS, double_z_unit=DOUBLE_Z_UNIT, protrude=(PROTRUDE_Y, PROTRUDE_DEPTH),
                       movement_from_letter=MOVEMENT_FROM_LETTER)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=list).encode()).hexdigest()


def _template_hold(template, name: str, frames: int, source_sha: str):
    """A non-manual channel held at the template's per-element median over its valid frames (rotations: the chordal
    mean, re-orthonormalised); the template's labels and metadata."""
    from dataclasses import replace
    from ..pose.multichannel import CHANNELS
    c = template.channels[name]
    kind = CHANNELS[name][0]
    values = np.zeros(c.values.shape[1:], dtype=np.float64)
    valid = c.valid.any(0)
    for j in np.flatnonzero(valid):
        v = c.values[c.valid[:, j], j].astype(np.float64)
        if kind == "rotation_6d_columns":
            from .composition_space import chordal_mean, to_6d
            from .motion_metrics import _matrices
            values[j] = to_6d(chordal_mean(_matrices(v)))
        elif kind == "unit_vector":
            values[j] = _unit(np.median(v, 0))
        else:
            values[j] = np.median(v, 0)
    tile = lambda a: np.repeat(a[None], frames, 0)
    return replace(c, values=tile(values).astype(c.values.dtype), valid=tile(valid), observed=np.zeros((frames, len(valid)), bool),
                   confidence=tile(np.where(valid, 1., 0.)).astype(c.confidence.dtype),
                   source_id=f"{SPEC_VERSION}:template-hold", source_sha256=source_sha,
                   inference_method=f"{SPEC_VERSION}: held at the template's median" if valid.any() else None)


def build_state(right_keys, left_keys, times, *, sample_id: str, template=None, clock_id: str = "fingerspelling-clock"):
    """A canonical state (RC0's layout) from per-frame right- and left-hand keys: body and hands by the project's
    landmark IK; the other channels held still (declared neutral, or the template's medians)."""
    import torch
    from ..data_engineering.semlex_pose import BLENDSHAPE_NAMES
    from ..data_engineering.video_landmarks import BODY_LABELS, finger_joints, solve_rotations
    from ..pose.multichannel import CHANNELS, MotionChannel, MultichannelMotion
    from ..pose.rotations import matrix_to_rotation_6d
    T = len(times)
    world = np.zeros((T, 33, 3))
    visible = np.zeros((T, 33), dtype=bool)
    hands = {"Right": np.zeros((T, 21, 3)), "Left": np.zeros((T, 21, 3))}
    for t, (r, l) in enumerate(zip(right_keys, left_keys)):
        world[t], visible[t] = body_points(r, l)
        hands["Right"][t] = world_hand(r, "Right")
        hands["Left"][t] = world_hand(l, "Left")
    found = np.ones(T, dtype=bool)
    rotations, hand_rotations = solve_rotations(world, visible, {s: (h, found) for s, h in hands.items()})
    sha = spec_sha256()

    def rotation_channel(names, table, labels):
        mats = np.stack([table[n][0] for n in names], axis=1)
        valid = np.stack([table[n][1] for n in names], axis=1)
        if not valid.all():
            raise AssertionError("authored points left a joint unsolved")
        values = matrix_to_rotation_6d(torch.from_numpy(np.ascontiguousarray(mats))).numpy()
        return MotionChannel(values=values, valid=valid, observed=np.zeros_like(valid), confidence=np.ones(valid.shape),
                             labels=tuple(labels), coordinate_frame=ROTATION_FRAME, units="unitless",
                             source_id=SPEC_VERSION, source_sha256=sha, convention=ROTATION_CONVENTION,
                             inference_method=INFERENCE_METHOD)

    channels = {"body": rotation_channel(BODY_LABELS, rotations, BODY_LABELS)}
    for side, name in (("Left", "left_hand"), ("Right", "right_hand")):
        labels = tuple(j.name for j in finger_joints(side))
        channels[name] = rotation_channel(labels, hand_rotations[side], labels)
    if template is not None:
        for name in ("body", "left_hand", "right_hand"):
            tc = template.channels[name]
            if tc.labels != channels[name].labels:
                raise ValueError(f"{name}: the template's labels differ from the swing-IK labels")
            if tc.convention not in SWING_IK_CONVENTIONS:
                raise ValueError(f"{name}: the template's convention {tc.convention!r} is not one of the two equivalent "
                                 f"swing-IK conventions {SWING_IK_CONVENTIONS}")
            from dataclasses import replace
            channels[name] = replace(channels[name], coordinate_frame=tc.coordinate_frame, convention=tc.convention)
        held = _template_hold(template, "body", T, sha)
        b = channels["body"]
        values = b.values.copy()
        for j, label in enumerate(b.labels):
            if label in ("Pelvis", "Chest") and held.valid[0, j]:
                values[:, j] = held.values[:, j]
        from dataclasses import replace
        channels["body"] = replace(b, values=values)
    for name in CHANNELS:
        if name in channels:
            continue
        if template is not None:
            channels[name] = _template_hold(template, name, T, sha)
            continue
        if name == "face":
            labels = BLENDSHAPE_NAMES
            channels[name] = MotionChannel(values=np.zeros((T, len(labels), 1)), valid=np.ones((T, len(labels)), bool),
                                           observed=np.zeros((T, len(labels)), bool), confidence=np.ones((T, len(labels))),
                                           labels=labels, coordinate_frame="mediapipe-face-blendshape-basis",
                                           units="unitless", source_id=SPEC_VERSION, source_sha256=sha,
                                           convention="mediapipe-tasks-swing-ik-y-up-v1",
                                           inference_method=f"{SPEC_VERSION}: declared neutral face")
        elif name in NEUTRAL:
            labels, frame, convention, value = NEUTRAL[name]
            values = np.repeat(np.asarray(value, dtype=np.float64)[None], T, 0)
            channels[name] = MotionChannel(values=values, valid=np.ones((T, len(labels)), bool),
                                           observed=np.zeros((T, len(labels)), bool), confidence=np.ones((T, len(labels))),
                                           labels=labels, coordinate_frame=frame, units=CHANNELS[name][2],
                                           source_id=SPEC_VERSION, source_sha256=sha, convention=convention,
                                           inference_method=f"{SPEC_VERSION}: declared neutral")
        else:
            _, width, units = CHANNELS[name]
            channels[name] = MotionChannel(values=np.zeros((T, 1, width)), valid=np.zeros((T, 1), bool),
                                           observed=np.zeros((T, 1), bool), confidence=np.zeros((T, 1)),
                                           labels=(f"{name}-unavailable",), coordinate_frame="not-estimated", units=units,
                                           source_id=SPEC_VERSION, source_sha256=sha, convention=ROTATION_CONVENTION)
    return MultichannelMotion(np.asarray(times, dtype=np.float64), clock_id, sample_id, channels)


# ---- composer API -------------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class SpelledWord:
    """A spelled word as one composable entry: its state, its core window (``{"lo", "hi", ...}`` inclusive frames, as
    ``compositional.core_window`` returns) and its record."""
    state: object
    window: dict
    record: dict = field(default_factory=dict)

    def piece(self) -> dict:
        """``round20_lib.cached_material``'s piece: the state with its core."""
        return dict(state=self.state, **self.window)


def spell(word: str, *, timing: dict | None = None, template=None, sample_id: str | None = None) -> SpelledWord:
    """The authored fingerspelling of ``word`` (letters A-Z) as one state on a 24 fps clock, with its core window and a
    record (letters, timing, holds in frames, spec hash, checks). ``timing`` overrides ``LETTER_TIMING`` (e.g.
    ``{"style": "careful"}``); ``template`` (a canonical state, e.g. the neighbouring word) gives the held non-manual
    channels, the torso and every channel's frame and convention."""
    word_up = word.upper()
    tl = timeline(word_up, timing=timing)
    left = _rest_key("Left")
    state = build_state(tl["keys"], [left] * len(tl["keys"]), tl["times"],
                        sample_id=sample_id or f"{SPEC_VERSION}:{word_up}", template=template)
    lo, hi = tl["lo"], tl["hi"]
    window = dict(lo=lo, hi=hi, side="Right", whole=False, reason="authored_spelling")
    plan = tl["plan"]
    holds = [dict(h, lo=int(math.ceil(h["start"] * FPS - 1e-9)), hi=int(math.floor(h["end"] * FPS + 1e-9)))
             for h in plan["holds"]]
    core_seconds = (hi - lo + 1) / FPS
    bends = [wrist_bend_degrees(k) for k in tl["keys"]]
    points = np.stack([hand_points(k.pose) for k in tl["keys"]])
    record = dict(
        spec_version=SPEC_VERSION, spec_sha256=spec_sha256(), review_status=REVIEW_STATUS, word=word_up,
        letters=plan["letters"], frames=len(tl["times"]), fps=FPS, core=dict(lo=lo, hi=hi, frames=hi - lo + 1,
                                                                              seconds=round(core_seconds, 4)),
        letters_per_second=round(len(plan["written"]) / core_seconds, 3), timing=plan["timing"],
        timing_extras=dict(first=FIRST_EXTRA_SECONDS, last=LAST_EXTRA_SECONDS, movement=MOVEMENT_SECONDS,
                           lead=LEAD_SECONDS, trail=TRAIL_SECONDS),
        holds=holds, template=None if template is None else template.sample_id,
        max_wrist_bend_deg=round(max(bends), 2),
        max_forearm_roll_deg=round(max(abs(forearm_roll_degrees(k)) for k in tl["keys"][lo:hi + 1]), 2),
        collision_rate=dict(all=round(collision_rate_of(points), 4), core=round(collision_rate_of(points[lo:hi + 1]), 4)),
        dominant="Right", non_dominant="held at rest (LEFT_REST)",
        transitions=[dict(into=plan["letters"][g.letter_index] if g.letter_index is not None else "rest",
                          candidate=g.plan["candidate"], lift=g.plan["lift"], thumb_via=g.plan["thumb_via"] is not None,
                          overlap_mm=round(1000 * g.plan["overlap_m"], 2),
                          direct_overlap_mm=round(1000 * g.plan["direct_overlap_m"], 2))
                     for g in plan["segments"] if g.kind == "transition"],
    )
    return SpelledWord(state=state, window=window, record=record)


def movement_key(unit: str, fraction: float) -> Key:
    """The hand of a movement unit (J, Z, ZZ) at ``fraction`` of its path (0 the start, 1 the end; a Z's corners at
    1/3 and 2/3), at the spelling location: what a still of a movement letter can show (the start alone is I or a
    pointing hand)."""
    spec = unit_spec(unit)
    if not spec.get("movement"):
        raise ValueError(f"{unit} has no movement")
    key = _letter_key(unit, 0, None, 0.)
    strokes = movement_strokes(spec["movement"])
    f = float(np.clip(fraction, 0., 1.)) * len(strokes)
    k = min(int(f), len(strokes) - 1)
    off, roll = _path_point(strokes[k], f - k)
    return Key(pose=key.pose, wrist=key.wrist + off, rot=_rotate_about(key.rot, key.rot[:, 1], roll), pole=key.pole,
               letter=key.letter, tucked=key.tucked)


def alphabet_state(letters: str = LETTERS_AZ, *, frames_per_letter: int = 1, sample_id: str = "fingerspelling-alphabet",
                   movement_frames=()):
    """One state holding each letter's static pose (``frames_per_letter`` frames each; J and Z at their start) at the
    spelling location, for stills; then one frame per ``(unit, fraction)`` of ``movement_frames`` (:func:`movement_key`,
    e.g. J's end and Z's corners)."""
    left = _rest_key("Left")
    keys = [_letter_key(c, 0, None, 0.) for c in letters for _ in range(frames_per_letter)]
    keys += [movement_key(unit, fraction) for unit, fraction in movement_frames]
    times = np.arange(len(keys)) / FPS
    return build_state(keys, [left] * len(keys), times, sample_id=sample_id)


def spelled_material(rows, *, authored_spelling: bool = AUTHORED_SPELLING_DEFAULT, template_for=None,
                     timing: dict | None = None) -> dict:
    """Planner hook (opt-in): ``{entry: SpelledWord}`` for the selection rows a spelling rule marked ``kind ==
    "spelled"`` (``meaning_pack.spell_names`` / ``vocabulary_expansion``'s rows, with ``letters``), keyed by the row's
    ``entry`` prefixed ``fs:``. Empty unless ``authored_spelling`` is true; RC0's configurations never set it.
    ``template_for(row)`` may return a template state per row (e.g. the previous word's clip)."""
    if not authored_spelling:
        return {}
    out = {}
    for row in rows:
        if row.get("kind") != "spelled":
            continue
        word = "".join(row.get("letters") or row["entry"]).upper()
        out[f"fs:{word}"] = spell(word, timing=timing, template=template_for(row) if template_for else None)
    return out


def cores_with_spelling(cores, material: dict):
    """``cached_material``'s ``cores(word, clip)`` with the spelled entries' own windows."""
    def inner(word, clip):
        if word in material:
            return dict(material[word].window)
        return cores(word, clip)
    return inner


__all__ = ["SPEC_VERSION", "SPEC_VERSION_V2", "SPEC_SHA256_V2", "LETTERS_V2", "UNITS", "unit_spec", "units", "use_spec",
           "movement_key", "movement_strokes", "thumb_view_clearance", "REVIEW_STATUS", "LETTERS", "LETTERS_AZ", "FINGER_LIMITS", "THUMB_LIMITS",
           "WRIST_BEND_LIMIT_DEG", "FOREARM_ROLL_LIMIT_DEG", "forearm_roll_degrees", "AUTHORED_SPELLING_DEFAULT", "finger_points", "thumb_points", "hand_points",
           "handshape", "collision_report", "collision_rate_of", "solve_thumb", "thumb_target", "orientation",
           "letter_features", "schedule", "timeline", "spell", "SpelledWord", "alphabet_state", "spelled_material",
           "cores_with_spelling", "spec_sha256", "build_state", "wrist_bend_degrees", "letter_timing"]
