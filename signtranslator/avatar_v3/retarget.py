"""Retarget canonical swing-IK states onto the avatar v3 rig (docs/research/avatar_v3_design.md §3).

The method is the production retarget's (``signtranslator.avatar_render.retarget``), reused function for function:
the project's landmark IK run on the v3 rest skeleton gives each canonical joint's reference world frame ``W_ref_j``;
per frame ``Δ_j = W_j W_ref_jᵀ`` and a driven bone gets ``G_b = Δ_j Rest_b`` (or a slerp of two joints' deltas), so
every canonical bone direction is reproduced exactly whatever the proportions. Filling, validity, the elbow-hinge twist
and the face baseline are the production functions. Differences, all from the package's rig (B148/B152):

- the forearm roll is split **0.33 / 0.67** over ``lowerarm_twist_02`` / ``lowerarm_twist_01`` (B152; today: 0.5 on
  one bone), and ``wrist_inner`` takes the full roll and no bend (B152 §Driving 3);
- half joints take half of their joint's rest-relative rotation, web helpers the geodesic midpoint of their two
  neighbours' world deltas (B148 ``helpers.csv``); helpers are computed from the final main bones by
  :func:`finish_pose`, so they follow any later correction of the arm;
- shape correctives (:func:`corrective_weights`): B152's seven wrist channels per side on their smoothstep curves and
  ``B148_Oppose`` from the thumb CMC swing; the identity preset and the relaxed lid aperture as constants;
- the face (opt-in, ``face="au"``): MediaPipe blendshape scores with today's clip-median baseline -> the AU_* shapes
  (:data:`AU_SOURCES`), correctives as products of their parents; eyes aimed by the gaze channels.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json

import numpy as np

from ..avatar_render.retarget import (
    CANONICAL_PARENTS, LEG_JOINTS, SIDES, UNMAPPED_CHANNELS, WORLD_JOINTS, _expmap, _hinge_twist, _rotvec, _slerp,
    _swing, _twist_about, _unit, canonical_motion, compose_worlds,
)
from ..data_engineering.video_landmarks import (
    L_ANKLE, L_ELBOW, L_HIP, L_KNEE, L_SHOULDER, L_WRIST, R_ANKLE, R_ELBOW, R_HIP, R_KNEE, R_SHOULDER, R_WRIST,
    solve_rotations,
)
from .rig import FINGERS, V3Rig, rig_identity

VERSION = "avatar-v3-delta-retarget-1"
FOREARM_TWIST = {"lowerarm_twist_02": 1. / 3., "lowerarm_twist_01": 2. / 3.}     # B152 (0.33 / 0.67)
SPINE = {"spine_01": .25, "spine_02": .5, "spine_03": .75}
NECK = {"neck_01": 1. / 3., "neck_02": 2. / 3.}
HALF_JOINTS = tuple(f"{f}_0{k}_half" for f in FINGERS[1:] for k in (1, 2)) + ("thumb_02_half",)
WEB_HELPERS = {"web_thumb": ("thumb_01", "index_metacarpal"), "web_im": ("index_01", "middle_01"),
               "web_mr": ("middle_01", "ring_01"), "web_rl": ("ring_01", "pinky_01")}
#: Civilian_F's identity preset (package M3/cast.json), applied once; relaxed lid aperture (neutral_blink).
IDENTITY_PRESET = {"Head_Broad": .62, "Nose_Convex": .62, "Ear_Projecting": .62, "Ridge_Low": .62}
NEUTRAL_BLINK = .19
#: B152 INTEGRATION.md: stem -> (driver, onset deg, full deg); weight t²(3-2t) of the clamped t.
WRIST_CHANNELS = {"PRON_UlnarHead": ("-roll", 45., 80.), "SUP_Flat": ("roll", 45., 87.),
                  "TWIST_Vol": ("|roll|", 60., 87.), "WRIST_DTM_Ext": ("along", 30., 50.),
                  "WRIST_DTM_Flex": ("-along", 30., 55.), "WRIST_Dev_U": ("across", 15., 35.),
                  "WRIST_Dev_R": ("-across", 15., 20.)}
#: B152's forearm range (package README: pronation -80 deg to supination +87 deg), anatomical sign (supination +)
ROLL_RANGE_DEG = (-80., 87.)
OPPOSE_FULL_DEG = 60.          # B148 RIG.md's trial thumb CMC abduction limit; an assumption, see the design note
#: MediaPipe blendshape -> ((AU shape, weight), ...). Names follow the signer's own side on both (package: "_L is the
#: person's own left"; MediaPipe "Left" assumed to be the signer's left, as today's renderer assumes).
AU_SOURCES = {
    "browInnerUp": (("AU_BrowInnerUp_L", 1.), ("AU_BrowInnerUp_R", 1.)),
    "browOuterUpLeft": (("AU_BrowOuterUp_L", 1.),), "browOuterUpRight": (("AU_BrowOuterUp_R", 1.),),
    "browDownLeft": (("AU_BrowDown_L", 1.),), "browDownRight": (("AU_BrowDown_R", 1.),),
    "cheekSquintLeft": (("AU_CheekSquint_L", 1.),), "cheekSquintRight": (("AU_CheekSquint_R", 1.),),
    "eyeSquintLeft": (("AU_LidTighten_L", 1.),), "eyeSquintRight": (("AU_LidTighten_R", 1.),),
    "noseSneerLeft": (("AU_NoseSneer_L", 1.),), "noseSneerRight": (("AU_NoseSneer_R", 1.),),
    "mouthUpperUpLeft": (("AU_UpperLipRaise_L", 1.),), "mouthUpperUpRight": (("AU_UpperLipRaise_R", 1.),),
    "mouthSmileLeft": (("AU_LipCornerPull_L", 1.),), "mouthSmileRight": (("AU_LipCornerPull_R", 1.),),
    "mouthDimpleLeft": (("AU_Dimple_L", 1.),), "mouthDimpleRight": (("AU_Dimple_R", 1.),),
    "mouthFrownLeft": (("AU_LipCornerDepress_L", 1.),), "mouthFrownRight": (("AU_LipCornerDepress_R", 1.),),
    "mouthLowerDownLeft": (("AU_LowerLipDepress_L", 1.),), "mouthLowerDownRight": (("AU_LowerLipDepress_R", 1.),),
    "mouthShrugLower": (("AU_ChinRaise", 1.),), "mouthShrugUpper": (("AU_LipShrugUpper", 1.),),
    "mouthPucker": (("AU_LipPucker", 1.),), "mouthFunnel": (("AU_LipFunnel", 1.),),
    "mouthStretchLeft": (("AU_LipStretch_L", 1.),), "mouthStretchRight": (("AU_LipStretch_R", 1.),),
    "mouthPressLeft": (("AU_LipPress", .5),), "mouthPressRight": (("AU_LipPress", .5),),
    "mouthRollUpper": (("AU_LipRollUpper", 1.),), "mouthRollLower": (("AU_LipRollLower", 1.),),
    "mouthLeft": (("AU_MouthLeft", 1.),), "mouthRight": (("AU_MouthRight", 1.),),
    "jawOpen": (("AU_JawDrop", 1.), ("AU_LipsPart", 1.)), "jawForward": (("AU_JawForward", 1.),),
    "jawLeft": (("AU_JawLeft", 1.),), "jawRight": (("AU_JawRight", 1.),),
    "cheekPuff": (("AU_CheekPuff", 1.),),
    "eyeBlinkLeft": (("Blink", .5),), "eyeBlinkRight": (("Blink", .5),),
    "eyeWideLeft": (("LidsWide", .5),), "eyeWideRight": (("LidsWide", .5),),
}
AU_CORRECTIVES = {"AU_Fix_JawDrop_LipFunnel": ("AU_JawDrop", "AU_LipFunnel"),
                  "AU_Fix_JawDrop_LipPucker": ("AU_JawDrop", "AU_LipPucker"),
                  "AU_Fix_JawDrop_LipStretch": ("AU_JawDrop", ("AU_LipStretch_L", "AU_LipStretch_R")),
                  "AU_Fix_LipCornerPull_CheekSquint": (("AU_LipCornerPull_L", "AU_LipCornerPull_R"),
                                                       ("AU_CheekSquint_L", "AU_CheekSquint_R")),
                  "AU_Fix_LipPress_JawDrop": ("AU_LipPress", "AU_JawDrop"),
                  "AU_Fix_BrowInnerUp_BrowDown": (("AU_BrowInnerUp_L", "AU_BrowInnerUp_R"),
                                                  ("AU_BrowDown_L", "AU_BrowDown_R"))}
#: MediaPipe blendshapes v3 does not render, and why.
AU_UNREPRESENTED = {"_neutral": "not an expression", "mouthClose": "lips sealed over an open jaw: no AU shape",
                    "eyeLookDownLeft": "gaze: eye joints", "eyeLookDownRight": "gaze: eye joints",
                    "eyeLookInLeft": "gaze: eye joints", "eyeLookInRight": "gaze: eye joints",
                    "eyeLookOutLeft": "gaze: eye joints", "eyeLookOutRight": "gaze: eye joints",
                    "eyeLookUpLeft": "gaze: eye joints", "eyeLookUpRight": "gaze: eye joints"}
EYE_LOOK_DEG = dict(horizontal=25., up=20., down=20.)    # eyeLook* score 1 -> this many degrees (when gaze is absent)
S = (("Left", "l", 1.), ("Right", "r", -1.))


def _smoothstep(x: np.ndarray, onset: float, full: float) -> np.ndarray:
    t = np.clip((x - onset) / (full - onset), 0., 1.)
    return t * t * (3. - 2. * t)


def drivers() -> dict:
    """v3 bone -> (from joint, to joint, fraction)."""
    out = {"pelvis": ("Pelvis", "Pelvis", 1.), "spine_04": ("Chest", "Chest", 1.), "spine_05": ("Chest", "Chest", 1.),
           "head": ("Head", "Head", 1.)}
    out.update({b: ("Pelvis", "Chest", f) for b, f in SPINE.items()})
    out.update({b: ("Chest", "Head", f) for b, f in NECK.items()})
    for side, s, _ in S:
        for bone, joint in (("upperarm", "UpperArm"), ("lowerarm", "Forearm"), ("hand", "Hand"), ("thigh", "Thigh"),
                            ("calf", "Shin")):
            out[f"{bone}_{s}"] = (f"{side}{joint}", f"{side}{joint}", 1.)
        for finger in FINGERS:
            for seg in (1, 2, 3):
                joint = f"{side}Hand{finger.capitalize()}{seg}"
                out[f"{finger}_0{seg}_{s}"] = (joint, joint, 1.)
    return out


def rest_landmarks(rig: V3Rig):
    """MediaPipe-indexed rest landmarks of the v3 rig: pose 33 and both 21-point hands. Fingertips: the last bone's
    head plus the middle phalanx's length along its ``y`` (only the direction enters the reference)."""
    index = rig.index()
    rest = rig.rest_globals.numpy()
    head = lambda b: rest[index[b], :3, 3]                                                  # noqa: E731
    world = np.zeros((1, 33, 3))
    visible = np.zeros((1, 33), dtype=bool)
    for point, bone in ((L_SHOULDER, "upperarm_l"), (R_SHOULDER, "upperarm_r"), (L_ELBOW, "lowerarm_l"),
                        (R_ELBOW, "lowerarm_r"), (L_WRIST, "hand_l"), (R_WRIST, "hand_r"), (L_HIP, "thigh_l"),
                        (R_HIP, "thigh_r"), (L_KNEE, "calf_l"), (R_KNEE, "calf_r"), (L_ANKLE, "foot_l"),
                        (R_ANKLE, "foot_r")):
        world[0, point], visible[0, point] = head(bone), True
    hands = {}
    for side, s, _ in S:
        points = np.zeros((1, 21, 3))
        points[0, 0] = head(f"hand_{s}")
        for k, finger in enumerate(FINGERS):
            chain = [f"{finger}_0{seg}_{s}" for seg in (1, 2, 3)]
            for j, bone in enumerate(chain):
                points[0, 1 + 4 * k + j] = head(bone)
            last = rest[index[chain[2]]]
            length = float(np.linalg.norm(head(chain[2]) - head(chain[1])))
            points[0, 4 + 4 * k] = last[:3, 3] + length * last[:3, 1]
        hands[side] = (points, np.ones(1, dtype=bool))
    return world, visible, hands


@dataclass(frozen=True)
class V3Binding:
    rig_identity: str
    version: str
    reference_worlds: dict
    drivers: dict

    def to_dict(self) -> dict:
        return dict(rig_identity=self.rig_identity, version=self.version,
                    reference_worlds={k: np.asarray(v).round(12).tolist() for k, v in self.reference_worlds.items()},
                    drivers={k: list(v) for k, v in self.drivers.items()}, forearm_twist=FOREARM_TWIST,
                    spine=SPINE, neck=NECK, half_joints=list(HALF_JOINTS), web_helpers=WEB_HELPERS,
                    wrist_channels=WRIST_CHANNELS, oppose_full_deg=OPPOSE_FULL_DEG, identity_preset=IDENTITY_PRESET,
                    neutral_blink=NEUTRAL_BLINK, au_sources={k: [list(p) for p in v] for k, v in AU_SOURCES.items()},
                    eye_look_deg=EYE_LOOK_DEG, unmapped_channels=UNMAPPED_CHANNELS)

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def rest_locals(self) -> dict:
        out = {}
        for joint, parent in CANONICAL_PARENTS.items():
            ref = np.asarray(self.reference_worlds[joint])
            out[joint] = ref if joint in WORLD_JOINTS else np.asarray(self.reference_worlds[parent]).T @ ref
        return out


def _axes_check(rig: V3Rig) -> None:
    """As the production ``_rig_axes_check``: x = signer's left, y = up, z = facing, checked on the rest geometry."""
    index, heads = rig.index(), rig.rest_globals.numpy()[:, :3, 3]
    left = _unit(heads[index["upperarm_l"]] - heads[index["upperarm_r"]])
    up = _unit(heads[index["neck_01"]] - heads[index["pelvis"]])
    facing = _unit((heads[index["eye_L"]] + heads[index["eye_R"]]) / 2 - heads[index["head"]])
    if not (left[0] > .99 and up[1] > .95 and facing[2] > .5):
        raise ValueError(f"v3 rest geometry is not x=left, y=up, z=facing: {left}, {up}, {facing}")


def build_binding(rig: V3Rig) -> V3Binding:
    rig.validate()
    _axes_check(rig)
    world, visible, hands = rest_landmarks(rig)
    rotations, hand_rotations = solve_rotations(world, visible, hands)
    local = {name: value[0][0] for name, value in rotations.items()}
    if not all(bool(value[1][0]) for name, value in rotations.items() if name in CANONICAL_PARENTS):
        raise ValueError("the v3 rest skeleton does not solve to a valid reference")
    for side, joints in hand_rotations.items():
        for name, (matrices, valid) in joints.items():
            if not bool(valid[0]):
                raise ValueError(f"reference IK failed for {name}")
            local[name] = matrices[0]
    local["Head"] = np.eye(3)
    reference = compose_worlds(local)
    d = drivers()
    missing = sorted(set(d) - set(rig.bone_names))
    if missing:
        raise ValueError(f"rig lacks driven bones {missing}")
    return V3Binding(rig_identity(rig), VERSION, reference, d)


def _deltas(binding: V3Binding, motion, frames: int) -> dict:
    """As the production ``_deltas``: Δ_j = W_j W_ref_jᵀ, a joint without data inheriting its parent's."""
    deltas = {}
    for joint, parent in CANONICAL_PARENTS.items():
        reference = np.asarray(binding.reference_worlds[joint])
        if joint in motion.world:
            deltas[joint] = motion.world[joint] @ reference.T
        elif joint in motion.local:
            stand_in = deltas[parent] @ np.asarray(binding.reference_worlds[parent])
            deltas[joint] = stand_in @ motion.local[joint] @ reference.T
        else:
            deltas[joint] = deltas[parent] if parent is not None else np.tile(np.eye(3), (frames, 1, 1))
    return deltas


def limit_roll(anatomical: np.ndarray) -> np.ndarray:
    """(T,) wrapped anatomical forearm roll (radians, supination +) limited to :data:`ROLL_RANGE_DEG`, frame by frame.

    Inside the range a frame keeps its own value (no cumulative unwrap: one jump across +-180 deg must not offset the
    rest of the clip). Outside it, the frame holds the range end the roll left the range by, for the whole excursion,
    until the roll is back inside: a forearm cannot pass through the far side, and switching ends mid-excursion would
    snap the twist bones by 167 deg. An excursion with no previous in-range frame (the clip starts outside) takes the
    end nearer on the circle. A non-finite frame repeats the previous frame's value (0, the rest roll, at the start)."""
    lo, hi = np.radians(ROLL_RANGE_DEG[0]), np.radians(ROLL_RANGE_DEG[1])
    out = np.empty(len(anatomical))
    previous, previous_end = 0., None
    for t, a in enumerate(np.asarray(anatomical, dtype=np.float64)):
        if not np.isfinite(a):
            out[t] = previous
            continue
        if lo <= a <= hi:
            value, previous_end = a, None
        else:
            if previous_end is not None:
                value = previous_end
            elif t > 0 and lo <= out[t - 1] <= hi and np.isfinite(anatomical[t - 1]):
                value = lo if abs(out[t - 1] - lo) < abs(out[t - 1] - hi) else hi      # the end it left by
            else:
                d_lo = abs((a - lo + np.pi) % (2. * np.pi) - np.pi)
                d_hi = abs((a - hi + np.pi) % (2. * np.pi) - np.pi)
                value = lo if d_lo < d_hi else hi
            previous_end = value
        out[t] = previous = value
    return out


def helper_bones(rig: V3Rig) -> set:
    """Bones :func:`finish_pose` writes (never driven directly)."""
    out = set()
    for s in "lr":
        out.update({f"{b}_{s}" for b in FOREARM_TWIST})
        out.add(f"wrist_inner_{s}")
        out.update(f"{h}_{s}" for h in HALF_JOINTS)
        out.update(f"{h}_{s}" for h in WEB_HELPERS)
    return out & set(rig.bone_names)


def _compose(rig: V3Rig, local: np.ndarray) -> np.ndarray:
    """(T, B, 3, 3) world rotations from locals (rotation part of forward kinematics)."""
    rest = rig.rest_globals.numpy()[:, :3, :3]
    out = np.empty_like(local)
    for i, p in enumerate(rig.parents):
        out[:, i] = (rest[i] if p < 0 else out[:, p] @ (rest[p].T @ rest[i])) @ local[:, i]
    return out


def finish_pose(rig: V3Rig, local: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Helpers from the main bones: forearm twist split, ``wrist_inner``, half joints, web helpers. Returns new locals,
    world rotations and the signed forearm roll per side (radians, about elbow -> wrist, hand relative to forearm)."""
    index = rig.index()
    rest = rig.rest_globals.numpy()[:, :3, :3]
    local = local.copy()
    helpers = [index[h] for h in helper_bones(rig)]
    local[:, helpers] = np.eye(3)
    worlds = _compose(rig, local)
    delta = lambda b: worlds[:, index[b]] @ rest[index[b]].T                                # noqa: E731
    rolls = {}

    def put(bone: str, world: np.ndarray) -> None:
        i = index[bone]
        p = rig.parents[i]
        preceding = worlds[:, p] @ (rest[p].T @ rest[i])
        local[:, i] = np.swapaxes(preceding, -1, -2) @ world
        worlds[:, i] = world

    for _, s, _ in S:
        lo, hand = index[f"lowerarm_{s}"], index[f"hand_{s}"]
        relative = np.swapaxes(worlds[:, lo], -1, -2) @ worlds[:, hand] @ rest[hand].T @ rest[lo]
        angle = _twist_about(relative, np.array([0., 1., 0.]))               # the forearm's rest y runs elbow -> wrist
        # _twist_about returns 2 atan2(p, w), which leaves (-pi, pi] when the quaternion's w < 0 (scipy does not
        # canonicalise): wrap each frame; then limit it to B152's forearm range (limit_roll)
        anatomical = 1. if s == "r" else -1.                                 # supination +: right +, left - (mirror)
        angle = anatomical * limit_roll(anatomical * ((angle + np.pi) % (2. * np.pi) - np.pi))
        rolls[s] = angle
        axis = worlds[:, lo][:, :, 1]
        for stem, share in FOREARM_TWIST.items():
            b = index[f"{stem}_{s}"]
            base = worlds[:, lo] @ (rest[lo].T @ rest[b])
            put(f"{stem}_{s}", _expmap(axis * (share * angle)[:, None]) @ base)
        wi = index[f"wrist_inner_{s}"]
        put(f"wrist_inner_{s}", _expmap(axis * angle[:, None]) @ worlds[:, lo] @ (rest[lo].T @ rest[wi]))
        for h in HALF_JOINTS:
            bone, source = f"{h}_{s}", f"{h.replace('_half', '')}_{s}"
            parent = rig.bone_names[rig.parents[index[bone]]]
            put(bone, _slerp(delta(parent), delta(source), .5) @ rest[index[bone]])
        for h, (a, b) in WEB_HELPERS.items():
            put(f"{h}_{s}", _slerp(delta(f"{a}_{s}"), delta(f"{b}_{s}"), .5) @ rest[index[f"{h}_{s}"]])
    return local, _compose(rig, local), rolls          # recomposed: children of the twist bones follow them


def _hand_axes(rig: V3Rig, s: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rest distal, dorsal and radial (thumb-side) unit directions of one hand, in world (project frame)."""
    index = rig.index()
    head = rig.rest_globals.numpy()[:, :3, 3]
    wrist, index_mcp, pinky_mcp, middle_mcp = (head[index[f"{b}_{s}"]] for b in ("hand", "index_01", "pinky_01",
                                                                                  "middle_01"))
    distal = _unit(middle_mcp - wrist)
    radial = index_mcp - pinky_mcp
    radial = _unit(radial - (radial @ distal) * distal)
    # right hand: radial x distal is volar; left hand (mirror): radial x distal is dorsal
    dorsal = -np.cross(radial, distal) if s == "r" else np.cross(radial, distal)
    return distal, dorsal, radial


def corrective_weights(rig: V3Rig, worlds: np.ndarray, rolls: dict) -> tuple[dict, dict]:
    """Per-frame weights of the hand shape correctives (B152 wrist set, B148_Oppose) and a record of the inputs."""
    index = rig.index()
    rest = rig.rest_globals.numpy()[:, :3, :3]
    out, record = {}, {}
    for side, s, _ in S:
        S_ = s.upper()
        # anatomical roll: supination positive (right: + about elbow -> wrist; left: mirrored)
        roll = np.degrees(rolls[s]) * (1. if s == "r" else -1.)
        lo, hand = index[f"lowerarm_{s}"], index[f"hand_{s}"]
        distal, dorsal, radial = _hand_axes(rig, s)
        # the hand's swing relative to the forearm carried with the full roll: back into the rest frame
        axis = worlds[:, lo][:, :, 1]
        carried = _expmap(axis * rolls[s][:, None]) @ worlds[:, lo] @ rest[lo].T          # world delta, no wrist bend
        hand_delta = worlds[:, hand] @ rest[hand].T
        d = np.einsum("tji,tj->ti", carried, hand_delta @ distal)                          # distal dir in the rest frame
        extension = np.degrees(np.arctan2(d @ dorsal, d @ distal))
        ulnar = np.degrees(np.arctan2(d @ -radial, d @ distal))
        c30, s30 = np.cos(np.radians(30.)), np.sin(np.radians(30.))
        along, across = c30 * extension - s30 * ulnar, s30 * extension + c30 * ulnar
        values = {"roll": roll, "-roll": -roll, "|roll|": np.abs(roll), "along": along, "-along": -along,
                  "across": across, "-across": -across}
        for stem, (driver, onset, full) in WRIST_CHANNELS.items():
            out[f"{stem}_{S_}"] = _smoothstep(values[driver], onset, full)
        # opposition: the thumb CMC's swing from rest towards the palm (volar), over OPPOSE_FULL_DEG
        t1 = index[f"thumb_01_{s}"]
        rest_dir = rest[t1][:, 1]
        now = np.einsum("tji,tj->ti", hand_delta, worlds[:, t1][:, :, 1])                 # in the hand's rest frame
        # the swing's component towards the palm: the angle of ``now`` in the plane of the rest direction and the volar
        # direction orthogonal to it (positive towards the palm)
        volar = -dorsal - (-dorsal @ rest_dir) * rest_dir
        volar = volar / np.linalg.norm(volar)
        opposition = np.degrees(np.arctan2(now @ volar, now @ rest_dir))
        opposition = np.where(opposition > 1e-6, opposition, 0.)                 # rounding at rest is not a swing
        out[f"B148_Oppose_{S_}"] = np.clip(opposition / OPPOSE_FULL_DEG, 0., 1.)
        record[side] = dict(roll_deg_p05_p50_p95=np.percentile(roll, [5, 50, 95]).round(2).tolist(),
                            extension_deg_p05_p50_p95=np.percentile(extension, [5, 50, 95]).round(2).tolist(),
                            ulnar_deg_p05_p50_p95=np.percentile(ulnar, [5, 50, 95]).round(2).tolist(),
                            oppose_mean=float(out[f"B148_Oppose_{S_}"].mean()))
    return out, record


def au_weights(state, *, fixed_medians: dict | None = None) -> tuple[dict, dict]:
    """(T,) weight per AU shape from the face and blink channels, with the production clip-median baseline
    (``retarget.face_weights``' rule: subtract each coefficient's clip median, rescale the rest to [0, 1])."""
    fixed_medians = dict(fixed_medians or {})
    frames = len(state.timestamps)
    face, blink = state.channels["face"], state.channels["blink"]
    scores, valid = {}, {}
    for k, name in enumerate(face.labels):
        scores[name], valid[name] = face.values[:, k, 0].astype(np.float64), face.valid[:, k].copy()
    for k, name in enumerate(blink.labels):
        if name in ("eyeBlinkLeft", "eyeBlinkRight") and blink.valid[:, k].any():
            scores[name], valid[name] = blink.values[:, k, 0].astype(np.float64), blink.valid[:, k].copy()
    medians = {}
    t = state.timestamps
    for name in list(scores):
        if not valid[name].any():
            continue
        values = np.clip(scores[name], 0., 1.)
        medians[name] = float(fixed_medians[name]) if name in fixed_medians else float(np.median(values[valid[name]]))
        values = np.clip((values - medians[name]) / max(1e-6, 1. - medians[name]), 0., 1.)
        scores[name] = np.interp(t, t[valid[name]], values[valid[name]])
    weights, used = {}, set()
    for name, targets in AU_SOURCES.items():
        if name not in scores or not valid[name].any():
            continue
        used.add(name)
        for shape, w in targets:
            weights[shape] = weights.get(shape, np.zeros(frames)) + w * scores[name]
    weights = {k: np.clip(v, 0., 1.) for k, v in weights.items()}

    def level(p):
        if isinstance(p, tuple):
            return np.maximum(*(weights.get(x, np.zeros(frames)) for x in p))
        return weights.get(p, np.zeros(frames))
    for fix, (a, b) in AU_CORRECTIVES.items():
        weights[fix] = level(a) * level(b)
    present = sorted(n for n in scores if valid[n].any())
    record = dict(baseline="clip_median", baseline_medians=medians, rendered_coefficients=sorted(used),
                  unrepresented_present=sorted(n for n in present if n in AU_UNREPRESENTED),
                  unmapped_present=sorted(n for n in present if n not in used and n not in AU_UNREPRESENTED))
    return weights, record


@dataclass(frozen=True)
class V3Retargeted:
    local_rotations: np.ndarray           # (T, B, 3, 3)
    target_globals: np.ndarray            # (T, B, 3, 3)
    canonical: object
    shape_names: tuple
    shape_weights: np.ndarray             # (T, S)
    face: dict
    correctives: dict
    binding_sha256: str
    sample_id: str
    clock: np.ndarray
    options: dict
    #: (T, B, 3) bone head offsets from rest in the parent's rest frame, or None (the default: rotations only).
    #: Set only by the opt-in movable thumb base (``avatar_v3.thumb``); posed by ``thumb.forward_kinematics``.
    local_translations: np.ndarray | None = None

    def provenance(self) -> dict:
        return dict(binding_sha256=self.binding_sha256, sample_id=self.sample_id, frames=len(self.clock),
                    posed_inferred_values=self.canonical.posed_inferred_values, fill=self.canonical.fill,
                    face=self.face, correctives=self.correctives, options=self.options, accepted_provenance=False)


def retarget_state(rig: V3Rig, binding: V3Binding, state, *, allow_inferred: bool, face: str = "neutral",
                   hinge_twist: bool = True, drive_legs: bool = False, face_baseline_medians: dict | None = None
                   ) -> V3Retargeted:
    """Local rotations and shape weights posing v3 like the state, frame by frame on its clock. ``face``: "neutral"
    (identity preset and relaxed lids only; eyes follow the head) or "au" (AU shapes and gaze, see the module doc)."""
    if face not in ("neutral", "au"):
        raise ValueError("face must be 'neutral' or 'au'")
    if binding.rig_identity != rig_identity(rig):
        raise ValueError("binding built for a different rig")
    motion = canonical_motion(state, allow_inferred=allow_inferred, rest_locals=binding.rest_locals())
    frames = len(state.timestamps)
    deltas = _deltas(binding, motion, frames)
    names, index = rig.bone_names, rig.index()
    rest = rig.rest_globals.numpy()[:, :3, :3]
    heads = rig.rest_globals.numpy()[:, :3, 3]
    targets = np.zeros((frames, len(names), 3, 3))
    driven = np.zeros(len(names), dtype=bool)
    for bone, (start, end, fraction) in binding.drivers.items():
        if not drive_legs and end in LEG_JOINTS:
            continue
        delta = deltas[end] if start == end or fraction == 1. else _slerp(deltas[start], deltas[end], fraction)
        targets[:, index[bone]] = delta @ rest[index[bone]]
        driven[index[bone]] = True
    for _, s, _ in S:
        ua, lo, hand = index[f"upperarm_{s}"], index[f"lowerarm_{s}"], index[f"hand_{s}"]
        if hinge_twist:
            u_rest = _unit(heads[lo] - heads[ua])
            f_rest = _unit(heads[hand] - heads[lo])
            hinge = _unit(np.cross(u_rest, f_rest))
            g_upper = targets[:, ua] @ rest[ua].T
            u = g_upper @ u_rest
            f = (targets[:, lo] @ rest[lo].T) @ f_rest
            targets[:, ua] = _hinge_twist(u, f, hinge, g_upper) @ targets[:, ua]
            aim = targets[:, lo][:, :, 1]                              # rest y runs elbow -> wrist (rig.reorient)
            base = targets[:, ua] @ (rest[ua].T @ rest[lo])
            targets[:, lo] = _swing(base[:, :, 1], aim) @ base

    # compose: driven bones take their target, the rest their rest relation (helpers are set by finish_pose)
    local = np.tile(np.eye(3), (frames, len(names), 1, 1))
    worlds = np.empty_like(local)
    for i, parent in enumerate(rig.parents):
        preceding = rest[i] if parent < 0 else worlds[:, parent] @ (rest[parent].T @ rest[i])
        if driven[i]:
            local[:, i] = np.swapaxes(preceding, -1, -2) @ targets[:, i]
            worlds[:, i] = targets[:, i]
        else:
            worlds[:, i] = preceding
    face_record = dict(rendered=False, mode="neutral")
    au = {}
    if face == "au":
        au, face_record = au_weights(state, fixed_medians=face_baseline_medians)
        face_record.update(rendered=True, mode="au")
        local, worlds, gaze_record = aim_eyes(rig, state, local, worlds, au)
        face_record["eyes"] = gaze_record
    local, worlds, rolls = finish_pose(rig, local)
    correctives, corrective_record = corrective_weights(rig, worlds, rolls)
    names_out = sorted(set(IDENTITY_PRESET) | {"Blink"} | set(correctives) | set(au))
    weights = np.zeros((frames, len(names_out)))
    for k, n in enumerate(names_out):
        if n in IDENTITY_PRESET:
            weights[:, k] = IDENTITY_PRESET[n]
        elif n in correctives:
            weights[:, k] = correctives[n]
        elif n == "Blink":
            weights[:, k] = NEUTRAL_BLINK + (1. - NEUTRAL_BLINK) * au.get("Blink", np.zeros(frames))
        else:
            weights[:, k] = au[n]
    missing = [n for n in names_out if n not in rig.shapes]
    if missing:
        raise ValueError(f"rig lacks shapes {missing}")
    options = dict(hinge_twist=hinge_twist, face=face,
                   legs="driven by the state" if drive_legs else "held at their rest relation to the pelvis",
                   unmapped_channels=UNMAPPED_CHANNELS)
    return V3Retargeted(local, worlds, motion, tuple(names_out), weights, face_record, corrective_record,
                        binding.sha256(), state.sample_id, np.asarray(state.timestamps, dtype=np.float64), options)


def aim_eyes(rig: V3Rig, state, local: np.ndarray, worlds: np.ndarray, au: dict):
    """Eye joints: towards the gaze vector where a gaze channel is valid, else by the eyeLook* scores (raw, clipped to
    [0, 1]; :data:`EYE_LOOK_DEG`); at rest (following the head) where neither is available."""
    index = rig.index()
    rest = rig.rest_globals.numpy()[:, :3, :3]
    face = state.channels["face"]
    raw = {n: np.clip(face.values[:, k, 0], 0., 1.) * face.valid[:, k] for k, n in enumerate(face.labels)}
    record = {}
    for side, s, sign in S:
        bone = f"eye_{s.upper()}"
        i = index[bone]
        p = rig.parents[i]
        preceding = worlds[:, p] @ (rest[p].T @ rest[i])
        forward = preceding[:, :, 1]                                     # eye rest y looks along +z (checked in tests)
        gaze = state.channels[f"{side.lower()}_gaze"]
        ok = gaze.valid[:, 0]
        target = forward.copy()
        if ok.any():
            target[ok] = _unit(gaze.values[ok, 0])
        key = "Left" if s == "l" else "Right"
        if (~ok).any() and f"eyeLookOut{key}" in raw:
            # the signer's left eye looking "out" turns towards +x (the signer's left); in towards -x; mirrored for right
            yaw = np.radians(EYE_LOOK_DEG["horizontal"]) * (raw[f"eyeLookOut{key}"] - raw[f"eyeLookIn{key}"]) * sign
            pitch = np.radians(EYE_LOOK_DEG["up"]) * raw[f"eyeLookUp{key}"] - \
                np.radians(EYE_LOOK_DEG["down"]) * raw[f"eyeLookDown{key}"]
            head_frame = worlds[:, index["head"]] @ rest[index["head"]].T             # head world delta
            look = np.stack((np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)), axis=-1)
            target[~ok] = np.einsum("tij,tj->ti", head_frame, look)[~ok]
        aimed = _swing(forward, target) @ preceding
        local[:, i] = np.swapaxes(preceding, -1, -2) @ aimed
        worlds[:, i] = aimed
        record[side] = dict(gaze_frames=int(ok.sum()), look_score_frames=int((~ok).sum()))
    return local, worlds, record


__all__ = ["limit_roll", "V3Binding", "V3Retargeted", "build_binding", "retarget_state", "finish_pose", "corrective_weights",
           "au_weights", "drivers", "rest_landmarks", "helper_bones", "AU_SOURCES", "AU_CORRECTIVES", "VERSION"]
