"""Forearm roll fix for RC0's MakeHuman avatar: opt-in, applied after :func:`signtranslator.avatar_render.retarget.retarget_state`.

**The defect (RC0, ``avatar_render/retarget.py``).** ``lowerarm02`` gets half of the hand's twist about the forearm axis
relative to the forearm, ``θ = _twist_about(...)``. ``_twist_about`` returns ``2·atan2(p, w)`` from SciPy quaternions, which
are not canonicalised (``w`` may be negative), so ``θ`` lies in (−360°, 360°]: the same roll can come back as ``θ ± 360°``.
The hand is posed by its own world rotation either way, but ``lowerarm02`` then gets ``θ/2 ± 180°``: the distal forearm's
skin is turned half a turn the wrong way (between ``lowerarm01`` and ``lowerarm02``, and between ``lowerarm02`` and the hand).
Which frames it hits depends on the quaternion's sign, so it also snaps by 180° between neighbouring frames.

**The fix** (:func:`roll_plan`, per side, frame by frame):

1. the nearest equivalent roll, ``wrap(θ)`` in [−180°, 180°) (no unwrap along the clip, so one jump cannot offset the rest);
2. in anatomical terms (supination positive: right ``+`` about elbow → wrist, left mirrored; zero = thumb up with the rig's
   elbow hinge, the rig's rest hand sits at :func:`rest_anatomical_roll`, −9.1° on the default rig), limited to
   :data:`ROLL_RANGE_DEG` (−80° pronation to +87° supination, B152's range, as avatar v3) by :func:`limit_roll`: a frame inside
   keeps its own roll; an excursion outside holds the end it left by (the end the shorter way round from the last in-range
   roll crosses) until the roll is back inside; a clip that starts outside takes the end nearer on the circle. (Avatar v3's
   ``limit_roll`` holds the end nearer the last in-range roll instead; the two agree unless one frame jumps more than 83.5°.)
3. ``lowerarm02`` gets :data:`SHARE` (RC0's 0.5) of that roll instead of RC0's.

**What changes** (:func:`fix_forearm_roll`): only ``lowerarm02``'s rotation about its own bone axis on frames whose roll
differs, so ``lowerarm02``'s local and world rotation and the wrist's local rotation (whose world rotation is kept). The wrist
head lies on ``lowerarm02``'s axis (checked: off-axis offset 5e-17 units) and ``lowerarm02`` has no other child, so no joint
position and no other bone's world rotation moves (float tolerance; tests). Skinned vertices weighted to ``lowerarm02`` move
(forearm, wrist, sleeve cuff, and per side 69 body vertices whose dominant bone is a hand bone, near the wrist and the thumb
base; 60 of the collision field's hand surface vertices carry lowerarm02 weight, at most 0.474). The collision correction
reads hand vertices, so the fix is applied after it (``source``): the correction then sees exactly RC0's pose.
"""
from __future__ import annotations

import numpy as np

from ..avatar_render.retarget import _expmap, _twist_about, _unit

ROLL_RANGE_DEG = (-80., 87.)            # anatomical forearm roll (pronation -, supination +), B152's range (as avatar v3)
SIDE_SIGN = {"L": -1., "R": 1.}         # supination is + about elbow -> wrist for the right arm, mirrored for the left
SHARE = .5                              # RC0's FOREARM_TWIST_SHARE, unchanged
VERSION = "forearm-roll-v1"
_Y = np.array([0., 1., 0.])


def wrap(angle: np.ndarray) -> np.ndarray:
    """The nearest equivalent angle in [−π, π), frame by frame (no cumulative unwrap)."""
    return (np.asarray(angle, dtype=np.float64) + np.pi) % (2. * np.pi) - np.pi


def limit_roll(anatomical: np.ndarray, range_deg: tuple[float, float] = ROLL_RANGE_DEG) -> np.ndarray:
    """(T,) anatomical roll (radians, wrapped) limited to ``range_deg``, frame by frame.

    Inside the range a frame keeps its own value. Outside it, the frame holds the end the roll left the range by for the whole
    excursion, until the roll is back inside: a forearm cannot pass through the far side, and switching ends mid-excursion would
    snap the twist by the range's complement. The end it left by is the one the shorter way round from the last finite
    in-range value to the first outside value crosses (``+`` crosses the upper end, ``-`` the lower). An excursion with no
    earlier in-range frame (the clip starts outside) takes the end nearer on the circle. A non-finite frame stays non-finite and
    changes nothing.
    """
    lo, hi = np.radians(range_deg[0]), np.radians(range_deg[1])
    if not lo < 0. < hi:
        raise ValueError("the range must hold 0")
    values = np.asarray(anatomical, dtype=np.float64)
    out = np.empty(len(values))
    held, last, last_inside = None, None, False
    for t, a in enumerate(values):
        if not np.isfinite(a):
            out[t] = np.nan
            continue
        if lo <= a <= hi:
            out[t], held, last_inside = a, None, True
        else:
            if held is None:
                if last is not None and last_inside:
                    held = hi if (a - last + np.pi) % (2. * np.pi) - np.pi > 0. else lo
                else:
                    d_lo = abs((a - lo + np.pi) % (2. * np.pi) - np.pi)
                    d_hi = abs((a - hi + np.pi) % (2. * np.pi) - np.pi)
                    held = lo if d_lo < d_hi else hi
            out[t], last_inside = held, False
        last = out[t]
    return out


def rest_anatomical_roll(rig, side: str) -> float:
    """The rig's rest hand roll in anatomical terms (radians): the angle, about the forearm axis, from "thumb up" (the rest elbow
    hinge's ``hinge × forearm``, hinge = upper arm × forearm, as :func:`retarget._hinge_twist`) to the rest radial direction
    (index knuckle minus little-finger knuckle), signed by :data:`SIDE_SIGN`."""
    index = {name: i for i, name in enumerate(rig.bone_names)}
    globals_ = rig.rest_globals.detach().cpu().numpy()
    heads, rest = globals_[:, :3, 3], globals_[:, :3, :3]
    s = side
    upper, fore, wrist = (heads[index[f"{b}.{s}"]] for b in ("upperarm01", "lowerarm01", "wrist"))
    hinge = _unit(np.cross(_unit(fore - upper), _unit(wrist - fore)))
    axis = rest[index[f"lowerarm02.{s}"]][:, 1]

    def across(v):
        return _unit(v - (v @ axis) * axis)
    neutral = across(np.cross(hinge, axis))
    radial = across(heads[index[f"finger2-1.{s}"]] - heads[index[f"finger5-1.{s}"]])
    return float(SIDE_SIGN[s] * np.arctan2(np.cross(neutral, radial) @ axis, neutral @ radial))


def rc0_forearm_twist(rig, target_globals: np.ndarray, side: str) -> np.ndarray:
    """(T,) RC0's θ, computed exactly as ``retarget_state`` computes it, from the world rotations it returns (``lowerarm01`` and
    ``wrist`` are driven, so their returned world rotations are the targets RC0 read)."""
    index = {name: i for i, name in enumerate(rig.bone_names)}
    rest = rig.rest_globals.detach().cpu().numpy()[:, :3, :3]
    fore, wrist = index[f"lowerarm01.{side}"], index[f"wrist.{side}"]
    relative = np.swapaxes(target_globals[:, fore], -1, -2) @ target_globals[:, wrist] @ rest[wrist].T @ rest[fore]
    return _twist_about(relative, _Y)


def roll_plan(theta: np.ndarray, side: str, rest_roll: float, range_deg: tuple[float, float] = ROLL_RANGE_DEG) -> np.ndarray:
    """(T,) the fixed θ (radians, relative to the rig's rest relation, as RC0's θ): nearest equivalent, limited anatomically."""
    sign = SIDE_SIGN[side]
    theta = np.asarray(theta, dtype=np.float64)
    wrapped = np.where((theta >= -np.pi) & (theta < np.pi), theta, wrap(theta))     # already nearest: kept bit for bit
    anatomical = rest_roll + sign * wrapped
    limited = limit_roll(anatomical, range_deg)
    return np.where(limited == anatomical, wrapped, sign * (limited - rest_roll))    # inside the range: the frame's own roll, exactly


def fix_forearm_roll(rig, retargeted, *, source=None, range_deg: tuple[float, float] = ROLL_RANGE_DEG):
    """(retargeted motion with RC0's ``lowerarm02`` share replaced by :data:`SHARE` of :func:`roll_plan`'s roll, record).

    ``source`` is the retarget RC0's share was computed on (``retarget_state``'s output; default ``retargeted`` itself). Pass the
    collision-corrected motion as ``retargeted`` and the uncorrected one as ``source`` to fix the roll after the correction, so the
    correction, which reads hand vertices near the wrist, sees exactly RC0's pose and every joint stays where RC0 draws it.
    Only frames whose roll changes are written; on them, ``lowerarm02``'s world rotation turns about its own axis by
    ``SHARE · (θ_fixed − θ_RC0)``, its local follows from its parent, and the wrist's local follows from its kept world rotation.
    """
    from dataclasses import replace
    if retargeted.options.get("forearm_roll") is not None:
        raise ValueError("the forearm roll is already fixed on this motion")
    index = {name: i for i, name in enumerate(rig.bone_names)}
    parents = list(rig.parents)
    rest = rig.rest_globals.detach().cpu().numpy()[:, :3, :3]
    source = retargeted if source is None else source
    wrists = [index[f"wrist.{s}"] for s in ("L", "R")]
    if source.local_rotations.shape != retargeted.local_rotations.shape or source.sample_id != retargeted.sample_id \
            or not np.array_equal(source.clock, retargeted.clock) \
            or not np.array_equal(source.target_globals[:, wrists], retargeted.target_globals[:, wrists]):
        # the correction never writes a wrist's world rotation, so the true source has exactly these
        raise ValueError("source is not the retarget of this motion")
    local = retargeted.local_rotations.copy()
    worlds = retargeted.target_globals.copy()
    record = dict(version=VERSION, range_deg=list(range_deg), share=SHARE, computed_on="source" if source is not retargeted else "self", sides={})
    for side in ("L", "R"):
        fore, fore2, wrist = (index[f"{b}.{side}"] for b in ("lowerarm01", "lowerarm02", "wrist"))
        if parents[fore2] != fore or parents[wrist] != fore2 or [i for i, p in enumerate(parents) if p == fore2] != [wrist]:
            raise ValueError("the rig's forearm chain is not lowerarm01 -> lowerarm02 -> wrist")
        rest_roll = rest_anatomical_roll(rig, side)
        old = rc0_forearm_twist(rig, source.target_globals, side)
        # the drawn forearm-to-hand twist: after a correction the forearm has swung (the wrist's world kept), so it can differ
        drawn = np.degrees(np.abs(wrap(rc0_forearm_twist(rig, retargeted.target_globals, side) - old)))
        new = roll_plan(old, side, rest_roll, range_deg)
        delta = SHARE * (new - old)
        changed = np.isfinite(delta) & (delta != 0.)
        if changed.any():
            turned = worlds[changed, fore2] @ _expmap(_Y * delta[changed][:, None])
            preceding = worlds[changed, fore] @ (rest[fore].T @ rest[fore2])
            local[changed, fore2] = np.swapaxes(preceding, -1, -2) @ turned
            worlds[changed, fore2] = turned
            preceding = turned @ (rest[fore2].T @ rest[wrist])
            local[changed, wrist] = np.swapaxes(preceding, -1, -2) @ worlds[changed, wrist]
        sign = SIDE_SIGN[side]
        anatomical_old = np.degrees(rest_roll + sign * wrap(old))
        share_old, share_new = np.degrees(SHARE * old), np.degrees(SHARE * new)

        def jumps(share):
            return int((np.abs(np.diff(share)) > 30.).sum()) if len(share) > 1 else 0
        record["sides"][side] = dict(
            frames=int(len(old)), rest_anatomical_deg=round(float(np.degrees(rest_roll)), 4),
            long_way_frames=int((np.abs(old) > np.pi).sum()),
            outside_range_frames=int(((anatomical_old < range_deg[0]) | (anatomical_old > range_deg[1])).sum()),
            changed_frames=int(changed.sum()),
            share_change_deg_max=float(np.degrees(np.abs(delta[changed])).max()) if changed.any() else 0.,
            share_jumps_over_30deg_before=jumps(share_old), share_jumps_over_30deg_after=jumps(share_new),
            drawn_minus_source_twist_deg_p95=float(np.nanpercentile(drawn, 95)) if len(drawn) else 0.,
            drawn_minus_source_twist_deg_max=float(np.nanmax(drawn)) if len(drawn) else 0.)
    options = dict(retargeted.options, forearm_roll=dict(version=VERSION, range_deg=list(range_deg), share=SHARE))
    return replace(retargeted, local_rotations=local, target_globals=worlds, options=options), record


__all__ = ["ROLL_RANGE_DEG", "SIDE_SIGN", "SHARE", "VERSION", "wrap", "limit_roll", "rest_anatomical_roll", "rc0_forearm_twist",
           "roll_plan", "fix_forearm_roll"]
