"""Avatar v3 hand switches (OPT-IN, development; branch avatar-v3-thumb): a movable thumb base and landmark proportions.

Both are off by default, so the default rig, retarget and render are unchanged.

**Movable thumb base** (``thumb_base="movable"``). The production retarget copies bone DIRECTIONS onto the rig's own
palm, so where the thumb base (MediaPipe point 1, v3's ``thumb_01`` head: the CMC) sits in the palm is the rig's,
never the state's. A canonical state carries only rotations; the thumb base a state implies is what palm model v2
(``reports/hand_redesign_palm_model_v2.json``: a quadratic ridge from all bone directions to points 1, 5, 13 and 17,
fitted on the 13 diagnostic persons, none of them a development person of the letter read) predicts from its
recovered landmarks (``anatomical.state_target_hand``: the state's bone directions on a MediaPipe-median palm). Per
frame, ``thumb_01`` (and with it the whole thumb, its half joint and the thenar helper, which hang from it) is
translated in the hand's frame so its head lands on that prediction, in the rig's own palm frame and palm length
(wrist -> middle MCP). The translation is limited to :data:`THUMB_BASE_MAX_DM` (1.5 cm, about the thenar mound's
extent; set after the development diagnosis had shown a mean offset of about 1.5 cm, before any letter read of this
switch), and it is zero wherever the prediction is not finite. The limit binds on most frames (the demand is about 2
cm), so in practice this is close to a fixed re-seat of the CMC towards the wrist and the palm. Caution: the target is
MediaPipe's landmark 1 and the point moved is B156's CMC pivot, not the same anatomical point. Rotations
are the direction copy's, unchanged: only the pivot moves. Skinning moves the thumb's skin with it; skin shared with
the hand (the thenar and the first web) stretches in proportion to its weights.

**Landmark proportions** (``proportions="mp13"``, :func:`rebind_proportions`). Each digit's three segments (thumb: CMC
-> MCP -> IP -> tip; fingers: MCP -> PIP -> DIP -> tip, the tip being the rig's own mesh fingertip,
``hands.mesh_tip_offsets``) are scaled along their own direction to MediaPipe's median bone ratios of real hands
(``reports/hand_transfer_bone_ratios.json``, fitted on the 13 diagnostic persons, in wrist -> middle-MCP units) times the
rig's own palm length. The mesh is re-bound at rest: each vertex moves by the weight-blend of its bones' rest-space
scalings (about each joint, along the segment), so the pivots stay where the skin bends (``rig.skin_pivots``) and the
weights are unchanged. Factors are clipped to [:data:`SCALE_MIN`, :data:`SCALE_MAX`]. Shape deltas are kept as they
are (the finger shapes were sculpted on the original lengths; a small misalignment, disclosed). Caution: the rig's
pivots are not MediaPipe's landmarks (MediaPipe's knuckle points sit proximal to B156's MCP pivots), so ``mp13`` asks
for 8-26% longer fingers. ``proportions="dev40"`` instead scales each digit uniformly by :data:`DEV40_FACTORS`, read
from what the letter reader sees (development clips).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

THUMB_BASES = ("fixed", "movable", "movable_skin")
#: ``movable_skin``: the movable base, plus the thumb's metacarpal skin carried with it. B156 weights most of the thenar
#: and the thumb's metacarpal skin to the hand, so translating ``thumb_01`` alone moves the thumb from the MCP outwards
#: and leaves the base MediaPipe sees behind (development batch 1: the rig's thumb-base error fell 0.172 -> 0.046 palm
#: units, the render's reader-view base error only 0.54 -> 0.49). Three rest-space shape channels per side
#: (``ThumbBase_{X,Y,Z}_{L,R}``, one per axis of the hand's rest frame, weight = the translation's component in dm) move
#: each vertex by ``mask(v) - w_thumb(v)`` of the translation before skinning, so that in all it moves by ``mask(v)``
#: (exactly at rest rotations and on skin weighted to the hand alone; on skin shared with the thumb bones the shape part
#: is rotated by the thumb, not the hand: under 5 mm for a 60 degree CMC flexion at the full shift, tested):
#: 1 on the thumb's own skin, a smooth falloff on hand skin around the thumb's metacarpal (1 within
#: :data:`THUMB_SKIN_R0` dm of the CMC -> MCP segment, 0 beyond :data:`THUMB_SKIN_R1`, smoothstep between), times the
#: share of the vertex not on the four fingers' phalanges. Radii fixed a priori (the thenar mound is about 3 cm).
THUMB_SKIN_R0, THUMB_SKIN_R1 = 0.10, 0.30
THUMB_SHAPE = "ThumbBase_{axis}_{S}"
PROPORTIONS = ("package", "mp13", "dev40", "mp13c", "mp13t")
#: ``mp13t``: mp13 with only the thumb's targets scaled, so that in MediaPipe's view the thumb keeps a real hand's
#: proportion to the four fingers: the scale is the fingers' mean MediaPipe-view ratio (v3q render over source, calibration
#: clips: index 1.2700, middle 1.2885, ring 1.1441, pinky 1.0155; mean 1.1795) over the thumb's (0.9638). mp13c (every
#: digit corrected to the source) restored Y on development persons but broke D and E, which need mp13's long index.
MP13T_SCALE = {"thumb": round(1.1795 / 0.9638, 4)}
#: ``mp13c``: mp13's per-segment targets times one factor per digit, the inverse of the median length ratio (v3q render
#: over the source) of each digit's 2D chain (MediaPipe points 1-4, 5-8, ... over the palm, wrist 0 to middle MCP 9) in
#: MediaPipe's view of the 8 rt-v1 CALIBRATION clips (never letter-read; none is a development clip; 5 of their 7
#: persons are development persons), v3q renders of 2027-01-02 (``avatar_v3q_diag.py ratios --selection calibration``).
#: mp13 asks for fingers 8-26% longer than the package because the rig's MCP pivots are distal to MediaPipe's knuckle
#: points; in MediaPipe's view that overshoots (development clips: index 1.25, middle 1.23, ring 1.12 of the source).
MP13C_SCALE: dict = {"thumb": 1.0376, "index": 0.7874, "middle": 0.7761, "ring": 0.8741, "pinky": 0.9848}      # 1 / (0.9638, 1.2700, 1.2885, 1.1441, 1.0155)
#: ``dev40``: one factor per digit (all three segments), the inverse of the median length ratio (v3 render over the
#: source) of each digit's chain in the letter reader's own view (MediaPipe on the render against MediaPipe on the real
#: clip, image plane, centroid-size units; ``avatar_v3_hand_diag.py`` reader view) on the 40 DEVELOPMENT clips of the
#: letter read, round-3 renders (2027-01-01; thumb 1->4 0.948, index 0.984, middle 0.955, ring 0.877, pinky 0.818).
#: Tuned on development persons: it can only be confirmed on people it was not tuned on.
DEV40_FACTORS = {"thumb": 1. / .948, "index": 1. / .984, "middle": 1. / .955, "ring": 1. / .877, "pinky": 1. / .818}
THUMB_BASE_MAX_DM = 0.15
SCALE_MIN, SCALE_MAX = 0.75, 1.33
RATIOS_FILE = Path(__file__).resolve().parents[2] / "reports" / "hand_transfer_bone_ratios.json"
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
#: MediaPipe points of each digit's three segments, proximal first
SEGMENT_POINTS = {"thumb": ((1, 2), (2, 3), (3, 4)), "index": ((5, 6), (6, 7), (7, 8)),
                  "middle": ((9, 10), (10, 11), (11, 12)), "ring": ((13, 14), (14, 15), (15, 16)),
                  "pinky": ((17, 18), (18, 19), (19, 20))}


def mp13_ratios() -> dict:
    """(a, b) MediaPipe point pair -> the median bone length over wrist -> middle MCP (13 diagnostic persons)."""
    d = json.loads(RATIOS_FILE.read_text())
    if d.get("fit_on") != "the 14 diagnostic persons" or d.get("persons") != 13:   # 13 of the 14 had usable clips
        raise ValueError("unexpected bone-ratio file")
    return {tuple(b): float(r) for b, r in zip(d["bones"], d["ratios"])}


def _scaled_bones(names, parents, s: str) -> dict:
    """bone -> the chain bone whose rest scaling moves it: the chain bones themselves, half joints by the joint whose
    pivot they share, other descendants of a chain bone (the thenar helper) by their nearest chain ancestor."""
    index = {n: i for i, n in enumerate(names)}
    chain = {f"{d}_0{k}_{s}" for d in DIGITS for k in (1, 2, 3)}
    out = {}
    for n in names:
        if not n.endswith(f"_{s}"):
            continue
        if n in chain:
            out[n] = n
        elif "_half_" in n and n.replace("_half", "") in chain:
            out[n] = n.replace("_half", "")
        else:
            p = parents[index[n]]
            while p >= 0 and names[p] not in chain:
                p = parents[p]
            if p >= 0:
                out[n] = names[p]
    return out


def rebind_proportions(names, parents, rest: np.ndarray, vertices: np.ndarray, weights: np.ndarray,
                       tip_offsets: dict, ratios: dict | None = None, factors: dict | None = None,
                       digit_scale: dict | None = None) -> tuple[np.ndarray, np.ndarray, dict]:
    """New rest (B, 4, 4) and vertices (V, 3) with every digit's segments scaled to ``ratios`` x the rig's palm length
    (see the module doc), or, with ``factors`` (digit -> factor), each digit's three segments by its factor.
    ``tip_offsets``: (side "l"/"r", digit index) -> mesh tip in the last bone's rest frame. ``digit_scale`` (digit ->
    factor, ratios mode only): every segment target of that digit multiplied by it (``mp13c``)."""
    if factors is None:
        ratios = ratios or mp13_ratios()
    index = {n: i for i, n in enumerate(names)}
    rest = rest.copy()
    heads = rest[:, :3, 3].copy()
    transforms = {}                                        # chain bone -> (old head, new head, A)
    record = {}
    for s in "lr":
        palm = float(np.linalg.norm(heads[index[f"middle_01_{s}"]] - heads[index[f"hand_{s}"]]))
        for k, d in enumerate(DIGITS):
            bones = [f"{d}_0{q}_{s}" for q in (1, 2, 3)]
            ends = [heads[index[b]] for b in bones]
            last = rest[index[bones[2]]]
            ends.append(last[:3, 3] + last[:3, :3] @ tip_offsets[(s, k)])
            new_head = ends[0].copy()
            for q, b in enumerate(bones):
                seg = ends[q + 1] - ends[q]
                length = float(np.linalg.norm(seg))
                target = ratios[SEGMENT_POINTS[d][q]] * palm * (digit_scale or {}).get(d, 1.) if factors is None \
                    else factors[d] * length
                factor = float(np.clip(target / length, SCALE_MIN, SCALE_MAX))
                u = seg / length
                transforms[b] = (ends[q].copy(), new_head.copy(), np.eye(3) + (factor - 1.) * np.outer(u, u))
                record[b] = dict(length_dm=length, target_dm=target, factor=factor)
                new_head = new_head + factor * seg
    moved_by = {}
    for s in "lr":
        moved_by.update(_scaled_bones(names, parents, s))

    def apply(b: str, v: np.ndarray) -> np.ndarray:
        old, new, a = transforms[b]
        return new + (v - old) @ a.T

    out_v = vertices.copy()
    delta = np.zeros_like(vertices)
    for bone, source in moved_by.items():
        w = weights[:, index[bone]]
        sel = w > 0
        if sel.any():
            delta[sel] += w[sel, None] * (apply(source, vertices[sel]) - vertices[sel])
    out_v += delta
    for bone, source in moved_by.items():
        rest[index[bone], :3, 3] = apply(source, heads[index[bone]][None])[0]
    return rest, out_v, dict(ratios_file=RATIOS_FILE.name if factors is None else None,
                             factors=None if factors is None else dict(factors),
                             digit_scale=None if digit_scale is None else dict(digit_scale), scale_range=[SCALE_MIN, SCALE_MAX],
                             segments=record, moved_bones=len(moved_by))


def forward_kinematics(rig, local_rotations: np.ndarray, local_translations: np.ndarray | None = None) -> np.ndarray:
    """(T, B, 4, 4) globals; without translations exactly ``motion_quality.forward_kinematics``. ``local_translations``
    (T, B, 3): each bone's head offset from its rest position, in its parent's rest frame (the movable thumb base)."""
    from ..avatar_render.motion_quality import forward_kinematics as fk
    if local_translations is None:
        return fk(rig, local_rotations)
    rest = rig.rest_globals.detach().cpu().numpy()
    inverse = np.linalg.inv(rest)
    frames, bones = local_rotations.shape[:2]
    out = np.zeros((frames, bones, 4, 4))
    out[..., 3, 3] = 1.
    local = out.copy()
    local[..., :3, :3] = local_rotations
    for i, parent in enumerate(rig.parents):
        relative = np.broadcast_to(rest[i] if parent < 0 else inverse[parent] @ rest[i], (frames, 4, 4)).copy()
        relative[:, :3, 3] += local_translations[:, i]
        out[:, i] = relative @ local[:, i] if parent < 0 else out[:, parent] @ relative @ local[:, i]
    return out


def _rest_hand_points(rig, s: str) -> np.ndarray:
    """(21, 3) the rig's rest joint heads in MediaPipe order (fingertips are not needed for the palm frame)."""
    index = rig.index()
    heads = rig.rest_globals.numpy()[:, :3, 3]
    out = np.zeros((21, 3))
    out[0] = heads[index[f"hand_{s}"]]
    for k, d in enumerate(DIGITS):
        for j in range(3):
            out[1 + 4 * k + j] = heads[index[f"{d}_0{j + 1}_{s}"]]
        out[4 + 4 * k] = out[3 + 4 * k]
    return out


def thumb_base_translations(rig, canonical, *, palm_model=None, ratios=None) -> tuple[np.ndarray, dict]:
    """(T, B, 3) local translations moving each ``thumb_01`` head to the thumb base the state implies (module doc), and
    a record. ``canonical``: the retarget's canonical motion (``V3Retargeted.canonical``)."""
    from ..hand_transfer.anatomical import palm_frame, state_target_hand, to_palm
    if palm_model is None or ratios is None:
        from .hand_fit import _loaders
        palm_model, ratios = _loaders()
    index = rig.index()
    rest = rig.rest_globals.numpy()
    frames = len(next(iter(canonical.world.values())))
    out = np.zeros((frames, len(rig.bone_names), 3))
    record = {}
    for side, s in (("Right", "r"), ("Left", "l")):
        pts = _rest_hand_points(rig, s)
        palm_units = float(np.linalg.norm(pts[9] - pts[0]))
        rig_p1 = to_palm(pts[None])[0, 1]
        frame = palm_frame(pts[None])[0]                                   # columns: palm x, y, z in world (rest)
        target = state_target_hand(canonical, palm_model, ratios, side)[:, 1]
        d_palm = target - rig_p1
        d_world = np.einsum("ij,tj->ti", frame, d_palm) * palm_units
        d_world = np.where(np.isfinite(d_world).all(-1, keepdims=True), d_world, 0.)
        norm = np.linalg.norm(d_world, axis=-1, keepdims=True)
        limited = d_world * np.minimum(1., THUMB_BASE_MAX_DM / np.maximum(norm, 1e-12))
        hand = index[f"hand_{s}"]
        t1 = index[f"thumb_01_{s}"]
        if rig.parents[t1] != hand:
            raise ValueError("thumb_01 must hang from the hand")
        out[:, t1] = limited @ rest[hand, :3, :3]                          # world rest -> the hand's rest frame
        n = norm[:, 0]
        record[side] = dict(rig_base_palm=rig_p1.round(4).tolist(),
                            target_base_palm_mean=np.nanmean(target, 0).round(4).tolist(),
                            shift_dm_p05_p50_p95=np.percentile(n, [5, 50, 95]).round(4).tolist(),
                            limited_frames=int((n > THUMB_BASE_MAX_DM).sum()), frames=int(frames))
    return out, dict(max_dm=THUMB_BASE_MAX_DM, sides=record)


def thumb_skin_mask(names, parents, rest: np.ndarray, vertices: np.ndarray, weights: np.ndarray, hand_range,
                    s: str) -> tuple[np.ndarray, np.ndarray]:
    """(V,) the total share of the thumb-base translation each vertex should take (module doc) and (V,) its weight on
    the thumb subtree (which the bone translation already moves)."""
    index = {n: i for i, n in enumerate(names)}
    children = {i: [j for j, p in enumerate(parents) if p == i] for i in range(len(names))}

    def subtree(i):
        out, stack = set(), [i]
        while stack:
            k = stack.pop()
            out.add(k)
            stack += children[k]
        return sorted(out)
    thumb = subtree(index[f"thumb_01_{s}"])
    fingers = sorted({j for d in DIGITS[1:] for j in subtree(index[f"{d}_01_{s}"])} |
                     {index[f"{d}_01_half_{s}"] for d in DIGITS[1:] if f"{d}_01_half_{s}" in index})
    a, b = hand_range
    v = vertices
    w_thumb = weights[:, thumb].sum(1)
    p0, p1 = rest[index[f"thumb_01_{s}"], :3, 3], rest[index[f"thumb_02_{s}"], :3, 3]
    seg = p1 - p0
    t = np.clip((v - p0) @ seg / (seg @ seg), 0., 1.)
    d = np.linalg.norm(v - (p0 + t[:, None] * seg), axis=1)
    x = np.clip((THUMB_SKIN_R1 - d) / (THUMB_SKIN_R1 - THUMB_SKIN_R0), 0., 1.)
    spatial = x * x * (3. - 2. * x)
    on_side = np.zeros(len(v), dtype=bool)
    on_side[a:b] = np.sign(v[a:b, 0]) == (1. if s == "l" else -1.)
    mask = np.where(on_side, np.maximum(w_thumb, spatial * (1. - weights[:, fingers].sum(1))), 0.)
    return np.clip(mask, 0., 1.), np.where(on_side, w_thumb, 0.)


def thumb_base_shapes(names, parents, rest: np.ndarray, vertices: np.ndarray, weights: np.ndarray, hand_range) -> dict:
    """The six ``ThumbBase`` rest-space shapes (module doc): name -> ((K,) vertex indices, (K, 3) deltas per dm)."""
    index = {n: i for i, n in enumerate(names)}
    out = {}
    for s in "lr":
        mask, w_thumb = thumb_skin_mask(names, parents, rest, vertices, weights, hand_range, s)
        extra = np.clip(mask - w_thumb, 0., 1.)
        idx = np.flatnonzero(extra > 1e-6)
        axes = rest[index[f"hand_{s}"], :3, :3]
        for k, axis in enumerate("XYZ"):
            out[THUMB_SHAPE.format(axis=axis, S=s.upper())] = (idx, extra[idx, None] * axes[:, k][None])
    return out


def with_thumb_shapes(rig, motion):
    """``motion`` (with ``local_translations`` from the movable base) with the ``ThumbBase`` shape weights appended:
    each side's channel weights are its ``thumb_01`` translation in the hand's rest frame (dm)."""
    from dataclasses import replace
    index = rig.index()
    names, cols = list(motion.shape_names), [motion.shape_weights]
    for s in "lr":
        t = motion.local_translations[:, index[f"thumb_01_{s}"]]
        for k, axis in enumerate("XYZ"):
            names.append(THUMB_SHAPE.format(axis=axis, S=s.upper()))
            cols.append(t[:, k:k + 1])
    missing = [n for n in names if n not in rig.shapes]
    if missing:
        raise ValueError(f"rig lacks shapes {missing} (build it with thumb_shapes=True)")
    return replace(motion, shape_names=tuple(names), shape_weights=np.concatenate(cols, axis=1))


def apply_thumb_base(rig, motion, mode: str):
    """``motion`` (a ``V3Retargeted``) with the thumb base ``mode`` applied: "fixed" returns it unchanged; "movable"
    sets its ``local_translations`` (:func:`thumb_base_translations`). Returns (motion, record)."""
    from dataclasses import replace
    if mode not in THUMB_BASES:
        raise ValueError(f"thumb_base must be one of {THUMB_BASES}")
    if mode == "fixed":
        return motion, {}
    if mode == "movable_skin" and not rig.record.get("thumb_shapes"):
        raise ValueError("movable_skin needs a rig built with thumb_shapes=True")
    translations, record = thumb_base_translations(rig, motion.canonical)
    return replace(motion, local_translations=translations), dict(thumb_base=mode, **record)


#: thumb aim (opt-in, development 2027-01-02): the largest per-frame rotation of the thumb chain about its base, set
#: before any read
THUMB_AIM_MAX_DEG = 30.


def _rotation_between(a: np.ndarray, b: np.ndarray, max_rad: float) -> np.ndarray:
    """(T, 3, 3) rotations turning unit directions ``a`` towards ``b`` (T, 3), by at most ``max_rad``; identity where
    either is not finite or they are (anti)parallel."""
    out = np.broadcast_to(np.eye(3), (len(a), 3, 3)).copy()
    an = a / np.linalg.norm(a, axis=-1, keepdims=True)
    bn = b / np.linalg.norm(b, axis=-1, keepdims=True)
    axis = np.cross(an, bn)
    sin = np.linalg.norm(axis, axis=-1)
    cos = np.clip((an * bn).sum(-1), -1., 1.)
    ok = np.isfinite(axis).all(-1) & (sin > 1e-9)
    ang = np.minimum(np.arctan2(sin, cos), max_rad)
    k = np.where(ok[:, None], axis / np.where(sin > 0, sin, 1.)[:, None], 0.)
    K = np.zeros((len(a), 3, 3))
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 0], K[:, 1, 2], K[:, 2, 0], K[:, 2, 1] = -k[:, 2], k[:, 1], k[:, 2], -k[:, 0], -k[:, 1], k[:, 0]
    R = np.eye(3) + np.sin(ang)[:, None, None] * K + (1 - np.cos(ang))[:, None, None] * (K @ K)
    out[ok] = R[ok]
    return out


def aim_thumb(rig, motion, tips: dict, max_deg: float = THUMB_AIM_MAX_DEG, palm_model=None, ratios=None):
    """``motion`` with each thumb chain turned about its base (``thumb_01``'s head; the bends within the thumb kept) so
    that the thumb tip points, from the base, at the tip position the state describes relative to the index knuckle
    (``hand_transfer.anatomical.state_target_hand``: the state's hand in palm units with MediaPipe's median proportions,
    which mp13 shares), by at most ``max_deg`` per frame. Retargeting copies each thumb bone's direction from a base at
    a different place than MediaPipe's, so the tip's position relative to the fingers (Y vs I) is not reproduced.
    Returns (motion, record)."""
    from dataclasses import replace
    from ..hand_transfer.anatomical import palm_frame, state_target_hand
    from .hands import hand_points
    if palm_model is None or ratios is None:
        from .hand_fit import _loaders
        palm_model, ratios = _loaders()
    local = np.array(motion.local_rotations, dtype=np.float64, copy=True)
    index = rig.index()
    record = {}
    for side, s in (("Right", "r"), ("Left", "l")):
        g = forward_kinematics(rig, local, getattr(motion, "local_translations", None))
        pts = hand_points(rig, tips, g, side)
        frame = palm_frame(pts)                                              # (T, 3, 3) columns: palm x, y, z (world)
        unit = np.linalg.norm(pts[:, 9] - pts[:, 0], axis=-1)
        tgt = state_target_hand(motion.canonical, palm_model, ratios, side)
        want = pts[:, 5] + np.einsum("tij,tj->ti", frame, tgt[:, 4] - tgt[:, 5]) * unit[:, None]
        R = _rotation_between(pts[:, 4] - pts[:, 1], want - pts[:, 1], np.radians(max_deg))
        b = index[f"thumb_01_{s}"]
        Gb = g[:, b, :3, :3]
        local[:, b] = local[:, b] @ np.einsum("tji,tjk,tkl->til", Gb, R, Gb)   # L' = L Gᵀ R G
        angle = np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        record[s] = dict(median_deg=float(np.median(angle)), p90_deg=float(np.percentile(angle, 90)),
                         at_limit=float(np.mean(angle >= max_deg - 1e-6)))
    return replace(motion, local_rotations=local), dict(thumb_aim_max_deg=max_deg, sides=record)


__all__ = ["aim_thumb", "THUMB_AIM_MAX_DEG", "apply_thumb_base", "thumb_base_shapes", "with_thumb_shapes", "thumb_skin_mask", "THUMB_BASES", "PROPORTIONS", "THUMB_BASE_MAX_DM", "rebind_proportions", "forward_kinematics",
           "thumb_base_translations", "mp13_ratios"]
