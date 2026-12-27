"""Landmark features for the fingerspelling instrument (L1), identical for FSboard and for rendered avatar video.

Input, from either source: MediaPipe Holistic landmarks in normalised image coordinates, ``pose`` (T, >=25, 3) and the
two hand slots ``left`` / ``right`` (T, 21, 3), NaN where not detected, plus the image size and the frame rate. FSboard
ships these (``fsboard.py``); renders get them from ``scripts/legacy_holistic_arrays.py`` (legacy MediaPipe Holistic)
through :func:`from_holistic_array`.

**Label-free canonical frame.** The two domains differ in mirroring: in FSboard's landmarks the pose's "right" shoulder
(12) lies to the image right of its "left" shoulder (11) on every frame checked (a selfie-mirrored convention), while
an unmirrored render puts it to the left. Hand and pose side labels are therefore not trusted. Instead:

1. **Dominant hand** (the spelling hand), by :func:`dominant_slot`: the slot detected on clearly more frames (share
   difference > :data:`PRESENCE_MARGIN`); otherwise the slot whose median wrist is higher in the image (the spelling
   hand is raised; a resting hand hangs lower).
2. **Dominant arm**: the pose chain (11-13-15 or 12-14-16) whose wrist lies nearer the dominant hand's wrist (median
   image distance over frames where both exist).
3. **Mirror**: x is reflected (x -> -x about the shoulder midpoint) when the dominant arm's shoulder lies to the image
   right of the other shoulder. After this every clip looks like a right-handed signer filmed unmirrored (the spelling
   hand on the image left), whatever the source's mirroring or the signer's handedness. A reflection keeps z.

**Units.** Coordinates are first made pixel-proportional (x * width, y * height, z * width) so portrait phone video
and square renders share one metric, then centred on the median shoulder midpoint and divided by the median shoulder
width (both over the clip).

**2D by default.** Measured on two FSboard shards (1,353 clips) against the avatar renders, in the canonical frame:
the image-plane layout agrees (fingers up, the thumb lies toward the body midline in every FSboard clip and every
render: a right hand seen palm-forward), but the hand's intrinsic 3D chirality (palm normal from the index and pinky
MCPs, dotted with the fingertips' offset from the MCPs on flexed frames) is the opposite in every FSboard clip checked
(182 of 182) to every render (BOB, ZOE, JAZZ and all 26 stills). An x-mirror cannot give a left-chirality hand on the
image left of real video, so the two pipelines' hand ``z`` signs differ (FSboard's Holistic build against legacy
Holistic 0.10.14). The features therefore use x and y only (``use_z=False``). ``use_z=True`` needs the per-source sign
(:data:`HAND_Z_SIGN`) and is not the declared instrument.

**Per frame** (:func:`feature_dim`: 97 in 2D, 145 with z):

- hand shape, 21 x d: the dominant hand's points minus its wrist, divided by the clip's hand scale (median distance
  wrist -> middle-finger MCP, points 0 -> 9, in the plane used);
- wrist, d: the dominant hand's wrist in the body frame;
- arm, 4 x d: dominant shoulder, elbow, wrist and the other shoulder (pose points) in the body frame;
- present, 1: 1 when the dominant hand was detected;
- velocity, 22 x d: first differences of hand shape and wrist (0 where either frame lacks the hand).

Missing values are 0 (with ``present`` = 0). Every clip is resampled to :data:`TARGET_FPS` first
(:func:`resample_landmarks`, on the clip's own timestamps when they strictly increase), so 24 fps renders and 30 fps
phone video share one clock.
"""
from __future__ import annotations

import numpy as np

TARGET_FPS = 30.0
PRESENCE_MARGIN = 0.2
# VOID (reports/fingerspelling_instrument_rule_erratum.md): measured on FSboard's defective released layout; never use.
HAND_Z_SIGN = {"fsboard": -1.0, "legacy-holistic-0.10.14": 1.0}
POSE_CHAINS = ((11, 13, 15), (12, 14, 16))   # (shoulder, elbow, wrist): MediaPipe's "left" and "right" chains
HAND_SCALE_POINT = 9


def feature_dim(use_z: bool = False) -> int:
    d = 3 if use_z else 2
    return 21 * d + d + 4 * d + 1 + 21 * d + d


def feature_slices(use_z: bool = False) -> dict:
    d = 3 if use_z else 2
    edges = dict(hand=21 * d, wrist=d, arm=4 * d, present=1, hand_velocity=21 * d, wrist_velocity=d)
    out, start = {}, 0
    for name, size in edges.items():
        out[name] = slice(start, start + size)
        start += size
    return out


FEATURE_DIM = feature_dim(False)
# legacy Holistic array layout (scripts/legacy_holistic_arrays.py): face 0..477, pose 478..510, left 511..531, right 532..552
HOLISTIC_POSE = slice(478, 511)
HOLISTIC_LEFT = slice(511, 532)
HOLISTIC_RIGHT = slice(532, 553)


def present(hand: np.ndarray) -> np.ndarray:
    """(T,) True where the hand slot holds a detection (every coordinate finite)."""
    return np.isfinite(hand).all(axis=(1, 2))


TIME_SPAN_TOLERANCE = 0.25


def usable_times(times, frames: int, fps: float | None = None) -> np.ndarray | None:
    """``times`` (seconds) as float64 when it has one entry per frame, strictly increases and (with ``fps``) spans
    within 25% of ``(frames - 1) / fps``; else None (the nominal rate is used instead)."""
    if times is None:
        return None
    times = np.asarray(times, dtype=np.float64)
    if len(times) != frames or frames < 2 or not np.all(np.diff(times) > 0):
        return None
    if fps:
        nominal = (frames - 1) / fps
        if abs((times[-1] - times[0]) - nominal) > TIME_SPAN_TOLERANCE * nominal:
            return None
    return times


def resample_landmarks(arr: np.ndarray, src_fps: float, dst_fps: float = TARGET_FPS, stretch: float = 1.0,
                       times=None) -> np.ndarray:
    """(T', P, 3) at ``dst_fps``, covering the same span; ``stretch`` > 1 slows the clip down (more frames).

    With ``times`` (seconds per source frame, strictly increasing) the output samples the clip's own clock, so a
    variable-frame-rate clip is resampled correctly; otherwise frames are taken as ``1 / src_fps`` apart. Linear
    interpolation between neighbouring source frames when both are present, else the nearer frame (which may be NaN:
    a gap stays a gap)."""
    arr = np.asarray(arr, dtype=np.float32)
    t = len(arr)
    if t == 0:
        return arr.copy()
    if src_fps <= 0 or dst_fps <= 0 or stretch <= 0:
        raise ValueError("frame rates and stretch must be positive")
    clock = usable_times(times, t, src_fps)
    if clock is None:
        clock = np.arange(t) / src_fps
    duration = (clock[-1] - clock[0]) * stretch
    n = int(round(duration * dst_fps)) + 1
    target = clock[0] + np.arange(n) / dst_fps / stretch       # source-clock times of the output frames
    u = np.interp(target, clock, np.arange(t, dtype=np.float64)) if t > 1 else np.zeros(n)
    u = np.clip(u, 0, t - 1)
    i0 = np.floor(u).astype(int)
    i1 = np.minimum(i0 + 1, t - 1)
    w = (u - i0)[:, None, None].astype(np.float32)
    a, b = arr[i0], arr[i1]
    both = np.isfinite(a).all(axis=(1, 2)) & np.isfinite(b).all(axis=(1, 2))
    nearest = np.where((u - i0) < 0.5, i0, i1)
    out = arr[nearest].copy()
    out[both] = ((1 - w) * a + w * b)[both]
    return out


def dominant_slot(left: np.ndarray, right: np.ndarray) -> str:
    """``"left"`` or ``"right"``: the hand slot holding the spelling hand (see the module docstring)."""
    pl, pr = present(left), present(right)
    sl, sr = pl.mean() if len(pl) else 0., pr.mean() if len(pr) else 0.
    if abs(sl - sr) > PRESENCE_MARGIN or not (pl.any() and pr.any()):
        return "left" if sl > sr else "right"
    yl, yr = np.median(left[pl, 0, 1]), np.median(right[pr, 0, 1])
    return "left" if yl < yr else "right"


def _pixels(arr: np.ndarray, width: float, height: float) -> np.ndarray:
    out = np.array(arr, dtype=np.float64)
    out[..., 0] *= width
    out[..., 1] *= height
    out[..., 2] *= width
    return out


def canonical(pose: np.ndarray, left: np.ndarray, right: np.ndarray, width: float, height: float,
              use_z: bool = False, z_sign: float = 1.0) -> dict:
    """The canonical (mirrored-if-needed, body-normalised) landmarks: ``hand`` (T, 21, 3), ``arm`` (T, 4, 3),
    ``present`` (T,), and the decisions taken (``slot``, ``chain``, ``mirrored``, ``shoulder_width``, ``hand_scale``)."""
    pose = _pixels(pose[:, :25], width, height)
    slot = dominant_slot(left, right)
    hand = _pixels(left if slot == "left" else right, width, height)
    hand[..., 2] *= z_sign
    has = present(hand)
    # the dominant arm: the chain whose wrist is nearer the hand's wrist
    dist = []
    for chain in POSE_CHAINS:
        w = pose[:, chain[2], :2]
        ok = has & np.isfinite(w).all(axis=1)
        dist.append(np.median(np.linalg.norm(w[ok] - hand[ok, 0, :2], axis=1)) if ok.any() else np.inf)
    if np.isfinite(dist).any():
        k = int(np.argmin(dist))
    else:
        k = 0 if slot == "left" else 1
    dom, other = POSE_CHAINS[k], POSE_CHAINS[1 - k]
    sh_dom, sh_other = pose[:, dom[0]], pose[:, other[0]]
    ok = np.isfinite(sh_dom).all(axis=1) & np.isfinite(sh_other).all(axis=1)
    if ok.any():
        centre = np.median((sh_dom[ok] + sh_other[ok]) / 2, axis=0)
        width_s = float(np.median(np.linalg.norm(sh_dom[ok, :2] - sh_other[ok, :2], axis=1)))
        mirrored = bool(np.median(sh_dom[ok, 0] - sh_other[ok, 0]) > 0)
    else:                                         # no shoulders: centre on the hand, unit scale from the image width
        centre = np.nanmedian(hand[:, 0], axis=0) if has.any() else np.zeros(3)
        width_s = 0.25 * width
        mirrored = False
    width_s = max(width_s, 1e-6)
    reflect = np.array([-1. if mirrored else 1., 1., 1.])

    def body(points):
        return (points - centre) / width_s * reflect

    arm = body(np.stack([pose[:, dom[0]], pose[:, dom[1]], pose[:, dom[2]], pose[:, other[0]]], axis=1))
    local = (hand - hand[:, :1]) * reflect
    d = 3 if use_z else 2
    scale = np.linalg.norm(local[has, HAND_SCALE_POINT, :d], axis=1)
    hand_scale = float(np.median(scale)) if len(scale) else 1.
    hand_scale = max(hand_scale, 1e-6)
    return dict(hand=local / hand_scale, wrist=body(hand[:, 0]), arm=arm, present=has, slot=slot, chain=k,
                mirrored=mirrored, shoulder_width=width_s, hand_scale=hand_scale)


def features(pose, left, right, width: float, height: float, fps: float, stretch: float = 1.0, use_z: bool = False,
             z_sign: float = 1.0, times=None) -> tuple[np.ndarray, dict]:
    """(T', feature_dim(use_z)) float32 at TARGET_FPS, and the canonicalisation's decisions. ``times``: the source
    frames' times in seconds (used when strictly increasing)."""
    pose = resample_landmarks(pose[:, :25], fps, stretch=stretch, times=times)
    left = resample_landmarks(left, fps, stretch=stretch, times=times)
    right = resample_landmarks(right, fps, stretch=stretch, times=times)
    c = canonical(pose, left, right, width, height, use_z=use_z, z_sign=z_sign)
    d = 3 if use_z else 2
    t = len(pose)
    has = c["present"]
    hand = np.where(has[:, None, None], c["hand"][..., :d], 0.).reshape(t, 21 * d)
    wrist = np.where(has[:, None], c["wrist"][:, :d], 0.)
    arm = np.nan_to_num(c["arm"][..., :d], nan=0.).reshape(t, 4 * d)
    both = np.zeros(t, dtype=bool)
    both[1:] = has[1:] & has[:-1]
    dh = np.zeros_like(hand)
    dw = np.zeros_like(wrist)
    dh[1:] = hand[1:] - hand[:-1]
    dw[1:] = wrist[1:] - wrist[:-1]
    dh[~both] = 0.
    dw[~both] = 0.
    out = np.concatenate([hand, wrist, arm, has[:, None].astype(np.float64), dh, dw], axis=1).astype(np.float32)
    assert out.shape[1] == feature_dim(use_z)
    info = {k: c[k] for k in ("slot", "chain", "mirrored", "shoulder_width", "hand_scale")}
    info["present_share"] = float(has.mean()) if t else 0.
    return out, info


def chirality(hand: np.ndarray, threshold: float = 0.3) -> float | None:
    """Share of strongly flexed frames whose 3D palmar sign is positive (a right hand in legacy Holistic 0.10.14's
    convention; the module docstring), from a canonical local hand (T, 21, 3); None with fewer than 5 such frames."""
    h = np.asarray(hand, dtype=np.float64)
    h = h[np.isfinite(h).all(axis=(1, 2))]
    if not len(h):
        return None
    n = np.cross(h[:, 5] - h[:, 0], h[:, 17] - h[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    m = np.sum(n * (h[:, [8, 12, 16, 20]].mean(1) - h[:, [5, 9, 13, 17]].mean(1)), axis=1)
    strong = np.abs(m) > threshold
    return float(np.mean(m[strong] > 0)) if strong.sum() >= 5 else None


def thumb_midline_share(hand: np.ndarray) -> float | None:
    """Share of fingers-up frames whose thumb tip lies toward the body midline of its pinky MCP (image x larger in the
    canonical frame): a 2D, z-free side check (1.0 for a right hand seen palm-forward); None without such frames."""
    h = np.asarray(hand, dtype=np.float64)
    h = h[np.isfinite(h).all(axis=(1, 2))]
    up = h[:, HAND_SCALE_POINT, 1] < -0.5
    return float(np.mean(h[up, 4, 0] - h[up, 17, 0] > 0)) if up.any() else None


def from_holistic_array(holistic: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(pose (T, 25, 3), left, right)`` from a legacy Holistic array (T, 553, 3); NaN where not detected."""
    h = np.asarray(holistic, dtype=np.float32)
    if h.ndim != 3 or h.shape[1:] != (553, 3):
        raise ValueError(f"expected (T, 553, 3), got {h.shape}")
    pose = h[:, HOLISTIC_POSE][:, :25]
    left, right = h[:, HOLISTIC_LEFT], h[:, HOLISTIC_RIGHT]
    # a part is either wholly detected or wholly NaN in a frame; a partly NaN part is treated as missing
    for part in (left, right):
        part[~present(part)] = np.nan
    return pose.copy(), left.copy(), right.copy()


def mirror_inputs(pose: np.ndarray, left: np.ndarray, right: np.ndarray):
    """The landmarks of the horizontally flipped image (x -> 1 - x; MediaPipe's side labels swapped): a test aid and
    the mirror control (features must be invariant to it)."""
    order = np.arange(pose.shape[1])
    pairs = ((1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18), (19, 20), (21, 22),
             (23, 24))
    for a, b in pairs:
        if b < len(order):
            order[a], order[b] = b, a
    p = pose[:, order].copy()
    p[..., 0] = 1. - p[..., 0]
    nl, nr = right.copy(), left.copy()
    nl[..., 0] = 1. - nl[..., 0]
    nr[..., 0] = 1. - nr[..., 0]
    return p, nl, nr


# ---- v2 features (DRAFT, not declared; reports/fingerspelling_l1_v2_diagnosis.md section 5) --------------------------
#
# v1's features were built on FSboard's released landmarks, whose x/y/z lists are overlapping windows of one
# interleaved row (fsboard.py, "the released-layout defect"): its "shoulders", "arm" and "hand scale" were mixtures of
# face and thumb values, and its chirality and mirroring findings are void. v2:
#
# - reads only landmarks in the true layout (FSboard releases are refused unless recovered to their surviving joints);
# - uses the face, not the arm, as the body reference: nose (pose 0) and ear-to-ear width (pose 7-8, eyes 3-6 as a
#   fallback). These survive in every source (phone close-ups crop the arms; the release keeps pose points 0-8 only);
# - mirrors so the spelling hand's median wrist is on the image left of the nose (a right-handed signer seen
#   unmirrored), label-free;
# - has NO arm features (G3a: a letter must come from the hand) and zeroes every feature on frames without the hand;
# - centres the hand on its joints' centroid and scales it by the clip's median centroid size (both decided after the
#   parity diagnosis: a wrist-point error no longer spreads to every joint);
# - takes a joint subset ``joints`` (21 normally; 7 for the recovered-release fallback, applied to every source alike).

V2_SCALE_POINT = 5
V2_WRIST_CLIP = 4.0


def feature_dim_v2(joints: int = 21) -> int:
    return 2 * joints + 2 + 1 + 2 * joints + 2


def feature_slices_v2(joints: int = 21) -> dict:
    edges = dict(hand=2 * joints, wrist=2, present=1, hand_velocity=2 * joints, wrist_velocity=2)
    out, start = {}, 0
    for name, size in edges.items():
        out[name] = slice(start, start + size)
        start += size
    return out


def face_reference(pose_px: np.ndarray) -> tuple[np.ndarray | None, float | None]:
    """(nose median (3,), face width) in pixels from pose points 0-8: ear-to-ear (7-8), else outer eyes (3-6) x 1.6."""
    nose = pose_px[:, 0]
    ok = np.isfinite(nose).all(axis=1)
    if not ok.any():
        return None, None
    centre = np.median(nose[ok], axis=0)
    for a, b, k in ((7, 8, 1.0), (3, 6, 1.6)):
        d = np.linalg.norm(pose_px[:, a, :2] - pose_px[:, b, :2], axis=1)
        d = d[np.isfinite(d)]
        if len(d) and np.median(d) > 1e-6:
            return centre, float(np.median(d) * k)
    return centre, None


ARTICULATION_RATIO = 1.5


def articulation(hand: np.ndarray, joints: int = 21) -> float:
    """Median frame-to-frame change of a hand's wrist-relative shape, in its own hand units (wrist -> index MCP):
    fingerspelling changes handshape every ~0.1-0.2 s, a resting or lexically held hand much less. 0 without two
    consecutive detected frames."""
    h = np.asarray(hand, dtype=np.float64)[:, :joints, :2]
    has = np.isfinite(h).all(axis=(1, 2))
    if has.sum() < 2:
        return 0.
    local = h - h[:, :1]
    size = np.median(np.linalg.norm(local[has, V2_SCALE_POINT], axis=1)) if joints > V2_SCALE_POINT else 1.
    run = has[1:] & has[:-1]
    if not run.any() or size <= 1e-9:
        return 0.
    d = np.linalg.norm(local[1:] - local[:-1], axis=-1).mean(-1)[run] / size
    return float(np.median(d))


ARTICULATION_MIN_PRESENCE = 0.1


def dominant_slot_v2(left: np.ndarray, right: np.ndarray, joints: int = 21) -> str:
    """v2's spelling-hand slot, **articulation first**: when both slots hold the hand on at least
    :data:`ARTICULATION_MIN_PRESENCE` of frames (G5: both hands on 94%), the hand that articulates clearly more
    (:data:`ARTICULATION_RATIO`) is the spelling hand, whatever their detection rates (a still resting hand is often
    detected *more* steadily than a moving spelling hand); else the slot detected clearly more (as v1); else the higher
    wrist (as v1)."""
    left, right = np.asarray(left)[:, :joints], np.asarray(right)[:, :joints]
    pl, pr = present(left), present(right)
    sl, sr = pl.mean() if len(pl) else 0., pr.mean() if len(pr) else 0.
    if min(sl, sr) >= ARTICULATION_MIN_PRESENCE:
        al, ar = articulation(left, joints), articulation(right, joints)
        if max(al, ar) > ARTICULATION_RATIO * max(min(al, ar), 1e-9):
            return "left" if al > ar else "right"
    if abs(sl - sr) > PRESENCE_MARGIN or not (pl.any() and pr.any()):
        return "left" if sl > sr else "right"
    yl, yr = np.median(left[pl, 0, 1]), np.median(right[pr, 0, 1])
    return "left" if yl < yr else "right"


def relaxed_rest_hand(size: float, mirrored: bool = False) -> np.ndarray:
    """(21, 3) joint offsets from the wrist of an AUTHORED relaxed hand at rest (the G3f control): hanging down by the
    side, palm toward the body, the four fingers loosely curled (~25 degrees at each joint, slightly spread) and the
    thumb relaxed alongside the index. It is not a manual-alphabet handshape. ``size``: wrist -> middle-MCP length in
    the target units; ``mirrored`` flips x for the other hand."""
    out = np.zeros((21, 3), dtype=np.float32)
    # MCP bases across the palm (x), the palm hanging down (+y in image coordinates)
    bases = {1: (0.30, 0.25), 5: (0.22, 0.95), 9: (0.0, 1.0), 13: (-0.18, 0.95), 17: (-0.34, 0.85)}
    lengths = {1: (0.35, 0.30, 0.25), 5: (0.40, 0.25, 0.20), 9: (0.45, 0.28, 0.20), 13: (0.42, 0.26, 0.19),
               17: (0.33, 0.20, 0.17)}
    spread = {1: 0.55, 5: 0.12, 9: 0.0, 13: -0.10, 17: -0.22}
    curl = np.radians(25.)
    for base, (bx, by) in bases.items():
        p = np.array([bx, by])
        ang = spread[base]                              # angle from straight down
        if base == 1:
            p = np.array([0.18, 0.15])
        out[base, :2] = p if base != 1 else p
        for k, seg in enumerate(lengths[base]):
            ang_k = ang + (curl * (k + 1) if base != 1 else 0.15 * (k + 1))
            p = p + seg * np.array([np.sin(ang_k) * (1 if base != 1 else 1), np.cos(ang_k)])
            out[base + k + 1, :2] = p
    out[:, :2] *= size
    if mirrored:
        out[:, 0] *= -1
    return out


def second_hand_distractor(pose, left, right, rng, drop: float = 0.6) -> tuple[np.ndarray, np.ndarray]:
    """Augmentation and control (v2): when one slot is (nearly) empty, fill it with a non-spelling hand like G5's
    (both hands in view on 94% of frames): the spelling hand's median shape, mirrored about the nose, lowered by
    ``drop`` x the nose-to-wrist height and held almost still (small drift). Returns (left, right); unchanged when both
    slots are already used or there is no nose."""
    left, right = np.array(left, dtype=np.float32), np.array(right, dtype=np.float32)
    pl, pr = present(left), present(right)
    if pl.mean() > 0.1 and pr.mean() > 0.1:
        return left, right
    spell, empty_is_left = (right, True) if pr.sum() >= pl.sum() else (left, False)
    has = present(spell)
    nose = np.asarray(pose, dtype=np.float32)[:, 0, :2]
    okn = np.isfinite(nose).all(axis=1)
    if not has.any() or not okn.any():
        return left, right
    n = np.median(nose[okn], axis=0)
    shape = np.median(spell[has], axis=0)                       # (21, 3)
    shape[:, 0] = 2 * n[0] - shape[:, 0]                        # mirror about the nose's x
    lower = drop * max(float(shape[0, 1] - n[1]), 0.05)
    shape[:, 1] += lower
    t = len(spell)
    drift = np.cumsum(rng.normal(0, 0.0015, size=(t, 1, 2)), axis=0).astype(np.float32)
    other = np.repeat(shape[None], t, axis=0)
    other[..., :2] += drift
    other[~has] = np.nan               # detected exactly when the spelling hand is: presence never decides the slot
    if empty_is_left:
        left = other
    else:
        right = other
    return left, right


def canonical_v2(pose, left, right, width: float, height: float, joints: int = 21) -> dict:
    """Face-referenced canonical frame of the spelling hand (see the block comment): ``hand`` (T, joints, 2) in hand
    units, ``wrist`` (T, 2) in face widths from the nose, ``present`` (T,), and the decisions taken."""
    pose = _pixels(np.asarray(pose)[:, :9], width, height)
    slot = dominant_slot_v2(left, right, joints)
    hand = _pixels(np.asarray(left if slot == "left" else right)[:, :joints], width, height)[..., :2]
    has = np.isfinite(hand).all(axis=(1, 2))
    centre, face = face_reference(pose)
    wrist_med = np.median(hand[has, 0], axis=0) if has.any() else None
    if centre is not None and wrist_med is not None:
        mirrored = bool(wrist_med[0] > centre[0])
    else:
        mirrored = False
    if face is None:                                   # no face: half the image width as the unit, centre on the hand
        face = 0.5 * width
        centre = np.array([*(wrist_med if wrist_med is not None else (width / 2, height / 2)), 0.])
    reflect = np.array([-1. if mirrored else 1., 1.])
    # hand shape CENTRED ON THE JOINT CENTROID (translation only; the coordinator's decision after the parity
    # diagnosis): a wrist-point error no longer spreads to every joint. In-plane rotation is kept (H/U, P/K, G/Q).
    local = (hand - hand.mean(axis=1, keepdims=True)) * reflect
    # unit: the clip's median CENTROID SIZE (RMS distance of the joints from their centroid). It uses every joint, so a
    # single point's error (the wrist's, in particular) barely moves it; translation- and rotation-invariant.
    scale = np.sqrt(np.mean(np.sum(local[has] ** 2, axis=-1), axis=-1)) if has.any() else np.zeros(0)
    hand_scale = max(float(np.median(scale)), 1e-6) if len(scale) else 1.
    wrist = np.clip((hand[:, 0] - centre[:2]) / face * reflect, -V2_WRIST_CLIP, V2_WRIST_CLIP)
    return dict(hand=local / hand_scale, wrist=wrist, present=has, slot=slot, mirrored=mirrored, face_width=face,
                hand_scale=hand_scale)


LOWPASS_MAX_GAP = 2       # frames: a gap of <= 2 missing frames is bridged for filtering only (it stays missing)


def gaussian_sigma_frames(cutoff_hz: float, fps: float = TARGET_FPS) -> float:
    """sigma (frames) of the Gaussian whose response is -3 dB (1/sqrt 2) at ``cutoff_hz``:
    exp(-2 pi^2 sigma^2 f^2) = 1/sqrt 2  ->  sigma = sqrt(ln 2) / (2 pi f) seconds."""
    return float(np.sqrt(np.log(2.)) / (2 * np.pi * cutoff_hz) * fps)


def lowpass(values: np.ndarray, present: np.ndarray, cutoff_hz: float | None, max_gap: int = LOWPASS_MAX_GAP,
            fps: float = TARGET_FPS) -> np.ndarray:
    """Zero-phase Gaussian low-pass of (T, D) ``values`` along time, inside runs of present frames. Gaps of at most
    ``max_gap`` frames inside a run are bridged by linear interpolation **for the filter's input only**; longer gaps
    split runs (nothing is carried across them). Missing frames stay missing (their rows are returned unchanged). At
    run edges the kernel is renormalised over the frames it covers. ``cutoff_hz`` None: identity."""
    v = np.array(values, dtype=np.float64)
    if cutoff_hz is None or not present.any():
        return v
    sigma = gaussian_sigma_frames(cutoff_hz, fps)
    radius = max(1, int(np.ceil(3 * sigma)))
    k = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    idx = np.flatnonzero(present)
    runs, start = [], idx[0]
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a - 1 > max_gap:
            runs.append((start, a))
            start = b
    runs.append((start, idx[-1]))
    out = v.copy()
    for lo, hi in runs:
        seg_idx = np.arange(lo, hi + 1)
        known = present[lo:hi + 1]
        seg = np.empty((len(seg_idx), v.shape[1]))
        for d in range(v.shape[1]):
            seg[:, d] = np.interp(seg_idx, seg_idx[known], v[lo:hi + 1][known, d])
        num = np.zeros_like(seg)
        den = np.zeros(len(seg))
        for off, w in zip(range(-radius, radius + 1), k):
            src = np.arange(len(seg)) + off
            ok = (src >= 0) & (src < len(seg))
            num[ok] += w * seg[src[ok]]
            den[ok] += w
        filt = num / den[:, None]
        out[lo:hi + 1][known] = filt[known]
    return out


def features_v2(pose, left, right, width: float, height: float, fps: float, stretch: float = 1.0, times=None,
                joints: int = 21, lowpass_hz: float | None = None) -> tuple[np.ndarray, dict]:
    """(T', feature_dim_v2(joints)) float32 at TARGET_FPS: hand shape, face-relative wrist, present, velocities; every
    feature is 0 on frames without the spelling hand (so a clip with no hand is a constant input). Refuses FSboard's
    released layout (every reader of v2 features is covered; recover it first with ``fsboard.recover_released``)."""
    from signtranslator.data_engineering.fsboard import require_true_layout
    for a, what in ((pose, "pose"), (left, "left hand"), (right, "right hand")):
        require_true_layout(a, f"features_v2 {what}")
    pose = resample_landmarks(np.asarray(pose)[:, :25], fps, stretch=stretch, times=times)
    left = resample_landmarks(left, fps, stretch=stretch, times=times)
    right = resample_landmarks(right, fps, stretch=stretch, times=times)
    c = canonical_v2(pose, left, right, width, height, joints)
    t = len(pose)
    has = c["present"]
    hand = np.where(has[:, None, None], np.nan_to_num(c["hand"]), 0.).reshape(t, 2 * joints)
    wrist = np.where(has[:, None], np.nan_to_num(c["wrist"]), 0.)
    if lowpass_hz is not None and t:       # the one fixed temporal low-pass, identical for every v2 reader
        hand = np.where(has[:, None], lowpass(hand, has, lowpass_hz), 0.)
        wrist = np.where(has[:, None], lowpass(wrist, has, lowpass_hz), 0.)
    both = np.zeros(t, dtype=bool)
    both[1:] = has[1:] & has[:-1]
    dh, dw = np.zeros_like(hand), np.zeros_like(wrist)
    dh[1:], dw[1:] = hand[1:] - hand[:-1], wrist[1:] - wrist[:-1]
    dh[~both], dw[~both] = 0., 0.
    out = np.concatenate([hand, wrist, has[:, None].astype(np.float64), dh, dw], axis=1).astype(np.float32)
    assert out.shape[1] == feature_dim_v2(joints)
    info = {k: c[k] for k in ("slot", "mirrored", "face_width", "hand_scale")}
    info["present_share"] = float(has.mean()) if t else 0.
    return out, info


def hand_noise(hand: np.ndarray, sd_hand_units: float, rng, scale_point: int = V2_SCALE_POINT) -> np.ndarray:
    """Gaussian noise on every hand joint's x, y, in units of the clip's hand size (wrist -> index MCP): emulates a
    lower-resolution extraction (G5's hands are ~80 px against FSboard's ~500 px). NaN frames stay NaN."""
    h = np.array(hand, dtype=np.float32)
    has = np.isfinite(h).all(axis=(1, 2))
    if not has.any() or sd_hand_units <= 0:
        return h
    size = float(np.median(np.linalg.norm(h[has, scale_point, :2] - h[has, 0, :2], axis=1)))
    h[has, :, :2] += rng.normal(0, sd_hand_units * size, size=h[has, :, :2].shape).astype(np.float32)
    return h


__all__ = ["TARGET_FPS", "FEATURE_DIM", "feature_dim", "feature_slices", "HAND_Z_SIGN", "features", "chirality",
           "thumb_midline_share", "canonical", "dominant_slot", "resample_landmarks",
           "from_holistic_array", "mirror_inputs", "present", "feature_dim_v2", "feature_slices_v2",
           "canonical_v2", "features_v2", "face_reference", "hand_noise", "articulation", "dominant_slot_v2",
           "second_hand_distractor", "lowpass", "gaussian_sigma_frames", "relaxed_rest_hand"]
