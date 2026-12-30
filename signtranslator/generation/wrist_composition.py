"""Composition-step changes aimed at the wrist release bar (research, opt-in; nothing in RC0 or any declared read calls this).

RC0's wrists run above the real-signer span. The reading is a mean of per-step wrist speeds, so at a fixed clip length it equals the
2D wrist path divided by the clip's duration: only **less path** or **more time** lowers it. Re-timing frames inside a sentence of
fixed length (minimum-jerk or learned joins, re-allocating frames between cores and joins) moves speed around but not the mean
(``reports/w5_wrist_split.md`` section 5; ``reports/transitions_learned_inbetweening.md`` section 5).

Three changes, each a pure function of the composition's parts, plan and rendered state:

- **Weak-hand hold** (``weak_hand_hold``): in a run of consecutive one-handed signs, the non-dominant (left) arm, wrist and fingers
  are held still at one pose (the pose the left arm had at the end of the preceding two-handed sign, else at the start of the
  following one, else the run's medoid pose), and the joins around and inside the run re-bridge the left side between the held
  pose and its neighbours. Signers do this (weak-hand holds and perseveration; Kimmelman, Sáfár & Crasborn 2016). Only the left arm
  chain (``LeftUpperArm``, ``LeftForearm``, ``LeftHand``) and the ``left_hand`` finger channel change, and only on the frames of
  one-handed runs and the joins that touch them. The dominant hand, face, body and timing are untouched.
- **Travel trim** (``travel_trim_window``): of each word core's 0.1 s margins, drop the frames from which either wrist still has
  more than ``tau`` shoulder widths to travel to the annotated sign's first frame (lead margin) or has already travelled more than
  ``tau`` from its last frame (trail margin): the clip's approach from and return to rest, which continuous signing skips (Sign
  Stitching, arXiv 2405.07663, cuts the same movement by wrist travel). Margin frames near the sign's own pose are kept. The plan
  (frames per core and join) is unchanged, so the sentence keeps its length and its cores are squeezed less.
- **Phrase-final lengthening** (``final_lengthening``): the sentence's last sign is given ``factor`` times its planned core frames,
  resampled slower (no frame is invented; the path is the same, the time longer), as continuous signers lengthen the final sign of
  a phrase (ASLLRP train: final signs keep a median 0.583 of their sign-fitted span against 0.349 for medial ones,
  ``reports/timing_floor_cap_rule.md`` section 1.1, so 0.583 / 0.349 = 1.67).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

FPS = 24.
LEFT_ARM = ("LeftUpperArm", "LeftForearm", "LeftHand")
LEFT_FINGERS = "left_hand"
#: ASLLRP train, final / medial median continuous duration over sign-fitted span (timing_floor_cap_rule.md, section 1.1)
FINAL_LENGTHENING = round(0.583 / 0.349, 3)
WRISTS = (4, 5)                       # keypoints2d.from_state: 4 left wrist, 5 right wrist


# ---- shared helpers ---------------------------------------------------------------------------------------------------------------

def core_spans(plan: dict) -> list[tuple[int, int]]:
    """[(first frame, last frame)] of each core in the rendered plan (an empty core gives (s, s - 1))."""
    out, t = [], int(plan.get("lead") or 0)
    for k, c in enumerate(plan["cores"]):
        out.append((t, t + int(c) - 1))
        t += int(c)
        if k < len(plan["gaps"]):
            t += int(plan["gaps"][k])
    return out


def one_handed_runs(one_handed) -> list[tuple[int, int]]:
    """[(first sign, last sign)] of each maximal run of consecutive signs flagged one-handed."""
    runs, k, n = [], 0, len(one_handed)
    while k < n:
        if not one_handed[k]:
            k += 1
            continue
        j = k
        while j + 1 < n and one_handed[j + 1]:
            j += 1
        runs.append((k, j))
        k = j + 1
    return runs


def _blend(kind: str, a: np.ndarray, b: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    from .compositional import blend_values
    return blend_values(kind, a, b, alpha)


# ---- weak-hand hold ---------------------------------------------------------------------------------------------------------------

def _left_columns(state) -> list[int]:
    labels = list(state.channels["body"].labels)
    return [labels.index(j) for j in LEFT_ARM]


def _medoid(values: np.ndarray) -> int:
    """Index of the frame of (T, ...) values with the least summed squared distance to the others."""
    x = values.reshape(len(values), -1).astype(np.float64)
    d = ((x[:, None, :] - x[None, :, :]) ** 2).sum(-1).sum(1)
    return int(np.argmin(d))


HOLD_SOURCES = ("perseverate", "medoid")


def _tracked_frame(tracked: np.ndarray, frames) -> int | None:
    """The first frame of ``frames`` whose held channels are all tracked, or None."""
    return next((int(t) for t in frames if tracked[t]), None)


def weak_hand_hold(state, plan: dict, one_handed, *, fingers: bool = True, source: str = "perseverate", strength: float = 1.):
    """``state`` (rendered from ``plan``) with the left arm chain (and, with ``fingers``, the left fingers) held still over every
    run of one-handed signs, and the joins touching a run re-bridged on those channels (module docstring). Signs flagged
    two-handed, and every other channel, are returned unchanged. Validity is unchanged (a held frame is valid where the
    original frame was).

    ``source``: the held pose. ``perseverate`` (default): the preceding two-handed sign's last frame, else the following one's
    first frame, else the run's medoid; ``medoid``: always the run's own medoid frame (the pose the generated one-handed signs
    keep the left arm nearest to). ``strength`` in (0, 1]: each frame of a run is blended toward the held pose by this weight
    on each channel's manifold (1: held still; 0.5: about half the left arm's excursion kept)."""
    if source not in HOLD_SOURCES:
        raise ValueError(f"source must be one of {HOLD_SOURCES}")
    if not 0. < float(strength) <= 1.:
        raise ValueError("strength must be in (0, 1]")
    from ..pose.multichannel import CHANNELS
    one_handed = [bool(x) for x in one_handed]
    if len(one_handed) != len(plan["cores"]):
        raise ValueError("one flag per sign")
    runs = one_handed_runs(one_handed)
    if not runs:
        return state
    spans = core_spans(plan)
    T = len(state.timestamps)
    body = state.channels["body"]
    cols = _left_columns(state)
    work = {"body": (body.values.copy(), cols, CHANNELS["body"][0])}
    if fingers and LEFT_FINGERS in state.channels:
        c = state.channels[LEFT_FINGERS]
        work[LEFT_FINGERS] = (c.values.copy(), list(range(c.values.shape[1])), CHANNELS[LEFT_FINGERS][0])
    tracked = body.valid[:, cols].all(axis=1)
    if LEFT_FINGERS in work:
        tracked &= state.channels[LEFT_FINGERS].valid.all(axis=1)
    held = np.zeros(T, bool)
    for a, b in runs:
        s, e = spans[a][0], spans[b][1]
        if e < s:
            continue
        src = None
        if source == "perseverate" and a > 0 and spans[a - 1][1] >= spans[a - 1][0]:
            # perseveration: the preceding two-handed sign's last frame, else its last tracked frame (review N5)
            src = _tracked_frame(tracked, range(spans[a - 1][1], spans[a - 1][0] - 1, -1))
        if src is None and source == "perseverate" and b + 1 < len(spans) and spans[b + 1][1] >= spans[b + 1][0]:
            # anticipation: the following two-handed sign's first (tracked) frame
            src = _tracked_frame(tracked, range(spans[b + 1][0], spans[b + 1][1] + 1))
        if src is None:
            frames = np.concatenate([np.arange(spans[k][0], spans[k][1] + 1) for k in range(a, b + 1)])
            frames = frames[tracked[frames]]
            if not len(frames):
                continue                                             # no tracked left arm anywhere: the run is left as it is
            src = int(frames[_medoid(work["body"][0][frames][:, cols])])
        for name, (v, cc, kind) in work.items():
            pose = v[src][cc].copy()
            if strength >= 1.:
                v[s:e + 1][:, cc] = pose[None]
            else:
                m = e - s + 1
                v[s:e + 1][:, cc] = _blend(kind, v[s:e + 1][:, cc], np.repeat(pose[None], m, 0), np.full(m, float(strength)))
        held[s:e + 1] = True
    # re-bridge every join that touches a held run (and the frames between the run's own cores are already held)
    for k in range(len(spans) - 1):
        g0, g1 = spans[k][1] + 1, spans[k + 1][0] - 1
        if g1 < g0 or not (held[max(g0 - 1, 0)] or held[min(g1 + 1, T - 1)]):
            continue
        if held[g0 - 1] and held[g1 + 1]:
            continue                                                 # inside one run: already held
        n = g1 - g0 + 1
        alpha = (np.arange(n) + 1.) / (n + 1)
        for name, (v, cc, kind) in work.items():
            a_, b_ = v[g0 - 1][cc], v[g1 + 1][cc]
            v[g0:g1 + 1][:, cc] = _blend(kind, np.repeat(a_[None], n, 0), np.repeat(b_[None], n, 0), alpha)
    channels = dict(state.channels)
    for name, (v, _, _) in work.items():
        c = state.channels[name]
        channels[name] = replace(c, values=np.where(c.valid[..., None], v, 0.).astype(c.values.dtype))
    return replace(state, channels=channels)


# ---- travel trim ------------------------------------------------------------------------------------------------------------------

def clip_wrists(state) -> tuple[np.ndarray, np.ndarray]:
    """((T, 2, 2) left/right wrist positions in shoulder widths around the clip's median shoulder midpoint, (T, 2) validity), the
    wrist-speed metric's own view (``keypoints2d.from_state``; ``keypoint_statistics`` normalisation)."""
    from ..data.keypoints2d import from_state
    p, ok = from_state(state)
    p = p.astype(np.float64)
    both = ok[:, 0] & ok[:, 1]
    if not both.any():
        return np.zeros((len(p), 2, 2)), np.zeros((len(p), 2), bool)
    mid = np.median((p[both, 0] + p[both, 1]) / 2, axis=0)
    width = max(float(np.median(np.linalg.norm(p[both, 0] - p[both, 1], axis=-1))), 1e-6)
    return (p[:, list(WRISTS)] - mid) / width, ok[:, list(WRISTS)]


def travel_trim_window(wrists: np.ndarray, valid: np.ndarray, lo: int, hi: int, lo0: int, hi0: int, tau: float) -> tuple[int, int]:
    """(lo', hi') with lo <= lo' <= lo0 and hi0 <= hi' <= hi: the lead margin starts at the first frame from which every valid
    wrist is within ``tau`` of its position at ``lo0``; the trail margin ends at the last frame up to which every valid wrist is
    within ``tau`` of its position at ``hi0`` (both counted from the sign outward, so a margin is cut at its first frame beyond
    ``tau``). ``wrists``: (T, 2, 2) of the word's clip (``clip_wrists``)."""
    if not (lo <= lo0 <= hi0 <= hi):
        raise ValueError("windows must nest: lo <= lo0 <= hi0 <= hi")

    def near(t, ref):
        ok = valid[t] & valid[ref]
        return bool(np.all(np.linalg.norm(wrists[t] - wrists[ref], axis=-1)[ok] <= tau)) if ok.any() else True

    a = lo0
    while a - 1 >= lo and near(a - 1, lo0):
        a -= 1
    b = hi0
    while b + 1 <= hi and near(b + 1, hi0):
        b += 1
    return a, b


# ---- phrase-final lengthening ------------------------------------------------------------------------------------------------------

def final_lengthening(plan: dict, factor: float = FINAL_LENGTHENING) -> dict:
    """``plan`` with its last non-empty core given round(factor x its frames) frames (at least its own); the sentence grows by
    the frames added; every other core and join keeps its frames."""
    if factor < 1:
        raise ValueError("lengthening only")
    cores = [int(c) for c in plan["cores"]]
    k = max((i for i, c in enumerate(cores) if c > 0), default=None)
    if k is None:
        return dict(plan)
    new = max(cores[k], int(round(cores[k] * float(factor))))
    added = new - cores[k]
    cores[k] = new
    frames = int(plan["frames"]) + added
    body = plan.get("body_planned")
    return dict(plan, cores=cores, frames=frames, scale=round(frames / body, 4) if body else plan.get("scale"),
                final_lengthening=dict(factor=float(factor), added=added))


def final_hold(state, frames: int):
    """``state`` with its last frame held for ``frames`` more frames (a sentence-final hold: time without path)."""
    from .compositional import concatenate, take_frames
    if frames < 0:
        raise ValueError("frames must be >= 0")
    if not frames:
        return state
    tail = take_frames(state, np.full(int(frames), len(state.timestamps) - 1, dtype=int))
    return concatenate([state, tail], 0, sample_id=state.sample_id)



# ---- one implementation of the trim for every script and job (review N1, N9) -------------------------------------------------------

def nested_windows(lo: int, hi: int, lo0: int, hi0: int) -> tuple[int, int]:
    """(lo0', hi0'): the annotated window clamped into [lo, hi] so that lo <= lo0' <= hi0' <= hi. A floored or widened core (e.g. a
    ``min_seconds`` pronoun) can be widened from different starts at margin 0 and 0.1, and then need not nest (review N1)."""
    if hi < lo:
        raise ValueError("an empty core window")
    a = min(max(int(lo0), lo), hi)
    b = min(max(int(hi0), a), hi)
    return a, b


def trim_window(clip, lo: int, hi: int, lo0: int, hi0: int, tau: float, tau_trail: float | None = None) -> tuple[int, int]:
    """The travel-trimmed window of one word: ``travel_trim_window`` on the clip's own wrists, the lead margin at ``tau`` and the
    trail margin at ``tau_trail`` (default ``tau``), the annotated window clamped first (``nested_windows``)."""
    lo0, hi0 = nested_windows(lo, hi, lo0, hi0)
    w, ok = clip_wrists(clip)
    a, _ = travel_trim_window(w, ok, lo, hi, lo0, hi0, tau)
    _, b = travel_trim_window(w, ok, lo, hi, lo0, hi0, tau if tau_trail is None else tau_trail)
    return a, b


def trim_pieces(words, states: dict, segments, cores0, tau: float, tau_trail: float | None = None) -> tuple[list[dict], int]:
    """(pieces, frames cut): each word's clip (``states[word]``) cut to its travel-trimmed window. ``segments``: the base material's
    windows at margin 0.1 (``round20_lib.cached_material(...)["segments"]``, each with ``lo`` and ``hi``); ``cores0(word, clip)``: the
    sign-fitted window at margin 0 (``round15_stage2.sign_core`` with ``margin=0``). The plan is not touched: the caller renders the
    pieces with the base's plan (T* floors stay those of the margin-0.1 windows), so the length is the base's."""
    pieces, cut = [], 0
    for w, s in zip(words, segments):
        clip = states[w]
        w0 = cores0(w, clip)
        a, b = trim_window(clip, int(s["lo"]), int(s["hi"]), int(w0["lo"]), int(w0["hi"]), tau, tau_trail)
        cut += (a - int(s["lo"])) + (int(s["hi"]) - b)
        pieces.append(dict(state=clip, lo=a, hi=b))
    return pieces, cut


# ---- per-hand margin freeze --------------------------------------------------------------------------------------------------------

SIDE_ARM = {"left": ("LeftUpperArm", "LeftForearm", "LeftHand"), "right": ("RightUpperArm", "RightForearm", "RightHand")}
SIDE_FINGERS = {"left": "left_hand", "right": "right_hand"}


def frozen_margin_frames(clip, lo: int, hi: int, lo0: int, hi0: int, tau: dict) -> int:
    """How many (margin frame, side) pairs ``freeze_margin_clip`` holds for these arguments (0: it changes nothing)."""
    lo0, hi0 = nested_windows(lo, hi, lo0, hi0)
    w, ok = clip_wrists(clip)
    n = 0
    for j, side in enumerate(("left", "right")):
        t = tau.get(side)
        if t is None:
            continue
        only = ok.copy()
        only[:, 1 - j] = False
        a, b = travel_trim_window(w, only, lo, hi, lo0, hi0, t)
        n += (a - lo) + (hi - b)
    return n


def freeze_margin_clip(clip, lo: int, hi: int, lo0: int, hi0: int, tau: dict):
    """``clip`` with, per side whose ``tau[side]`` is set, that side's arm chain and fingers held at the pose of the first (lead) or
    last (trail) margin frame within ``tau[side]`` of the sign's own pose on that side alone, over the margin frames beyond it.
    The frames, the window and the other side are unchanged, so the composed timing is the base's and only that arm's approach
    and return path goes."""
    lo0, hi0 = nested_windows(lo, hi, lo0, hi0)
    w, ok = clip_wrists(clip)
    labels = list(clip.channels["body"].labels)
    out = dict(clip.channels)
    body = clip.channels["body"].values.copy()
    changed = False
    for j, side in enumerate(("left", "right")):
        t = tau.get(side)
        if t is None:
            continue
        only = ok.copy()
        only[:, 1 - j] = False
        a, b = travel_trim_window(w, only, lo, hi, lo0, hi0, t)
        cols = [labels.index(x) for x in SIDE_ARM[side]]
        fname = SIDE_FINGERS[side]
        fv = out[fname].values.copy() if fname in out else None
        for rng, src in ((range(lo, a), a), (range(b + 1, hi + 1), b)):
            for f in rng:
                body[f][cols] = body[src][cols]
                if fv is not None:
                    fv[f] = fv[src]
                changed = True
        if fv is not None:
            c = out[fname]
            out[fname] = replace(c, values=np.where(c.valid[..., None], fv, 0.).astype(c.values.dtype))
    if not changed:
        return clip
    c = clip.channels["body"]
    out["body"] = replace(c, values=np.where(c.valid[..., None], body, 0.).astype(c.values.dtype))
    return replace(clip, channels=out)


def freeze_pieces(words, states: dict, segments, cores0, tau: dict) -> list[dict]:
    """Pieces with each word's clip margin-frozen (``freeze_margin_clip``) and the base's windows (margin 0.1) unchanged."""
    out = []
    for w, s in zip(words, segments):
        clip = states[w]
        w0 = cores0(w, clip)
        out.append(dict(state=freeze_margin_clip(clip, int(s["lo"]), int(s["hi"]), int(w0["lo"]), int(w0["hi"]), tau),
                        lo=int(s["lo"]), hi=int(s["hi"])))
    return out


# ---- joins timed by distance (adds time) ---------------------------------------------------------------------------------------------

def distance_joins(plan: dict, state, v: float) -> dict:
    """``plan`` (the plan ``state`` was rendered from) with each join raised to at least ceil(d x 24 / v) - 1 frames, d the larger
    2D wrist displacement between the cores it joins (``clip_wrists`` of the rendered sentence: the metric's own view), so that no
    join's straight-line wrist speed exceeds ``v`` shoulder widths per second (Spoken2Sign, arXiv 2401.04730, and the Portuguese
    Sign Language timing, arXiv 2307.06124, tie join time to distance). Cores keep their frames; the sentence grows."""
    if v <= 0:
        raise ValueError("v must be positive")
    w, ok = clip_wrists(state)
    spans = core_spans(plan)
    gaps = [int(g) for g in plan["gaps"]]
    for k in range(len(gaps)):
        a, b = spans[k][1], spans[k + 1][0]
        if a < spans[k][0] or b > spans[k + 1][1]:
            continue
        good = ok[a] & ok[b]
        d = float(np.max(np.linalg.norm(w[b] - w[a], axis=-1)[good])) if good.any() else 0.
        gaps[k] = max(gaps[k], int(np.ceil(d * FPS / v)) - 1)
    added = sum(gaps) - sum(int(g) for g in plan["gaps"])
    return dict(plan, gaps=gaps, frames=int(plan["frames"]) + added, distance_joins=dict(v=float(v), added=added))


# ---- the state key of a composed form (review B2) -----------------------------------------------------------------------------------

def variant_key(words, groups, frames: int, variant: dict | None) -> tuple:
    """The key under which a composed state may be reused: the meaning pack read's (words, groups, frames) **and** the composition
    variant (trim, freeze, lengthening, join timing; None or {} for the base). Two forms share a state only if every part is equal;
    the meaning pack read's own key, without the variant, would serve the base's state as a trimmed arm's (same words and frames)."""
    v = tuple(sorted((k, repr(x)) for k, x in (variant or {}).items()))
    return tuple(words), tuple(groups), int(frames), v


def state_digest(state) -> str:
    """SHA-256 of a state's timestamps and every channel's values and validity: the content a reuse must match."""
    import hashlib
    h = hashlib.sha256(np.ascontiguousarray(state.timestamps, dtype=np.float64).tobytes())
    for name in sorted(state.channels):
        c = state.channels[name]
        h.update(name.encode())
        h.update(np.ascontiguousarray(c.values).tobytes())
        h.update(np.ascontiguousarray(c.valid).tobytes())
    return h.hexdigest()
