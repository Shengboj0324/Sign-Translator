"""T*: the timed vocabulary rule (V_t, ``timed_vocabulary.timed_frames``) with a sign floor and an expansion cap.

Two timing defects of RC0's V_t (issues I053, I054):

- **I053, over-expansion.** V_t keeps every official sign's plan scale (frames per unit of plan weight). When the official selection is one
  light sign (ONE weighs 0.2 s), the official form stretches it far beyond its isolated length, and V_t gives every added sign the same
  stretch: "Here's another one." goes from 25 to 129 frames. On How2Sign c02/c04 train text 3.6% of the sentences V changes are more than
  twice the official length (p99 2.94x, max 8x).
- **I054, compression.** The sentence length is predicted from the English text alone, and the sign-fitted plan divides it over the
  signs by weight; nothing stops a sign's core from being resampled far below its own length.

The rule (``star_frames``; ``reports/timing_floor_cap_rule.md`` section 1 derives both constants). With F0 the official frame count, F_Vt
the V_t frame count of the form's words, and the form's signs k with plan weights a_k and sign-fitted cores of c_k frames:

1. **Cap:** F_cap = min(F_Vt, max(F0, ceil(``CAP_RATIO`` x F0))). ``CAP_RATIO`` 1.75 is the 95th percentile (1.746) of a real
   sentence's seconds over its predicted seconds on How2Sign c02/c04 train (18,289 records): V_t may lengthen a sentence only as far as
   19 in 20 real train sentences run over their prediction.
2. **Floor:** the smallest F >= F_cap at which the sign-fitted plan (``compositional_grammar.fitted_plan``, the plan the composition
   renders) gives every sign k at least ceil(``FLOOR_FRACTION`` x c_k) core frames. ``FLOOR_FRACTION`` 0.365 is the median, over the
   9,114 ASLLRP train occurrences of a vocabulary entry, of the sign's continuous duration over the entry's sign-fitted span (its
   annotated position, ``fractions``, on its generated clip): no sign is squeezed in time beyond what a real signer's median continuous
   production of it does. The core resampling scales the whole window c_k (sign and margins) by one factor, so that factor is compared
   with the sign proper's real compression. **A single-sign form** (exactly one selected entry) is an isolated, citation-form
   utterance: its one sign is floored at ``SINGLE_FRACTION`` 1.0 of its own core (its generated citation clip's core, unsqueezed). On
   How2Sign c02/c04 train, the 666 sentences with one selected entry run a median 1.78x that core in real time (p25 0.87).

The floor only adds frames, so it never raises the density; the cap only removes frames V_t added. A form with no word is the blank: the
cap only. The rule reads the text's selections and the pinned plan model only: it is the same in every draw, so a form's blank is
duration-matched per form and sentence, never per draw.
"""
from __future__ import annotations

import math

#: The 95th percentile (1.746, rounded to two places) of real seconds / predicted seconds over How2Sign c02/c04 train records
#: (``timing_floor_cap_read.py derive``; 2026-12-25).
CAP_RATIO = 1.75
#: The median (0.3654, rounded to three places) over ASLLRP train occurrences of a vocabulary entry of continuous seconds / the entry's
#: sign-fitted span seconds (``timing_floor_cap_read.py derive``; 2026-12-25).
FLOOR_FRACTION = .365
#: A single-sign form's floor: its one sign keeps its whole citation core (``reports/timing_floor_cap_rule.md`` section 1.4).
SINGLE_FRACTION = 1.
#: The official core margin (``--core-margin 0.1``) in seconds: each core window is widened by it on both sides.
CORE_MARGIN = .1
FPS = 24
MAX_SEARCH = 100000


def clip_frames(seconds: float, fps: float = FPS) -> int:
    """The frames of an entry's generated clip at ``seconds`` (``motion_rvq.generate_rvq_motion``: round(seconds x fps), at least 1)."""
    return max(int(round(float(seconds) * fps)), 1)


def core_frames(seconds: float, fraction, margin: float = CORE_MARGIN, fps: float = FPS) -> int:
    """The frames of an entry's sign-fitted core: ``compositional.fraction_window`` on its generated clip of ``clip_frames(seconds)``
    frames, the sign's (start, end) ``fraction`` widened by ``margin`` seconds on each side, clipped to the clip, at least one frame."""
    T = clip_frames(seconds, fps)
    D = T / fps
    a, b = float(fraction[0]), float(fraction[1])
    lo = max(0, int(math.ceil((a * D - margin) * fps - 1e-9)))
    hi = min(T - 1, int(math.floor((b * D + margin) * fps + 1e-9)))
    lo = min(lo, T - 1)
    return max(hi, lo) - lo + 1


def floor_need(core: int, fraction: float = FLOOR_FRACTION) -> int:
    """The fewest frames a core of ``core`` frames may be resampled to: ceil(fraction x core), at least 1."""
    if core < 1:
        raise ValueError("a core has at least one frame")
    return max(1, math.ceil(float(fraction) * int(core) - 1e-9))


def floor_needs(cores, fraction: float = FLOOR_FRACTION, single: float = SINGLE_FRACTION) -> list[int]:
    """Each sign's floor: ``floor_need`` at ``single`` for a single-sign form, else at ``fraction``."""
    cores = [int(c) for c in cores]
    return [floor_need(c, single if len(cores) == 1 else fraction) for c in cores]


def plan_cores(weights, gap_ratio: float, frames: int) -> list[int]:
    """The core frames the sign-fitted plan gives each sign at ``frames`` frames (``compositional_grammar.fitted_plan``)."""
    from .compositional_grammar import fitted_plan
    return list(fitted_plan(list(weights), gap_ratio, frames / FPS)["cores"])


def capped_frames(frames0: int, frames_vt: int, ratio: float = CAP_RATIO) -> int:
    """V_t's frames capped at max(F0, ceil(ratio x F0)); never below F0 (V_t is never shorter than the official form)."""
    frames0, frames_vt = int(frames0), int(frames_vt)
    if frames0 < 1 or frames_vt < frames0:
        raise ValueError("V_t's frames are at least the official frames, which are positive")
    if not ratio >= 1:
        raise ValueError("the cap ratio is at least 1")
    return min(frames_vt, max(frames0, math.ceil(float(ratio) * frames0 - 1e-9)))


def floored_frames(weights, gap_ratio: float, cores, base: int, fraction: float = FLOOR_FRACTION, single: float = SINGLE_FRACTION) -> int:
    """The smallest frame count F >= ``base`` at which the sign-fitted plan gives every sign k at least its floor (``floor_needs``)
    core frames. No sign: ``base``."""
    weights, cores, base = list(weights), [int(c) for c in cores], int(base)
    if len(weights) != len(cores):
        raise ValueError("one core per weighted sign")
    if base < 1:
        raise ValueError("a form has at least one frame")
    if not weights:
        return base
    need = floor_needs(cores, fraction, single)
    for F in range(base, base + MAX_SEARCH):
        if all(c >= n for c, n in zip(plan_cores(weights, gap_ratio, F), need)):
            return F
    raise ValueError("no frame count meets the floor")


def star_frames(frames0: int, frames_vt: int, weights, gap_ratio: float, cores, *, ratio: float = CAP_RATIO,
                fraction: float = FLOOR_FRACTION) -> int:
    """T*: V_t's frames capped (``capped_frames``), then floored (``floored_frames``) on the form's own signs."""
    return floored_frames(weights, gap_ratio, cores, capped_frames(frames0, frames_vt, ratio), fraction)


__all__ = ["CAP_RATIO", "FLOOR_FRACTION", "SINGLE_FRACTION", "CORE_MARGIN", "FPS", "clip_frames", "core_frames", "floor_need", "floor_needs",
           "plan_cores", "capped_frames",
           "floored_frames", "star_frames"]
