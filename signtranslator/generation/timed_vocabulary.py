"""Timing-aware vocabulary fixes (V_t): each sign a vocabulary option adds gets its own time, so the composed sentence's lexical
density (selected entries per predicted second) and the frames of its official signs do not change against the official form.

Why. The official form's sentence length is predicted from the English text alone (``composition_v2.predicted_seconds``:
T = max(0.5, -0.083 + 0.3691 x normalised tokens)), and the sign-fitted plan (``compositional_grammar.fitted_plan``) divides
round(24 T) frames over the signs' isolated annotated weights a_k and the transitions' weights rho (a_k + a_k+1) / 2. A vocabulary
fix (``vocabulary_expansion``: n't -> NOT, digits, gated words, the modality mapping) adds signs at the same T, so every sign gets
fewer frames and the wrists move faster (the stacked read's wrist floor, 2026-12-23; the external audit's section 5.2: generated
wrist speed correlates 0.85 with entries per second).

The rule (``timed_frames``; ``reports/timed_vocab_rule.md`` section 1 gives its derivation on How2Sign c02/c04 train text). With F0 the
official frame count round(24 T) (at least 1), n0 and W0 the official selection's sign count and body weight (signs plus
transitions, the fitted plan's own weights), n and W the form's:

- the form's words equal the official words: F0 (nothing changes);
- the official selection is empty (its form is the blank): max(F0, ceil(24 n / ``EMPTY_DENSITY``)), the official form's median
  density on How2Sign train;
- otherwise: max(F0, ceil(F0 x max(n / n0, W / W0))).

So the form's density n / F is never above the official n0 / F0, and its frames per unit of plan weight F / W are never below the
official F0 / W0: every official sign keeps at least its official frames (up to the plan's integer allocation), and each added sign
gets frames at the official sentence's own scale. A form is never shorter than the official one. The rule reads only the text's two
selections and the plan model's weights: it is the same for every draw, so a form's blank is duration-matched per form and per
sentence, never per draw.
"""
from __future__ import annotations

import math

#: The official form's median lexical density (selected entries per predicted second, n0 x 24 / F0) over How2Sign c02/c04 train
#: sentences with at least one selected entry (``timed_vocab_read.py derive``; 2026-12-23). Used only when the official selection is
#: empty.
EMPTY_DENSITY = 1.2824
FPS = 24


def official_frames(seconds: float, fps: float = FPS) -> int:
    """The frames ``compositional_grammar.fitted_plan`` gives a sentence of ``seconds``: round(seconds x fps), at least 1."""
    return max(1, int(round(float(seconds) * fps)))


def body_weight(weights, gap_ratio: float) -> float:
    """The fitted plan's total weight: the signs' weights plus each transition's ``gap_ratio x (a_k + a_k+1) / 2``."""
    w = [float(x) for x in weights]
    return sum(w) + sum(gap_ratio * (a + b) / 2 for a, b in zip(w[:-1], w[1:]))


def timed_frames(frames0: int, n0: int, w0: float, n: int, w: float, *, same: bool = False, empty_density: float = EMPTY_DENSITY,
                 fps: float = FPS) -> int:
    """The timed form's frame count (module docstring). ``frames0``: the official frames; ``n0``, ``w0``: the official selection's sign
    count and body weight; ``n``, ``w``: the form's; ``same``: the form's words are the official words."""
    frames0, n0, n = int(frames0), int(n0), int(n)
    if frames0 < 1 or n0 < 0 or n < 0:
        raise ValueError("frames must be positive and sign counts non-negative")
    if same or n == 0:
        return frames0
    if n0 == 0:
        if not empty_density > 0:
            raise ValueError("the empty-selection density must be positive")
        return max(frames0, math.ceil(fps * n / float(empty_density) - 1e-9))
    if not (w0 > 0 and w > 0):
        raise ValueError("a non-empty selection has a positive body weight")
    by_count = -(-frames0 * n // n0)                                  # ceil(F0 n / n0), exact in integers
    by_weight = math.ceil(frames0 * float(w) / float(w0) - 1e-9)
    return max(frames0, by_count, by_weight)


def density(n: int, frames: int, fps: float = FPS) -> float:
    """Selected entries per predicted second."""
    return float(n) * fps / float(frames)


__all__ = ["EMPTY_DENSITY", "FPS", "official_frames", "body_weight", "timed_frames", "density"]
