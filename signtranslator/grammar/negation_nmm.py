"""N1: the negation headshake alone (opt-in lever; ``reports/grammar_read_rule.md``).

``nmm_layer`` (pinned by RC0 candidates v4 and v5, never edited here) draws three markers: the negation headshake with lowered
brows, the wh furrow and the yes/no raise. N1 draws **only the negation marker**, by the layer's own functions and parameters
(``nmm_layer.KINEMATICS``, ``nmm-layer-v2``): the English trigger and scope (``english_scopes``), the scope on the plan's words
(``plan_scopes``), the frames (``frame_markers``, with the shown ``order``), the drawing (``draw``) and its application to the face
brows and ``head_rotation`` on their valid frames (``apply_drawn``). A text with no negation marker returns the input state object
itself. The question markers stay off: they are not part of this lever.

What it cannot change: every channel but the face and ``head_rotation`` is the input's own object, so the arms, hands and fingers
instrument v1 and recogniser v2 read are untouched (``manual_identity`` checks it). No automatic reader of this project sees the
face or the head: whether the headshake reads as negation is for Deaf raters (the release bar's negation condition).

Research only: no Deaf signer has judged this marker.
"""
from __future__ import annotations

import numpy as np

from . import nmm_layer as NL

VERSION = "negation-nmm-n1-v1"
MARKER = "negation"
#: channels the layer may write; everything else must be the input's own object
WRITTEN = ("face", "head_rotation")


def negation_scopes(text: str, rows, words):
    """(placed negation scopes on plan words, unplaced negation scopes) of ``nmm_layer.plan_scopes``."""
    placed, unplaced = NL.plan_scopes(text, rows, words)
    return [s for s in placed if s.marker == MARKER], [u for u in unplaced if u["marker"] == MARKER]


def apply_negation(state, plan: dict, text: str, rows, words, *, order=None, kinematics: dict | None = None):
    """(state, record): ``state`` with the negation headshake (and the negation brows) of ``text`` drawn; nothing else."""
    scopes, unplaced = negation_scopes(text, rows, words)
    markers = NL.frame_markers(scopes, plan, len(state.timestamps), order)
    record = dict(version=VERSION, layer=NL.KINEMATICS["version"], markers=[
        dict(marker=m.marker, words=[words[w] for w in m.words], frames=[m.start, m.stop], placement=m.placement)
        for m in markers], unplaced=unplaced)
    if any(m.marker != MARKER for m in markers):
        raise ValueError("N1 draws the negation marker only")
    if not markers:
        return state, record
    drawn = NL.draw(markers, np.asarray(state.timestamps, dtype=np.float64), kinematics)
    if drawn.pitch_deg.any():
        raise ValueError("the negation marker draws no pitch")
    out, counts = NL.apply_drawn(state, drawn)
    record.update(written=counts, peak_yaw_deg=round(float(np.abs(drawn.yaw_deg).max()), 4),
                  brow_coefficients=sorted(drawn.brows), brow_baseline=NL.brow_baseline(state))
    return out, record


def manual_identity(before, after) -> list[str]:
    """Differences outside the face and head rotation between two states (empty: every other channel, the clock and the sample
    id are the same). Arrays are compared by value, so a copied but equal channel passes."""
    out = []
    if not np.array_equal(np.asarray(before.timestamps), np.asarray(after.timestamps)):
        out.append("clock")
    if set(before.channels) != set(after.channels):
        out.append("channel names")
    for name in sorted(set(before.channels) & set(after.channels)):
        if name in WRITTEN:
            continue
        a, b = before.channels[name], after.channels[name]
        if a is b:
            continue
        for field in ("values", "valid", "observed", "confidence"):
            if not np.array_equal(np.asarray(getattr(a, field)), np.asarray(getattr(b, field))):
                out.append(f"{name}.{field}")
        for field in ("labels", "coordinate_frame", "units", "source_id", "source_sha256", "convention", "inference_method"):
            if getattr(a, field) != getattr(b, field):
                out.append(f"{name}.{field}")
    if (before.clock_id, before.sample_id, before.schema_version) != (after.clock_id, after.sample_id, after.schema_version):
        out.append("clock id, sample id or schema")
    return out
