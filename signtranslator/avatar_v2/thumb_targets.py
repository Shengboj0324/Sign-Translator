"""D3 thumb targets (avatar v2; development; opt-in): where the thumb sits RELATIVE TO THE FINGERS.

Development rounds 1-3 (``docs/research/hand_redesign.md`` §5) showed that A and S, and Y and I, differ in how the thumb
sits against the curled fingers (thumb opposed across them, adducted beside the index, or extended away): the thumb's
opposition, a phonological feature of the handshape (Brentari 1998; Eccarius & Brentari 2008). Placing the thumb at
palm-frame positions predicted from the palm reproduces the target's own A error once the fingers have human lengths.

These targets are relations: for each pair ``(a, b)`` in :data:`PAIRS` the palm-frame offset ``p_a - p_b`` (wrist ->
middle-MCP units, right-hand convention), predicted from all 15 bone directions by a quadratic ridge
(:mod:`signtranslator.hand_transfer.palm_model_v2`) fitted on the FIT persons' real hands. The fitter
(``FitOptions.w_thumb_rel``) pulls the rig's thumb tip and IP to those offsets from the rig's OWN index and middle
fingers, so the thumb-to-fist geometry is what real hands show, whatever the rig's finger lengths.
"""
from __future__ import annotations

import numpy as np

from ..hand_transfer.compensation import _side_flip, palm_frame

#: (thumb point, finger point): tip -> index PIP, tip -> middle PIP, tip -> index MCP, IP -> index PIP.
PAIRS = ((4, 6), (4, 10), (4, 5), (3, 6))


def relations_from_points(points: np.ndarray, side: str = "Right", pairs=PAIRS) -> np.ndarray:
    """(T, K * 3) palm-frame offsets p_a - p_b in wrist -> middle-MCP units, right-hand convention."""
    points = np.asarray(points, dtype=np.float64)
    frame, _ = palm_frame(points)
    unit = np.linalg.norm(points[:, 9] - points[:, 0], axis=-1)[:, None, None]
    rel = np.stack([points[:, a] - points[:, b] for a, b in pairs], 1) / np.where(unit > 0, unit, 1.)
    return (np.einsum("tji,tkj->tki", frame, rel) * _side_flip(side)).reshape(len(points), -1)


def predict_relations(model, canonical, side: str = "Right", pairs=PAIRS) -> np.ndarray:
    """(T, K, 3) this hand's predicted relations (mirrored for a left hand) from a state's canonical worlds."""
    from ..hand_transfer.palm_model_v2 import features_all_from_canonical
    pred = model.predict(features_all_from_canonical(canonical, side)).reshape(-1, len(pairs), 3)
    return pred * _side_flip(side)


__all__ = ["PAIRS", "relations_from_points", "predict_relations"]
