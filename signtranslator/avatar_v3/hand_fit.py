"""Avatar v3 hand fit (OPT-IN, development): place v3's hand joints where the state's hand puts them, in palm units.

The production retarget copies each finger bone's DIRECTION onto the rig's own palm. Where the thumb base (MediaPipe
point 1) and the knuckles sit then comes from the rig, not the state: the F064 merges (S->A, E/M/O->N from the thumb
base, D->L from the knuckle line; reports/hand_transfer_diagnosis.md). v3's rig can move both: ``thumb_01`` spans
CMC -> MCP, and the ring and little metacarpals are real bones. This module runs the project's anatomical hand fitter
(``signtranslator.hand_transfer.anatomical``, design D1 of docs/research/hand_redesign.md) on v3 through the
MakeHuman-named check view. Bones fitted: thumb CMC, MCP and IP, the ring and little metacarpals (the palm's distal
arch), each finger's MCP, PIP and DIP, with priors towards the direction copy.

The target (``anatomical.state_target_hand``) is the state's bone directions on a MediaPipe-median palm, with the
thumb base and knuckles predicted by palm model v2 from the finger directions (``reports/hand_redesign_palm_model_v2
.json``, fitted on 14 diagnostic persons). Fingertips: v3's mesh tips (``avatar_v3.hands``). Variants (:data:`FITS`):
- ``d1``: the fitter's defaults (thumb palm positions, ring/little arch);
- ``d1s``: d1 with every angle capped at 0.6 rad from the direction copy (a soft nudge).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

FITS = {"d1": {}, "d1s": dict(max_dev=0.6)}


def _loaders():
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    if str(root / "scripts") not in sys.path:
        sys.path.insert(0, str(root / "scripts"))
    import avatar_v2_build as B
    return B.palm_model(), B.ratios()


def fit_hands(rig, retargeted, fit: str):
    """Both hands of a v3 retarget (after collision, before ``finish_pose``) fitted with ``fit``; "off" returns it."""
    if fit == "off":
        return retargeted, {}
    if fit not in FITS:
        raise ValueError(f"unknown hand fit {fit!r}")
    from ..hand_transfer.anatomical import FitOptions, HandSkeleton, fit_motion, state_target_hand
    from .check_view import mh_view
    from .hands import tip_offsets
    view = mh_view(rig)
    palm, ratios = _loaders()
    tips = tip_offsets(rig)
    options = FitOptions(**FITS[fit])
    info = {}
    motion = retargeted
    for side in ("Right", "Left"):
        skel = HandSkeleton.from_rig(view, side)
        s = side[0].lower()
        skel.tip = np.array([float(tips[(s, k)][1]) for k in range(5)])        # mesh tip along the last bone's y
        skel.renderable = True
        target = state_target_hand(motion.canonical, palm, ratios, side)
        motion, _, info[side] = fit_motion(view, motion, target, side=side, skel=skel, options=options)
    return motion, dict(fit=fit, options=FITS[fit], info=info)


__all__ = ["fit_hands", "FITS"]
