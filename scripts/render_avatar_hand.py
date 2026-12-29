"""render_avatar.py with the opt-in hand redesign D1 (development), render_avatar.py itself unchanged.

    render_avatar_hand.py --hand-redesign d1 [every render_avatar.py argument]

``--hand-redesign off`` (the default) calls ``render_avatar.main`` exactly as ``render_avatar.py`` would. ``d1`` wraps
``signtranslator.avatar_render.retarget.retarget_state`` for this process only, so every retargeted motion the
renderer makes passes through ``signtranslator.hand_transfer.anatomical.fit_motion`` on today's rig (rotation only),
right hand then left, towards each hand's ``state_target_hand`` (the pinned palm model and MediaPipe bone ratios),
with the default ``FitOptions`` (stage A1 of ``scripts/hand_redesign_dev.py``). The renderer, its avatar code closure,
RC0's avatar code digest and the V4 wrapper (``render_avatar_ht.py``) are untouched. A sidecar ``hand_redesign.json``
in ``--out-dir`` records the mode, options and the SHA-256 of the code, palm model and ratios.

Design D2 (a rebuilt hand rig) cannot be rendered by any wrapper: it needs the mesh re-rigged
(``docs/research/hand_redesign.md``).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

MODES = ("off", "d1")
FILES = dict(code="signtranslator/hand_transfer/anatomical.py",
             compensation="signtranslator/hand_transfer/compensation.py",
             palm_model="reports/hand_transfer_palm_model.json", ratios="reports/hand_transfer_bone_ratios.json")


def record(mode: str) -> dict:
    from signtranslator.hand_transfer.anatomical import VERSION, FitOptions
    return dict(mode=mode, version=VERSION if mode == "d1" else None,
                options=dataclasses.asdict(FitOptions()) if mode == "d1" else None,
                sides=["Right", "Left"] if mode == "d1" else [],
                **{k: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for k, f in FILES.items()})


def redesign(rig, retargeted, mode: str):
    """``mode="off"``: the same object back. ``"d1"``: both hands fitted (today's rig, rotation only)."""
    if mode == "off":
        return retargeted
    if mode != "d1":
        raise ValueError(f"unknown hand-redesign mode {mode!r}")
    import numpy as np
    from signtranslator.hand_transfer.anatomical import fit_motion, state_target_hand
    from signtranslator.hand_transfer.compensation import PalmModel
    model = PalmModel.from_json(json.loads((ROOT / FILES["palm_model"]).read_text())["model"])
    ratios = np.asarray(json.loads((ROOT / FILES["ratios"]).read_text())["ratios"])
    for side in ("Right", "Left"):
        target = state_target_hand(retargeted.canonical, model, ratios, side)
        retargeted, _, _ = fit_motion(rig, retargeted, target, side=side)
    return retargeted


def install(mode: str):
    """Wrap retarget_state for this process (a no-op for "off"); returns the original for restoring."""
    from signtranslator.avatar_render import retarget
    original = retarget.retarget_state
    if mode == "off":
        return original

    def wrapped(rig, binding, state, **kw):
        return redesign(rig, original(rig, binding, state, **kw), mode)
    retarget.retarget_state = wrapped
    return original


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    mode = "off"
    if "--hand-redesign" in argv:
        i = argv.index("--hand-redesign")
        mode = argv[i + 1]
        del argv[i:i + 2]
    if mode not in MODES:
        raise SystemExit(f"--hand-redesign must be one of {MODES}")
    import render_avatar as ra
    install(mode)
    code = ra.main(argv)
    if mode != "off" and "--out-dir" in argv:
        out = Path(argv[argv.index("--out-dir") + 1])
        if out.exists():
            (out / "hand_redesign.json").write_text(json.dumps(record(mode), indent=1) + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
