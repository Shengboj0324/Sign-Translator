"""render_avatar.py with the opt-in hand-transfer compensation (development), render_avatar.py itself unchanged.

    render_avatar_ht.py --hand-transfer v4 [every render_avatar.py argument]

``--hand-transfer off`` (the default) calls ``render_avatar.main`` exactly as ``render_avatar.py`` would. ``v4`` wraps
``signtranslator.avatar_render.retarget.retarget_state`` for this process only, so every retargeted motion the
renderer makes passes through ``signtranslator.hand_transfer.compensation.compensate_hand(thumb="chain",
knuckles="yz")``, right hand then left, with the pinned palm model and MediaPipe bone ratios. The renderer, its avatar
code closure and RC0's avatar code digest are untouched. A sidecar ``hand_transfer.json`` in ``--out-dir`` records the
mode and the SHA-256 of the compensation code, palm model and ratios (render_avatar's own record does not carry it).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

MODES = ("off", "v4")
FILES = dict(code="signtranslator/hand_transfer/compensation.py", palm_model="reports/hand_transfer_palm_model.json",
             ratios="reports/hand_transfer_bone_ratios.json")
V4 = dict(thumb="chain", knuckles="yz")


def record(mode: str) -> dict:
    return dict(mode=mode, variant=V4 if mode == "v4" else None, sides=["Right", "Left"] if mode == "v4" else [],
                **{k: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for k, f in FILES.items()})


def compensate(rig, retargeted, mode: str):
    """``mode="off"``: the same object back. ``"v4"``: both hands compensated."""
    if mode == "off":
        return retargeted
    if mode != "v4":
        raise ValueError(f"unknown hand-transfer mode {mode!r}")
    import numpy as np
    from signtranslator.hand_transfer.compensation import PalmModel, compensate_hand
    model = PalmModel.from_json(json.loads((ROOT / FILES["palm_model"]).read_text())["model"])
    ratios = np.asarray(json.loads((ROOT / FILES["ratios"]).read_text())["ratios"])
    for side in ("Right", "Left"):
        retargeted = compensate_hand(rig, retargeted, model, ratios, side=side, **V4)
    return retargeted


def install(mode: str):
    """Wrap retarget_state for this process (a no-op for "off"); returns the original for restoring."""
    from signtranslator.avatar_render import retarget
    original = retarget.retarget_state
    if mode == "off":
        return original

    def wrapped(rig, binding, state, **kw):
        return compensate(rig, original(rig, binding, state, **kw), mode)
    retarget.retarget_state = wrapped
    return original


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    mode = "off"
    if "--hand-transfer" in argv:
        i = argv.index("--hand-transfer")
        mode = argv[i + 1]
        del argv[i:i + 2]
    if mode not in MODES:
        raise SystemExit(f"--hand-transfer must be one of {MODES}")
    import render_avatar as ra
    install(mode)
    code = ra.main(argv)
    if mode != "off" and "--out-dir" in argv:
        out = Path(argv[argv.index("--out-dir") + 1])
        if out.exists():
            (out / "hand_transfer.json").write_text(json.dumps(record(mode), indent=1) + "\n")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
