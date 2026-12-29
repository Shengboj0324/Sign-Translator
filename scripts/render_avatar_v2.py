"""render_avatar.py with avatar v2 (the rebuilt hand rig) and its hand fit (development, opt-in), render_avatar.py and
the avatar package unchanged.

    render_avatar_v2.py --avatar v2 --hand-fit {off,d1,d3} [every render_avatar.py argument]

``--avatar v1 --hand-fit off`` (the default) calls ``render_avatar.main`` exactly as ``render_avatar.py`` would.

``--avatar v2`` replaces, for this process only, ``signtranslator.avatar_render.makehuman.load_makehuman_rig`` with a
wrapper that loads the pinned CC0 assets exactly as before and returns the v2 rig built from them
(``scripts/avatar_v2_build.load_v2``, checked against the recorded build). Every rig consumer in the renderer (face
units, wardrobe, eyes, mouth, retarget binding, collision field, skinning) is then built for that one rig, so its
identity checks hold. The mesh, its UVs and every non-hand bone are the same as v1.

``--hand-fit``: ``off`` renders the plain retarget (direction copy) on the chosen rig; ``d1`` fits each hand towards the
state's target hand (palm model v2: thumb placement and the ring/little arch); ``d3`` replaces the thumb placement with
the relational thumb targets (``signtranslator.avatar_v2.thumb_targets``: where the thumb sits against the fingers).
Both hands, right then left (the left through the mirrored models). Fits run on the v2 rig only.

A sidecar ``avatar_v2.json`` in ``--out-dir`` records the modes, the fit options, the SHA-256 of every file of this
path and the v2 provenance (source asset pins, licence, config, build hashes); render_avatar's own record
(``verification.json``) names render_avatar.py and RC0's avatar digest and does not carry them. The sidecar is
written whenever the directory exists, also when the render fails (``status``).

The retarget wrapper applies to every retarget in the process, including render_avatar's synthetic mirror probe: the
probe then checks the arm on the fitted motion (the hands change, the arm check does not depend on them).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

AVATARS = ("v1", "v2")
#: Hand fits. ``d1``/``d3`` as the module doc; the others are DEVELOPMENT variants of d3 (mesh-stretch study):
#: ``d3p1``/``d3p3`` a stronger pull of the thumb towards the direction copy (0.1 / 0.3 per radian), ``d3lt``
#: soft limits on the thumb's calibrated hinges (MCP and IP) only; ``d3c`` every angle capped at 0.8 rad (46 deg)
#: from the direction copy; ``d3cl`` the cap plus the thumb limits; ``d3f`` d3cl plus a skin floor of 0.12 palm units
#: between the thumb tip/IP and the fingertips/DIPs (the summed pad radii measured on the v2 mesh); ``d3s`` a soft
#: nudge of plain v2: relations at 0.3, a 0.4 rad cap, thumb limits, no arch. Since the cap study, ``d3`` holds the
#: relations' finger points fixed (before it they could move; development stage V2Tm).
FIT_VARIANTS = {"d1": {}, "d3": dict(w_thumb=0.0, w_thumb_rel=1.0),
                "d3c": dict(w_thumb=0.0, w_thumb_rel=1.0, max_dev=0.8),
                "d3cl": dict(w_thumb=0.0, w_thumb_rel=1.0, max_dev=0.8, w_limit_anat=3.0, limits="thumb"),
                "d3f": dict(w_thumb=0.0, w_thumb_rel=1.0, max_dev=0.8, w_limit_anat=3.0, limits="thumb",
                            skin_floor=0.12),
                "d3s": dict(w_thumb=0.0, w_thumb_rel=0.3, max_dev=0.4, w_limit_anat=3.0, limits="thumb", w_arch=0.0),
                "d3p1": dict(w_thumb=0.0, w_thumb_rel=1.0, w_prior_thumb=0.1),
                "d3p3": dict(w_thumb=0.0, w_thumb_rel=1.0, w_prior_thumb=0.3),
                "d3lt": dict(w_thumb=0.0, w_thumb_rel=1.0, w_limit_anat=3.0, limits="thumb")}
FITS = ("off", *FIT_VARIANTS)
CODE = ("scripts/render_avatar_v2.py", "scripts/avatar_v2_build.py", "signtranslator/hand_transfer/anatomical.py",
        "signtranslator/hand_transfer/palm_model_v2.py", "signtranslator/hand_transfer/compensation.py",
        "signtranslator/avatar_v2/hand_rig.py", "signtranslator/avatar_v2/axes.py",
        "signtranslator/avatar_v2/thumb_targets.py", "reports/avatar_v2_hand_rig.json")
_STATE = {}


def _rig_mark(rig) -> str:
    import numpy as np
    rounded = np.ascontiguousarray(np.round(rig.rest_globals.detach().cpu().numpy(), 9))
    return hashlib.sha256(rounded.tobytes()).hexdigest()


def fit_options(fit: str):
    from signtranslator.hand_transfer.anatomical import FitOptions
    if fit not in FIT_VARIANTS:
        raise ValueError(f"unknown hand fit {fit!r}")
    o = dict(FIT_VARIANTS[fit])
    if o.get("limits") == "thumb":
        import avatar_v2_build as B
        cal = json.loads(B.AXES_FILE.read_text())["joints"]
        o["limits"] = tuple((j, tuple(cal[j]["axis"]), cal[j]["ranges"]["flexion_lo"], cal[j]["ranges"]["flexion_hi"],
                             cal[j]["ranges"]["sideways_lo"], cal[j]["ranges"]["sideways_hi"])
                            for j in ("finger1-2", "finger1-3"))
    return FitOptions(**o)


def fit_hands(rig, retargeted, fit: str):
    """Both hands of a v2 retarget fitted with ``fit`` ("off": the same object back)."""
    if fit == "off":
        return retargeted
    import avatar_v2_build as B
    from signtranslator.avatar_v2.hand_rig import tip_lengths
    from signtranslator.avatar_v2.thumb_targets import predict_relations
    from signtranslator.hand_transfer.anatomical import HandSkeleton, fit_motion, state_target_hand
    if "info" not in _STATE or _STATE["info"].get("rest_rounded_sha256") != _rig_mark(rig):
        raise RuntimeError("the hand fit runs on the v2 rig only (--avatar v2), and on the rig this process built")
    options = fit_options(fit)
    palm, ratios = B.palm_model(), B.ratios()
    thumb = B.thumb_model() if options.w_thumb_rel else None
    for side in ("Right", "Left"):
        skel = HandSkeleton.from_rig(rig, side)
        skel.tip = tip_lengths(_STATE["info"], side)
        target = state_target_hand(retargeted.canonical, palm, ratios, side)
        relations = predict_relations(thumb, retargeted.canonical, side) if thumb is not None else None
        retargeted, _, _ = fit_motion(rig, retargeted, target, side=side, skel=skel, options=options,
                                      relations=relations)
    return retargeted


def install(avatar: str, fit: str):
    """Wrap the rig loader (v2) and the retarget (hand fit) for this process; returns the originals."""
    from signtranslator.avatar_render import makehuman, retarget
    originals = dict(load=makehuman.load_makehuman_rig, retarget=retarget.retarget_state)
    if avatar not in AVATARS or fit not in FITS:
        raise ValueError(f"--avatar must be one of {AVATARS}, --hand-fit one of {FITS}")
    if avatar == "v1":
        if fit != "off":
            raise ValueError("the hand fits are defined on the v2 rig only")
        return originals
    import avatar_v2_build as B

    def load(asset_root, **kw):
        rig, info = B.load_v2(originals["load"](asset_root, **kw))
        _STATE["info"] = info
        return rig
    makehuman.load_makehuman_rig = load
    if fit != "off":
        def wrapped(rig, binding, state, **kw):
            return fit_hands(rig, originals["retarget"](rig, binding, state, **kw), fit)
        retarget.retarget_state = wrapped
    return originals


def restore(originals: dict) -> None:
    from signtranslator.avatar_render import makehuman, retarget
    makehuman.load_makehuman_rig = originals["load"]
    retarget.retarget_state = originals["retarget"]


def record(avatar: str, fit: str, status: str = "ok") -> dict:
    import avatar_v2_build as B
    out = dict(avatar=avatar, hand_fit=fit, status=status,
               fit_options=dataclasses.asdict(fit_options(fit)) if fit != "off" else None,
               code={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in CODE})
    if avatar == "v2":
        out["v2"] = json.loads(B.RECORD_FILE.read_text())
    return out


def _pop(argv: list, flag: str, default: str) -> str:
    if flag in argv:
        i = argv.index(flag)
        value = argv[i + 1]
        del argv[i:i + 2]
        return value
    return default


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    avatar, fit = _pop(argv, "--avatar", "v1"), _pop(argv, "--hand-fit", "off")
    import render_avatar as ra
    try:
        install(avatar, fit)
    except ValueError as error:
        raise SystemExit(str(error))
    if (avatar, fit) == ("v1", "off"):
        return ra.main(argv)                          # exactly render_avatar.py
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--out-dir", type=Path)
    out = probe.parse_known_args(argv)[0].out_dir
    status = "failed"
    try:
        code = ra.main(argv)
        status = "ok" if not code else f"exit {code}"
        return code
    finally:
        if out is not None and out.exists():
            (out / "avatar_v2.json").write_text(json.dumps(record(avatar, fit, status), indent=1) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
