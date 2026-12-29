"""Avatar v2 hand rig: calibrate its hinge axes and build it (development; Mac; deterministic).

    avatar_v2_build.py calibrate --split-dir DIR   (-> configs/avatar_v2/hand_axes_v1.json; the 14 FIT persons only)
    avatar_v2_build.py build                        (-> reports/avatar_v2_hand_rig.json: provenance and hashes)
    avatar_v2_build.py fit-thumb --split-dir DIR   (-> configs/avatar_v2/thumb_relations_v1.json; FIT persons only)

The rig itself is never stored: :func:`load_v2` rebuilds it from the pinned CC0 MakeHuman assets and the committed
config every time (about 0.1 s), and checks the result against the hashes recorded by ``build``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

AXES_FILE = ROOT / "configs" / "avatar_v2" / "hand_axes_v1.json"
RATIOS_FILE = ROOT / "reports" / "hand_transfer_bone_ratios.json"
RECORD_FILE = ROOT / "reports" / "avatar_v2_hand_rig.json"
THUMB_FILE = ROOT / "configs" / "avatar_v2" / "thumb_relations_v1.json"
PALM_FILE = ROOT / "reports" / "hand_redesign_palm_model_v2.json"
#: Calibrated axes used as hinge axes. MCPs keep the rig's own axes (they are 2-DoF; their "axis" mixes flexion and
#: abduction), so only the hinges (PIP, DIP, thumb MCP and IP) take calibrated axes.
HINGES = ("finger1-2", "finger1-3", *[f"finger{f}-{q}" for f in (2, 3, 4, 5) for q in (2, 3)])


def config(use_axes: bool = True):
    from signtranslator.avatar_v2.hand_rig import HandRigConfig
    ratios = tuple(json.loads(RATIOS_FILE.read_text())["ratios"])
    axes = {}
    if use_axes and AXES_FILE.exists():
        cal = json.loads(AXES_FILE.read_text())["joints"]
        axes = {j: tuple(cal[j]["axis"]) for j in HINGES}
    return HandRigConfig(ratios, axes=axes)


def _rounded_sha(array, decimals: int = 9) -> str:
    """SHA-256 of the values rounded to ``decimals`` (stable across BLAS/platform last-bit differences)."""
    rounded = np.ascontiguousarray(np.round(np.asarray(array, dtype=np.float64), decimals))
    return hashlib.sha256(rounded.tobytes()).hexdigest()


def load_v2(rig=None, use_axes: bool = True, check: bool = True):
    """(v2 rig, info) rebuilt from the pinned assets. ``check`` (default) requires the recorded build
    (``reports/avatar_v2_hand_rig.json``) and compares: the axes file's SHA-256, the config, and the rebuilt rest
    frames and weights rounded to 1e-9. Any difference raises RuntimeError."""
    from signtranslator.avatar_v2.hand_rig import build_hand_rig_v2
    if rig is None:
        from render_avatar import INTAKE
        from signtranslator.avatar_render.makehuman import load_makehuman_rig
        rig = load_makehuman_rig(INTAKE / "makehuman")
    v2, info = build_hand_rig_v2(rig, config(use_axes))
    info["rest_rounded_sha256"] = _rounded_sha(v2.rest_globals.numpy())
    info["weights_rounded_sha256"] = _rounded_sha(v2.weights.numpy())
    if check and use_axes:
        if not RECORD_FILE.exists():
            raise RuntimeError("avatar v2: no recorded build (run avatar_v2_build.py build)")
        rec = json.loads(RECORD_FILE.read_text())
        if rec.get("axes_file_sha256") != hashlib.sha256(AXES_FILE.read_bytes()).hexdigest():
            raise RuntimeError("avatar v2: the axes file differs from the recorded build")
        for k in ("config_sha256", "rest_rounded_sha256", "weights_rounded_sha256"):
            if rec["built"].get(k) != info[k]:
                raise RuntimeError(f"avatar v2 {k} differs from the recorded build")
    return v2, info


def cmd_calibrate(args) -> int:
    import hand_redesign_dev as H
    from signtranslator.avatar_v2.axes import calibrate
    hands = H.fit_hands(Path(args.split_dir), args.per_person)
    flat = [h for p in sorted(hands) for h in hands[p]]
    joints = calibrate(flat)
    out = dict(fit_on="the diagnostic (FIT) persons only (development; 13 of the 14 have eligible clips)",
               persons=len(hands), clips=len(flat),
               frames=int(sum(len(h) for h in flat)), convention="right hand; axis in the parent's anatomical frame "
               "(y parent bone, x palm x made perpendicular, z = x × y palmar)", joints=joints)
    AXES_FILE.parent.mkdir(parents=True, exist_ok=True)
    AXES_FILE.write_text(json.dumps(out, indent=1) + "\n")
    for j, d in joints.items():
        r = d["ranges"]
        print(f"{j:10s} tilt {d['tilt_deg']:5.1f} deg  frames {d['frames']:6d}  "
              f"flex [{np.degrees(r['flexion_lo']):6.1f},"
              f"{np.degrees(r['flexion_hi']):6.1f}]  side [{np.degrees(r['sideways_lo']):6.1f},"
              f"{np.degrees(r['sideways_hi']):6.1f}]  sideways median {np.degrees(r['sideways_median']):5.1f} "
              f"(rig axes {np.degrees(d['uncalibrated_sideways_median']):5.1f})")
    return 0


def cmd_fit_thumb(args) -> int:
    """D3 relational thumb model: quadratic ridge, alpha chosen on the held-out half of the fit persons (every other
    person, as the palm models), refitted on all fit persons."""
    import hand_redesign_dev as H
    from signtranslator.avatar_v2.thumb_targets import PAIRS, relations_from_points
    from signtranslator.hand_transfer import palm_model_v2 as P2
    hands = H.fit_hands(Path(args.split_dir), args.per_person)
    ps = sorted(hands)
    half = set(ps[::2])
    fit_h = [h for p in ps if p in half for h in hands[p]]
    held = [h for p in ps if p not in half for h in hands[p]]
    table = {f"alpha={a:g}": P2.r2(P2.fit_quad_ridge(fit_h, a, relations_from_points), held, relations_from_points)
             for a in (1., 10., 100., 1000.)}
    best = max(table, key=lambda k: table[k]["r2_mean"])
    from dataclasses import replace
    model = replace(P2.fit_quad_ridge([h for p in ps for h in hands[p]], float(best.split("=")[1]),
                                      relations_from_points), kind="thumb-relations")
    out = dict(model=model.to_json(), model_sha256=model.sha256(), pairs=list(PAIRS),
               chosen=best, selection=table, persons=len(ps), frames=model.frames,
               fit_on="the 14 diagnostic (FIT) persons only (development); selection on the held-out half of them")
    THUMB_FILE.parent.mkdir(parents=True, exist_ok=True)
    THUMB_FILE.write_text(json.dumps(out) + "\n")
    for k, v in table.items():
        print(k, round(v["r2_mean"], 3), v["r2_per_target"])
    print("chosen", best, model.sha256()[:12])
    return 0


def thumb_model():
    """The D3 thumb-relations model, checked against the SHA-256 the build recorded and against the pairs in use."""
    from signtranslator.avatar_v2.thumb_targets import PAIRS
    from signtranslator.hand_transfer.palm_model_v2 import QuadRidgeModel
    rec = json.loads(RECORD_FILE.read_text())
    if rec.get("thumb_file_sha256") != hashlib.sha256(THUMB_FILE.read_bytes()).hexdigest():
        raise RuntimeError("avatar v2: the thumb-relations file differs from the recorded build")
    d = json.loads(THUMB_FILE.read_text())
    if [tuple(p) for p in d["pairs"]] != [tuple(p) for p in PAIRS]:
        raise RuntimeError("avatar v2: thumb-relation pairs differ from thumb_targets.PAIRS")
    model = QuadRidgeModel.from_json(d["model"])
    if model.kind != "thumb-relations":
        raise RuntimeError("avatar v2: not a thumb-relations model")
    return model


def palm_model():
    """Palm model v2 (all bone directions), checked against the SHA-256 the build recorded."""
    from signtranslator.hand_transfer.palm_model_v2 import QuadRidgeModel
    rec = json.loads(RECORD_FILE.read_text())
    if rec.get("palm_file_sha256") != hashlib.sha256(PALM_FILE.read_bytes()).hexdigest():
        raise RuntimeError("avatar v2: the palm-model file differs from the recorded build")
    return QuadRidgeModel.from_json(json.loads(PALM_FILE.read_text())["model"])


def ratios() -> np.ndarray:
    rec = json.loads(RECORD_FILE.read_text())
    if rec.get("ratios_file_sha256") != hashlib.sha256(RATIOS_FILE.read_bytes()).hexdigest():
        raise RuntimeError("avatar v2: the bone-ratio file differs from the recorded build")
    return np.asarray(json.loads(RATIOS_FILE.read_text())["ratios"])


def cmd_build(args) -> int:
    """Record the build. Refuses to replace an existing record that differs (``--force`` to rebuild on purpose:
    every later render and result is then made by a different rig, so the record's history is in git)."""
    from signtranslator.avatar_v2.hand_rig import provenance
    v2, info = load_v2(check=False)
    rec = provenance(config(), info)
    rec["axes_file_sha256"] = hashlib.sha256(AXES_FILE.read_bytes()).hexdigest() if AXES_FILE.exists() else None
    rec["thumb_file_sha256"] = hashlib.sha256(THUMB_FILE.read_bytes()).hexdigest() if THUMB_FILE.exists() else None
    rec["palm_file_sha256"] = hashlib.sha256(PALM_FILE.read_bytes()).hexdigest()
    rec["ratios_file_sha256"] = hashlib.sha256(RATIOS_FILE.read_bytes()).hexdigest()
    text = json.dumps(rec, indent=1) + "\n"
    if RECORD_FILE.exists() and RECORD_FILE.read_text() != text and not args.force:
        raise SystemExit("ALERT the recorded avatar v2 build differs from this one: rebuild with --force on purpose")
    RECORD_FILE.write_text(text)
    print(json.dumps({k: rec["built"][k] for k in ("config_sha256", "rest_rounded_sha256", "weights_rounded_sha256")}))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--split-dir", required=True)
    c.add_argument("--per-person", type=int, default=40)
    c = sub.add_parser("build")
    c.add_argument("--force", action="store_true")
    c = sub.add_parser("fit-thumb")
    c.add_argument("--split-dir", required=True)
    c.add_argument("--per-person", type=int, default=40)
    args = p.parse_args(argv)
    return {"calibrate": cmd_calibrate, "build": cmd_build, "fit-thumb": cmd_fit_thumb}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
