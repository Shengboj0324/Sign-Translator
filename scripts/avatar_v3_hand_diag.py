"""Per-joint retarget diagnosis on DEVELOPMENT clips (no render, no reader): where does each rig put the hand's points?

    avatar_v3_hand_diag.py --split-dir DIR --out reports/avatar_v3_hand_diag.json [--clips 40]

For the first ``--clips`` rt-v2 gate clips (the development set of the letter read), the source's spelling hand
(``fingerspelling_render_transfer.source_hand``: the real competition landmarks, a right hand, metric) is compared with
the 21 hand points each rig draws for the same state, all in each hand's own palm frame in wrist -> middle-MCP units
(``anatomical.to_palm``), per frame where the source hand was observed:
- ``today``: RC0's rig, production path (``fingerspelling_render_transfer.Avatar.motion``), today's oracle points;
- ``v3``: avatar v3, direction copy; ``v3d1``: v3 with the opt-in hand fit ``d1``.
Reported per arm: median distance per landmark (palm units) and by group (thumb base 1, thumb MCP/IP 2-3, thumb tip
4, knuckles 5/9/13/17, fingertips 8/12/16/20), finger lengths relative to the source (proportions), and the
pairwise thumb-tip -> fingertip distance errors (the relations that separate S/A/E/M/N/O/T). These locate the loss:
thumb placement, knuckle line, proportions, or bend.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
GROUPS = {"thumb_base_1": [1], "thumb_mcp_ip_2_3": [2, 3], "thumb_tip_4": [4], "knuckles_5_9_13_17": [5, 9, 13, 17],
          "finger_pip_dip": [6, 7, 10, 11, 14, 15, 18, 19], "fingertips_8_12_16_20": [8, 12, 16, 20]}
CHAINS = ((1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))


def lengths(p: np.ndarray) -> np.ndarray:
    """(T, 5) finger chain lengths (base joint -> tip) in palm units."""
    return np.stack([sum(np.linalg.norm(p[:, c[k + 1]] - p[:, c[k]], axis=-1) for k in range(3)) for c in CHAINS], 1)


def main(argv=None) -> int:
    import fingerspelling_render_transfer as T
    from avatar_v3_render_transfer import V3Avatar, sources_for
    from signtranslator.avatar_render.motion_quality import forward_kinematics
    from signtranslator.hand_transfer.anatomical import to_palm
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--clips", type=int, default=40)
    args = p.parse_args(argv)
    T.configure("v2")
    c, names, _ = T.corpus(Path(args.split_dir))
    sel = json.loads(T.SELECTION_FILE.read_text())["gate"][: args.clips]
    sources = sources_for(T, c, names, sel)
    today = T.Avatar()
    v3 = {"v3": V3Avatar("off"), "v3d1": V3Avatar("d1")}
    per = {k: [] for k in ("today", "v3", "v3d1")}
    lens = {k: [] for k in per}
    rel_err = {k: [] for k in per}
    src_all = []
    for e, video, rec, pose, left, right, times, state in sources:
        local, _, decision = T.source_hand(rec, pose, left, right)
        from signtranslator.data_engineering import fingerspelling_features as FF
        cc = FF.canonical_v2(pose, left, right, rec["width"], rec["height"])
        raw = np.asarray(left if cc["slot"] == "left" else right)
        observed = np.isfinite(raw).all(axis=(1, 2))
        src = to_palm(local)[observed]
        src_all.append(src)
        m, _ = today.motion(state)
        g = forward_kinematics(today.rig, m.local_rotations)
        arms = {"today": today.hand_points(g, "Right")}
        for k, av in v3.items():
            mm, _ = av.motion(state)
            gg = forward_kinematics(av.rig, mm.local_rotations)
            arms[k] = av.bone_tip_points(gg, "Right")
        for k, pts in arms.items():
            q = to_palm(pts)[observed]
            per[k].append(np.linalg.norm(q - src, axis=-1))
            lens[k].append(lengths(q) / lengths(src))
            rel_err[k].append(np.stack([np.linalg.norm(q[:, 4] - q[:, t], axis=-1) - np.linalg.norm(src[:, 4] - src[:, t], axis=-1)
                                        for t in (8, 12, 16, 20, 6, 10)], 1))
        T.log(f"{video}: {observed.sum()} frames")
    out = dict(development=True, clips=len(sources), frames=int(sum(len(s) for s in src_all)), arms={})
    for k in per:
        d = np.concatenate(per[k])
        L = np.concatenate(lens[k])
        R = np.concatenate(rel_err[k])
        out["arms"][k] = dict(
            median_error_per_landmark=np.median(d, 0).round(4).tolist(),
            groups={g: float(np.median(d[:, idx])) for g, idx in GROUPS.items()},
            finger_length_over_source_median=dict(zip(("thumb", "index", "middle", "ring", "pinky"),
                                                      np.median(L, 0).round(4).tolist())),
            thumb_tip_relation_error_median_abs=dict(zip(("to_8", "to_12", "to_16", "to_20", "to_pip6", "to_pip10"),
                                                         np.median(np.abs(R), 0).round(4).tolist())))
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: dict(groups=v["groups"], lengths=v["finger_length_over_source_median"]) for k, v in out["arms"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
