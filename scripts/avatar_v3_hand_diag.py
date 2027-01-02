"""Per-joint retarget diagnosis on DEVELOPMENT clips (no reader): where does each arm put the hand's points?

    avatar_v3_hand_diag.py --split-dir DIR --out reports/avatar_v3_hand_diag.json [--clips 40]
        [--arms today,v3,v3d1] [--tip mesh|bone02] [--letters] [--render-work DIR] [--dump FILE.npz]

For the first ``--clips`` rt-v2 gate clips (the development set of the letter read), the source's spelling hand
(``fingerspelling_render_transfer.source_hand``: the real competition landmarks, made a right hand) is compared with
the 21 hand points each arm draws for the same state, all in each hand's own palm frame in wrist -> middle-MCP units
(``anatomical.to_palm``: x radial along 17 -> 5, y distal towards 9, z = x cross y), per frame where the source hand
was observed.

Two kinds of arm:
- **rig** arms (``--arms``): the posed rig's joints. ``today`` is RC0's rig on its production path; every other name is
  an arm of ``avatar_v3_render_transfer`` (``ARMS``). Fingertips by ``--tip``: ``mesh`` (the parity definition: each
  rig's own mesh fingertip, the same rule on both rigs) or ``bone02`` (0.2 units along the last bone, the definition
  until 2027-01-01, kept for comparison with the earlier report).
- **render** arms (``--render-work DIR``): what MediaPipe extracted from each arm's stored render
  (``DIR/<arm>/<clip>/hol``), matched to the source frame by time, made a right hand as the source is. This is what
  the letter reader sees.

Reported per arm: median distance per landmark and by group (thumb base 1, thumb MCP/IP 2-3, thumb tip 4, knuckles,
PIP/DIP, fingertips), the mean SIGNED offset (arm - source) of the thumb base and thumb tip in palm axes, segment
lengths over the source's, and the thumb-tip -> fingertip/PIP distance errors (the relations that separate
S/A/E/M/N/O/T). With ``--letters`` the same by letter for the letters of interest (frames inside each letter's v2-aligned
core, no margins; the alignment of the letter read).
"""
from __future__ import annotations

import argparse
import collections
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
SEGMENTS = {"thumb_0_1": (0, 1), "thumb_1_2": (1, 2), "thumb_2_3": (2, 3), "thumb_3_4": (3, 4),
            "index_5_8": (5, 6, 7, 8), "middle_9_12": (9, 10, 11, 12), "ring_13_16": (13, 14, 15, 16),
            "pinky_17_20": (17, 18, 19, 20)}
RELATIONS = (8, 12, 16, 20, 6, 10, 14, 5, 9)
LETTERS = "astemnodlbcgiy"


def seg_len(p: np.ndarray, chain) -> np.ndarray:
    return sum(np.linalg.norm(p[:, chain[k + 1]] - p[:, chain[k]], axis=-1) for k in range(len(chain) - 1))


def summary(src: np.ndarray, q: np.ndarray) -> dict:
    """Statistics of one arm's palm points ``q`` against the source's ``src`` (both (N, 21, 3), same frames)."""
    d = np.linalg.norm(q - src, axis=-1)
    rel = np.stack([np.linalg.norm(q[:, 4] - q[:, t], axis=-1) - np.linalg.norm(src[:, 4] - src[:, t], axis=-1)
                    for t in RELATIONS], 1)
    return dict(
        frames=int(len(src)),
        median_error_per_landmark=np.median(d, 0).round(4).tolist(),
        groups={g: round(float(np.median(d[:, idx])), 4) for g, idx in GROUPS.items()},
        thumb_base_offset_mean_xyz=(q[:, 1] - src[:, 1]).mean(0).round(4).tolist(),
        thumb_tip_offset_mean_xyz=(q[:, 4] - src[:, 4]).mean(0).round(4).tolist(),
        thumb_base_source_mean_xyz=src[:, 1].mean(0).round(4).tolist(),
        thumb_base_arm_mean_xyz=q[:, 1].mean(0).round(4).tolist(),
        length_over_source_median={k: round(float(np.median(seg_len(q, c) / np.maximum(seg_len(src, c), 1e-9))), 4)
                                   for k, c in SEGMENTS.items()},
        length_source_median={k: round(float(np.median(seg_len(src, c))), 4) for k, c in SEGMENTS.items()},
        length_arm_median={k: round(float(np.median(seg_len(q, c))), 4) for k, c in SEGMENTS.items()},
        thumb_tip_relation_error_median_signed={f"to_{t}": round(float(v), 4) for t, v in zip(RELATIONS, np.median(rel, 0))},
        thumb_tip_relation_error_median_abs={f"to_{t}": round(float(v), 4) for t, v in zip(RELATIONS, np.median(np.abs(rel), 0))})


def letter_frames(T, v2, rec, pose, left, right, times, prompt) -> np.ndarray:
    """(T,) letter of each raw source frame inside a letter's aligned core ('' elsewhere, or for the whole clip when the
    alignment fails or misreads, as the letter read skips such clips)."""
    import hand_transfer_test as HTT
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.data_engineering import fingerspelling_v3 as F3
    out = np.full(len(pose), "", dtype=object)
    x = FF.features_v2(pose, left, right, rec["width"], rec["height"], float(rec["fps"]), times=times, lowpass_hz=12.0)[0]
    a = HTT.align(v2, x, prompt)
    if a is None or a[1] > 0.2:
        return out
    spans, _, text = a
    c = F3.clock(times, len(pose), float(rec["fps"]))
    for k, ch in enumerate(text):
        if ch.isalpha():
            t0, t1 = spans[k]["first"] / FF.TARGET_FPS, spans[k]["last"] / FF.TARGET_FPS
            out[(c >= t0 - 1e-6) & (c <= t1 + 1e-6)] = ch
    return out


def render_hand(dd: Path, times) -> np.ndarray | None:
    """(T, 21, 3) the render's extracted spelling hand (pixels, y-up, made a right hand as ``source_hand`` does) at the
    source frames' times, NaN where MediaPipe found no hand; None without a stored extraction."""
    import fingerspelling_render_transfer as T
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.data_engineering.video_landmarks import Y_UP
    hol = sorted((dd / "hol").glob("*.npz"))
    if not hol:
        return None
    p2, l2, r2, w2, h2, tr = T.hol_arrays(hol[0])
    c = FF.canonical_v2(p2, l2, r2, w2, h2)
    hand = np.asarray(l2 if c["slot"] == "left" else r2, dtype=np.float64)
    pts = (hand * np.array([w2, h2, w2])) @ Y_UP.T
    if c["mirrored"]:
        pts[..., 0] *= -1.
    ts = np.asarray(times, dtype=np.float64) - float(times[0])
    idx = np.clip(np.searchsorted(tr - tr[0], ts - 1e-6), 0, len(tr) - 1)
    return pts[idx]


def reader_hand(pose, left, right, w, h) -> np.ndarray:
    """(T, 21, 2) the spelling hand as the letter reader sees it (``canonical_v2``: image plane, made a right hand,
    centred on the joint centroid, in the clip's median centroid size); NaN where absent."""
    from signtranslator.data_engineering import fingerspelling_features as FF
    c = FF.canonical_v2(pose, left, right, w, h)
    out = np.asarray(c["hand"], dtype=np.float64).copy()
    out[~c["present"]] = np.nan
    return out


def reader_view(T, dd: Path, oracle_file: str | None, times) -> np.ndarray | None:
    """The reader's view of one stored render (``oracle_file`` None) or of its rig oracle (the render's extracted pose
    with the spelling hand replaced by the projected oracle points, as the letter read builds it), at the source
    frames' times."""
    from avatar_v3_render_transfer import oracle_arrays
    hol = sorted((dd / "hol").glob("*.npz"))
    if not hol or (oracle_file and not (dd / oracle_file).exists()):
        return None
    p2, l2, r2, w2, h2, tr = T.hol_arrays(hol[0])
    if oracle_file:
        p2, l2, r2, w2, h2, tr = oracle_arrays(dd, p2, l2, r2, w2, h2, tr, oracle_file)
    hand = reader_hand(p2, l2, r2, w2, h2)
    ts = np.asarray(times, dtype=np.float64) - float(times[0])
    idx = np.clip(np.searchsorted(tr - tr[0], ts - 1e-6), 0, len(tr) - 1)
    return hand[idx]


def summary2d(src: np.ndarray, q: np.ndarray) -> dict:
    """Reader-view statistics (image plane, centroid size units; x towards the thumb side of a right hand facing the
    camera... i.e. image x after the reader's mirroring, y image-down)."""
    d = np.linalg.norm(q - src, axis=-1)
    rel = np.stack([np.linalg.norm(q[:, 4] - q[:, t], axis=-1) - np.linalg.norm(src[:, 4] - src[:, t], axis=-1)
                    for t in RELATIONS], 1)
    return dict(
        frames=int(len(src)),
        median_error_per_landmark=np.median(d, 0).round(4).tolist(),
        groups={g: round(float(np.median(d[:, idx])), 4) for g, idx in GROUPS.items()},
        thumb_base_offset_mean_xy=(q[:, 1] - src[:, 1]).mean(0).round(4).tolist(),
        thumb_tip_offset_mean_xy=(q[:, 4] - src[:, 4]).mean(0).round(4).tolist(),
        length_over_source_median={k: round(float(np.median(seg_len(q, c) / np.maximum(seg_len(src, c), 1e-9))), 4)
                                   for k, c in SEGMENTS.items()},
        thumb_tip_relation_error_median_signed={f"to_{t}": round(float(v), 4) for t, v in zip(RELATIONS, np.median(rel, 0))},
        thumb_tip_relation_error_median_abs={f"to_{t}": round(float(v), 4) for t, v in zip(RELATIONS, np.median(np.abs(rel), 0))})


def main(argv=None) -> int:
    import fingerspelling_render_transfer as T
    from avatar_v3_render_transfer import _avatar, arm_globals, arm_oracle_points, sources_for
    from signtranslator.hand_transfer.anatomical import to_palm
    from signtranslator.data_engineering import fingerspelling_features as FF
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--clips", type=int, default=40)
    p.add_argument("--arms", default="today,v3")
    p.add_argument("--tip", choices=("mesh", "bone02"), default="mesh")
    p.add_argument("--letters", action="store_true")
    p.add_argument("--render-work", help="a harness work dir: also read each arm's stored render extraction")
    p.add_argument("--render-arms", default=None, help="arms to read from --render-work (default: --arms)")
    p.add_argument("--dump", help="write per-frame palm points to this .npz (scratch; never commit)")
    args = p.parse_args(argv)
    T.configure("v2")
    c, names, _ = T.corpus(Path(args.split_dir))
    sel = json.loads(T.SELECTION_FILE.read_text())["gate"][: args.clips]
    sources = sources_for(T, c, names, sel)
    arms = args.arms.split(",") if args.arms else []
    render_arms = (args.render_arms or args.arms).split(",") if args.render_work else []
    v2 = None
    if args.letters:
        import fingerspelling_l1 as L1
        import fingerspelling_l1_v3 as V3
        v2 = V3.load_v2_checkpoint(L1.r2_store(), "cpu")
    src_all, letters_all, persons_all = [], [], []
    rig = {k: [] for k in arms}
    ren = {k: [] for k in render_arms}
    view2d, src2d = {}, []
    for e, video, rec, pose, left, right, times, state in sources:
        local, _, _ = T.source_hand(rec, pose, left, right)
        cc = FF.canonical_v2(pose, left, right, rec["width"], rec["height"])
        raw = np.asarray(left if cc["slot"] == "left" else right)
        observed = np.isfinite(raw).all(axis=(1, 2))
        src_all.append(to_palm(local)[observed])
        lt = letter_frames(T, v2, rec, pose, left, right, times, e.prompt) if v2 is not None else \
            np.full(len(pose), "", dtype=object)
        letters_all.append(lt[observed])
        persons_all.append(np.full(int(observed.sum()), e.signer, dtype=object))
        for arm in arms:
            av = _avatar(arm)
            m, _ = av.motion(state)
            g = arm_globals(arm, av, m)
            rig[arm].append(to_palm(arm_oracle_points(arm, av, g, "Right", args.tip))[observed])
        for arm in render_arms:
            dd = Path(args.render_work) / arm / video.replace("/", "_")
            h = render_hand(dd, times)
            if h is None:
                raise SystemExit(f"{arm} {video}: no stored extraction")
            with np.errstate(invalid="ignore"):
                ren[arm].append(to_palm(h)[observed])
            for view, name in (("render", None), ("oracle_bone02", "oracle.npz"), ("oracle_mesh", "oracle_tip.npz")):
                q = reader_view(T, dd, name, times)
                if q is not None:
                    view2d.setdefault(f"{view}:{arm}", []).append(q[observed])
        if render_arms:
            src2d.append(reader_hand(pose, left, right, rec["width"], rec["height"])[observed])
        T.log(f"{video}: {observed.sum()} frames")
    src = np.concatenate(src_all)
    letters = np.concatenate(letters_all)
    persons = np.concatenate(persons_all)
    arrays = {f"rig:{k}": np.concatenate(v) for k, v in rig.items()}
    arrays.update({f"render:{k}": np.concatenate(v) for k, v in ren.items()})
    out = dict(development=True, clips=len(sources), frames=int(len(src)), tip=args.tip, arms={}, by_letter={})
    for name, q in arrays.items():
        ok = np.isfinite(q).all(axis=(1, 2))
        out["arms"][name] = dict(summary(src[ok], q[ok]), frames_with_hand=int(ok.sum()))
        if args.letters:
            for ch in LETTERS:
                sel_ = ok & (letters == ch)
                if sel_.sum() >= 20:
                    out["by_letter"].setdefault(ch.upper(), {})[name] = summary(src[sel_], q[sel_])
    if render_arms:
        s2 = np.concatenate(src2d)
        out["reader_view"], out["reader_view_by_letter"] = {}, {}
        for name, parts in view2d.items():
            if len(parts) != len(sources):
                out["reader_view"][name] = dict(missing_clips=len(sources) - len(parts))
                continue
            q = np.concatenate(parts)
            ok = np.isfinite(q).all(axis=(1, 2)) & np.isfinite(s2).all(axis=(1, 2))
            out["reader_view"][name] = dict(summary2d(s2[ok], q[ok]), frames_with_hand=int(ok.sum()))
            if args.letters:
                for ch in LETTERS:
                    sel_ = ok & (letters == ch)
                    if sel_.sum() >= 20:
                        out["reader_view_by_letter"].setdefault(ch.upper(), {})[name] = summary2d(s2[sel_], q[sel_])
    if args.letters:
        out["letter_frames"] = {ch.upper(): int((letters == ch).sum()) for ch in LETTERS}
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    if args.dump:
        np.savez_compressed(args.dump, source=src, letters=letters.astype(str), persons=persons.astype(str),
                            **{k.replace(":", "__"): v for k, v in arrays.items()},
                            **({"reader__source": np.concatenate(src2d)} if src2d else {}),
                            **{f"reader__{k.replace(':', '__')}": np.concatenate(v) for k, v in view2d.items()
                               if len(v) == len(sources)})
    print(json.dumps({k: dict(groups=v["groups"], lengths=v["length_over_source_median"],
                              base=v["thumb_base_offset_mean_xyz"], tip=v["thumb_tip_offset_mean_xyz"])
                      for k, v in out["arms"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
