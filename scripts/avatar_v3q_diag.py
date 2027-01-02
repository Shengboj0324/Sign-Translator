"""Development diagnostics for avatar v3q (development persons only; never the reserved FSboard persons).

    avatar_v3q_diag.py ratios   --split-dir DIR --work-dir DIR --arms rc0,v3q --out FILE   (digit lengths as MediaPipe sees them)
    avatar_v3q_diag.py presence --split-dir DIR --work-dir DIR --arms rc0,v3q --out FILE   (spelling-hand detection per frame)

``ratios``: per clip and arm, the median over frames of each digit's 2D chain length (MediaPipe landmarks in pixels: thumb
1-2-3-4, index 5-6-7-8, ..., pinky 17-18-19-20) over the palm length (wrist 0 to middle MCP 9), on the spelling hand; the
same for the source. ``presence``: per clip and arm, the frames where the spelling hand is missing in the render's
extraction while the source has it, with runs and the frames' indices.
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

CHAINS = {"thumb": (1, 2, 3, 4), "index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16),
          "pinky": (17, 18, 19, 20)}


def _spelling(pose, left, right, w, h):
    from signtranslator.data_engineering import fingerspelling_features as FF
    slot = FF.canonical_v2(pose, left, right, w, h)["slot"]
    return slot, np.asarray(left if slot == "left" else right, dtype=np.float64)


def chain_ratios(hand: np.ndarray, w: int, h: int) -> dict:
    """Median over frames with the hand of each digit's chain length over the palm length (2D pixels)."""
    xy = hand[..., :2] * np.array([w, h])
    ok = np.isfinite(xy).all(axis=(1, 2))
    if not ok.any():
        return {}
    xy = xy[ok]
    palm = np.linalg.norm(xy[:, 9] - xy[:, 0], axis=-1)
    out = {}
    for name, idx in CHAINS.items():
        length = sum(np.linalg.norm(xy[:, idx[k + 1]] - xy[:, idx[k]], axis=-1) for k in range(len(idx) - 1))
        out[name] = float(np.median(length / palm))
    # thumb-tip distance from the index MCP (spread / opposition) over the palm
    out["thumbtip_indexmcp"] = float(np.median(np.linalg.norm(xy[:, 4] - xy[:, 5], axis=-1) / palm))
    return out


SELECTION = "gate"


def sources(split_dir: str, clips: int):
    """The first ``clips`` clips of the selection (``gate``: the rt-v2 development clips; ``calibration``: the rt-v1
    calibration clips, never letter-read)."""
    import avatar_v3_render_transfer as H
    import fingerspelling_render_transfer as T
    T.configure("v2" if SELECTION == "gate" else "v1")
    c, names, _ = T.corpus(Path(split_dir))
    sel = json.loads(T.SELECTION_FILE.read_text())[SELECTION][:clips]
    return H.sources_for(T, c, names, sel)


def hand_framing(pose, hand, w: int, h: int) -> dict:
    """Framing of the spelling hand in shoulder units and pixels: wrist offset from the shoulder centre, palm length,
    the median wrist position in pixels, and the share of frames with any hand point within 2% of the image edge."""
    P = np.asarray(pose, dtype=np.float64)[..., :2] * [w, h]
    hh = np.asarray(hand, dtype=np.float64)
    sw = float(np.nanmedian(np.linalg.norm(P[:, 11] - P[:, 12], axis=-1)))
    sc = np.nanmedian((P[:, 11] + P[:, 12]) / 2, axis=0)
    ok = np.isfinite(hh[..., :2]).all(axis=(1, 2))
    if not ok.any():
        return {}
    xy = hh[ok][..., :2] * [w, h]
    wr = np.median(xy[:, 0], axis=0)
    n = hh[ok][..., :2]
    edge = float(np.mean(((n < .02) | (n > .98)).any(axis=(1, 2))))
    return dict(wrist_dx_sh=float((wr[0] - sc[0]) / sw), wrist_dy_sh=float((wr[1] - sc[1]) / sw),
                palm_px=float(np.median(np.linalg.norm(xy[:, 9] - xy[:, 0], axis=-1))), wrist_x_px=float(wr[0]),
                wrist_y_px=float(wr[1]), edge=edge, present=float(ok.mean()))


def cmd_framing(args) -> int:
    work, arms = Path(args.work_dir), args.arms.split(",")
    acc = collections.defaultdict(list)
    for e, video, rec, pose, left, right, times, _ in sources(args.split_dir, args.clips):
        acc["source"].append(hand_framing(pose, _spelling(pose, left, right, rec["width"], rec["height"])[1], rec["width"],
                                          rec["height"]))
        for arm in arms:
            p2, l2, r2, w2, h2, _ = render_arrays(work, arm, video)
            acc[arm].append(hand_framing(p2, _spelling(p2, l2, r2, w2, h2)[1], w2, h2))
    out = {k: {q: float(np.median([x[q] for x in v if x])) for q in v[0]} for k, v in acc.items()}
    for k, v in acc.items():
        out[k]["edge_mean"] = float(np.mean([x["edge"] for x in v if x]))
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


def _oracle_side(d: Path, hand_wrist_norm: np.ndarray) -> str:
    """The oracle side ("left"/"right" key of oracle.npz) nearest the extracted spelling hand's wrist."""
    z = np.load(d / "oracle.npz")
    ok = np.isfinite(hand_wrist_norm).all(-1)
    best = {}
    for k in ("left", "right"):
        o = np.asarray(z[k])[: len(hand_wrist_norm), 0, :2]
        n = min(len(o), len(hand_wrist_norm))
        m = ok[:n]
        best[k] = float(np.median(np.linalg.norm(o[:n][m] - hand_wrist_norm[:n][m], axis=-1))) if m.any() else np.inf
    return min(best, key=best.get)


def cmd_camera_shift(args) -> int:
    """The v3qc camera: v3's selfie camera shifted in x, y (intrinsics and distance unchanged; the camera is shifted,
    never turned) so that the median over the calibration clips' frames of v3's projected spelling wrist equals RC0's
    (RC0's from its rig oracle; v3's from the rig's wrist in 3D, re-projected). Writes ``--camera-out``."""
    import avatar_v3_render_transfer as H
    from fingerspelling_render import project_selfie
    work = Path(args.work_dir)
    cams = H.cameras()
    cam = dict(cams["v3q"])
    rc0_px, v3_pts, rc0_palm, v3_mcp = [], [], [], []
    av = H._avatar("v3q")
    for e, video, rec, pose, left, right, times, state in sources(args.split_dir, args.clips):
        d0 = work / "rc0" / video.replace("/", "_").replace(":", "_")
        d1 = work / "v3q" / video.replace("/", "_").replace(":", "_")
        for d, sink in ((d0, "rc0"), (d1, "v3q")):
            p2, l2, r2, w2, h2, _ = render_arrays(work, sink, video)
            hand = _spelling(p2, l2, r2, w2, h2)[1]
            side = _oracle_side(d, hand[:, 0, :2])
            if sink == "rc0":
                oo = np.asarray(np.load(d / "oracle.npz")[side])[..., :2] * [cams["today_roll"]["width"], cams["today_roll"]["height"]]
                rc0_px.append(oo[:, 0])
                rc0_palm.append(np.linalg.norm(oo[:, 9] - oo[:, 0], axis=-1))
            else:
                motion = av.motion(state)[0]
                g = H.arm_globals("v3q", av, motion)
                hp = av.hand_points(g, side.capitalize())
                v3_pts.append(hp[:, 0])
                v3_mcp.append(hp[:, 9])
    rc0_px, v3_pts, v3_mcp = np.concatenate(rc0_px), np.concatenate(v3_pts), np.concatenate(v3_mcp)
    target = np.median(rc0_px, axis=0)
    palm_target = float(np.median(np.concatenate(rc0_palm)))
    before = np.median(project_selfie(v3_pts, cam), axis=0)
    loc = np.asarray(cam["location_source"], dtype=np.float64)

    def palm_px(l):
        c = dict(cam, location_source=l.tolist())
        return float(np.median(np.linalg.norm(project_selfie(v3_mcp, c) - project_selfie(v3_pts, c), axis=-1)))
    palm_before = palm_px(loc)
    for _ in range(40):
        if args.match_size:                          # move along the view axis so the palm's pixel size matches RC0's
            depth = float(np.median(loc[2] - v3_pts[:, 2]))
            loc[2] -= depth * (1. - palm_px(loc) / palm_target)
        now = np.median(project_selfie(v3_pts, dict(cam, location_source=loc.tolist())), axis=0)
        err = now - target
        depth = float(np.median(loc[2] - v3_pts[:, 2]))
        loc[0] += err[0] * depth / cam["focal_px"]                 # a point moves left when the camera moves right
        loc[1] -= err[1] * depth / cam["focal_px"]
        if np.abs(err).max() < 0.05 and (not args.match_size or abs(palm_px(loc) / palm_target - 1) < 1e-4):
            break
    after = np.median(project_selfie(v3_pts, dict(cam, location_source=loc.tolist())), axis=0)
    shift = loc - np.asarray(cam["location_source"])
    new = dict(cam, location_source=[float(v) for v in loc])
    new["distance"] = float(loc[2] - cam["face_centre_source"][2])
    new["placement"] = dict(cam.get("placement", {}), v3qc_shift=dict(
        rule=("v3's camera moved (not turned; intrinsics unchanged) in x, y and along the view axis so that the median "
              "projected spelling wrist AND the median palm length (wrist to middle MCP) in pixels over the rt-v1 calibration "
              "clips' frames equal RC0's (its rig oracle through its pinned camera)") if args.match_size else (
             "v3's camera shifted in x, y (not turned; intrinsics and distance unchanged) so that the median projected "
             "spelling wrist over the rt-v1 calibration clips' frames equals RC0's (its rig oracle through its pinned camera)"),
        clips=args.clips, frames=int(len(v3_pts)), shift_source_units=[float(v) for v in shift], match_size=args.match_size,
        palm_px_rc0=palm_target, palm_px_v3_before=palm_before, palm_px_v3_after=palm_px(loc),
        wrist_px_rc0=target.tolist(), wrist_px_v3_before=before.tolist(), wrist_px_v3_after=after.tolist()))
    for k in ("lens_mm", "focal_px", "hfov_deg", "width", "height") + (() if args.match_size else ("distance",)):
        assert new[k] == cam[k]
    Path(args.camera_out).write_text(json.dumps(dict(camera=new), indent=1) + "\n")
    print(json.dumps(new["placement"]["v3qc_shift"], indent=1))
    return 0


def cmd_render(args) -> int:
    """Render the selection's first ``--clips`` clips in the given arms, serially, quietly, one-thread encode (the read's
    own ``render_quiet``); no letters are read."""
    import avatar_v3q_read as R
    import avatar_v3_render_transfer as H
    import fingerspelling_render_transfer as T
    work, arms = Path(args.work_dir), args.arms.split(",")
    for n, (e, video, rec, pose, left, right, times, state) in enumerate(sources(args.split_dir, args.clips)):
        for arm in arms:
            d = R.clip_dir(work, arm, video)
            if (d / "render_info.json").exists():
                continue
            motion = H._avatar(R.HARNESS_ARM.get(arm, arm)).motion(state)[0]
            rec_ = R.render_quiet(arm, motion, d, times, args.blender)
            T.log(f"{video} {arm}: {'failed' if rec_.get('failed') else 'ok'} {rec_.get('blender_seconds')}")
    return 0


def render_arrays(work: Path, arm: str, video: str):
    import fingerspelling_render_transfer as T
    d = work / arm / video.replace("/", "_").replace(":", "_")
    return T.hol_arrays(sorted((d / "hol").glob("*.npz"))[0])


def cmd_ratios(args) -> int:
    work, arms = Path(args.work_dir), args.arms.split(",")
    per = collections.defaultdict(list)
    rows = []
    for e, video, rec, pose, left, right, times, _ in sources(args.split_dir, args.clips):
        _, hand = _spelling(pose, left, right, rec["width"], rec["height"])
        r = dict(clip=video, person=e.signer, source=chain_ratios(hand, rec["width"], rec["height"]))
        for arm in arms:
            p2, l2, r2, w2, h2, _ = render_arrays(work, arm, video)
            r[arm] = chain_ratios(_spelling(p2, l2, r2, w2, h2)[1], w2, h2)
        rows.append(r)
        for k in ("source", *arms):
            per[k].append(r[k])
    summary = {k: {d: float(np.median([x[d] for x in v if d in x])) for d in (*CHAINS, "thumbtip_indexmcp")}
               for k, v in per.items()}
    rel = {arm: {d: summary[arm][d] / summary["source"][d] for d in summary[arm]} for arm in arms}
    Path(args.out).write_text(json.dumps(dict(median=summary, over_source=rel, per_clip=rows), indent=1) + "\n")
    print(json.dumps(dict(median=summary, over_source=rel), indent=1))
    return 0


def runs(mask: np.ndarray) -> list:
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((start, i - 1))
            start = None
    return out


def cmd_presence(args) -> int:
    from signtranslator.data_engineering import fingerspelling_features as FF
    work, arms = Path(args.work_dir), args.arms.split(",")
    rows = []
    for e, video, rec, pose, left, right, times, _ in sources(args.split_dir, args.clips):
        slot, hand = _spelling(pose, left, right, rec["width"], rec["height"])
        src = FF.present(hand)
        r = dict(clip=video, person=e.signer, frames=len(src), source_present=float(src.mean()))
        for arm in arms:
            p2, l2, r2, w2, h2, tr = render_arrays(work, arm, video)
            s2, h2a = _spelling(p2, l2, r2, w2, h2)
            pr = FF.present(h2a)
            other = FF.present(np.asarray(r2 if s2 == "left" else l2))
            n = min(len(pr), len(src))
            lost = np.asarray(src[:n], bool) & ~np.asarray(pr[:n], bool)
            r[arm] = dict(slot=s2, present=float(pr.mean()), lost_frames=[int(i) for i in np.flatnonzero(lost)],
                          lost_runs=runs(lost), other_hand_present_on_lost=int(np.asarray(other[:n], bool)[lost].sum()))
        rows.append(r)
    tot = {arm: dict(frames=sum(r["frames"] for r in rows), lost=sum(len(r[arm]["lost_frames"]) for r in rows),
                     clips_with_loss=sum(bool(r[arm]["lost_frames"]) for r in rows)) for arm in arms}
    Path(args.out).write_text(json.dumps(dict(total=tot, per_clip=rows), indent=1) + "\n")
    print(json.dumps(tot, indent=1))
    for r in sorted(rows, key=lambda r: -len(r[arms[-1]]["lost_frames"]))[:8]:
        print(r["clip"], r["person"], r["frames"], {a: (len(r[a]["lost_frames"]), r[a]["lost_runs"][:6]) for a in arms})
    return 0


def letter_geometry(hand: np.ndarray, w: int, h: int) -> dict | None:
    """Median over frames of letter-shape measures (2D pixels over the palm length): thumb tip to index MCP, thumb tip to
    wrist, thumb extension (MCP 2 to tip 4), pinky extension (17 to 20), index extension (5 to 8), thumb tip to pinky MCP,
    and the angle between the thumb (2->4) and the index metacarpal (0->5)."""
    xy = hand[..., :2] * np.array([w, h])
    ok = np.isfinite(xy).all(axis=(1, 2))
    if not ok.any():
        return None
    xy = xy[ok]
    palm = np.linalg.norm(xy[:, 9] - xy[:, 0], axis=-1)
    d = lambda a, b: np.linalg.norm(xy[:, a] - xy[:, b], axis=-1) / palm        # noqa: E731
    t, m = xy[:, 4] - xy[:, 2], xy[:, 5] - xy[:, 0]
    ang = np.degrees(np.arccos(np.clip((t * m).sum(-1) / np.linalg.norm(t, axis=-1) / np.linalg.norm(m, axis=-1), -1, 1)))
    return dict(frames=int(ok.sum()), thumbtip_indexmcp=float(np.median(d(4, 5))), thumbtip_wrist=float(np.median(d(4, 0))),
                thumb_ext=float(np.median(d(2, 4))), pinky_ext=float(np.median(d(17, 20))),
                index_ext=float(np.median(d(5, 8))), thumbtip_pinkymcp=float(np.median(d(4, 17))),
                thumb_index_angle=float(np.median(ang)))


def cmd_letters(args) -> int:
    """Letter-shape measures inside each aligned letter span (v2 alignment on the source, no margins) of the given
    letters, for the source, each arm's extraction and each arm's parity oracle."""
    import avatar_v3_render_transfer as H
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import hand_transfer_test as HTT
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.data_engineering import fingerspelling_v3 as F3
    work, arms, want = Path(args.work_dir), args.arms.split(","), set(args.letters)
    v2 = V3.load_v2_checkpoint(L1.r2_store(), "cpu")
    rows = []
    for e, video, rec, pose, left, right, times, _ in sources(args.split_dir, args.clips):
        x = FF.features_v2(pose, left, right, rec["width"], rec["height"], float(rec["fps"]), times=times, lowpass_hz=12.0)[0]
        a = HTT.align(v2, x, e.prompt)
        if a is None or a[1] > .2:
            continue
        spans, _, text = a
        views = {"source": (pose, left, right, rec["width"], rec["height"], times, float(rec["fps"]))}
        for arm in arms:
            p2, l2, r2, w2, h2, tr = render_arrays(work, arm, video)
            fps = float(1 / np.median(np.diff(tr)))
            views[arm] = (p2, l2, r2, w2, h2, tr, fps)
            d = work / arm / video.replace("/", "_").replace(":", "_")
            o = H.oracle_arrays(d, p2, l2, r2, w2, h2, tr, H.ORACLE_FILES["mesh"])
            views[f"{arm}_oracle"] = (o[0], o[1], o[2], w2, h2, tr, fps)
        for k, ch in enumerate(text):
            if ch not in want:
                continue
            lo, hi = F3.crop_window(spans, k, k, 0, 0)
            t0, t1 = lo / FF.TARGET_FPS, hi / FF.TARGET_FPS
            row = dict(clip=video, person=e.signer, letter=ch, k=k)
            for name, (p_, l_, r_, w_, h_, tt, fps) in views.items():
                c = F3.crop_landmarks(p_, l_, r_, tt, fps, t0, t1)
                if c is None:
                    continue
                slot = FF.canonical_v2(p_, l_, r_, w_, h_)["slot"]
                row[name] = letter_geometry(np.asarray(c[1] if slot == "left" else c[2], dtype=np.float64), w_, h_)
            rows.append(row)
    keys = ["source", *arms, *(f"{a}_oracle" for a in arms)]
    summ = {}
    for ch in sorted(want):
        rs = [r for r in rows if r["letter"] == ch]
        summ[ch.upper()] = dict(n=len(rs), **{k: {m: float(np.median([r[k][m] for r in rs if r.get(k)]))
                                                  for m in ("thumbtip_indexmcp", "thumbtip_wrist", "thumb_ext", "pinky_ext",
                                                            "index_ext", "thumbtip_pinkymcp", "thumb_index_angle")}
                                               for k in keys if any(r.get(k) for r in rs)})
    Path(args.out).write_text(json.dumps(dict(summary=summ, rows=rows), indent=1) + "\n")
    for ch, v in summ.items():
        print(ch, v["n"])
        for k in keys:
            if k in v:
                print(f"  {k:<11}", {m: round(x, 3) for m, x in v[k].items()})
    return 0


def cmd_compare(args) -> int:
    """Join two development reads crop by crop (same clips, same crop order; renders deterministic): the first's
    candidate as ``v3q``, the second's as ``v3qc``; RC0's readings must agree crop for crop (reported)."""
    import avatar_v2_render_transfer as V2H
    a, b = (json.loads(Path(f).read_text()) for f in (args.first, args.second))
    ra, rb = a["per_crop"], b["per_crop"]
    same_order = len(ra) == len(rb) and all((x["clip"], x["letter"]) == (y["clip"], y["letter"]) for x, y in zip(ra, rb))
    if not same_order:
        raise SystemExit("the two reads do not have the same crops in the same order")
    rows = [dict(person=y["person"], clip=y["clip"], letter=y["letter"],
                 read=dict(source=y["read"]["source"], rc0=y["read"]["rc0"], rc0_first=x["read"]["rc0"],
                           v3q=x["read"]["v3q"], v3qc=y["read"]["v3q"])) for x, y in zip(ra, rb)]
    ok = lambda r, k: float(r["read"][k] == r["letter"])                     # noqa: E731
    out = dict(crops=len(rows), rc0_reads_identical=sum(r["read"]["rc0"] == r["read"]["rc0_first"] for r in rows),
               accuracy={k: V2H.person_bootstrap(rows, lambda r, k=k: ok(r, k)) for k in ("source", "rc0", "v3q", "v3qc")},
               v3qc_minus_rc0=V2H.person_bootstrap(rows, lambda r: ok(r, "v3qc") - ok(r, "rc0")),
               v3qc_minus_v3q=V2H.person_bootstrap(rows, lambda r: ok(r, "v3qc") - ok(r, "v3q")),
               per_letter={ch.upper(): dict(n=sum(r["letter"] == ch for r in rows), **{
                   k: round(float(np.mean([ok(r, k) for r in rows if r["letter"] == ch])), 3) for k in ("rc0", "v3q", "v3qc")})
                   for ch in "abcdefghijklmnopqrstuvwxyz" if any(r["letter"] == ch for r in rows)},
               confusions={k: collections.Counter(f"{r['letter'].upper()}->{r['read'][k].upper() or '-'}" for r in rows
                                                  if r["read"][k] != r["letter"]).most_common(12) for k in ("rc0", "v3q", "v3qc")})
    fa = {(f["clip"]): f for f in a["per_clip_full"]}
    full = [dict(f, v3q_first=fa[f["clip"]]["v3q_cer"]) for f in b["per_clip_full"] if f["clip"] in fa]
    out["full_cer"] = dict(rc0=float(np.mean([f["rc0_cer"] for f in full])), v3q=float(np.mean([f["v3q_first"] for f in full])),
                           v3qc=float(np.mean([f["v3q_cer"] for f in full])), clips=len(full))
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "per_letter"}, indent=1, default=float))
    print({k: v for k, v in out["per_letter"].items() if v["n"] >= 8})
    return 0


def cmd_v2frames(args) -> int:
    """Where frozen v2's whole-clip errors sit. Per token of the prompt, its territory from v2's forced alignment on the
    source (``lo``..``hi``, a partition of the clip): whether each arm's greedy per-frame path emits the token there
    (hit), nothing (lost) or only other labels (misread); and every emission of a wrong label, as ``wrong_core`` (within
    a quarter of the territory's width of the source's emission peak: the hold) or ``wrong_edge`` (towards a neighbour:
    the transition)."""
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import hand_transfer_test as HTT
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.models.fingerspelling_ctc import BLANK, encode
    work, arms = Path(args.work_dir), args.arms.split(",")
    v2 = V3.load_v2_checkpoint(L1.r2_store(), "cpu")
    tally = {a: collections.Counter() for a in arms}
    per_clip = []
    for e, video, rec, pose, left, right, times, _ in sources(args.split_dir, args.clips):
        x = FF.features_v2(pose, left, right, rec["width"], rec["height"], float(rec["fps"]), times=times, lowpass_hz=12.0)[0]
        a = HTT.align(v2, x, e.prompt)
        if a is None or a[1] > .2:
            continue
        spans = a[0]
        ids, _ = encode(e.prompt)
        row = dict(clip=video, person=e.signer)
        for arm in arms:
            p2, l2, r2, w2, h2, tr = render_arrays(work, arm, video)
            xr = FF.features_v2(p2, l2, r2, w2, h2, float(1 / np.median(np.diff(tr))), times=tr, lowpass_hz=12.0)[0]
            best = V3.batched_log_probs(v2, {0: xr}, "cpu")[0].argmax(-1)
            c = collections.Counter()
            owner = np.full(len(best), -1)
            for k, sp in enumerate(spans):
                owner[int(sp["lo"]):int(sp["hi"]) + 1] = k
            for k, sp in enumerate(spans):                     # each token's territory [lo, hi] (a partition of the clip)
                lo, hi = int(sp["lo"]), int(min(sp["hi"], len(best) - 1))
                lab = {int(v) for v in best[lo:hi + 1] if v != BLANK}
                c["hit" if ids[k] in lab else ("lost" if not lab else "misread")] += 1
            prev = BLANK
            for f, v in enumerate(best):                       # every emission start of a wrong label
                if v != BLANK and v != prev and 0 <= owner[f] < len(spans) and int(v) != ids[owner[f]]:
                    sp = spans[owner[f]]
                    width = max(1, int(sp["hi"]) - int(sp["lo"]))
                    c["wrong_core" if abs(f - int(sp["peak"])) <= .25 * width else "wrong_edge"] += 1
                prev = v
            tally[arm].update(c)
            row[arm] = dict(c)
        per_clip.append(row)
    out = dict(total={a: dict(t) for a, t in tally.items()}, per_clip=per_clip)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["total"], indent=1))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("ratios", cmd_ratios), ("presence", cmd_presence), ("letters", cmd_letters),
                     ("framing", cmd_framing), ("render", cmd_render), ("camera-shift", cmd_camera_shift),
                     ("v2frames", cmd_v2frames)):
        c = sub.add_parser(name)
        c.add_argument("--split-dir", required=True)
        c.add_argument("--work-dir", required=True)
        c.add_argument("--arms", default="rc0,v3q")
        c.add_argument("--clips", type=int, default=40)
        c.add_argument("--out", required=True)
        c.add_argument("--letters", default="yil")
        c.add_argument("--selection", default="gate", choices=("gate", "calibration"))
        c.add_argument("--camera-out", default=str(ROOT / "reports" / "avatar_v3qc_selfie_camera.json"))
        c.add_argument("--match-size", action="store_true", help="camera-shift: also match RC0's palm size in pixels")
        c.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
        c.set_defaults(func=fn)
    c = sub.add_parser("compare")
    c.add_argument("--first", required=True)
    c.add_argument("--second", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--split-dir")
    c.set_defaults(func=cmd_compare, selection="gate")
    args = p.parse_args(argv)
    global SELECTION
    SELECTION = args.selection
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
