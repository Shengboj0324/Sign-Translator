"""Does some MediaPipe extraction configuration reproduce the 2023 competition's landmarks? (data only: no model)

    fingerspelling_extractor_match_search.py subset  --config CFG --work DIR [--clips 40]
    fingerspelling_extractor_match_search.py extract --work DIR --name NAME --python VENV_PY --variant JSON [--workers 4]
    fingerspelling_extractor_match_search.py compare --work DIR --name NAME [--hands-pose-from BASE]
    fingerspelling_extractor_match_search.py report  --work DIR --out FILE.json

**Material.** Only the parity person: FSboard dev signer ``0ba8``'s dev videos and competition participant 241's
copies of the same recordings (``fingerspelling_l1_v2.parity_pairs``, Route A). No other signer is opened.

**subset**: pairs every 0ba8 dev clip with 241's single sequence of the same phrase, runs the parity diagnosis
(``fingerspelling_l1_v2_parity.pair_row``) on the stored extraction (``fsboard-v1-devvideo-holistic-v1``: legacy
Holistic 0.10.14, model_complexity 1, rotation auto), keeps the aligned same-clip pairs and takes ``--clips`` of them,
evenly spaced in name order. For each it stores the competition copy, the annotation window and the **fixed
alignment** found on the stored extraction (competition frame j <-> decoded clip frame i), so every configuration is
compared on the same frame pairs; the video is fetched to ``DIR/videos``.

**extract** runs ``scripts/fingerspelling_extractor_variants.py`` (isolated venv, ``-I``) with one variant on the
subset's videos (whole clips, as the stored extraction).

**compare** reads one configuration's extraction against the competition copies:
- ``parity``: the parity script's own per-pair diagnosis (free best offset, features_v2 units), summarised as it does;
- ``fixed`` (the same frame pairs for every configuration): spelling-hand presence of ours and of the copy on the
  overlapped frames, their agreement, the per-joint error in features_v2 hand units (wrist-relative), centroid-centred
  and after a similarity fit, and the raw image-space hand error in pixels of the portrait frame (1836 x 3264), on
  frames where both hold the copy's slot; the high-frequency share of hand speed of both.
``--hands-pose-from BASE`` takes pose and face from configuration BASE (Hands-only solutions have no pose).

**report** collects every configuration's summary into one JSON.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import fingerspelling_l1 as L1  # noqa: E402
import fingerspelling_l1_v2 as V2  # noqa: E402
import fingerspelling_l1_v2_parity as PAR  # noqa: E402
from signtranslator.data_engineering import fingerspelling_features as FF  # noqa: E402
from signtranslator.data_engineering import fsboard as FSB  # noqa: E402

VIDEOS = "acquisition/2026-10-17-v1/fsboard-v1-devvideo/daun_v3-train/"
SIGNER = "0ba8"
RUNNER = ROOT / "scripts" / "fingerspelling_extractor_variants.py"
SL = PAR.SL
PORTRAIT = np.array([1836.0, 3264.0])


def cut(z, e):
    """Our extraction cut to the annotation window (as parity_pairs): (pose, left, right, times, w, h), kept indices."""
    t = e["clipStartTimeS"] + np.asarray(z["times"], dtype=np.float64) - e["annotationStartTimeS"]
    keep = (t >= 0) & (t <= e["annotationEndTimeS"] - e["annotationStartTimeS"] + 1 / 60)
    p2, l2, r2 = FF.from_holistic_array(np.asarray(z["holistic"], dtype=np.float32)[keep])
    w, h = (int(v) for v in z["size"])
    return (p2, l2, r2, t[keep], w, h), np.flatnonzero(keep)


def cmd_subset(args) -> int:
    work = Path(args.work)
    (work / "videos").mkdir(parents=True, exist_ok=True)
    d = dict(L1.load_config(args.config)["data"])
    store = L1.r2_store()
    meta = {e["clipFilename"]: e for e in json.loads(store.get(V2.FSBOARD_METADATA))}
    names = sorted(k.rsplit("/", 1)[1] for k in store.list(V2.DEV_VIDEO_HOLISTIC) if k.endswith(".npz"))
    if any(not n.startswith(SIGNER + "_") for n in names):
        raise SystemExit("ALERT the stored extraction holds another signer")
    source = {}
    for k in sorted(store.list(L1.cache_prefix(d["studies"][0], "train", d.get("cache_root")))):
        if not k.endswith(".npz"):
            continue
        idx = FSB.read_index(store.get(k))["clips"]
        if not any(r["signer_id"] == V2.PARITY_PARTICIPANT for r in idx):
            continue
        shard = FSB.CachedShard.from_bytes(store.get(k))
        for i, r in enumerate(idx):
            if r["signer_id"] == V2.PARITY_PARTICIPANT:
                rec, sp, sl, sr = shard.clip(i)
                source.setdefault(V2.norm(r["prompt"]), []).append(
                    dict(video_name=rec["video_name"], pose=sp, left=sl, right=sr, times=shard.times(i),
                         width=rec["width"], height=rec["height"]))
    aligned = []
    counts = dict(candidates=0, not_same_clip=0, same_clip=0, aligned=0)
    for n in names:
        e = meta.get(n[:-4] + ".mp4")
        hits = source.get(V2.norm(e["phrase"]), []) if e else []
        if len(hits) != 1:
            continue
        counts["candidates"] += 1
        src = hits[0]
        z = np.load(__import__("io").BytesIO(store.get(V2.DEV_VIDEO_HOLISTIC + n)))
        o, kept = cut(z, e)
        s = (src["pose"], src["left"], src["right"], src["times"], src["width"], src["height"])
        if len(s[2]) < V2.G0_SAME_CLIP_SHARE * len(o[2]):
            counts["not_same_clip"] += 1
            continue
        counts["same_clip"] += 1
        row, _ = PAR.pair_row(o, s)
        if not row.get("aligned"):
            continue
        counts["aligned"] += 1
        # competition frame j <-> our cut frame j + k <-> decoded clip frame kept[j + k]
        k = row["offset"]
        j = np.arange(len(s[2]))
        ok = (j + k >= 0) & (j + k < len(kept))
        aligned.append(dict(name=n[:-4], meta=e, src=src, offset=k, src_frames=j[ok], clip_frames=kept[j[ok] + k]))
    pick = np.unique(np.round(np.linspace(0, len(aligned) - 1, min(args.clips, len(aligned)))).astype(int))
    subset = [aligned[i] for i in pick]
    for p in subset:
        path = work / "videos" / f"{p['name']}.mp4"
        if not path.exists():
            path.write_bytes(store.get(VIDEOS + p["name"] + ".mp4"))
    with open(work / "subset.pkl", "wb") as f:
        pickle.dump(subset, f)
    (work / "subset.json").write_text(json.dumps(dict(counts=counts, clips=[p["name"] for p in subset]), indent=1))
    print(json.dumps(dict(counts=counts, subset=len(subset))))
    return 0


def load_subset(work: Path):
    with open(work / "subset.pkl", "rb") as f:
        return pickle.load(f)


def cmd_extract(args) -> int:
    work = Path(args.work)
    out = work / "ext" / args.name
    out.mkdir(parents=True, exist_ok=True)
    variant = json.loads(args.variant)
    start = variant.pop("start_at", None)       # "competition": the graph starts on the copy's first frame
    jobs = [dict(video=str((work / "videos" / f"{p['name']}.mp4").resolve()), out=str((out / f"{p['name']}.npz").resolve()),
                 variant=dict(variant), **({"first_frame": max(0, int(p["clip_frames"][0] - p["src_frames"][0]))}
                                     if start == "competition" else {}))
            for p in load_subset(work)]
    if start:
        variant["start_at"] = start
    (out / "variant.json").write_text(json.dumps(dict(variant=variant, python=args.python), indent=1))
    (out / "jobs.json").write_text(json.dumps(jobs, indent=1))
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1")
    proc = subprocess.run(["nice", "-n", "10", args.python, "-I", str(RUNNER), "--jobs", str(out / "jobs.json"),
                           "--workers", str(args.workers), "--info", str(out / "info.json")],
                          capture_output=True, text=True, env=env)
    results = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    bad = [r for r in results if r["status"] not in ("written", "present")]
    if proc.returncode != 0 or len(results) != len(jobs) or bad:
        raise SystemExit(f"extraction failed ({proc.returncode}): {bad} {proc.stderr[-3000:]}")
    print(json.dumps(dict(name=args.name, clips=len(results),
                          seconds=sum(r.get("seconds", 0) for r in results))))
    return 0


def presence(slot_hand):
    return np.isfinite(slot_hand).all(axis=(1, 2))


def similarity_residual(x, y):
    x0, y0 = x - x.mean(0), y - y.mean(0)
    u, s, vt = np.linalg.svd(y0.T @ x0)
    scale = s.sum() / max((y0 ** 2).sum(), 1e-12)
    return float(np.linalg.norm(x0 - scale * y0 @ (u @ vt), axis=1).mean())


def fixed_row(p, z):
    """Metrics on the fixed frame pairs (competition frame <-> decoded clip frame) for one clip."""
    H = np.asarray(z["holistic"], dtype=np.float32)
    clip = p["clip_frames"]
    valid = clip < len(H)
    jf, cf = p["src_frames"][valid], clip[valid]
    src, e = p["src"], p["meta"]
    w, h = (int(v) for v in z["size"])
    pose_o, left_o, right_o = FF.from_holistic_array(H)
    # the copy's spelling-hand slot (canonical decision on the copy), the same slot read from ours
    cs = FF.canonical(src["pose"], src["left"], src["right"], src["width"], src["height"])
    slot = cs["slot"]
    so = (left_o if slot == "left" else right_o)[cf][..., :2]
    ss = (src["left"] if slot == "left" else src["right"])[jf][..., :2]
    po, ps = presence(so), presence(ss)
    both = po & ps
    row = dict(slot=slot, overlap=int(len(jf)), present_ours=float(po.mean()), present_src=float(ps.mean()),
               agree=float((po == ps).mean()), both=int(both.sum()),
               present_either_ours_only=float((po & ~ps).mean()), present_src_only=float((ps & ~po).mean()))
    if both.sum() >= 10:
        a, b = so[both] * PORTRAIT, ss[both] * PORTRAIT                 # pixels of the portrait frame
        hand_units = np.linalg.norm(a[:, 5] - a[:, 0], axis=1)        # our wrist -> index MCP, pixels
        raw_px = np.linalg.norm(a - b, axis=-1)                       # (F, 21)
        row["raw_px_median"] = float(np.median(raw_px))
        row["raw_wrist_px_median"] = float(np.median(raw_px[:, 0]))
        row["hand_px_median"] = float(np.median(hand_units))
        rel_a = (a - a[:, :1]) / hand_units[:, None, None]
        rel_b = (b - b[:, :1]) / hand_units[:, None, None]
        row["per_joint_wrist_rel"] = float(np.median(np.linalg.norm(rel_a - rel_b, axis=-1)))
        ca, cb = rel_a - rel_a.mean(1, keepdims=True), rel_b - rel_b.mean(1, keepdims=True)
        row["per_joint_centred"] = float(np.median(np.linalg.norm(ca - cb, axis=-1)))
        row["similarity_residual"] = float(np.median([similarity_residual(x, y) for x, y in zip(rel_a, rel_b)]))
        row["image_err_hand_units"] = float(np.median(raw_px / hand_units[:, None]))
        # exact-ness: share of frames where every joint is within 2 pixels
        row["frames_within_2px"] = float(np.mean(raw_px.max(axis=1) <= 2.0))
    # pose (25 points kept by the copy): face points 0-10 and shoulders 11-12, pixels, on frames with both poses
    pa, pb = pose_o[cf][:, :25, :2] * PORTRAIT, src["pose"][jf][:, :25, :2] * PORTRAIT
    pm = np.isfinite(pa[:, 0]).all(-1) & np.isfinite(pb[:, 0]).all(-1)
    row["pose_present_ours"], row["pose_present_src"] = float(np.isfinite(pa[:, 0, 0]).mean()), float(np.isfinite(pb[:, 0, 0]).mean())
    if pm.sum() >= 10:
        pd_ = np.linalg.norm(pa[pm] - pb[pm], axis=-1)
        row["pose_face_px"] = float(np.median(pd_[:, :11]))
        row["pose_shoulder_px"] = float(np.median(pd_[:, 11:13]))
        row["pose_face_frames_within_4px"] = float(np.mean(pd_[:, :11].max(axis=1) <= 4.0))
    if both.sum() >= 10:
        row["hand_frames_within_4px"] = float(np.mean(raw_px.max(axis=1) <= 4.0))
    # jitter on each side's own track over the overlap (hand-unit normalised speed of the centroid-centred shape)
    for tag, track in (("ours", so), ("src", ss)):
        pres = presence(track)
        sp = np.full(len(track), np.nan)
        rel = (track - track[:, :1]) * PORTRAIT
        scale = np.linalg.norm(rel[:, 5], axis=1)
        shape = rel / np.where(scale > 0, scale, np.nan)[:, None, None]
        d = np.linalg.norm(np.diff(shape, axis=0), axis=-1).mean(-1)
        ok = pres[1:] & pres[:-1]
        sp[1:][ok] = d[ok]
        row[f"step_{tag}"] = float(np.nanmedian(sp)) if ok.sum() > 5 else None
        row[f"hf_{tag}"] = PAR.hf_share(np.where(np.isnan(sp), np.nanmean(sp) if ok.any() else 0, sp)) if ok.sum() > 16 else None
    return row


def q(vals):
    v = [x for x in vals if x is not None]
    return [float(np.percentile(v, pc)) for pc in (10, 50, 90)] if v else None


def pseudo_source(p, npz) -> dict:
    """Another of our extractions in the copy's place: its frames at the copy's positions (the fixed frame pairs), the
    rest NaN, so the copy's length and frame mapping are kept (the cross-build or cross-setting floor)."""
    H = np.asarray(np.load(npz)["holistic"], dtype=np.float32)
    n = len(p["src"]["times"])
    pose, left, right = (np.full((n,) + a.shape[1:], np.nan, np.float32) for a in
                         (p["src"]["pose"], p["src"]["left"], p["src"]["right"]))
    ok = p["clip_frames"] < len(H)
    jf, cf = p["src_frames"][ok], p["clip_frames"][ok]
    pose[jf] = H[cf, 478:478 + pose.shape[1]]
    left[jf], right[jf] = H[cf, 511:532], H[cf, 532:553]
    return dict(p["src"], pose=pose, left=left, right=right)


def cmd_compare(args) -> int:
    work = Path(args.work)
    ext = work / "ext" / args.name
    rows_par, rows_fix, src_all = [], [], []
    for p in load_subset(work):
        z = dict(np.load(ext / f"{p['name']}.npz"))
        if args.hands_pose_from:
            base = np.load(work / "ext" / args.hands_pose_from / f"{p['name']}.npz")
            H = np.asarray(z["holistic"], dtype=np.float32).copy()
            B = np.asarray(base["holistic"], dtype=np.float32)
            n = min(len(H), len(B))
            H, B = H[:n], B[:n]
            H[:, :511] = B[:, :511]
            z["holistic"], z["times"] = H, np.asarray(z["times"])[:n]
        if args.as_source:
            p = dict(p, src=pseudo_source(p, work / "ext" / args.as_source / f"{p['name']}.npz"))
        src = p["src"]
        o, _ = cut(z, p["meta"])
        s = (src["pose"], src["left"], src["right"], src["times"], src["width"], src["height"])
        row, Bf = PAR.pair_row(o, s)
        if Bf is not None:
            src_all.append(Bf)
        rows_par.append(row)
        fr = fixed_row(p, z)
        fr["name"] = p["name"]
        rows_fix.append(fr)
    par = PAR.summarise(rows_par, src_all)
    pj = par.get("per_joint_median")
    keys = ("present_ours", "present_src", "agree", "raw_px_median", "raw_wrist_px_median", "hand_px_median",
            "per_joint_wrist_rel", "per_joint_centred", "similarity_residual", "image_err_hand_units",
            "frames_within_2px", "hand_frames_within_4px", "step_ours", "step_src", "hf_ours", "hf_src",
            "pose_present_ours", "pose_face_px", "pose_shoulder_px", "pose_face_frames_within_4px")
    fixed = {k: q([r.get(k) for r in rows_fix]) for k in keys}
    fixed["pooled_present_ours"] = float(np.average([r["present_ours"] for r in rows_fix],
                                                    weights=[r["overlap"] for r in rows_fix]))
    fixed["pooled_present_src"] = float(np.average([r["present_src"] for r in rows_fix],
                                                   weights=[r["overlap"] for r in rows_fix]))
    fixed["pooled_agree"] = float(np.average([r["agree"] for r in rows_fix], weights=[r["overlap"] for r in rows_fix]))
    variant = json.loads((ext / "variant.json").read_text())
    info = json.loads((ext / "info.json").read_text()) if (ext / "info.json").exists() else {}
    secs = []
    for p in load_subset(work):
        with np.load(ext / f"{p['name']}.npz") as zz:
            secs.append(float(zz["seconds"]) if "seconds" in zz.files else float("nan"))
    summary = dict(name=args.name, variant=variant["variant"], mediapipe=info.get("mediapipe"),
                   hands_pose_from=args.hands_pose_from, clips=len(rows_fix), seconds=float(np.sum(secs)),
                   parity=dict(aligned=par["aligned"], per_joint_mean_of_joint_medians=float(np.mean(pj)) if pj else None,
                               **{k: par[k] for k in ("present_ours", "present_src", "detect_disagree", "gap_hand",
                                                      "gap_wrist", "procrustes_residual", "raw_centred", "dtw_hand",
                                                      "hf_ours", "hf_src", "speed_corr", "slot_agreement")}),
                   fixed=fixed)
    summary["as_source"] = args.as_source
    path = ext / (f"summary-{args.tag}.json" if args.tag else "summary.json")
    path.write_text(json.dumps(dict(summary=summary, rows_fixed=rows_fix, rows_parity=rows_par), indent=1, default=float))
    print(json.dumps(summary, default=float))
    return 0


def cmd_report(args) -> int:
    work = Path(args.work)
    out = {}
    for s in sorted((work / "ext").glob("*/summary*.json")):
        tag = s.stem[len("summary-"):] if s.stem.startswith("summary-") else None
        out[s.parent.name + (f"@{tag}" if tag else "")] = json.loads(s.read_text())["summary"]
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(len(out))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("subset")
    c.add_argument("--config", required=True)
    c.add_argument("--work", required=True)
    c.add_argument("--clips", type=int, default=40)
    c.set_defaults(func=cmd_subset)
    c = sub.add_parser("extract")
    c.add_argument("--work", required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--python", required=True)
    c.add_argument("--variant", default="{}")
    c.add_argument("--workers", type=int, default=4)
    c.set_defaults(func=cmd_extract)
    c = sub.add_parser("compare")
    c.add_argument("--work", required=True)
    c.add_argument("--name", required=True)
    c.add_argument("--hands-pose-from")
    c.add_argument("--as-source", help="compare against another configuration in the copy's place (a floor)")
    c.add_argument("--tag", help="summary file suffix (summary-TAG.json)")
    c.set_defaults(func=cmd_compare)
    c = sub.add_parser("report")
    c.add_argument("--work", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_report)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
