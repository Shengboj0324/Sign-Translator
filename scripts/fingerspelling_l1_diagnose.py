"""Diagnosis of instrument L1 v1's cross-domain failure (G5) and no-hand failure (G3a); input to the L1 v2 design.

    fingerspelling_l1_diagnose.py stats   --cache-dir DIR --g5 SPANS.npz --out FILE [--train-sample 4000]
    fingerspelling_l1_diagnose.py probes  --cache-dir DIR --checkpoint PT --out FILE [--dev-limit 2000]
    fingerspelling_l1_diagnose.py extractor-compare --map MAP.json --cache-dir DIR --holistic-dir DIR --out FILE
                                          [--checkpoint PT]

**What each command reads (the instrument's integrity depends on this).**

- ``stats``: FSboard *train* cache files (train and dev signers; test files are refused) and the G5 landmark set.
  Landmark **distribution statistics only**: no model is loaded and no reading or error rate is computed on G5.
  Nothing per span is written (pooled figures and per-signer medians only; no word, gloss or clip name).
- ``probes``: FSboard **dev signers** only (the hashed 8% of train signers L1 v1 used for checkpoint choice). Runs the
  v1 checkpoint on dev clips under transformations that imitate the measured G5 conditions (speed, tight word cuts,
  body-frame shifts, small-hand noise, no hand), to see which of them the model cannot survive. Never touches G5.
- ``extractor-compare``: FSboard dev-signer videos run through our extractor (legacy Holistic 0.10.14, display
  rotation applied) against FSboard's released landmarks for the same clips, frame-aligned by timestamp: per-joint
  error after L1's own canonicalisation, detection, chirality; with ``--checkpoint``, L1's CER on both versions
  (rule section 5(e): >= 200 clips, gap <= 0.05).

FSboard (Georg et al., arXiv 2407.15806), (c) 2025 Google, CC BY 4.0. ASLLRP: research use only, never published; the
outputs of this script hold pooled numbers only.
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from signtranslator.data_engineering import fingerspelling_features as FF  # noqa: E402
from signtranslator.data_engineering import fsboard as FSB  # noqa: E402

LETTERS = "abcdefghijklmnopqrstuvwxyz"
TIPS = (4, 8, 12, 16, 20)


# ---- per-clip landmark statistics (no model) --------------------------------------------------------------------------

def body_frame(pose_px: np.ndarray, chain: int):
    """Centre, shoulder width and x-reflection exactly as :func:`FF.canonical` computes them (pixel units)."""
    dom, other = FF.POSE_CHAINS[chain], FF.POSE_CHAINS[1 - chain]
    sd, so = pose_px[:, dom[0]], pose_px[:, other[0]]
    ok = np.isfinite(sd).all(axis=1) & np.isfinite(so).all(axis=1)
    if not ok.any():
        return None
    centre = np.median((sd[ok] + so[ok]) / 2, axis=0)
    width = float(np.median(np.linalg.norm(sd[ok, :2] - so[ok, :2], axis=1)))
    mirrored = bool(np.median(sd[ok, 0] - so[ok, 0]) > 0)
    return centre, max(width, 1e-6), np.array([-1. if mirrored else 1., 1., 1.])


def _q(a, qs=(10, 50, 90)):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return [float(np.percentile(a, q)) for q in qs] if len(a) else [None] * len(qs)


def clip_stats(pose, left, right, width, height, fps, times, prompt) -> dict:
    """Landmark statistics of one clip (all in L1's canonical frame unless named in pixels)."""
    pose = FF.resample_landmarks(pose[:, :25], fps, times=times)
    left = FF.resample_landmarks(left, fps, times=times)
    right = FF.resample_landmarks(right, fps, times=times)
    c = FF.canonical(pose, left, right, width, height)
    t = len(pose)
    has = c["present"]
    other = right if c["slot"] == "left" else left
    has_other = FF.present(other)
    px = FF._pixels(pose, width, height)
    bf = body_frame(px, c["chain"])
    out = dict(frames=t, seconds=t / FF.TARGET_FPS, width=int(width), height=int(height), fps=float(fps),
               aspect=float(height) / float(width), slot=c["slot"], mirrored=c["mirrored"],
               dom_present=float(has.mean()) if t else 0., other_present=float(has_other.mean()) if t else 0.,
               both_present=float((has & has_other).mean()) if t else 0.,
               shoulder_px=c["shoulder_width"], hand_px=c["hand_scale"],
               hand_over_shoulder=c["hand_scale"] / c["shoulder_width"],
               shoulder_px_over_image_width=c["shoulder_width"] / width)
    sh = pose[:, [11, 12], :2]
    out["shoulders_in_frame"] = float(np.mean(((sh >= 0) & (sh <= 1)).all(axis=(1, 2))))
    pw = pose[:, FF.POSE_CHAINS[c["chain"]][2], :2]
    out["pose_wrist_in_frame"] = float(np.mean(((pw >= 0) & (pw <= 1)).all(axis=1)))
    if bf is not None:
        centre, ws, reflect = bf

        def body(p):
            return (p - centre) / ws * reflect
        nose = body(px[:, 0])
        out["nose_y"] = float(np.nanmedian(nose[:, 1]))
        out["nose_x"] = float(np.nanmedian(nose[:, 0]))
    wrist = c["wrist"][has]
    if len(wrist):
        out["wrist_x"], out["wrist_y"] = (float(v) for v in np.median(wrist[:, :2], axis=0))
        out["wrist_y_range"] = float(np.ptp(wrist[:, 1])) if len(wrist) > 1 else 0.
        out["wrist_x_range"] = float(np.ptp(wrist[:, 0])) if len(wrist) > 1 else 0.
        if bf is not None:
            out["wrist_minus_nose_y"] = out["wrist_y"] - out["nose_y"]
        arm = c["arm"]
        out["elbow_x"], out["elbow_y"] = (float(v) for v in np.nanmedian(arm[:, 1, :2], axis=0))
        out["posewrist_to_handwrist"] = float(np.nanmedian(np.linalg.norm(arm[has, 2, :2] - c["wrist"][has, :2], axis=1)))
        h = c["hand"][has][..., :2]
        v = h[:, 9] - h[:, 0]
        out["hand_angle_deg"] = float(np.degrees(np.median(np.arctan2(v[:, 0], -v[:, 1]))))
        out["tip_spread"] = float(np.median(np.linalg.norm(h[:, TIPS], axis=-1).mean(-1)))
        # frame-to-frame change and second difference (noise dominates the latter), over runs of present frames
        run = has[1:] & has[:-1]
        hh = np.where(has[:, None, None], c["hand"][..., :2], np.nan)
        d1 = np.linalg.norm(hh[1:] - hh[:-1], axis=-1).mean(-1)
        out["hand_speed"] = float(np.nanmedian(d1[run])) if run.any() else None
        run2 = has[2:] & has[1:-1] & has[:-2]
        d2 = np.linalg.norm(hh[2:] - 2 * hh[1:-1] + hh[:-2], axis=-1).mean(-1)
        out["hand_accel"] = float(np.nanmedian(d2[run2])) if run2.any() else None
        ww = np.where(has[:, None], c["wrist"][:, :2], np.nan)
        out["wrist_speed"] = float(np.nanmedian(np.linalg.norm(ww[1:] - ww[:-1], axis=-1)[run])) if run.any() else None
        first, last = np.flatnonzero(has)[[0, -1]]
        out["lead_in_frames"], out["lead_out_frames"] = int(first), int(t - 1 - last)
    signed = sum(1 for ch in prompt.lower() if not ch.isspace())
    letters = sum(1 for ch in prompt.lower() if ch in LETTERS)
    out["signed_chars"], out["letters"] = signed, letters
    out["letter_share"] = letters / max(1, signed)
    present_s = has.sum() / FF.TARGET_FPS
    out["rate_chars_per_present_s"] = signed / present_s if present_s > 0 else None
    out["frames_per_char"] = t / max(1, signed)
    return out


def load_shards(cache_dir: Path):
    out = []
    for p in sorted(Path(cache_dir).glob("*.npz")):
        if FSB.parse_shard_name(p.name[:-len(".npz")])["split"] != "train":
            raise SystemExit(f"ALERT {p.name}: only train cache files may be read here")
        out.append((p.name, p))
    return out


def iter_fsboard(cache_dir: Path, want=("train", "dev"), sample: dict | None = None, seed: int = 0):
    """(split, signer, record, pose, left, right, times) for FSboard train-file clips; ``sample``: per split, how many
    clips to keep (a seeded uniform choice), None = all."""
    shards = load_shards(cache_dir)
    keys = []
    for s, (name, path) in enumerate(shards):
        for i, r in enumerate(FSB.read_index(path.read_bytes())["clips"]):
            sp = FSB.assign_split(r["split"], FSB.record_key(r))
            if sp in want:
                keys.append((sp, s, i))
    rng = np.random.default_rng(seed)
    chosen = []
    for sp in want:
        ks = [k for k in keys if k[0] == sp]
        n = (sample or {}).get(sp)
        if n is not None and n < len(ks):
            ks = [ks[j] for j in sorted(rng.choice(len(ks), size=n, replace=False))]
        chosen += ks
    by_shard = {}
    for sp, s, i in chosen:
        by_shard.setdefault(s, []).append((sp, i))
    for s, items in sorted(by_shard.items()):
        shard = FSB.CachedShard.from_bytes(shards[s][1].read_bytes())
        for sp, i in items:
            rec, pose, left, right = shard.clip(i)
            yield sp, FSB.record_key(rec), rec, pose, left, right, shard.times(i)


def iter_g5(path: Path):
    shard = FSB.CachedShard.from_bytes(Path(path).read_bytes())
    for i in range(len(shard)):
        rec, pose, left, right = shard.clip(i)
        yield "g5", rec["signer_id"], rec, pose, left, right, shard.times(i)


def summarise_rows(rows: list[dict]) -> dict:
    out = dict(clips=len(rows))
    numeric = sorted({k for r in rows for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    for k in numeric:
        out[k] = _q([r.get(k) for r in rows if r.get(k) is not None])
    out["slot_left_share"] = float(np.mean([r["slot"] == "left" for r in rows])) if rows else None
    out["mirrored_share"] = float(np.mean([r["mirrored"] for r in rows])) if rows else None
    return out


def feature_shift(xs_ref: list, xs_new: list) -> dict:
    """Per feature group: the new set's mean |z| and share of |z| > 3 under the reference set's mean/std (the same
    standardisation L1 applies), over frames where the hand is present."""
    sl = FF.feature_slices(False)
    ref = np.concatenate(xs_ref)
    mean, std = ref.mean(0), np.maximum(ref.std(0), 1e-3)
    new = np.concatenate(xs_new)
    pres = new[:, sl["present"]][:, 0] > 0
    pref = ref[:, sl["present"]][:, 0] > 0
    out = {}
    for g, s in sl.items():
        if g == "present":
            out[g] = dict(ref_mean=float(ref[:, s].mean()), new_mean=float(new[:, s].mean()))
            continue
        zn = np.abs((new[pres][:, s] - mean[s]) / std[s])
        zr = np.abs((ref[pref][:, s] - mean[s]) / std[s])
        out[g] = dict(new_mean_abs_z=float(zn.mean()), new_share_over_3=float((zn > 3).mean()),
                      ref_mean_abs_z=float(zr.mean()), ref_share_over_3=float((zr > 3).mean()))
    return out


def iter_dev_ours(map_path: Path, cache_dir: Path, holistic_dir: Path, metadata: Path):
    """("dev_ours", ...) for the dev-signer videos run through our extractor (correct layout), cut to the released
    clip's annotation window; the record (prompt, size, fps) is the released clip's."""
    mapping = json.loads(Path(map_path).read_text())
    meta = {e["clipFilename"]: e for e in json.loads(Path(metadata).read_text())}
    shards = {}
    for name, info in sorted(mapping.items()):
        npz = Path(holistic_dir) / (name[:-len(".mp4")] + ".npz")
        if not npz.exists():
            continue
        if info["shard"] not in shards:
            shards = {info["shard"]: FSB.CachedShard.from_bytes((Path(cache_dir) / info["shard"]).read_bytes())}
        shard = shards[info["shard"]]
        rec = shard.index["clips"][info["index"]]
        if FSB.assign_split(rec["split"], FSB.record_key(rec)) != "dev":
            raise SystemExit("ALERT dev-signer clips only")
        e = meta[name]
        z = np.load(npz)
        t = e["clipStartTimeS"] + np.asarray(z["times"], dtype=np.float64) - e["annotationStartTimeS"]
        keep = (t >= 0) & (t <= e["annotationEndTimeS"] - e["annotationStartTimeS"] + 1 / 60)
        pose, left, right = FF.from_holistic_array(z["holistic"][keep])
        yield "dev_ours", FSB.record_key(rec), rec, pose, left, right, t[keep]


def cmd_stats(args) -> int:
    rows = {"train": [], "dev": [], "g5": [], "dev_ours": []}
    feats = {"train": [], "dev": [], "g5": [], "dev_ours": []}
    per_signer = {}
    src = list(iter_fsboard(Path(args.cache_dir), sample=dict(train=args.train_sample, dev=args.dev_sample),
                            seed=args.seed))
    if args.dev_map:
        src += list(iter_dev_ours(Path(args.dev_map), Path(args.cache_dir), Path(args.holistic_dir), Path(args.metadata)))
    for sp, signer, rec, pose, left, right, times in src + list(iter_g5(Path(args.g5))):
        if max(FF.present(left).sum(), FF.present(right).sum()) < 0.25 * len(pose) and sp != "g5":
            continue                     # the same hand-scarce filter L1's corpus applies to FSboard
        r = clip_stats(pose, left, right, rec["width"], rec["height"], rec["fps"], times, rec["prompt"])
        rows[sp].append(r)
        if sp == "g5":
            per_signer.setdefault(signer, []).append(r)
        x, _ = FF.features(pose, left, right, rec["width"], rec["height"], rec["fps"], times=times)
        feats[sp].append(x)
    report = dict(
        note=("Landmark distribution statistics only: no model reading or error rate on G5. Quantiles [p10, p50, p90] "
              "per clip. Canonical frame of L1 v1 (fingerspelling_features.canonical): body units = shoulder widths, "
              "hand units = the clip's wrist-to-middle-MCP length; y grows downward."),
        fsboard_attribution=FSB.ATTRIBUTION, asllrp_terms="research use only; pooled figures only",
        groups={k: summarise_rows(v) for k, v in rows.items()},
        g5_per_signer_medians={f"signer-{j}": {k: v[1] for k, v in summarise_rows(rs).items() if isinstance(v, list)}
                               for j, (_, rs) in enumerate(sorted(per_signer.items()))},
        feature_shift=dict(dev_vs_train=feature_shift(feats["train"], feats["dev"]),
                           g5_vs_train=feature_shift(feats["train"], feats["g5"]),
                           **({} if not feats["dev_ours"] else dict(
                               dev_ours_vs_train=feature_shift(feats["train"], feats["dev_ours"]),
                               g5_vs_dev_ours=feature_shift(feats["dev_ours"], feats["g5"])))))
    Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v["clips"] for k, v in report["groups"].items()}))
    return 0


# ---- the released-layout defect -------------------------------------------------------------------------------------

# The defect's helpers live in the data layer (fsboard.py) so the trainer can refuse the released layout.
overlapping_windows = FSB.released_windows
layout_check = FSB.release_layout_share
recoverable_joints = FSB.recover_released


def align_frames(t_released: np.ndarray, t_ours: np.ndarray, tol: float = 1 / 60) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs (released, ours) whose absolute times agree within ``tol`` seconds."""
    j = np.searchsorted(t_ours, t_released)
    j = np.clip(j, 1, len(t_ours) - 1)
    j = np.where(np.abs(t_ours[j - 1] - t_released) < np.abs(t_ours[j] - t_released), j - 1, j)
    ok = np.abs(t_ours[j] - t_released) <= tol
    return np.flatnonzero(ok), j[ok]


def _read(model, x):
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    x = torch.from_numpy(np.ascontiguousarray(x[:model.config.max_frames]))[None]
    with torch.no_grad():
        lp = model(x, torch.tensor([x.shape[1]]))
    return M.decode(M.greedy_decode(lp, torch.tensor([x.shape[1]]))[0])


def load_checkpoint(path):
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = M.FingerspellingCTC(M.CTCConfig(**ck["config"])).eval()
    model.load_state_dict(ck["model"])
    return model


def cmd_extractor_compare(args) -> int:
    """Rule section 5(e) on FSboard dev-signer videos, plus the layout diagnosis (see the module docstring)."""
    from signtranslator.models import fingerspelling_ctc as M
    mapping = json.loads(Path(args.map).read_text())
    meta = {e["clipFilename"]: e for e in json.loads(Path(args.metadata).read_text())} if args.metadata else {}
    model = load_checkpoint(args.checkpoint) if args.checkpoint else None
    shards = {}
    rows, refs, reads = [], [], {"released": [], "ours": [], "ours_overlapping": []}
    for name, info in sorted(mapping.items()):
        npz = Path(args.holistic_dir) / (name[:-len(".mp4")] + ".npz")
        if not npz.exists():
            continue
        if info["shard"] not in shards:
            shards = {info["shard"]: FSB.CachedShard.from_bytes((Path(args.cache_dir) / info["shard"]).read_bytes())}
        shard = shards[info["shard"]]
        rec, pose, left, right = shard.clip(info["index"])
        if FSB.assign_split(rec["split"], FSB.record_key(rec)) != "dev":
            raise SystemExit("ALERT the extractor check reads dev-signer clips only")
        t_rel = shard.times(info["index"])
        z = np.load(npz)
        p2, l2, r2 = FF.from_holistic_array(z["holistic"])
        e = meta.get(name)
        # released absolute time = annotation start + timestamp; ours = clip start + pts (found by search on one clip:
        # offset 0, median |difference| 0.005 in normalised units)
        start_rel = e["annotationStartTimeS"] if e else info["lm_start"]
        start_ours = e["clipStartTimeS"] if e else info["v_start"]
        ia, ib = align_frames(start_rel + t_rel, start_ours + np.asarray(z["times"], dtype=np.float64))
        row = dict(released_frames=len(pose), aligned=len(ia), rotation=int(z["rotation"]) if "rotation" in z else None)
        row["layout_released"] = {k: layout_check(v) for k, v in (("pose", pose), ("left", left), ("right", right))}
        row["layout_ours"] = {k: layout_check(v) for k, v in (("pose", p2), ("left", l2), ("right", r2))}
        ours_ow = (overlapping_windows(p2[ib], 25), overlapping_windows(l2[ib]), overlapping_windows(r2[ib]))
        rel = (pose[ia], left[ia], right[ia])
        for k, slot in ((1, "left"), (2, "right")):
            a, b = rel[k], ours_ow[k]
            both = np.isfinite(a).all(axis=(1, 2)) & np.isfinite(b).all(axis=(1, 2))
            row[f"{slot}_present"] = dict(released=float(np.isfinite(a).all(axis=(1, 2)).mean()),
                                          ours=float(FF.present((l2, r2)[k - 1][ib]).mean()), both=int(both.sum()))
            if both.sum():
                row[f"{slot}_ow_abs_diff_median"] = float(np.median(np.abs(a[both] - b[both])))
                # recoverable true joints 0-6 in pixels, per joint, over our hand scale (wrist -> middle MCP)
                ja = recoverable_joints(a[both], 7)[..., :2] * np.array([rec["width"], rec["height"]])
                ours_true = (l2, r2)[k - 1][ib][both]
                jb = ours_true[:, :7, :2] * np.array([rec["width"], rec["height"]])
                scale = np.median(np.linalg.norm(jb[:, 0] - ours_true[:, 9, :2] * np.array([rec["width"], rec["height"]]),
                                                 axis=1))
                ea = ja - ja[:, :1]
                eb = jb - jb[:, :1]
                row[f"{slot}_joint_error_hand_units"] = [float(v) for v in np.median(np.linalg.norm(ea - eb, axis=-1), 0) / scale]
                row[f"{slot}_wrist_error_px"] = float(np.median(np.linalg.norm(ja[:, 0] - jb[:, 0], axis=-1)))
                row[f"{slot}_hand_px"] = float(scale)
        if model is not None and len(ia) >= 2:
            fps = rec["fps"]
            xa, _ = FF.features(pose, left, right, rec["width"], rec["height"], fps, times=t_rel)
            tb = np.asarray(z["times"], dtype=np.float64)[ib]
            xb, _ = FF.features(p2[ib], l2[ib], r2[ib], rec["width"], rec["height"], fps, times=tb)
            xc, _ = FF.features(*ours_ow, rec["width"], rec["height"], fps, times=tb)
            refs.append(rec["prompt"].lower())
            for key, x in (("released", xa), ("ours", xb), ("ours_overlapping", xc)):
                reads[key].append(_read(model, x))
        rows.append(row)
    def med(key, sub=None):
        v = [r[key] if sub is None else (r.get(key) or {}).get(sub) for r in rows]
        v = [x for x in v if x is not None]
        return float(np.median(v)) if v else None
    report = dict(
        clips=len(rows), signer="daun_v3:0ba8 (the only dev signer with released videos)",
        fsboard_attribution=FSB.ATTRIBUTION,
        aligned_frames_median=med("aligned"), released_frames_median=med("released_frames"),
        layout_released_share={k: med("layout_released", k) for k in ("pose", "left", "right")},
        layout_ours_share={k: med("layout_ours", k) for k in ("pose", "left", "right")},
        right_overlapping_abs_diff_median=med("right_ow_abs_diff_median"),
        right_present_released=float(np.median([r["right_present"]["released"] for r in rows])) if rows else None,
        right_present_ours=float(np.median([r["right_present"]["ours"] for r in rows])) if rows else None,
        right_joint_error_hand_units_median=[float(v) for v in np.median(
            [r["right_joint_error_hand_units"] for r in rows if "right_joint_error_hand_units" in r], 0)]
        if any("right_joint_error_hand_units" in r for r in rows) else None,
        right_wrist_error_px_median=med("right_wrist_error_px"), right_hand_px_median=med("right_hand_px"))
    if model is not None and refs:
        cer = {k: M.cer(refs, v) for k, v in reads.items()}
        report["cer"] = dict(released=cer["released"], ours=cer["ours"], gap=cer["ours"] - cer["released"],
                             within_0_05=abs(cer["ours"] - cer["released"]) <= 0.05,
                             ours_with_release_layout=cer["ours_overlapping"],
                             gap_with_release_layout=cer["ours_overlapping"] - cer["released"],
                             letters_per_clip={k: float(np.mean([len(v) for v in vs])) for k, vs in reads.items()},
                             reference_letters_per_clip=float(np.mean([len(r) for r in refs])), clips=len(refs))
    Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


# ---- probes on FSboard dev signers (v1 checkpoint; never G5) ----------------------------------------------------------

def _probe_inputs(name: str, pose, left, right, rng):
    """Landmark transformations of the G3a analysis: which input still makes v1 emit letters with no hand."""
    pose, left, right = np.array(pose), np.array(left), np.array(right)
    if name.startswith("no_hand"):
        left[:] = np.nan
        right[:] = np.nan
    if name == "no_hand_pose_frozen":
        med = np.nanmedian(pose, axis=0)
        pose[:] = med
    elif name == "no_hand_pose_removed":
        pose[:] = np.nan
    elif name == "no_hand_pose_shuffled":
        pose = pose[rng.permutation(len(pose))]
    return pose, left, right


def ctc_peaks(model, x) -> list[tuple[int, int]]:
    """(frame, token id) of each emitted token of the greedy path (first frame of each non-blank run)."""
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    x = torch.from_numpy(np.ascontiguousarray(x[:model.config.max_frames]))[None]
    with torch.no_grad():
        best = model(x, torch.tensor([x.shape[1]]))[0].argmax(-1).numpy()
    out, prev = [], M.BLANK
    for t, k in enumerate(best):
        if k != prev and k != M.BLANK:
            out.append((t, int(k)))
        prev = k
    return out


def cmd_probes(args) -> int:
    from signtranslator.models import fingerspelling_ctc as M
    model = load_checkpoint(args.checkpoint)
    rng = np.random.default_rng(args.seed)
    names = ["baseline", "no_hand", "no_hand_pose_frozen", "no_hand_pose_removed", "no_hand_pose_shuffled"]
    stretches = [0.5, 0.65, 0.8]
    refs, reads = [], {n: [] for n in names + [f"stretch_{s}" for s in stretches] + ["hand_span_only"]}
    word = dict(refs=[], hyps=[], frames=[])
    gaps, leads, prior = [], [], {}
    n = 0
    for sp, signer, rec, pose, left, right, times in iter_fsboard(Path(args.cache_dir), want=("dev",),
                                                                 sample=dict(dev=args.dev_limit), seed=args.seed):
        if max(FF.present(left).sum(), FF.present(right).sum()) < 0.25 * len(pose):
            continue
        ref = rec["prompt"].lower()
        ids, _ = M.encode(ref)
        frames = int(round((rec["frames"] - 1) / rec["fps"] * FF.TARGET_FPS)) + 1
        if frames > 768 or frames < M.ctc_min_frames(ids):
            continue
        refs.append(ref)
        w, h, fps = rec["width"], rec["height"], rec["fps"]
        for name in names:
            p, l, r = _probe_inputs(name, pose, left, right, rng)
            x, info = FF.features(p, l, r, w, h, fps, times=times)
            reads[name].append(_read(model, x))
        for s in stretches:
            x, _ = FF.features(pose, left, right, w, h, fps, times=times, stretch=s)
            reads[f"stretch_{s}"].append(_read(model, x) if len(x) >= M.ctc_min_frames(ids) else "")
        x, info = FF.features(pose, left, right, w, h, fps, times=times)
        has = x[:, FF.feature_slices(False)["present"]][:, 0] > 0
        lo, hi = np.flatnonzero(has)[[0, -1]]
        reads["hand_span_only"].append(_read(model, x[lo:hi + 1]))
        inside = has[lo:hi + 1]
        gaps.append(float(1 - inside.mean()))
        leads.append((int(lo), int(len(has) - 1 - hi)))
        # G5-like cut: one alphabetic token of >= 2 letters, from its first to its last letter's CTC peak, 3 frames of
        # margin (only on clips read exactly, so the peaks belong to the right letters)
        if reads["baseline"][-1] == ref:
            peaks = ctc_peaks(model, x)
            for m in TOKEN_RE.finditer(ref):
                if m.end() - m.start() < 2 or len(word["refs"]) >= args.word_limit:
                    continue
                a, b = peaks[m.start()][0], peaks[m.end() - 1][0]
                cut = x[max(0, a - 3 - args.word_extra): b + 4 + args.word_extra]
                word["refs"].append(m.group())
                word["hyps"].append("".join(c for c in _read(model, cut) if c in LETTERS))
                word["frames"].append(len(cut))
        for c in reads["no_hand"][-1]:
            prior[c] = prior.get(c, 0) + 1
        n += 1
    lo_refs = ["".join(c for c in r if c in LETTERS) for r in refs]
    out = dict(clips=len(refs), signers="FSboard dev signers (hashed 8% of train signers); never G5, never test",
               fsboard_attribution=FSB.ATTRIBUTION)
    for name, hyps in reads.items():
        out[name] = dict(cer=M.cer(refs, hyps), letters_per_clip=float(np.mean([sum(c in LETTERS for c in h) for h in hyps])),
                         chars_per_clip=float(np.mean([len(h) for h in hyps])))
    out["reference_letters_per_clip"] = float(np.mean([len(r) for r in lo_refs]))
    out["no_hand_emitted_characters_top"] = dict(sorted(prior.items(), key=lambda kv: -kv[1])[:12])
    out["hand_gap_share_inside_span"] = _q(gaps)
    out["lead_in_out_frames"] = dict(lead_in=_q([a for a, _ in leads]), lead_out=_q([b for _, b in leads]))
    if word["refs"]:
        out["g5_like_word_cut"] = dict(words=len(word["refs"]), extra_margin=args.word_extra,
                                       cer=M.cer(word["refs"], word["hyps"]),
                                       word_accuracy=float(np.mean([a == b for a, b in zip(word["refs"], word["hyps"])])),
                                       frames=_q(word["frames"]))
    Path(args.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0


import re  # noqa: E402
TOKEN_RE = re.compile(r"[a-z]+")


# ---- low-resolution noise calibration (dev-signer videos) ------------------------------------------------------------

def downscale_upright(src: Path, dst: Path, turns: int, scale: float, crf: int = 23) -> dict:
    """Decode, apply the display rotation (``turns`` counter-clockwise quarter turns), scale, encode H.264 (no display
    matrix in the output, so the extractor reads it as stored). Streams frame by frame (full frames are ~18 MB)."""
    import av
    from PIL import Image
    dst.parent.mkdir(parents=True, exist_ok=True)
    n, vs = 0, None
    with av.open(str(src)) as inp, av.open(str(dst), "w") as out:
        stream = inp.streams.video[0]
        for f in inp.decode(stream):
            rgb = np.ascontiguousarray(np.rot90(f.to_ndarray(format="rgb24"), turns))
            if vs is None:
                h, w = rgb.shape[:2]
                nw, nh = max(2, int(round(w * scale / 2)) * 2), max(2, int(round(h * scale / 2)) * 2)
                vs = out.add_stream("libx264", rate=stream.average_rate)
                vs.width, vs.height, vs.pix_fmt = nw, nh, "yuv420p"
                vs.options = {"crf": str(int(crf)), "preset": "medium"}
            img = Image.fromarray(rgb).resize((vs.width, vs.height), Image.LANCZOS)
            for packet in vs.encode(av.VideoFrame.from_ndarray(np.asarray(img), format="rgb24")):
                out.mux(packet)
            n += 1
        for packet in vs.encode():
            out.mux(packet)
    return dict(frames=n, size=[vs.width, vs.height])


def hand_units(hand: np.ndarray, width: float, height: float, scale_point: int = 5) -> tuple[np.ndarray, float]:
    """(T, 21, 2) wrist-relative pixels over the clip's median wrist -> index MCP length, and that length."""
    px = hand[..., :2] * np.array([width, height])
    has = np.isfinite(px).all(axis=(1, 2))
    size = float(np.median(np.linalg.norm(px[has, scale_point] - px[has, 0], axis=1))) if has.any() else np.nan
    return (px - px[:, :1]) / size, size


def cmd_noise_calibrate(args) -> int:
    """Our extractor on dev-signer videos at full resolution against the same videos scaled so the hand is about
    ``--hand-px`` pixels (G5's median is ~81 px wrist -> middle MCP): detection and per-joint hand-shape difference in
    hand units, frame by frame. Calibrates v2's ``hand_noise`` augmentation. Dev signer only."""
    from fingerspelling_landmarks import extract
    names = sorted(p.stem for p in Path(args.holistic_dir).glob("*.npz"))[: args.limit]
    work = Path(args.work_dir)
    low_inputs, low_names, rows = [], [], []
    for n in names:
        if not n.startswith("0ba8_"):
            raise SystemExit("ALERT dev signer 0ba8 only")
        z = np.load(Path(args.holistic_dir) / f"{n}.npz")
        width, height = (int(v) for v in z["size"])
        _, _, right = FF.from_holistic_array(z["holistic"])
        _, size = hand_units(right, width, height, 9)
        if not np.isfinite(size):
            continue
        scale = args.hand_px / size
        dst = work / "low" / f"{n}.mp4"
        if not dst.exists():
            downscale_upright(Path(args.videos) / f"{n}.mp4", dst, int(z["rotation"]) // 90, scale, args.crf)
        low_inputs.append(dst)
        low_names.append(n)
    paths = extract(low_inputs, work / "low-holistic", low_names, args.workers)
    for n, lp in zip(low_names, paths):
        a = np.load(Path(args.holistic_dir) / f"{n}.npz")
        b = np.load(lp)
        wa, ha = (int(v) for v in a["size"])
        wb, hb = (int(v) for v in b["size"])
        ra = FF.from_holistic_array(a["holistic"])[2]
        rb = FF.from_holistic_array(b["holistic"])[2]
        k = min(len(ra), len(rb))
        ua, sa = hand_units(ra[:k], wa, ha)
        ub, sb = hand_units(rb[:k], wb, hb)
        both = np.isfinite(ua).all(axis=(1, 2)) & np.isfinite(ub).all(axis=(1, 2))
        row = dict(frames=k, full_present=float(np.isfinite(ra[:k, 0, 0]).mean()),
                   low_present=float(np.isfinite(rb[:k, 0, 0]).mean()), low_hand_px_mcp5=sb)
        if both.sum() >= 5:
            err = np.linalg.norm(ua[both] - ub[both], axis=-1)            # (F, 21) hand units
            row["joint_error_median"] = float(np.median(err))
            row["joint_error_per_axis_sd"] = float(np.std((ua[both] - ub[both])[:, 1:]))
            row["tip_error_median"] = float(np.median(err[:, [4, 8, 12, 16, 20]]))
            for key, u in (("accel_full", ua), ("accel_low", ub)):
                ok = np.isfinite(u).all(axis=(1, 2))
                run = ok[2:] & ok[1:-1] & ok[:-2]
                d2 = np.linalg.norm(u[2:] - 2 * u[1:-1] + u[:-2], axis=-1).mean(-1)
                row[key] = float(np.median(d2[run])) if run.any() else None
        rows.append(row)
    keys = sorted({k for r in rows for k in r if k != "frames"})
    report = dict(clips=len(rows), target_hand_px_wrist_to_middle_mcp=args.hand_px, crf=args.crf,
                  signer="daun_v3:0ba8 (dev)", fsboard_attribution=FSB.ATTRIBUTION,
                  medians={k: _q([r.get(k) for r in rows if r.get(k) is not None]) for k in keys})
    Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("stats")
    c.add_argument("--cache-dir", required=True)
    c.add_argument("--g5", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--train-sample", type=int, default=4000)
    c.add_argument("--dev-sample", type=int, default=2000)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--dev-map", help="dev video map (adds the dev videos through our extractor: correct layout)")
    c.add_argument("--holistic-dir")
    c.add_argument("--metadata")
    c.set_defaults(func=cmd_stats)
    c = sub.add_parser("extractor-compare")
    c.add_argument("--map", required=True, help="dev video name -> {shard, index, ...} (cache files of train shards)")
    c.add_argument("--cache-dir", required=True)
    c.add_argument("--holistic-dir", required=True)
    c.add_argument("--metadata", help="FSboard daun_v3-train.json (clip and annotation start times)")
    c.add_argument("--checkpoint")
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_extractor_compare)
    c = sub.add_parser("probes")
    c.add_argument("--cache-dir", required=True)
    c.add_argument("--checkpoint", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--dev-limit", type=int, default=1500)
    c.add_argument("--word-limit", type=int, default=1500)
    c.add_argument("--word-extra", type=int, default=0)
    c.add_argument("--seed", type=int, default=0)
    c.set_defaults(func=cmd_probes)
    c = sub.add_parser("noise-calibrate")
    c.add_argument("--videos", required=True)
    c.add_argument("--holistic-dir", required=True)
    c.add_argument("--work-dir", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--hand-px", type=float, default=81.)
    c.add_argument("--crf", type=int, default=23)
    c.add_argument("--limit", type=int, default=30)
    c.add_argument("--workers", type=int, default=2)
    c.set_defaults(func=cmd_noise_calibrate)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
