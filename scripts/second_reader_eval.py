"""Which second reader can read the adoption test's isolated-letter crops? (DEVELOPMENT; Mac; evaluation only.)

    second_reader_eval.py export --split-dir DIR --work-dir RT_WORK --fit d3cl --out-dir DIR [--clips 40]
    second_reader_eval.py score  --out-dir DIR --readings OPENFS.jsonl [...]   (-> summary JSON on stdout)

``export`` rebuilds EXACTLY the crops of ``avatar_v2_render_transfer.py run`` (same clips, order, alignment, CER and
presence rules, seed 20261231 and draws) for the source and both rendered arms, and writes each crop as an OpenFS
keypoint file (``scripts/openfs_read.py``'s format: per hand, pixel u, v and MediaPipe z on the frames the hand is
present; OpenFS centres and scales each hand itself), plus ``refs.json`` (crop -> letter) and ``crops.json`` (crop ->
person, arm). It also reads every FULL clip (source and both renders) with frozen v2 and records its CER against the
prompt (the other candidate: full-clip CER). OpenFS itself runs through ``scripts/openfs_read.py read`` (isolated, eval
only). ``score`` joins the readings: per arm, letter accuracy (letters-only reading equal to the letter) and the
per-person paired change fix - today.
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
SEED = 20261231


def full_cer(v2, x: np.ndarray, prompt: str):
    """Frozen v2's greedy reading of a whole clip and its CER against the prompt, exactly as hand_transfer_test.align
    computes the source CER."""
    import fingerspelling_l1_v2 as V2m
    import fingerspelling_l1_v3 as V3
    from signtranslator.models.fingerspelling_ctc import decode, edit_distance, encode
    ids, _ = encode(prompt)
    lp = V3.batched_log_probs(v2, {0: x}, "cpu").get(0)
    if lp is None:
        return None, None
    reading = V2m.greedy_from_log_probs(lp)
    ref = decode(ids)
    return reading, edit_distance(ref, reading) / max(1, len(ref))


def openfs_file(path: Path, left, right, w, h, source: str) -> None:
    """One OpenFS keypoint file from (T, 21, 3) normalised hands (NaN where absent)."""
    arrays = {}
    for side, hand in (("right", right), ("left", left)):
        hand = np.asarray(hand, dtype=np.float64)
        ok = np.isfinite(hand).all(axis=(1, 2))
        uv = hand[ok].copy()
        uv[..., 0] *= w
        uv[..., 1] *= h
        arrays[f"{side}_hand_poses"] = uv.astype(np.float32).reshape(-1, 21, 3)
        arrays[f"{side}_frame_indices"] = np.nonzero(ok)[0].astype(np.int16)
    n = len(right)
    np.savez(path, **arrays, pose_elbow_wrist_y=np.full((n, 4), np.nan), frames=n, source=source, still=False,
             mediapipe_version="from-our-extraction", seconds=0.0)


def cmd_export(args) -> int:
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_render_transfer as T
    import hand_transfer_test as HTT
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.data_engineering import fingerspelling_v3 as F3
    store = L1.r2_store()
    T.configure("v2")
    c, names, _ = T.corpus(Path(args.split_dir))
    sel = json.loads(T.SELECTION_FILE.read_text())["gate"][: args.clips]
    work, out = Path(args.work_dir), Path(args.out_dir)
    (out / "kp").mkdir(parents=True, exist_ok=True)
    dirs = {"today": work / "today-off", "fix": work / f"fix-{args.fit}"}
    v2 = V3.load_v2_checkpoint(store, "cpu")
    rng = np.random.default_rng(SEED)
    refs, crops, full = {}, {}, []
    for item in sel:
        e = T.find(c, names, item)
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        rec, pose, left, right = dict(rec), np.asarray(pose), np.asarray(left), np.asarray(right)
        times = np.asarray(c.shards[e.shard].times(e.clip))
        video = item["video_name"]
        x = FF.features_v2(pose, left, right, rec["width"], rec["height"], float(rec["fps"]), times=times,
                           lowpass_hz=12.0)[0]
        a = HTT.align(v2, x, e.prompt)
        if a is None:
            continue
        spans, cer, text = a
        if cer > 0.2:
            continue
        cc = FF.canonical_v2(pose, left, right, rec["width"], rec["height"])
        arrays = {}
        for arm, d in dirs.items():
            dd = d / video.replace("/", "_")
            if (dd / "failed.txt").exists() or not (dd / "render_info.json").exists():
                arrays = None
                break
            arrays[arm] = T.hol_arrays(sorted((dd / "hol").glob("*.npz"))[0])
        if arrays is None:
            continue
        # full-clip CER with frozen v2 (source and each render)
        row = dict(person=e.signer, video=video, prompt=e.prompt, source_cer=float(cer))
        for arm, (p2, l2, r2, w2, h2, tr) in arrays.items():
            fps = float(1 / np.median(np.diff(tr)))
            xr = FF.features_v2(p2, l2, r2, w2, h2, fps, times=tr, lowpass_hz=12.0)[0]
            reading, rc = full_cer(v2, xr, e.prompt)
            row[f"{arm}_cer"], row[f"{arm}_reading"] = rc, reading
        full.append(row)
        for k in [i for i, ch in enumerate(text) if ch.isalpha()]:
            m_l, m_r = (int(rng.integers(3, 11)) for _ in range(2))
            lo, hi = F3.crop_window(spans, k, k, m_l, m_r)
            t0, t1 = lo / FF.TARGET_FPS, hi / FF.TARGET_FPS
            src = F3.crop_landmarks(pose, left, right, times, float(rec["fps"]), t0, t1)
            if src is None:
                continue
            hand = src[1] if cc["slot"] == "left" else src[2]
            if float(FF.present(np.asarray(hand)).mean()) < 0.85:
                continue
            got = {"source": (src[1], src[2], rec["width"], rec["height"])}
            for arm, (p2, l2, r2, w2, h2, tr) in arrays.items():
                fps = float(1 / np.median(np.diff(tr)))
                ren = F3.crop_landmarks(p2, l2, r2, tr, fps, t0, t1)
                if ren is None:
                    break
                got[arm] = (ren[1], ren[2], w2, h2)
            if len(got) != 3:
                continue
            for arm, (lh, rh, w, h) in got.items():
                stem = f"{video.replace('/', '_').replace(':', '-')}__{k:03d}__{arm}"
                openfs_file(out / "kp" / f"{stem}.npz", lh, rh, w, h, f"{video}:{k}:{arm}")
                refs[stem] = text[k]
                crops[stem] = dict(person=e.signer, arm=arm, crop=f"{video}:{k}", letter=text[k])
    (out / "refs.json").write_text(json.dumps(refs))
    (out / "crops.json").write_text(json.dumps(crops))
    (out / "full_clip_v2.json").write_text(json.dumps(full, indent=1))
    print("crops", len({v["crop"] for v in crops.values()}), "files", len(crops), "full clips", len(full))
    return 0


def person_change(rows, key):
    by = collections.defaultdict(list)
    for r in rows:
        by[r["person"]].append(r[key])
    import hand_transfer_test as HTT
    return HTT.t_bounds([float(np.mean(v)) for v in by.values()])


def cmd_score(args) -> int:
    import fingerspelling_l1 as L1
    out = Path(args.out_dir)
    crops = json.loads((out / "crops.json").read_text())
    summary = {}
    for path in args.readings:
        reads = {json.loads(line)["clip"]: json.loads(line)["reading"] for line in Path(path).read_text().splitlines()}
        per = collections.defaultdict(dict)
        for stem, meta in crops.items():
            if stem in reads:
                per[meta["crop"]]["person"] = meta["person"]
                per[meta["crop"]][meta["arm"]] = float(L1.letters_only(reads[stem]) == meta["letter"])
        rows = [dict(r, change=r["fix"] - r["today"]) for r in per.values() if {"source", "today", "fix"} <= set(r)]
        accuracy = {a: float(np.mean([r[a] for r in rows])) for a in ("source", "today", "fix")}
        summary[Path(path).stem] = dict(crops=len(rows), persons=len({r["person"] for r in rows}), accuracy=accuracy,
                                        fix_minus_today_per_person=person_change(rows, "change"))
    full = json.loads((out / "full_clip_v2.json").read_text())
    full = [r for r in full if r.get("today_cer") is not None and r.get("fix_cer") is not None]
    if full:
        for r in full:
            r["change"] = r["fix_cer"] - r["today_cer"]
        summary["v2_full_clip_cer"] = dict(clips=len(full), persons=len({r["person"] for r in full}),
                                           **{a: float(np.mean([r[f"{a}_cer"] for r in full]))
                                              for a in ("source", "today", "fix")},
                                           fix_minus_today_per_person=person_change(full, "change"))
    print(json.dumps(summary, indent=1, default=float))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("export")
    c.add_argument("--split-dir", required=True)
    c.add_argument("--work-dir", required=True)
    c.add_argument("--out-dir", required=True)
    c.add_argument("--fit", default="d3cl")
    c.add_argument("--clips", type=int, default=40)
    c = sub.add_parser("score")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--readings", nargs="+", required=True)
    args = p.parse_args(argv)
    return dict(export=cmd_export, score=cmd_score)[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
