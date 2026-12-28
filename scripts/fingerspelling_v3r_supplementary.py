"""L1 v3-R supplementary reads on the rt-v2 material (pre-registered: reports/fingerspelling_v3r_supplementary.md).

    fingerspelling_v3r_supplementary.py gi-r    --split-dir DIR --work-dir DIR --out reports/fingerspelling_v3r_gi_r.json
    fingerspelling_v3r_supplementary.py sigma   --split-dir DIR --out reports/fingerspelling_v3r_smoothness_sigma.json
    fingerspelling_v3r_supplementary.py smooth  --split-dir DIR --work-dir DIR --out reports/fingerspelling_v3r_smoothness.json

**GI-R** (no new renders): one letter per rt-v2 clip, cropped from the RENDER's extraction at the span the frozen v2
checkpoint's forced alignment gives on the clip's SOURCE landmarks (3-10 frames of margin inside the letter's limits,
seeded as GI), read by frozen v3; the same crop of the source landmarks is the reference.

**Smoothness control:** the first SMOOTH_N rt-v2 clips (selection order) re-rendered with the source hand low-passed
(Gaussian, sigma from :func:`authored_sigma`: the sigma whose smoothed source shape-step median equals the authored
alphabet's, both at 30 fps), read by frozen v3, against the same clips' rt-v2 render readings.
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

SMOOTH_N = 60
GI_SEED = 20261228
#: Pre-registered bounds (reports/fingerspelling_v3r_supplementary.md).
BOUNDS = dict(gi_r_lower_min=0.70, gi_r_gap_hi_max=0.15, gi_r_min_crops=150,
              smooth_gap_hi_max=0.10, smooth_max_empty=0.05)


def shape_step(local: np.ndarray, fps: float) -> float:
    """Median frame-to-frame change of the wrist-relative hand shape (unit: wrist -> middle MCP), resampled to 30 fps."""
    from signtranslator.data_engineering import fingerspelling_features as FF
    rel = local - local[:, :1]
    unit = np.median(np.linalg.norm(rel[:, 9], axis=-1))
    x = FF.resample_landmarks((rel / unit).astype(np.float32), fps)
    return float(np.median(np.linalg.norm(np.diff(x, axis=0), axis=-1).mean(-1)))


def authored_sigma(source_locals, authored_locals) -> dict:
    """sigma (frames at 30 fps) whose smoothed source median shape-step equals the authored median."""
    from scipy.ndimage import gaussian_filter1d
    target = float(np.median([shape_step(a, 24.) for a in authored_locals]))
    def med(sig):
        return float(np.median([shape_step(gaussian_filter1d(s, sig, axis=0, mode="nearest") if sig > 0 else s, 30.)
                                for s in source_locals]))
    grid = [0., .5, 1., 1.5, 2., 2.5, 3., 4., 5., 6., 8.]
    vals = [med(g) for g in grid]
    sig = next((g for g, v in zip(grid, vals) if v <= target), grid[-1])
    return dict(authored_step=target, source_step=vals[0], grid=dict(zip(map(str, grid), vals)), sigma_frames=sig)


def cmd_sigma(args) -> int:
    import fingerspelling_render_transfer as T
    import fingerspelling_v3r_grade as G
    from signtranslator.generation import fingerspelling as fs
    T.configure("v2")
    sel = json.loads(T.SELECTION_FILE.read_text())
    c, names, _ = T.corpus(Path(args.split_dir))
    src = []
    for item in sel["gate"][:SMOOTH_N]:
        e = T.find(c, names, item)
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        src.append(T.source_hand(rec, pose, left, right)[0])
    auth = [np.stack([fs.world_hand(k) - k.wrist for k in fs.timeline(w)["keys"]]) for w in G.WORDS]
    out = dict(authored_sigma(src, auth), source="the first 60 rt-v2 clips' source hands", authored="the 24 grading words")
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))
    return 0


def person_t_lower(persons, values) -> dict:
    import fingerspelling_l1_v3 as V3
    return V3.person_bounds(persons, values)


def cmd_gi_r(args) -> int:
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_render_transfer as T
    from signtranslator.data_engineering import fingerspelling_features as FF
    T.configure("v2")
    sel = json.loads(T.SELECTION_FILE.read_text())
    c, names, d = T.corpus(Path(args.split_dir))
    store = L1.r2_store()
    import fingerspelling_v3r_grade as G
    v3 = G.load_reader(store)
    v2 = V3.load_v2_checkpoint(store, "cpu")
    entries = [T.find(c, names, i) for i in sel["gate"]]
    aligned = V3.align_entries(v2, c, entries, "cpu")["entries"]
    rng = np.random.default_rng(GI_SEED)
    rows, skipped = [], dict(unaligned=0, misread=0, no_letter=0, no_hand=0)
    for item, e in zip(sel["gate"], entries):
        a = aligned.get(f"{e.shard}:{e.clip}")
        if a is None:
            skipped["unaligned"] += 1
            continue
        if a["reading_cer"] > 0.2:
            skipped["misread"] += 1
            continue
        letters = V3.letter_tokens(e)
        if not letters:
            skipped["no_letter"] += 1
            continue
        k = letters[int(rng.integers(len(letters)))]
        m_left, m_right = int(rng.integers(3, 11)), int(rng.integers(3, 11))
        from signtranslator.data_engineering import fingerspelling_v3 as F3
        lo, hi = F3.crop_window(a["spans"], k, k, m_left, m_right)
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        times = c.shards[e.shard].times(e.clip)
        t0, t1 = lo / FF.TARGET_FPS, hi / FF.TARGET_FPS
        src = F3.crop_landmarks(np.asarray(pose), np.asarray(left), np.asarray(right), times, rec["fps"], t0, t1)
        dd = Path(args.work_dir) / T.WORK_SUBDIR / item["video_name"].replace("/", "_")
        p2, l2, r2, w2, h2, tr = T.hol_arrays(sorted((dd / "hol").glob("*.npz"))[0])
        T.selfie_scope_check(dd, (w2, h2))
        ren = F3.crop_landmarks(p2, l2, r2, tr, float(1 / np.median(np.diff(tr))), t0, t1)
        if src is None or ren is None:
            skipped["no_hand"] += 1
            continue
        xs = []
        for (pp, ll, rr, tt), (w, h, f) in ((src, (rec["width"], rec["height"], float(rec["fps"]))),
                                            (ren, (w2, h2, float(1 / np.median(np.diff(tr)))))):
            x, _ = FF.features_v2(pp, ll, rr, w, h, f, times=tt, lowpass_hz=d.get("lowpass_hz"))
            xs.append(x)
        rows.append(dict(person=e.signer, letter=V3.token_text(e)[k], x=xs))
    reads = V3.read_features(v3, [x for r in rows for x in r["x"]], "cpu")
    persons, ok_src, ok_ren, emp, per_crop = [], [], [], [], []
    for i, r in enumerate(rows):
        s, q = L1.letters_only(reads[2 * i]), L1.letters_only(reads[2 * i + 1])
        per_crop.append(dict(person=r["person"], letter=r["letter"], source=s, render=q))
        persons.append(r["person"])
        ok_src.append(s == r["letter"])
        ok_ren.append(q == r["letter"])
        emp.append(not q)
    by = {}
    for p, a, b in zip(persons, ok_src, ok_ren):
        x = by.setdefault(p, [0, 0, 0])
        x[0] += a
        x[1] += b
        x[2] += 1
    keys = sorted(by)
    arr = np.array([by[k] for k in keys], dtype=float)
    draws = np.random.default_rng(0).integers(0, len(keys), size=(2000, len(keys)))
    s = arr[draws].sum(1)
    gap = (s[:, 0] - s[:, 1]) / s[:, 2]
    pt = person_t_lower(persons, ok_ren)
    out = dict(bounds=BOUNDS, crops=len(rows), skipped=skipped, persons=len(keys),
               source_accuracy=float(np.mean(ok_src)), render_accuracy=float(np.mean(ok_ren)),
               render_empty_share=float(np.mean(emp)), render_person_t=pt,
               gap=float(np.mean(ok_src) - np.mean(ok_ren)), gap_hi=float(np.percentile(gap, 97.5)))
    out["passed"] = dict(crops=len(rows) >= BOUNDS["gi_r_min_crops"],
                         lower=(pt.get("lo") or 0) >= BOUNDS["gi_r_lower_min"],
                         gap=out["gap_hi"] <= BOUNDS["gi_r_gap_hi_max"])
    out["all_passed"] = all(out["passed"].values())
    if args.rows_out:                   # diagnostic only (the verdict is the first read's, committed at 2035c4b)
        Path(args.rows_out).write_text(json.dumps(per_crop, indent=0) + "\n")
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: out[k] for k in ("crops", "source_accuracy", "render_accuracy", "gap", "gap_hi", "passed")},
                     default=float), json.dumps(pt.get("lo")))
    return 0


def cmd_smooth(args) -> int:
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_render_transfer as T
    import fingerspelling_v3r_grade as G
    from signtranslator.data_engineering import fingerspelling_features as FF
    T.configure("v2")
    sigma = json.loads((ROOT / "reports" / "fingerspelling_v3r_smoothness_sigma.json").read_text())["sigma_frames"]
    sel = json.loads(T.SELECTION_FILE.read_text())
    c, names, d = T.corpus(Path(args.split_dir))
    store = L1.r2_store()
    camera = json.loads(T.CAMERA_FILE.read_text())["camera"]
    v3 = G.load_reader(store)
    av = T.Avatar()
    refs, orig, smooth, persons = [], [], [], []
    for item in sel["gate"][:SMOOTH_N]:
        e = T.find(c, names, item)
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        times = c.shards[e.shard].times(e.clip)
        dd = Path(args.work_dir) / "smooth" / item["video_name"].replace("/", "_")
        if not (dd / "hol").exists():
            state, _ = T.source_state(rec, pose, left, right, times, item["video_name"], smooth_sigma_frames=sigma)
            motion, _ = av.motion(state)
            av.render(motion, camera, dd, Path(args.blender), times)
            T.extract([dd / "render.mp4"], dd / "hol")
        xs = []
        for folder in (Path(args.work_dir) / T.WORK_SUBDIR / item["video_name"].replace("/", "_"), dd):
            p2, l2, r2, w2, h2, t2 = T.hol_arrays(sorted((folder / "hol").glob("*.npz"))[0])
            T.selfie_scope_check(folder, (w2, h2))
            x, _ = FF.features_v2(p2, l2, r2, w2, h2, float(1 / np.median(np.diff(t2))), times=t2,
                                  lowpass_hz=d.get("lowpass_hz"))
            xs.append(x)
        a, b = V3.read_features(v3, xs, "cpu")
        refs.append(L1.letters_only(e.prompt))
        orig.append(L1.letters_only(a))
        smooth.append(L1.letters_only(b))
        persons.append(e.signer)
    pb = T.paired_bootstrap(persons, refs, orig, smooth)
    from signtranslator.models import fingerspelling_ctc as M
    out = dict(bounds=BOUNDS, sigma_frames=sigma, clips=len(refs), persons=pb["persons"],
               cer_original_render=M.cer(refs, orig), cer_smoothed_render=M.cer(refs, smooth),
               gap=pb["gap"], gap_hi=pb["gap_hi"], smoothed_empty_share=float(np.mean([not s for s in smooth])))
    out["passed"] = dict(gap=out["gap_hi"] <= BOUNDS["smooth_gap_hi_max"],
                         silence=out["smoothed_empty_share"] <= BOUNDS["smooth_max_empty"])
    out["all_passed"] = all(out["passed"].values())
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, default=float))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name, fn in (("gi-r", cmd_gi_r), ("sigma", cmd_sigma), ("smooth", cmd_smooth)):
        c = sub.add_parser(name)
        c.add_argument("--split-dir", required=True)
        c.add_argument("--work-dir")
        c.add_argument("--out", required=True)
        c.add_argument("--rows-out")
        c.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
        c.set_defaults(func=fn)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
