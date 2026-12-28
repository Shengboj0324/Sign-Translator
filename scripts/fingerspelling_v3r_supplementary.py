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
    import render_pool
    jobs = []
    for item in sel["gate"][:SMOOTH_N]:
        dd = Path(args.work_dir) / "smooth" / item["video_name"].replace("/", "_")
        if (dd / "hol").exists():
            continue
        e = T.find(c, names, item)
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        times = c.shards[e.shard].times(e.clip)
        state, _ = T.source_state(rec, pose, left, right, times, item["video_name"], smooth_sigma_frames=sigma)
        jobs.append(dict(state=state, camera=camera, out_dir=str(dd), blender=str(args.blender), times=times))
    render_pool.run(jobs, args.workers, log=T.log)
    v3 = G.load_reader(store)
    refs, orig, smooth, persons = [], [], [], []
    for item in sel["gate"][:SMOOTH_N]:
        e = T.find(c, names, item)
        dd = Path(args.work_dir) / "smooth" / item["video_name"].replace("/", "_")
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


# ---- smoothness-v2 (pre-registered: reports/fingerspelling_v3r_smoothness_v2.md) -----------------------------------

SV2 = dict(clips=60, quantile=0.95, grid=(0., .5, 1., 1.5, 2., 2.5, 3., 4., 5., 6., 8.), gap_hi_max=0.10,
           max_empty=0.05, stretch_range=(0.5, 4.0))
SV2_PREFIX = "training-runs/fingerspelling-l1-v3/render-transfer/smoothness-v2"
SV2_SIGMA_FILE = ROOT / "reports" / "fingerspelling_v3r_smoothness_v2_sigma.json"


def velocity_bandwidth(local: np.ndarray, fps: float, q: float = SV2["quantile"]) -> float | None:
    """The frequency (Hz) below which ``q`` of the hand shape's velocity power lies: wrist-relative points in units of
    the median wrist -> middle-MCP length, resampled to 30 fps, frame differences, Hann-windowed power spectrum summed
    over points and axes. None for fewer than 16 frames."""
    from signtranslator.data_engineering import fingerspelling_features as FF
    rel = np.asarray(local, dtype=np.float64)
    rel = rel - rel[:, :1]
    unit = np.median(np.linalg.norm(rel[:, 9], axis=-1))
    x = FF.resample_landmarks((rel / unit).astype(np.float32), fps).astype(np.float64)
    v = np.diff(x, axis=0).reshape(len(x) - 1, -1)
    if len(v) < 16:
        return None
    v = (v - v.mean(0)) * np.hanning(len(v))[:, None]
    power = (np.abs(np.fft.rfft(v, axis=0)) ** 2).sum(1)
    freqs = np.fft.rfftfreq(len(v), 1 / FF.TARGET_FPS)
    cum = np.cumsum(power)
    return float(freqs[int(np.searchsorted(cum, q * cum[-1]))])


def _shape_30(local: np.ndarray, fps: float) -> np.ndarray:
    from signtranslator.data_engineering import fingerspelling_features as FF
    rel = np.asarray(local, dtype=np.float64)
    rel = rel - rel[:, :1]
    unit = np.median(np.linalg.norm(rel[:, 9], axis=-1))
    x = rel / unit
    if abs(fps - FF.TARGET_FPS) > 1e-6:
        x = FF.resample_landmarks(x.astype(np.float32), fps).astype(np.float64)
    return x.reshape(len(x), -1)


def jerk_ratio(local: np.ndarray, fps: float) -> float | None:
    """The registered smoothness statistic: sqrt(mean |third difference|^2 / mean |first difference|^2) of the hand
    shape (wrist-relative, in wrist -> middle-MCP units) at 30 fps. Dimensionless; white jitter gives sqrt(10) = 3.16,
    slow smooth motion approaches 0. None for fewer than 8 frames."""
    x = _shape_30(local, fps)
    if len(x) < 8:
        return None
    v, j = np.diff(x, axis=0), np.diff(x, 3, axis=0)
    return float(np.sqrt((j ** 2).sum(1).mean() / max((v ** 2).sum(1).mean(), 1e-12)))


def hold_step(local: np.ndarray, fps: float) -> float | None:
    """Information: the median frame-to-frame shape change over the slowest quarter of frames (jitter while holding)."""
    x = _shape_30(local, fps)
    if len(x) < 8:
        return None
    step = np.linalg.norm(np.diff(x, axis=0), axis=1)
    return float(np.median(np.sort(step)[:max(1, len(step) // 4)]))


def authored_reference() -> dict:
    """The authored alphabet's letter rate (median letters/s over the grading words' cores, default timing) and its
    smoothness: the median jerk ratio over the same cores, sampled directly at 30 fps (no resampling); velocity
    bandwidth and hold step as information."""
    import fingerspelling_v3r_grade as G
    from signtranslator.generation import fingerspelling as fs
    rates, jr, bands, holds = {}, {}, {}, {}
    for w in G.WORDS:
        rates[w] = fs.spell(w).record["letters_per_second"]
        tl = fs.timeline(w, fps=30.)
        pts = np.stack([fs.world_hand(k) - k.wrist for k in tl["keys"]])[tl["lo"]:tl["hi"] + 1]
        jr[w], bands[w], holds[w] = jerk_ratio(pts, 30.), velocity_bandwidth(pts, 30.), hold_step(pts, 30.)
    med = lambda d: float(np.median([v for v in d.values() if v is not None]))      # noqa: E731
    return dict(letters_per_second=med(rates), jerk_ratio=med(jr), bandwidth_hz=med(bands), hold_step=med(holds),
                per_word=dict(rates=rates, jerk_ratio=jr, bandwidth_hz=bands, hold_step=holds),
                alphabet_spec_sha256=fs.spec_sha256())


def stretched_hand(rec, pose, left, right, times, span, authored_rate: float):
    """The source spelling hand (render_transfer.source_hand) time-stretched so its letters run at the authored rate:
    ``span`` = (letters, seconds) of the spelled span; returns (local, move, decision, new_times, stretch)."""
    import fingerspelling_render_transfer as T
    from signtranslator.data_engineering import fingerspelling_features as FF
    local, move, decision = T.source_hand(rec, pose, left, right)
    letters, seconds = span
    k = float(np.clip(letters / seconds / authored_rate, *SV2["stretch_range"]))
    t = np.asarray(times, dtype=np.float64)
    local2 = FF.resample_landmarks(local.astype(np.float32), rec["fps"], stretch=k, times=t).astype(np.float64)
    move2 = FF.resample_landmarks(move[:, None, :].astype(np.float32), rec["fps"], stretch=k, times=t)[:, 0].astype(np.float64)
    return local2, move2, dict(decision, stretch=k), np.arange(len(local2)) / FF.TARGET_FPS, k


def spelled_span(aligned_entry, e, times) -> tuple[int, float]:
    """(letters, seconds) of the spelled span: from the v2 alignment (first letter's first frame to the last letter's
    last frame, 30 fps); without an alignment, the whole clip."""
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    from signtranslator.data_engineering import fingerspelling_features as FF
    toks = V3.letter_tokens(e)
    if aligned_entry is not None and toks:
        sp = aligned_entry["spans"]
        return len(toks), (sp[toks[-1]]["last"] - sp[toks[0]]["first"] + 1) / FF.TARGET_FPS
    t = np.asarray(times, dtype=np.float64)
    return len(L1.letters_only(e.prompt)), float(t[-1] - t[0])


def sv2_sources(split_dir: Path, authored_rate: float):
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_render_transfer as T
    T.configure("v2")
    sel = json.loads(T.SELECTION_FILE.read_text())
    c, names, d = T.corpus(split_dir)
    items = sel["gate"][:SV2["clips"]]
    entries = [T.find(c, names, i) for i in items]
    v2 = V3.load_v2_checkpoint(L1.r2_store(), "cpu")
    aligned = V3.align_entries(v2, c, entries, "cpu")["entries"]
    out = []
    for item, e in zip(items, entries):
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        times = c.shards[e.shard].times(e.clip)
        span = spelled_span(aligned.get(f"{e.shard}:{e.clip}"), e, times)
        local, move, decision, new_t, k = stretched_hand(rec, pose, left, right, times, span, authored_rate)
        out.append(dict(item=item, e=e, rec=rec, pose=pose, left=left, right=right, hand=(local, move, decision),
                        times=new_t, stretch=k, span=span, aligned=aligned.get(f"{e.shard}:{e.clip}")))
    return out, d


def cmd_sigma_v2(args) -> int:
    from scipy.ndimage import gaussian_filter1d
    ref = authored_reference()
    src, _ = sv2_sources(Path(args.split_dir), ref["letters_per_second"])
    grid = {}
    for sig in SV2["grid"]:
        sm = [gaussian_filter1d(s["hand"][0], sig, axis=0, mode="nearest") if sig else s["hand"][0] for s in src]
        stat = lambda f: float(np.median([b for b in (f(x, 30.) for x in sm) if b is not None]))  # noqa: E731
        grid[str(sig)] = dict(jerk_ratio=stat(jerk_ratio), bandwidth_hz=stat(velocity_bandwidth), hold_step=stat(hold_step))
    reach = [g for g in SV2["grid"] if grid[str(g)]["jerk_ratio"] <= ref["jerk_ratio"]]
    out = dict(authored=ref, source_by_sigma=grid, sigma_frames=reach[0] if reach else SV2["grid"][-1],
               reached=bool(reach), stretch=dict(median=float(np.median([s["stretch"] for s in src])),
                                                 min=float(min(s["stretch"] for s in src)),
                                                 max=float(max(s["stretch"] for s in src))),
               source_letters_per_second_median=float(np.median([s["span"][0] / s["span"][1] for s in src])),
               clips=len(src))
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "authored"}, default=float),
          {k: ref[k] for k in ("letters_per_second", "jerk_ratio", "bandwidth_hz", "hold_step")})
    return 0


def cmd_smooth_v2(args) -> int:
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_render_transfer as T
    import fingerspelling_v3r_grade as G
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.models import fingerspelling_ctc as M
    sig = json.loads(SV2_SIGMA_FILE.read_text())
    sigma, authored_rate = sig["sigma_frames"], sig["authored"]["letters_per_second"]
    store = L1.r2_store()
    T.once_marker(store, f"{SV2_PREFIX}/render-started.json",
                  dict(sigma_sha256=hashlib.sha256(SV2_SIGMA_FILE.read_bytes()).hexdigest(),
                       prereg_sha256=hashlib.sha256((ROOT / "reports" / "fingerspelling_v3r_smoothness_v2.md").read_bytes()).hexdigest()),
                  resume=args.resume)                                   # BEFORE any render
    src, d = sv2_sources(Path(args.split_dir), authored_rate)
    camera = json.loads(T.CAMERA_FILE.read_text())["camera"]
    import render_pool
    work = Path(args.work_dir)
    jobs = []
    for s in src:
        name = s["item"]["video_name"].replace("/", "_")
        for arm, sg in (("A", 0.), ("B", sigma)) if sigma > 0 else (("A", 0.),):
            dd = work / "smoothness-v2" / arm / name
            if (dd / "hol").exists():
                continue
            if dd.exists():
                import shutil
                shutil.rmtree(dd)
            state, _ = T.source_state(s["rec"], s["pose"], s["left"], s["right"], s["times"], s["item"]["video_name"],
                                      smooth_sigma_frames=sg, hand=s["hand"])
            jobs.append(dict(state=state, camera=camera, out_dir=str(dd), blender=str(args.blender), times=s["times"]))
    render_pool.run(jobs, args.workers, log=T.log)
    v3 = G.load_reader(store)

    def feats(folder: Path, oracle: bool = False):
        p2, l2, r2, w2, h2, t2 = T.hol_arrays(sorted((folder / "hol").glob("*.npz"))[0])
        T.selfie_scope_check(folder, (w2, h2))
        fps = float(1 / np.median(np.diff(t2)))
        if oracle:
            o = np.load(folder / "oracle.npz")
            n = min(len(p2), len(o["left"]))
            p2, l2, r2, t2 = p2[:n], o["left"][:n], o["right"][:n], t2[:n]
        return FF.features_v2(p2, l2, r2, w2, h2, fps, times=t2, lowpass_hz=d.get("lowpass_hz"))[0]
    xs = {k: [] for k in ("ref", "A", "B", "A_oracle", "B_oracle")}
    refs, persons = [], []
    for s in src:
        name = s["item"]["video_name"].replace("/", "_")
        xs["ref"].append(feats(work / T.WORK_SUBDIR / name))
        for arm in ("A", "B"):
            folder = work / "smoothness-v2" / (arm if sigma > 0 else "A") / name   # sigma 0: B is A (not re-rendered)
            xs[arm].append(feats(folder))
            xs[f"{arm}_oracle"].append(feats(folder, oracle=True))
        refs.append(L1.letters_only(s["e"].prompt))
        persons.append(s["e"].signer)
    hy = {k: [L1.letters_only(h) for h in V3.read_features(v3, v, "cpu")] for k, v in xs.items()}
    primary = T.paired_bootstrap(persons, refs, hy["ref"], hy["B"])
    out = dict(prereg="reports/fingerspelling_v3r_smoothness_v2.md", sigma_frames=sigma, authored_rate=authored_rate,
               clips=len(refs), persons=primary["persons"],
               cer={k: M.cer(refs, v) for k, v in hy.items()},
               empty_share={k: float(np.mean([not h for h in v])) for k, v in hy.items()},
               primary_B_vs_rtv2=primary,
               info_A_vs_rtv2=T.paired_bootstrap(persons, refs, hy["ref"], hy["A"]),
               info_B_vs_A=T.paired_bootstrap(persons, refs, hy["A"], hy["B"]),
               stretch=dict(median=float(np.median([s["stretch"] for s in src]))),
               readings=dict(refs=refs, **hy))
    out["passed"] = dict(gap=primary["gap_hi"] <= SV2["gap_hi_max"], silence=out["empty_share"]["B"] <= SV2["max_empty"])
    out["all_passed"] = all(out["passed"].values())
    blob = json.dumps(out, indent=1, sort_keys=True, default=float).encode()
    L1.put_or_fail(store, f"{SV2_PREFIX}/result.json", blob)
    Path(args.out).write_bytes(blob + b"\n")
    print(json.dumps({k: out[k] for k in ("cer", "empty_share", "passed")}, default=float),
          json.dumps({k: primary[k] for k in ("gap", "gap_hi")}))
    return 0


def cmd_repeat(args) -> int:
    """Diagnostic (no gate): re-render the first 60 rt-v2 clips exactly as rt-v2 did (same states, camera, render path),
    with the worker pool, read them with frozen v3, and compare with the readings of the original rt-v2 renders
    (stored by smoothness-v2). Measures how far EEVEE's run-to-run nondeterminism moves the reader, and the pool's
    wall time."""
    import time as _time
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_render_transfer as T
    import fingerspelling_v3r_grade as G
    import render_pool
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.models import fingerspelling_ctc as M
    T.configure("v2")
    sel = json.loads(T.SELECTION_FILE.read_text())
    c, names, d = T.corpus(Path(args.split_dir))
    camera = json.loads(T.CAMERA_FILE.read_text())["camera"]
    items = sel["gate"][:SV2["clips"]]
    work = Path(args.work_dir) / "repeat-rt-v2"
    jobs = []
    for item in items:
        dd = work / item["video_name"].replace("/", "_")
        if (dd / "hol").exists():
            continue
        e = T.find(c, names, item)
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        times = c.shards[e.shard].times(e.clip)
        state, _ = T.source_state(rec, pose, left, right, times, item["video_name"])
        jobs.append(dict(state=state, camera=camera, out_dir=str(dd), blender=str(args.blender), times=times))
    t0 = _time.time()
    results = render_pool.run(jobs, args.workers, log=T.log)
    wall = _time.time() - t0
    v3 = G.load_reader(L1.r2_store())
    xs, refs = [], []
    for item in items:
        dd = work / item["video_name"].replace("/", "_")
        p2, l2, r2, w2, h2, t2 = T.hol_arrays(sorted((dd / "hol").glob("*.npz"))[0])
        T.selfie_scope_check(dd, (w2, h2))
        xs.append(FF.features_v2(p2, l2, r2, w2, h2, float(1 / np.median(np.diff(t2))), times=t2,
                                 lowpass_hz=d.get("lowpass_hz"))[0])
        refs.append(L1.letters_only(T.find(c, names, item).prompt))
    again = [L1.letters_only(h) for h in V3.read_features(v3, xs, "cpu")]
    first = json.loads((ROOT / "reports" / "fingerspelling_v3r_smoothness_v2.json").read_text())["readings"]
    assert first["refs"] == refs
    orig = first["ref"]
    out = dict(clips=len(items), workers=args.workers, rendered=len(jobs), wall_seconds=round(wall, 1),
               seconds_per_clip_wall=round(wall / max(len(jobs), 1), 1), memory=render_pool.memory_summary(results),
               mean_job_seconds=round(float(np.mean([r["seconds"] for r in results if r.get("ok")])), 1) if results else None,
               cer_original=M.cer(refs, orig), cer_repeat=M.cer(refs, again),
               identical_readings=int(sum(a == b for a, b in zip(orig, again))),
               reading_cer_between_runs=M.cer(orig, again))
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out, default=float))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name, fn in (("gi-r", cmd_gi_r), ("sigma", cmd_sigma), ("smooth", cmd_smooth), ("sigma-v2", cmd_sigma_v2),
                     ("smooth-v2", cmd_smooth_v2), ("repeat", cmd_repeat)):
        c = sub.add_parser(name)
        c.add_argument("--split-dir", required=True)
        c.add_argument("--work-dir")
        c.add_argument("--out", required=True)
        c.add_argument("--rows-out")
        c.add_argument("--resume", action="store_true")
        c.add_argument("--workers", type=int, default=4)
        c.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
        c.set_defaults(func=fn)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
