"""Avatar v2 render-transfer check on DEVELOPMENT clips: does the re-skinned mesh show what the rig oracle says?

    avatar_v2_render_transfer.py run --split-dir DIR --work-dir DIR --out reports/avatar_v2_render_transfer.json
                                     [--clips 40 | --draw reports/avatar_v2_render_prereq_fresh_draw.json]
                                     [--fit d3c] [--workers 4]
    avatar_v2_render_transfer.py draw  (-> reports/avatar_v2_render_prereq_fresh_draw.json; no reader, no render)

``draw``: the pre-registered FRESH draw for the frozen candidate's single prerequisite run: rt-v2 gate entries
100-199 (never used by the hand-transfer or redesign work, whose runs took the first 100 and the first 40), ranked by
SHA-256 of ``"avatar-v2-render-prereq-fresh-v1:" + video_name``, the first 40. The gate's own eligibility rule applies
(>= 3 letters, 1.5-8 s, spelling hand present >= 85%).

Clips: the first ``--clips`` rt-v2 gate clips (development persons, never fitted on). Arms, each rendered through the
pinned selfie camera (``fingerspelling_render_transfer.Avatar.render``; render_avatar.py unchanged) and re-extracted
with the clean extractor, in ``<work-dir>/<arm>-<fit>/<video>``:
- ``today``: today's rig, production path (``render_avatar_v2.install("v1", "off")``, i.e. nothing installed);
- ``fix``: avatar v2 with hand fit ``--fit`` (``render_avatar_v2.install("v2", fit)`` in the spawn workers only).
Each render directory holds ``render_info.json`` (arm, fit options, code SHAs, bundle and video SHA-256); a resumed
directory must match the current arm and options, and a failed one is rendered again.

**Reading** exactly as the adoption test's run (``hand_transfer_test``): v2-aligned letter spans on the source (CER
<= 0.2), margins 3-10 (seed 20261231), source-window presence >= 0.85, 12 Hz features, frozen v3 decides, frozen v2 is
the second reader on 12 Hz features, ``selfie_scope_check`` on every render.

**Paired oracle**: for every crop and arm, the same window with the render's extracted pose and the spelling hand
replaced by the rig's own joints projected through the same camera (``oracle.npz``; for v2 with v2 fingertips) — so
render and oracle are read on identical crops. Reported: per arm the render and oracle accuracies, the per-crop paired
gap (oracle - render) and the difference of gaps between arms (fix - today), each with a 95% person-cluster bootstrap
interval; and ``hand_transfer_test.decide`` (unchanged) on the renders as a DEVELOPMENT forecast.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import collections
import dataclasses
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
SEED = 20261231
MAX_WORKERS = 6
CODE = ("scripts/avatar_v2_render_transfer.py", "scripts/render_avatar_v2.py", "scripts/avatar_v2_build.py",
        "signtranslator/hand_transfer/anatomical.py", "signtranslator/hand_transfer/palm_model_v2.py",
        "signtranslator/avatar_v2/hand_rig.py", "signtranslator/avatar_v2/axes.py",
        "signtranslator/avatar_v2/thumb_targets.py", "reports/avatar_v2_hand_rig.json")
_AV = None


def code_shas() -> dict:
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in CODE}


def arm_identity(avatar: str, fit: str) -> dict:
    import render_avatar_v2 as RV
    return dict(avatar=avatar, fit=fit, options=dataclasses.asdict(RV.fit_options(fit)) if fit != "off" else None)


def _init(avatar: str, fit: str):
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    for p in (str(ROOT), str(ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        os.nice(10)
    except OSError:
        pass
    import render_avatar_v2 as RV
    RV.install(avatar, fit)


def _avatar(avatar: str):
    """The worker's Avatar (rig from the installed loader); for v2 its oracle uses the v2 fingertips."""
    global _AV
    if _AV is None:
        import fingerspelling_render_transfer as T
        _AV = T.Avatar()
        if avatar == "v2":
            import render_avatar_v2 as RV
            from signtranslator.avatar_v2.hand_rig import tip_lengths
            from signtranslator.hand_transfer.anatomical import HandSkeleton
            info = RV._STATE["info"]

            def hand_points(globals_, side):
                sk = HandSkeleton.from_rig(_AV.rig, side)
                sk.tip = tip_lengths(info, side)
                gh = globals_[:, [sk.rig_index[n] for n in sk.names]]
                return sk.points(gh[:, :, :3, :3], gh[:, :, :3, 3])
            _AV.hand_points = hand_points
    return _AV


def _job(job: dict) -> dict:
    import fingerspelling_render_transfer as T
    out = Path(job["out_dir"])
    ident = job["identity"]
    info_file = out / "render_info.json"
    if info_file.exists():
        info = json.loads(info_file.read_text())
        # today's arm (v1, nothing installed) does not depend on any CODE file; a v2 arm must match the code too
        same = json.loads(json.dumps(ident))                     # tuples saved as JSON lists
        if info.get("identity") != same or (ident["avatar"] == "v2" and info.get("code") != job["code"]):
            return dict(ok=False, out_dir=str(out), error="existing render made by another arm, fit or code")
        return dict(ok=True, out_dir=str(out), resumed=True)
    if out.exists():                                   # a failed or unfinished render: render it again
        shutil.rmtree(out)
    try:
        av = _avatar(ident["avatar"])
        motion, _ = av.motion(job["state"])
        rendered = av.render(motion, job["camera"], out, Path(job["blender"]), job["times"])
        T.extract([out / "render.mp4"], out / "hol", workers=1)
        info = dict(identity=ident, code=job["code"], bundle_sha256=rendered.get("bundle_sha256"),
                    video_sha256=hashlib.sha256((out / "render.mp4").read_bytes()).hexdigest(),
                    frames=rendered.get("frames"))
        info_file.write_text(json.dumps(info, indent=1) + "\n")
        return dict(ok=True, out_dir=str(out))
    except Exception as error:
        out.mkdir(parents=True, exist_ok=True)
        (out / "failed.txt").write_text(repr(error))
        return dict(ok=False, out_dir=str(out), error=repr(error))


def render_arm(jobs: list, avatar: str, fit: str, workers: int, log) -> list:
    ctx = multiprocessing.get_context("spawn")
    results = []
    with ProcessPoolExecutor(max_workers=max(1, min(workers, MAX_WORKERS)), mp_context=ctx, initializer=_init,
                             initargs=(avatar, fit)) as pool:
        futures = [pool.submit(_job, j) for j in jobs]
        for k, f in enumerate(as_completed(futures), 1):
            results.append(f.result())
            log(f"{avatar}/{fit}: {k}/{len(jobs)}")
    return results


def oracle_arrays(dd: Path, p2, l2, r2, w2, h2, tr):
    """The render's extracted pose with the spelling hand replaced by the projected rig joints (same frames)."""
    from signtranslator.data_engineering import fingerspelling_features as FF
    z = np.load(dd / "oracle.npz")
    ot = np.asarray(z["times"], dtype=np.float64)
    idx = np.clip(np.searchsorted(ot, tr - tr[0]), 0, len(ot) - 1)
    o = {"left": np.asarray(z["left"])[idx], "right": np.asarray(z["right"])[idx]}
    slot = FF.canonical_v2(p2, l2, r2, w2, h2)["slot"]
    hand = np.asarray(l2 if slot == "left" else r2)
    ok = np.isfinite(hand[:, 0, :2]).all(-1)
    dist = {k: float(np.median(np.linalg.norm(v[ok, 0, :2] - hand[ok, 0, :2], axis=-1))) if ok.any() else np.inf
            for k, v in o.items()}
    side = min(dist, key=dist.get)                   # the oracle hand nearest the extracted spelling hand
    oh = o[side].astype(np.float32)
    nan = np.full_like(oh, np.nan)
    return (p2, oh, nan, w2, h2, tr) if slot == "left" else (p2, nan, oh, w2, h2, tr)


def person_bootstrap(rows, fn, n: int = 2000, seed: int = 1) -> dict:
    """Mean of ``fn`` over crops and its 95% interval, resampling persons."""
    rng = np.random.default_rng(seed)
    by = collections.defaultdict(list)
    for r in rows:
        by[r["person"]].append(fn(r))
    persons = sorted(by)
    if not persons:
        return dict(mean=None, lo=None, hi=None)
    stats = []
    for _ in range(n):
        pick = rng.choice(len(persons), len(persons))
        vals = [v for i in pick for v in by[persons[i]]]
        stats.append(np.mean(vals))
    return dict(mean=float(np.mean([v for p in persons for v in by[p]])), lo=float(np.percentile(stats, 2.5)),
                hi=float(np.percentile(stats, 97.5)))


FRESH_SALT = "avatar-v2-render-prereq-fresh-v1:"
FRESH_FILE = ROOT / "reports" / "avatar_v2_render_prereq_fresh_draw.json"
FRESH_PREFIX = "training-runs/hand-transfer/redesign-dev-v1/render-prereq-fresh"
BOUND = 0.04


def git_state() -> dict:
    import subprocess
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout
    return dict(head=head, clean=not dirty.strip())


def cmd_draw(args) -> int:
    import fingerspelling_render_transfer as T
    T.configure("v2")
    gate = json.loads(T.SELECTION_FILE.read_text())["gate"]
    pool = gate[100:200]
    used = gate[:100]
    ranked = sorted(pool, key=lambda it: hashlib.sha256((FRESH_SALT + it["video_name"]).encode()).hexdigest())
    draw = ranked[: args.n]
    overlap = sorted({it["person"] for it in draw} & {it["person"] for it in used[:40]})
    out = dict(salt=FRESH_SALT, pool="rt-v2 gate entries 100-199 (reports/fingerspelling_render_transfer_selection_v2"
               ".json)", selection_sha256=hashlib.sha256(T.SELECTION_FILE.read_bytes()).hexdigest(), n=len(draw),
               persons=len({it["person"] for it in draw}), persons_shared_with_the_iteration_set=len(overlap),
               items=draw)
    FRESH_FILE.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "items"}))
    return 0


def cmd_run(args) -> int:
    import fingerspelling_l1 as L1
    import fingerspelling_l1_v3 as V3
    import fingerspelling_render_transfer as T
    import fingerspelling_v3r_grade as G
    import hand_transfer_test as HTT
    from signtranslator.data_engineering import fingerspelling_features as FF
    from signtranslator.data_engineering import fingerspelling_v3 as F3
    store = L1.r2_store()
    camera = json.loads(T.CAMERA_FILE.read_text())["camera"]
    T.configure("v2")
    c, names, _ = T.corpus(Path(args.split_dir))
    draw_sha = None
    if args.draw:
        payload = Path(args.draw).read_bytes()
        draw_sha = hashlib.sha256(payload).hexdigest()
        drawn = json.loads(payload)
        if draw_sha != args.draw_sha256:
            raise SystemExit(f"ALERT the draw file's SHA-256 {draw_sha} is not the pre-registered {args.draw_sha256}")
        if drawn["selection_sha256"] != hashlib.sha256(T.SELECTION_FILE.read_bytes()).hexdigest():
            raise SystemExit("ALERT the rt-v2 selection file differs from the one the draw was made from")
        state = git_state()
        if not state["clean"]:
            raise SystemExit("ALERT a pre-registered run needs a clean tree at the pre-registration commit")
        marker = dict(draw_sha256=draw_sha, git=state, fit=args.fit, code=code_shas())
        T.once_marker(store, f"{FRESH_PREFIX}/started.json", marker, resume=args.resume)
        sel = drawn["items"]
    else:
        sel = json.loads(T.SELECTION_FILE.read_text())["gate"][: args.clips]
    work = Path(args.work_dir)
    code = code_shas()
    sources = []
    for item in sel:
        e = T.find(c, names, item)
        rec, pose, left, right = c.shards[e.shard].clip(e.clip)
        times = np.asarray(c.shards[e.shard].times(e.clip))
        video = item["video_name"]
        state, _ = T.source_state(dict(rec), np.asarray(pose), np.asarray(left), np.asarray(right), times, video)
        sources.append((e, video, dict(rec), np.asarray(pose), np.asarray(left), np.asarray(right), times, state))
    arms = {"today": ("v1", "off"), "fix": ("v2", args.fit)}
    dirs = {arm: work / f"{arm}-{fit}" for arm, (_, fit) in arms.items()}
    failed = {}
    for arm, (avatar, fit) in arms.items():
        jobs = [dict(state=s[7], camera=camera, out_dir=str(dirs[arm] / s[1].replace("/", "_")), blender=args.blender,
                     times=s[6], identity=arm_identity(avatar, fit), code=code) for s in sources]
        res = render_arm(jobs, avatar, fit, args.workers, T.log)
        retry = [j for j, r in zip(jobs, res) if not r["ok"]]
        if retry:                                      # one retry of each failed render (the pre-registered rule)
            T.log(f"{arm}: retrying {len(retry)} failed render(s) once")
            res = [r for r in res if r["ok"]] + render_arm(retry, avatar, fit, args.workers, T.log)
        failed[arm] = [r for r in res if not r["ok"]]
    v3 = G.load_reader(store)
    v2 = V3.load_v2_checkpoint(store, "cpu")
    rng = np.random.default_rng(SEED)
    rows, skipped = [], collections.Counter()
    for e, video, rec, pose, left, right, times, _ in sources:
        x = FF.features_v2(pose, left, right, rec["width"], rec["height"], float(rec["fps"]), times=times,
                           lowpass_hz=12.0)[0]
        a = HTT.align(v2, x, e.prompt)
        if a is None:
            skipped["unaligned"] += 1
            continue
        spans, cer, text = a
        if cer > 0.2:
            skipped["misread"] += 1
            continue
        cc = FF.canonical_v2(pose, left, right, rec["width"], rec["height"])
        arrays = {}
        for arm in arms:
            dd = dirs[arm] / video.replace("/", "_")
            if (dd / "failed.txt").exists() or not (dd / "render_info.json").exists():
                arrays = None
                break
            p2, l2, r2, w2, h2, tr = T.hol_arrays(sorted((dd / "hol").glob("*.npz"))[0])
            T.selfie_scope_check(dd, (w2, h2))
            arrays[arm] = (p2, l2, r2, w2, h2, tr)
            arrays[f"{arm}_oracle"] = oracle_arrays(dd, p2, l2, r2, w2, h2, tr)
        if arrays is None:
            skipped["render_failed"] += 1
            continue
        for k in [i for i, ch in enumerate(text) if ch.isalpha()]:
            m_l, m_r = (int(rng.integers(3, 11)) for _ in range(2))
            lo, hi = F3.crop_window(spans, k, k, m_l, m_r)
            t0, t1 = lo / FF.TARGET_FPS, hi / FF.TARGET_FPS
            src = F3.crop_landmarks(pose, left, right, times, float(rec["fps"]), t0, t1)
            if src is None:
                skipped["no_hand"] += 1
                continue
            hand = src[1] if cc["slot"] == "left" else src[2]
            if float(FF.present(np.asarray(hand)).mean()) < 0.85:
                skipped["source_window_presence"] += 1
                continue
            xs = {"source": FF.features_v2(*src[:3], rec["width"], rec["height"], float(rec["fps"]), times=src[3],
                                           lowpass_hz=12.0)[0]}
            for arm, (p2, l2, r2, w2, h2, tr) in arrays.items():
                fps = float(1 / np.median(np.diff(tr)))
                ren = F3.crop_landmarks(p2, l2, r2, tr, fps, t0, t1)
                if ren is None:
                    break
                xs[arm] = FF.features_v2(*ren[:3], w2, h2, fps, times=ren[3], lowpass_hz=12.0)[0]
            if len(xs) != 1 + len(arrays):
                skipped["no_render_hand"] += 1
                continue
            rows.append(dict(person=e.signer, letter=text[k], clip=video, x=xs))
    keys = ("source", *arrays_keys(arms))
    for key, model in (("read", v3), ("read_v2", v2)):
        for arm in keys:
            reads = V3.read_features(model, [r["x"][arm] for r in rows], "cpu")
            for r, rd in zip(rows, reads):
                r.setdefault(key, {})[arm] = L1.letters_only(rd)
    for r in rows:
        r.pop("x")

    def ok(r, arm):
        return float(r["read"][arm] == r["letter"])
    out = dict(development=True, clips=len(sources), crops=len(rows), persons=len({r["person"] for r in rows}),
               fit=args.fit, arms={a: arm_identity(*v) for a, v in arms.items()}, code=code, skipped=dict(skipped),
               failed=failed,
               accuracy={arm: person_bootstrap(rows, lambda r, a=arm: ok(r, a)) for arm in keys},
               accuracy_v2={arm: float(np.mean([r["read_v2"][arm] == r["letter"] for r in rows])) for arm in keys},
               gap_oracle_minus_render={arm: person_bootstrap(rows, lambda r, a=arm: ok(r, f"{a}_oracle") - ok(r, a))
                                        for arm in arms},
               gap_difference_fix_minus_today=person_bootstrap(
                   rows, lambda r: (ok(r, "fix_oracle") - ok(r, "fix")) - (ok(r, "today_oracle") - ok(r, "today"))),
               decision_forecast=HTT.decide([dict(r, read=dict(r["read"]), read_v2=dict(r["read_v2"])) for r in rows]),
               per_letter={ch.upper(): dict(n=sum(r["letter"] == ch for r in rows),
                                            **{arm: float(np.mean([r["read"][arm] == ch for r in rows
                                                                   if r["letter"] == ch])) for arm in keys})
                           for ch in "abcdefghijklmnopqrstuvwxyz" if any(r["letter"] == ch for r in rows)},
               per_crop=rows)
    g = out["gap_difference_fix_minus_today"]
    valid = not any(failed.values())
    out["prerequisite"] = dict(bound=BOUND, lo=g["lo"], hi=g["hi"], valid=valid,
                               verdict=("INVALID (a render failed after its retry)" if not valid else
                                        "PASS" if g["lo"] >= -BOUND and g["hi"] <= BOUND else "FAIL"))
    if args.draw:
        out["draw_sha256"] = draw_sha
        out["git"] = git_state()
    Path(args.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    if args.draw:
        L1.put_or_fail(store, f"{FRESH_PREFIX}/result.json", Path(args.out).read_bytes())   # written once
    print(json.dumps({k: out[k] for k in ("crops", "persons", "accuracy", "gap_oracle_minus_render",
                                          "gap_difference_fix_minus_today", "skipped")}, default=float))
    d = out["decision_forecast"]
    print("forecast adopt", d["adopt"], "T1", d["T1"]["mean"], d["T1"]["lower"], "T3 harm", d["T3"]["harm"])
    print("prerequisite", json.dumps(out["prerequisite"]))
    return 0


def arrays_keys(arms) -> list:
    return [k for arm in arms for k in (arm, f"{arm}_oracle")]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("run")
    c.add_argument("--split-dir", required=True)
    c.add_argument("--work-dir", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--clips", type=int, default=40)
    c.add_argument("--fit", default="d3c")
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--blender", default="/Applications/Blender.app/Contents/MacOS/Blender")
    c.add_argument("--draw")
    c.add_argument("--draw-sha256", help="the pre-registered SHA-256 of the --draw file (required with --draw)")
    c.add_argument("--resume", action="store_true", help="continue a pre-registered run after a crash, same work dir")
    c = sub.add_parser("draw")
    c.add_argument("--n", type=int, default=40)
    args = p.parse_args(argv)
    return cmd_draw(args) if args.cmd == "draw" else cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
