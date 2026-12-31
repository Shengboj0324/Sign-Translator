"""S1 of the DailyMoth news word bank: landmark extraction (``reports/research/dm_news_word_bank.md`` section 3, S1;
``reports/dm_news_bank_build.md``).

**Input:** the training-safe filtered prefix only (``dailymoth.FILTERED_PREFIX``), through ``dm_bank_source.BankStore`` (``GuardedFetch``:
the mirrors are refused, and the prefix is refused unless its ``MANIFEST.json`` records the caption check). 20,390 clips of 217 episodes.

**Extractor:** the one Sem-Lex, YouTube-ASL and the dm70 sets use: ``video_landmarks.extract_clip(roi=True)`` (MediaPipe Tasks with ROI
crops over every decoded frame; models checked against their pinned SHA-256; people counted every ``COUNT_PEOPLE_EVERY`` frames), the raw
landmarks stored, and the state solved from the stored landmarks by ``canonical_from_landmarks(upright_chest=True, upright_root=True)``
(the generator convention: ``acquire_youtube_asl.ARM_RECOVERY_METHOD``, no in-image elbow gate). No reader, recogniser, back-translator or
other instrument is imported (``FORBIDDEN_MODULES``; ``tests/test_dm_bank_extract.py`` checks the import closure).

**What is cut.** Each kept caption's raw-video span, ``dm_bank_source.raw_window``: the SRT span +- 0.5 s, read straight from the
720p raw video at its native rate (no re-encode). When the SRT span is unusable (``raw_window`` is None: a non-positive or over-long span,
or one that disagrees with the stored clip's length) the stored small clip (224 x 224) is extracted instead, and the report says so.

**Unit of work:** one episode (its raw video is fetched once, SHA-checked against the manifest, and deleted after its last item). Shard
``k`` of ``N`` takes the episodes whose rank in ``plan["episodes"]`` is ``k mod N``.

**Outputs** (write-once, private, under ``dm_bank_source.BANK_PREFIX/s1/``): ``landmarks|states/<item>.npz`` and ``reports/<item>.json``
per item (the item is the segment name ``<episode>@<ms>-<ms>`` or, for a fallback, the clip stem), ``shards/<k>-of-<N>.json`` per finished
shard, ``DONE.json`` last (``merge``). A rerun resumes: an item with a report is not extracted again. Every report carries per-clip
tracking: frames with each hand tracked, forearms solved, elbows inside the image, the dominant side (the longer image-plane wrist
path, ``image_dominant``), face frames and the other-person fraction.

**Smoke (Mac, nothing written to the store):** ``smoke`` extracts ``--n`` items twice, from the raw cut and from the small clip, and
prints counts only: hand tracking and elbow-in-image rates per source.

    python scripts/dm_bank_extract.py plan --store r2 [--upload]
    python scripts/dm_bank_extract.py run --store r2 --plan-sha256 <sha> --shard 0 --shards 2 --workers 28 --models-dir /root/work/models
    python scripts/dm_bank_extract.py merge --store r2 --plan-sha256 <sha> --shards 2
    python scripts/dm_bank_extract.py smoke --store r2 --n 20 --models-dir ~/.sign-translator-ops/models
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.data import dailymoth as D  # noqa: E402
from signtranslator.data import dm_bank_source as S  # noqa: E402

STAGE = "s1"
PLAN_KEY = f"{S.BANK_PREFIX}/{STAGE}/plan.json"
DONE_KEY = f"{S.BANK_PREFIX}/{STAGE}/DONE.json"
PLAN_KIND = "dm-news-bank-s1-plan"
COUNT_PEOPLE_EVERY = 24
SOURCE_ID = "dm-news-bank-v1"
#: module names the extraction must never import (instruments and readers); checked by the import-closure test
FORBIDDEN_MODULES = ("state_to_text", "back_translator", "sign_recognizer", "recognizer_corpora", "text_motion_retrieval", "rerank",
                     "bt_corpora", "evaluate_text_to_motion", "evaluator_diagnostics", "sentence_word_spotting", "score_back_translation",
                     "score_generated_retrieval", "word_retrieval", "validate_", "train_state_to_text", "train_sign_recognizer",
                     "transformers", "fingerspelling_grader", "fs_grader")


# ---- the plan ------------------------------------------------------------------------------------------------------------------------

def make_plan(src: S.Source) -> dict:
    """Every clip as one item: the raw cut when its SRT span is usable, else the stored clip; grouped by episode, episodes sorted."""
    rows = src.rows()
    episodes: dict[str, list] = {}
    for r in rows:
        seg = S.segment(r)
        if seg is None:
            item = dict(item=r.stem, kind="clip", clip=r.clip, key=f"{D.FILTERED_PREFIX}clips/{r.clip}")
        else:
            start, stop = S.raw_window(r)
            item = dict(item=seg, kind="raw", clip=r.clip, start=round(start, 3), stop=round(stop, 3))
        item["sha256"] = src.object(item["key"])["sha256"] if item["kind"] == "clip" else None
        episodes.setdefault(r.episode, []).append(item)
    raw = {}
    for ep in episodes:
        key = f"{D.FILTERED_PREFIX}raw_videos/{ep}.mp4"
        raw[ep] = dict(key=key, sha256=src.object(key)["sha256"], bytes=src.object(key)["bytes"])
    names = [i["item"] for items in episodes.values() for i in items]
    if len(names) != len(set(names)):
        raise ValueError("two items share a name")
    D.assert_names_training_safe([n if "@" in n else n + ".mp4" for n in names])
    counts = dict(items=len(names), raw=sum(i["kind"] == "raw" for v in episodes.values() for i in v),
                  clip_fallback=sum(i["kind"] == "clip" for v in episodes.values() for i in v), episodes=len(episodes))
    return dict(kind=PLAN_KIND, manifest_sha256=hashlib.sha256(json.dumps(src.manifest, sort_keys=True).encode()).hexdigest(),
                pad_seconds=S.PAD_SECONDS, episodes=sorted(episodes), items=episodes, raw_videos=raw, counts=counts)


def load_plan(store: S.BankStore, sha256: str) -> dict:
    raw = store.get(PLAN_KEY)
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise SystemExit(f"{PLAN_KEY}: SHA-256 differs from --plan-sha256")
    plan = json.loads(raw)
    if plan.get("kind") != PLAN_KIND:
        raise SystemExit("not an S1 plan")
    return plan


def shard_episodes(plan: dict, shard: int, shards: int) -> list[str]:
    if not 0 <= shard < shards:
        raise ValueError("shard must be in [0, shards)")
    return [e for k, e in enumerate(plan["episodes"]) if k % shards == shard]


# ---- the extractor (the only model code) -----------------------------------------------------------------------------------------------

def load_extractor() -> dict:
    """Every import the extraction makes: MediaPipe landmarks, the landmark-to-state solver, the generator convention's method text."""
    from acquire_youtube_asl import ARM_RECOVERY_METHOD, other_person_fraction
    from signtranslator.data_engineering.video_landmarks import (
        canonical_from_landmarks, elbows_in_image, extract_clip, inference_method, load_raw_landmarks, save_raw_landmarks, verify_models)
    return dict(ARM_RECOVERY_METHOD=ARM_RECOVERY_METHOD, other_person_fraction=other_person_fraction,
                canonical_from_landmarks=canonical_from_landmarks, elbows_in_image=elbows_in_image, extract_clip=extract_clip,
                inference_method=inference_method, load_raw_landmarks=load_raw_landmarks, save_raw_landmarks=save_raw_landmarks,
                verify_models=verify_models)


_X: dict = {}


def extractor(models_dir: str) -> dict:
    if not _X:
        _X.update(load_extractor())
        _X["models"] = _X["verify_models"](Path(models_dir))
    return _X


def image_dominant(clip) -> tuple[str | None, dict]:
    """(dominant side, {side: image path}) by the wrist's image-plane path (pose landmarks seen with visibility >= 0.5 on consecutive
    frames), over the shoulder width: the 3D wrist-from-shoulder speed is not used, because a resting arm's depth jitters (the smoke showed
    equal 3D speeds where the image path differed by 2x)."""
    import numpy as np
    from signtranslator.data_engineering.video_landmarks import L_SHOULDER, L_WRIST, R_SHOULDER, R_WRIST, VISIBILITY_THRESHOLD
    pi = np.asarray(clip.pose_image, dtype=np.float64)
    seen = (np.asarray(clip.pose_visibility) >= VISIBILITY_THRESHOLD) & np.asarray(clip.pose_found, dtype=bool)[:, None]
    width = np.linalg.norm(pi[:, L_SHOULDER] - pi[:, R_SHOULDER], axis=-1)
    good = seen[:, [L_SHOULDER, R_SHOULDER]].all(1)
    scale = float(np.median(width[good])) if good.any() else 1.
    path = {}
    for side, w in (("Left", L_WRIST), ("Right", R_WRIST)):
        ok = seen[1:, w] & seen[:-1, w]
        path[side] = float(np.linalg.norm(np.diff(pi[:, w], axis=0), axis=-1)[ok].sum() / max(scale, 1e-6)) if ok.any() else 0.
    return (max(path, key=lambda s: (path[s], s)) if any(path.values()) else None), path


def tracking(clip, state, report: dict, x: dict) -> dict:
    """Per-clip tracking fractions (of all frames): each hand, each forearm, each elbow inside the image (of pose frames), face, both hands;
    the dominant side (``image_dominant``) and, report only, the mean 3D wrist speed from the shoulder; the other-person fraction."""
    import numpy as np
    from signtranslator.generation.composition_space import wrist_from_shoulder
    T = max(int(report["frames"]), 1)
    pose = np.asarray(clip.pose_found, dtype=bool)
    inside = x["elbows_in_image"](clip.pose_image)
    hands = {s: state.channels[f"{s.lower()}_hand"].valid.any(axis=1) for s in ("Left", "Right")}
    speed = {}
    for side in ("Left", "Right"):
        p, ok = wrist_from_shoulder(state, side)
        both = ok[1:] & ok[:-1]
        speed[side] = float(np.linalg.norm(np.diff(p, axis=0), axis=-1)[both].mean()) if both.any() else 0.
    dominant, path = image_dominant(clip)
    return dict(frames=int(report["frames"]),
                hand={s: round(float(hands[s].mean()), 4) for s in hands},
                both_hands=round(float((hands["Left"] & hands["Right"]).mean()), 4),
                forearm={s: round(report["arm_frames"][f"{s}Forearm"] / T, 4) for s in ("Left", "Right")},
                elbow_in_image={s: round(float((inside[s] & pose).sum() / max(pose.sum(), 1)), 4) for s in inside},
                pose=round(float(pose.mean()), 4), face=round(report["face_frames"] / T, 4),
                dominant=dominant, wrist_image_path={s: round(v, 4) for s, v in path.items()},
                wrist_speed_3d={s: round(v, 6) for s, v in speed.items()},
                other_person=round(float(x["other_person_fraction"](clip)), 4) if clip.other_person is not None else None)


def extract_item(video: Path, item: dict, models_dir: str, *, source_sha256: str) -> tuple[bytes, bytes, dict]:
    """(raw landmarks, state npz bytes, report) of one item: the raw cut ``[start, stop)`` of ``video`` or the whole small clip."""
    x = extractor(models_dir)
    method = x["inference_method"]() + x["ARM_RECOVERY_METHOD"]
    if item["kind"] == "raw":
        clip = x["extract_clip"](video, x["models"], start_seconds=item["start"], stop_seconds=item["stop"], roi=True,
                                 count_people_every=COUNT_PEOPLE_EVERY)
        method += f"; cut from the raw video at [{item['start']:.3f}, {item['stop']:.3f}) s (SRT span +- {S.PAD_SECONDS} s), native rate"
    else:
        clip = x["extract_clip"](video, x["models"], roi=True, count_people_every=COUNT_PEOPLE_EVERY)
        method += "; the stored 224 x 224 clip (SRT span unusable)"
    raw = x["save_raw_landmarks"](clip)
    state, rep = x["canonical_from_landmarks"](x["load_raw_landmarks"](raw), sample_id=item["item"], source_id=SOURCE_ID,
                                               source_sha256=source_sha256, clock_id=f"{SOURCE_ID}:{item['item']}:pts",
                                               inference_method=method, upright_chest=True, upright_root=True)
    with tempfile.TemporaryDirectory() as tmp:
        digest = state.save(Path(tmp) / "s.npz")
        payload = (Path(tmp) / "s.npz").read_bytes()
    times = state.timestamps
    report = dict(item=item["item"], kind=item["kind"], clip=item["clip"], status="converted", state_sha256=digest,
                  landmarks_sha256=hashlib.sha256(raw).hexdigest(), seconds=round(float(times[-1] - times[0]), 4) if len(times) > 1 else 0.,
                  fps=round(float((len(times) - 1) / (times[-1] - times[0])), 4) if len(times) > 1 else None,
                  image_size=list(clip.image_size) if clip.image_size else None, inference_method=method,
                  tracking=tracking(clip, state, rep, x), **({"window": [item["start"], item["stop"]]} if item["kind"] == "raw" else {}))
    return raw, payload, report


def run_episode(store: S.BankStore, plan: dict, episode: str, models_dir: str, log=print) -> dict:
    """Every item of one episode not yet reported: write landmarks, state, then the report (write-once). Returns counts."""
    items = plan["items"][episode]
    todo = [i for i in items if not store.exists(S.derived_key(STAGE, "reports", i["item"], ".json"))]
    counts = dict(episode_items=len(items), resumed=len(items) - len(todo), converted=0, refused=0)
    if not todo:
        return counts
    with tempfile.TemporaryDirectory() as tmp:
        video = None
        if any(i["kind"] == "raw" for i in todo):
            rv = plan["raw_videos"][episode]
            payload = store.get(rv["key"])
            if hashlib.sha256(payload).hexdigest() != rv["sha256"]:
                raise SystemExit(f"{rv['key']}: SHA-256 differs from the plan")
            video = Path(tmp) / f"{episode}.mp4"
            video.write_bytes(payload)
            del payload
        for item in todo:
            rk = S.derived_key(STAGE, "reports", item["item"], ".json")
            try:
                if item["kind"] == "raw":
                    raw, state, report = extract_item(video, item, models_dir, source_sha256=plan["raw_videos"][episode]["sha256"])
                else:
                    small = Path(tmp) / item["clip"]
                    data = store.get(item["key"])
                    if hashlib.sha256(data).hexdigest() != item["sha256"]:
                        raise SystemExit(f"{item['key']}: SHA-256 differs from the plan")
                    small.write_bytes(data)
                    raw, state, report = extract_item(small, item, models_dir, source_sha256=item["sha256"])
                    small.unlink()
            except ValueError as error:          # no usable person or frames: refused, recorded
                store.put(rk, S.json_bytes(dict(item=item["item"], kind=item["kind"], clip=item["clip"], status="refused",
                                                reason=str(error)[:300])))
                counts["refused"] += 1
                continue
            lk = S.derived_key(STAGE, "landmarks", item["item"], ".npz")
            sk = S.derived_key(STAGE, "states", item["item"], ".npz")
            store.put(lk, raw)
            store.put(sk, state)
            store.put(rk, S.json_bytes(dict(report, landmarks_key=lk, state_key=sk)))
            counts["converted"] += 1
    return counts


_STORE: dict = {}


def _pool_worker(args) -> dict:
    episode, plan_sha, models_dir, store_spec = args
    if "s" not in _STORE:
        from train_text_to_motion import make_store
        _STORE["s"] = S.BankStore(make_store(store_spec))
        _STORE["plan"] = load_plan(_STORE["s"], plan_sha)
    t = time.monotonic()
    out = run_episode(_STORE["s"], _STORE["plan"], episode, models_dir)
    return dict(out, episode_seconds=round(time.monotonic() - t, 1))


def summarise(reports: list[dict]) -> dict:
    """Counts and mean tracking rates over reports (no names)."""
    import numpy as np
    ok = [r for r in reports if r.get("status") == "converted"]
    def mean(f):
        v = [f(r) for r in ok]
        v = [x for x in v if x is not None]
        return round(float(np.mean(v)), 4) if v else None
    dom = {}
    for r in ok:
        d = r["tracking"]["dominant"]
        dom[str(d)] = dom.get(str(d), 0) + 1
    return dict(items=len(reports), converted=len(ok), refused=len(reports) - len(ok),
                raw=sum(r.get("kind") == "raw" for r in ok), clip_fallback=sum(r.get("kind") == "clip" for r in ok),
                hours=round(sum(r["seconds"] for r in ok) / 3600, 2),
                hand_any=mean(lambda r: max(r["tracking"]["hand"].values())),
                hand={s: mean(lambda r, s=s: r["tracking"]["hand"][s]) for s in ("Left", "Right")},
                both_hands=mean(lambda r: r["tracking"]["both_hands"]),
                forearm={s: mean(lambda r, s=s: r["tracking"]["forearm"][s]) for s in ("Left", "Right")},
                elbow_in_image={s: mean(lambda r, s=s: r["tracking"]["elbow_in_image"][s]) for s in ("Left", "Right")},
                face=mean(lambda r: r["tracking"]["face"]), dominant=dom,
                wrist_image_path_total={s: round(float(sum(r["tracking"].get("wrist_image_path", {}).get(s, 0.) for r in ok)), 3)
                                        for s in ("Left", "Right")},
                other_person=mean(lambda r: r["tracking"]["other_person"]))


# ---- commands ------------------------------------------------------------------------------------------------------------------------

def open_store(spec: str) -> S.BankStore:
    from train_text_to_motion import make_store
    return S.BankStore(make_store(spec))


def plan_main(a) -> int:
    store = open_store(a.store)
    src = S.open_source(store.fetch)
    plan = make_plan(src)
    body = S.json_bytes(plan)
    print(json.dumps(dict(plan["counts"], sha256=hashlib.sha256(body).hexdigest(), **S.manifest_summary(src.manifest))), flush=True)
    if a.upload:
        store.put(PLAN_KEY, body)
        print(f"stored {PLAN_KEY}", flush=True)
    return 0


def run_main(a) -> int:
    store = open_store(a.store)
    plan = load_plan(store, a.plan_sha256)
    shard_key = f"{S.BANK_PREFIX}/{STAGE}/shards/{a.shard:03d}-of-{a.shards:03d}.json"
    if store.exists(shard_key):
        print(f"{shard_key} exists: nothing to do", flush=True)
        return 0
    load_extractor()["verify_models"](Path(a.models_dir))          # fail at start, not per item
    eps = shard_episodes(plan, a.shard, a.shards)
    if a.smoke_episodes:                     # smoke first: the shard's first episodes, real write-once outputs, no shard marker
        eps = eps[:a.smoke_episodes]
    t0, total = time.monotonic(), dict(converted=0, refused=0, resumed=0)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for k, out in enumerate(pool.map(_pool_worker, [(e, a.plan_sha256, a.models_dir, a.store) for e in eps])):
            for f in total:
                total[f] += out[f]
            print(f"S1 {k + 1}/{len(eps)} episodes, {total} ({time.monotonic() - t0:.0f} s)", flush=True)
    if a.smoke_episodes:
        print(f"S1-SMOKE-DONE {a.shard}/{a.shards} {json.dumps(total)} ({time.monotonic() - t0:.0f} s)", flush=True)
        if total["converted"] == 0 or total["refused"] > total["converted"]:
            raise SystemExit("ALERT S1 smoke: nothing converted, or more refused than converted")
        return 0
    store.put(shard_key, S.json_bytes(dict(shard=a.shard, shards=a.shards, episodes=len(eps), plan_sha256=a.plan_sha256, **total,
                                           seconds=round(time.monotonic() - t0, 1), finished_utc=S.utc_now())))
    print(f"S1-SHARD-DONE {a.shard}/{a.shards} {json.dumps(total)}", flush=True)
    return 0


def merge_main(a) -> int:
    store = open_store(a.store)
    plan = load_plan(store, a.plan_sha256)
    if store.exists(DONE_KEY):
        print(f"{DONE_KEY} exists", flush=True)
        return 0
    for k in range(a.shards):
        if not store.exists(f"{S.BANK_PREFIX}/{STAGE}/shards/{k:03d}-of-{a.shards:03d}.json"):
            raise SystemExit(f"shard {k} of {a.shards} has not finished")
    reports, missing = [], 0
    for ep in plan["episodes"]:
        for item in plan["items"][ep]:
            rk = S.derived_key(STAGE, "reports", item["item"], ".json")
            if not store.exists(rk):
                missing += 1
                continue
            reports.append(json.loads(store.get(rk)))
    if missing:
        raise SystemExit(f"{missing} items have no report: DONE.json not written")
    summary = dict(kind="dm-news-bank-s1-done", plan_sha256=a.plan_sha256, **summarise(reports), finished_utc=S.utc_now())
    store.put(DONE_KEY, S.json_bytes(summary))
    print(f"S1-DONE {json.dumps({k: summary[k] for k in ('items', 'converted', 'refused', 'hours')})}", flush=True)
    return 0


def smoke_items(src: S.Source, n: int, per_episode: int = 5) -> list[tuple]:
    """``n`` rows with a usable raw window, ``per_episode`` each from the first episodes in keyed-hash order (the raw videos fetched
    stay few): [(episode, row)]."""
    rows = [r for r in src.rows() if S.raw_window(r) is not None]
    by_ep: dict[str, list] = {}
    for r in rows:
        by_ep.setdefault(r.episode, []).append(r)
    order = sorted(by_ep, key=lambda e: hashlib.sha256(f"dm-bank-s1-smoke|{e}".encode()).hexdigest())
    out = []
    for e in order:
        rs = sorted(by_ep[e], key=lambda r: hashlib.sha256(f"dm-bank-s1-smoke|{r.clip}".encode()).hexdigest())
        out += [(e, r) for r in rs[:per_episode]]
        if len(out) >= n:
            break
    return out[:n]


def smoke_main(a) -> int:
    """Local: the same items from the raw cut and from the small clip; counts and rates only; nothing is written to the store."""
    store = open_store(a.store)
    src = S.open_source(store.fetch)
    extractor(str(Path(a.models_dir).expanduser()))
    picked = smoke_items(src, a.n)
    out = {"raw": [], "clip": []}
    with tempfile.TemporaryDirectory(dir=a.tmp_dir) as tmp:
        current = None
        for episode, r in picked:
            if current != episode:
                for f in Path(tmp).glob("*.mp4"):
                    f.unlink()
                rv = f"{D.FILTERED_PREFIX}raw_videos/{episode}.mp4"
                video = Path(tmp) / "raw.mp4"
                video.write_bytes(src.get(rv))
                raw_sha = src.object(rv)["sha256"]
                current = episode
            start, stop = S.raw_window(r)
            item = dict(item=S.segment(r), kind="raw", clip=r.clip, start=start, stop=stop)
            _, _, rep = extract_item(video, item, str(Path(a.models_dir).expanduser()), source_sha256=raw_sha)
            out["raw"].append(rep)
            small = Path(tmp) / "small.mp4"
            small.write_bytes(src.get(f"{D.FILTERED_PREFIX}clips/{r.clip}"))
            _, _, rep = extract_item(small, dict(item=r.stem, kind="clip", clip=r.clip), str(Path(a.models_dir).expanduser()),
                                     source_sha256=src.object(f"{D.FILTERED_PREFIX}clips/{r.clip}")["sha256"])
            out["clip"].append(rep)
            small.unlink()
    result = dict(kind="dm-news-bank-s1-smoke", n=len(picked), episodes=len({e for e, _ in picked}),
                  raw=summarise(out["raw"]), clip=summarise(out["clip"]),
                  frames=dict(raw=sum(r["tracking"]["frames"] for r in out["raw"]), clip=sum(r["tracking"]["frames"] for r in out["clip"])))
    print(json.dumps(result, indent=1), flush=True)
    if a.output:
        Path(a.output).write_text(json.dumps(result, indent=1) + "\n")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)
    pl = sub.add_parser("plan")
    pl.add_argument("--store", default="r2")
    pl.add_argument("--upload", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--store", default="r2")
    r.add_argument("--plan-sha256", required=True)
    r.add_argument("--shard", type=int, required=True)
    r.add_argument("--shards", type=int, required=True)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--models-dir", required=True)
    r.add_argument("--smoke-episodes", type=int, default=0, help="smoke: only the shard's first N episodes, no shard marker")
    m = sub.add_parser("merge")
    m.add_argument("--store", default="r2")
    m.add_argument("--plan-sha256", required=True)
    m.add_argument("--shards", type=int, required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--store", default="r2")
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--models-dir", required=True)
    s.add_argument("--tmp-dir", default=None)
    s.add_argument("--output", default=None, help="write the counts-only result here")
    a = p.parse_args(argv)
    return dict(plan=plan_main, run=run_main, merge=merge_main, smoke=smoke_main)[a.command](a)


if __name__ == "__main__":
    raise SystemExit(main())
