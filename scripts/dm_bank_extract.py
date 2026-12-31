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
from pathlib import Path, PurePosixPath
import shutil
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
    seconds = {r.stem: r.seconds for r in rows}
    raw_s = sum(i["stop"] - i["start"] for v in episodes.values() for i in v if i["kind"] == "raw")
    clip_s = sum(seconds[i["item"]] for v in episodes.values() for i in v if i["kind"] == "clip")
    counts = dict(items=len(names), raw=sum(i["kind"] == "raw" for v in episodes.values() for i in v),
                  clip_fallback=sum(i["kind"] == "clip" for v in episodes.values() for i in v), episodes=len(episodes),
                  raw_hours=round(raw_s / 3600, 2), clip_hours=round(clip_s / 3600, 2),
                  frames_estimate=int(round((raw_s + clip_s) * 30000 / 1001)))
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


def method_of(item: dict, x: dict) -> str:
    m = x["inference_method"]() + x["ARM_RECOVERY_METHOD"]
    if item["kind"] == "raw":
        return m + f"; cut from the raw video at [{item['start']:.3f}, {item['stop']:.3f}) s (SRT span +- {S.PAD_SECONDS} s), native rate"
    return m + "; the stored 224 x 224 clip (SRT span unusable)"


def extract_landmarks(video: Path, item: dict, models_dir: str) -> bytes:
    """The raw landmarks (``save_raw_landmarks`` bytes) of one item: the raw cut ``[start, stop)`` of ``video`` or the whole small clip."""
    x = extractor(models_dir)
    if item["kind"] == "raw":
        clip = x["extract_clip"](video, x["models"], start_seconds=item["start"], stop_seconds=item["stop"], roi=True,
                                 count_people_every=COUNT_PEOPLE_EVERY)
    else:
        clip = x["extract_clip"](video, x["models"], roi=True, count_people_every=COUNT_PEOPLE_EVERY)
    return x["save_raw_landmarks"](clip)


def solve_item(raw: bytes, item: dict, models_dir: str, *, source_sha256: str) -> tuple[bytes, dict]:
    """(state npz bytes, report) solved from stored raw landmarks: deterministic, so a resumed item re-solves to the same bytes."""
    x = extractor(models_dir)
    method = method_of(item, x)
    clip = x["load_raw_landmarks"](raw)
    state, rep = x["canonical_from_landmarks"](clip, sample_id=item["item"], source_id=SOURCE_ID, source_sha256=source_sha256,
                                               clock_id=f"{SOURCE_ID}:{item['item']}:pts", inference_method=method,
                                               upright_chest=True, upright_root=True)
    with tempfile.TemporaryDirectory() as tmp:
        digest = state.save(Path(tmp) / "s.npz")
        payload = (Path(tmp) / "s.npz").read_bytes()
    times = state.timestamps
    report = dict(item=item["item"], kind=item["kind"], clip=item["clip"], status="converted", state_sha256=digest,
                  landmarks_sha256=hashlib.sha256(raw).hexdigest(), seconds=round(float(times[-1] - times[0]), 4) if len(times) > 1 else 0.,
                  fps=round(float((len(times) - 1) / (times[-1] - times[0])), 4) if len(times) > 1 else None,
                  image_size=list(clip.image_size) if clip.image_size else None, inference_method=method,
                  tracking=tracking(clip, state, rep, x), **({"window": [item["start"], item["stop"]]} if item["kind"] == "raw" else {}))
    return payload, report


def extract_item(video: Path, item: dict, models_dir: str, *, source_sha256: str) -> tuple[bytes, bytes, dict]:
    """(raw landmarks, state npz bytes, report) of one item."""
    raw = extract_landmarks(video, item, models_dir)
    state, report = solve_item(raw, item, models_dir, source_sha256=source_sha256)
    return raw, state, report


def refusal(item: dict, by: str, error: BaseException) -> bytes:
    return S.json_bytes(dict(item=item["item"], kind=item["kind"], clip=item["clip"], status="refused", refused_by=by,
                             reason=f"{type(error).__name__}: {str(error)[:300]}"))


def cached_raw_video(store: S.BankStore, rv: dict, cache_dir: Path) -> Path:
    """The raw video on local disk, shared by every worker on the pod: downloaded once (under an exclusive lock), SHA-checked, renamed into
    place atomically; later callers reuse the checked file."""
    import fcntl
    cache_dir.mkdir(parents=True, exist_ok=True)
    name = PurePosixPath(rv["key"]).name
    path = cache_dir / name
    with open(cache_dir / f".{name}.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            payload = store.get(rv["key"])
            if hashlib.sha256(payload).hexdigest() != rv["sha256"]:
                raise SystemExit(f"{rv['key']}: SHA-256 differs from the plan")
            tmp = cache_dir / f".{name}.{os.getpid()}.tmp"
            tmp.write_bytes(payload)
            os.replace(tmp, path)
    return path


def run_episode(store: S.BankStore, plan: dict, episode: str, models_dir: str, log=print, *, max_items: int = 0,
                only: list | None = None, video_cache: Path | None = None) -> dict:
    """Every item of one episode not yet reported (the first ``max_items`` only, for a smoke): landmarks, state, then the report, all
    write-once. **Resume:** an item with a report is done; an item whose landmarks are stored but whose report is not (a run stopped
    between the writes) is re-solved from the stored landmarks, never re-extracted, so the state and report it writes are the same bytes
    a finished run would have written (verify-or-skip under write-once). **Refusals:** ``ValueError`` (no usable person or frames) is
    refused by ``extraction``; any other ``Exception`` from one item (a decoder or landmarker error) is refused by ``error:<type>`` and
    the shard goes on, so one bad item cannot stall it. A write-once conflict (``PermissionError``) or a SHA mismatch (``SystemExit``)
    still stops the job. Returns counts and smoke statistics (frames, extraction seconds, tracking sums)."""
    items = plan["items"][episode][:max_items or None]
    if only is not None:                                 # one chunk of the episode's items (the shared work queue)
        want = set(only)
        items = [i for i in items if i["item"] in want]
    todo = [i for i in items if not store.exists(S.derived_key(STAGE, "reports", i["item"], ".json"))]
    counts = dict(episode_items=len(items), resumed=len(items) - len(todo), converted=0, refused=0, errors=0, re_solved=0, frames=0,
                  extract_seconds=0., hand_any=0., forearm_best=0., raw=0, extracted=0)
    if not todo:
        return counts
    with tempfile.TemporaryDirectory() as tmp:
        video = None
        for item in todo:
            rk = S.derived_key(STAGE, "reports", item["item"], ".json")
            lk = S.derived_key(STAGE, "landmarks", item["item"], ".npz")
            sk = S.derived_key(STAGE, "states", item["item"], ".npz")
            source_sha = plan["raw_videos"][episode]["sha256"] if item["kind"] == "raw" else item["sha256"]
            extracted = False
            try:
                if store.exists(lk):                     # stopped after the landmarks: re-solve, never re-extract
                    raw = store.get(lk)
                    counts["re_solved"] += 1
                else:
                    extracted = True
                    t = time.monotonic()
                    if item["kind"] == "raw":
                        if video is None and video_cache is not None:
                            video = cached_raw_video(store, plan["raw_videos"][episode], video_cache)
                        if video is None:
                            rv = plan["raw_videos"][episode]
                            payload = store.get(rv["key"])
                            if hashlib.sha256(payload).hexdigest() != rv["sha256"]:
                                raise SystemExit(f"{rv['key']}: SHA-256 differs from the plan")
                            video = Path(tmp) / f"{episode}.mp4"
                            video.write_bytes(payload)
                            del payload
                        raw = extract_landmarks(video, item, models_dir)
                    else:
                        small = Path(tmp) / item["clip"]
                        data = store.get(item["key"])
                        if hashlib.sha256(data).hexdigest() != item["sha256"]:
                            raise SystemExit(f"{item['key']}: SHA-256 differs from the plan")
                        small.write_bytes(data)
                        try:
                            raw = extract_landmarks(small, item, models_dir)
                        finally:
                            small.unlink()
                    counts["extract_seconds"] += time.monotonic() - t
                state, report = solve_item(raw, item, models_dir, source_sha256=source_sha)
            except ValueError as error:                  # no usable person or frames: refused, recorded
                store.put(rk, refusal(item, "extraction", error))
                counts["refused"] += 1
                continue
            except PermissionError:                      # a write-once conflict or a guard: never swallowed
                raise
            except Exception as error:                   # noqa: BLE001 - one bad item is recorded and the shard goes on
                store.put(rk, refusal(item, f"error:{type(error).__name__}", error))
                counts["refused"] += 1
                counts["errors"] += 1
                log(f"S1 item refused by {type(error).__name__} (episode {episode})", flush=True)
                continue
            store.put(lk, raw)
            store.put(sk, state)
            store.put(rk, S.json_bytes(dict(report, landmarks_key=lk, state_key=sk)))
            tr = report["tracking"]
            counts["converted"] += 1
            counts["raw"] += item["kind"] == "raw"
            if extracted:                                # frames and tracking of items extracted in this run only (review a):
                counts["extracted"] += 1                 # a re-solved item adds frames without extraction time
                counts["frames"] += tr["frames"]
                counts["hand_any"] += max(tr["hand"].values())
                counts["forearm_best"] += max(tr["forearm"].values())
    return counts


#: the smoke's pass rule (review N5): every check must hold, or the job stops before the full shard
SMOKE_MIN = dict(converted_share=.9, hand_any=.85, forearm_best=.85, frames_per_second_per_worker=8., overall_frames_per_second_per_worker=4.)


def smoke_verdict(total: dict, rule: dict = SMOKE_MIN, *, wall_seconds: float | None = None, workers: int | None = None) -> list[str]:
    """The smoke checks that fail (empty: pass): items converted, mean tracking (the better hand, the better forearm), and the extraction
    throughput per worker (frames over extraction seconds; at 8 frames/s and 28 workers a shard of 1.9 M frames takes 2.4 h). Only items
    **extracted in this run** count (``extracted``, and the frames and tracking sums ``run_episode`` keeps for them): resumed and re-solved
    items are not evidence about this run (review a)."""
    tried = total["extracted"] + total["refused"]
    fails = []
    if not tried or total["extracted"] / tried < rule["converted_share"]:
        fails.append(f"extracted {total['extracted']} of {tried} tried in this run (< {rule['converted_share']:.0%})")
    n = max(total["extracted"], 1)
    if total["hand_any"] / n < rule["hand_any"]:
        fails.append(f"mean hand tracking {total['hand_any'] / n:.3f} < {rule['hand_any']}")
    if total["forearm_best"] / n < rule["forearm_best"]:
        fails.append(f"mean forearm {total['forearm_best'] / n:.3f} < {rule['forearm_best']}")
    fps = total["frames"] / total["extract_seconds"] if total["extract_seconds"] > 0 else 0.
    if fps < rule["frames_per_second_per_worker"]:
        fails.append(f"throughput {fps:.1f} frames/s per worker < {rule['frames_per_second_per_worker']}")
    if wall_seconds and workers:            # the pool as a whole (2026-12-31: S1 ran ~4 busy workers of 28 and the per-worker check passed)
        overall = total["frames"] / wall_seconds / workers
        if overall < rule["overall_frames_per_second_per_worker"]:
            fails.append(f"overall throughput {overall:.1f} frames/s per requested worker < {rule['overall_frames_per_second_per_worker']} "
                         f"(idle workers?)")
    return fails


_STORE: dict = {}


def _pool_worker(args) -> dict:
    episode, names, plan_sha, models_dir, store_spec, cache_dir = args
    if "s" not in _STORE:
        from signtranslator.data.dm_bank_source import make_store
        _STORE["s"] = S.BankStore(make_store(store_spec))
        _STORE["plan"] = load_plan(_STORE["s"], plan_sha)
    t = time.monotonic()
    out = run_episode(_STORE["s"], _STORE["plan"], episode, models_dir, only=names,
                      video_cache=Path(cache_dir) if cache_dir else None)
    return dict(out, chunk_seconds=round(time.monotonic() - t, 1), peak_rss=peak_rss_bytes())


#: items per task of the shared work queue (review 2026-12-31: one task per episode left most workers idle)
CHUNK_ITEMS = 4


def work_queue(plan: dict, episodes: list, *, chunk: int = CHUNK_ITEMS, max_items: int = 0) -> list[tuple[str, list]]:
    """[(episode, item names)]: every episode's items (its first ``max_items`` for a smoke) in chunks of ``chunk``, episodes in plan order;
    one pool serves them all, so every worker stays busy until the last chunk, whatever the episodes' sizes."""
    out = []
    for e in episodes:
        names = [i["item"] for i in plan["items"][e][:max_items or None]]
        out += [(e, names[k:k + chunk]) for k in range(0, len(names), chunk)]
    return out


def peak_rss_bytes() -> int:
    """This process's peak resident set size (``ru_maxrss``: kilobytes on Linux, bytes on macOS)."""
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


def memory_limit_bytes() -> int | None:
    """The container's memory limit: cgroup v2 ``memory.max``, else v1 ``memory.limit_in_bytes``, else physical memory."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = Path(path).read_text().strip()
        except OSError:
            continue
        if v.isdigit() and int(v) < 1 << 60:
            return int(v)
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (OSError, ValueError, AttributeError):
        return None


MEMORY_SHARE = .85


def memory_verdict(peak_rss: int, workers: int, limit: int | None, share: float = MEMORY_SHARE) -> list[str]:
    """Fails when the workers' measured peak RSS times their number would exceed ``share`` of the limit (review b: 4.1-4.8 GB per
    MediaPipe worker against 64 GB made 28 workers an out-of-memory risk)."""
    if not limit:
        return ["memory limit unknown"]
    need = peak_rss * workers
    if need > share * limit:
        return [f"memory: peak RSS {peak_rss / 2**30:.2f} GiB x {workers} workers = {need / 2**30:.1f} GiB > {share:.0%} of "
                f"{limit / 2**30:.1f} GiB"]
    return []


def init_worker() -> None:
    """Per worker: one thread for torch and OpenCV (the BLAS libraries take OMP/OPENBLAS/MKL_NUM_THREADS=1 and MALLOC_ARENA_MAX=2 from the
    job's environment); MediaPipe's own XNNPACK threads cannot be set from its Python tasks API."""
    try:
        import torch
        torch.set_num_threads(1)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
    except ImportError:
        pass
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass


def smoke_tasks(store: S.BankStore, plan: dict, episodes: list, n_items: int, *, chunk: int = CHUNK_ITEMS) -> list[tuple[str, list]]:
    """The smoke's tasks (review a): the shard's first ``n_items`` items, in plan order, that have **no report yet** (one listing of the
    reports, not a fixed first-episodes sample that an earlier run may already have done), in chunks."""
    done = {PurePosixPath(k).name[:-len(".json")] for k in store.list(f"{S.BANK_PREFIX}/{STAGE}/reports/") if k.endswith(".json")}
    picked: list[tuple[str, str]] = []
    for e in episodes:
        for i in plan["items"][e]:
            if i["item"] not in done:
                picked.append((e, i["item"]))
                if len(picked) >= n_items:
                    break
        if len(picked) >= n_items:
            break
    out: list[tuple[str, list]] = []
    for e, name in picked:
        if out and out[-1][0] == e and len(out[-1][1]) < chunk:
            out[-1][1].append(name)
        else:
            out.append((e, [name]))
    return out


def cpu_report(workers: int) -> dict:
    """What the job sees of the machine (os.cpu_count, the scheduler affinity, the cgroup quota) and the workers it runs, logged at start."""
    aff = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    quota = None
    try:
        q, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()[:2]
        quota = None if q == "max" else round(int(q) / int(period), 2)
    except (OSError, ValueError):
        pass
    lim = memory_limit_bytes()
    return dict(cpu_count=os.cpu_count(), affinity=aff, cgroup_cpus=quota, workers=workers,
                memory_limit_gib=round(lim / 2**30, 1) if lim else None, omp_num_threads=os.environ.get("OMP_NUM_THREADS"),
                malloc_arena_max=os.environ.get("MALLOC_ARENA_MAX"))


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
    by = {}
    for r in reports:
        if r.get("status") != "converted":
            k = str(r.get("refused_by") or "extraction")
            by[k] = by.get(k, 0) + 1
    return dict(items=len(reports), converted=len(ok), refused=len(reports) - len(ok), refused_by=by,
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
    from signtranslator.data.dm_bank_source import make_store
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
    if a.workers < a.min_workers:
        raise SystemExit(f"ALERT {a.workers} workers, fewer than --min-workers {a.min_workers}")
    load_extractor()["verify_models"](Path(a.models_dir))          # fail at start, not per item
    eps = shard_episodes(plan, a.shard, a.shards)
    fields = ("converted", "refused", "errors", "resumed", "re_solved", "frames", "extract_seconds", "hand_any", "forearm_best", "raw",
              "extracted")
    t0, total, peak = time.monotonic(), dict.fromkeys(fields, 0), 0
    # smoke first: the shard's first not-yet-reported items (real write-once outputs, no shard marker)
    tasks = smoke_tasks(store, plan, eps, a.smoke) if a.smoke else work_queue(plan, eps)
    cache = Path(a.video_cache) if a.video_cache else Path(tempfile.mkdtemp(prefix="dm-bank-s1-videos-"))
    print(f"S1 machine {json.dumps(cpu_report(a.workers))}; {len(tasks)} tasks of <= {CHUNK_ITEMS} items over {len(eps)} episodes",
          flush=True)
    try:
        with ProcessPoolExecutor(max_workers=a.workers, initializer=init_worker) as pool:
            jobs = [(e, names, a.plan_sha256, a.models_dir, a.store, str(cache)) for e, names in tasks]
            for k, out in enumerate(pool.map(_pool_worker, jobs, chunksize=1)):
                for f in total:
                    total[f] += out[f]
                peak = max(peak, int(out.get("peak_rss") or 0))
                if (k + 1) % 25 == 0 or k + 1 == len(jobs):
                    el = time.monotonic() - t0
                    print(f"S1 {k + 1}/{len(jobs)} tasks, converted {total['converted']} (extracted {total['extracted']}), refused "
                          f"{total['refused']} (errors {total['errors']}), resumed {total['resumed']}, re-solved {total['re_solved']}, "
                          f"{total['frames'] / max(el, 1):.0f} frames/s overall, peak worker RSS {peak / 2**30:.2f} GiB ({el:.0f} s)", flush=True)
    finally:
        if not a.video_cache:
            shutil.rmtree(cache, ignore_errors=True)
    total = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in total.items()}
    if a.smoke:
        limit = memory_limit_bytes()
        fails = smoke_verdict(total, wall_seconds=time.monotonic() - t0, workers=a.workers) + memory_verdict(peak, a.workers, limit)
        print(f"S1-SMOKE {a.shard}/{a.shards} {json.dumps(total)} peak worker RSS {peak / 2**30:.2f} GiB x {a.workers} workers vs limit "
              f"{(limit or 0) / 2**30:.1f} GiB ({time.monotonic() - t0:.0f} s): {'PASS' if not fails else 'FAIL ' + '; '.join(fails)}",
              flush=True)
        if fails:
            raise SystemExit("ALERT S1 smoke failed: " + "; ".join(fails))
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
    r.add_argument("--smoke", type=int, default=0, help="smoke: the shard's first N not-yet-reported items only, no shard marker")
    r.add_argument("--min-workers", type=int, default=1, help="refuse to run with fewer workers (the launcher passes 24)")
    r.add_argument("--video-cache", default=None, help="local directory for the raw videos shared by the workers (default: a temporary one)")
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
