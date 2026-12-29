"""Hand-presence extraction for the fresh sets (rule DRAFT ``reports/dm70_fresh_set_rule.md`` §7): the pinned monocular extractor
and the hand-presence value, **nothing else**. No back-translator, recogniser, retrieval model or any other reader is imported or
called (``tests/test_dm70_extract.py`` checks the import closure). No instrument reads any state written here before declaration.

**Input:** the extraction plan (``dm70_fresh_set.py plan --upload``; ``PLAN_KEY``, pinned by ``--plan-sha256``). It holds every
eligible test and dev clip name in its set's hashed order, the stored clip keys and the FLEURS clips with their spans. It holds no
caption, and this job needs no secret.

**Loop, in recorded order:**
1. Draw as the build will: test = ``draw_exact`` (exactly N_TEST, the k rule and its recorded raises), dev = ``draw`` at dev's k.
   Refused clips are skipped.
2. Extract every drawn clip not yet extracted. A clip is **refused** when extraction fails (``ValueError``: no usable person) or its
   hand presence (``acquire_youtube_asl.hand_coverage``: the larger share of frames with a valid hand) is below 0.5.
3. Repeat until a pass extracts nothing new (the set has stopped changing).
Then every FLEURS stratum clip is extracted (report only, no replacement).

**Extractor:** the YouTube-ASL recipe (``extract_video_corpus.convert``): MediaPipe Tasks landmarkers with ROI crops over every frame,
the raw landmarks stored, the state solved from them with the arm-recovery conversion (upright chest and root), models checked
against their pinned SHA-256. DailyMoth clips (224x224, 24 fps) are read as stored. FLEURS clips are cut from their document video
and re-encoded to 720p, 24 fps (``ffmpeg``, libx264 veryfast crf 17), as 2M-Flores was.

**Output** (write-once, under ``EXT``): ``reports|states|landmarks/{dm70,fleurs}/<name>``; ``refused.json`` (the DailyMoth clips
refused, the build's ``--refused`` input); ``log.json`` (every pass); ``DONE.json`` last. A rerun resumes: a clip with a report is
not extracted again.

    python scripts/dm70_extract.py run --store r2 --plan-sha256 <sha> --models-dir /root/work/models --workers 12
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import dm70_fresh_set as F  # noqa: E402   (pure: hashing, ordering and the draw; no model)

EXT = f"{F.OUT_PREFIX}/extraction"
FLEURS_VIDEOS = "acquisition/2026-10-17-v1/fleurs-asl-v1/videos"
FLEURS_FETCHED = ("acquisition/2026-10-17-v1/fleurs-asl-v1/fetched.jsonl", "d8dd6e8e043fb1eb1f23acb6890cd93131f2c362292fc51ab9f9d58ba0f21e21")
FLEURS_TRANSCODE = (720, 24)
COUNT_PEOPLE_EVERY = 24
#: module names the job must never import (instruments and readers); checked by the import-closure test
FORBIDDEN_MODULES = ("state_to_text", "back_translator", "sign_recognizer", "recognizer_corpora", "text_motion_retrieval", "rerank",
                     "bt_corpora", "evaluate_text_to_motion", "evaluator_diagnostics", "sentence_word_spotting", "score_back_translation",
                     "score_generated_retrieval", "word_retrieval", "validate_", "train_state_to_text", "train_sign_recognizer",
                     "transformers")


# ---- the store -----------------------------------------------------------------------------------------------------------------------

class ExtractStore:
    """Reads: the plan, the planned clips' stored keys, the FLEURS videos and their fetch record, and ``EXT`` (resume). Writes: under
    ``EXT`` only, write-once (identical bytes accepted)."""

    def __init__(self, store, plan: dict | None = None) -> None:
        self._s = store
        self.allowed = {F.PLAN_KEY, FLEURS_FETCHED[0]}
        if plan:
            self.allowed |= {k for k, _ in plan["clip_keys"].values()} | {f"{FLEURS_VIDEOS}/{c['video']}" for c in plan["fleurs"]}

    def _readable(self, key: str) -> bool:
        return key in self.allowed or key.startswith(f"{EXT}/")

    def get(self, key: str) -> bytes:
        if not self._readable(key):
            raise SystemExit(f"{key}: not readable by the extraction job")
        return self._s.get(key)

    def exists(self, key: str) -> bool:
        return self._readable(key) and self._s.exists(key)

    def put(self, key: str, payload: bytes) -> str:
        if not key.startswith(f"{EXT}/"):
            raise SystemExit(f"{key}: the extraction job writes under {EXT}/ only")
        if self._s.exists(key):
            if hashlib.sha256(self._s.get(key)).hexdigest() != hashlib.sha256(payload).hexdigest():
                raise SystemExit(f"{key}: already stored with other bytes (write-once)")
            return hashlib.sha256(payload).hexdigest()
        return self._s.put(key, payload)


def load_plan(store, sha256: str) -> dict:
    raw = store.get(F.PLAN_KEY)
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise SystemExit(f"{F.PLAN_KEY}: SHA-256 differs from --plan-sha256")
    plan = json.loads(raw)
    if plan.get("kind") != "dm70-fresh-v1-extraction-plan" or plan["n_test"] != F.N_TEST or plan["salt_test"] != F.SALT_TEST:
        raise SystemExit("not this rule's extraction plan")
    return plan


# ---- the extractor (the only model code) ---------------------------------------------------------------------------------------------

def load_extractor():
    """Every import the extraction path makes: MediaPipe landmarks, the landmark-to-state solver and the hand-presence value."""
    from acquire_youtube_asl import ARM_RECOVERY_METHOD, face_stats, hand_coverage
    from signtranslator.data_engineering.video_landmarks import (
        canonical_from_landmarks, extract_clip, inference_method, load_raw_landmarks, save_raw_landmarks, verify_models)
    return dict(ARM_RECOVERY_METHOD=ARM_RECOVERY_METHOD, face_stats=face_stats, hand_coverage=hand_coverage,
                canonical_from_landmarks=canonical_from_landmarks, extract_clip=extract_clip, inference_method=inference_method,
                load_raw_landmarks=load_raw_landmarks, save_raw_landmarks=save_raw_landmarks, verify_models=verify_models)


_X: dict = {}


def report_key(job: dict) -> str:
    return f"{EXT}/reports/{job['group']}/{job['name']}.json"


def convert_job(job: dict, store, models_dir: str) -> dict:
    """Extract one clip; write landmarks and state, then the report (write-once). Returns the report. Resumes from a stored report."""
    rk = report_key(job)
    if store.exists(rk):
        return dict(json.loads(store.get(rk)), resumed=True)
    if not _X:
        _X.update(load_extractor())
        _X["models"] = _X["verify_models"](Path(models_dir))
    x = _X
    report = dict(group=job["group"], name=job["name"], source_key=job["key"], source_sha256=job.get("sha256"))
    payload = store.get(job["key"])
    if job.get("sha256") and hashlib.sha256(payload).hexdigest() != job["sha256"]:
        raise SystemExit(f"{job['key']}: SHA-256 differs from the plan")
    method = x["inference_method"]() + x["ARM_RECOVERY_METHOD"]
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / Path(job["key"]).name
        video.write_bytes(payload)
        del payload
        if job["group"] == "fleurs":
            height, fps = FLEURS_TRANSCODE
            cut = Path(tmp) / "cut.mp4"
            subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-ss", f"{job['start']:.3f}", "-to", f"{job['end']:.3f}", "-i",
                            str(video), "-an", "-vf", f"scale=-2:{height},fps={fps}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
                            str(cut)], check=True)
            video = cut
            report["transcode"] = dict(height=height, fps=fps, codec="libx264 veryfast crf 17", start=job["start"], end=job["end"])
            method += f"; cut to [{job['start']:.3f}, {job['end']:.3f}] s and transcoded to {height}x{fps} (height x fps) before landmarking"
        try:
            clip = x["extract_clip"](video, x["models"], roi=True, count_people_every=COUNT_PEOPLE_EVERY)
            raw = x["save_raw_landmarks"](clip)
            sid = f"{job['group']}-{job['name']}"
            state, _ = x["canonical_from_landmarks"](
                x["load_raw_landmarks"](raw), sample_id=sid, source_id=f"dm70-fresh-v1-{job['group']}",
                source_sha256=job.get("sha256") or hashlib.sha256(video.read_bytes()).hexdigest(), clock_id=f"{sid}:pts",
                inference_method=method, upright_chest=True, upright_root=True)
        except ValueError as error:
            report.update(status="refused", refused_by="extraction", reason=str(error)[:300], hand_presence=None)
            store.put(rk, json.dumps(report, indent=1, sort_keys=True).encode())
            return report
        path = Path(tmp) / "s.npz"
        digest = state.save(path)
        sk, lk = f"{EXT}/states/{job['group']}/{job['name']}.npz", f"{EXT}/landmarks/{job['group']}/{job['name']}.npz"
        store.put(lk, raw)
        store.put(sk, path.read_bytes())
    presence = float(x["hand_coverage"](state))
    face, yaw = x["face_stats"](state)
    ok = presence >= F.QUALITY_MIN_HAND_PRESENCE
    report.update(status="converted" if ok else "refused", refused_by=None if ok else "hand_presence", hand_presence=round(presence, 4),
                  state_key=sk, state_sha256=digest, landmarks_key=lk, landmarks_sha256=hashlib.sha256(raw).hexdigest(),
                  frames=int(len(state.timestamps)), seconds=float(state.timestamps[-1] - state.timestamps[0]),
                  face_coverage=round(face, 3), median_abs_yaw_deg=None if yaw is None else round(yaw, 1), inference_method=method)
    store.put(rk, json.dumps(report, indent=1, sort_keys=True).encode())
    return report


_STORE: dict = {}


def _pool_worker(args) -> dict:
    job, models_dir, plan_allowed = args
    if "s" not in _STORE:                                   # one client per worker process
        from train_text_to_motion import make_store
        _STORE["s"] = ExtractStore(make_store("r2"))
        _STORE["s"].allowed |= plan_allowed
    return convert_job(job, _STORE["s"], models_dir)


# ---- the loop ----------------------------------------------------------------------------------------------------------------------------

def dm70_job(plan: dict, clip: str) -> dict:
    key, sha = plan["clip_keys"][clip.rsplit(".", 1)[0]]
    return dict(group="dm70", name=clip.rsplit(".", 1)[0], key=key, sha256=sha)


def fleurs_jobs(plan: dict, fetched: dict) -> list[dict]:
    return [dict(group="fleurs", name=c["id"], key=f"{FLEURS_VIDEOS}/{c['video']}", sha256=fetched[c["video"]], start=c["start"], end=c["end"])
            for c in plan["fleurs"]]


def current_draw(plan: dict, refused: frozenset) -> tuple[list[str], list[str], dict]:
    test_rows = [dict(clip=c, video=v) for c, v in plan["test"]]
    dev_rows = [dict(clip=c, video=v) for c, v in plan["dev"]]
    test, st = F.draw_exact(test_rows, plan["n_test"], plan["salt_test"], refused, plan["k_max"])
    kd, _ = F.choose_k(dev_rows, plan["n_dev"], plan["k_max"])
    dev, _ = F.draw(dev_rows, plan["n_dev"], kd, plan["salt_dev"], refused)
    return [r["clip"] for r in test], [r["clip"] for r in dev], dict(st, k_dev=kd)


def run(store, plan: dict, convert, log=print) -> dict:
    """The recorded loop. ``convert(jobs) -> [report]`` extracts a batch (a process pool on a pod, serial in tests)."""
    refused, done, passes = set(), {}, []
    while True:
        test, dev, st = current_draw(plan, frozenset(refused))
        need = [c for c in test + dev if c not in done]
        if not need:
            break
        reports = convert([dm70_job(plan, c) for c in need])
        for c, r in zip(need, reports):
            done[c] = r
            if r["status"] != "converted":
                refused.add(c)
        passes.append(dict(n=len(passes) + 1, extracted=len(need), refused_now=sum(1 for c in need if c in refused),
                           refused_total=len(refused), k_test=st["k_final"], k_raised=st["k_raised"], test=len(test), dev=len(dev)))
        log(f"pass {len(passes)}: {passes[-1]}", flush=True)
    fetched = {json.loads(line)["name"]: json.loads(line)["sha256"] for line in F.pinned(store, FLEURS_FETCHED).decode().splitlines() if line.strip()}
    fl_reports = convert(fleurs_jobs(plan, fetched))
    store.put(f"{EXT}/refused.json", json.dumps(sorted(refused), indent=0).encode())
    summary = dict(kind="dm70-fresh-v1-extraction", plan_sha256=plan.get("_sha256"), passes=passes, k_test=st["k_final"], k_initial=st["k_initial"],
                   k_raised=st["k_raised"], k_dev=st["k_dev"], test=len(test), dev=len(dev), refused=len(refused),
                   refused_by={b: sum(1 for c in refused if done[c].get("refused_by") == b) for b in ("extraction", "hand_presence")},
                   test_sha256=hashlib.sha256("\n".join(test).encode()).hexdigest(), dev_sha256=hashlib.sha256("\n".join(dev).encode()).hexdigest(),
                   fleurs=dict(clips=len(fl_reports), converted=sum(r["status"] == "converted" for r in fl_reports),
                               refused=sum(r["status"] != "converted" for r in fl_reports)),
                   refused_sha256=hashlib.sha256(json.dumps(sorted(refused), indent=0).encode()).hexdigest(), **F.code_identity())
    store.put(f"{EXT}/log.json", json.dumps(dict(passes=passes), indent=1).encode())
    store.put(f"{EXT}/DONE.json", json.dumps(summary, indent=1, sort_keys=True).encode())
    log(f"DM70-EXTRACT-DONE {json.dumps({k: summary[k] for k in ('test', 'dev', 'refused', 'k_test', 'fleurs')})}", flush=True)
    return summary


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=("run",))
    p.add_argument("--store", default="r2")
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--models-dir", required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args(argv)
    from train_text_to_motion import make_store
    base = ExtractStore(make_store(a.store))
    plan = load_plan(base, a.plan_sha256)
    plan["_sha256"] = a.plan_sha256
    store = ExtractStore(make_store(a.store), plan)
    if store.exists(f"{EXT}/DONE.json"):
        print(f"{EXT}/DONE.json exists: nothing to do")
        return 0
    load_extractor()["verify_models"](Path(a.models_dir))                 # fail at start, not per clip
    allowed = frozenset(store.allowed)
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        def convert(jobs):
            out = list(pool.map(_pool_worker, [(j, a.models_dir, allowed) for j in jobs], chunksize=4))
            print(f"  {len(jobs)} clips in {time.monotonic() - t0:.0f} s total", flush=True)
            return out
        run(store, plan, convert)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
