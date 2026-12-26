"""The primary cross-domain gate of instrument L1 v2: FLEURS-ASL-FS sentences (evaluation only, never training).

    fingerspelling_fleurs_gate.py fetch   --files FILES.csv --metadata metadata.json --work-dir DIR [--ahead 12]
    fingerspelling_fleurs_gate.py extract --work-dir DIR [--workers 4] [--stride 2]
    fingerspelling_fleurs_gate.py build   --metadata metadata.json --work-dir DIR --summary FILE
    fingerspelling_fleurs_gate.py upload  --work-dir DIR                                   (R2_* environment)

**Source.** Kaggle ``googleai/fleurs-asl`` (Tanzer 2024, arXiv 2408.13585; fingerspelling annotations arXiv
2408.07065): 1,749 FLORES sentences signed by 5 Certified Deaf Interpreters, one video per document and interpreter
(1920x1080; 60, 30 or 24 fps; no display rotation), sentence start/end times, and per sentence ``fs_terms``: the ordered terms
fingerspelled in it (no times). **Licence CC BY-SA 4.0**, with the dataset's responsible-use requests (blur faces when
publicising, no re-identification, no likeness generation). Videos and landmarks stay in the private R2 prefix
:data:`PREFIX`; the repository holds counts only (no sentence, term or clip name).

**Gate set.** Every sentence, with fs terms or without (the latter for the false-alarm rate). Holistic runs on the whole
document video once (tracking continuous across sentences), at about 30 fps (the rate of FSboard and G5),
through the same extractor as renders and G5 (``fingerspelling_landmarks.extract``, legacy Holistic 0.10.14; rotation
``auto``, a no-op here). Documents come at 60, 30 or 24 fps: ``target_fps`` 30 reads 60 fps every second frame and the
others at full rate. Each sentence is then cut from its start to its end time (no margin) and packed in the cache
layout (``fsboard.pack_clips``; study ``fleurs``, split ``gate``). ``prompt`` holds the sentence's fs terms joined by
:data:`TERM_SEP` (empty for sentences without fingerspelling); ``signer_id`` is the interpreter number. No model is run
here.

**Use.** Evaluation of a declared L1 v2 only (``reports/fingerspelling_instrument_rule_v2.md``). Never trained on, never
used for checkpoint choice.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from signtranslator.data_engineering import fingerspelling_features as FF  # noqa: E402
from signtranslator.data_engineering import fsboard as FSB  # noqa: E402

PREFIX = "acquisition/2026-10-17-v1/fleurs-asl-v1"
GATE_KEY = f"{PREFIX}/derived/fingerspelling-gate-v1/sentences.npz"
DATASET = "googleai/fleurs-asl"
KAGGLE = Path.home() / ".venvs" / "sign-translator" / "bin" / "kaggle"
TERM_SEP = "\t"
TARGET_FPS = 30.0       # 60 fps documents are read every 2nd frame; 24 and 30 fps documents at full rate
ATTRIBUTION = ("FLEURS-ASL (Tanzer, arXiv 2408.13585; fingerspelling annotations arXiv 2408.07065), Google, licensed "
               "under CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/); evaluation only; landmarks "
               "extracted by this project, private.")


def letters(term: str) -> str:
    return "".join(c for c in term.lower() if "a" <= c <= "z")


def terms_prompt(terms) -> str:
    """The gate's prompt field: the sentence's fs terms in order, joined by TERM_SEP (tab is outside L1's charset)."""
    terms = [str(t) for t in (terms or [])]
    if any(TERM_SEP in t for t in terms):
        raise ValueError("a term holds the separator")
    return TERM_SEP.join(terms)


def prompt_terms(prompt: str) -> list[str]:
    return [t for t in prompt.split(TERM_SEP) if t] if prompt else []


def needed_videos(metadata: list) -> list[str]:
    return sorted({e["video_name"] for e in metadata})


def put_once_etag(store, key: str, payload: bytes) -> str:
    """Write-once upload verified by the object's ETag (the MD5 of a single-part PUT) instead of a full re-read: the
    home uplink is ~1-2 MB/s, and re-reading 26.6 GB of video would add a third of the traffic."""
    from botocore.exceptions import ClientError
    md5 = hashlib.md5(payload).hexdigest()
    try:
        store._call(lambda: store.s3.put_object(Bucket=store.bucket, Key=key, Body=payload, IfNoneMatch="*",
                                                Metadata={"sha256": hashlib.sha256(payload).hexdigest()}))
        status = "written"
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in ("PreconditionFailed", "412"):
            raise
        status = "already_present"
    head = store._call(lambda: store.s3.head_object(Bucket=store.bucket, Key=key))
    if head["ETag"].strip('"') != md5 or head["ContentLength"] != len(payload):
        return "exists_different" if status == "already_present" else "verify_failed"
    return status


def store():
    from signtranslator.data.text_motion_dataset import R2Store
    return R2Store(os.environ)


def cmd_fetch(args) -> int:
    """Download each needed video once (size checked against the listing), write it once to R2, leave it in
    ``work/videos`` for ``extract`` (which deletes it). Keeps at most ``--ahead`` videos on disk."""
    meta = json.loads(Path(args.metadata).read_text())
    sizes = {l.split(",")[0].rsplit("/", 1)[-1]: int(l.split(",")[1]) for l in Path(args.files).read_text().splitlines()
             if "/videos/" in l}
    work = Path(args.work_dir)
    (work / "videos").mkdir(parents=True, exist_ok=True)
    done_file = work / "fetched.jsonl"
    done = {json.loads(l)["name"] for l in done_file.read_text().splitlines()} if done_file.exists() else set()
    s = store()
    for k, name in enumerate(needed_videos(meta)):
        if name in done or k % args.shards != args.shard:
            continue
        while len(list((work / "videos").glob("*.mp4"))) >= args.ahead:
            time.sleep(10)
        tmp = work / f"dltmp-{args.shard}"
        got = tmp / "fleurs-asl-v1" / "videos" / name
        for attempt in range(4):
            subprocess.run([str(KAGGLE), "datasets", "download", DATASET, "-f", f"fleurs-asl-v1/videos/{name}", "-p",
                            str(tmp), "--force"], capture_output=True, text=True, timeout=1800)
            if got.exists() and got.stat().st_size == sizes[name]:
                break
            time.sleep(10 * (attempt + 1))
        else:
            print(json.dumps(dict(name=name, status="download_failed")), flush=True)
            continue
        payload = got.read_bytes()
        status = put_once_etag(s, f"{PREFIX}/videos/{name}", payload)
        if status in ("exists_different", "verify_failed"):
            raise SystemExit(f"ALERT {name} differs from the stored copy")
        got.rename(work / "videos" / name)
        row = dict(name=name, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest(), r2=status)
        with open(done_file, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    print(f"fetch done shard {args.shard}", flush=True)
    return 0


def cmd_extract(args) -> int:
    """Extract every fetched video (stride 2), delete the local video after its landmarks exist; loop until the fetch
    has finished and nothing is left."""
    from fingerspelling_landmarks import extract
    work = Path(args.work_dir)
    out = work / "holistic"
    out.mkdir(parents=True, exist_ok=True)
    while True:
        vids = sorted((work / "videos").glob("*.mp4"))
        todo = [v for v in vids if not (out / f"{v.stem}.npz").exists()]
        for v in vids:
            if (out / f"{v.stem}.npz").exists():
                v.unlink()
        if todo:
            batch = todo[: args.workers * 2]
            extract(batch, out, workers=args.workers, rotation="auto", target_fps=args.target_fps)
            for v in batch:
                v.unlink()
            print(json.dumps(dict(extracted=len(list(out.glob("*.npz"))))), flush=True)
            continue
        logs = sorted(work.glob("fetch*.log"))
        if logs and all("fetch done" in f.read_text() for f in logs):
            break
        time.sleep(30)
    print("extract done", flush=True)
    return 0


def cut_sentence(holistic, times, start: float, end: float):
    keep = (times >= start - 1e-6) & (times <= end + 1e-6)
    return holistic[keep], times[keep]


def cmd_build(args) -> int:
    meta = json.loads(Path(args.metadata).read_text())
    work = Path(args.work_dir)
    by_video = collections.defaultdict(list)
    for e in meta:
        by_video[e["video_name"]].append(e)
    clips, skipped = [], collections.Counter()
    for video, rows in sorted(by_video.items()):
        npz = work / "holistic" / (Path(video).stem + ".npz")
        if not npz.exists():
            skipped["video_missing"] += len(rows)
            continue
        z = np.load(npz)
        h, t = z["holistic"].astype(np.float32), np.asarray(z["times"], dtype=np.float64)
        width, height = (int(v) for v in z["size"])
        for e in sorted(rows, key=lambda r: r["start_time_sec"]):
            hh, tt = cut_sentence(h, t, float(e["start_time_sec"]), float(e["end_time_sec"]))
            if len(tt) < 2:
                skipped["too_short"] += 1
                continue
            pose, left, right = FF.from_holistic_array(hh)
            fps = float(1 / np.median(np.diff(tt)))
            clips.append(FSB.Clip(video_name=e["example_id"], signer_id=str(e["signer"]),
                                  prompt=terms_prompt(e["fs_terms"]), fps=fps, width=width, height=height,
                                  study="fleurs", split="gate", pose=pose, left=left, right=right,
                                  timestamps=np.round((tt - tt[0]) * 1e6).astype(np.int64)))
    sha = hashlib.sha256(Path(args.metadata).read_bytes()).hexdigest()
    (work / "sentences.npz").write_bytes(FSB.pack_clips(clips, "fleurs-gate.arrow-00000-of-00001", sha))
    summary = summarise(clips, skipped, len(meta))
    text = json.dumps(summary, indent=1, sort_keys=True)
    Path(args.summary).write_text(text + "\n")
    print(text)
    return 0


def summarise(clips, skipped, planned: int) -> dict:
    """Counts only: sentences, terms, letters, signers, detection, frames."""
    fs = [c for c in clips if c.prompt]
    terms = [t for c in fs for t in prompt_terms(c.prompt)]
    by_signer = collections.Counter(c.signer_id for c in fs)
    present = [float((FF.present(c.left) | FF.present(c.right)).mean()) for c in clips]
    return dict(sentences_planned=planned, sentences_packed=len(clips), skipped=dict(skipped),
                sentences_with_fs=len(fs), sentences_without_fs=len(clips) - len(fs),
                terms=len(terms), terms_two_plus_letters=sum(len(letters(t)) >= 2 for t in terms),
                letters=sum(len(letters(t)) for t in terms), signers=len({c.signer_id for c in clips}),
                fs_sentences_by_signer=dict(sorted(by_signer.items())),
                seconds_total=float(sum(c.frames / c.fps for c in clips)),
                frames_total=int(sum(c.frames for c in clips)),
                fps_median=float(np.median([c.fps for c in clips])) if clips else None,
                any_hand_present_share_median=float(np.median(present)) if present else None,
                target_fps=TARGET_FPS, extractor="legacy MediaPipe Holistic 0.10.14, model_complexity 1 (rotation auto)",
                attribution=ATTRIBUTION, use="evaluation only; never training or checkpoint choice")


def cmd_upload(args) -> int:
    work = Path(args.work_dir)
    s = store()
    st = collections.Counter()
    for p in sorted((work / "holistic").glob("*.npz")):
        st[FSB.put_once(s, f"{PREFIX}/derived/holistic-v1/{p.name}", p.read_bytes())] += 1
    st[FSB.put_once(s, GATE_KEY, (work / "sentences.npz").read_bytes())] += 1
    if any(k == "exists_different" for k in st):
        raise SystemExit(f"ALERT an object exists with different content: {dict(st)}")
    print(json.dumps(dict(st)))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("fetch")
    c.add_argument("--files", required=True)
    c.add_argument("--metadata", required=True)
    c.add_argument("--work-dir", required=True)
    c.add_argument("--ahead", type=int, default=12)
    c.add_argument("--shard", type=int, default=0, help="this fetcher's share: names k with k %% shards == shard")
    c.add_argument("--shards", type=int, default=1)
    c.set_defaults(func=cmd_fetch)
    c = sub.add_parser("extract")
    c.add_argument("--work-dir", required=True)
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--target-fps", type=float, default=TARGET_FPS)
    c.set_defaults(func=cmd_extract)
    c = sub.add_parser("build")
    c.add_argument("--metadata", required=True)
    c.add_argument("--work-dir", required=True)
    c.add_argument("--summary", required=True)
    c.set_defaults(func=cmd_build)
    c = sub.add_parser("upload")
    c.add_argument("--work-dir", required=True)
    c.set_defaults(func=cmd_upload)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
