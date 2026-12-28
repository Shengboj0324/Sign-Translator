"""Google Isolated Sign Language Recognition 2023 (Kaggle ``asl-signs``) into private R2, and into the L1 cache layout.

    asl_signs_2023.py ingest --work-dir DIR [--threads 4] [--limit-shards N]

**Licence and terms.** Competition data, CC BY 4.0 (any purpose; attribute Google); the competition rules forbid
redistribution of the raw data, so everything stays in the private store (owner accepted the rules 2026-12-27).

**Source.** The competition's single archive (94,477 landmark parquet files, 21 participants, 250 signs; 40.1 GB
stored), read in place over HTTP range requests (never downloaded whole; the Mac keeps >= 30 GB free).

**Written (private R2, write-once):**
- ``RAW/train.csv``, ``RAW/sign_to_prediction_index_map.json``;
- ``RAW/train_landmark_files/<participant>/<sequence>.parquet``: the archive's bytes, each upload checked by its MD5
  against the store's ETag and by its length against the archive's size;
- ``CACHE/aslsigns-train.arrow-XXXXX-of-NNNNN.npz``: the same sequences in the L1 cache layout
  (``fsboard.pack_clips``: pose points 0-24, both hands, NaN where not detected), the true-layout guard applied to
  every array; ``video_name`` = ``<participant>-<sequence>:whole:phone`` (v3's negative-item naming), prompt empty
  (a negative), ``signer_id`` = participant, ``study`` = ``aslsigns``;
- ``LEDGER/shard-XXXXX.json``: per sequence the archive member, its size, SHA-256, and the sign label.

**Declared assumptions:** frame rate 30 fps (the files carry frame numbers, not times); image 480 x 640 (portrait 3:4:
the participants' face-mesh proportions against our own 1080 x 1920 extraction of FSboard give a width/height of
0.76; reports/asl_signs_2023_characterisation.json).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE = "acquisition/2026-10-17-v1/asl-signs-2023-v1"
RAW, CACHE, LEDGER = f"{BASE}/raw", f"{BASE}/cache-v1/aslsigns/train", f"{BASE}/ledger"
ARCHIVE_SIZE = 40118005859
SHARD = 2000
FPS, WIDTH, HEIGHT = 30., 480, 640
ATTRIBUTION = ("Google Isolated Sign Language Recognition 2023 (Kaggle asl-signs), Google, CC BY 4.0; raw data not "
               "redistributed")
_lock = threading.Lock()


def log(*parts):
    with _lock:
        print(time.strftime("%H:%M:%S", time.gmtime()), *parts, flush=True)


class Archive:
    """The competition archive's signed URL (refreshed when it expires) and range reads of it."""

    def __init__(self):
        import requests
        self.session = requests.Session()
        self.url = None
        self.refresh()

    def refresh(self):
        from kaggle.api.kaggle_api_extended import KaggleApi
        from kagglesdk.competitions.types.competition_api_service import ApiDownloadDataFilesRequest
        api = KaggleApi()
        api.authenticate()
        with api.build_kaggle_client() as k:
            req = ApiDownloadDataFilesRequest()
            req.competition_name = "asl-signs"
            self.url = k.competitions.competition_api_client.download_data_files(req).url

    def fetch(self, a: int, b: int) -> bytes:
        for attempt in range(6):
            try:
                r = self.session.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=180)
                if r.status_code in (400, 401, 403):
                    self.refresh()
                    continue
                r.raise_for_status()
                if len(r.content) != b - a + 1:
                    raise IOError("short read")
                return r.content
            except Exception:
                time.sleep(2 + 3 * attempt)
        raise IOError(f"range {a}-{b} failed")

    def zip(self, block: int = 1 << 23) -> zipfile.ZipFile:
        from signtranslator.data_engineering.remote_zip import RangeFile
        return zipfile.ZipFile(RangeFile(self.fetch, ARCHIVE_SIZE, block=block))


def parse(payload: bytes):
    """(pose (T, 25, 3), left (T, 21, 3), right (T, 21, 3), frames (T,)) from one long-format parquet file."""
    import pyarrow.parquet as pq
    t = pq.read_table(io.BytesIO(payload), columns=["frame", "type", "landmark_index", "x", "y", "z"]).to_pydict()
    frame = np.asarray(t["frame"], dtype=np.int64)
    typ = np.asarray(t["type"])
    li = np.asarray(t["landmark_index"], dtype=np.int64)
    xyz = np.stack([np.asarray(t[k], dtype=np.float64) for k in ("x", "y", "z")], axis=1)
    frames = np.unique(frame)
    pos = np.searchsorted(frames, frame)
    out = {}
    for name, kind, n in (("pose", "pose", 25), ("left", "left_hand", 21), ("right", "right_hand", 21)):
        arr = np.full((len(frames), n, 3), np.nan, dtype=np.float32)
        m = (typ == kind) & (li < n)
        arr[pos[m], li[m]] = xyz[m]
        out[name] = arr
    return out["pose"], out["left"], out["right"], frames


def to_clip(pid: str, seq: str, payload: bytes):
    from signtranslator.data_engineering import fsboard as FSB
    pose, left, right, frames = parse(payload)
    for arr, what in ((pose, "pose"), (left, "left hand"), (right, "right hand")):
        FSB.require_true_layout(arr, f"asl-signs {pid}/{seq} {what}")
    times = (frames - frames[0]) / FPS
    return FSB.Clip(video_name=f"{pid}-{seq}:whole:phone", signer_id=str(pid), prompt="", fps=FPS, width=WIDTH,
                    height=HEIGHT, study="aslsigns", split="train", pose=pose, left=left, right=right,
                    timestamps=np.round(times * 1e6).astype(np.int64))


def s3_client():
    import boto3
    return boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT_URL"],
                        aws_access_key_id=os.environ.get("R2_ACCESS_KEY_ID"),
                        aws_secret_access_key=os.environ.get("R2_SECRET_ACCESS_KEY"))


def put_verified(s3, bucket: str, key: str, payload: bytes) -> str:
    """Write once (IfNoneMatch); verified by MD5 == ETag and length; an existing object must be the same bytes."""
    from botocore.exceptions import ClientError
    md5 = hashlib.md5(payload).hexdigest()
    try:
        s3.put_object(Bucket=bucket, Key=key, Body=payload, IfNoneMatch="*")
        status = "written"
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") not in ("PreconditionFailed", "412"):
            raise
        status = "present"
    head = s3.head_object(Bucket=bucket, Key=key)
    if head["ContentLength"] != len(payload) or head["ETag"].strip('"') != md5:
        raise IOError(f"{key}: stored object differs (length {head['ContentLength']} vs {len(payload)})")
    return status


def do_shard(k: int, members: list, total: int, labels: dict, bucket: str) -> dict:
    from signtranslator.data_engineering import fsboard as FSB
    s3 = s3_client()
    name = f"aslsigns-train.arrow-{k:05d}-of-{total:05d}"
    cache_key = f"{CACHE}/{name}.npz"
    try:
        s3.head_object(Bucket=bucket, Key=f"{LEDGER}/shard-{k:05d}.json")
        return dict(shard=k, status="present")
    except Exception:
        pass
    z = Archive().zip()
    clips, ledger = [], []
    for info in members:
        payload = z.read(info.filename)
        if len(payload) != info.file_size:
            raise IOError(f"{info.filename}: {len(payload)} bytes, archive says {info.file_size}")
        _, pid, fname = info.filename.split("/")
        seq = fname[:-len(".parquet")]
        put_verified(s3, bucket, f"{RAW}/{info.filename}", payload)
        clips.append(to_clip(pid, seq, payload))
        ledger.append(dict(member=info.filename, bytes=info.file_size, sha256=hashlib.sha256(payload).hexdigest(),
                           sign=labels.get(info.filename), frames=clips[-1].frames))
    blob = FSB.pack_clips(clips, name, hashlib.sha256(json.dumps(ledger).encode()).hexdigest())
    put_verified(s3, bucket, cache_key, blob)
    put_verified(s3, bucket, f"{LEDGER}/shard-{k:05d}.json",
                 json.dumps(dict(shard=k, cache_key=cache_key, cache_sha256=hashlib.sha256(blob).hexdigest(),
                                 attribution=ATTRIBUTION, sequences=ledger), indent=1).encode())
    return dict(shard=k, status="written", sequences=len(ledger))


def cmd_ingest(args) -> int:
    import csv
    bucket = os.environ["R2_BUCKET"]
    s3 = s3_client()
    z = Archive().zip()
    infos = z.infolist()
    for meta in ("train.csv", "sign_to_prediction_index_map.json"):
        put_verified(s3, bucket, f"{RAW}/{meta}", z.read(meta))
    labels = {r["path"]: r["sign"] for r in csv.DictReader(io.StringIO(z.read("train.csv").decode()))}
    files = sorted((i for i in infos if i.filename.endswith(".parquet")), key=lambda i: i.header_offset)
    shards = [files[i:i + SHARD] for i in range(0, len(files), SHARD)]
    total = len(shards)
    todo = list(enumerate(shards))[: args.limit_shards or None]
    log(f"{len(files)} sequences in {total} shards; {len(todo)} to do")
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        for r in pool.map(lambda kv: do_shard(kv[0], kv[1], total, labels, bucket), todo):
            log(json.dumps(r))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("ingest")
    c.add_argument("--work-dir")
    c.add_argument("--threads", type=int, default=4)
    c.add_argument("--limit-shards", type=int)
    c.set_defaults(func=cmd_ingest)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
