"""PopSign ASL v1.0 (Georgia Tech and DPAN, CC BY 4.0): a byte-exact mirror of every per-sign tar in the private store.

Official route (checked 2026-12-29 UTC): the data card at signdata.cc.gatech.edu/view/datasets/popsign_v1_0 ("Popsign v1.0 is
licensed under CC BY 4.0"; access type "External - Open Access") and the publisher's download guide
(signdata.cc.gatech.edu/view/guides/downloading_popsign), which documents plain wget/curl downloads of
``https://signdata.cc.gatech.edu/data/<dataset>/<category>/<split>/<sign>.tar``. No sign-in, account, terms page or CAPTCHA;
``/robots.txt`` is 404 (no rules). No checksums are published.

``data/popsign_v1_0_files.jsonl`` freezes the server's own listing of 2026-12-29 (directory index plus a HEAD request per
file): 1,317 tars (game and non-game, train/val/test), 1,239,153,041,408 bytes, with each file's Content-Length, ETag and
Last-Modified. For each file the run:

1. streams the tar from the source **straight into the store** (no local copy: an S3 multipart upload through boto3), and
   computes SHA-256 and MD5 of the stream as it passes;
2. reads the tar headers from the same stream (Python's ``tarfile``, in a reader thread: nothing is unpacked or executed)
   and keeps the member list (name, size), the participant ids (the clip name's prefix before ``-``), and any unsafe
   member name (absolute or ``..``);
3. checks the byte count against the frozen Content-Length (a mismatch means the source changed: stop, no retry), checks
   the stored object's size, and writes ``records/<category>/<split>/<sign>.json`` beside the tar.

Write-once: a tar whose record exists is skipped (resume). A tar already in the store **without** a record (the 2026-10-27
zebra probe, or a crash between upload and record) is accepted only if a fresh source stream has the same SHA-256 as the
stored bytes; otherwise the run stops for that file and no MANIFEST is written. A failed upload is aborted, so a partial
object never appears under its key.

Three files go first, one at a time: the 2 smallest (single PUT) and the smallest of at least 3 parts (a live smoke of
the source and the multipart path; never a ``SOURCE_UNREADABLE`` entry); the bulk starts only if they pass, then the rest run ``--parallel`` at a time, largest first. ``LICENCE.txt`` (publisher statements, attribution,
citation, full CC BY 4.0 legal code) and ``SOURCE.json`` follow, and ``MANIFEST.json`` is written **last**, only when every
listed file has a record whose bytes match the listing and the store, **or** is one of the pinned ``SOURCE_UNREADABLE``
entries (tars the source itself serves truncated) and failed again, in this run, with the same unreadable-tar error. Those
entries are written into the MANIFEST explicitly (``source_unreadable``, ``files_stored`` / ``files_source_unreadable``,
``complete: false``), so no reader takes the set for complete. A set without ``MANIFEST.json`` is incomplete.

    python scripts/acquire_popsign.py plan
    python scripts/acquire_popsign.py run --store r2 --parallel 6
    python scripts/acquire_popsign.py verify --store r2 --sample 40     # sizes of all, SHA-256 re-read of a sample
    python scripts/acquire_popsign.py verify --store r2 --full          # SHA-256 re-read of all 1.24 TB
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import queue
import re
import sys
import tarfile
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

PREFIX = "acquisition/2026-10-17-v1/popsign-v1"
BASE_URL = "https://signdata.cc.gatech.edu/data/popsign_v1_0"
LISTING = ROOT / "data" / "popsign_v1_0_files.jsonl"
LEGALCODE = ROOT / "data" / "licences" / "cc-by-4.0-legalcode.txt"
#: creativecommons.org/licenses/by/4.0/legalcode.txt as fetched 2026-12-29
LEGALCODE_SHA256 = "9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411"
#: the frozen listing's totals (a guard against an edited listing)
EXPECTED_FILES, EXPECTED_BYTES = 1317, 1_239_153_041_408
CATEGORIES, SPLITS = ("game", "non-game"), ("train", "val", "test")
SIGN_RE = re.compile(r"[A-Za-z0-9_]+")
USER_AGENT = "research-dataset-mirror/1.0"
CHUNK = 1 << 20
PART_SIZE = 64 << 20               # multipart part size: the largest tar (3.5 GiB) is 56 parts
SMOKE_FILES = 3
ATTEMPTS = 4

#: Listing entries the source itself serves as truncated tars: the full listed byte count streams (Content-Length matches),
#: then tar header reading fails with "tar not readable: ReadError: unexpected end of data". Evidence, runs of this script
#: at commit 718f249 (job logs in R2, training-runs/jobs/acq-popsign-<pod>.out):
#:   run 1, pod aklpqiyj0wuy9n, ended 2026-12-29 22:09 UTC (all 1,317 files): both files failed 4 of 4 attempts; the other
#:          1,315 tars were stored and verified;
#:   run 2, pod ao87hegk3vdlge, ended 2026-12-29 22:21 UTC: game/val/aunt (the smallest file left, so the smoke) failed 4 of
#:          4 attempts and the run stopped before the bulk, so game/test/into was not tried;
#:   run 3, pod how0bg5vza2d0f, 2026-12-30 (attempt 3 logged ~14:57 UTC): again game/val/aunt as the smoke, same error.
#: So game/val/aunt has failed identically in 3 runs, game/test/into in 1 run (4 attempts). Nothing else may be added to
#: this set without the same kind of evidence (the identical error on every attempt of separate runs, logged in R2).
#: ``run`` gives each listed entry exactly one fresh attempt per run (it may have been repaired upstream: then it is stored
#: normally); only the same unreadable-tar error marks it ``source_unreadable``; any other error stays a failure.
SOURCE_UNREADABLE = frozenset({"game/test/into", "game/val/aunt"})
UNREADABLE_ERROR = "ReadError: unexpected end of data"          # the tar reader's error that SOURCE_UNREADABLE pins
UNREADABLE_EVIDENCE = {
    "game/test/into": ("'tar not readable: ReadError: unexpected end of data' on 4 of 4 attempts in run 1 (pod "
                       "aklpqiyj0wuy9n, ended 2026-12-29 22:09 UTC) with the full listed byte count streamed; not tried in "
                       "runs 2-3 (they stopped at the game/val/aunt smoke); R2 training-runs/jobs/acq-popsign-*.out"),
    "game/val/aunt": ("'tar not readable: ReadError: unexpected end of data' on 4 of 4 attempts in run 1 (pod "
                      "aklpqiyj0wuy9n, ended 2026-12-29 22:09 UTC) and run 2 (pod ao87hegk3vdlge, ended 22:21 UTC), and "
                      "again in run 3 (pod how0bg5vza2d0f, 2026-12-30 ~14:57 UTC), with the full listed byte count "
                      "streamed; R2 training-runs/jobs/acq-popsign-*.out"),
}

LICENCE_HEADER = """PopSign ASL v1.0 (Georgia Institute of Technology; Deaf Professional Arts Network)
Licence: Creative Commons Attribution 4.0 International (CC BY 4.0)
https://creativecommons.org/licenses/by/4.0/legalcode (full text below, fetched 2026-12-29 UTC)

Publisher statements (read 2026-12-29 UTC):
- Data card, https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/ : "Popsign v1.0 is licensed under CC BY 4.0."
  Access type: "External - Open Access". Intended use: "Safe for research use"; suitable use cases: isolated sign language
  recognition (including mobile applications and games). The card lists as unsuitable use cases: continuous sign language
  recognition, and sign language to English translation ("The data is not intended for use in continuous sign language
  recognition, or sign language to English translation.").
- Paper (NeurIPS 2023 Datasets and Benchmarks, section 7): "PopSign ASL v1.0 is provided under a Creative Commons CC-BY 4.0
  license, specifically so both academics and industry may use it." Software of the collection is MIT-licensed.
- Consent (data card and paper): participants consented to identifiable video of face, torso and hands being used in
  publicly available online databases; anonymised participant ids, no names.

Attribution (required by CC BY 4.0 in any shared adaptation or publication):
  PopSign ASL v1.0, Thad Starner, Sean Forbes, Matthew So, David Martin, Rohit Sridhar, Gururaj Deshpande, Sam Sepah,
  Sahir Shahryar, Khushi Bhardwaj, Tyler Kwok, Daksh Sehgal, Saad Hassan, Bill Neubauer, Sofia Anandi Vempala, Alec Tan,
  Jocelyn Heath, Unnathi Utpal Kumar, Priyanka Vijayaraghavan Mosur, Tavenner M. Hall, Rajandeep Singh,
  Christopher Zhang Cui, Glenn Cameron, Sohier Dane, Garrett Tanzer. "PopSign ASL v1.0: An Isolated American Sign Language
  Dataset Collected via Smartphones", NeurIPS 2023 Datasets and Benchmarks Track. Georgia Institute of Technology and
  Deaf Professional Arts Network. Licensed under CC BY 4.0. Changes made must be indicated.

Project use: owner-approved (2026-12-29) acquisition into the private store for a future clean (releasable) retrain.
The tars are stored byte-exact; nothing is modified. Raw videos show identifiable people: they are not redistributed.
Any released model or derived data carries the attribution above and states the changes made.

=======================================================================
Full licence text (Creative Commons Attribution 4.0 International, legal code):

"""


# ----------------------------------------------------------------------------------------------------------------- listing

def load_listing(path: Path = LISTING, expected: tuple[int, int] | None = (EXPECTED_FILES, EXPECTED_BYTES)) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    seen = set()
    for r in rows:
        if r["category"] not in CATEGORIES or r["split"] not in SPLITS or not SIGN_RE.fullmatch(r["sign"]):
            raise SystemExit(f"ALERT unexpected listing row {r}")
        if not isinstance(r["bytes"], int) or r["bytes"] <= 0:
            raise SystemExit(f"ALERT listing row without a size {r}")
        ident = (r["category"], r["split"], r["sign"])
        if ident in seen:
            raise SystemExit(f"ALERT listing repeats {ident}")
        seen.add(ident)
    if expected is not None and (len(rows), sum(r["bytes"] for r in rows)) != expected:
        raise SystemExit(f"ALERT listing has {len(rows)} files / {sum(r['bytes'] for r in rows)} B, frozen {expected}")
    return rows


def rel(entry: dict) -> str:
    return f"{entry['category']}/{entry['split']}/{entry['sign']}"


def source_url(entry: dict) -> str:
    return f"{BASE_URL}/{rel(entry)}.tar"


def raw_key(entry: dict) -> str:
    return f"{PREFIX}/raw/{rel(entry)}.tar"


def record_key(entry: dict) -> str:
    return f"{PREFIX}/records/{rel(entry)}.json"


def participant(member_name: str) -> str:
    """The clip's participant id: the file name's prefix before the first ``-`` (``<participant>-<time>...mp4``)."""
    return PurePosixPath(member_name).name.split("-")[0]


def unsafe_name(name: str) -> bool:
    p = PurePosixPath(name)
    return name.startswith("/") or p.is_absolute() or ".." in p.parts


# -------------------------------------------------------------------------------------------------------------- streaming

class SourceChanged(Exception):
    """The source no longer matches the frozen listing (size or presence): never retried."""


class TarUnreadable(RuntimeError):
    """The stream had the listed byte count but its tar headers could not be read. Carries the stream's facts."""

    def __init__(self, message: str, reason: str, nbytes: int, sha256: str) -> None:
        super().__init__(message)
        self.reason, self.bytes, self.sha256 = reason, nbytes, sha256


def _ssl_context():
    import ssl
    try:
        import certifi           # the server's chain ends at SSL.com TLS ECC Root CA 2022, absent from some system stores
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def open_url(url: str, timeout: int = 120):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=timeout, context=_ssl_context())


class ChunkPipe:
    """Read side of a bounded chunk queue (for ``tarfile`` in a reader thread). ``b""`` ends the stream."""

    def __init__(self, maxsize: int = 32) -> None:
        self.q: queue.Queue = queue.Queue(maxsize)
        self.buf, self.eof, self.failed = bytearray(), False, threading.Event()

    def feed(self, chunk: bytes) -> None:
        while not self.failed.is_set():
            try:
                self.q.put(chunk, timeout=1)
                return
            except queue.Full:
                continue

    def read(self, n: int = -1) -> bytes:
        while not self.eof and (n < 0 or len(self.buf) < n):
            chunk = self.q.get()
            if not len(chunk):
                self.eof = True
            else:
                self.buf += chunk
        if n < 0:
            n = len(self.buf)
        out = bytes(self.buf[:n])
        del self.buf[:n]
        return out

    def drain(self) -> None:
        while self.read(CHUNK):
            pass


class TarIndex(threading.Thread):
    """Reads tar headers from a :class:`ChunkPipe` (stream mode, member data skipped) and always drains it to the end."""

    def __init__(self, pipe: ChunkPipe) -> None:
        super().__init__(daemon=True)
        self.pipe, self.members, self.unsafe, self.non_regular, self.error = pipe, [], [], 0, None

    def run(self) -> None:
        try:
            with tarfile.open(fileobj=self.pipe, mode="r|", bufsize=CHUNK) as t:
                for m in t:
                    if not m.isreg():
                        self.non_regular += 1
                        continue
                    if unsafe_name(m.name):
                        self.unsafe.append(m.name)
                    self.members.append([m.name, m.size])
        except Exception as error:      # noqa: BLE001 - reported with the file; a corrupt tar fails the file
            self.error = f"{type(error).__name__}: {error}"[:300]
        finally:
            try:
                self.pipe.drain()
            except Exception:           # noqa: BLE001
                self.pipe.failed.set()


class Tee:
    """Readable wrapper of the HTTP body: hashes, counts, and copies every chunk to the tar reader."""

    def __init__(self, raw, pipe: ChunkPipe, expected: int, progress=None) -> None:
        self.raw, self.pipe, self.expected, self.progress = raw, pipe, expected, progress
        self.sha256, self.md5, self.bytes = hashlib.sha256(), hashlib.md5(), 0

    def read(self, n: int = -1) -> bytes:
        """Exactly ``n`` bytes unless the stream ends (a short read would give the multipart upload a short middle part,
        which R2 refuses: every part but the last must have the same size)."""
        to_end = n is None or n < 0                                            # read(): everything that is left
        parts, got = [], 0
        while to_end or got < n:
            piece = self.raw.read(CHUNK if to_end else n - got)
            if not piece:
                break
            parts.append(piece)
            got += len(piece)
        chunk = b"".join(parts)
        if chunk:
            self.sha256.update(chunk)
            self.md5.update(chunk)
            self.bytes += len(chunk)
            view = memoryview(chunk)
            for i in range(0, len(view), CHUNK):                      # bounded pipe: at most 32 MiB queued
                self.pipe.feed(view[i:i + CHUNK])
            if self.progress is not None:
                self.progress.add(len(chunk))
        if self.bytes > self.expected or (not chunk and self.bytes != self.expected):
            # raised inside the upload, so the multipart upload is aborted and no short or long object is stored
            raise IOError(f"source stream gave {self.bytes} bytes, listing {self.expected}")
        return chunk

    def readable(self) -> bool:
        return True


def stream_into(store, key: str | None, reader) -> None:
    """Copy ``reader`` to ``key`` without a local copy (``key=None``: read and discard, for checking a stored tar)."""
    if key is None:
        while reader.read(CHUNK):
            pass
    elif getattr(store, "s3", None) is not None and hasattr(store, "bucket"):
        from boto3.s3.transfer import TransferConfig
        config = TransferConfig(multipart_threshold=PART_SIZE, multipart_chunksize=PART_SIZE, max_concurrency=4,
                                use_threads=True, preferred_transfer_client="classic")
        config.max_in_memory_upload_chunks = 6          # s3transfer setting (not a boto3 argument): <= ~400 MB per file
        store.s3.upload_fileobj(reader, store.bucket, key, Config=config)     # a failed multipart upload is aborted
    else:                                                                      # DirectoryStore (tests)
        path = Path(store.root) / key
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".partial")
        try:
            with tmp.open("wb") as f:
                while True:
                    chunk = reader.read(CHUNK)
                    if not chunk:
                        break
                    f.write(chunk)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        tmp.replace(path)


def object_size(store, key: str) -> int:
    s3 = getattr(store, "s3", None)
    if s3 is not None and hasattr(store, "bucket"):
        return int(s3.head_object(Bucket=store.bucket, Key=key)["ContentLength"])
    return (Path(store.root) / key).stat().st_size


def stored_sha256(store, key: str) -> str:
    h = hashlib.sha256()
    s3 = getattr(store, "s3", None)
    if s3 is not None and hasattr(store, "bucket"):
        body = s3.get_object(Bucket=store.bucket, Key=key)["Body"]
        for block in iter(lambda: body.read(CHUNK), b""):
            h.update(block)
    else:
        with (Path(store.root) / key).open("rb") as f:
            for block in iter(lambda: f.read(CHUNK), b""):
                h.update(block)
    return h.hexdigest()


def fetch(entry: dict, store, key: str | None, opener=open_url, progress=None) -> dict:
    """Stream one tar from the source into ``key`` (or nowhere); return the stream's facts. Raises on any failure."""
    url = source_url(entry)
    try:
        response = opener(url)
    except urllib.error.HTTPError as error:
        if error.code in (404, 410):
            raise SourceChanged(f"{url}: HTTP {error.code}") from error
        raise
    with response:
        status = getattr(response, "status", 200)
        if status != 200:
            raise RuntimeError(f"{url}: HTTP {status}")
        length = response.headers.get("Content-Length") if hasattr(response, "headers") else None
        if length is not None and int(length) != entry["bytes"]:
            raise SourceChanged(f"{url}: Content-Length {length}, listing {entry['bytes']}")
        pipe = ChunkPipe()
        index = TarIndex(pipe)
        index.start()
        tee = Tee(response, pipe, entry["bytes"], progress)
        try:
            stream_into(store, key, tee)
        finally:
            pipe.feed(b"")
            index.join()
    if tee.bytes != entry["bytes"]:
        raise RuntimeError(f"{url}: {tee.bytes} bytes read, listing {entry['bytes']}")
    if index.error:
        raise TarUnreadable(f"{url}: tar not readable: {index.error}", index.error, tee.bytes, tee.sha256.hexdigest())
    return dict(url=url, bytes=tee.bytes, sha256=tee.sha256.hexdigest(), md5=tee.md5.hexdigest(), members=index.members,
                unsafe_members=index.unsafe, non_regular_members=index.non_regular)


# ---------------------------------------------------------------------------------------------------------------- per file

def make_record(entry: dict, facts: dict, *, stored_earlier: bool) -> dict:
    members = facts["members"]
    return dict(schema="popsign-v1-record-1", category=entry["category"], split=entry["split"], sign=entry["sign"],
                key=raw_key(entry), source_url=facts["url"], bytes=facts["bytes"], sha256=facts["sha256"], md5=facts["md5"],
                source_etag=entry.get("etag"), source_last_modified=entry.get("last_modified"),
                members_count=len(members), mp4_count=sum(1 for n, _ in members if n.lower().endswith(".mp4")),
                participants=sorted({participant(n) for n, _ in members}), unsafe_members=facts["unsafe_members"],
                non_regular_members=facts["non_regular_members"], members=members, stored_earlier=stored_earlier,
                licence="CC BY 4.0",
                acquired_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))


def one(entry: dict, store, opener=open_url, progress=None) -> dict:
    """Mirror one file (write-once, resumable). Returns a short status dict; raises on failure."""
    rk, key = record_key(entry), raw_key(entry)
    if store.exists(rk):
        record = json.loads(store.get(rk))
        if record["bytes"] != entry["bytes"] or not store.exists(key) or object_size(store, key) != entry["bytes"]:
            raise SourceChanged(f"{rel(entry)}: record or stored object disagrees with the listing")
        return dict(file=rel(entry), status="already_present", bytes=entry["bytes"])
    if store.exists(key):
        # stored before any record (the 2026-10-27 probe, or a crash after upload): accept only identical bytes
        facts = fetch(entry, store, None, opener, progress)
        old = stored_sha256(store, key)
        if old != facts["sha256"]:
            raise SourceChanged(f"ALERT {key}: stored SHA-256 {old}, source stream {facts['sha256']} (write-once)")
        record = make_record(entry, facts, stored_earlier=True)
    else:
        facts = fetch(entry, store, key, opener, progress)
        size = object_size(store, key)
        if size != entry["bytes"]:
            raise RuntimeError(f"{key}: stored {size} B, listing {entry['bytes']}")
        record = make_record(entry, facts, stored_earlier=False)
    store.put(rk, json.dumps(record, indent=0, sort_keys=True).encode())
    return dict(file=rel(entry), status="stored_earlier_verified" if record["stored_earlier"] else "stored",
                bytes=record["bytes"], members=record["members_count"], sha256=record["sha256"])


def one_with_retries(entry: dict, store, opener=open_url, progress=None, attempts: int = ATTEMPTS, pause: float = 30.,
                     log=print) -> dict:
    for attempt in range(1, attempts + 1):
        try:
            return one(entry, store, opener, progress)
        except SourceChanged as error:
            return dict(file=rel(entry), status="error", error=f"source changed: {error}"[:400], retry=False)
        except Exception as error:      # noqa: BLE001 - network or store hiccup: retried from the start of the file
            message = f"{type(error).__name__}: {error}"[:300]
            if attempt == attempts:
                return dict(file=rel(entry), status="error", error=message, attempts=attempts)
            log(json.dumps(dict(file=rel(entry), status="retry", attempt=attempt, error=message)), flush=True)
            time.sleep(pause * attempt)
    raise AssertionError("unreachable")


def now_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def one_listed_unreadable(entry: dict, store, opener=open_url, progress=None) -> dict:
    """One fresh attempt (no retries) at a ``SOURCE_UNREADABLE`` entry. A readable source is stored like any other file;
    the same unreadable-tar error gives ``status: source_unreadable``; any other error is ``status: error`` (so is a
    repaired source whose bytes differ from truncated bytes already under ``raw/``: write-once, resolved by hand)."""
    if rel(entry) not in SOURCE_UNREADABLE:
        raise ValueError(f"{rel(entry)} is not in SOURCE_UNREADABLE")
    try:
        return one(entry, store, opener, progress)
    except TarUnreadable as error:
        if error.reason != UNREADABLE_ERROR:
            return dict(file=rel(entry), status="error", error=f"TarUnreadable: {error}"[:300], attempts=1)
        result = dict(file=rel(entry), status="source_unreadable", error=f"{error}"[:300], attempts=1,
                      checked_utc=now_utc(), source_url=source_url(entry), listing_bytes=entry["bytes"],
                      stream_bytes=error.bytes, stream_sha256=error.sha256,
                      earlier_evidence=UNREADABLE_EVIDENCE[rel(entry)])
        key = raw_key(entry)
        if store.exists(key):    # the upload completes before the tar check: the truncated bytes may sit under raw/
            stored = stored_sha256(store, key)
            result.update(raw_object_present=True, raw_object_bytes=object_size(store, key), raw_object_sha256=stored,
                          raw_object_matches_stream=stored == error.sha256,
                          raw_object_note="the source's truncated bytes, kept as evidence (no record); not part of the set")
        else:
            result.update(raw_object_present=False)
        return result
    except SourceChanged as error:
        return dict(file=rel(entry), status="error", error=f"source changed: {error}"[:400], retry=False)
    except Exception as error:          # noqa: BLE001 - one attempt only: any other error is a failure of the file
        return dict(file=rel(entry), status="error", error=f"{type(error).__name__}: {error}"[:300], attempts=1)


class Progress:
    def __init__(self, total: int) -> None:
        self.total, self.done, self.lock, self.started = total, 0, threading.Lock(), time.monotonic()

    def add(self, n: int) -> None:
        with self.lock:
            self.done += n

    def line(self, files_done: int, files_total: int) -> str:
        dt = max(1e-6, time.monotonic() - self.started)
        rate = self.done / dt
        eta = (self.total - self.done) / rate / 3600 if rate > 0 else float("inf")
        return (f"PROGRESS {files_done}/{files_total} files, {self.done / 1e9:.1f} of {self.total / 1e9:.1f} GB streamed this "
                f"run, {rate / 1e6:.1f} MB/s, ETA {eta:.1f} h")


# --------------------------------------------------------------------------------------------------------------- run, finish

def run(store, listing: list[dict], *, parallel: int = 6, opener=open_url, log=print, smoke: int = SMOKE_FILES,
        pause: float = 30., progress_every: float = 600.) -> int:
    if store.exists(f"{PREFIX}/MANIFEST.json"):
        log(f"{PREFIX}/MANIFEST.json exists: nothing to do (use verify)")
        return 0
    if getattr(store, "s3", None) is not None:
        store.s3                                                          # one client, created before the threads
    todo = [e for e in listing if not store.exists(record_key(e))]
    log(f"{len(listing)} files listed, {len(listing) - len(todo)} already recorded, {len(todo)} to fetch "
        f"({sum(e['bytes'] for e in todo) / 1e9:.1f} GB)", flush=True)
    progress = Progress(sum(e["bytes"] for e in todo))
    by_size = sorted(todo, key=lambda e: (e["bytes"], rel(e)))
    smokable = [e for e in by_size if rel(e) not in SOURCE_UNREADABLE]   # a known-truncated tar never gates the bulk
    # smoke: the smallest files (single PUT) plus the smallest one of at least 3 parts (multipart, equal middle parts)
    first = smokable[:max(0, smoke - 1)]
    first += [e for e in smokable if e["bytes"] > 2 * PART_SIZE and e not in first][:1] if smoke else []
    first += [e for e in smokable if e not in first][:max(0, smoke - len(first))]
    rest = sorted((e for e in by_size if e not in first), key=lambda e: (-e["bytes"], rel(e)))
    errors, done = [], 0
    for e in first:                                                       # smoke: smallest files, one at a time
        result = one_with_retries(e, store, opener, progress, pause=pause, log=log)
        log(json.dumps(result), flush=True)
        done += 1
        if result["status"] == "error":
            log(f"ALERT smoke file {result['file']} failed: bulk not started; MANIFEST.json not written", flush=True)
            return 2
    stop = threading.Event()
    unreadable: dict[str, dict] = {}

    def attempt(e: dict) -> dict:
        if rel(e) in SOURCE_UNREADABLE:
            return one_listed_unreadable(e, store, opener, progress)
        return one_with_retries(e, store, opener, progress, pause=pause, log=log)

    def report():
        while not stop.wait(progress_every):
            log(progress.line(done, len(todo)), flush=True)
    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    try:
        with ThreadPoolExecutor(max(1, parallel)) as pool:
            for result in pool.map(attempt, rest):
                done += 1
                if result["status"] == "error":
                    errors.append(result)
                elif result["status"] == "source_unreadable":
                    unreadable[result["file"]] = result
                log(json.dumps(result), flush=True)
    finally:
        stop.set()
    log(progress.line(done, len(todo)), flush=True)
    if errors:
        log(f"ALERT {len(errors)} files failed (first: {errors[:3]}); rerun to resume; MANIFEST.json not written", flush=True)
        return 2
    if unreadable:
        log(f"SOURCE-UNREADABLE {len(unreadable)} pinned files still truncated at the source: {sorted(unreadable)}", flush=True)
    return finish(store, listing, log, unreadable=unreadable)


def write_once(store, key: str, payload: bytes) -> dict:
    sha = hashlib.sha256(payload).hexdigest()
    if store.exists(key):
        old = hashlib.sha256(store.get(key)).hexdigest()
        if old != sha:
            raise SystemExit(f"ALERT {key}: already stored with SHA-256 {old}, not {sha} (write-once)")
    else:
        store.put(key, payload)
    return dict(key=key, bytes=len(payload), sha256=sha)


def licence_text() -> bytes:
    legal = LEGALCODE.read_bytes()
    if hashlib.sha256(legal).hexdigest() != LEGALCODE_SHA256:
        raise SystemExit(f"ALERT {LEGALCODE} does not hash to the fetched CC BY 4.0 legal code")
    return LICENCE_HEADER.encode() + legal


def source_json(listing_sha: str) -> bytes:
    source = dict(
        dataset="PopSign ASL v1.0", publisher="Georgia Institute of Technology; Deaf Professional Arts Network (DPAN)",
        contact="thad@gatech.edu (publishing POC, data card)", data_card="https://signdata.cc.gatech.edu/view/datasets/popsign_v1_0/",
        download_guide="https://signdata.cc.gatech.edu/view/guides/downloading_popsign/index.html", base_url=BASE_URL,
        url_pattern=BASE_URL + "/<category>/<split>/<sign>.tar", project_site="https://popsign.org",
        paper="https://proceedings.neurips.cc/paper_files/paper/2023/hash/00dada608b8db212ea7d9d92b24c68de-Abstract.html",
        licence="CC BY 4.0", licence_url="https://creativecommons.org/licenses/by/4.0/legalcode",
        licence_legalcode_sha256=LEGALCODE_SHA256,
        access="External - Open Access (data card); no sign-in, account, terms page or CAPTCHA on the download route",
        robots_txt="https://signdata.cc.gatech.edu/robots.txt returned 404 on 2026-12-29 (no rules)",
        checksums_published=False, integrity="SHA-256 and MD5 of each source stream, size against the server's Content-Length",
        listing_frozen_utc="2026-12-29", listing_file="data/popsign_v1_0_files.jsonl", listing_sha256=listing_sha,
        data_card_facts=dict(size="1.1 TB", videos=200686, game_videos=165198, signs=250, signers=47,
                             collection="Oct 2022 - Mar 2023, Google Pixel 4a selfie camera, 1944x2592 at 30 fps (paper)",
                             splits="31 train, 8 val, 8 test signers (paper)"),
        data_card_unsuitable_uses=["continuous sign language recognition", "sign language to English translation"],
        note="byte-exact per-sign tars; nothing modified or unpacked; private store; not redistributed")
    return json.dumps(source, indent=1, sort_keys=True).encode()


def finish(store, listing: list[dict], log=print, unreadable: dict[str, dict] | None = None) -> int:
    """Check every record against the listing and the store; then LICENCE.txt, SOURCE.json, MANIFEST.json (last).

    ``unreadable``: results of this run with ``status: source_unreadable``. Only ``SOURCE_UNREADABLE`` entries without a
    record may stand in for a stored file; anything else without a record blocks the MANIFEST."""
    unreadable = dict(unreadable or {})
    problems, objects, records, missing = [], [], [], []
    for name, u in unreadable.items():
        if name not in SOURCE_UNREADABLE or u.get("status") != "source_unreadable":
            problems.append(f"{name}: marked unreadable but not a pinned SOURCE_UNREADABLE entry")
    for e in listing:
        rk, key = record_key(e), raw_key(e)
        if not store.exists(rk):
            if rel(e) in SOURCE_UNREADABLE and rel(e) in unreadable:
                missing.append(dict(unreadable.pop(rel(e)), file=rel(e), status="source_unreadable"))
            else:
                problems.append(f"{rel(e)}: no record")
            continue
        raw_record = store.get(rk)
        r = json.loads(raw_record)
        if r["bytes"] != e["bytes"]:
            problems.append(f"{rel(e)}: record {r['bytes']} B, listing {e['bytes']}")
        elif object_size(store, key) != e["bytes"]:
            problems.append(f"{rel(e)}: stored size differs")
        if r["unsafe_members"]:
            problems.append(f"{rel(e)}: unsafe member names {r['unsafe_members'][:3]}")
        records.append(r)
        objects.append(dict(key=key, bytes=r["bytes"], sha256=r["sha256"], md5=r["md5"], record_key=rk,
                            record_sha256=hashlib.sha256(raw_record).hexdigest(), members=r["members_count"]))
    problems += [f"{name}: marked unreadable but not in the listing, or recorded" for name in unreadable
                 if name in SOURCE_UNREADABLE]
    if problems:
        log(f"ALERT {len(problems)} problems (first: {problems[:5]}); MANIFEST.json not written", flush=True)
        return 1
    listing_sha = hashlib.sha256(LISTING.read_bytes()).hexdigest() if LISTING.exists() else None
    lic = write_once(store, f"{PREFIX}/LICENCE.txt", licence_text())
    src = write_once(store, f"{PREFIX}/SOURCE.json", source_json(listing_sha))
    groups = sorted({(r["category"], r["split"]) for r in records})
    summary = {f"{c}/{s}": dict(files=sum(1 for r in records if (r["category"], r["split"]) == (c, s)),
                                bytes=sum(r["bytes"] for r in records if (r["category"], r["split"]) == (c, s)),
                                clips=sum(r["mp4_count"] for r in records if (r["category"], r["split"]) == (c, s)),
                                participants=sorted({p for r in records if (r["category"], r["split"]) == (c, s)
                                                     for p in r["participants"]}))
               for c, s in groups}
    by_split = {s: {p for r in records if r["split"] == s for p in r["participants"]} for s in SPLITS}
    overlap = {f"{a}&{b}": sorted(by_split[a] & by_split[b]) for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]}
    missing.sort(key=lambda u: u["file"])
    complete = not missing
    note = (f"all {len(listing)} listed tars stored and verified" if complete else
            f"INCOMPLETE: {len(objects):,} of {len(listing):,} listed tars stored and verified; {len(missing)} unavailable "
            f"at source (the source serves them truncated: {', '.join(u['file'] for u in missing)}); see source_unreadable")
    manifest = dict(schema="popsign-v1-mirror-2", prefix=PREFIX, generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    licence="CC BY 4.0", licence_key=lic["key"], licence_sha256=lic["sha256"], source_key=src["key"],
                    source_sha256=src["sha256"], listing_sha256=listing_sha, files=len(objects),
                    files_listed=len(listing), files_stored=len(objects), files_source_unreadable=len(missing),
                    complete=complete, completeness=note, source_unreadable=missing,
                    bytes=sum(o["bytes"] for o in objects), clips=sum(r["mp4_count"] for r in records),
                    participants_by_split={s: len(v) for s, v in by_split.items()},
                    participant_overlap_between_splits=overlap, groups=summary,
                    objects=sorted(objects, key=lambda o: o["key"]))
    write_once(store, f"{PREFIX}/MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True).encode())
    log(f"POPSIGN-DONE {manifest['files_stored']} of {manifest['files_listed']} files stored ("
        f"{manifest['files_source_unreadable']} unavailable at source), {manifest['bytes']} B, {manifest['clips']} clips, participants "
        f"{manifest['participants_by_split']}, split overlap {({k: len(v) for k, v in overlap.items()})}; MANIFEST.json last",
        flush=True)
    return 0


def verify(store, *, full: bool = False, sample: int = 0, log=print) -> int:
    m = json.loads(store.get(f"{PREFIX}/MANIFEST.json"))
    objects, missing = m["objects"], m.get("source_unreadable", [])
    bad = [o["key"] for o in objects if object_size(store, o["key"]) != o["bytes"]]
    # schema 2: unavailable entries must be pinned ones, carry the status, have no record, and the counts must add up
    bad += [u.get("file") for u in missing if u.get("file") not in SOURCE_UNREADABLE or u.get("status") != "source_unreadable"]
    bad += [u.get("file") for u in missing if store.exists(f"{PREFIX}/records/{u.get('file')}.json")]
    if "files_listed" in m and (m["files_stored"] != len(objects) or m["files_source_unreadable"] != len(missing)
                                or m["files_stored"] + m["files_source_unreadable"] != m["files_listed"]
                                or m["complete"] != (not missing)):
        bad.append("MANIFEST counts")
    bad += [o["record_key"] for o in objects if hashlib.sha256(store.get(o["record_key"])).hexdigest() != o["record_sha256"]]
    chosen = objects if full else sorted(objects, key=lambda o: hashlib.sha256(o["key"].encode()).hexdigest())[:sample]
    for o in chosen:
        if stored_sha256(store, o["key"]) != o["sha256"]:
            bad.append(o["key"])
    log(f"{len(objects)} tars: sizes and records checked, SHA-256 re-read of {len(chosen)}; {len(missing)} listed tars "
        f"unavailable at source {[u.get('file') for u in missing]}; {len(bad)} bad"
        + (f": {bad[:5]}" if bad else ""), flush=True)
    return 1 if bad else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=("plan", "run", "verify"))
    p.add_argument("--store", default="r2")
    p.add_argument("--parallel", type=int, default=6, help="concurrent source streams (be polite to the host)")
    p.add_argument("--full", action="store_true", help="verify: re-read and hash every tar")
    p.add_argument("--sample", type=int, default=40, help="verify: tars re-read and hashed (deterministic sample)")
    a = p.parse_args(argv)
    listing = load_listing()
    if a.command == "plan":
        for c in CATEGORIES:
            for s in SPLITS:
                rows = [e for e in listing if (e["category"], e["split"]) == (c, s)]
                print(f"{c}/{s}: {len(rows)} tars, {sum(e['bytes'] for e in rows) / 1e9:.1f} GB")
        print(f"total {len(listing)} tars, {sum(e['bytes'] for e in listing) / 1e12:.3f} TB -> {PREFIX}/")
        print(f"pinned as truncated at the source (one fresh attempt per run): {sorted(SOURCE_UNREADABLE)}")
        return 0
    from train_text_to_motion import make_store
    store = make_store(a.store)
    if a.command == "run":
        return run(store, listing, parallel=a.parallel)
    return verify(store, full=a.full, sample=a.sample)


if __name__ == "__main__":
    raise SystemExit(main())
