"""Build the only DailyMoth-70h prefix a training job may read: ``acquisition/2026-12-29-v1/dailymoth-train-filtered/``.

Reads the byte-exact full mirror (``acquisition/2026-12-29-v1/dailymoth-70h-full/raw/``: ``manifests.tar.gz``,
``unblurred_clips.tar.gz``, ``raw_videos.tar.gz``; this script is the one reader of the mirror besides evaluation code) and writes,
write-once:
- ``clips/<clip>.mp4``: the train-split clips whose episode, broadcast day and ISO week are outside val/test
  (``signtranslator.data.dailymoth``: 20,392 clips, 35.44 h), minus the caption drops below (``EXPECTED_WRITTEN``);
- ``raw_videos/<episode>.mp4``: the raw videos of the same allowed episodes (217 of 496 expected);
- ``manifests/train_allowed.tsv`` (the kept rows of ``train.tsv``) and ``manifests/srt_allowed.tsv`` (``srt_data.tsv`` rows of kept
  episodes only), both minus the caption drops;
- ``LICENCE.txt`` and ``MANIFEST.json`` **last**, only when the counts equal the expected ones, every archive's SHA-256 equals the
  pinned mirror ``MANIFEST.json``'s, and every stored name passes ``assert_training_safe`` again.

**Captions** (review B1/B2). This job never reads evaluation text or the protect secret. A separate local step on the Mac
(``scripts/dm70_train_caption_drops.py``) ran the declared fresh-set rule's matcher and uploaded a **private** drop list (clip names and
SRT row ids, no text) to ``dailymoth.CAPTION_DROPS_KEY``; the public repository pins only its SHA-256 (``dailymoth.CAPTION_DROPS_SHA256``)
and the counts (``EXPECTED_CAPTION_DROPS``). This build fetches the list, checks its SHA-256, that it was computed from the same
manifests archive and the same kept rows, drops each listed clip, ``train.tsv`` row and SRT row, and records the check in
``MANIFEST.json`` (``caption_check``: the list's key and SHA-256 and counts, never the names). Training loaders refuse the prefix unless it does
(``dailymoth.check_filtered_manifest``).

**Week-level exclusion** (declared 2026-12-30, review D1): episode ``2022.1.31`` shares ISO week 2022-W05 with the first evaluation
day; the rule excludes every evaluation ISO week, and the build checks that this drops exactly ``dailymoth.WEEK_EXCLUDED_EPISODES``
and that every kept day is before ``dailymoth.KEPT_DAYS_BEFORE``.

The frozen evaluation set (``data/dailymoth_eval_episodes.json``) must equal the episodes of the archive's own val/test manifests, or the
run stops. Member names are checked (no absolute paths, no ``..``, no duplicates); members are never unpacked to disk.

**Archives are downloaded, verified, then opened** (first run, 2026-12-31: the R2 stream of ``unblurred_clips.tar.gz`` ended early
mid-archive and tarfile raised "unexpected end of data" after 1,044 clips; the stored object is intact). ``fetch_archive`` copies
each archive to ``--workdir`` with ranged GETs, resuming from the bytes already on disk after a dropped or short read (up to
``DOWNLOAD_ATTEMPTS`` tries), and checks the size and SHA-256 against the pinned mirror ``MANIFEST.json`` before tarfile opens it; a
mismatch deletes the copy and stops before any write. A verified copy left by an earlier run is reused. Each archive is deleted
after its pass unless ``--keep-archives`` (disk: 5.2 GB, then 23.8 GB; the free space is checked first). A rerun resumes:
``write_once`` re-reads every clip already in the prefix and requires it byte-identical to the verified archive member.

    python scripts/build_dm70_train_filtered.py --store r2 --workdir /workspace/dm70-filter-work
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.data import dailymoth as D  # noqa: E402

MIRROR_ROOT = "acquisition/2026-12-29-v1/dailymoth-70h-full"
MIRROR = f"{MIRROR_ROOT}/raw"
#: the mirror's MANIFEST.json (scripts/acquire_open_sources.py, dm70-full), read 2026-12-30: it lists each archive's SHA-256
MIRROR_MANIFEST = (f"{MIRROR_ROOT}/MANIFEST.json", "27d29a55c12e9f7b61c9b9a63c16da2b6fb6e00b3083544b534b44219aa40a05")
ARCHIVES = ("manifests.tar.gz", "unblurred_clips.tar.gz", "raw_videos.tar.gz")
OUT = D.FILTERED_PREFIX.rstrip("/")
EXPECTED_RAW_KEPT = 217
#: the caption drop list's counts (the list itself is private: dailymoth.CAPTION_DROPS_KEY): clips and SRT rows dropped
EXPECTED_CAPTION_DROPS = dict(clips=2, srt_rows=2)
#: what is written after the caption drops
EXPECTED_WRITTEN = dict(clips=20390, hours=35.44, srt_rows=20390)
VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".webm")
DOWNLOAD_ATTEMPTS = 8                  # dropped or short reads tolerated per archive (each resumes from the bytes on disk)
DOWNLOAD_CHUNK = 8 * 2 ** 20
FREE_MARGIN = 2 ** 30                  # free disk required beyond the bytes still to download
LICENCE = """DailyMoth-70h (Meta FAIR, SSVP-SLT; Rust et al., ACL 2024, arXiv 2402.09611). Licence: CC BY-NC 4.0
https://creativecommons.org/licenses/by-nc/4.0/legalcode - "DailyMoth-70h is released under a CC-BY-NC 4.0 license."
(github.com/facebookresearch/ssvp_slt). Attribution is required in any publication; changes: subset only (bytes unmodified).
This prefix holds only train-split clips and raw videos of episodes, and broadcast days, outside the 278 val/test episodes
(the project's fresh evaluation pool): signtranslator/data/dailymoth.py, data/dailymoth_eval_episodes.json.
"""


def read_range(store, key: str, start: int):
    """A readable body of ``key`` from byte ``start`` to the end (R2: a ranged GET; a directory store: a seek)."""
    if getattr(store, "s3", None) is not None and hasattr(store, "bucket"):
        return store.s3.get_object(Bucket=store.bucket, Key=key, Range=f"bytes={start}-")["Body"]
    f = (Path(store.root) / key).open("rb")
    f.seek(start)
    return f


class IncompleteDownload(IOError):
    """A body that ended before the archive's size (no error raised by the transport)."""


def transient_errors() -> tuple:
    from signtranslator.data.text_motion_dataset import _stream_errors
    return (*_stream_errors(), IncompleteDownload, ConnectionError, TimeoutError)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while chunk := f.read(DOWNLOAD_CHUNK):
            h.update(chunk)
    return h.hexdigest()


def fetch_archive(store, name: str, archives: dict, workdir: Path, log=print, opener=read_range, attempts: int = DOWNLOAD_ATTEMPTS,
                  sleep=time.sleep) -> Path:
    """The archive on local disk, its size and SHA-256 equal to the pinned mirror MANIFEST's. Downloads by ranged GETs into
    ``<name>.part``, resuming from its length after a dropped or short read; verifies before renaming. Never returns an unverified
    file: a size or SHA-256 mismatch deletes the copy and stops."""
    want, key = archives[name], f"{MIRROR}/{name}"
    size = want["bytes"]
    if size is None:
        raise SystemExit(f"ALERT the mirror MANIFEST.json lists no size for {name}")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    final, part = workdir / name, workdir / f"{name}.part"
    if final.exists():
        if final.stat().st_size == size and sha256_file(final) == want["sha256"]:
            log(f"{name}: verified local copy reused", flush=True)
            return final
        final.unlink()                                             # never used unverified
    if part.exists() and part.stat().st_size > size:
        part.unlink()                                              # a leftover longer than the archive cannot be a prefix of it
    have = part.stat().st_size if part.exists() else 0
    if shutil.disk_usage(workdir).free < size - have + FREE_MARGIN:
        raise SystemExit(f"ALERT {workdir}: not enough free disk for {name} ({size - have} B still to download)")
    failures, errors, started = 0, transient_errors(), time.monotonic()
    while True:
        have = part.stat().st_size if part.exists() else 0
        if have >= size:
            break
        try:
            body = opener(store, key, have)
            try:
                with part.open("ab") as out:
                    while chunk := body.read(DOWNLOAD_CHUNK):
                        if have + len(chunk) > size:               # not transient: the object is not the pinned archive
                            part.unlink()
                            raise SystemExit(f"ALERT {name}: the stored object is longer than the mirror MANIFEST's {size} B "
                                             "(SHA-256 cannot match); the copy was deleted, nothing was written from it")
                        out.write(chunk)
                        have += len(chunk)
            finally:
                getattr(body, "close", lambda: None)()
            if part.stat().st_size < size:
                raise IncompleteDownload(f"body ended at {part.stat().st_size} of {size} B")
        except errors as e:
            failures += 1
            got = part.stat().st_size if part.exists() else 0
            if failures >= attempts:
                raise SystemExit(f"ALERT {name}: download failed {failures} times (last: {type(e).__name__} at {got} of {size} B)")
            log(f"{name}: {type(e).__name__} at {got} of {size} B; resuming (try {failures + 1} of {attempts})", flush=True)
            sleep(min(60, 2 ** failures))
    got = sha256_file(part)
    if part.stat().st_size != size or got != want["sha256"]:
        part.unlink()
        raise SystemExit(f"ALERT {name}: downloaded {size} B with SHA-256 {got}, not the mirror MANIFEST's {want['sha256']}; "
                         "the copy was deleted, nothing was written from it")
    part.rename(final)
    log(f"{name}: {size} B downloaded and verified ({failures} resumed reads, {time.monotonic() - started:.0f} s)", flush=True)
    return final


class HashingReader:
    """A read-through SHA-256 and byte count of a stream (review N1)."""

    def __init__(self, raw) -> None:
        self.raw, self.sha256, self.bytes = raw, hashlib.sha256(), 0

    def read(self, n: int = -1) -> bytes:
        chunk = self.raw.read(n)
        self.sha256.update(chunk)
        self.bytes += len(chunk)
        return chunk

    def drain(self, size: int = 2 ** 20) -> None:
        while self.read(size):
            pass


def safe(name: str) -> str:
    p = PurePosixPath(name)
    if name.startswith("/") or p.is_absolute() or ".." in p.parts:
        raise SystemExit(f"ALERT unsafe archive member {name!r}")
    return p.name


def write_once(store, key: str, payload: bytes) -> dict:
    digest = hashlib.sha256(payload).hexdigest()
    if store.exists(key):
        if hashlib.sha256(store.get(key)).hexdigest() != digest:
            raise SystemExit(f"ALERT {key}: already stored with other bytes (write-once)")
    else:
        store.put(key, payload)
    return dict(key=key, bytes=len(payload), sha256=digest)


def mirror_archives(store) -> dict:
    """{archive name: {sha256, bytes}} from the pinned mirror MANIFEST.json; every archive must be listed."""
    pin = MIRROR_MANIFEST
    raw = store.get(pin[0])
    if hashlib.sha256(raw).hexdigest() != pin[1]:
        raise SystemExit(f"ALERT {pin[0]}: not the pinned mirror MANIFEST.json")
    listed = {o["key"]: o for o in json.loads(raw)["objects"]}
    out = {}
    for name in ARCHIVES:
        o = listed.get(f"{MIRROR}/{name}")
        if o is None or not o.get("sha256"):
            raise SystemExit(f"ALERT the mirror MANIFEST.json lists no SHA-256 for {name}")
        out[name] = dict(sha256=o["sha256"], bytes=o.get("bytes"))
    return out


def check_stream(name: str, h: HashingReader, archives: dict) -> None:
    h.drain()
    want = archives[name]
    if h.sha256.hexdigest() != want["sha256"] or (want.get("bytes") is not None and h.bytes != want["bytes"]):
        raise SystemExit(f"ALERT {name}: SHA-256 {h.sha256.hexdigest()} ({h.bytes} B) is not the mirror MANIFEST's "
                         f"{want['sha256']} ({want.get('bytes')} B); MANIFEST.json not written")


def read_manifests(store, archives: dict) -> tuple[dict, str]:
    """(the four TSVs, the archive's SHA-256). The archive is read whole (3.75 MB) and checked before any parse."""
    raw = store.get(f"{MIRROR}/manifests.tar.gz")
    sha = hashlib.sha256(raw).hexdigest()
    if sha != archives["manifests.tar.gz"]["sha256"]:
        raise SystemExit(f"ALERT manifests.tar.gz: SHA-256 {sha} is not the mirror MANIFEST's")
    out = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r|gz") as t:
        for m in t:
            if m.isreg() and safe(m.name) in ("train.tsv", "val.tsv", "test.tsv", "srt_data.tsv"):
                if safe(m.name) in out:
                    raise SystemExit(f"ALERT duplicate manifests member {m.name!r}")
                out[safe(m.name)] = t.extractfile(m).read()
    missing = {"train.tsv", "val.tsv", "test.tsv", "srt_data.tsv"} - set(out)
    if missing:
        raise SystemExit(f"ALERT manifests archive lacks {sorted(missing)}")
    return out, sha


def train_rows_of(man: dict, allowed: set) -> list[str]:
    return [line for line in man["train.tsv"].decode("utf-8").splitlines() if line.strip() and line.split("\t")[0] in allowed]


def srt_episodes(man: dict) -> list[str]:
    return sorted({line.split("\t")[0] for line in man["srt_data.tsv"].decode("utf-8").splitlines()[1:] if line.strip()})


def srt_rows_of(man: dict, kept_eps: set) -> list[str]:
    return [line for line in man["srt_data.tsv"].decode("utf-8").splitlines()[1:] if line.strip() and line.split("\t")[0] in kept_eps]


def srt_id(line: str) -> str:
    """An SRT row's id, no text: ``episode<TAB>start<TAB>end``."""
    return "\t".join(line.split("\t")[:3])


def ids_sha256(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def kept_rows(man: dict, log=print) -> dict:
    """The episode/day/week filter on the manifests alone (shared with the caption step): kept clips, train rows, SRT episodes and
    rows. Metadata only."""
    split = {s: D.parse_split(man[f"{s}.tsv"]) for s in ("train", "val", "test")}
    eval_eps = D.eval_episodes(split["val"], split["test"])
    if eval_eps != D.eval_set():
        raise SystemExit("ALERT the archive's val/test episodes differ from data/dailymoth_eval_episodes.json")
    kept, summary = D.training_clips(split["train"], split["val"], split["test"])
    if tuple(summary["week_excluded_episodes"]) != tuple(D.WEEK_EXCLUDED_EPISODES):
        raise SystemExit(f"ALERT week-level exclusion drops {summary['week_excluded_episodes']}, declared {D.WEEK_EXCLUDED_EPISODES}")
    allowed = {c.name for c in kept}
    D.assert_training_safe(sorted(allowed))
    late = [c.name for c in kept if D.day_key(c.episode) >= D.KEPT_DAYS_BEFORE]
    if late:
        raise SystemExit(f"ALERT {len(late)} kept clips on or after {D.KEPT_DAYS_BEFORE} (first {late[:3]})")
    raw_ok, _ = D.raw_videos_for_training([f"dailymoth-70h/raw_videos/{e}.mp4" for e in srt_episodes(man)])
    srt_kept = {D.raw_episode_of(n) for n in raw_ok}
    train_rows = train_rows_of(man, allowed)
    srt_rows = srt_rows_of(man, srt_kept)
    return dict(split=split, kept=kept, summary=summary, allowed=allowed, train_rows=train_rows, srt_episodes=srt_kept,
                srt_rows=srt_rows, seconds={c.name: c.seconds for c in kept})


def load_drops(raw: bytes, sha256: str, manifests_sha: str, rows: dict) -> dict:
    """The committed caption drop list, checked: its SHA-256 is the pinned one, it was computed from this manifests archive, these
    kept rows, the frozen evaluation set and the pinned evaluation sets; every listed clip and SRT row is a kept one."""
    if sha256 == "PENDING" or hashlib.sha256(raw).hexdigest() != sha256:
        raise SystemExit("ALERT the caption drop list is not the pinned one (dailymoth.CAPTION_DROPS_SHA256)")
    doc = json.loads(raw)
    import dm70_fresh_set as F                                         # constants only: no text, no secret
    want = dict(kind="dm70-train-caption-drops", manifests_sha256=manifests_sha, eval_episodes_sha256=D.EVAL_EPISODES_SHA256,
                eval_sets=dict(D.PINNED_EVAL_TEXT_SETS), protected_copies={k: p[1] for k, p in F.PROTECTED_COPIES.items()},
                week_excluded_episodes=list(D.WEEK_EXCLUDED_EPISODES))
    bad = [k for k, v in want.items() if doc.get(k) != v]
    checked = doc.get("checked") or {}
    if checked.get("train_rows") != len(rows["train_rows"]) or checked.get("train_rows_sha256") != ids_sha256(
            r.split("\t")[0] for r in rows["train_rows"]):
        bad.append("checked.train_rows")
    if checked.get("srt_rows") != len(rows["srt_rows"]) or checked.get("srt_rows_sha256") != ids_sha256(srt_id(r) for r in rows["srt_rows"]):
        bad.append("checked.srt_rows")
    if bad:
        raise SystemExit(f"ALERT the caption drop list does not match this build's inputs: {bad}")
    clips = [d["clip"] for d in doc["clips"]]
    srt = [d["id"] for d in doc["srt_rows"]]
    if len(set(clips)) != len(clips) or not set(clips) <= rows["allowed"]:
        raise SystemExit("ALERT a dropped clip is repeated or not a kept clip")
    present = {}
    for r in rows["srt_rows"]:
        present[srt_id(r)] = present.get(srt_id(r), 0) + 1
    if len(set(srt)) != len(srt) or any(present.get(i) != 1 for i in srt):
        raise SystemExit("ALERT a dropped SRT row is repeated, missing or not unique among the kept rows")
    return dict(doc=doc, clips=set(clips), srt=set(srt))


def code_identity() -> dict:
    files = ("scripts/build_dm70_train_filtered.py", "signtranslator/data/dailymoth.py", "scripts/dm70_train_caption_drops.py")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", *files], cwd=ROOT, capture_output=True, text=True,
                                    check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = "unknown (no git checkout: see code_sha256)", None
    return dict(code_commit=commit, code_dirty=dirty,
                code_sha256={f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files if (ROOT / f).exists()})


def default_workdir() -> Path:
    return Path(os.environ.get("DM70_WORKDIR") or ROOT.parent / "dm70-filter-work")


def run(store, log=print, expected: dict | None = None, expected_raw: int | None = EXPECTED_RAW_KEPT, drops: bytes | None = None,
        drops_sha256: str | None = None, expected_drops: dict | None = None, expected_written: dict | None = None,
        workdir: Path | None = None, keep_archives: bool = False, opener=read_range, sleep=time.sleep) -> int:
    if store.exists(f"{OUT}/MANIFEST.json"):
        log(f"{OUT}/MANIFEST.json exists: nothing to do")
        return 0
    archives = mirror_archives(store)
    man, manifests_sha = read_manifests(store, archives)
    rows = kept_rows(man, log)
    summary = rows["summary"]
    if expected is None:
        D.check_expected(summary)
    elif any(summary[k] != v for k, v in expected.items()):
        raise SystemExit(f"ALERT counts {summary} differ from {expected}")
    drop = load_drops(store.get(D.CAPTION_DROPS_KEY) if drops is None else drops,
                      D.CAPTION_DROPS_SHA256 if drops_sha256 is None else drops_sha256, manifests_sha, rows)
    got_drops = dict(clips=len(drop["clips"]), srt_rows=len(drop["srt"]))
    if got_drops != (EXPECTED_CAPTION_DROPS if expected_drops is None else expected_drops):
        raise SystemExit(f"ALERT caption drops {got_drops} differ from the expected {expected_drops or EXPECTED_CAPTION_DROPS}")
    allowed = rows["allowed"] - drop["clips"]
    train_rows = [r for r in rows["train_rows"] if r.split("\t")[0] not in drop["clips"]]
    srt_rows = [r for r in rows["srt_rows"] if srt_id(r) not in drop["srt"]]
    written = dict(clips=len(allowed), hours=round(sum(rows["seconds"][c] for c in allowed) / 3600, 2), srt_rows=len(srt_rows))
    want_written = EXPECTED_WRITTEN if expected_written is None else expected_written
    if written != want_written:
        raise SystemExit(f"ALERT after caption drops {written}, expected {want_written}")
    train_names = [r.split("\t")[0] for r in train_rows]
    if sorted(train_names) != sorted(allowed):
        raise SystemExit("ALERT train_allowed.tsv rows are not exactly the allowed clips")
    D.assert_names_training_safe(train_names)                       # runtime post-check of the rows (review N4)
    workdir = default_workdir() if workdir is None else Path(workdir)
    objects, seen = [], set()
    clips_path = fetch_archive(store, "unblurred_clips.tar.gz", archives, workdir, log, opener=opener, sleep=sleep)
    started = time.monotonic()
    with clips_path.open("rb") as f:
        h = HashingReader(f)
        with tarfile.open(fileobj=h, mode="r|gz") as t:
            for m in t:
                if not m.isreg():
                    continue
                name = safe(m.name)
                if name in seen:
                    raise SystemExit(f"ALERT duplicate clip member {name!r} in unblurred_clips.tar.gz")
                seen.add(name)
                if name not in allowed:
                    continue                                      # evaluation, week-excluded and caption-dropped clips are never written
                D.assert_training_safe([name])
                objects.append(write_once(store, f"{OUT}/clips/{name}", t.extractfile(m).read()))
                if len(objects) % 2000 == 0:
                    log(f"{len(objects)} clips written, {time.monotonic() - started:.0f} s", flush=True)
        check_stream("unblurred_clips.tar.gz", h, archives)        # second check: the bytes tarfile read are the verified ones
    if not keep_archives:
        clips_path.unlink()
    stored_clips = {PurePosixPath(o["key"]).name for o in objects}
    if stored_clips != allowed:
        log(f"ALERT {len(allowed - stored_clips)} allowed clips missing from the archive; MANIFEST.json not written", flush=True)
        return 1
    raw_objects, refused, seen_eps = [], 0, set()
    raw_path = fetch_archive(store, "raw_videos.tar.gz", archives, workdir, log, opener=opener, sleep=sleep)
    with raw_path.open("rb") as f:
        h = HashingReader(f)
        with tarfile.open(fileobj=h, mode="r|gz") as t:
            for m in t:
                if not m.isreg():
                    continue
                name = safe(m.name)
                if name.lower().endswith(VIDEO_SUFFIXES):
                    ep = D.raw_episode_of(m.name)
                    if ep in seen_eps:
                        raise SystemExit(f"ALERT duplicate raw video of episode {ep!r} in raw_videos.tar.gz")
                    seen_eps.add(ep)
                ok, bad = D.raw_videos_for_training([m.name])
                if bad or not ok:
                    refused += bool(bad)
                    continue
                D.assert_training_safe([name])
                raw_objects.append(write_once(store, f"{OUT}/raw_videos/{name}", t.extractfile(m).read()))
        check_stream("raw_videos.tar.gz", h, archives)
    if not keep_archives:
        raw_path.unlink()
    if expected_raw is not None and len(raw_objects) != expected_raw:
        log(f"ALERT {len(raw_objects)} raw videos kept, expected {expected_raw}; MANIFEST.json not written", flush=True)
        return 1
    kept_eps = {D.raw_episode_of(o["key"]) for o in raw_objects}
    if kept_eps != rows["srt_episodes"]:
        log("ALERT the kept raw videos are not the kept SRT episodes; MANIFEST.json not written", flush=True)
        return 1
    if any(D.blocked_episode(line.split("\t")[0]) for line in srt_rows):
        raise SystemExit("ALERT an evaluation episode reached srt_allowed.tsv")
    texts = [write_once(store, f"{OUT}/manifests/train_allowed.tsv", ("\n".join(train_rows) + "\n").encode()),
             write_once(store, f"{OUT}/manifests/srt_allowed.tsv", ("video_name\tstart\tend\tcaption\n" + "\n".join(srt_rows) + "\n").encode())]
    lic = write_once(store, f"{OUT}/LICENCE.txt", LICENCE.encode())
    doc = drop["doc"]
    caption_check = dict(status="applied", drop_list=D.CAPTION_DROPS_KEY,
                         drop_list_sha256=D.CAPTION_DROPS_SHA256 if drops_sha256 is None else drops_sha256,
                         rule=doc.get("rule"), eval_sets=doc["eval_sets"], protected_copies=doc["protected_copies"],
                         checked=doc["checked"], counts_by_reason=doc.get("counts_by_reason"),
                         dropped=dict(clips=len(drop["clips"]), srt_rows=len(drop["srt"])),
                         note="computed on the Mac by scripts/dm70_train_caption_drops.py (secret by path); this build read no "
                              "evaluation text and no secret")
    week = dict(rule="every train clip and raw video whose broadcast day is in the ISO week of an evaluation day (declared "
                     "2026-12-30, review D1)", episodes=list(D.WEEK_EXCLUDED_EPISODES), clips=summary["week_excluded_clips"],
                hours=summary["week_excluded_hours"], kept_days_before="%04d-%02d-%02d" % D.KEPT_DAYS_BEFORE)
    manifest = dict(schema=D.FILTERED_SCHEMA, prefix=OUT, source=MIRROR, licence="CC BY-NC 4.0", licence_key=lic["key"],
                    eval_episodes_sha256=D.EVAL_EPISODES_SHA256, summary=summary, raw_videos_kept=len(raw_objects),
                    raw_videos_refused=refused, written=written, caption_check=caption_check, week_exclusion=week,
                    mirror_manifest_sha256=MIRROR_MANIFEST[1], source_archives=archives, manifests_sha256=manifests_sha,
                    rows=dict(train_allowed=len(train_rows), srt_allowed=len(srt_rows)),
                    note="training reads only this prefix, and only while this MANIFEST.json records caption_check "
                         "(dailymoth.check_filtered_manifest)",
                    generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), manifests=texts,
                    objects=sorted(objects + raw_objects, key=lambda o: o["key"]), **code_identity())
    write_once(store, f"{OUT}/MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True).encode())
    log(f"DM70-FILTERED-DONE {len(objects)} clips, {len(raw_objects)} raw videos ({refused} evaluation raw videos refused; "
        f"{len(drop['clips'])} clips and {len(drop['srt'])} SRT rows dropped by the caption check); MANIFEST.json last", flush=True)
    return 0


def dry_run(store, log=print) -> dict:
    """Metadata only (the mirror MANIFEST.json and the 3.75 MB manifests archive): every check before the first write, and the
    counts the build would write. Reads no clip, no raw video, no evaluation text."""
    archives = mirror_archives(store)
    man, manifests_sha = read_manifests(store, archives)
    rows = kept_rows(man, log)
    D.check_expected(rows["summary"])
    drop = load_drops(store.get(D.CAPTION_DROPS_KEY), D.CAPTION_DROPS_SHA256, manifests_sha, rows)
    allowed = rows["allowed"] - drop["clips"]
    srt_rows = [r for r in rows["srt_rows"] if srt_id(r) not in drop["srt"]]
    out = dict(summary=rows["summary"], raw_videos_kept=len(rows["srt_episodes"]), caption_drops=dict(clips=len(drop["clips"]),
               srt_rows=len(drop["srt"])), written=dict(clips=len(allowed), hours=round(sum(rows["seconds"][c] for c in allowed) / 3600, 2),
                                                        srt_rows=len(srt_rows)),
               latest_kept_day="%04d-%02d-%02d" % max(D.day_key(c.episode) for c in rows["kept"]), manifests_sha256=manifests_sha)
    log(json.dumps(out, sort_keys=True))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--store", default="r2")
    p.add_argument("--dry-run", action="store_true", help="metadata only: check every input and print the counts; write nothing")
    p.add_argument("--workdir", type=Path, default=None, help="local disk for the verified archive copies (default $DM70_WORKDIR or "
                                                               "../dm70-filter-work; needs 23.8 GB + 1 GB free)")
    p.add_argument("--keep-archives", action="store_true", help="keep the verified archive copies after their pass")
    a = p.parse_args(argv)
    from train_text_to_motion import make_store
    if a.dry_run:
        dry_run(make_store(a.store))
        return 0
    return run(make_store(a.store), workdir=a.workdir, keep_archives=a.keep_archives)


if __name__ == "__main__":
    raise SystemExit(main())
