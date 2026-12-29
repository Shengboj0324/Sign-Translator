"""scripts/acquire_popsign.py on in-memory tars: byte-exact mirror, write-once, resume, source-change stop, MANIFEST.json last."""
from __future__ import annotations

import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import acquire_popsign as A  # noqa: E402
from signtranslator.data.text_motion_dataset import DirectoryStore  # noqa: E402


def make_tar(clips: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as t:
        for name, data in clips.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


class FakeResponse:
    """urllib-like response; ``step`` caps each read (short reads), ``length`` overrides Content-Length."""

    def __init__(self, data: bytes, step: int | None = None, length: int | None = None) -> None:
        self.body, self.step, self.status = io.BytesIO(data), step, 200
        self.headers = {"Content-Length": str(len(data) if length is None else length)}

    def read(self, n: int = -1) -> bytes:
        if self.step is not None and (n is None or n < 0 or n > self.step):
            n = self.step
        return self.body.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def quiet(*a, **k):
    pass


@pytest.fixture
def world():
    tars = {
        ("game", "train", "zebra"): make_tar({"zebra/p01-1700000000-zebra.mp4": b"Z" * 3000, "zebra/p02-1700000001-zebra.mp4": b"z" * 700}),
        ("game", "val", "zebra"): make_tar({"zebra/p31-1700000002-zebra.mp4": b"V" * 1200}),
        ("game", "test", "TV"): make_tar({"TV/p40-1700000003-TV.mp4": b"T" * 50, "TV/p41-1700000004-TV.mp4": b"t" * 9000}),
        ("non-game", "train", "after"): make_tar({"after/p01-1700000005-after.mp4": b"A" * 4000}),
    }
    listing = [dict(category=c, split=s, sign=n, bytes=len(b), etag='"1"', last_modified="x") for (c, s, n), b in sorted(tars.items())]
    calls = []

    def opener(url, step=None):
        calls.append(url)
        c, s, rest = url[len(A.BASE_URL) + 1:].split("/")
        return FakeResponse(tars[(c, s, rest[:-4])], step=step)
    return tars, listing, opener, calls


def run(store, listing, opener, **kw):
    return A.run(store, listing, parallel=2, opener=opener, log=quiet, smoke=1, pause=0., **kw)


def test_mirror_byte_exact_and_manifest_last(tmp_path, world):
    tars, listing, opener, _ = world
    store = DirectoryStore(tmp_path)
    assert run(store, listing, opener) == 0
    for e in listing:
        stored = store.get(A.raw_key(e))
        assert stored == tars[(e["category"], e["split"], e["sign"])]                # byte-exact
        r = json.loads(store.get(A.record_key(e)))
        assert r["sha256"] == hashlib.sha256(stored).hexdigest() and r["md5"] == hashlib.md5(stored).hexdigest()
        assert r["mp4_count"] == len(r["members"]) and not r["unsafe_members"]
    r = json.loads(store.get(A.record_key(listing[1])))                               # game/train/zebra
    assert r["participants"] == ["p01", "p02"] and r["members"][0] == ["zebra/p01-1700000000-zebra.mp4", 3000]
    m = json.loads(store.get(f"{A.PREFIX}/MANIFEST.json"))
    assert m["files"] == 4 and m["clips"] == 6 and m["bytes"] == sum(len(b) for b in tars.values())
    assert m["participants_by_split"] == {"train": 2, "val": 1, "test": 2}
    assert m["participant_overlap_between_splits"] == {"train&val": [], "train&test": [], "val&test": []}
    lic = store.get(f"{A.PREFIX}/LICENCE.txt").decode()
    assert "CC BY 4.0" in lic and "Attribution 4.0 International" in lic and "Sohier Dane" in lic
    assert json.loads(store.get(f"{A.PREFIX}/SOURCE.json"))["licence"] == "CC BY 4.0"
    assert A.verify(store, full=True, log=quiet) == 0
    assert not list(tmp_path.rglob("*.partial"))


def test_resume_fetches_only_missing(tmp_path, world):
    tars, listing, opener, calls = world
    store = DirectoryStore(tmp_path)
    broken = A.source_url(listing[0])

    def flaky(url):
        if url == broken:
            raise ConnectionResetError("peer reset")
        return opener(url)
    assert run(store, listing, flaky) == 2
    assert not store.exists(f"{A.PREFIX}/MANIFEST.json") and not store.exists(A.raw_key(listing[0]))
    calls.clear()
    assert run(store, listing, opener) == 0
    assert calls == [broken]                                                       # recorded files are not refetched
    assert store.exists(f"{A.PREFIX}/MANIFEST.json")
    calls.clear()
    assert run(store, listing, opener) == 0 and calls == []                       # MANIFEST present: nothing to do


def test_source_size_change_stops_without_retry(tmp_path, world):
    tars, listing, opener, calls = world
    store = DirectoryStore(tmp_path)
    changed = A.source_url(listing[3])

    def lying(url):
        r = opener(url)
        if url == changed:
            r.headers["Content-Length"] = "1"
        return r
    assert run(store, listing, lying) == 2
    assert calls.count(changed) == 1 and not store.exists(A.raw_key(listing[3]))
    assert not store.exists(f"{A.PREFIX}/MANIFEST.json")


def test_truncated_stream_stores_nothing(tmp_path, world):
    tars, listing, opener, _ = world
    store = DirectoryStore(tmp_path)
    e = listing[0]
    full = tars[(e["category"], e["split"], e["sign"])]
    with pytest.raises(IOError):
        A.fetch(e, store, A.raw_key(e), opener=lambda url: FakeResponse(full[:-512], length=len(full)))
    assert not store.exists(A.raw_key(e)) and not list(tmp_path.rglob("*.partial"))


def test_short_reads_give_exact_parts(world):
    tars, listing, opener, _ = world
    e = listing[1]                                                                  # game/train/zebra, 2 clips
    pipe = A.ChunkPipe()
    index = A.TarIndex(pipe)
    index.start()
    tee = A.Tee(opener(A.source_url(e), step=7), pipe, e["bytes"])
    sizes = []
    while True:
        chunk = tee.read(1000)
        if not chunk:
            break
        sizes.append(len(chunk))
    pipe.feed(b"")
    index.join()
    assert all(s == 1000 for s in sizes[:-1]) and sum(sizes) == e["bytes"]
    assert index.error is None and len(index.members) == 2


def test_existing_object_without_record(tmp_path, world):
    tars, listing, opener, _ = world
    store = DirectoryStore(tmp_path)
    e = listing[1]                                                                  # game/train/zebra
    good = tars[(e["category"], e["split"], e["sign"])]
    store.put(A.raw_key(e), good)                                                   # the 2026-10-27 probe case
    assert A.one(e, store, opener)["status"] == "stored_earlier_verified"
    assert json.loads(store.get(A.record_key(e)))["stored_earlier"] is True
    f = listing[2]
    store.put(A.raw_key(f), b"different bytes")
    result = A.one_with_retries(f, store, opener, pause=0., log=quiet)
    assert result["status"] == "error" and "write-once" in result["error"]
    assert store.get(A.raw_key(f)) == b"different bytes" and not store.exists(A.record_key(f))


def test_corrupt_tar_is_an_error(tmp_path, world):
    _, listing, _, _ = world
    e = dict(listing[0], bytes=2048)
    junk = b"\x01" * 2048
    with pytest.raises(RuntimeError, match="tar not readable"):
        A.fetch(e, DirectoryStore(tmp_path), None, opener=lambda url: FakeResponse(junk))


def test_unsafe_member_names_block_the_manifest(tmp_path):
    data = make_tar({"../escape-1-x.mp4": b"x" * 10})
    e = dict(category="game", split="val", sign="bad", bytes=len(data))
    store = DirectoryStore(tmp_path)
    assert A.run(store, [e], parallel=1, opener=lambda url: FakeResponse(data), log=quiet, smoke=1, pause=0.) == 1
    assert json.loads(store.get(A.record_key(e)))["unsafe_members"] == ["../escape-1-x.mp4"]
    assert not store.exists(f"{A.PREFIX}/MANIFEST.json")


def test_frozen_listing_and_licence_text():
    listing = A.load_listing()                                                     # 1,317 files, 1.239 TB, unique, safe names
    assert {(e["category"], e["split"]) for e in listing} == {(c, s) for c in A.CATEGORIES for s in A.SPLITS}
    assert sum(1 for e in listing if e["category"] == "game") == 750
    assert A.licence_text().decode().count("Creative Commons Attribution 4.0 International") >= 1
    with pytest.raises(SystemExit):
        A.load_listing(expected=(1316, A.EXPECTED_BYTES))


def test_s3_path_uses_non_seekable_multipart(world, monkeypatch):
    """The R2 path hands boto3 a non-seekable reader with a 64 MiB part size (no local copy)."""
    _, listing, opener, _ = world
    seen = {}

    class FakeS3:
        def upload_fileobj(self, fileobj, bucket, key, Config=None):
            assert not hasattr(fileobj, "seek") and fileobj.readable()
            seen.update(bucket=bucket, key=key, chunk=Config.multipart_chunksize, data=fileobj.read())

        def head_object(self, Bucket, Key):
            return {"ContentLength": len(seen["data"])}

    class FakeStore:
        s3, bucket = FakeS3(), "b"

    e = listing[0]
    facts = A.fetch(e, FakeStore(), A.raw_key(e), opener=opener)
    assert seen["chunk"] == A.PART_SIZE and seen["key"] == A.raw_key(e) and len(seen["data"]) == e["bytes"]
    assert facts["sha256"] == hashlib.sha256(seen["data"]).hexdigest()


def test_smoke_includes_a_multipart_file(tmp_path, world, monkeypatch):
    """The smoke runs the smallest file and the smallest file of >= 3 parts before the bulk; a smoke failure stops it."""
    tars, listing, opener, calls = world
    order = sorted(listing, key=lambda e: (e["bytes"], A.rel(e)))
    monkeypatch.setattr(A, "PART_SIZE", order[1]["bytes"] // 2 - 1)    # only order[1:] count as >= 3 parts
    multi = A.source_url(order[1])
    store = DirectoryStore(tmp_path)

    def failing(url):
        if url == multi:
            calls.append(url)
            raise ConnectionResetError("x")
        return opener(url)
    assert A.run(store, listing, parallel=2, opener=failing, log=quiet, smoke=2, pause=0.) == 2
    assert calls == [A.source_url(order[0])] + [multi] * A.ATTEMPTS                    # bulk never started
    assert not store.exists(f"{A.PREFIX}/MANIFEST.json")
