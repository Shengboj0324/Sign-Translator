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


# ------------------------------------------------------------------------------------- SOURCE_UNREADABLE (pinned truncated tars)

def truncated_tar(sign: str, keep: int = 1536) -> bytes:
    """A tar whose stream ends inside its first member's data: the full served length, but 'unexpected end of data'."""
    return make_tar({f"{sign}/p50-1700000100-{sign}.mp4": b"Q" * 3000})[:keep]


@pytest.fixture
def pinned_world():
    """Two pinned entries (the smallest files, so a size-ordered smoke would pick them) served truncated, three others good."""
    good = {
        ("game", "train", "zebra"): make_tar({"zebra/p01-1700000000-zebra.mp4": b"Z" * 30000}),
        ("game", "test", "TV"): make_tar({"TV/p40-1700000003-TV.mp4": b"T" * 20000}),
        ("non-game", "train", "after"): make_tar({"after/p01-1700000005-after.mp4": b"A" * 40000}),
    }
    bad = {("game", "test", "into"): truncated_tar("into", 2048), ("game", "val", "aunt"): truncated_tar("aunt")}
    served = {**good, **bad}
    listing = [dict(category=c, split=s, sign=n, bytes=len(b), etag='"1"', last_modified="x")
               for (c, s, n), b in sorted(served.items())]
    calls = []

    def opener(url):
        calls.append(url)
        c, s, rest = url[len(A.BASE_URL) + 1:].split("/")
        return FakeResponse(served[(c, s, rest[:-4])])
    by_rel = {A.rel(e): e for e in listing}
    return dict(good=good, bad=bad, served=served, listing=listing, opener=opener, calls=calls, by_rel=by_rel)


def manifest(store) -> dict:
    return json.loads(store.get(f"{A.PREFIX}/MANIFEST.json"))


def test_pinned_list_is_exact_and_in_the_frozen_listing():
    assert A.SOURCE_UNREADABLE == {"game/test/into", "game/val/aunt"}                  # nothing added without evidence
    assert A.UNREADABLE_ERROR == "ReadError: unexpected end of data"
    assert A.SOURCE_UNREADABLE <= {A.rel(e) for e in A.load_listing()}
    assert set(A.UNREADABLE_EVIDENCE) == A.SOURCE_UNREADABLE
    for evidence in A.UNREADABLE_EVIDENCE.values():
        assert "ReadError: unexpected end of data" in evidence and "4 of 4 attempts" in evidence
        assert "2026-12-29 22:09 UTC" in evidence and "acq-popsign" in evidence
    assert "2026-12-30" in A.UNREADABLE_EVIDENCE["game/val/aunt"]


def test_smoke_never_picks_a_listed_file(tmp_path, pinned_world):
    w = pinned_world
    order = sorted(w["listing"], key=lambda e: (e["bytes"], A.rel(e)))
    assert {A.rel(e) for e in order[:2]} == A.SOURCE_UNREADABLE                          # the pinned ones are the smallest
    pinned_urls = {A.source_url(w["by_rel"][r]) for r in A.SOURCE_UNREADABLE}
    store = DirectoryStore(tmp_path)

    def smoke_fails(url):                                                             # every unlisted file fails: smoke stops
        w["calls"].append(url)
        if url not in pinned_urls:
            raise ConnectionResetError("x")
        return w["opener"](url)
    assert A.run(store, w["listing"], parallel=2, opener=smoke_fails, log=quiet, smoke=3, pause=0.) == 2
    assert w["calls"] and not pinned_urls & set(w["calls"])                           # smoke and its failure: no pinned file
    assert not store.exists(f"{A.PREFIX}/MANIFEST.json")
    w["calls"].clear()
    assert A.run(DirectoryStore(tmp_path / "b"), w["listing"], parallel=1, opener=w["opener"], log=quiet, smoke=3,
                 pause=0.) == 0
    assert not pinned_urls & set(w["calls"][:3])                                      # the 3 smoke files are unlisted ones
    assert pinned_urls <= set(w["calls"][3:])


def test_listed_truncated_files_give_an_explicit_incomplete_manifest(tmp_path, pinned_world):
    w = pinned_world
    store = DirectoryStore(tmp_path)
    lines = []
    assert A.run(store, w["listing"], parallel=2, opener=w["opener"], log=lambda *a, **k: lines.append(a[0]), smoke=1,
                 pause=0.) == 0
    for r in A.SOURCE_UNREADABLE:                                                     # exactly one fresh attempt each
        assert w["calls"].count(A.source_url(w["by_rel"][r])) == 1
        assert not store.exists(A.record_key(w["by_rel"][r]))
    m = manifest(store)
    assert m["schema"] == "popsign-v1-mirror-2" and m["complete"] is False
    assert (m["files_listed"], m["files_stored"], m["files_source_unreadable"], m["files"]) == (5, 3, 2, 3)
    assert m["completeness"].startswith("INCOMPLETE: 3 of 5 listed tars stored and verified; 2 unavailable at source")
    assert [u["file"] for u in m["source_unreadable"]] == ["game/test/into", "game/val/aunt"]
    assert {o["key"] for o in m["objects"]} == {A.raw_key(w["by_rel"][r]) for r in ("game/train/zebra", "game/test/TV",
                                                                                     "non-game/train/after")}
    assert m["bytes"] == sum(len(b) for b in w["good"].values())
    for u in m["source_unreadable"]:
        bad = w["served"][tuple(u["file"].split("/"))]
        assert u["status"] == "source_unreadable" and u["attempts"] == 1
        assert u["error"].endswith("tar not readable: ReadError: unexpected end of data")
        assert u["checked_utc"].endswith("+00:00") and u["earlier_evidence"] == A.UNREADABLE_EVIDENCE[u["file"]]
        assert u["listing_bytes"] == u["stream_bytes"] == len(bad)
        assert u["stream_sha256"] == hashlib.sha256(bad).hexdigest()
        assert u["raw_object_present"] is True and u["raw_object_matches_stream"] is True   # upload precedes the tar check
    assert any(line.startswith("SOURCE-UNREADABLE 2") for line in lines)
    assert any("POPSIGN-DONE 3 of 5 files stored (2 unavailable at source)" in line for line in lines)
    assert A.verify(store, sample=2, log=quiet) == 0 and A.verify(store, full=True, log=quiet) == 0
    w["calls"].clear()
    assert A.run(store, w["listing"], parallel=2, opener=w["opener"], log=quiet, smoke=1, pause=0.) == 0
    assert w["calls"] == []                                                           # MANIFEST present: nothing to do


def test_listed_files_left_under_raw_by_earlier_runs(tmp_path, pinned_world):
    """The real state: earlier runs uploaded the truncated bytes (no record). The fresh attempt reads the source again."""
    w = pinned_world
    store = DirectoryStore(tmp_path)
    for r in A.SOURCE_UNREADABLE:
        store.put(A.raw_key(w["by_rel"][r]), w["served"][tuple(r.split("/"))])
    assert A.run(store, w["listing"], parallel=2, opener=w["opener"], log=quiet, smoke=1, pause=0.) == 0
    m = manifest(store)
    assert m["files_source_unreadable"] == 2
    assert all(u["raw_object_present"] and u["raw_object_matches_stream"] for u in m["source_unreadable"])
    for r in A.SOURCE_UNREADABLE:
        assert w["calls"].count(A.source_url(w["by_rel"][r])) == 1


def test_listed_file_that_succeeds_is_stored_normally(tmp_path, pinned_world):
    w = pinned_world
    repaired = make_tar({"aunt/p50-1700000100-aunt.mp4": b"R" * 1000})              # repaired upstream (same size listed)
    listing = [dict(e, bytes=len(repaired)) if A.rel(e) == "game/val/aunt" else e for e in w["listing"]]
    served = {**w["served"], ("game", "val", "aunt"): repaired}
    store = DirectoryStore(tmp_path)
    assert A.run(store, listing, parallel=2, opener=lambda url: FakeResponse(served[tuple(
        url[len(A.BASE_URL) + 1:-4].split("/"))]), log=quiet, smoke=1, pause=0.) == 0
    aunt = next(e for e in listing if A.rel(e) == "game/val/aunt")
    assert store.get(A.raw_key(aunt)) == repaired
    assert json.loads(store.get(A.record_key(aunt)))["sha256"] == hashlib.sha256(repaired).hexdigest()
    m = manifest(store)
    assert (m["files_stored"], m["files_source_unreadable"]) == (4, 1)
    assert [u["file"] for u in m["source_unreadable"]] == ["game/test/into"]
    served[("game", "test", "into")] = make_tar({"into/p50-1700000100-into.mp4": b"I" * 1000})
    listing = [dict(e, bytes=len(served[("game", "test", "into")])) if A.rel(e) == "game/test/into" else e for e in listing]
    store2 = DirectoryStore(tmp_path / "all")
    assert A.run(store2, listing, parallel=2, opener=lambda url: FakeResponse(served[tuple(
        url[len(A.BASE_URL) + 1:-4].split("/"))]), log=quiet, smoke=1, pause=0.) == 0
    m = manifest(store2)
    assert m["complete"] is True and m["source_unreadable"] == [] and m["files_stored"] == m["files_listed"] == 5
    assert m["completeness"] == "all 5 listed tars stored and verified"


def test_unlisted_file_that_fails_still_blocks_the_manifest(tmp_path, pinned_world):
    w = pinned_world
    zebra = w["by_rel"]["game/train/zebra"]
    served = {**w["served"], ("game", "train", "zebra"): w["served"][("game", "train", "zebra")][:1536]}   # same error
    listing = [dict(e, bytes=len(served[("game", "train", "zebra")])) if e is zebra else e for e in w["listing"]]
    calls = []

    def opener(url):
        calls.append(url)
        return FakeResponse(served[tuple(url[len(A.BASE_URL) + 1:-4].split("/"))])
    store = DirectoryStore(tmp_path)
    assert A.run(store, listing, parallel=2, opener=opener, log=quiet, smoke=1, pause=0.) == 2
    assert calls.count(A.source_url(zebra)) == A.ATTEMPTS                          # same error, unlisted: retried, a failure
    assert not store.exists(f"{A.PREFIX}/MANIFEST.json")


@pytest.mark.parametrize("failure", ["network", "other_tar_error", "source_changed"])
def test_listed_file_with_another_error_is_a_failure(tmp_path, pinned_world, failure):
    w = pinned_world
    into = A.source_url(w["by_rel"]["game/test/into"])

    def opener(url):
        if url != into:
            return w["opener"](url)
        w["calls"].append(url)
        if failure == "network":
            raise ConnectionResetError("peer reset")
        data = w["served"][("game", "test", "into")]
        if failure == "other_tar_error":
            return FakeResponse(b"\x01" * len(data))                                  # 'ReadError: invalid header'
        return FakeResponse(data, length=len(data) + 1)
    store = DirectoryStore(tmp_path)
    assert A.run(store, w["listing"], parallel=2, opener=opener, log=quiet, smoke=1, pause=0.) == 2
    assert w["calls"].count(into) == 1                                                # one attempt, never retried
    assert not store.exists(f"{A.PREFIX}/MANIFEST.json")
    result = A.one_listed_unreadable(w["by_rel"]["game/test/into"], DirectoryStore(tmp_path / "b"), opener)
    assert result["status"] == "error"
    with pytest.raises(ValueError):
        A.one_listed_unreadable(w["by_rel"]["game/train/zebra"], store, opener)


def test_finish_accepts_only_pinned_entries_marked_this_run(tmp_path, pinned_world):
    w = pinned_world
    store = DirectoryStore(tmp_path)
    good = [e for e in w["listing"] if A.rel(e) not in A.SOURCE_UNREADABLE]
    for e in good:
        A.one(e, store, w["opener"])
    marks = {r: A.one_listed_unreadable(w["by_rel"][r], store, w["opener"]) for r in A.SOURCE_UNREADABLE}
    assert all(u["status"] == "source_unreadable" for u in marks.values())
    assert A.finish(store, w["listing"], quiet) == 1                                  # not marked in this run: blocked
    one_mark = {"game/val/aunt": marks["game/val/aunt"]}
    assert A.finish(store, w["listing"], quiet, unreadable=one_mark) == 1             # into neither stored nor marked
    zebra = w["by_rel"]["game/train/zebra"]
    forged = dict(marks, **{"game/train/zebra": dict(marks["game/val/aunt"], file="game/train/zebra")})
    assert A.finish(store, w["listing"], quiet, unreadable=forged) == 1               # an unpinned entry can never be marked
    assert store.exists(A.record_key(zebra)) and not store.exists(f"{A.PREFIX}/MANIFEST.json")
    assert A.finish(store, w["listing"], quiet, unreadable=marks) == 0


def test_verify_checks_stored_sample_and_the_unavailable_entries(tmp_path, pinned_world):
    w = pinned_world
    store = DirectoryStore(tmp_path)
    assert A.run(store, w["listing"], parallel=2, opener=w["opener"], log=quiet, smoke=1, pause=0.) == 0
    key = f"{A.PREFIX}/MANIFEST.json"
    original = store.get(key)
    zebra = A.raw_key(w["by_rel"]["game/train/zebra"])
    clean = store.get(zebra)
    store.put(zebra, b"X" * len(clean))                                               # same size, different bytes
    assert A.verify(store, sample=0, log=quiet) == 0                                  # sizes alone cannot see it
    assert A.verify(store, sample=3, log=quiet) == 1                                  # the hashed sample does
    store.put(zebra, clean)
    m = json.loads(original)
    m["source_unreadable"][0]["file"] = "game/train/zebra"                            # an unpinned entry
    store.put(key, json.dumps(m).encode())
    assert A.verify(store, sample=1, log=quiet) == 1
    m = json.loads(original)
    m["files_source_unreadable"] = 0                                                  # counts that do not add up
    store.put(key, json.dumps(m).encode())
    assert A.verify(store, sample=1, log=quiet) == 1
    store.put(key, original)
    assert A.verify(store, sample=1, log=quiet) == 0
