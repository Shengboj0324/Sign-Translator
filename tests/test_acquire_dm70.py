"""scripts/acquire_dm70.py on in-memory archives: val/test only, write-once, MD5 gate, MANIFEST.json last."""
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

import acquire_dm70 as A  # noqa: E402
from signtranslator.data.text_motion_dataset import DirectoryStore  # noqa: E402


def tgz(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def tsv(names, header=False):
    """A split TSV in the stored archive's real format: no header, ``<name>.mp4<TAB>duration<TAB>caption``."""
    body = "".join(f"{n}.mp4\t2.0\tcaption {n}\n" for n in names)
    return (("video_name\tduration\tcaption\n" if header else "") + body).encode()


#: The real archive's layout and first rows (2026-12-28; clip names and durations real, captions replaced by placeholders)
REAL_VAL_HEAD = b"0000006-2022.6.14.mp4\t6.333\tplaceholder one\n0000024-2022.6.14.mp4\t1.917\tplaceholder two\n"
REAL_TEST_HEAD = b"0000004-2022.6.14.mp4\t5.292\tplaceholder three\n0000007-2022.6.14.mp4\t5.583\tplaceholder four\n"
REAL_MANIFEST_HEAD = b"video_name\tduration\tcaption\n0000001-2022.6.14.mp4\t3.625\tplaceholder\n"
REAL_SRT_HEAD = b"video_name\tstart\tend\tcaption\n2022.6.14\t00:00:00,121\t00:00:03,790\tplaceholder\n"
M = "dailymoth-70h/manifests/"


@pytest.fixture
def world(monkeypatch):
    manifests = tgz({M + "train.tsv": tsv(["t1", "t2"]), M + "val.tsv": tsv(["v1"]), M + "test.tsv": tsv(["s1", "s2"]),
                     M + "manifest.tsv": tsv(["t1", "t2", "v1", "s1", "s2"], header=True), M + "srt_data.tsv": REAL_SRT_HEAD})
    clips = tgz({"unblurred_clips/t1.mp4": b"T1", "unblurred_clips/v1.mp4": b"V1", "unblurred_clips/t2.mp4": b"T2",
                 "unblurred_clips/s1.mp4": b"S1", "unblurred_clips/s2.mp4": b"S2"})
    blobs = {"manifests.tar.gz": manifests, "unblurred_clips.tar.gz": clips}
    monkeypatch.setattr(A, "ARCHIVES", {k: (hashlib.md5(v).hexdigest(), len(v)) for k, v in blobs.items()})
    monkeypatch.setattr(A, "EXPECTED_CLIPS", {"val": 1, "test": 2})

    def opener(url):
        return io.BytesIO(blobs[url.rsplit("/", 1)[1]])
    return blobs, opener


def quiet(*a, **k):
    pass


def test_val_test_only_and_manifest_last(tmp_path, world):
    _, opener = world
    store = DirectoryStore(tmp_path)
    assert A.run(store, opener, quiet) == 0
    keys = store.list(A.PREFIX)
    clips = [k for k in keys if "/unblurred_clips/" in k]
    assert sorted(clips) == sorted([f"{A.PREFIX}/unblurred_clips/val/unblurred_clips/v1.mp4",
                                    f"{A.PREFIX}/unblurred_clips/test/unblurred_clips/s1.mp4",
                                    f"{A.PREFIX}/unblurred_clips/test/unblurred_clips/s2.mp4"])
    assert not any("t1" in k or "t2" in k for k in clips)            # no train clip stored
    m = json.loads(store.get(f"{A.PREFIX}/MANIFEST.json"))
    assert m["counts"] == {"val": 1, "test": 2} and m["skipped"]["train_or_other"] == 2
    for r in m["objects"]:
        assert hashlib.sha256(store.get(r["key"])).hexdigest() == r["sha256"]
    assert store.exists(f"{A.PREFIX}/LICENCE.txt") and "CC BY-NC 4.0" in store.get(f"{A.PREFIX}/LICENCE.txt").decode()
    assert A.verify(store, quiet) == 0


def test_md5_mismatch_writes_no_manifest(tmp_path, world, monkeypatch):
    blobs, opener = world
    monkeypatch.setitem(A.ARCHIVES, "unblurred_clips.tar.gz", ("0" * 32, len(blobs["unblurred_clips.tar.gz"])))
    store = DirectoryStore(tmp_path)
    assert A.run(store, opener, quiet) == 1
    assert not store.exists(f"{A.PREFIX}/MANIFEST.json")


def test_manifest_archive_md5_mismatch_stops(tmp_path, world, monkeypatch):
    blobs, opener = world
    monkeypatch.setitem(A.ARCHIVES, "manifests.tar.gz", ("0" * 32, len(blobs["manifests.tar.gz"])))
    with pytest.raises(SystemExit):
        A.run(DirectoryStore(tmp_path), opener, quiet)


def test_missing_clip_writes_no_manifest(tmp_path, world, monkeypatch):
    blobs, opener = world
    clips = tgz({"unblurred_clips/v1.mp4": b"V1", "unblurred_clips/s1.mp4": b"S1"})             # s2 absent
    blobs["unblurred_clips.tar.gz"] = clips
    monkeypatch.setitem(A.ARCHIVES, "unblurred_clips.tar.gz", (hashlib.md5(clips).hexdigest(), len(clips)))
    store = DirectoryStore(tmp_path)
    assert A.run(store, opener, quiet) == 1
    assert not store.exists(f"{A.PREFIX}/MANIFEST.json")


def test_write_once_refuses_different_bytes_and_resume_is_idempotent(tmp_path, world):
    _, opener = world
    store = DirectoryStore(tmp_path)
    store.put(f"{A.PREFIX}/unblurred_clips/test/unblurred_clips/s1.mp4", b"S1")             # identical: a resumed run
    assert A.run(store, opener, quiet) == 0
    store2 = DirectoryStore(tmp_path / "b")
    store2.put(f"{A.PREFIX}/unblurred_clips/test/unblurred_clips/s1.mp4", b"other")
    with pytest.raises(SystemExit):
        A.run(store2, opener, quiet)


def test_expected_counts_checked(tmp_path, world, monkeypatch):
    _, opener = world
    monkeypatch.setattr(A, "EXPECTED_CLIPS", {"val": 2789, "test": 4185})
    with pytest.raises(SystemExit):
        A.run(DirectoryStore(tmp_path), opener, quiet)


@pytest.mark.parametrize("name", ["/etc/passwd", "../x.mp4", "a/../../b.mp4"])
def test_unsafe_member_names_refused(name):
    with pytest.raises(SystemExit):
        A.safe_member(name)


def test_clip_name_and_manifest_parse():
    assert A.clip_name("unblurred_clips/00001/0000101-abc.MP4") == "0000101-abc"
    assert A.manifest_clips(tsv(["a", "b"])) == ["a", "b"]
    with pytest.raises(SystemExit):
        A.manifest_clips(tsv(["a", "a"]))
    with pytest.raises(SystemExit):
        A.split_manifests({"m/val.tsv": b"", "x/val.tsv": b"", "m/test.tsv": b""})


def test_real_split_format_headerless_and_header_tolerated():
    assert A.manifest_clips(REAL_VAL_HEAD) == ["0000006-2022.6.14", "0000024-2022.6.14"]
    assert A.manifest_clips(REAL_TEST_HEAD) == ["0000004-2022.6.14", "0000007-2022.6.14"]
    assert A.manifest_clips(REAL_MANIFEST_HEAD) == ["0000001-2022.6.14"]          # a header line is skipped
    with pytest.raises(SystemExit):
        A.manifest_clips(REAL_SRT_HEAD)                                              # four columns: not a split manifest
    with pytest.raises(SystemExit):
        A.manifest_clips(b"")


def test_real_archive_paths_split_lookup():
    members = {M + n: b"" for n in ("manifest.tsv", "srt_data.tsv", "train.tsv", "val.tsv", "test.tsv")}
    assert set(A.split_manifests(members)) == {"val", "test"}


def test_resume_after_the_first_launch_stored_the_manifests(tmp_path, world):
    """The first launch stored source/manifests.tar.gz and every manifests/ member, then stopped: a rerun accepts them (identical)
    and completes."""
    blobs, opener = world
    store = DirectoryStore(tmp_path)
    store.put(f"{A.PREFIX}/source/manifests.tar.gz", blobs["manifests.tar.gz"])
    with tarfile.open(fileobj=io.BytesIO(blobs["manifests.tar.gz"]), mode="r:gz") as t:
        for m in t:
            store.put(f"{A.PREFIX}/manifests/{m.name}", t.extractfile(m).read())
    w_before = len(store.list(A.PREFIX))
    assert A.run(store, opener, quiet) == 0
    m = json.loads(store.get(f"{A.PREFIX}/MANIFEST.json"))
    assert m["counts"] == {"val": 1, "test": 2}
    assert len(store.list(A.PREFIX)) == w_before + 3 + 3                            # 3 clips + LICENCE, SOURCE, MANIFEST
