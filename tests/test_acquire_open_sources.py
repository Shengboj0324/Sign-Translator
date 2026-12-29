"""scripts/acquire_open_sources.py on fake sources: byte-exact mirror, publisher checksums, write-once, resume, robots and the owner flag,
MANIFEST.json last, listing builders (Hugging Face tree, ASL Signbank pages) and polite backoff. No network."""
from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import acquire_open_sources as A  # noqa: E402
from signtranslator.data.text_motion_dataset import DirectoryStore  # noqa: E402


class FakeResponse:
    def __init__(self, data: bytes, step: int | None = None, length: int | None = None, status: int = 200, headers=None) -> None:
        self.body, self.step, self.status = io.BytesIO(data), step, status
        self.headers = {"Content-Length": str(len(data) if length is None else length), **(headers or {})}

    def read(self, n: int = -1) -> bytes:
        if self.step is not None and (n is None or n < 0 or n > self.step):
            n = self.step
        return self.body.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def http_error(url, code, headers=None):
    return urllib.error.HTTPError(url, code, "x", headers or {}, None)


class Web:
    """url -> bytes; robots per host; records every request."""

    def __init__(self, files: dict, robots: dict | None = None, step: int | None = 7) -> None:
        self.files, self.robots, self.step, self.calls = dict(files), robots or {}, step, []

    def __call__(self, url, method="GET", timeout=0):
        self.calls.append((method, url))
        if url.endswith("/robots.txt"):
            host = url[: -len("/robots.txt")]
            if host not in self.robots:
                raise http_error(url, 404)
            return FakeResponse(self.robots[host].encode())
        if url not in self.files:
            raise http_error(url, 404)
        data = self.files[url]
        if method == "HEAD":
            return FakeResponse(b"", length=len(data))
        return FakeResponse(data, step=self.step)


def quiet(*a, **k):
    pass


def git_sha1(b: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def make_source(**kw) -> A.Source:
    base = A.SOURCES["gigahands-hand-poses"]
    return dataclasses.replace(base, slug="test-src", prefix="acq/test-src", **kw)


@pytest.fixture
def world(tmp_path, monkeypatch):
    monkeypatch.setattr(A, "LISTINGS", tmp_path / "listings")
    monkeypatch.setattr(A, "PART_SIZE", 64)                 # a 'multipart' smoke file exists among small fakes
    payloads = {"a/small.bin": b"s" * 10, "a/mid.bin": bytes(range(256)) * 2, "b/big.bin": b"B" * 900}
    files = {f"https://h.example/{p}": d for p, d in payloads.items()}
    rows = [dict(path=p, url=f"https://h.example/{p}", bytes=len(d), sha256=hashlib.sha256(d).hexdigest()) for p, d in payloads.items()]
    rows[0] = dict(rows[0], sha256=None, git_sha1=git_sha1(payloads["a/small.bin"]))
    rows[1] = dict(rows[1], sha256=None, md5=hashlib.md5(payloads["a/mid.bin"]).hexdigest())
    rows = [{k: v for k, v in r.items() if v is not None} for r in rows]
    store = DirectoryStore(tmp_path / "store")
    return dict(store=store, web=Web(files), rows=rows, payloads=payloads, src=make_source())


def test_run_mirrors_byte_exact_and_writes_manifest_last(world):
    src, store = world["src"], world["store"]
    assert A.run(src, store, world["rows"], opener=world["web"], log=quiet, pause=0) == 0
    for p, d in world["payloads"].items():
        assert store.get(f"acq/test-src/raw/{p}") == d
        rec = json.loads(store.get(f"acq/test-src/records/{p}.json"))
        assert rec["sha256"] == hashlib.sha256(d).hexdigest() and rec["git_sha1"] == git_sha1(d)
    m = json.loads(store.get("acq/test-src/MANIFEST.json"))
    assert m["files"] == 3 and m["bytes"] == sum(map(len, world["payloads"].values()))
    assert store.exists("acq/test-src/LICENCE.txt") and store.exists("acq/test-src/SOURCE.json")
    assert b"CC BY-NC 4.0" in store.get("acq/test-src/LICENCE.txt")
    assert A.verify(src, store, full=True, log=quiet) == 0


def test_resume_skips_recorded_files_and_refetches_missing(world):
    src, store, web = world["src"], world["store"], world["web"]
    A.run(src, store, world["rows"], opener=web, log=quiet, pause=0)
    (Path(store.root) / "acq/test-src/MANIFEST.json").unlink()
    (Path(store.root) / "acq/test-src/records/b/big.bin.json").unlink()
    web.calls.clear()
    assert A.run(src, store, world["rows"], opener=web, log=quiet, pause=0) == 0
    fetched = [u for m, u in web.calls if m == "GET" and not u.endswith("robots.txt")]
    assert fetched == ["https://h.example/b/big.bin"]             # stored without a record: re-streamed and compared, not re-uploaded


def test_manifest_present_means_nothing_to_do(world):
    A.run(world["src"], world["store"], world["rows"], opener=world["web"], log=quiet, pause=0)
    world["web"].calls.clear()
    assert A.run(world["src"], world["store"], world["rows"], opener=world["web"], log=quiet, pause=0) == 0
    assert all(u.endswith("robots.txt") for _, u in world["web"].calls)


def test_write_once_refuses_different_stored_bytes(world):
    src, store = world["src"], world["store"]
    store.put("acq/test-src/raw/b/big.bin", b"X" * 900)
    assert A.run(src, store, world["rows"], opener=world["web"], log=quiet, pause=0) == 2
    assert store.get("acq/test-src/raw/b/big.bin") == b"X" * 900
    assert not store.exists("acq/test-src/MANIFEST.json")


@pytest.mark.parametrize("field", ["sha256", "md5", "git_sha1"])
def test_publisher_checksum_mismatch_stops_and_leaves_no_object(world, field):
    rows = [dict(r) for r in world["rows"]]
    target = next(r for r in rows if field in r)
    target[field] = "0" * len(target[field])
    assert A.run(world["src"], world["store"], rows, opener=world["web"], log=quiet, pause=0) == 2
    assert not world["store"].exists(A.raw_key(world["src"], target))
    assert not world["store"].exists(A.record_key(world["src"], target))
    assert not world["store"].exists("acq/test-src/MANIFEST.json")


def test_size_change_is_a_source_change_without_retry(world):
    rows = [dict(r) for r in world["rows"]]
    rows[2]["bytes"] += 1
    rows[2].pop("sha256")
    web = world["web"]
    assert A.run(world["src"], world["store"], rows, opener=web, log=quiet, pause=0) == 2
    assert sum(1 for m, u in web.calls if u.endswith("big.bin")) == 1


def test_short_reads_still_give_exact_parts():
    data = bytes(range(200)) * 3
    tee = A.Tee(FakeResponse(data, step=5), len(data))
    assert tee.read(64) == data[:64] and tee.read(64) == data[64:128]
    rest = tee.read()
    assert data[:128] + rest == data and tee.sha256.hexdigest() == hashlib.sha256(data).hexdigest()
    assert tee.git.hexdigest() == git_sha1(data)


def test_robots_disallow_refuses_the_run(world):
    web = Web(world["web"].files, robots={"https://h.example": "User-agent: *\nDisallow: /b/\n"})
    assert A.run(world["src"], world["store"], world["rows"], opener=web, log=quiet, pause=0) == 3
    assert not any(m == "GET" and "/a/" in u for m, u in web.calls)


def test_owner_flag_required_and_honoured(world):
    src = dataclasses.replace(world["src"], requires_owner_flag="host robots.txt disallows all; publisher links the files")
    web = Web(world["web"].files, robots={"https://h.example": "User-agent: *\nDisallow: /\n"})
    assert A.run(src, world["store"], world["rows"], opener=web, log=quiet, pause=0) == 3
    assert not world["store"].exists("acq/test-src/raw/a/small.bin")
    assert A.run(src, world["store"], world["rows"], opener=web, log=quiet, pause=0, owner_approved=True) == 0


def test_dm70_and_popsign_v21_need_the_owner_flag():
    assert A.SOURCES["dm70-full"].requires_owner_flag and A.SOURCES["popsign-v2.1-new"].requires_owner_flag
    assert not A.SOURCES["mysign"].requires_owner_flag


def test_listing_is_write_once_and_rejects_bad_paths(world, tmp_path):
    src = world["src"]
    A.write_listing(src, world["rows"])
    A.write_listing(src, list(reversed(world["rows"])))           # same content: accepted
    with pytest.raises(SystemExit):
        A.write_listing(src, world["rows"][:2])
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(dict(path="../x", url="u", bytes=1)) + "\n")
    with pytest.raises(SystemExit):
        A.load_listing(src, bad)


def test_committed_listings_load_with_checksums():
    for slug in ("dm70-full", "gigahands-hand-poses", "mysign", "studio-galt"):
        rows = A.load_listing(A.SOURCES[slug])
        assert rows and all(any(k in r for k in ("sha256", "md5", "git_sha1")) for r in rows)
    assert sum(r["bytes"] for r in A.load_listing(A.SOURCES["dm70-full"])) == 23_804_661_159 + 5_198_903_564 + 3_753_921


def test_list_hf_reads_lfs_and_git_ids(monkeypatch):
    src = make_source(hf_repo="o/r", hf_revision="abc", hf_paths=("hand_poses/",))
    tree = [dict(type="file", path="hand_poses/p1.tar.gz", size=5, oid="g1", lfs=dict(oid="f" * 64, size=5)),
            dict(type="file", path="README.md", size=3, oid="g2"),
            dict(type="directory", path="hand_poses")]
    web = Web({"https://huggingface.co/api/datasets/o/r/tree/abc?recursive=true&expand=false": json.dumps(tree).encode()}, step=None)
    monkeypatch.setattr(A.time, "sleep", lambda s: None)
    rows = A.list_hf(src, opener=web)
    assert rows == [dict(path="hand_poses/p1.tar.gz", bytes=5, sha256="f" * 64,
                         url="https://huggingface.co/datasets/o/r/resolve/abc/hand_poses/p1.tar.gz")]


def test_list_signbank_keeps_public_videos_only(monkeypatch):
    src = dataclasses.replace(A.SOURCES["aslsignbank-videos"], list_interval=0)
    ecv = ('<CV_ENTRY_ML CVE_ID="2040" EXT_REF="x"><CVE_VALUE DESCRIPTION="abhor">ABHOR</CVE_VALUE></CV_ENTRY_ML>'
           '<CV_ENTRY_ML CVE_ID="7" EXT_REF="x"><CVE_VALUE DESCRIPTION="">HIDDEN</CVE_VALUE></CV_ENTRY_ML>')
    files = {"https://aslsignbank.com/static/ecv/asl.ecv": ecv.encode(),
             "https://aslsignbank.com/dictionary/gloss/2040.html": b'<video src="/dictionary/protected_media/glossvideo/ASL/AB/ABHOR-2040.mp4">',
             "https://aslsignbank.com/dictionary/gloss/7.html": b"<p>login</p>",
             "https://aslsignbank.com/dictionary/protected_media/glossvideo/ASL/AB/ABHOR-2040.mp4": b"v" * 1234}
    web = Web(files, step=None)
    rows = A.list_signbank(src, opener=web, log=quiet)
    assert rows == [dict(path="ASL/2040/ABHOR-2040.mp4", size_at_fetch=True, gloss="ABHOR", gloss_id=2040,
                         url="https://aslsignbank.com/dictionary/protected_media/glossvideo/ASL/AB/ABHOR-2040.mp4")]
    assert not any(m == "HEAD" for m, _ in web.calls)                  # no per-video request while listing


def test_listing_checkpoint_resumes_without_refetching(tmp_path):
    src = dataclasses.replace(A.SOURCES["aslsignbank-videos"], list_interval=0)
    ecv = "".join(f'<CV_ENTRY_ML CVE_ID="{i}" EXT_REF="x"><CVE_VALUE DESCRIPTION="">G{i}</CVE_VALUE></CV_ENTRY_ML>' for i in (1, 2))
    files = {"https://aslsignbank.com/static/ecv/asl.ecv": ecv.encode(),
             "https://aslsignbank.com/dictionary/gloss/1.html": b'src="/dictionary/protected_media/glossvideo/ASL/G1/G1-1.mp4"',
             "https://aslsignbank.com/dictionary/gloss/2.html": b'src="/dictionary/protected_media/glossvideo/ASL/G2/G2-2.mp4"'}
    cp = tmp_path / "cp.jsonl"
    first = A.list_signbank(src, opener=Web(files, step=None), log=quiet, checkpoint=cp)
    web = Web(files, step=None)
    again = A.list_signbank(src, opener=web, log=quiet, checkpoint=cp)
    assert again == first and len(first) == 2
    assert not any("/gloss/" in u for _, u in web.calls)


class Truncated(FakeResponse):
    def read(self, n: int = -1) -> bytes:
        import http.client
        data = self.body.read()
        raise http.client.IncompleteRead(data, 5514)


ROW = ('<tr><td class="n"><a href="{n}/">{n}</a>/</td><td class="m">2025-Jan-23 02:57:57</td><td class="s">{s}</td>'
       '<td class="t">video/mp4</td></tr>\n')


def test_dirindex_reads_lighttpd_rows_and_accepts_a_missing_footer():
    src = dataclasses.replace(A.SOURCES["popsign-v2.1-new"], list_interval=0)
    page = ('<tr><td class="n"><a href="../">..</a>/</td><td class="m">&nbsp;</td><td class="s">- &nbsp;</td>'
            '<td class="t">Directory</td></tr>\n' + ROW.format(n="p1-tractor-1.mp4", s="2.2M") + ROW.format(n="p2-tractor-2.mp4", s="900K"))

    def opener(url, method="GET", timeout=0):
        if url.endswith("robots.txt"):
            raise http_error(url, 404)
        if url.endswith("/train/tractor/"):
            return Truncated(page.encode())
        raise http_error(url, 404)
    rows = A.list_dirindex(src, opener=opener, signs=["tractor"], log=quiet)
    base = "https://signdata.cc.gatech.edu/data/popsign_v2_1/game/train/tractor/"
    assert rows == [dict(path="game/train/tractor/p1-tractor-1.mp4", url=base + "p1-tractor-1.mp4", size_at_fetch=True,
                         approx_bytes=int(2.2 * 1024 ** 2)),
                    dict(path="game/train/tractor/p2-tractor-2.mp4", url=base + "p2-tractor-2.mp4", size_at_fetch=True,
                         approx_bytes=900 * 1024)]


def test_truncated_page_cut_mid_row_is_refused():
    import http.client
    with pytest.raises(http.client.IncompleteRead):
        A.read_page(Truncated(b"<tr><td>half"))


def test_size_at_fetch_rows_take_the_servers_length_and_check_the_index_size(world):
    src, store = world["src"], world["store"]
    rows = [dict(path=r["path"], url=r["url"], size_at_fetch=True, approx_bytes=len(world["payloads"][r["path"]])) for r in world["rows"]]
    assert A.run(src, store, rows, opener=world["web"], log=quiet, pause=0) == 0
    rec = json.loads(store.get("acq/test-src/records/b/big.bin.json"))
    assert rec["bytes"] == 900 and A.verify(src, store, full=True, log=quiet) == 0
    off = [dict(r, approx_bytes=5000) if r["path"] == "b/big.bin" else r for r in rows]
    (Path(store.root) / "acq/test-src/MANIFEST.json").unlink()
    (Path(store.root) / "acq/test-src/records/b/big.bin.json").unlink()
    (Path(store.root) / "acq/test-src/raw/b/big.bin").unlink()
    assert A.run(src, store, off, opener=world["web"], log=quiet, pause=0) == 2


def test_listing_row_cannot_have_both_size_and_size_at_fetch(tmp_path):
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(dict(path="x", url="u", bytes=1, size_at_fetch=True)) + "\n")
    with pytest.raises(SystemExit):
        A.load_listing(A.SOURCES["mysign"], bad)


def test_polite_backs_off_on_503_then_gives_up():
    sleeps, calls = [], []

    def opener(url, method="GET", timeout=0):
        calls.append(url)
        if url.endswith("robots.txt"):
            raise http_error(url, 404)
        raise http_error(url, 503, {"Retry-After": "7"})
    polite = A.Polite(0, opener, sleep=sleeps.append, max_backoffs=2)
    with pytest.raises(urllib.error.HTTPError):
        polite.get("https://x.example/a")
    assert sleeps.count(7.0) == 2 and len([c for c in calls if c.endswith("/a")]) == 3


def test_unreadable_robots_denies():
    def opener(url, method="GET", timeout=0):
        raise http_error(url, 500)
    assert not A.Robots(opener).allowed("https://x.example/a")


def test_large_listings_are_gzip_and_deterministic(world, monkeypatch):
    src = world["src"]
    monkeypatch.setattr(A, "GZIP_ROWS", 2)
    p = A.write_listing(src, world["rows"])
    assert p.name == "test-src.jsonl.gz" and A.listing_path(src) == p
    first = p.read_bytes()
    A.write_listing(src, world["rows"])
    assert p.read_bytes() == first and len(A.load_listing(src)) == 3


SB = "https://aslsignbank.com"


def test_signbank_escaped_names_get_unescaped_urls_and_safe_keys():
    src = A.SOURCES["aslsignbank-videos"]
    row = A.signbank_row(src, "/dictionary/protected_media/glossvideo/ASL/DO/DON&#x27;T-KNOW-113.mp4", 113, "DON'T-KNOW")
    assert row["url"] == SB + "/dictionary/protected_media/glossvideo/ASL/DO/DON%27T-KNOW-113.mp4"
    assert row["path"] == "ASL/113/DON_T-KNOW-113.mp4" and row["source_name"] == "DON'T-KNOW-113.mp4"
    amp = A.signbank_row(src, "/dictionary/protected_media/glossvideo/ASL/&amp;=/&amp;=claps-1949.mp4", 1949, "&=claps")
    assert amp["url"].endswith("/ASL/%26%3D/%26%3Dclaps-1949.mp4") and amp["path"] == "ASL/1949/__claps-1949.mp4"
    space = A.signbank_row(src, "/dictionary/protected_media/glossvideo/ASL/CE/CENTRAL AMERICA-3178.mp4", 3178, "CENTRAL AMERICA")
    assert space["url"].endswith("/CENTRAL%20AMERICA-3178.mp4") and space["path"] == "ASL/3178/CENTRAL_AMERICA-3178.mp4"
    plain = A.signbank_row(src, "/dictionary/protected_media/glossvideo/ASL/i(/i(umm)-1793.mp4", 1793, "i(umm)")
    assert plain == dict(path="ASL/1793/i(umm)-1793.mp4", url=SB + "/dictionary/protected_media/glossvideo/ASL/i(/i(umm)-1793.mp4",
                         size_at_fetch=True, gloss="i(umm)", gloss_id=1793)          # safe names keep their stored keys


def test_signbank_listing_normalisation_changes_only_escaped_rows_and_is_idempotent():
    src = A.SOURCES["aslsignbank-videos"]
    old = [dict(path="ASL/115/DON&#x27;T-MIND-115.mp4", url=SB + "/dictionary/protected_media/glossvideo/ASL/DO/DON&#x27;T-MIND-115.mp4",
                size_at_fetch=True, gloss="DON'T-MIND", gloss_id=115),
           dict(path="ASL/2040/ABHOR-2040.mp4", url=SB + "/dictionary/protected_media/glossvideo/ASL/AB/ABHOR-2040.mp4",
                size_at_fetch=True, gloss="ABHOR", gloss_id=2040)]
    with pytest.raises(SystemExit):
        A.check_signbank_rows(old)
    new, changed = A.normalise_signbank_listing(src, old)
    assert changed == ["ASL/115/DON&#x27;T-MIND-115.mp4"] and new[1] == old[1]
    assert new[0]["path"] == "ASL/115/DON_T-MIND-115.mp4" and new[0]["url"].endswith("/DON%27T-MIND-115.mp4")
    A.check_signbank_rows(new)
    assert A.normalise_signbank_listing(src, new) == (new, [])


def test_lister_unescapes_page_attributes(monkeypatch):
    src = dataclasses.replace(A.SOURCES["aslsignbank-videos"], list_interval=0)
    ecv = '<CV_ENTRY_ML CVE_ID="115" EXT_REF="x"><CVE_VALUE DESCRIPTION="">DON&#x27;T-MIND</CVE_VALUE></CV_ENTRY_ML>'
    files = {SB + "/static/ecv/asl.ecv": ecv.encode(),
             SB + "/dictionary/gloss/115.html": b'<video src="/dictionary/protected_media/glossvideo/ASL/DO/DON&#x27;T-MIND-115.mp4">'}
    rows = A.list_signbank(src, opener=Web(files, step=None), log=quiet)
    assert rows[0]["path"] == "ASL/115/DON_T-MIND-115.mp4" and "%27" in rows[0]["url"] and rows[0]["gloss"] == "DON'T-MIND"


def test_committed_signbank_listing_is_clean():
    rows = A.load_listing(A.SOURCES["aslsignbank-videos"])
    assert len(rows) == 3509 and sum(1 for r in rows if "source_name" in r) == 20


# ---- stalls, timeouts, backoff, heartbeat ----------------------------------------------------------------------------------------

class Stalled(FakeResponse):
    def read(self, n: int = -1) -> bytes:
        raise TimeoutError("The read operation timed out")


class Logger:
    def __init__(self):
        self.lines = []

    def __call__(self, *a, **k):
        self.lines.append(" ".join(str(x) for x in a))


def test_every_request_has_a_timeout():
    import inspect
    assert inspect.signature(A.open_url).parameters["timeout"].default == A.TIMEOUT <= 60


def test_stalled_stream_times_out_and_is_retried(world):
    src, store, row = world["src"], world["store"], world["rows"][2]
    data = world["payloads"][row["path"]]
    calls = []

    def opener(url, method="GET", timeout=0):
        calls.append(url)
        return Stalled(data) if len(calls) == 1 else FakeResponse(data, step=7)
    sleeps, log = [], Logger()
    res = A.one_with_retries(src, row, store, opener, None, pause=3, log=log, sleep=sleeps.append)
    assert res["status"] == "stored" and len(calls) == 2 and sleeps == [3]
    assert any('"retry"' in line and "TimeoutError" in line for line in log.lines)


def test_trickling_stream_hits_the_file_deadline():
    t = [0.]
    tee = A.Tee(FakeResponse(b"x" * 100, step=1), 100, clock=lambda: t[0])
    assert tee.read(10) == b"x" * 10
    t[0] = A.FILE_DEADLINE_MIN + 1
    with pytest.raises(TimeoutError):
        tee.read(10)


def test_503_backs_off_with_retry_after_then_exponentially(world):
    src, store, row = world["src"], world["store"], world["rows"][2]
    data = world["payloads"][row["path"]]
    calls = []

    def opener(url, method="GET", timeout=0):
        calls.append(url)
        if len(calls) == 1:
            raise http_error(url, 503, {"Retry-After": "7"})
        if len(calls) == 2:
            raise http_error(url, 503)
        return FakeResponse(data)
    sleeps = []
    res = A.one_with_retries(src, row, store, opener, None, pause=5, log=Logger(), sleep=sleeps.append)
    assert res["status"] == "stored" and sleeps == [7.0, 10.0]


def test_hard_give_up_is_logged(world):
    src, store, row = world["src"], world["store"], world["rows"][2]

    data = world["payloads"][row["path"]]

    def opener(url, method="GET", timeout=0):
        return Stalled(data)
    sleeps, log = [], Logger()
    res = A.one_with_retries(src, row, store, opener, None, attempts=3, pause=1, log=log, sleep=sleeps.append)
    assert res["status"] == "error" and len(sleeps) == 2
    assert any("GIVE-UP" in line for line in log.lines)
    assert not store.exists(A.record_key(src, row))


def test_run_logs_phases_and_heartbeats_while_a_file_is_slow(world):
    import time as _time
    src, store, web = world["src"], world["store"], world["web"]

    def slow(url, method="GET", timeout=0):
        if url.endswith("big.bin"):
            _time.sleep(0.4)
        return web(url, method, timeout)
    log = Logger()
    assert A.run(src, store, world["rows"], opener=slow, log=log, pause=0, progress_every=0.05) == 0
    text = "\n".join(log.lines)
    for marker in ("START test-src", "ROBOTS h.example: all 3 URLs allowed", "RECORDED 0 files", "REQUEST GET https://h.example/",
                   "RESPONSE 200", "FINISH test-src", "DONE test-src"):
        assert marker in text, marker
    assert sum(1 for line in log.lines if line.startswith("PROGRESS")) >= 3
    first_request = next(i for i, line in enumerate(log.lines) if line.startswith("REQUEST"))
    assert all(not line.startswith(('{"file"',)) for line in log.lines[:first_request])     # the request is logged before any result
