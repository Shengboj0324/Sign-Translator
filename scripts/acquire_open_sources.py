"""Byte-exact, write-once mirrors of openly licensed sign-language sources into the private store. PREPARED, NOT RUN: every source
needs the owner's go first (``reports/research/data_needs_and_sources.md`` section 4 lists the one-line asks).

Modelled on ``scripts/acquire_popsign.py`` (branch ``popsign-v1-mirror``). For each file of a frozen listing
(``data/acquisition_listings/<slug>.jsonl``) the run:

1. streams the file from the source **straight into the store** (S3 multipart through boto3; no local copy), computing SHA-256,
   MD5 and the git blob SHA-1 of the stream as it passes;
2. checks the byte count against the listing, and the checksum the publisher gives (Hugging Face LFS SHA-256, git blob SHA-1 for
   small Hugging Face files, the README MD5 for DailyMoth-70h); a mismatch means the source changed: stop that file, no retry;
3. checks the stored object's size and writes ``records/<path>.json`` beside it.

Write-once and resumable: a file with a record is skipped; an object stored without a record is accepted only if a fresh source
stream has the same SHA-256 as the stored bytes. A failed upload is aborted, so no partial object appears under its key. Two files go
first, one at a time (the smallest and the smallest multipart one), and the bulk starts only if they pass. ``LICENCE.txt`` and
``SOURCE.json`` follow the files, and ``MANIFEST.json`` is written **last**, only when every listed file has a record that matches
the listing and the store. A set without ``MANIFEST.json`` is incomplete.

**Politeness and terms.** No sign-in, account, cookie, form, click-through or CAPTCHA is used anywhere. Before any request the host's
``robots.txt`` is read (``urllib.robotparser``, this script's User-Agent); a disallowed URL stops the run. The one exception is
recorded, not silent: DailyMoth-70h's host (``dl.fbaipublicfiles.com``) answers ``Disallow: /`` while the publisher's README links
the archives for direct download; that source refuses to run unless ``--owner-approved-direct-links`` is given, which only the owner
may decide. Listing builders that fetch pages (ASL Signbank, PopSign v2.1) wait between requests and back off on 429/503.

    python scripts/acquire_open_sources.py sources
    python scripts/acquire_open_sources.py list gigahands-hand-poses          # (re)builds the frozen listing: metadata only
    python scripts/acquire_open_sources.py plan mysign
    python scripts/acquire_open_sources.py run mysign --store r2 --parallel 4
    python scripts/acquire_open_sources.py verify mysign --store r2 --sample 40
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ThreadPoolExecutor, as_completed
import dataclasses
import datetime
import hashlib
import html
import http.client
import json
from pathlib import Path, PurePosixPath
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

LISTINGS = ROOT / "data" / "acquisition_listings"
USER_AGENT = "research-dataset-mirror/1.0"
CHUNK = 1 << 20
PART_SIZE = 64 << 20
ATTEMPTS = 5
#: seconds any single socket operation (connect, TLS handshake, each read) may block before it raises (urllib's timeout)
TIMEOUT = 60
#: a file stream slower than this on average past FILE_DEADLINE_MIN seconds is abandoned and retried (a trickling stall)
MIN_RATE, FILE_DEADLINE_MIN = 20_000, 300.
#: seconds between PROGRESS / HEARTBEAT lines
PROGRESS_EVERY = 300.


@dataclasses.dataclass(frozen=True)
class Source:
    slug: str
    title: str
    prefix: str
    kind: str                            # static | hf | signbank | dirindex
    licence: str
    licence_url: str
    statements: tuple                    # ((quote, url), ...) read on the primary pages
    attribution: str
    use: str                             # intended project use
    hf_repo: str = ""
    hf_revision: str = ""
    hf_paths: tuple = ()                 # path prefixes kept from the repository tree ("" = all)
    static: tuple = ()                   # ((path, url, bytes, md5), ...)
    base_url: str = ""
    requires_owner_flag: str = ""        # non-empty: the run needs --owner-approved-direct-links; the text says why
    list_interval: float = 1.0           # seconds between listing requests
    notes: tuple = ()


SOURCES = {s.slug: s for s in (
    Source(
        slug="dm70-full", title="DailyMoth-70h, all splits (raw videos and unblurred clips)",
        prefix="acquisition/2026-12-29-v1/dailymoth-70h-full", kind="static", licence="CC BY-NC 4.0",
        licence_url="https://creativecommons.org/licenses/by-nc/4.0/legalcode",
        statements=(("DailyMoth-70h is released under a CC-BY-NC 4.0 license.", "https://github.com/facebookresearch/ssvp_slt"),),
        attribution="DailyMoth-70h (Meta FAIR): Rust, Shi, Wang, Camgoz, Maillard. Towards Privacy-Aware Sign Language Translation at "
                    "Scale. ACL 2024 (arXiv 2402.09611). CC BY-NC 4.0.",
        use="continuous ASL with English captions for a CC BY-NC-SA build; the 278 videos of the val/test splits are the fresh evaluation "
            "set and must be excluded from every training manifest (they share every video with train: 30.2 of train's 65.8 h)",
        static=(("raw_videos.tar.gz", "https://dl.fbaipublicfiles.com/dailymoth-70h/raw_videos.tar.gz", 23_804_661_159,
                 "875ffe4eeac3a37e50b4202c2b4996d2"),
                ("unblurred_clips.tar.gz", "https://dl.fbaipublicfiles.com/dailymoth-70h/unblurred_clips.tar.gz", 5_198_903_564,
                 "3e69046f6cf415cec89c3544d0523325"),
                ("manifests.tar.gz", "https://dl.fbaipublicfiles.com/dailymoth-70h/manifests.tar.gz", 3_753_921,
                 "69e500cc5cfad3133c4b589428865472")),
        requires_owner_flag="dl.fbaipublicfiles.com/robots.txt is 'User-agent: * / Disallow: /' (read 2026-12-29); the publisher's README "
                            "links these three archives for direct download and the owner-approved val/test job (acquire_dm70.py) used "
                            "the same host; fetching three documented links is not crawling, but only the owner may approve it",
        notes=("one native Deaf signer (the show's host); clips are 224x224 crops, so pose extraction should use raw_videos",
               "pre-2022 videos may also be in YouTube-ASL / OpenASL (irrelevant to licence; relevant to dedup)")),
    Source(
        slug="gigahands-hand-poses", title="GigaHands 3D hand poses (hand_poses/ only; no video)",
        prefix="acquisition/2026-12-29-v1/gigahands-hand-poses", kind="hf", licence="CC BY-NC 4.0",
        licence_url="https://creativecommons.org/licenses/by-nc/4.0/legalcode",
        statements=(("license: cc-by-nc-4.0 (dataset card); MANO is not included and has its own licence",
                     "https://huggingface.co/datasets/freddie007/GigaHands"),),
        attribution="GigaHands: A Massive Annotated Dataset of Bimanual Hand Activities (Fu et al., CVPR 2025). CC BY-NC 4.0.",
        use="hand-articulation prior only (bimanual object manipulation, not signing); use keypoints_3d / keypoints_3d_mano_align joints, "
            "never the MANO model",
        hf_repo="freddie007/GigaHands", hf_revision="0908ac4be5688d8c5c881807348e872c3e67cba9", hf_paths=("hand_poses/",),
        notes=("236 session archives, 15.3 GB; 56 subjects, 34 h, 51-camera markerless capture (card)",)),
    Source(
        slug="mysign", title="MySign: Malaysian Sign Language mocap (5 Deaf native signers x 1,000 glosses, FBX)",
        prefix="acquisition/2026-12-29-v1/mysign", kind="hf", licence="CC BY-NC-SA 4.0",
        licence_url="https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode",
        statements=(("This dataset is released under Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0).",
                     "https://huggingface.co/datasets/mysigner/MySign"),),
        attribution="MySign (arXiv 2611.11115), Hugging Face mysigner/MySign. CC BY-NC-SA 4.0.",
        use="signing-motion and finger prior (BIM, not ASL): tokenizer / hand-prior experiments only, never ASL entries",
        hf_repo="mysigner/MySign", hf_revision="976b74b047620a681a185fad334fe41359a6f932", hf_paths=("",),
        notes=("OptiTrack 200 Hz + MANUS gloves, retargeted to an SMPL-X skeleton; use joint rotations only, no SMPL-X model",
               "vocabulary from the BIM Sign Bank under the publisher's non-commercial authorisation; no Sign Bank media redistributed")),
    Source(
        slug="studio-galt", title="Studio Galt ASL sign-language mocap archive (CC0)",
        prefix="acquisition/2026-12-29-v1/studio-galt-slma", kind="hf", licence="CC0 1.0",
        licence_url="https://creativecommons.org/publicdomain/zero/1.0/legalcode",
        statements=(("Everything is CC0: no permission or credit needed.",
                     "https://huggingface.co/datasets/StudioGaltMocap/sign-language-mocap-archive"),),
        attribution="Studio Galt Sign Language Mocap Archive (CC0 1.0); credit given as a courtesy.",
        use="review material first: a Deaf reviewer checks a sample before any training or reference use (owner action O4); the catalog "
            "marks every motion 'audited: no' and the maker states he is hearing",
        hf_repo="StudioGaltMocap/sign-language-mocap-archive", hf_revision="381a631db5cd88e6b2cd591c71585b54b9806ac1",
        hf_paths=("README.md", "catalog/", "packs/SLMA-2026-12-01-json.zip", "packs/SLMA-2026-12-01-gltf.zip",
                  "packs/SLMA-2026-12-01-pack-index.csv"),
        notes=("2,112 signs / 2,643 motions, Xsens + StretchSense gloves; the JSON and glTF packs (0.54 GB) suffice for review and "
               "retargeting; the Blender/Unreal/Mixamo packs are not taken",)),
    Source(
        slug="aslsignbank-videos", title="ASL Signbank public citation videos (aslsignbank.com)",
        prefix="acquisition/2026-12-29-v1/aslsignbank-videos", kind="signbank", licence="CC BY-NC-SA 4.0",
        licence_url="https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode",
        statements=(("You are welcome to re-use and share the images and videos on this website.",
                     "https://aslsignbank.com/about/conditions/"),
                    ("Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)",
                     "https://aslsignbank.com/about/conditions/")),
        attribution="ASL Signbank (2026). Hochgesang, J. A., Crasborn, O., & Lillo-Martin, D. https://aslsignbank.com, "
                    "doi:10.6084/m9.figshare.9741788. CC BY-NC-SA 4.0.",
        use="lexical reach for a CC BY-NC-SA build: one citation take per sign (Deaf/native signers), so a gate reference and exemplar "
            "first; as training data only with other clips of the same sign",
        base_url="https://aslsignbank.com", list_interval=1.5,
        notes=("listing: the published ECV (static/ecv/asl.ecv, regenerated daily) gives entry ids; each public entry page names its "
               "video (dictionary/protected_media/glossvideo/ASL/<xx>/<GLOSS>-<id>.mp4); non-public entries have no video and are skipped",
               "robots.txt: none (404, checked 2026-12-29); the conditions page invites saving videos; no automated-access clause",
               "compressed web copies (~180 KB each); higher-quality originals only by asking the project lead (owner)")),
    Source(
        slug="popsign-v2.1-new", title="PopSign v2.1: the 312 signs not in v1.0 (game split, individual mp4s)",
        prefix="acquisition/2026-12-29-v1/popsign-v2.1-new", kind="dirindex", licence="CC BY 4.0",
        licence_url="https://creativecommons.org/licenses/by/4.0/legalcode",
        statements=(("Popsign v2.1 is licensed under CC BY 4.0.", "https://signdata.cc.gatech.edu/view/datasets/popsign_v2_1/index.html"),),
        attribution="PopSign ASL v2.1, Georgia Institute of Technology and Deaf Professional Arts Network. CC BY 4.0.",
        use="more signers per sign for 312 child-vocabulary signs (phone selfie framing; body channels part-masked)",
        base_url="https://signdata.cc.gatech.edu/data/popsign_v2_1/game/", list_interval=3.0,
        requires_owner_flag="the v2.0 page still says the dataset 'has not yet been released' while v2.1's card says CC BY 4.0 / open "
                            "access and the files are on the open server; the host returned 503 to a listing crawl on 2026-12-29; ask "
                            "the publisher (owner) before mirroring",
        notes=("listing restricted to data/acquisition_listings/popsign_v2_1_new_signs.txt (312 signs)",)),
)}


# ----------------------------------------------------------------------------------------------------------- network helpers

def _ssl_context():
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def open_url(url: str, method: str = "GET", timeout: float = TIMEOUT):
    request = urllib.request.Request(url, method=method, headers={"User-Agent": USER_AGENT})
    return urllib.request.urlopen(request, timeout=timeout, context=_ssl_context())


class Robots:
    """robots.txt per host, read once; a missing file (404) allows everything, any other failure denies."""

    def __init__(self, opener=open_url) -> None:
        self.opener, self.cache, self.lock = opener, {}, threading.Lock()

    def allowed(self, url: str) -> bool:
        parts = urllib.parse.urlsplit(url)
        host = f"{parts.scheme}://{parts.netloc}"
        with self.lock:
            if host not in self.cache:
                rp = urllib.robotparser.RobotFileParser()
                try:
                    with self.opener(host + "/robots.txt") as r:
                        rp.parse(r.read().decode("utf-8", "replace").splitlines())
                except urllib.error.HTTPError as error:
                    if error.code in (404, 410):
                        rp.parse([])
                    else:
                        rp.parse(["User-agent: *", "Disallow: /"])
                except Exception:          # noqa: BLE001 - unreadable robots: be conservative
                    rp.parse(["User-agent: *", "Disallow: /"])
                self.cache[host] = rp
            return self.cache[host].can_fetch(USER_AGENT, url)


class Polite:
    """Sequential requests with a minimum interval and backoff on 429/503 (Retry-After honoured); stops after repeated refusals."""

    def __init__(self, interval: float, opener=open_url, robots: Robots | None = None, sleep=time.sleep, max_backoffs: int = 6) -> None:
        self.interval, self.opener, self.robots, self.sleep, self.max_backoffs = interval, opener, robots or Robots(opener), sleep, max_backoffs
        self.last = 0.

    def get(self, url: str, method: str = "GET"):
        if not self.robots.allowed(url):
            raise PermissionError(f"robots.txt disallows {url}")
        for attempt in range(self.max_backoffs + 1):
            wait = self.interval - (time.monotonic() - self.last)
            if wait > 0:
                self.sleep(wait)
            self.last = time.monotonic()
            try:
                return self.opener(url, method=method)
            except urllib.error.HTTPError as error:
                if error.code not in (429, 503) or attempt == self.max_backoffs:
                    raise
                retry = error.headers.get("Retry-After") if error.headers else None
                self.sleep(float(retry) if retry and retry.isdigit() else min(600., 30. * 2 ** attempt))
        raise AssertionError("unreachable")


# ---------------------------------------------------------------------------------------------------------------- listings

#: listings with more rows are stored gzip-compressed (deterministic: no name, mtime 0), e.g. PopSign v2.1's 140k files
GZIP_ROWS = 20000


def listing_path(src: Source) -> Path:
    gz = LISTINGS / f"{src.slug}.jsonl.gz"
    return gz if gz.exists() else LISTINGS / f"{src.slug}.jsonl"


def read_text(path: Path) -> str:
    import gzip
    return gzip.decompress(path.read_bytes()).decode() if path.suffix == ".gz" else path.read_text()


def load_listing(src: Source, path: Path | None = None) -> list[dict]:
    path = path or listing_path(src)
    rows = [json.loads(x) for x in read_text(path).splitlines() if x.strip()]
    seen = set()
    for r in rows:
        p = PurePosixPath(r["path"])
        if not r["path"] or p.is_absolute() or ".." in p.parts or r["path"] in seen:
            raise SystemExit(f"ALERT bad or repeated listing path {r['path']!r}")
        if r.get("size_at_fetch") is True:
            if "bytes" in r:
                raise SystemExit(f"ALERT listing row with both a size and size_at_fetch {r}")
        elif not isinstance(r.get("bytes"), int) or r["bytes"] <= 0:
            raise SystemExit(f"ALERT listing row without a size {r}")
        seen.add(r["path"])
    if src.kind == "signbank":
        check_signbank_rows(rows)
    return rows


def write_listing(src: Source, rows: list[dict], path: Path | None = None) -> Path:
    """Write-once: an existing listing is kept if identical, otherwise the call stops (a changed source needs a new slug)."""
    if path is None:
        path = LISTINGS / (f"{src.slug}.jsonl.gz" if len(rows) > GZIP_ROWS else f"{src.slug}.jsonl")
    payload = "".join(json.dumps(r, sort_keys=True) + "\n" for r in sorted(rows, key=lambda r: r["path"]))
    if path.exists() and read_text(path) != payload:
        raise SystemExit(f"ALERT {path} exists with different content (write-once); the source changed")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        import gzip
        path.write_bytes(gzip.compress(payload.encode(), mtime=0))
    else:
        path.write_text(payload)
    return path


def list_static(src: Source) -> list[dict]:
    return [dict(path=p, url=u, bytes=b, md5=m) for p, u, b, m in src.static]


def list_hf(src: Source, opener=open_url) -> list[dict]:
    """The repository tree at the pinned revision (Hugging Face API, metadata only): LFS files carry their SHA-256, others their
    git blob SHA-1."""
    polite = Polite(.5, opener)
    url = f"https://huggingface.co/api/datasets/{src.hf_repo}/tree/{src.hf_revision}?recursive=true&expand=false"
    rows = []
    while url:
        with polite.get(url) as r:
            items = json.loads(r.read())
            link = (r.headers.get("Link") or "") if hasattr(r, "headers") else ""
        for x in items:
            if x.get("type") != "file" or not any(x["path"].startswith(p) for p in src.hf_paths):
                continue
            row = dict(path=x["path"], bytes=int(x["size"]),
                       url=f"https://huggingface.co/datasets/{src.hf_repo}/resolve/{src.hf_revision}/{urllib.parse.quote(x['path'])}")
            if x.get("lfs"):
                row["sha256"] = x["lfs"]["oid"]
                row["bytes"] = int(x["lfs"].get("size", x["size"]))
            else:
                row["git_sha1"] = x["oid"]
            rows.append(row)
        url = link.split(";")[0].strip("<> ") if 'rel="next"' in link else None
    return rows


ECV_ENTRY = re.compile(r'<CV_ENTRY_ML CVE_ID="(\d+)"[^>]*>.*?<CVE_VALUE[^>]*>([^<]*)</CVE_VALUE>', re.S)
VIDEO_SRC = re.compile(r'src="(/dictionary/protected_media/glossvideo/[^"]+\.mp4)"')


class Checkpoint:
    """Append-only JSONL of finished listing units ({"unit": ..., "rows": [...]}) so an interrupted listing resumes where it stopped."""

    def __init__(self, path: Path | None) -> None:
        self.path, self.done = path, {}
        if path is not None and path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    x = json.loads(line)
                    self.done[x["unit"]] = x["rows"]

    def add(self, unit: str, rows: list[dict]) -> None:
        self.done[unit] = rows
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(dict(unit=unit, rows=rows), sort_keys=True) + "\n")


def read_page(response) -> bytes:
    """The body; a short body is accepted only when its declared length is missing a constant footer (PopSign's lighttpd index
    declares 5,514 bytes more than it sends: every row arrives, the footer does not), i.e. it ends at a complete table row."""
    try:
        return response.read()
    except http.client.IncompleteRead as error:
        body = bytes(error.partial)
        if not body.rstrip().endswith(b"</tr>"):
            raise
        return body


#: store-key characters of a Signbank file name; every other character becomes "_" (``signbank_row``)
KEY_SAFE = re.compile(r"[^A-Za-z0-9._()-]")


def signbank_row(src: Source, video_src: str, gid: int, gloss: str) -> dict:
    """A listing row from a page's ``src`` attribute, as served in HTML (``DON&#x27;T-KNOW-113.mp4``):
    - the URL is the HTML-unescaped path, percent-encoded (``/`` and ``()`` kept): ``DON%27T-KNOW-113.mp4``;
    - the store path is ``ASL/<id>/<name>`` with the unescaped name's characters outside ``[A-Za-z0-9._()-]`` replaced by ``_``
      (``DON'T-KNOW-113.mp4`` -> ``DON_T-KNOW-113.mp4``, ``&=claps-1949.mp4`` -> ``__claps-1949.mp4``, ``CENTRAL AMERICA-3178.mp4``
      -> ``CENTRAL_AMERICA-3178.mp4``); the entry id keeps it unique, and a name already inside that set maps to itself, so the
      3,489 files stored on 2026-12-29 keep their keys. ``source_name`` keeps the unescaped name when it differs."""
    path = html.unescape(video_src)
    name = PurePosixPath(path).name
    safe = KEY_SAFE.sub("_", name)
    row = dict(path=f"ASL/{gid}/{safe}", url=src.base_url + urllib.parse.quote(path, safe="/()"), size_at_fetch=True, gloss=gloss,
               gloss_id=gid)
    if safe != name:
        row["source_name"] = name
    return row


def normalise_signbank_listing(src: Source, rows: list[dict]) -> tuple[list[dict], list[str]]:
    """Re-derive every row of a listing frozen before ``signbank_row`` (HTML-escaped names): (rows, paths that changed). Rows whose
    name was already safe come back identical, so stored files are untouched."""
    prefix = src.base_url
    out, changed = [], []
    for r in rows:
        raw = urllib.parse.unquote(r["url"][len(prefix):]) if r["url"].startswith(prefix) else None
        if raw is None:
            raise SystemExit(f"ALERT {r['url']} is not a {prefix} URL")
        new = signbank_row(src, raw, r["gloss_id"], r["gloss"])
        if new != r:
            changed.append(r["path"])
        out.append(new)
    return out, changed


def check_signbank_rows(rows: list[dict]) -> None:
    """Fail closed on any row whose store name is unsafe or whose URL still holds an HTML entity or a raw space."""
    for r in rows:
        name = PurePosixPath(r["path"]).name
        if KEY_SAFE.search(name) or re.search(r"&(#x?[0-9a-fA-F]+|amp|quot|lt|gt|apos);", r["url"]) or " " in r["url"]:
            raise SystemExit(f"ALERT unsafe Signbank listing row {r['path']!r} {r['url']!r}")


def list_signbank(src: Source, opener=open_url, log=print, limit: int = 0, checkpoint: Path | None = None) -> list[dict]:
    """ECV ids -> each public entry page's video path. Entries without a video on their page are skipped. No HEAD requests: the size
    is taken from the server's Content-Length when the file is streamed (``size_at_fetch``), which halves the requests."""
    polite = Polite(src.list_interval, opener)
    with polite.get(f"{src.base_url}/static/ecv/asl.ecv") as r:
        ecv = r.read().decode("utf-8")
    entries = [(int(i), html.unescape(g).strip()) for i, g in ECV_ENTRY.findall(ecv)]
    if limit:
        entries = entries[:limit]
    cp = Checkpoint(checkpoint)
    for n, (gid, gloss) in enumerate(entries, 1):
        if str(gid) in cp.done:
            continue
        try:
            with polite.get(f"{src.base_url}/dictionary/gloss/{gid}.html") as r:
                page = r.read().decode("utf-8", "replace")
        except urllib.error.HTTPError as error:
            if error.code in (429, 503) or error.code >= 500:
                raise
            cp.add(str(gid), [])
            continue
        m = VIDEO_SRC.search(page)
        rows = [signbank_row(src, m.group(1), gid, gloss)] if m else []
        cp.add(str(gid), rows)
        if n % 200 == 0:
            got = sum(len(v) for v in cp.done.values())
            log(f"signbank listing {n}/{len(entries)}: {got} videos, {len(cp.done) - got} without a public video", flush=True)
    return [r for gid, _ in entries for r in cp.done.get(str(gid), [])]


INDEX_ROW = re.compile(r'<a href="([^"?/][^"]*?)/?">[^<]*</a>/?</td><td class="m">[^<]*</td><td class="s">([^<]*)</td>'
                       r'<td class="t">([^<]*)</td>')
SIZE = re.compile(r"([0-9.]+)\s*([KMGT]?)")


def approx_bytes(text: str) -> int | None:
    m = SIZE.fullmatch(text.replace("&nbsp;", "").strip())
    if not m:
        return None
    return int(float(m.group(1)) * 1024 ** " KMGT".index(m.group(2) or " "))


def list_dirindex(src: Source, opener=open_url, signs: list[str] | None = None, log=print, checkpoint: Path | None = None) -> list[dict]:
    """Directory indexes ``<base>/<split>/<sign>/`` of the official host (lighttpd), restricted to ``signs``: one request per sign
    and split, no per-file HEAD (the index's rounded size is kept as ``approx_bytes``; the exact size is the Content-Length checked
    when the file is streamed). A missing sign/split directory (404) is recorded as empty."""
    polite = Polite(src.list_interval, opener)
    signs = signs if signs is not None else [x.strip() for x in (LISTINGS / "popsign_v2_1_new_signs.txt").read_text().splitlines() if x.strip()]
    cp = Checkpoint(checkpoint)
    for split in ("train", "val", "test"):
        for sign in signs:
            unit = f"{split}/{sign}"
            if unit in cp.done:
                continue
            base = f"{src.base_url}{split}/{urllib.parse.quote(sign)}/"
            try:
                with polite.get(base) as r:
                    page = read_page(r).decode("utf-8", "replace")
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    cp.add(unit, [])
                    continue
                raise
            rows = []
            for href, size, kind in INDEX_ROW.findall(page):
                name = urllib.parse.unquote(href)
                if "/" in name or not name.lower().endswith(".mp4") or kind.strip() != "video/mp4":
                    continue
                rows.append(dict(path=f"game/{split}/{sign}/{name}", url=base + href, size_at_fetch=True, approx_bytes=approx_bytes(size)))
            cp.add(unit, rows)
        log(f"popsign v2.1 listing: {split} done, {sum(len(v) for v in cp.done.values())} files", flush=True)
    return [r for split in ("train", "val", "test") for sign in signs for r in cp.done.get(f"{split}/{sign}", [])]


def build_listing(src: Source, opener=open_url, log=print, checkpoint: Path | None = None) -> list[dict]:
    if src.kind == "static":
        return list_static(src)
    if src.kind == "hf":
        return list_hf(src, opener)
    if src.kind == "signbank":
        return list_signbank(src, opener, log, checkpoint=checkpoint)
    if src.kind == "dirindex":
        return list_dirindex(src, opener, log=log, checkpoint=checkpoint)
    raise ValueError(src.kind)


# ---------------------------------------------------------------------------------------------------------------- streaming

class SourceChanged(Exception):
    """The source no longer matches the frozen listing (size, checksum or presence): never retried."""


class Tee:
    """Readable wrapper of an HTTP body: exact-size reads (multipart needs equal middle parts), SHA-256, MD5 and git blob SHA-1."""

    def __init__(self, raw, expected: int, progress=None, clock=time.monotonic) -> None:
        self.raw, self.expected, self.bytes, self.progress, self.clock = raw, expected, 0, progress, clock
        self.sha256, self.md5, self.git = hashlib.sha256(), hashlib.md5(), hashlib.sha1(b"blob %d\0" % expected)
        self.started = clock()
        self.deadline = max(FILE_DEADLINE_MIN, expected / MIN_RATE)

    def read(self, n: int = -1) -> bytes:
        to_end = n is None or n < 0
        parts, got = [], 0
        while to_end or got < n:
            if self.clock() - self.started > self.deadline:
                raise TimeoutError(f"file stream past its {self.deadline:.0f} s deadline ({self.bytes + got} of {self.expected} B)")
            piece = self.raw.read(CHUNK if to_end else n - got)
            if not piece:
                break
            parts.append(piece)
            got += len(piece)
            if self.progress is not None:
                self.progress.add_bytes(len(piece))
        chunk = b"".join(parts)
        if chunk:
            self.sha256.update(chunk)
            self.md5.update(chunk)
            self.git.update(chunk)
            self.bytes += len(chunk)
        if self.bytes > self.expected or (not chunk and self.bytes != self.expected):
            raise IOError(f"source stream gave {self.bytes} bytes, listing {self.expected}")
        return chunk

    def readable(self) -> bool:
        return True


def stream_into(store, key: str | None, reader) -> None:
    if key is None:
        while reader.read(CHUNK):
            pass
    elif getattr(store, "s3", None) is not None and hasattr(store, "bucket"):
        from boto3.s3.transfer import TransferConfig
        config = TransferConfig(multipart_threshold=PART_SIZE, multipart_chunksize=PART_SIZE, max_concurrency=4, use_threads=True,
                                preferred_transfer_client="classic")
        config.max_in_memory_upload_chunks = 6
        store.s3.upload_fileobj(reader, store.bucket, key, Config=config)
    else:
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
    if getattr(store, "s3", None) is not None and hasattr(store, "bucket"):
        return int(store.s3.head_object(Bucket=store.bucket, Key=key)["ContentLength"])
    return (Path(store.root) / key).stat().st_size


def stored_sha256(store, key: str) -> str:
    h = hashlib.sha256()
    if getattr(store, "s3", None) is not None and hasattr(store, "bucket"):
        body = store.s3.get_object(Bucket=store.bucket, Key=key)["Body"]
        for block in iter(lambda: body.read(CHUNK), b""):
            h.update(block)
    else:
        with (Path(store.root) / key).open("rb") as f:
            for block in iter(lambda: f.read(CHUNK), b""):
                h.update(block)
    return h.hexdigest()


def delete_object(store, key: str) -> None:
    if getattr(store, "s3", None) is not None and hasattr(store, "bucket"):
        store.s3.delete_object(Bucket=store.bucket, Key=key)
    else:
        (Path(store.root) / key).unlink(missing_ok=True)


def raw_key(src: Source, row: dict) -> str:
    return f"{src.prefix}/raw/{row['path']}"


def record_key(src: Source, row: dict) -> str:
    return f"{src.prefix}/records/{row['path']}.json"


def check_published(row: dict, facts: dict) -> None:
    for field, got in (("sha256", facts["sha256"]), ("md5", facts["md5"]), ("git_sha1", facts["git_sha1"])):
        if row.get(field) and row[field] != got:
            raise SourceChanged(f"{row['path']}: {field} {got}, publisher {row[field]}")


def size_hint(row: dict) -> int:
    """Bytes for ordering and planning: the listed size, else the index's rounded size (``size_at_fetch`` rows), else 0."""
    return row.get("bytes") or row.get("approx_bytes") or 0


#: a ``size_at_fetch`` file whose Content-Length is this far from the index's rounded size counts as a changed source
APPROX_TOLERANCE = .15


def expected_size(row: dict, length) -> int:
    """The size a stream must have: the listing's, or for a ``size_at_fetch`` row the server's Content-Length (required, and
    within ``APPROX_TOLERANCE`` of the index's rounded size when the listing has one)."""
    if not row.get("size_at_fetch"):
        if length is not None and int(length) != row["bytes"]:
            raise SourceChanged(f"{row['url']}: Content-Length {length}, listing {row['bytes']}")
        return row["bytes"]
    if length is None or int(length) <= 0:
        raise RuntimeError(f"{row['url']}: no Content-Length for a size_at_fetch file")
    approx = row.get("approx_bytes")
    if approx and abs(int(length) - approx) > APPROX_TOLERANCE * approx + 1024:
        raise SourceChanged(f"{row['url']}: Content-Length {length}, index about {approx}")
    return int(length)


def fetch(row: dict, store, key: str | None, opener=open_url, robots: Robots | None = None, progress=None, log=None) -> dict:
    if robots is not None and not robots.allowed(row["url"]):
        raise SourceChanged(f"{row['url']}: disallowed by robots.txt")
    if log is not None:
        log(f"REQUEST GET {row['url']}", flush=True)
    try:
        response = opener(row["url"])
    except urllib.error.HTTPError as error:
        if error.code in (404, 410):
            raise SourceChanged(f"{row['url']}: HTTP {error.code}") from error
        raise
    with response:
        status = getattr(response, "status", 200)
        if status != 200:
            raise RuntimeError(f"{row['url']}: HTTP {status}")
        length = response.headers.get("Content-Length") if hasattr(response, "headers") else None
        size = expected_size(row, length)
        if log is not None:
            log(f"RESPONSE {status} Content-Length {length}: streaming to {key or '(verify only)'}", flush=True)
        tee = Tee(response, size, progress)
        stream_into(store, key, tee)
    if tee.bytes != size:
        raise RuntimeError(f"{row['url']}: {tee.bytes} bytes read, expected {size}")
    facts = dict(bytes=tee.bytes, sha256=tee.sha256.hexdigest(), md5=tee.md5.hexdigest(), git_sha1=tee.git.hexdigest())
    return facts


def one(src: Source, row: dict, store, opener=open_url, robots: Robots | None = None, progress=None, log=None) -> dict:
    rk, key = record_key(src, row), raw_key(src, row)
    if store.exists(rk):
        rec = json.loads(store.get(rk))
        if (not row.get("size_at_fetch") and rec["bytes"] != row["bytes"]) or not store.exists(key) \
                or object_size(store, key) != rec["bytes"]:
            raise SourceChanged(f"{row['path']}: record or stored object disagrees with the listing")
        return dict(file=row["path"], status="already_present", bytes=rec["bytes"])
    earlier = store.exists(key)
    if earlier:
        facts = fetch(row, store, None, opener, robots, progress, log)
        if stored_sha256(store, key) != facts["sha256"]:
            raise SourceChanged(f"ALERT {key}: stored bytes differ from the source stream (write-once)")
    else:
        facts = fetch(row, store, key, opener, robots, progress, log)
    try:
        check_published(row, facts)
    except SourceChanged:
        if not earlier:                    # bytes that fail the publisher's checksum never stay under the key (no record exists yet)
            delete_object(store, key)
        raise
    if object_size(store, key) != facts["bytes"]:
        raise RuntimeError(f"{key}: stored size differs from the stream")
    rec = dict(schema="open-source-record-1", source=src.slug, path=row["path"], key=key, url=row["url"], stored_earlier=earlier,
               licence=src.licence, published_checksums={k: row[k] for k in ("sha256", "md5", "git_sha1") if row.get(k)},
               acquired_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), **facts,
               **{k: row[k] for k in ("gloss", "gloss_id", "source_name") if k in row})
    store.put(rk, json.dumps(rec, indent=0, sort_keys=True).encode())
    return dict(file=row["path"], status="stored_earlier_verified" if earlier else "stored", bytes=facts["bytes"], sha256=facts["sha256"])


def backoff_seconds(error, attempt: int, pause: float) -> float:
    """Retry-After when a 429/503 gives one, else exponential for 5xx/429, else linear (timeouts, resets)."""
    if isinstance(error, urllib.error.HTTPError) and error.code in (429, 500, 502, 503, 504):
        retry = error.headers.get("Retry-After") if error.headers else None
        if retry and str(retry).isdigit():
            return float(retry)
        return min(600., pause * 2 ** (attempt - 1))
    return pause * attempt


def one_with_retries(src, row, store, opener=open_url, robots=None, attempts: int = ATTEMPTS, pause: float = 30., log=print,
                     progress=None, sleep=time.sleep, verbose: bool = False) -> dict:
    """``one`` with retries on network errors, timeouts and 429/5xx (backoff), and a hard give-up after ``attempts`` (logged)."""
    if progress is not None:
        progress.start(row["path"])
    try:
        for attempt in range(1, attempts + 1):
            try:
                return one(src, row, store, opener, robots, progress, log if verbose else None)
            except SourceChanged as error:
                return dict(file=row["path"], status="error", error=f"source changed: {error}"[:400], retry=False)
            except Exception as error:      # noqa: BLE001 - network, timeout or store hiccup: the file restarts
                message = f"{type(error).__name__}: {error}"[:300]
                if attempt == attempts:
                    log(json.dumps(dict(file=row["path"], status="GIVE-UP", attempts=attempts, error=message)), flush=True)
                    return dict(file=row["path"], status="error", error=message, attempts=attempts)
                wait = backoff_seconds(error, attempt, pause)
                log(json.dumps(dict(file=row["path"], status="retry", attempt=attempt, wait_s=wait, error=message)), flush=True)
                sleep(wait)
        raise AssertionError("unreachable")
    finally:
        if progress is not None:
            progress.finish(row["path"])


class Progress:
    """Counters shared by the workers, and a reporter thread that logs a PROGRESS line every ``every`` seconds in every phase, so a
    silent job is never a live one."""

    def __init__(self, total_files: int, total_bytes: int, log=print, every: float = PROGRESS_EVERY, clock=time.monotonic) -> None:
        self.total_files, self.total_bytes, self.log, self.every, self.clock = total_files, total_bytes, log, every, clock
        self.lock, self.bytes, self.done, self.errors = threading.Lock(), 0, 0, 0
        self.inflight, self.phase, self.started = {}, "starting", clock()
        self._stop = threading.Event()
        self._thread = None

    def add_bytes(self, n: int) -> None:
        with self.lock:
            self.bytes += n

    def start(self, path: str) -> None:
        with self.lock:
            self.inflight[path] = self.clock()

    def finish(self, path: str) -> None:
        with self.lock:
            self.inflight.pop(path, None)

    def result(self, ok: bool) -> None:
        with self.lock:
            self.done += 1
            self.errors += 0 if ok else 1

    def line(self) -> str:
        with self.lock:
            dt = max(1e-6, self.clock() - self.started)
            rate = self.bytes / dt
            oldest = max((self.clock() - t for t in self.inflight.values()), default=0.)
            eta = (self.total_bytes - self.bytes) / rate / 3600 if rate > 0 and self.total_bytes else float("nan")
            return (f"PROGRESS phase={self.phase} files {self.done}/{self.total_files} ({self.errors} failed), "
                    f"{self.bytes / 1e9:.2f} GB streamed, {rate / 1e6:.2f} MB/s, ETA {eta:.1f} h, in flight {len(self.inflight)} "
                    f"(oldest {oldest:.0f} s), elapsed {dt / 60:.1f} min")

    def __enter__(self):
        def report():
            while not self._stop.wait(self.every):
                self.log(self.line(), flush=True)
        self._thread = threading.Thread(target=report, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self.log(self.line(), flush=True)
        return False


# ---------------------------------------------------------------------------------------------------------------- run, finish

def preflight(src: Source, rows: list[dict], robots: Robots, owner_approved: bool, log=print) -> str | None:
    """None when the run may start, else the reason it may not. Logs the robots result per host."""
    if src.requires_owner_flag and not owner_approved:
        return f"needs --owner-approved-direct-links: {src.requires_owner_flag}"
    if src.requires_owner_flag and owner_approved:
        log(f"ROBOTS skipped: owner-approved route ({src.requires_owner_flag[:120]})", flush=True)
        return None
    hosts = collections.Counter()
    for r in rows:                                        # every URL, not one per host: rules can be path-specific
        host = urllib.parse.urlsplit(r["url"]).netloc
        if not robots.allowed(r["url"]):
            log(f"ROBOTS {host}: disallows {r['url']}", flush=True)
            return f"robots.txt of {host} disallows {r['url']}"
        hosts[host] += 1
    for host, n in hosts.items():
        log(f"ROBOTS {host}: all {n} URLs allowed", flush=True)
    return None


def recorded_paths(src: Source, store, log=print) -> set:
    """Paths with a record, from one paginated listing (a HEAD per file for 140k files took hours with no output)."""
    prefix = f"{src.prefix}/records/"
    keys = store.list(prefix) if hasattr(store, "list") else []
    out = {k[len(prefix):-len(".json")] for k in keys if k.endswith(".json")}
    log(f"RECORDED {len(out)} files already have a record ({prefix})", flush=True)
    return out


def run(src: Source, store, rows: list[dict], *, parallel: int = 4, opener=open_url, log=print, owner_approved: bool = False,
        pause: float = 30., robots: Robots | None = None, progress_every: float = PROGRESS_EVERY, sleep=time.sleep) -> int:
    log(f"START {src.slug}: {len(rows)} files in the listing (about {sum(size_hint(r) for r in rows) / 1e9:.2f} GB), "
        f"timeout {TIMEOUT} s per socket operation, {ATTEMPTS} attempts per file, parallel {parallel}", flush=True)
    robots = robots or Robots(opener)
    why = preflight(src, rows, robots, owner_approved, log)
    if why:
        log(f"REFUSED {src.slug}: {why}", flush=True)
        return 3
    per_file_robots = None if (src.requires_owner_flag and owner_approved) else robots
    if store.exists(f"{src.prefix}/MANIFEST.json"):
        log(f"{src.prefix}/MANIFEST.json exists: nothing to do (use verify)", flush=True)
        return 0
    done = recorded_paths(src, store, log)
    todo = [r for r in rows if r["path"] not in done]
    total = sum(size_hint(r) for r in todo)
    log(f"{src.slug}: {len(rows)} listed, {len(rows) - len(todo)} recorded, {len(todo)} to fetch (about {total / 1e9:.2f} GB)",
        flush=True)
    by_size = sorted(todo, key=lambda r: (size_hint(r), r["path"]))
    first = by_size[:1] + [r for r in by_size[1:] if size_hint(r) > 2 * PART_SIZE][:1]
    chosen = {r["path"] for r in first}
    rest = sorted((r for r in by_size if r["path"] not in chosen), key=lambda r: (-size_hint(r), r["path"]))
    errors = []
    with Progress(len(todo), total, log, progress_every) as progress:
        progress.phase = "smoke"
        for r in first:
            res = one_with_retries(src, r, store, opener, per_file_robots, pause=pause, log=log, progress=progress, sleep=sleep,
                                   verbose=True)
            progress.result(res["status"] != "error")
            log(json.dumps(res), flush=True)
            if res["status"] == "error":
                log(f"ALERT smoke file {r['path']} failed: bulk not started; MANIFEST.json not written", flush=True)
                return 2
        progress.phase = "bulk"
        with ThreadPoolExecutor(max(1, parallel)) as pool:
            futures = [pool.submit(one_with_retries, src, r, store, opener, per_file_robots, pause=pause, log=log, progress=progress,
                                   sleep=sleep) for r in rest]
            for future in as_completed(futures):
                res = future.result()
                progress.result(res["status"] != "error")
                if res["status"] == "error":
                    errors.append(res)
                log(json.dumps(res), flush=True)
        if errors:
            log(f"ALERT {len(errors)} files failed (first: {errors[:3]}); rerun to resume; MANIFEST.json not written", flush=True)
            return 2
        progress.phase = "finish"
        return finish(src, store, rows, log)


def write_once(store, key: str, payload: bytes) -> dict:
    digest = hashlib.sha256(payload).hexdigest()
    if store.exists(key):
        if hashlib.sha256(store.get(key)).hexdigest() != digest:
            raise SystemExit(f"ALERT {key}: already stored with other bytes (write-once)")
    else:
        store.put(key, payload)
    return dict(key=key, bytes=len(payload), sha256=digest)


def licence_text(src: Source) -> bytes:
    lines = [src.title, f"Licence: {src.licence}", src.licence_url, "", "Publisher statements (read 2026-12-29 UTC):"]
    lines += [f'- "{q}" ({u})' for q, u in src.statements]
    lines += ["", "Attribution (required in any shared adaptation or publication; state the changes made):", f"  {src.attribution}", "",
              f"Project use: {src.use}.", "Stored byte-exact in a private store; nothing modified; not redistributed.", ""]
    return "\n".join(lines).encode()


def finish(src: Source, store, rows: list[dict], log=print, workers: int = 16) -> int:
    log(f"FINISH {src.slug}: checking {len(rows)} records against the listing and the store", flush=True)
    recorded = recorded_paths(src, store, log)
    problems = [f"{r['path']}: no record" for r in rows if r["path"] not in recorded]

    def check(r):
        rk, key = record_key(src, r), raw_key(src, r)
        raw = store.get(rk)
        rec = json.loads(raw)
        bad = []
        if (not r.get("size_at_fetch") and rec["bytes"] != r["bytes"]) or object_size(store, key) != rec["bytes"]:
            bad.append(f"{r['path']}: size differs")
        for field in ("sha256", "md5", "git_sha1"):
            if r.get(field) and rec[field] != r[field]:
                bad.append(f"{r['path']}: {field} differs from the publisher's")
        return bad, dict(key=key, bytes=rec["bytes"], sha256=rec["sha256"], md5=rec["md5"], record_key=rk,
                         record_sha256=hashlib.sha256(raw).hexdigest())
    objects = []
    if not problems:
        with ThreadPoolExecutor(workers) as pool:
            for i, (bad, obj) in enumerate(pool.map(check, rows), 1):
                problems += bad
                objects.append(obj)
                if i % 10000 == 0:
                    log(f"FINISH checked {i}/{len(rows)}", flush=True)
    if problems:
        log(f"ALERT {len(problems)} problems (first: {problems[:5]}); MANIFEST.json not written", flush=True)
        return 1
    listing_sha = hashlib.sha256(listing_path(src).read_bytes()).hexdigest() if listing_path(src).exists() else None
    lic = write_once(store, f"{src.prefix}/LICENCE.txt", licence_text(src))
    source = dict(dataclasses.asdict(src), listing_sha256=listing_sha, user_agent=USER_AGENT)
    s = write_once(store, f"{src.prefix}/SOURCE.json", json.dumps(source, indent=1, sort_keys=True).encode())
    manifest = dict(schema="open-source-mirror-1", source=src.slug, prefix=src.prefix, licence=src.licence, licence_key=lic["key"],
                    licence_sha256=lic["sha256"], source_key=s["key"], source_sha256=s["sha256"], listing_sha256=listing_sha,
                    generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), files=len(objects),
                    bytes=sum(o["bytes"] for o in objects), objects=sorted(objects, key=lambda o: o["key"]))
    write_once(store, f"{src.prefix}/MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True).encode())
    log(f"DONE {src.slug}: {manifest['files']} files, {manifest['bytes']} B; MANIFEST.json last", flush=True)
    return 0


def verify(src: Source, store, *, full: bool = False, sample: int = 0, log=print) -> int:
    m = json.loads(store.get(f"{src.prefix}/MANIFEST.json"))
    objs = m["objects"]
    bad = [o["key"] for o in objs if object_size(store, o["key"]) != o["bytes"]]
    bad += [o["record_key"] for o in objs if hashlib.sha256(store.get(o["record_key"])).hexdigest() != o["record_sha256"]]
    chosen = objs if full else sorted(objs, key=lambda o: hashlib.sha256(o["key"].encode()).hexdigest())[:sample]
    bad += [o["key"] for o in chosen if stored_sha256(store, o["key"]) != o["sha256"]]
    log(f"{len(objs)} objects: sizes and records checked, SHA-256 re-read of {len(chosen)}; {len(bad)} bad" + (f": {bad[:5]}" if bad else ""))
    return 1 if bad else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=("sources", "list", "normalise-listing", "plan", "run", "verify"))
    p.add_argument("slug", nargs="?")
    p.add_argument("--store", default="r2")
    p.add_argument("--parallel", type=int, default=4)
    p.add_argument("--owner-approved-direct-links", action="store_true",
                   help="only for a source whose requires_owner_flag the owner has approved in writing")
    p.add_argument("--checkpoint", help="list: resumable progress file (default ~/.sign-translator-ops/listing-checkpoints/<slug>.jsonl)")
    p.add_argument("--full", action="store_true")
    p.add_argument("--sample", type=int, default=40)
    a = p.parse_args(argv)
    try:
        sys.stdout.reconfigure(line_buffering=True)       # job.out shows every line at once, even without flush=True
    except AttributeError:
        pass
    if a.command == "sources":
        for s in SOURCES.values():
            rows = load_listing(s) if listing_path(s).exists() else []
            print(f"{s.slug:22} {s.licence:16} {len(rows):6} files {sum(size_hint(r) for r in rows) / 1e9:8.2f} GB  "
                  f"{'OWNER FLAG' if s.requires_owner_flag else ''}  {s.title}")
        return 0
    src = SOURCES[a.slug]
    if a.command == "list":
        cp = Path(a.checkpoint).expanduser() if a.checkpoint else Path.home() / ".sign-translator-ops" / "listing-checkpoints" / f"{src.slug}.jsonl"
        print(f"listing written: {write_listing(src, build_listing(src, checkpoint=cp))}")
        return 0
    if a.command == "normalise-listing":
        if src.kind != "signbank":
            raise SystemExit("normalise-listing applies to the Signbank listing only")
        path = listing_path(src)
        raw_rows = [json.loads(x) for x in read_text(path).splitlines() if x.strip()]
        rows, changed = normalise_signbank_listing(src, raw_rows)
        check_signbank_rows(rows)
        path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in sorted(rows, key=lambda r: r["path"])))
        print(f"{len(changed)} of {len(rows)} rows re-derived (HTML-unescaped, percent-encoded URL, safe store name): {changed}")
        return 0
    rows = load_listing(src)
    print(f"LISTING {listing_path(src).name}: {len(rows)} files, about {sum(size_hint(r) for r in rows) / 1e9:.2f} GB, "
          f"sha256 {hashlib.sha256(listing_path(src).read_bytes()).hexdigest()[:16]}", flush=True)
    if a.command == "plan":
        print(f"{src.slug}: {len(rows)} files, {sum(size_hint(r) for r in rows) / 1e9:.2f} GB -> {src.prefix}/ ({src.licence})")
        if src.requires_owner_flag:
            print(f"needs the owner's flag: {src.requires_owner_flag}")
        return 0
    from train_text_to_motion import make_store
    store = make_store(a.store)
    if a.command == "run":
        return run(src, store, rows, parallel=a.parallel, owner_approved=a.owner_approved_direct_links)
    return verify(src, store, full=a.full, sample=a.sample)


if __name__ == "__main__":
    raise SystemExit(main())
