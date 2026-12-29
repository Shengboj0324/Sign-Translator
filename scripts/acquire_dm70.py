"""DailyMoth-70h val and test clips into the private store, write-once (plan: ``reports/research/fresh_eval_set_plan.md``).

Source: Meta's SSVP-SLT release (README of github.com/facebookresearch/ssvp_slt: "DailyMoth-70h is released under a CC-BY-NC 4.0
license"). Two archives, each checked against the README's MD5 and the server's Content-Length:
- ``manifests.tar.gz`` (3,753,921 B): stored as is, and every regular member stored under ``manifests/`` (the archive's own paths:
  ``manifests/dailymoth-70h/manifests/{manifest,srt_data,train,val,test}.tsv``);
- ``unblurred_clips.tar.gz`` (5,198,903,564 B): streamed once, never written to disk. Only members whose clip name is in the
  ``val`` or ``test`` manifest are stored (``unblurred_clips/<split>/<member path>``). **No train clip is stored**: train
  members pass through the stream (the archive cannot be fetched by split) and are discarded unread.
  Faces are not blurred in this archive, which keeps the non-manual channel; the blurred archive is not fetched.

Write-once: an existing key is accepted only if its bytes hash to the same SHA-256 (a resumed run: the first launch of
2026-12-28 stored the manifests, then stopped on the header check), else the run stops.
Every stored object's size is checked against the store afterwards. ``LICENCE.txt`` and ``SOURCE.json`` follow, and
``MANIFEST.json`` is written **last**, only if both archive MD5s and byte counts match and every val/test clip was found.
A set without ``MANIFEST.json`` is incomplete and must not be used.

Data only: nothing is unpacked to disk or executed; member names are checked (no absolute paths, no ``..``); only regular
files are kept.

    python scripts/acquire_dm70.py run --store r2
    python scripts/acquire_dm70.py verify --store r2      # re-checks every object of MANIFEST.json (size and SHA-256)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

PREFIX = "acquisition/2026-10-17-v1/dailymoth-70h-v1"
BASE_URL = "https://dl.fbaipublicfiles.com/dailymoth-70h"
#: name -> (README MD5, Content-Length from a HEAD request on 2026-12-28)
ARCHIVES = {
    "manifests.tar.gz": ("69e500cc5cfad3133c4b589428865472", 3_753_921),
    "unblurred_clips.tar.gz": ("3e69046f6cf415cec89c3544d0523325", 5_198_903_564),
}
SPLITS = ("val", "test")
#: the paper's Table 8 (arXiv 2402.09611): clips per split, checked against the manifests (the run stops on a mismatch)
EXPECTED_CLIPS = {"val": 2789, "test": 4185}
VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".webm", ".avi")
LICENCE_TEXT = """DailyMoth-70h (Meta FAIR, SSVP-SLT; Rust, Shi, Wang, Camgoz, Maillard, ACL 2024, arXiv 2402.09611)
Licence: Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)
https://creativecommons.org/licenses/by-nc/4.0/legalcode
Publisher's statement (github.com/facebookresearch/ssvp_slt README): "DailyMoth-70h is released under a CC-BY-NC 4.0 license."
The paper states the data was obtained through a license agreement with TheDailyMoth's host.
Project use: evaluation only (fresh held-out read sets); private store; never training; never redistributed; non-commercial
builds only. Attribution is required in any publication of results.
Only the val and test splits of the unblurred clips and the manifests are stored here.
"""


class WriteOnce:
    """put that refuses to replace different bytes; an identical object is accepted (resume)."""

    def __init__(self, store) -> None:
        self.store, self.written, self.kept = store, 0, 0

    def put(self, key: str, payload: bytes) -> dict:
        sha = hashlib.sha256(payload).hexdigest()
        if self.store.exists(key):
            old = hashlib.sha256(self.store.get(key)).hexdigest()
            if old != sha:
                raise SystemExit(f"ALERT {key}: already stored with SHA-256 {old}, not {sha} (write-once)")
            self.kept += 1
        else:
            self.store.put(key, payload)
            self.written += 1
        return {"key": key, "bytes": len(payload), "sha256": sha}


class Md5Counting:
    """A read-only stream that computes MD5 and SHA-256 and counts bytes."""

    def __init__(self, raw) -> None:
        self.raw, self.md5, self.sha256, self.bytes = raw, hashlib.md5(), hashlib.sha256(), 0

    def read(self, n: int = -1) -> bytes:
        chunk = self.raw.read(n)
        self.md5.update(chunk)
        self.sha256.update(chunk)
        self.bytes += len(chunk)
        return chunk

    def drain(self, size: int = 2 ** 20) -> None:
        while self.read(size):
            pass


def safe_member(name: str) -> str:
    p = PurePosixPath(name)
    if p.is_absolute() or any(part in ("..", "") for part in p.parts) or name.startswith("/"):
        raise SystemExit(f"ALERT unsafe archive member name {name!r}")
    return str(p)


def clip_name(path: str) -> str:
    """The manifest's ``video_name`` of an archive member: the file name without its video suffix."""
    base = PurePosixPath(path).name
    for s in VIDEO_SUFFIXES:
        if base.lower().endswith(s):
            return base[: -len(s)]
    return base


#: The stored archive (2026-12-28): ``dailymoth-70h/manifests/{train,val,test}.tsv`` have **no header** and three columns
#: (``video_name``, ``duration``, ``caption``), e.g. ``0000006-2022.6.14.mp4<TAB>6.333<TAB>...``; ``manifest.tsv`` (all clips) has that
#: header; ``srt_data.tsv`` holds ``video_name, start, end, caption`` per source video.
SPLIT_COLUMNS = ("video_name", "duration", "caption")


def split_rows(raw: bytes) -> list[dict]:
    """Rows of a split TSV: three tab-separated columns, an optional ``video_name`` header line skipped."""
    out = []
    for i, cols in enumerate(csv.reader(io.StringIO(raw.decode("utf-8")), delimiter="\t", quoting=csv.QUOTE_NONE)):
        if not cols:
            continue
        if i == 0 and cols[0] == "video_name":
            continue
        if len(cols) != len(SPLIT_COLUMNS):
            raise SystemExit(f"ALERT a split manifest row has {len(cols)} columns, not {len(SPLIT_COLUMNS)}")
        out.append(dict(zip(SPLIT_COLUMNS, cols)))
    if not out:
        raise SystemExit("ALERT an empty split manifest")
    return out


def manifest_clips(raw: bytes) -> list[str]:
    """Clip names (``video_name`` without its suffix) of a split manifest."""
    names = [clip_name(r["video_name"]) for r in split_rows(raw)]
    if len(set(names)) != len(names):
        raise SystemExit("ALERT a split manifest repeats a video_name")
    return names


def split_manifests(members: dict[str, bytes]) -> dict[str, bytes]:
    """{split: TSV bytes}: exactly one ``<split>.tsv`` member per split, else stop."""
    out = {}
    for split in SPLITS:
        found = [k for k in members if PurePosixPath(k).name == f"{split}.tsv"]
        if len(found) != 1:
            raise SystemExit(f"ALERT {len(found)} members named {split}.tsv in the manifests archive: {found}")
        out[split] = members[found[0]]
    return out


def open_url(url: str, timeout: int = 600):
    request = urllib.request.Request(url, headers={"User-Agent": "sign-translator-research-acquisition"})
    return urllib.request.urlopen(request, timeout=timeout)


def check_archive(name: str, stream: Md5Counting) -> dict:
    md5, size = ARCHIVES[name]
    got = dict(name=name, url=f"{BASE_URL}/{name}", md5=stream.md5.hexdigest(), sha256=stream.sha256.hexdigest(), bytes=stream.bytes,
               md5_expected=md5, bytes_expected=size)
    got["ok"] = got["md5"] == md5 and got["bytes"] == size
    return got


def fetch_manifests(w: WriteOnce, opener=open_url) -> tuple[dict, dict, list]:
    """Store the manifests archive and its members; return ({split: [clip names]}, archive check, stored records)."""
    name = "manifests.tar.gz"
    with opener(f"{BASE_URL}/{name}") as r:
        stream = Md5Counting(r)
        raw = stream.read()
    check = check_archive(name, stream)
    if not check["ok"]:
        raise SystemExit(f"ALERT {name}: {check}")
    records = [w.put(f"{PREFIX}/source/{name}", raw)]
    members = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as t:
        for m in t:
            if not m.isreg():
                continue
            path = safe_member(m.name)
            members[path] = t.extractfile(m).read()
            records.append(dict(w.put(f"{PREFIX}/manifests/{path}", members[path]), kind="manifest"))
    wanted = {s: manifest_clips(b) for s, b in split_manifests(members).items()}
    for s, names in wanted.items():
        if len(names) != EXPECTED_CLIPS[s]:
            raise SystemExit(f"ALERT {s}.tsv lists {len(names)} clips, the paper {EXPECTED_CLIPS[s]}")
    overlap = set(wanted["val"]) & set(wanted["test"])
    if overlap:
        raise SystemExit(f"ALERT {len(overlap)} clips in both val and test")
    return wanted, check, records


def fetch_clips(w: WriteOnce, wanted: dict, opener=open_url, log=print) -> tuple[dict, list, dict]:
    """Stream the unblurred archive once; store val/test members only. Returns (archive check, records, skipped counts)."""
    name = "unblurred_clips.tar.gz"
    split_of = {c: s for s, names in wanted.items() for c in names}
    records, skipped, seen = [], {"train_or_other": 0, "non_regular": 0}, {}
    started = time.monotonic()
    with opener(f"{BASE_URL}/{name}") as r:
        stream = Md5Counting(r)
        with tarfile.open(fileobj=stream, mode="r|gz") as t:
            for m in t:
                if not m.isreg():
                    skipped["non_regular"] += 1
                    continue
                path = safe_member(m.name)
                c = clip_name(path)
                split = split_of.get(c)
                if split is None:
                    skipped["train_or_other"] += 1          # bytes pass through the stream unread and unstored
                    continue
                if c in seen:
                    raise SystemExit(f"ALERT clip {c} appears twice in the archive ({seen[c]}, {path})")
                seen[c] = path
                data = t.extractfile(m).read()
                records.append(dict(w.put(f"{PREFIX}/unblurred_clips/{split}/{path}", data), kind="clip", split=split, clip=c))
                if len(records) % 500 == 0:
                    log(f"{len(records)} clips stored, {stream.bytes / 1e9:.2f} GB read, {time.monotonic() - started:.0f} s", flush=True)
        stream.drain()
    check = check_archive(name, stream)
    missing = {s: sorted(set(names) - set(seen)) for s, names in wanted.items()}
    check["missing"] = {s: len(v) for s, v in missing.items()}
    check["missing_first"] = {s: v[:10] for s, v in missing.items()}
    return check, records, skipped


def object_size(store, key: str) -> int:
    s3 = getattr(store, "s3", None)
    if s3 is not None and hasattr(store, "bucket"):
        return int(s3.head_object(Bucket=store.bucket, Key=key)["ContentLength"])
    return len(store.get(key))


def verify_sizes(store, records: list) -> list:
    return [r["key"] for r in records if object_size(store, r["key"]) != r["bytes"]]


def run(store, opener=open_url, log=print) -> int:
    w = WriteOnce(store)
    if store.exists(f"{PREFIX}/MANIFEST.json"):
        log(f"{PREFIX}/MANIFEST.json exists: nothing to do (use verify)")
        return 0
    wanted, mcheck, mrecs = fetch_manifests(w, opener)
    log(f"manifests: {mcheck['bytes']} B, MD5 ok; val {len(wanted['val'])}, test {len(wanted['test'])} clips", flush=True)
    ccheck, crecs, skipped = fetch_clips(w, wanted, opener, log)
    log(f"clips archive: {ccheck['bytes']} B, MD5 {'ok' if ccheck['ok'] else 'MISMATCH'}; stored {len(crecs)}; skipped {skipped}; "
        f"missing {ccheck['missing']}", flush=True)
    records = mrecs + crecs
    bad = verify_sizes(store, records)
    problems = []
    if not ccheck["ok"]:
        problems.append("clips archive MD5 or size mismatch")
    if any(ccheck["missing"].values()):
        problems.append(f"val/test clips missing from the archive: {ccheck['missing']}")
    if bad:
        problems.append(f"{len(bad)} stored objects with a wrong size, first {bad[:5]}")
    if problems:
        log("ALERT " + "; ".join(problems) + " -- MANIFEST.json not written", flush=True)
        return 1
    lic = w.put(f"{PREFIX}/LICENCE.txt", LICENCE_TEXT.encode())
    source = dict(publisher="Meta FAIR (facebookresearch/ssvp_slt)", readme="https://github.com/facebookresearch/ssvp_slt",
                  paper="arXiv 2402.09611", licence="CC BY-NC 4.0", archives=[mcheck, ccheck], splits=list(SPLITS),
                  note="val and test only; train members streamed through and discarded; unblurred clips; evaluation only")
    src = w.put(f"{PREFIX}/SOURCE.json", json.dumps(source, indent=1, sort_keys=True).encode())
    clips = [r for r in crecs]
    manifest = dict(schema="dailymoth-70h-v1", prefix=PREFIX, generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    licence="CC BY-NC 4.0", source_key=src["key"], source_sha256=src["sha256"], licence_key=lic["key"],
                    licence_sha256=lic["sha256"], counts={s: sum(1 for r in clips if r["split"] == s) for s in SPLITS},
                    bytes={s: sum(r["bytes"] for r in clips if r["split"] == s) for s in SPLITS}, skipped=skipped,
                    objects=sorted(records, key=lambda r: r["key"]))
    w.put(f"{PREFIX}/MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True).encode())
    log(f"DM70-DONE stored {manifest['counts']} ({w.written} written, {w.kept} already there); MANIFEST.json last", flush=True)
    return 0


def verify(store, log=print) -> int:
    m = json.loads(store.get(f"{PREFIX}/MANIFEST.json"))
    bad = [r["key"] for r in m["objects"] if hashlib.sha256(store.get(r["key"])).hexdigest() != r["sha256"] or object_size(store, r["key"]) != r["bytes"]]
    log(f"{len(m['objects'])} objects, {len(bad)} bad" + (f": {bad[:5]}" if bad else ""))
    return 1 if bad else 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("command", choices=("run", "verify"))
    p.add_argument("--store", default="r2")
    a = p.parse_args(argv)
    from train_text_to_motion import make_store
    store = make_store(a.store)
    return run(store) if a.command == "run" else verify(store)


if __name__ == "__main__":
    raise SystemExit(main())
