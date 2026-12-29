"""FSboard validation + test persons for the avatar v2 hand-redesign adoption test: draw (metadata only) and a
drawn-clips-only fetch. NEVER read by any reader before that test; the fetch needs the OWNER'S YES (a new download).

    fsboard_valtest_fetch.py draw                         (-> reports/fsboard_valtest_v1_list.json; metadata only)
    fsboard_valtest_fetch.py plan                         (prints the ask: files, bytes, licence, cost)
    fsboard_valtest_fetch.py fetch --work-dir DIR [--threads 3]   (needs reports/fsboard_valtest_v1_approval.json)

**Persons:** the 30 FSboard ``daun_v3`` validation (15) and test (15) signers (Route A's ``heldout_persons``); see
``reports/hand_redesign_declared_test_draft.md`` §2 for every check against held-out and used lists.

**Draw** (reads only FSboard's metadata JSON from private R2; no landmark, video or reader):
- eligible: ``signingType == "fs"``, ``sensitiveContent`` false, at least 3 letters, annotated span 1.5-8 s;
- per person, ranked by SHA-256 of ``"hand-redesign-v2-adoption:" + clipFilename``;
- ``draw``: the first 30; ``pool``: the next 10 (replacements, in rank order, for a fetch that fails its size/MD5
  check or a clip whose spelling hand is present on < 85% of its annotated span);
- the declared test keeps the first 20 usable clips per person (drawn first, then pool) and drops a person with fewer
  than 10.

**Fetch** (after the owner's yes only): each listed video alone from Kaggle ``googleai/fsboard`` with the kaggle CLI
(the owner's token is never read here), checked against the metadata's size and MD5, written ONCE to private R2
``acquisition/2026-10-17-v1/fsboard-valtest-v1/`` (refuses to overwrite other bytes), extracted with the clean v3
extractor (legacy Holistic, rotation auto, native timing) and the extraction written once; the local copy is deleted.
Resumable. ``MANIFEST.json`` (with the approval) is written only when every listed video is stored and extracted
(no failure). **Approval:** a committed ``reports/fsboard_valtest_v1_approval.json`` with the owner's words, the UTC
time, where they were given, and the list SHA-256 the ask showed; the fetch refuses unless it matches this list.
FSboard: Copyright 2025 Google, CC BY 4.0.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

STUDY = "daun_v3"
SPLITS = ("validation", "test")
META_KEY = "acquisition/2026-10-17-v1/fsboard-v1/daun_v3/metadata/daun_v3-{split}.json"
PREFIX = "acquisition/2026-10-17-v1/fsboard-valtest-v1/"
VIDEO_PREFIX = PREFIX + "video/"
HOLISTIC_PREFIX = PREFIX + "holistic-v3/"
LIST_FILE = ROOT / "reports" / "fsboard_valtest_v1_list.json"
APPROVAL_FILE = ROOT / "reports" / "fsboard_valtest_v1_approval.json"
KAGGLE = Path.home() / ".venvs" / "sign-translator" / "bin" / "kaggle"
SALT = "hand-redesign-v2-adoption:"
N_DRAW, N_POOL = 30, 10
ATTRIBUTION = ("FSboard (Georg et al., arXiv 2407.15806), Copyright 2025 Google, licensed under CC BY 4.0 "
               "(https://creativecommons.org/licenses/by/4.0/); videos stored privately, landmarks extracted by us.")
R2_USD_PER_GB_MONTH = 0.015


def log(*parts):
    print(time.strftime("%H:%M:%S", time.gmtime()), *parts, flush=True)


def letters(phrase: str) -> int:
    return len(re.sub("[^a-z]", "", phrase.lower()))


def eligible(r: dict) -> bool:
    span = r["annotationEndTimeS"] - r["annotationStartTimeS"]
    return (r.get("signingType") == "fs" and not r.get("sensitiveContent", False) and letters(r["phrase"]) >= 3
            and 1.5 <= span <= 8.0)


def draw_rows(meta: dict) -> list[dict]:
    """``meta``: split -> metadata rows. Per signer: the first N_DRAW ranked eligible clips ("draw") and the next
    N_POOL ("pool")."""
    rows = []
    for split in SPLITS:
        by = {}
        for r in meta[split]:
            if eligible(r):
                by.setdefault(r["signerId"], []).append(r)
        for signer in sorted(by):
            ranked = sorted(by[signer], key=lambda r: hashlib.sha256((SALT + r["clipFilename"]).encode()).hexdigest())
            for k, r in enumerate(ranked[: N_DRAW + N_POOL]):
                rows.append(dict(signer=signer, split=split, rank=k, role="draw" if k < N_DRAW else "pool",
                                 name=r["clipFilename"], bytes=r["clipFileSize"], md5=r["clipFileMd5"],
                                 span_s=[r["annotationStartTimeS"], r["annotationEndTimeS"]],
                                 clip_s=[r["clipStartTimeS"], r["clipEndTimeS"]],
                                 phrase_sha256=hashlib.sha256(r["phrase"].encode()).hexdigest()))
    return rows


def cmd_draw(args) -> int:
    import fingerspelling_l1 as L1
    store = L1.r2_store()
    meta, meta_sha = {}, {}
    for split in SPLITS:
        payload = store.get(META_KEY.format(split=split))
        meta[split] = json.loads(payload)
        meta_sha[split] = hashlib.sha256(payload).hexdigest()
    rows = draw_rows(meta)
    out = dict(salt=SALT, n_draw=N_DRAW, n_pool=N_POOL, metadata_sha256=meta_sha, attribution=ATTRIBUTION,
               persons=len({(r["split"], r["signer"]) for r in rows}), videos=len(rows),
               bytes=sum(r["bytes"] for r in rows),
               status="drawn from metadata only; unread; fetch needs the owner's yes",
               rows=rows)
    LIST_FILE.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
    return 0


def plan() -> dict:
    d = json.loads(LIST_FILE.read_text())
    gb = d["bytes"] / 1e9
    return dict(files=d["videos"], persons=d["persons"], gigabytes=round(gb, 2),
                draw_files=sum(r["role"] == "draw" for r in d["rows"]),
                pool_files=sum(r["role"] == "pool" for r in d["rows"]),
                r2_usd_per_month=round(gb * R2_USD_PER_GB_MONTH, 2), compute_usd=0.0,
                licence="FSboard, CC BY 4.0 (Copyright 2025 Google)",
                list_sha256=hashlib.sha256(LIST_FILE.read_bytes()).hexdigest())


def cmd_plan(args) -> int:
    p = plan()
    print(json.dumps(p))
    print(f"ASK: download {p['files']} FSboard videos ({p['gigabytes']} GB; {p['draw_files']} drawn + "
          f"{p['pool_files']} replacement pool, 30 validation/test signers) from Kaggle googleai/fsboard to private R2 "
          f"for the avatar-v2 adoption test; licence {p['licence']}; cost $0 compute (home Mac), about "
          f"${p['r2_usd_per_month']}/month R2 storage; list {p['list_sha256'][:12]}.")
    return 0


def check_approval(path: Path = APPROVAL_FILE, listing: Path = LIST_FILE) -> dict:
    """The owner's approval record, refused unless complete and made for exactly this list."""
    if not path.exists():
        raise SystemExit("ALERT the fetch is a new download: it needs the owner's yes, recorded in "
                         f"{path.name} (owner_words, utc, where, list_sha256)")
    rec = json.loads(path.read_text())
    if not all(rec.get(k) for k in ("owner_words", "utc", "where", "list_sha256")):
        raise SystemExit("ALERT the approval record is incomplete")
    if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d(:\d\d)?Z", rec["utc"]):
        raise SystemExit("ALERT the approval's utc must be an ISO time ending in Z")
    if rec["list_sha256"] != hashlib.sha256(listing.read_bytes()).hexdigest():
        raise SystemExit("ALERT the approval was given for another list")
    return rec


def cmd_fetch(args) -> int:
    approval = check_approval()
    import fingerspelling_l1 as L1
    from fingerspelling_landmarks_v3 import extract
    store = L1.r2_store()
    listing = json.loads(LIST_FILE.read_text())
    rows = listing["rows"]
    work = Path(args.work_dir)
    lock = threading.Lock()
    done, failed = {}, []

    def one(r):
        key_v, key_h = VIDEO_PREFIX + r["name"], HOLISTIC_PREFIX + r["name"][:-4] + ".npz"
        dl = work / "dl" / r["name"][:-4]
        dl.mkdir(parents=True, exist_ok=True)
        remote = f"{STUDY}/video_clips/{STUDY}-{r['split']}/{r['name']}"
        got = dl / remote
        for attempt in range(4):
            run = subprocess.run([str(KAGGLE), "datasets", "download", "googleai/fsboard", "-f", remote, "-p", str(dl),
                                  "--force"], capture_output=True, text=True, timeout=1800)
            if run.returncode:
                log(f"{r['name']}: kaggle exit {run.returncode}: {run.stderr.strip()[-300:]}")
            for z in list(dl.rglob(r["name"] + ".zip")):               # the CLI may wrap a large file in a zip
                shutil.unpack_archive(str(z), str(z.parent))
                z.unlink()
            candidates = [got, dl / r["name"]]                         # nested path, or flattened by the CLI
            got_here = next((c for c in candidates if c.exists()), got)
            if got_here.exists() and got_here.stat().st_size == r["bytes"] and \
                    hashlib.md5(got_here.read_bytes()).hexdigest() == r["md5"]:
                break
            time.sleep(5 * (attempt + 1))
        else:
            with lock:
                failed.append(r["name"])
            log(f"ALERT {r['name']}: download failed or does not match the metadata (replaced from the pool at the "
                "draw step of the test)")
            shutil.rmtree(dl, ignore_errors=True)
            return
        L1.put_or_fail(store, key_v, got_here.read_bytes())
        out = extract([got_here], dl / "hol", workers=1, rotation="auto")[0]
        L1.put_or_fail(store, key_h, out.read_bytes())
        with lock:
            done[r["name"]] = dict(video_sha256=hashlib.sha256(got_here.read_bytes()).hexdigest(),
                                   holistic_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
            if len(done) % 25 == 0:
                log(f"stored {len(done)} of {len(rows)}")
        shutil.rmtree(dl, ignore_errors=True)

    todo = []
    for r in rows:
        if store.exists(HOLISTIC_PREFIX + r["name"][:-4] + ".npz"):
            done[r["name"]] = dict(already_stored=True)
        else:
            todo.append(r)
    log(f"{len(done)} already stored; fetching {len(todo)}")
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        list(pool.map(one, todo))
    if failed or len(done) != len(rows):
        log(f"incomplete: {len(done)} stored, {len(failed)} failed of {len(rows)}; no manifest; rerun to resume "
            f"(failed: {sorted(failed)[:5]}...)")
        return 1
    manifest = dict(listing=dict(sha256=hashlib.sha256(LIST_FILE.read_bytes()).hexdigest(), videos=len(rows)),
                    approval=approval, attribution=ATTRIBUTION, files=done,
                    extractor="fingerspelling_landmarks_v3 (legacy Holistic, clean, rotation auto, native timing)",
                    status="unread: reserved for the declared avatar-v2 adoption test",
                    written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    L1.put_or_fail(store, PREFIX + "MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True).encode())
    log("complete")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("draw").set_defaults(func=cmd_draw)
    sub.add_parser("plan").set_defaults(func=cmd_plan)
    c = sub.add_parser("fetch")
    c.add_argument("--work-dir", required=True)
    c.add_argument("--threads", type=int, default=3)
    c.set_defaults(func=cmd_fetch)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
