"""FSboard hold-out persons for a later declared hand-transfer test: fetch, store, extract. NEVER read by any reader.

    fsboard_holdout.py list  --metadata-dir DIR                      (-> reports/fsboard_holdout_v1_list.json)
    fsboard_holdout.py fetch --metadata-dir DIR --work-dir DIR [--threads 3]

Persons: FSboard train-split signers not mapped to the 2023 competition data, never used: e2ca (daun_v3, 775
fingerspelling clips; CORRECTION: very likely competition participant 92, excluded from training as unmapped and never
read) and fa10 (dmk_v3, 952; absent from the competition data). FSboard is Copyright 2025 Google, CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/; attribution: FSboard, Georg et al., arXiv 2407.15806). Stored only in the
private prefix below; nothing is published.

Each video is downloaded alone from the Kaggle dataset googleai/fsboard (the kaggle CLI in the project venv; the owner's
token is never read here), checked against the metadata's size and MD5, written once to R2, extracted with the clean
v3 extractor (legacy Holistic, rotation auto, native timing) and the extraction written once; the local copy is
deleted. Resumable; a MANIFEST.json is written only when every listed video is stored and extracted.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

PERSONS = {"e2ca": "daun_v3", "fa10": "dmk_v3"}
PREFIX = "acquisition/2026-10-17-v1/fsboard-holdout-v1/"
VIDEO_PREFIX = PREFIX + "video/"
HOLISTIC_PREFIX = PREFIX + "holistic-v3/"
LIST_FILE = ROOT / "reports" / "fsboard_holdout_v1_list.json"
KAGGLE = Path.home() / ".venvs" / "sign-translator" / "bin" / "kaggle"
ATTRIBUTION = ("FSboard (Georg et al., arXiv 2407.15806), Copyright 2025 Google, licensed under CC BY 4.0 "
               "(https://creativecommons.org/licenses/by/4.0/); videos stored privately, landmarks extracted by us.")


def log(*parts):
    print(time.strftime("%H:%M:%S", time.gmtime()), *parts, flush=True)


def cmd_list(args) -> int:
    rows = []
    for signer, study in sorted(PERSONS.items()):
        meta = json.loads((Path(args.metadata_dir) / f"{study}__{study}-train.json").read_text())
        for e in meta:
            if e["signerId"] == signer and e.get("signingType") == "fs":
                rows.append(dict(signer=signer, study=study, name=e["clipFilename"], bytes=e["clipFileSize"],
                                 md5=e["clipFileMd5"], phrase_sha256=hashlib.sha256(e["phrase"].encode()).hexdigest()))
    out = dict(persons=PERSONS, videos=len(rows), bytes=sum(r["bytes"] for r in rows), attribution=ATTRIBUTION,
               status="hold-out for a declared hand-transfer test: never read by any reader before that test", rows=rows)
    LIST_FILE.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}))
    return 0


def cmd_fetch(args) -> int:
    import fingerspelling_l1 as L1
    from fingerspelling_landmarks_v3 import extract
    store = L1.r2_store()
    rows = json.loads(LIST_FILE.read_text())["rows"]
    work = Path(args.work_dir)
    lock = threading.Lock()
    done = {}

    def one(r):
        key_v, key_h = VIDEO_PREFIX + r["name"], HOLISTIC_PREFIX + r["name"][:-4] + ".npz"
        dl = work / "dl" / r["name"][:-4]
        dl.mkdir(parents=True, exist_ok=True)
        got = dl / r["study"] / "video_clips" / f"{r['study']}-train" / r["name"]
        for attempt in range(4):
            subprocess.run([str(KAGGLE), "datasets", "download", "googleai/fsboard", "-f",
                            f"{r['study']}/video_clips/{r['study']}-train/{r['name']}", "-p", str(dl), "--force"],
                           capture_output=True, text=True, timeout=1800)
            if got.exists() and got.stat().st_size == r["bytes"] and hashlib.md5(got.read_bytes()).hexdigest() == r["md5"]:
                break
            time.sleep(5 * (attempt + 1))
        else:
            log(f"ALERT {r['name']}: download failed or does not match the metadata; rerun to resume")
            return
        L1.put_or_fail(store, key_v, got.read_bytes())
        out = extract([got], dl / "hol", workers=1, rotation="auto")[0]
        L1.put_or_fail(store, key_h, out.read_bytes())
        with lock:
            done[r["name"]] = dict(video_sha256=hashlib.sha256(got.read_bytes()).hexdigest(),
                                   holistic_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
            if len(done) % 25 == 0:
                log(f"stored {len(done)} of {len(rows)}")
        import shutil
        shutil.rmtree(dl, ignore_errors=True)

    todo = []
    for r in rows:
        try:
            store.get(HOLISTIC_PREFIX + r["name"][:-4] + ".npz", attempts=1)
            done[r["name"]] = dict(already_stored=True)
        except Exception:
            todo.append(r)
    log(f"{len(done)} already stored; fetching {len(todo)}")
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        list(pool.map(one, todo))
    if len(done) != len(rows):
        log(f"incomplete: {len(done)} of {len(rows)}; no manifest; rerun to resume")
        return 1
    manifest = dict(persons=PERSONS, videos=len(rows), attribution=ATTRIBUTION, extractor="fingerspelling_landmarks_v3 "
                    "(legacy Holistic, clean, rotation auto, native timing)", list_sha256=hashlib.sha256(
                        LIST_FILE.read_bytes()).hexdigest(), files=done, status="unread: reserved for a declared test",
                    written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    L1.put_or_fail(store, PREFIX + "MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True).encode())
    log("complete")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("list")
    c.add_argument("--metadata-dir", required=True)
    c.set_defaults(func=cmd_list)
    c = sub.add_parser("fetch")
    c.add_argument("--work-dir", required=True)
    c.add_argument("--threads", type=int, default=3)
    c.set_defaults(func=cmd_fetch)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
