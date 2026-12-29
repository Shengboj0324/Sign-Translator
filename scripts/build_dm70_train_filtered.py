"""Build the only DailyMoth-70h prefix a training job may read: ``acquisition/2026-12-29-v1/dailymoth-train-filtered/``.

Reads the byte-exact full mirror (``acquisition/2026-12-29-v1/dailymoth-70h-full/raw/``: ``manifests.tar.gz``,
``unblurred_clips.tar.gz``, ``raw_videos.tar.gz``; this script is the one reader of the mirror besides evaluation code) and writes,
write-once:
- ``clips/<clip>.mp4``: the train-split clips whose episode and broadcast day are outside val/test (``signtranslator.data.dailymoth``:
  20,491 clips, 35.59 h expected);
- ``raw_videos/<episode>.mp4``: the raw videos of the same allowed episodes (218 of 496 expected);
- ``manifests/train_allowed.tsv`` (the kept rows of ``train.tsv``) and ``manifests/srt_allowed.tsv`` (``srt_data.tsv`` rows of kept
  episodes only);
- ``LICENCE.txt`` and ``MANIFEST.json`` **last**, only when the counts equal the expected ones and every stored name passes
  ``assert_training_safe`` again.

The frozen evaluation set (``data/dailymoth_eval_episodes.json``) must equal the episodes of the archive's own val/test manifests, or the
run stops. Nothing is unpacked to disk; member names are checked (no absolute paths, no ``..``).

    python scripts/build_dm70_train_filtered.py --store r2
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import tarfile
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.data import dailymoth as D  # noqa: E402

MIRROR = "acquisition/2026-12-29-v1/dailymoth-70h-full/raw"
OUT = D.FILTERED_PREFIX.rstrip("/")
EXPECTED_RAW_KEPT = 218
LICENCE = """DailyMoth-70h (Meta FAIR, SSVP-SLT; Rust et al., ACL 2024, arXiv 2402.09611). Licence: CC BY-NC 4.0
https://creativecommons.org/licenses/by-nc/4.0/legalcode - "DailyMoth-70h is released under a CC-BY-NC 4.0 license."
(github.com/facebookresearch/ssvp_slt). Attribution is required in any publication; changes: subset only (bytes unmodified).
This prefix holds only train-split clips and raw videos of episodes, and broadcast days, outside the 278 val/test episodes
(the project's fresh evaluation pool): signtranslator/data/dailymoth.py, data/dailymoth_eval_episodes.json.
"""


def open_object(store, key: str):
    if getattr(store, "s3", None) is not None and hasattr(store, "bucket"):
        return store.s3.get_object(Bucket=store.bucket, Key=key)["Body"]
    return (Path(store.root) / key).open("rb")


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


def read_manifests(store) -> dict:
    out = {}
    with open_object(store, f"{MIRROR}/manifests.tar.gz") as f, tarfile.open(fileobj=f, mode="r|gz") as t:
        for m in t:
            if m.isreg() and safe(m.name) in ("train.tsv", "val.tsv", "test.tsv", "srt_data.tsv"):
                out[safe(m.name)] = t.extractfile(m).read()
    missing = {"train.tsv", "val.tsv", "test.tsv", "srt_data.tsv"} - set(out)
    if missing:
        raise SystemExit(f"ALERT manifests archive lacks {sorted(missing)}")
    return out


def run(store, log=print, expected: dict | None = None, expected_raw: int | None = EXPECTED_RAW_KEPT) -> int:
    if store.exists(f"{OUT}/MANIFEST.json"):
        log(f"{OUT}/MANIFEST.json exists: nothing to do")
        return 0
    man = read_manifests(store)
    split = {s: D.parse_split(man[f"{s}.tsv"]) for s in ("train", "val", "test")}
    eval_eps = D.eval_episodes(split["val"], split["test"])
    if eval_eps != D.eval_set():
        raise SystemExit("ALERT the archive's val/test episodes differ from data/dailymoth_eval_episodes.json")
    kept, summary = D.training_clips(split["train"], split["val"], split["test"])
    if expected is None:
        D.check_expected(summary)
    elif any(summary[k] != v for k, v in expected.items()):
        raise SystemExit(f"ALERT counts {summary} differ from {expected}")
    allowed = {c.name for c in kept}
    D.assert_training_safe(sorted(allowed))
    objects = []
    started = time.monotonic()
    with open_object(store, f"{MIRROR}/unblurred_clips.tar.gz") as f, tarfile.open(fileobj=f, mode="r|gz") as t:
        for m in t:
            if not m.isreg():
                continue
            name = safe(m.name)
            if name not in allowed:
                continue                                          # evaluation-episode and val/test clips are never written
            D.assert_training_safe([name])
            objects.append(write_once(store, f"{OUT}/clips/{name}", t.extractfile(m).read()))
            if len(objects) % 2000 == 0:
                log(f"{len(objects)} clips written, {time.monotonic() - started:.0f} s", flush=True)
    stored_clips = {PurePosixPath(o["key"]).name for o in objects}
    if stored_clips != allowed:
        log(f"ALERT {len(allowed - stored_clips)} allowed clips missing from the archive; MANIFEST.json not written", flush=True)
        return 1
    raw_objects, refused = [], 0
    with open_object(store, f"{MIRROR}/raw_videos.tar.gz") as f, tarfile.open(fileobj=f, mode="r|gz") as t:
        for m in t:
            if not m.isreg():
                continue
            name = safe(m.name)
            ok, bad = D.raw_videos_for_training([m.name])
            if bad or not ok:
                refused += bool(bad)
                continue
            D.assert_training_safe([name])
            raw_objects.append(write_once(store, f"{OUT}/raw_videos/{name}", t.extractfile(m).read()))
    if expected_raw is not None and len(raw_objects) != expected_raw:
        log(f"ALERT {len(raw_objects)} raw videos kept, expected {expected_raw}; MANIFEST.json not written", flush=True)
        return 1
    kept_eps = {D.raw_episode_of(o["key"]) for o in raw_objects}
    train_rows = [line for line in man["train.tsv"].decode("utf-8").splitlines()
                  if line.strip() and line.split("\t")[0] in allowed]
    srt_rows = [line for line in man["srt_data.tsv"].decode("utf-8").splitlines()[1:]
                if line.strip() and line.split("\t")[0] in kept_eps]
    if any(D.blocked_episode(line.split("\t")[0]) for line in srt_rows):
        raise SystemExit("ALERT an evaluation episode reached srt_allowed.tsv")
    texts = [write_once(store, f"{OUT}/manifests/train_allowed.tsv", ("\n".join(train_rows) + "\n").encode()),
             write_once(store, f"{OUT}/manifests/srt_allowed.tsv", ("video_name\tstart\tend\tcaption\n" + "\n".join(srt_rows) + "\n").encode())]
    lic = write_once(store, f"{OUT}/LICENCE.txt", LICENCE.encode())
    manifest = dict(schema="dailymoth-train-filtered-1", prefix=OUT, source=MIRROR, licence="CC BY-NC 4.0", licence_key=lic["key"],
                    eval_episodes_sha256=D.EVAL_EPISODES_SHA256, summary=summary, raw_videos_kept=len(raw_objects),
                    raw_videos_refused=refused, note="training reads only this prefix; captions must also pass "
                    "dailymoth.caption_leak_check against the pinned evaluation sets before training",
                    generated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), manifests=texts,
                    objects=sorted(objects + raw_objects, key=lambda o: o["key"]))
    write_once(store, f"{OUT}/MANIFEST.json", json.dumps(manifest, indent=1, sort_keys=True).encode())
    log(f"DM70-FILTERED-DONE {len(objects)} clips, {len(raw_objects)} raw videos ({refused} evaluation raw videos refused); "
        f"MANIFEST.json last", flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--store", default="r2")
    a = p.parse_args(argv)
    from train_text_to_motion import make_store
    return run(make_store(a.store))


if __name__ == "__main__":
    raise SystemExit(main())
