"""Route A data for instrument L1 v2: the 2023 Kaggle "Google - ASL Fingerspelling Recognition" landmarks (correct layout).

    asl_fingerspelling_2023.py meta    --meta-dir DIR                         raw CSV/JSON metadata -> private R2 (write-once)
    asl_fingerspelling_2023.py convert --files FILES.csv --meta-dir DIR --work-dir DIR [--limit N] [--upload-raw]
    asl_fingerspelling_2023.py identity --comp-cache-dir DIR --fsboard-cache-dir DIR --out FILE   (landmark identity)
    asl_fingerspelling_2023.py overlap --work-dir DIR --fsboard-metadata daun_v3-*.json dmk_v3-train.json --out FILE

**Source and terms.** Kaggle competition ``asl-fingerspelling`` (Google, 2023): ``train_landmarks/*.parquet`` (68 files,
67,208 sequences) and ``supplemental_landmarks/*.parquet`` (53 files, 52,958 sequences), ``train.csv`` and
``supplemental_metadata.csv`` (path, file_id, sequence_id, participant_id, phrase), ``character_to_prediction_index.json``.
The owner accepted the competition rules; the competition data is CC BY 4.0, and the rules forbid redistributing the raw
data to non-participants: everything stays in the private prefix :data:`PREFIX`, nothing is published, Google is
attributed (:data:`ATTRIBUTION`).

**Layout.** One column per landmark coordinate (``x_right_hand_0`` ...): the true layout (checked by the coordinator on
one file, and here on every file with ``fsboard.require_true_layout``, which refuses FSboard's shifted release).

**Cache** (``convert``): FSboard's cache layout (``fsboard.pack_clips``): pose cut to 25 points (v2 reads 0-8), both
hands; study ``aslfs2023``, split ``train`` for both folders (the source folder is kept in the shard name and index);
signer = ``participant_id``. The data has no image size or timestamps: frames are taken at a nominal 30 fps and a 9:16
portrait 1080x1920 canvas (FSboard's capture: all its sizes are 9:16; v2's features depend only on the aspect ratio).
``overlap`` checks the canvas on identical recordings (FSboard's released joints 0-6 against these).

**Raw mirror.** ``--upload-raw`` also writes each raw parquet to R2. Over the home uplink (~1.6 MB/s) the 190 GB take
about 33 h, so it is off by default (see the v2 diagnosis report).

**Overlap with FSboard** (``overlap``): which competition participants are FSboard train, validation or test signers.
Evidence: identical phrase and a frame count that agrees with the FSboard annotation span, from FSboard's **metadata
JSON** files only (no landmark file of validation or test is opened). Participants mapped to FSboard validation or test
signers are excluded from v2 training.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from signtranslator.data_engineering import fsboard as FSB  # noqa: E402

PREFIX = "acquisition/2026-10-17-v1/asl-fingerspelling-2023-v1"
STUDY = "aslfs2023"
COMPETITION = "asl-fingerspelling"
KAGGLE = Path.home() / ".venvs" / "sign-translator" / "bin" / "kaggle"
NOMINAL = dict(fps=30.0, width=1080, height=1920)
ATTRIBUTION = ("Google - American Sign Language Fingerspelling Recognition (Kaggle competition asl-fingerspelling, 2023), "
               "Google, competition data licensed under CC BY 4.0; raw data not redistributed (competition rules); "
               "repacked privately.")
META_FILES = ("train.csv", "supplemental_metadata.csv", "character_to_prediction_index.json")


def store():
    from signtranslator.data.text_motion_dataset import R2Store
    return R2Store(os.environ)


def landmark_columns(part: str, points: int) -> list[str]:
    return [f"{a}_{part}_{i}" for i in range(points) for a in "xyz"]


def table_to_clips(table, meta: dict, source: str) -> list[FSB.Clip]:
    """One Clip per sequence of a parquet table (columns ``frame``, ``sequence_id`` and the landmark columns)."""
    seq = table.column("sequence_id").to_numpy()
    frame = table.column("frame").to_numpy()

    def block(part, points, keep):
        cols = landmark_columns(part, points)
        arr = np.stack([table.column(c).to_numpy(zero_copy_only=False).astype(np.float32) for c in cols], axis=1)
        return arr.reshape(len(arr), points, 3)[:, :keep]

    pose, left, right = block("pose", 33, FSB.POSE_POINTS), block("left_hand", 21, 21), block("right_hand", 21, 21)
    for a, what in ((pose, "pose"), (left, "left hand"), (right, "right hand")):
        FSB.require_true_layout(a, f"{source} {what}")
    order = np.lexsort((frame, seq))
    seq, frame, pose, left, right = seq[order], frame[order], pose[order], left[order], right[order]
    bounds = np.flatnonzero(np.diff(seq)) + 1
    clips = []
    for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, len(seq)]):
        sid = int(seq[lo])
        m = meta.get(sid)
        if m is None:
            continue
        for a in (left, right):                       # a hand is wholly detected or wholly missing in a frame
            part = a[lo:hi]
            part[~np.isfinite(part).all(axis=(1, 2))] = np.nan
        clips.append(FSB.Clip(video_name=f"{STUDY}:{sid}", signer_id=str(m["participant_id"]), prompt=m["phrase"],
                              fps=NOMINAL["fps"], width=NOMINAL["width"], height=NOMINAL["height"], study=STUDY,
                              split="train", pose=pose[lo:hi], left=left[lo:hi], right=right[lo:hi],
                              timestamps=(frame[lo:hi].astype(np.int64) * 1_000_000 // 30)))
    return clips


def read_meta(meta_dir: Path) -> dict:
    out = {}
    for name in ("train.csv", "supplemental_metadata.csv"):
        with open(Path(meta_dir) / name, newline="") as f:
            for r in csv.DictReader(f):
                out[int(r["sequence_id"])] = dict(path=r["path"], participant_id=int(r["participant_id"]),
                                                  phrase=r["phrase"], file_id=int(r["file_id"]))
    return out


def cmd_meta(args) -> int:
    s = store()
    for n in META_FILES:
        print(n, FSB.put_once(s, f"{PREFIX}/{n}", (Path(args.meta_dir) / n).read_bytes()))
    return 0


def download(path: str, size: int, tmp: Path) -> Path:
    """Download one competition file (Kaggle zips single files), unzip, check its size against the listing."""
    tmp.mkdir(parents=True, exist_ok=True)
    target = tmp / Path(path).name
    for attempt in range(4):
        for p in tmp.rglob("*"):
            if p.is_file():
                p.unlink()
        subprocess.run([str(KAGGLE), "competitions", "download", COMPETITION, "-f", path, "-p", str(tmp)],
                       capture_output=True, text=True, timeout=3600)
        got = [p for p in tmp.rglob("*") if p.is_file()]
        for g in got:
            if g.suffix == ".zip":
                with zipfile.ZipFile(g) as z:
                    z.extractall(tmp)
                g.unlink()
        found = [p for p in tmp.rglob(Path(path).name) if p.is_file()]
        if found and found[0].stat().st_size == size:
            if found[0] != target:
                found[0].rename(target)
            return target
        time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"{path}: download failed or size differs from the listing")


def cmd_convert(args) -> int:
    import pyarrow.parquet as pq
    listing = [l.split(",") for l in Path(args.files).read_text().splitlines() if l.endswith(".parquet") or ".parquet," in l]
    files = sorted((r[0], int(r[1])) for r in listing if r[0].endswith(".parquet"))
    meta = read_meta(Path(args.meta_dir))
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    done_log = work / "converted.jsonl"
    done = {json.loads(l)["path"] for l in done_log.read_text().splitlines()} if done_log.exists() else set()
    s = store()
    n_total = len(files)
    for k, (path, size) in enumerate(files[: args.limit] if args.limit else files):
        if path in done:
            continue
        local = download(path, size, work / "tmp")
        raw_sha = hashlib.sha256(local.read_bytes()).hexdigest()
        cols = ["sequence_id", "frame"] + landmark_columns("pose", 33) + landmark_columns("left_hand", 21) + \
            landmark_columns("right_hand", 21)
        table = pq.read_table(local, columns=cols)
        clips = table_to_clips(table, meta, path)
        del table
        name = f"{STUDY}-train.arrow-{k:05d}-of-{n_total:05d}"
        payload = FSB.pack_clips(clips, name, raw_sha)
        status = FSB.put_once(s, f"{PREFIX}/cache-v1/{STUDY}/train/{name}.npz", payload)
        raw_status = None
        if args.upload_raw:
            raw_status = FSB.put_once(s, f"{PREFIX}/{path}", local.read_bytes())
        if "exists_different" in (status, raw_status):
            raise SystemExit(f"ALERT {path}: stored object differs")
        row = dict(path=path, bytes=size, sha256=raw_sha, cache=name, clips=len(clips),
                   frames=int(sum(c.frames for c in clips)), cache_bytes=len(payload), cache_status=status,
                   raw_status=raw_status, layout="true (refusal check passed)")
        local.unlink()
        (work / "index").mkdir(exist_ok=True)
        (work / "index" / f"{name}.json").write_text(json.dumps(FSB.read_index(payload)))
        with open(done_log, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    print("convert done", flush=True)
    return 0


# ---- overlap with FSboard -------------------------------------------------------------------------------------------

def norm_phrase(p: str) -> str:
    return " ".join(str(p).lower().split())


FSB_RATES = (30.0, 29.97, 23.976)


def fsboard_records(metadata_files) -> list[dict]:
    """FSboard recordings from its **metadata JSON** files only (no landmark file of any split is opened): phrase,
    signer key, split (train -> train/dev by L1's hash; validation; test) and duration."""
    out = []
    for path in metadata_files:
        name = Path(path).name                         # e.g. daun_v3-validation.json
        study, split = name[:-len(".json")].split("-")
        for e in json.loads(Path(path).read_text()):
            key = FSB.signer_key(study, e["signerId"])
            used = FSB.assign_split("train", key) if split == "train" else split
            out.append(dict(prompt=e["phrase"], signer_key=key, split_used=used, clip=e["clipFilename"],
                            seconds=float(e["annotationEndTimeS"]) - float(e["annotationStartTimeS"])))
    return out


def frames_agree(frames: int, seconds: float, tol: float = 0.03) -> bool:
    """A competition sequence's frame count matches an FSboard annotation span at one of FSboard's frame rates."""
    return any(abs(frames - (seconds * r + 1)) <= max(3., tol * frames) for r in FSB_RATES)


def match_recordings(comp: list[dict], fsb: list[dict]) -> list[tuple[int, int]]:
    """(competition index, FSboard index): the same normalised phrase and a frame count that agrees with the FSboard
    span's duration (each FSboard recording used once, the closest duration first)."""
    by_phrase = collections.defaultdict(list)
    for j, r in enumerate(fsb):
        by_phrase[norm_phrase(r["prompt"])].append(j)
    used, out = set(), []
    for i, c in enumerate(comp):
        cands = [j for j in by_phrase.get(norm_phrase(c["prompt"]), [])
                 if j not in used and frames_agree(c["frames"], fsb[j]["seconds"])]
        if cands:
            j = min(cands, key=lambda j: min(abs(c["frames"] - fsb[j]["seconds"] * r) for r in FSB_RATES))
            used.add(j)
            out.append((i, j))
    return out


def phrase_only_hits(comp: list[dict], fsb: list[dict]) -> collections.Counter:
    """Per FSboard split: competition sequences whose phrase occurs there at all (a looser, upper-bound view)."""
    split_of = collections.defaultdict(set)
    for r in fsb:
        split_of[norm_phrase(r["prompt"])].add(r["split_used"])
    out = collections.Counter()
    for c in comp:
        for sp in split_of.get(norm_phrase(c["prompt"]), ()):
            out[sp] += 1
    return out


def cmd_overlap(args) -> int:
    work = Path(args.work_dir)
    comp = []
    for p in sorted((work / "index").glob("*.json")):
        comp += json.loads(p.read_text())["clips"]
    fsb = fsboard_records(args.fsboard_metadata)
    pairs = match_recordings(comp, fsb)
    hits = collections.defaultdict(collections.Counter)
    for i, j in pairs:
        hits[comp[i]["signer_id"]][(fsb[j]["signer_key"], fsb[j]["split_used"])] += 1
    seqs_by_pid = collections.Counter(c["signer_id"] for c in comp)
    verdict, excluded = {}, {}
    for pid in sorted(seqs_by_pid):
        h = hits.get(pid)
        if not h:
            verdict[pid] = dict(fsboard="unmatched", split="unmatched", matched=0, sequences=seqs_by_pid[pid])
            continue
        (key, split), n = h.most_common(1)[0]
        verdict[pid] = dict(fsboard=key, split=split, matched=n, matched_all=sum(h.values()),
                            consistent=n / sum(h.values()), other_signers=len(h) - 1, sequences=seqs_by_pid[pid])
        if any(sp in ("validation", "test") for (_, sp) in h):
            excluded[pid] = sorted({sp for (_, sp) in h})
    per_split = collections.Counter(v["split"] for v in verdict.values())
    fsb_signers = collections.defaultdict(set)
    for r in fsb:
        fsb_signers[r["split_used"]].add(r["signer_key"])
    mapped = collections.defaultdict(set)
    for v in verdict.values():
        if v["split"] != "unmatched":
            mapped[v["split"]].add(v["fsboard"])
    report = dict(
        competition_sequences=len(comp), competition_participants=len(seqs_by_pid),
        fsboard_recordings=len(fsb), fsboard_signers={k: len(v) for k, v in sorted(fsb_signers.items())},
        fsboard_signers_found_in_competition={k: len(v) for k, v in sorted(mapped.items())},
        matched_pairs=len(pairs),
        matched_pairs_by_fsboard_split=dict(collections.Counter(fsb[j]["split_used"] for _, j in pairs)),
        participants_by_fsboard_split=dict(per_split),
        sequences_by_fsboard_split={sp: int(sum(v["sequences"] for v in verdict.values() if v["split"] == sp))
                                    for sp in per_split},
        phrase_only_sequence_hits_by_split=dict(phrase_only_hits(comp, fsb)),
        participants_with_mixed_signers=sum(1 for v in verdict.values() if v.get("other_signers")),
        excluded_participants=sorted(excluded, key=int), excluded_sequences=int(sum(seqs_by_pid[p] for p in excluded)),
        participants=verdict,
        method=("FSboard side: metadata JSON files only (phrase, signer, annotation span), no landmark of any split; "
                "competition side: converted cache indexes. A pair = same lower-cased, whitespace-normalised phrase "
                "and a frame count within max(3, 3%) of span x {30, 29.97, 23.976} fps + 1."),
        attribution=[ATTRIBUTION, FSB.ATTRIBUTION])
    Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "participants"}, indent=1, default=str))
    return 0


# ---- identity by landmarks (the method that works) ------------------------------------------------------------------
#
# Phrase + span matching from metadata is ambiguous: FSboard reuses phrases across signers (on 29,957 sequences every
# participant "matched" dozens of signers, the top signer holding only ~4% of matches). Identity therefore comes from the
# landmarks themselves: a competition sequence and an FSboard *train/dev* recording are the same recording when they share
# the phrase AND near-identical hand landmarks (wrist, thumb tip and index MCP x/y, which survive FSboard's release defect,
# quantised at 0.01 on two half-shifted grids; the two releases differ slightly, so exact values never coincide).
# Validation and test landmarks are never opened: a participant who maps to no FSboard train/dev signer is excluded.

ID_Q = 0.01
ID_JOINTS = (0, 4, 5)
MIN_FRAME_HITS = 3


def phrase_hash(prompt: str) -> np.uint64:
    return np.uint64(int(hashlib.md5(norm_phrase(prompt).encode()).hexdigest()[:15], 16))


def frame_keys(hand: np.ndarray, ph: np.uint64, shift: float) -> np.ndarray:
    """Per detected frame, a hash of (phrase, quantised x/y of joints 0, 4, 5)."""
    h = np.asarray(hand, dtype=np.float32)[:, list(ID_JOINTS), :2].reshape(len(hand), -1)
    ok = np.isfinite(h).all(1)
    v = np.floor(h[ok] / ID_Q + shift).astype(np.int64)
    out = np.full(len(v), ph, dtype=np.uint64)
    for c in range(v.shape[1]):
        out = (out * np.uint64(1099511628211)) ^ (v[:, c].astype(np.uint64) + np.uint64(7919 * (c + 1)))
    return out


class FsboardIndex:
    """Frame keys of every FSboard train-file recording (released layout, joints recovered); train cache files only."""

    def __init__(self, cache_files):
        keys = {0.: [], .5: []}
        owners = {0.: [], .5: []}
        self.recordings = []
        for p in cache_files:
            if FSB.parse_shard_name(Path(p).name[:-len(".npz")])["split"] != "train":
                raise SystemExit("ALERT the identity index reads FSboard train cache files only")
            shard = FSB.CachedShard.from_bytes(Path(p).read_bytes())
            for i in range(len(shard)):
                rec, _, left, right = shard.clip(i)
                rid = len(self.recordings)
                self.recordings.append(dict(signer_id=rec["signer_id"], study=rec["study"],
                                            split=FSB.assign_split("train", FSB.record_key(rec))))
                ph = phrase_hash(rec["prompt"])
                for hand in (left, right):
                    if np.isfinite(hand[:, 0, 0]).any():
                        rec7 = FSB.recover_released(hand, 7)
                        for sft in keys:
                            k = frame_keys(rec7, ph, sft)
                            keys[sft].append(k)
                            owners[sft].append(np.full(len(k), rid, dtype=np.int32))
        self.keys, self.owners = {}, {}
        for sft in keys:
            k, o = np.concatenate(keys[sft]), np.concatenate(owners[sft])
            order = np.argsort(k)
            self.keys[sft], self.owners[sft] = k[order], o[order]

    def best(self, prompt: str, left: np.ndarray, right: np.ndarray):
        """(recording id, frame hits) of the FSboard recording sharing most frame keys, or None."""
        ph = phrase_hash(prompt)
        got = collections.Counter()
        for hand in (left, right):
            for sft in self.keys:
                k = frame_keys(hand[:, :7], ph, sft)
                if not len(k):
                    continue
                j = np.clip(np.searchsorted(self.keys[sft], k), 0, len(self.keys[sft]) - 1)
                hit = self.keys[sft][j] == k
                got.update(self.owners[sft][j[hit]].tolist())
        if not got:
            return None
        rid, n = got.most_common(1)[0]
        return (rid, n) if n >= MIN_FRAME_HITS else None


def identity_verdict(votes: collections.Counter, sequences: int, min_votes: int = 10, min_ratio: float = 5.) -> dict:
    """``votes``: matched sequences per FSboard signer id (a person). A participant is one FSboard signer when that
    signer holds >= ``min_votes`` matched sequences and at least ``min_ratio`` x the runner-up; otherwise ``unmapped``
    (excluded from v2 training, conservatively)."""
    top = votes.most_common(2)
    if not top:
        return dict(status="unmapped", sequences=sequences, matched=0)
    sid, n = top[0]
    runner = top[1][1] if len(top) > 1 else 0
    ok = n >= min_votes and n >= min_ratio * max(runner, 1e-9)
    return dict(status="mapped" if ok else "unmapped", signer_id=sid, matched=n,
                runner_up=runner, signers_voted=len(votes), sequences=sequences)


def cmd_identity(args) -> int:
    fsb = FsboardIndex(sorted(Path(args.fsboard_cache_dir).glob("*.npz")))
    votes = collections.defaultdict(collections.Counter)
    splits = collections.defaultdict(collections.Counter)
    seqs = collections.Counter()
    for p in sorted(Path(args.comp_cache_dir).glob("*.npz")):
        shard = FSB.CachedShard.from_bytes(p.read_bytes())
        for i in range(len(shard)):
            rec, _, left, right = shard.clip(i)
            pid = rec["signer_id"]
            seqs[pid] += 1
            hit = fsb.best(rec["prompt"], left, right)
            if hit is not None:
                r = fsb.recordings[hit[0]]
                votes[pid][r["signer_id"]] += 1               # by person: FSboard ids are global across studies
                splits[pid][(r["study"], r["split"])] += 1
        print(p.name, flush=True)
    verdict = {pid: identity_verdict(votes.get(pid, collections.Counter()), seqs[pid]) for pid in sorted(seqs, key=int)}
    for pid, v in verdict.items():
        v["fsboard_study_splits"] = {f"{a}/{b}": n for (a, b), n in splits[pid].items()}
    if args.fsboard_metadata:
        # For participants with no landmark identity: where do their phrases occur in FSboard (metadata only)? Daun
        # phrases (URLs, addresses, numbers, names) are near-unique, so a participant whose phrases sit almost all in
        # one validation/test signer's metadata is that signer (evidence for the in-domain test, never for training).
        recs = fsboard_records(args.fsboard_metadata)
        where = collections.defaultdict(collections.Counter)
        for r in recs:
            where[norm_phrase(r["prompt"])][(r["signer_key"].split(":", 1)[1], r["split_used"])] += 1
        prompts = collections.defaultdict(list)
        for p in sorted(Path(args.comp_cache_dir).glob("*.npz")):
            for r in FSB.read_index(p.read_bytes())["clips"]:
                prompts[r["signer_id"]].append(r["prompt"])
        for pid, v in verdict.items():
            if v["status"] == "mapped":
                continue
            share = collections.Counter()
            for ph in prompts[pid]:
                hits = where.get(norm_phrase(ph))
                if hits and len(hits) == 1:                   # a phrase signed by exactly one FSboard signer
                    share[next(iter(hits))] += 1
            top = share.most_common(2)
            v["unique_phrase_evidence"] = dict(
                phrases=len(prompts[pid]), unique_phrase_hits=int(sum(share.values())),
                top=None if not top else dict(signer_id=top[0][0][0], split=top[0][0][1], hits=top[0][1]),
                runner_up=top[1][1] if len(top) > 1 else 0)
    mapped = {p: v for p, v in verdict.items() if v["status"] == "mapped"}
    excluded = sorted((p for p, v in verdict.items() if v["status"] != "mapped"), key=int)
    for v in mapped.values():                         # FSboard train files hold train and (hashed) dev keys only
        v["fsboard_split"] = "train/dev"
    by_split = collections.Counter(v["fsboard_split"] for v in mapped.values())
    report = dict(
        competition_sequences=int(sum(seqs.values())), competition_participants=len(seqs),
        fsboard_recordings_indexed=len(fsb.recordings),
        participants_mapped=len(mapped), participants_unmapped=len(excluded),
        mapped_participants_by_fsboard_split=dict(by_split),
        sequences_by_fsboard_split={sp: int(sum(v["sequences"] for v in mapped.values() if v["fsboard_split"] == sp))
                                    for sp in by_split},
        distinct_fsboard_signers_mapped=len({v["signer_id"] for v in mapped.values()}),
        fsboard_signers_with_two_participants=sorted(s for s, n in collections.Counter(
            v["signer_id"] for v in mapped.values()).items() if n > 1),
        excluded_participants=excluded, excluded_sequences=int(sum(seqs[p] for p in excluded)),
        participants=verdict,
        method=("phrase + hand landmarks (joints 0, 4, 5 x/y quantised at 0.01, two shifted grids) against every FSboard "
                "train-file recording; a participant is mapped when one FSboard signer holds >= 10 matched sequences and "
                ">= 5x the runner-up. FSboard validation/test landmarks are never opened: every unmapped participant is "
                "excluded from v2 training (it may be a validation/test signer or a signer outside FSboard)."),
        attribution=[ATTRIBUTION, FSB.ATTRIBUTION])
    Path(args.out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "participants"}, indent=1))
    return 0


def exclusion_list(report: dict) -> list[str]:
    """Signer keys (``aslfs2023:<participant_id>``) that v2 training must drop: every participant not mapped to an
    FSboard train/dev signer (``identity`` report)."""
    return [FSB.signer_key(STUDY, p) for p in report["excluded_participants"]]


TEST_SALT = "aslfs2023-test-v1:"
TEST_FRACTION = 0.10
PARITY_PERSONS = ("fsboard:0ba8",)      # the 281 dev-signer videos (extractor check, G0) must stay unseen


def route_a_split(identity: dict, index_dir: Path, fsboard_metadata) -> dict:
    """The Route A training files and counts: person map (participant -> FSboard id), excluded signers (unmapped and
    the parity person), excluded prompts (FSboard validation/test-only phrases, as MD5 hashes), and per-split counts
    under the same rules ``fingerspelling_l1.Corpus`` applies (dev: L1's hash on the person; test: TEST_SALT)."""
    signer_map, excluded = {}, set(PARITY_PERSONS)
    for pid, v in identity["participants"].items():
        key = FSB.signer_key(STUDY, pid)
        if v["status"] == "mapped":
            signer_map[key] = f"fsboard:{v['signer_id']}"
        else:
            excluded.add(key)
    heldout_phrases, heldout_persons = set(), set()
    for r in fsboard_records(fsboard_metadata):
        if r["split_used"] in ("validation", "test"):
            heldout_phrases.add(FSB.prompt_hash(r["prompt"]))
            heldout_persons.add("fsboard:" + r["signer_key"].split(":", 1)[1])
    clash = sorted(set(signer_map.values()) & heldout_persons)
    if clash:
        raise SystemExit(f"ALERT participants map to FSboard validation/test persons: {clash}")
    counts = collections.defaultdict(lambda: dict(sequences=0, persons=set()))
    for p in sorted(Path(index_dir).glob("*.json")):
        for r in json.loads(p.read_text())["clips"]:
            key = FSB.signer_key(STUDY, r["signer_id"])
            who = signer_map.get(key, key)
            if key in excluded or who in excluded:
                split = "excluded_signer"
            elif FSB.prompt_hash(r["prompt"]) in heldout_phrases:
                split = "excluded_prompt"
            else:
                split = FSB.assign_split("train", who)
                if split != "test" and FSB.is_held_out(who, TEST_SALT, TEST_FRACTION):
                    split = "test"
            counts[split]["sequences"] += 1
            counts[split]["persons"].add(who)
    used = sorted(heldout_phrases)
    return dict(signer_map=signer_map, exclude_signers=sorted(excluded), exclude_prompt_hashes=used,
                heldout_persons=sorted(heldout_persons),
                counts={k: dict(sequences=v["sequences"], persons=len(v["persons"])) for k, v in sorted(counts.items())},
                test_salt=TEST_SALT, test_fraction=TEST_FRACTION, dev_salt=FSB.DEV_SALT, dev_fraction=FSB.DEV_FRACTION,
                parity_persons=list(PARITY_PERSONS))


def cmd_route_a(args) -> int:
    identity = json.loads(Path(args.identity).read_text())
    out = route_a_split(identity, Path(args.index_dir), args.fsboard_metadata)
    work = Path(args.out_dir)
    work.mkdir(parents=True, exist_ok=True)
    for name in ("signer_map", "exclude_signers", "exclude_prompt_hashes", "heldout_persons"):
        (work / f"{name}.json").write_text(json.dumps(out[name], indent=0, sort_keys=True))
    summary = {k: out[k] for k in ("counts", "test_salt", "test_fraction", "dev_salt", "dev_fraction", "parity_persons")}
    summary.update(exclude_signers=out["exclude_signers"], exclude_prompt_hashes=len(out["exclude_prompt_hashes"]),
                   heldout_persons=len(out["heldout_persons"]),
                   mapped_participants=len(out["signer_map"]), attribution=[ATTRIBUTION, FSB.ATTRIBUTION])
    (work / "route_a_summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True))
    if args.upload:
        s = store()
        for name in ("signer_map", "exclude_signers", "exclude_prompt_hashes", "heldout_persons", "route_a_summary"):
            print(name, FSB.put_once(s, f"{PREFIX}/v2-split-v1/{name}.json", (work / f"{name}.json").read_bytes()))
        print("identity", FSB.put_once(s, f"{PREFIX}/v2-split-v1/identity.json", Path(args.identity).read_bytes()))
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("meta")
    c.add_argument("--meta-dir", required=True)
    c.set_defaults(func=cmd_meta)
    c = sub.add_parser("convert")
    c.add_argument("--files", required=True)
    c.add_argument("--meta-dir", required=True)
    c.add_argument("--work-dir", required=True)
    c.add_argument("--limit", type=int)
    c.add_argument("--upload-raw", action="store_true")
    c.set_defaults(func=cmd_convert)
    c = sub.add_parser("identity")
    c.add_argument("--comp-cache-dir", required=True)
    c.add_argument("--fsboard-cache-dir", required=True, help="FSboard TRAIN cache files only")
    c.add_argument("--fsboard-metadata", nargs="*", help="FSboard metadata JSONs (unique-phrase evidence for unmapped)")
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_identity)
    c = sub.add_parser("route-a")
    c.add_argument("--identity", required=True)
    c.add_argument("--index-dir", required=True, help="converted cache index JSONs")
    c.add_argument("--fsboard-metadata", nargs="+", required=True)
    c.add_argument("--out-dir", required=True)
    c.add_argument("--upload", action="store_true")
    c.set_defaults(func=cmd_route_a)
    c = sub.add_parser("overlap")
    c.add_argument("--work-dir", required=True)
    c.add_argument("--fsboard-metadata", nargs="+", required=True, help="FSboard metadata/<study>-<split>.json files")
    c.add_argument("--out", required=True)
    c.set_defaults(func=cmd_overlap)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
