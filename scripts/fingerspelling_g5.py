"""Gate G5 of instrument L1: the cross-domain set of real fingerspelled words from ASLLRP continuous signing.

    fingerspelling_g5.py build  --gloss-manifest F --utterances F --zip F --work-dir DIR [--workers 3] [--summary FILE]
    fingerspelling_g5.py upload --work-dir DIR                                       (R2_* environment; write-once)

**Material.** Every ``fs-`` gloss of two or more letters in ASLLRP continuous utterances (``gloss-manifest-v1``;
studio video, 30000/1001 fps, signers Ben, Jonathan, Cory and Rachel by partition) with sign frames. Glosses give the
word's span in the master video's frames; an utterance video's decoded frame k is master frame ``start + k``
(``signbank-v1/utterances.json``; checked: 105 decoded frames for the 105-frame span of 10036884). Each span is cut with
:data:`MARGIN_FRAMES` on each side; Holistic runs on the span with :data:`WARMUP_FRAMES` more on each side, so its video
tracking has settled when the span starts. L1 never trains on ASLLRP, so all partitions are used.

**Terms.** ASLLRP Sign Bank Data Terms of Use: research use only, no redistribution. The landmark set is written only to
the private R2 prefix (:data:`fingerspelling_l1.G5_KEY`); the summary written to the repository holds counts only (no
word, gloss or clip name). Signers are identified by the first 12 hex digits of the manifest's performer hash.

**Extractor.** The same as for renders: ``fingerspelling_landmarks.extract`` (legacy Holistic 0.10.14), then the same
cache layout as FSboard (``fsboard.pack_clips``), with ``study="asllrp"`` and ``split="g5"``.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from signtranslator.data_engineering import fingerspelling_features as FF  # noqa: E402
from signtranslator.data_engineering import fsboard as FSB  # noqa: E402

FS_GLOSS = re.compile(r"^(?:ns-)?fs-([A-Za-z\-\.']+)")
MARGIN_FRAMES = 3
WARMUP_FRAMES = 15
COLLECTION = "asllrp-continuous"


def spelled_word(gloss: str) -> str | None:
    """The letters of an ``fs-`` gloss (lower case, letters only), or None for any other gloss."""
    m = FS_GLOSS.match(str(gloss or ""))
    return re.sub(r"[^A-Za-z]", "", m.group(1)).lower() if m else None


def plan_spans(gloss_manifest: dict, utterances: dict, min_letters: int = 2) -> list[dict]:
    """One row per spelled word: utterance video, word, partition, signer, and the span in the utterance video's
    decoded frames (inclusive), before margins."""
    items = {i["utterance_video"]: i for i in utterances["items"] if i.get("utterance_video")}
    rows = []
    for r in gloss_manifest["records"]:
        src = r.get("source") or {}
        if src.get("collection") != COLLECTION:
            continue
        video = src.get("utterance_video")
        item = items.get(video)
        if item is None:
            continue
        start = int(item["frames"][0])
        for k, g in enumerate(r.get("gloss_sequence") or []):
            word = spelled_word(g.get("gloss") or g.get("label"))
            if not word or len(word) < min_letters or not g.get("frames"):
                continue
            lo, hi = int(g["frames"][0]) - start, int(g["frames"][1]) - start
            if lo < 0 or hi < lo:
                continue
            rows.append(dict(video=video, word=word, partition=r["partition"],
                             signer=str(r.get("performer_sha256") or "")[:12], lo=lo, hi=hi, gloss_index=k))
    return rows


def cut_span(holistic: np.ndarray, frame_index: np.ndarray, times: np.ndarray, lo: int, hi: int):
    """The rows of a span (decoded frames lo..hi), or None when any of them is missing."""
    pick = [np.flatnonzero(frame_index == f) for f in range(lo, hi + 1)]
    if any(len(p) != 1 for p in pick):
        return None
    rows = np.array([p[0] for p in pick])
    return holistic[rows], times[rows]


def file_sha256(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cmd_build(args) -> int:
    from fingerspelling_landmarks import extract
    work = Path(args.work_dir)
    (work / "videos").mkdir(parents=True, exist_ok=True)
    spans = plan_spans(json.loads(Path(args.gloss_manifest).read_text()), json.loads(Path(args.utterances).read_text()))
    zf = zipfile.ZipFile(args.zip)
    members = {Path(n).name: n for n in zf.namelist()}
    inputs, names, jobs_frames = [], [], []
    for k, s in enumerate(spans):
        if s["video"] not in members:
            s["missing_video"] = True
            continue
        path = work / "videos" / s["video"]
        if not path.exists():
            path.write_bytes(zf.read(members[s["video"]]))
        inputs.append(path)
        names.append(f"span-{k:05d}")
        jobs_frames.append([max(0, s["lo"] - MARGIN_FRAMES - WARMUP_FRAMES), s["hi"] + MARGIN_FRAMES + WARMUP_FRAMES])
    paths = extract(inputs, work / "holistic", names, args.workers, frames=jobs_frames)
    clips, skipped = [], collections.Counter()
    for name, path in zip(names, paths):
        s = spans[int(name.split("-")[1])]
        z = np.load(path)
        cut = cut_span(z["holistic"].astype(np.float32), z["frame_index"], z["times"],
                       max(0, s["lo"] - MARGIN_FRAMES), s["hi"] + MARGIN_FRAMES)
        if cut is None:
            skipped["frames_missing"] += 1
            continue
        h, t = cut
        pose, left, right = FF.from_holistic_array(h)
        width, height = (int(v) for v in z["size"])
        fps = float(1 / np.median(np.diff(t))) if len(t) > 1 else 30000 / 1001
        clips.append(FSB.Clip(video_name=name, signer_id=s["signer"], prompt=s["word"], fps=fps, width=width,
                              height=height, study="asllrp", split="g5", pose=pose, left=left, right=right,
                              timestamps=np.round(np.asarray(t) * 1e6).astype(np.int64)))
    payload = FSB.pack_clips(clips, "asllrp-g5.arrow-00000-of-00001", file_sha256(Path(args.zip)))
    (work / "spans.npz").write_bytes(payload)
    summary = summarise(spans, clips, skipped)
    text = json.dumps(summary, indent=1, sort_keys=True)
    if args.summary:
        Path(args.summary).write_text(text + "\n")
    print(text)
    return 0


def summarise(spans, clips, skipped) -> dict:
    """Counts only: spans and letters per partition, signers, detection of the spelling hand, frames per letter."""
    by = collections.defaultdict(lambda: dict(spans=0, letters=0))
    for s in spans:
        by[s["partition"]]["spans"] += 1
        by[s["partition"]]["letters"] += len(s["word"])
    present = []
    per_letter_frames = []
    for c in clips:
        found = FF.present(c.right) | FF.present(c.left)
        present.append(float(found.mean()) if len(found) else 0.)
        per_letter_frames.append(c.frames / max(1, len(c.prompt)))
    return dict(spans_planned=len(spans), spans_packed=len(clips), skipped=dict(skipped),
                letters_packed=int(sum(len(c.prompt) for c in clips)),
                signers=len({c.signer_id for c in clips}), by_partition=dict(sorted(by.items())),
                hand_present_share_median=float(np.median(present)) if present else None,
                spans_hand_present_below_0_95=int(np.sum(np.array(present) < 0.95)),
                frames_per_letter_median=float(np.median(per_letter_frames)) if per_letter_frames else None,
                margin_frames=MARGIN_FRAMES, warmup_frames=WARMUP_FRAMES,
                terms="ASLLRP Sign Bank Data Terms of Use: research use only, no redistribution; landmarks private")


def cmd_upload(args) -> int:
    from fingerspelling_l1 import G5_KEY, put_or_fail
    from signtranslator.data.text_motion_dataset import R2Store
    status = put_or_fail(R2Store(os.environ), G5_KEY, (Path(args.work_dir) / "spans.npz").read_bytes())
    print(f"G5 set {status}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("build")
    c.add_argument("--gloss-manifest", required=True)
    c.add_argument("--utterances", required=True)
    c.add_argument("--zip", required=True)
    c.add_argument("--work-dir", required=True)
    c.add_argument("--workers", type=int, default=3)
    c.add_argument("--summary")
    c.set_defaults(func=cmd_build)
    c = sub.add_parser("upload")
    c.add_argument("--work-dir", required=True)
    c.set_defaults(func=cmd_upload)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
