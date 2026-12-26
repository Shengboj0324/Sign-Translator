"""The domain bridge for instrument L1: MediaPipe Holistic landmarks from rendered (or real) video, in FSboard's layout.

    fingerspelling_landmarks.py extract --inputs VIDEO_OR_IMAGE... --out-dir DIR [--names N...] [--workers 3]
    fingerspelling_landmarks.py renders --render-dir DIR --stills-frames DIR --out-dir DIR [--report FILE]

**extract** runs ``scripts/legacy_holistic_arrays.py`` (legacy ``mediapipe.solutions.holistic`` 0.10.14,
``model_complexity=1``, ``refine_face_landmarks=True``, video mode; its own venv ``~/.venvs/semlex-legacy-mp``, started
with ``-I``) on every input and writes one ``.npz`` per input (``holistic`` (T, 553, 3): face, pose 33, left hand,
right hand; NaN where not detected). FSboard's landmarks come from MediaPipe Holistic as well (pose cut to 25 points,
478-point face): :func:`fingerspelling_features.from_holistic_array` takes the same pose 25, left and right hands, and
:func:`fingerspelling_features.features` then builds the identical label-free, 2D feature rows for both sources. A
single image is read as a one-frame video.

**renders** extracts and reports the authored alphabet's renders (layout of R2 ``renders/fingerspelling-authored-v2/``):
the 26 stills (``frame-%06d.png`` in ``--stills-frames``; R2 keeps only their crops, so the full frames come from the
render's own output folder, checked against ``stills/record.json``'s bundle SHA-256 when the bundle sits beside them)
and every ``words/<WORD>/render/avatar.mp4`` with its ``record.json`` (letter holds). The report (counts and shares
only) gives, per still and per word: pose found, the spelling hand found (the canonical dominant hand present *and*
its wrist within :data:`WRIST_RADIUS` of the spelling arm's pose wrist), per-letter-hold detection in words, the
canonicalisation's decisions, and the z-free side check (``thumb_midline_share``) next to the 3D chirality.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from signtranslator.data_engineering import fingerspelling_features as FF  # noqa: E402

LEGACY_PYTHON = Path.home() / ".venvs" / "semlex-legacy-mp" / "bin" / "python"
WRIST_RADIUS = 0.12     # normalised image units between the hand's wrist and the arm's pose wrist (as video_landmarks.py)
DETECTION_FLOOR = 0.95  # the bar of the build plan: the spelling hand on >= 95% of frames
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def extract(inputs, out_dir: Path, names=None, workers: int = 3, python: Path = LEGACY_PYTHON) -> list[Path]:
    """Run legacy Holistic on every input; returns the .npz paths (an existing output is kept, not recomputed)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = names or [Path(p).stem for p in inputs]
    if len(set(names)) != len(names):
        raise ValueError("output names must be unique")
    jobs = [dict(video=str(Path(p).resolve()), box=None, out=str((out_dir / f"{n}.npz").resolve()))
            for p, n in zip(inputs, names)]
    (out_dir / "jobs.json").write_text(json.dumps(jobs, indent=1))
    cmd = [str(python), "-I", str(ROOT / "scripts" / "legacy_holistic_arrays.py"), "--jobs", str(out_dir / "jobs.json"),
           "--workers", str(workers), "--hashes", str(out_dir / "holistic_versions.json")]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    results = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    if proc.returncode != 0 or len(results) != len(jobs):
        raise RuntimeError(f"legacy Holistic failed ({proc.returncode}): {proc.stderr[-2000:]}")
    bad = [r for r in results if r["status"] not in ("written", "present")]
    if bad:
        raise RuntimeError(f"no frames decoded: {bad}")
    return [Path(j["out"]) for j in jobs]


def spelling_hand_found(pose, left, right, width, height) -> tuple[np.ndarray, dict]:
    """(T,) True where the canonical spelling hand is detected and sits on the spelling arm's wrist."""
    c = FF.canonical(pose, left, right, width, height)
    hand = left if c["slot"] == "left" else right
    wrist = pose[:, FF.POSE_CHAINS[c["chain"]][2], :2]
    near = np.linalg.norm((hand[:, 0, :2] - wrist) * np.array([1., height / width]), axis=1) <= WRIST_RADIUS
    found = c["present"] & np.isfinite(wrist).all(axis=1) & np.nan_to_num(near, nan=False).astype(bool)
    return found, c


def describe(path: Path) -> dict:
    """Counts and decisions for one extracted file (no landmarks)."""
    z = np.load(path)
    width, height = (int(v) for v in z["size"])
    pose, left, right = FF.from_holistic_array(z["holistic"])
    found, c = spelling_hand_found(pose, left, right, width, height)
    cz = FF.canonical(pose, left, right, width, height, use_z=True)
    x, _ = FF.features(pose, left, right, width, height, fps=24.0)
    return dict(frames=len(pose), size=[width, height], pose_share=float(np.isfinite(pose[:, 0, 0]).mean()),
                left_slot_share=float(FF.present(left).mean()), right_slot_share=float(FF.present(right).mean()),
                spelling_hand_share=float(found.mean()), slot=c["slot"], chain=int(c["chain"]), mirrored=bool(c["mirrored"]),
                thumb_midline_share=FF.thumb_midline_share(cz["hand"]), chirality_3d=FF.chirality(cz["hand"]),
                features_finite=bool(np.isfinite(x).all()), feature_dim=int(x.shape[1]), found=found)


def cmd_extract(args) -> int:
    for p in extract(args.inputs, Path(args.out_dir), args.names, args.workers, Path(args.python)):
        d = describe(p)
        d.pop("found")
        print(p.name, json.dumps(d))
    return 0


def cmd_renders(args) -> int:
    render = Path(args.render_dir)
    stills_frames = Path(args.stills_frames)
    out = Path(args.out_dir)
    record = json.loads((render / "stills" / "record.json").read_text())
    bundle = stills_frames.parent / "bundle.npz"
    bundle_check = None
    if bundle.exists():
        bundle_check = hashlib.sha256(bundle.read_bytes()).hexdigest() == record["bundle_sha256"]
        if not bundle_check:
            raise SystemExit("ALERT the still frames' bundle is not the archived render's")
    frames = record["frames"]
    inputs = [stills_frames / f"frame-{frames[L]:06d}.png" for L in LETTERS]
    names = [f"still-{L}" for L in LETTERS]
    words = sorted(p.name for p in (render / "words").iterdir() if (p / "render" / "avatar.mp4").exists())
    inputs += [render / "words" / w / "render" / "avatar.mp4" for w in words]
    names += [f"word-{w}" for w in words]
    paths = dict(zip(names, extract(inputs, out / "holistic", names, args.workers, Path(args.python))))
    report = dict(extractor=json.loads((out / "holistic" / "holistic_versions.json").read_text()),
                  spec_version=record["spec_version"], stills_bundle_matches_archive=bundle_check,
                  wrist_radius=WRIST_RADIUS, detection_floor=DETECTION_FLOOR, stills={}, words={})
    for L in LETTERS:
        d = describe(paths[f"still-{L}"])
        d.pop("found")
        report["stills"][L] = d
    for w in words:
        d = describe(paths[f"word-{w}"])
        found = d.pop("found")
        rec = json.loads((render / "words" / w / "record.json").read_text())
        lo, hi = rec["core"]["lo"], rec["core"]["hi"]
        d["core_spelling_hand_share"] = float(found[lo:hi + 1].mean())
        d["holds"] = [dict(letter=h["letter"], frames=h["hi"] - h["lo"] + 1, found=int(found[h["lo"]:h["hi"] + 1].sum()))
                      for h in rec["holds"]]
        report["words"][w] = d
    report["summary"] = dict(
        stills_with_spelling_hand=sum(v["spelling_hand_share"] == 1.0 for v in report["stills"].values()),
        stills=len(LETTERS),
        words_at_floor=sum(v["spelling_hand_share"] >= DETECTION_FLOOR for v in report["words"].values()),
        words=len(words))
    text = json.dumps(report, indent=1, sort_keys=True)
    if args.report:
        Path(args.report).write_text(text + "\n")
    print(json.dumps(report["summary"]))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("extract")
    c.add_argument("--inputs", nargs="+", required=True)
    c.add_argument("--names", nargs="+")
    c.add_argument("--out-dir", required=True)
    c.add_argument("--workers", type=int, default=3)
    c.add_argument("--python", default=str(LEGACY_PYTHON))
    c.set_defaults(func=cmd_extract)
    c = sub.add_parser("renders")
    c.add_argument("--render-dir", required=True)
    c.add_argument("--stills-frames", required=True)
    c.add_argument("--out-dir", required=True)
    c.add_argument("--report")
    c.add_argument("--workers", type=int, default=3)
    c.add_argument("--python", default=str(LEGACY_PYTHON))
    c.set_defaults(func=cmd_renders)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
