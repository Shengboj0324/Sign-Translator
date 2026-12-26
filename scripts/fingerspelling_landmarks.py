"""The domain bridge for instrument L1: MediaPipe Holistic landmarks from rendered (or real) video, in FSboard's layout.

    fingerspelling_landmarks.py extract --inputs VIDEO_OR_IMAGE... --out-dir DIR [--names N...] [--workers 3]
    fingerspelling_landmarks.py renders --render-dir DIR --stills-frames DIR --out-dir DIR [--report FILE]
    fingerspelling_landmarks.py degrade --inputs VIDEO... --out-dir DIR --hand-pixels P [--blur 1.0] [--crf 28]
    fingerspelling_landmarks.py hand-pixels --holistic NPZ...           median hand size (pixels) of extracted files
    fingerspelling_landmarks.py extractor-check --videos DIR --cache SHARD.npz --out-dir DIR [--checkpoint PT]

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

**degrade** (anti-favourability control (d) of the rule): re-renders a video under FSboard-like conditions before
extraction: every frame scaled so the spelling hand's size in pixels (median wrist to middle-finger MCP,
:func:`hand_pixels`) matches ``--hand-pixels`` (FSboard's median, measured on train shards), a Gaussian blur, and H.264
compression at ``--crf``. The read grades on the degraded renders and reports the change against the clean ones.

**extractor-check** (control (e)): runs this extractor on FSboard videos whose shipped landmarks are in a cache shard
(matched by ``video_name``; dev signers only) and reports, per clip and pooled, the spelling-hand detection of both, the
mean distance between the two 2D canonical hand shapes, the 3D chirality of both, and, with ``--checkpoint``, L1's CER
on both versions (the rule requires a gap <= 0.05).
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


def extract(inputs, out_dir: Path, names=None, workers: int = 3, python: Path = LEGACY_PYTHON, frames=None,
            rotation: str | None = None, stride: int = 1, target_fps: float | None = None) -> list[Path]:
    """Run legacy Holistic on every input; returns the .npz paths (an existing output is kept, not recomputed).
    ``frames``: per input, None or [first, last] decoded frame indices. ``rotation="auto"`` applies each video's
    display matrix (phone video stored landscape with a 90-degree display rotation, as FSboard's); None keeps the
    stored frame (every earlier extraction: renders, G5)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    names = names or [Path(p).stem for p in inputs]
    if len(set(names)) != len(names):
        raise ValueError("output names must be unique")
    frames = frames or [None] * len(inputs)
    jobs = [dict(video=str(Path(p).resolve()), box=None, out=str((out_dir / f"{n}.npz").resolve()),
                 **({} if w is None else dict(frames=[int(w[0]), int(w[1])])),
                 **({} if rotation is None else dict(rotation=rotation)),
                 **({} if stride == 1 else dict(stride=int(stride))),
                 **({} if target_fps is None else dict(target_fps=float(target_fps))))
            for p, n, w in zip(inputs, names, frames)]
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
    times = np.asarray(z["times"], dtype=np.float64)
    fps = float(1 / np.median(np.diff(times))) if len(times) > 1 and np.all(np.diff(times) > 0) else 24.0
    x, _ = FF.features(pose, left, right, width, height, fps=fps, times=times)
    return dict(frames=len(pose), size=[width, height], pose_share=float(np.isfinite(pose[:, 0, 0]).mean()),
                left_slot_share=float(FF.present(left).mean()), right_slot_share=float(FF.present(right).mean()),
                spelling_hand_share=float(found.mean()), slot=c["slot"], chain=int(c["chain"]), mirrored=bool(c["mirrored"]),
                thumb_midline_share=FF.thumb_midline_share(cz["hand"]), chirality_3d=FF.chirality(cz["hand"]),
                features_finite=bool(np.isfinite(x).all()), feature_dim=int(x.shape[1]), feature_frames=int(x.shape[0]),
                found=found)


def hand_pixels(pose, left, right, width, height) -> float | None:
    """Median 2D wrist -> middle-finger MCP distance of the spelling hand, in pixels."""
    c = FF.canonical(pose, left, right, width, height)
    return float(c["hand_scale"]) if c["present"].any() else None


MAX_SIDE = 4096


def degrade_video(src: Path, dst: Path, scale: float, blur: float, crf: int, max_side: int = MAX_SIDE) -> dict:
    """Scale every frame by ``scale`` (capped so the longer side stays <= ``max_side``; sizes rounded to even), blur
    (Gaussian radius ``blur`` px after scaling) and encode H.264 (yuv420p) at ``crf``, keeping the frame rate."""
    import av
    from PIL import Image, ImageFilter
    with av.open(str(src)) as inp:
        stream = inp.streams.video[0]
        rate = stream.average_rate
        frames = [f.to_ndarray(format="rgb24") for f in inp.decode(stream)]
    h, w = frames[0].shape[:2]
    scale = min(scale, max_side / max(w, h))
    nw, nh = max(2, int(round(w * scale / 2)) * 2), max(2, int(round(h * scale / 2)) * 2)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(dst), "w") as out:
        vs = out.add_stream("libx264", rate=rate)
        vs.width, vs.height, vs.pix_fmt = nw, nh, "yuv420p"
        vs.options = {"crf": str(int(crf)), "preset": "medium"}
        for rgb in frames:
            img = Image.fromarray(rgb).resize((nw, nh), Image.LANCZOS)
            if blur > 0:
                img = img.filter(ImageFilter.GaussianBlur(blur))
            for packet in vs.encode(av.VideoFrame.from_ndarray(np.asarray(img), format="rgb24")):
                out.mux(packet)
        for packet in vs.encode():
            out.mux(packet)
    return dict(frames=len(frames), size=[nw, nh], scale=scale, blur=blur, crf=crf)


def cmd_hand_pixels(args) -> int:
    for p in args.holistic:
        z = np.load(p)
        width, height = (int(v) for v in z["size"])
        print(Path(p).name, hand_pixels(*FF.from_holistic_array(z["holistic"]), width, height))
    return 0


def cmd_degrade(args) -> int:
    """Extract the clean input (for its hand size), degrade it to the target hand size, extract again; counts only."""
    out = Path(args.out_dir)
    names = args.names or [Path(p).stem for p in args.inputs]
    clean = extract(args.inputs, out / "clean", names, args.workers, Path(args.python))
    rows, degraded_paths = {}, []
    for src, name, npz in zip(args.inputs, names, clean):
        z = np.load(npz)
        width, height = (int(v) for v in z["size"])
        px = hand_pixels(*FF.from_holistic_array(z["holistic"]), width, height)
        if px is None:
            rows[name] = dict(status="no spelling hand in the clean video")
            continue
        dst = out / "degraded" / f"{name}.mp4"
        info = degrade_video(Path(src), dst, args.hand_pixels / px, args.blur, args.crf)
        rows[name] = dict(clean_hand_pixels=px, reached_hand_pixels=px * info["scale"], **info)
        degraded_paths.append(dst)
    for npz in extract(degraded_paths, out / "degraded-holistic", None, args.workers, Path(args.python)):
        d = describe(npz)
        d.pop("found")
        rows[npz.stem].update(degraded=dict(spelling_hand_share=d["spelling_hand_share"], frames=d["frames"]))
    for npz in clean:
        d = describe(npz)
        rows[npz.stem]["clean_spelling_hand_share"] = d["spelling_hand_share"]
    text = json.dumps(dict(target_hand_pixels=args.hand_pixels, blur=args.blur, crf=args.crf, videos=rows), indent=1,
                      sort_keys=True)
    if args.report:
        Path(args.report).write_text(text + "\n")
    print(text)
    return 0


def compare_extractions(shipped, ours, width, height) -> dict:
    """Shipped FSboard landmarks against this extractor's on the same frames: detection, 2D hand-shape distance (canonical
    units), and 3D chirality of each. ``shipped`` / ``ours``: (pose, left, right)."""
    a = FF.canonical(*shipped, width, height, use_z=True)
    b = FF.canonical(*ours, width, height, use_z=True)
    n = min(len(a["hand"]), len(b["hand"]))
    both = a["present"][:n] & b["present"][:n]
    dist = np.linalg.norm(a["hand"][:n][both][..., :2] - b["hand"][:n][both][..., :2], axis=-1).mean() if both.any() else None
    return dict(frames=[len(a["hand"]), len(b["hand"])], shipped_present=float(a["present"].mean()),
                ours_present=float(b["present"].mean()), both_present=int(both.sum()),
                mean_hand_distance=None if dist is None else float(dist),
                chirality_shipped=FF.chirality(a["hand"]), chirality_ours=FF.chirality(b["hand"]))


def cmd_extractor_check(args) -> int:
    from signtranslator.data_engineering import fsboard as FSB
    shard = FSB.CachedShard.from_bytes(Path(args.cache).read_bytes())
    by_name = {r["video_name"]: i for i, r in enumerate(shard.index["clips"])}
    videos = sorted(p for p in Path(args.videos).iterdir() if p.name in by_name)
    if any(FSB.assign_split(shard.index["clips"][by_name[v.name]]["split"],
                            FSB.record_key(shard.index["clips"][by_name[v.name]])) != "dev" for v in videos):
        raise SystemExit("ALERT the extractor check reads dev-signer videos only")
    ours = extract(videos, Path(args.out_dir) / "holistic", [f"clip-{k:04d}" for k in range(len(videos))], args.workers,
                   Path(args.python))
    rows = []
    for v, npz in zip(videos, ours):
        rec, pose, left, right = shard.clip(by_name[v.name])
        z = np.load(npz)
        rows.append(compare_extractions((pose, left, right), FF.from_holistic_array(z["holistic"]), rec["width"], rec["height"]))
    dist = [r["mean_hand_distance"] for r in rows if r["mean_hand_distance"] is not None]
    report = dict(clips=len(rows), mean_hand_distance_median=float(np.median(dist)) if dist else None,
                  chirality_disagreements=sum(1 for r in rows if None not in (r["chirality_shipped"], r["chirality_ours"])
                                              and (r["chirality_shipped"] > .5) != (r["chirality_ours"] > .5)),
                  shipped_present_median=float(np.median([r["shipped_present"] for r in rows])) if rows else None,
                  ours_present_median=float(np.median([r["ours_present"] for r in rows])) if rows else None)
    if args.checkpoint:
        report["cer"] = checkpoint_gap(args.checkpoint, shard, [by_name[v.name] for v in videos], ours)
    text = json.dumps(report, indent=1, sort_keys=True)
    if args.report:
        Path(args.report).write_text(text + "\n")
    print(text)
    return 0


def checkpoint_gap(checkpoint, shard, indices, ours) -> dict:
    """L1's CER on the shipped landmarks and on this extractor's, same clips (the rule's gap <= 0.05)."""
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = M.FingerspellingCTC(M.CTCConfig(**ck["config"])).eval()
    model.load_state_dict(ck["model"])
    refs, a, b = [], [], []
    for i, npz in zip(indices, ours):
        rec, pose, left, right = shard.clip(i)
        z = np.load(npz)
        times = shard.times(i)
        xa, _ = FF.features(pose, left, right, rec["width"], rec["height"], rec["fps"], times=times)
        p2, l2, r2 = FF.from_holistic_array(z["holistic"])
        xb, _ = FF.features(p2, l2, r2, rec["width"], rec["height"], rec["fps"], times=np.asarray(z["times"]))
        for x, sink in ((xa, a), (xb, b)):
            x = torch.from_numpy(x[:model.config.max_frames])[None]
            with torch.no_grad():
                lp = model(x, torch.tensor([x.shape[1]]))
            sink.append(M.decode(M.greedy_decode(lp, torch.tensor([x.shape[1]]))[0]))
        refs.append(rec["prompt"].lower())
    ca, cb = M.cer(refs, a), M.cer(refs, b)
    return dict(shipped=ca, ours=cb, gap=cb - ca, within_0_05=abs(cb - ca) <= 0.05)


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
    c = sub.add_parser("degrade")
    c.add_argument("--inputs", nargs="+", required=True)
    c.add_argument("--out-dir", required=True)
    c.add_argument("--hand-pixels", type=float, required=True)
    c.add_argument("--names", nargs="+")
    c.add_argument("--blur", type=float, default=1.0)
    c.add_argument("--crf", type=int, default=28)
    c.add_argument("--report")
    c.add_argument("--workers", type=int, default=3)
    c.add_argument("--python", default=str(LEGACY_PYTHON))
    c.set_defaults(func=cmd_degrade)
    c = sub.add_parser("hand-pixels")
    c.add_argument("--holistic", nargs="+", required=True)
    c.set_defaults(func=cmd_hand_pixels)
    c = sub.add_parser("extractor-check")
    c.add_argument("--videos", required=True)
    c.add_argument("--cache", required=True)
    c.add_argument("--out-dir", required=True)
    c.add_argument("--checkpoint")
    c.add_argument("--report")
    c.add_argument("--workers", type=int, default=3)
    c.add_argument("--python", default=str(LEGACY_PYTHON))
    c.set_defaults(func=cmd_extractor_check)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
