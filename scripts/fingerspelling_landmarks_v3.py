"""L1 v3's extraction entry point: ``scripts/legacy_holistic_v3.py`` (legacy Holistic 0.10.14 in its own venv) with v3's
job options, including ``swap_rb`` (the competition's BGR-as-RGB pipeline) for training negatives and the style-paired
false-alarm gates. v2's ``fingerspelling_landmarks.py`` stays frozen.

    fingerspelling_landmarks_v3.py extract --inputs V... --out-dir DIR [--names N...] [--swap-rb] [--target-fps 30]
                                           [--rotation auto] [--workers 4]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
LEGACY_PYTHON = Path.home() / ".venvs" / "semlex-legacy-mp" / "bin" / "python"
RUNNER = ROOT / "scripts" / "legacy_holistic_v3.py"


def jobs_for(inputs, out_dir: Path, names=None, frames=None, rotation: str | None = "auto",
             target_fps: float | None = None, swap_rb: bool = False) -> list[dict]:
    """The runner's job list (pure: tested)."""
    names = names or [Path(p).stem for p in inputs]
    if len(set(names)) != len(names):
        raise ValueError("output names must be unique")
    frames = frames or [None] * len(inputs)
    jobs = []
    for p, n, w in zip(inputs, names, frames):
        job = dict(video=str(Path(p).resolve()), box=None, out=str((Path(out_dir) / f"{n}.npz").resolve()))
        if w is not None:
            job["frames"] = [int(w[0]), int(w[1])]
        if rotation is not None:
            job["rotation"] = rotation
        if target_fps is not None:
            job["target_fps"] = float(target_fps)
        if swap_rb:
            job["swap_rb"] = True
        jobs.append(job)
    return jobs


def extract(inputs, out_dir: Path, names=None, workers: int = 3, python: Path = LEGACY_PYTHON, frames=None,
            rotation: str | None = "auto", target_fps: float | None = None, swap_rb: bool = False) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = jobs_for(inputs, out_dir, names, frames, rotation, target_fps, swap_rb)
    (out_dir / "jobs.json").write_text(json.dumps(jobs, indent=1))
    cmd = [str(python), "-I", str(RUNNER), "--jobs", str(out_dir / "jobs.json"), "--workers", str(workers),
           "--hashes", str(out_dir / "holistic_versions.json")]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    results = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
    if proc.returncode != 0 or len(results) != len(jobs):
        raise RuntimeError(f"legacy Holistic v3 failed ({proc.returncode}): {proc.stderr[-2000:]}")
    bad = [r for r in results if r["status"] not in ("written", "present")]
    if bad:
        raise RuntimeError(f"no frames decoded: {bad}")
    return [Path(j["out"]) for j in jobs]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("extract")
    c.add_argument("--inputs", nargs="+", required=True)
    c.add_argument("--out-dir", required=True)
    c.add_argument("--names", nargs="+")
    c.add_argument("--swap-rb", action="store_true")
    c.add_argument("--target-fps", type=float)
    c.add_argument("--rotation", default="auto")
    c.add_argument("--workers", type=int, default=3)
    args = p.parse_args(argv)
    for path in extract(args.inputs, Path(args.out_dir), args.names, args.workers, rotation=args.rotation,
                        target_fps=args.target_fps, swap_rb=args.swap_rb):
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
