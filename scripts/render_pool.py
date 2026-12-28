"""Parallel avatar renders for the L1 v3-R paths (render-transfer, supplementary controls, grade).

Each job renders one clip through the production path (fill, filter, retarget, collision correction; Blender EEVEE
through the job's camera), then re-extracts it with the clean extractor. A job's output depends only on the job (its
state, camera and times), never on the worker or the order: ``workers=1`` runs the same function in this process.
Every job writes ``render_info.json`` (bundle SHA-256, video SHA-256, peak memory of the worker and of its Blender and
extractor children, seconds).

Workers are separate processes (spawn), each nice'd with OMP/MKL/OPENBLAS threads 1 and its own rig; Blender runs as
each worker's child (about 1.5 cores). The extractor runs one process per job, so extraction parallelism equals the
worker count (bounded by ``MAX_EXTRACT``).
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKERS = 4
MAX_EXTRACT = 6
THREAD_ENV = dict(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")

_AVATAR = None


def _init_worker(nice: int = 10) -> None:
    os.environ.update(THREAD_ENV)
    for p in (str(ROOT), str(ROOT / "scripts")):
        if p not in sys.path:
            sys.path.insert(0, p)
    try:
        os.nice(nice)
    except OSError:
        pass


def _avatar():
    global _AVATAR
    if _AVATAR is None:
        import fingerspelling_render_transfer as T
        _AVATAR = T.Avatar()
    return _AVATAR


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _peak_bytes(who) -> int:
    peak = resource.getrusage(who).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)       # macOS reports bytes, Linux kilobytes


def render_job(job: dict) -> dict:
    """One clip: ``job`` = dict(state, camera, out_dir, blender, times[, motion_filter, extract]). Returns its
    render_info (also written to ``out_dir/render_info.json``); a failure is written to ``out_dir/failed.txt``."""
    import fingerspelling_render_transfer as T
    out_dir = Path(job["out_dir"])
    t0 = time.time()
    try:
        av = _avatar()
        if job.get("arm") in ("today", "fix"):                 # the hand-transfer adoption test's two arms
            import hand_transfer_test as HTT
            motion, collision = HTT.arm_motion(av, job["state"], job["arm"])
        else:
            motion, collision = av.motion(job["state"], motion_filter=job.get("motion_filter", True))
        rendered = av.render(motion, job["camera"], out_dir, Path(job["blender"]), job["times"])
        if job.get("extract", True):
            T.extract([out_dir / "render.mp4"], out_dir / "hol", workers=1)
        info = dict(ok=True, out_dir=str(out_dir), bundle_sha256=rendered.get("bundle_sha256"),
                    video_sha256=_sha256(out_dir / "render.mp4"), frames=rendered.get("frames"),
                    peak_worker_bytes=_peak_bytes(resource.RUSAGE_SELF),
                    peak_child_bytes=_peak_bytes(resource.RUSAGE_CHILDREN), seconds=round(time.time() - t0, 1),
                    pid=os.getpid(), collision={k: v for k, v in (collision or {}).items()
                                                if not isinstance(v, (list, dict, tuple)) and not hasattr(v, "shape")})
    except Exception as error:                     # counted by the caller (a gate needs its minimum of read clips)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "failed.txt").write_text(repr(error))
        return dict(ok=False, out_dir=str(out_dir), error=repr(error))
    info["collision"] = {k: float(v) if hasattr(v, "__float__") else v for k, v in info["collision"].items()}
    (out_dir / "render_info.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    return info


def run(jobs: list[dict], workers: int = DEFAULT_WORKERS, log=print) -> list[dict]:
    """Render every job; results in the jobs' order (whatever order they finished in)."""
    workers = max(1, min(int(workers), MAX_EXTRACT, len(jobs) or 1))
    if workers == 1:
        out = []
        for k, job in enumerate(jobs):
            out.append(render_job(job))
            log(f"rendered {k + 1}/{len(jobs)} {Path(job['out_dir']).name}")
        return out
    results = [None] * len(jobs)
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_worker) as pool:
        futures = {pool.submit(render_job, job): k for k, job in enumerate(jobs)}
        for done, fut in enumerate(as_completed(futures), 1):
            k = futures[fut]
            results[k] = fut.result()
            log(f"rendered {done}/{len(jobs)} {Path(jobs[k]['out_dir']).name}")
    return results


def memory_summary(results: list[dict]) -> dict:
    ok = [r for r in results if r and r.get("ok")]
    if not ok:
        return {}
    gb = 1 / 2 ** 30
    return dict(peak_worker_gb=round(max(r["peak_worker_bytes"] for r in ok) * gb, 2),
                peak_child_gb=round(max(r["peak_child_bytes"] for r in ok) * gb, 2),
                mean_seconds=round(sum(r["seconds"] for r in ok) / len(ok), 1))
