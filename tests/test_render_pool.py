"""render_pool: one worker and N workers give identical render inputs (bundle hashes: every CPU-side step from the state
to what Blender reads) and results in the jobs' order. Blender EEVEE itself is not bit-deterministic even between two
serial runs of the same bundle (found 2026-12-28: about 5% of pixels differ by up to 31 levels), so video hashes are not
compared; reading-level repeatability is measured separately (fingerspelling_v3r_supplementary.py repeat).
The Blender comparison is slow: it runs with RUN_BLENDER_TESTS=1."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

import numpy as np
import pytest

from scripts import render_pool

ROOT = Path(__file__).resolve().parents[1]
BLENDER = Path("/Applications/Blender.app/Contents/MacOS/Blender")


def test_worker_count_is_bounded():
    assert render_pool.MAX_EXTRACT == 6 and render_pool.DEFAULT_WORKERS == 4
    assert render_pool.run([], 8) == []


def _jobs(out: Path, n: int):
    from scripts import fingerspelling_v3r_grade as G
    spec = G.make_spec()
    camera = json.loads(G.CAMERA_FILE.read_text())["camera"]
    picks = [("letter:A", 0), ("letter:B", 1), ("word:MAN", 0), ("lead-only", 2)][:n]
    items = {i["id"]: i for i in spec["items"]}
    return [G.render_job(items[i], spec["variants"]["dev"][i][k], camera, out / f"{i.replace(':', '_')}-{k}", BLENDER)
            for i, k in picks]


@pytest.mark.skipif(os.environ.get("RUN_BLENDER_TESTS") != "1" or not BLENDER.exists(), reason="slow Blender test")
def test_one_and_n_workers_render_identically(tmp_path):
    t0 = time.time()
    serial = render_pool.run(_jobs(tmp_path / "w1", 4), 1, log=lambda *_: None)
    t1 = time.time()
    parallel = render_pool.run(_jobs(tmp_path / "w4", 4), 4, log=lambda *_: None)
    t2 = time.time()
    assert all(r["ok"] for r in serial + parallel)
    for a, b in zip(serial, parallel):
        assert Path(a["out_dir"]).name == Path(b["out_dir"]).name                     # jobs' order kept
        assert a["bundle_sha256"] == b["bundle_sha256"]
        assert a["frames"] == b["frames"]
        za = np.load(sorted((Path(a["out_dir"]) / "hol").glob("*.npz"))[0])
        zb = np.load(sorted((Path(b["out_dir"]) / "hol").glob("*.npz"))[0])
        assert za["holistic"].shape == zb["holistic"].shape
    report = dict(serial_seconds=round(t1 - t0, 1), parallel_seconds=round(t2 - t1, 1),
                  speedup=round((t1 - t0) / (t2 - t1), 2), serial=render_pool.memory_summary(serial),
                  parallel=render_pool.memory_summary(parallel))
    print(json.dumps(report))
    out = os.environ.get("RENDER_POOL_REPORT")
    if out:
        Path(out).write_text(json.dumps(report, indent=1) + "\n")
