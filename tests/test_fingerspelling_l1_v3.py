"""L1 v3: extractor option, negative-set rules, synthetic positives, gates (DRAFT; v2 frozen)."""
from __future__ import annotations

import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest

from scripts import fingerspelling_landmarks_v3 as X3
from signtranslator.data_engineering.remote_zip import RangeFile

ROOT = Path(__file__).resolve().parents[1]


def test_v3_jobs_carry_the_swap_option():
    jobs = X3.jobs_for(["/a/x.mp4", "/a/y.mp4"], Path("/o"), swap_rb=True, target_fps=30.)
    assert all(j["swap_rb"] is True and j["rotation"] == "auto" and j["target_fps"] == 30. for j in jobs)
    assert "swap_rb" not in X3.jobs_for(["/a/x.mp4"], Path("/o"))[0]
    with pytest.raises(ValueError):
        X3.jobs_for(["/a/x.mp4", "/b/x.mp4"], Path("/o"))


def test_v3_runner_swaps_after_rotation_and_stores_float32():
    src = (ROOT / "scripts" / "legacy_holistic_v3.py").read_text()
    i_rot, i_swap = src.index("rgb = np.rot90(rgb, turns)"), src.index("rgb = rgb[:, :, ::-1]")
    assert i_rot < i_swap                                    # as the match-search runner: rotate, then swap
    assert "holistic=np.stack(rows).astype(np.float32)" in src


def test_equivalence_record():
    rec = json.loads((ROOT / "reports" / "fingerspelling_l1_v3_extractor_equivalence.json").read_text())
    assert rec["identical_all_553_points"] and rec["times_identical"]
    assert rec["sha256_runner_holistic"] == rec["sha256_v3_holistic"]


def test_range_file_reads_a_zip_member():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a/b.txt", b"hello" * 1000)
        z.writestr("c.bin", bytes(range(256)) * 50)
    data = buf.getvalue()
    calls = []

    def fetch(s, e):
        calls.append((s, e))
        return data[s:e + 1]
    rf = RangeFile(fetch, len(data), block=512)
    z = zipfile.ZipFile(rf)
    assert z.read("a/b.txt") == b"hello" * 1000 and z.read("c.bin") == bytes(range(256)) * 50
    assert all(e - s < 512 for s, e in calls)
