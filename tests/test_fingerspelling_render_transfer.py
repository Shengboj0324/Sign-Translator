"""L1 v3-R: the selfie grading camera and the render-transfer gate's pure pieces (no Blender, no store)."""
from __future__ import annotations

import json
from pathlib import Path
import re

import numpy as np
import pytest

from scripts import fingerspelling_render as R
from scripts import fingerspelling_render_transfer as T

ROOT = Path(__file__).resolve().parents[1]


def test_selfie_camera_puts_the_face_where_asked():
    target = dict(R.SELFIE_TARGET, nose_x=0.7, nose_y=0.4, face_width_over_width=0.25)
    cam = R.selfie_camera([0.1, 7.0, 0.9], 1.2, 5.3, target=target)
    nose, ear = R.project_selfie([[0.1, 7.0, 0.9], [0.7, 7.0, 0.9]], cam)
    assert nose[0] / cam["width"] == pytest.approx(0.7) and nose[1] / cam["height"] == pytest.approx(0.4)
    assert 2 * (ear[0] - nose[0]) / cam["width"] == pytest.approx(0.25)
    near, far = R.project_selfie([[0.6, 7.0, 2.4], [0.6, 7.0, 0.9]], cam)       # perspective: nearer is larger
    assert abs(near[0] - nose[0]) > abs(far[0] - nose[0])
    assert cam["lens_mm"] == pytest.approx(18. / np.tan(np.radians(cam["hfov_deg"] / 2)))


def test_the_grading_camera_file_is_the_preset_and_portrait():
    cam = R.selfie_preset()
    assert (cam["width"], cam["height"]) == R.SELFIE_SIZE == (720, 1280) and cam["kind"].startswith("phone-selfie")
    rec = json.loads(R.SELFIE_CAMERA_FILE.read_text())
    assert rec["status"].startswith("fixed before any gate clip was rendered")


def test_render_avatar_uses_the_selfie_camera_only_when_the_bundle_carries_it():
    """The selfie camera lives in scripts/render_avatar_selfie.py (render_avatar.py stays byte-identical to RC0's
    renderer): its patched function is render_inside_blender plus one guarded block after the camera placement."""
    import inspect
    from scripts import render_avatar as ra
    from scripts import render_avatar_selfie as S
    src = (ROOT / "scripts" / "render_avatar.py").read_text()
    assert 'camera.selfie' not in src
    patched_fn = S.selfie_render_function()
    assert patched_fn.__name__ == "render_inside_blender"
    original = inspect.getsource(ra.render_inside_blender)
    assert original.count(S.ANCHOR) == 1
    block = S.SELFIE_BLOCK
    assert 'if "camera.selfie" in archive.files:' in block and 'camera_data.type = "PERSP"' in block and "resolution_x" in block
    before = original[:original.index(S.ANCHOR)]
    assert 'camera_data.type = "ORTHO"' in before and "camera_data.ortho_scale = settings[\"frame_span\"]" in before


def test_interpolate_track_and_none():
    h = np.full((5, 21, 3), np.nan)
    h[1] = 1.
    h[3] = 3.
    out = T.interpolate_track(h)
    assert np.allclose(out[:, 0, 0], [1, 1, 2, 3, 3])
    assert T.interpolate_track(np.full((3, 21, 3), np.nan)) is None


def test_source_hand_mirrors_a_hand_on_the_other_side():
    from tests.test_fingerspelling_l1 import synthetic_clip
    c = synthetic_clip(0, 30, prompt="ab", signer="s", study="aslfs2023")
    rec = dict(width=c.width, height=c.height)
    local, move, dec = T.source_hand(rec, c.pose, c.left, c.right)
    mirrored_right = c.right.copy()
    nose_x = np.nanmedian(c.pose[:, 0, 0])
    mirrored_right[..., 0] = 2 * nose_x - mirrored_right[..., 0]                 # the same hand seen in a mirror
    pose = c.pose.copy()
    pose[..., 0] = 2 * nose_x - pose[..., 0]
    local2, _, dec2 = T.source_hand(rec, pose, c.left, mirrored_right)
    assert dec["mirrored"] != dec2["mirrored"]
    assert np.allclose(local, local2, atol=1e-5)                                  # made the same right hand
    assert np.median(np.linalg.norm(local[:, 9], axis=1)) == pytest.approx(T.HAND_LENGTH_M)
    assert np.allclose(move[:, 2], 0.)


def test_paired_bootstrap_and_gate_match_the_committed_file():
    r = T.paired_bootstrap(["a", "a", "b"], ["abc", "de", "fgh"], ["abc", "de", "fgh"], ["abd", "", "fgh"])
    assert r["cer_source"] == 0. and r["cer_render"] == pytest.approx(3 / 8) and r["gap"] == pytest.approx(3 / 8)
    assert r["persons"] == 2 and r["cer_render_hi"] >= r["cer_render"]
    text = (ROOT / "reports" / "fingerspelling_render_transfer_gate.md").read_text()
    assert T.GATE == dict(min_read=180, render_cer_hi=0.25, gap_hi=0.15, max_empty_share=0.05)
    for v in ("≥ 180 of 200", "≤ 0.25", "≤ 0.15", "≤ 0.05"):
        assert v in text


def test_selection_rule_is_fixed_and_disjoint():
    sel = json.loads(T.SELECTION_FILE.read_text())
    gate = {(i["shard"], i["clip"]) for i in sel["gate"]}
    cal = {(i["shard"], i["clip"]) for i in sel["calibration"]}
    assert len(gate) == 200 and len(cal) == 8 and not gate & cal
    keys = [T.rank_key(i["video_name"], i["clip"]) for i in sel["gate"] + sel["calibration"]]
    assert keys == sorted(keys)                                                    # taken in rank order
    assert all(re.fullmatch(r"aslfs2023-train\.arrow-000(0\d|1\d)-of-00121", i["shard"]) for i in sel["gate"])
