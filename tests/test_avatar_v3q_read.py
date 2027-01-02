"""Avatar v3q declared read (scripts/avatar_v3q_read.py): the decision, the A/A check, the draw's population, the
declared guard and the rendering wrappers. No Blender, no R2."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import avatar_v3q_read as R  # noqa: E402


def crops(persons=15, per_letter=None, v3q_wrong=None, rc0_wrong=None, seed=0):
    """Per person, ``per_letter[ch]`` crops of each letter; ``rc0_wrong``/``v3q_wrong``: letter -> share misread."""
    rng = np.random.default_rng(seed)
    per_letter = per_letter or {ch: 4 for ch in "aeinorst"}
    rows = []
    for p in range(persons):
        for ch, n in per_letter.items():
            for k in range(n):
                r0 = "?" if rng.random() < (rc0_wrong or {}).get(ch, 0.) else ch
                r1 = "?" if rng.random() < (v3q_wrong or {}).get(ch, 0.) else ch
                rows.append(dict(person=f"p{p}", letter=ch, clip=f"p{p}c{k % 10}", read=dict(rc0=r0, v3q=r1)))
    return rows


def full(persons=15, change=0., sd=0.01, seed=0):
    rng = np.random.default_rng(seed)
    return [dict(person=f"p{p}", clip=f"p{p}c{k}", rc0_cer=.05, v3q_cer=.05 + change + rng.normal(0, sd))
            for p in range(persons) for k in range(10)]


def test_identical_arms_adopt():
    d = R.decide(crops(), full())
    assert d["adopt"] and d["T1"]["passed"] and d["T3"]["passed"] and d["V2"]["passed"]


def test_a_broad_drop_fails_t1():
    rows = crops(v3q_wrong={ch: .1 for ch in "aeinorst"})
    d = R.decide(rows, full())
    assert not d["T1"]["passed"] and not d["adopt"]


def test_t1_is_a_lower_bound_at_minus_two_points():
    rows = crops(v3q_wrong={"a": .05}, per_letter={"a": 20, "e": 20}, seed=3)
    d = R.decide(rows, full())
    assert d["T1"]["margin"] == -0.02
    assert d["T1"]["passed"] == (d["T1"]["lower"] >= -0.02)


def test_the_y_drop_seen_in_development_fails_t3b():
    """Development: Y 0.90 -> 0.60 (10 crops). At population size (Y on about 2-5 crops per person) the guard catches it
    even when the Holm test (T3a) cannot."""
    per = {ch: 6 for ch in "aeinorst"}
    per["y"] = 2
    rows = crops(per_letter=per, rc0_wrong={"y": .1}, v3q_wrong={"y": .4}, seed=1)
    d = R.decide(rows, full())
    assert d["T3"]["letters"]["Y"]["crops"] == 30
    assert d["T3"]["letters"]["Y"]["pooled_change"] <= -0.15
    assert "Y" in d["T3"]["T3b"]["dropped"] and not d["T3"]["passed"] and not d["adopt"]


def test_a_letter_under_the_floor_is_not_guarded():
    per = {ch: 6 for ch in "aeinorst"}
    per["y"] = 1
    keep = {f"p{k}" for k in range(5)}
    rows = [r for r in crops(per_letter=per, v3q_wrong={"y": 1.}) if r["letter"] != "y" or r["person"] in keep]
    d = R.decide(rows, full())
    assert d["T3"]["letters"]["Y"]["crops"] < R.BOUNDS["t3b_min_crops"]
    assert "Y" not in d["T3"]["T3b"]["dropped"] and not d["T3"]["letters"]["Y"].get("t3b_tested")


def test_t3a_declares_a_confident_per_person_harm():
    rows = crops(per_letter={"a": 10, "e": 10, "n": 10}, v3q_wrong={"n": .6})
    d = R.decide(rows, full())
    assert "N" in d["T3"]["T3a"]["harm"] and not d["T3"]["passed"]


def test_v2_is_non_inferiority_and_invalid_without_readings():
    assert not R.decide(crops(), full(change=.05))["V2"]["passed"]
    assert R.decide(crops(), full(change=-.05))["V2"]["passed"]
    f = full()
    f[0]["v3q_cer"] = None
    d = R.decide(crops(), f)
    assert d["V2"]["passed"] is None and not d["adopt"]


def test_merges_are_report_only():
    rows = crops(per_letter={"y": 4, "a": 4})
    for r in rows:
        if r["letter"] == "y":
            r["read"]["v3q"] = "i"
    d = R.decide(rows, full())
    t2 = d["T2_report_only"]
    assert t2["counts"]["Y->I"]["v3q"] == 60 and t2["rate_v3q"] > t2["rate_rc0"] and not t2["draft_would_pass"]
    assert "T2" not in d and "Y" in d["T3"]["T3b"]["dropped"]     # what fails is the per-letter guard, not T2


def test_aa_needs_pixels_bundle_arrays_video_and_extraction():
    rec = dict(png=["a", "b"], bundle=dict(file="x", frames={"m": ["1", "2"]}, arrays={"k": "3"}), video_sha256="v",
               hol_sha256="h")
    other_file = json.loads(json.dumps(rec))
    other_file["bundle"]["file"] = "y"                  # zip entries carry the write time: the file may differ
    assert R.aa_check(rec, other_file)["ok"]
    for path, value in ((("png",), ["a", "c"]), (("video_sha256",), "w"), (("hol_sha256",), "g"),
                        (("bundle", "arrays"), {"k": "4"}), (("bundle", "frames"), {"m": ["1", "3"]})):
        bad = json.loads(json.dumps(rec))
        target = bad
        for k in path[:-1]:
            target = target[k]
        target[path[-1]] = value
        assert not R.aa_check(rec, bad)["ok"], path
    assert not R.aa_check(dict(rec, png=[]), dict(rec, png=[]))["ok"]


def test_render_checks_need_every_frame():
    rec = dict(frames_expected=3, png=["a", "b", "c"], frames=3, hol_sha256="h")
    assert R.render_checks(rec)["ok"]
    assert not R.render_checks(dict(rec, png=["a"]))["ok"]
    assert not R.render_checks(dict(rec, contended=True))["ok"]
    assert not R.render_checks(dict(rec, hol_sha256=None))["ok"]


def test_clip_dirs_have_no_colon():
    d = R.clip_dir(Path("/w"), "rc0", "aslfs2023:123/x")
    assert ":" not in str(d) and d.parent.name == "rc0"


def test_the_draw_reads_only_the_reserved_half(monkeypatch):
    alloc = json.loads(R.ALLOCATION_FILE.read_text())
    reserved = {a["signer"] for a in alloc["reserved_avatar_v3"]}
    opened = []
    monkeypatch.setattr(R.F7, "verify_valtest", lambda store, names: opened.extend(names) or {})
    monkeypatch.setattr(R.F7, "fsboard_clip", lambda store, row: opened.append(row["name"]) or None)
    d = R.draw(object())
    rows = {r["name"]: r["signer"] for r in json.loads(R.LIST_FILE.read_text())["rows"]}
    assert opened and {rows[n] for n in opened} <= reserved
    assert not d["runs"] and d["persons"] == 0


def test_the_declared_guard_refuses_a_draft_or_another_rule(tmp_path):
    f = tmp_path / "rule.md"
    f.write_text("# rule (DRAFT)\n\nDeclared 2027-01-02 10:00 UTC\n")
    with pytest.raises(SystemExit, match="not declared"):
        R.declared_rule(R.sha(f.read_bytes()), f)
    with pytest.raises(SystemExit, match="differs"):
        R.declared_rule("0" * 64, f)
    f.write_text("# rule\n\nNot declared yet.\n")
    with pytest.raises(SystemExit, match="not declared"):
        R.declared_rule(R.sha(f.read_bytes()), f)


def test_the_code_digest_covers_both_arms_and_the_harness():
    files = set(R.F7.code_files(R.ROOT, R.CODE_FILES))
    for f in ("scripts/avatar_v3q_read.py", "scripts/avatar_v3_render_transfer.py", "scripts/render_avatar_v3.py",
              "signtranslator/avatar_v3/thumb.py", "signtranslator/avatar_v3/rig.py", "scripts/render_avatar_roll.py",
              "signtranslator/avatar_roll/forearm_roll.py", "reports/avatar_v3_selfie_camera.json",
              "reports/fingerspelling_selfie_camera.json", "reports/rc0_forearm_v7_allocation.json"):
        assert f in files, f
    assert "reports/rc0_forearm_v7_draw.json" not in files


def test_the_arms_are_rc0_as_it_renders_today_and_v3q():
    import avatar_v3_render_transfer as H
    assert R.HARNESS_ARM == {"rc0": "today_roll", "v3q": "v3q"}
    assert H.ARM_PROPS["v3q"] == "mp13" and H.ARM_PIVOTS["v3q"] == "skin" and H.ARM_FITS["v3q"] == "off"
    assert H.ARM_THUMB.get("v3q", "fixed") == "fixed"
    assert "today_roll" in H.TODAY_ARMS                      # RC0's rig for the parity oracle, not v3's kinematics
    code = H.arm_code("today_roll")
    assert "scripts/render_avatar_roll.py" in code and "signtranslator/avatar_roll/forearm_roll.py" in code


def test_rc0_pins_are_unchanged():
    import rc_translate
    assert rc_translate.avatar_code_digest() == R.RC0_AVATAR_DIGEST
    assert R.RC0_AVATAR_DIGEST.startswith("5ea19db3")
    assert rc_translate.avatar_v7_code_digest() == R.V7_AVATAR_DIGEST


def test_quiet_blender_holds_the_lock_and_hashes_frames(tmp_path, monkeypatch):
    lock = tmp_path / "lock.d"
    monkeypatch.setattr(R.F7, "LOCK_DIR", lock)
    real = R.F7.blender_lock
    monkeypatch.setattr(R.F7, "blender_lock", lambda note=None: real(lock_dir=lock, note=note))
    monkeypatch.setattr(R.F7, "blender_processes", lambda exclude=None: [])
    monkeypatch.setattr(R.F7, "_pixels", lambda p: p.read_bytes())
    bundle, frames = tmp_path / "b.npz", tmp_path / "frames"
    np.savez(bundle, **{"body.vertices": np.zeros((2, 3, 3), np.float32), "clock": np.arange(2.)})
    seen = []

    def original(blender, b, f, *rest):
        seen.append(lock.exists())
        f.mkdir()
        for i in range(2):
            (f / f"frame-{i:06d}.png").write_bytes(bytes([i]))
    rec = {}
    R.quiet_blender(original, rec)("blender", bundle, frames, "log")
    assert seen == [True] and not lock.exists()
    assert len(rec["png"]) == 2 and rec["other_blender_pids"] == [] and len(rec["bundle"]["frames"]["body.vertices"]) == 2


def test_the_simulation_runs_and_separates_null_from_a_y_harm():
    base = [dict(person=r["person"], clip=r["clip"], letter=r["letter"], read=dict(rc0=r["read"]["rc0"]))
            for r in crops(persons=8, per_letter={"a": 6, "e": 6, "y": 3}, rc0_wrong={"e": .3, "y": .1})]
    dev = crops(persons=6, per_letter={"a": 6, "e": 6, "y": 3}, rc0_wrong={"e": .3}, v3q_wrong={"e": .3}, seed=4)
    null = R.null_transitions(dev, base)
    ok = R.simulate_fsboard(base, null, 12, 10, sims=30)
    bad = R.simulate_fsboard(base, null, 12, 10, sims=30, letter="y", letter_shift=-0.3)
    assert ok["adoption_probability"] > bad["adoption_probability"]
    assert bad["letter_fail_rates"].get("Y", 0) > .5
