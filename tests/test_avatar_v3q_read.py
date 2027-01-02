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
    per["y"] = 3
    rows = crops(per_letter=per, rc0_wrong={"y": .1}, v3q_wrong={"y": .4}, seed=1)
    d = R.decide(rows, full())
    assert d["T3"]["letters"]["Y"]["crops"] == 45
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


def test_aa_tolerates_a_one_level_pixel_but_not_more():
    rec = dict(png=["a", "b"], bundle=dict(file="x", frames={"m": ["1"]}, arrays={"k": "3"}), video_sha256="v",
               hol_sha256="h")
    other = dict(rec, png=["a", "c"])
    small = dict(comparable=True, frames_differing=["frame-000001.png"], max_pixels=1, max_levels=1)
    assert not R.aa_check(rec, other)["ok"]                          # unmeasured pixel difference: refused
    assert R.aa_check(rec, other, small)["ok"]
    assert not R.aa_check(rec, other, dict(small, max_levels=R.AA_MAX_LEVELS + 1))["ok"]
    assert not R.aa_check(rec, other, dict(small, max_pixels=R.AA_MAX_PIXELS + 1))["ok"]
    assert not R.aa_check(rec, other, dict(small, comparable=False))["ok"]
    assert not R.aa_check(rec, dict(other, video_sha256="w"), small)["ok"]   # the video must still be identical


def test_pixel_diff_measures_kept_frames(tmp_path, monkeypatch):
    import render_avatar
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    img = {}
    for d, val in ((a, 0), (b, 1)):
        for i in range(2):
            f = d / f"frame-{i:06d}.png"
            f.write_bytes(b"")
            x = np.zeros((4, 4, 3), np.uint8)
            if i == 1:
                x[0, 0, 0] = val
            img[str(f)] = x
    monkeypatch.setattr(render_avatar, "read_png", lambda p: img[str(p)])
    d = R.pixel_diff(a, b)
    assert d["comparable"] and d["frames_differing"] == ["frame-000001.png"] and d["max_pixels"] == 1 and d["max_levels"] == 1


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
    f.write_text("# rule\n\nStatus: NOT DECLARED.\n\nDeclared 2027-01-02 10:00 UTC\n")   # line added, status left in place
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
    disc = R.discordance(dev)
    ok = R.simulate_fsboard(base, disc, 12, 10, sims=30)
    bad = R.simulate_fsboard(base, disc, 12, 10, sims=30, letter="y", letter_shift=-0.3)
    assert ok["adoption_probability"] > bad["adoption_probability"]
    assert bad["letter_fail_rates"].get("Y", 0) > .5


def test_the_rule_pins_this_code_once_frozen():
    """Once the rule carries no placeholder: it pins this code digest, the allocation, both arm keys and the rig, its
    first 4,000 bytes hold no marker the declared guard refuses once the status line is replaced, and its bounds are the
    code's."""
    import re
    text = R.RULE_FILE.read_text()
    if "PENDING" in text or "PINS STALE" in text:
        pytest.skip("rule not frozen (or its pins marked stale)")
    keys = R.arm_keys()
    for label, want in (("Code digest", R.code_digest()), ("Allocation SHA-256", R.sha(R.ALLOCATION_FILE.read_bytes())),
                        ("rc0 arm key", keys["rc0"]["arm_key"]), ("v3q arm key", keys["v3q"]["arm_key"]),
                        ("v3q rig identity", keys["v3q"]["rig_identity"]), ("Library versions", R.versions_digest())):
        m = re.search(re.escape(label) + r":\s*`([0-9a-f]{64})`", text)
        assert m and m.group(1) == want, label
    head = re.sub(r"^Status: .*$", "Declared 2027-01-02 00:00 UTC", text, count=1, flags=re.M).encode()[:4000].decode()
    assert "draft" not in head.lower() and "not declared" not in head.lower()
    assert "not declared" in text.encode()[:4000].decode().lower()           # undeclared as committed: refused
    assert f"≥ {R.BOUNDS['t3b_min_crops']} crops" in text and f"{R.BOUNDS['t3b_drop']:+.2f}".replace("-", "−") in text
    assert f"first **{R.CLIPS_PER_PERSON}** kept clips" in text


def test_the_simulated_null_is_unbiased_and_keeps_person_effects():
    """Each simulated person's expected change is 0 (exchangeable swap), so a person whose RC0 reads are poor is not
    regressed upwards (the flaw of drawing v3q from letter-level rates, found 2027-01-02)."""
    base = [dict(person=r["person"], clip=r["clip"], letter=r["letter"], read=dict(rc0=r["read"]["rc0"]))
            for r in crops(persons=4, per_letter={"a": 30}, rc0_wrong={"a": .5}, seed=2)
            + [dict(r, person="good") for r in crops(persons=1, per_letter={"a": 30}, seed=3)]]
    disc = {None: .2, "a": .2}
    seen = []
    orig = R.decide
    try:
        R.decide = lambda rs, fs, b=R.BOUNDS: seen.append(rs) or orig(rs, fs, b)
        R.simulate_fsboard(base, disc, 5, 10, sims=40)
    finally:
        R.decide = orig
    rows = [r for rs in seen for r in rs]
    assert abs(R._acc(rows, "v3q") - R._acc(rows, "rc0")) < .02


def test_t3b_catches_an_exact_drop_of_fifteen_points():
    """40 crops, 8 vs 14 wrong: a drop of exactly 0.15 (as float means it reads -0.14999999999999997)."""
    rows = [dict(person=f"p{i % 15}", letter="y", clip=f"c{i}", read=dict(rc0="y" if i >= 8 else "?",
                                                                       v3q="y" if i >= 14 else "?")) for i in range(40)]
    d = R.decide(rows + crops(), full())
    assert d["T3"]["letters"]["Y"]["crops"] == 40 and "Y" in d["T3"]["T3b"]["dropped"]
    rows[13]["read"]["v3q"] = "y"                                   # 13 wrong: a drop of 0.125, not guarded
    assert "Y" not in R.decide(rows + crops(), full())["T3"]["T3b"]["dropped"]


def test_a_resume_must_continue_the_same_read():
    f = dict(rule_sha256="r", code_digest="c", commit="h", arm_keys={"a": 1}, versions={})
    R.check_resume(dict(f, started_utc="x", blender_processes_at_start=[1]), f)
    for k in ("rule_sha256", "code_digest", "commit", "arm_keys"):
        with pytest.raises(SystemExit, match=k):
            R.check_resume(dict(f, **{k: "other"}), f)


def test_asset_digests_cover_rc0_intake_and_the_v3_textures():
    rc0, v3q = R.asset_digest("rc0"), R.asset_digest("v3q")
    assert rc0["files"] > 10 and len(rc0["sha256"]) == 64
    from signtranslator.avatar_v3.assets import PACKAGE_DIR
    if not PACKAGE_DIR.exists():
        pytest.skip("avatar package not on this machine")
    assert v3q["files"] > 100


def test_person_spread_lowers_t1_power_under_the_null():
    base = [dict(person=r["person"], clip=r["clip"], letter=r["letter"], read=dict(rc0=r["read"]["rc0"]))
            for r in crops(persons=10, per_letter={"a": 40, "e": 40}, rc0_wrong={"e": .3})]
    disc = {None: .1, "a": .1, "e": .2}
    flat = R.simulate_fsboard(base, disc, 15, 30, sims=80, seed=1)
    spread = R.simulate_fsboard(base, disc, 15, 30, sims=80, seed=1, person_sd=.08)
    assert flat["pass_rates"]["T1"] > .6 and spread["pass_rates"]["T1"] < flat["pass_rates"]["T1"] - .2


def test_mp13c_scales_every_mp13_target_by_its_digit():
    """mp13c = mp13's per-segment targets times one calibration factor per digit (clipped like mp13)."""
    from signtranslator.avatar_v3.rig import build_rig
    from signtranslator.avatar_v3.thumb import MP13C_SCALE, SCALE_MAX, SCALE_MIN
    assert set(MP13C_SCALE) == {"thumb", "index", "middle", "ring", "pinky"}
    q, c = build_rig(proportions="mp13"), build_rig(proportions="mp13c")
    rq, rc = q.record["proportions_rebound"]["segments"], c.record["proportions_rebound"]["segments"]
    for bone, v in rc.items():
        d = bone.split("_")[0]
        assert abs(v["target_dm"] - rq[bone]["target_dm"] * MP13C_SCALE[d]) < 1e-9
        assert abs(v["factor"] - min(max(v["target_dm"] / v["length_dm"], SCALE_MIN), SCALE_MAX)) < 1e-9
    assert c.record["proportions_rebound"]["digit_scale"] == MP13C_SCALE
    assert np.array_equal(c.weights.numpy(), q.weights.numpy()) and c.faces == q.faces


def test_v3qc_is_v3q_with_mp13c_and_its_own_shifted_camera():
    import avatar_v3_render_transfer as H
    assert H.ARM_PROPS["v3qc"] == "mp13c" and H.ARM_PIVOTS["v3qc"] == "skin" and H.ARM_FITS["v3qc"] == "off"
    assert H.ARM_THUMB.get("v3qc", "fixed") == "fixed"
    cams = H.cameras()
    a, b = cams["v3q"], cams["v3qc"]
    for k in ("lens_mm", "focal_px", "hfov_deg", "width", "height", "distance", "target"):
        assert a[k] == b[k], k                                     # same intrinsics and distance: only shifted
    assert a["location_source"][2] == b["location_source"][2] and a["location_source"][:2] != b["location_source"][:2]
    assert "reports/avatar_v3qc_selfie_camera.json" in H.arm_code("v3qc")
