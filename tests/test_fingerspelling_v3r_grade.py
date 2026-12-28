"""L1 v3-R grading: the pre-registered spec, verdicts, scope check, item states (no Blender)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from scripts import fingerspelling_v3r_grade as G
from scripts import fingerspelling_render_transfer as T

ROOT = Path(__file__).resolve().parents[1]


def test_spec_is_deterministic_and_committed():
    assert json.loads(G.SPEC_FILE.read_text()) == json.loads(json.dumps(G.make_spec(), sort_keys=True))
    spec = G.make_spec()
    ids = [i["id"] for i in spec["items"]]
    assert len([i for i in ids if i.startswith("letter:")]) == 26 and "word:JAZZ" in ids and "lead-only" in ids
    for phase in ("dev", "final"):
        assert all(len(spec["variants"][phase][i]) == G.K_VARIANTS for i in ids)
    assert spec["variants"]["dev"] != spec["variants"]["final"]                  # separate variant sets
    for phase in ("dev", "final"):
        for vs in spec["variants"][phase].values():
            for v in vs:
                for k, (lo, hi) in G.RANGES.items():
                    assert lo <= v[k] <= hi


def test_letter_verdicts_and_no_grade():
    assert G.letter_verdict(["a", "a", "a", "a", "s"], "A") == "READABLE"
    assert G.letter_verdict(["a", "a", "a", "s", "s"], "A") == "NOT READABLE"
    assert G.letter_verdict(["a", "aa", "a", "a", "a"], "A") == "READABLE"           # 4 exact of 5
    assert G.letter_verdict(["a", "", "", "a", "a"], "A") == "NO GRADE"              # 2 empty > 1: out of domain
    assert G.letter_verdict(["", "a", "a", "a", "a"], "A") == "READABLE"


def fake_readings(spec, letter_reading=lambda c: c.lower()):
    r = {}
    for i in spec["items"]:
        if i["kind"] == "letter":
            r[i["id"]] = [letter_reading(i["text"])] * 5
        elif i["kind"] == "word":
            r[i["id"]] = [i["text"].lower()] * 5
        elif i["kind"] == "flip":
            r[i["id"]] = [i["orientation_of"].lower()] * 5
        elif i["kind"] == "frozen":
            r[i["id"]] = ["i" if i["text"] == "J" else "d"] * 5
        else:
            r[i["id"]] = [""] * 5
    return r


def test_verdicts_pass_and_each_control_fails():
    spec = G.make_spec()
    v = G.verdicts(fake_readings(spec), spec)
    assert not v["void"] and v["controls_passed"] and v["summary"]["readable"] == 22
    assert [c for c, x in v["letters"].items() if not x["graded"]] == ["D", "E", "O", "R"]
    assert all(v["letters"][c]["verdict"] == "NO GRADE (render path, GI-R)" for c in "DEOR")
    assert v["summary"]["graded_words"] == 21 and "MARY" in v["words_report_only"]["per_word"]
    assert v["words"]["cer"] == 0 and v["words"]["exact_share"] == 1
    r = fake_readings(spec, lambda c: "u" if c == "R" else c.lower())               # R -> U: report-only
    v = G.verdicts(r, spec)
    assert v["controls_passed"] and v["near_miss"]["R->U"]["graded"] is False and v["summary"]["not_readable"] == 0
    assert v["letters"]["R"]["report_only_verdict"] == "NOT READABLE"
    r = fake_readings(spec, lambda c: "r" if c == "U" else c.lower())               # U -> R: graded
    v = G.verdicts(r, spec)
    assert not v["near_miss"]["U->R"]["passed"] and not v["excluded_false_alarms"]["U"]["passed"]
    assert not v["controls_passed"]
    r = fake_readings(spec, lambda c: "e" if c == "C" else c.lower())               # a kept letter read as E: graded
    assert not G.verdicts(r, spec)["excluded_false_alarms"]["C"]["passed"]
    r = fake_readings(spec, lambda c: "n" if c == "M" else c.lower())               # M reads as its near-miss N
    v = G.verdicts(r, spec)
    assert not v["near_miss"]["M->N"]["passed"] and not v["controls_passed"] and v["letters"]["M"]["verdict"] == "NOT READABLE"
    assert not v["precision"]["n"]["passed"]
    r = fake_readings(spec)
    r["flip:H-as-U"] = ["h"] * 5
    assert not G.verdicts(r, spec)["flips"]["flip:H-as-U"]["passed"]
    r = fake_readings(spec)
    r["frozen:J"] = ["j"] * 5
    assert not G.verdicts(r, spec)["frozen"]["frozen:J"]["passed"]
    r = fake_readings(spec)
    r["lead-only"] = ["a"] * 5
    assert not G.verdicts(r, spec)["lead_only"]["passed"]


def test_silence_voids_the_grade():
    spec = G.make_spec()
    r = fake_readings(spec)
    for c in "ABCFGH":                                       # 6 of 43 graded items silent: 30 of 215 readings
        r[f"letter:{c}"] = [""] * 5
    v = G.verdicts(r, spec)
    assert v["void"] and v["letters"]["A"]["verdict"] == "NO GRADE"
    assert v["silence_share"] == pytest.approx(30 / 215)
    r = fake_readings(spec)
    for c in "DEOR":                                         # excluded letters silent: void through the all-items share
        r[f"letter:{c}"] = [""] * 5
    for w in ("MARY", "TOM", "BOB"):
        r[f"word:{w}"] = [""] * 5
    v = G.verdicts(r, spec)
    assert v["silence_share"] == 0 and v["silence_share_all_items"] == pytest.approx(35 / 310) and v["void"]


def test_word_stats_bootstrap_and_empty_excluded():
    s = G.word_stats({"MAN": ["man", "man", "mam", "", "man"], "TOM": ["tom"] * 5})
    assert s["cer"] == pytest.approx(1 / 27) and s["empty_share"] == pytest.approx(0.1)
    assert s["cer_hi"] >= s["cer"] and s["exact_share"] == pytest.approx(8 / 9)


def test_scope_check_refuses_non_selfie_renders():
    cam = json.loads(G.CAMERA_FILE.read_text())["camera"]
    G.check_selfie(cam, (720, 1280), cam)
    with pytest.raises(SystemExit, match="not a selfie"):
        G.check_selfie(None, (720, 1280), cam)
    with pytest.raises(SystemExit, match="frame size"):
        G.check_selfie(cam, (768, 768), cam)
    other = dict(cam, lens_mm=50.)
    with pytest.raises(SystemExit, match="pinned grading camera"):
        G.check_selfie(other, (720, 1280), cam)


def test_transfer_read_refuses_non_selfie_frames(tmp_path):
    T.selfie_scope_check(tmp_path, (720, 1280))
    with pytest.raises(SystemExit, match="out of v3-R's scope"):
        T.selfie_scope_check(tmp_path, (768, 768))
    cam = json.loads(G.CAMERA_FILE.read_text())["camera"]
    (tmp_path / "camera.json").write_text(json.dumps(dict(cam, lens_mm=20.)))
    with pytest.raises(SystemExit, match="lens_mm"):
        T.selfie_scope_check(tmp_path, (720, 1280))


def test_item_states_build_for_every_kind():
    spec = G.make_spec()
    v = spec["variants"]["dev"]
    for item in spec["items"]:
        if item["kind"] == "letter" and item["text"] not in "AJ":
            continue
        if item["kind"] == "word" and item["text"] != "JAZZ":
            continue
        st = G.item_state(item, v[item["id"]][0])
        assert len(st.timestamps) > 10
    from signtranslator.generation import fingerspelling as fs
    assert fs.LEAD_SECONDS == .40 and fs.LETTERS["J"].get("movement")      # patches are undone


def test_variant_camera_offsets_location_only():
    cam = json.loads(G.CAMERA_FILE.read_text())["camera"]
    c = G.variant_camera(cam, dict(camera_dx=.05, camera_dy=-.05, camera_dz=.1))
    assert np.allclose(np.subtract(c["location_source"], cam["location_source"]), [.05, -.05, .1])
    assert c["lens_mm"] == cam["lens_mm"] and (c["width"], c["height"]) == (720, 1280)


def test_declared_rule_needs_pins(tmp_path):
    f = tmp_path / "r.md"
    f.write_text("Status: DRAFT\n")
    with pytest.raises(SystemExit, match="not declared"):
        G.declared_rule("x", f)
    import hashlib
    f.write_text(f"Status: DECLARED\nCode digest: `{G.code_digest()}`\n")
    with pytest.raises(SystemExit, match="blender_version"):
        G.declared_rule(hashlib.sha256(f.read_bytes()).hexdigest(), f)


def test_supplementary_bounds_match_the_preregistration_and_sigma_rule():
    from scripts import fingerspelling_v3r_supplementary as S
    text = (ROOT / "reports" / "fingerspelling_v3r_supplementary.md").read_text()
    for needle in ("≥ 150", "≥ 0.70", "≤ 0.15", "≤ 0.10", "≤ 5%"):
        assert needle in text
    assert S.BOUNDS == dict(gi_r_lower_min=0.70, gi_r_gap_hi_max=0.15, gi_r_min_crops=150,
                            smooth_gap_hi_max=0.10, smooth_max_empty=0.05)
    rng = np.random.default_rng(0)
    smooth = np.cumsum(rng.normal(0, .001, (90, 21, 3)), axis=0) + rng.normal(0, .05, (1, 21, 3))
    noisy = smooth + rng.normal(0, .004, smooth.shape)
    out = S.authored_sigma([noisy], [smooth[::5]])
    assert out["source_step"] > out["authored_step"] and out["sigma_frames"] > 0
    assert out["grid"][str(out["sigma_frames"])] <= out["authored_step"]
