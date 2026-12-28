"""Hand-transfer adoption test: decision statistics, draw, digest coverage (no Blender, no reader)."""
from __future__ import annotations

import numpy as np
import pytest

from scripts import hand_transfer_test as H


def _rows(n_persons=21, gain=0.1, harm_letter=None, harm=0.0, merges_today=0.2, merges_fix=0.0, seed=0, v2_drop=0.0):
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_persons):
        for k in range(40):
            letter = "abcdefghist"[k % 11]
            base = rng.random() < 0.75
            today = letter if base else "x"
            fix = letter if (base or rng.random() < gain / 0.25) else "x"
            if letter == harm_letter and rng.random() < harm:
                fix = "x"
            if letter in "es" and rng.random() < merges_today:
                today = "n" if letter == "e" else "a"
            if letter in "es" and rng.random() < merges_fix:
                fix = "n" if letter == "e" else "a"
            v2f = letter if rng.random() > v2_drop else "x"
            rows.append(dict(person=f"p{p}", letter=letter, clip=f"c{p}-{k // 8}",
                             read=dict(source=letter, today=today, fix=fix),
                             read_v2=dict(source=letter, today=letter, fix=v2f)))
    return rows


def test_t_bounds_and_holm():
    b = H.t_bounds([0.1, 0.2, 0.3, 0.4])
    assert b["mean"] == pytest.approx(0.25) and b["lower"] < 0.25 < b["upper"]
    from scipy.stats import t
    assert b["lower"] == pytest.approx(0.25 - t.ppf(0.975, 3) * np.std([.1, .2, .3, .4], ddof=1) / 2)
    assert H.t_bounds([0.5])["lower"] is None
    assert H.holm({"a": 0.001, "b": 0.02, "c": 0.5}, 0.025) == {"a": True, "b": False, "c": False}
    assert H.holm({"a": 0.008, "b": 0.012}, 0.025) == {"a": True, "b": True}       # 0.008 <= .0125, 0.012 <= .025
    assert H.holm({"a": 0.013, "b": 0.0126}, 0.025) == {"a": False, "b": False}     # 0.0126 > 0.0125: stop
    assert H.harm_p([-0.2] * 5, -0.05) == 0. and H.harm_p([0.] * 5, -0.05) == 1.


def test_decide_adopts_a_clear_gain_and_rejects_harm():
    good = H.decide(_rows())
    assert good["T1"]["passed"] and good["T2"]["passed"] and good["T3"]["passed"] and good["V2"]["passed"] and good["adopt"]
    assert good["persons"] == 21 and good["T4_report_only"]["A"]["source"] == 1.0
    harmed = H.decide(_rows(harm_letter="h", harm=0.6))
    assert "H" in harmed["T3"]["harm"] and not harmed["T3"]["passed"] and not harmed["adopt"]
    flat = H.decide(_rows(gain=0.0))
    assert not flat["T1"]["passed"] and not flat["adopt"]
    no_merge_gain = H.decide(_rows(merges_fix=0.2))
    assert not no_merge_gain["T2"]["passed"] and not no_merge_gain["adopt"]
    v2harm = H.decide(_rows(v2_drop=0.3))
    assert not v2harm["V2"]["passed"] and not v2harm["adopt"]


def test_t2_bound_scales_with_todays_rate():
    d = H.decide(_rows())
    assert d["T2"]["bound"] == pytest.approx(-0.35 * d["T2"]["mean_rate_today"])


def test_draw_is_deterministic_and_capped():
    pool = [dict(source="cache", shard="s", clip=i, video_name=f"v{i}", person=f"p{i % 3}") for i in range(90)]
    a, b = H.draw(pool), H.draw(list(reversed(pool)))
    assert a == b and a["persons"] == 3 and all(v == 20 for v in a["per_person"].values()) and len(a["clips"]) == 60


def test_pool_constants_dedupe_e2ca():
    assert "aslfs2023:92" in H.CACHE_PERSONS_EXCLUDED and "e2ca" in H.FSBOARD_PERSONS
    assert H.CACHE_PERSONS_EXTRA == ("aslfs2023:47",)


def test_code_digest_covers_the_decision_and_the_fix(tmp_path):
    for f in ("signtranslator/avatar_render/hand_transfer.py", "scripts/hand_transfer_test.py", "scripts/hand_transfer_diag.py",
              "reports/hand_transfer_palm_model.json", "reports/hand_transfer_bone_ratios.json",
              "reports/fingerspelling_selfie_camera.json", "scripts/render_pool.py", "scripts/render_avatar.py"):
        assert f in H.CODE_FILES
    import shutil
    from pathlib import Path
    root = Path(H.ROOT)
    for f in H.CODE_FILES:
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(root / f, tmp_path / f)
    d0 = H.code_digest(tmp_path)
    assert d0 == H.code_digest()
    p = tmp_path / "reports/hand_transfer_bone_ratios.json"
    p.write_text(p.read_text() + " ")
    assert H.code_digest(tmp_path) != d0


def test_declared_rule_refuses_a_draft():
    with pytest.raises(SystemExit, match="not declared"):
        H.declared_rule("0" * 64)


def test_simulation_runs_on_development_shaped_rows():
    rows = []
    for r in _rows(n_persons=30):
        rows.append(dict(r, read=dict(V4=r["read"]["fix"], S3=r["read"]["today"], S0=r["read"]["source"]),
                         read_v2=dict(V4=r["read_v2"]["fix"], S3=r["read_v2"]["today"])))
    out = H.simulate(rows, persons_per_draw=21, clips_per_person=10, sims=20)
    assert out["sims"] == 20 and 0 <= out["adoption_probability"] <= 1 and out["dev_persons"] == 30


def test_no_change_declares_no_harm():
    rows = _rows(gain=0.0)
    for r in rows:
        r["read"]["fix"] = r["read"]["today"]
    d = H.decide(rows)
    assert d["T3"]["passed"] and d["T3"]["harm"] == [] and d["T3"]["family"] > 0
    assert all(v["mean"] == 0 for v in d["T3"]["letters"].values())


def test_anatomy_report_counts_violations_and_collisions():
    rest = np.zeros((21, 3))
    for f, x in zip(range(5), (0.5, 0.25, 0.0, -0.25, -0.5)):
        for k in range(4):
            rest[1 + 4 * f + k] = (x, 0.9 + 0.25 * k, 0.)
    straight = np.repeat(rest[None], 5, 0)
    r = H.anatomy_report(straight, rest)
    assert r["thumb_length_ratio"] == pytest.approx(1.) and r["joint_limit_violations"] == 0 and r["collision_frames"] == 0
    bent = straight.copy()
    bent[:, 8] = bent[:, 7] + np.array([0., -0.25, 0.])                   # index DIP folded back on itself: 180 degrees
    bent[:, 12, 0] = bent[:, 8, 0] = 0.1                                  # and two tips on top of each other
    r2 = H.anatomy_report(bent, rest)
    assert r2["joint_limit_violations"] >= 5 and r2["collision_frames"] == 5
