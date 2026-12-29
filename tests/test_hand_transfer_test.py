"""Hand-transfer adoption test: decision statistics, draw, digest coverage (no Blender, no reader)."""
from __future__ import annotations

import hashlib

from pathlib import Path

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
    pool += [dict(source="cache", shard="s", clip=100 + i, video_name=f"w{i}", person="few") for i in range(9)]
    a, b = H.draw(pool), H.draw(list(reversed(pool)))
    assert a == b and a["persons"] == 3 and all(v == 20 for v in a["per_person"].values()) and len(a["clips"]) == 60
    assert a["dropped"] == ["few"] and a["eligible_per_person"]["few"] == 9 and a["runs"] is False   # 3 < 18 persons
    many = [dict(source="cache", shard="s", clip=i, video_name=f"v{i}", person=f"p{i % 18}") for i in range(18 * 10)]
    assert H.draw(many)["runs"] is True and H.draw(many[:-1])["runs"] is False                     # one person at 9


def test_pool_constants_dedupe_e2ca():
    assert "aslfs2023:92" in H.CACHE_PERSONS_EXCLUDED and "e2ca" in H.FSBOARD_PERSONS
    assert H.CACHE_PERSONS_EXTRA == ("aslfs2023:47",)


def test_code_digest_covers_the_decision_and_the_fix(tmp_path):
    for f in ("signtranslator/hand_transfer/compensation.py", "scripts/hand_transfer_test.py", "scripts/hand_transfer_diag.py",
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


def test_declared_rule_refuses_a_draft(tmp_path):
    draft = tmp_path / "rule.md"
    draft.write_text(H.RULE_FILE.read_text().replace("Status: DECLARED", "Status: DRAFT"))
    with pytest.raises(SystemExit, match="not declared"):
        H.declared_rule(hashlib.sha256(draft.read_bytes()).hexdigest(), draft)


#: The commit the declared run executed (the rule's declaration commit); the merge into main afterwards brought main's
#: alphabet v3 (signtranslator/generation/fingerspelling.py, scripts/fingerspelling_render.py), so the live tree no
#: longer hashes to the pinned digest, by design: the finished run cannot be repeated on changed code.
DECLARED_COMMIT = "0addc30"


def test_the_rule_is_declared_2026_12_28_1404(tmp_path):
    import re
    import subprocess
    text = H.RULE_FILE.read_text()
    assert "Status: DECLARED 2026-12-28 14:04 UTC" in text
    assert hashlib.sha256(H.RULE_FILE.read_bytes()).hexdigest() == "406eabaa74ca804893cd6b92d0ef2f4c0b937d4c513bdd684d14808c05945b03"
    pinned = re.search(r"Code digest:\s*`([0-9a-f]{64})`", text).group(1)
    root = Path(H.ROOT)
    probe = subprocess.run(["git", "cat-file", "-e", f"{DECLARED_COMMIT}^{{commit}}"], cwd=root, capture_output=True)
    if probe.returncode != 0:                                      # a content-only archive (CI clean-archive) has no git history
        pytest.skip(f"git history with {DECLARED_COMMIT} is not available")
    for f in H.CODE_FILES:                                         # the code exactly as the declared run executed it
        blob = subprocess.run(["git", "show", f"{DECLARED_COMMIT}:{f}"], cwd=root, capture_output=True, check=True).stdout
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_bytes(blob)
    assert H.code_digest(tmp_path) == pinned
    with pytest.raises(SystemExit, match="differs"):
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


def test_persons_weigh_equally_and_only_listed_merges_count():
    rows = []
    for k in range(200):                                      # p0: many crops, no gain
        rows.append(dict(person="p0", letter="a", read=dict(source="a", today="a", fix="a")))
    for p in range(1, 4):                                     # three small persons: +0.5 gain each
        for k in range(4):
            rows.append(dict(person=f"p{p}", letter="a", read=dict(source="a", today="x" if k < 2 else "a", fix="a")))
    d = H.decide(rows)
    assert d["T1"]["mean"] == pytest.approx((0 + 0.5 * 3) / 4)              # per-person mean, not pooled (0.029)
    rows2 = [dict(person=f"p{p}", letter="e", read=dict(source="e", today="o", fix="o")) for p in range(5)]
    assert H.decide(rows2)["T2"]["mean_rate_today"] == 0                     # E -> O is not a thumb merge
    rows3 = [dict(person=f"p{p}", letter="s", read=dict(source="s", today="a", fix="s")) for p in range(5)]
    assert H.decide(rows3)["T2"]["mean_rate_today"] == pytest.approx(1.)


def test_t3_family_starts_at_20_crops():
    def rows(n):
        return [dict(person=f"p{k % 5}", letter="b", read=dict(source="b", today="b", fix="x" if k % 2 else "b"))
                for k in range(n)]
    assert "B" not in H.decide(rows(19))["T3"]["letters"]
    d = H.decide(rows(20))
    assert "B" in d["T3"]["letters"] and d["T3"]["family"] == 1


def test_missing_second_reader_does_not_block_and_declared_checks(tmp_path, monkeypatch):
    rows = [dict(r, read=r["read"]) for r in _rows()]
    for r in rows:
        r.pop("read_v2")
    d = H.decide(rows)
    assert d["V2"]["passed"] is None and d["adopt"]
    import hashlib
    rule = tmp_path / "rule.md"
    rule.write_text("Status: DECLARED\nCode digest: `" + "0" * 64 + "`\n")
    with pytest.raises(SystemExit, match="code digest"):
        H.declared_rule(hashlib.sha256(rule.read_bytes()).hexdigest(), rule)
    draw = tmp_path / "draw.json"
    draw.write_text('{"runs": false}')
    monkeypatch.setattr(H, "DRAW_FILE", draw)
    rule.write_text(f"Status: DECLARED\nCode digest: `{H.code_digest()}`\nDraw SHA-256: `{'1' * 64}`\n")
    with pytest.raises(SystemExit, match="draw SHA"):
        H.declared_rule(hashlib.sha256(rule.read_bytes()).hexdigest(), rule)
    rule.write_text(f"Status: DECLARED\nCode digest: `{H.code_digest()}`\nDraw SHA-256: `{hashlib.sha256(draw.read_bytes()).hexdigest()}`\n")
    with pytest.raises(SystemExit, match="does not run"):
        H.declared_rule(hashlib.sha256(rule.read_bytes()).hexdigest(), rule)


def test_marker_is_written_before_any_render(monkeypatch, tmp_path):
    import fingerspelling_render_transfer as T
    import render_pool
    import fingerspelling_l1 as L1
    order = []
    monkeypatch.setattr(H, "declared_rule", lambda sha: None)
    monkeypatch.setattr(H, "verify_holdout", lambda store: order.append("verify") or {})
    monkeypatch.setattr(L1, "r2_store", lambda: type("S", (), {"get": lambda self, k: b"{}"})())
    draw = tmp_path / "draw.json"
    draw.write_text('{"clips": [{"video_name": "v", "source": "cache"}], "runs": true}')
    monkeypatch.setattr(H, "DRAW_FILE", draw)
    monkeypatch.setattr(H, "load_source", lambda store, item, shards: order.append("load") or ({}, None, None, None, [0., 1.], "ab"))
    monkeypatch.setattr(T, "source_state", lambda *a, **k: (object(), {}))
    monkeypatch.setattr(T, "once_marker", lambda *a, **k: order.append("marker"))

    def stop(jobs, workers, log=None):
        order.append("render")
        assert {j["arm"] for j in jobs} == {"today", "fix"}
        raise RuntimeError("stop")
    monkeypatch.setattr(render_pool, "run", stop)
    args = type("A", (), dict(declared_sha="x", work_dir=str(tmp_path), workers=1, resume=False, blender="b"))()
    with pytest.raises(RuntimeError, match="stop"):
        H.run_declared(args)
    assert order.index("verify") < order.index("marker") < order.index("render")


def test_t2_decides_on_the_upper_bound_not_the_mean():
    rows = []
    for p in range(4):                                       # mean difference well below the bound, but noisy
        drop = 1.0 if p < 2 else 0.0
        for k in range(10):
            today = "a" if k < 5 else "s"                    # today: S read as A on half of the crops
            fix = "s" if (drop and k < 5) else today
            rows.append(dict(person=f"p{p}", letter="s", read=dict(source="s", today=today, fix=fix)))
    d = H.decide(rows)
    assert d["T2"]["mean"] < d["T2"]["bound"]                # the mean alone would pass
    assert d["T2"]["upper"] > d["T2"]["bound"] and not d["T2"]["passed"]


def test_holm_gets_the_family_alpha(monkeypatch):
    seen = {}
    real = H.holm
    monkeypatch.setattr(H, "holm", lambda p, alpha: seen.setdefault("alpha", alpha) and real(p, alpha))
    H.decide(_rows())
    assert seen["alpha"] == H.BOUNDS["alpha"] == 0.025


def test_eligibility_threshold_is_exactly_085():
    assert H.eligible_clip("abc", 3.0, 0.85) and not H.eligible_clip("abc", 3.0, 0.849)
    assert not H.eligible_clip("ab", 3.0, 1.0) and not H.eligible_clip("abc", 1.4, 1.0) and not H.eligible_clip("abc", 8.1, 1.0)


def test_holdout_verification_checks_count_size_and_md5(monkeypatch, tmp_path):
    import hashlib
    import json as _json
    import fsboard_holdout as FH
    lst = tmp_path / "list.json"
    rows = [dict(signer="fa10", study="dmk_v3", name=f"v{i}.mp4", bytes=100 + i, md5=f"{i:032x}", phrase_sha256="0") for i in range(3)]
    lst.write_text(_json.dumps(dict(rows=rows)))
    monkeypatch.setattr(FH, "LIST_FILE", lst)
    good = dict(videos=3, files={r["name"]: {} for r in rows}, list_sha256=hashlib.sha256(lst.read_bytes()).hexdigest())

    class Store:
        def __init__(self, m):
            self.m = m

        def get(self, key):
            return _json.dumps(self.m).encode()
    heads = {FH.VIDEO_PREFIX + r["name"]: dict(ContentLength=r["bytes"], ETag=f'"{r["md5"]}"') for r in rows}
    head = lambda key: heads.get(key, dict(ContentLength=0, ETag='""'))      # noqa: E731
    assert H.verify_holdout(Store(good), head)["verified"]
    with pytest.raises(SystemExit, match="every video"):
        H.verify_holdout(Store(dict(good, videos=2)), head)
    with pytest.raises(SystemExit, match="another list"):
        H.verify_holdout(Store(dict(good, list_sha256="0" * 64)), head)
    heads[FH.VIDEO_PREFIX + "v1.mp4"]["ETag"] = '"ffff"'
    with pytest.raises(SystemExit, match="size or MD5"):
        H.verify_holdout(Store(good), head)


def test_declared_rule_pins_the_avatar_digest(monkeypatch, tmp_path):
    import hashlib
    import rc_translate
    rule = tmp_path / "rule.md"
    rule.write_text(f"Status: DECLARED\nCode digest: `{H.code_digest()}`\n")
    monkeypatch.setattr(rc_translate, "avatar_code_digest", lambda: "0" * 64)
    with pytest.raises(SystemExit, match="avatar"):
        H.declared_rule(hashlib.sha256(rule.read_bytes()).hexdigest(), rule)
    assert H.AVATAR_CODE_DIGEST.startswith("5ea19db3")
