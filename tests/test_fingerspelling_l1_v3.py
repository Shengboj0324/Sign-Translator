"""L1 v3: extractor option, negative-set rules, synthetic positives, gates (DRAFT; v2 frozen)."""
from __future__ import annotations

import hashlib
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


# ---- library: forced alignment, spans, crops, holds, mix, Wilson ------------------------------------------------------

import itertools  # noqa: E402

import torch  # noqa: E402

from scripts import fingerspelling_l1 as L1  # noqa: E402
from scripts import fingerspelling_l1_v2 as V2  # noqa: E402
from scripts import fingerspelling_l1_v3 as V3  # noqa: E402
from scripts import fingerspelling_l1_v3_sets as S3  # noqa: E402
from signtranslator.data_engineering import fingerspelling_features as FF  # noqa: E402
from signtranslator.data_engineering import fingerspelling_v3 as F3  # noqa: E402
from signtranslator.data_engineering import fsboard as FSB  # noqa: E402
from tests.test_fingerspelling_l1 import synthetic_clip  # noqa: E402


def brute_force(lp, ids):
    best = None
    t_len, v = lp.shape
    for path in itertools.product(range(v), repeat=t_len):
        seq, prev = [], 0
        for k in path:
            if k != prev and k != 0:
                seq.append(k)
            prev = k
        if seq == list(ids):
            sc = sum(lp[t, k] for t, k in enumerate(path))
            if best is None or sc > best:
                best = sc
    return best


@pytest.mark.parametrize("seed,ids", [(0, [1, 2]), (1, [2, 2]), (2, [1, 3, 1]), (3, [3]), (4, [1, 1, 2])])
def test_forced_alignment_is_the_best_path(seed, ids):
    rng = np.random.default_rng(seed)
    lp = np.log(rng.dirichlet(np.ones(4) * 0.5, size=7))
    path = F3.forced_align(lp, ids)
    states = path
    # rebuild the label path from the token states (blank -> 0) and score it
    labels = [0 if k < 0 else ids[k] for k in states]
    score = sum(lp[t, k] for t, k in enumerate(labels))
    assert score == pytest.approx(brute_force(lp, ids))
    seq, prev_state = [], None
    for k in states:
        if k >= 0 and k != prev_state:
            seq.append(ids[k])
        prev_state = k
    assert seq == ids                                    # every token emitted once, in order


def test_forced_alignment_refuses_too_few_frames_and_handles_empty():
    lp = np.log(np.full((2, 4), 0.25))
    assert F3.forced_align(lp, [1, 1]) is None           # needs 3 frames (a blank between equal tokens)
    assert F3.forced_align(lp, []) == [-1, -1]


def test_token_spans_and_crop_windows_never_hold_a_neighbours_emission():
    rng = np.random.default_rng(5)
    for _ in range(50):
        n = int(rng.integers(1, 6))
        ids = [int(i) for i in rng.integers(1, 6, size=n)]
        lp = np.log(rng.dirichlet(np.ones(7), size=40))
        path = F3.forced_align(lp, ids)
        spans = F3.token_spans(path, lp, ids)
        for k, s in enumerate(spans):
            assert s["lo"] <= s["first"] <= s["peak"] <= s["last"] <= s["hi"]
            if k:
                assert spans[k - 1]["hi"] < s["lo"]                       # limits are disjoint
        i = int(rng.integers(n))
        j = int(rng.integers(i, n))
        a, b = F3.crop_window(spans, i, j, 10, 10)
        emitted = {path[t] for t in range(a, b + 1) if path[t] >= 0}
        assert emitted == set(range(i, j + 1))


def test_pick_crop_stays_inside_one_word():
    rng = np.random.default_rng(0)
    text = "ab cdef 12 ghi"
    runs = F3.word_runs(text)
    assert runs == [(0, 2), (3, 7), (11, 14)]
    singles = 0
    for _ in range(500):
        i, j = F3.pick_crop(text, rng, max_letters=6, p_single=0.4)
        assert any(a <= i <= j < b for a, b in runs)
        singles += i == j
    assert 0.3 < singles / 500 < 0.6
    assert F3.pick_crop("12 34", rng) is None


def test_held_letter_layout_noise_and_drops():
    rng = np.random.default_rng(0)
    t = 30
    pose = rng.normal(size=(t, 25, 3)).astype(np.float32)
    left = np.full((t, 21, 3), np.nan, dtype=np.float32)
    right = rng.normal(size=(t, 21, 3)).astype(np.float32) * 0.01 + 0.5
    times = np.arange(t) / 30.
    p, lft, r, tt = F3.held_letter(pose, left, right, times, 30., 0.1, 0.5, 0.8, 0.5, rng, noise_sd=0.02)
    before = int(np.sum((times >= 0.1 - 1e-6) & (times <= 0.5 + 1e-6)))
    after = int(np.sum((times > 0.5 + 1e-6) & (times <= 0.8 + 1e-6)))
    assert len(p) == before + 15 + after and np.all(np.diff(tt) > 0)
    held = r[before:before + 15]
    assert not np.allclose(held[0], held[1])                                 # per-frame noise
    assert np.allclose(np.nanmean(held, axis=0), right[15], atol=0.02)
    _, _, r2, _ = F3.held_letter(pose, left, right, times, 30., 0.1, 0.5, 0.8, 0.5, rng, drop_p=1.0)
    assert np.isnan(r2[before:before + 15]).all() and np.isfinite(r2[:before]).all()


def test_crop_landmarks_window():
    t = 20
    a = np.arange(t, dtype=np.float32)[:, None, None] * np.ones((t, 3, 3), dtype=np.float32)
    got = F3.crop_landmarks(a, a, a, np.arange(t) / 10., 10., 0.5, 1.0)
    assert got[0][:, 0, 0].tolist() == [5, 6, 7, 8, 9, 10] and got[3][0] == 0
    assert F3.crop_landmarks(a, a, a, None, 10., 0.5, 0.52) is None


def test_epoch_plan_counts_and_determinism():
    shares = dict(full=0.55, crop=0.15, held=0.10, neg_sign=0.09, neg_sign_h2s=0.03, neg_rest=0.05, no_hand=0.03)
    pools = dict(crop=80, held=80, neg_sign=7, neg_sign_h2s=3, neg_rest=20, no_hand=100)
    plan = F3.epoch_plan(100, pools, shares, np.random.default_rng(1))
    total = 100 / 0.55
    counts = {}
    for k, i in plan:
        counts[k] = counts.get(k, 0) + 1
        assert 0 <= i < (100 if k == "full" else pools[k])
    assert counts["full"] == 100
    for k, s in shares.items():
        if k != "full":
            assert counts[k] == round(total * s)
    assert sorted(i for k, i in plan if k == "full") == list(range(100))
    assert plan == F3.epoch_plan(100, pools, shares, np.random.default_rng(1))
    # a small pool is cycled through whole permutations, never one index far more often than another
    neg = [i for k, i in plan if k == "neg_sign"]
    assert max(neg.count(i) for i in range(7)) - min(neg.count(i) for i in range(7)) <= 1
    assert "neg_rest" not in {k for k, _ in F3.epoch_plan(100, dict(pools, neg_rest=0), shares, np.random.default_rng(1))}
    with pytest.raises(ValueError):
        F3.epoch_plan(100, pools, dict(shares, full=0.5), np.random.default_rng(1))


def test_wilson_bound_and_gx_threshold():
    assert F3.wilson_lower(66, 93) >= 0.60 > F3.wilson_lower(65, 93)
    assert F3.min_successes(93, 0.60) == 66
    assert F3.wilson_lower(0, 0) == 0.0
    # textbook value: 8 of 10 -> 0.4902
    assert F3.wilson_lower(8, 10) == pytest.approx(0.4902, abs=1e-3)


# ---- v3 command pieces ------------------------------------------------------------------------------------------------

def test_kind_of_and_negdev():
    assert V3.kind_of("123-APPLE:rest-start:swap") == "rest-start"
    assert V3.kind_of("a:b:whole:clean") == "whole"
    for bad in ("APPLE.mp4", "123-APPLE:middle:swap", "a:b:c"):
        with pytest.raises(ValueError):
            V3.kind_of(bad)
    items = [dict(participant=f"P{k}") for k in range(42) for _ in range(3)]
    nd = S3.negdev_participants(items)
    assert len(nd) == 6 and nd == S3.negdev_participants(list(reversed(items))) and all(p.startswith("aslc:P") for p in nd)
    v3 = dict(negatives=dict(dev_signers=6))
    assert V3.negdev_people(dict(negdev=dict(participants=nd)), v3) == set(nd)
    with pytest.raises(SystemExit, match="negative-dev"):
        V3.negdev_people(dict(negdev=dict(participants=nd[:5])), v3)
    with pytest.raises(SystemExit, match="negative-dev"):
        V3.negdev_people({}, v3)


def test_select_checkpoint_rule():
    h = [dict(epoch=1, dev_cer=0.10, dev_false_alarm=0.5), dict(epoch=3, dev_cer=0.12, dev_false_alarm=0.1),
         dict(epoch=5, dev_cer=0.11, dev_false_alarm=0.3), dict(epoch=7, dev_cer=0.11, dev_false_alarm=0.2),
         dict(epoch=9, dev_cer=0.01, dev_false_alarm=float("nan")), dict(step=9, loss=1.0)]
    assert V3.select_checkpoint(h, 0.3) == 6                 # epoch index 5 -> epoch-006 (tie on CER: the earlier)
    assert V3.select_checkpoint(h, 0.15) == 4
    assert V3.select_checkpoint(h, 0.05) is None             # none qualifies: the run FAILS (no fallback)
    assert V3.select_checkpoint([], 0.2) is None


def test_ctc_loss_v3_weighs_empty_targets_as_one_token():
    lp = torch.log_softmax(torch.zeros(2, 5, 6), -1)
    lens = torch.tensor([5, 5])
    a = V3.ctc_loss_v3(lp, lens, [[], []])
    one = V3.ctc_loss_v3(lp[:1], lens[:1], [[]])
    assert float(a) == pytest.approx(float(one))              # mean per empty item, not a sum
    mixed = V3.ctc_loss_v3(lp, lens, [[1, 2], []])
    full = torch.nn.functional.ctc_loss(lp.transpose(0, 1), torch.tensor([1, 2]), lens, torch.tensor([2, 0]),
                                        reduction="sum", zero_infinity=True)
    assert float(mixed) == pytest.approx(float(full) / 3)


def test_letter_reads():
    r = V3.letter_reads(["a", "ab", "", "c", "b"], ["a", "a", "b", "c", "b"])
    assert r["correct"] == 3 and r["clips"] == 5 and r["exactly_one_share"] == pytest.approx(0.6)
    assert r["per_letter"]["a"] == dict(correct=1, clips=2)


def good_v3():
    letters = {c: dict(count=100, recall=0.9, precision=0.9) for c in "abcdefghijklmnopqrstuvwxyz"}
    ctl = dict(no_hand=dict(cer=1.0, letters_per_clip=0.1), constant=dict(cer=1., letters_per_clip=0.0),
               still=dict(cer=0.9, letters_per_clip=3.0), shuffled=dict(cer=1.1), distractor=dict(cer=0.11),
               distractor_raised=dict(cer=0.12), rest_hand=dict(letters_per_clip=0.2),
               frozen_shape=dict(letters_per_clip=1.0))
    fa = lambda v: dict(clean=dict(items=1600, letters_per_item=v), swap=dict(items=1600, letters_per_item=v))  # noqa
    return dict(letters_only=dict(person_t=dict(hi=0.15)), in_domain=dict(cer=0.10), per_letter=letters,
                controls=ctl, chance_cer=1.0, slow_rate=dict(clips=200, cer=0.12, cer_unstretched_same_clips=0.10),
                fast_rate=dict(cer=0.15), alignment_test=dict(clips=1000, usable=800),
                held_peak=dict(clips=500, letters_per_clip=1.0, correct_share=0.8,
                               person_t=dict(letters_per_clip=dict(hi=1.1), correct_share=dict(lo=0.75))),
                gi=dict(clips=900, wilson_lower=0.85, person_t=dict(accuracy=dict(lo=0.82))),
                gx=dict(clips=93, wilson_lower=0.65, exactly_one_share=0.9,
                        by_source=dict(asllvd=dict(accuracy=0.7), wlasl=dict(accuracy=0.6))),
                gf=dict(aslc_rest=fa(0.05), aslc_lex=fa(0.2), aslc_lex_visible=fa(0.25)),
                g0=dict(clips_in_bounds=120, gap_hi=0.03, cer_ours_hi=0.20))


@pytest.mark.parametrize("path,value,gate", [
    (("letters_only", "person_t", "hi"), 0.3, "G1"), (("controls", "no_hand", "letters_per_clip"), 0.6, "G3a"),
    (("controls", "constant", "letters_per_clip"), 0.3, "G3a_constant"),
    (("held_peak", "person_t", "letters_per_clip", "hi"), 1.21, "G3b_held"),
    (("held_peak", "person_t", "correct_share", "lo"), 0.69, "G3b_held"),
    (("held_peak", "clips"), 199, "G3b_held"), (("alignment_test", "usable"), 699, "G3b_held"),
    (("alignment_test", "usable"), 699, "GI"), (("controls", "shuffled", "cer"), 0.7, "G3c"),
    (("controls", "distractor", "cer"), 0.2, "G3e"), (("controls", "rest_hand", "letters_per_clip"), 0.6, "G3f"),
    (("controls", "frozen_shape", "letters_per_clip"), 1.3, "G3g_frozen"), (("fast_rate", "cer"), 0.25, "G4b"),
    (("slow_rate", "cer"), 0.25, "G4"), (("slow_rate", "clips"), 99, "G4"),
    (("gi", "person_t", "accuracy", "lo"), 0.79, "GI"), (("gi", "clips"), 199, "GI"),
    (("gx", "wilson_lower"), 0.59, "GX"), (("gx", "exactly_one_share"), 0.84, "GX"), (("gx", "clips"), 92, "GX"),
    (("gx", "by_source", "asllvd", "accuracy"), 0.49, "GX"), (("gx", "by_source", "wlasl", "accuracy"), 0.49, "GX"),
    (("gf", "aslc_lex_visible", "clean", "letters_per_item"), 0.31, "GF_lex_visible"),
    (("gf", "aslc_lex_visible", "clean", "items"), 1499, "GF_lex_visible"),
    (("gf", "aslc_rest", "clean", "letters_per_item"), 0.11, "GF_rest"),
    (("gf", "aslc_rest", "clean", "items"), 999, "GF_rest"),
    (("gf", "aslc_lex", "clean", "letters_per_item"), 0.31, "GF_lex"),
    (("gf", "aslc_lex", "swap", "letters_per_item"), 0.05, "style_pair"),
    (("g0", "gap_hi"), 0.06, "G0"), (("g0", "cer_ours_hi"), 0.31, "G0"), (("g0", "clips_in_bounds"), 49, "G0")])
def test_gates_v3_each_criterion(path, value, gate):
    r = good_v3()
    assert V3.gates_v3(r)["all_passed"], V3.gates_v3(r)["passed"]
    node = r
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    out = V3.gates_v3(r)
    assert not out["passed"][gate] and not out["all_passed"]


def test_gates_v3_missing_inputs_fail_and_reports_carry_no_verdict():
    r = good_v3()
    for k in ("gi", "gx", "gf", "g0", "held_peak"):
        r[k] = None
    out = V3.gates_v3(r)
    for g in ("GI", "GX", "GF_rest", "GF_lex", "GF_lex_visible", "style_pair", "G0", "G3b_held"):
        assert not out["passed"][g]
    r = good_v3()
    r["gi"]["wilson_lower"] = 0.5                                          # Wilson is report: GI gates the person bound
    r["held_peak"]["letters_per_clip"] = 5.0                               # the pooled point is report too
    assert V3.gates_v3(r)["all_passed"]
    r["alignment_test"] = None
    assert not V3.gates_v3(r)["passed"]["GI"] and not V3.gates_v3(r)["passed"]["G3b_held"]
    r = good_v3()
    r["gf"]["aslc_lex"]["clean"]["letters_per_item"] = float("nan")
    assert not V3.gates_v3(r)["passed"]["GF_lex"]
    r = good_v3()
    r["report_fleurs"] = dict(term_cer=0.9)
    r["report_g5"] = dict(hi=0.9)
    r["controls"]["still"]["letters_per_clip"] = 9.0                      # v2's still control: report only in v3
    assert V3.gates_v3(r)["all_passed"]
    assert not {"G5", "G5F"} & set(V3.gates_v3(r)["passed"])


def test_g3_v3_bounds_are_the_design():
    g = V3.GATES_V3
    assert (g["g3b_held_max_letters"], g["g3g_frozen_max_letters"], g["gx_min_lower"], g["gi_min_lower"]) == (1.2, 1.2, 0.6, 0.8)
    assert (g["gf_rest_max_letters"], g["gf_lex_max_letters"], g["style_pair_max_rise"]) == (0.1, 0.3, 0.1)
    assert (g["usable_min_share"], g["gx_min_source_accuracy"], g["gf_lex_visible_max_letters"],
            g["gf_lex_visible_min_items"]) == (0.70, 0.5, 0.3, 1500)
    assert (V3.LEX_VISIBLE_SHARE, V3.LEX_VISIBLE_MIN_FRAMES, V3.HOLD_MAX_DISTANCE_FRAMES) == (0.8, 15, 1)


# ---- declaration, separation, pins ------------------------------------------------------------------------------------

def test_v3_needs_its_own_declared_rule(tmp_path):
    assert V3.RULE_FILE != V2.RULE_FILE and V3.RUN_PREFIX != V2.RUN_PREFIX
    with pytest.raises(SystemExit, match="missing|not declared"):
        V3.declared_rule(tmp_path / "none.md")
    rule = tmp_path / "r.md"
    rule.write_text("Status: DRAFT\n")
    with pytest.raises(SystemExit, match="not declared"):
        V3.declared_rule(rule)
    rule.write_text(f"Status: DECLARED\nCode digest: `{'0' * 64}`\n")
    with pytest.raises(SystemExit, match="Code digest"):
        V3.declared_rule(rule)
    rule.write_text(f"Status: DECLARED\nCode digest: `{V3.code_digest()}`\n")
    sha = hashlib.sha256(rule.read_bytes()).hexdigest()
    assert V3.declared_rule(rule, sha) == sha
    with pytest.raises(SystemExit, match="SHA-256"):
        V3.declared_rule(rule, "f" * 64)
    with pytest.raises(SystemExit):                       # v2's declared rule pins v2's code, not v3's
        V3.declared_rule(V2.RULE_FILE)


def test_code_files_exist_and_pin_v2_and_the_sets():
    for f in V3.CODE_FILES:
        assert (ROOT / f).exists(), f
    for f in ("scripts/fingerspelling_l1_v2.py", "reports/fingerspelling_l1_v3_sets.json",
              "reports/fingerspelling_l1_v3_gx_selection.json", "signtranslator/data_engineering/fingerspelling_v3.py"):
        assert f in V3.CODE_FILES


class Store:
    def __init__(self, objects=None):
        self.objects = dict(objects or {})

    def exists(self, key):
        return key in self.objects

    def get(self, key):
        return self.objects[key]

    def list(self, prefix):
        return [k for k in self.objects if k.startswith(prefix)]


def test_load_set_checks_every_shard(tmp_path):
    a, b = b"one", b"two"
    man = dict(sets={"x/swap": [dict(key="k1", sha256=hashlib.sha256(a).hexdigest()),
                                dict(key="k2", sha256=hashlib.sha256(b).hexdigest())]})
    assert V3.load_set(Store(dict(k1=a, k2=b)), "x/swap", man) == [a, b]
    with pytest.raises(SystemExit, match="pin"):
        V3.load_set(Store(dict(k1=a, k2=b"tampered")), "x/swap", man)
    with pytest.raises(SystemExit, match="not pinned"):
        V3.load_set(Store(), "y/swap", man)


def test_preflight_refuses_before_any_read():
    run = f"{V3.RUN_PREFIX}/runs/r"
    with pytest.raises(SystemExit, match="best.json"):
        V3.preflight(Store(), {}, run)
    objs = {f"{run}/best.json": json.dumps(dict(best_epoch=3)).encode()}
    with pytest.raises(SystemExit, match="checkpoint"):
        V3.preflight(Store(objs), {}, run)
    objs[f"{run}/checkpoints/epoch-003.pt"] = b"x"
    objs[V3.V2_CHECKPOINT_KEY] = b"not the v2 checkpoint"
    with pytest.raises(SystemExit, match="v2 checkpoint"):
        V3.preflight(Store(objs), {}, run)


def test_validate_runs_preflight_before_the_once_only_marker(monkeypatch):
    import argparse
    written = []
    monkeypatch.setattr(V3, "declared_rule", lambda **kw: "r" * 64)
    monkeypatch.setattr(V3.V2, "localise", lambda cfg, split_dir: dict(route="A"))
    monkeypatch.setattr(V3.L1, "load_config", lambda path: dict(data={}))
    monkeypatch.setattr(V3, "check_run", lambda *a, **k: None)
    monkeypatch.setattr(V3.L1, "r2_store", lambda: Store({f"{V3.RUN_PREFIX}/runs/r1/manifest.json": b"{}"}))
    monkeypatch.setattr(V3.L1, "put_or_fail", lambda store, key, payload: written.append(key) or "written")

    def refuse(*a, **k):
        raise SystemExit("ALERT preflight: refused")
    monkeypatch.setattr(V3, "preflight", refuse)
    args = argparse.Namespace(config="c", run="r1", declared_sha="r" * 64, split_dir="s", device="cpu", out_dir="o")
    with pytest.raises(SystemExit, match="preflight"):
        V3.cmd_validate(args)
    assert not written


def test_validate_reads_once(monkeypatch):
    import argparse
    monkeypatch.setattr(V3, "declared_rule", lambda **kw: "r" * 64)
    monkeypatch.setattr(V3.V2, "localise", lambda cfg, split_dir: {})
    monkeypatch.setattr(V3.L1, "load_config", lambda path: dict(data={}))
    monkeypatch.setattr(V3.L1, "r2_store", lambda: Store({f"{V3.RUN_PREFIX}/runs/r1/validation/started.json": b"{}"}))
    args = argparse.Namespace(config="c", run="r1", declared_sha="r" * 64, split_dir="s", device="cpu", out_dir="o")
    with pytest.raises(SystemExit, match="once"):
        V3.cmd_validate(args)


def test_preflight_checks_gx_against_the_committed_selection(monkeypatch, tmp_path):
    clips = [synthetic_clip(k, 20, prompt="a", signer="s", study="asllvd", split="gate") for k in range(3)]
    gx = FSB.pack_clips(clips, "l1v3gx-gate.arrow-00000-of-00001", "x")
    run = f"{V3.RUN_PREFIX}/runs/r"
    v2ck = b"v2"
    monkeypatch.setattr(V3, "V2_CHECKPOINT_SHA256", hashlib.sha256(v2ck).hexdigest())
    sets = dict(sets={}, gx=dict(key="gx", sha256=hashlib.sha256(gx).hexdigest()))
    monkeypatch.setattr(V3, "sets_manifest", lambda path=None: sets)
    objs = {f"{run}/best.json": json.dumps(dict(best_epoch=3)).encode(), f"{run}/checkpoints/epoch-003.pt": b"x",
            V3.V2_CHECKPOINT_KEY: v2ck, "gx": gx}
    with pytest.raises(SystemExit, match="committed selection"):
        V3.preflight(Store(objs), {}, run)


def test_job_order():
    job = (ROOT / "runpod" / "fleet" / "fingerspelling_l1_v3.sh").read_text()
    assert "reports/fingerspelling_instrument_rule_v3.md" in job and "fingerspelling_l1_v2.sh" not in job
    assert job.index("fetch-split") < job.index("smoke --config") < job.index("start --config") \
        < job.index("align --config") < job.index("train --config")
    assert job.index("preflight --config") < job.index("validate --config")
    assert job.index("code-digest") < job.index("fetch-split")


# ---- the item mix end to end on synthetic corpora --------------------------------------------------------------------

def v3_cfg():
    return json.loads((ROOT / "configs" / "fingerspelling" / "l1_v3_draft.json").read_text())


def synthetic_negatives(n=6, handless_rest_end=False):
    clips = []
    for k in range(n):
        for kind in ("whole", "rest-start", "rest-end"):
            c = synthetic_clip(100 + k, 40 if kind == "whole" else 15, prompt="", signer=f"P{k}", study="aslc")
            c.video_name = f"{k}-SIGN:{kind}:swap"
            c.prompt = ""
            if handless_rest_end and kind == "rest-end":
                c.left[:] = np.nan
                c.right[:] = np.nan
            clips.append(c)
    return FSB.pack_clips(clips, "l1v3aslctrain-train.arrow-00000-of-00001", "x")


def test_v3_items_build_every_kind_with_the_right_targets():
    cfg = v3_cfg()
    d = dict(max_frames=768, min_present_share=0.25, features="v2", joints=21, release_layout="refuse",
             lowpass_hz=12.0)
    clips = [synthetic_clip(k, 60, prompt=["abc de", "fgh", "ij\u00e9 k"][k % 3], signer=f"s{k}", study="aslfs2023")
             for k in range(60)]
    corpus = L1.Corpus([FSB.pack_clips(clips, "aslfs2023-train.arrow-00000-of-00001", "x")], {"train", "dev"}, d,
                       fixed_split="train")
    train = corpus.entries
    alignment = {f"{e.shard}:{e.clip}": dict(spans=V3.uniform_spans(e.frames, len(e.ids)), frames=e.frames,
                                             reading_cer=0.0) for e in train}
    v3 = cfg["v3"]
    neg = V3.Negatives(dict(aslc_train=[synthetic_negatives()], h2s_train_c02=[synthetic_negatives(2)]), d, v3, set())
    assert neg.counts() == dict(neg_sign=6, neg_sign_h2s=6, neg_rest=12, dev=0, dev_rest=0, rest_without_hand_dropped=0)
    items = V3.V3Items(corpus, train, alignment, neg, cfg["augment"], v3, 0)
    items.new_epoch(0, np.random.default_rng(0))
    seen = {}
    for k in range(len(items)):
        kind, i = items.plan[k]
        x, ids, flag = items[k]
        assert x.shape[1] == FF.feature_dim_v2(21) and len(x) <= d["max_frames"]
        text = "".join(V3.L1.encode_prompt(ch)[0] and ch for ch in "")
        if kind in ("neg_sign", "neg_sign_h2s", "neg_rest", "no_hand"):
            assert ids == []
        elif kind == "held" and flag != L1.CHECK_LABEL_DROPPED:
            assert len(ids) == 1
        elif kind == "crop" and flag != L1.CHECK_LABEL_DROPPED:
            prompt = train[items.aligned[i]].ids
            assert 1 <= len(ids) <= 6 and any(prompt[a:a + len(ids)] == ids for a in range(len(prompt)))
        seen[kind] = seen.get(kind, 0) + 1
        del text
    assert set(seen) == set(F3.KINDS)
    assert seen["full"] == len(train)


def test_negdev_items_leave_training():
    cfg = v3_cfg()
    d = dict(max_frames=768, min_present_share=0.25, features="v2", joints=21, release_layout="refuse")
    dev = {f"aslc:P{k}" for k in range(6)}
    neg = V3.Negatives(dict(aslc_train=[synthetic_negatives()], h2s_train_c02=[synthetic_negatives(2)]), d, cfg["v3"],
                       dev)
    c = neg.counts()
    assert c["neg_sign"] == 0 and c["neg_rest"] == 0 and c["dev"] == 6 and c["dev_rest"] == 12  # lexical vs rest dev
    assert c["neg_sign_h2s"] == 6                               # How2Sign is never in the negative dev set
    # rest segments without the hand in the (swapped) training extraction are not rest negatives
    neg = V3.Negatives(dict(aslc_train=[synthetic_negatives(handless_rest_end=True)]), d, cfg["v3"], {"aslc:P0"})
    c = neg.counts()
    assert c["neg_rest"] == 5 and c["dev_rest"] == 1 and c["rest_without_hand_dropped"] == 6 and c["dev"] == 1


def test_held_peak_control_holds_the_middle_letter_peak():
    d = dict(max_frames=768, min_present_share=0.25, features="v2", joints=21, release_layout="refuse")
    clips = [synthetic_clip(0, 60, prompt="abc", signer="s", study="aslfs2023")]
    corpus = L1.Corpus([FSB.pack_clips(clips, "aslfs2023-train.arrow-00000-of-00001", "x")], {"train"}, d,
                       fixed_split="train")
    e = corpus.entries[0]
    spans = V3.uniform_spans(e.frames, 3)
    x, letter = V3.held_peak_control(corpus, e, spans)
    assert letter == "b" and len(x) == e.frames
    sl = FF.feature_slices_v2(21)
    assert np.allclose(x[:, sl["hand"]], x[0, sl["hand"]], atol=1e-5) and np.allclose(x[:, sl["hand_velocity"]], 0, atol=1e-5)


# ---- set selection rules ---------------------------------------------------------------------------------------------

def test_lexical_class_rules():
    lex = {"A1": {"FingerspelledLoanSign.2.0": "0", "Initialized.2.0": "0", "LexicalClass": "Noun"},
           "A2": {"FingerspelledLoanSign.2.0": "1", "Initialized.2.0": "0", "LexicalClass": "Noun"},
           "A3": {"FingerspelledLoanSign.2.0": "0", "Initialized.2.0": "1", "LexicalClass": "Verb"},
           "A4": {"FingerspelledLoanSign.2.0": "0", "Initialized.2.0": "0", "LexicalClass": "Name"}}
    row = lambda g, c: {"Gloss": g, "ASL-LEX Code": c}  # noqa: E731
    assert S3.lexical_class(row("APPLE", "A1"), lex) == "lexical"
    assert S3.lexical_class(row("SOCCER2", "A1"), lex) == "lexical"          # a variant digit is not a number
    assert S3.lexical_class(row("JOB", "A2"), lex) == "excluded"             # fingerspelled loan sign
    assert S3.lexical_class(row("FAMILY", "A3"), lex) == "lettershape"       # initialized
    assert S3.lexical_class(row("BOSTON", "A4"), lex) == "lettershape"       # a name
    for g in ("A", "B1", "#JOB", "FSJOB", "TWO", "TWENTY1", "HUNDRED"):
        assert S3.lexical_class(row(g, "A1"), lex) == "excluded", g
    assert S3.lexical_class(row("APPLE", "missing"), lex) == "excluded"


@pytest.mark.parametrize("text,ok", [("how are you today", True), ("I think it is fine", True),
                                     ("we went to Boston", False), ("call the FBI", False), ("it costs 5 dollars", False),
                                     ("ask dr. smith", False), ("Today is good", True), ("I'm here", True)])
def test_no_name_or_number(text, ok):
    assert S3.no_name_or_number(text) is ok


def test_signer_split_and_rest_cuts():
    picks = [S3.gate_participant(f"P{k}") for k in range(52)]
    assert picks == [S3.gate_participant(f"P{k}") for k in range(52)] and 0 < sum(picks) < 52
    h = np.zeros((40, 553, 3), dtype=np.float32)
    t = np.arange(40) / 30.
    cuts = S3.cut_rest(h, t)
    assert [c[0] for c in cuts] == ["rest-start", "rest-end"] and all(len(c[1]) == 15 for c in cuts)
    assert np.allclose(cuts[1][2], t[25:])
    assert len(S3.cut_rest(h[:20], t[:20])[0][1]) == 10 and S3.cut_rest(h[:3], t[:3]) == []


def test_select_keeps_gate_signers_out_of_training():
    lex = {"A1": {"FingerspelledLoanSign.2.0": "0", "Initialized.2.0": "0", "LexicalClass": "Noun"}}
    rows = [{"Participant ID": f"P{p}", "Video file": f"{p}-{k}.mp4", "Gloss": "APPLE", "ASL-LEX Code": "A1"}
            for p in range(52) for k in range(5)]
    h2s = [dict(SENTENCE_NAME=f"s{k}", SENTENCE="how are you") for k in range(10)]
    comp = {f"s{k}": ("c02" if k < 6 else "c04" if k < 8 else "c00") for k in range(10)}
    out = S3.select(rows, lex, h2s, comp)
    train = {r["participant"] for r in out["sets"]["aslc_train"]}
    gate = {r["participant"] for r in out["sets"]["aslc_gate"]}
    assert train and gate and not train & gate
    assert all(S3.gate_participant(p) for p in gate) and not any(S3.gate_participant(p) for p in train)
    assert len(out["sets"]["h2s_train_c02"]) == 6 and len(out["sets"]["h2s_report_c04"]) == 2


def test_flores2m_selection_from_glosses():
    recs = [dict(sign=f"2m:dev/dev_{k}_0", source=dict(gloss=("NAME V-A-L-V-E here" if k < 3 else "no spelling here"),
                                                        URL=f"u{k // 2}"), continuous=dict(seconds=10.))
            for k in range(10)]
    rows = S3.flores2m_select(dict(records=recs))
    assert len(rows) == 6 and sum(1 for r in rows if r["terms"]) == 3
    assert [r["terms"] for r in rows if r["terms"]][0] == ["valve"]


def test_gx_records_follow_the_committed_rule():
    asllvd = dict(records=[dict(gloss=dict(label=lab), source=dict(camera=cam), sign=f"s{k}", performer_sha256="p" * 64)
                           for k, (lab, cam) in enumerate([("A", 1), ("B", 2), ("AB", 1), ("c", 1)])])
    wlasl = dict(records=[dict(gloss=dict(label=lab), sign=f"w{k}", performer_sha256="q" * 64,
                               source=dict(zip_key="z", member=f"m{k}")) for k, lab in enumerate(["a", "A", "ab"])])
    rows = S3.gx_records(asllvd, wlasl)
    assert [(r["study"], r["letter"]) for r in rows] == [("asllvd", "a"), ("wlasl", "a")]


def test_hold_frame_is_one_after_the_peak_within_the_limit():
    assert V3.HOLD_OFFSET_FRAMES == 1
    assert V3.hold_frame(dict(peak=10, hi=20)) == 11 and V3.hold_frame(dict(peak=10, hi=10)) == 10
    probe = json.loads((ROOT / "reports" / "fingerspelling_l1_v3_alignment_probe.json").read_text())
    acc = probe["peak_is_on_the_handshape"]["accuracy_by_shift"]
    assert max(acc, key=acc.get) == str(V3.HOLD_OFFSET_FRAMES)


# ---- end to end on synthetic data: align, train, the validation readers ----------------------------------------------

class LocalStore:
    def __init__(self, root):
        self.root = Path(root)

    def exists(self, key):
        return (self.root / key).exists()

    def get(self, key):
        return (self.root / key).read_bytes()

    def list(self, prefix):
        return sorted(str(p.relative_to(self.root)) for p in self.root.rglob("*") if p.is_file()
                      and str(p.relative_to(self.root)).startswith(prefix))


def tiny_model(input_dim, seed=0):
    from signtranslator.models import fingerspelling_ctc as M
    torch.manual_seed(seed)
    return M.FingerspellingCTC(M.CTCConfig(input_dim=input_dim, dim=16, layers=1, heads=2, ff_mult=2, conv_kernel=3,
                                           dropout=0.0, max_frames=768)).eval()


def synthetic_setup(tmp_path):
    d = dict(max_frames=768, min_present_share=0.25, features="v2", joints=21, release_layout="refuse",
             lowpass_hz=12.0, heldout_persons=str(tmp_path / "heldout.json"))
    (tmp_path / "heldout.json").write_text(json.dumps(["fsboard:ffff"]))
    clips = [synthetic_clip(k, 60, prompt=["abc de", "fgh", "ij k"][k % 3], signer=f"s{k}", study="aslfs2023")
             for k in range(40)]
    pos = FSB.pack_clips(clips, "aslfs2023-train.arrow-00000-of-00001", "x")
    corpus = L1.Corpus([pos], {"train", "dev"}, d, fixed_split=None)
    assert {e.split for e in corpus.entries} == {"train", "dev"}
    manifest = dict(cache=[dict(key="pos", sha256=hashlib.sha256(pos).hexdigest(), bytes=len(pos))], sets={})
    store = LocalStore(tmp_path / "r2")
    sets = dict(sets={}, clips={})
    for name, blob in (("aslc_train/swap", synthetic_negatives()), ("h2s_train_c02/swap", synthetic_negatives(2))):
        key = f"sets/{name}/0.npz"
        (store.root / key).parent.mkdir(parents=True, exist_ok=True)
        (store.root / key).write_bytes(blob)
        sets["sets"][name] = [dict(key=key, sha256=hashlib.sha256(blob).hexdigest())]
    return d, corpus, manifest, store, sets


def test_align_then_train_end_to_end(tmp_path, monkeypatch):
    import argparse
    d, corpus, manifest, store, sets = synthetic_setup(tmp_path)
    cfg = v3_cfg()
    cfg["model"] = cfg["smoke"]["model"]
    cfg["train"].update(epochs=2, eval_every_epochs=1, workers=0, frames_per_batch=4096, budget_hours=1.0,
                        warmup_steps=2)
    sets["negdev"] = dict(participants=["aslc:P0", "aslc:P1", "aslc:P2", "aslc:Q1", "aslc:Q2", "aslc:Q3"])
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(V3, "declared_rule", lambda **kw: "r" * 64)
    monkeypatch.setattr(V3.V2, "localise", lambda c, s: d)
    monkeypatch.setattr(V3.V2, "check_split_dir", lambda s: {"x.json": "0" * 64})
    monkeypatch.setattr(V3.L1, "r2_store", lambda: store)
    monkeypatch.setattr(V3, "positives_corpus", lambda st, dd, aug: (corpus, manifest))
    monkeypatch.setattr(V3, "sets_manifest", lambda path=None: sets)
    monkeypatch.setattr(V3, "load_v2_checkpoint", lambda st, dev: tiny_model(corpus.input_dim()))
    args = argparse.Namespace(config=str(tmp_path / "cfg.json"), run="t0", declared_sha="r" * 64, split_dir="s",
                              device="cpu", out_dir=str(tmp_path / "out"))
    assert V3.cmd_align(args) == 0
    monkeypatch.setattr(V3, "positives_corpus", lambda *a: pytest.fail("a second align must refuse before reading"))
    with pytest.raises(SystemExit, match="exists: an alignment is written once"):
        V3.cmd_align(args)
    monkeypatch.setattr(V3, "positives_corpus", lambda st, dd, aug: (corpus, manifest))
    a = json.loads(__import__("gzip").decompress(store.get(V3.alignment_key("t0"))))
    n_train = sum(e.split == "train" for e in corpus.entries)
    assert a["split"] == "train" and a["clips"] == n_train == len(a["entries"])      # training clips only
    assert set(a["entries"]) == {f"{e.shard}:{e.clip}" for e in corpus.entries if e.split == "train"}
    assert a["cache_digest"] == V3.cache_digest(manifest)
    # a random tiny "v2" reads nothing within CER 0.2: no crops or holds, so train refuses rather than drop the kinds
    with pytest.raises(SystemExit, match="usable alignment"):
        V3.cmd_train(args)
    good = lambda m, c, ents, dev: dict(entries={f"{e.shard}:{e.clip}": dict(  # noqa: E731
        spans=V3.uniform_spans(e.frames, len(e.ids)), frames=e.frames, reading_cer=0.0) for e in ents}, unalignable=0)
    monkeypatch.setattr(V3, "align_entries", good)
    # a bound no epoch meets: the run FAILS and records it (no near-silent fallback)
    args.run = "t2"
    args.out_dir = str(tmp_path / "out2")
    cfg["v3"]["selection"]["max_dev_false_alarm_letters"] = -1.0
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    assert V3.cmd_align(args) == 0
    with pytest.raises(SystemExit, match="FAILED its checkpoint rule"):
        V3.cmd_train(args)
    failed = json.loads(store.get(f"{V3.RUN_PREFIX}/runs/t2/best.json"))
    assert failed["best_epoch"] is None and failed["status"].startswith("FAILED")
    with pytest.raises(SystemExit, match="checkpoint"):
        V3.preflight(store, d, f"{V3.RUN_PREFIX}/runs/t2")
    cfg["v3"]["selection"]["max_dev_false_alarm_letters"] = 1e9       # a tiny random model: any epoch qualifies
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    args.run = "t1"
    args.out_dir = str(tmp_path / "out1")
    assert V3.cmd_align(args) == 0
    assert V3.cmd_train(args) == 0
    run = f"{V3.RUN_PREFIX}/runs/t1"
    best = json.loads(store.get(f"{run}/best.json"))
    assert best["best_epoch"] in (1, 2) and store.exists(f"{run}/checkpoints/epoch-{best['best_epoch']:03d}.pt")
    assert set(best["items_per_kind"]) == set(F3.KINDS)
    man = json.loads(store.get(f"{run}/manifest.json"))
    assert man["alignment_sha256"] == hashlib.sha256(store.get(V3.alignment_key("t1"))).hexdigest()
    assert man["negatives"]["dev"] > 0 and man["rule_sha256"] == "r" * 64
    metrics = [json.loads(x) for x in store.get(f"{run}/metrics.jsonl").decode().splitlines()]
    assert sum(1 for m in metrics if "dev_false_alarm" in m) == 2
    assert all("dev_rest_false_alarm" in m for m in metrics if "dev_false_alarm" in m)
    assert man["negatives"]["dev"] == 3 and man["negatives"]["dev_rest"] == 6      # P0-P2's lexical clips and rests
    with pytest.raises(SystemExit, match="used once"):
        V3.cmd_train(args)
    # an alignment from another cache is refused
    monkeypatch.setattr(V3, "positives_corpus", lambda st, dd, aug: (corpus, dict(cache=[dict(key="o", sha256="1")])))
    args.run = "t1"
    with pytest.raises(SystemExit, match="alignment"):
        V3.load_alignment(store, "t1", dict(cache=[dict(key="o", sha256="1")]))


def test_validation_readers_run_on_synthetic_sets(tmp_path):
    d, corpus, manifest, store, sets = synthetic_setup(tmp_path)
    model = tiny_model(corpus.input_dim())
    gx_clips = []
    for k, (study, letter) in enumerate([("asllvd", "a"), ("asllvd", "b"), ("wlasl", "a")]):
        c = synthetic_clip(k, 30, prompt=letter, signer="p", study=study, split="gate")
        c.video_name = f"sign{k}"
        gx_clips.append(c)
    gx = FSB.pack_clips(gx_clips, "l1v3gx-gate.arrow-00000-of-00001", "x")
    (store.root / "gx.npz").write_bytes(gx)
    sets["gx"] = dict(key="gx.npz", sha256=hashlib.sha256(gx).hexdigest())
    out = V3.gx_read(model, store, d, "cpu", sets)
    assert out["clips"] == 3 and set(out["by_source"]) == {"asllvd", "wlasl"} and out["by_source"]["wlasl"]["clips"] == 1
    for base in ("aslc_gate", "aslc_gate_lettershape", "h2s_report_c04"):
        for style in ("clean", "swap"):
            blob = synthetic_negatives(3)
            key = f"sets/{base}/{style}/0.npz"
            (store.root / key).parent.mkdir(parents=True, exist_ok=True)
            (store.root / key).write_bytes(blob)
            sets["sets"][f"{base}/{style}"] = [dict(key=key, sha256=hashlib.sha256(blob).hexdigest())]
    gf = V3.gf_reads(model, store, d, "cpu", sets)
    assert gf["aslc_rest"]["clean"]["items"] == 6 and gf["aslc_lex"]["swap"]["items"] == 3
    assert set(gf) == {"aslc_rest", "aslc_rest_all_report", "aslc_lex", "aslc_lex_visible", "aslc_lettershape_report",
                       "h2s_c04_report"}
    assert gf["aslc_rest_all_report"]["swap"]["items"] == 6
    fl = [synthetic_clip(k, 40, prompt=("valve\tkyoto" if k < 2 else ""), signer="2mflores", study="flores2m",
                         split="gate") for k in range(4)]
    for k, c in enumerate(fl):
        c.video_name = f"doc{k % 3}|dev/dev_{k}_0"
        c.prompt = c.prompt if k < 2 else ""
    blob = FSB.pack_clips(fl, "l1v3flores2m-gate.arrow-00000-of-00001", "x")
    (store.root / "f.npz").write_bytes(blob)
    sets["flores2m"] = dict(key="f.npz", sha256=hashlib.sha256(blob).hexdigest())
    rep = V3.flores2m_read(model, store, d, "cpu", sets)
    assert rep["sentences_with_fs"] == 2 and rep["sentences_without_fs"] == 2
    # GI and G3b' on aligned test clips
    test = [e for e in corpus.entries if e.split == "train"][:6]
    al = V3.align_entries(model, corpus, test, "cpu")
    xs, ts = [], []
    rng = np.random.default_rng(0)
    for e in test:
        spans = al["entries"][f"{e.shard}:{e.clip}"]["spans"]
        got = V3.gi_crop(corpus, e, spans, rng)
        if got:
            xs.append(got[0])
            ts.append(got[1])
            assert got[1] in e.prompt and len(got[0]) >= 1
        hp = V3.held_peak_control(corpus, e, spans)
        assert hp[1] in e.prompt and len(hp[0]) == e.frames
    assert len(V3.read_features(model, xs, "cpu")) == len(xs)


def test_token_text_keeps_alignment_indices_when_a_character_is_dropped():
    d = dict(max_frames=768, min_present_share=0.25, features="v2", joints=21, release_layout="refuse")
    clips = [synthetic_clip(0, 60, prompt="a\u00e9b cd", signer="s", study="aslfs2023")]
    corpus = L1.Corpus([FSB.pack_clips(clips, "aslfs2023-train.arrow-00000-of-00001", "x")], {"train"}, d,
                       fixed_split="train")
    e = corpus.entries[0]
    assert e.prompt == "a\u00e9b cd" and V3.token_text(e) == "ab cd" and len(e.ids) == 5
    spans = V3.uniform_spans(e.frames, len(e.ids))
    assert V3.letter_tokens(e) == [0, 1, 3, 4]              # token indices, not prompt positions (0, 2, 4, 5)
    x, letter = V3.held_peak_control(corpus, e, spans)
    assert letter == "c"


@pytest.mark.skipif(not __import__("os").environ.get("L1V3_EQUIV_VIDEO"), reason="set L1V3_EQUIV_VIDEO to a real clip")
def test_swap_rb_is_byte_identical_to_the_match_search_bgr_runner_live(tmp_path):
    """Live check (needs ~/.venvs/semlex-legacy-mp and the match-search branch): both runners on one real clip."""
    import os
    import subprocess
    video = os.environ["L1V3_EQUIV_VIDEO"]
    runner = tmp_path / "runner.py"
    runner.write_text(subprocess.run(["git", "show", "fingerspelling-extractor-match-search:scripts/"
                                      "fingerspelling_extractor_variants.py"], cwd=ROOT, capture_output=True,
                                     text=True, check=True).stdout)
    jobs = tmp_path / "jobs.json"
    jobs.write_text(json.dumps([dict(video=video, out=str(tmp_path / "a.npz"), variant=dict(colour="bgr"))]))
    subprocess.run([str(X3.LEGACY_PYTHON), "-I", str(runner), "--jobs", str(jobs), "--workers", "1"], check=True,
                   capture_output=True)
    X3.extract([video], tmp_path / "v3", names=["b"], workers=1, swap_rb=True)
    a, b = np.load(tmp_path / "a.npz"), np.load(tmp_path / "v3" / "b.npz")
    assert a["holistic"].tobytes() == b["holistic"].tobytes() and np.array_equal(a["times"], b["times"])


def test_gf_rest_keeps_segments_with_a_visible_hand_in_the_clean_extraction(tmp_path):
    d, corpus, manifest, store, sets = synthetic_setup(tmp_path)
    model = tiny_model(corpus.input_dim())
    for base in ("aslc_gate", "aslc_gate_lettershape", "h2s_report_c04"):
        for style in ("clean", "swap"):
            clips = []
            for k in range(3):
                for kind in ("whole", "rest-start", "rest-end"):
                    c = synthetic_clip(200 + k, 15, prompt="", signer=f"G{k}", study="aslc")
                    c.video_name = f"{k}-SIGN:{kind}:{style}"
                    c.prompt = ""
                    if kind == "rest-end" or (style == "swap" and kind == "rest-start" and k == 0):
                        c.left[:] = np.nan
                        c.right[:] = np.nan               # no hand: clean rest-end segments are not gated
                    clips.append(c)
            blob = FSB.pack_clips(clips, "x-gate.arrow-00000-of-00001", "x")
            key = f"sets/{base}/{style}/0.npz"
            (store.root / key).parent.mkdir(parents=True, exist_ok=True)
            (store.root / key).write_bytes(blob)
            sets["sets"][f"{base}/{style}"] = [dict(key=key, sha256=hashlib.sha256(blob).hexdigest())]
    gf = V3.gf_reads(model, store, d, "cpu", sets)
    assert gf["aslc_rest"]["clean"]["items"] == 3 and gf["aslc_rest"]["swap"]["items"] == 3   # the same 3 segments
    assert gf["aslc_rest_all_report"]["clean"]["items"] == 6 and gf["aslc_lex"]["clean"]["items"] == 3
    assert V3.item_key("12-A:rest-end:swap") == "12-A:rest-end"


def test_holds_use_a_frame_with_the_hand_present():
    c = np.arange(10) / 30.
    present = np.array([1, 1, 0, 0, 0, 1, 0, 0, 1, 1], dtype=bool)
    assert F3.present_frame_near(present, c, 3 / 30, 2 / 30, 7 / 30) == 5          # the nearest present frame in range
    assert F3.present_frame_near(present, c, 3 / 30, 2 / 30, 4 / 30) is None       # hand absent throughout
    d = dict(max_frames=768, min_present_share=0.25, features="v2", joints=21, release_layout="refuse")
    clip = synthetic_clip(0, 60, prompt="abc", signer="s", study="aslfs2023")
    clip.right[30] = np.nan                                   # the hand missing exactly at b's peak + 1 (frame 30)
    corpus = L1.Corpus([FSB.pack_clips([clip], "aslfs2023-train.arrow-00000-of-00001", "x")], {"train"}, d,
                       fixed_split="train")
    e = corpus.entries[0]
    spans = V3.uniform_spans(e.frames, 3)                     # b: frames 20-39, peak 29
    rec, pose, left, right, times = V3.clip_landmarks(corpus, e)
    p, why = V3.held_choice(rec, pose, left, right, times, spans[1])
    assert p in (29, 31) and why in ("offset-1", "offset+1") and np.isfinite(right[p]).all()
    x, letter = V3.held_peak_control(corpus, e, spans)
    assert letter == "b" and x[:, FF.feature_slices_v2(21)["present"]].min() == 1.0
    rec, got = V3.held_item(corpus, e, spans, 1, 3, 0.5, 0.0, np.random.default_rng(0))
    assert got is not None and np.isfinite(got[2]).all(axis=(1, 2)).sum() >= 15
    clip.right[28:33] = np.nan                                # nearest visible frame 2+ frames away: dropped
    corpus = L1.Corpus([FSB.pack_clips([clip], "aslfs2023-train.arrow-00000-of-00001", "x")], {"train"}, d,
                       fixed_split="train")
    rec, pose, left, right, times = V3.clip_landmarks(corpus, corpus.entries[0])
    assert V3.held_choice(rec, pose, left, right, times, spans[1]) == (None, "too_far")
    outcomes = {}
    assert V3.held_peak_control(corpus, corpus.entries[0], spans, outcomes) is None and outcomes == {"too_far": 1}
    assert V3.held_item(corpus, corpus.entries[0], spans, 1, 3, 0.5, 0.0, np.random.default_rng(0))[1] is None
    rep = V3.hold_outcomes(corpus, corpus.entries, {f"{e.shard}:{e.clip}": dict(spans=spans)})
    assert rep["too_far"] == 1 and rep["kept"] == 2 and rep["letters"] == 3
    clip.right[20:40] = np.nan                                                     # absent across b's whole limits
    corpus = L1.Corpus([FSB.pack_clips([clip], "aslfs2023-train.arrow-00000-of-00001", "x")], {"train"}, d,
                       fixed_split="train")
    assert V3.held_peak_control(corpus, corpus.entries[0], spans) is None
    assert V3.held_item(corpus, corpus.entries[0], spans, 1, 3, 0.5, 0.0, np.random.default_rng(0))[1] is None
    rec, pose, left, right, times = V3.clip_landmarks(corpus, corpus.entries[0])
    assert V3.held_choice(rec, pose, left, right, times, spans[1]) == (None, "no_hand")


def test_a_held_items_label_is_the_letter_at_the_held_frame():
    """The hand is visible only inside one letter's limits: every kept hold must carry THAT letter (kills a label taken
    from another token than the one whose frame is held)."""
    d = dict(max_frames=768, min_present_share=0.25, features="v2", joints=21, release_layout="refuse")
    for target in range(3):
        clip = synthetic_clip(0, 60, prompt="abc", signer="s", study="aslfs2023")
        keep = np.zeros(60, dtype=bool)
        keep[20 * target:20 * target + 20] = True
        clip.right[~keep] = np.nan
        corpus = L1.Corpus([FSB.pack_clips([clip], "aslfs2023-train.arrow-00000-of-00001", "x")], {"train"}, d,
                           fixed_split="train", keep_all=True)
        e = corpus.entries[0]
        spans = V3.uniform_spans(e.frames, 3)
        labels = set()
        for seed in range(30):
            rec, got, ids = V3.held_example(corpus, e, spans, np.random.default_rng(seed), dict(
                seconds=[0.4, 1.2], noise_hand_units=[0.0, 0.01]), (3, 10))
            if got is not None:
                held_present = np.isfinite(got[2]).all(axis=(1, 2))
                assert held_present.any()
                labels.add(tuple(ids))
        assert labels == {(e.ids[target],)}, (target, labels)


def test_gi_crop_without_the_hand_is_counted_not_scored():
    d = dict(max_frames=768, min_present_share=0.25, features="v2", joints=21, release_layout="refuse")
    clip = synthetic_clip(0, 60, prompt="ab", signer="s", study="aslfs2023")
    clip.right[:30] = np.nan                                   # the hand absent across a's limits (frames 0-29)
    corpus = L1.Corpus([FSB.pack_clips([clip], "aslfs2023-train.arrow-00000-of-00001", "x")], {"gate"}, d,
                       fixed_split="gate", keep_all=True)
    e = corpus.entries[0]
    spans = V3.uniform_spans(e.frames, 2)
    outs = {V3.gi_crop(corpus, e, spans, np.random.default_rng(s))[1] if not isinstance(
        V3.gi_crop(corpus, e, spans, np.random.default_rng(s)), str) else "no_hand" for s in range(20)}
    assert outs == {"b", "no_hand"}


def test_flores2m_paths_resolve_any_video_extension():
    index = dict(files=[dict(path="data/dev/dev_1_0.MOV"), dict(path="data/dev/dev_2_0.mov"),
                        dict(path="data/devtest/devtest_3_0.mp4"), dict(path="README.md")])
    rows = [dict(base="dev/dev_1_0"), dict(base="dev/dev_2_0"), dict(base="devtest/devtest_3_0")]
    assert S3.flores2m_paths(index, rows) == {"dev/dev_1_0": "data/dev/dev_1_0.MOV", "dev/dev_2_0": "data/dev/dev_2_0.mov",
                                              "devtest/devtest_3_0": "data/devtest/devtest_3_0.mp4"}
    with pytest.raises(SystemExit):
        S3.flores2m_paths(index, [dict(base="dev/dev_9_0")])



# ---- review round: bounds, visibility, pins, windows ------------------------------------------------------------------

def test_person_bounds_are_student_t():
    from scipy.stats import t as student
    persons = ["a"] * 4 + ["b"] * 2 + ["c"] * 3
    values = [1, 1, 0, 1, 1, 0, 0, 0, 1]
    pb = V3.person_bounds(persons, values)
    means = [0.75, 0.5, 1 / 3]
    m, sd = np.mean(means), np.std(means, ddof=1)
    half = student.ppf(0.975, 2) * sd / np.sqrt(3)
    assert pb["persons"] == 3 and pb["lo"] == pytest.approx(m - half) and pb["hi"] == pytest.approx(m + half)
    assert pb["per_person"]["a"] == dict(mean=0.75, n=4)


def test_visibility_rules():
    clip = synthetic_clip(0, 40, prompt="a", signer="s", study="aslc")
    left, right = clip.left.copy(), clip.right.copy()
    right[:10] = np.nan
    right[30:] = np.nan                                         # visible 10..29: 20 frames, all inside the span
    assert V3.visibility(left, right) == (1.0, 20) and V3.passes("lex_visible", left, right)
    right[12:17] = np.nan                                       # 15 visible of a 20-frame span: 0.75 < 0.8
    assert V3.visibility(left, right) == (0.75, 15) and not V3.passes("lex_visible", left, right)
    assert V3.passes("any_visible", left, right) and V3.passes(None, left, right)
    right[:] = np.nan
    assert V3.visibility(left, right) == (0.0, 0) and not V3.passes("any_visible", left, right)
    r2 = clip.right.copy()
    r2[14:] = np.nan                                            # fully visible span but only 14 frames
    assert not V3.passes("lex_visible", clip.left, r2)


def test_epoch_plan_rounds_to_nearest():
    shares = dict(full=0.55, crop=0.15, held=0.10, neg_sign=0.09, neg_sign_h2s=0.03, neg_rest=0.05, no_hand=0.03)
    plan = F3.epoch_plan(101, dict(crop=50, held=50, neg_sign=50, neg_sign_h2s=50, neg_rest=50, no_hand=50), shares,
                         np.random.default_rng(0))
    assert sum(k == "crop" for k, _ in plan) == round(101 / 0.55 * 0.15) == 28      # 27.5 -> 28, not 27


def test_negatives_longer_than_max_frames_take_a_random_window():
    cfg = v3_cfg()
    d = dict(max_frames=50, min_present_share=0.25, features="v2", joints=21, release_layout="refuse")
    clips = [synthetic_clip(k, 40, prompt="ab", signer=f"s{k}", study="aslfs2023") for k in range(20)]
    corpus = L1.Corpus([FSB.pack_clips(clips, "aslfs2023-train.arrow-00000-of-00001", "x")], {"train"}, d,
                       fixed_split="train")
    long = synthetic_clip(7, 120, prompt="", signer="h", study="aslc")
    long.video_name, long.prompt = "s1:whole:swap", ""
    neg = V3.Negatives(dict(h2s_train_c02=[FSB.pack_clips([long], "h.arrow-00000-of-00001", "x")]), d, cfg["v3"], set())
    full = neg.corpora["h2s_train_c02"].features(neg.items["neg_sign_h2s"][0][1])
    items = V3.V3Items(corpus, corpus.entries, {}, neg, dict(cfg["augment"], p=0.0), cfg["v3"], 0)
    items.plan = [("neg_sign_h2s", 0)] * 30
    starts = set()
    for k in range(30):
        x, ids, _ = items[k]
        assert len(x) == 50 and ids == []
        starts.add(next(s for s in range(len(full) - 49) if np.allclose(full[s:s + 50], x)))
    assert len(starts) > 3 and max(starts) > 0


def test_features_of_applies_augmentation():
    d = dict(max_frames=768, min_present_share=0.25, features="v2", joints=21, release_layout="refuse")
    clip = synthetic_clip(0, 60, prompt="abc", signer="s", study="aslfs2023")
    corpus = L1.Corpus([FSB.pack_clips([clip], "aslfs2023-train.arrow-00000-of-00001", "x")], {"train"}, d,
                       fixed_split="train")
    rec, pose, left, right, times = V3.clip_landmarks(corpus, corpus.entries[0])
    plain = V3.features_of(corpus, rec, pose, left, right, times)
    aug = dict(v3_cfg()["augment"], p=1.0)
    moved = V3.features_of(corpus, rec, pose, left, right, times, aug=aug, rng=np.random.default_rng(1))
    assert plain.shape != moved.shape or not np.allclose(plain, moved)


def test_holds_drop_hands_at_the_clips_missing_rate():
    d = dict(max_frames=768, min_present_share=0.25, features="v2", joints=21, release_layout="refuse")
    clip = synthetic_clip(0, 60, prompt="abc", signer="s", study="aslfs2023")
    clip.right[::2] = np.nan                                    # half the frames missing (the swapped style)
    clip.right[30] = clip.right[31]                             # b's held frame (peak + 1 = 30) visible
    corpus = L1.Corpus([FSB.pack_clips([clip], "aslfs2023-train.arrow-00000-of-00001", "x")], {"train"}, d,
                       fixed_split="train", keep_all=True)
    e = corpus.entries[0]
    spans = V3.uniform_spans(e.frames, 3)
    rec, got = V3.held_item(corpus, e, spans, 1, 3, 1.0, 0.0, np.random.default_rng(0))
    pose, left, right, times = got
    held = np.isfinite(right).all(axis=(1, 2))
    assert 0.2 < 1 - held.mean() < 0.8                          # some held frames dropped, as in the clip


def test_gi_crop_margins_stay_between_3_and_10_frames():
    d = dict(max_frames=768, min_present_share=0.25, features="v2", joints=21, release_layout="refuse")
    clip = synthetic_clip(0, 60, prompt="abc", signer="s", study="aslfs2023")
    corpus = L1.Corpus([FSB.pack_clips([clip], "aslfs2023-train.arrow-00000-of-00001", "x")], {"train"}, d,
                       fixed_split="train", keep_all=True)
    e = corpus.entries[0]
    spans = [dict(first=5, last=7, peak=6, lo=0, hi=19), dict(first=25, last=27, peak=26, lo=20, hi=39),
             dict(first=45, last=47, peak=46, lo=40, hi=59)]
    for seed in range(40):
        x, letter = V3.gi_crop(corpus, e, spans, np.random.default_rng(seed))
        assert 9 <= len(x) <= 18, len(x)        # start 20..22 (first 25 - 3..10, limit 20), end 30..37 (last 27 + 3..10)


def test_check_set_pins_counts_and_preflight_gate_pins(monkeypatch):
    blob = synthetic_negatives(2)
    sha = hashlib.sha256(blob).hexdigest()
    man = dict(sets={"aslc_gate/clean": [dict(key="g", sha256=sha)]}, clips={"aslc_gate/clean": 6})
    assert V3.check_set_pins(Store(dict(g=blob)), man) == {"aslc_gate/clean": 6}
    with pytest.raises(SystemExit, match="pinned 7"):
        V3.check_set_pins(Store(dict(g=blob)), dict(man, clips={"aslc_gate/clean": 7}))
    # preflight checks every GATE set's pins before the marker (Q22); training sets are not read there
    run = f"{V3.RUN_PREFIX}/runs/r"
    v2ck = b"v2"
    monkeypatch.setattr(V3, "V2_CHECKPOINT_SHA256", hashlib.sha256(v2ck).hexdigest())
    sets = dict(man, sets=dict(man["sets"], **{"aslc_train/swap": [dict(key="missing", sha256="0")]}))
    monkeypatch.setattr(V3, "sets_manifest", lambda path=None: sets)
    objs = {f"{run}/best.json": json.dumps(dict(best_epoch=3)).encode(), f"{run}/checkpoints/epoch-003.pt": b"x",
            V3.V2_CHECKPOINT_KEY: v2ck, "g": b"tampered"}
    with pytest.raises(SystemExit, match="differs from its pin"):
        V3.preflight(Store(objs), {}, run)
    objs["g"] = blob
    with pytest.raises(KeyError, match="gx"):                    # past the gate sets: the training set was not read
        V3.preflight(Store(objs), {}, run)


def test_preflight_checks_the_2m_flores_pin(monkeypatch):
    clips = []
    sel = json.loads(V3.GX_SELECTION_FILE.read_text())["counts"]
    k = 0
    for study, per in (("asllvd", sel["asllvd_per_letter"]), ("wlasl", sel["wlasl_per_letter"])):
        for letter, n in per.items():
            for _ in range(n):
                c = synthetic_clip(k, 10, prompt=letter, signer="p", study=study, split="gate")
                c.prompt = letter
                clips.append(c)
                k += 1
    gx = FSB.pack_clips(clips, "l1v3gx-gate.arrow-00000-of-00001", "x")
    run = f"{V3.RUN_PREFIX}/runs/r"
    monkeypatch.setattr(V3, "V2_CHECKPOINT_SHA256", hashlib.sha256(b"v2").hexdigest())
    sets = dict(sets={}, clips={}, gx=dict(key="gx", sha256=hashlib.sha256(gx).hexdigest()),
                flores2m=dict(key="f", sha256="0" * 64))
    monkeypatch.setattr(V3, "sets_manifest", lambda path=None: sets)
    objs = {f"{run}/best.json": json.dumps(dict(best_epoch=3)).encode(), f"{run}/checkpoints/epoch-003.pt": b"x",
            V3.V2_CHECKPOINT_KEY: b"v2", "gx": gx, "f": b"not it"}
    with pytest.raises(SystemExit, match="2M-Flores"):
        V3.preflight(Store(objs), {}, run)


def test_alignment_must_come_from_the_pinned_checkpoint_and_cache():
    import gzip
    man = dict(cache=[dict(key="k", sha256="s")])
    good = dict(v2_checkpoint_sha256=V3.V2_CHECKPOINT_SHA256, cache_digest=V3.cache_digest(man), entries={})
    store = Store({V3.alignment_key("r"): gzip.compress(json.dumps(good).encode())})
    assert V3.load_alignment(store, "r", man)[0] == {}
    for bad in (dict(good, v2_checkpoint_sha256="x"), dict(good, cache_digest="y")):
        store = Store({V3.alignment_key("r"): gzip.compress(json.dumps(bad).encode())})
        with pytest.raises(SystemExit, match="alignment"):
            V3.load_alignment(store, "r", man)


def test_check_run_refuses_another_rule_code_or_split(monkeypatch):
    monkeypatch.setattr(V3.V2, "check_split_dir", lambda d: {"a": "1"})
    ok = dict(rule_sha256="r", code_digest=V3.code_digest(), split_sha256={"a": "1"})
    V3.check_run(ok, "r", Path("s"))
    for key, val in (("rule_sha256", "x"), ("code_digest", "0" * 64), ("split_sha256", {"a": "2"})):
        with pytest.raises(SystemExit, match=key):
            V3.check_run(dict(ok, **{key: val}), "r", Path("s"))


# ---- after declaration: tests for the reviewer's surviving mutants (tests are outside the code digest) --------------

def test_validate_runs_check_run_before_preflight_and_the_marker(monkeypatch, tmp_path):
    """Q15: validate refuses a run whose manifest does not match the declaration, before preflight and the marker."""
    import argparse
    written, calls = [], []
    monkeypatch.setattr(V3, "declared_rule", lambda **kw: "r" * 64)
    monkeypatch.setattr(V3.V2, "localise", lambda cfg, split_dir: {})
    monkeypatch.setattr(V3.V2, "check_split_dir", lambda d: {"a": "1"})
    monkeypatch.setattr(V3.L1, "load_config", lambda path: dict(data={}))
    man = dict(rule_sha256="r" * 64, code_digest="0" * 64, split_sha256={"a": "1"})     # another code
    monkeypatch.setattr(V3.L1, "r2_store", lambda: Store({f"{V3.RUN_PREFIX}/runs/r1/manifest.json":
                                                         json.dumps(man).encode()}))
    monkeypatch.setattr(V3.L1, "put_or_fail", lambda store, key, payload: written.append(key) or "written")
    monkeypatch.setattr(V3, "preflight", lambda *a, **k: calls.append("preflight") or dict(best=dict(best_epoch=1)))
    args = argparse.Namespace(config="c", run="r1", declared_sha="r" * 64, split_dir="s", device="cpu", out_dir="o")
    with pytest.raises(SystemExit, match="does not match the declaration"):
        V3.cmd_validate(args)
    assert not written and not calls


def test_validate_gates_gi_and_g3b_on_usable_clips_only(monkeypatch, tmp_path):
    """Q7: GI and G3b' read only test clips whose v2 reading has CER <= 0.2; every alignable clip is report only."""
    import argparse
    d = dict(max_frames=768, min_present_share=0.25, features="v2", joints=21, release_layout="refuse",
             lowpass_hz=12.0, studies=["aslfs2023"])
    clips = [synthetic_clip(k, 60, prompt=["abc de", "fgh"][k % 2], signer=f"s{k % 3}", study="aslfs2023",
                            split="test") for k in range(8)]
    payload = FSB.pack_clips(clips, "aslfs2023-train.arrow-00000-of-00001", "x")
    fl = [synthetic_clip(k, 30, prompt="kyoto", signer="1", study="fleurs", split="gate") for k in range(2)]
    for k, c in enumerate(fl):
        c.video_name = f"dev_document_{k}_sentence_{k}_signer_1"
    fleurs = FSB.pack_clips(fl, "fleurs-gate.arrow-00000-of-00001", "x")
    g5 = FSB.pack_clips([synthetic_clip(9, 30, prompt="ab", signer="g", study="asllrp", split="g5")],
                        "asllrp-g5.arrow-00000-of-00001", "x")
    store = LocalStore(tmp_path / "r2")
    run = f"{V3.RUN_PREFIX}/runs/r1"
    model = tiny_model(FF.feature_dim_v2(21))
    import io as _io
    buf = _io.BytesIO()
    torch.save(dict(model=model.state_dict(), config=model.config.to_dict()), buf)
    for key, blob in ((f"{run}/checkpoints/epoch-001.pt", buf.getvalue()), (f"{run}/train_tokens.json", b"[]"),
                      (f"{run}/train_prompt_hashes.json", b"[]"), (f"{run}/manifest.json", b"{}")):
        (store.root / key).parent.mkdir(parents=True, exist_ok=True)
        (store.root / key).write_bytes(blob)
    monkeypatch.setattr(V3, "declared_rule", lambda **kw: "r" * 64)
    monkeypatch.setattr(V3.L1, "load_config", lambda path: dict(data={}, v3=v3_cfg()["v3"]))
    monkeypatch.setattr(V3.V2, "localise", lambda cfg, split_dir: d)
    monkeypatch.setattr(V3.L1, "r2_store", lambda: store)
    monkeypatch.setattr(V3, "check_run", lambda *a, **k: None)
    monkeypatch.setattr(V3, "preflight", lambda *a, **k: dict(best=dict(best_epoch=1), sets={}, fleurs=fleurs, g5=g5))
    monkeypatch.setattr(V3.L1, "load_cache", lambda *a, **k: ([payload], {}))
    monkeypatch.setattr(V3, "load_v2_checkpoint", lambda st, dev: model)
    cers = {}

    def fake_align(m, corpus, entries, device):
        out = {}
        for i, e in enumerate(entries):
            cers[f"{e.shard}:{e.clip}"] = 0.0 if i % 2 == 0 else 0.5        # half the clips v2 misreads
            out[f"{e.shard}:{e.clip}"] = dict(spans=V3.uniform_spans(e.frames, len(e.ids)), frames=e.frames,
                                              reading_cer=cers[f"{e.shard}:{e.clip}"])
        return dict(entries=out, unalignable=0)
    monkeypatch.setattr(V3, "align_entries", fake_align)
    seen = []
    monkeypatch.setattr(V3, "gi_and_held", lambda m, c, entries, al, dev: seen.append(
        [f"{e.shard}:{e.clip}" for e in entries]) or (dict(clips=0), dict(clips=0)))
    for name in ("gx_read", "gf_reads", "flores2m_read"):
        monkeypatch.setattr(V3, name, lambda *a, **k: {})
    monkeypatch.setattr(V3.V2, "g0_read", lambda *a, **k: {})
    args = argparse.Namespace(config="c", run="r1", declared_sha="r" * 64, split_dir="s", device="cpu",
                              out_dir=str(tmp_path / "out"))
    assert V3.cmd_validate(args) == 0
    usable = sorted(k for k, v in cers.items() if v <= 0.2)
    assert len(cers) == 8 and len(usable) == 4
    assert sorted(seen[0]) == usable                              # the gated reads: usable clips only
    assert sorted(seen[1]) == sorted(cers)                        # the report: every alignable clip
    result = json.loads(store.get(f"{run}/validation/validation.json"))
    assert result["alignment_test"]["usable"] == 4 and result["alignment_test"]["usable_share"] == 0.5
    assert not result["gates"]["passed"]["GI"]                    # 50% usable < 70%: GI fails by precondition


def test_checkpoint_selection_uses_lexical_dev_false_alarms_not_rest(tmp_path, monkeypatch):
    """R7: select_checkpoint is fed the negative-dev LEXICAL false alarms; rest segments are tracked apart."""
    import argparse
    d, corpus, manifest, store, sets = synthetic_setup(tmp_path)
    sets["negdev"] = dict(participants=["aslc:P0", "aslc:P1", "aslc:P2", "aslc:Q1", "aslc:Q2", "aslc:Q3"])
    cfg = v3_cfg()
    cfg["model"] = cfg["smoke"]["model"]
    cfg["train"].update(epochs=2, eval_every_epochs=1, workers=0, frames_per_batch=4096, budget_hours=1.0,
                        warmup_steps=2)
    cfg["v3"]["selection"]["max_dev_false_alarm_letters"] = 0.3
    (tmp_path / "cfg.json").write_text(json.dumps(cfg))
    monkeypatch.setattr(V3, "declared_rule", lambda **kw: "r" * 64)
    monkeypatch.setattr(V3.V2, "localise", lambda c, s: d)
    monkeypatch.setattr(V3.V2, "check_split_dir", lambda s: {"x.json": "0" * 64})
    monkeypatch.setattr(V3.L1, "r2_store", lambda: store)
    monkeypatch.setattr(V3, "positives_corpus", lambda st, dd, aug: (corpus, manifest))
    monkeypatch.setattr(V3, "sets_manifest", lambda path=None: sets)
    monkeypatch.setattr(V3, "align_entries", lambda m, c, ents, dev: dict(entries={f"{e.shard}:{e.clip}": dict(
        spans=V3.uniform_spans(e.frames, len(e.ids)), frames=e.frames, reading_cer=0.0) for e in ents},
        unalignable=0))
    monkeypatch.setattr(V3, "load_v2_checkpoint", lambda st, dev: tiny_model(corpus.input_dim()))

    def fake_fa(model, negatives, items, device):              # lexical dev: silent; rest dev: noisy
        kinds = {V3.kind_of(negatives.corpora[n].shards[e.shard].index["clips"][e.clip]["video_name"])
                 for n, e in items}
        return 0.0 if kinds == {"whole"} else 5.0
    monkeypatch.setattr(V3, "dev_false_alarms", fake_fa)
    args = argparse.Namespace(config=str(tmp_path / "cfg.json"), run="t3", declared_sha="r" * 64, split_dir="s",
                              device="cpu", out_dir=str(tmp_path / "out"))
    assert V3.cmd_align(args) == 0
    assert V3.cmd_train(args) == 0                              # rest-fed selection would find no epoch <= 0.3
    metrics = [json.loads(x) for x in store.get(f"{V3.RUN_PREFIX}/runs/t3/metrics.jsonl").decode().splitlines()]
    evals = [m for m in metrics if "dev_false_alarm" in m]
    assert evals and all(m["dev_false_alarm"] == 0.0 and m["dev_rest_false_alarm"] == 5.0 for m in evals)


def test_training_negatives_are_augmented():
    """Q21: signing and rest negatives go through the same augmentation as the positives."""
    cfg = v3_cfg()
    d = dict(max_frames=768, min_present_share=0.25, features="v2", joints=21, release_layout="refuse",
             lowpass_hz=12.0)
    clips = [synthetic_clip(k, 40, prompt="ab", signer=f"s{k}", study="aslfs2023") for k in range(20)]
    corpus = L1.Corpus([FSB.pack_clips(clips, "aslfs2023-train.arrow-00000-of-00001", "x")], {"train"}, d,
                       fixed_split="train")
    neg = V3.Negatives(dict(aslc_train=[synthetic_negatives()]), d, cfg["v3"], set())
    items = V3.V3Items(corpus, corpus.entries, {}, neg, dict(cfg["augment"], p=1.0), cfg["v3"], 0)
    for kind in ("neg_sign", "neg_rest"):
        items.plan = [(kind, 0)] * 6
        name, e = neg.items[kind][0]
        plain = neg.corpora[name].features(e)
        outs = [items[k][0] for k in range(6)]
        assert any(x.shape != plain.shape or not np.allclose(x, plain) for x in outs), kind
