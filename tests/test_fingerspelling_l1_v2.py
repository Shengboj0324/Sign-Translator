"""L1 v2 after review: slot choice with a second hand (B1), v2 validate/gates/declaration (B2), split pins and the job
(B3), Route A protections and their mutations (should-fix 1, 3, 4), Route B (6), layout guard (8)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import fingerspelling_l1 as L1
from scripts import fingerspelling_l1_v2 as V2
from signtranslator.data_engineering import fingerspelling_features as FF
from signtranslator.data_engineering import fsboard as FSB
from tests.test_fingerspelling_l1 import W, H, normalise, scene, synthetic_clip

ROOT = Path(__file__).resolve().parents[1]


def face_scene(seed=0, frames=40):
    pose, spell, other = scene(frames=frames, seed=seed)
    pose[:, 7, :2] = (610, 690)
    pose[:, 8, :2] = (470, 690)
    return pose, spell, other


# ---- B1: the second hand never takes the slot -------------------------------------------------------------------------

@pytest.mark.parametrize("presence", [0.5, 0.7, 0.79])
def test_distractor_never_takes_the_slot_at_partial_presence(presence):
    rng = np.random.default_rng(0)
    p, l, r = normalise(*face_scene(seed=11), other_present=False)
    t = len(r)
    gone = rng.permutation(t)[: int(round((1 - presence) * t))]
    r[gone] = np.nan
    nl, nr = FF.second_hand_distractor(p, l, r, rng)
    # the distractor is detected exactly when the spelling hand is
    np.testing.assert_array_equal(FF.present(nl), FF.present(nr))
    assert FF.dominant_slot_v2(nl, nr) == "right"
    # even a still hand detected on EVERY frame (the old distractor) loses to the articulating spelling hand
    full = np.repeat(np.nanmedian(nl, axis=0)[None], t, axis=0)
    assert FF.present(full).all() and FF.dominant_slot_v2(full, nr) == "right"
    x_ok, _ = FF.features_v2(p, np.full_like(l, np.nan), r, W, H, 30.)
    x_two, info = FF.features_v2(p, full, r, W, H, 30.)
    assert info["slot"] == "right"
    np.testing.assert_allclose(x_two, x_ok, atol=1e-5)


def test_distractor_controls_keep_the_spelling_slot():
    rng = np.random.default_rng(2)
    p, l, r = normalise(*face_scene(seed=12), other_present=False)
    r[::3] = np.nan
    for name in ("distractor", "distractor_raised"):
        q, a, b = L1.apply_control(name, p, l, r, rng)
        assert FF.present(a).any() and FF.dominant_slot_v2(a, b) == "right"
    q, a, b = L1.apply_control("distractor_raised", p, l, r, rng)
    assert np.nanmedian(a[:, 0, 1]) < np.nanmedian(b[:, 0, 1])          # held above the spelling hand


def test_never_trained_controls():
    rng = np.random.default_rng(3)
    p, l, r = normalise(*face_scene(seed=13), other_present=False)
    q, a, b = L1.apply_control("rest_hand", p, l, r, rng)
    assert FF.articulation(b) < FF.articulation(r) / 5 and np.isnan(a).all()
    q, a, b = L1.apply_control("frozen_shape", p, l, r, rng)
    np.testing.assert_allclose(b[:, 0], r[:, 0], atol=1e-6)            # the real wrist path
    loc = b - b[:, :1]
    assert np.allclose(loc, loc[0], atol=1e-6)                        # one handshape
    q, a, b = L1.apply_control("constant", p, l, r, rng)
    assert np.isnan(q).all() and np.isnan(a).all() and np.isnan(b).all()


# ---- should-fix 8 and 6: layout guard everywhere, mixed layout refused ----------------------------------------------------

def test_features_v2_refuses_the_released_layout():
    p, l, r = normalise(*face_scene(seed=14), other_present=False)
    with pytest.raises(ValueError, match="overlapping-window"):
        FF.features_v2(p, l, FSB.released_windows(r), W, H, 30.)
    with pytest.raises(ValueError, match="overlapping-window"):
        FF.features_v2(FSB.released_windows(p, 25), l, r, W, H, 30.)


def test_recover_refuses_a_mixed_layout():
    p, l, r = normalise(*face_scene(seed=15), other_present=False)
    rel = FSB.released_windows(r)
    mixed = np.concatenate([rel[:20], r[20:]])
    with pytest.raises(ValueError, match="mixed layout"):
        L1.release_policy(FSB.released_windows(p, 25), l, mixed, "recover")


# ---- Route A fixture -------------------------------------------------------------------------------------------------

def phrase_of(k):
    """25 phrases that differ in their letters (v2's phrase identity is letters-only)."""
    return "phrase " + "abcdefghijklmnopqrstuvwxy"[k % 25] * 2


def route_a_setup(tmp_path, n=40, test_fraction=0.3):
    clips, smap = [], {}
    for k in range(n):
        c = synthetic_clip(k, 40, prompt=phrase_of(k), signer=str(100 + k), study="aslfs2023")
        clips.append(c)
        smap[f"aslfs2023:{100 + k}"] = f"fsboard:{k:04x}"
    smap["aslfs2023:100"] = "fsboard:0ba8"                         # the parity person
    del smap["aslfs2023:101"]                                       # an unmapped participant
    files = dict(signer_map=smap, exclude_signers=["fsboard:0ba8", "fsboard:0bea", "aslfs2023:101"],
                 exclude_prompt_hashes=[FSB.prompt_hash(phrase_of(3))])
    for name, v in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(v))
    d = dict(max_frames=768, min_present_share=0.25, features="v2", joints=21, release_layout="refuse", route="A",
             person_keys="global", heldout_phrase_unseen=True, test_salt="t-salt:", test_fraction=test_fraction,
             **{k: str(tmp_path / f"{k}.json") for k in files})
    return FSB.pack_clips(clips, "aslfs2023-train.arrow-00000-of-00001", "x"), d


def test_route_a_splits_and_protections(tmp_path):
    shard, d = route_a_setup(tmp_path)
    tr = L1.Corpus([shard], {"train", "dev"}, d)
    te = L1.Corpus([shard], {"test"}, d)
    rules = L1.route_rules(d)
    people_tr = {e.signer for e in tr.entries}
    people_te = {e.signer for e in te.entries}
    assert people_te and not (people_tr & people_te)
    assert all(rules.is_test(p) for p in people_te) and not any(rules.is_test(p) for p in people_tr)       # M2
    assert "fsboard:0ba8" not in people_tr | people_te                                                       # M9
    assert all(p.startswith("fsboard:") for p in people_tr)
    assert phrase_of(3) not in {e.prompt for e in tr.entries + te.entries}                                   # M3
    assert tr.dropped["excluded_prompt"] > 0 and tr.dropped["excluded_signer"] == 2
    # dev and test hold only phrases never seen in training; training keeps the shared phrases
    trained = {FSB.prompt_hash(e.prompt) for e in tr.entries if e.split == "train"}
    held = [e for e in te.entries] + [e for e in tr.entries if e.split == "dev"]
    assert held and not any(FSB.prompt_hash(e.prompt) in trained for e in held)
    assert te.dropped["heldout_phrase_seen_in_train"] > 0
    # a phrase that a dev/test person also spelled stays in training (the old rule dropped it from training)
    held_candidates = set()
    for r in FSB.read_index(shard)["clips"]:
        who = rules.person(r, FSB.record_key(r))
        if who not in rules.excluded and FSB.record_key(r) not in rules.excluded and rules.split("train", who) != "train":
            held_candidates.add(r["prompt"])
    assert {e.prompt for e in tr.entries if e.split == "train"} & held_candidates


@pytest.mark.parametrize("missing", ["test_salt", "test_fraction", "exclude_prompt_hashes", "signer_map", "exclude_signers"])
def test_route_a_requires_every_protection(tmp_path, missing):
    shard, d = route_a_setup(tmp_path)
    d.pop(missing)
    with pytest.raises(ValueError):
        L1.Corpus([shard], {"train", "dev"}, d)


@pytest.mark.parametrize("kept", [["fsboard:0bea"], ["fsboard:0ba8"], []])
def test_route_a_requires_the_parity_and_g0_persons_excluded(tmp_path, kept):
    shard, d = route_a_setup(tmp_path)
    (tmp_path / "exclude_signers.json").write_text(json.dumps(["aslfs2023:101"] + kept))     # M9: one dropped
    with pytest.raises(ValueError, match="parity"):
        L1.Corpus([shard], {"train", "dev"}, d)
    assert V2.G0_SIGNER == "0bea" and V2.G0_PARTICIPANT == "112" and "fsboard:0bea" in L1.PARITY_PERSONS


def test_route_a_entry_assertions_catch_leaks(tmp_path):
    shard, d = route_a_setup(tmp_path)
    rules = L1.route_rules(d)
    leak = [L1.Entry(0, 0, "train", "fsboard:0ba8", "x", [1], 10)]
    with pytest.raises(AssertionError):
        L1.assert_route_a_entries(leak, rules)
    test_person = next(f"fsboard:{k:04x}" for k in range(1000) if rules.is_test(f"fsboard:{k:04x}"))
    with pytest.raises(AssertionError):
        L1.assert_route_a_entries([L1.Entry(0, 0, "dev", test_person, "x", [1], 10)], rules)
    with pytest.raises(AssertionError):
        L1.assert_route_a_entries([L1.Entry(0, 0, "train", "aslfs2023:101", "x", [1], 10)], rules)


def test_fixed_split_corpora_skip_training_rules_and_keep_everything(tmp_path):
    _, d = route_a_setup(tmp_path)
    long = synthetic_clip(1, 900, prompt="", signer="3", study="fleurs")
    excluded_prompt = synthetic_clip(2, 30, prompt=phrase_of(3), signer="5", study="fleurs")         # an excluded prompt hash
    excluded_signer = synthetic_clip(3, 30, prompt="kyoto", signer="101", study="aslfs2023")      # an excluded signer key
    gate = FSB.pack_clips([long, excluded_prompt, excluded_signer], "fleurs-gate.arrow-00000-of-00001", "x")
    fl = L1.Corpus([gate], {"gate"}, d, fixed_split="gate", keep_all=True)
    assert len(fl.entries) == 3 and fl.dropped["excluded_prompt"] == 0 and fl.dropped["excluded_signer"] == 0
    assert {e.split for e in fl.entries} == {"gate"}
    assert len(fl.features(fl.entries[0])) == 900                    # not cut at max_frames


def test_validation_split_is_accepted():
    assert FSB.assign_split("validation", "fsboard:abcd") == "validation"
    assert FSB.assign_split("test", "fsboard:abcd") == "test"


# ---- B2: declaration, gates, FLEURS scoring, windowed reading ------------------------------------------------------------

def test_v2_is_separate_from_v1_and_needs_its_own_declaration(tmp_path):
    assert V2.RULE_FILE != L1.RULE_FILE and V2.RUN_PREFIX != L1.RUN_PREFIX
    with pytest.raises(SystemExit):
        V2.declared_rule(L1.RULE_FILE)                            # v1 is declared but pins no v2 code
    # the real v2 rule is declared (2026-12-27 02:01 UTC) and pins this code; an undeclared copy is refused
    V2.declared_rule(V2.RULE_FILE)
    draft = tmp_path / "draft.md"
    draft.write_text(V2.RULE_FILE.read_text().replace("Status: DECLARED", "Status: DRAFT"))
    with pytest.raises(SystemExit):
        V2.declared_rule(draft)
    rule = tmp_path / "rule.md"
    rule.write_text(f"**Status: DECLARED** test\n\nCode digest: `{V2.code_digest()}`\n")
    sha = V2.declared_rule(rule)
    assert sha == hashlib.sha256(rule.read_bytes()).hexdigest()
    with pytest.raises(SystemExit):
        V2.declared_rule(rule, declared_sha="0" * 64)
    rule.write_text("**Status: DECLARED** test\n\nCode digest: `" + "1" * 64 + "`\n")
    with pytest.raises(SystemExit):
        V2.declared_rule(rule)                                    # code changed after declaration


def test_split_pins(tmp_path):
    for name in V2.SPLIT_SHA256:
        (tmp_path / name).write_text("{}")
    with pytest.raises(SystemExit, match="differs from the pin"):
        V2.check_split_dir(tmp_path)
    pins = {name: hashlib.sha256(b"{}").hexdigest() for name in V2.SPLIT_SHA256}
    assert V2.check_split_dir(tmp_path, pins) == pins
    (tmp_path / "identity.json").unlink()
    with pytest.raises(SystemExit, match="missing"):
        V2.check_split_dir(tmp_path, pins)


def test_ordered_term_alignment():
    assert V2.term_errors(["Anna", "Anna"], "ANNA") == (4, 8)                  # one reading credits one term only
    assert V2.term_errors(["Kyoto", "Paris"], "xxkyotoyyparisz") == (0, 10)    # free gaps, start and end
    assert V2.term_errors(["Paris", "Kyoto"], "kyotoparis")[0] >= 5            # order swap penalised
    assert V2.term_errors(["New York", "a", "AI"], "zznewyorkzzai") == (0, 9)  # one-letter terms skipped
    assert V2.term_errors(["kyoto"], "kyxto") == (1, 5) and V2.term_errors(["ab"], "") == (2, 2)
    assert sum(V2.ordered_alignment(["anna", "anna"], "annaanna")) == 0


def test_junk_padding_does_not_beat_chance():
    """Long random readings: the term CER is no better than chance computed by the same scorer, so G5F (term CER
    <= chance - 0.40) cannot pass on junk."""
    rng = np.random.default_rng(0)
    words = ["kyoto", "paris", "berlin", "lagos", "quito", "hanoi", "dakar", "oslo"]
    sent, reads = [], []
    for k in range(60):
        sent.append(dict(terms=[words[k % 8], words[(k + 3) % 8]], seconds=5., signer=str(k % 2),
                         document=f"d{k // 3}", id=f"s{k}"))
        reads.append("".join(rng.choice(list("abcdefghijklmnopqrstuvwxyz"), size=150)))
    out = V2.fleurs_scores(sent, reads, reps=50)
    assert out["term_cer"] >= out["chance"] - 0.05
    r = good_result()
    r["fleurs"].update(hi=out["hi"], chance=out["chance"], letters=6000)
    assert not V2.gates_v2(r, "A")["passed"]["G5F"]


def test_chance_pairs_cross_documents_within_interpreter():
    s = [dict(signer="0", document="d1", id="a"), dict(signer="0", document="d1", id="b"),
         dict(signer="0", document="d2", id="c"), dict(signer="1", document="d3", id="d")]
    pair = V2.chance_pairs(s)
    for k, j in enumerate(pair):
        if j >= 0:
            assert s[j]["signer"] == s[k]["signer"] and s[j]["document"] != s[k]["document"]
    assert pair[3] == -1


def test_fleurs_scores_false_alarms_and_interpreters():
    sent = [dict(terms=["kyoto"], seconds=5., signer="0", document="d1", id="a"),
            dict(terms=["paris"], seconds=5., signer="0", document="d2", id="b"),
            dict(terms=[], seconds=10., signer="0", document="d3", id="c"),
            dict(terms=[], seconds=10., signer="0", document="d4", id="e")]
    out = V2.fleurs_scores(sent, ["xkyotox", "paris", "ab", ""], reps=50)
    assert out["term_cer"] == 0. and out["chance"] > 0.5
    assert out["false_alarm_letters_per_s"] == pytest.approx(2 / 20) and out["false_alarm_sentence_share"] == 0.5
    assert out["sentences_without_fs"] == 2 and set(out["per_interpreter"]) == {"0"}


class PerFrame(torch.nn.Module):
    """A per-frame model (no context): a windowed read must equal the one-pass read exactly."""

    def __init__(self, dim=5, vocab=8):
        super().__init__()
        torch.manual_seed(0)
        self.lin = torch.nn.Linear(dim, vocab)

    def forward(self, x, lengths):
        return torch.log_softmax(self.lin(x), -1)


def test_windowed_read_stitches_exactly():
    model = PerFrame()
    x = np.random.default_rng(0).normal(size=(1700, 5)).astype(np.float32)
    full = V2.frame_log_probs(model, x)
    np.testing.assert_allclose(V2.windowed_log_probs(model, x, window=600, hop=450), full, atol=1e-6)
    np.testing.assert_allclose(V2.windowed_log_probs(model, x[:500], window=600, hop=450), full[:500], atol=1e-6)


def good_result():
    letters = {c: dict(count=100, recall=0.9, precision=0.9) for c in "abcdefghijklmnopqrstuvwxyz"}
    ctl = dict(no_hand=dict(cer=1.0, letters_per_clip=0.1), constant=dict(cer=1., letters_per_clip=0.0),
               still=dict(cer=0.9), shuffled=dict(cer=1.1), distractor=dict(cer=0.11), distractor_raised=dict(cer=0.12),
               rest_hand=dict(letters_per_clip=0.2), frozen_shape=dict(letters_share=0.1))
    return dict(letters_only=dict(hi=0.15, person_t=dict(hi=0.15)), in_domain=dict(cer=0.10), per_letter=letters, controls=ctl, chance_cer=1.0,
                slow_rate=dict(clips=200, cer=0.12, cer_unstretched_same_clips=0.10), fast_rate=dict(cer=0.15),
                fleurs=dict(letters=6000, hi=0.30, chance=0.80, false_alarm_letters_per_s=0.05, reconciliation=dict(ok=True),
                            false_alarm_sentence_share=0.1, per_interpreter={"0": dict(term_cer=0.3, chance=0.8)}),
                g5=dict(characters=4000, hi=0.25),
                g0=dict(clips=200, clips_in_bounds=120, gap_hi=0.03, cer_ours_hi=0.20, cer_ours=0.15, cer_source=0.14))


@pytest.mark.parametrize("path,value,gate", [
    (("letters_only", "person_t", "hi"), 0.3, "G1"), (("controls", "no_hand", "letters_per_clip"), 0.6, "G3a"),
    (("controls", "constant", "letters_per_clip"), 0.3, "G3a_constant"),
    (("controls", "distractor_raised", "cer"), 0.2, "G3e"), (("controls", "rest_hand", "letters_per_clip"), 0.6, "G3f"),
    (("controls", "frozen_shape", "letters_share"), 0.3, "G3g"), (("fast_rate", "cer"), 0.25, "G4b"),
    (("fleurs", "false_alarm_letters_per_s"), 0.2, "G5F"), (("fleurs", "false_alarm_sentence_share"), 0.3, "G5F"),
    (("fleurs", "hi"), 0.45, "G5F"), (("g5", "hi"), 0.4, "G5"), (("g0", "gap_hi"), 0.06, "G0"),
    (("g0", "cer_ours_hi"), 0.31, "G0"), (("g0", "clips_in_bounds"), 49, "G0")])
def test_gates_v2_each_criterion(path, value, gate):
    r = good_result()
    assert V2.gates_v2(r, "A")["all_passed"]
    node = r
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    out = V2.gates_v2(r, "A")
    assert not out["passed"][gate] and not out["all_passed"]


def test_gates_v2_missing_inputs_fail_and_route_b_letters():
    r = good_result()
    r["fleurs"] = None
    r["g0"] = None
    out = V2.gates_v2(r, "A")
    assert not out["passed"]["G5F"] and not out["passed"]["G0"] and not out["all_passed"]
    r = good_result()
    r["fleurs"]["per_interpreter"]["1"] = dict(term_cer=0.6, chance=0.8)
    assert not V2.gates_v2(r, "A")["passed"]["G5F"]
    r = good_result()
    b = V2.gates_v2(r, "B")
    assert set(b["graded_letters"]) == set("aghklpqzd") and b["passed"]["G2"]
    cfg = json.loads((ROOT / "configs/fingerspelling/l1_v2b_draft.json").read_text())
    assert "fsboard:0ba8" in cfg["data"]["exclude_persons"]
    with pytest.raises(ValueError, match="parity"):
        L1.route_rules(dict(cfg["data"], exclude_persons=[]))
    for c in "aghkl":
        r["per_letter"][c]["recall"] = 0.5
    assert not V2.gates_v2(r, "B")["passed"]["G2"]


# ---- B3: the v2 job --------------------------------------------------------------------------------------------------------

def test_v2_job_checks_split_and_rule_before_training():
    job = (ROOT / "runpod" / "fleet" / "fingerspelling_l1_v2.sh").read_text()
    order = [job.index(s) for s in ("fetch-split", "smoke --config", "start --config", "train --config")]
    assert order == sorted(order)
    assert "FSL2_DECLARED" in job and "training-runs/fingerspelling-l1-v2" in job
    assert "run_in \"$STEP_TIMEOUT\" align" not in job and "crop_p" not in job      # no word-crop stage
    pre_train = job[:job.index("fetch-split --out-dir")]
    assert "code-digest" in pre_train and "sha256sum reports/fingerspelling_instrument_rule_v2.md" in pre_train


class FakeStore:
    def __init__(self, objects=None):
        self.objects = dict(objects or {})

    def exists(self, key):
        return key in self.objects

    def get(self, key):
        return self.objects[key]


def test_start_does_not_consult_the_raw_landmark_bound(monkeypatch):
    import argparse
    written = {}

    class Store(FakeStore):
        pass
    monkeypatch.setattr(V2, "declared_rule", lambda **kw: "f" * 64)
    monkeypatch.setattr(V2.L1, "r2_store", lambda: Store())
    monkeypatch.setattr(V2.L1, "put_or_fail", lambda store, key, payload: written.setdefault(key, payload) and "written")
    args = argparse.Namespace(config=str(ROOT / "configs/fingerspelling/l1_v2_draft.json"), run="r", declared_sha="f" * 64)
    assert V2.cmd_start(args) == 0 and f"{V2.RUN_PREFIX}/started/r.json" in written


def test_g0_stats_paired_bootstrap():
    refs = ["kyoto", "paris", "berlin", "oslo"] * 20
    good = V2.g0_stats(refs, refs, refs, reps=200)
    assert good["clips"] == 80 and good["cer_ours"] == 0 and good["gap_hi"] == 0 and good["cer_ours_hi"] == 0
    worse = ["kyotx", "paris", "berlin", "osl"] * 20
    out = V2.g0_stats(refs, worse, refs, reps=200)
    assert out["cer_ours"] > out["cer_source"] == 0 and out["gap_hi"] >= out["gap"] > 0
    assert V2.g0_stats(["12"], ["1"], ["1"])["clips"] == 0                 # letters only
    # both bounds read only phrase-unseen clips when >= 50 exist; the all-clip gap is report only
    unseen = [k % 4 == 0 for k in range(80)]                                 # 20 unseen: too few -> all clips
    assert V2.g0_stats(refs, worse, refs, unseen, reps=50)["bounds_on"] == "all"
    refs2 = refs * 3
    worse2 = ["kyoto", "paris", "berlin", "oslo"] * 15 + ["kyotx", "parxs", "bexlin", "osxo"] * 45
    unseen2 = [k >= 60 for k in range(240)]                                  # 180 unseen clips, all read worse
    out = V2.g0_stats(refs2, worse2, refs2, unseen2, reps=200)
    assert out["bounds_on"] == "phrase_unseen" and out["clips_in_bounds"] == 180
    assert out["gap"] > out["gap_all_clips_report"] > 0                      # seen clips no longer dilute the gap


def test_g0_bootstrap_is_paired():
    """Correlated per-clip difficulty: ours and source both fail the same hard clips. A paired bootstrap gives a
    tight gap; resampling the two sides independently would not."""
    rng = np.random.default_rng(0)
    refs = ["abcdefghij"] * 200
    hard = rng.random(200) < 0.5
    src = ["xxxxxxxxxx" if h else "abcdefghij" for h in hard]
    ours = list(src)
    ours[0] = "abcdefghix"                                                   # one tiny difference
    out = V2.g0_stats(refs, ours, src, reps=500)
    assert 0 <= out["gap_hi"] < 0.01


def test_parity_alignment_finds_the_offset_and_refuses_short_sources():
    rng = np.random.default_rng(5)
    p, l, r = normalise(*face_scene(seed=16, frames=120), other_present=False)
    ours = (p, l, r, None, W, H)
    src = (p[7:], l[7:], r[7:] + rng.normal(0, 1e-4, size=r[7:].shape).astype(np.float32), None, W, H)
    out = V2.aligned_joint_error(ours, src)
    assert out["shift"] == 7 and max(out["joint_error"]) < 0.01
    assert V2.aligned_joint_error(ours, (p[:40], l[:40], r[:40], None, W, H)) is None


def test_fleurs_reconciliation_is_exact():
    counts = dict(sentences=3, negatives=1, terms_two_plus=2)
    sent = [dict(terms=["kyoto"]), dict(terms=["paris", "a"]), dict(terms=[])]
    assert V2.fleurs_reconcile(sent, ["", "", ""], counts)["ok"]
    assert not V2.fleurs_reconcile(sent[:2], ["", ""], counts)["ok"]                 # a missing sentence
    assert not V2.fleurs_reconcile(sent, ["", None, ""], counts)["ok"]              # an unread sentence
    assert not V2.fleurs_reconcile(sent + [dict(terms=[])], [""] * 4, counts)["ok"]  # an extra one
    assert V2.FLEURS_COUNTS == dict(sentences=1749, negatives=476, terms_two_plus=2818)
    summary = json.loads((ROOT / "reports/fingerspelling_fleurs_gate_summary.json").read_text())
    assert hashlib.sha256((ROOT / "reports/fingerspelling_fleurs_gate_summary.json").read_bytes()).hexdigest() == V2.FLEURS_SUMMARY_SHA256
    assert (summary["sentences_packed"], summary["sentences_without_fs"], summary["terms_two_plus_letters"]) == (1749, 476, 2818)
    r = good_result()
    r["fleurs"]["reconciliation"] = dict(ok=False)
    assert not V2.gates_v2(r, "A")["passed"]["G5F"]


def test_post_augmentation_positive_check_stress():
    """Low-visibility clips (hand on ~30% of frames) under maximal hand dropout, noise, speed-up and the distractor:
    no example keeps a label on an input without the spelling hand; reverts and dropped labels are counted."""
    clips = []
    for k in range(12):
        c = synthetic_clip(k, 60, prompt="abcd" if k % 2 else "xy", signer=f"s{k}", study="dmk_v3")
        c.pose[:, 7, :2], c.pose[:, 8, :2] = (610 / W, 690 / H), (470 / W, 690 / H)
        c.right[np.random.default_rng(k).random(60) > 0.3] = np.nan          # hand on ~30% of frames
        c.left = np.full_like(c.left, np.nan)
        clips.append(c)
    shard = FSB.pack_clips(clips, "dmk_v3-train.arrow-00000-of-00001", "x")
    d = dict(max_frames=768, min_present_share=0.25, features="v2", joints=21, release_layout="refuse",
             person_keys="global")
    corpus = L1.Corpus([shard], {"train", "dev"}, d)
    assert corpus.entries
    aug = dict(p=1.0, scale=[0.85, 1.15], rotate_degrees=12., shift=0.05, stretch=[0.45, 0.5], hand_drop_spans=8,
               hand_drop_max_frames=20, jitter=0., hand_noise=0.05, second_hand_p=1.0, no_hand_negative_p=0.)
    sl = FF.feature_slices_v2(21)
    flags = []
    for epoch in range(5):
        data = L1.ClipDataset(corpus, corpus.entries, False, aug, epoch)
        for k in range(len(data)):
            x, ids, flag = data[k]
            flags.append(flag)
            hand_zero = not x[:, sl["hand"]].any()
            present = x[:, sl["present"]][:, 0] > 0
            if ids:
                assert not hand_zero and present.sum() >= L1.ctc_min(ids) and present.mean() >= 0.25
            if hand_zero:
                assert ids == []
    assert L1.CHECK_REVERTED in flags                                          # the check fired and reverted
    counts = L1.collate([data[k] for k in range(len(data))])[3]
    assert set(counts) == {"reverted", "label_dropped"}


def test_positive_check_unit():
    class C:
        version, joints, min_present_share = "v2", 21, 0.25
    sl = FF.feature_slices_v2(21)
    x = np.zeros((20, FF.feature_dim_v2(21)), dtype=np.float32)
    assert L1.positive_ok(x, [], C()) and not L1.positive_ok(x, [3, 4], C())
    x[:5, sl["present"]] = 1                                                     # 5 of 20 = 0.25, >= ctc_min 2
    assert L1.positive_ok(x, [3, 4], C())
    assert not L1.positive_ok(x, [3, 4, 5, 6, 7, 8], C())                       # 5 < 6 frames
    x[:5, sl["present"]] = 0
    x[:4, sl["present"]] = 1                                                     # 0.2 < 0.25
    assert not L1.positive_ok(x, [3, 4], C())


# ---- centroid centring and the fixed low-pass ---------------------------------------------------------------------------

def test_centroid_centring_confines_a_wrist_error():
    p, l, r = normalise(*face_scene(seed=20), other_present=False)
    x0, _ = FF.features_v2(p, l, r, W, H, 30.)
    r2 = r.copy()
    r2[:, 0, :2] += 0.01                                       # move only the wrist point
    x1, _ = FF.features_v2(p, l, r2, W, H, 30.)
    sl = FF.feature_slices_v2(21)
    d = np.abs(x1[:, sl["hand"]] - x0[:, sl["hand"]]).reshape(len(x0), 21, 2)
    # every other joint moves by only 1/21 of the wrist shift (in hand units); wrist-relative features moved them all
    assert d[:, 1:].max() < 0.25 * d[:, 0].max()
    loc = x0[:, sl["hand"]].reshape(len(x0), 21, 2)
    np.testing.assert_allclose(loc.mean(axis=1), 0, atol=1e-5)             # centred on the joint centroid


def test_lowpass_cutoff_sigma_and_behaviour():
    sigma = FF.gaussian_sigma_frames(12.0)
    assert sigma == pytest.approx(np.sqrt(np.log(2)) / (2 * np.pi * 12) * 30)
    f = 12.0 / 30                                               # the response at the cutoff is 1/sqrt(2)
    assert np.exp(-2 * np.pi ** 2 * sigma ** 2 * f ** 2) == pytest.approx(2 ** -0.5)
    t = np.arange(120)
    present = np.ones(120, dtype=bool)
    slow = np.sin(2 * np.pi * 2 * t / 30)[:, None]               # 2 Hz: kept
    fast = np.sin(2 * np.pi * 14 * t / 30)[:, None]              # 14 Hz: attenuated
    assert np.abs(FF.lowpass(slow, present, 12.)[10:-10] - slow[10:-10]).max() < 0.02
    assert np.abs(FF.lowpass(fast, present, 3.)).max() < 0.2
    np.testing.assert_array_equal(FF.lowpass(fast, present, None), fast)


def test_lowpass_keeps_missing_frames_missing_and_does_not_cross_long_gaps():
    v = np.zeros((40, 1))
    v[:15] = 1.
    v[25:] = -1.
    present = np.ones(40, dtype=bool)
    present[15:25] = False                                       # a 10-frame gap: two runs, nothing crosses it
    out = FF.lowpass(v, present, 3.)
    np.testing.assert_allclose(out[:15], 1.)
    np.testing.assert_allclose(out[25:], -1.)
    np.testing.assert_array_equal(out[15:25], v[15:25])          # missing rows returned unchanged
    present2 = np.ones(40, dtype=bool)
    present2[20:22] = False                                      # a 2-frame gap is bridged for the filter only
    v2 = np.zeros((40, 1))
    v2[22:] = 1.
    out2 = FF.lowpass(v2, present2, 3.)
    assert 0 < out2[19, 0] < 1 and out2[20, 0] == v2[20, 0]
    p, l, r = normalise(*face_scene(seed=21), other_present=False)
    r[5:8] = np.nan
    x, _ = FF.features_v2(p, l, r, W, H, 30., lowpass_hz=12.)
    sl = FF.feature_slices_v2(21)
    assert not x[5:8, sl["hand"]].any() and not x[5:8, sl["present"]].any()


def test_every_reader_uses_the_same_lowpass(tmp_path):
    cfg = json.loads((ROOT / "configs/fingerspelling/l1_v2_draft.json").read_text())
    cfgb = json.loads((ROOT / "configs/fingerspelling/l1_v2b_draft.json").read_text())
    assert cfg["data"]["lowpass_hz"] == cfgb["data"]["lowpass_hz"] == 12.0
    _, d = route_a_setup(tmp_path)
    d["lowpass_hz"] = 12.0
    gate = FSB.pack_clips([synthetic_clip(1, 40, prompt="ab", signer="3", study="fleurs")], "fleurs-gate.arrow-00000-of-00001", "x")
    fl = L1.Corpus([gate], {"gate"}, d, fixed_split="gate", keep_all=True)
    assert fl.lowpass_hz == 12.0
    rec, pose, left, right, times = fl.landmarks(fl.entries[0])
    want, _ = FF.features_v2(pose, left, right, rec["width"], rec["height"], rec["fps"], times=times, lowpass_hz=12.)
    np.testing.assert_array_equal(fl.features(fl.entries[0]), want)


def test_distractor_raised_keeps_a_left_slot_spelling_hand():
    rng = np.random.default_rng(4)
    p, l, r = normalise(*face_scene(seed=22), other_present=False)
    left, right = r, np.full_like(r, np.nan)                                  # the spelling hand in the LEFT slot
    q, a, b = L1.apply_control("distractor_raised", p, left, right, rng)
    np.testing.assert_allclose(a, left)                                       # the spelling hand is not moved
    assert np.nanmedian(b[:, 0, 1]) < np.nanmedian(a[:, 0, 1])                # the distractor is raised above it
    assert FF.dominant_slot_v2(a, b) == "left"


def test_rest_hand_is_the_authored_shape_not_the_clips():
    rng = np.random.default_rng(5)
    p, l, r = normalise(*face_scene(seed=23), other_present=False)
    q, a, b = L1.apply_control("rest_hand", p, l, r, rng)
    shape = b[0] - b[0, :1]
    size = float(np.median(np.linalg.norm((r - r[:, :1])[:, 9, :2], axis=1)))
    want = FF.relaxed_rest_hand(size, mirrored=bool(np.median((r - r[:, :1])[:, 5, 0] - (r - r[:, :1])[:, 17, 0]) < 0))
    np.testing.assert_allclose(shape[:, :2], want[:, :2], atol=0.01)
    assert (want[[8, 12, 16, 20], 1] > want[[5, 9, 13, 17], 1]).all()          # fingertips hang below their knuckles


def test_fleurs_document_parse_and_unpaired_sentences_fail():
    assert V2.document_of("devtest_document_114_sentence_391_signer_1") == "devtest_document_114"
    assert V2.document_of("dev_document_0_sentence_2_signer_3") == "dev_document_0"
    with pytest.raises(ValueError):
        V2.document_of("document_1")
    counts = dict(sentences=2, negatives=0, terms_two_plus=2)
    lonely = [dict(terms=["kyoto"], signer="0", document="d1", id="a"),
              dict(terms=["paris"], signer="1", document="d2", id="b")]        # no cross-document partner
    rec = V2.fleurs_reconcile(lonely, ["", ""], counts)
    assert not rec["ok"] and rec["problems"]["unpaired_for_chance"]["got"] == 2


def test_slow_plan_v2_uses_clip_duration_and_caps_stretch():
    e = [L1.Entry(0, 0, "test", "s", "abcdefghij", list(range(10)), 30),     # 10 letters in 1 s -> 4.17 -> cap 2.0
         L1.Entry(0, 1, "test", "s", "abcd", [1, 2, 3, 4], 30),               # 4/s -> 1.67
         L1.Entry(0, 2, "test", "s", "ab", [1, 2], 30)]                       # 2/s -> not slowed
    plan = V2.slow_plan_v2(e)
    assert plan == [(0, 2.0), (1, pytest.approx(4 / 2.4))]


def test_t_upper_matches_student():
    v = [0.1, 0.2, 0.15, 0.12, 0.3, 0.05, 0.2, 0.18, 0.11]
    out = V2.t_upper(v)
    from scipy.stats import t as student
    assert out["hi"] == pytest.approx(np.mean(v) + student.ppf(0.975, 8) * np.std(v, ddof=1) / 3)
    assert V2.t_upper([0.1])["hi"] is None


def test_run_must_match_the_declaration(tmp_path):
    pins = {name: hashlib.sha256(b"{}").hexdigest() for name in V2.SPLIT_SHA256}
    for name in V2.SPLIT_SHA256:
        (tmp_path / name).write_text("{}")
    good = dict(rule_sha256="r" * 64, code_digest=V2.code_digest(), split_sha256=pins)
    import unittest.mock as um
    with um.patch.object(V2, "SPLIT_SHA256", pins):
        V2.check_run_matches_declaration(good, "r" * 64, tmp_path)
        for k, v in (("rule_sha256", "x"), ("code_digest", "x"), ("split_sha256", {})):
            with pytest.raises(SystemExit, match=k):
                V2.check_run_matches_declaration(dict(good, **{k: v}), "r" * 64, tmp_path)


def test_validate_reads_once(monkeypatch):
    import argparse
    monkeypatch.setattr(V2, "declared_rule", lambda **kw: "r" * 64)
    monkeypatch.setattr(V2, "localise", lambda cfg, split_dir: dict(route="A"))
    monkeypatch.setattr(V2.L1, "load_config", lambda path: dict(data={}))
    args = argparse.Namespace(config="c", run="r1", declared_sha="r" * 64, split_dir=None, device="cpu", out_dir="o")
    for done in ("validation/validation.json", "validation/started.json"):
        monkeypatch.setattr(V2.L1, "r2_store", lambda done=done: FakeStore({f"{V2.RUN_PREFIX}/runs/r1/{done}": b"{}"}))
        with pytest.raises(SystemExit, match="once"):
            V2.cmd_validate(args)


def test_v1_train_refuses_v2_configs(tmp_path):
    import argparse
    cfg = ROOT / "configs/fingerspelling/l1_v2_draft.json"
    args = argparse.Namespace(config=str(cfg), run="r", device="cpu", out_dir=str(tmp_path), allow_partial=False,
                              local_cache=str(tmp_path))
    with pytest.raises(SystemExit, match="v2 config"):
        L1.cmd_train(args)
    args.prefix = V2.RUN_PREFIX                                               # the v2 path still needs held-out persons
    c = json.loads(cfg.read_text())
    c["data"].pop("heldout_persons")
    (tmp_path / "c.json").write_text(json.dumps(c))
    args.config = str(tmp_path / "c.json")
    with pytest.raises(SystemExit, match="heldout_persons"):
        L1.cmd_train(args)


def test_corpus_asserts_route_a_entries_even_if_splitting_breaks(tmp_path, monkeypatch):
    """N5: with the test hash broken, test persons would land in train; the entry assertion must catch it."""
    shard, d = route_a_setup(tmp_path)
    monkeypatch.setattr(L1.RouteRules, "split", lambda self, ds, who: FSB.assign_split(ds, who))
    with pytest.raises(AssertionError, match="test person"):
        L1.Corpus([shard], {"train", "dev"}, d)


@pytest.mark.parametrize("key,value", [("heldout_phrase_unseen", False), ("person_keys", None)])
def test_route_a_requires_phrase_rule_and_person_keys(tmp_path, key, value):
    shard, d = route_a_setup(tmp_path)
    d[key] = value
    with pytest.raises(ValueError):
        L1.Corpus([shard], {"train", "dev"}, d)


def test_phrase_key_is_letters_only():
    assert FSB.phrase_key("Main St 12") == FSB.phrase_key("main st. 4") == FSB.phrase_key("mainst")
    assert FSB.phrase_key("123") == FSB.prompt_hash("123") and FSB.phrase_key("123") != FSB.phrase_key("456")


# ---- third review: preflight, batching, Route B rest hand, surviving mutations ----------------------------------------------

@pytest.mark.parametrize("joints", [21, 7])
def test_rest_hand_runs_on_both_routes(joints):
    rng = np.random.default_rng(6)
    p, l, r = normalise(*face_scene(seed=24), other_present=False)
    l, r = l[:, :joints], r[:, :joints]
    q, a, b = L1.apply_control("rest_hand", p, l, r, rng)
    assert b.shape[1] == joints and FF.present(b).any()
    x, _ = FF.features_v2(q, a, b, W, H, 30., joints=joints)
    assert np.isfinite(x).all()


def test_batched_reads_equal_one_at_a_time():
    from signtranslator.models import fingerspelling_ctc as M
    torch.manual_seed(0)
    model = M.FingerspellingCTC(M.CTCConfig(input_dim=12, dim=32, layers=2, heads=2, ff_mult=2, conv_kernel=5,
                                            dropout=0.0, max_frames=768)).eval()
    rng = np.random.default_rng(0)
    xs = {k: rng.normal(size=(int(n), 12)).astype(np.float32) for k, n in enumerate([5, 40, 41, 120, 600, 3, 77])}
    batched = V2.batched_short_reads(model, xs, frames_per_batch=1000)
    single = {k: V2.greedy_from_log_probs(V2.frame_log_probs(model, x)) for k, x in xs.items()}
    assert batched == single


def test_read_all_never_truncates(monkeypatch, tmp_path):
    """P3: a stretched read beyond 768 frames reaches the reader whole."""
    _, d = route_a_setup(tmp_path)
    gate = FSB.pack_clips([synthetic_clip(1, 600, prompt="ab", signer="3", study="fleurs")], "fleurs-gate.arrow-00000-of-00001", "x")
    corpus = L1.Corpus([gate], {"gate"}, d, fixed_split="gate")                  # not keep_all: max_frames 768 applies
    seen = []
    monkeypatch.setattr(V2, "windowed_log_probs", lambda model, x, device="cpu": seen.append(len(x)) or np.zeros((len(x), 3)))
    V2.read_all(None, corpus, corpus.entries, "cpu", stretch=1.5)
    assert seen and seen[0] > 768 and seen[0] == len(corpus.features(corpus.entries[0], stretch=1.5, truncate=False))


def test_training_phrase_keys_are_the_candidates_not_the_filtered_entries(tmp_path):
    """P18: a train-split clip dropped by a clip filter still counts as seen."""
    shard, d = route_a_setup(tmp_path)
    clips = [synthetic_clip(k, 40, prompt=phrase_of(k), signer=str(100 + k), study="aslfs2023") for k in range(40)]
    rules = L1.route_rules(d)
    k_train = next(k for k in range(40) if rules.split("train", rules.person(dict(study="aslfs2023", signer_id=str(100 + k)), f"aslfs2023:{100 + k}")) == "train"
                   and f"aslfs2023:{100 + k}" in json.loads(Path(d["signer_map"]).read_text()) and k not in (0, 1, 3))
    clips[k_train].right[:] = np.nan                                           # hand-scarce: filtered out of training
    clips[k_train].prompt = "uniquezzz"
    shard = FSB.pack_clips(clips, "aslfs2023-train.arrow-00000-of-00001", "x")
    corpus = L1.Corpus([shard], {"train", "dev"}, d)
    train = [e for e in corpus.entries if e.split == "train"]
    assert "uniquezzz" not in {e.prompt for e in train}
    assert FSB.phrase_key("uniquezzz") in L1.training_phrase_keys(corpus, train)


def test_g0_manifest_checks(tmp_path):
    """P14/P19: a missing, partial or non-matching manifest is refused; a blob must match its recorded SHA."""
    videos = V2.g0_video_list()
    names = [v["name"][:-4] + ".npz" for v in videos]
    blobs = {V2.G0_VIDEO_HOLISTIC + n: n.encode() for n in names}
    files = {n: hashlib.sha256(n.encode()).hexdigest() for n in names}

    class Store(FakeStore):
        def list(self, prefix):
            return [k for k in self.objects if k.startswith(prefix)]
    with pytest.raises(SystemExit, match="no G0 extraction manifest"):
        V2.check_g0_manifest(Store(blobs))
    good = dict(blobs, **{V2.G0_VIDEO_HOLISTIC + "MANIFEST.json": json.dumps(dict(complete=True, files=files)).encode()})
    assert V2.check_g0_manifest(Store(good)) == files
    partial = dict(good, **{V2.G0_VIDEO_HOLISTIC + "MANIFEST.json": json.dumps(dict(complete=False, files=files)).encode()})
    with pytest.raises(SystemExit):
        V2.check_g0_manifest(Store(partial))
    missing_obj = {k: v for k, v in good.items() if not k.endswith(names[0])}
    with pytest.raises(SystemExit):
        V2.check_g0_manifest(Store(missing_obj))
    store = Store(good)
    assert V2.verified_blob(store, V2.G0_VIDEO_HOLISTIC + names[0], names[0], files) == names[0].encode()
    store.objects[V2.G0_VIDEO_HOLISTIC + names[0]] = b"tampered"
    with pytest.raises(SystemExit, match="not the extraction"):
        V2.verified_blob(store, V2.G0_VIDEO_HOLISTIC + names[0], names[0], files)
    out = V2.g0_read(None, Store(blobs), dict(route="A"), "cpu")                 # P19: no manifest -> G0 fails
    assert out["clips_in_bounds"] == 0 and "manifest" in out["problem"]
    r = good_result()
    r["g0"] = out
    assert not V2.gates_v2(r, "A")["passed"]["G0"]


def test_one_source_copy_pairs_once():
    """P13."""
    used = set()
    assert V2.pair_once(used, ("s", 1)) and not V2.pair_once(used, ("s", 1)) and V2.pair_once(used, ("s", 2))


def test_route_b_split_files_and_shas(tmp_path, monkeypatch):
    """P16/P20: Route B reads the held-out persons from the pinned split files and records their SHAs."""
    import argparse
    pins = {name: hashlib.sha256(b"[]").hexdigest() for name in V2.SPLIT_SHA256}
    for name in V2.SPLIT_SHA256:
        (tmp_path / name).write_text("[]")
    monkeypatch.setattr(V2, "SPLIT_SHA256", pins)
    cfg = json.loads((ROOT / "configs/fingerspelling/l1_v2b_draft.json").read_text())
    d = V2.localise(cfg, tmp_path)
    assert d["heldout_persons"] == str(tmp_path / "heldout_persons.json") and "signer_map" not in d
    with pytest.raises(SystemExit):
        V2.localise(cfg, None)
    seen = {}
    monkeypatch.setattr(V2, "declared_rule", lambda **kw: "r" * 64)
    monkeypatch.setattr(V2.L1, "cmd_train", lambda ns: seen.setdefault("ns", ns) and 0)
    args = argparse.Namespace(config=str(ROOT / "configs/fingerspelling/l1_v2b_draft.json"), run="r", declared_sha="r" * 64,
                              split_dir=str(tmp_path), device="cpu", out_dir=str(tmp_path / "o"))
    V2.cmd_train(args)
    assert seen["ns"].extra_manifest["split_sha256"] == pins


def test_preflight_refuses_before_any_read(monkeypatch):
    class Store(FakeStore):
        def list(self, prefix):
            return [k for k in self.objects if k.startswith(prefix)]
    run = f"{V2.RUN_PREFIX}/runs/r"
    with pytest.raises(SystemExit, match="best.json"):
        V2.preflight(Store(), {}, run, "A")
    objs = {f"{run}/best.json": json.dumps(dict(best_epoch=3)).encode()}
    with pytest.raises(SystemExit, match="checkpoint"):
        V2.preflight(Store(objs), {}, run, "A")
    objs[f"{run}/checkpoints/epoch-003.pt"] = b"x"
    objs[V2.FLEURS_KEY] = b"not the pinned set"
    objs[V2.L1.G5_KEY] = b"g5"
    with pytest.raises(SystemExit, match="pin"):
        V2.preflight(Store(objs), {}, run, "A")


def test_fleurs_index_sentences_parse_and_pair():
    clips = [synthetic_clip(k, 20, prompt=("kyoto" if k % 2 else ""), signer=str(k % 2), study="fleurs") for k in range(4)]
    for k, c in enumerate(clips):
        c.video_name = f"dev_document_{k}_sentence_{k}_signer_{k % 2}"
    payload = FSB.pack_clips(clips, "fleurs-gate.arrow-00000-of-00001", "x")
    sent = V2.fleurs_index_sentences(payload)
    assert [s["document"] for s in sent] == [f"dev_document_{k}" for k in range(4)]
    clips[0].video_name = "bad"
    with pytest.raises(ValueError):
        V2.fleurs_index_sentences(FSB.pack_clips(clips, "fleurs-gate.arrow-00000-of-00001", "x"))


def test_job_runs_preflight_before_validate():
    job = (ROOT / "runpod" / "fleet" / "fingerspelling_l1_v2.sh").read_text()
    assert job.index("preflight --config") < job.index("validate --config")


def test_validate_runs_preflight_before_the_once_only_marker(monkeypatch):
    import argparse
    written = []
    monkeypatch.setattr(V2, "declared_rule", lambda **kw: "r" * 64)
    monkeypatch.setattr(V2, "localise", lambda cfg, split_dir: dict(route="A"))
    monkeypatch.setattr(V2.L1, "load_config", lambda path: dict(data={}))
    monkeypatch.setattr(V2, "check_run_matches_declaration", lambda *a, **k: None)
    monkeypatch.setattr(V2.L1, "r2_store", lambda: FakeStore({f"{V2.RUN_PREFIX}/runs/r1/manifest.json": b"{}"}))
    monkeypatch.setattr(V2.L1, "put_or_fail", lambda store, key, payload: written.append(key) or "written")

    def refuse(*a, **k):
        raise SystemExit("ALERT preflight: refused")
    monkeypatch.setattr(V2, "preflight", refuse)
    args = argparse.Namespace(config="c", run="r1", declared_sha="r" * 64, split_dir=None, device="cpu", out_dir="o")
    with pytest.raises(SystemExit, match="preflight"):
        V2.cmd_validate(args)
    assert not written                                                     # the once-only marker was not burnt
