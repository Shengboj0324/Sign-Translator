"""Instrument L1: features (fingerspelling_features.py), model and metrics (fingerspelling_ctc.py), the job script
(scripts/fingerspelling_l1.py) and the render-side bridge (scripts/fingerspelling_landmarks.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from signtranslator.data_engineering import fingerspelling_features as FF
from signtranslator.models import fingerspelling_ctc as M

W, H = 1080, 1920


def scene(frames=12, seed=0, slot="right", missing=()):
    """A synthetic signer in pixels: the spelling arm (MediaPipe chain 12-14-16) on the image left, its hand raised
    near the shoulder with fingers up and the thumb toward the midline; the other hand low (in the other slot) or absent.
    Returns pixel arrays pose (T, 25, 3), spelling hand (T, 21, 3), other hand (T, 21, 3)."""
    rng = np.random.default_rng(seed)
    pose = np.full((frames, 25, 3), 0., dtype=np.float64)
    base = {0: (540, 700), 11: (700, 950), 12: (380, 950), 13: (740, 1250), 14: (300, 1200), 15: (720, 1500),
            16: (360, 900)}
    for k in range(25):
        pose[:, k, :2] = base.get(k, (540, 800))
    pose[..., :2] += rng.normal(0, 3, size=pose[..., :2].shape)
    pose[..., 2] = rng.normal(0, 10, size=pose[..., 2].shape)
    # a hand template: wrist at 0, fingers up (y negative), thumb toward the midline (+x), pinky outward (-x)
    tmpl = np.zeros((21, 3))
    for f, (dx, top) in enumerate([(55, 70), (25, 150), (0, 160), (-22, 150), (-42, 120)]):
        for j in range(4):
            tmpl[1 + 4 * f + j] = (dx * (1 + 0.1 * j), -(30 + j * top / 4), 2. * j)
    hand = np.empty((frames, 21, 3))
    for t in range(frames):
        curl = 0.3 * np.sin(t / 2.)
        h = tmpl.copy()
        h[[8, 12, 16, 20], 1] *= 1 - curl
        hand[t] = h + rng.normal(0, 2, size=(21, 3))
    hand[..., :2] += pose[:, 16, None, :2]
    other = tmpl[None].repeat(frames, 0) * np.array([-1, 1, 1]) + np.array([720, 1520, 0])
    for t in missing:
        hand[t] = np.nan
    return pose, hand, other


def normalise(pose, spell, other, width=W, height=H, slot="right", other_present=True):
    div = np.array([width, height, width])
    p, s, o = pose / div, spell / div, other / div
    if not other_present:
        o = np.full_like(o, np.nan)
    left, right = (s, o) if slot == "left" else (o, s)
    return p.astype(np.float32), left.astype(np.float32), right.astype(np.float32)


def feats(pose, left, right, width=W, height=H, **kw):
    return FF.features(pose, left, right, width, height, fps=30., **kw)


# ---- features ------------------------------------------------------------------------------------------------------------

def test_feature_shape_and_finite():
    x, info = feats(*normalise(*scene()))
    assert x.shape == (12, FF.FEATURE_DIM) == (12, 97) and np.isfinite(x).all()
    assert info["slot"] == "right" and info["chain"] == 1 and not info["mirrored"]
    assert FF.feature_dim(True) == 145
    sl = FF.feature_slices(False)
    assert sl["present"] == slice(52, 53) and sl["wrist_velocity"].stop == 97


def test_mirror_with_label_swap_is_invariant():
    p, l, r = normalise(*scene(seed=1))
    x0, i0 = feats(p, l, r)
    x1, i1 = feats(*FF.mirror_inputs(p, l, r))
    assert i1["mirrored"] and not i0["mirrored"] and i1["slot"] == "left"
    np.testing.assert_allclose(x1, x0, atol=1e-5)


def test_mirror_without_label_swap_is_invariant():
    p, l, r = normalise(*scene(seed=2))
    x0, _ = feats(p, l, r)
    q, m, n = p.copy(), l.copy(), r.copy()
    for a in (q, m, n):
        a[..., 0] = 1 - a[..., 0]
    x1, _ = feats(q, m, n)
    np.testing.assert_allclose(x1, x0, atol=1e-5)


def test_canvas_aspect_translation_and_scale_invariance():
    pose, spell, other = scene(seed=3)
    x0, _ = feats(*normalise(pose, spell, other))
    shift = np.array([150., -80., 0.])
    x1, _ = feats(*normalise(pose + shift, spell + shift, other + shift, width=1536, height=1536), width=1536, height=1536)
    np.testing.assert_allclose(x1, x0, atol=1e-4)
    k = 0.6
    x2, _ = feats(*normalise(pose * k, spell * k, other * k))
    np.testing.assert_allclose(x2, x0, atol=1e-4)


def test_two_d_features_ignore_z_and_z_option_uses_sign():
    pose, spell, other = scene(seed=4)
    x0, _ = feats(*normalise(pose, spell, other))
    spell2 = spell.copy()
    spell2[..., 2] *= -5
    x1, _ = feats(*normalise(pose, spell2, other))
    np.testing.assert_array_equal(x1, x0)
    p, l, r = normalise(pose, spell, other)
    zp, _ = feats(p, l, r, use_z=True, z_sign=1.)
    zm, _ = feats(p, l, r, use_z=True, z_sign=-1.)
    hand = FF.feature_slices(True)["hand"]
    a, b = zp[:, hand].reshape(-1, 21, 3), zm[:, hand].reshape(-1, 21, 3)
    np.testing.assert_allclose(a[..., :2], b[..., :2], atol=1e-6)
    np.testing.assert_allclose(a[..., 2], -b[..., 2], atol=1e-6)
    assert np.abs(a[..., 2]).max() > 0


def test_missing_hand_frames_zero_and_flagged():
    x, _ = feats(*normalise(*scene(missing=(3, 4))))
    sl = FF.feature_slices(False)
    assert (x[[3, 4], sl["present"]] == 0).all() and (x[[3, 4], sl["hand"]] == 0).all()
    assert (x[[3, 4, 5], sl["hand_velocity"]] == 0).all()        # velocity needs both frames
    assert (x[[0, 1, 2, 6], sl["present"]] == 1).all()


def test_dominant_slot_rules():
    pose, spell, other = scene()
    p, l, r = normalise(pose, spell, other, other_present=False)
    assert FF.dominant_slot(l, r) == "right"
    p, l, r = normalise(pose, spell, other, slot="left", other_present=False)
    assert FF.dominant_slot(l, r) == "left"
    # both present on every frame: the raised hand wins (the other hand rests low)
    p, l, r = normalise(pose, spell, other)
    assert FF.dominant_slot(l, r) == "right"
    p, l, r = normalise(pose, spell, other, slot="left")
    assert FF.dominant_slot(l, r) == "left"


def test_resample_lengths_gaps_and_identity():
    a = np.arange(10 * 21 * 3, dtype=np.float32).reshape(10, 21, 3)
    np.testing.assert_array_equal(FF.resample_landmarks(a, 30., 30.), a)
    assert len(FF.resample_landmarks(a, 24., 30.)) == int(round(9 / 24 * 30)) + 1
    assert len(FF.resample_landmarks(a, 30., 30., stretch=2.)) == 19
    b = a.copy()
    b[4:6] = np.nan
    out = FF.resample_landmarks(b, 30., 30., stretch=2.)
    assert np.isnan(out[8:11]).all() and np.isfinite(out[:7]).all()
    np.testing.assert_allclose(FF.resample_landmarks(a, 30., 30., stretch=2.)[1], (a[0] + a[1]) / 2)
    with pytest.raises(ValueError):
        FF.resample_landmarks(a, 0., 30.)


def test_holistic_array_layout():
    h = np.full((2, 553, 3), np.nan, dtype=np.float32)
    h[:, 478:511] = 0.5
    h[0, 532:553] = 0.25
    h[1, 532:540] = 0.25                                   # a partly filled hand counts as missing
    pose, left, right = FF.from_holistic_array(h)
    assert pose.shape == (2, 25, 3) and FF.present(right).tolist() == [True, False] and not FF.present(left).any()
    assert np.isnan(right[1]).all()
    with pytest.raises(ValueError):
        FF.from_holistic_array(np.zeros((2, 543, 3)))


def test_chirality_and_thumb_side():
    pose, spell, other = scene(frames=20)
    p, l, r = normalise(pose, spell, other)
    c = FF.canonical(p, l, r, W, H, use_z=True)
    assert FF.thumb_midline_share(c["hand"]) == 1.0
    hand = c["hand"].copy()
    curl = hand.copy()
    curl[:, [8, 12, 16, 20], 2] += 3.0                     # fingertips moved toward +z
    a = FF.chirality(curl)
    flipped = curl * np.array([1, 1, -1])
    b = FF.chirality(flipped)
    assert a is not None and b is not None and a == 1 - b and a in (0.0, 1.0)
    assert FF.chirality(hand[:2]) is None


# ---- model and metrics -----------------------------------------------------------------------------------------------------

def test_charset_encode_decode():
    ids, dropped = M.encode("Bob 1-é")
    assert dropped == 1 and M.decode(ids) == "bob 1-"
    assert M.VOCAB == len(M.CHARSET) + 1 and M.CHARSET.index(" ") == 0 and M.BLANK == 0
    assert M.ctc_min_frames(M.encode("jazz")[0]) == 5 and M.ctc_min_frames([]) == 0


def test_greedy_decode_merges_repeats_and_drops_blanks():
    a, b = M.encode("a")[0][0], M.encode("b")[0][0]
    path = [0, a, a, 0, a, b, b, 0]
    lp = torch.full((1, 8, M.VOCAB), -10.)
    for t, k in enumerate(path):
        lp[0, t, k] = 0.
    assert M.decode(M.greedy_decode(lp, torch.tensor([8]))[0]) == "aab"
    assert M.decode(M.greedy_decode(lp, torch.tensor([3]))[0]) == "a"


def test_alignment_metrics():
    assert M.edit_distance("kitten", "sitting") == 3 and M.edit_distance("", "ab") == 2 and M.edit_distance("ab", "ab") == 0
    assert M.cer(["abcd", "ab"], ["abed", ""]) == pytest.approx(3 / 6)
    with pytest.raises(ValueError):
        M.cer(["a"], [])
    pc = M.per_char(["ab", "b"], ["ac", "b"])
    assert pc["a"]["recall"] == 1.0 and pc["b"]["recall"] == 0.5 and pc["b"]["substituted_as"] == {"c": 1}
    assert pc["c"]["precision"] == 0.0 and pc["z"]["recall"] is None
    ops = M.align("abc", "axc")
    assert [o[0] for o in ops] == ["match", "sub", "match"]


def tiny():
    torch.manual_seed(0)
    return M.FingerspellingCTC(M.CTCConfig(input_dim=97, dim=32, layers=2, heads=2, ff_mult=2, conv_kernel=5, dropout=0.,
                                           max_frames=64)).eval()


def test_padding_does_not_change_valid_outputs():
    m = tiny()
    x = torch.randn(1, 20, 97)
    other = torch.randn(1, 40, 97)
    alone = m(x, torch.tensor([20]))
    batch = torch.zeros(2, 40, 97)
    batch[0, :20] = x[0]
    batch[0, 20:] = 1e3                                       # garbage in the padding must not leak
    batch[1] = other[0]
    out = m(batch, torch.tensor([20, 40]))
    torch.testing.assert_close(out[0, :20], alone[0], atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError):
        m(torch.zeros(1, 65, 97), torch.tensor([65]))


def test_normaliser_and_loss():
    m = tiny()
    m.set_normaliser(np.ones(97), np.zeros(97))
    assert float(m.std.min()) == pytest.approx(1e-3)
    lp = m(torch.randn(2, 10, 97), torch.tensor([10, 4]))
    loss = M.ctc_loss(lp, torch.tensor([10, 4]), [[1, 2], [3, 3, 3, 3, 3]])   # the second cannot align in 4 frames
    assert torch.isfinite(loss)
    assert M.parameter_count(m) > 0


def test_full_size_model_is_twelve_million():
    assert 11_000_000 < M.parameter_count(M.FingerspellingCTC(M.CTCConfig())) < 14_000_000


def test_cosine_lr():
    assert M.cosine_lr(0, 100, 10, 1.) == pytest.approx(0.1)
    assert M.cosine_lr(10, 100, 10, 1.) == pytest.approx(1.)
    assert M.cosine_lr(100, 100, 10, 1.) == pytest.approx(0.02)


# ---- the job script ------------------------------------------------------------------------------------------------------

L1 = pytest.importorskip("scripts.fingerspelling_l1")


def test_batches_cover_once_within_budget():
    rng = np.random.default_rng(0)
    lengths = rng.integers(20, 300, size=500)
    batches = L1.make_batches(lengths, 2000, rng)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(500))
    assert all(max(lengths[b]) * len(b) <= 2000 or len(b) == 1 for b in batches)


def test_controls():
    pose, spell, other = scene(frames=10)
    p, l, r = normalise(pose, spell, other)
    rng = np.random.default_rng(0)
    q, m, n = L1.apply_control("no_hand", p, l, r, rng)
    assert np.isnan(m).all() and np.isnan(n).all() and np.array_equal(q, p)
    q, m, n = L1.apply_control("still", p, l, r, rng)
    assert all(np.array_equal(n[0], n[t]) for t in range(10))
    q, m, n = L1.apply_control("shuffled", p, l, r, rng)
    assert sorted(map(tuple, n[:, 0, :2].tolist())) == sorted(map(tuple, r[:, 0, :2].tolist())) and not np.array_equal(n, r)
    q, m, n = L1.apply_control("reversed", p, l, r, rng)
    np.testing.assert_array_equal(n, r[::-1])
    with pytest.raises(ValueError):
        L1.apply_control("x", p, l, r, rng)


def test_chance_never_scores_a_reading_against_its_own_reference():
    refs = [f"{chr(97 + k)}" * 3 for k in range(10)]
    assert L1.chance_cer(refs, refs) == pytest.approx(1.0)


def test_signer_bootstrap_matches_corpus_cer():
    entries = [L1.Entry(0, k, "test", f"s{k % 3}", "", [], 10) for k in range(6)]
    refs = ["abc", "abcd", "ab", "abc", "a", "abcde"]
    hyps = ["abc", "abd", "", "abc", "b", "abcde"]
    out = L1.signer_bootstrap(entries, refs, hyps, reps=200)
    assert out["cer"] == pytest.approx(M.cer(refs, hyps)) and out["lo"] <= out["cer"] <= out["hi"] and out["signers"] == 3


def test_complete_sets():
    names = [f"daun_v3-test.arrow-{k:05d}-of-00003" for k in range(3)] + ["daun_v3-train.arrow-00001-of-00002"]
    s = L1.complete_sets(names)
    assert s["daun_v3-test"]["complete"] and not s["daun_v3-train"]["complete"]
    with pytest.raises(ValueError):
        L1.complete_sets(names + ["daun_v3-test.arrow-00000-of-00004"])


def test_validate_refuses_a_draft_rule(tmp_path):
    draft = tmp_path / "rule.md"
    draft.write_text("**Status: DRAFT**\n")
    with pytest.raises(SystemExit):
        L1.declared_rule_sha(draft)
    with pytest.raises(SystemExit):
        L1.declared_rule_sha()                       # the repository's rule is a draft today
    ok = tmp_path / "ok.md"
    ok.write_text("Status: DECLARED 2027\n")
    assert len(L1.declared_rule_sha(ok)) == 64


def test_gates_follow_thresholds():
    letters = {c: dict(count=100, recall=0.9, precision=0.9) for c in M.LETTERS}
    result = dict(letters_only=dict(hi=0.2), per_letter=letters, chance_cer=0.9,
                  controls=dict(no_hand=dict(letters_per_clip=0.1, cer=0.99), still=dict(cer=0.9), shuffled=dict(cer=0.85)),
                  slow_2_4=dict(cer=0.25, cer_unstretched_same_clips=0.2))
    assert L1.gates(result)["all_passed"]
    for c in "abcdefg":
        letters[c]["recall"] = 0.5
    out = L1.gates(result)
    assert not out["passed"]["G2"] and len(out["graded_letters"]) == 19
    result["controls"]["shuffled"]["cer"] = 0.79
    assert not L1.gates(result)["passed"]["G3c"]


def synthetic_shard(n=12, split="train"):
    from signtranslator.data_engineering import fsboard as F
    clips = []
    for k in range(n):
        pose, spell, other = scene(frames=40 + k, seed=k)
        p, l, r = normalise(pose, spell, other, other_present=False)
        clips.append(F.Clip(video_name=f"s{k}.mp4", signer_id=f"sig{k}", prompt="ab" if k % 2 else "c d", fps=30.,
                            width=W, height=H, study="daun_v3", split=split, pose=p, left=l, right=r,
                            timestamps=np.arange(len(p))))
    return F.pack_clips(clips, f"daun_v3-{split}.arrow-00000-of-00001", "synthetic")


def test_corpus_filters_are_counted():
    cfg = dict(max_frames=50, min_present_share=0.25)
    corpus = L1.Corpus([synthetic_shard()], {"train", "dev"}, cfg, stretch_max=1.0)
    assert len(corpus.entries) + corpus.dropped["too_long"] == 12 and corpus.dropped["too_long"] == 1   # 51 frames > 50
    test_only = L1.Corpus([synthetic_shard()], {"test"}, cfg)
    assert not test_only.entries and test_only.dropped["split"] == 12
    x = corpus.features(corpus.entries[0], rng=np.random.default_rng(0),
                        aug=dict(p=1., scale=[.9, 1.1], rotate_degrees=10., shift=.05, stretch=[1., 1.2],
                                 hand_drop_spans=1, hand_drop_max_frames=3, jitter=.002))
    assert x.shape[1] == 97 and np.isfinite(x).all()


def test_train_end_to_end_on_a_synthetic_cache(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "daun_v3-train.arrow-00000-of-00001.npz").write_bytes(synthetic_shard(16))
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/fingerspelling/l1_v1.json").read_text())
    cfg["model"] = cfg["smoke"]["model"]
    cfg["train"].update(epochs=1, workers=0, frames_per_batch=512, warmup_steps=2, eval_every_epochs=1)
    (tmp_path / "c.json").write_text(json.dumps(cfg))
    out = tmp_path / "out"
    assert L1.main(["train", "--config", str(tmp_path / "c.json"), "--run", "t", "--device", "cpu", "--out-dir", str(out),
                    "--local-cache", str(cache)]) == 0
    best = json.loads((out / "best.json").read_text())
    assert best["best_epoch"] == 1 and (out / "epoch-001.pt").exists()
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["clips"]["train"] + manifest["clips"]["dev"] == 16 - sum(
        v for k, v in manifest["dropped"].items() if k != "chars_dropped")
    ck = torch.load(out / "epoch-001.pt", weights_only=False)
    m = M.FingerspellingCTC(M.CTCConfig(**ck["config"]))
    m.load_state_dict(ck["model"])
    assert float(m.std.mean()) != 1.0                       # the normaliser travels with the checkpoint


# ---- the render-side bridge ----------------------------------------------------------------------------------------------

BR = pytest.importorskip("scripts.fingerspelling_landmarks")


def test_spelling_hand_must_sit_on_the_spelling_arm():
    pose, spell, other = scene(frames=6)
    p, l, r = normalise(pose, spell, other)
    found, c = BR.spelling_hand_found(p, l, r, W, H)
    assert found.all() and c["slot"] == "right"
    r2 = r.copy()
    r2[2, :, 0] += 0.3                                     # a detection far from the arm's wrist is not the spelling hand
    found, _ = BR.spelling_hand_found(p, l, r2, W, H)
    assert found.tolist() == [True, True, False, True, True, True]


def test_describe_reads_a_holistic_file(tmp_path):
    pose, spell, other = scene(frames=8)
    p, l, r = normalise(pose, spell, other, width=768, height=768)
    h = np.full((8, 553, 3), np.nan, dtype=np.float32)
    h[:, 478:503] = p
    h[:, 511:532] = l
    h[:, 532:553] = r
    np.savez(tmp_path / "x.npz", holistic=h.astype(np.float16), size=np.array([768, 768]), times=np.arange(8) / 24)
    d = BR.describe(tmp_path / "x.npz")
    assert d["frames"] == 8 and d["spelling_hand_share"] == 1.0 and d["features_finite"] and d["feature_dim"] == 97
    assert d["thumb_midline_share"] == 1.0
