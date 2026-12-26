"""Instrument L1: features (fingerspelling_features.py), model and metrics (fingerspelling_ctc.py), the job script
(scripts/fingerspelling_l1.py) and the render-side bridge (scripts/fingerspelling_landmarks.py)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import fingerspelling_g5 as G5
from scripts import fingerspelling_l1 as L1
from scripts import fingerspelling_landmarks as BR
from signtranslator.data.text_motion_dataset import DirectoryStore
from signtranslator.data_engineering import fingerspelling_features as FF
from signtranslator.data_engineering import fsboard as F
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
    assert len(L1.declared_rule_sha()) == 64         # the repository's rule is declared
    ok = tmp_path / "ok.md"
    ok.write_text("Status: DECLARED 2027\n")
    assert len(L1.declared_rule_sha(ok)) == 64


def good_result(letters=None):
    letters = letters or {c: dict(count=100, recall=0.9, precision=0.9) for c in M.LETTERS}
    return dict(letters_only=dict(hi=0.2), per_letter=letters, chance_cer=0.9,
                controls=dict(no_hand=dict(letters_per_clip=0.1, cer=0.99), still=dict(cer=0.9), shuffled=dict(cer=0.85)),
                slow_rate=dict(clips=200, cer=0.25, cer_unstretched_same_clips=0.2),
                cross_domain=dict(letters_only=dict(hi=0.3, characters=400)))


def test_gates_follow_thresholds():
    letters = {c: dict(count=100, recall=0.9, precision=0.9) for c in M.LETTERS}
    result = good_result(letters)
    assert L1.gates(result)["g1_to_g5_passed"]
    for c in "abcdefg":
        letters[c]["recall"] = 0.5
    out = L1.gates(result)
    assert not out["passed"]["G2"] and len(out["graded_letters"]) == 19
    result["controls"]["shuffled"]["cer"] = 0.79
    assert not L1.gates(result)["passed"]["G3c"]


def synthetic_clip(k, frames, split="train", prompt=None, signer=None, study="daun_v3", hand_frames=None):
    pose, spell, other = scene(frames=frames, seed=k)
    p, l, r = normalise(pose, spell, other, other_present=False)
    if hand_frames is not None:
        r[hand_frames:] = np.nan
    return F.Clip(video_name=f"{study}-{split}-{k}.mp4", signer_id=signer or f"sig{k}",
                  prompt=prompt or ("ab" if k % 2 else "c d"), fps=30., width=W, height=H, study=study, split=split,
                  pose=p, left=l, right=r, timestamps=np.arange(len(p)) * 33333)


def synthetic_shard(n=12, split="train", clips=None, name=None):
    clips = clips if clips is not None else [synthetic_clip(k, 40 + k, split) for k in range(n)]
    return F.pack_clips(clips, name or f"daun_v3-{split}.arrow-00000-of-00001", "synthetic")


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
    assert "CC BY 4.0" in ck["data_attribution"] and "CC BY 4.0" in manifest["data_attribution"]
    assert "CC BY 4.0" in best["data_attribution"] and best["ctc_impossible_items"] >= 0
    assert set(json.loads((out / "train_tokens.json").read_text())) <= {"ab", "c", "d"}


# ---- the render-side bridge ----------------------------------------------------------------------------------------------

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


# ---- review fixes: data access, schedule, signers, G4, G5, controls, low items ------------------------------------------------

def tiny_config(tmp_path, studies=("daun_v3",)):
    cfg = json.loads((Path(__file__).resolve().parents[1] / "configs/fingerspelling/l1_v1.json").read_text())
    cfg["model"] = cfg["smoke"]["model"]
    cfg["data"]["studies"] = list(studies)
    cfg["train"].update(epochs=1, workers=0, frames_per_batch=512, warmup_steps=2, eval_every_epochs=1)
    path = tmp_path / "c.json"
    path.write_text(json.dumps(cfg))
    return path


def broken_landmarks(payload: bytes) -> bytes:
    """The same cache file with its landmark arrays unusable: only its JSON index can be read."""
    import io
    with np.load(io.BytesIO(payload)) as z:
        parts = {k: z[k] for k in z.files}
    parts["pose"] = np.zeros(1)
    buf = io.BytesIO()
    np.savez(buf, **parts)
    return buf.getvalue()


def store_with_cache(tmp_path, test_signer="other"):
    store = DirectoryStore(tmp_path / "r2")
    test = synthetic_shard(clips=[synthetic_clip(k, 40, "test", signer=test_signer if k == 0 else f"t{k}") for k in range(4)],
                           name="daun_v3-test.arrow-00000-of-00001")
    store.put(L1.cache_prefix("daun_v3", "train") + "daun_v3-train.arrow-00000-of-00001.npz", synthetic_shard(16))
    store.put(L1.cache_prefix("daun_v3", "test") + "daun_v3-test.arrow-00000-of-00001.npz", broken_landmarks(test))
    return store


def test_train_reads_train_files_only_and_checks_test_signers_from_the_index(tmp_path, monkeypatch):
    store = store_with_cache(tmp_path)
    monkeypatch.setattr(L1, "r2_store", lambda: store)
    out = tmp_path / "out"
    # the test file's landmarks are broken: training succeeds only if it never decompresses them
    assert L1.main(["train", "--config", str(tiny_config(tmp_path)), "--run", "r1", "--device", "cpu", "--out-dir", str(out)]) == 0
    manifest = json.loads((out / "manifest.json").read_text())
    assert all("/train/" in c["key"] for c in manifest["cache"]) and manifest["test_signers_checked_from_index"] == 4
    assert store.exists(f"{L1.RUN_PREFIX}/runs/r1/checkpoints/epoch-001.pt")
    with pytest.raises(SystemExit):              # a run name is used once
        L1.main(["train", "--config", str(tiny_config(tmp_path)), "--run", "r1", "--device", "cpu", "--out-dir", str(out)])


def test_train_refuses_a_test_signer_in_train(tmp_path, monkeypatch):
    store = store_with_cache(tmp_path, test_signer="sig3")
    monkeypatch.setattr(L1, "r2_store", lambda: store)
    with pytest.raises(SystemExit, match="disjoint"):
        L1.main(["train", "--config", str(tiny_config(tmp_path)), "--run", "r2", "--device", "cpu", "--out-dir", str(tmp_path / "o")])


def test_train_refuses_an_incomplete_train_set(tmp_path, monkeypatch):
    store = store_with_cache(tmp_path)
    monkeypatch.setattr(L1, "r2_store", lambda: store)
    with pytest.raises(SystemExit, match="incomplete"):           # dmk_v3 is missing
        L1.main(["train", "--config", str(tiny_config(tmp_path, ("daun_v3", "dmk_v3"))), "--run", "r3", "--device", "cpu",
                 "--out-dir", str(tmp_path / "o")])


def test_local_cache_refuses_test_files(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "daun_v3-test.arrow-00000-of-00001.npz").write_bytes(synthetic_shard(4, "test"))
    with pytest.raises(SystemExit):
        L1.main(["train", "--config", str(tiny_config(tmp_path)), "--run", "t", "--device", "cpu",
                 "--out-dir", str(tmp_path / "o"), "--local-cache", str(cache)])


def test_source_completeness():
    names = [f"daun_v3-train.arrow-{k:05d}-of-00002" for k in range(2)] + ["daun_v3-test.arrow-00000-of-00001"]
    sets = L1.complete_sets(names)
    assert L1.sets_complete(sets, ["daun_v3"], ("train", "test"))
    assert not L1.sets_complete(sets, ["daun_v3", "dmk_v3"], ("train", "test"))
    assert not L1.sets_complete(L1.complete_sets(names[1:]), ["daun_v3"], ("train",))


def test_a_study_without_a_test_split_is_complete_when_its_train_is():
    names = [f"daun_v3-train.arrow-{i:05d}-of-00002" for i in range(2)] + [f"daun_v3-test.arrow-{i:05d}-of-00002" for i in range(2)]
    names += [f"dmk_v3-train.arrow-{i:05d}-of-00003" for i in range(3)]
    sets = L1.complete_sets(names)
    assert L1.sets_complete(sets, ["daun_v3", "dmk_v3"], ("train", "test"))      # dmk_v3 has no test split by design
    assert L1.sets_complete(sets, ["daun_v3", "dmk_v3"], ("test",))
    assert not L1.sets_complete(L1.complete_sets(names[:-1]), ["daun_v3", "dmk_v3"], ("train", "test"))   # dmk train incomplete
    assert not L1.sets_complete(L1.complete_sets(names[:3] + names[4:]), ["daun_v3", "dmk_v3"], ("train", "test"))  # daun test incomplete
    no_test = [n for n in names if "-test." not in n]
    assert not L1.sets_complete(L1.complete_sets(no_test), ["daun_v3", "dmk_v3"], ("train", "test"))      # no test split anywhere


def test_schedule_ends_low_when_time_runs_out():
    peak = 1e-3
    assert M.lr_at(10_000, progress=1.0, warmup=100, peak=peak) == pytest.approx(0.02 * peak)
    assert M.lr_at(10_000, progress=0.0, warmup=100, peak=peak) == pytest.approx(peak)
    assert M.lr_at(9, progress=0.0, warmup=100, peak=peak) == pytest.approx(0.1 * peak)
    assert M.lr_at(5, progress=2.0, warmup=10, peak=peak) == pytest.approx(0.6 * 0.02 * peak)


def test_ctc_impossible_items_are_counted():
    assert M.ctc_infeasible([3, 10], [[1, 1, 1], [2]]) == 1          # 1,1,1 needs 5 frames


def test_hand_scarce_and_ctc_infeasible_filters():
    clips = [synthetic_clip(0, 40, prompt="ab"), synthetic_clip(1, 40, prompt="ab", hand_frames=8),       # 20% hand
             synthetic_clip(2, 6, prompt="abcdefgh"), synthetic_clip(3, 12, prompt="aaaaaa")]            # 6 < 8; 12 >= 11
    corpus = L1.Corpus([synthetic_shard(clips=clips)], {"train", "dev"}, dict(max_frames=768, min_present_share=0.25))
    assert corpus.dropped["hand_scarce"] == 1 and corpus.dropped["ctc_infeasible"] == 1 and len(corpus.entries) == 2
    shrunk = L1.Corpus([synthetic_shard(clips=[synthetic_clip(3, 12, prompt="aaaaaa")])], {"train", "dev"},
                       dict(max_frames=768), stretch_min=0.8)                                       # 12 x 0.8 < 11
    assert shrunk.dropped["ctc_infeasible"] == 1


def test_resample_takes_the_nearer_frame_across_a_gap():
    a = np.zeros((3, 21, 3), dtype=np.float32)
    a[0] = np.nan
    a[2] = 2.
    out = FF.resample_landmarks(a, 10., 30.)                 # positions 0, 1/3, 2/3, 1, ...
    assert np.isnan(out[1]).all() and np.isfinite(out[2]).all() and float(out[2, 0, 0]) == 0.


def test_resample_follows_timestamps_and_ignores_bad_ones():
    a = np.arange(4 * 21 * 3, dtype=np.float32).reshape(4, 21, 3)
    times = np.array([0., .1, .3, .4])                         # irregular: one frame missing in the middle
    out = FF.resample_landmarks(a, 7.5, 10., times=times)     # nominal 7.5 fps: the same 0.4 s span
    assert len(out) == 5
    np.testing.assert_allclose(out[2], (a[1] + a[2]) / 2)     # t=0.2 lies halfway between the frames at 0.1 and 0.3
    np.testing.assert_allclose(out[3], a[2])                   # t=0.3 is the third frame (the nominal clock says 2.25)
    assert len(FF.resample_landmarks(a, 10., 10., times=np.arange(4) * 1e-6)) == 4      # implausible span: nominal rate
    assert len(FF.resample_landmarks(a, 10., 10., times=times)) == 4      # 0.4 s against 0.3 s nominal: over 25%, nominal
    assert FF.usable_times([0., 0., 1., 2.], 4) is None


def test_left_handed_signer_is_mirrored_to_the_canonical_frame():
    pose, spell, other = scene(seed=5)
    right_handed = normalise(pose, spell, other)
    p, l, r = FF.mirror_inputs(*right_handed)                 # the mirror image: a left-handed signer
    x0, i0 = feats(*right_handed)
    x1, i1 = feats(p, l, r)
    assert i1["mirrored"] and not i0["mirrored"] and i1["slot"] == "left"
    np.testing.assert_allclose(x1, x0, atol=1e-5)


def test_slow_plan_counts_all_signed_characters_over_hand_time():
    e = [L1.Entry(0, 0, "test", "s", "ab 12", [], 60), L1.Entry(0, 1, "test", "s", "abcd", [], 60),
         L1.Entry(0, 2, "test", "s", "a", [], 60)]
    # 4 signed characters in 30 hand frames = 4 letters/s -> stretch 1.67; 4 in 60 frames = 2/s -> not slowed; 1 -> no
    plan = L1.slow_plan(e, [30, 60, 30])
    assert [k for k, _ in plan] == [0] and plan[0][1] == pytest.approx(4 / 2.4)
    assert L1.slow_plan(e, [45, 60, 30]) == []                # 2.67 letters/s: stretch 1.11 < 1.25
    assert L1.slow_plan(e, [30, 60, 30], max_frames=90) == []
    assert L1.signed_characters("a b-1") == 4


def test_gate_g3c_needs_both_clauses_and_g4_and_g5():
    r = good_result()
    r["chance_cer"] = 1.0
    assert not L1.gates(r)["passed"]["G3c"]                    # 0.85 >= 0.80 but < chance - 0.10
    r = good_result()
    r["slow_rate"].update(cer=0.31)
    assert not L1.gates(r)["passed"]["G4"]
    r = good_result()
    r["slow_rate"].update(clips=50)
    assert not L1.gates(r)["passed"]["G4"]
    r = good_result()
    r.pop("cross_domain")
    out = L1.gates(r)
    assert not out["passed"]["G5"] and not out["g1_to_g5_passed"]
    r = good_result()
    r["cross_domain"]["letters_only"]["characters"] = 299
    assert not L1.gates(r)["passed"]["G5"]
    r = good_result()
    r["cross_domain"]["letters_only"]["hi"] = 0.36
    assert not L1.gates(r)["passed"]["G5"]


def test_token_errors_and_seen_unseen():
    assert L1.token_errors("ab cd", "ab cd") == [("ab", 0, 2), ("cd", 0, 2)]
    assert L1.token_errors("ab cd", "ab cxd") == [("ab", 0, 2), ("cd", 1, 2)]
    assert L1.token_errors("ab cd", "a cd") == [("ab", 1, 2), ("cd", 0, 2)]
    assert L1.token_errors("ab cd", "abx cd") == [("ab", 1, 2), ("cd", 0, 2)]      # an insertion right after a token
    assert L1.token_errors("ab", "abx") == [("ab", 1, 2)]
    out = L1.seen_unseen(["ab cd", "ab xy"], ["ab cd", "ab zz"], {"ab", "cd"})
    assert out["seen"]["cer"] == 0. and out["unseen"]["cer"] == 1. and out["unseen_minus_seen"] == 1.


def test_near_miss_report():
    pc = M.per_char(["mn", "uv"], ["nm", "vv"])
    out = L1.near_miss_report(pc)
    assert out["mn"]["m"]["as_other_member"]["n"] == 1 and out["uvr"]["u"]["as_other_member"] == {"v": 1, "r": 0}


def write_run(store, tmp_path, run="rv"):
    """A trained tiny checkpoint and the run files validate reads."""
    cache = tmp_path / "cc"
    cache.mkdir()
    (cache / "daun_v3-train.arrow-00000-of-00001.npz").write_bytes(synthetic_shard(16))
    out = tmp_path / "trained"
    L1.main(["train", "--config", str(tiny_config(tmp_path)), "--run", run, "--device", "cpu", "--out-dir", str(out),
             "--local-cache", str(cache)])
    prefix = f"{L1.RUN_PREFIX}/runs/{run}"
    store.put(f"{prefix}/best.json", (out / "best.json").read_bytes())
    store.put(f"{prefix}/checkpoints/epoch-001.pt", (out / "epoch-001.pt").read_bytes())
    store.put(f"{prefix}/train_tokens.json", (out / "train_tokens.json").read_bytes())


def validate_setup(tmp_path, monkeypatch):
    import hashlib
    store = DirectoryStore(tmp_path / "r2")
    fast = [synthetic_clip(k, 60, "test", prompt="abcd efgh ijkl") for k in range(4)]      # 12 letters in 2 s: 6/s
    store.put(L1.cache_prefix("daun_v3", "test") + "daun_v3-test.arrow-00000-of-00001.npz",
              synthetic_shard(clips=fast, name="daun_v3-test.arrow-00000-of-00001"))
    g5 = [synthetic_clip(k, 40, "g5", prompt="abc", study="asllrp", signer="ben") for k in range(3)]
    store.put(L1.G5_KEY, synthetic_shard(clips=g5, name="asllrp-g5.arrow-00000-of-00001"))
    write_run(store, tmp_path)
    rule = tmp_path / "rule.md"
    rule.write_text("**Status: DECLARED 2027-01-01**\n")
    monkeypatch.setattr(L1, "RULE_FILE", rule)
    monkeypatch.setattr(L1, "r2_store", lambda: store)
    args = ["validate", "--config", str(tiny_config(tmp_path)), "--run", "rv", "--device", "cpu", "--out-dir", str(tmp_path / "v"),
            "--declared-sha", hashlib.sha256(rule.read_bytes()).hexdigest()]
    return store, args


def test_validate_scores_each_control_on_its_own_readings(tmp_path, monkeypatch):
    store, args = validate_setup(tmp_path, monkeypatch)

    def fake(model, corpus, entries, use_z, device, control=None, stretch=None, **k):
        return ["" if control else e.prompt for e in entries]          # perfect on real input, silent on controls

    monkeypatch.setattr(L1, "read", fake)
    assert L1.main(args) == 0
    result = json.loads((tmp_path / "v" / "validation.json").read_text())
    assert result["in_domain"]["cer"] == 0.
    assert all(v["cer"] == 1. and v["letters_per_clip"] == 0. for v in result["controls"].values())


def test_validate_end_to_end(tmp_path, monkeypatch):
    import hashlib
    store = DirectoryStore(tmp_path / "r2")
    fast = [synthetic_clip(k, 60, "test", prompt="abcd efgh ijkl") for k in range(4)]      # 12 letters in 2 s: 6/s
    store.put(L1.cache_prefix("daun_v3", "test") + "daun_v3-test.arrow-00000-of-00001.npz",
              synthetic_shard(clips=fast, name="daun_v3-test.arrow-00000-of-00001"))
    g5 = [synthetic_clip(k, 40, "g5", prompt="abc", study="asllrp", signer="ben") for k in range(3)]
    store.put(L1.G5_KEY, synthetic_shard(clips=g5, name="asllrp-g5.arrow-00000-of-00001"))
    write_run(store, tmp_path)
    rule = tmp_path / "rule.md"
    rule.write_text("**Status: DECLARED 2027-01-01**\n")
    monkeypatch.setattr(L1, "RULE_FILE", rule)
    monkeypatch.setattr(L1, "r2_store", lambda: store)
    calls = []
    real_read = L1.read

    def spy(*a, **k):
        calls.append(k)
        return real_read(*a, **k)

    monkeypatch.setattr(L1, "read", spy)
    sha = hashlib.sha256(rule.read_bytes()).hexdigest()
    args = ["validate", "--config", str(tiny_config(tmp_path)), "--run", "rv", "--device", "cpu", "--out-dir", str(tmp_path / "v")]
    with pytest.raises(SystemExit):
        L1.main(args + ["--declared-sha", "0" * 64])
    assert L1.main(args + ["--declared-sha", sha]) == 0
    result = json.loads((tmp_path / "v" / "validation.json").read_text())
    assert result["slow_rate"]["clips"] == 4 and result["slow_rate"]["median_stretch"] >= 1.25
    stretched = [k["stretch"] for k in calls if isinstance(k.get("stretch"), list)]
    assert stretched and all(s >= 1.25 for s in stretched[0])
    assert result["cross_domain"]["letters_only"]["characters"] == 9 and result["cross_domain"]["by_signer"]["clusters"] == 1
    assert result["cross_domain"]["letters_only"]["clusters"] == 3      # G5 resamples the 3 spans, not the 1 signer
    assert set(result["controls"]) == set(L1.CONTROLS) and "seen_unseen" in result and "near_miss" in result
    assert result["gates"]["passed"]["G5"] is False                                    # 9 letters < 300
    assert "CC BY 4.0" in result["data_attribution"]
    assert store.exists(f"{L1.RUN_PREFIX}/runs/rv/validation/validation.json")


# ---- G5 builder, render controls, extractor check ---------------------------------------------------------------------------

def test_g5_span_planning():
    manifest = dict(records=[dict(partition="test", performer_sha256="abcdef0123456789", source=dict(
        collection="asllrp-continuous", utterance_video="u1.mp4"), gloss_sequence=[
        dict(gloss="THAT", frames=[100, 104]), dict(gloss="fs-JOHN", frames=[110, 125]), dict(gloss="fs-A", frames=[130, 131]),
        dict(gloss="ns-fs-NEW-YORK", frames=[140, 160]), dict(gloss="fs-X"), dict(gloss="fs-BAD", frames=[90, 95])]),
        dict(partition="train", source=dict(collection="rit-sentences", utterance_video="u2.mp4"),
             gloss_sequence=[dict(gloss="fs-NO", frames=[1, 5])])])
    utt = dict(items=[dict(utterance_video="u1.mp4", frames=[100, 200]), dict(utterance_video="u2.mp4", frames=[0, 9])])
    rows = G5.plan_spans(manifest, utt)
    assert [(r["word"], r["lo"], r["hi"]) for r in rows] == [("john", 10, 25), ("newyork", 40, 60)]
    assert rows[0]["signer"] == "abcdef012345" and G5.spelled_word("THAT") is None


def test_g5_cut_span():
    h = np.arange(10 * 553 * 3, dtype=np.float32).reshape(10, 553, 3)
    idx = np.arange(20, 30)
    t = idx / 30.
    cut = G5.cut_span(h, idx, t, 22, 24)
    assert cut is not None and np.array_equal(cut[0], h[2:5])
    assert G5.cut_span(h, idx, t, 28, 31) is None


def test_forearm_control_turns_the_palm_only():
    from scripts import fingerspelling_render as R
    from signtranslator.generation import fingerspelling as fs
    keys = R.rolled_keys(180.)
    for c, k in zip(fs.LETTERS_AZ, keys):
        k0 = fs._letter_key(c, 0, None, 0.)
        np.testing.assert_allclose(k.rot[:, 1], k0.rot[:, 1], atol=1e-9)        # distal axis kept
        np.testing.assert_allclose(k.rot[:, 2], -k0.rot[:, 2], atol=1e-9)       # palm reversed
        np.testing.assert_allclose(k.wrist, k0.wrist)
        assert k.pose == k0.pose


def tiny_video(path, frames, rate=24, size=64):
    import av
    with av.open(str(path), "w") as out:
        vs = out.add_stream("libx264", rate=rate)
        vs.width, vs.height, vs.pix_fmt = size, size, "yuv420p"
        for k in range(frames):
            img = np.full((size, size, 3), (9 * k) % 256, dtype=np.uint8)
            for packet in vs.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                out.mux(packet)
        for packet in vs.encode():
            out.mux(packet)


def test_degrade_video_scales_and_keeps_frames(tmp_path):
    import av
    tiny_video(tmp_path / "in.mp4", 5)
    info = BR.degrade_video(tmp_path / "in.mp4", tmp_path / "out.mp4", 0.5, 1.0, 30)
    assert info["size"] == [32, 32] and info["frames"] == 5
    assert BR.degrade_video(tmp_path / "in.mp4", tmp_path / "big.mp4", 4.0, 0., 30, max_side=128)["size"] == [128, 128]
    with av.open(str(tmp_path / "out.mp4")) as c:
        assert sum(1 for _ in c.decode(c.streams.video[0])) == 5


def test_extractor_comparison():
    pose, spell, other = scene(frames=20)
    p, l, r = normalise(pose, spell, other)
    out = BR.compare_extractions((p, l, r), (p, l, r), W, H)
    assert out["mean_hand_distance"] == 0. and out["both_present"] == 20
    l2, r2 = l.copy(), r.copy()
    r2[..., 0] += 0.01                                         # a pure translation of the hand keeps its shape
    assert BR.compare_extractions((p, l, r), (p, l2, r2), W, H)["mean_hand_distance"] < 1e-5
    r2[:, 8, 0] += 0.02                                         # a moved fingertip changes it
    assert BR.compare_extractions((p, l, r), (p, l2, r2), W, H)["mean_hand_distance"] > 0.01


def test_describe_uses_the_stored_times(tmp_path):
    pose, spell, other = scene(frames=8)
    p, l, r = normalise(pose, spell, other, width=768, height=768)
    h = np.full((8, 553, 3), np.nan, dtype=np.float32)
    h[:, 478:503], h[:, 511:532], h[:, 532:553] = p, l, r
    np.savez(tmp_path / "x.npz", holistic=h.astype(np.float16), size=np.array([768, 768]), times=np.arange(8) / 12.)
    assert BR.describe(tmp_path / "x.npz")["feature_frames"] == int(round(7 / 12 * 30)) + 1


@pytest.mark.skipif(not BR.LEGACY_PYTHON.exists(), reason="the legacy MediaPipe venv is not installed")
def test_legacy_holistic_frame_window(tmp_path):
    tiny_video(tmp_path / "v.mp4", 12, rate=30)
    [npz] = BR.extract([tmp_path / "v.mp4"], tmp_path / "h", ["v"], workers=1, frames=[[3, 6]])
    z = np.load(npz)
    assert z["frame_index"].tolist() == [3, 4, 5, 6] and z["holistic"].shape == (4, 553, 3)


# ---- re-review: grading prerequisites, LR wiring, train-only paths, rule table, forearm turn ----------------------------------

GOOD_PREREQUISITES = {
    "validation/validation.json": {"gates": {"g1_to_g5_passed": True}},
    "prerequisites/g6.json": {"passed": True},
    "prerequisites/forearm180-read.json": {"letters": {c: "x" for c in "abcdefghijklmnopqrstuvwxyz"}},
    "prerequisites/degraded-read.json": {"clips": 3},
    "prerequisites/extractor-check.json": {"clips": 250, "cer": {"within_0_05": True}},
    "prerequisites/asllvd-isolated.json": {"clips": 72},
}


def test_grade_refuses_without_every_stored_prerequisite(tmp_path, monkeypatch):
    store = DirectoryStore(tmp_path / "r2")
    monkeypatch.setattr(L1, "r2_store", lambda: store)
    req = L1.grade_requirements(store, "g")
    assert {v["status"] for v in req.values()} == {"missing"} and len(req) == 6
    with pytest.raises(SystemExit, match="may not grade"):
        L1.main(["grade", "--run", "g"])
    prefix = f"{L1.RUN_PREFIX}/runs/g/"
    for rel, payload in GOOD_PREREQUISITES.items():
        store.put(prefix + rel, json.dumps(payload).encode())
    assert {v["status"] for v in L1.grade_requirements(store, "g").values()} == {"ok"}
    with pytest.raises(SystemExit, match="not built"):          # a stub: even then nothing is graded
        L1.main(["grade", "--run", "g"])


@pytest.mark.parametrize("rel, payload, name", [
    ("prerequisites/extractor-check.json", {"clips": 250, "cer": {"within_0_05": False}}, "extractor_check"),
    ("prerequisites/extractor-check.json", {"clips": 150, "cer": {"within_0_05": True}}, "extractor_check"),
    ("validation/validation.json", {"gates": {"g1_to_g5_passed": False}}, "g1_to_g5"),
    ("prerequisites/g6.json", {"passed": False}, "g6_extractor_parity"),
    ("prerequisites/forearm180-read.json", {"letters": {"a": "a"}}, "forearm180_read"),
    ("prerequisites/degraded-read.json", {"clips": 0}, "degraded_read"),
    ("prerequisites/asllvd-isolated.json", {}, "asllvd_isolated_letters"),
])
def test_grade_fails_each_unmet_condition(tmp_path, rel, payload, name):
    store = DirectoryStore(tmp_path / "r2")
    prefix = f"{L1.RUN_PREFIX}/runs/g/"
    for r, p in GOOD_PREREQUISITES.items():
        store.put(prefix + r, json.dumps(payload if r == rel else p).encode())
    req = L1.grade_requirements(store, "g")
    assert req[name]["status"] == "failed" and sum(v["status"] != "ok" for v in req.values()) == 1


def test_time_budget_ends_training_at_the_low_rate(tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "daun_v3-train.arrow-00000-of-00001.npz").write_bytes(synthetic_shard(16))
    cfg = json.loads(tiny_config(tmp_path).read_text())
    cfg["train"].update(epochs=50, budget_hours=1e-9, warmup_steps=1)     # the budget is spent before the first step
    (tmp_path / "budget.json").write_text(json.dumps(cfg))
    out = tmp_path / "out"
    assert L1.main(["train", "--config", str(tmp_path / "budget.json"), "--run", "b", "--device", "cpu", "--out-dir", str(out),
                    "--local-cache", str(cache)]) == 0
    best = json.loads((out / "best.json").read_text())
    assert best["final_lr"] == pytest.approx(0.02 * cfg["train"]["lr"]) and best["steps"] == 1


def test_smoke_reads_train_shards_only(tmp_path, monkeypatch):
    cfg = str(tiny_config(tmp_path))
    with pytest.raises(SystemExit, match="train shards only"):
        L1.main(["smoke", "--config", cfg, "--local-shards", str(tmp_path / "daun_v3-test.arrow-00000-of-00001")])
    store = DirectoryStore(tmp_path / "r2")
    monkeypatch.setattr(L1, "r2_store", lambda: store)
    with pytest.raises(SystemExit, match="train shards only"):
        L1.main(["smoke", "--config", cfg, "--cache-keys", L1.cache_prefix("daun_v3", "test") + "x.npz"])


def test_dry_run_reads_train_shards_only(tmp_path):
    with pytest.raises(SystemExit, match="train shards only"):
        L1.main(["dry-run", "--shards", str(tmp_path / "daun_v3-test.arrow-00000-of-00001")])


class Reached(Exception):
    pass


def test_extractor_check_reads_dev_signer_videos_only(tmp_path, monkeypatch):
    dev_id = next(f"{k:04x}" for k in range(5000) if F.is_dev_signer(F.signer_key("daun_v3", f"{k:04x}")))
    train_id = next(f"{k:04x}" for k in range(5000) if not F.is_dev_signer(F.signer_key("daun_v3", f"{k:04x}")))
    videos = tmp_path / "videos"
    videos.mkdir()

    def fake_extract(*a, **k):
        raise Reached

    monkeypatch.setattr(BR, "extract", fake_extract)
    for signer, expect in ((train_id, SystemExit), (dev_id, Reached)):
        clip = synthetic_clip(0, 30, "train", signer=signer)
        (videos / clip.video_name).write_bytes(b"")
        cache = tmp_path / f"{signer}.npz"
        cache.write_bytes(synthetic_shard(clips=[clip]))
        with pytest.raises(expect):
            BR.main(["extractor-check", "--videos", str(videos), "--cache", str(cache), "--out-dir", str(tmp_path / "x")])
        (videos / clip.video_name).unlink()


def rule_rows() -> dict:
    """Gate rows of the rule's section 3 table: (measure cell numbers, threshold cell numbers)."""
    import re
    rows = {}
    for line in L1.RULE_FILE.read_text().splitlines():
        m = re.match(r"\| (G\d[a-z]?) ", line)
        if not m:
            continue
        cells = line.split("|")
        nums = [[float(x) for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", c)] for c in (cells[2], cells[3])]
        rows[m.group(1)] = nums
    return rows


def test_gates_equal_the_rule_table():
    g, rows = L1.GATES, rule_rows()
    assert rows["G1"][1] == [g["g1_letters_hi"]]
    assert rows["G2"][1] == [g["g2_min_count"], g["g2_min_recall"], g["g2_min_precision"], g["g2_min_graded"], 26]
    assert rows["G3a"][1] == [g["g3a_max_letters"], g["g3a_min_cer"]]
    assert rows["G3b"][1] == [g["g3b_min_cer"]]
    assert rows["G3c"][1] == [g["g3c_min_cer"], g["g3c_chance_margin"]]
    assert rows["G4"][1] == [g["g4_max_rise"]]
    assert {L1.MIN_SLOW_STRETCH, L1.TARGET_RATE, g["g4_min_clips"]} <= set(rows["G4"][0])
    assert rows["G5"][1] == [g["g5_margin"]] and g["g5_min_letters"] in rows["G5"][0]


def test_forearm_turn_holds_after_retargeting_and_correction():
    from scripts import fingerspelling_render as R
    out = R.forearm_turn_check()
    assert out["holds"] and len(out["per_letter"]) == 26 and out["minimum"] >= 179.


def test_forearm_render_refuses_a_lost_turn(tmp_path, monkeypatch):
    from scripts import fingerspelling_render as R
    monkeypatch.setattr(R, "forearm_turn_check", lambda rig=None: dict(holds=False, minimum=120.))
    with pytest.raises(SystemExit, match="forearm-180"):
        R.stills(tmp_path / "out", 64, Path("/nonexistent/blender"), variant="forearm180")
    assert not (tmp_path / "out").exists()
