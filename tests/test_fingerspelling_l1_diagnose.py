"""L1 v1 diagnosis helpers (scripts/fingerspelling_l1_diagnose.py) and the extractor's display-rotation option."""
from __future__ import annotations

import json

import numpy as np
import pytest

from scripts import fingerspelling_l1_diagnose as DX
from scripts import legacy_holistic_arrays as LH


def points(frames=5, p=25, seed=0):
    return np.random.default_rng(seed).uniform(-1, 1, size=(frames, p, 3)).astype(np.float32)


def test_overlapping_windows_reproduces_the_release_defect():
    a = points()
    ow = DX.overlapping_windows(a)
    flat = a.reshape(len(a), -1)
    assert ow.shape == a.shape
    np.testing.assert_array_equal(ow[..., 0], flat[:, :25])
    np.testing.assert_array_equal(ow[..., 1], flat[:, 1:26])
    np.testing.assert_array_equal(ow[..., 2], flat[:, 2:27])
    # point 0 survives; every third "point" is a true joint; the rest are mixtures
    np.testing.assert_array_equal(ow[:, 0], a[:, 0])
    np.testing.assert_array_equal(ow[:, 3], a[:, 1])
    assert not np.allclose(ow[:, 1], a[:, 1])


def test_layout_check_separates_released_from_correct_layout():
    a = points()
    assert DX.layout_check(DX.overlapping_windows(a)) == 1.0
    assert DX.layout_check(a) == 0.0
    nan = np.full_like(a, np.nan)
    assert DX.layout_check(nan) is None


def test_pose_window_from_33_points_matches_25_point_cut():
    a = points(p=33)
    np.testing.assert_array_equal(DX.overlapping_windows(a, 25), DX.overlapping_windows(a[:, :25], 25)[:, :25])


def test_recoverable_joints_inverts_the_defect_for_the_first_joints():
    hand = points(p=21)
    rel = DX.overlapping_windows(hand)
    np.testing.assert_array_equal(DX.recoverable_joints(rel, 7), hand[:, :7])
    with pytest.raises(ValueError):
        DX.recoverable_joints(rel, 8)          # joint 7 needs F[21..23]; F[23] is not released
    pose = points(p=33)
    np.testing.assert_array_equal(DX.recoverable_joints(DX.overlapping_windows(pose, 25), 9), pose[:, :9])


def test_align_frames_pairs_within_tolerance_only():
    t_rel = np.array([0.0333, 0.0667, 0.1, 0.5])
    t_ours = np.arange(0, 0.2, 1 / 30)
    ia, ib = DX.align_frames(t_rel, t_ours)
    assert list(ia) == [0, 1, 2]
    np.testing.assert_allclose(t_ours[ib], t_rel[:3], atol=1 / 60)


class _Stream:
    def __init__(self, angle):
        self.side_data = {} if angle is None else {"DISPLAYMATRIX": angle}


@pytest.mark.parametrize("angle,turns", [(None, 0), (0.0, 0), (90.0, 1), (-90.0, 3), (180.0, 2), (270.0, 3)])
def test_display_rotation_quarter_turns(angle, turns):
    assert LH.display_rotation(_Stream(angle)) == turns


def test_display_rotation_refuses_odd_angles():
    with pytest.raises(ValueError):
        LH.display_rotation(_Stream(45.0))


def test_quarter_turn_matches_the_measured_fsboard_orientation():
    """A landscape frame stored with DISPLAYMATRIX 90 becomes portrait after one counter-clockwise turn (checked on a
    dev-signer video: the nose sits above the shoulders only with k=1)."""
    frame = np.zeros((1836, 3264, 3), dtype=np.uint8)
    frame[0, -1] = 255                              # stored top-right corner
    out = np.rot90(frame, LH.display_rotation(_Stream(90.0)))
    assert out.shape == (3264, 1836, 3)
    assert out[0, 0, 0] == 255                      # becomes the displayed top-left


# ---- the data-layer guard and v2 features (DRAFT) -------------------------------------------------------------------

from signtranslator.data_engineering import fingerspelling_features as FF  # noqa: E402
from signtranslator.data_engineering import fsboard as FSB  # noqa: E402
from tests.test_fingerspelling_l1 import W, H, normalise, scene  # noqa: E402


def face_scene(seed=0, frames=12):
    pose, spell, other = scene(frames=frames, seed=seed)
    pose[:, 7, :2] = (610, 690)          # ears either side of the nose (540, 700)
    pose[:, 8, :2] = (470, 690)
    return pose, spell, other


def v2(pose, left, right, width=W, height=H, **kw):
    return FF.features_v2(pose, left, right, width, height, fps=30., **kw)


def test_require_true_layout_refuses_the_release_and_accepts_true_points():
    a = points(p=21)
    FSB.require_true_layout(a, "ours")
    with pytest.raises(ValueError, match="overlapping-window"):
        FSB.require_true_layout(FSB.released_windows(a), "released")


def test_v2_shape_zero_without_hand_and_no_arm_dependence():
    p, l, r = normalise(*face_scene())
    x, info = v2(p, l, r)
    assert x.shape == (12, FF.feature_dim_v2()) == (12, 89) and np.isfinite(x).all()
    assert info["slot"] == "right" and not info["mirrored"]
    # moving the arm (pose 11-24) changes nothing: v2 has no arm features
    q = p.copy()
    q[:, 11:] += 0.05
    np.testing.assert_array_equal(v2(q, l, r)[0], x)
    # no hand at all: every feature is 0 (a constant input)
    nl, nr = np.full_like(l, np.nan), np.full_like(r, np.nan)
    assert not v2(p, nl, nr)[0].any()


def test_v2_mirror_invariance_and_left_handed_signer():
    p, l, r = normalise(*face_scene(seed=1))
    x0, i0 = v2(p, l, r)
    x1, i1 = v2(*FF.mirror_inputs(p, l, r))
    assert i1["mirrored"] and not i0["mirrored"]
    np.testing.assert_allclose(x1, x0, atol=1e-5)
    q, m, n = p.copy(), l.copy(), r.copy()                      # mirrored image, labels kept
    for a in (q, m, n):
        a[..., 0] = 1 - a[..., 0]
    np.testing.assert_allclose(v2(q, m, n)[0], x0, atol=1e-5)


def test_v2_canvas_translation_and_scale_invariance():
    pose, spell, other = face_scene(seed=3)
    x0, _ = v2(*normalise(pose, spell, other))
    shift = np.array([150., -80., 0.])
    x1, _ = v2(*normalise(pose + shift, spell + shift, other + shift, width=1536, height=1536), width=1536, height=1536)
    np.testing.assert_allclose(x1, x0, atol=1e-4)
    x2, _ = v2(*normalise(pose * 0.6, spell * 0.6, other * 0.6))
    np.testing.assert_allclose(x2, x0, atol=1e-4)


def test_v2_recovered_release_equals_true_points_on_the_same_joints():
    """The fallback route: FSboard's release, recovered to joints 0-6 and pose 0-8, gives the same 7-joint features as
    correctly laid-out landmarks of the same frames (so a 7-joint model reads both domains alike)."""
    p, l, r = normalise(*face_scene(seed=6))
    rel = [FSB.released_windows(a, n) for a, n in ((p, 25), (l, 21), (r, 21))]
    rp = np.full_like(p, np.nan)
    rp[:, :9] = FSB.recover_released(rel[0], 9)
    rl = np.full((len(l), 7, 3), np.nan, dtype=np.float32)
    rr = FSB.recover_released(rel[2], 7)
    x_true, _ = v2(p, l[:, :7], r[:, :7], joints=7)
    x_rec, _ = v2(rp, rl, rr, joints=7)
    assert x_true.shape[1] == FF.feature_dim_v2(7) == 33
    np.testing.assert_allclose(x_rec, x_true, atol=1e-5)


def test_hand_noise_scales_with_hand_size_and_keeps_gaps():
    rng = np.random.default_rng(0)
    p, l, r = normalise(*face_scene(seed=7))
    r[3] = np.nan
    noisy = FF.hand_noise(r, 0.1, rng)
    assert np.isnan(noisy[3]).all() and np.isfinite(noisy[0]).all()
    d = np.abs(noisy[[0, 1, 2]] - r[[0, 1, 2]])[..., :2]
    size = np.median(np.linalg.norm(r[:, 5, :2] - r[:, 0, :2], axis=1)[np.isfinite(r[:, 0, 0])])
    assert 0.02 * size < d.mean() < 0.2 * size
    np.testing.assert_array_equal(FF.hand_noise(r, 0., rng), r)


# ---- trainer integration of the v2 draft --------------------------------------------------------------------------

from scripts import fingerspelling_l1 as L1  # noqa: E402
from tests.test_fingerspelling_l1 import synthetic_clip  # noqa: E402

V2_DATA = dict(max_frames=768, min_present_share=0.25, features="v2")


def released_shard(n=6):
    clips = []
    for k in range(n):
        c = synthetic_clip(k, 40 + k)
        c.pose[:, 7, :2], c.pose[:, 8, :2] = (610 / W, 690 / H), (470 / W, 690 / H)
        c.pose = FSB.released_windows(c.pose, 25)
        c.left, c.right = FSB.released_windows(c.left), FSB.released_windows(c.right)
        clips.append(c)
    return FSB.pack_clips(clips, "daun_v3-train.arrow-00000-of-00001", "synthetic")


def test_v2_corpus_refuses_the_released_layout_by_default():
    corpus = L1.Corpus([released_shard()], {"train", "dev"}, V2_DATA)
    with pytest.raises(ValueError, match="overlapping-window"):
        corpus.features(corpus.entries[0])


def test_v2_corpus_recovers_seven_joints_when_asked():
    with pytest.raises(ValueError):
        L1.Corpus([released_shard()], {"train", "dev"}, dict(V2_DATA, release_layout="recover"))
    corpus = L1.Corpus([released_shard()], {"train", "dev"}, dict(V2_DATA, release_layout="recover", joints=7))
    x = corpus.features(corpus.entries[0])
    assert x.shape[1] == corpus.input_dim() == 33 and np.isfinite(x).all() and x[:, 14 + 2].any()


def test_v1_config_is_unchanged():
    corpus = L1.Corpus([released_shard()], {"train", "dev"}, dict(max_frames=768, min_present_share=0.25))
    assert corpus.version == "v1" and corpus.release_layout == "as_is" and corpus.input_dim() == 97
    assert corpus.features(corpus.entries[0]).shape[1] == 97


def test_no_hand_negatives_have_empty_targets_and_constant_input():
    corpus = L1.Corpus([released_shard()], {"train", "dev"}, dict(V2_DATA, release_layout="recover", joints=7))
    aug = dict(p=0., no_hand_negative_p=1.0)
    data = L1.ClipDataset(corpus, corpus.entries, False, aug, 0)
    x, ids = data[0]
    assert ids == [] and not x.any()
    data = L1.ClipDataset(corpus, corpus.entries, False, dict(p=0., no_hand_negative_p=0.), 0)
    assert data[0][1] == corpus.entries[0].ids
    # an empty target is a valid CTC item (all blank): finite loss
    import torch
    from signtranslator.models import fingerspelling_ctc as M
    lp = torch.log_softmax(torch.randn(1, 10, M.VOCAB), -1)
    assert torch.isfinite(M.ctc_loss(lp, torch.tensor([10]), [[]]))


# ---- v2: second hand, word crops, FLEURS gate helpers ----------------------------------------------------------------

from scripts import fingerspelling_fleurs_gate as FG  # noqa: E402


def test_distractor_fills_the_empty_slot_lower_and_still():
    rng = np.random.default_rng(0)
    p, l, r = normalise(*face_scene(seed=8), other_present=False)
    nl, nr = FF.second_hand_distractor(p, l, r, rng)
    np.testing.assert_array_equal(nr, r)                          # the spelling hand is untouched
    assert FF.present(nl).all()
    assert np.median(nl[:, 0, 1]) > np.median(r[:, 0, 1])         # lower in the image
    assert FF.articulation(nl) < FF.articulation(r) / 3           # almost still
    # both slots used: unchanged
    a, b = FF.second_hand_distractor(p, nl, r, rng)
    np.testing.assert_array_equal(a, nl)


def test_v2_slot_choice_survives_a_raised_distractor():
    """G5 has both hands in view: a still second hand held *higher* than the spelling hand fools v1's height rule but
    not v2's articulation rule."""
    rng = np.random.default_rng(1)
    p, l, r = normalise(*face_scene(seed=9), other_present=False)
    nl, _ = FF.second_hand_distractor(p, l, r, rng)
    nl[..., 1] -= 0.4                                             # now well above the spelling hand
    assert FF.dominant_slot(nl, r) == "left"                      # v1 picks the wrong hand
    assert FF.dominant_slot_v2(nl, r) == "right"
    x_ok, info = v2(p, np.full_like(l, np.nan), r)
    x_two, info2 = v2(p, nl, r)
    assert info2["slot"] == "right"
    np.testing.assert_allclose(x_two, x_ok, atol=1e-5)


def test_crop_window_takes_whole_tokens_between_neighbour_peaks():
    prompt = "ab cde 12"
    peaks = [5, 10, 14, 20, 25, 30, 34, 40, 45]
    rng = np.random.default_rng(0)
    seen = set()
    for _ in range(50):
        (c0, c1), (f0, f1) = L1.crop_window(prompt, peaks, 60, rng, margin=5)
        seen.add(prompt[c0:c1 + 1])
        assert prompt[c0:c1 + 1] in ("ab", "cde", "ab cde")
        assert peaks[c0] - 5 <= f0 <= peaks[c0] and peaks[c1] <= f1 <= peaks[c1] + 5
        if c0 > 0:
            assert f0 > peaks[c0 - 1]
        assert f1 < peaks[c1 + 1]
    assert seen == {"ab", "cde", "ab cde"}
    assert L1.crop_window("ab", [1], 10, rng) is None              # peaks must match the prompt
    assert L1.crop_window("1 2", [1, 2, 3], 10, rng) is None        # no alphabetic token


def test_crop_items_in_the_dataset(tmp_path):
    corpus = L1.Corpus([released_shard()], {"train", "dev"}, dict(V2_DATA, release_layout="recover", joints=7))
    e = corpus.entries[0]
    peaks = list(np.linspace(3, len(corpus.features(e)) - 4, len(e.prompt)).round().astype(int))
    corpus.alignments = {corpus.alignment_key(e): [int(v) for v in peaks]}
    data = L1.ClipDataset(corpus, [e], False, dict(p=0., crop_p=1.0, crop_margin=3), 0)
    x, ids = data[0]
    full = corpus.features(e)
    assert 1 <= len(ids) < len(e.ids) or e.prompt.replace(" ", "") in ("ab", "cd")
    assert len(x) <= len(full) and len(x) >= L1.ctc_min(ids)
    sl = FF.feature_slices_v2(7)
    assert not x[0, sl["hand_velocity"]].any()


def test_release_policy_recovers_hands_to_seven_joints():
    p, l, r = normalise(*face_scene(seed=10), other_present=False)
    rel = (FSB.released_windows(p, 25), np.full_like(l, np.nan), FSB.released_windows(r))
    q, a, b = L1.release_policy(*rel, "recover")
    assert a.shape[1] == b.shape[1] == 7 and q.shape[1] == 25
    np.testing.assert_allclose(b, r[:, :7], atol=1e-6)
    np.testing.assert_allclose(q[:, :9], p[:, :9], atol=1e-6)
    assert np.isnan(q[:, 9:]).all()


def test_fleurs_terms_roundtrip_and_sentence_cut():
    terms = ["Kyoto", "New York", "AI"]
    assert FG.prompt_terms(FG.terms_prompt(terms)) == terms
    assert FG.prompt_terms(FG.terms_prompt([])) == [] and FG.terms_prompt(None) == ""
    with pytest.raises(ValueError):
        FG.terms_prompt(["a\tb"])
    assert FG.letters("New York-2") == "newyork"
    h = np.zeros((10, 553, 3), np.float32)
    t = np.arange(10) / 30
    hh, tt = FG.cut_sentence(h, t, 0.1, 0.2)
    assert len(hh) == len(tt) == 4 and tt[0] == pytest.approx(0.1)


def test_draft_config_augmentation_and_align_run_end_to_end():
    import json as _json
    import torch
    cfg = _json.loads((L1.ROOT / "configs" / "fingerspelling" / "l1_v2_draft.json").read_text())
    route_a_files = ("signer_map", "exclude_signers", "exclude_prompt_hashes", "heldout_persons", "cache_root")
    data_cfg = {k: v for k, v in cfg["data"].items() if k not in route_a_files}
    data_cfg.update(release_layout="recover", joints=7)              # Route B on a synthetic released shard
    assert cfg["data"]["release_layout"] == "refuse" and cfg["data"]["person_keys"] == "global"   # Route A default
    corpus = L1.Corpus([released_shard()], {"train", "dev"}, data_cfg, stretch_max=cfg["augment"]["stretch"][1],
                       stretch_min=cfg["augment"]["stretch"][0])
    aug = dict(cfg["augment"], second_hand_p=1.0, crop_p=0.0)
    data = L1.ClipDataset(corpus, corpus.entries, False, aug, 3)
    for k in range(len(data)):
        x, ids = data[k]
        assert x.shape[1] == corpus.input_dim() and np.isfinite(x).all()
    torch.manual_seed(0)
    model = L1.build_model(cfg["smoke"]["model"], False, 768, corpus.input_dim())
    out = L1.alignments_from_model(model, corpus, corpus.entries)
    assert out["clips"] == len(corpus.entries) and out["read_exact"] == len(out["peaks"])
    for key, peaks in out["peaks"].items():
        assert peaks == sorted(peaks)


# ---- Route A: the 2023 competition landmarks -------------------------------------------------------------------------

from scripts import asl_fingerspelling_2023 as AF  # noqa: E402


def competition_table(seqs, frames=6, shifted=False, seed=0):
    import pyarrow as pa
    rng = np.random.default_rng(seed)
    cols = {"sequence_id": [], "frame": []}
    parts = {}
    for part, n in (("pose", 33), ("left_hand", 21), ("right_hand", 21)):
        a = rng.uniform(0, 1, size=(len(seqs) * frames, n, 3)).astype(np.float32)
        if part == "left_hand":
            a[::2] = np.nan                              # missing on every other frame
        if shifted:
            a = FSB.released_windows(a)
        parts[part] = a
    for sid in seqs:
        cols["sequence_id"] += [sid] * frames
        cols["frame"] += list(range(frames))[::-1]       # out of order on purpose
    for part, a in parts.items():
        for i in range(a.shape[1]):
            for k, ax in enumerate("xyz"):
                cols[f"{ax}_{part}_{i}"] = a[:, i, k]
    return pa.table(cols), parts


def test_competition_table_to_clips_layout_order_and_metadata():
    table, parts = competition_table([11, 12])
    meta = {11: dict(participant_id=5, phrase="ab c"), 12: dict(participant_id=7, phrase="xy")}
    clips = AF.table_to_clips(table, meta, "t.parquet")
    assert [c.signer_id for c in clips] == ["5", "7"] and [c.prompt for c in clips] == ["ab c", "xy"]
    c = clips[0]
    assert c.pose.shape == (6, 25, 3) and c.right.shape == (6, 21, 3)
    # frames sorted by frame number: frame 0 is the table's last row of the sequence
    np.testing.assert_allclose(c.right[0], parts["right_hand"][5])
    assert list(c.timestamps) == [k * 1_000_000 // 30 for k in range(6)]
    assert np.isnan(c.left).all(axis=(1, 2)).sum() == 3
    shifted, _ = competition_table([11], shifted=True)
    with pytest.raises(ValueError, match="overlapping-window"):
        AF.table_to_clips(shifted, meta, "t.parquet")


def test_overlap_matching_by_phrase_and_span():
    fsb = [dict(prompt="Hello  World", seconds=2.0, signer_key="daun_v3:aaaa", split_used="validation"),
           dict(prompt="hello world", seconds=5.0, signer_key="daun_v3:bbbb", split_used="train"),
           dict(prompt="other", seconds=1.0, signer_key="daun_v3:cccc", split_used="test")]
    comp = [dict(prompt="hello world", frames=61, signer_id="1"),       # 2.0 s x 30 + 1
            dict(prompt="hello world", frames=151, signer_id="2"),      # 5.0 s
            dict(prompt="other", frames=200, signer_id="3")]            # span disagrees: no pair
    pairs = AF.match_recordings(comp, fsb)
    assert pairs == [(0, 0), (1, 1)]
    assert AF.frames_agree(49, 2.0) and not AF.frames_agree(90, 2.0)    # 23.976 fps: 48.95 frames
    hits = AF.phrase_only_hits(comp, fsb)
    assert hits["test"] == 1 and hits["validation"] == 2


def test_corpus_drops_excluded_signers(tmp_path):
    f = tmp_path / "ex.json"
    shard = released_shard()
    keys = sorted({FSB.record_key(r) for r in FSB.read_index(shard)["clips"]})
    f.write_text(json.dumps(keys[:2]))
    corpus = L1.Corpus([shard], {"train", "dev"}, dict(V2_DATA, release_layout="recover", joints=7,
                                                       exclude_signers=str(f)))
    assert corpus.dropped["excluded_signer"] == 2 and all(e.signer not in keys[:2] for e in corpus.entries)


def test_identity_index_maps_a_re_extracted_recording_and_not_a_stranger(tmp_path):
    import collections
    rng = np.random.default_rng(3)
    clips = []
    for k in range(4):
        c = synthetic_clip(k, 40, prompt=f"phrase {k}", signer=f"s{k}", study="dmk_v3")
        c.right = (c.right + rng.uniform(-0.2, 0.2, size=(1, 1, 3))).astype(np.float32)   # distinct per recording
        c.left = np.full_like(c.left, np.nan)
        clips.append(c)
    released = []
    for c in clips:
        r = FSB.Clip(**{**c.__dict__})
        r.pose, r.left, r.right = FSB.released_windows(c.pose, 25), c.left, FSB.released_windows(c.right)
        released.append(r)
    path = tmp_path / "dmk_v3-train.arrow-00000-of-00001.npz"
    path.write_bytes(FSB.pack_clips(released, path.name[:-4], "x"))
    index = AF.FsboardIndex([path])
    same = clips[1].right + rng.normal(0, 0.001, size=clips[1].right.shape).astype(np.float32)   # re-extracted
    hit = index.best("Phrase  1", clips[1].left, same)
    assert hit is not None and index.recordings[hit[0]]["signer_id"] == "s1"
    assert index.best("phrase 2", clips[1].left, same) is None                   # landmarks of 1, phrase of 2
    assert index.best("phrase 1", clips[1].left, clips[3].right) is None         # phrase of 1, another recording
    v = AF.identity_verdict(collections.Counter({"s1": 12, "s2": 2}), 30)
    assert v["status"] == "mapped" and v["signer_id"] == "s1"
    assert AF.identity_verdict(collections.Counter({"s1": 12, "s2": 3}), 30)["status"] == "unmapped"
    assert AF.identity_verdict(collections.Counter(), 30)["status"] == "unmapped"
    with pytest.raises(SystemExit):
        AF.FsboardIndex([tmp_path / "daun_v3-test.arrow-00000-of-00001.npz"])


def test_person_keys_merge_studies_and_participants(tmp_path):
    a = synthetic_clip(0, 40, signer="0ba8", study="daun_v3")
    b = synthetic_clip(1, 40, signer="0ba8", study="dmk_v3")
    c = synthetic_clip(2, 40, signer="241", study=AF.STUDY)
    shard = FSB.pack_clips([a, b, c], "daun_v3-train.arrow-00000-of-00001", "x")
    m = tmp_path / "map.json"
    m.write_text(json.dumps({f"{AF.STUDY}:241": "fsboard:0ba8"}))
    cfg = dict(max_frames=768, min_present_share=0.25, person_keys="global", signer_map=str(m))
    corpus = L1.Corpus([shard], {"train", "dev"}, cfg)
    people = {e.signer for e in corpus.entries}
    assert people == {"fsboard:0ba8"} and len({e.split for e in corpus.entries}) == 1     # one person, one split
    ex = tmp_path / "ex.json"
    ex.write_text(json.dumps(["fsboard:0ba8"]))
    corpus = L1.Corpus([shard], {"train", "dev"}, dict(cfg, exclude_signers=str(ex)))
    assert not corpus.entries and corpus.dropped["excluded_signer"] == 3
    v1 = L1.Corpus([shard], {"train", "dev"}, dict(max_frames=768, min_present_share=0.25))
    assert {e.signer for e in v1.entries} == {"daun_v3:0ba8", "dmk_v3:0ba8", f"{AF.STUDY}:241"}   # v1 unchanged
