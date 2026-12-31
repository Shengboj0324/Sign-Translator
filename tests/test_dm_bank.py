"""The DailyMoth news word bank (S1 extraction, S2b Tier B spotting, S2c validation, S3 gate and bank build, candidate v7's entry path):
the guarded source, the spotter's mathematics, the joint assignment, the gate, the thresholds' provenance, the leak check, the entry
format, and adversarial cases (an evaluation episode refused everywhere, the unfiltered prefix refused, a leak-check hit blocks an entry,
thresholds cannot be read from evaluation or bank-train episodes, no instrument in any stage's imports, RC0's default untouched)."""
from __future__ import annotations

import ast
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from signtranslator.data import dailymoth as D  # noqa: E402
from signtranslator.data import dm_bank_source as S  # noqa: E402
from signtranslator.data.text_motion_dataset import DirectoryStore  # noqa: E402
from signtranslator.generation import dm_bank as B  # noqa: E402

EVAL_EP = sorted(D.eval_set())[0]
TRAIN_EPS = ["2021.1.4", "2021.1.11", "2021.1.18", "2021.3.1", "2021.5.3", "2021.6.7", "2021.9.7", "2021.10.4", "2021.11.1", "2021.12.6"]


def manifest(caption_check: bool = True, objects=(), manifests=()) -> bytes:
    doc = dict(schema=D.FILTERED_SCHEMA, eval_episodes_sha256=D.EVAL_EPISODES_SHA256,
               week_exclusion=dict(episodes=list(D.WEEK_EXCLUDED_EPISODES)), objects=list(objects), manifests=list(manifests))
    if caption_check:
        doc["caption_check"] = dict(status="applied", drop_list_sha256=D.CAPTION_DROPS_SHA256)
    return json.dumps(doc).encode()


# ---- the guarded source --------------------------------------------------------------------------------------------------------

def test_training_safe_episodes_used_here_are_training_safe():
    for e in TRAIN_EPS:
        assert not D.blocked_episode(e)
    assert D.blocked_episode(EVAL_EP)


def test_source_refuses_a_filtered_prefix_without_the_caption_check(tmp_path):
    st = DirectoryStore(tmp_path)
    st.put(S.MANIFEST_KEY, manifest(caption_check=False))
    with pytest.raises(PermissionError):
        S.open_source(st.get)
    bank = S.BankStore(st)
    with pytest.raises(PermissionError):
        bank.get(f"{D.FILTERED_PREFIX}clips/0000001-{TRAIN_EPS[0]}.mp4")


@pytest.mark.parametrize("key", [
    "acquisition/2026-12-29-v1/dailymoth-70h-full/raw/raw_videos.tar.gz",                     # the unfiltered mirror
    "acquisition/2026-10-17-v1/dailymoth-70h-v1/unblurred_clips/val/x.mp4",
    "Acquisition/2026-12-29-v1/DailyMoth-70h-Full/raw/x",
    D.PINNED_EVAL_TEXT_KEYS["dm70-fresh-v1-test"],                                           # evaluation text
    "acquisition/2026-10-17-v1/youtube-asl-v1/round20/wrist-freeze-read/stage-b/verdict.json",
    f"{S.BANK_PREFIX}/../dailymoth-70h-full/raw/x",
])
def test_bank_store_refuses_everything_but_its_two_prefixes(tmp_path, key):
    bank = S.BankStore(DirectoryStore(tmp_path))
    with pytest.raises((PermissionError, ValueError)):
        bank.get(key)


def test_bank_store_refuses_evaluation_episode_clips_and_items(tmp_path):
    st = DirectoryStore(tmp_path)
    st.put(S.MANIFEST_KEY, manifest())
    bank = S.BankStore(st)
    with pytest.raises(ValueError):
        bank.get(f"{D.FILTERED_PREFIX}clips/0000001-{EVAL_EP}.mp4")
    with pytest.raises(ValueError):
        bank.put(f"{S.BANK_PREFIX}/s1/states/{EVAL_EP}@0-1000.npz", b"x")
    with pytest.raises(ValueError):
        S.derived_key("s1", "reports", f"0000001-{EVAL_EP}", ".json")


def test_bank_store_writes_once_under_its_prefix_only(tmp_path):
    bank = S.BankStore(DirectoryStore(tmp_path))
    key = S.derived_key("s1", "reports", f"0000001-{TRAIN_EPS[0]}", ".json")
    bank.put(key, b"a")
    bank.put(key, b"a")
    with pytest.raises(PermissionError):
        bank.put(key, b"b")
    with pytest.raises(PermissionError):
        bank.put(f"{D.FILTERED_PREFIX}clips/0000002-{TRAIN_EPS[0]}.mp4", b"x")
    with pytest.raises(PermissionError):
        bank.put("training-runs/x.json", b"x")


def tsv(rows):
    train = "".join(f"{n}\t{d}\t{c}\n" for n, d, c, _, _ in rows)
    srt = "video_name\tstart\tend\tcaption\n" + "".join(f"{D.episode_of(n)}\t{a}\t{b}\t{c}\n" for n, d, c, a, b in rows)
    return train.encode(), srt.encode()


def test_pair_rows_matches_clips_to_their_srt_rows_and_fails_closed():
    rows = [(f"0000001-{TRAIN_EPS[0]}.mp4", 4.0, "Hello there.", "00:00:01,000", "00:00:04,000"),
            (f"0000002-{TRAIN_EPS[0]}.mp4", 3.0, "Second one.", "00:00:04,000", "00:00:06,000"),
            (f"0000003-{TRAIN_EPS[1]}.mp4", 3.0, "Other episode.", "00:00:02,000", "00:00:01,000")]
    t, s = tsv(rows)
    out = S.pair_rows(t, s)
    assert [r.clip for r in out] == [r[0] for r in sorted(rows, key=lambda r: (D.episode_of(r[0]), r[0]))]
    first = next(r for r in out if r.clip.startswith("0000001"))
    assert (first.srt_start, first.srt_end) == (1.0, 4.0)
    assert S.raw_window(first) == (0.5, 4.5)
    assert S.segment(first) == f"{TRAIN_EPS[0]}@500-4500"
    bad = next(r for r in out if r.clip.startswith("0000003"))
    assert S.raw_window(bad) is None                                 # a reversed SRT span: the small clip is the fallback
    off = S.ClipRow(first.clip, first.episode, 9.0, first.caption, 1.0, 4.0)
    assert S.raw_window(off) == (0., 9.)                             # a longer stored clip widens the window (review N1)
    swapped = s.decode().splitlines()
    swapped[1], swapped[2] = swapped[2], swapped[1]
    with pytest.raises(ValueError):
        S.pair_rows(t, ("\n".join(swapped) + "\n").encode())
    rows_eval = rows + [(f"0000009-{EVAL_EP}.mp4", 3.0, "x", "00:00:01,000", "00:00:02,000")]
    with pytest.raises(ValueError):
        S.pair_rows(*tsv(rows_eval))


def test_bank_dev_split_is_by_week_pinned_and_refuses_evaluation_episodes():
    eps = TRAIN_EPS
    weeks = S.bank_dev_weeks(eps)
    split = S.bank_split(eps)
    assert set(split["bank-dev"]) | set(split["bank-train"]) == set(eps) and not set(split["bank-dev"]) & set(split["bank-train"])
    assert len(split["bank-dev"]) >= .2 * len(eps)
    assert all(S.iso_week(e) in weeks for e in split["bank-dev"])
    with pytest.raises(ValueError):
        S.bank_dev_weeks(eps, pinned=S.BANK_DEV_WEEKS_SHA256)           # not the S0 prefix's episodes: the pin refuses
    with pytest.raises((PermissionError, ValueError)):
        S.bank_split(eps + [EVAL_EP])
    S.assert_split(split["bank-dev"], "bank-dev", weeks)
    with pytest.raises(PermissionError):
        S.assert_split(split["bank-train"][:1], "bank-dev", weeks)
    with pytest.raises(PermissionError):
        S.assert_split([EVAL_EP], "bank-train", weeks)


def test_bank_dev_weeks_pin_is_set():
    assert len(S.BANK_DEV_WEEKS_SHA256) == 64 and int(S.BANK_DEV_WEEKS_SHA256, 16) >= 0


# ---- features, DTW and the spotter ---------------------------------------------------------------------------------------------------

def planted(rng, n, proto=None, at=None, warp=1., noise=.1, d=12):
    x = rng.normal(size=(n, d))
    if proto is not None:
        idx = np.clip(np.round(np.arange(0, len(proto), 1 / warp)).astype(int), 0, len(proto) - 1)
        x[at:at + len(idx)] = proto[idx] + rng.normal(size=(len(idx), d)) * noise
    return x.astype(np.float32)


def test_window_dtw_finds_a_planted_segment_and_multi_equals_single():
    rng = np.random.default_rng(1)
    proto = rng.normal(size=(10, 12))
    clip = planted(rng, 80, proto, at=30)
    d, s, e = B.match(proto, clip)
    assert (s, e) == (30, 39) and d < .6
    a = planted(rng, 40)
    C = B.frame_costs(a, clip)
    starts = np.arange(0, 30, 2)
    multi = B.window_dtw_multi(C, [5, 8], starts)
    for m in (5, 8):
        single = B.window_dtw(C, m, starts)
        for x, y in zip(multi[m], single):
            assert np.allclose(x, y)
    far = B.window_dtw_multi(C, [12], np.array([35]))[12][0]
    assert np.isinf(far[0])                                         # a window past A's end is +inf


def test_dtw_is_slope_constrained():
    proto = np.eye(6, dtype=np.float64)
    clip = np.repeat(np.eye(6)[:1], 30, axis=0)                     # one frame repeated: a collapse would match the first row only
    d, _, _ = B.match(proto, clip)
    assert d > .5


def test_spot_recovers_a_recurring_sign_and_auc_from_distances():
    rng = np.random.default_rng(2)
    proto = rng.normal(size=(12, 12))
    feats = [planted(rng, 100, proto, at=int(rng.integers(0, 80)), warp=float(rng.choice([.8, 1., 1.25]))) for _ in range(10)]
    feats += [planted(rng, 100) for _ in range(10)]
    r = B.spot(feats, list(range(10)), list(range(10, 20)), key="recurring")
    assert r["auc"] >= .9 and len(r["accepted"]) >= 8
    assert r["prototype"]["clip"] < 10
    assert B.auc([1., 2.], [3., 4.]) == 1. and B.auc([3.], [3.]) == .5 and B.auc([], [1.]) is None


def test_spot_on_noise_is_at_chance_on_the_held_out_half():
    aucs = []
    for seed in range(12):
        rng = np.random.default_rng(100 + seed)
        feats = [planted(rng, 80) for _ in range(24)]
        r = B.spot(feats, list(range(12)), list(range(12, 24)), key=f"noise{seed}")
        assert set(r["held_out"]["positives"]).isdisjoint(r["selection"]["positives"])
        assert r["prototype"]["clip"] in r["selection"]["positives"]          # the prototype comes from the selection half only
        aucs.append(r["auc"])
    assert .3 < np.mean(aucs) < .7 and np.mean([a >= .8 for a in aucs]) <= .25


def test_split_half_is_keyed_and_disjoint():
    a, b = B.split_half(list(range(9)), "k")
    assert len(a) == 5 and len(b) == 4 and not set(a) & set(b) and sorted(a + b) == list(range(9))
    assert B.split_half(list(range(9)), "k") == (a, b) and B.split_half(list(range(9)), "other") != (a, b)


def test_recut_keeps_the_query_length_centred():
    assert B.recut(10, 13, 8, 100) == (8, 15)               # a 4-frame match re-cut to 8 frames around its centre
    assert B.recut(10, 29, 8, 100) == (16, 23)              # a 20-frame match re-cut to 8
    assert B.recut(0, 3, 8, 100) == (0, 7)                  # shifted inside at the start
    assert B.recut(96, 99, 8, 100) == (92, 99)              # and at the end
    assert B.recut(0, 4, 8, 5) == (0, 4)                    # a clip shorter than the query: the whole clip
    for lo, hi, m, T in ((3, 9, 7, 40), (0, 0, 10, 30), (20, 22, 9, 23)):
        a, b = B.recut(lo, hi, m, T)
        assert b - a + 1 == min(m, T) and 0 <= a <= b < T


def test_found_span_overlaps_a_planted_multi_frame_sign():
    rng = np.random.default_rng(7)
    proto = rng.normal(size=(12, 12))
    at = [int(x) for x in rng.integers(5, 80, 16)]
    feats = [planted(rng, 100, proto, at=a) for a in at] + [planted(rng, 100) for _ in range(16)]
    r = B.spot(feats, list(range(16)), list(range(16, 32)), key="planted")
    ious = []
    for c in range(16):
        _, lo, hi = r["matches"][c]
        inter = max(0, min(hi, at[c] + 11) - max(lo, at[c]) + 1)
        ious.append(inter / ((hi - lo + 1) + 12 - inter))
    assert np.median(ious) >= .5 and r["auc"] >= .9
    assert r["prototype"]["hi"] - r["prototype"]["lo"] + 1 >= int(round(min(B.CORE_SECONDS) * B.FPS))


def test_pick_positives_spreads_over_episodes_and_needs_three():
    clips = [dict(name=f"c{e}{k}", episode=f"e{e}", lemmas=frozenset({"vote"}), frames=100) for e in range(4) for k in range(20)]
    pos = B.pick_positives(clips, "vote", limit=12)
    assert len(pos) == 12 and {c["episode"] for c in pos} == {"e0", "e1", "e2", "e3"}
    assert B.pick_positives([c for c in clips if c["episode"] in ("e0", "e1")], "vote") == []
    other = [dict(name=f"n{k}", episode="e9", lemmas=frozenset({"x"}), frames=50 + k) for k in range(60)]
    neg = B.pick_negatives(clips + other, "vote", pos, n=10)
    assert len(neg) == 10 and all("vote" not in c["lemmas"] for c in neg)
    assert max(c["frames"] for c in neg) <= 110                    # length-matched


def test_features_are_grouped_and_z_scored_per_episode():
    rng = np.random.default_rng(4)
    f = {"wrists": (rng.normal(5, 2, (30, 6)), np.ones(30, bool)), "fingers": (rng.normal(size=(30, 90)), np.ones(30, bool)),
         "mouth": (np.full((30, 20), np.nan), np.zeros(30, bool))}
    st = B.episode_stats([f])
    x = B.normalise(f, st)
    assert x.shape == (30, 116) and np.isfinite(x).all()
    assert abs(x[:, :6].mean()) < 1e-5 and np.allclose(x[:, 96:], 0.)
    assert np.allclose((x[:, :6] * np.sqrt(6)).std(0), 1., atol=1e-4)


# ---- the joint assignment -----------------------------------------------------------------------------------------------------------

def test_assignment_is_disjoint_one_per_word_and_ranks_tier_a_first():
    spans = [B.Span("vote", "B", 10, 20, 2.), B.Span("vote", "B", 40, 50, 1.), B.Span("law", "A", 15, 25, .1),
             B.Span("law", "B", 60, 70, 5.), B.Span("court", "B", 18, 45, 9.)]
    chosen, method = B.assign_joint(spans)
    assert method == "exact"
    B.check_disjoint(chosen)
    words = {s.word: s for s in chosen}
    assert set(words) == {"vote", "law"} or len(words) == 2
    assert words["law"].tier == "A"                                # placing Tier A beats a higher Tier B value
    many = [B.Span(f"w{k}", "B", 3 * k, 3 * k + 1, 1.) for k in range(20)]
    chosen, method = B.assign_joint(many)
    assert method == "greedy" and len(chosen) == 20
    with pytest.raises(ValueError):
        B.Span("x", "C", 0, 1, 0.)
    with pytest.raises(AssertionError):
        B.check_disjoint([B.Span("a", "B", 0, 5, 0.), B.Span("b", "B", 5, 6, 0.)])


def test_assign_clips_uses_accepted_positive_instances_only():
    import dm_bank_spot as SP
    res = [dict(lemma="vote", status="spotted", null=False, threshold=1.,
                matches=[dict(clip="c1", item="i1", episode=TRAIN_EPS[0], distance=.5, lo=0, hi=9, positive=True, accepted=True),
                         dict(clip="c2", item="i2", episode=TRAIN_EPS[0], distance=.9, lo=0, hi=9, positive=True, accepted=False),
                         dict(clip="c3", item="i3", episode=TRAIN_EPS[0], distance=.1, lo=0, hi=9, positive=False, accepted=False)]),
           dict(lemma="null:1", status="spotted", null=True, threshold=1., matches=[
               dict(clip="c1", item="i1", episode=TRAIN_EPS[0], distance=.1, lo=20, hi=25, positive=True, accepted=True)])]
    out, counts = SP.assign_clips(res, {})
    assert [(o["lemma"], o["clip"]) for o in out] == [("vote", "c1")]


# ---- physical checks, the gate, the thresholds ---------------------------------------------------------------------------------------

def phys(T=40, **over):
    base = dict(hand={s: np.ones(T, bool) for s in ("Left", "Right")}, forearm={s: np.ones(T, bool) for s in ("Left", "Right")},
                elbow_in_image={s: np.ones(T, bool) for s in ("Left", "Right")}, wrist_speed={s: np.full(T, .01) for s in ("Left", "Right")},
                finger_speed=np.zeros(T), index_extended=np.zeros(T, bool))
    base.update(over)
    return B.Physical(**base)


def test_physical_checks():
    assert B.physical_check(phys(), 10, 20, "Right") == []
    assert "core_length" in B.physical_check(phys(), 10, 11, "Right")             # 2 frames < 0.15 s
    assert "core_length" in B.physical_check(phys(60), 0, 40, "Right")             # 41 frames > 1.2 s
    h = phys(hand={"Left": np.ones(40, bool), "Right": np.r_[np.ones(15, bool), np.zeros(25, bool)]})
    assert "hand_tracked" in B.physical_check(h, 10, 20, "Right")
    e = phys(elbow_in_image={"Left": np.ones(40, bool), "Right": np.zeros(40, bool)})
    assert "elbow_in_image" in B.physical_check(e, 10, 20, "Right")
    fs = phys(finger_speed=np.full(40, .3), wrist_speed={"Left": np.zeros(40), "Right": np.zeros(40)})
    assert "fingerspelling" in B.physical_check(fs, 10, 20, "Right")
    ix = phys(index_extended=np.ones(40, bool), wrist_speed={"Left": np.zeros(40), "Right": np.full(40, .002)})
    assert "point_ix" in B.physical_check(ix, 10, 20, "Right")                    # held index handshape, barely moving: a point
    moving = phys(index_extended=np.ones(40, bool), wrist_speed={"Left": np.zeros(40), "Right": np.full(40, .02)})
    assert "point_ix" not in B.physical_check(moving, 10, 20, "Right")            # an index-handshape content sign moves (N10)
    changing = phys(index_extended=np.r_[np.ones(30, bool), np.zeros(10, bool)], wrist_speed={"Left": np.zeros(40), "Right": np.zeros(40)})
    assert "point_ix" not in B.physical_check(changing, 25, 35, "Right")          # index-only on 5 of 11 frames


def results(n, cons, auc=.9, positives=12):
    return [dict(consistency=float(c), auc=float(a), positives=[f"p{k}" for k in range(positives)])
            for c, a in zip(np.linspace(cons, cons + 1, n), np.linspace(auc - .1, auc + .1, n))]


def instances(n, eps):
    return [dict(episode=eps[k % len(eps)], clip=f"c{k}", item=f"i{k}", lo=0, hi=9, distance=.1 * k, tier="B") for k in range(n)]


BANDED = dict(min_instances=5, min_episodes=3, bands={"10-14": dict(min_auc=.8, consistency_max=1.), "6-9": dict(null_fit=3, real=1)})


def test_gate_word():
    th = BANDED
    good = dict(consistency=.5, auc=.9, positives=["p"] * 12)
    assert B.gate_word(good, instances(6, TRAIN_EPS[:3]), th, leak_ok=True) == []
    assert B.gate_word(good, instances(4, TRAIN_EPS[:3]), th, leak_ok=True) == ["support"]
    assert B.gate_word(good, instances(9, TRAIN_EPS[:2]), th, leak_ok=True) == ["support"]
    assert B.gate_word(dict(good, consistency=1.5), instances(6, TRAIN_EPS[:3]), th, leak_ok=True) == ["consistency"]
    assert B.gate_word(dict(good, auc=.79), instances(6, TRAIN_EPS[:3]), th, leak_ok=True) == ["specificity"]
    assert B.gate_word(good, instances(6, TRAIN_EPS[:3]), th, leak_ok=False) == ["caption_leak"]
    assert B.gate_word(dict(good, positives=["p"] * 7), instances(6, TRAIN_EPS[:3]), th, leak_ok=True) == ["consistency", "specificity"]
    assert B.gate_word(dict(good, positives=["p"] * 30), instances(6, TRAIN_EPS[:3]), th, leak_ok=True) == ["consistency", "specificity"]


def test_gate_words_refuses_bank_dev_or_evaluation_instances():
    import dm_bank_build as BB
    weeks = S.bank_dev_weeks(TRAIN_EPS)
    train = [e for e in TRAIN_EPS if S.iso_week(e) not in weeks]
    dev = [e for e in TRAIN_EPS if S.iso_week(e) in weeks]
    th = dict(BANDED, physical=dict(B.PHYSICAL))
    r = [dict(lemma="vote", status="spotted", null=False, auc=.9, consistency=.5, positives=["p"] * 12,
              prototype=dict(clip="c0", lo=0, hi=9))]
    inst = [dict(i, lemma="vote") for i in instances(6, train[:3])]
    out = BB.gate_words(r, inst, th, lambda item: (phys(), "Right"), weeks=weeks)
    assert out["vote"]["fails"] == []
    for bad in (dev[0], EVAL_EP):
        with pytest.raises(PermissionError):
            BB.gate_words(r, inst + [dict(inst[0], episode=bad)], th, lambda item: (phys(), "Right"), weeks=weeks)


def test_a_leak_check_hit_blocks_the_entry():
    import dm_bank_build as BB
    eval_text = "the governor signed the new voting law in texas on friday"
    raw = json.dumps(dict(records=[dict(text=eval_text)])).encode()
    pinned = {"fake-eval": hashlib.sha256(raw).hexdigest()}
    caps = {f"c{k}": f"people talked about the weather number {k} today" for k in range(6)}
    caps["c0"] = eval_text.capitalize() + "."
    gate = {"vote": dict(fails=[], instances=instances(6, TRAIN_EPS[:3]), prototype=dict(clip="c0", lo=0, hi=9))}
    check = lambda c: D.caption_hits(c, {"fake-eval": raw}, pinned=pinned)        # noqa: E731
    out, counts = BB.leak_blocked(gate, caps.__getitem__, check)
    assert out["vote"]["fails"] == ["caption_leak"]                               # any hit blocks the word, support or not
    assert len(out["vote"]["instances"]) == 5
    assert counts["blocked_instances"] == 1 and counts["words_blocked"] == 1
    assert "fake-eval" not in json.dumps(counts)                                  # no set name leaves the check
    clean, c2 = BB.leak_blocked(gate, lambda clip: caps[clip] if clip != "c0" else "nothing at all", check)
    assert clean["vote"]["fails"] == [] and c2["blocked_instances"] == 0
    with pytest.raises(ValueError):                                               # unpinned bytes are refused
        D.caption_hits(["x"], {"fake-eval": raw + b" "}, pinned=pinned)


# ---- entries, exemplars and the fill ---------------------------------------------------------------------------------------------

def exemplar_row(k=0, sha="a" * 64):
    return dict(state_key=f"{S.BANK_PREFIX}/s3/exemplars/x-{k:02d}.npz", state_sha256=sha, seconds=.7, fraction=[.15, .85],
                core_seconds=.5, episode=TRAIN_EPS[0])


def test_bank_entry_format_and_draws():
    e = B.validate_entry(B.bank_entry("vote", [exemplar_row(0), exemplar_row(1, "b" * 64)]))
    assert e["entry"] == "dm:vote" and e["via"] == "dm-bank" and e["state_sha256"] == "a" * 64
    assert B.draw_instance(e, 0)["state_sha256"] == "a" * 64 and B.draw_instance(e, 3)["state_sha256"] == "b" * 64
    with pytest.raises(ValueError):
        B.entry_of("Texas")
    with pytest.raises(ValueError):
        B.validate_entry(dict(e, via="popsign"))
    with pytest.raises(ValueError):
        B.bank_entry("vote", [])
    first, last = B.exemplar_window(10, 21, 100)
    assert (first, last) == (8, 23)
    a, b = B.core_fraction(10, 21, first, last)
    from signtranslator.generation.compositional import fraction_window

    class St:
        timestamps = np.zeros(last - first + 1)
    w = fraction_window(St(), (a, b), margin=0.)
    assert (w["lo"], w["hi"]) == (10 - first, 21 - first)                         # the stored fraction is exactly the span


def test_fill_uses_the_popsign_pass_and_its_guards():
    from signtranslator.generation import popsign_vocab as PV
    entries = {"dm:interpreter": dict(lemma="interpreter")}
    tab = B.fill_table(entries, {"interpreters": "interpreter", "texas": "texas"})
    assert tab == {"interpreter": "interpreter", "interpreters": "interpreter"}
    text = "The interpreters arrived."
    rows = [dict(tokens=["the"], kind="stop"), dict(tokens=["interpreters"], kind="unmatched"), dict(tokens=["arrived"], kind="unmatched")]
    out = PV.fill_popsign(rows, text, tab, via=B.VIA, prefix=B.PREFIX)
    assert out[1]["entry"] == "dm:interpreter" and out[1]["via"] == "dm-bank" and out[2] == rows[2]


def test_lemma_rule_is_the_coverage_studys():
    from signtranslator.eval import content_words as CW
    import dm_bank_coverage as COV
    lex = CW.load_lexicon()
    for t in ("interpreters", "brought", "coronavirus", "the", "a", "can't", "2021", "voting"):
        assert B.lemma(t, lex) == COV.lemma(t, lex)
        assert B.never_bankable(t) == COV.never_bankable(t)


def test_rc_dm_bank_load_index_refuses_unpinned_or_malformed_bytes():
    import rc_dm_bank as DMB
    entry = B.bank_entry("vote", [exemplar_row()])
    idx = dict(kind="dm-news-bank-index", bank_version=B.BANK_VERSION, prefix=B.PREFIX, entries={"dm:vote": entry},
               table={"vote": "vote", "votes": "vote"})
    raw = json.dumps(idx).encode()
    assert DMB.load_index(raw, hashlib.sha256(raw).hexdigest())["entries"]["dm:vote"]["lemma"] == "vote"
    for sha in (None, "0" * 64):
        with pytest.raises(SystemExit):
            DMB.load_index(raw, sha)
    bad = json.dumps(dict(idx, table={"law": "law"})).encode()
    with pytest.raises(SystemExit):
        DMB.load_index(bad, hashlib.sha256(bad).hexdigest())
    mirror = dict(entry, instances=[dict(entry["instances"][0], state_key="acquisition/2026-12-29-v1/dailymoth-70h-full/raw/x.npz")],
                  state_key="acquisition/2026-12-29-v1/dailymoth-70h-full/raw/x.npz")
    with pytest.raises(PermissionError):
        DMB.exemplar_states(dict(entries={"dm:vote": mirror}), ["dm:vote"], lambda k, h: None)


# ---- candidate v7 in rc_translate: opt-in, falls back to v6, RC0's default untouched --------------------------------------------------

def test_candidate_v7_loads_is_opt_in_and_rc0_is_untouched():
    import rc_translate as rc
    c, _ = rc.load_config(rc.CANDIDATE_V7_DM, allow_candidate=True)
    assert rc.is_dmbank(c) and rc.canonical_sha256(c) == rc.CANDIDATE_V7_DM_CONFIG_SHA256
    assert rc.CONFIG_ALIASES["rc0"] == rc.CANDIDATE_V6 and rc.RC0_TARGET == rc.CANDIDATE_V6
    assert rc.DM_INDEX_SHA256 is None and rc.DM_RULE_SHA256 is None and rc.DM_VERDICT_SHA256 is None
    v6 = json.loads(rc.CANDIDATE_V6.read_text())
    assert {k: v for k, v in c.items() if k not in rc.DMBANK_OWN_FIELDS} == {k: v for k, v in v6.items() if k not in rc.DMBANK_OWN_FIELDS}
    with pytest.raises(SystemExit):                                   # not switched: refused by path without --allow-candidate
        rc.load_switched(str(rc.CANDIDATE_V7_DM), allow_candidate=False, store_factory=lambda: None, store_spec="dir:x")


def test_candidate_v7_alias_falls_back_to_v6_visibly(tmp_path, capsys):
    import rc_translate as rc
    c, sha, switch, fb = rc.load_switched("rc0-candidate-v7-dm", allow_candidate=False,
                                          store_factory=lambda: DirectoryStore(tmp_path), store_spec=f"dir:{tmp_path}")
    assert fb["requested_name"] == "rc0-candidate-v7-dm" and fb["to"] != "rc0-candidate-v7-dm"
    assert "B, the news word bank fill, is off" in fb["message"] and "dm_bank" not in c
    assert not fb["switch"]["on"]


def test_edited_candidate_v7_is_refused(tmp_path):
    import rc_translate as rc
    c = json.loads(rc.CANDIDATE_V7_DM.read_text())
    c["dm_bank"]["index"]["key"] = "acquisition/elsewhere/index.json"
    p = tmp_path / "v7.json"
    p.write_text(json.dumps(c))
    with pytest.raises(SystemExit):
        rc.load_config(p, allow_candidate=True)
    c = json.loads(rc.CANDIDATE_V7_DM.read_text())
    c["composition"] = dict(c["composition"], core_margin=.2)
    p.write_text(json.dumps(c))
    with pytest.raises(SystemExit):
        rc.load_config(p, allow_candidate=True)                         # v7 is v6 plus B only


def test_dmbank_switch_is_off_until_pinned(tmp_path):
    import rc_translate as rc
    c, _ = rc.load_config(rc.CANDIDATE_V7_DM, allow_candidate=True)
    sw = rc.dmbank_switch(DirectoryStore(tmp_path), c, "dir:x")
    assert not sw["on"]


# ---- no instrument anywhere in the bank's stages ------------------------------------------------------------------------------------

BANK_FILES = ("signtranslator/generation/dm_bank.py", "signtranslator/data/dm_bank_source.py", "scripts/dm_bank_extract.py",
              "scripts/dm_bank_spot.py", "scripts/dm_bank_build.py", "scripts/dm_bank_validate.py", "scripts/rc_dm_bank.py")
FORBIDDEN = ("state_to_text", "back_translator", "sign_recognizer", "recognizer_corpora", "text_motion_retrieval", "rerank",
             "bt_corpora", "evaluate_text_to_motion", "evaluator_diagnostics", "sentence_word_spotting", "score_back_translation",
             "score_generated_retrieval", "word_retrieval", "validate_", "train_state_to_text", "train_sign_recognizer", "transformers",
             "fingerspelling_grader", "fs_grader")


def forbidden(names):
    return sorted(n for n in names if any(f in n for f in FORBIDDEN))


def test_static_imports_have_no_instrument():
    names = set()
    for path in BANK_FILES:
        for node in ast.walk(ast.parse((ROOT / path).read_text())):
            if isinstance(node, ast.Import):
                names |= {a.name for a in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names.add(node.module)
    assert forbidden(names) == []


STAGE_FILES = ("signtranslator/generation/dm_bank.py", "signtranslator/data/dm_bank_source.py", "scripts/dm_bank_extract.py",
               "scripts/dm_bank_spot.py", "scripts/dm_bank_build.py", "scripts/dm_bank_validate.py")


def every_import(path: str) -> set:
    """Every module a file imports anywhere, module level or inside a function (review N8), relative imports resolved."""
    pkg = Path(path).with_suffix("").parts[:-1] if path.startswith("signtranslator/") else ()
    out = set()
    for node in ast.walk(ast.parse((ROOT / path).read_text())):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = ".".join(pkg[:len(pkg) - node.level + 1]) if node.level else ""
            mod = ".".join(x for x in (base, node.module or "") if x)
            out.add(mod)
            for a in node.names:                                   # "from . import dailymoth": the submodule itself
                out.add(f"{mod}.{a.name}")
    return out


@pytest.mark.parametrize("path", STAGE_FILES)
def test_import_closure_has_no_instrument(path):
    """Import every module the stage names anywhere (function-level imports included), then check the whole closure."""
    mods = sorted(m for m in every_import(path) if m and m != "__future__")
    if "mediapipe" in str(mods) or path.endswith("dm_bank_extract.py"):
        pytest.importorskip("mediapipe")
    code = ("import sys, json, importlib; sys.path[:0] = ['scripts', '.']\n"
            f"for m in {mods!r}:\n"
            "    try:\n        importlib.import_module(m)\n    except ImportError:\n        pass\n"
            f"import {Path(path).stem if path.startswith('scripts/') else path[:-3].replace('/', '.')}\n"
            "print(json.dumps(sorted(sys.modules)))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    loaded = json.loads(out)
    assert forbidden(loaded) == []
    assert "train_text_to_motion" not in loaded                    # review N8: the bank's stores come from dm_bank_source.make_store
    if path.endswith("dm_bank_extract.py"):
        assert "acquire_youtube_asl" in loaded and "signtranslator.data_engineering.video_landmarks" in loaded


def test_forbidden_lists_match_the_scripts():
    import dm_bank_build as BB
    import dm_bank_extract as X
    import dm_bank_spot as SP
    for m in (BB, X, SP):
        assert set(FORBIDDEN) <= set(m.FORBIDDEN_MODULES)
    assert B.TIER_A_SELECTOR == "sign-recognizer-v3d" and "sign-recognizer-v2" in B.INSTRUMENT_RUNS


# ---- the S2b -> S3 plumbing end to end on synthetic states (spot, assign, thresholds, gate, leak check, build, v7 index) ---------------

def synthetic_states(n_eps=6, per_ep=8, frames=72, seed=0):
    """Episodes of random-motion clips; clips whose caption says "vote" carry one recurring 12-frame motif (body and hands)."""
    from dataclasses import replace
    from tests.test_generation_signing_space import signer_state
    rng = np.random.default_rng(seed)
    motif = signer_state(999, frames=12, amplitude=.6)
    eps = [e for e in TRAIN_EPS][:n_eps]
    out = []
    for e in eps:
        for k in range(per_ep):
            st = signer_state(int(rng.integers(1e6)), frames=frames, amplitude=.6)
            vote = k % 2 == 0
            if vote:
                at = int(rng.integers(0, frames - 12))
                ch = {}
                for name, c in st.channels.items():
                    if c.valid.any() and name in motif.channels and motif.channels[name].values.shape[1:] == c.values.shape[1:]:
                        v = c.values.copy()
                        v[at:at + 12] = motif.channels[name].values
                        ch[name] = replace(c, values=v)
                    else:
                        ch[name] = c
                st = replace(st, channels=ch)
            out.append(dict(episode=e, clip=f"{k + 1:07d}-{e}.mp4", state=st,
                            caption="Vote." if vote else "The weather was calm."))
    return out


class FakeLandmarks:
    def __init__(self, frames):
        self.times = np.arange(frames) / 24.
        self.pose_image = np.full((frames, 33, 2), .5)
        self.pose_found = np.ones(frames, bool)


def test_bank_pipeline_end_to_end_on_synthetic_states(tmp_path):
    import dm_bank_build as BB
    import dm_bank_spot as SP
    import rc_dm_bank as DMB
    from signtranslator.eval import content_words as CW
    clips = synthetic_states()
    store = S.BankStore(DirectoryStore(tmp_path))
    rows = [S.ClipRow(c["clip"], c["episode"], 3., c["caption"], 0., 2.) for c in clips]
    lem = SP.lemma_plan(rows, CW.load_lexicon(), pinned=None)
    lem["clips"] = {k: dict(v, lemmas=v["lemmas"]) for k, v in lem["clips"].items()}
    weeks = S.bank_dev_weeks({c["episode"] for c in clips})
    by_ep = {}
    for c in clips:
        by_ep.setdefault(c["episode"], []).append(c)
    states = {}
    for ep, cs in by_ep.items():
        items = [dict(item=c["clip"][:-4], clip=c["clip"], kind="clip", tracking=dict(dominant="Right"), state_key=f"k/{c['clip']}",
                      state_sha256="0" * 64) for c in cs]
        for it, c in zip(items, cs):
            states[it["item"]] = c["state"]
        payload, index = SP.episode_features(items, (lambda it: states[it["item"]], lambda it: FakeLandmarks(len(states[it["item"]].timestamps))),
                                             "Right")
        index.update(episode=ep, npz_sha256=hashlib.sha256(payload).hexdigest())
        store.put(SP.features_key(ep, ".npz"), payload)
        store.put(SP.features_key(ep, ".json"), S.json_bytes(index))
    split = "bank-train"
    assert "vote" in lem["bankable"][split]
    SP.spot_shard(store, lem, split, 0, 1, workers=1, log=lambda *a, **k: None)
    res = [json.loads(x) for x in store.get(f"{S.BANK_PREFIX}/s2/spot-{split}/000-of-001.jsonl").decode().splitlines()]
    vote = next(r for r in res if r["lemma"] == "vote")
    assert vote["status"] == "spotted" and vote["auc"] >= .8
    assert not any(k.startswith("_") for r in res for k in r)                # the workers' peak RSS never reaches the stored results
    import dm_bank_extract as X
    smoke = SP.spot_shard(store, lem, split, 0, 1, workers=1, smoke=1, check_memory_for=16, log=lambda *a, **k: None)
    assert smoke["smoke"] == 1 and smoke["peak_rss"] > 0
    orig = X.memory_limit_bytes
    try:
        X.memory_limit_bytes = lambda: 1
        with pytest.raises(SystemExit, match="memory"):
            SP.spot_shard(store, lem, split, 0, 1, workers=1, smoke=1, check_memory_for=16, log=lambda *a, **k: None)
    finally:
        X.memory_limit_bytes = orig
    with pytest.raises(SystemExit):
        SP.spot_shard(store, lem, split, 0, 1, workers=1, null=5, log=lambda *a, **k: None)     # nulls are bank-dev's only
    assigned, counts = SP.assign_clips(res, {})
    assert all(a["episode"] in lem["clips"][a["clip"]]["episode"] for a in assigned)
    th = dict(min_instances=3, min_episodes=3, bands={f"{a}-{b}": dict(min_auc=.8, consistency_max=1e9) for a, b in B.BANDS},
              physical=dict(B.PHYSICAL, min_tracked=0.,
                                                                                               fs_share=2., ix_share=2.))
    def flags(item):
        st = B.at_rate(states[item])
        return B.physical_flags(st, dominant="Right"), "Right"
    gate = BB.gate_words(res, assigned, th, flags, weeks=weeks)
    assert gate["vote"]["fails"] == []
    caps = {c["clip"][:-4]: c["caption"] for c in clips}
    leaked, lc = BB.leak_blocked(gate, caps.__getitem__, lambda c: [])
    assert lc["blocked_instances"] == 0

    def put_state(name, st):
        key = f"{S.BANK_PREFIX}/s3/exemplars/{name}.npz"
        p = tmp_path / "x.npz"
        digest = st.save(p)
        store.put(key, p.read_bytes())
        p.unlink()
        return key, digest
    index = BB.build_index(leaked, lem["surface"], lambda item: B.at_rate(states[item]), put_state, dict(gate_sha256="g" * 64))
    assert "dm:vote" in index["entries"] and index["table"]["vote"] == "vote"
    raw = S.json_bytes(index)
    idx = DMB.load_index(raw, hashlib.sha256(raw).hexdigest())
    e = idx["entries"]["dm:vote"]
    from signtranslator.pose.multichannel import MultichannelMotion
    st = MultichannelMotion.load_bytes(store.get(e["state_key"])) if hasattr(MultichannelMotion, "load_bytes") else None
    if st is None:
        p = tmp_path / "y.npz"
        p.write_bytes(store.get(e["state_key"]))
        st = MultichannelMotion.load(p, expected_sha256=e["state_sha256"])
    assert abs(len(st.timestamps) / B.FPS - e["instances"][0]["seconds"]) < 1e-6
    assert e["seconds"] == pytest.approx(e["core_seconds"] + 2 * B.EXEMPLAR_PAD, abs=1e-3)       # typical seconds: the median core (N10)


# ---- S1 guards (review N1, N4, N5, N9) ------------------------------------------------------------------------------------------

def fake_prefix(tmp_path, clips=(("0000001", TRAIN_EPS[0]), ("0000002", TRAIN_EPS[0]), ("0000003", TRAIN_EPS[1]))):
    """A filtered prefix in a directory store: clips, raw videos, both manifests and a MANIFEST.json listing every SHA-256."""
    st = DirectoryStore(tmp_path)
    objects, train, srt = [], [], ["video_name\tstart\tend\tcaption"]
    for k, (idx, ep) in enumerate(clips):
        name = f"{idx}-{ep}.mp4"
        body = f"clip {name}".encode()
        st.put(f"{D.FILTERED_PREFIX}clips/{name}", body)
        objects.append(dict(key=f"{D.FILTERED_PREFIX}clips/{name}", bytes=len(body), sha256=hashlib.sha256(body).hexdigest()))
        train.append(f"{name}\t3.0\tCaption {k}.")
        srt.append(f"{ep}\t00:00:0{k + 1},000\t00:00:0{k + 3},000\tCaption {k}.")
    for ep in sorted({e for _, e in clips}):
        body = f"raw {ep}".encode()
        st.put(f"{D.FILTERED_PREFIX}raw_videos/{ep}.mp4", body)
        objects.append(dict(key=f"{D.FILTERED_PREFIX}raw_videos/{ep}.mp4", bytes=len(body), sha256=hashlib.sha256(body).hexdigest()))
    mans = []
    for key, text in ((S.TRAIN_TSV, "\n".join(train) + "\n"), (S.SRT_TSV, "\n".join(srt) + "\n")):
        st.put(key, text.encode())
        mans.append(dict(key=key, sha256=hashlib.sha256(text.encode()).hexdigest()))
    st.put(S.MANIFEST_KEY, manifest(objects=objects, manifests=mans))
    return st, dict(clips=len(clips), episodes=len({e for _, e in clips}), hours=0.)


def test_open_source_checks_expected_counts_and_manifest_pins(tmp_path, monkeypatch):
    st, counts = fake_prefix(tmp_path)
    with pytest.raises(ValueError, match="not"):
        S.open_source(st.get)                                             # 3 clips are not S0's 20,390
    monkeypatch.setattr(S, "EXPECTED", counts)
    src = S.open_source(st.get)
    assert len(src.rows()) == 3
    st.put(S.TRAIN_TSV + ".bak", b"")                                     # unrelated keys do not matter
    p = tmp_path / S.TRAIN_TSV
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(ValueError, match="not the bytes"):
        S.open_source(st.get)


def test_source_get_checks_the_manifest_sha(tmp_path, monkeypatch):
    st, counts = fake_prefix(tmp_path)
    monkeypatch.setattr(S, "EXPECTED", counts)
    src = S.open_source(st.get)
    key = f"{D.FILTERED_PREFIX}clips/0000001-{TRAIN_EPS[0]}.mp4"
    assert src.get(key) == b"clip 0000001-%s.mp4" % TRAIN_EPS[0].encode()
    (tmp_path / key).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="differ"):
        src.get(key)
    with pytest.raises(PermissionError):
        src.get(f"{D.FILTERED_PREFIX}clips/0000009-{TRAIN_EPS[0]}.mp4")    # not listed in MANIFEST.json


def test_plan_sha_and_kind_are_checked(tmp_path):
    import dm_bank_extract as X
    bank = S.BankStore(DirectoryStore(tmp_path))
    body = S.json_bytes(dict(kind=X.PLAN_KIND, episodes=[], items={}, raw_videos={}))
    bank.put(X.PLAN_KEY, body)
    assert X.load_plan(bank, hashlib.sha256(body).hexdigest())["kind"] == X.PLAN_KIND
    with pytest.raises(SystemExit):
        X.load_plan(bank, "0" * 64)


def test_make_plan_uses_raw_cuts_and_falls_back_only_for_bad_spans(tmp_path, monkeypatch):
    import dm_bank_extract as X
    st, counts = fake_prefix(tmp_path)
    monkeypatch.setattr(S, "EXPECTED", counts)
    plan = X.make_plan(S.open_source(st.get))
    kinds = {i["clip"]: i["kind"] for v in plan["items"].values() for i in v}
    assert kinds == {f"0000001-{TRAIN_EPS[0]}.mp4": "raw", f"0000002-{TRAIN_EPS[0]}.mp4": "raw", f"0000003-{TRAIN_EPS[1]}.mp4": "raw"}
    assert plan["counts"]["clip_fallback"] == 0 and plan["counts"]["frames_estimate"] > 0


def test_raw_window_rule_review_n1():
    ep = TRAIN_EPS[0]
    row = lambda secs, a, b: S.ClipRow(f"0000001-{ep}.mp4", ep, secs, "x", a, b)   # noqa: E731
    assert S.raw_window(row(2.9, 10., 14.)) == (9.5, 14.5)                 # a clip ~1.1 s shorter than span + 1 s: raw cut (was fallback)
    assert S.raw_window(row(5.8, 10., 14.)) == (9.5, 14.5)                 # within a second longer: unchanged
    assert S.raw_window(row(8.0, 10., 14.)) == (8.0, 16.0)                 # longer by > 1 s: widened to the clip's length
    assert S.raw_window(row(8.0, 0.2, 4.2)) == (0., 8.)                    # widened at the video's start: shifted, length kept
    assert S.raw_window(row(3.0, 14., 10.)) is None                        # reversed
    assert S.raw_window(row(3.0, 10., 10.)) is None                        # empty
    assert S.raw_window(row(3.0, 10., 31.)) is None                        # over 20 s
    assert S.raw_window(S.ClipRow(f"0000001-{ep}.mp4", ep, 3., "x", None, None)) is None


def test_smoke_verdict_thresholds():
    import dm_bank_extract as X
    good = dict(converted=30, extracted=30, refused=2, frames=6000, extract_seconds=500., hand_any=29., forearm_best=29.)
    assert X.smoke_verdict(good) == []
    assert X.smoke_verdict(dict(good, refused=10))                            # 75% converted
    assert X.smoke_verdict(dict(good, extracted=0, frames=0, hand_any=0., forearm_best=0.))   # only resumed or re-solved: no evidence
    assert X.smoke_verdict(dict(good, hand_any=20.))
    assert X.smoke_verdict(dict(good, forearm_best=20.))
    assert X.smoke_verdict(dict(good, extract_seconds=1000.))                # 6 frames/s per worker
    assert X.smoke_verdict(dict(good, converted=0, extracted=0, refused=0))


def test_run_main_smoke_failure_stops_the_job(tmp_path, monkeypatch):
    import argparse
    import dm_bank_extract as X
    bank = S.BankStore(DirectoryStore(tmp_path))
    body = S.json_bytes(dict(kind=X.PLAN_KIND, episodes=[TRAIN_EPS[0]], items={TRAIN_EPS[0]: [dict(item=f"{TRAIN_EPS[0]}@0-1000")]},
                             raw_videos={}))
    bank.put(X.PLAN_KEY, body)
    monkeypatch.setattr(X, "open_store", lambda spec: bank)
    monkeypatch.setattr(X, "load_extractor", lambda: dict(verify_models=lambda d: {}))

    class Pool:
        def __init__(self, max_workers, initializer=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def map(self, f, jobs, chunksize=1):
            assert jobs
            return [dict(converted=1, extracted=1, refused=5, errors=0, resumed=0, re_solved=0, frames=100, extract_seconds=1., hand_any=.9,
                         forearm_best=.9, raw=1, peak_rss=1) for _ in jobs]
    monkeypatch.setattr(X, "ProcessPoolExecutor", Pool)
    a = argparse.Namespace(store="x", plan_sha256=hashlib.sha256(body).hexdigest(), shard=0, shards=1, models_dir=".", workers=1,
                           smoke=8, min_workers=1, video_cache=str(tmp_path / "videos"))
    with pytest.raises(SystemExit, match="smoke failed"):
        X.run_main(a)
    assert not bank.exists(f"{S.BANK_PREFIX}/s1/shards/000-of-001.json")


def run_plan(ep):
    return dict(items={ep: [dict(item=f"{ep}@0-1000", kind="raw", clip=f"0000001-{ep}.mp4", start=0., stop=1.),
                            dict(item=f"{ep}@1000-2000", kind="raw", clip=f"0000002-{ep}.mp4", start=1., stop=2.),
                            dict(item=f"{ep}@2000-3000", kind="raw", clip=f"0000003-{ep}.mp4", start=2., stop=3.)]},
                raw_videos={ep: dict(key=f"{D.FILTERED_PREFIX}raw_videos/{ep}.mp4", sha256=hashlib.sha256(b"raw").hexdigest())})


def fake_report(item):
    return dict(item=item["item"], kind="raw", clip=item["clip"], status="converted",
                tracking=dict(frames=24, hand={"Left": .9, "Right": .95}, forearm={"Left": .9, "Right": .9}))


def test_run_episode_resumes_from_landmarks_and_records_errors(tmp_path, monkeypatch):
    import dm_bank_extract as X
    ep = TRAIN_EPS[0]
    raw_store = DirectoryStore(tmp_path)
    raw_store.put(S.MANIFEST_KEY, manifest())
    raw_store.put(f"{D.FILTERED_PREFIX}raw_videos/{ep}.mp4", b"raw")
    bank = S.BankStore(raw_store)
    plan = run_plan(ep)
    bank.put(S.derived_key("s1", "landmarks", f"{ep}@0-1000", ".npz"), b"stored landmarks")   # a run stopped after this write
    extracted = []

    def extract(video, item, models_dir):
        extracted.append(item["item"])
        if item["item"].endswith("1000-2000"):
            raise RuntimeError("decoder broke")
        return b"new landmarks"
    monkeypatch.setattr(X, "extract_landmarks", extract)
    monkeypatch.setattr(X, "solve_item", lambda raw, item, m, source_sha256: (b"state:" + raw, fake_report(item)))
    out = X.run_episode(bank, plan, ep, ".", log=lambda *a, **k: None)
    assert extracted == [f"{ep}@1000-2000", f"{ep}@2000-3000"]                # the stored landmarks were re-solved, not re-extracted
    assert out["re_solved"] == 1 and out["converted"] == 2 and out["refused"] == 1 and out["errors"] == 1
    assert out["extracted"] == 1 and out["frames"] == 24                     # the re-solved item adds no frames (review a)
    err = json.loads(bank.get(S.derived_key("s1", "reports", f"{ep}@1000-2000", ".json")))
    assert err["status"] == "refused" and err["refused_by"] == "error:RuntimeError"
    assert bank.get(S.derived_key("s1", "states", f"{ep}@0-1000", ".npz")) == b"state:stored landmarks"
    assert X.run_episode(bank, plan, ep, ".")["resumed"] == 3                 # everything reported: nothing again


def test_run_episode_never_swallows_write_once_conflicts(tmp_path, monkeypatch):
    import dm_bank_extract as X
    ep = TRAIN_EPS[0]
    raw_store = DirectoryStore(tmp_path)
    raw_store.put(S.MANIFEST_KEY, manifest())
    raw_store.put(f"{D.FILTERED_PREFIX}raw_videos/{ep}.mp4", b"raw")
    bank = S.BankStore(raw_store)
    bank.put(S.derived_key("s1", "states", f"{ep}@0-1000", ".npz"), b"other state bytes")
    monkeypatch.setattr(X, "extract_landmarks", lambda v, i, m: b"lm")
    monkeypatch.setattr(X, "solve_item", lambda raw, item, m, source_sha256: (b"state", fake_report(item)))
    with pytest.raises(PermissionError):
        X.run_episode(bank, run_plan(ep), ep, ".")
    bad = run_plan(ep)
    bad["raw_videos"][ep]["sha256"] = "0" * 64
    with pytest.raises(SystemExit):                                           # the raw video's SHA-256 is not the plan's
        X.run_episode(_fresh_bank(tmp_path / "b", ep), bad, ep, ".")


def _fresh_bank(path, ep):
    st = DirectoryStore(path)
    st.put(S.MANIFEST_KEY, manifest())
    st.put(f"{D.FILTERED_PREFIX}raw_videos/{ep}.mp4", b"raw")
    return S.BankStore(st)


# ---- review fixes, phase 2 (core fraction, N6, N7, N9) --------------------------------------------------------------------------

def test_core_fraction_cuts_exactly_the_span_at_realistic_lengths():
    """Every (lo, hi) of every exemplar length the bank can produce (cores 0.15-1.2 s, pads of 2 frames): ``fraction_window`` at margin 0
    gives exactly the span, and at the composition's 0.1 s margin the whole exemplar (the reviewed defect: 23,057 of 35,986 spans off)."""
    from signtranslator.generation.compositional import fraction_window
    from signtranslator.generation import timing_floor_cap as TFL

    class St:
        def __init__(self, T):
            self.timestamps = np.zeros(T)
    bad = n = 0
    for core in range(4, 30):
        for clip in (200, core + 3, core + 4):
            for lo in sorted({2, 3, clip - core - 2, clip - core - 1} & set(range(0, clip - core + 1))):
                hi = lo + core - 1
                first, last = B.exemplar_window(lo, hi, clip)
                frac = B.core_fraction(lo, hi, first, last)
                T = last - first + 1
                w0 = fraction_window(St(T), frac, margin=0.)
                w1 = fraction_window(St(T), frac, margin=.1)
                n += 1
                bad += (w0["lo"], w0["hi"]) != (lo - first, hi - first)
                bad += (w1["lo"], w1["hi"]) != (max(0, lo - first - 2), min(T - 1, hi - first + 2))
                assert TFL.core_frames(T / 24., frac, 0.) == core
    assert n > 200 and bad == 0


def test_leak_check_record_is_private_and_bound_to_its_gate(tmp_path):
    import dm_bank_build as BB
    assert BB.LEAK_KEY.startswith(D.CAPTION_DROPS_KEY.rsplit("/", 1)[0] + "/")
    st = DirectoryStore(tmp_path)
    body = S.json_bytes(dict(kind="dm-news-bank-leak-check", gate_sha256="g" * 64, words={}))
    BB.private_put(st, BB.LEAK_KEY, body)
    BB.private_put(st, BB.LEAK_KEY, body)
    with pytest.raises(PermissionError):
        BB.private_put(st, BB.LEAK_KEY, body + b" ")
    with pytest.raises(PermissionError):
        BB.private_put(st, f"{S.BANK_PREFIX}/s3/leak-check.json", body)
    with pytest.raises((PermissionError, ValueError)):
        S.BankStore(st).get(BB.LEAK_KEY)                                # no bank stage (or training read) can read it
    leak = BB.private_leak(st, hashlib.sha256(body).hexdigest())
    assert BB.check_leak(leak, "g" * 64) is leak
    with pytest.raises(SystemExit):
        BB.check_leak(leak, "h" * 64)                                   # a leak check of another gate
    with pytest.raises(SystemExit):
        BB.check_leak(dict(leak, kind="other"), "g" * 64)
    with pytest.raises(SystemExit):
        BB.private_leak(st, "0" * 64)


def test_validation_skips_the_test_signers_rows_at_parse_time():
    import dm_bank_validate as V
    rec = lambda sign, part, src, video, frames: dict(                                          # noqa: E731
        sign=sign, partition=part, source=dict(source=src, utterance_video=video), gloss_sequence=[dict(gloss="HOME", sign_type="Lexical Signs", frames=frames)],
        continuous=dict(status="converted", state_key=f"k/{sign}", state_sha256="0" * 64, seconds=2.))
    manifest = dict(records=[rec("a", "train", "Cory_2013-6-27_sc107", "1.mp4", [110, 120]),
                             rec("b", "test", "4-Ben-Deaf-Speech", "2.mp4", [10, 20])])
    header = "Main entry gloss label,Start frame of the containing utterance,Utterance video filename,Source collection\n"
    csv_raw = (header + "HOME,100,1.mp4,Cory_2013-6-27_sc107\n" + "HOME,NOT-A-NUMBER,2.mp4,4-Ben-Deaf-Speech\n"
               + "HOME,NOT-A-NUMBER,1.mp4,4-Ben-Deaf-Speech\n").encode()
    utts = V.utterances(manifest, csv_raw)
    assert [u["name"] for u in utts] == ["a"] and utts[0]["truth"][0][1] == pytest.approx(10 / V.NATIVE_FPS)
    bad = dict(records=[rec("c", "train", "4-Ben-Deaf-Speech", "3.mp4", [1, 2])])
    with pytest.raises(SystemExit):
        V.utterances(bad, header.encode())                              # a train-partition record of the test signer


def test_load_split_and_assign_refuse_other_splits(tmp_path):
    import dm_bank_spot as SP
    weeks = S.bank_dev_weeks(TRAIN_EPS)
    dev = [e for e in TRAIN_EPS if S.iso_week(e) in weeks]
    train = [e for e in TRAIN_EPS if S.iso_week(e) not in weeks]
    lem = dict(weeks_sha256=None, clips={f"0000001-{e}": dict(episode=e, split="bank-dev" if e in dev else "bank-train", lemmas=["vote"])
                                         for e in TRAIN_EPS})
    store = S.BankStore(DirectoryStore(tmp_path))
    for e in TRAIN_EPS:
        arr = dict(features=np.zeros((4, 3), np.float16))
        import io
        buf = io.BytesIO()
        np.savez_compressed(buf, **arr)
        clip = f"0000001-{e}.mp4" if e != train[0] else f"0000001-{dev[0]}.mp4"       # one index names a clip of another split
        idx = dict(episode=e, npz_sha256=hashlib.sha256(buf.getvalue()).hexdigest(),
                   items=[dict(item=f"0000001-{e}", clip=clip, frames=4, offset=0, other_person=0.)])
        store.put(SP.features_key(e, ".npz"), buf.getvalue())
        store.put(SP.features_key(e, ".json"), S.json_bytes(idx))
    SP.load_split(store, lem, "bank-dev")
    with pytest.raises(SystemExit):
        SP.load_split(store, lem, "bank-train")
    res = [dict(lemma="vote", status="spotted", null=False, threshold=1., matches=[
        dict(clip="c1", item="i1", episode=dev[0], distance=.5, lo=0, hi=9, positive=True, accepted=True)])]
    with pytest.raises(PermissionError):
        SP.assign_clips(res, {}, weeks=weeks)
    res[0]["matches"][0]["episode"] = train[0]
    assert len(SP.assign_clips(res, {}, weeks=weeks)[0]) == 1


def test_guest_clips_are_left_out(tmp_path):
    import dm_bank_spot as SP
    import io
    weeks = S.bank_dev_weeks(TRAIN_EPS)
    train = [e for e in TRAIN_EPS if S.iso_week(e) not in weeks]
    lem = dict(weeks_sha256=None, clips={f"000000{k}-{e}": dict(episode=e, split="bank-dev" if e not in train else "bank-train", lemmas=["vote"])
                                         for e in TRAIN_EPS for k in (1, 2)})
    store = S.BankStore(DirectoryStore(tmp_path))
    for e in TRAIN_EPS:
        buf = io.BytesIO()
        np.savez_compressed(buf, features=np.zeros((8, 3), np.float16))
        items = [dict(item=f"000000{k}-{e}", clip=f"000000{k}-{e}.mp4", frames=4, offset=4 * (k - 1), other_person=.5 if k == 2 else 0.)
                 for k in (1, 2)]
        store.put(SP.features_key(e, ".npz"), buf.getvalue())
        store.put(SP.features_key(e, ".json"), S.json_bytes(dict(episode=e, npz_sha256=hashlib.sha256(buf.getvalue()).hexdigest(), items=items)))
    data = SP.load_split(store, lem, "bank-train")
    assert data["guests_left_out"] == len(train) and all(c["name"].startswith("0000001") for c in data["clips"])


def test_size_matched_null_sets():
    import dm_bank_spot as SP
    clips = [dict(name=f"c{e}{k}", episode=f"e{e}", lemmas=frozenset(), frames=50) for e in range(6) for k in range(30)]
    sets = SP.null_sets(clips, {"2-9": [5, 7], "10-19": [12]}, 4)
    sizes = sorted(len(s["positives"]) for s in sets)
    assert sizes == [5, 5, 7, 7, 12, 12, 12, 12]
    assert all(len({clips[i]["episode"] for i in s["positives"]}) >= 3 for s in sets)


def test_lemma_plan_pins_the_split_by_default():
    import dm_bank_spot as SP
    from signtranslator.eval import content_words as CW
    rows = [S.ClipRow(f"0000001-{e}.mp4", e, 3., "Vote.", 0., 2.) for e in TRAIN_EPS]
    with pytest.raises(ValueError):
        SP.lemma_plan(rows, CW.load_lexicon())                         # not S0's episodes: the default pin refuses the split
    assert SP.lemma_plan(rows, CW.load_lexicon(), pinned=None)["weeks_sha256"] is None


def test_exemplar_must_be_under_the_bank_prefix():
    import rc_dm_bank as DMB
    entry = B.bank_entry("vote", [dict(exemplar_row(), state_key="acquisition/elsewhere/x.npz")])
    with pytest.raises(SystemExit):
        DMB.exemplar_states(dict(entries={"dm:vote": entry}), ["dm:vote"], lambda k, h: None)
    ok = B.bank_entry("vote", [exemplar_row()])
    assert DMB.exemplar_states(dict(entries={"dm:vote": ok}), ["dm:vote"], lambda k, h: "state")[0] == {"dm:vote": "state"}


def test_v7_switch_needs_every_pin(tmp_path, monkeypatch):
    import rc_translate as rc
    c, _ = rc.load_config(rc.CANDIDATE_V7_DM, allow_candidate=True)

    class Store:
        def list(self, p):
            return []

        def exists(self, k):
            return False
    monkeypatch.setattr(rc, "wfreeze_switch", lambda store, cfg, spec: dict(on=True, reason="on", key="k", sha256="s"))
    pins = ("DM_INDEX_SHA256", "DM_RULE_SHA256", "DM_VERDICT_SHA256")
    for missing in pins:
        for p in pins:
            monkeypatch.setattr(rc, p, None if p == missing else "a" * 64)
        sw = rc.dmbank_switch(Store(), c, "r2")
        assert not sw["on"] and "not pinned" in sw["reason"]
    for p in pins:
        monkeypatch.setattr(rc, p, "a" * 64)
    sw = rc.dmbank_switch(Store(), c, "r2")
    assert not sw["on"] and sw["reason"] == "no bank read verdict is stored"     # past the pin condition, stopped by the store


def test_v7_base_must_be_the_pinned_v6(tmp_path, monkeypatch):
    import rc_translate as rc
    c = json.loads(rc.CANDIDATE_V7_DM.read_text())
    assert rc.dmbank_base_errors(c) == []
    v6 = json.loads(rc.CANDIDATE_V6.read_text())
    v6["description"] = v6["description"] + " (edited)"
    p = tmp_path / "v6.json"
    p.write_text(json.dumps(v6))
    monkeypatch.setattr(rc, "CANDIDATE_V6", p)
    assert rc.dmbank_base_errors(c) and "not the pinned candidate v6" in rc.dmbank_base_errors(c)[0]


def test_finger_flexion_tolerates_unavailable_frames():
    x = np.zeros((3, 15, 6))
    x[0] = (1., 0., 0., 0., 1., 0.)
    x[2, :, :] = (1., 0., 0., 0., 0., 1.)                       # 90 degrees about x
    x[1, 3] = np.nan
    f = B.finger_flexion(x)
    assert f.shape == (3, 15) and np.allclose(f[0], 0.) and np.allclose(f[1], 0.) and np.allclose(f[2], np.pi / 2)


# ---- the shared work queue (S1 throughput, 2026-12-31) ----------------------------------------------------------------------------

def test_work_queue_chunks_every_item_once():
    import dm_bank_extract as X
    plan = dict(items={"e1": [dict(item=f"a{k}") for k in range(10)], "e2": [dict(item="b0")], "e3": []})
    q = X.work_queue(plan, ["e1", "e2", "e3"], chunk=4)
    assert q == [("e1", ["a0", "a1", "a2", "a3"]), ("e1", ["a4", "a5", "a6", "a7"]), ("e1", ["a8", "a9"]), ("e2", ["b0"])]
    assert X.work_queue(plan, ["e1"], chunk=4, max_items=5) == [("e1", ["a0", "a1", "a2", "a3"]), ("e1", ["a4"])]


def test_smoke_verdict_checks_the_whole_pool():
    import dm_bank_extract as X
    good = dict(converted=30, extracted=30, refused=2, frames=6000, extract_seconds=500., hand_any=29., forearm_best=29.)
    assert X.smoke_verdict(good, wall_seconds=50., workers=28) == []            # 6000 / 50 / 28 = 4.3 frames/s per worker
    fails = X.smoke_verdict(good, wall_seconds=200., workers=28)               # ~4 busy workers of 28: 1.1
    assert len(fails) == 1 and "overall" in fails[0]


def test_run_main_refuses_too_few_workers(tmp_path, monkeypatch):
    import argparse
    import dm_bank_extract as X
    bank = S.BankStore(DirectoryStore(tmp_path))
    body = S.json_bytes(dict(kind=X.PLAN_KIND, episodes=[], items={}, raw_videos={}))
    bank.put(X.PLAN_KEY, body)
    monkeypatch.setattr(X, "open_store", lambda spec: bank)
    a = argparse.Namespace(store="x", plan_sha256=hashlib.sha256(body).hexdigest(), shard=0, shards=1, models_dir=".", workers=4,
                           smoke=0, min_workers=12, video_cache=None)
    with pytest.raises(SystemExit, match="fewer than"):
        X.run_main(a)


def test_run_episode_chunk_and_shared_video_cache(tmp_path, monkeypatch):
    import dm_bank_extract as X
    ep = TRAIN_EPS[0]
    bank = _fresh_bank(tmp_path / "s", ep)
    seen = []
    monkeypatch.setattr(X, "extract_landmarks", lambda video, item, m: seen.append((Path(video).read_bytes(), item["item"])) or b"lm")
    monkeypatch.setattr(X, "solve_item", lambda raw, item, m, source_sha256: (b"state", fake_report(item)))
    plan = run_plan(ep)
    plan["raw_videos"][ep]["key"] = f"{D.FILTERED_PREFIX}raw_videos/{ep}.mp4"
    cache = tmp_path / "cache"
    out = X.run_episode(bank, plan, ep, ".", only=[f"{ep}@1000-2000"], video_cache=cache)
    assert out["converted"] == 1 and seen == [(b"raw", f"{ep}@1000-2000")]
    assert (cache / f"{ep}.mp4").read_bytes() == b"raw"
    (cache / f"{ep}.mp4").write_bytes(b"raw")                                   # reused, not downloaded again
    X.run_episode(bank, plan, ep, ".", only=[f"{ep}@2000-3000"], video_cache=cache)
    bad = run_plan(ep)
    bad["raw_videos"][ep]["sha256"] = "0" * 64
    with pytest.raises(SystemExit):
        X.cached_raw_video(bank, bad["raw_videos"][ep], tmp_path / "cache2")
    assert not (tmp_path / "cache2" / f"{ep}.mp4").exists()


def test_features_queue_equals_the_sequential_path():
    import dm_bank_spot as SP
    clips = synthetic_states(n_eps=1, per_ep=6)
    states = {c["clip"][:-4]: c["state"] for c in clips}
    items = [dict(item=c["clip"][:-4], clip=c["clip"], kind="clip", tracking=dict(dominant="Right", other_person=0.), state_key=f"k/{c['clip']}",
                  state_sha256="0" * 64) for c in clips]
    loaders = (lambda it: states[it["item"]], lambda it: FakeLandmarks(len(states[it["item"]].timestamps)))
    seq = SP.episode_features(items, loaders, "Right")
    raws = {it["item"]: SP.item_raw(it, loaders, "Right") for it in reversed(items)}       # computed out of order, by workers
    q = SP.assemble_episode(items, [raws[it["item"]] for it in items], "Right")
    assert seq[0] == q[0] and seq[1] == q[1]


def test_smoke_samples_the_first_not_yet_reported_items(tmp_path):
    import dm_bank_extract as X
    ep0, ep1 = TRAIN_EPS[0], TRAIN_EPS[1]
    plan = dict(items={ep0: [dict(item=f"{ep0}@{k}000-{k}500") for k in range(5)], ep1: [dict(item=f"{ep1}@{k}000-{k}500") for k in range(5)]})
    bank = S.BankStore(DirectoryStore(tmp_path))
    for k in range(5):                                                        # an earlier run did the whole first episode
        bank.put(S.derived_key("s1", "reports", f"{ep0}@{k}000-{k}500", ".json"), b"{}")
    bank.put(S.derived_key("s1", "reports", f"{ep1}@1000-1500", ".json"), b"{}")
    tasks = X.smoke_tasks(bank, plan, [ep0, ep1], 3, chunk=2)
    assert tasks == [(ep1, [f"{ep1}@0000-0500", f"{ep1}@2000-2500"]), (ep1, [f"{ep1}@3000-3500"])]
    assert X.smoke_tasks(bank, plan, [ep0], 3) == []                         # nothing left: the smoke has no evidence and fails


def test_memory_verdict_and_limit():
    import dm_bank_extract as X
    gib = 2 ** 30
    assert X.memory_verdict(int(4.5 * gib), 12, 64 * gib) == []              # 54 GiB <= 85% of 64
    assert X.memory_verdict(int(4.5 * gib), 28, 64 * gib)                    # 126 GiB: the old default would run out of memory
    assert X.memory_verdict(int(4.5 * gib), 13, 64 * gib)                    # 58.5 GiB > 54.4
    assert X.memory_verdict(1, 1, None) == ["memory limit unknown"]
    assert X.memory_limit_bytes() > 0 and X.peak_rss_bytes() > 0


def test_run_main_smoke_fails_on_memory(tmp_path, monkeypatch):
    import argparse
    import dm_bank_extract as X
    bank = S.BankStore(DirectoryStore(tmp_path))
    ep = TRAIN_EPS[0]
    body = S.json_bytes(dict(kind=X.PLAN_KIND, episodes=[ep], items={ep: [dict(item=f"{ep}@{k}000-{k}500") for k in range(4)]}, raw_videos={}))
    bank.put(X.PLAN_KEY, body)
    monkeypatch.setattr(X, "open_store", lambda spec: bank)
    monkeypatch.setattr(X, "load_extractor", lambda: dict(verify_models=lambda d: {}))
    monkeypatch.setattr(X, "memory_limit_bytes", lambda: 64 * 2 ** 30)

    class Pool:
        def __init__(self, max_workers, initializer=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def map(self, f, jobs, chunksize=1):
            return [dict(converted=4, extracted=4, refused=0, errors=0, resumed=0, re_solved=0, frames=4000, extract_seconds=40., hand_any=3.9,
                         forearm_best=3.9, raw=4, peak_rss=int(4.8 * 2 ** 30)) for _ in jobs]
    monkeypatch.setattr(X, "ProcessPoolExecutor", Pool)
    a = argparse.Namespace(store="x", plan_sha256=hashlib.sha256(body).hexdigest(), shard=0, shards=1, models_dir=".", workers=14,
                           smoke=4, min_workers=10, video_cache=str(tmp_path / "v"))
    with pytest.raises(SystemExit, match="memory"):
        X.run_main(a)
    a.workers = 11
    assert X.run_main(a) == 0                                                 # 4.8 GiB x 11 = 52.8 GiB <= 85% of 64 GiB
    a.workers = 12
    with pytest.raises(SystemExit, match="memory"):
        X.run_main(a)                                                         # 57.6 GiB > 54.4 GiB: the default of 12 is at the edge


# ---- the Tier B keep/drop rule -------------------------------------------------------------------------------------------------------

def test_gate_with_tier_a_words_and_a_drop_decision():
    import dm_bank_build as BB
    weeks = S.bank_dev_weeks(TRAIN_EPS)
    train = [e for e in TRAIN_EPS if S.iso_week(e) not in weeks]
    th = dict(BANDED, physical=dict(B.PHYSICAL))
    a_inst = [dict(i, lemma="court", tier="A", value=1. - .1 * k) for k, i in enumerate(instances(6, train[:3]))]
    b_inst = [dict(i, lemma="vote", tier="B") for i in instances(6, train[:3])]
    r = [dict(lemma="vote", status="spotted", null=False, auc=.9, consistency=.5, positives=["p"] * 12, prototype=dict(clip="c0", lo=0, hi=9)),
         dict(lemma="court", status="spotted", null=False, auc=.1, consistency=9., positives=["p"] * 12, prototype=dict(clip="c0", lo=0, hi=9))]
    out = BB.gate_words(r, a_inst + b_inst, th, lambda item: (phys(), "Right"), weeks=weeks)
    assert out["court"]["tier"] == "A" and out["court"]["fails"] == []      # Tier A passes on support and physics; Tier B not re-gated
    assert out["vote"]["tier"] == "B" and out["vote"]["fails"] == []
    dropped = BB.gate_words(r, a_inst + b_inst, th, lambda item: (phys(), "Right"), weeks=weeks, keep_tier_b=False)
    assert set(dropped) == {"court"}                                         # dropped: only Tier A words
    few = BB.gate_words([], a_inst[:4], th, lambda item: (phys(), "Right"), weeks=weeks)
    assert few["court"]["fails"] == ["support"]
    ranked = BB.rank_instances(out["court"])
    assert [i["value"] for i in ranked] == sorted((i["value"] for i in a_inst), reverse=True)


# ---- thresholds on null half A, the Tier B verdict (re-review B1, rule item 5) ------------------------------------------------------

def nulls(n, cons, auc, positives=12, prefix="null:10-14"):
    return [dict(lemma=f"{prefix}:{k}", consistency=float(c), auc=float(a), positives=[f"p{j}" for j in range(positives)])
            for k, (c, a) in enumerate(zip(np.linspace(cons, cons + 1, n), np.linspace(auc - .1, auc + .1, n)))]


def test_thresholds_fit_on_null_half_a_only():
    weeks = S.bank_dev_weeks(TRAIN_EPS)
    dev = [e for e in TRAIN_EPS if S.iso_week(e) in weeks]
    train = [e for e in TRAIN_EPS if S.iso_week(e) not in weeks]
    nl = nulls(100, 2., .6)
    fit = [r for r in nl if B.null_half(r["lemma"]) == "fit"]
    assert 30 < len(fit) < 70
    th = B.fit_thresholds(results(10, .5), nl, episodes=dev, weeks=weeks)
    b = th["bands"]["10-14"]
    assert b["null_fit"] == len(fit) and b["null_eval"] == 100 - len(fit)
    assert b["consistency_max"] == pytest.approx(np.quantile([r["consistency"] for r in fit], .05), abs=1e-5)
    assert b["min_auc"] == pytest.approx(max(.8, np.quantile([r["auc"] for r in fit], .95)), abs=1e-5)
    poisoned = nl + [dict(r, lemma=f"x{k}", consistency=-50.) for k, r in enumerate(nl) if B.null_half(f"x{k}") == "eval"]
    assert B.fit_thresholds(results(10, .5), poisoned, episodes=dev, weeks=weeks)["bands"]["10-14"] == b | dict(null_eval=b["null_eval"] + sum(
        1 for k in range(100) if B.null_half(f"x{k}") == "eval"))                     # half B never moves a bound
    assert "min_auc" not in th["bands"]["6-9"]
    with pytest.raises(PermissionError):
        B.fit_thresholds(results(10, .5), nl, episodes=dev + [EVAL_EP], weeks=weeks)
    with pytest.raises(PermissionError):
        B.fit_thresholds(results(10, .5), nl, episodes=dev + train[:1], weeks=weeks)
    with pytest.raises(ValueError):
        B.fit_thresholds(results(10, .5), nulls(10, 2., .6), episodes=dev, weeks=weeks)
    assert B.band_of(5) is None and B.band_of(6) == "6-9" and B.band_of(40) == "40-40"


def test_thresholds_from_spot_results_check_every_episode_read():
    import dm_bank_build as BB
    weeks = S.bank_dev_weeks(TRAIN_EPS)
    dev = [e for e in TRAIN_EPS if S.iso_week(e) in weeks]
    def res(null, k, ep):
        return dict(status="spotted", null=null, lemma=f"null:10-14:{k}" if null else f"x{k}", consistency=1. + k / 100, auc=.7,
                    positives=["a"] * 12, prototype=dict(episode=dev[0]), matches=[dict(episode=ep)])
    ok = [res(True, k, dev[0]) for k in range(80)] + [res(False, 1, dev[-1])]
    BB.thresholds_from(ok, weeks)
    with pytest.raises(PermissionError):
        BB.thresholds_from(ok + [res(False, 2, EVAL_EP)], weeks)


def test_clopper_pearson_upper():
    assert B.clopper_pearson_upper(0, 50) == pytest.approx(0.058155, abs=1e-5)
    assert B.clopper_pearson_upper(3, 50) == pytest.approx(0.147837, abs=1e-5)
    assert B.clopper_pearson_upper(5, 5) == 1. and B.clopper_pearson_upper(0, 0) is None


def vrow(band, passed, auc=.9, frames=12):
    return dict(band=band, passed=passed, auc=auc, proto_frames=frames)


def test_tierb_verdict_rule():
    real = [vrow("10-14", k < 40) for k in range(100)]
    null = [vrow("10-14", False) for _ in range(50)]
    v = B.tierb_verdict(real, null, floor_frames=7)
    assert v["keep"] and v["R"] == 40 and v["E0"] == pytest.approx(100 * 0.058155, abs=1e-3)    # E0/R = 0.145
    few = B.tierb_verdict([vrow("10-14", k < 29) for k in range(29)], null, floor_frames=7)
    assert not few["keep"] and not few["checks"]["real_passing"]                                 # R < 30
    noisy = B.tierb_verdict(real, [vrow("10-14", k < 3) for k in range(50)], floor_frames=7)    # U = 0.148: E0 = 14.8, E0/R = 0.37
    assert not noisy["keep"] and not noisy["checks"]["expected_false_share"]
    floor = B.tierb_verdict([vrow("10-14", k < 40, frames=7 if k < 21 else 12) for k in range(100)], null, floor_frames=7)
    assert not floor["keep"] and not floor["checks"]["floor_share"]                               # 21 of 40 at the floor
    weak = B.tierb_verdict([vrow("10-14", k < 40, auc=.84) for k in range(100)], null, floor_frames=7)
    assert not weak["keep"] and not weak["checks"]["median_auc"]
    unmatched = B.tierb_verdict(real + [vrow("40-40", False) for _ in range(10)], null, floor_frames=7)
    assert unmatched["per_band"]["40-40"]["u95"] == 1. and unmatched["E0"] == pytest.approx(v["E0"] + 10, abs=1e-3)
    assert not B.tierb_verdict([], null, floor_frames=7)["keep"]


def test_word_gate_and_tierb_rows(monkeypatch):
    import dm_bank_build as BB
    weeks = S.bank_dev_weeks(TRAIN_EPS)
    dev = [e for e in TRAIN_EPS if S.iso_week(e) in weeks]
    th = dict(BANDED, physical=dict(B.PHYSICAL))
    def res(lemma, null, n_acc, auc=.9, cons=.5):
        return dict(lemma=lemma, null=null, status="spotted", auc=auc, consistency=cons, positives=["p"] * 12,
                    prototype=dict(lo=0, hi=9), matches=[dict(item=f"i{k}", episode=dev[k % len(dev)], lo=0, hi=9, positive=True,
                                                             accepted=k < n_acc) for k in range(12)])
    flags = lambda item: (phys(), "Right")                                      # noqa: E731
    g = BB.word_gate(res("w", False, 6), th, flags)
    assert g == dict(band="10-14", passed=len(dev) >= 3, auc=.9, proto_frames=10)
    assert not BB.word_gate(res("w", False, 4), th, flags)["passed"]                      # support
    assert not BB.word_gate(res("w", False, 6, auc=.7), th, flags)["passed"]              # bounds
    bad = lambda item: (phys(hand={"Left": np.zeros(40, bool), "Right": np.zeros(40, bool)}), "Right")   # noqa: E731
    assert not BB.word_gate(res("w", False, 6), th, bad)["passed"]                         # physical checks drop every instance
    eval_name = next(f"null:10-14:{k}" for k in range(50) if B.null_half(f"null:10-14:{k}") == "eval")
    fit_name = next(f"null:10-14:{k}" for k in range(50) if B.null_half(f"null:10-14:{k}") == "fit")
    rs = [res("court", False, 6), res("zzqx", False, 6), res(eval_name, True, 6), res(fit_name, True, 6)]
    real, null = BB.tierb_rows(rs, th, flags, ["COURT"], weeks=weeks)
    assert len(real) == 1 and len(null) == 1                                    # COURT has a v3d label (Tier A's); half A is not counted
    with pytest.raises(PermissionError):
        BB.tierb_rows(rs + [dict(res("y", False, 6), matches=[dict(item="i", episode=EVAL_EP, lo=0, hi=9, positive=True, accepted=True)])],
                      th, flags, [], weeks=weeks)


def test_tierb_rule_file_and_guards(tmp_path, monkeypatch):
    import argparse
    import dm_bank_build as BB
    import dm_bank_spot as SP
    raw = (ROOT / "reports" / "dm_bank_tierb_rule.md").read_bytes()
    assert "draft" not in raw[:4000].decode().lower()
    text = raw.decode()
    assert "bank-dev only" in text and "Clopper-Pearson" in text and "E0 / R <= 0.2" in text and "R >= 30 binds" in text
    assert "400 size-matched" in text and B.NULLS_RUN_PER_BAND == 400
    assert "--null 400" in (ROOT / "runpod/fleet/dm_bank_s2_launch.sh").read_text()
    if BB.TIERB_RULE_SHA256 == "PENDING":                                    # set only in the declaring commit, then it must hold
        assert not SP.rule_declared(BB.TIERB_RULE_FILE)
    else:
        assert BB.rule_pinned() == hashlib.sha256(raw).hexdigest()
    p = tmp_path / "rule.md"
    p.write_text("# rule\n\nDeclared 2026-12-31 13:05 UTC\n")
    assert SP.rule_declared(p) and not SP.rule_declared(tmp_path / "none.md")
    pin = hashlib.sha256(p.read_bytes()).hexdigest()
    assert BB.rule_pinned(p, pin) == pin
    with pytest.raises(SystemExit, match="pinned"):
        BB.rule_pinned(p, "PENDING")
    with pytest.raises(SystemExit, match="pinned"):
        BB.rule_pinned(p, "0" * 64)                                          # other bytes than declared
    p.write_text("# rule\n\nDeclared: PENDING\n")
    with pytest.raises(SystemExit, match="not declared"):
        BB.rule_pinned(p, hashlib.sha256(p.read_bytes()).hexdigest())
    bank = S.BankStore(DirectoryStore(tmp_path / "s"))
    monkeypatch.setattr(SP, "open_store", lambda spec: bank)
    monkeypatch.setattr(BB, "TIERB_RULE_FILE", p)
    a = argparse.Namespace(store="x", split="bank-dev", smoke_lemmas=0, tierb_decision_sha256=None, lemmas_sha256="0" * 64, shard=0,
                           shards=1, workers=1, null=400)
    with pytest.raises(SystemExit, match="not declared"):
        SP.spot_main(a)                                                      # undeclared: no spotting at all
    p.write_text("# rule\n\nDeclared 2026-12-31 13:05 UTC\n")
    with pytest.raises(SystemExit, match="pinned"):
        SP.spot_main(a)                                                      # declared but not pinned in code
    monkeypatch.setattr(BB, "TIERB_RULE_SHA256", hashlib.sha256(p.read_bytes()).hexdigest())
    a.split = "bank-train"
    with pytest.raises(SystemExit, match="tierb-decision"):
        SP.spot_main(a)
    dec = dict(B.tierb_verdict([vrow("10-14", False)] * 40, [vrow("10-14", False)] * 50, floor_frames=7), thresholds_sha256="t" * 64)
    body = S.json_bytes(dec)
    bank.put(BB.TIERB_KEY, body)
    a.tierb_decision_sha256 = hashlib.sha256(body).hexdigest()
    with pytest.raises(SystemExit, match="dropped"):
        SP.spot_main(a)
    assert "E0/R" in BB.tierb_table(dec)


def test_decide_tierb_refuses_an_undeclared_rule(tmp_path, monkeypatch):
    import argparse
    import dm_bank_build as BB
    p = tmp_path / "rule.md"
    p.write_text("# rule\n\nDeclared: PENDING\n")
    monkeypatch.setattr(BB, "TIERB_RULE_FILE", p)
    monkeypatch.setattr(BB, "open_store", lambda spec: (_ for _ in ()).throw(AssertionError("read the store before the rule check")))
    with pytest.raises(SystemExit, match="not declared"):                   # kills P13
        BB.decide_main(argparse.Namespace(store="x", thresholds_sha256="t" * 64, shards=1))


def test_gate_is_bound_to_the_decisions_thresholds(tmp_path, monkeypatch):
    import argparse
    import dm_bank_build as BB
    bank = S.BankStore(DirectoryStore(tmp_path))
    th = S.json_bytes(dict(kind="dm-news-bank-thresholds", lemmas_sha256="l" * 64))
    bank.put(BB.THRESHOLDS_KEY, th)
    dec = S.json_bytes(dict(B.tierb_verdict([], [], floor_frames=7), thresholds_sha256="o" * 64))      # taken on other thresholds
    bank.put(BB.TIERB_KEY, dec)
    monkeypatch.setattr(BB, "open_store", lambda spec: bank)
    a = argparse.Namespace(store="x", thresholds_sha256=hashlib.sha256(th).hexdigest(), tierb_decision_sha256=hashlib.sha256(dec).hexdigest(),
                           shards=1)
    with pytest.raises(SystemExit, match="other|not taken"):                # kills P17
        BB.gate_main(a)


def test_verdict_counts_null_half_b_only():
    import dm_bank_build as BB
    weeks = S.bank_dev_weeks(TRAIN_EPS)
    dev = [e for e in TRAIN_EPS if S.iso_week(e) in weeks]
    th = dict(BANDED, physical=dict(B.PHYSICAL))
    def res(lemma, null, auc):
        return dict(lemma=lemma, null=null, status="spotted", auc=auc, consistency=.5, positives=["p"] * 12, prototype=dict(lo=0, hi=9),
                    matches=[dict(item=f"i{k}", episode=dev[k % len(dev)], lo=0, hi=9, positive=True, accepted=True) for k in range(12)])
    names = [f"null:10-14:{k}" for k in range(60)]
    fit = [res(n, True, .99) for n in names if B.null_half(n) == "fit"]       # half A would all pass
    ev = [res(n, True, .1) for n in names if B.null_half(n) == "eval"]        # half B all fail
    real, null = BB.tierb_rows(fit + ev, th, lambda item: (phys(), "Right"), [], weeks=weeks)
    assert len(null) == len(ev) and not any(r["passed"] for r in null)      # kills P2 (half A used for the verdict)
    unscored = BB.tierb_rows([dict(res("zzqx", False, .9), status="unscored")], th, lambda item: (phys(), "Right"), [], weeks=weeks)
    assert unscored == ([], [])                                              # N_b counts only spotted results



# ---- spotter mutants N1, N2, N3 (re-review) ------------------------------------------------------------------------------------------

def planted_long(seed=7, length=24, n=16):
    rng = np.random.default_rng(seed)
    proto = rng.normal(size=(length, 12))
    at = [int(x) for x in rng.integers(5, 100 - length - 5, n)]
    feats = [planted(rng, 100, proto, at=a) for a in at] + [planted(rng, 100) for _ in range(n)]
    return feats, at


def test_long_planted_sign_is_recovered_whole_and_matches_are_recut():
    feats, at = planted_long()
    r = B.spot(feats, list(range(16)), list(range(16, 32)), key="long")
    m = r["prototype"]["hi"] - r["prototype"]["lo"] + 1
    assert 20 <= m <= 29                                                      # a 24-frame sign: not cut to a 10-12 frame core (B2)
    ious, lens = [], set()
    for c in range(32):
        _, lo, hi = r["matches"][c]
        lens.add(hi - lo + 1)
        if c < 16:
            inter = max(0, min(hi, at[c] + 23) - max(lo, at[c]) + 1)
            ious.append(inter / ((hi - lo + 1) + 24 - inter))
    assert lens == {m}                                                        # every match re-cut at the prototype's length (kills N3)
    assert np.median(ious) >= .8


def test_auc_and_prototype_use_the_right_halves(monkeypatch):
    feats, _ = planted_long(seed=11, length=12)
    seen = {}
    real_ws = B.window_scores

    def spy(f, positives, negatives, params):
        seen["pos"], seen["neg"] = list(positives), list(negatives)
        return real_ws(f, positives, negatives, params)
    monkeypatch.setattr(B, "window_scores", spy)
    r = B.spot(feats, list(range(16)), list(range(16, 32)), key="halves")
    assert seen["pos"] == r["selection"]["positives"] and seen["neg"] == r["selection"]["negatives"]     # kills N2
    held_pos = [r["matches"][c][0] for c in r["held_out"]["positives"] if c != r["prototype"]["clip"]]
    held_neg = [r["matches"][c][0] for c in r["held_out"]["negatives"]]
    all_pos = [r["matches"][c][0] for c in range(16) if c != r["prototype"]["clip"]]
    all_neg = [r["matches"][c][0] for c in range(16, 32)]
    assert r["auc"] == B.auc(held_pos, held_neg)
    feats2 = [f.copy() for f in feats]
    for c in r["selection"]["positives"]:                                    # selection positives far closer than held-out ones
        feats2[c] = feats2[c] * 0.
    r2 = B.spot(feats2, list(range(16)), list(range(16, 32)), key="halves")
    hp = [r2["matches"][c][0] for c in r2["held_out"]["positives"] if c != r2["prototype"]["clip"]]
    hn = [r2["matches"][c][0] for c in r2["held_out"]["negatives"]]
    ap = [r2["matches"][c][0] for c in range(16) if c != r2["prototype"]["clip"]]
    an = [r2["matches"][c][0] for c in range(16, 32)]
    assert r2["auc"] == B.auc(hp, hn) and B.auc(ap, an) != B.auc(hp, hn)     # kills N1 (AUC from all positives)
    assert all_pos and all_neg


def test_features_main_restores_episode_order(tmp_path, monkeypatch):
    import argparse
    import dm_bank_extract as X
    import dm_bank_spot as SP
    ep = TRAIN_EPS[0]
    items = [dict(item=f"{ep}@{k}000-{k}500", clip=f"000000{k}-{ep}.mp4") for k in range(1, 7)]
    plan = dict(kind=X.PLAN_KIND, episodes=[ep], items={ep: items}, raw_videos={})
    bank = S.BankStore(DirectoryStore(tmp_path))
    bank.put(f"{S.BANK_PREFIX}/s1/DONE.json", S.json_bytes(dict(wrist_image_path_total={"Left": 1., "Right": 2.})))
    monkeypatch.setattr(SP, "open_store", lambda spec: bank)
    monkeypatch.setattr(SP, "s1_plan", lambda store, sha: plan)
    monkeypatch.setattr(SP, "FEATURE_CHUNK", 2)
    captured = {}
    monkeypatch.setattr(SP, "assemble_episode", lambda reps, raws, dom: (captured.setdefault("order", [r["item"] for r in reps]) and b"x", {"items": []}))
    monkeypatch.setattr(SP, "write_episode", lambda store, ep, payload, index: dict(episode=ep))

    class Fut:
        def __init__(self, v):
            self.v = v

        def result(self):
            return self.v

    class Pool:
        def __init__(self, max_workers, initializer=None):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def submit(self, f, args):
            _, names, *_ = args
            return Fut(dict(rows=[(dict(item=n), None) for n in reversed(names)], peak_rss=1))
    import concurrent.futures as cf
    monkeypatch.setattr(cf, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(cf, "as_completed", lambda fs: list(reversed(list(fs))))      # chunks complete last first
    a = argparse.Namespace(store="x", plan_sha256="p", shard=0, shards=1, workers=2, check_memory_for=0)
    SP.features_main(a)
    assert captured["order"] == [i["item"] for i in items]                    # kills N20


def test_assign_follows_the_tierb_verdict(tmp_path, monkeypatch):
    import argparse
    import dm_bank_build as BB
    import dm_bank_spot as SP
    import dm_tier_a as TA
    bank = S.BankStore(DirectoryStore(tmp_path))
    monkeypatch.setattr(SP, "open_store", lambda spec: bank)
    lem = dict(weeks_sha256=None, clips={f"0000001-{e}": dict(episode=e, split="x", lemmas=[]) for e in TRAIN_EPS})
    monkeypatch.setattr(SP, "load_lemmas", lambda store, sha: lem)
    drop = S.json_bytes(dict(B.tierb_verdict([], [], floor_frames=7), thresholds_sha256="t" * 64))
    bank.put(BB.TIERB_KEY, drop)
    nogate = S.json_bytes(dict(kind="dm-news-bank-tier-a-validation", chosen=None, report=None, verdict=None))
    bank.put(TA.VALIDATION_KEY, nogate)
    base = dict(store="x", split="bank-train", shards=1, lemmas_sha256="l" * 64, tier_a=None, tier_a_sha256=None,
                tier_a_absent_validation_sha256=None, tierb_decision_sha256=hashlib.sha256(drop).hexdigest())
    with pytest.raises(SystemExit, match="exactly one"):
        SP.assign_main(argparse.Namespace(**base))                           # Tier A's absence must be proven, not assumed
    a = argparse.Namespace(**dict(base, tier_a_absent_validation_sha256=hashlib.sha256(nogate).hexdigest()))
    with pytest.raises(SystemExit, match="no bank"):
        SP.assign_main(a)                                                    # Tier B dropped and Tier A has no gate: nothing feeds the bank
    with pytest.raises(SystemExit, match="differs"):
        SP.assign_main(argparse.Namespace(**dict(base, tier_a_absent_validation_sha256="0" * 64)))


def test_assign_with_tier_b_only_when_tier_a_has_no_gate(tmp_path, monkeypatch):
    import argparse
    import dm_bank_build as BB
    import dm_bank_spot as SP
    import dm_tier_a as TA
    weeks = S.bank_dev_weeks(TRAIN_EPS)
    train = [e for e in TRAIN_EPS if S.iso_week(e) not in weeks]
    bank = S.BankStore(DirectoryStore(tmp_path))
    monkeypatch.setattr(SP, "open_store", lambda spec: bank)
    lem = dict(weeks_sha256=None, clips={f"0000001-{e}": dict(episode=e, split="x", lemmas=[]) for e in TRAIN_EPS})
    monkeypatch.setattr(SP, "load_lemmas", lambda store, sha: lem)
    keep = S.json_bytes(dict(kind="dm-news-bank-tierb-decision", keep=True, thresholds_sha256="t" * 64))
    bank.put(BB.TIERB_KEY, keep)
    nogate = S.json_bytes(dict(kind="dm-news-bank-tier-a-validation", chosen=None, report=None, verdict=None))
    bank.put(TA.VALIDATION_KEY, nogate)
    res = [dict(lemma="vote", status="spotted", null=False, threshold=1., auc=.9, consistency=.5, positives=["p"] * 12,
                prototype=dict(clip=f"0000001-{train[0]}", lo=0, hi=9), matches=[
        dict(clip=f"0000001-{train[0]}", item=f"{train[0]}@0-1000", episode=train[0], distance=.5, lo=0, hi=9, positive=True, accepted=True)])]
    bank.put(f"{S.BANK_PREFIX}/s2/spot-bank-train/000-of-001.jsonl", "".join(json.dumps(r) + "\n" for r in res).encode())
    a = argparse.Namespace(store="x", split="bank-train", shards=1, lemmas_sha256="l" * 64, tier_a=None, tier_a_sha256=None,
                           tier_a_absent_validation_sha256=hashlib.sha256(nogate).hexdigest(), tierb_decision_sha256=hashlib.sha256(keep).hexdigest())
    assert SP.assign_main(a) == 0
    out = [json.loads(x) for x in bank.get(f"{S.BANK_PREFIX}/s2/assign-bank-train.jsonl").decode().splitlines()]
    assert [(o["lemma"], o["tier"]) for o in out] == [("vote", "B")]
    gated = BB.gate_words(res, out, dict(BANDED, physical=dict(B.PHYSICAL)), lambda item: (phys(), "Right"), weeks=weeks)
    assert set(gated) == {"vote"} and gated["vote"]["tier"] == "B"           # no Tier A word appears
    chosen = S.json_bytes(dict(kind="dm-news-bank-tier-a-validation", chosen=dict(gate=dict(min_score=-1, min_margin=0, min_loc_margin=1,
                                                                                         length_penalty=0)), verdict=dict(void=False)))
    tmp = DirectoryStore(tmp_path / "other")
    bank2 = S.BankStore(tmp)
    bank2.put(BB.TIERB_KEY, keep)
    bank2.put(TA.VALIDATION_KEY, chosen)
    bank2.put(f"{S.BANK_PREFIX}/s2/spot-bank-train/000-of-001.jsonl", "".join(json.dumps(r) + "\n" for r in res).encode())
    monkeypatch.setattr(SP, "open_store", lambda spec: bank2)
    with pytest.raises(SystemExit, match="Tier A runs"):
        SP.assign_main(argparse.Namespace(**dict(vars(a), tier_a_absent_validation_sha256=hashlib.sha256(chosen).hexdigest())))


def test_fit_main_stores_then_prints_the_per_band_summary(tmp_path, monkeypatch, capsys):
    import argparse
    import dm_bank_build as BB
    weeks = S.bank_dev_weeks(TRAIN_EPS)
    dev = [e for e in TRAIN_EPS if S.iso_week(e) in weeks]
    bank = S.BankStore(DirectoryStore(tmp_path))
    monkeypatch.setattr(BB, "open_store", lambda spec: bank)
    monkeypatch.setattr(BB, "lemmas_of", lambda store, sha: dict(weeks_sha256=None, clips={f"0000001-{e}": dict(episode=e) for e in TRAIN_EPS}))
    res = [dict(status="spotted", null=True, lemma=f"null:10-14:{k}", consistency=1. + k / 100, auc=.6 + k / 1000, positives=["a"] * 12,
                prototype=dict(episode=dev[0]), matches=[dict(episode=dev[0])]) for k in range(80)]
    monkeypatch.setattr(BB, "spot_results", lambda store, split, shards: res)
    assert BB.fit_main(argparse.Namespace(store="x", lemmas_sha256="l" * 64, shards=1)) == 0
    out = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    stored = bank.get(BB.THRESHOLDS_KEY)
    assert out["sha256"] == hashlib.sha256(stored).hexdigest()
    th = json.loads(stored)
    assert out["bands"]["10-14"]["consistency_max"] == th["bands"]["10-14"]["consistency_max"] and out["bands"]["6-9"]["min_auc"] is None


def test_bank_train_spot_phase(tmp_path, monkeypatch):
    import argparse
    import dm_bank_build as BB
    import dm_bank_spot as SP
    text = (ROOT / "runpod/fleet/dm_bank_s2_launch.sh").read_text()
    train = text.split('if [ "$PHASE" = bank-train ]; then')[1].split("else")[0]
    assert "--split bank-train --tierb-decision-sha256 $TIERB_SHA" in train and "--smoke-lemmas 8 --check-memory-for $W && $T" in train
    assert "features" not in train and "$F" not in train                       # features are stored: never touched again
    assert 'TIERB_SHA:?' in text and "^[0-9a-f]{64}$" in text and "exit 1" in text
    bank = S.BankStore(DirectoryStore(tmp_path))
    monkeypatch.setattr(SP, "open_store", lambda spec: bank)
    drop = S.json_bytes(dict(B.tierb_verdict([], [], floor_frames=7), thresholds_sha256="t" * 64))
    bank.put(BB.TIERB_KEY, drop)
    a = argparse.Namespace(store="x", split="bank-train", smoke_lemmas=8, tierb_decision_sha256=hashlib.sha256(drop).hexdigest(),
                           lemmas_sha256="l" * 64, shard=0, shards=1, workers=1, null=0, check_memory_for=16)
    with pytest.raises(SystemExit, match="dropped"):
        SP.spot_main(a)                                                      # the smoke too needs a verdict that keeps Tier B
    a.tierb_decision_sha256 = None
    with pytest.raises(SystemExit, match="tierb-decision"):
        SP.spot_main(a)
