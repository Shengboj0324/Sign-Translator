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
    r = B.spot(feats, list(range(10)), list(range(10, 20)))
    assert r["auc"] >= .9 and len(r["accepted"]) >= 8
    assert r["prototype"]["clip"] < 10
    assert B.auc([1., 2.], [3., 4.]) == 1. and B.auc([3.], [3.]) == .5 and B.auc([], [1.]) is None


def test_spot_on_noise_rarely_passes_specificity():
    rng = np.random.default_rng(3)
    feats = [planted(rng, 80) for _ in range(16)]
    r = B.spot(feats, list(range(8)), list(range(8, 16)))
    assert r["auc"] < .8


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
    ix = phys(index_extended=np.ones(40, bool))
    assert "point_ix" in B.physical_check(ix, 10, 20, "Right")


def results(n, cons, auc=.9):
    return [dict(consistency=c, auc=auc) for c in np.linspace(cons, cons + 1, n)]


def test_thresholds_come_from_bank_dev_only():
    eps = TRAIN_EPS
    weeks = S.bank_dev_weeks(eps)
    dev = [e for e in eps if S.iso_week(e) in weeks]
    train = [e for e in eps if S.iso_week(e) not in weeks]
    th = B.fit_thresholds(results(10, .5), results(40, 2., auc=.6), episodes=dev, weeks=weeks)
    assert th["consistency_max"] == pytest.approx(np.quantile(np.linspace(2, 3, 40), .05), abs=1e-5)
    assert th["min_auc"] == .8 and th["min_instances"] == 5 and th["min_episodes"] == 3
    with pytest.raises(PermissionError):
        B.fit_thresholds(results(10, .5), results(40, 2.), episodes=dev + [EVAL_EP], weeks=weeks)     # an evaluation episode
    with pytest.raises(PermissionError):
        B.fit_thresholds(results(10, .5), results(40, 2.), episodes=dev + train[:1], weeks=weeks)     # a bank-train episode
    with pytest.raises(ValueError):
        B.fit_thresholds(results(10, .5), results(5, 2.), episodes=dev, weeks=weeks)                  # too few nulls


def test_thresholds_from_spot_results_check_every_episode_read():
    import dm_bank_build as BB
    weeks = S.bank_dev_weeks(TRAIN_EPS)
    dev = [e for e in TRAIN_EPS if S.iso_week(e) in weeks]
    def res(null, k, ep):
        return dict(status="spotted", null=null, lemma=f"x{k}", consistency=1. + k / 10, auc=.7,
                    prototype=dict(episode=dev[0]), matches=[dict(episode=ep)])
    ok = [res(True, k, dev[0]) for k in range(25)] + [res(False, 1, dev[-1])]
    BB.thresholds_from(ok, weeks)
    with pytest.raises(PermissionError):
        BB.thresholds_from(ok + [res(False, 2, EVAL_EP)], weeks)          # a negative from an evaluation episode


def instances(n, eps):
    return [dict(episode=eps[k % len(eps)], clip=f"c{k}", item=f"i{k}", lo=0, hi=9, distance=.1 * k, tier="B") for k in range(n)]


def test_gate_word():
    th = dict(min_instances=5, min_episodes=3, min_auc=.8, consistency_max=1.)
    good = dict(consistency=.5, auc=.9)
    assert B.gate_word(good, instances(6, TRAIN_EPS[:3]), th, leak_ok=True) == []
    assert B.gate_word(good, instances(4, TRAIN_EPS[:3]), th, leak_ok=True) == ["support"]
    assert B.gate_word(good, instances(9, TRAIN_EPS[:2]), th, leak_ok=True) == ["support"]
    assert B.gate_word(dict(consistency=1.5, auc=.9), instances(6, TRAIN_EPS[:3]), th, leak_ok=True) == ["consistency"]
    assert B.gate_word(dict(consistency=.5, auc=.79), instances(6, TRAIN_EPS[:3]), th, leak_ok=True) == ["specificity"]
    assert B.gate_word(good, instances(6, TRAIN_EPS[:3]), th, leak_ok=False) == ["caption_leak"]


def test_gate_words_refuses_bank_dev_or_evaluation_instances():
    import dm_bank_build as BB
    weeks = S.bank_dev_weeks(TRAIN_EPS)
    train = [e for e in TRAIN_EPS if S.iso_week(e) not in weeks]
    dev = [e for e in TRAIN_EPS if S.iso_week(e) in weeks]
    th = dict(min_instances=5, min_episodes=3, min_auc=.8, consistency_max=1., physical=dict(B.PHYSICAL))
    r = [dict(lemma="vote", status="spotted", null=False, auc=.9, consistency=.5, prototype=dict(clip="c0", lo=0, hi=9))]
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


@pytest.mark.parametrize("module, call", [
    ("dm_bank_extract", "M.load_extractor()"), ("dm_bank_spot", "None"), ("dm_bank_build", "None"), ("dm_bank_validate", "None")])
def test_import_closure_has_no_instrument(module, call):
    if module == "dm_bank_extract":
        pytest.importorskip("mediapipe")
    code = (f"import sys, json; sys.path[:0] = ['scripts', '.']; import {module} as M; {call}; "
            "import signtranslator.generation.dm_bank, signtranslator.generation.composition_space; "
            "print(json.dumps(sorted(sys.modules)))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1]
    assert forbidden(json.loads(out)) == []
    assert "acquire_youtube_asl" in json.loads(out) or module != "dm_bank_extract"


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
    with pytest.raises(SystemExit):
        SP.spot_shard(store, lem, split, 0, 1, workers=1, null=5, log=lambda *a, **k: None)     # nulls are bank-dev's only
    assigned, counts = SP.assign_clips(res, {})
    assert all(a["episode"] in lem["clips"][a["clip"]]["episode"] for a in assigned)
    th = dict(min_instances=3, min_episodes=3, min_auc=.8, consistency_max=1e9, physical=dict(B.PHYSICAL, min_tracked=0.,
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
    assert abs(len(st.timestamps) / B.FPS - e["seconds"]) < 1e-6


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
    good = dict(converted=30, refused=2, frames=6000, extract_seconds=500., hand_any=29., forearm_best=29.)
    assert X.smoke_verdict(good) == []
    assert X.smoke_verdict(dict(good, refused=10))                            # 75% converted
    assert X.smoke_verdict(dict(good, hand_any=20.))
    assert X.smoke_verdict(dict(good, forearm_best=20.))
    assert X.smoke_verdict(dict(good, extract_seconds=1000.))                # 6 frames/s per worker
    assert X.smoke_verdict(dict(good, converted=0, refused=0))


def test_run_main_smoke_failure_stops_the_job(tmp_path, monkeypatch):
    import argparse
    import dm_bank_extract as X
    bank = S.BankStore(DirectoryStore(tmp_path))
    body = S.json_bytes(dict(kind=X.PLAN_KIND, episodes=[TRAIN_EPS[0]], items={TRAIN_EPS[0]: []}, raw_videos={}))
    bank.put(X.PLAN_KEY, body)
    monkeypatch.setattr(X, "open_store", lambda spec: bank)
    monkeypatch.setattr(X, "load_extractor", lambda: dict(verify_models=lambda d: {}))

    class Pool:
        def __init__(self, max_workers):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def map(self, f, jobs):
            return [dict(converted=1, refused=5, errors=0, resumed=0, re_solved=0, frames=100, extract_seconds=1., hand_any=.9,
                         forearm_best=.9, raw=1) for _ in jobs]
    monkeypatch.setattr(X, "ProcessPoolExecutor", Pool)
    a = argparse.Namespace(store="x", plan_sha256=hashlib.sha256(body).hexdigest(), shard=0, shards=1, models_dir=".", workers=1,
                           smoke_episodes=1, smoke_items=8)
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
