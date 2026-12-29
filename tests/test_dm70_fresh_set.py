"""scripts/dm70_fresh_set.py: exclusions (exact and near), eligibility, hashed draw with a per-video cap, video checks, the store guard
and the FLEURS stratum, on synthetic inputs (no store read)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

import dm70_fresh_set as F  # noqa: E402
from signtranslator.data.text_motion_dataset import DirectoryStore  # noqa: E402


def idx(*texts):
    return F.NearIndex({F.text_key(t) for t in texts})


def test_near_index_exact_one_edit_and_jaccard():
    i = idx("the cat sat on the mat today", "a b")
    assert i.match(F.text_key("The cat sat on the mat today!")) == "exact"
    assert i.match(F.text_key("the dog sat on the mat today")) == "one-edit"          # substitution
    assert i.match(F.text_key("the cat sat on mat today")) == "one-edit"              # deletion
    assert i.match(F.text_key("the cat sat on the big mat today")) == "one-edit"      # insertion
    long_a = "one two three four five six seven eight nine ten eleven twelve"
    i2 = idx(long_a)
    assert i2.match(F.text_key(long_a + " thirteen fourteen")) == "jaccard"          # 8 of 10 shingles shared
    assert i2.match(F.text_key("one two three four five sun moon star sky cloud rain snow")) is None
    assert i.match(F.text_key("a c")) is None                                         # one edit below 4 tokens is not near


def rows(spec):
    """spec: [(clip, video, text, seconds)]"""
    return [dict(clip=c, video=v, text=t, seconds=s, split="test") for c, v, t, s in spec]


def test_eligible_counts_each_reason():
    r = rows([("c1", "v1", "", 2), ("c2", "v1", "hello there my friend", 2), ("c3", "v1", "Hello there, my friend.", 2),
              ("c4", "v2", "the cat sat on the mat today", 2), ("c5", "v2", "hi", 2), ("c6", "v3", "this is fine and long", 30),
              ("c7", "v3", "a perfectly fresh caption here", 3)])
    kept, counts = F.eligible(r, idx("the cat sat on the mat now"))
    assert [k["clip"] for k in kept] == ["c2", "c7"]
    assert counts == dict(rows=7, empty=1, repeated=1, **{"excluded_one-edit": 1}, tokens=1, seconds=1, eligible=2)


def test_draw_cap_order_and_refused():
    r = [dict(clip=f"c{i}", video=f"v{i % 3}") for i in range(30)]
    d = F.draw(r, 6, 2, "salt")
    assert len(d) == 6 and max(sum(1 for x in d if x["video"] == v) for v in ("v0", "v1", "v2")) == 2
    assert [x["clip"] for x in d] == [x["clip"] for x in F.order(r, "salt") if x in d]      # hashed order kept
    assert F.draw(r, 6, 2, "salt") == d                                                     # deterministic
    refused = frozenset({d[0]["clip"]})
    d2 = F.draw(r, 6, 2, "salt", refused)
    assert d[0] not in d2 and len(d2) == 6 and d[1:] == [x for x in d2 if x in d[1:]]
    assert F.draw(r, 6, 2, "other") != d


def test_choose_k():
    r = [dict(clip=str(i), video="a") for i in range(10)] + [dict(clip=f"b{i}", video="b") for i in range(3)]
    assert F.choose_k(r, 4) == 2 and F.choose_k(r, 6) == 3 and F.choose_k(r, 13) == 10 and F.choose_k(r, 99, k_max=5) == 5


def test_video_checks():
    chosen = [dict(video="dm_20220315_x"), dict(video="dm_20230101_y")]
    out = F.video_checks(chosen, {"youtube-asl": {"abcdefghijk"}}, date_re=r"(?P<date>\d{8})")
    assert out["before_floor"] == 0
    with pytest.raises(SystemExit):
        F.video_checks([dict(video="dm_20211231_x")], {}, date_re=r"(?P<date>\d{8})")
    with pytest.raises(SystemExit):
        F.video_checks([dict(video="abcdefghijk")], {"youtube-asl": {"abcdefghijk"}}, date_re=r"(?P<date>.*)")
    with pytest.raises(SystemExit):
        F.video_date("x", None)                                                              # pattern PENDING refuses


def test_dm70_rows_pattern_pending_and_parse():
    raw = b"video_name\tduration\tcaption\nVID1_0001\t2.5\tHello\n"
    with pytest.raises(SystemExit):
        F.dm70_rows(raw, "test", None)
    got = F.dm70_rows(raw, "test", r"(?P<video>.+)_\d+$")
    assert got == [dict(clip="VID1_0001", video="VID1", text="Hello", seconds=2.5, split="test")]
    with pytest.raises(SystemExit):                                                  # four columns: not a split manifest
        F.dm70_rows(b"VID1_0001\t1.0\t4.0\tHi\n", "val", r"(?P<video>.+)_\d+$")
    with pytest.raises(SystemExit):
        F.dm70_rows(raw, "test", r"(?P<video>nomatch)$")


def test_pinned_refuses_pending_and_wrong_sha(tmp_path):
    s = DirectoryStore(tmp_path)
    s.put("k", b"x")
    with pytest.raises(SystemExit):
        F.pinned(s, ("k", F.PENDING))
    with pytest.raises(SystemExit):
        F.pinned(s, ("k", "0" * 64))
    assert F.pinned(s, ("k", hashlib.sha256(b"x").hexdigest())) == b"x"


def test_guard_refuses_reserve_test_clips_and_foreign_writes(tmp_path):
    g = F.GuardedStore(DirectoryStore(tmp_path))
    for key in (f"{F.R20}/reserve.json", "acquisition/2026-10-17-v1/how2sign-public/how2sign_realigned_test.csv",
                f"{F.DM70}/unblurred_clips/test/x.mp4", f"{F.R20}/lexical-miss-confirm/verdict.json",
                f"{F.R20}/stacked-read/draws/draw201/control.json"):
        with pytest.raises(SystemExit):
            g.get(key)
    with pytest.raises(SystemExit):
        g.put(f"{F.R20}/elsewhere.json", b"x")
    g.put(f"{F.OUT_PREFIX}/inputs/a.json", b"x")
    g.put(f"{F.OUT_PREFIX}/inputs/a.json", b"x")                                             # identical: accepted
    with pytest.raises(SystemExit):
        g.put(f"{F.OUT_PREFIX}/inputs/a.json", b"y")                                         # write-once
    assert F.allowed_read(F.READ_SETS["c20"][0]) and F.allowed_read(F.TEXT_SOURCES["r10"][0][0])


def test_json_texts_any_depth_and_fields():
    raw = json.dumps({"records": [{"text": "A b"}, {"x": {"translation": "C d"}}], "pairs": [{"english": "E f"}], "eng": "G"}).encode()
    assert F.json_texts(raw) == {"a b", "c d", "e f", "g"}


def test_fleurs_stratum():
    meta = [dict(example_id="devtest_document_0_sentence_0_signer_1", eng="Fresh sentence number one here", signer=1, document_id="d0",
                 video_name="v.mp4", start_time_sec=0, end_time_sec=5, fs_terms=[]),
            dict(example_id="devtest_document_0_sentence_1_signer_1", eng="Read by G4 already", signer=1, document_id="d0",
                 video_name="v.mp4", start_time_sec=5, end_time_sec=9, fs_terms=["X"]),
            dict(example_id="dev_document_1_sentence_0_signer_0", eng="dev sentence", signer=0, document_id="d1",
                 video_name="w.mp4", start_time_sec=0, end_time_sec=3, fs_terms=[])]
    kept, counts = F.fleurs_stratum(meta, idx("unrelated text entirely here now"), {F.text_key("Read by G4 already")})
    assert [k["id"] for k in kept] == ["devtest_document_0_sentence_0_signer_1"]
    assert counts["devtest_clips"] == 2 and counts["g4_read"] == 1 and counts["texts"] == 1


def test_pins_match_the_reads_that_used_them():
    """The exclusion pins are the ones the earlier declared reads hold."""
    import lexical_miss_confirm_read as LC
    import lexical_miss_read as X
    import meaning_pack_read as MPR
    import modality_read as M
    import stacked_read as S
    import timed_vocab_read as TV
    import vocab_gate as G
    want = {"d20": G.D20, "c20": M.C20, "rater-draw": G.RATER_EXPORT, "stacked-set": (S.SET_KEY, S.SET_SHA),
            "modality-set": (M.SET_KEY, M.SET_SHA), "timed-natural": (TV.SET_KEY, TV.SET_SHA), "timed-changed": (TV.CHANGED_KEY, TV.CHANGED_SHA),
            "lexical-miss": (X.SET_KEY, X.SET_SHA), "lexical-miss-confirm": (LC.SET_KEY, LC.SET_SHA)}
    want.update({k: (a, b) for k, (a, b, _) in MPR.TSTAR_SETS.items()})
    want.update({k: (a, b) for k, (a, b, _) in X.MP_SETS.items()})
    assert {k: tuple(v) for k, v in F.READ_SETS.items()} == {k: tuple(v) for k, v in want.items()}
    assert F.TEXT_SOURCES["r10"][0] == G.R10 and F.TEXT_SOURCES["r14b"][0] == G.R14B and F.TEXT_SOURCES["r19"][0] == M.R19
    assert F.TEXT_SOURCES["stem"][0] == M.STEM and F.TEXT_SOURCES["g4"][0] == S.G4_MANIFEST
    assert F.TEXT_SOURCES["flores-dev"][0] == S.FLORES_DEV and F.TEXT_SOURCES["flores-devtest"][0] == M.FLORES_DEVTEST
    assert F.TEXT_SOURCES["openasl"][0] == M.OPENASL and F.VIDEO_SOURCES["youtube-asl"] == M.YOUTUBE_ASL_IDS


def test_real_clip_names_and_dates():
    raw = b"0000006-2022.6.14.mp4\t6.333\tplaceholder\n0012345-2023.4.27_d.mp4\t2.0\tplaceholder\n"
    got = F.dm70_rows(raw, "val")
    assert [r["video"] for r in got] == ["2022.6.14", "2023.4.27_d"] and got[0]["seconds"] == 6.333
    assert F.video_date("2022.6.14") == "20220614" and F.video_date("2023.4.27_d") == "20230427"
    assert F.video_date("2022.12.1_top") == "20221201"
    with pytest.raises(SystemExit):
        F.video_checks([dict(video="2021.12.30")], {})                              # before the floor
    assert F.video_checks([dict(video="2022.2.1"), dict(video="2022.6.14_political")], {"youtube-asl": set()})["before_floor"] == 0
    with pytest.raises(SystemExit):
        F.dm70_rows(b"0000006-2022.6.14.mov\t1\tx\n", "val")                       # not the stored name form


def test_complete_sentence_stratum_is_a_flag_not_a_draw():
    assert F.complete_sentence("It is Tuesday, June 14.") and F.complete_sentence("\u201cWe will win!\u201d")
    assert F.complete_sentence("Is it 5 o'clock?")
    assert not F.complete_sentence("by raging floodwaters that were powerful enough")
    assert not F.complete_sentence("\u2014 near Dallas \u2014") and not F.complete_sentence("crested at 13.88 feet,")
    chosen = [dict(clip="a", video="v1", text="A full one."), dict(clip="b", video="v1", text="and a fragment"),
              dict(clip="c", video="v2", text="Another one!")]
    marked, counts = F.mark_complete(chosen)
    assert [r["clip"] for r in marked] == ["a", "b", "c"]                            # same records, same order
    assert [r["complete_sentence"] for r in marked] == [True, False, True]
    assert counts == dict(complete_sentence=2, complete_sentence_videos=2)


def test_manifest_pinned_and_splits_under_the_canonical_prefix():
    assert F.DM70_MANIFEST == ("acquisition/2026-10-17-v1/dailymoth-70h-v1/MANIFEST.json",
                               "3e5136e0a1c8712f69b7a3b9b1d8c4bb46bb75f7e2b38692205124e52a27608f")
    assert all(k.startswith("acquisition/2026-10-17-v1/dailymoth-70h-v1/manifests/") for k in F.DM70_SPLIT_TSV.values())
    assert not F.allowed_read("acquisition/2026-12-29-v1/dailymoth-70h-full/raw/unblurred_clips.tar.gz")   # the mirror is not read
